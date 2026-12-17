import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import score_entry_binance_candle_pool_score_calibration as replay


class PoolScoreCalibrationTest(unittest.TestCase):
    def test_price_confidence_at_floor_preserves_the_sealed_short_and_long(self):
        rows = pd.DataFrame({"price_up_probability": [.62, .28], "price_down_probability": [.28, .62],
                             "verdict": ["LONG", "SHORT"], "probability": [.55, .55]})
        original = replay.anchor(rows)
        result = replay.rate(original, pd.Series([.41, .49]), pd.Series([.7, .8]))
        self.assertEqual(result.verdict.tolist(), ["LONG", "SHORT"])
        self.assertGreater(result.signed_strength.iloc[0], 0.)
        self.assertLess(result.signed_strength.iloc[1], 0.)
        np.testing.assert_allclose(result.price_up_probability + result.price_down_probability, [.9, .9])
        np.testing.assert_allclose(result.probability, [.315, .36], atol=1.e-8)

    def test_history_fits_costs_only_when_direction_was_right_and_excludes_held_clocks(self):
        days = pd.Series(pd.date_range("2026-01-01", periods=16, freq="1D"))
        rows = replay.anchor(pd.DataFrame({"signal_at": days, "complete_at": days + pd.Timedelta(hours=4),
            "cohort": np.tile(["training", "held"], 8), "price_sign": np.tile([1., 0., -1., -1.], 4),
            "direction_hit": np.tile([False, False, True, True], 4), "funded_win": False,
            "market_regime": "down", "disagreement": False, "price_up_probability": .28, "price_down_probability": .62,
            "verdict": "SHORT", "probability": .50}))
        rows.loc[2, "complete_at"] = pd.Timestamp("2026-01-05") - replay.PARENT.policy.READY_LAG
        checked = []

        def inspect(prior, offered, probability, target, review, *, contextual):
            self.assertTrue(prior.cohort.eq("training").all())
            self.assertTrue((prior.complete_at + replay.PARENT.policy.READY_LAG < review).all())
            self.assertTrue(prior.price_sign.ne(0.).all())
            if target == "funded_win":
                self.assertTrue(prior.direction_hit.all())
            checked.append((review, target, list(prior.index)))
            return offered[probability], False

        with patch.object(replay, "calibrate", side_effect=inspect):
            _, chronology = replay.walk(rows, excluded="held")
        self.assertTrue(any(target == "funded_win" and indices for _, target, indices in checked))
        self.assertFalse(any(2 in indices for review, _, indices in checked if review == pd.Timestamp("2026-01-05")))
        self.assertTrue(all(record["fit_boundary"] < record["first_forecast"] for record in chronology))

    def test_extension_needs_no_labels_from_its_own_calendar(self):
        offered = replay.anchor(pd.DataFrame({"signal_at": [pd.Timestamp("2026-01-08")],
            "cohort": "extension", "verdict": "SHORT", "disagreement": False, "market_regime": "down",
            "price_up_probability": .28, "price_down_probability": .62, "probability": .50}))
        history = offered.assign(signal_at=pd.Timestamp("2026-01-04"), complete_at=pd.Timestamp("2026-01-04T04:05"),
                                 price_sign=-1., direction_hit=True, funded_win=True, cohort="training")

        def inspect(prior, forecasts, probability, target, review, *, contextual):
            self.assertEqual(prior.cohort.tolist(), ["training"])
            return forecasts[probability], False

        with patch.object(replay, "calibrate", side_effect=inspect):
            forecasts, chronology = replay.walk(offered, history=history)
        self.assertEqual(chronology[0]["sources"], ["training"])
        self.assertEqual(forecasts[replay.CONTEXT].verdict.tolist(), ["SHORT"])


if __name__ == "__main__":
    unittest.main()
