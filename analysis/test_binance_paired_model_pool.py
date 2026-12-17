import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import score_entry_binance_candle_paired_model_pool as pool


class PairedModelPoolTest(unittest.TestCase):
    def test_complementary_prediction_errors_can_beat_each_of_two_heads(self):
        review = pd.Timestamp("2026-06-01")
        rows = pd.DataFrame({"registered": np.tile([.9, .6, .3, .0], 20),
                             "hourly": np.tile([.3, 1., .0, .6], 20),
                             "delayed_minute": .5, "price_sign": np.tile([1., 1., -1., -1.], 20),
                             "complete_at": review - pd.Timedelta(days=1)})
        weights, trained = pool.mixture_weights(rows, review, pool.FLAT_WEIGHTS, pool.MIN_FIT)
        self.assertTrue(trained)
        self.assertAlmostEqual(weights.sum(), 1.)
        forecast = rows[list(pool.HEADS)].to_numpy() @ weights
        actual = rows.price_sign.gt(0.).to_numpy()
        self.assertLess(np.square(forecast - actual).mean(), min(np.square(rows[head] - actual).mean() for head in pool.HEADS))

    def test_context_fit_excludes_held_calendar_and_receipt_at_boundary(self):
        clock = pd.Series(pd.date_range("2026-01-01", periods=24, freq="1D"))
        rows = pd.DataFrame({"signal_at": clock, "complete_at": clock + pd.Timedelta(hours=4),
                             "price_sign": np.tile([1., -1., 1., -1.], 6),
                             "cohort": np.tile(["primary_2026", "other_calendars"], 12),
                             "market_regime": "range", "disagreement": True})
        rows.loc[1, "complete_at"] = pd.Timestamp("2026-01-05") - pool.PARENT.policy.READY_LAG
        histories = []

        def inspect(prior, review, anchor, minimum):
            self.assertTrue(prior.cohort.eq("other_calendars").all())
            self.assertTrue((prior.complete_at + pool.PARENT.policy.READY_LAG < review).all())
            histories.append((review, list(prior.index)))
            return anchor, False

        with patch.object(pool, "mixture_weights", side_effect=inspect):
            _, _, chronology = pool.fit_weights(rows, excluded="primary_2026")
        self.assertTrue(any(len(indices) > 0 for _, indices in histories))
        self.assertFalse(any(1 in indices for review, indices in histories if review == pd.Timestamp("2026-01-05")))
        self.assertTrue(all(item["fit_boundary"] < item["first_forecast"] for item in chronology))

    def test_funded_score_follows_the_selected_price_side(self):
        rows = pd.DataFrame({"original_flat": [.05, .05]})
        hurdle = {"LONG": pd.Series([.7, .95]), "SHORT": pd.Series([.95, .65])}
        result = pool.rate(rows, pd.Series([.6, .4]), hurdle)
        self.assertEqual(result.verdict.tolist(), ["LONG", "SHORT"])
        np.testing.assert_allclose(result.signed_strength, [.19, -.19])
        np.testing.assert_allclose(result.probability, [.57 * .7, .57 * .65])


if __name__ == "__main__":
    unittest.main()
