import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import score_entry_binance_candle_consensus_error as replay


class ConsensusErrorTest(unittest.TestCase):
    def fixture(self):
        clock = pd.Series(pd.date_range("2025-01-01", periods=64, freq="6h"))
        return pd.DataFrame({
            "signal_at": clock, "timestamp": clock + pd.Timedelta(minutes=5), "complete_at": clock + pd.Timedelta(hours=4),
            "cohort": "reference", "market_regime": "range", "verdict": "LONG", "probability": .56,
            "price_up_probability": .65, "price_down_probability": .32, "signed_strength": .33,
            "original_up_nonflat": .65 / .97, "original_flat": .03, "unanimous_original": True,
            "hourly_delta": .1, "minute_delta": .2, "btc_impulse": -.25, "alt_impulse": .05,
            "price_sign": np.tile([1., -1.], 32),
        })

    def test_untrained_candidate_uses_original_side_and_score(self):
        rows = self.fixture()
        with patch.object(replay.CONFIDENCE, "conditional_costs") as cost_model:
            arms, report = replay.estimate(rows.iloc[:6], rows.iloc[6:8], None)
        cost_model.assert_not_called()
        self.assertFalse(report["fit_stack"])
        for arm in arms.values():
            pd.testing.assert_series_equal(arm.probability, rows.probability.iloc[6:8])
            pd.testing.assert_series_equal(arm.signed_strength, rows.signed_strength.iloc[6:8])

    def test_shared_error_correction_applies_only_when_all_input_models_agree(self):
        earlier = self.fixture()
        offered = earlier.iloc[:2].copy()
        offered.loc[1, "unanimous_original"] = False

        def coefficients(design, *args):
            if design.shape[1] == replay.design(earlier).shape[1]:
                return np.zeros(design.shape[1])
            return np.full(design.shape[1], .1)

        clearance = {side: pd.Series(.9, index=offered.index) for side in ("LONG", "SHORT")}
        with (
            patch.object(replay.direction, "fit_research_adjustment", side_effect=coefficients),
            patch.object(replay.CONFIDENCE, "conditional_costs", return_value=clearance),
        ):
            arms, report = replay.estimate(earlier, offered, None)
        self.assertTrue(report["fit_correction"])
        self.assertNotEqual(arms[replay.STACK].probability.iloc[0], arms[replay.CONTEXT].probability.iloc[0])
        self.assertEqual(arms[replay.STACK].probability.iloc[1], arms[replay.CONTEXT].probability.iloc[1])

    def test_strict_weekly_fit_excludes_held_calendar_and_unmatured_receipts(self):
        rows = self.fixture()
        rows.loc[rows.index % 2 == 0, "cohort"] = "held"
        rows.loc[19, "complete_at"] = pd.Timestamp("2025-01-06") - replay.PARENT.policy.READY_LAG

        def record(prior, offered, _costs):
            self.assertTrue(prior.cohort.ne("held").all())
            cutoff = (offered.signal_at.min() - pd.Timedelta(nanoseconds=1)).to_period("W-SUN").start_time
            self.assertTrue((prior.complete_at + replay.PARENT.policy.READY_LAG < cutoff).all())
            return {replay.STACK: offered, replay.CONTEXT: offered}, {"prior": len(prior)}

        with patch.object(replay, "estimate", side_effect=record):
            _, chronology = replay.forecast(rows, None, excluded="held")
        self.assertTrue(any(row["prior"] > 0 for row in chronology))
        self.assertTrue(all("held" not in row["sources"] for row in chronology))


if __name__ == "__main__":
    unittest.main()
