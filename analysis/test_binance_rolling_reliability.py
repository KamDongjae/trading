"""Regression checks for the Binance six-hour reliability replay."""

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

import score_entry_binance_candle_rolling_score_reliability as study


def fixtures():
    clocks = pd.date_range("2026-01-01", periods=10, freq="6h")
    return pd.DataFrame({"signal_at": clocks, "timestamp": clocks + pd.Timedelta(minutes=5),
                         "complete_at": clocks + pd.Timedelta(hours=4, minutes=5), "market_regime": "range",
                         "calibration_calendar": ["p", "q"] * 5, "conditional_price_up": .62, "long_clearance": .83,
                         "short_clearance": .78, "original_flat": .02, "price_sign": [1., -1.] * 5,
                         "long_net_pct": [2., -3.] * 5, "short_net_pct": [-3., 2.] * 5})


class RollingReliabilityTest(unittest.TestCase):
    def test_strict_transfer_ignores_its_own_calendar_but_operational_can_learn(self):
        rows = fixtures()
        baseline, audits = study.mature_tape(rows.iloc[:0], rows, strict=True)
        altered = rows.copy()
        target = altered.calibration_calendar.eq("p")
        altered.loc[target, ["price_sign", "long_net_pct", "short_net_pct"]] = (-1., -4., 2.)
        replay, _ = study.mature_tape(rows.iloc[:0], altered, strict=True)
        for stage in (study.POOLED, study.LOCAL):
            fields = ["probability", "price_up_probability"]
            assert_frame_equal(baseline[stage].loc[target, fields], replay[stage].loc[target, fields])
        for item in audits:
            self.assertNotIn(item["test_calendar"], item["source_calendars"])
            if item["last_receipt_at_kst"] is not None:
                self.assertLess(item["last_receipt_at_kst"], item["review_at_kst"])
        operation, _ = study.mature_tape(rows.iloc[:0], rows, strict=False)
        operation_changed, _ = study.mature_tape(rows.iloc[:0], altered, strict=False)
        self.assertGreater(float((operation[study.LOCAL].probability - operation_changed[study.LOCAL].probability).abs().max()), 0.)

    def test_outcome_at_review_boundary_is_not_trainable_until_later(self):
        rows = fixtures().iloc[:4].copy()
        boundary = pd.Timestamp("2026-01-01T06:00:00")
        rows.loc[0, "complete_at"] = boundary - study.direction.STUDY.AUDIT.SETTLEMENT_LAG
        _, audit = study.mature_tape(rows.iloc[:0], rows, strict=False)
        at_boundary = next(row for row in audit if row["review_at_kst"] == boundary.isoformat())
        later = next(row for row in audit if row["review_at_kst"] == pd.Timestamp("2026-01-01T12:00:00").isoformat())
        self.assertEqual(at_boundary["eligible_receipts"], 0)
        self.assertGreaterEqual(later["eligible_receipts"], 1)


if __name__ == "__main__":
    unittest.main()
