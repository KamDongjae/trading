import unittest

import pandas as pd

import score_entry_binance_candle_market_rank_transfer as replay


class MarketRankTransferTest(unittest.TestCase):
    def book(self):
        clocks = pd.date_range("2026-01-01", periods=28, freq="6h")
        return pd.DataFrame({"signal_at": clocks, "complete_at": clocks + pd.Timedelta(hours=4),
                             "cohort": ["training"] * 15 + ["held"] * 13,
                             "market_regime": "range", "verdict": "SHORT", "probability": .60})

    def rate(self, rows, excluded=None):
        forecasts, notes = replay.ranks(rows, {replay.lead.RAW: rows}, excluded=excluded)
        return forecasts[replay.lead.RAW], notes

    def test_held_calendar_has_no_effect_on_strict_prior_rank(self):
        original = self.book()
        mutated = original.copy()
        mutated.loc[15:26, "probability"] = .90
        fixed, notes = self.rate(original, "held")
        changed, _ = self.rate(mutated, "held")
        self.assertEqual(fixed.entry_grade.iloc[-1], changed.entry_grade.iloc[-1])
        self.assertEqual(notes[-1]["reference_calendars"], ["training"])
        operational, _ = self.rate(mutated)
        self.assertNotEqual(fixed.entry_grade.iloc[-1], operational.entry_grade.iloc[-1])

    def test_receipt_at_review_boundary_is_excluded(self):
        rows = self.book()
        index = len(rows) - 1
        previous_review = rows.at[index - 1, "signal_at"]
        rows.at[index - 2, "complete_at"] = previous_review - replay.PARENT.policy.READY_LAG
        rated, notes = self.rate(rows)
        self.assertEqual(rated.review_at.iloc[-1], previous_review)
        self.assertEqual(notes[-1]["reference_clocks"], index - 2)
        self.assertLess(pd.Timestamp(notes[-1]["most_recent_prior_receipt_kst"]), previous_review)


if __name__ == "__main__":
    unittest.main()
