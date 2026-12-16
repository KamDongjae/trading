import sqlite3
import unittest

import pandas as pd

import score_entry_binance_candle_raw_direction_policy as policy


def observations(months, profitable):
    rows = []
    for month in months:
        for index in range(6):
            selected = index < 4
            right = selected and profitable
            signal = pd.Timestamp(f"{month}-{index + 1:02d}T09:00:00")
            rows.append({"signal_at": signal.isoformat(), "complete_at": signal + pd.Timedelta(hours=4, minutes=5),
                         "price_sign": 1 if right else -1, "trial_net": 3. if right else -2., "fixed_net": -5. if right else 1.,
                         "probability": .62 + index / 1000 if selected else .54, "fixed_score": .66 - index / 100,
                         "verdict": "LONG", "fixed_side": "SHORT"})
    return rows


class PaperRawDirectionPolicyTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(policy.SCHEMA)

    def test_cutoff_requires_separate_future_settlements_and_is_sealed_before_use(self):
        training = observations(("2026-01", "2026-02", "2026-03"), True)
        regimes = {state: training if state in ("up", "down") else [] for state in policy.REGIMES}
        chosen = pd.Timestamp("2026-03-14T06:02:00")
        initial = policy.review(self.db, "rev", regimes, chosen)
        self.assertEqual(initial["by_regime"]["up"]["status"], "awaiting_confirmation")
        self.assertEqual(initial["by_regime"]["up"]["cut"], .55)
        self.assertEqual(initial["by_regime"]["range"]["status"], "awaiting_training")
        self.assertEqual(policy.review(self.db, "rev", {state: [] for state in regimes}, chosen + pd.Timedelta(hours=1)), initial)
        second = policy.review(self.db, "rev", regimes, chosen + pd.Timedelta(hours=6))
        self.assertEqual(second["by_regime"]["up"]["forward"]["admitted_clocks"], 0)
        self.assertFalse(policy.admission(self.db, "rev", chosen + pd.Timedelta(hours=8), "up", .9)["eligible"])

        months = ("2026-04", "2026-05", "2026-06")
        regimes["up"] = training + observations(months, True)
        regimes["down"] = training + observations(months, False)
        checked = pd.Timestamp("2026-06-10T12:02:00")
        confirmed = policy.review(self.db, "rev", regimes, checked)
        self.assertEqual(confirmed["by_regime"]["up"]["status"], "confirmed")
        self.assertEqual(confirmed["by_regime"]["up"]["forward"]["verified_clocks"], 12)
        self.assertEqual(confirmed["by_regime"]["down"]["status"], "confirmation_failed")
        self.assertFalse(policy.admission(self.db, "rev", checked, "up", .9)["eligible"])
        signal = checked + pd.Timedelta(minutes=1)
        self.assertTrue(policy.admission(self.db, "rev", signal, "up", .55)["eligible"])
        self.assertFalse(policy.admission(self.db, "rev", signal, "up", .549)["eligible"])
        self.assertFalse(policy.admission(self.db, "rev", signal, "down", .8)["eligible"])

    def test_missing_receipt_cannot_be_replaced_by_the_next_ranked_trade(self):
        rows = observations(("2026-04", "2026-05", "2026-06"), True)
        self.assertTrue(policy.proof(rows, .55)["passes"])
        rows[0]["trial_net"] = None
        report = policy.proof(rows, .55)
        compared = report["matched_trade_count_and_cost"]
        self.assertFalse(report["enough_evidence"])
        self.assertFalse(report["passes"])
        self.assertEqual(compared["missing_matched_funding_clocks_by_month"], {"2026-04": 1})
        self.assertEqual(compared["positions_per_arm"], 8)


if __name__ == "__main__":
    unittest.main()
