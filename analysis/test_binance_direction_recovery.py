import unittest

import pandas as pd

from score_entry_binance_candle_direction_recovery import recovery_bound, sequential_switch


def payouts(values, directions=None):
    return pd.DataFrame({"net_pct": values, "direction_hit": directions if directions is not None else True})


class DirectionRecoveryTest(unittest.TestCase):
    def test_profit_and_wins_must_both_benefit_from_the_same_changes(self):
        fixed = payouts([1., 1., -2., -5.])
        opposite = payouts([-2., -2., 1., 1.])
        result = recovery_bound(fixed, opposite)
        self.assertEqual(result["additional_wins_required"], 1)
        self.assertEqual(result["minimum_profitable_reversals_for_55_and_positive_net"], 1)
        self.assertEqual(result["net_if_all_profitable_direction_repairs_pct"], 4.)

    def test_exact_fifty_five_percent_count_does_not_round_up(self):
        fixed = payouts([1.] * 55 + [-.5] * 45)
        opposite = payouts([-.5] * 55 + [1.] * 45)
        result = recovery_bound(fixed, opposite)
        self.assertEqual(result["wins_required"], 55)
        self.assertEqual(result["minimum_profitable_reversals_for_55_and_positive_net"], 0)

    def test_funded_profit_in_the_wrong_direction_is_not_a_direction_repair(self):
        fixed = payouts([1., -4., -4.])
        opposite = payouts([-2., 5., -1.], [False, False, True])
        result = recovery_bound(fixed, opposite)
        self.assertEqual(result["correctable_price_losses"], 0)
        self.assertEqual(result["both_paid_directions_nonpositive"], 1)
        self.assertIsNone(result["minimum_profitable_reversals_for_55_and_positive_net"])

    def test_switch_requires_later_confirmation_and_keeps_probabilities_aligned(self):
        months = pd.date_range("2026-01-01", periods=8, freq="MS")
        clocks = pd.Series([month + pd.Timedelta(days=day, hours=9) for month in months for day in (0, 5, 10, 15)])
        rows = pd.DataFrame({"signal_at": clocks, "complete_at": clocks + pd.Timedelta(hours=4, minutes=5),
                             "block_start": clocks.dt.to_period("M").dt.start_time,
                             "market_regime": "range", "verdict": "LONG", "cohort": "reference",
                             "contract": "TESTUSDT", "net_pct": -2., "direction_hit": False})
        reversed_rows = rows.assign(verdict="SHORT", net_pct=1., direction_hit=True)
        result = sequential_switch(rows, reversed_rows)
        waiting, confirmed = result["transitions"][:2]
        self.assertEqual(waiting["stage"], "awaiting_confirmation")
        self.assertEqual(confirmed["stage"], "confirmed")
        first = result["actions"][0]
        self.assertLess(waiting["review_at_kst"], confirmed["review_at_kst"])
        self.assertLess(first["latest_confirmation_receipt_kst"], first["review_at_kst"])
        self.assertLess(first["review_at_kst"], first["signal_at"])
        self.assertGreaterEqual(first["review_at_kst"], confirmed["review_at_kst"])
        self.assertEqual(first["side"], "SHORT")
        self.assertEqual(first["funded_score"], first["physical_side_probability"])


if __name__ == "__main__":
    unittest.main()
