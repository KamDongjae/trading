"""Check weekly omissions in the funded paper calendar comparison."""
import unittest

import pandas as pd

from score_entry_binance_candle_funding_paper_costs import forward_calendar_evidence, paper_position_sample


WEEKS = pd.date_range("2026-11-02", periods=3, freq="7D")


def positions(returns):
    return pd.DataFrame([(week, net) for week, batch in zip(WEEKS, returns, strict=True) for net in batch],
                        columns=["week", "net_pct"])


class FundedDirectionGateTests(unittest.TestCase):
    def test_added_positions_pass_but_the_whole_candidate_fails_without_its_best_week(self):
        before = positions([[2.] * 12, [-1.5] * 4, [-1.5] * 4])
        added = positions([[1.] * 4] * 3)
        after = pd.concat([before, added], ignore_index=True)

        delta, omitted, passed = forward_calendar_evidence(before, after, added, complete=True, displaced=0)

        self.assertEqual(delta, 12.)
        self.assertTrue(all(week["added_only"]["meets_55_and_positive_net_in_this_sample"] for week in omitted.values()))
        self.assertTrue(all(week["net_delta_vs_official_pct"] > 0. for week in omitted.values()))
        full = omitted[WEEKS[0].isoformat()]["whole_candidate"]
        self.assertEqual(full["win_pct"], 50.)
        self.assertEqual(full["sum_net_pct"], -4.)
        self.assertFalse(passed)

    def test_stable_whole_candidate_still_requires_exact_evidence_and_no_displacement(self):
        before = positions([[2.] * 12, [-.5] * 2, [-.5] * 2])
        added = positions([[1.] * 4] * 3)
        after = pd.concat([before, added], ignore_index=True)

        self.assertTrue(forward_calendar_evidence(before, after, added, complete=True, displaced=0)[2])
        self.assertFalse(forward_calendar_evidence(before, after, added, complete=True, displaced=1)[2])
        self.assertEqual(forward_calendar_evidence(before, after, added, complete=False, displaced=0), (None, {}, False))


class FundedPositionSampleTests(unittest.TestCase):
    def test_an_overdue_position_blocks_a_passing_sample_but_an_open_one_does_not(self):
        observed = pd.Timestamp("2026-12-04T12:00:00")
        rows = []
        for month in pd.date_range("2026-09-01", periods=3, freq="MS"):
            for day, net in enumerate([2., 2., 2., 2., -1., -1.]):
                close = month + pd.Timedelta(days=day, hours=4)
                rows.append({"month": month, "complete_at": close, "settled_at": close + pd.Timedelta(minutes=1),
                             "price_net_pct": net, "net_pct": net, "funding_pct": 0.})
        rows.append({"month": observed.to_period("M").start_time, "complete_at": observed + pd.Timedelta(minutes=5)})
        book = pd.DataFrame(rows)

        open_position = paper_position_sample(book, observed, True)
        self.assertEqual(open_position["awaiting_four_hour_close"], 1)
        self.assertTrue(open_position["passes_55_and_positive_net_with_funding"])

        overdue = paper_position_sample(book, observed + pd.Timedelta(minutes=5), True)
        self.assertEqual(overdue["due_without_price_settlement"], 1)
        self.assertEqual(overdue["with_funding"]["n"], 18)
        self.assertFalse(overdue["passes_55_and_positive_net_with_funding"])

        last = book.index[-1]
        book.loc[last, "complete_at"] = observed - pd.Timedelta(minutes=1)
        book.loc[last, "settled_at"] = observed
        book.loc[last, "price_net_pct"] = 1.
        missing_funding = paper_position_sample(book, observed, True)
        self.assertEqual(missing_funding["due_without_price_settlement"], 0)
        self.assertEqual(missing_funding["awaiting_funding_verification"], 1)
        self.assertFalse(missing_funding["passes_55_and_positive_net_with_funding"])


if __name__ == "__main__":
    unittest.main()
