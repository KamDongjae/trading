import unittest

import pandas as pd

import score_entry_binance_operational_filter_replay as replay


class OperationalFilterReplayTest(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({
            "timestamp": pd.to_datetime(["2026-12-06T00:01:00"] * 3 + ["2026-12-06T00:05:30"]),
            "ticker": ["ADA", "BTC", "ETH", "SOL"],
            "verdict_before_filter": ["SHORT", "SHORT", "LONG", "LONG"],
            "verdict": ["", "SHORT", "LONG", "LONG"], "long_model_profile": "v3",
            "long_score": [42., 43., 65., 95.], "short_score": [90., 80., 40., 37.],
            "p_up": [.49, .40, .61, .64], "exp4": [.3, -.7, .2, .4],
            "p_up_krw": None, "exp4_krw": None, "listing_days": 1000,
        })

    def test_same_raw_leader_filter_is_separate_from_reranking(self):
        tape = self.fixture()
        market = pd.DataFrame({"market_state": "down"}, index=[pd.Timestamp("2026-12-06T00:00:00")])
        rated, clocks = replay.fixed_grid(tape, market, pd.Timestamp("2026-12-06T12:00:00"))
        self.assertEqual(clocks, 1)
        self.assertEqual(rated[replay.RAW].ticker.tolist(), ["ADA"])
        self.assertEqual(rated[replay.SECOND].ticker.tolist(), ["BTC"])
        self.assertEqual(rated[replay.FILTERED].ticker.tolist(), ["BTC"])
        self.assertEqual(rated[replay.ALIGNED].ticker.tolist(), ["BTC"])
        self.assertTrue(rated[replay.UNCHANGED].empty)
        self.assertEqual(rated[replay.RAW].timestamp.iat[0], pd.Timestamp("2026-12-06T00:05:00"))

    def test_decision_regime_remains_at_snapshot_when_entry_crosses_hour(self):
        tape = self.fixture().iloc[[0]].assign(timestamp=pd.Timestamp("2026-12-06T00:57:00"))
        selected = pd.DataFrame({"snapshot_at": tape.timestamp, "signal_at": tape.timestamp,
                                 "timestamp": pd.Timestamp("2026-12-06T01:02:00")})
        market = pd.DataFrame({"market_state": ["down", "up"]},
                              index=pd.to_datetime(["2026-12-06T00:00:00", "2026-12-06T01:00:00"]))
        offers = replay.attach_timing(tape, selected, market, "server_edge")
        self.assertEqual(offers.market_regime.tolist(), ["down"])

    def test_capacity_uses_equal_total_allocation_on_the_same_settled_clocks(self):
        clock = pd.Timestamp("2026-12-06T00:00:00")
        raw = pd.DataFrame({"signal_at": [clock, clock + pd.Timedelta(hours=4)], "net_pct": [4., -8.]})
        second = pd.DataFrame({"signal_at": [clock, clock + pd.Timedelta(hours=4)], "net_pct": [-2., None]})
        result = replay.capacity({replay.RAW: raw, replay.SECOND: second})
        self.assertEqual(result["matched_4h_slots"], 1)
        self.assertEqual(result["two_picks_at_same_total_allocation"]["sum_net_pct"], 1.)
        self.assertEqual(result["equal_allocation_difference_pct_points"], -3.)

    def test_an_empty_filtered_arm_is_reported_as_no_verified_trades(self):
        tape = self.fixture()
        market = pd.DataFrame({"market_state": "down"}, index=[pd.Timestamp("2026-12-06T00:00:00")])
        rated, _ = replay.fixed_grid(tape, market, pd.Timestamp("2026-12-06T12:00:00"))
        quotes = {name: rows.assign(net_pct=1., gross_long_pct=2., contract=rows.ticker + "USDT")
                  for name, rows in rated.items()}
        result = replay.summarize(quotes, replay.RAW)
        self.assertEqual(result[replay.UNCHANGED]["all"]["paid"]["n"], 0)
        self.assertFalse(result[replay.UNCHANGED]["same_trade_count"]["passes"])
        self.assertEqual(result[replay.FILTERED]["identical_clock_and_side"]["different_ticker"], 1)


if __name__ == "__main__":
    unittest.main()
