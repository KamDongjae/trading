from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

import score_entry_binance_operational_readback as audit


class OperationalReadbackTest(unittest.TestCase):
    def test_raw_short_is_inferred_only_when_filtered_verdict_differs(self):
        base = {"client_signal": "SHORT", "verdict_raw": "SHORT"}
        self.assertEqual(audit.path_classification("SHORT", {**base, "verdict": ""}), "raw_only")
        self.assertEqual(audit.path_classification("SHORT", {**base, "verdict": "SHORT"}), "both_agree")
        self.assertEqual(audit.path_classification("SHORT", {**base, "client_signal": "LONG"}), "unverified")

    def test_successful_close_is_excluded_from_open_receipts(self):
        row = {"exchange": "binance", "mode": "잔고내", "ticker": "ADA", "side": "short"}
        entries = audit.collect([
            {**row, "status": "submitted", "time": "2026-12-17 12:46:04", "message": "일반 명령 ID 100_200"},
            {**row, "status": "ok", "time": "2026-12-17 12:46:05", "message": "진입 가격 확인"},
            {**row, "status": "ok", "mode": "자동정리", "time": "2026-12-17 16:46:05", "message": "자동정리"},
        ], [{"cmd_id": "100_200", "status": "ok", "ts": "2026-12-17 12:46:04", "message": "진입 가격 확인"}],
           pd.Timestamp("2026-12-17 18:00:00"))
        self.assertEqual(len(entries), 1)
        self.assertTrue(bool(entries.server_result_linked.iloc[0]))
        self.assertTrue(bool(entries.regular_request.iloc[0]))
        self.assertEqual(entries.reference_time.iloc[0], pd.Timestamp("2026-12-17 12:46:04"))

    def test_search_uses_only_a_pre_request_slice_in_large_client_csv(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "entry.csv"
            with path.open("w", encoding="utf-8", newline="") as out:
                out.write("time,exchange,ticker,client_signal,decision\n")
                start = pd.Timestamp("2026-12-17 10:00:00")
                for number in range(6100):
                    time = start + pd.Timedelta(seconds=number)
                    out.write(f"{time},binance,ADA,SHORT,new_signal\n")
            stamp = pd.Timestamp("2026-12-17 11:20:16")
            rows = list(audit.read_diagnostic_window(path, stamp))
        self.assertEqual(len(rows), 16)
        self.assertEqual(rows[-1]["time"], "2026-12-17 11:20:16")
        self.assertEqual(rows[0]["time"], "2026-12-17 11:20:01")

    def test_client_join_keeps_confirmed_side_and_records_filtered_verdict_separately(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "auto_entry_diagnostics_PC_20261217.csv"
            path.write_text("time,exchange,ticker,verdict,verdict_raw,client_signal,decision,regime\n"
                            "2026-12-17 12:46:04,binance,ADA,WAIT,SHORT,SHORT,new_signal,하락장\n", encoding="utf-8")
            frame = pd.DataFrame({"ticker": ["ADA"], "verdict": ["SHORT"],
                                  "reference_time": [pd.Timestamp("2026-12-17 12:46:05")]})
            matched = audit.client_signals(frame, [Path(root)]).iloc[0]
        self.assertEqual(matched.verdict, "SHORT")
        self.assertEqual(matched.server_verdict, "WAIT")
        self.assertEqual(matched.gate_path, "raw_only")
        self.assertEqual(matched.market_regime, "down")

    def test_short_replay_counts_a_positive_signed_price_return_as_correct(self):
        rows = pd.DataFrame({"ticker": ["BTC"], "verdict": ["SHORT"],
                             "acknowledged_at": [pd.Timestamp("2026-12-17 12:46:05")]})

        def quote(books, signals, observed, **kwargs):
            fills = books["paper_acknowledgments"]
            self.assertEqual(fills.timestamp.iat[0], pd.Timestamp("2026-12-17 12:47:00"))
            return {"paper_acknowledgments": fills.assign(gross_long_pct=2., net_pct=.5)}, {}

        with patch.object(audit.rotation, "settle", side_effect=quote):
            replayed, coverage = audit.settle(rows, pd.Timestamp("2026-12-17 18:00:00"))
        self.assertTrue(bool(replayed.price_direction_correct.iat[0]))
        self.assertEqual(coverage["matured"], 1)

    def test_nonoverlapping_replay_reserves_the_first_trade_before_checking_its_outcome(self):
        times = pd.to_datetime(["2026-12-17 09:00:00", "2026-12-17 12:00:00", "2026-12-17 13:00:00"])
        rows = pd.DataFrame({"ticker": ["BTC", "ETH", "BTC"], "timestamp": times, "acknowledged_at": times,
                             "complete_at": times + pd.Timedelta(hours=4), "net_pct": [None, 2., -1.]})
        picked = audit.nonoverlapping(rows)
        self.assertEqual(picked.index.tolist(), [0, 2])
        self.assertTrue(pd.isna(picked.net_pct.iloc[0]))

    def test_leave_day_out_removes_the_corresponding_trades(self):
        rows = pd.DataFrame({"signal_at": pd.to_datetime(["2026-12-16", "2026-12-17", "2026-12-17"]),
                             "verdict": "SHORT", "p_up": .4, "exp4": -.6, "long_score": 50, "short_score": 70,
                             "price_direction_correct": [True, True, False], "net_pct": [3., 2., -1.]})
        result = audit.metrics(rows)
        self.assertEqual(result["paid_omitting_each_entry_day"]["2026-12-16"]["sum_net_pct"], 1.)
        self.assertEqual(result["paid_omitting_each_entry_day"]["2026-12-17"]["sum_net_pct"], 3.)
        self.assertEqual(result["paid_omitting_largest_trade"]["sum_net_pct"], 1.)


if __name__ == "__main__":
    unittest.main()
