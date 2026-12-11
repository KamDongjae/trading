"""Exercise the trailing comparison on sealed paper records and cached receipts."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_trailing_paper as trail


class FundedTrailingPaperTests(unittest.TestCase):
    def test_one_fresh_official_trade_is_quoted_once_and_uses_earlier_funding(self):
        clock = pd.Timestamp("2026-12-01 01:00")
        start = clock + pd.Timedelta(minutes=5)
        end = start + pd.Timedelta(hours=4)
        stop = trail.exit_forward.stop
        closes = np.full(240, 100.)
        closes[0] = stop.level_for_net(100., 3.5, -1.)
        closes[1] = stop.level_for_net(100., 2., -1.)
        openings = np.r_[100., closes[:-1]]
        tape = pd.DataFrame({"open": openings, "close": closes, "high": np.maximum(openings, closes),
                             "low": np.minimum(openings, closes), "volume": 1.})
        events = pd.DataFrame({"mark": [100., 100.], "rate": [0., .001]},
                              index=[clock - pd.Timedelta(hours=4), start + pd.Timedelta(hours=2)])
        row = {"id": 1, "contract": "TESTUSDT", "ticker": "TEST", "verdict": "SHORT", "regime": "down", "probability": .72,
               "signal_at": clock, "timestamp": start, "complete_at": end, "sealed_at": clock + pd.Timedelta(minutes=4),
               "settled_at": end + pd.Timedelta(minutes=1), "entry_price": 100., "exit_price": 100.,
               "net_pct": stop.net_at_price(100., 100., -1)}
        old = {**row, "id": 2, "signal_at": clock - pd.Timedelta(hours=2), "sealed_at": clock - pd.Timedelta(hours=2)}
        books = {"official": pd.DataFrame([old, row]), "paired_observation": pd.DataFrame([row])}
        statuses = {name: {"status": "passed"} for name in books}
        payments = {("TESTUSDT", clock.isoformat(), end.isoformat()): (events, None)}
        config = {"registered_at_kst": "2026-12-01T00:00:00", "latest_calibration_exit_kst": "2026-11-29T00:00:00",
                  "short_cuts": {name: .6 for name in trail.funding.audit.REGIMES}, "recipe": trail.POLICY,
                  "raw_win_floor": trail.TARGET, "hold_minutes": 240, "entry_delay_minutes": 5,
                  "fee_per_side": stop.FEE, "slippage_per_side": stop.SLIP}
        config["revision"] = trail.signature(config)
        with TemporaryDirectory() as folder, closing(sqlite3.connect(":memory:")) as db:
            path = Path(folder) / "trial.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            fetch = Mock(return_value=tape)
            observed = end + pd.Timedelta(minutes=3)
            review = trail.review(db, books, statuses, payments, observed, path=path, fetch=fetch)
            self.assertEqual(review, trail.review(db, books, statuses, payments, observed, path=path, fetch=fetch))
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(db.execute("SELECT cohort FROM paper_short_trailing_exit").fetchone(), ("official",))
        self.assertEqual(review["sealed_short_signals"], 1)
        self.assertEqual(review["fixed"]["n"], review["trailing"]["n"])
        self.assertLess(review["fixed"]["sum_net_pct"], 0.)
        self.assertAlmostEqual(review["trailing"]["sum_net_pct"], 1.5)
        self.assertFalse(review["passes_forward_validation"])


if __name__ == "__main__":
    unittest.main()
