import unittest
from unittest.mock import patch

import pandas as pd

import score_entry_binance_candle_cross_section_paper as paper


class ScoreOrderTests(unittest.TestCase):
    def test_each_direction_keeps_its_own_order_and_reports_inversions(self):
        clocks, snapshots, exact = [], {}, {}
        for month in range(1, 4):
            for i, score in enumerate((.61, .61, .75, .75), start=1):
                start = pd.Timestamp(2026, month, i)
                key = start.isoformat()
                clocks.append({"signal_at": key, "market_regime": "up", "fill_at": key,
                               "complete_at": (start + pd.Timedelta(hours=4)).isoformat()})
                snapshots[key] = [{"contract": side, "verdict": side, "probability": score}
                                  for side in ("LONG", "SHORT")]
                cash = 2. if score > .7 else -1.
                exact[key, "LONG"] = {"all_in_net_pct": cash}
                exact[key, "SHORT"] = {"all_in_net_pct": -cash}
        with patch.object(paper, "MIN_SCORE_BAND_RECEIPTS", 2):
            report = paper.within_side_score_order(clocks, snapshots, exact, set(snapshots), "probability")
        up = report["by_regime_and_side"]["up"]
        self.assertEqual(up["LONG"]["status"], "supported")
        self.assertEqual(up["SHORT"]["status"], "inverted")
        self.assertEqual(up["SHORT"]["observed_inversions"], [{
            "lower_band": 60, "higher_band": 70, "win_rate_delta_pp": -100., "mean_net_delta_pp": -3.}])
        self.assertEqual(report["by_regime_and_side"]["down"]["LONG"]["status"], "insufficient_data")

    def test_missing_receipt_does_not_backfill_overlapping_clock(self):
        start = pd.Timestamp("2026-02-01")
        times = [start + pd.Timedelta(hours=i) for i in (0, 1, 4)]
        clocks = [{"signal_at": t.isoformat(), "market_regime": "down", "fill_at": t.isoformat(),
                   "complete_at": (t + pd.Timedelta(hours=4)).isoformat()} for t in times]
        snapshots = {t.isoformat(): [{"contract": "XUSDT", "verdict": "SHORT", "funded_score": .6}]
                     for t in times}
        exact = {(t.isoformat(), "XUSDT"): {"all_in_net_pct": 5.} for t in times[1:]}
        report = paper.within_side_score_order(clocks, snapshots, exact, set(snapshots), "funded_score")
        down = report["by_regime_and_side"]["down"]["SHORT"]
        self.assertEqual((down["reserved"], down["settled"], down["missing_receipts"]), (2, 1, 1))
        self.assertEqual(down["status"], "insufficient_data")


if __name__ == "__main__":
    unittest.main()
