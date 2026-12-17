from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import score_entry_binance_candle_target_horizon_replay as replay


class TargetHorizonReplayTest(unittest.TestCase):
    def test_feature_clock_requires_the_bar_to_have_closed(self):
        start = pd.Timestamp("2025-08-01")
        hours = pd.date_range(start, periods=31, freq="h")
        price = np.arange(len(hours), dtype=float) + 100.
        bars = pd.DataFrame({"ts_kst": hours, "open": price, "high": price, "low": price,
                             "close": price, "volume": 1.})
        with TemporaryDirectory() as temp:
            path = Path(temp) / "binance_TEST_1h.csv"
            bars.to_csv(path, index=False)
            features, marks, _ = replay.bar_inputs(path)
        self.assertNotIn(start, features.index)
        stamp = start + pd.Timedelta(hours=5)
        self.assertAlmostEqual(features.at[stamp, "r4"], 4.)
        self.assertEqual(marks.loc[stamp, ["moves4", "moves24"]].tolist(), [1., 1.])
        self.assertTrue(np.isnan(marks.at[start + pd.Timedelta(hours=8), "moves24"]))

    def test_longest_outcome_must_be_settled_strictly_before_fit(self):
        boundary = pd.Timestamp("2025-10-01")
        by_hour = pd.Series([boundary - 2 * pd.Timedelta(days=1), boundary - pd.Timedelta(hours=24)])
        known = pd.DataFrame({"feature_at": by_hour, "complete_at": by_hour + pd.Timedelta(hours=4),
                              "price_sign": [1., -1.], "moves4": [1., -1.], "moves24": [1., -1.],
                              "long_net_pct": [2., -3.], "short_net_pct": [-4., 1.]})
        with patch.object(replay, "scale", side_effect=RuntimeError("checked")) as check:
            with self.assertRaisesRegex(RuntimeError, "checked"):
                replay.fit(known, boundary)
        self.assertEqual(check.call_args.args[0].index.tolist(), [0])


if __name__ == "__main__":
    unittest.main()
