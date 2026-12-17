import unittest
from unittest.mock import patch

import pandas as pd

import score_entry_binance_candle_pool_down_short_followup as replay


class DownShortFollowupTest(unittest.TestCase):
    def test_catalog_is_taken_from_the_commit_before_the_original_forecast(self):
        raw = b'{"PNUTUSDT":{"coin":"PNUT"}}'
        with patch.object(replay.subprocess, "check_output", side_effect=["abc123\n", raw]) as git:
            catalog, proof = replay.historical_catalog("2026-12-17T05:51:37")
        self.assertIn("PNUTUSDT", catalog)
        self.assertEqual(proof["catalog_commit"], "abc123")
        self.assertEqual(proof["catalog_sha256"], replay.sha256(raw).hexdigest())
        self.assertIn("--before=2026-12-17T05:51:37+09:00", git.call_args_list[0].args[0])
        self.assertEqual(git.call_args_list[1].args[0][-1], "abc123:history_binance/_symbols.json")

    def test_reservation_prunes_old_holds_and_preserves_strict_source(self):
        start = replay.START + pd.Timedelta(hours=1)
        clocks = pd.date_range(start, periods=30, freq="h")
        market = pd.DataFrame({"market_state": "down"}, index=clocks)
        entry = clocks + replay.STUDY.ROTATION.ENTRY
        settled = pd.DataFrame({"signal_at": clocks, "timestamp": entry,
                                "complete_at": entry + replay.STUDY.ROTATION.HOLD})
        original = settled.iloc[[0, 10]][replay.REF.WINDOW]
        previous = settled.iloc[[16, 22]]
        used = pd.concat([original, previous[replay.REF.WINDOW]], ignore_index=True)
        chosen, inventory = replay.reserve(market, original, used, [previous], clocks[-1])
        strict = chosen.loc[chosen.cohort.eq(replay.UNUSED)]
        self.assertFalse(strict.empty)
        self.assertEqual(len(replay.PICK.without_overlap(strict, used)), len(strict))
        self.assertEqual(len(replay.PICK.without_overlap(chosen, original)), len(chosen))
        self.assertFalse(chosen.timestamp.shift(-1).lt(chosen.complete_at).any())
        self.assertTrue((chosen.complete_at + replay.PARENT.policy.READY_LAG).lt(clocks[-1]).all())
        self.assertEqual(sum(inventory["reserved_by_source"].values()), len(chosen))


if __name__ == "__main__":
    unittest.main()
