import unittest
from unittest.mock import patch

import pandas as pd

import score_entry_binance_candle_wide_consensus_contracts as replay


class WideConsensusContractsTest(unittest.TestCase):
    def test_replaces_only_same_side_alternatives_with_the_required_score_gain(self):
        columns = ["signal_at", "contract", "verdict", "probability", "older_verdict", "consensus_score", "short_rank", "long_rank"]
        controls = pd.DataFrame([
            ("2026-01-01T03:00", "OLD1", "SHORT", .56, "SHORT", .55, 1, 6),
            ("2026-01-02T03:00", "OLD2", "SHORT", .58, "SHORT", .55, 1, 6),
        ], columns=columns)
        alternatives = pd.DataFrame([
            ("2026-01-01T03:00", "SINGLE", "SHORT", .63, "LONG", .48, 2, 8),
            ("2026-01-01T03:00", "SHARED", "SHORT", .61, "SHORT", .59, 3, 7),
            ("2026-01-01T03:00", "FIFTH", "SHORT", .70, "SHORT", .65, 5, 2),
            ("2026-01-02T03:00", "OTHER_SIDE", "LONG", .71, "LONG", .62, 2, 1),
            ("2026-01-02T03:00", "SMALL_GAIN", "SHORT", .588, "SHORT", .581, 3, 1),
        ], columns=columns)
        choices = replay.choose(controls, pd.concat([controls, alternatives], ignore_index=True))
        self.assertEqual(choices[replay.FIXED].contract.tolist(), ["OLD1", "OLD2"])
        self.assertEqual(choices[replay.NEWER].contract.tolist(), ["SINGLE", "OLD2"])
        self.assertEqual(choices[replay.BOTH].contract.tolist(), ["SHARED", "OLD2"])
        self.assertEqual(choices[replay.BOTH].verdict.tolist(), ["SHORT", "SHORT"])

    def test_direction_ceiling_distinguishes_an_unprofitable_move_from_wrong_side(self):
        fixed = pd.DataFrame({"verdict": ["LONG", "SHORT", "SHORT"], "net_pct": [2., -2., -1.],
                              "long_net_pct": [2., 1.5, -1.], "short_net_pct": [-4., -2., -1.]})
        alternate = fixed.copy()
        alternate.loc[2, "long_net_pct"] = 3.
        outcome = replay.direction_ceiling(fixed, {replay.FIXED: fixed, replay.BOTH: alternate})
        self.assertEqual(outcome["original_contract_either_side"]["maximum_paid_wins_using_any_priced_choice"], 2)
        self.assertEqual(outcome["priced_contracts_either_side"]["maximum_paid_wins_using_any_priced_choice"], 3)

    def test_adaptive_replay_uses_the_original_contracts_price_sign_after_a_replacement(self):
        clock = pd.Timestamp("2026-08-01T11:00")
        base = pd.DataFrame({"signal_at": [clock], "timestamp": [clock + pd.Timedelta(minutes=5)],
                             "complete_at": [clock + pd.Timedelta(hours=4, minutes=5)],
                             "market_regime": ["down"], "verdict": ["SHORT"], "contract": ["ORIGINAL"], "probability": [.56],
                             "price_sign": [1.], "net_pct": [-2.]}).set_index("signal_at", drop=False)
        replaced = base.assign(contract="CANDIDATE", price_sign=-1., net_pct=2., probability=.60)
        walk = replay.WIDE.replay.archive.PARENT.walk
        with patch.object(walk, "observe") as observe:
            replay.adaptive_replay({replay.FIXED: base, replay.NEWER: replaced, replay.BOTH: base})
        frames, cohort = observe.call_args.args
        row = frames[replay.NEWER]["all", "down", "SHORT"][0]
        self.assertEqual(cohort, "second_half")
        self.assertEqual(row["price_sign"], -1.)
        self.assertEqual(row["fixed_price_sign"], 1)


if __name__ == "__main__":
    unittest.main()
