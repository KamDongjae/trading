import unittest

import pandas as pd

import score_entry_binance_candle_wide_horizon_vintage as vintage


class WideHorizonVintageTest(unittest.TestCase):
    def test_earlier_clock_uses_its_registered_score_without_inspecting_payout(self):
        signal = pd.Timestamp("2025-01-21T04:00:00")
        rows = pd.DataFrame({"signal_at": [signal, signal], "probability": [.79, .66],
                             "contract": ["AAAUSDT", "BBBUSDT"], "net_pct": [-7., 10.]})
        leaders = vintage.earlier_nominees(rows)
        self.assertEqual(leaders.contract.tolist(), ["AAAUSDT"])

    def test_agreement_uses_conservative_profit_score_and_blocks_disagreement(self):
        rows = pd.DataFrame({"price_sign": [1., -1.], "long_net_pct": [2., -5.], "short_net_pct": [-4., 3.]})
        older = pd.DataFrame({"up": [.85, .90], "down": [.10, .06], "long_net_win": [.66, .70], "short_net_win": [.05, .03]})
        current = pd.DataFrame({"up": [.70, .08], "down": [.25, .81], "long_net_win": [.57, .04], "short_net_win": [.12, .71]})
        result = vintage.pairs(rows, older, current)
        agreement = result[vintage.AGREEMENT]
        self.assertEqual(agreement.passes_loss_gate.tolist(), [True, False])
        self.assertAlmostEqual(agreement.probability.iat[0], .57)
        self.assertTrue(agreement.verdict.eq(agreement.signed_strength.ge(0.).map({True: "LONG", False: "SHORT"})).all())


if __name__ == "__main__":
    unittest.main()
