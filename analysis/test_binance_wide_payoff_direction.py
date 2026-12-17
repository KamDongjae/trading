import unittest

import pandas as pd

import score_entry_binance_candle_wide_payoff_direction as replay


class WidePayoffDirectionTest(unittest.TestCase):
    def test_payoff_weight_keeps_clock_balance_and_caps_extreme_errors(self):
        rows = pd.DataFrame({"clock": [1, 1, 2], "move4": [0., -10., 1.], "net_LONG": [-1., -20., 1.],
                             "net_SHORT": [-1., 10., -1.], "ticker": ["AAA", "BBB", "AAA"]})
        weight, scale = replay.regret_weights(rows)
        self.assertAlmostEqual(weight.mean(), 1.)
        self.assertAlmostEqual(weight.iloc[1] / weight.iloc[0], 3.)
        self.assertLess(scale, 30.)

    def test_direction_reversal_uses_the_original_matching_side_cost_head(self):
        rows = pd.DataFrame({"price_sign": [-1., 1.], "long_net_pct": [-3., 2.], "short_net_pct": [1., -4.]})
        base = pd.DataFrame({"up": [.6, .6], "down": [.3, .3], "long_net_win": [.36, .36], "short_net_win": [.27, .27]})
        weighted = replay.forecast(rows, base, pd.Series([.20, .80]), (1., 0.))
        self.assertEqual(weighted.verdict.tolist(), ["SHORT", "LONG"])
        self.assertEqual(weighted.direction_hit.tolist(), [True, True])
        self.assertAlmostEqual(weighted.probability.iloc[0], .9 * .8 * (.27 / .3))
        self.assertAlmostEqual(weighted.probability.iloc[1], .9 * .8 * (.36 / .6))
        self.assertAlmostEqual(weighted.price_up_probability.iloc[0] + weighted.price_down_probability.iloc[0], .9)
        self.assertTrue(weighted.signed_strength.iloc[0] < 0 < weighted.signed_strength.iloc[1])

    def test_probability_restoration_rejects_outcomes_not_ready_before_held_year(self):
        boundary = replay.WIDE.replay.START
        rows = pd.DataFrame({"signal_at": [boundary - 4 * replay.WIDE.HOUR], "complete_at": [boundary]})
        with self.assertRaisesRegex(ValueError, "before held-out forecasts"):
            replay.calibrate(rows, pd.Series([.6]))


if __name__ == "__main__":
    unittest.main()
