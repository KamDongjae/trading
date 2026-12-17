import unittest

import pandas as pd

import score_entry_binance_candle_wide_joint_outcomes as replay


class WideJointOutcomeTest(unittest.TestCase):
    def test_payoff_labels_preserve_the_underlying_price_move(self):
        rows = pd.DataFrame({"move4": [-4., -.4, 0., .3, 5.], "net_LONG": [-5., -2., -1., -1., 4.],
                             "net_SHORT": [3., -1., -1., -2., -6.]})
        self.assertEqual(replay.labels(rows).tolist(), list(replay.CLASSES))
        rows.loc[1, "net_LONG"] = 1.
        with self.assertRaisesRegex(ValueError, "in its own direction"):
            replay.labels(rows)

    def test_price_replacement_and_cost_replacement_are_independent(self):
        rows = pd.DataFrame({"price_sign": [-1., 1.], "long_net_pct": [-3., 2.], "short_net_pct": [1., -4.]})
        baseline = pd.DataFrame({"up": [.7, .7], "down": [.2, .1], "long_net_win": [.56, .56], "short_net_win": [.18, .08]})
        mass = pd.DataFrame([[.57, .13, .08, .10, .12], [.04, .08, .16, .25, .47]], columns=replay.CLASSES)
        payoff = pd.DataFrame({"net_LONG": [-1., 2.], "net_SHORT": [-.5, -2.]})
        predicted = replay.forecasts(rows, baseline, mass, payoff)
        joined = predicted["joint"]
        self.assertEqual(joined.verdict.tolist(), ["SHORT", "LONG"])
        self.assertEqual(joined.probability.tolist(), [.57, .47])
        self.assertEqual(joined.net_pct.tolist(), [1., 2.])
        self.assertEqual(predicted["joint_cost_only"].verdict.tolist(), ["LONG", "LONG"])
        self.assertAlmostEqual(predicted["joint_cost_only"].probability.iat[0], .7 * .12 / .22)
        self.assertAlmostEqual(predicted["joint_price_only"].probability.iat[0], .7 * .18 / .2)
        self.assertTrue(joined.signed_strength.iloc[0] < 0 < joined.signed_strength.iloc[1])
        self.assertEqual(predicted["joint_with_positive_payoff"].passes_loss_gate.tolist(), [False, True])
        pd.testing.assert_series_equal(predicted["joint_with_positive_payoff"].probability, joined.probability)


if __name__ == "__main__":
    unittest.main()
