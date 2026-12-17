import unittest

import pandas as pd

import score_entry_binance_candle_wide_vintage_calibration as calibration


class WideVintageCalibrationTest(unittest.TestCase):
    def test_pooled_score_preserves_its_chosen_direction_and_only_counts_eligible_agreement(self):
        rows = pd.DataFrame({"old_up": [.6, .2], "old_down": [.3, .7], "new_up": [.8, .8], "new_down": [.1, .1],
                             "old_cost_clear": [.79, .86], "new_cost_clear": [.9, .75],
                             "old_direction": ["LONG", "SHORT"], "new_direction": ["LONG", "LONG"],
                             "old_given_move": [.6 / .9, .2 / .9], "new_given_move": [.8 / .9, .8 / .9],
                             "agreement": [True, False], "price_sign": [1., -1.],
                             "long_net_pct": [2., -3.], "short_net_pct": [-4., 1.], "market_regime": ["up", "down"]})
        fit = {"pooled": {"price": .8, "LONG": .25, "SHORT": .25}, "by_regime": {}}
        reports = calibration.forecast(rows, fit)
        gated = reports["regime_weights_agreement"]
        self.assertEqual(gated.verdict.tolist(), ["LONG", "LONG"])
        self.assertEqual(gated.passes_loss_gate.tolist(), [True, False])
        self.assertAlmostEqual(gated.probability.iat[1], .68 * .75)
        self.assertTrue(gated.probability.le(gated.price_up_probability).all())
        self.assertAlmostEqual(reports["regime_price_only"].probability.iat[0], .76 * .845)
        self.assertAlmostEqual(reports["regime_cost_only"].probability.iat[0], .70 * .8175)

    def test_calibration_rejects_any_label_not_ready_before_cutoff(self):
        boundary = pd.Timestamp("2026-01-01")
        rows = pd.DataFrame({"signal_at": [boundary - pd.Timedelta(hours=4)], "complete_at": [boundary]})
        with self.assertRaisesRegex(ValueError, "before the 2026 holdout"):
            calibration.fit(rows, boundary, pd.Timedelta(minutes=2))


if __name__ == "__main__":
    unittest.main()
