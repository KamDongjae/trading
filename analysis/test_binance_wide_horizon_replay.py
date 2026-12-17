import unittest

import numpy as np
import pandas as pd

import score_entry_binance_candle_wide_horizon_replay as replay


class WideHorizonReplayTest(unittest.TestCase):
    def test_volume_ranking_uses_only_bars_closed_at_the_signal(self):
        start = pd.Timestamp("2025-06-01")
        clocks = pd.date_range(start, "2025-10-01", freq="h")
        price = 100. + np.arange(len(clocks)) * .01 + np.sin(np.arange(len(clocks)))
        bars = pd.DataFrame({"open": price, "close": price, "high": price + .1,
                             "low": price - .1, "volume": 1. + np.arange(len(clocks)) % 4, "value": 10.}, index=clocks)
        signal = pd.Timestamp("2025-09-15T00:00:00")
        bars.loc[signal, "value"] = 1_000_000.
        panel = replay.panel_rows(bars).set_index("clock")
        self.assertEqual(panel.at[signal, "turnover"], 240.)
        self.assertAlmostEqual(panel.at[signal, "move4"],
                               100. * (bars.at[signal + 3 * replay.HOUR, "close"] / bars.at[signal, "open"] - 1.))
        self.assertTrue((panel.index + 24 * replay.HOUR < replay.WIDE_END).all())
        shifted = replay.panel_rows(bars, phases=(1, 3)).set_index("clock")
        self.assertEqual(set(shifted.index.hour % 4), {1, 3})
        self.assertEqual(shifted.at[signal + replay.HOUR, "turnover"], 1_000_230.)
        for _, rows in shifted.groupby(shifted.index.hour % 4):
            self.assertTrue((rows.index.to_series().diff().dropna() >= 4 * replay.HOUR).all())
        self.assertTrue((shifted.index + 24 * replay.HOUR < replay.WIDE_END).all())

    def test_expected_payoff_can_veto_without_changing_the_forecast(self):
        rows = pd.DataFrame({"price_sign": [1., -1.], "long_net_pct": [2., -5.], "short_net_pct": [-4., 3.]})
        probabilities = np.array([[.1, .1, .8], [.8, .1, .1]])
        cost = {side: np.array([.9, .9]) for side in replay.replay.SIDES}
        expected = {"LONG": np.array([-.3, -1.]), "SHORT": np.array([-1., 2.])}
        identity = (1., 0.)
        offers = replay.comparisons(rows, ({4: probabilities, 24: probabilities}, cost, expected),
                                    (identity, {side: identity for side in replay.replay.SIDES}))
        calibrated, gated = [offers[name] for name in replay.ARMS[2:]]
        self.assertEqual(gated.verdict.tolist(), ["LONG", "SHORT"])
        self.assertEqual(gated.passes_loss_gate.tolist(), [False, True])
        pd.testing.assert_series_equal(gated.probability, calibrated.probability)
        pd.testing.assert_series_equal(gated.signed_strength, calibrated.signed_strength)

    def test_settlement_reuses_the_sealed_contract_and_market_context(self):
        signal = pd.Timestamp("2026-06-01T08:00:00")
        held = pd.DataFrame({"signal_at": [signal], "contract": ["TESTUSDT"], "cohort": ["primary_2026"],
                             "market_regime": ["down"], "timestamp": [signal], "complete_at": [signal + 4 * replay.HOUR],
                             "block_start": [signal.normalize()], "long_net_pct": [-4.], "short_net_pct": [1.], "price_sign": [-1.]})
        selection = {"signal_at": signal.isoformat(), "contract": "TESTUSDT", "cohort": "primary_2026",
                     "market_regime": "down", "verdict": "SHORT"}
        traded = replay.rate_plan([selection], held, ["signal_at", "contract"])
        self.assertEqual(traded.net_pct.tolist(), [1.])
        self.assertEqual(traded.direction_hit.tolist(), [True])
        with self.assertRaisesRegex(ValueError, "sealed position"):
            replay.rate_plan([{**selection, "market_regime": "up"}], held, ["signal_at", "contract"])


if __name__ == "__main__":
    unittest.main()
