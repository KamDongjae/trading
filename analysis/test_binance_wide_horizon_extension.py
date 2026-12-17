import unittest

import pandas as pd

import score_entry_binance_candle_wide_horizon_extension as extension


class WideHorizonExtensionTest(unittest.TestCase):
    def test_settlement_uses_the_chosen_side_and_does_not_invent_missing_prices(self):
        signal = pd.Timestamp("2026-06-02T08:00:00")
        missing = signal + pd.Timedelta(hours=4)
        offers = pd.DataFrame({"signal_at": [signal, missing], "contract": ["AAAUSDT", "BBBUSDT"], "verdict": ["SHORT", "LONG"]})
        prices = pd.DataFrame({"signal_at": [signal], "contract": ["AAAUSDT"], "long_net_pct": [-4.], "short_net_pct": [1.],
                               "long_funding_pct": [0.], "price_sign": [-1.]})
        paid = extension.paid_books({"test": offers}, prices)["test"]
        self.assertEqual(paid.net_pct.iat[0], 1.)
        self.assertTrue(paid.direction_hit.iat[0])
        self.assertTrue(pd.isna(paid.net_pct.iat[1]))
        self.assertFalse(paid.direction_hit.iat[1])


if __name__ == "__main__":
    unittest.main()
