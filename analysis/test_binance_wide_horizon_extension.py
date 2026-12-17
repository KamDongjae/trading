import unittest
from unittest.mock import patch

import pandas as pd

import score_entry_binance_candle_wide_horizon_extension as extension


class WideHorizonExtensionTest(unittest.TestCase):
    def test_nomination_does_not_pass_native_model_features_into_the_wide_model(self):
        signal = pd.Timestamp("2026-10-01T08:00:00")
        clocks = pd.DataFrame({"signal_at": [signal], "timestamp": [signal + pd.Timedelta(minutes=5)],
                               "complete_at": [signal + pd.Timedelta(hours=4, minutes=5)],
                               "block_start": [signal.normalize()], "market_regime": ["down"],
                               "cohort": [extension.BOOK]})
        candidate = clocks.assign(ticker="AAA", contract="AAAUSDT", verdict="LONG", probability=.59,
                                  price_up_probability=.7, price_down_probability=.3, r4=2., r24=5.)
        with (patch.object(extension.regimes, "market_history"), patch.object(extension.STUDY.FRESH, "score_features"),
              patch.object(extension.CROSS, "design"), patch.object(extension.CROSS, "rate_candidates", return_value=candidate),
              patch.object(extension.registration, "load", return_value={"raw_models": None, "metadata": {"revision": "frozen"}})):
            nominees, revision = extension.nominate(clocks, signal, {})
        self.assertEqual(nominees.columns.tolist(), extension.NOMINEE_FIELDS)
        self.assertEqual(nominees.contract.tolist(), ["AAAUSDT"])
        self.assertEqual(revision, "frozen")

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
