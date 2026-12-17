import unittest

import numpy as np
import pandas as pd

import score_entry_binance_candle_market_lead_lag as replay


class MarketLeadLagTests(unittest.TestCase):
    def setUp(self):
        clock = pd.date_range("2025-01-01", periods=1700, freq="h")
        rng = np.random.default_rng(7)
        self.market = pd.Series(rng.normal(size=len(clock)), index=clock)
        self.contract = self.market.shift(replay.HOURS)
        self.at = clock[-24]

    def test_latest_completed_pairs_do_not_include_the_current_impulse(self):
        before = replay.delayed_impulse(self.market, self.contract).loc[self.at]
        later_contract = self.contract.copy()
        later_contract.loc[self.at:] = 500.
        later_market = self.market.copy()
        later_market.loc[later_market.index > self.at] = -500.
        after = replay.delayed_impulse(later_market, later_contract).loc[self.at]
        pd.testing.assert_series_equal(before, after)
        self.assertGreater(before.lead / before.impulse, .7)

    def test_insufficient_closed_pairs_do_not_supply_a_lead(self):
        incomplete = self.contract.copy()
        incomplete.loc[:self.at] = np.nan
        row = replay.delayed_impulse(self.market, incomplete).loc[self.at]
        self.assertTrue(np.isfinite(row.impulse))
        self.assertTrue(np.isnan(row.lead))


if __name__ == "__main__":
    unittest.main()
