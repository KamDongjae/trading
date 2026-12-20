import unittest

import pandas as pd

from score_entry_context import entry_returns
import score_entry_binance_candle_wide_early_year_transfer as transfer


class EarlyWideTransferTest(unittest.TestCase):
    def test_exact_fees_and_funding_do_not_replace_physical_price_direction(self):
        clock = pd.Timestamp("2024-01-02T01:00")
        plan = {"signal_at": clock.isoformat(), "timestamp": (clock + pd.Timedelta(minutes=5)).isoformat(),
                "complete_at": (clock + pd.Timedelta(hours=4, minutes=5)).isoformat(), "block_start": "2024-01-01T00:00:00",
                "ticker": "SEI", "contract": "SEIUSDT", "cohort": "test", "verdict": "LONG", "market_regime": "up",
                "confidence": .55, "expected_payout": .2}
        terms = {"fee_per_side": .0004, "slippage_per_side": .007, "entry_delay_minutes": 5, "hold_minutes": 240}
        _, net = entry_returns(pd.Series(["LONG", "SHORT"]), 100., 100.25)
        funding = .21
        settled = {**plan, "long_net_pct": net.iloc[0] + funding, "short_net_pct": net.iloc[1] - funding,
                   "long_funding_pct": funding, "net_pct": net.iloc[0] + funding}
        book = {**terms, "status": "settled", "sealed_orders": [plan], "settled_orders": [settled], "held_out_contracts": 1,
                "sealed_plan_sha256": transfer.STUDY.proof_hash([plan])}
        scored = transfer.fixed_2024(book, terms)
        self.assertEqual(scored.price_sign.iloc[0], 1.)
        self.assertTrue(scored.direction_hit.iloc[0])
        self.assertLess(scored.net_pct.iloc[0], 0.)
        with self.assertRaisesRegex(ValueError, "cost terms"):
            transfer.fixed_2024(book, {**terms, "fee_per_side": 0.})

    def test_frozen_vintage_uses_ticker_from_the_verified_receipt(self):
        clock = pd.Timestamp("2025-01-02T01:00")
        forecast = {"signal_at": clock.isoformat(), "contract": "BTCUSDT", "cohort": "exact_2025",
                    "market_regime": "up", "verdict": "LONG", "probability": .56}
        receipt = pd.DataFrame([{**forecast, "signal_at": clock, "timestamp": clock + pd.Timedelta(minutes=5),
                                 "complete_at": clock + pd.Timedelta(hours=4, minutes=5), "block_start": "2025-01-01",
                                 "price_sign": 1., "long_net_pct": 1., "short_net_pct": -4., "ticker": "BTC"}], index=[4])
        result = transfer.frozen_benchmark([forecast], receipt)
        self.assertEqual(result.index.tolist(), [4])
        self.assertEqual(result.ticker.tolist(), ["BTC"])
        self.assertEqual(result.net_pct.tolist(), [1.])
        times = {"timestamp": (clock + pd.Timedelta(minutes=5)).isoformat(),
                 "complete_at": (clock + pd.Timedelta(hours=4, minutes=5)).isoformat(), "block_start": "2025-01-01T00:00:00"}
        plan = {**forecast, **times, "verdict": "SHORT"}
        priced = receipt.assign(block_start=pd.Timestamp("2025-01-01"))
        _, selected = transfer.settle_plan([plan], priced)
        self.assertEqual(selected.net_pct.tolist(), [-4.])
        with self.assertRaisesRegex(ValueError, "original entry, exit"):
            transfer.settle_plan([{**plan, "complete_at": "2025-01-02T06:05:00"}], priced)


if __name__ == "__main__":
    unittest.main()
