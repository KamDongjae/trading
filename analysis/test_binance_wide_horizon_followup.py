import unittest

import pandas as pd

import score_entry_binance_candle_wide_horizon_followup as followup


class WideHorizonFollowupTest(unittest.TestCase):
    def test_clock_reservation_excludes_overlap_and_preserves_the_original_long_nominee(self):
        start = pd.Timestamp("2026-10-01")

        def offer(hour, ticker, side, score):
            clock = start + pd.Timedelta(hours=hour)
            entry = clock + followup.STUDY.ROTATION.ENTRY
            return {"signal_at": clock.isoformat(), "timestamp": entry.isoformat(),
                    "complete_at": (entry + followup.STUDY.ROTATION.HOLD).isoformat(),
                    "block_start": start.isoformat(), "market_regime": "down", "cohort": "source",
                    "ticker": ticker, "contract": ticker + "USDT", "verdict": side, "probability": score}

        original = {"plan": {"registered": [offer(0, "OLD", "LONG", .9)]}}
        first = {"plan": {"forecasts": [offer(2, "OVERLAP", "LONG", .95), offer(8, "SHORT", "SHORT", .9),
                                        offer(8, "LONG", "LONG", .6)]}}
        second = {"plan": {"registered": [offer(9, "SECOND_OVERLAP", "LONG", .85), offer(12, "ADJACENT", "LONG", .6)]}}
        _, selected = followup.reserve(original, first, second)
        self.assertEqual(selected["registered_leader"].ticker.tolist(), ["SHORT", "ADJACENT"])
        self.assertEqual(selected["down_and_crash_long_nominee"].ticker.tolist(), ["LONG", "ADJACENT"])


if __name__ == "__main__":
    unittest.main()
