import unittest

import pandas as pd

import score_entry_binance_candle_wide_clock_offsets as replay


class WideClockOffsetsTest(unittest.TestCase):
    def test_arbitrary_archive_rows_receive_only_their_original_clock_scores(self):
        samples = pd.DataFrame({"signal_at": pd.to_datetime(["2026-01-01T03:00", "2026-01-01T09:00", "2026-01-01T14:00"]),
                                "price_sign": [-1., 1., 1.], "long_net_pct": [-3., 1., 2.],
                                "short_net_pct": [1., -3., -4.]}, index=[7, 9, 10])
        trained = {offset: pd.DataFrame({"up": [.60, .66, .70], "down": [.30, .28, .25],
                                        "long_net_win": [.56, .61, .63], "short_net_win": [.26, .25, .24]}, index=samples.index)
                   for offset in range(4)}
        trained[3].loc[7] = [.22, .70, .19, .57]
        trained[1].loc[9, "long_net_win"] = .52
        trained[2].loc[10, "long_net_win"] = .64
        offers = replay.clock_offers(samples, trained)
        matched = offers[replay.BY_CLOCK]
        self.assertEqual(matched.verdict.tolist(), ["SHORT", "LONG", "LONG"])
        self.assertEqual(matched.probability.tolist(), [.57, .52, .64])
        self.assertEqual(matched.net_pct.tolist(), [1., 1., 2.])
        self.assertEqual(offers[replay.MIX].verdict.tolist(), ["LONG", "LONG", "LONG"])
        self.assertAlmostEqual(offers[replay.MIX].probability.iat[0], (.56 * 3 + .19) / 4)
        self.assertTrue(offers[replay.MIX].probability.le(offers[replay.MIX].price_up_probability).all())
        trained[0] = trained[0].iloc[::-1]
        with self.assertRaisesRegex(ValueError, "same order"):
            replay.clock_offers(samples, trained)


if __name__ == "__main__":
    unittest.main()
