"""Check the independent paper grid and deadline-driven settlement accounting."""

import unittest

import pandas as pd

import score_entry_binance_candle_prospective_validation as study


class ProspectiveValidationTest(unittest.TestCase):
    def setUp(self):
        self.registered = pd.Timestamp("2026-12-17T10:23:00")
        parent = {"revision": "registered", "mode": "paper_only", "registered_at_kst": "2026-12-01T00:00:00",
                  "hold_minutes": 240, "entry_delay_minutes": 5, "fee_per_side": .0004, "slippage_per_side": .007, "score_floor": .55}
        trials = {name: {**parent, "parent_revision": "registered", "revision": name} for name in study.TRIALS}
        self.spec = study.create_registration(parent, trials, self.registered)
        self.lag = pd.Timedelta(minutes=2)

    def clock(self, hour):
        signal = self.registered.floor("D") + pd.Timedelta(hours=hour)
        fill = signal + pd.Timedelta(minutes=5)
        return {"signal_at": signal.isoformat(), "sealed_at": (signal + pd.Timedelta(seconds=10)).isoformat(),
                "fill_at": fill.isoformat(), "complete_at": (fill + pd.Timedelta(hours=4)).isoformat(),
                "market_regime": "range"}

    def forecasts(self):
        strong = {"contract": "AAAUSDT", "probability": .61, "verdict": "LONG", "price_up_probability": .7,
                  "price_down_probability": .29, "funded_score": .72, "funded_direction_probability": .77,
                  "break_even_trial": {"revision": "break_even", "trial": {"verdict": "SHORT", "score": .61,
                                                                           "price_up": .25, "price_down": .74, "strength": -.49}}}
        weaker = {**strong, "contract": "BBBUSDT", "probability": .58}
        return [weaker, strong]

    def test_grid_and_raw_nominee_do_not_change_after_settlement(self):
        clocks = [self.clock(hour) for hour in (10, 11, 12, 19)]
        offers = {row["signal_at"]: self.forecasts() for row in clocks}
        both = {"price_change_pct": 5., "net_by_side": {"LONG": 3., "SHORT": -6.}, "all_in_net_pct": 3.}
        latest = pd.Timestamp("2026-12-17T19:08:00")
        earlier = study.audit(self.spec, (clocks, offers, {(clocks[1]["signal_at"], "BBBUSDT"): both}), latest, self.lag)
        self.assertEqual(earlier["slots"], {"opened": 3, "sealed": 2, "missing_after_fill": 1, "eligible_for_settlement": 1})
        self.assertEqual(earlier["arms"]["registered"]["settled_at_55"]["n"], 0)
        receipts = {(clocks[1]["signal_at"], "AAAUSDT"): both, (clocks[-1]["signal_at"], "AAAUSDT"): both}
        after = study.audit(self.spec, (clocks, offers, receipts), latest, self.lag)
        self.assertEqual(after["selection_sha256"], earlier["selection_sha256"])
        self.assertEqual(after["arms"]["registered"]["settled_at_55"]["wins"], 1)
        self.assertEqual(earlier["arms"]["registered"]["admitted_due_without_receipt"], 1)
        self.assertEqual(after["arms"]["registered"]["admitted_due_without_receipt"], 0)
        self.assertEqual(after["arms"]["registered"]["admitted_awaiting_maturity"], 1)
        self.assertEqual(after["arms"]["break_even"]["settled_at_55"]["sum_net_pct"], -6.)
        self.assertEqual(after["arms"]["funded_score"]["settled_at_55"]["wins"], 1)
        self.assertFalse(after["qualifying_contexts"])

    def test_a_late_seal_cannot_enter_the_validation_calendar(self):
        clock = self.clock(11)
        clock["sealed_at"] = clock["fill_at"]
        with self.assertRaisesRegex(ValueError, "pre-fill seal"):
            study.audit(self.spec, ([clock], {clock["signal_at"]: self.forecasts()}, {}), pd.Timestamp("2026-12-17T12:00"), self.lag)


if __name__ == "__main__":
    unittest.main()
