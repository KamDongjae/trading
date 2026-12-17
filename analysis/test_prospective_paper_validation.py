"""Check the independent paper grid and deadline-driven settlement accounting."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd

import score_entry_binance_candle_prospective_validation as study


class ProspectiveValidationTest(unittest.TestCase):
    def setUp(self):
        self.registered = pd.Timestamp("2026-12-17T10:23:00")
        parent = {"revision": "registered", "mode": "paper_only", "registered_at_kst": "2026-12-01T00:00:00",
                  "hold_minutes": 240, "entry_delay_minutes": 5, "fee_per_side": .0004, "slippage_per_side": .007, "score_floor": .55,
                  "calibration_floor": .525}
        self.parent = parent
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
        self.assertEqual(earlier["slots_by_regime"]["range"], {"sealed": 2, "eligible_for_settlement": 1})
        self.assertEqual(earlier["slots_by_regime"]["surge"], {"sealed": 0, "eligible_for_settlement": 0})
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

    def test_price_misses_and_cost_failures_count_separately(self):
        paid = [{"verdict": "LONG", "price_sign": sign, "trial_net": pnl} for sign, pnl in
                [(1, 3), (1, -.5), (-1, 2), (-1, -3), (-1, -3), (0, -1)]]
        got = study.settled_diagnosis(paid)
        self.assertEqual(got, {"right_direction_and_win": 1, "right_direction_but_nonpositive": 1,
                               "opposite_or_flat_and_win": 1, "opposite_or_flat_and_nonpositive": 3,
                               "wins_needed_for_55": 4, "max_wins_if_correct_direction_losses_were_rescued": 3,
                               "wins_still_needed_at_that_limit": 1})

    def test_low_score_direction_settles_without_an_entry(self):
        clock = self.clock(11)
        key = clock["signal_at"]
        quote = {**self.forecasts()[1], "probability": .54}
        receipt = {"price_change_pct": 3., "net_by_side": {"LONG": 1.5, "SHORT": -4.5}, "all_in_net_pct": 1.5}
        report = study.audit(self.spec, ([clock], {key: [quote]}, {(key, quote["contract"]): receipt}),
                             pd.Timestamp("2026-12-17T15:07:01"), self.lag)
        raw = report["arms"]["registered"]
        self.assertEqual(raw["price_directions_including_below_55"], {"settled": 1, "correct": 1, "opposite": 0, "flat": 0})
        self.assertEqual(raw["admitted_at_55"], 0)
        self.assertEqual(raw["settled_at_55"]["n"], 0)

    def test_scheduled_paper_refresh_exports_pending_then_settled_results(self):
        import score_entry_binance_candle_break_even_paper as break_even
        import score_entry_binance_candle_cross_section_paper as paper
        import score_entry_binance_candle_funded_outcome_offsets_paper as funded
        import score_entry_binance_candle_move_size_paper as move_size

        clock = self.clock(11)
        early = pd.Timestamp("2026-12-17T11:04:00")
        after = pd.Timestamp("2026-12-17T15:07:01")
        quotes = Mock(side_effect=AssertionError("An unpublished or already verified price must not request another quote"))

        def publish(db, *_):
            fields = ("signal_at", "sealed_at", "fill_at", "complete_at", "market_regime")
            with db:
                db.execute("INSERT OR IGNORE INTO cross_section_clock VALUES (?,?,?,?,?,?,?,?)",
                           ("registered", *(clock[key] for key in fields), 2, json.dumps(self.forecasts())))
            return {"status": "sealed_before_fill"}

        with (TemporaryDirectory() as folder, patch.object(paper.registration, "load", return_value={"metadata": self.parent}),
              patch.object(paper.prospective, "load_registration", return_value=self.spec), patch.object(paper, "publish", side_effect=publish),
              patch.object(paper.raw_short_paper, "audit", return_value=None), patch.object(break_even, "load", return_value=None),
              patch.object(break_even, "load_expanded", return_value=None), patch.object(funded, "load", return_value=None),
              patch.object(move_size, "load", return_value=None)):
            database, output = (Path(folder) / name for name in ("paper.sqlite", "paper.json"))

            def refresh(observed):
                result = paper.refresh(None, lambda: observed, now=lambda: observed, journal=database, output=output,
                                       quote=quotes, specialist_path=None)
                self.assertEqual(json.loads(output.read_bytes())["prospective_validation"], result["prospective_validation"])
                return result["prospective_validation"]

            pending = refresh(early)
            self.assertEqual(pending["arms"]["registered"]["admitted_awaiting_maturity"], 1)
            self.assertEqual(pending["arms"]["registered"]["settled_at_55"]["n"], 0)
            with closing(sqlite3.connect(database)) as db, db:
                result = {"price_change_pct": -3., "all_in_net_pct": -4.4, "net_before_funding_pct": -4.4,
                          "net_by_side": {"LONG": -4.4, "SHORT": 1.6}}
                db.execute("INSERT INTO cross_section_receipt VALUES (?,?,?,?,?)",
                           ("registered", clock["signal_at"], "AAAUSDT", after.isoformat(), json.dumps(result)))
                db.execute("INSERT INTO cross_section_receipt VALUES (?,?,?,?,?)",
                           ("registered", clock["signal_at"], "BBBUSDT", after.isoformat(), json.dumps(result)))
            settled = refresh(after)
            self.assertEqual(settled["selection_sha256"], pending["selection_sha256"])
            self.assertEqual(settled["arms"]["registered"]["settlement_diagnosis"]["opposite_or_flat_and_nonpositive"], 1)
            self.assertEqual(settled["arms"]["break_even"]["settlement_diagnosis"]["right_direction_and_win"], 1)
            quotes.assert_not_called()


if __name__ == "__main__":
    unittest.main()
