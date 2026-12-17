import json
import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch

import pandas as pd

import score_entry_binance_candle_cross_section_paper as cross
import score_entry_binance_candle_wide_horizon_paper as wide
import score_entry_binance_candle_wide_vintage_consensus_paper as consensus


def forecast(side, score):
    up, down = (.7, .2) if side == "LONG" else (.2, .7)
    return {"verdict": side, "score": score, "price_up": up, "price_down": down, "strength": up - down}


class WideVintageConsensusPaperTest(unittest.TestCase):
    def test_registration_inherits_the_existing_four_hour_grid(self):
        wide_meta = {"first_signal_kst": "2026-12-17T15:00:00", "hold_minutes": 240}
        expected = pd.Timestamp("2026-12-17T19:00:00")
        self.assertEqual(consensus.first_slot(wide_meta, pd.Timestamp("2026-12-17T15:00:00")), expected)
        self.assertEqual(consensus.first_slot(wide_meta, pd.Timestamp("2026-12-17T18:59:59")), expected)
        self.assertEqual(consensus.first_slot(wide_meta, expected), expected + pd.Timedelta(hours=4))

    def test_paper_counts_disagreement_on_the_same_comparable_schedule(self):
        start = pd.Timestamp("2026-12-17T19:00:00")
        parent = {"metadata": {"revision": "parent", "registered_at_kst": (start - 5 * wide.HOUR).isoformat()}}
        current = {"revision": "wide", "parent_revision": "parent", "model_method": wide.ARM}
        earlier = {"metadata": {"revision": "agreement", "parent_revision": "parent", "wide_revision": "wide", "mode": "paper_only",
                                "first_signal_kst": start.isoformat(), "hold_minutes": 240, "entry_delay_minutes": 5}}
        plan = {"metadata": current, "consensus": earlier}
        none_before_registration = start - pd.Timedelta(hours=4)
        old_signal = start + pd.Timedelta(hours=4)
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.executescript(cross.SCHEMA)
            for signal, earlier_side in ((none_before_registration, None), (start, "SHORT"), (old_signal, "LONG")):
                sealed = signal + pd.Timedelta(minutes=1)
                recent = forecast("SHORT", .64)
                entry = {"revision": "wide", "trial": recent}
                if earlier_side is not None:
                    old = forecast(earlier_side, .58)
                    entry[consensus.TRIAL_KEY] = {"revision": "agreement", "older": old, "trial": consensus.agreement(old, recent)}
                choice = {"ticker": "AAA", "contract": "AAAUSDT", "verdict": "LONG", "probability": .55,
                          "price_up_probability": .65, "price_down_probability": .3, "funded_score": None,
                          wide.TRIAL_KEY: entry}
                features = pd.DataFrame({"market_regime": ["down"]})
                scan = {consensus.KEY: "candidate_scored"} if earlier_side else {}
                with patch.object(cross, "rank_universe", return_value=(features, [choice], [], scan)):
                    status = cross.publish(db, parent, (signal, {}, {}, []), lambda: sealed, lambda: sealed, wide_plan=plan)
                self.assertEqual(status["status"], "sealed_before_fill")
                if earlier_side:
                    self.assertEqual(status[consensus.KEY], "sealed_before_fill")
                clock = db.execute("SELECT * FROM cross_section_clock WHERE signal_at=?", (signal.isoformat(),)).fetchone()
                due = pd.Timestamp(clock["complete_at"]) + cross.READY_LAG
                with db:
                    db.execute("INSERT INTO cross_section_receipt VALUES(?,?,?,?,?)",
                               ("parent", signal.isoformat(), "AAAUSDT", due.isoformat(),
                                json.dumps({"price_change_pct": -2. if signal == start else 3.,
                                            "net_by_side": {"SHORT": 1. if signal == start else -4., "LONG": 0.}})))
            book = cross.read_book(db, "parent", due)
            result = consensus.audit(db, earlier, current, book, due, cross.READY_LAG)
            self.assertEqual(result["slots"]["opened"], 3)
            self.assertEqual(result["slots"]["compared"], 2)
            self.assertEqual(result["slots"]["compared_due"], 2)
            self.assertEqual(result["slots"]["disagreed"], 1)
            self.assertEqual(result["slots"]["missing_comparisons_after_fill"], 1)
            self.assertEqual(result["arms"][wide.ARM]["settled_at_55"]["n"], 2)
            self.assertEqual(result["arms"][wide.ARM]["settled_at_55"]["sum_net_pct"], -3.)
            self.assertEqual(result["arms"][consensus.ARM]["settled_at_55"]["sum_net_pct"], 1.)
            self.assertFalse(result["qualifying_contexts"])
            self.assertEqual(result["sealed_paper_admissions"]["count"], 0)
            self.assertEqual(result["rules_by_side"]["SHORT"]["by_regime"]["down"]["status"], "awaiting_training")
            locked = book[1][start.isoformat()][0][wide.TRIAL_KEY][consensus.TRIAL_KEY]
            self.assertEqual(locked["paper_entry"]["status"], "awaiting_review")
            self.assertEqual(locked["trial"]["score"], .58)
            locked["trial"]["score"] = .61
            with self.assertRaisesRegex(ValueError, "differs from its two constituent"):
                consensus.audit(db, earlier, current, book, due, cross.READY_LAG)


if __name__ == "__main__":
    unittest.main()
