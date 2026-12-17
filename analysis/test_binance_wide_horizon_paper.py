import json
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import score_entry_binance_candle_cross_section_paper as cross
import score_entry_binance_candle_wide_horizon_paper as wide


class WideHorizonPaperTest(unittest.TestCase):
    def test_uses_only_the_highest_raw_nominee_and_its_closed_bars(self):
        signal = pd.Timestamp("2026-12-17T15:00:00")
        index = pd.date_range(end=signal + pd.Timedelta(hours=1), periods=100, freq="h")
        price = 100. + np.arange(len(index)) * .01 + np.sin(np.arange(len(index)))
        bars = pd.DataFrame({"open": price, "close": price, "high": price + .1, "low": price - .1,
                             "volume": 1. + np.arange(len(index)) % 4}, index=index)
        archived = bars.rename_axis("ts_kst").reset_index()
        models = {"metadata": {"first_signal_kst": signal.isoformat(), "hold_minutes": 240, "revision": "wide"},
                  "features": ["r4", "btc_r24", "market_up"]}
        choices = [{"ticker": "AAA", "contract": "AAAUSDT", "probability": .6},
                   {"ticker": "BBB", "contract": "BBBUSDT", "probability": .59}]
        frames = {"AAA": bars.iloc[-40:], "BTC": bars.iloc[-40:]}
        result = {"verdict": "SHORT", "probability": .64, "price_up_probability": .2,
                  "price_down_probability": .7, "signed_strength": -.5}
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            for ticker in frames:
                archived.to_csv(directory / f"binance_{ticker}_1h.csv", index=False)
            with patch.object(wide, "score", side_effect=lambda feature, _: feature.assign(**result)) as rated:
                choice, trial = wide.nominated_forecast(models, choices, frames, signal, "up", directory=directory)
                self.assertIsNone(wide.nominated_forecast(models, choices, frames, signal + wide.HOUR, "up", directory=directory))
            close = rated.call_args.args[0]
            self.assertEqual(close.index.tolist(), [signal - wide.HOUR])
            self.assertEqual(choice["contract"], "AAAUSDT")
            self.assertEqual(trial["trial"]["score"], .64)

    def test_sealed_variant_settles_the_other_side_and_waits_for_a_review(self):
        signal = pd.Timestamp("2026-12-17T15:00:00")
        sealed = signal + pd.Timedelta(minutes=1)
        parent = {"metadata": {"revision": "parent", "registered_at_kst": (signal - wide.HOUR).isoformat()}}
        models = {"metadata": {"revision": "wide", "parent_revision": "parent", "hold_minutes": 240,
                               "entry_delay_minutes": 5, "first_signal_kst": signal.isoformat()}}
        trial = {"verdict": "SHORT", "score": .64, "price_up": .2, "price_down": .7, "strength": -.5}
        choice = {"ticker": "AAA", "contract": "AAAUSDT", "verdict": "LONG", "probability": .55,
                  "price_up_probability": .6, "price_down_probability": .3, "funded_score": None,
                  wide.TRIAL_KEY: {"revision": "wide", "trial": trial}}
        with closing(sqlite3.connect(":memory:")) as db:
            db.row_factory = sqlite3.Row
            db.executescript(cross.SCHEMA)
            with patch.object(cross, "rank_universe", return_value=(pd.DataFrame({"market_regime": ["up"]}), [choice], [], {})):
                outcome = cross.publish(db, parent, (signal, {}, {}, []), lambda: sealed, lambda: sealed, wide_plan=models)
            self.assertEqual(outcome["status"], "sealed_before_fill")
            row = db.execute("SELECT * FROM cross_section_clock").fetchone()
            self.assertEqual(json.loads(row["forecasts"])[0][wide.TRIAL_KEY]["paper_entry"]["status"], "awaiting_review")
            maturity = pd.Timestamp(row["complete_at"]) + cross.READY_LAG
            bars = pd.DataFrame({"open": [100.] * 240, "close": [95.] * 240, "volume": [1.] * 240})
            with patch.object(cross, "cashflows", side_effect=lambda order, _entry, _events: {"all_in_net_pct": order.net_pct}):
                proof = cross.receipt(row, choice, maturity, lambda *args: bars,
                                      lambda *args: ([], pd.DataFrame(index=pd.DatetimeIndex([]))))
            self.assertGreater(proof["net_by_side"]["SHORT"], 0.)
            with db:
                db.execute("INSERT INTO cross_section_receipt VALUES(?,?,?,?,?)",
                           ("parent", signal.isoformat(), "AAAUSDT", maturity.isoformat(), json.dumps(proof)))
            book = cross.read_book(db, "parent", maturity)
            result = wide.audit(db, models["metadata"], book, maturity, cross.READY_LAG)
            self.assertEqual(result["arms"][wide.ARM]["settled_at_55"]["wins"], 1)
            self.assertEqual(result["sealed_paper_admissions"]["count"], 0)
            self.assertEqual(result["rules_by_side"]["SHORT"]["by_regime"]["up"]["status"], "awaiting_training")


if __name__ == "__main__":
    unittest.main()
