import json
import sqlite3
import unittest
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

import score_entry_binance_candle_break_even_paper as break_even
import score_entry_binance_candle_cross_section_paper as cross_paper
import score_entry_binance_candle_raw_direction_policy as policy
import simulation_review as review


def observations(months, profitable):
    rows = []
    for month in months:
        for index in range(6):
            selected = index < 4
            right = selected and profitable
            signal = pd.Timestamp(f"{month}-{index + 1:02d}T09:00:00")
            rows.append({"signal_at": signal.isoformat(), "complete_at": signal + pd.Timedelta(hours=4, minutes=5),
                         "price_sign": 1 if right else -1, "trial_net": 3. if right else -2., "fixed_net": -5. if right else 1.,
                         "probability": .62 + index / 1000 if selected else .54, "fixed_score": .66 - index / 100,
                         "verdict": "LONG", "fixed_side": "SHORT"})
    return rows


class PaperRawDirectionPolicyTest(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(policy.SCHEMA)

    def test_observational_forecast_cannot_use_an_entry_rule(self):
        fixed = pd.DataFrame([{"verdict": "SHORT", "prefill_price_up": .3, "prefill_price_down": .7,
                              "signed_strength": -.4, "probability": .64}])
        trial = pd.DataFrame([{"verdict": "LONG", "prefill_price_up": .69, "prefill_price_down": .31,
                              "signed_strength": .38, "probability": .60}])
        book = pd.DataFrame([{"contract": "TESTUSDT"}])
        signal = pd.Timestamp("2026-06-01T09:00:00")
        meta = {"revision": "test-observer", "observational_only": True}
        with patch.object(policy, "admission", return_value={"eligible": True}) as admission:
            result = break_even.forecast_pairs(self.db, fixed, trial, book, {0: {}}, signal, "up", meta)
        admission.assert_not_called()
        observed = result["TESTUSDT"]["trial"]
        self.assertEqual(observed["score"], .60)
        self.assertFalse(observed["adaptive_entry"]["eligible"])

    def test_extreme_price_observation_seals_a_same_side_contract_without_admission(self):
        self.db.executescript(cross_paper.SCHEMA)
        signal = pd.Timestamp("2026-06-01T09:00:00")
        sealed = signal + pd.Timedelta(minutes=2)
        plan = {"metadata": {"revision": "parent", "registered_at_kst": "2026-05-01T09:00:00"}, "raw_models": {}}
        raw = pd.DataFrame([
            ("A", "LONG", .61, .70, .29), ("B", "LONG", .56, .80, .19), ("C", "LONG", .58, .88, .11),
            ("D", "SHORT", .59, .23, .76), ("E", "SHORT", .55, .09, .90),
        ], columns=["contract", "verdict", "probability", "price_up_probability", "price_down_probability"])
        raw = raw.assign(signal_at=signal, market_regime="crash", ticker=raw.contract)

        def serialized(_, frame):
            return frame[cross_paper.FIELDS].assign(funded_score=None).to_dict("records")

        primary = serialized(plan, raw.iloc[[0, 3]])
        secondary = serialized(plan, raw.iloc[[2, 4]])
        with (patch.object(cross_paper, "rank_universe", return_value=(raw, primary, secondary, {"status": "ranked"})),
              patch.object(cross_paper.cross, "rate_candidates", return_value=raw),
              patch.object(cross_paper, "score_nominations", side_effect=serialized)):
            scan = cross_paper.publish(self.db, plan, (signal, {}, {}, []), lambda: sealed, lambda: sealed)
        self.assertEqual(scan[cross_paper.EXTREME_PRICE_KEY], "sealed_before_fill", scan)
        original = cross_paper.read_book(self.db, "parent", sealed)
        revision = cross_paper.rank_observer_revision("parent", cross_paper.EXTREME_PRICE_RECIPE)
        additional = cross_paper.read_book(self.db, revision, sealed)
        leaders, challengers = original[1][signal.isoformat()], additional[1][signal.isoformat()]
        self.assertEqual([row["contract"] for row in leaders], ["A", "D"])
        self.assertEqual([row["contract"] for row in challengers], ["C"])
        self.assertEqual(challengers[0]["adaptive_entry"], {"status": "observational_only", "eligible": False})
        paired = cross_paper.contract_rank_audit("parent", original, additional, sealed, recipe=cross_paper.EXTREME_PRICE_RECIPE)
        self.assertEqual(paired["invalid_pairs"], 0)
        self.assertEqual(paired["by_regime_and_side"]["crash"]["LONG"]["awaiting_four_hours"], 1)
        observed = signal + pd.Timedelta(hours=4, minutes=10)
        original[2][(signal.isoformat(), "A")] = {"price_change_pct": -1., "all_in_net_pct": -2.}
        additional[2][(signal.isoformat(), "C")] = {"price_change_pct": 4., "all_in_net_pct": 2.}
        paid = cross_paper.contract_rank_audit("parent", original, additional, observed, recipe=cross_paper.EXTREME_PRICE_RECIPE)
        result = paid["by_regime_and_side"]["crash"]["LONG"]["all_exact"]
        self.assertEqual(result["top_rank"]["funded"]["wins"], 0)
        self.assertEqual(result["price_first"]["funded"]["wins"], 1)

    def test_cutoff_requires_separate_future_settlements_and_is_sealed_before_use(self):
        training = observations(("2026-01", "2026-02", "2026-03"), True)
        regimes = {state: training if state in ("up", "down") else [] for state in policy.REGIMES}
        chosen = pd.Timestamp("2026-03-14T06:02:00")
        initial = policy.review(self.db, "rev", regimes, chosen)
        self.assertEqual(initial["by_regime"]["up"]["status"], "awaiting_confirmation")
        self.assertEqual(initial["by_regime"]["up"]["cut"], .55)
        self.assertEqual(initial["by_regime"]["range"]["status"], "awaiting_training")
        self.assertEqual(policy.review(self.db, "rev", {state: [] for state in regimes}, chosen + pd.Timedelta(hours=1)), initial)
        second = policy.review(self.db, "rev", regimes, chosen + pd.Timedelta(hours=6))
        self.assertEqual(second["by_regime"]["up"]["forward"]["admitted_clocks"], 0)
        self.assertFalse(policy.admission(self.db, "rev", chosen + pd.Timedelta(hours=8), "up", .9)["eligible"])

        months = ("2026-04", "2026-05", "2026-06")
        regimes["up"] = training + observations(months, True)
        regimes["down"] = training + observations(months, False)
        checked = pd.Timestamp("2026-06-10T12:02:00")
        confirmed = policy.review(self.db, "rev", regimes, checked)
        self.assertEqual(confirmed["by_regime"]["up"]["status"], "confirmed")
        self.assertEqual(confirmed["by_regime"]["up"]["forward"]["verified_clocks"], 12)
        self.assertEqual(confirmed["by_regime"]["down"]["status"], "confirmation_failed")
        self.assertFalse(policy.admission(self.db, "rev", checked, "up", .9)["eligible"])
        signal = checked + pd.Timedelta(minutes=1)
        self.assertTrue(policy.admission(self.db, "rev", signal, "up", .55)["eligible"])
        self.assertFalse(policy.admission(self.db, "rev", signal, "up", .549)["eligible"])
        self.assertFalse(policy.admission(self.db, "rev", signal, "down", .8)["eligible"])

    def test_missing_receipt_cannot_be_replaced_by_the_next_ranked_trade(self):
        rows = observations(("2026-04", "2026-05", "2026-06"), True)
        self.assertTrue(policy.proof(rows, .55)["passes"])
        rows[0]["trial_net"] = None
        report = policy.proof(rows, .55)
        compared = report["matched_trade_count_and_cost"]
        self.assertFalse(report["enough_evidence"])
        self.assertFalse(report["passes"])
        self.assertEqual(compared["missing_matched_funding_clocks_by_month"], {"2026-04": 1})
        self.assertEqual(compared["positions_per_arm"], 8)

    def test_training_distinguishes_sample_shortage_from_failed_performance(self):
        observed = pd.Timestamp("2026-06-10T12:02:00")
        rows = observations(("2026-04", "2026-05", "2026-06"), False)
        short = policy.next_state(rows[:4], {}, observed)
        self.assertEqual(short["training_reason"], "insufficient_settled_and_matched_trades")
        self.assertEqual(short["cut_evidence"]["0.550"]["verified_clocks"], 4)
        failed = policy.next_state(rows, {}, observed)
        self.assertEqual(failed["training_reason"], "performance_checks_failed")
        self.assertIn("win_rate_and_profit", failed["cut_evidence"]["0.550"]["failed_checks"])
        self.assertEqual(failed["cut_evidence"]["0.550"]["matched_positions_per_arm"], 12)
        self.assertIsNone(failed["cut"])

    def test_live_readiness_keeps_unsettled_and_missing_qualifying_clocks_separate(self):
        def nominee(hour, score, net, supported=True):
            signal = pd.Timestamp(f"2026-06-01T{hour:02d}:00:00")
            fill = signal + pd.Timedelta(minutes=5)
            return {"signal_at": signal.isoformat(), "fill_at": fill.isoformat(),
                    "complete_at": (fill + pd.Timedelta(hours=4)).isoformat(), "probability": score, "fixed_score": score,
                    "trial_net": net, "price_sign": 1 if net is not None else None, "score_valid": supported}

        rows = [nominee(1, .56, None), nominee(2, .59, 3.), nominee(6, .56, 2.), nominee(7, .56, 3.),
                nominee(10, .55, None), nominee(11, 0., None, False)]
        found = cross_paper.adaptive_readiness(rows, pd.Timestamp("2026-06-01T12:00:00"), .525)
        self.assertEqual(found["published_nominations"], 6)
        self.assertEqual(found["highest_raw_score"], .59)
        self.assertEqual(found["at_raw_calibration_floor"], 5)
        self.assertEqual(found["with_funded_score"], 5)
        self.assertEqual(found["at_55_nonoverlapping"], 3)
        self.assertEqual(found["at_55_awaiting_maturity"], 1)
        self.assertEqual(found["at_55_missing_receipts"], 1)
        self.assertEqual(found["at_55_exact_settlements"], 1)

    def test_same_side_alternatives_use_each_contracts_traded_price_direction(self):
        sample = observations(("2026-04",), True)[:2]
        for row in sample:
            row.update(fixed_side="LONG", fixed_price_sign=-1)
        self.assertEqual(policy.proof(sample, .55)["extra_correct_price_directions_on_same_clocks"], 2)
        for row in sample:
            row.update(price_sign=-1, fixed_price_sign=1)
        self.assertEqual(policy.proof(sample, .55)["extra_correct_price_directions_on_same_clocks"], -2)
        sample[0]["fixed_price_sign"] = None
        self.assertEqual(policy.proof(sample, .55)["verified_clocks"], 1)

    def test_confirmation_must_survive_leaving_out_a_month(self):
        rows = observations(("2026-01", "2026-02", "2026-03"), True)
        rows = [row for row in rows if row["probability"] >= .55]
        for i, row in enumerate(rows):
            won = i < 8
            gain = 5. if i < 4 else .3
            row.update(price_sign=1, trial_net=gain if won else -.8, fixed_net=-8., probability=.72 if won else .62)
        result = policy.proof(rows, .55)
        self.assertTrue(result["enough_evidence"])
        self.assertTrue(result["funded_without_best_trade"]["meets_55_and_positive_net_in_this_sample"])
        omitted = result["funded_omit_each_entry_month"]["2026-01"]
        self.assertEqual(omitted["wins"], 4)
        self.assertFalse(policy.funded_performance_gate(omitted)["passes"])
        self.assertFalse(result["passes"])

    def test_fresh_losses_suspend_a_confirmed_cut_and_require_new_confirmation(self):
        training = observations(("2026-01", "2026-02", "2026-03"), True)
        confirmed_at = pd.Timestamp("2026-06-10T12:02:00")
        bad_at = pd.Timestamp("2026-12-10T06:03:00")
        self.check_up(training, pd.Timestamp("2026-03-10T06:02:00"))
        confirmation = training + observations(("2026-04", "2026-05", "2026-06"), True)
        self.assertEqual(self.check_up(confirmation, confirmed_at)["confirmed_at_kst"], confirmed_at.isoformat())
        followed = confirmation + observations(("2026-07", "2026-08", "2026-09"), True)
        good = self.check_up(followed, pd.Timestamp("2026-09-10T06:02:00"))
        self.assertTrue(good["post_confirmation"]["passes"])
        rows = followed + observations(("2026-10", "2026-11", "2026-12"), False)
        failed = self.check_up(rows, bad_at)
        self.assertTrue(failed["forward"]["passes"])
        self.assertEqual(failed["post_confirmation"]["funded"]["wins"], 0)
        self.assertEqual(failed["status"], "performance_failed")
        self.assertTrue(policy.admission(self.db, "rev", bad_at, "up", .9)["eligible"])
        self.assertFalse(policy.admission(self.db, "rev", bad_at + pd.Timedelta(minutes=1), "up", .9)["eligible"])
        thaw = bad_at + pd.Timedelta(hours=6)
        replacing = self.check_up(rows, thaw)
        self.assertEqual(replacing["status"], "awaiting_confirmation")
        self.assertEqual(replacing["selected_at_kst"], thaw.isoformat())
        pending = self.check_up(rows, thaw + pd.Timedelta(hours=6))
        self.assertEqual(pending["forward"]["verified_clocks"], 0)

    def test_performance_allows_a_high_return_to_compensate_a_lower_win_rate(self):
        reference = {"n": 12, "wins": 7, "mean_net_pct": .5}
        passes = policy.recent_performance([10.] * 6 + [-1.] * 6, reference)
        self.assertTrue(passes["passes"])
        self.assertEqual(passes["performance_gate"]["criterion"], "win_rate_times_mean_net_return")
        for returns in ([.5] * 6 + [-.1] * 6, [1.] * 7 + [-2.] * 5, [20.] * 4 + [-1.] * 8):
            with self.subTest(returns=returns):
                outcome = policy.recent_performance([1.] * 20 + returns, reference)
                self.assertEqual(outcome["funded"]["n"], 12)
                self.assertTrue(outcome["enough_evidence"])
                self.assertFalse(outcome["passes"])
        pending = policy.recent_performance([-1.] * 20 + [None])
        self.assertFalse(pending["enough_evidence"])
        self.assertEqual(pending["missing_positions"], 1)
        for missing in (None, {"n": 12, "wins": 6, "mean_net_pct": .5}, {"n": 12, "wins": 7, "mean_net_pct": -.5}):
            result = policy.recent_performance([10.] * 6 + [-1.] * 6, missing)
            self.assertFalse(result["passes"])
            self.assertTrue(result["performance_gate"]["awaiting_reference"])
            self.assertIsNone(result["performance_gate"]["product_threshold_exclusive"])

    def test_win_return_product_uses_the_strict_threshold_and_inclusive_lower_win_bound(self):
        reference = {"n": 7, "wins": 4, "mean_net_pct": .35}
        for wins, mean, expected in ((4, .60001, True), (3, 20., False), (5, .48, False), (5, .48001, True)):
            with self.subTest(wins=wins, mean=mean):
                paid = {"n": 10, "wins": wins, "mean_net_pct": mean, "meets_55_and_positive_net_in_this_sample": False}
                result = policy.funded_performance_gate(paid, reference)
                self.assertEqual(result["product_threshold_exclusive"], 24.)
                self.assertEqual(result["passes"], expected)
        same_trade = {"n": 10, "wins": 5, "mean_net_pct": .7}
        strong_reference = policy.funded_performance_gate(same_trade, {"n": 10, "wins": 7, "mean_net_pct": 1.})
        self.assertEqual(strong_reference["product_threshold_exclusive"], 84.)
        self.assertFalse(strong_reference["passes"])
        exact_55 = policy.funded_performance_gate(policy.observed_target(pd.Series([.1] * 11 + [-.01] * 9)))
        self.assertEqual(exact_55["criterion"], "win_rate_at_least_55_with_positive_return")

    def test_compensated_win_rate_still_needs_matched_months_and_forward_confirmation(self):
        def returns(months):
            rows = [row for row in observations(months, True) if row["probability"] >= .55]
            for i, row in enumerate(rows):
                won = i % 4 < 2
                row.update(probability=.67 if won else .56, trial_net=6. if won else -1., fixed_net=1. if i % 4 < 3 else -1.)
            return rows

        training = returns(("2026-01", "2026-02", "2026-03"))
        review_at = pd.Timestamp("2026-03-10T12:02:00")
        rule = self.check_up(training, review_at)
        self.assertEqual(rule["status"], "awaiting_confirmation")
        self.assertEqual(rule["training"]["funded"]["win_pct"], 50.)
        self.assertEqual(rule["training"]["performance_gate"]["product_threshold_exclusive"], 45.)
        self.assertEqual(rule["training"]["performance_gate"]["criterion"], "win_rate_times_mean_net_return")
        self.assertFalse(policy.admission(self.db, "rev", review_at + pd.Timedelta(hours=1), "up", .8)["eligible"])
        forward = training + returns(("2026-04", "2026-05", "2026-06"))
        confirmed_at = pd.Timestamp("2026-06-10T12:02:00")
        weak_control = training + [{**row, "fixed_net": -1.} for row in forward[len(training):]]
        waiting = policy.next_state(weak_control, rule, confirmed_at)
        self.assertEqual(waiting["status"], "awaiting_matched_reference")
        self.assertTrue(waiting["forward"]["enough_evidence"])
        self.assertEqual(self.check_up(forward, confirmed_at)["status"], "confirmed")
        self.assertTrue(policy.admission(self.db, "rev", confirmed_at + pd.Timedelta(hours=1), "up", .8)["eligible"])
        later = forward + returns(("2026-07", "2026-08", "2026-09"))
        monitor = self.check_up(later, pd.Timestamp("2026-09-10T12:02:00"))["post_confirmation"]
        self.assertTrue(monitor["passes"])
        self.assertEqual(monitor["performance_gate"]["reference"]["n"], 12)

    def test_an_older_compensated_approval_needs_a_qualified_reference_for_new_trades(self):
        sealed_at = pd.Timestamp("2026-06-10T12:02:00")
        old_rule = {"status": "confirmed", "cut": .55,
                    "forward": {"performance_gate": {"criterion": "win_rate_times_mean_net_return"}}}
        with self.db:
            self.db.execute("INSERT INTO paper_raw_price_direction_policy_review VALUES (?, ?, ?, ?)",
                            ("rev", sealed_at.floor("6h").isoformat(), sealed_at.isoformat(), json.dumps({"up": old_rule})))
        admission = policy.admission(self.db, "rev", sealed_at + pd.Timedelta(minutes=1), "up", .8)
        self.assertEqual(admission["status"], "awaiting_matched_reference")
        self.assertFalse(admission["eligible"])

    def test_legacy_confirmed_rule_recovers_its_original_seal(self):
        self.check_up(observations(("2026-01", "2026-02", "2026-03"), True), pd.Timestamp("2026-03-10T06:02:00"))
        rows = observations(("2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"), True)
        first = pd.Timestamp("2026-06-10T12:02:00")
        self.check_up(rows, first)
        self.check_up(rows, first + pd.Timedelta(hours=6))
        with self.db:
            saved = self.db.execute("SELECT block_at,rules FROM paper_raw_price_direction_policy_review").fetchall()
            for row in saved:
                rules = json.loads(row["rules"])
                rules["up"].pop("confirmed_at_kst", None)
                self.db.execute("UPDATE paper_raw_price_direction_policy_review SET rules=? WHERE revision=? AND block_at=?",
                                (json.dumps(rules), "rev", row["block_at"]))
        real = self.check_up(rows, first + pd.Timedelta(hours=12))
        self.assertEqual(real["confirmed_at_kst"], first.isoformat())

    def check_up(self, rows, now):
        regimes = {state: rows if state == "up" else [] for state in policy.REGIMES}
        return policy.review(self.db, "rev", regimes, now)["by_regime"]["up"]

    def test_below_cut_clock_leaves_room_for_the_next_trade(self):
        def row(hour, trial_score, fixed_score, actual):
            signal = pd.Timestamp(f"2026-06-01T{hour:02d}:00:00")
            fill = signal + pd.Timedelta(minutes=5)
            return {"signal_at": signal.isoformat(), "fill_at": fill.isoformat(), "complete_at": (fill + pd.Timedelta(hours=4)).isoformat(),
                    "probability": trial_score, "fixed_score": fixed_score, "trial_net": actual, "fixed_net": actual,
                    "price_sign": 1, "verdict": "LONG", "fixed_side": "LONG"}

        rows = [row(9, .52, .57, -2.), row(10, .56, .51, 3.), row(11, .63, .58, 9.)]
        report = policy.proof(rows, .55)
        matched = report["matched_trade_count_and_cost"]
        self.assertEqual(report["admitted_clocks"], 1)
        self.assertEqual(matched["trial"]["sum_net_pct"], 3.)
        self.assertEqual(matched["fixed"]["sum_net_pct"], -2.)
        self.assertEqual(matched["positions_per_arm"], 1)
        higher_cut = policy.proof(rows, .60)
        self.assertEqual(higher_cut["funded"]["sum_net_pct"], 9.)

        rows[1].update(trial_net=None, fixed_net=None)
        missing = policy.proof(rows, .55)
        self.assertEqual(missing["admitted_clocks"], 1)
        self.assertEqual(missing["verified_clocks"], 0)
        self.assertEqual(missing["matched_trade_count_and_cost"]["missing_matched_funding_clocks_by_month"], {"2026-06": 1})


class PaperReviewSnapshotTest(unittest.TestCase):
    def test_waits_only_for_a_sealed_current_clock_until_its_report_arrives(self):
        slot = datetime(2026, 12, 17, 0, tzinfo=review.KST)
        source = "results/paper.json"
        stale = {"source": source, "revision": "parent", "same_review_slot": False}
        fresh = {**stale, "same_review_slot": True}
        now = [slot + timedelta(minutes=5, seconds=30)]
        waits = []

        def wait(seconds):
            waits.append(seconds)
            now[0] += timedelta(seconds=seconds)

        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = (root / source).with_suffix(".sqlite")
            path.parent.mkdir()
            with closing(sqlite3.connect(path)) as db:
                db.execute("CREATE TABLE cross_section_clock (revision TEXT, signal_at TEXT, sealed_at TEXT, fill_at TEXT)")
                with patch.object(review, "cross_section_forward_snapshot", return_value=stale):
                    review.wait_for_sealed_paper_snapshot(root, slot, clock=lambda: now[0], wait=wait)
                self.assertFalse(waits)
                db.execute("INSERT INTO cross_section_clock VALUES (?,?,?,?)", ("parent", "2026-12-17T00:00:00",
                           "2026-12-17T00:02:00", "2026-12-17T00:05:00"))
                db.commit()

            with patch.object(review, "cross_section_forward_snapshot", side_effect=[stale, fresh]):
                review.wait_for_sealed_paper_snapshot(root, slot, clock=lambda: now[0], wait=wait)
            self.assertEqual(waits, [5.])
            now[0] = slot + review.PAPER_SNAPSHOT_DEADLINE - timedelta(seconds=2)
            with patch.object(review, "cross_section_forward_snapshot", return_value=stale):
                review.wait_for_sealed_paper_snapshot(root, slot, clock=lambda: now[0], wait=wait)
            self.assertEqual(waits, [5., 2.])


if __name__ == "__main__":
    unittest.main()
