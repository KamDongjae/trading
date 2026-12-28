"""Regression coverage for accumulated paper evidence in scheduled reviews."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import simulation_review as review


class ReviewContextTest(unittest.TestCase):
    def test_short_review_retains_refit_and_forward_decisions(self):
        outcome = {"n": 12, "wins": 7, "sum_net_pct": 4., "selection_rows": "x" * 5000}
        score = {"priced": 12, "hits": 8, "funded": outcome}
        metrics = {"directions_and_actual_win_rate": score, "at_55": score,
                   "equal_count_month_regime_side_at_55": {"fixed": outcome, "trial": outcome, "passes": True}}
        paper = {"cross_section_forward_paper": {"by_score": {"probability": {
            "reserved_nonoverlapping_clocks": 12, "by_regime": {"range": {"admitted_at_55": 12, "funded_at_55": outcome}},
            "latest": {"price_windows": "x" * 5000}}}},
            "calibrated_liquid_universe": {"direction_research_evidence": {"cross_section_direction": {
                "quarterly_refit": {"source": "results/refit.json", "results": {"all": {"registered": metrics}}}}}}}
        short = review.compact_paper_decision(paper, short=True)
        actual = short["cross_section_forward_paper"]["by_score"]["probability"]
        self.assertEqual(actual["by_regime"]["range"]["funded_at_55"], {"n": 12, "wins": 7, "sum_net_pct": 4.})
        study = short["calibrated_liquid_universe"]["direction_research_evidence"]["cross_section_direction"]["quarterly_refit"]
        summary = study["results"]["all"]["registered"]
        self.assertEqual(summary["at_55"]["hits"], 8)
        self.assertTrue(summary["equal_count_month_regime_side_at_55"]["passes"])
        self.assertNotIn("selection_rows", json.dumps(short))
        self.assertIn("selection_rows", json.dumps(review.compact_paper_decision(paper)))

    def test_historical_details_stay_in_the_artifact(self):
        outcomes = {"outcomes": {"correct": 4, "opposite": 14}}
        thresholds = {"admissions": {"down": {"admitted": 0}}}
        prospective = {"status": "awaiting_first_snapshot", "first_signal_kst": "2026-12-17T11:00:00"}
        old_study = {"source": "results/older_price_model.json", "status": "historical_validation",
                     "historical_rows": "x" * 2_000_000}
        confirmation = {"source": "results/score_entry_binance_candle_contract_direction_replay.json",
                        "status": "historical_validation", "range_transfer_short_at_55": {"pooled_direction": {"n": 3, "wins": 0}}}
        up_short = {"source": "results/score_entry_binance_candle_up_short_variance_extension.json", "status": "historical_validation",
                    "guarded": {"n": 2, "wins": 0}, "confirmation_passed": False}
        local_veto = {"source": "results/score_entry_binance_candle_local_veto_pending_confirmation.json",
                      "status": "historical_validation", "combined": {"range": {"passes": False}}}
        cost_consensus = {"source": "results/score_entry_binance_candle_cost_consensus_transfer.json",
                          "status": "historical_validation", "independent_guarded": {"n": 36, "wins": 12},
                          "same_count": {"passes": False}}
        low_raw = {"source": "results/score_entry_binance_candle_low_raw_score_transfer.json", "status": "historical_validation",
                   "subfloor_down_long_break_even": {"additional_archives": {"n": 21, "wins": 13},
                                                     "additional_expanded_holdout": {"n": 8, "wins": 3}}}
        long_attribution = {"source": "results/score_entry_binance_candle_low_long_archive_attribution.json",
                            "status": "historical_validation", "matched_by_month": {"primary_2026": {"n": 10}},
                            "passing_screens": {"primary_2026": []}}
        minute_transfer = {"source": "results/score_entry_binance_candle_minute_label_transfer.json",
                           "status": "historical_validation", "independent_clocks": 412,
                           "independent_at_55": {"quarterly_matched_minute": {"n": 4, "wins": 1}}}
        parallel = {"source": "results/score_entry_binance_candle_parallel_regime_confirmation.json",
                    "status": "historical_validation", "opportunity_clocks": 1360,
                    "walk_forward": {"parallel_pending_rules": {"booked": 0, "confirmed_transitions": 0}}}
        persistence = {"source": "results/score_entry_binance_candle_residual_persistence.json",
                       "status": "historical_validation", "same_55_point_floor": {"other_calendars": {"residual_persistence": {"n": 1}}},
                       "fixed_capacity_diagnostic": {"other_calendars": {"matched_n": 41}}}
        cost_coverage = {"source": "results/score_entry_binance_candle_empirical_cost_coverage.json",
                         "status": "historical_validation", "by_archive": {"primary_2026": {"registered": {"n": 281}}}}
        disagreement = {"source": "results/score_entry_binance_candle_disagreement_nomination.json",
                        "status": "historical_validation", "adaptive_trades": 0,
                        "priced_choice_capacity": {"other_calendars": {"wins_required_for_55": 23}}}
        rolling = {"source": "results/score_entry_binance_candle_rolling_score_reliability.json",
                   "status": "historical_validation", "strict_review_updates": 400, "adaptive_admissions": 0}
        lead_lag = {"source": "results/score_entry_binance_candle_market_lead_lag.json",
                    "status": "historical_validation", "known_closed_features": 1100, "adaptive_admissions": 0}
        market_rank = {"source": "results/score_entry_binance_candle_market_rank_transfer.json",
                       "status": "historical_validation", "by_replay": {"other_calendars": {"adaptive_admissions": 0}}}
        recovery = {"source": "results/score_entry_binance_candle_direction_recovery.json",
                    "status": "historical_validation", "operational_admissions": 0}
        consensus = {"source": "results/score_entry_binance_candle_consensus_error.json",
                     "status": "historical_validation", "by_replay": {"primary_2026": {"adaptive_admissions": 0}}}
        paper = {"full_results_file": "results/2026-12-17.json",
                 "cross_section_forward_paper": {"price_direction_verification": outcomes, "adaptive_thresholds": thresholds,
                                                 "prospective_validation": prospective},
                 "calibrated_liquid_universe": {"direction_research_evidence": {
                     "cross_section_direction": {"older": old_study, "contract_direction_replay": confirmation,
                                                 "up_short_variance_extension": up_short,
                                                 "local_veto_pending_confirmation": local_veto,
                                                 "cost_consensus_transfer": cost_consensus,
                                                 "low_raw_score_transfer": low_raw,
                                                 "low_long_archive_attribution": long_attribution,
                                                 "minute_label_transfer": minute_transfer,
                                                 "parallel_regime_confirmation": parallel,
                                                 "residual_persistence": persistence,
                                                 "empirical_cost_coverage": cost_coverage,
                                                 "disagreement_nomination": disagreement,
                                                 "rolling_score_reliability": rolling, "market_lead_lag": lead_lag,
                                                 "market_rank_transfer": market_rank, "direction_recovery": recovery,
                                                 "consensus_error": consensus}}}}
        result = {"run_id": "2026-12-17T06:00+09:00", "binance_funded_four_hour_paper": paper}
        payload = {"result": result, "auto_entry_losses": {}}
        full = review.proposal_review_evidence(payload)
        short = review.proposal_review_evidence(payload, short=True)
        reduced = full["result"]["binance_funded_four_hour_paper"]
        forward = reduced["cross_section_forward_paper"]
        cross = reduced["calibrated_liquid_universe"]["direction_research_evidence"]["cross_section_direction"]
        self.assertEqual(forward["price_direction_verification"], outcomes)
        self.assertEqual(forward["adaptive_thresholds"], thresholds)
        self.assertEqual(forward["prospective_validation"], {**prospective, "arms": {}})
        self.assertEqual(reduced["full_results_file"], paper["full_results_file"])
        self.assertEqual(cross["study_index"]["older"], {"source": old_study["source"], "status": old_study["status"]})
        self.assertEqual(cross["contract_direction_replay"], confirmation)
        self.assertEqual(cross["up_short_variance_extension"], up_short)
        self.assertEqual(cross["local_veto_pending_confirmation"], local_veto)
        self.assertEqual(cross["cost_consensus_transfer"], cost_consensus)
        short_model = short["result"]["binance_funded_four_hour_paper"]["calibrated_liquid_universe"]
        short_cross = short_model["direction_research_evidence"]["cross_section_direction"]
        self.assertEqual(short_cross["contract_direction_replay"], confirmation)
        self.assertEqual(short_cross["up_short_variance_extension"], up_short)
        self.assertEqual(short_cross["local_veto_pending_confirmation"], local_veto)
        self.assertEqual(short_cross["cost_consensus_transfer"], cost_consensus)
        self.assertEqual(cross["low_raw_score_transfer"], low_raw)
        self.assertEqual(short_cross["low_raw_score_transfer"], low_raw)
        self.assertEqual(cross["low_long_archive_attribution"], long_attribution)
        self.assertEqual(short_cross["low_long_archive_attribution"], long_attribution)
        self.assertEqual(cross["minute_label_transfer"], minute_transfer)
        self.assertEqual(short_cross["minute_label_transfer"], minute_transfer)
        self.assertEqual(cross["parallel_regime_confirmation"], parallel)
        self.assertEqual(short_cross["parallel_regime_confirmation"], parallel)
        self.assertEqual(cross["residual_persistence"], persistence)
        self.assertEqual(short_cross["residual_persistence"], persistence)
        self.assertEqual(cross["empirical_cost_coverage"], cost_coverage)
        self.assertEqual(short_cross["empirical_cost_coverage"], cost_coverage)
        self.assertEqual(cross["disagreement_nomination"], disagreement)
        self.assertEqual(short_cross["disagreement_nomination"], disagreement)
        self.assertEqual(cross["rolling_score_reliability"], rolling)
        self.assertEqual(short_cross["rolling_score_reliability"], rolling)
        self.assertEqual(cross["market_lead_lag"], lead_lag)
        self.assertEqual(short_cross["market_lead_lag"], lead_lag)
        self.assertEqual(cross["market_rank_transfer"], market_rank)
        self.assertEqual(short_cross["market_rank_transfer"], market_rank)
        self.assertEqual(cross["direction_recovery"], recovery)
        self.assertEqual(short_cross["direction_recovery"], recovery)
        self.assertEqual(cross["consensus_error"], consensus)
        self.assertEqual(short_cross["consensus_error"], consensus)
        self.assertEqual(len(old_study["historical_rows"]), 2_000_000)
        self.assertLess(len(json.dumps(short)), len(json.dumps(full)))
        self.assertLess(len(json.dumps(full)), 10_000)

    def test_contract_direction_snapshot_rejects_changed_evidence_and_missing_report(self):
        parent = {"revision": "registered", "expanded_revision": "expanded", "fee_per_side": .0004, "slippage_per_side": .007,
                  "entry_delay_minutes": 5, "hold_minutes": 240, "score_floor": .55}
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            name = "score_entry_binance_candle_contract_direction_replay.json"
            report = directory / name
            self.assertEqual(review.contract_direction_replay_snapshot(directory, parent)["status"], "not_available")
            plan, original = [], {"range_transfer": {}, "held_clocks": 972}
            evidence = {**original, "held_clocks": 971}
            digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
            review.write_json(report, {**parent, "status": "historical_validation", "plan": plan, "seal_sha256": digest(plan),
                                       "evidence": evidence, "evidence_sha256": digest(original)})
            self.assertEqual(review.contract_direction_replay_snapshot(directory, parent)["status"], "source_mismatch")

    def test_parallel_snapshot_distinguishes_sample_size_and_failed_checks(self):
        terms = {"revision": "registered", "expanded_revision": "expanded", "fee_per_side": .0004, "slippage_per_side": .007,
                 "entry_delay_minutes": 5, "hold_minutes": 240, "score_floor": .55}
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            source = directory / "sealed-forecasts.json"
            source.write_bytes(b"registered inputs")
            trial = {"n": 15, "wins": 10, "sum_net_pct": 87.93, "enough_evidence": True,
                     "meets_win_and_net": True, "by_archive": {"other_calendars": {"n": 4, "wins": 1, "sum_net_pct": -21.85}},
                     "failed_checks": ["each_month_omission"]}
            insufficient = {**trial, "n": 3, "enough_evidence": False}
            details = {"range/SHORT": {"registered": {"0.600": trial}}, "up/LONG": {"registered": {"0.550": insufficient}}}
            plan = {"registered": []}
            evidence = {"single_pending_rule": {"opportunity_clocks": 1360, "positions": {"paid": {"n": 0}}, "transitions": []}}
            payload = {**terms, "status": "historical_validation", "funding_coverage": {"missing_across_all_calendars": 0},
                       "plan": plan, "evidence": evidence, "fixed_cut_archive_diagnostics": details,
                       "seal_sha256": digest(plan), "evidence_sha256": digest(evidence), "diagnostics_sha256": digest(details),
                       "sources": {source.name: sha256(source.read_bytes()).hexdigest()}}
            path = directory / "score_entry_binance_candle_parallel_regime_confirmation.json"
            review.write_json(path, payload)
            snapshot = review.parallel_regime_confirmation_snapshot(directory, terms)
            self.assertEqual(snapshot["status"], "historical_validation")
            self.assertEqual(snapshot["walk_forward"]["single_pending_rule"]["booked"], 0)
            archive = snapshot["fixed_cut_archive_diagnostics"]
            self.assertEqual(archive["range/SHORT"]["largest_sample_reaching_win_and_net"]["failed_checks"], ["each_month_omission"])
            self.assertEqual(archive["up/LONG"]["cuts_with_sample_and_win_and_net"], 0)
            self.assertEqual(archive["up/LONG"]["max_settled_trades"], 3)
            review.write_json(path, {**payload, "fixed_cut_archive_diagnostics": {}})
            self.assertEqual(review.parallel_regime_confirmation_snapshot(directory, terms)["status"], "source_mismatch")
            review.write_json(path, payload)
            source.write_bytes(b"changed inputs")
            self.assertEqual(review.parallel_regime_confirmation_snapshot(directory, terms)["status"], "source_mismatch")

    def test_context_limit_retries_without_masking_other_runtime_errors(self):
        full = {"result": {"run_id": "2026-12-17T06:00+09:00"}, "samples": [1, 2]}
        short = {"result": full["result"], "samples": [1]}
        fields = {"loss_review": "string"}
        answer = {"loss_review": "Reviewed"}
        with patch.object(review, "ask", side_effect=[RuntimeError("claude failed: Prompt is too long"), answer]) as ask:
            result = review.ask_review_stage("claude", "Proposal", "Review", full, short, fields, timeout=1, retry_timeout=1)
            self.assertEqual(result, answer)
            self.assertEqual(ask.call_count, 2)
            self.assertIs(ask.call_args.args[2], short)
        with patch.object(review, "ask", side_effect=RuntimeError("Invalid credentials")) as ask:
            with self.assertRaisesRegex(RuntimeError, "Invalid credentials"):
                review.ask_review_stage("claude", "Proposal", "Review", full, short, fields, timeout=1, retry_timeout=1)
            self.assertEqual(ask.call_count, 1)

    def test_markdown_scope_exclusion_keeps_cleanup_protected(self):
        exclusions = ("**건드리지 않는 것:** 기존 auto_entry_log.csv의 열과 순서, `_write_auto_diagnostics`의 기존 출력, "
                      "레버리지 상수(AUTO_ENTRY_LEVERAGE=3, AUTO_ENTRY_LEV_MAX=3), 12시간 자동 정리, 보유시간 상한, 포지션 매칭 복구 코드.")
        self.assertFalse(review.is_manual_cleanup_plan(exclusions))
        self.assertTrue(review.is_manual_cleanup_plan(exclusions.replace("자동 정리", "자동 정리 삭제")))
        self.assertTrue(review.is_manual_cleanup_plan(exclusions + "\n포지션 매칭 코드를 수정합니다."))

    def test_diagnostic_plan_can_exclude_cleanup_in_plain_korean(self):
        exclusions = "- 아래는 건드리지 않는다: _auto_hold_for, _auto_close_check, 정리·보유시간 관련 코드, 포지션 매칭 코드."
        self.assertFalse(review.is_manual_cleanup_plan(exclusions))
        self.assertTrue(review.is_manual_cleanup_plan(exclusions.replace("포지션 매칭 코드", "포지션 매칭 코드도 변경한다")))
        self.assertTrue(review.is_manual_cleanup_plan(exclusions + "\n- _auto_close_check에 진입 차단을 추가한다."))

    def test_recording_only_scope_is_not_a_cleanup_request(self):
        scope = "주문·건너뜀·레버리지·보유시간·정리·포지션 매칭 동작은 바꾸지 않는다(기록 전용)."
        plan = "[대상] trading_client.py 한 파일. " + scope + "\n진입 진단을 별도 파일에 기록한다."
        self.assertFalse(review.is_manual_cleanup_plan(plan))
        self.assertTrue(review.is_manual_cleanup_plan(scope.replace("정리", "정리 변경")))
        self.assertTrue(review.is_manual_cleanup_plan(scope + " 포지션 매칭을 수정한다."))
        self.assertTrue(review.is_manual_cleanup_plan(scope.replace("바꾸지 않는다", "바꾼다")))

    def test_recording_only_comma_separated_scope(self):
        scope = ("주문, 건너뜀 사유, 레버리지(AUTO_ENTRY_LEVERAGE=3, AUTO_ENTRY_LEV_MAX=3), 보유시간, "
                 "12시간 정리, _auto_close_check, 포지션 매칭 복구, auto_entry_log.csv의 열과 헤더는 바꾸지 않습니다.")
        self.assertFalse(review.is_manual_cleanup_plan(scope))
        self.assertTrue(review.is_manual_cleanup_plan(scope.replace("포지션 매칭 복구", "포지션 매칭 복구 변경")))
        self.assertTrue(review.is_manual_cleanup_plan(scope.replace("바꾸지 않습니다", "바꿉니다")))
        self.assertTrue(review.is_manual_cleanup_plan(scope + " _auto_close_check에 변경을 추가합니다."))

    def test_unchanged_section_only_excludes_explicit_bullets(self):
        protected = "- 보유시간, 12시간 정리, _auto_close_check, 포지션 매칭 복구"
        plan = ("[바꾸지 않는 것]\n- 주문, 건너뜀 사유, AUTO_ENTRY_LEVERAGE=3, AUTO_ENTRY_LEV_MAX=3\n"
                + protected + "\n- auto_entry_log.csv의 열과 헤더\n[상수] 진단 기록 추가")
        self.assertFalse(review.is_manual_cleanup_plan(plan))
        self.assertTrue(review.is_manual_cleanup_plan(plan.replace("바꾸지 않는 것", "바꾸는 것")))
        self.assertTrue(review.is_manual_cleanup_plan(plan.replace("매칭 복구", "매칭 복구 변경")))
        self.assertTrue(review.is_manual_cleanup_plan(plan + "\n" + protected))
        self.assertTrue(review.is_manual_cleanup_plan(plan.replace(protected, protected[2:])))

    def test_prepared_patch_still_requires_the_independent_diff_review(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "results").mkdir()
            target = root / "trading_client.py"
            target.write_text("metric = 1\n", encoding="utf-8")
            prepared = ("metric = 2\n", {"summary": "Update diagnostic", "verification": "Compiled"})
            verdict = {"decision": "APPROVE", "reason": "Diagnostic only", "fix": "없음"}
            with patch.object(review, "ask", return_value=verdict) as ask, patch.object(review, "publish_files", return_value="commit"):
                result = review.apply_code_change(root, "run", target.name, "진단 지표 수정", prepared_patch=prepared)
            self.assertEqual(ask.call_count, 1)
            self.assertEqual(ask.call_args.args[0], review.CODE_REVIEWER)
            self.assertIn("+metric = 2", ask.call_args.args[2]["diff"])
            self.assertTrue(result["independent_cross_review"])
            self.assertEqual(target.read_text(encoding="utf-8"), prepared[0])

    def test_stop_report_evidence_reaches_reviewer_before_publication(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "results").mkdir()
            (root / "auto_entry_loss_review.py").write_text("", encoding="utf-8")
            script = root / review.STOP_REPORT_REPLAY_SCRIPT
            script.parent.mkdir()
            script.write_text("# local replay fixture\n", encoding="utf-8")
            script_digest = sha256(script.read_bytes()).hexdigest()
            target = root / "loss_cases.py"
            target.write_text("metric = 1\n", encoding="utf-8")
            run = "2026-12-21T18:00+09:00"
            aggregate = dict(n=707, loss_n=151, touch_n=365, liq5_n=114, pnl5=1041.48)
            model = dict(account_matches=0, touch_n=366, matched_account_examples=[])
            review.write_json(root / "results/2026-12-21.json", {"runs": {run: {"loss_cases": {"all": aggregate, "model_5x": model}}}})
            prepared = ("metric = 1\n\ndef stop_sim():\n    return {}\n", {"summary": "Diagnostic", "verification": "Pending"})
            observed = []

            def verifier(root, run, candidate, baseline, source):
                observed.append("replay")
                path = root / "results/verification/binance_loss_case_candidate_2026-12-21_1800.json"
                path.parent.mkdir()
                digest = sha256(source.encode()).hexdigest()
                review.write_json(path, {"status": "actual_replay_passed", "run_id": run, "baseline_statistics": baseline,
                                        "candidate_text_sha256": digest, "candidate_sha256": digest, "verified_at_kst": run,
                                        "existing_output_identical": True, "separate_isolated_import_passed": True,
                                        "candidate_self_check_completed": True, "actual_anonymized_row_confirmed": True,
                                        "diagnostics": {}, "pipeline_execution": {"exit_code": 0, "stdout": "OK\n",
                                                                                   "script_sha256": script_digest}})

            def reviewer(name, instruction, payload, fields, **kwargs):
                self.assertEqual(name, review.CODE_REVIEWER)
                observed.append("review")
                context = payload["verification_evidence"]["loss_report_context"]
                evidence = context["executed_replay_verification"]
                self.assertEqual(context["verification_script"]["sha256"], script_digest)
                self.assertEqual(payload["verification_evidence"]["editor_report"]["verification_script_sha256"], script_digest)
                self.assertEqual(evidence["pipeline_execution"]["stdout"], "OK\n")
                return {"decision": "APPROVE", "reason": "Independent evidence", "fix": "없음"}

            with (patch.object(review, "run_stop_report_replay", side_effect=verifier), patch.object(review, "ask", side_effect=reviewer),
                  patch.object(review, "publish_files", return_value="commit")):
                published = review.apply_code_change(root, run, target.name, "손실 진단 추가", prepared_patch=prepared)
            self.assertEqual(observed, ["replay", "review"])
            self.assertEqual(published["commit"], "commit")

    def test_stop_report_with_unavailable_replay_never_reaches_publication(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "results").mkdir()
            (root / "auto_entry_loss_review.py").write_text("", encoding="utf-8")
            target = root / "loss_cases.py"
            target.write_text("metric = 1\n", encoding="utf-8")
            prepared = ("metric = 1\n\ndef stop_sim():\n    return {}\n", {"summary": "Diagnostic", "verification": "Pending"})
            with (patch.object(review, "ask", return_value=prepared[1]) as ask,
                  patch.object(review, "publish_files") as publish):
                with self.assertRaisesRegex(ValueError, "original simulation statistics were not saved"):
                    review.apply_code_change(root, "2026-12-21T18:00+09:00", target.name, "손실 진단 추가", prepared_patch=prepared)
            self.assertEqual([call.args[0] for call in ask.call_args_list], [review.CODE_EDITOR])
            publish.assert_not_called()
            self.assertEqual(target.read_text(encoding="utf-8"), "metric = 1\n")

    def test_opt_in_minute_stop_report_uses_independent_replay_even_with_existing_hourly_stop(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "results").mkdir()
            (root / "auto_entry_loss_review.py").write_text("", encoding="utf-8")
            target = root / "loss_cases.py"
            before = "def stop_sim():\n    return {}\n"
            target.write_text(before, encoding="utf-8")
            after = before + "\nMINUTE_STOP_SIM_ENABLED = False\n\ndef _stop_sim(trades, split):\n    return {'minute_stop_sim': {}}\n"
            with (patch.object(review, "ask") as ask, patch.object(review, "publish_files") as publish):
                with self.assertRaisesRegex(ValueError, "original simulation statistics were not saved"):
                    review.apply_code_change(root, "2026-12-22T06:00+09:00", target.name, "분봉 손실 진단 추가",
                                             prepared_patch=(after, {"summary": "Diagnostic", "verification": "Pending"}))
            self.assertEqual([call.args[0] for call in ask.call_args_list], [review.CODE_EDITOR])
            publish.assert_not_called()
            self.assertEqual(target.read_text(encoding="utf-8"), before)


if __name__ == "__main__":
    unittest.main()
