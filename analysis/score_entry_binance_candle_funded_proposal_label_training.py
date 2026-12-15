"""Test additional paid proposal labels for four-hour Binance forecasts."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_exit_paper as paper
import score_entry_binance_candle_funded_expanded_score_blend as blend
import score_entry_binance_candle_funded_factorized_score as score
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


STUDY, REPLAY, AUDIT = score.STUDY, score.REPLAY, score.AUDIT
OUT = score.OUT.with_stem("score_entry_binance_candle_funded_proposal_label_training")
MODELS = ("original", "registered_training", "with_proposals", "proposals_instead_of_random_contracts")
FIELDS = [*score.expansion.TOP.CLOCK, "contract", "ticker", "cohort", "verdict", "long_net", "short_net"]
WINDOW = ["timestamp", "complete_at"]


def proposal_labels(pool, settings):
    extreme = score.expansion.EXTREME
    rows, costs, references = extreme.depth.joint.read_tapes()
    if any(settings[key] != costs[key] for key in score.expansion.TOP.pairs.TIMINGS):
        raise ValueError("Additional paid proposals must use the original fee, slippage and entry time")
    cutoff = REPLAY.BEFORE_2026
    proposed = rows.loc[rows.origin.eq(STUDY.ORIGIN.ORIGINAL) & rows.signal_at.ge(pd.Timestamp("2024-01-01"))
                        & (rows.complete_at + REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    blocked = extreme.EXCLUSION.merge_windows(pool[WINDOW].drop_duplicates())
    available = score.expansion.TOP.balanced.without_overlap(proposed, blocked)
    available = available.assign(ticker=available.contract)
    if available.empty or available.timestamp.shift(-1).lt(available.complete_at).any():
        raise ValueError("The proposal training needs distinct additional settled positions")
    features = STUDY.FRESH.score_features(available[FIELDS], available[FIELDS].iloc[:0], since=pd.Timestamp("2024-01-01"))
    if features.duplicated(blend.KEYS).any() or not np.isfinite(features[["long_net", "short_net", *score.expansion.FEATURES]]).all(axis=None):
        raise ValueError("Each new proposal label must preserve a unique known contract and its causal features")
    labels = AUDIT.label(features.long_net, features.short_net)
    features = features.assign(funded_label=labels, scope="earlier_real_proposals")
    counts = {"before_overlap_check": len(proposed), "excluded_by_training_overlap": len(proposed) - len(available),
              "without_required_features": len(available) - len(features), "used": len(features),
              "by_year_regime": {str(year): rows.market_regime.value_counts().reindex(score.STATES, fill_value=0).to_dict()
                                 for year, rows in features.groupby(features.signal_at.dt.year)}}
    return features, counts, references


def project(earlier, additional, future, cutoff, *, registered_model=None):
    if future.signal_at.lt(cutoff).any():
        raise ValueError("The forecasts must follow their training cutoff")
    combined = pd.concat([earlier, additional], ignore_index=True)
    distinct = combined.loc[combined.scope.ne("training_expansion")]
    pools = {"registered_training": earlier, "with_proposals": combined, "proposals_instead_of_random_contracts": distinct}
    forecasts, receipts = {"original": future}, {}
    for name, rows in pools.items():
        receipts[name] = {**score.fit_receipt(rows, cutoff), "additional_proposals": int(rows.scope.eq("earlier_real_proposals").sum())}
        model = registered_model if name == "registered_training" and registered_model is not None else score.expansion.fit_label_model(rows, "funded_label")
        with threadpool_limits(limits=1):
            heads = model.predict_proba(future[score.expansion.FEATURES])
        forecasts[name] = AUDIT.revised(future, heads)
    return forecasts, receipts


def evaluate(rows, scored, rules, baseline, *, baseline_method="registered_training"):
    evidence = REPLAY.evaluate(rows, scored, rules)
    if baseline is not None:
        actual = evidence["fixed"][baseline_method]["selected"]["verified"]
        expected = baseline["fixed"]["funded_training"]["selected"]["verified"]
        if not all(np.isclose(actual[key], expected[key], rtol=0., atol=1e-10) for key in ("n", "wins", "sum_net_pct")):
            raise ValueError("The registered model must reproduce the exact earlier outcomes unchanged")
    return evidence


def run():
    settings, sources, original_report, original, pool = score.study_data()
    early, calibration, test, _ = score.chronological_sets(original, pool)
    extra, coverage, exact_refs = proposal_labels(pool, settings)
    early_extra = extra.loc[(extra.complete_at + REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(REPLAY.BEFORE_2025)]
    calibration_scores, early_receipts = project(early, early_extra, calibration, REPLAY.BEFORE_2025)
    rules = REPLAY.choose_rules(calibration_scores)
    _, registered, _ = score.expansion.TOP.pairs.inputs(score.expansion.TOP.pairs.paper.PLAN)
    locked = paper.load(registered["metadata"])
    if locked is None or locked["metadata"]["expanded_training_sha256"] != sources["expanded_training_sha256"]:
        raise ValueError("Comparisons require the original registered exact-label fit")
    gap, gap_sha = blend.newly_priced(registered, locked)
    held = pd.concat([test, gap], ignore_index=True).sort_values("timestamp")
    if held.timestamp.shift(-1).lt(held.complete_at).any() or held.signal_at.lt(REPLAY.BEFORE_2026).any():
        raise ValueError("2026 evaluation sets need precisely separated four-hour windows")
    predictions, final_receipts = project(pool, extra, held, REPLAY.BEFORE_2026, registered_model=locked["model"])
    results = {scope: evaluate(rows, {method: offered.loc[rows.index] for method, offered in predictions.items()}, rules,
                               original_report["heldout_results"].get(scope)) for scope, rows in held.groupby("scope")}
    if set(results) != {"disjoint_archive", "top_sides", "unrecorded_disagreements"}:
        raise ValueError("Compare both complete holdouts and the separate disagreement calendar")

    def qualified(result, name):
        selected = result["earlier_selected"] if name == "earlier_selected" else result["fixed"][name]
        return selected["passes_score_win_and_profit"]

    methods = (*MODELS, "earlier_selected")
    passed = [name for name in methods if all(qualified(result, name) for result in results.values())]
    by_regime = {state: [name for name in methods if all(qualified(result["by_regime"][state], name) for result in results.values())]
                 for state in score.STATES}
    write_json(OUT, {**settings, "status": "settled", "observed_at_kst": kst_now().isoformat(),
                     "sources": {**sources, **exact_refs, "new_disagreements_sha256": gap_sha}, "proposal_coverage": coverage,
                     "fit": {"before_2025": early_receipts, "before_2026": final_receipts}, "prior_rules": rules,
                     "heldout_results": results, "passes_all_samples": passed, "passes_all_samples_by_regime": by_regime,
                     "protocol": "Add older original-proposal contracts with exact paid returns on both sides and closed-hour inputs. "
                                 "Exclude overlap with the earlier registered training windows. Compare adding those selected contracts "
                                 "with replacing the additional random contracts used for label expansion. Use only the earlier 2025 "
                                 "forward scores to qualify any regime cuts, and assess the three unchanged 2026 settled calendars."})
    print("Extra paid proposals and qualifying approaches", coverage, passed, by_regime, flush=True)


if __name__ == "__main__":
    run()
