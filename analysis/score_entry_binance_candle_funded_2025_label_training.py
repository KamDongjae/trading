"""Train with independently priced 2025 contracts and test on locked 2026 calendars."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_exit_paper as paper
import score_entry_binance_candle_funded_enlarged_seed_threshold_replay as earlier
import score_entry_binance_candle_funded_proposal_label_training as proposals
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


SCORE, BLEND, STUDY, REPLAY = proposals.score, proposals.blend, proposals.STUDY, proposals.REPLAY
OUT = SCORE.OUT.with_stem("score_entry_binance_candle_funded_2025_label_training")
EXTRA = "additional_2025_paid"
MODELS = ("original", "registered_training", "with_2025_labels", "with_sample_weighted_2025_labels")
FEATURES = SCORE.expansion.FEATURES


def additional_features(settings, sources, timing, early, pool):
    tape, receipt = earlier.additional_paid(settings, sources, timing)
    extra = STUDY.FRESH.score_features(tape, tape.iloc[:0], since=REPLAY.BEFORE_2025)
    key = BLEND.KEYS
    if (len(extra) != len(tape) or extra.duplicated(key).any()
            or not pd.MultiIndex.from_frame(tape[key]).isin(pd.MultiIndex.from_frame(extra[key])).all()):
        raise ValueError("Reconstruct every sealed 2025 contract with the same closed-hour inputs")
    if not np.isfinite(extra[FEATURES]).all(axis=None):
        raise ValueError("The 2025 supervised positions need finite closed-hour features")
    frozen = SCORE.expansion.fit_label_model(early, "funded_label")
    with threadpool_limits(limits=1):
        predicted = frozen.predict_proba(extra[FEATURES])
    if not np.allclose(predicted[:, 1:], extra[BLEND.EXACT], rtol=0., atol=1e-10):
        raise ValueError("The reconstructed features must reproduce the sealed pre-2025 forecasts")

    times = ["timestamp", "complete_at"]
    blocked = SCORE.expansion.EXTREME.EXCLUSION.merge_windows(pool[times].drop_duplicates())
    if len(SCORE.expansion.TOP.balanced.without_overlap(extra, blocked)) != len(extra):
        raise ValueError("The old training windows and additional 2025 windows must be disjoint")
    if (extra.long_net.gt(0.) & extra.short_net.gt(0.)).any():
        raise ValueError("The paid directional labels must be mutually exclusive")
    labels = SCORE.AUDIT.label(extra.long_net, extra.short_net)
    return extra.assign(funded_label=labels, scope=EXTRA), receipt


def sample_weights(rows):
    weights = weighted_windows(rows)
    corrected = weights.copy()
    added = rows.scope.eq(EXTRA)
    if added.any():
        corrected.loc[added] *= np.where(rows.loc[added, "selection_basis"].eq("low_score_check"), 4., 1.)
        corrected.loc[added] *= weights.loc[added].sum() / corrected.loc[added].sum()
    return weights, corrected


def project(base, extra, future, cutoff, *, locked_model=None):
    if future.signal_at.lt(cutoff).any():
        raise ValueError("Score only signals at or after the training cutoff")
    mixed = pd.concat([base, extra], ignore_index=True)
    proofs = {"registered_training": SCORE.fit_receipt(base, cutoff), "with_2025_labels": SCORE.fit_receipt(mixed, cutoff)}
    weights, corrected = sample_weights(mixed)
    added = mixed.scope.eq(EXTRA)
    proofs["with_sample_weighted_2025_labels"] = {**proofs["with_2025_labels"],
                                                 "low_score_inclusion_probability": .25,
                                                 "total_extra_window_weight": float(weights.loc[added].sum())}
    models = {"registered_training": locked_model if locked_model is not None else SCORE.expansion.fit_label_model(base, "funded_label"),
              "with_2025_labels": SCORE.expansion.fit_label_model(mixed, "funded_label", sample_weight=weights),
              "with_sample_weighted_2025_labels": SCORE.expansion.fit_label_model(mixed, "funded_label", sample_weight=corrected)}
    with threadpool_limits(limits=1):
        forecasts = {name: SCORE.AUDIT.revised(future, model.predict_proba(future[FEATURES])) for name, model in models.items()}
    return {"original": future, **forecasts}, proofs


def prior_forecasts(pool, calibration, extra):
    cutoff = REPLAY.BEFORE_2026
    lag = REPLAY.joint.AUDIT.SETTLEMENT_LAG
    future = pd.concat([calibration, extra], ignore_index=True).sort_values("timestamp")
    result = {name: [] for name in MODELS}
    fit_by_month = {}
    for month, part in future.groupby("block_start"):
        base = pool.loc[(pool.complete_at + lag).lt(month)]
        known = extra.loc[(extra.complete_at + lag).lt(month)]
        rated, fit = project(base, known, part, month)
        for name, frame in rated.items():
            result[name].append(frame)
        fit_by_month[month.isoformat()] = {"held_clocks": len(part), **fit}
    SCORE.fit_receipt(future, cutoff)
    return {name: pd.concat(parts).sort_values("timestamp") for name, parts in result.items()}, fit_by_month


def run():
    settings, sources, reference, original, pool = SCORE.study_data()
    early, calibration, held, timing = SCORE.chronological_sets(original, pool)
    extra, receipt = additional_features(settings, sources, timing, early, pool)
    print("Feature reproduction verified for added 2025 positions", len(extra), flush=True)
    prior, monthly_fit = prior_forecasts(pool, calibration, extra)
    rules = REPLAY.choose_rules(prior)
    _, registered, _ = SCORE.expansion.TOP.pairs.inputs(SCORE.expansion.TOP.pairs.paper.PLAN)
    locked = paper.load(registered["metadata"])
    if locked is None or locked["metadata"]["expanded_training_sha256"] != sources["expanded_training_sha256"]:
        raise ValueError("The control needs the unchanged registered exact-label model")
    gap, gap_sha = BLEND.newly_priced(registered, locked)
    held = pd.concat([held, gap], ignore_index=True).sort_values("timestamp")
    if held.timestamp.shift(-1).lt(held.complete_at).any() or set(held.scope) != {"disjoint_archive", "top_sides", "unrecorded_disagreements"}:
        raise ValueError("Use the three unchanged 2026 calendars with distinct four-hour positions")
    forecasts, final_fit = project(pool, extra, held, REPLAY.BEFORE_2026, locked_model=locked["model"])
    results = {name: proposals.evaluate(rows, {method: values.loc[rows.index] for method, values in forecasts.items()}, rules,
                                        reference["heldout_results"].get(name)) for name, rows in held.groupby("scope")}

    def qualified(evidence, name):
        arm = evidence["earlier_selected"] if name == "earlier_selected" else evidence["fixed"][name]
        return arm["passes_score_win_and_profit"]

    methods = (*MODELS, "earlier_selected")
    passed = [name for name in methods if all(qualified(result, name) for result in results.values())]
    by_regime = {state: [name for name in methods if all(qualified(result["by_regime"][state], name) for result in results.values())]
                 for state in SCORE.STATES}
    write_json(OUT, {**settings, "status": "settled", "observed_at_kst": kst_now().isoformat(),
                     "sources": {**sources, "new_disagreements_sha256": gap_sha}, "proposal_coverage": receipt,
                     "expanded_revision": locked["metadata"]["revision"], "fit": {"monthly_2025": monthly_fit, "before_2026": final_fit},
                     "prior_rules": rules, "heldout_results": results, "passes_all_samples": passed, "passes_all_samples_by_regime": by_regime,
                     "test_clocks_by_regime": {scope: rows.market_regime.value_counts().reindex(SCORE.STATES, fill_value=0).to_dict()
                                               for scope, rows in held.groupby("scope")},
                     "protocol": "Train on both-direction paid 2025 labels with the same closed-hour features and fit used by the exact-label control. "
                                 "Compare unweighted additions and additions adjusted for the archived one-quarter sampling of low-score agreements, "
                                 "keeping the additional total window weight fixed between models. Score each 2025 month from earlier settled labels only. "
                                 "Choose any regime rules on those monthly forecasts before checking the three independent 2026 archives. "
                                 "The third archive is selected on disagreement between the two registered models."})
    print("Qualifying score models and prior rules", passed, by_regime, flush=True)


if __name__ == "__main__":
    run()
