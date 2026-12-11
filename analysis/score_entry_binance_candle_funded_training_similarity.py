"""Reweight exact Binance labels toward the contracts selected by the incumbent."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_factorized_score as score
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


OUT = score.OUT.with_stem("score_entry_binance_candle_funded_training_similarity")
METHODS = ("original", "incumbent_labels_only", "all_labels", "regime_weighted", "feature_weighted")


def density_ratio(model, features, target_weight, sampled_weight):
    probability = model.predict_proba(features)[:, 1].clip(1e-8, 1. - 1e-8)
    return (probability / (1. - probability)) * (sampled_weight / target_weight)


def shape_weights(train, clocks):
    belongs = train.scope.eq("prior")
    if set(train.scope) != {"prior", "training_expansion"} or not train.index.is_unique:
        raise ValueError("Use only distinct earlier incumbent and additional exact label rows")
    target, donors = (clocks.loc[mask].groupby(train.market_regime).sum().reindex(score.STATES, fill_value=0.)
                      for mask in (belongs, ~belongs))
    state_ratio = (target / target.sum()).div((donors / donors.sum()).where(donors.gt(0.))).fillna(0.)
    regime_weight = clocks * train.market_regime.map(state_ratio).clip(upper=1.).where(~belongs, 1.)

    fields = score.design(train, by_regime=True)
    quarters = train.signal_at.dt.to_period("Q")
    similarity = pd.Series(index=train.index, dtype=float)
    for quarter in quarters.unique():
        check = quarters.eq(quarter)
        model = score.binary_fit(fields.loc[~check], belongs.loc[~check], clocks.loc[~check])
        similarity.loc[check] = density_ratio(model, fields.loc[check], clocks.loc[~check & belongs].sum(),
                                               clocks.loc[~check & ~belongs].sum())
    feature_weight = clocks * similarity.clip(upper=1.).where(~belongs, 1.)
    weights = {"all_labels": clocks, "regime_weighted": regime_weight, "feature_weighted": feature_weight}
    if any(not np.isfinite(weight).all() or weight.lt(0.).any() or weight.gt(clocks).any()
           or not weight.loc[belongs].equals(clocks.loc[belongs]) for weight in weights.values()):
        raise ValueError("Reweighting may only reduce the weight of additional label rows")

    def donor_support(weight):
        by_clock = weight.loc[~belongs].groupby(train.signal_at).sum()
        total = float(by_clock.sum())
        return {"total_weight": total, "effective_clocks": float(total ** 2 / np.square(by_clock).sum()) if total else 0.,
                "by_regime": weight.loc[~belongs].groupby(train.market_regime).sum().reindex(score.STATES, fill_value=0.).to_dict()}

    audit = {"held_quarter_source_auc": float(roc_auc_score(belongs, similarity, sample_weight=clocks)),
             "incumbent_weight_by_regime": target.to_dict(), "donor_weights": {name: donor_support(w) for name, w in weights.items()}}
    return weights, audit


def forecasts(train, held):
    results = {"original": held}
    with threadpool_limits(limits=1):
        weights, support = shape_weights(train, weighted_windows(train))
        cohorts = {"incumbent_labels_only": (train.loc[train.scope.eq("prior")], None),
                   **{name: (train, weight) for name, weight in weights.items()}}
        for name, (rows, weight) in cohorts.items():
            model = score.expansion.fit_label_model(rows, "funded_label", sample_weight=weight)
            probabilities = model.predict_proba(held[score.expansion.FEATURES])
            results[name] = score.AUDIT.revised(held, probabilities)
    return results, support


def evaluate(held, projections, prior_rules, published):
    result = score.REPLAY.evaluate(held, projections, prior_rules)
    controls = {"original": "original", "incumbent_labels_only": "funded_without_extra", "all_labels": "funded_training"}
    for model, comparison in controls.items():
        test = result["fixed"][model]["selected"]["verified"]
        baseline = published["fixed"][comparison]["selected"]["verified"]
        if not all(np.isclose(test[key], baseline[key], rtol=0., atol=1e-10) for key in ("n", "wins", "sum_net_pct")):
            raise ValueError("The unchanged controls must reproduce the exact admissions and settlements")
    return result


def run():
    settings, sources, expanded, original, pool = score.study_data()
    earlier, calibration, test, timing = score.chronological_sets(original, pool)
    predicted_2025, earlier_support = forecasts(earlier, calibration)
    rules = score.REPLAY.choose_rules(predicted_2025)
    predicted_2026, final_support = forecasts(pool, test)
    outcomes = {scope: evaluate(rows, {name: frame.loc[rows.index] for name, frame in predicted_2026.items()}, rules,
                                expanded["heldout_results"][scope]) for scope, rows in test.groupby("scope")}
    passed = [name for name in (*METHODS, "earlier_selected") if all(
        (item["earlier_selected"] if name == "earlier_selected" else item["fixed"][name])["passes_score_win_and_profit"]
        for item in outcomes.values())]
    write_json(OUT, {**settings, "status": "settled", "observed_at_kst": kst_now().isoformat(), "sources": sources,
                     "fit": timing, "score_floor": TARGET, "support": {"before_2025": earlier_support, "before_2026": final_support},
                     "prior_rules": rules, "heldout_results": outcomes, "passes_both_samples": passed,
                     "protocol": "Preserve the incumbent labels and original per-window weights. Cap each extra donor weight by its "
                                 "clock weight times either the incumbent-to-donor regime frequency ratio or a ratio estimated from "
                                 "pre-entry features. Fit the feature ratio outside each training quarter and without paid outcome "
                                 "labels. Fit scoring models on the earlier exact funded labels only. Select any regime cut on 2025 "
                                 "out-of-time scores, and validate unchanged on both published, non-overlapping 2026 settlement calendars."})
    print("Training similarity candidates passing both exact 2026 samples", passed, flush=True)


if __name__ == "__main__":
    run()
