"""Split the exact paid outcome into movement and conditional direction."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_label_training_expansion as expansion
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


REPLAY, STUDY, AUDIT = expansion.REPLAY, expansion.STUDY, expansion.audit
OUT = expansion.OUT.with_stem("score_entry_binance_candle_funded_factorized_score")
STATES = REPLAY.STATES
MODELS = ("original", "multinomial", "factorized", "factorized_by_regime")
SWAPS = ("registered_movement_fitted_direction", "fitted_movement_registered_direction")
CONTEXT_RETURNS = ("r24", "btc_r4", "relative4")
COSTS = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")


def design(rows, by_regime):
    base = rows[expansion.FEATURES]
    if not by_regime:
        return base
    states = pd.get_dummies(rows.market_regime, dtype=float).reindex(columns=STATES, fill_value=0.)
    local = {f"{state}_{feature}": states[state] * base[feature] for state in STATES for feature in CONTEXT_RETURNS}
    return pd.concat([base, states, pd.DataFrame(local, index=rows.index)], axis=1)


def binary_fit(features, label, weight):
    if label.nunique() != 2:
        raise ValueError("Both paid outcomes are necessary to fit each stage")
    return make_pipeline(StandardScaler(), LogisticRegression(C=.18, max_iter=300)).fit(
        features, label, logisticregression__sample_weight=weight)


def movement_and_direction(rows):
    move = rows.p_calibrated_long.add(rows.p_calibrated_short)
    direction = rows.p_calibrated_long.div(move.where(move.gt(0.), 1.)).where(move.gt(0.), .5)
    return move, direction


def three_way(rows, move, long):
    return AUDIT.revised(rows, np.column_stack([1. - move, move * long, move * (1. - long)]))


def forecasts(prior, held):
    if set(prior.funded_label) != {0, 1, 2} or not set(prior.market_regime).union(held.market_regime).issubset(STATES):
        raise ValueError("The score needs all exact funded outcomes and recognized market regimes")
    win = prior.funded_label.ne(0)
    weight = weighted_windows(prior)
    results = {"original": held}
    with threadpool_limits(limits=1):
        multinomial = expansion.fit_label_model(prior, "funded_label")
        results["multinomial"] = AUDIT.revised(held, multinomial.predict_proba(held[expansion.FEATURES]))
        for name in MODELS[2:]:
            by_regime = name == "factorized_by_regime"
            train, current = design(prior, by_regime), design(held, by_regime)
            moves = binary_fit(train, win, weight).predict_proba(current)[:, 1]
            up = binary_fit(train.loc[win], prior.loc[win, "funded_label"].eq(1), weight.loc[win]).predict_proba(current)[:, 1]
            results[name] = three_way(held, moves, up)
    return results


def fit_receipt(rows, boundary):
    if not (rows.complete_at + REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(boundary).all():
        raise ValueError("Fit and threshold selection require outcomes settled before the next sample")
    return {"positions": len(rows), "clocks": rows.signal_at.nunique(), "cutoff_kst": boundary.isoformat(),
            "latest_exit_kst": rows.complete_at.max().isoformat()}


def evaluate(original, scored, rules, published):
    evidence = REPLAY.evaluate(original, scored, rules)
    for side, baseline in (("original", "original"), ("multinomial", "funded_training")):
        observed = evidence["fixed"][side]["selected"]["verified"]
        expected = published["fixed"][baseline]["selected"]["verified"]
        if not all(np.isclose(observed[key], expected[key], atol=1e-10, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
            raise ValueError("The unchanged entry model must reproduce its funded comparison on every clock")
    for method, rows in scored.items():
        decisive = rows.funded_label.ne(0)
        move, conditional_long = movement_and_direction(rows)
        evidence["fixed"][method]["stage_brier"] = {"paid_movement": float((move - decisive).pow(2).mean()),
                                                    "conditional_long": float((conditional_long.loc[decisive]
                                                                              - rows.loc[decisive, "funded_label"].eq(1)).pow(2).mean())}
    registered_move, registered_long = movement_and_direction(original)
    fitted_move, fitted_long = movement_and_direction(scored["factorized"])
    swapped = (three_way(original, registered_move, fitted_long), three_way(original, fitted_move, registered_long))
    evidence["exploratory_component_swaps"] = {name: REPLAY.assess(original, rows, rows.loc[rows.probability.ge(TARGET)])
                                                for name, rows in zip(SWAPS, swapped, strict=True)}
    return evidence


def study_data():
    existing, settings, refs = AUDIT.concentration.candidates()
    prior_raw, expanded_raw = AUDIT.OUT.read_bytes(), expansion.OUT.read_bytes()
    original_labels, expanded = map(json.loads, (prior_raw, expanded_raw))
    inputs = {"expanded_training_sha256": sha256(expanded_raw).hexdigest(), "exact_labels_sha256": sha256(prior_raw).hexdigest()}
    if (expanded["status"] != "settled" or any(expanded[key] != settings[key] for key in ("revision", *COSTS))
            or expanded["sources"]["existing_label_audit_sha256"] != inputs["exact_labels_sha256"]
            or any(expanded["sources"][key] != value for key, value in refs.items())):
        raise ValueError("Use only the unchanged exact, expanded source and registration")
    original = expansion.paired_history(existing, original_labels)
    prior = original.loc[original.scope.eq("prior")]
    additional = STUDY.CALIBRATION.history.intervals(pd.DataFrame(expanded["label_receipts"]).assign(scope="training_expansion"))
    pool = pd.concat([prior, additional], ignore_index=True)
    return settings, inputs, expanded, original, pool


def chronological_sets(original, pool):
    prior = original.loc[original.scope.eq("prior")]
    preceding_year, test_year = REPLAY.BEFORE_2025, REPLAY.BEFORE_2026
    fit = pool.loc[(pool.complete_at + REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(preceding_year)]
    calibration = prior.loc[prior.signal_at.ge(preceding_year)]
    timing = {"fit_before_2025": fit_receipt(fit, preceding_year), "rule_evidence": fit_receipt(calibration, test_year),
              "fit_before_2026": fit_receipt(pool, test_year)}
    held = original.loc[~original.scope.eq("prior")].sort_values("timestamp")
    if (set(held.scope) != {"disjoint_archive", "top_sides"} or held.signal_at.lt(test_year).any()
            or held.timestamp.shift(-1).lt(held.complete_at).any()):
        raise ValueError("Both evaluation groups must preserve distinct 2026 position windows")
    return fit, calibration, held, timing


def run():
    settings, inputs, expanded, original, pool = study_data()
    fit, calibration, held, timing = chronological_sets(original, pool)
    rules = REPLAY.choose_rules(forecasts(fit, calibration))
    predictions = forecasts(pool, held)
    results = {scope: evaluate(rows, {name: model.loc[rows.index] for name, model in predictions.items()}, rules,
                               expanded["heldout_results"][scope]) for scope, rows in held.groupby("scope")}
    passes = [name for name in (*MODELS, "earlier_selected") if all(
        (evidence["earlier_selected"] if name == "earlier_selected" else evidence["fixed"][name])["passes_score_win_and_profit"]
        for evidence in results.values())]
    write_json(OUT, {**settings, "status": "settled", "observed_at_kst": kst_now().isoformat(), "sources": inputs,
                     "probability_floor": TARGET, "fit": timing, "prior_rules": rules, "heldout_results": results,
                     "passes_both_samples": passes,
                     "protocol": "Fit both paid-movement and conditional-direction probabilities from exact outcomes. Multiply to get "
                                 "the probability of each profitable direction, preserving a separate neither class. Check pooled and "
                                 "regularized market-regime coefficients against a matched multinomial model. Choose any regime cut from "
                                 "2025 predictions trained before 2025. Refit the score from pre-2026 outcomes only. The 2026 comparison "
                                 "reuses the two distinct published settlement calendars. Component swaps isolate the observed 2026 "
                                 "movement versus direction errors and are exploratory. They cannot select an earlier rule or pass this audit."})
    print("Factorized scores passing both exact 2026 samples", passes, flush=True)


if __name__ == "__main__":
    run()
