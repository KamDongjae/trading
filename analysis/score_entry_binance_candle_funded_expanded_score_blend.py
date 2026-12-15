"""Combine original and exact-label joint probabilities with weights fixed before 2026."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_exit_paper as paper
import score_entry_binance_candle_funded_btc_score_blend as blend
import score_entry_binance_candle_funded_factorized_score as score
import score_entry_binance_candle_funded_unrecorded_direction as gaps
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


OUT = score.OUT.with_stem("score_entry_binance_candle_funded_expanded_score_blend")
METHODS = ("original", "exact_labels", "linear", "logarithmic", "logarithmic_by_regime")
KEYS = ["signal_at", "contract"]
HEADS = ["p_calibrated_long", "p_calibrated_short"]
EXACT = ["exact_long", "exact_short"]


def newly_priced(registered, locked):
    raw = gaps.OUT.read_bytes()
    saved = json.loads(raw)
    metadata = locked["metadata"]
    if (saved["status"] != "settled" or saved["expanded_revision"] != metadata["revision"]
            or saved["revision"] != metadata["parent_revision"] or any(saved[k] != metadata[k] for k in paper.COSTS)):
        raise ValueError("The recent outside-window receipts must preserve the selected model and costs")
    locked_rows = gaps.unaltered_plan(saved).set_index(KEYS).sort_index()
    paid = gaps.STUDY.CALIBRATION.history.intervals(pd.DataFrame(saved["settled_orders"])).set_index(KEYS).sort_index()
    chosen = paid.reset_index().rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    fields = [field for field in gaps.FIELDS if field not in KEYS]
    if not paid[fields].equals(locked_rows[fields]):
        raise ValueError("The priced positions must reproduce the saved signal and contract decisions")
    features = gaps.STUDY.FRESH.score_features(chosen, chosen.iloc[:0], since=gaps.prior.END)
    if len(features) != len(chosen) or features.duplicated(KEYS).any():
        raise ValueError("Every priced calendar gap must have its original closed-hour features")
    features = features.rename(columns=dict(zip(HEADS, EXACT, strict=True))).assign(origin=gaps.STUDY.ORIGIN.LIQUID)
    with threadpool_limits(limits=1):
        original = gaps.STUDY.fixed_calibration(gaps.STUDY.PAYOFF.predict_bands(registered["payoff"], features), registered["calibration"])
    if (not original.verdict.equals(original.original_side)
            or not np.allclose(original.probability, original.original_probability, rtol=0., atol=1e-10)
            or not np.allclose(original.net_pct, original.original_net_pct, rtol=0., atol=1e-10)):
        raise ValueError("Reconstruct the original chosen direction and score before combining forecasts")
    return original.assign(scope="unrecorded_disagreements"), sha256(raw).hexdigest()


def with_exact_heads(rows, model):
    with threadpool_limits(limits=1):
        forecasts = model.predict_proba(rows[score.expansion.FEATURES])
    return rows.assign(exact_long=forecasts[:, 1], exact_short=forecasts[:, 2])


def log_input(probability):
    return np.log(np.maximum(probability, np.finfo(float).eps))


def log_blend(original, exact, share):
    weights = np.asarray(share, dtype=float).reshape(-1, 1)
    logs = log_input(original) * (1. - weights) + log_input(exact) * weights
    return logs - logsumexp(logs, axis=1, keepdims=True)


def best_log_weight(loss):
    result = minimize_scalar(loss, bounds=(0., 1.), method="bounded")
    if not result.success:
        raise ValueError("The earlier held loss did not yield a probability weight")
    return float(min((0., 1., result.x), key=loss))


def fit(prior):
    original, exact = blend.distribution(prior, HEADS), blend.distribution(prior, EXACT)
    paid = score.REPLAY.joint.joint_target(prior)
    mass = weighted_windows(prior).to_numpy()
    delta = exact - original
    denominator = np.dot(mass, np.square(delta).sum(axis=1))
    if not denominator > 0.:
        raise ValueError("Earlier models need distinct funded probabilities to estimate a blend")
    linear = np.clip(np.dot(mass, ((np.eye(3)[paid] - original) * delta).sum(axis=1)) / denominator, 0., 1.)

    def losses(weight):
        return -log_blend(original, exact, weight)[np.arange(len(prior)), paid]

    def pooled_loss(weight):
        return np.average(losses(weight), weights=mass)

    pooled = best_log_weight(pooled_loss)
    regimes = {}
    for state in score.STATES:
        local = prior.market_regime.eq(state).to_numpy()
        weight = best_log_weight(lambda w: np.dot(mass[local], losses(w)[local]) + MIN_CALIBRATION * pooled_loss(w)) if local.any() else pooled
        regimes[state] = {"exact_label_weight": weight, "earlier_clocks": int(local.sum())}
    return {"linear": float(linear), "logarithmic": pooled, "logarithmic_by_regime": regimes}


def forecasts(rows, weights):
    original, exact = blend.distribution(rows, HEADS), blend.distribution(rows, EXACT)
    regime = rows.market_regime.map({state: item["exact_label_weight"] for state, item in weights["logarithmic_by_regime"].items()})
    p = {"linear": original + (exact - original) * weights["linear"],
         "logarithmic": np.exp(log_blend(original, exact, weights["logarithmic"])),
         "logarithmic_by_regime": np.exp(log_blend(original, exact, regime))}
    return {"original": rows, "exact_labels": score.AUDIT.revised(rows, exact),
            **{name: score.AUDIT.revised(rows, probability) for name, probability in p.items()}}


def assess(reference, projections):
    return {name: score.REPLAY.assess(reference, rows, rows.loc[rows.probability.ge(TARGET)]) for name, rows in projections.items()}


def run():
    settings, hashes, source, original, pool = score.study_data()
    earlier, calibration, test, timing = score.chronological_sets(original, pool)
    _, registered, _ = gaps.TOP.pairs.inputs(gaps.TOP.pairs.paper.PLAN)
    locked = paper.load(registered["metadata"])
    if locked is None or locked["metadata"]["expanded_training_sha256"] != hashes["expanded_training_sha256"]:
        raise ValueError("Retain the registered exact-label revision used by the previous experiments")
    earlier_model = score.expansion.fit_label_model(earlier, "funded_label")
    weights = fit(with_exact_heads(calibration, earlier_model))
    extra, extra_hash = newly_priced(registered, locked)
    held = pd.concat([with_exact_heads(test, locked["model"]), extra], ignore_index=True).sort_values("timestamp")
    if held.timestamp.shift(-1).lt(held.complete_at).any():
        raise ValueError("The three archives must retain independent four-hour clocks")
    evaluated = {}
    for scope, rows in held.groupby("scope"):
        methods = forecasts(rows, weights)
        results = assess(rows, methods)
        if scope in source["heldout_results"]:
            expected = source["heldout_results"][scope]["fixed"]["funded_training"]["selected"]["verified"]
            actual = results["exact_labels"]["selected"]["verified"]
            if not all(np.isclose(expected[k], actual[k], rtol=0., atol=1e-10) for k in ("n", "wins", "sum_net_pct")):
                raise ValueError("The exact-label control must reproduce its published admissions and cashflows")
        by_regime = {state: assess(group, {name: model.loc[group.index] for name, model in methods.items()})
                     for state, group in rows.groupby("market_regime")}
        evaluated[scope] = {"fixed_floor": results, "by_regime": by_regime}
    if set(evaluated) != {"disjoint_archive", "top_sides", "unrecorded_disagreements"}:
        raise ValueError("Each paid calendar needs its own out-of-time evidence")
    passes = [method for method in METHODS if all(item["fixed_floor"][method]["passes_score_win_and_profit"] for item in evaluated.values())]
    write_json(OUT, {**settings, "status": "settled", "observed_at_kst": kst_now().isoformat(), "sources": {**hashes, "new_disagreements_sha256": extra_hash},
                     "expanded_revision": locked["metadata"]["revision"], "fit": timing, "weights": weights,
                     "heldout_results": evaluated, "passes_all_samples": passes,
                     "protocol": "Choose both parent and exact-label probabilities before the 2025 weight fit. Use Brier loss for a linear "
                                 "pool and logarithmic loss for the geometric pool. Shrink separate regime weights toward earlier pooled evidence. "
                                 "Choose the more probable winning direction on the same contract and use the common 55-point gate. Evaluate both "
                                 "full 2026 calendars and separately evaluate the newer set restricted to original model disagreements."})
    print("Earlier-fit blends passing all held samples", passes, "weights", weights, flush=True)


if __name__ == "__main__":
    run()
