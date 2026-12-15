"""Calibrate joint-direction confidence on earlier out-of-time paired predictions."""

from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

import score_entry_binance_candle_funded_joint_exclusive_direction as exclusive
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


BASE, CHOICE, PRIOR, SCORE, STUDY = exclusive.BASE, exclusive.CHOICE, exclusive.PRIOR, exclusive.SCORE, exclusive.STUDY
SHADOW, CONTEXT = exclusive.shadow, exclusive.experiment.context
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_joint_reliability")
METHODS = ("pooled_reliability", "regime_side_reliability")
FLOORS = (0., .75)
BANDS = (0., .45, .55, .60, .65, .70, .80, 1.)


def long_share(rows):
    both = rows[f"{BASE}_both"]
    mass = (exclusive.experiment.opportunity(rows) - both).clip(lower=0.)
    return (rows[f"{BASE}_long"] - both).div(mass.where(mass.gt(0.))).fillna(.5).clip(0., 1.)


def design(rows, contextual):
    original = long_share(rows)
    long = original.ge(.5)
    confidence = original.where(long, 1. - original)
    matrix = pd.DataFrame({"intercept": 1., "slope": offsets(confidence)}, index=rows.index)
    if contextual:
        matrix["long_side"] = long.astype(float)
        for state in SCORE.STATES:
            active = rows.market_regime.eq(state)
            matrix[f"state_{state}"] = active.astype(float)
            matrix[f"long_{state}"] = (active & long).astype(float)
    return matrix, long


def fit(past, contextual):
    initial_long, initial_short = exclusive.label(past)
    decisive = initial_long.ne(initial_short)
    matrix, long = design(past.loc[decisive], contextual)
    y = initial_long.loc[decisive].eq(long).astype(float).to_numpy()
    weight = weighted_windows(past).loc[decisive].to_numpy()
    x = matrix.to_numpy()
    center = np.r_[0., 1., np.zeros(x.shape[1] - 2)]
    penalty = np.r_[2., 8., np.full(x.shape[1] - 2, 12.)]

    def objective(beta):
        eta = x @ beta
        diff = beta - center
        cost = np.dot(weight, np.logaddexp(0., eta) - eta * y)
        grad = x.T @ (weight * (expit(eta) - y))
        return cost + .5 * np.dot(penalty, diff ** 2), grad + penalty * diff

    bounds = [(None, None), (0., None), *[(None, None)] * (x.shape[1] - 2)]
    result = minimize(objective, center, jac=True, bounds=bounds, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"The monotone paired calibration did not converge: {result.message}")
    return result.x, {"exclusive_outcomes": int(decisive.sum()), "coefficients": dict(zip(matrix.columns, result.x.tolist(), strict=True))}


def forecasts(known, offered):
    base = long_share(offered)
    any_win = exclusive.experiment.opportunity(offered)
    both = offered[f"{BASE}_both"]
    mass = (any_win - both).clip(lower=0.)
    result = offered.assign(**{f"{BASE}_exclusive_long": base})
    fits = {}
    for index, method in enumerate(METHODS):
        params, fits[method] = fit(known, bool(index))
        matrix, long = design(offered, bool(index))
        confidence = pd.Series(expit(matrix.to_numpy() @ params), index=offered.index)
        direction = confidence.where(long, 1. - confidence)
        a, b = both + mass * direction, both + mass * (1. - direction)
        if not np.allclose(a + b - both, any_win, rtol=0., atol=1e-10):
            raise ValueError("Calibrate directional strength without changing the original joint opportunity")
        result = result.assign(**{f"{method}_long": a, f"{method}_short": b, f"{method}_exclusive_long": direction})
    return result, fits


def historical_predictions(earlier):
    walk, receipts = [], []
    for month, rows in earlier.groupby("block_start", sort=True):
        if month.month < 5:
            continue
        available = earlier.loc[(earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(month)]
        receipts.append({**SCORE.fit_receipt(available, month), "calibration_clocks": len(rows)})
        walk.append(CHOICE.train(available, rows))
    if not walk:
        raise ValueError("Use only earlier monthly forecasts to calibrate the deployed score")
    return pd.concat(walk).sort_values("signal_at"), receipts


def bands(rows, method):
    scored = CHOICE.choose(rows, method, 0., False)
    labels = pd.cut(scored.probability, BANDS, right=False, include_lowest=True)
    return {f"{state}/{side}/{bucket}": {"n": len(group), "estimated_win_pct": 100. * float(group.probability.mean()),
                                          "realized_win_pct": 100. * float(group.net_pct.gt(0.).mean())}
            for (state, side, bucket), group in scored.groupby(["market_regime", "verdict", labels], observed=True)}


def evaluate(scored):
    methods = (BASE, *METHODS)
    comparisons = {state: {method: {f"{cut:.2f}": exclusive.compare(rows, method, cut) for cut in FLOORS} for method in methods}
                   for state, rows in {"all": scored, **{state: scored.loc[scored.market_regime.eq(state)] for state in SCORE.STATES}}.items()}
    return comparisons, {method: bands(scored, method) for method in methods}


def run():
    directional_raw, rare_raw = (path.read_bytes() for path in (PRIOR.OUT, CONTEXT.rare.OUT))
    directional, rare = map(json.loads, (directional_raw, rare_raw))
    model = SHADOW.load(joblib.load(SHADOW.universe.PLAN)["metadata"])
    if model is None:
        raise ValueError("Use the frozen paired candidate model as the control")
    meta = model["metadata"]
    if (meta["directional_source_sha256"] != sha256(directional_raw).hexdigest() or meta["replay_sha256"] != sha256(rare_raw).hexdigest()
            or directional["status"] != "settled" or rare["status"] != "settled"
            or any(meta[key] != directional[key] or meta[key] != rare[key] for key in SHADOW.universe.COSTS)):
        raise ValueError("Keep the frozen histories and execution costs of the already-registered paired forecast")
    pairs = CHOICE.pair(CHOICE.rescore.inputs(CONTEXT.observations(directional, rare)))
    earlier = pairs.loc[pairs.calendar.eq("prior_2025")]
    held = pairs.loc[~pairs.calendar.eq("prior_2025")]
    before = SCORE.REPLAY.BEFORE_2026
    if SCORE.fit_receipt(earlier, before) != meta["fit"] or set(held.calendar) != set(PRIOR.CALENDARS[1:]):
        raise ValueError("Use the original 2025 pairs and both immutable priced 2026 evaluation archives")
    reference, walks = historical_predictions(earlier)
    fit_cut = SCORE.fit_receipt(reference, before)
    scored, fits = forecasts(reference, CHOICE.forecast(model["model"], held))
    results, scores = {}, {}
    for calendar, rows in scored.groupby("calendar"):
        results[calendar], scores[calendar] = evaluate(rows)
    repeated = {state: [f"{method}/{cut:.2f}" for method in METHODS for cut in FLOORS if all(
        part[state][method][f"{cut:.2f}"]["passes_with_same_count_improvement"] for part in results.values()
    )] for state in SCORE.STATES}
    write_json(OUT, {**{key: directional[key] for key in ("revision", "expanded_revision", *SHADOW.universe.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "joint_revision": meta["revision"], "fit": fit_cut,
                     "sources": {key: meta[key] for key in ("directional_source_sha256", "replay_sha256")},
                     "fit_by_month_2025": walks, "calibration_fits": fits, "prior_score_bands": bands(reference, BASE),
                     "heldout_results": results, "heldout_score_bands": scores, "passes_both_calendars_by_regime": repeated,
                     "protocol": ("Fit monotone pooled or partially pooled market-regime and preferred-side reliability on monthly "
                                  "out-of-time 2025 forecasts. Reallocate only the exclusive win probability and retain the identical "
                                  "any-win and both-win values. Freeze both mappings before the two already recorded 2026 sets. "
                                  "Report pointwise calibrated win rates, same-clock direction changes and matched-count net results.")})
    print("Joint score calibration", fit_cut, "passed by regime", repeated, flush=True)


if __name__ == "__main__":
    run()
