"""Learn the order of exact four-hour win scores from comparable settled Binance clocks."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

import score_entry_binance_candle_funded_joint_score_calibration as joint
from score_entry_binance_candle_funded_liquidity_loss_score import GROUPS, contrast, original_at_selected_counts
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


OUT = joint.OUT.with_stem("score_entry_binance_candle_funded_ordered_calibration")
ORIGIN, SELECT = joint.ORIGIN, joint.selection
BASE = joint.INCUMBENT
METHODS = {"joint_log_loss": 0., "joint_with_win_order": 1.}
PAIR_CONTEXT = ("cohort", "block_start", "market_regime")
ORDER_CONTEXT = ("cohort", "market_regime", "verdict")


def design(rows):
    movement, direction = joint.design(rows, interaction=True)
    original = rows[["p_long", "p_short"]].to_numpy(dtype=float)
    calibrated = joint.prior_probabilities(rows)[:, 1:]
    total = original.sum(axis=1)
    if not np.isfinite(original).all() or (original < 0.).any() or (total > 1. + 1e-10).any():
        raise ValueError("The published raw movement and direction heads must give valid class probabilities")
    calibrated_move = calibrated.sum(axis=1)
    original_long = np.divide(original[:, 0], total, out=np.full(len(rows), .5), where=total > 0.)
    calibrated_long = np.divide(calibrated[:, 0], calibrated_move, out=np.full(len(rows), .5), where=calibrated_move > 0.)
    move_gap = (joint.offsets(total) - joint.offsets(calibrated_move)).clip(-3., 3.) / 3.
    tilt_gap = (joint.offsets(original_long) - joint.offsets(calibrated_long)).clip(-3., 3.) / 3.
    strength = np.maximum(calibrated.max(axis=1) - TARGET, 0.) / (1. - TARGET)
    states = np.column_stack([rows.market_regime.eq(state) for state in joint.CALIBRATION.STATES])
    direction_strength = strength * (2. * calibrated_long - 1.)
    return (np.column_stack([movement, move_gap, strength, states * strength[:, None]]),
            np.column_stack([direction, tilt_gap, states * tilt_gap[:, None], direction_strength,
                             states * direction_strength[:, None]]))


def ordered_pairs(rows, weight, results, priors):
    pairs = {}
    groups = rows.groupby(list(PAIR_CONTEXT), sort=False).indices.values()
    for side in (1, 2):
        parts = []
        for members in groups:
            winners = members[results[members] == side]
            losers = members[results[members] != side]
            if not len(winners) or not len(losers):
                continue
            first, second = np.repeat(winners, len(losers)), np.tile(losers, len(winners))
            mass = weight[first] * weight[second]
            mass *= 1. + (np.maximum(priors[first, side], priors[second, side]) >= TARGET)
            mass *= min(weight[winners].sum(), weight[losers].sum()) / mass.sum()
            parts.append((first, second, mass))
        if parts:
            pairs[side] = tuple(np.concatenate(column) for column in zip(*parts, strict=True))
    return pairs


def joint_loss(params, prior, movement, direction, labels, weights, pairs, order_weight, penalty):
    z = joint.logits(prior, movement, direction, params)
    log_probability = z - logsumexp(z, axis=1, keepdims=True)
    target = -weights @ (labels * log_probability).sum(axis=1) + .5 * (penalty @ params ** 2)
    gradient = (np.exp(log_probability) - labels) * weights[:, None]
    for side, (winners, losers, mass) in pairs.items():
        opposite = 3 - side
        nonwin = np.logaddexp(z[:, 0], z[:, opposite])
        odds = z[:, side] - nonwin
        advantage = odds[winners] - odds[losers]
        target += order_weight * (mass @ np.logaddexp(0., -advantage))
        sensitivity = order_weight * mass * expit(-advantage)
        by_row = (np.bincount(losers, weights=sensitivity, minlength=len(z))
                  - np.bincount(winners, weights=sensitivity, minlength=len(z)))
        gradient[:, side] += by_row
        gradient[:, 0] -= by_row * np.exp(z[:, 0] - nonwin)
        gradient[:, opposite] -= by_row * np.exp(z[:, opposite] - nonwin)
    derivative = np.r_[movement.T @ (gradient[:, 1] + gradient[:, 2]), direction.T @ (gradient[:, 1] - gradient[:, 2])]
    return float(target), derivative + penalty * params


def fit(rows, order_weight, *, design_fn=design):
    movement, direction = design_fn(rows)
    penalty = np.full(movement.shape[1] + direction.shape[1], 2. * MIN_CALIBRATION)
    penalty[[0, movement.shape[1]]] = .5 * MIN_CALIBRATION
    initial = np.zeros(len(penalty))
    if rows.empty:
        return initial, {}
    priors = joint.prior_probabilities(rows)
    classes = joint.joint_target(rows)
    weights = joint.weighted_windows(rows).to_numpy()
    pairs = ordered_pairs(rows, weights, classes, priors) if order_weight else {}
    args = joint.raw_logits(rows), movement, direction, np.eye(3)[classes], weights, pairs, order_weight, penalty
    result = minimize(joint_loss, initial, args=args, jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(f"Funded score ranking failed to converge: {result.message}")
    return result.x, {"LONG" if side == 1 else "SHORT": len(values[0]) for side, values in pairs.items()}


def score(rows, params, method, *, design_fn=design):
    z = joint.logits(joint.raw_logits(rows), *design_fn(rows), params)
    probability = np.exp(z - logsumexp(z, axis=1, keepdims=True))
    long, short = probability[:, 1], probability[:, 2]
    go_long = long >= short
    return rows.assign(p_calibrated_long=long, p_calibrated_short=short, probability=np.maximum(long, short),
                       verdict=np.where(go_long, "LONG", "SHORT"), net_pct=rows.long_net.where(go_long, rows.short_net), method=method)


def fit_as_of(tape, cutoff, method):
    prior = joint.AUDIT.recent(tape.loc[tape.cohort.isin(ORIGIN.TRAIN)], cutoff)
    params, pairs = fit(prior, METHODS[method])
    last_exit = prior.complete_at.max()
    return params, {"cutoff_kst": cutoff.isoformat(), "training_clocks": len(prior), "win_loss_pairs": pairs,
                    "latest_training_exit_kst": last_exit.isoformat() if pd.notna(last_exit) else None}


def forecasts(tape, frozen_dates):
    monthly, frozen, receipts = {BASE: tape}, {BASE: tape}, {}
    for method in METHODS:
        fitted = {cutoff: fit_as_of(tape, cutoff, method) for cutoff in sorted(set(tape.block_start) | set(frozen_dates))}
        by_month = [score(group, fitted[month][0], method) for month, group in tape.groupby("block_start")]
        monthly[method] = pd.concat(by_month).sort_index()
        frozen[method] = {cutoff: score(tape.loc[tape.signal_at.ge(cutoff)], fitted[cutoff][0], method) for cutoff in frozen_dates}
        receipts[method] = {cutoff.isoformat(): evidence for cutoff, (_, evidence) in fitted.items()}
    return monthly, frozen, receipts


def compare(baseline, rated):
    direction = baseline.verdict.eq("LONG")
    fixed = rated.assign(verdict=baseline.verdict, net_pct=baseline.net_pct,
                         probability=rated.p_calibrated_long.where(direction, rated.p_calibrated_short))
    selected = fixed.loc[fixed.probability.ge(TARGET)]
    control = original_at_selected_counts(baseline, selected)
    changed = rated.verdict.ne(baseline.verdict)
    return {"forecast_quality": joint.diagnostics(rated), "direction_changes": int(changed.sum()),
            "net_delta_on_flipped_clocks_pct": float((rated.net_pct - baseline.net_pct).loc[changed].sum()),
            "same_original_direction_order": joint.concordance(fixed, ORDER_CONTEXT),
            "same_original_direction_above_55_order": joint.concordance(selected, ORDER_CONTEXT),
            "same_original_direction_above_55": contrast(selected, control),
            "allow_direction_change_above_55": SELECT.evaluate(baseline, rated, rated.loc[rated.probability.ge(TARGET)])}


def run():
    tape, costs, source = joint.read_tapes()
    tape = tape.assign(probability=tape[list(joint.PRIOR)].max(axis=1), method=BASE)
    boundaries = ORIGIN.BEFORE_2025, ORIGIN.BEFORE_2026
    monthly, frozen, receipts = forecasts(tape, boundaries)
    in_2026 = tape.signal_at.ge(boundaries[1])
    separate = in_2026 & tape.cohort.eq(joint.CALIBRATION.TRANSFER)
    main = in_2026 & tape.cohort.isin(SELECT.frontier.INDEPENDENT)
    extension = tape.cohort.str.startswith("new_quote_")
    samples = {"independent_2025": (boundaries[0], tape.cohort.isin(ORIGIN.new_year.NEW.values())),
               "independent_2026": (boundaries[1], main), "independent_quote_extension_2026": (boundaries[1], extension),
               "combined_independent_2026": (boundaries[1], main | extension), "separate_2026": (boundaries[1], separate)}
    results = {}
    policy_months = {m: SELECT.select_rules(monthly, m) for m in sorted(tape.loc[main | extension, "block_start"].unique())}
    for name, (cutoff, mask) in samples.items():
        rows = tape.loc[mask]
        rated = {BASE: rows, **{method: variants[cutoff].loc[rows.index] for method, variants in frozen.items() if method != BASE}}
        static = {method: compare(rows, forecast) for method, forecast in rated.items()}
        regimes = {state: {method: compare(group, forecast.loc[group.index]) for method, forecast in rated.items()}
                   for state, group in rows.groupby("market_regime")}
        result = {"clocks": len(rows), "fixed_before_kst": cutoff.isoformat(), "fixed_methods": static, "by_regime": regimes}
        if cutoff == boundaries[1] and name != "separate_2026":
            offered, chosen = SELECT.apply_rules(monthly, rows, policy_months, "select_model")
            result["monthly_earlier_certified_policy"] = SELECT.evaluate(rows, offered, chosen)
        results[name] = result
        print(name, {method: (r["same_original_direction_order"]["score_order_pct"],
                              r["same_original_direction_above_55"]["selected"]["verified"]["n"],
                              r["allow_direction_change_above_55"]["selected"]["financial"]["verified"]["win_pct"])
                     for method, r in static.items()}, flush=True)
    write_json(OUT, {**costs, "observed_at_kst": kst_now().isoformat(), "sources": source, "score_floor": TARGET,
                     "fit": receipts, "monthly_rule_evidence": {month.isoformat(): note for month, note in policy_months.items()},
                     "results": results, "rank_comparison_groups": GROUPS,
                     "protocol": ("Fit a three-class long-win, short-win or no-win score to exact four-hour funded outcomes. Compare "
                                  "the same design using joint log loss alone or with a weighted win/loss ordering term. Pairs share a "
                                  "cohort, regime, direction and month, with group mass capped by its minority outcome's weight. "
                                  "Freeze coefficients before each independent test year. Separately update calibrated scores and select "
                                  "approved market rules each month using earlier settled development cohorts only. Read back the "
                                  "same incumbent directions before allowing direction changes. Costs and fills stay fixed. The held-out "
                                  "calendars have been used in earlier analyses.")})


if __name__ == "__main__":
    run()
