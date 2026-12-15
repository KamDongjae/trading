"""Fit four-hour signed returns in units of the exact funded break-even interval."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, stdtr, stdtrit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_four_action_calibration as calibration
import score_entry_binance_candle_funded_rank_two_switch as archive
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


PRIOR, STUDY, SCORE = calibration.PRIOR, calibration.STUDY, calibration.SCORE
OUT = calibration.OUTPUT.with_stem("score_entry_binance_candle_funded_return_scale")
DEGREES = 4.
LOW, HIGH = -.5, .5
REGIME_MODE = "regime_and_leader"
MODES = ("constant_adjustment", "conditional_volatility", "regime_tail_asymmetry")
PRESERVED_DIRECTION = "original_direction_share"
DIRECT_DIRECTION = "direct_direction_share"
METHODS = (*MODES, PRESERVED_DIRECTION, DIRECT_DIRECTION)


def paid_labels(rows, fee, slip):
    multiplier = (1. + slip) / (1. - slip)
    long_gap = rows.long_net_pct * multiplier / (100. * (1. - fee))
    short_gap = rows.short_net_pct / (100. * (1. + fee) * multiplier)
    width = -(long_gap + short_gap)
    midpoint = (long_gap - short_gap) / (2. * width)
    solved = STUDY.frontier.price_components(rows.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"}), fee, slip)
    if (not width.gt(0.).all() or not np.isfinite(midpoint).all()
            or not midpoint.gt(HIGH).eq(rows.long_net_pct.gt(0.)).all()
            or not midpoint.lt(LOW).eq(rows.short_net_pct.gt(0.)).all()):
        raise ValueError("The continuous funded return must reproduce both sides of the sealed trade's exact costs")
    return rows.assign(funded_return_in_cost_units=midpoint, raw_price_ratio=solved.raw_price_ratio)


def base_return(rows):
    heads = rows[list(calibration.HEADS)].to_numpy(dtype=float)
    if not np.isfinite(heads).all() or (heads < 0.).any() or (heads.sum(axis=1) > 1. + 1e-10).any():
        raise ValueError("The two archived scores must describe mutually exclusive funded wins")
    # Keep a small finite no-win mass for the inverse CDF on exact zeros or ones.
    long, short = (heads * (1. - 3e-5) + 1e-5).T
    lower, upper = stdtrit(DEGREES, short), stdtrit(DEGREES, 1. - long)
    scale = (HIGH - LOW) / (upper - lower)
    return LOW - lower * scale, np.log(scale)


def design(rows, mode):
    state = calibration.design(rows, REGIME_MODE)
    signed_momentum = np.tanh(rows[["r4", "relative24"]].to_numpy() / [4., 10.])
    location = np.column_stack([state, signed_momentum])
    spread = state[:, :1]
    if mode == "conditional_volatility":
        measures = rows[["sd24", "range24", "atr_pct"]].to_numpy()
        volatility = np.log((measures + [.15, .5, .2]) / [1., 5., 2.]).clip(-3., 3.)
        spread = np.column_stack([state, volatility])
    asymmetry = state[:, :1 + len(SCORE.STATES)] if mode == "regime_tail_asymmetry" else state[:, :0]
    return location, spread, asymmetry


def lower_tail(boundary, mean, log_scale, skew):
    difference = boundary - mean
    right = difference >= 0.
    side_skew = np.where(right, skew, -skew)
    mass = 2. * expit(2. * side_skew) * stdtr(DEGREES, -np.abs(difference) * np.exp(-log_scale - side_skew))
    return np.where(right, 1. - mass, mass)


def fit_distribution(past, mode):
    raw_mean, raw_log_scale = base_return(past)
    x, z, q = design(past, mode)
    weights = weighted_windows(past).to_numpy()
    outcome = past.funded_return_in_cost_units.to_numpy()
    loc_end = x.shape[1]
    scale_end = loc_end + z.shape[1]
    penalty = np.full(scale_end + q.shape[1], 12.)
    penalty[[0, loc_end]] = 3.

    def objective(coefficients):
        mean = raw_mean + x @ coefficients[:loc_end]
        log_scale = raw_log_scale + z @ coefficients[loc_end:scale_end]
        skew = q @ coefficients[scale_end:]
        distance = outcome - mean
        side = np.sign(distance)
        inv_scale = np.exp(-log_scale - side * skew)
        residual = distance * inv_scale
        square = residual ** 2
        denom = DEGREES + square
        log_loss = log_scale + np.logaddexp(skew, -skew) - np.log(2.) + .5 * (DEGREES + 1.) * np.log1p(square / DEGREES)
        loss = weights @ log_loss + .5 * (penalty @ coefficients ** 2)
        scale_gradient = (DEGREES + 1.) * square / denom
        gradient = np.r_[x.T @ (weights * -(DEGREES + 1.) * residual * inv_scale / denom),
                         z.T @ (weights * (1. - scale_gradient)), q.T @ (weights * (np.tanh(skew) - side * scale_gradient))]
        return loss, gradient + penalty * coefficients

    with threadpool_limits(limits=1):
        fitted = minimize(objective, np.zeros(len(penalty)), jac=True, method="L-BFGS-B", bounds=[(-2., 2.)] * len(penalty))
    if not fitted.success:
        raise RuntimeError(f"The {mode} funded return fit did not converge: {fitted.message}")
    return fitted.x


def forecast_return(offered, coefficients, mode):
    mean, log_scale = base_return(offered)
    test_x, test_z, test_q = design(offered, mode)
    loc_end = test_x.shape[1]
    scale_end = loc_end + test_z.shape[1]
    mean += test_x @ coefficients[:loc_end]
    log_scale += test_z @ coefficients[loc_end:scale_end]
    skew = test_q @ coefficients[scale_end:]
    long = 1. - lower_tail(HIGH, mean, log_scale, skew)
    short = lower_tail(LOW, mean, log_scale, skew)
    return offered.assign(calibrated_long=long, calibrated_short=short)


def preserve_direction(scored, baseline):
    """Keep the fitted chance of a funded win while retaining the reference side proportions."""
    fitted = scored[["calibrated_long", "calibrated_short"]].to_numpy(dtype=float)
    mass = baseline.sum(axis=1, keepdims=True)
    opportunity = fitted.sum(axis=1, keepdims=True)
    proportions = np.divide(baseline, mass, out=np.zeros_like(baseline), where=mass > 0.)
    combined = np.where(mass > 0., opportunity * proportions, fitted)
    return scored.assign(calibrated_long=combined[:, 0], calibrated_short=combined[:, 1])


def predict(past, offered):
    calibrations = {mode: forecast_return(offered, fit_distribution(past, mode), mode) for mode in MODES}
    direct = calibration.forecast(past, offered, REGIME_MODE)
    scored = calibrations["constant_adjustment"]
    calibrations[PRESERVED_DIRECTION] = preserve_direction(scored, offered[list(calibration.HEADS)].to_numpy(dtype=float))
    calibrations[DIRECT_DIRECTION] = preserve_direction(scored, direct[["calibrated_long", "calibrated_short"]].to_numpy(dtype=float))
    calibrations["direct"] = direct
    return {key: calibration.actions(rows) for key, rows in calibrations.items()}


def failure_counts(paid):
    right_price = np.where(paid.verdict.eq("LONG"), paid.raw_price_ratio.gt(1.), paid.raw_price_ratio.lt(1.))
    loss = paid.net_pct.le(0.)
    return {"wrong_price_direction_losses": int((loss & ~right_price).sum()),
            "right_price_direction_losses": int((loss & right_price).sum())}


def direction_order(actions):
    """Compare scores on the two funded directions of each identical contract and clock."""
    keys = ("signal_at", "contract")
    verified = actions.dropna(subset=["raw_score", "probability", "net_pct"])
    if verified.duplicated([*keys, "verdict"]).any():
        raise ValueError("A direction comparison needs at most one score per side of a contract and clock")
    paired = verified.loc[verified.groupby(list(keys)).verdict.transform("nunique").eq(2)]
    concordance = SCORE.REPLAY.concordance
    return {"fixed": concordance(paired, keys), "raw": concordance(paired.assign(probability=paired.raw_score), keys)}


def compare(panels, method, floor):
    four = calibration.paid_four
    chosen = four.native_control(panels["direct"])
    raw = chosen.loc[chosen.probability.ge(TARGET)]
    results = {"raw_55_losses": failure_counts(raw)}
    ranked = four.top(panels[method], ["probability"])
    booked = ranked.loc[ranked.probability.ge(floor)]
    stats = four.compare(chosen, booked, ranked)
    controls = ["direct"] if method != "direct" else []
    if method in ("conditional_volatility", "regime_tail_asymmetry", PRESERVED_DIRECTION, DIRECT_DIRECTION):
        controls.append("constant_adjustment")
    comparisons = {name: four.compare(four.top(panels[name], ["probability"]), booked, ranked) for name in controls}
    return {**results, **stats, "loss_breakdown": failure_counts(booked),
            "controls": {key: {field: row[field] for field in ("same_count_native", "net_delta_at_same_count_pct", "net_delta_by_month_omission",
                                                                 "passes_with_same_count_improvement")} for key, row in comparisons.items()},
            "beats_matched_controls": bool(stats["passes_with_same_count_improvement"]
                                            and all(row["passes_with_same_count_improvement"] for row in comparisons.values()))}


def scope(forecasts, regime):
    return {name: rows if regime == "all" else rows.loc[rows.market_regime.eq(regime)] for name, rows in forecasts.items()}


def learn(earlier):
    batches = {name: [] for name in (*METHODS, "direct")}
    for month, future in earlier.groupby("block_start"):
        known = STUDY.AUDIT.recent(earlier, month)
        if known.signal_at.nunique() < 3 * MIN_CALIBRATION:
            continue
        SCORE.fit_receipt(known, month)
        for key, offered in predict(known, future).items():
            batches[key].append(offered)
    panels = {key: pd.concat(rows, ignore_index=True) for key, rows in batches.items()}
    rules = {}
    for state in SCORE.STATES:
        alternatives = []
        rows = scope(panels, state)
        for method in METHODS:
            for cut in calibration.contract.pair.CUTS:
                results = compare(rows, method, cut)
                if results["beats_matched_controls"]:
                    alternatives.append((min(results["net_delta_by_month_omission"].values()), results["paid"]["n"], -cut, method))
        if alternatives:
            _, _, cut, method = max(alternatives)
            rules[state] = {"method": method, "floor": -cut}
    return rules


def run():
    source, added, hashes = archive.sources()
    rows = calibration.contracts(archive.context.observations(source, added))
    rows = paid_labels(rows, source["fee_per_side"], source["slippage_per_side"])
    rows = archive.context.RE.inputs(rows)
    needed = ["r4", "relative24", "sd24", "range24", "atr_pct"]
    if not np.isfinite(rows[needed]).all(axis=None) or rows[["sd24", "range24", "atr_pct"]].lt(0.).any(axis=None):
        raise ValueError("Every archived leader needs the closed-hour direction and volatility inputs")
    earlier = rows.loc[rows.calendar.eq(PRIOR.CALENDARS[0])]
    held = rows.loc[rows.calendar.isin(PRIOR.CALENDARS[1:])]
    cutoff = SCORE.REPLAY.BEFORE_2026
    fit = SCORE.fit_receipt(earlier, cutoff)
    if set(held.calendar) != set(PRIOR.CALENDARS[1:]) or held.signal_at.lt(cutoff).any():
        raise ValueError("Keep the two quoted calendars after the earlier-only fit")
    print("Fitting signed funded returns on", fit["clocks"], "earlier clocks", flush=True)
    rules = learn(earlier)
    report = {}
    for calendar, offers in held.groupby("calendar"):
        panels = predict(earlier, offers)
        report[calendar] = {}
        for state in ("all", *SCORE.STATES):
            scoped = scope(panels, state)
            tests = {method: compare(scoped, method, TARGET) for method in panels}
            for method, scored in scoped.items():
                tests[method]["same_contract_direction_score_order"] = direction_order(scored)
            if state in rules:
                tests["prior_2025_rule"] = compare(scoped, **rules[state])
            report[calendar][state] = tests
    passed = [state for state in rules if all(views[state]["prior_2025_rule"]["beats_matched_controls"] for views in report.values())]
    keys = ("revision", "expanded_revision", *PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": hashes, "fit": fit, "rules_from_2025": rules, "student_t_degrees": DEGREES, "by_calendar": report,
                     "passes_both_calendars_by_regime": passed})
    print("Funded return-scale rules", rules, "passed both", passed, flush=True)


if __name__ == "__main__":
    run()
