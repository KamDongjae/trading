"""Confirm weekly Binance entries using only the first two closed minute candles."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import score_entry_binance_marginal_risk_gate as risk
from score_entry_context_calibration import fit_cells, offsets, weighted_windows
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from score_entry_opportunity_audit import fit_classifier
from simulation_review import write_json


minute = risk.minute
execution = risk.execution
archive = execution.archive
OUTPUT = archive.ROOT / "results/score_entry_binance_marginal_confirmation.json"
MARKET = "BTCUSDT"
FEATURE_MINUTES = 2
PRIMARY_DELAY = 5
HOLDOUT_START = pd.Timestamp("2026-01-01")
CALIBRATION_START = pd.Timestamp("2025-01-01")
FEATURES = ["probability", "confirmation_pct", "confirmation_in_atr", "relative_confirmation_pct", "worst_minute_pct",
            "atr_pct", "side_short", *(f"state_{state}" for state in risk.REGIMES)]
LIMITS = (-.30, -.15, 0., .15, .30, .50, .80, 1.20)
GATES = {"confirmation_against_pct": LIMITS, "relative_against_pct": LIMITS, "worst_minute_against_pct": LIMITS,
         "negative_confirmed_win_probability": (-.70, -.65, -.60, -.55, -.50, -.45)}


def two_closed_minutes(frames, contract, started):
    index = pd.date_range(started, periods=FEATURE_MINUTES, freq="min")
    utc_days = (index - minute.KST).strftime("%Y-%m-%d").unique()
    days = [frames.get((contract, day)) for day in utc_days]
    if any(frame is None for frame in days):
        return None
    return minute_impulse(pd.concat(days).reindex(index))


def minute_impulse(tape):
    values = tape[["open", "close", "volume"]].to_numpy(dtype=float)
    if values.shape != (FEATURE_MINUTES, 3) or not (np.isfinite(values).all() and (values > 0).all()):
        return None
    first, second = values
    return (100 * (first[1] / first[0] - 1.), 100 * (second[1] / first[1] - 1.), 100 * (second[1] / first[0] - 1.))


def confirmation_features(verdict, atr, ticker, market):
    sign = 1 if verdict == "LONG" else -1
    m1, m2, total = (sign * value for value in ticker)
    relative = total - sign * market[2]
    worst = min(m1, m2)
    return {"confirmation_pct": total, "confirmation_in_atr": total / max(atr, .2),
            "relative_confirmation_pct": relative, "worst_minute_pct": worst, "confirmation_against_pct": -total,
            "relative_against_pct": -relative, "worst_minute_against_pct": -worst}


def observe(rows, quotes, available):
    records, missing, market_by_clock = {}, {}, {}
    for row in rows.loc[rows.index.isin(quotes)].itertuples():
        if row.timestamp not in market_by_clock:
            market_by_clock[row.timestamp] = two_closed_minutes(available, MARKET, row.timestamp)
        market = market_by_clock[row.timestamp]
        ticker = two_closed_minutes(available, row.contract, row.timestamp)
        if ticker is None or market is None:
            missing[row.Index] = "market_minute_unavailable" if market is None else "ticker_minute_unavailable"
            continue
        records[row.Index] = confirmation_features(row.verdict, row.atr_pct, ticker, market)
    return pd.DataFrame.from_dict(records, orient="index"), missing


def train(training):
    if not training.complete_at.lt(CALIBRATION_START).all():
        raise ValueError("The probability models must use only outcomes closed before 2025")
    label = training.assign(net_win=training.net_pct.gt(0))
    weights = weighted_windows(label)
    reference = fit_classifier(label, ["probability"], "net_win", sample_weight=weights)
    if reference is None:
        raise ValueError("The earlier 2024 archive must contain both outcome classes")
    updated = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=6, min_samples_leaf=20, learning_rate=.05,
                                             l2_regularization=8., early_stopping=False, random_state=0,
                                             monotonic_cst={"probability": 1, "confirmation_pct": 1})
    updated.fit(label[FEATURES], label.net_win, sample_weight=weights / weights.mean())
    return reference, updated


def score(rows, reference, updated):
    raw = rows[FEATURES]
    p = updated.predict_proba(raw)[:, 1]
    stronger = raw.assign(confirmation_pct=raw.confirmation_pct + .25)
    if (updated.predict_proba(stronger)[:, 1] < p - 1e-12).any():
        raise ValueError("The fitted score fell when confirmation increased with other inputs fixed")
    return rows.assign(recalibrated_probability=reference.predict_proba(rows[["probability"]])[:, 1],
                       confirmed_win_probability=p, negative_confirmed_win_probability=-p)


def rank_audit(rows):
    context = ("block_start", "market_regime", "verdict")
    scores = ("edge", "probability", "confirmation_pct", "relative_confirmation_pct",
              "recalibrated_probability", "confirmed_win_probability")
    return {"available": observed_target(rows.net_pct),
            "same_context_win_ranking": {field: score_win_order(rows, field, context) for field in scores},
            "brier": {field: float(np.mean((rows[field] - rows.net_pct.gt(0)) ** 2))
                      for field in ("probability", "recalibrated_probability", "confirmed_win_probability")},
            "rank_by_regime": {state: {field: score_win_order(rows.loc[rows.market_regime.eq(state)], field, context)
                                       for field in ("probability", "confirmed_win_probability")} for state in risk.REGIMES}}


def guard_trials(past, current):
    variants, frozen = {}, {}
    for name, local in (("frozen_side", False), ("frozen_side_and_regime", True)):
        profile, calibration = risk.fit_profile(past, local_regimes=local, cases=GATES)
        frozen[name] = profile
        variants[name] = {"rules_chosen_using_2025_only": {"/".join(key): rule for key, rule in profile.items()},
                          "grid_2025": calibration, "calibration_2025": risk.compare_guard(past, risk.apply_profile(past, profile)),
                          "holdout_2026": risk.compare_guard(current, risk.apply_profile(current, profile))}
    return variants, frozen


def best_prior_global_guard(past, current):
    before = execution.DISJOINT(past)
    options = [option for field, limits in GATES.items() for limit in limits if (option := risk.score_gate(past, before, field, limit))]
    best = max(options, key=lambda item: item["retained_slot"]["sum_net_pct"], default=None)
    if best is None:
        return {"calibration_2025": None, "holdout_2026": None}
    field, limit = best["field"], best["maximum"]
    return {"calibration_2025": best, "holdout_2026": risk.compare_guard(current, current.loc[current[field].le(limit)])}


def calibrate(known, offered, field, *, contextual):
    history = known.assign(probability=known[field], logged_net=known.net_pct)
    pooled, table = fit_cells(history)
    if contextual:
        shifts = [table[state][side]["shift"] for state, side in zip(offered.market_regime, offered.verdict)]
    else:
        shifts = pooled
    scored = offered.assign(probability=expit(offsets(offered[field]) + shifts))
    return scored, {"overall_log_odds_shift": pooled, "by_regime_and_direction": table if contextual else {}}


def evaluate_probability_cut(baseline, offers):
    accepted = offers.loc[offers.probability.ge(TARGET)]
    report = risk.compare_guard(baseline, accepted)
    report["brier_all_offers"] = float(np.mean((offers.probability - offers.net_pct.gt(0)) ** 2))
    report["accepted_mean_probability"] = float(accepted.probability.mean()) if len(accepted) else None
    return report


def calibration_trials(scored, past, current):
    stages = current.signal_at.dt.to_period("M").dt.start_time
    result = {}
    for field in ("probability", "confirmed_win_probability"):
        reports = {}
        for name, contextual in (("frozen_pooled", False), ("frozen_context", True)):
            offers, rules = calibrate(past, current, field, contextual=contextual)
            reports[name] = {"trained_using_2025_only": rules, "holdout_2026": evaluate_probability_cut(current, offers)}
        pieces, timeline = [], []
        for started, offered in current.groupby(stages, sort=True):
            earlier = scored.loc[scored.complete_at.lt(started) & scored.signal_at.ge(started - pd.DateOffset(months=12))]
            offers, rules = calibrate(earlier, offered, field, contextual=True)
            pieces.append(offers)
            timeline.append({"month_kst": started.isoformat(), "last_closed_before_month_kst": earlier.complete_at.max().isoformat() if len(earlier) else None,
                             "prior_finished_offers": len(earlier), "rules": rules})
        reports["monthly_context"] = {"decisions": timeline, "holdout_2026": evaluate_probability_cut(current, pd.concat(pieces))}
        result[field] = reports
    return result


def historical_study():
    history, _, _ = execution.read_reference()
    later, receipt = minute.weekly_admissions()
    candidates = pd.concat([history.loc[history.complete_at.lt(CALIBRATION_START)], later])
    rows, available, keys, sources = minute.load_quote_windows(candidates, market_contract=MARKET)
    quotes, missing = minute.price_delays(rows, available, keys)
    signals, unavailable = observe(rows, quotes[0], available)
    signals = rows.loc[signals.index].join(signals, validate="one_to_one")
    main_rows = risk.repriced(signals, quotes, PRIMARY_DELAY)
    training = main_rows.loc[main_rows.complete_at.lt(CALIBRATION_START)]
    with threadpool_limits(limits=4):
        reference, updated = train(training)
        scored = score(main_rows.loc[main_rows.signal_at.ge(CALIBRATION_START)], reference, updated)
    return updated, scored, len(training), receipt, signals, quotes, sources, missing, unavailable


def main():
    _, scored, training_count, receipt, signals, quotes, sources, missing, unavailable = historical_study()
    past = scored.loc[scored.signal_at.lt(HOLDOUT_START) & scored.complete_at.lt(HOLDOUT_START)]
    current = scored.loc[scored.signal_at.ge(HOLDOUT_START)]
    diagnostics = {str(year): rank_audit(group) for year, group in ((2025, past), (2026, current))}
    variants, frozen = guard_trials(past, current)
    monthly, timeline = risk.monthly_profiles(scored, current, cases=GATES, local_regimes=True)
    variants["monthly_side_and_regime"] = {"decisions": timeline, "holdout_2026": risk.compare_guard(current, monthly)}
    best_effort = best_prior_global_guard(past, current)
    calibrated = calibration_trials(scored, past, current)
    controls = {"2025_original": execution.report_sample(past), "2026_original": execution.report_sample(current),
                "fixed_adjusted_55_2025": risk.compare_guard(past, past.loc[past.confirmed_win_probability.ge(TARGET)]),
                "fixed_adjusted_55_2026": risk.compare_guard(current, current.loc[current.confirmed_win_probability.ge(TARGET)])}
    print("Candidate coverage", training_count, len(past), len(current), "missing minute fills", len(missing),
          "missing formation candles", len(unavailable), flush=True)
    sensitivity = risk.repriced(signals, quotes, 15).loc[current.index]
    for field in ("confirmed_win_probability", "negative_confirmed_win_probability"):
        sensitivity[field] = current[field]
    stress = {name: risk.compare_guard(sensitivity, risk.apply_profile(sensitivity, profile)) for name, profile in frozen.items()}
    write_json(OUTPUT, {"stage": "retrospective_two_closed_minute_confirmation", "score_revision": receipt["score_revision"],
                        "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP,
                        "confirmation_minutes": FEATURE_MINUTES, "primary_entry_delay_minutes": PRIMARY_DELAY,
                        "source_coverage": sources, "available_records": {"training_2024": training_count, "2025": len(past), "2026": len(current)},
                        "unmatched_price_windows": len(missing), "unavailable_confirmation_windows": unavailable,
                        "score_audit": diagnostics, "benchmarks": controls, "guard_trials": variants,
                        "pre_entry_probability_recalibration": calibrated,
                        "highest_prior_net_diagnostic_only": best_effort, "frozen_guard_15m_sensitivity_2026": stress,
                        "protocol": ("Use only the first two fully closed minute candles of the same admitted ticker and BTC, with a five-minute "
                                     "signal-to-fill budget. Hold exactly four hours and use unchanged costs. Fit the monotone confirmation model and "
                                     "the univariate probability recalibration using only 2024 resolved outcomes. Apply both unchanged to 2025 and 2026. "
                                     "Freeze side or side-and-regime gates in 2025 after the original profit, count, 55% and calendar-month-omission checks. "
                                     "Separately update contextual rules using outcomes with closure timestamps before each month. Recalibrate both "
                                     "the original and confirmation probabilities with the same window-weighted log-odds procedure, frozen from "
                                     "2025 onward or updated monthly using earlier settled signals. Test holdout gates "
                                     "at the same modeled execution, report reassigned and overlapping slots, and apply the frozen gates again at a 15-minute fill. "
                                     "The largest-net alternative is reported for diagnosis even when it fails the qualification checks. No live fills are claimed.")})
    for key, result in variants.items():
        sample = result["holdout_2026"]["per_signal"]["one_position"]
        print(key, sample["n"], sample["wins"], round(sample["sum_net_pct"], 2), flush=True)
    for field, result in calibrated.items():
        print(field, "calibrated", {key: (item["holdout_2026"]["per_signal"]["one_position"]["n"],
                                          round(item["holdout_2026"]["per_signal"]["one_position"]["sum_net_pct"], 2))
                                    for key, item in result.items()}, flush=True)


if __name__ == "__main__":
    main()
