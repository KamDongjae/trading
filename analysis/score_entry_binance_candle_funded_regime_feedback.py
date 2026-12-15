"""Replay six-hour score feedback using only earlier mature four-hour settlements."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_admission_recalibration as admission
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


CAL, SCORE = admission.CAL, admission.SCORE
OUT = admission.OUT.with_stem("score_entry_binance_candle_funded_regime_feedback")
METHODS = ("direction_feedback", "direction_and_opportunity_feedback")
BLOCK = "6h"
HALF_LIFE_DAYS = 21.
PRIOR_PRECISION = 6.


def learning_rows(rows):
    opportunity = rows.calibrated_long + rows.calibrated_short
    direction = rows.calibrated_long.div(opportunity.where(opportunity.gt(0.))).fillna(.5)
    pays_long, pays_short = rows.long_net_pct.gt(0.), rows.short_net_pct.gt(0.)
    if (rows.duplicated(["signal_at", "contract"]).any() or (pays_long & pays_short).any()
            or not np.isfinite(rows[["long_net_pct", "short_net_pct", "calibrated_long", "calibrated_short"]]).all(axis=None)
            or not opportunity.between(0., 1. + 1.e-10).all()):
        raise ValueError("Feedback needs one coherent forecast and two exact payouts per contract")
    return rows.assign(opportunity=opportunity.clip(upper=1.), direction=direction,
                       any_win=pays_long | pays_short, long_win=pays_long)


def residual_shift(rows, probability, target, center):
    if rows.empty:
        return center
    logits = offsets(rows[probability]).to_numpy()
    outcome = rows[target].to_numpy(dtype=float)
    weight = rows.weight.to_numpy()

    def derivative(shift):
        return weight @ (expit(logits + shift) - outcome) + PRIOR_PRECISION * (shift - center)

    radius = 1. + weight.sum() / PRIOR_PRECISION
    return float(brentq(derivative, center - radius, center + radius))


def market_shift(known, regime, probability, target):
    local = known.market_regime.eq(regime)
    pooled = residual_shift(known.loc[~local], probability, target, 0.)
    return residual_shift(known.loc[local], probability, target, pooled)


def replay(scores, seed):
    forecast_rows = learning_rows(scores)
    if not seed.empty:
        seed = learning_rows(seed)
        if seed.complete_at.max() + admission.AUDIT.SETTLEMENT_LAG >= forecast_rows.signal_at.min():
            raise ValueError("Seed payouts must be mature before the replay starts")
    history = pd.concat([seed, forecast_rows], ignore_index=True)
    publications = {method: [] for method in METHODS}
    observations = []
    for block, offered in forecast_rows.groupby(forecast_rows.signal_at.dt.floor(BLOCK), sort=True):
        # Derive eligibility per block, including positions that were skipped.
        available = history.loc[history.complete_at.add(admission.AUDIT.SETTLEMENT_LAG).lt(block)]
        age = (block - available.complete_at).dt.total_seconds() / 86400.
        available = available.assign(weight=weighted_windows(available) * np.exp2(-age / HALF_LIFE_DAYS))
        decisive = available.loc[available.any_win]
        for regime, group in offered.groupby("market_regime"):
            direction_shift = market_shift(decisive, regime, "direction", "long_win")
            opportunity_shift = market_shift(available, regime, "opportunity", "any_win")
            direction = expit(offsets(group.direction) + direction_shift) if direction_shift else group.direction
            opportunity = expit(offsets(group.opportunity) + opportunity_shift) if opportunity_shift else group.opportunity
            for method, movement in zip(METHODS, (group.opportunity, opportunity), strict=True):
                publications[method].append(group.assign(calibrated_long=movement * direction,
                                                         calibrated_short=movement * (1. - direction)))
            observations.append({"block_at_kst": block.isoformat(), "regime": regime,
                                 "eligible_clocks": int(available.signal_at.nunique()),
                                 "same_regime_clocks": int(available.loc[available.market_regime.eq(regime), "signal_at"].nunique()),
                                 "latest_exit_kst": available.complete_at.max().isoformat() if len(available) else None,
                                 "direction_log_odds_shift": direction_shift, "opportunity_log_odds_shift": opportunity_shift})
    return {method: CAL.actions(pd.concat(parts).sort_index()) for method, parts in publications.items()}, observations


def choose_rules(prior):
    qualified = {}
    for state in ("all", *SCORE.STATES):
        options = []
        for method in METHODS:
            for cut in CAL.contract.pair.CUTS:
                proof = admission.compare(prior, method, state, cut)
                if proof["passes_55_profit_and_direction_order"]:
                    worst = min(*proof["without_each_month_vs_raw"].values(), *proof["without_each_month_vs_fixed"].values())
                    options.append((worst, proof["paid"]["n"], -cut, method))
        if options:
            _, _, floor, method = max(options)
            qualified[state] = {"method": method, "cut": -floor}
    return qualified


def run():
    source, hashes, base_fit, earlier, held = admission.archive.priced_books()
    windows = held.drop_duplicates("signal_at").sort_values("timestamp")
    if windows.timestamp.shift(-1).lt(windows.complete_at).any():
        raise ValueError("The two exact test calendars need non-overlapping four-hour clocks")
    with threadpool_limits(limits=1):
        training, previous, _ = admission.prior_forecasts(earlier)
        prior_trial = previous["all_quoted_contracts"]
        seed = prior_trial.loc[prior_trial.verdict.eq("LONG")]
        old, _ = replay(seed, seed.iloc[:0])
        rules = choose_rules({"fixed": prior_trial, **old})
        coefficients = admission.fit_recalibration(training)
        result, chronology = {}, {}
        for calendar, offered in held.groupby("calendar"):
            current = admission.apply_recalibration(admission.snapshot(earlier, offered), coefficients)
            feedback, chronology[calendar] = replay(current, seed)
            forecasts = {"fixed": CAL.actions(current), **feedback}
            result[calendar] = {}
            for state in ("all", *SCORE.STATES):
                checks = {method: admission.compare(forecasts, method, state, TARGET) for method in METHODS}
                if state in rules:
                    checks["prior_rule"] = admission.compare(forecasts, state=state, **rules[state])
                result[calendar][state] = checks
            print(calendar, {method: result[calendar]["all"][method]["paid"] for method in METHODS}, flush=True)
    passed = [state for state in rules if all(book[state]["prior_rule"]["passes_55_profit_and_direction_order"]
                                              for book in result.values())]
    keys = ("revision", "expanded_revision", *admission.returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": hashes, "base_fit": base_fit, "feedback_seed_fit": SCORE.fit_receipt(seed, SCORE.REPLAY.BEFORE_2026),
                     "half_life_days": HALF_LIFE_DAYS, "prior_precision": PRIOR_PRECISION, "update_hours": 6,
                     "rules_from_2025": rules, "by_calendar": result, "update_chronology": chronology,
                     "passes_both_calendars_by_regime": passed})
    print("Six-hour regime feedback rules passing both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
