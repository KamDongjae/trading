"""Calibrate closed-trade probabilities on earlier Binance outcomes and replay both vintages."""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

import score_entry_binance_candle_regime_forward as regime
import score_entry_binance_candle_regime_vintage as vintage
from score_entry_context_calibration import fit_intercept, offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from simulation_review import write_json


OUTPUT = regime.OUTPUT.with_name("score_entry_binance_candle_probability_readback.json")
PRIOR = .25 * MIN_CALIBRATION
CALIBRATORS = ("raw", "pooled", "by_context")


def temperature(history):
    if history.empty:
        return 1., 0.
    log_odds = offsets(history.probability).to_numpy()
    target = history.logged_net.gt(0).to_numpy()
    weights = weighted_windows(history).to_numpy()

    def objective(coef):
        slope, intercept = coef
        linear = slope * log_odds + intercept
        loss = np.dot(weights, np.logaddexp(0., linear) - target * linear)
        residual = weights * (expit(linear) - target)
        penalty = .5 * PRIOR * ((slope - 1.) ** 2 + intercept ** 2)
        gradient = [np.dot(residual, log_odds) + PRIOR * (slope - 1.), residual.sum() + PRIOR * intercept]
        return float(loss + penalty), np.array(gradient)

    fit = minimize(objective, [1., 0.], jac=True, method="L-BFGS-B", bounds=[(.05, None), (None, None)])
    if not fit.success:
        raise ValueError(f"Probability recalibration failed: {fit.message}")
    return tuple(float(value) for value in fit.x)


def payoff_hurdle(history, local):
    """Shrink average winning and losing payoff separately toward the pooled estimates."""
    if history.empty:
        return None
    weights = weighted_windows(history)
    pooled = history.loc[~history.index.isin(local.index)]
    if pooled.empty:
        pooled = history
    amounts = []
    for sign in (1, -1):
        own_mask = local.logged_net.gt(0) if sign == 1 else local.logged_net.le(0)
        prior_mask = pooled.logged_net.gt(0) if sign == 1 else pooled.logged_net.le(0)
        own = local.loc[own_mask, "logged_net"].mul(sign)
        prior = pooled.loc[prior_mask, "logged_net"].mul(sign)
        if prior.empty:
            all_mask = history.logged_net.gt(0) if sign == 1 else history.logged_net.le(0)
            prior = history.loc[all_mask, "logged_net"].mul(sign)
        if prior.empty:
            return None
        avg = np.average(prior, weights=weights.loc[prior.index])
        local_weights = weights.loc[own.index]
        amounts.append(float((PRIOR * avg + np.dot(own, local_weights)) / (PRIOR + local_weights.sum())))
    gain, loss = amounts
    return loss / (gain + loss)


def fit_month(history, field, month):
    if history.settled_at.ge(month).any():
        raise ValueError("Probability calibration requires outcomes settled before the decision month")
    sample = history.assign(probability=history[field], logged_net=history.net_pct)
    slope, intercept = temperature(sample)
    scaled = sample.assign(probability=expit(slope * offsets(sample.probability)))
    corrections = {}
    for state, side in regime.CELLS:
        cell = scaled.market_regime.eq(state) & scaled.verdict.eq(side)
        local = scaled.loc[cell]
        shift = fit_intercept(local, fit_intercept(scaled.loc[~cell], intercept)) if len(local) else intercept
        break_even = payoff_hurdle(sample, local)
        correction = {"historical_n": len(local), "shift": shift, "breakeven_probability": break_even,
                      "raw_cut_equivalent_to_55": float(expit((offsets(pd.Series([TARGET])).iat[0] - shift) / slope))}
        corrections[f"{state}/{side}"] = correction
    return {"slope": slope, "pooled_intercept": intercept, "contexts": corrections}


def apply(frame, field, adjustments):
    odds = offsets(frame[field]) * adjustments["slope"]
    keys = frame.market_regime + "/" + frame.verdict
    lookup = adjustments["contexts"]
    context_shift = keys.map({cell: item["shift"] for cell, item in lookup.items()})
    hurdle = pd.to_numeric(keys.map({cell: item["breakeven_probability"] for cell, item in lookup.items()}))
    if context_shift.isna().any():
        raise ValueError("A signal contains a context that was not in the calibration plan")
    return frame.assign(raw=frame[field], pooled=expit(odds + adjustments["pooled_intercept"]),
                        by_context=expit(odds + context_shift), estimated_breakeven=hurdle)


def accuracy(scored, field):
    n = len(scored)
    if not n:
        return {"n": 0, "mean_probability_pct": None, "actual_win_pct": None, "brier": None}
    wins = scored.net_pct.gt(0)
    return {"n": n, "mean_probability_pct": float(100 * scored[field].mean()), "actual_win_pct": float(100 * wins.mean()),
            "brier": float((scored[field] - wins).pow(2).mean())}


def position_evidence(rows):
    result = regime.loss.report(rows)
    months = sorted(rows.block_start.unique())
    allocation = regime.loss.direct.execution.DISJOINT
    result["one_position_after_omitting_each_month"] = {
        month.date().isoformat(): regime.loss.outcome(allocation(rows.loc[rows.block_start.ne(month)])) for month in months}
    return result


def monthly_scores(history, start, field):
    outputs, calendar = [], []
    forward = history.loc[history.signal_at.ge(start)]
    for month, candidates in forward.groupby("block_start", sort=True):
        settled = history.loc[history.settled_at.lt(month) & history.signal_at.ge(month - pd.DateOffset(months=12))]
        coefficients = fit_month(settled, field, month)
        outputs.append(apply(candidates, field, coefficients))
        calendar.append({"month_start_kst": month.isoformat(), "settled": len(settled),
                         "latest_settlement_kst": settled.settled_at.max().isoformat() if len(settled) else None, **coefficients})
    return pd.concat(outputs), calendar


def walk(history, start, field):
    scored, calendar = monthly_scores(history, start, field)
    contexts = {"all": scored, **{state: scored.loc[scored.market_regime.eq(state)] for state in regime.loss.STATES}}
    reliability = {key: {source: accuracy(sample, source) for source in CALIBRATORS} for key, sample in contexts.items()}
    order = {key: {source: score_win_order(sample, source, ("block_start", "market_regime", "verdict")) for source in CALIBRATORS}
             for key, sample in contexts.items()}
    masks = {name: scored[name].ge(TARGET) for name in CALIBRATORS}
    masks["by_context_after_breakeven_check"] = scored.by_context.ge(TARGET) & scored.by_context.gt(scored.estimated_breakeven)
    policies = {key: position_evidence(scored.loc[mask].assign(probability=scored.loc[mask, key if key in CALIBRATORS else "by_context"]))
                for key, mask in masks.items()}
    return {"calibration": reliability, "same_context_score_order": order, "policies": policies, "monthly_parameters": calendar}


def old_vintage():
    candidates, selection = vintage.earlier_clocks()
    direct = regime.loss.direct
    source, frames, lookup, days = direct.minute.load_quote_windows(candidates, market_contract=regime.loss.limits.confirmation.MARKET)
    complete, _, _ = regime.loss.movement.assemble(source, frames, lookup)
    ready = direct.prefill_inputs(complete, frames)
    scored, _ = vintage.scores(ready)
    return scored, {"selection": selection, "quote_days": days}


def main():
    import score_entry_binance_candle_movement_forward as paper
    import score_entry_binance_candle_score_forward as registered

    base_plan = paper.freeze()
    score_plan = registered.load(base_plan)
    if score_plan is None:
        raise ValueError("Register the fixed-direction score comparison before its probability replay")
    modern, fingerprint, latest_days = regime.historical_scores(base_plan, score_plan, require_registered_book=False)
    earlier, prior_sources = old_vintage()
    histories = {"2024": (earlier, vintage.HOLDOUT), "2026": (modern, regime.loss.limits.END)}
    report = {year: {field: walk(scored, start, field) for field in (regime.INCUMBENT, regime.DIRECT)}
              for year, (scored, start) in histories.items()}
    registered_book = base_plan["metadata"]["clock_book_fingerprint"]
    write_json(OUTPUT, {"stage": "retrospective_fixed_direction_probability_recalibration", "base_score_revision": score_plan["metadata"]["revision"],
                        "2026_fingerprint": fingerprint, "registered_2026_fingerprint": registered_book,
                        "matches_registered_2026_book": fingerprint == registered_book,
                        "2026_quote_days": latest_days, "2024_sources": prior_sources, "results": report,
                        "protocol": ("Fit monthly probability corrections only on the prior 12 months of already settled trades. Compare "
                                     "raw probabilities, a pooled positive-slope logistic adjustment and shrinkage by regime and direction. "
                                     "No recalibration changes the chosen trade direction or the ordering within a month, regime and side. "
                                     "For the optional payoff check, shrink observed average gains and losses separately. Accept only if the "
                                     "calibrated probability reaches 55% and exceeds the estimated probability required to break even. "
                                     "Both vintages keep the original five-minute entry, four-hour hold and side-specific costs. The 2026 "
                                     "research uses the current rebuilt clock book with the frozen scoring models. Its identity is recorded "
                                     "separately from the originally registered clock book. These are historical chronological replays.")})
    for year, sources in report.items():
        for field, sample in sources.items():
            print(year, field, {method: (out["one_position"]["n"], out["one_position"]["wins"], round(out["one_position"]["sum_net_pct"], 2))
                                for method, out in sample["policies"].items()}, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
