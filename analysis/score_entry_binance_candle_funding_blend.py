"""Calibrate monthly funding confidence before selecting Binance directions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_funding as funding
import score_entry_binance_candle_monthly_direction as direction
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_funding_blend.json")
PRIOR_PRECISION = 1.
EPSILON = 1e-9


def score_period(ticker, clock, beginning, cutoff, end):
    control, prior_fit = funding.score_period(ticker, clock, beginning, cutoff, end, "aligned_control")
    funded, funding_fit = funding.score_period(ticker, clock, beginning, cutoff, end, "funding_direction")
    if not control.index.equals(funded.index) or not np.allclose(control.p_cost_move, funded.p_cost_move, rtol=0, atol=1e-12):
        raise ValueError("Direction blending requires identical candidates and cost-movement probabilities")
    if not control.p_cost_move.gt(0.).all():
        raise ValueError("Conditional directions require positive movement probabilities")
    return (control.assign(q_price=control.p_native / control.p_cost_move, q_funding=funded.p_native / funded.p_cost_move),
            {"price": prior_fit, "funding": funding_fit})


def fit_weight(past, prior):
    weights = weighted_windows(past).to_numpy()
    total = float(weights.sum())
    if total < MIN_CALIBRATION or past.win_native.nunique() < 2:
        return prior, total
    price = past.q_price.clip(EPSILON, 1 - EPSILON).to_numpy()
    funding_q = past.q_funding.clip(EPSILON, 1 - EPSILON).to_numpy()
    delta = funding_q - price
    target = past.win_native.astype(float).to_numpy()

    def derivative(weight):
        probability = price + weight * delta
        gradient = weights * delta * (probability - target) / (probability * (1 - probability))
        return float(gradient.sum() + PRIOR_PRECISION * (weight - prior))

    if derivative(0.) >= 0.:
        return 0., total
    if derivative(1.) <= 0.:
        return 1., total
    return float(brentq(derivative, 0., 1.)), total


def blended(rows, weight):
    share = (1 - weight) * rows.q_price + weight * rows.q_funding
    native = rows.p_cost_move * share
    if not share.between(0., 1.).all():
        raise ValueError("A directional mixture must retain a valid probability")
    return rows.assign(p_native=native, p_reverse=rows.p_cost_move - native)


def monthly(ledger, score_rows):
    both_rates = ledger[list(funding.SIDE_FIELDS)].notna().all(axis=1)
    market_moves = ledger.loc[ledger.cost_sized_move & both_rates]
    pooled, contextual, audit = [], [], []
    for month, offered in score_rows.groupby("block_start", sort=True):
        history = market_moves.loc[market_moves.complete_at.lt(month) & market_moves.signal_at.ge(month - pd.DateOffset(years=1))]
        common, common_windows = fit_weight(history, 0.)
        weights = pd.Series(common, index=offered.index, dtype=float)
        regimes = {}
        for regime, rows in offered.groupby("market_regime"):
            inside = history.market_regime.eq(regime)
            reference, _ = fit_weight(history.loc[~inside], 0.)
            weight, windows = fit_weight(history.loc[inside], reference)
            weights.loc[rows.index] = weight
            regimes[regime] = {"funding_weight": weight, "prior_outside_regime": reference, "weighted_windows": windows}
        present = offered[list(funding.SIDE_FIELDS)].notna().all(axis=1)
        pooled.append(blended(offered, present.astype(float) * common))
        contextual.append(blended(offered, weights.where(present, 0.)))
        audit.append({"month_kst": month.isoformat(), "latest_earlier_outcome_kst": history.complete_at.max().isoformat() if len(history) else None,
                      "funding_weight": common, "weighted_windows": common_windows, "by_regime": regimes})
    return pd.concat(pooled), pd.concat(contextual), audit


def directional_loss(rows):
    sample = rows.loc[rows.cost_sized_move]
    probability = (sample.p_native / sample.p_cost_move).clip(EPSILON, 1 - EPSILON)
    win_probability = probability.where(sample.win_native, 1 - probability)
    return float(-np.log(win_probability).mean()) if len(win_probability) else None


def compare(ticker, clock, year, preceding):
    start = pd.Timestamp(year, 1, 1)
    jan, july, end = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6), start + pd.DateOffset(years=1)
    h2, fit_before = score_period(ticker, clock, jan, july, start)
    future, fit = score_period(ticker, clock, jan, start, end)
    seed = h2.loc[h2.complete_at.lt(start)]
    prior = preceding.loc[preceding.signal_at.lt(july)] if preceding is not None else seed.iloc[:0]
    ledger = pd.concat([prior, seed, future])
    if not ledger.index.is_unique:
        raise ValueError("Each proposal may be used at most once in the monthly funding fit")
    mix_pool, mix_regime, audit = monthly(ledger, ledger)
    modes = {"aligned_control": ledger, "funding_direction": blended(ledger, 1.), "equal_blend": blended(ledger, .5),
             "monthly_pooled_blend": mix_pool, "monthly_regime_blend": mix_regime}
    control = direction.action(future)
    shared = pair.EXECUTION.DISJOINT(control)
    wick = guards.wick_rule(direction.action(seed))
    reports, fills = {}, {}
    for name, proposal in modes.items():
        observed = proposal.loc[proposal.index.isin(future.index)]
        choices = direction.action(observed)
        if not choices.index.equals(control.index):
            raise ValueError("Every blend must use the same quoted entry clocks")
        scored = direction.action(proposal)
        adaptive, audit_filters = pooled.pooled_monthly(scored, choices)
        policies = {"fixed_55": choices.loc[choices.probability.ge(TARGET)], "fixed_55_and_wick": ranges.apply(choices, wick),
                    "monthly_regime_evidence": adaptive}
        if any(rows.probability.lt(TARGET).any() for rows in policies.values()):
            raise ValueError("No mixture can bypass the cost-adjusted 55% floor")
        common = choices.loc[shared.index]
        reports[name] = {"conditional_direction_log_loss": directional_loss(observed), "monthly_filter_audit": audit_filters,
                         "same_slots": {**observed_target(common.net_pct), "direction_changes": int(common.verdict.ne(shared.verdict).sum()),
                                        "score_order": score_win_order(common, "probability", strength.COMPARABLE)},
                         "policies": {label: pair.policy_summary(rows) for label, rows in policies.items()}}
        fills[name] = policies
    return ({"clocks": len(control), "latest_signal_kst": control.signal_at.max().isoformat(),
             "training": {"h2": fit_before, "holdout": fit}, "training_months": audit, "frozen_wick": wick, "models": reports}, future, fills)


def main(cache):
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage, fills, preceding = {}, {}, {}, None
    for load, options, years in sources:
        candidates, _ = load(**options)
        with ThreadPoolExecutor(max_workers=1) as pool:
            request = pool.submit(funding.load_funding, candidates, cache)
            quoted, quotes = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
            tapes, funding_sources = request.result()
        coverage[load.__name__] = {"minute_quotes": quotes, "funding": funding_sources}
        ticker, clock = pair.pair_features(funding.attach(quoted, tapes))
        for year in years:
            report, preceding, policies = compare(ticker, clock, year, preceding)
            results[str(year)] = report
            for name, variants in policies.items():
                for key, rows in variants.items():
                    fills.setdefault(name, {}).setdefault(key, []).append(rows)
            print(year, {name: {key: (p["one_position"]["n"], p["one_position"]["wins"],
                                     round(p["one_position"]["sum_net_pct"], 2))
                                for key, p in item["policies"].items()} for name, item in report["models"].items()}, flush=True)
    total = {name: {key: pair.policy_summary(pd.concat(parts)) for key, parts in models.items()} for name, models in fills.items()}
    write_json(OUTPUT, {"stage": "monthly_partial_pooling_of_funding_direction_probabilities", "results": results, "all_years": total,
                        "sources": coverage, "win_floor": TARGET, "prior_precision": PRIOR_PRECISION,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": funding.ARCHIVE.FEE, "slippage_per_side": funding.ARCHIVE.SLIP,
                        "protocol": ("Blend price-only and funding-aware directional win probabilities given the same cost-sized movement "
                                     "probability. Use a fixed 50% blend and adaptive weights fitted before each month from settled "
                                     "out-of-sample movement outcomes with both rates present. Shrink toward price-only or toward "
                                     "the evidence outside the current regime. Same-window outcomes share calibration weight. "
                                     "All inputs and weights are determined before entry, so the underlying strength constraints "
                                     "are preserved. Use a shared 55% floor, one-position capacity, costs and frozen wick limit. "
                                     "The separate admission rule also re-estimates regime evidence using earlier settlements.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funding-cache", type=Path, default=funding.CACHE)
    main(parser.parse_args().funding_cache)
