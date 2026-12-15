"""Compare fixed and causal risk-based sizes on the same four-hour Binance fills."""
import argparse

import numpy as np
import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_position_sizing.json")
BASE = .65
MINIMUM = .25
CONTEXT = ["block_start", "market_regime", "verdict"]
POLICIES = ("fixed_55", "fixed_55_and_wick")
SIZES = ("full_notional", "constant_notional", "frozen_atr", "monthly_atr", "monthly_regime_downside")


def scaled(exposure, risk):
    return (BASE * exposure / risk).clip(MINIMUM, 1.)


def supported(history):
    return len(history) >= MIN_CALIBRATION and history.block_start.nunique() >= 3


def risk_multiplier(returns, prior):
    return float((returns.sum() + MIN_CALIBRATION * prior) / (len(returns) + MIN_CALIBRATION))


def monthly_sizes(ledger, fills):
    atr_sizes = pd.Series(BASE, index=fills.index, dtype=float)
    downside_sizes = atr_sizes.copy()
    audit = []
    for month, offered in fills.groupby("block_start", sort=True):
        past = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - pd.DateOffset(years=1))]
        history = pair.EXECUTION.DISJOINT(past)
        details = {"month_kst": month.isoformat(), "past_fills": len(history),
                   "last_settlement_kst": history.complete_at.max().isoformat() if len(history) else None,
                   "reference_atr_pct": None, "cells": {}}
        if supported(history):
            reference = float(history.atr_pct.median())
            unit_losses = -history.net_pct.clip(upper=0.) / history.atr_pct
            global_loss = max(.25, float(unit_losses.mean()))
            atr_sizes.loc[offered.index] = scaled(reference, offered.atr_pct)
            details["reference_atr_pct"] = reference
            details["pooled_loss_per_atr"] = global_loss
            for (state, side), rows in offered.groupby(["market_regime", "verdict"]):
                same_state = history.market_regime.eq(state)
                same_side = history.verdict.eq(side)
                regime_prior = risk_multiplier(unit_losses.loc[same_state & ~same_side], global_loss)
                cell = unit_losses.loc[same_state & same_side]
                multiplier = max(.25, risk_multiplier(cell, regime_prior))
                downside_sizes.loc[rows.index] = scaled(reference * global_loss, rows.atr_pct * multiplier)
                details["cells"][f"{state}/{side}"] = {"settled_fills": len(cell), "loss_per_atr": multiplier}
        audit.append(details)
    return atr_sizes, downside_sizes, audit


def weights(seed, ledger, fills):
    for rows in (seed, ledger, fills):
        if not np.isfinite(rows.atr_pct).all() or not rows.atr_pct.gt(0).all():
            raise ValueError("Position sizes require positive ATR measured before the fill")
    monthly_atr, monthly_downside, audit = monthly_sizes(ledger, fills)
    fixed = pd.Series(BASE, index=fills.index, dtype=float)
    ref_atr = float(seed.atr_pct.median()) if supported(seed) else None
    annual = scaled(ref_atr, fills.atr_pct) if ref_atr is not None else fixed
    return fills.assign(full_notional=1., constant_notional=fixed, frozen_atr=annual,
                        monthly_atr=monthly_atr, monthly_regime_downside=monthly_downside), {
                            "reference_prior_atr_pct": ref_atr, "reference_prior_fills": len(seed), "monthly": audit}


def contribution(rows, size):
    stake = rows[size]
    pnl = rows.net_pct * stake
    drawdown = np.r_[0., pnl.cumsum().to_numpy()]
    same_budget = rows.net_pct * (stake.mean() if len(stake) else 0.)
    context_stake = rows.groupby(CONTEXT, observed=True)[size].transform("mean")
    return {**observed_target(pnl), "notional_sum": float(stake.sum()), "mean_allocation": float(stake.mean()) if len(stake) else None,
            "max_drawdown_pct": float(np.max(np.maximum.accumulate(drawdown) - drawdown)),
            "total_losses_pct": float(pnl.loc[pnl.lt(0)].sum()),
            "same_total_notional_net_pct": float(same_budget.sum()),
            "net_delta_vs_same_notional_pct": float(pnl.sum() - same_budget.sum()),
            "net_delta_vs_same_notional_in_month_regime_side_pct": float((rows.net_pct * (stake - context_stake)).sum())}


def measure(fills):
    if not fills[list(SIZES)].apply(lambda series: series.between(MINIMUM, 1.)).all().all():
        raise ValueError("All methods must stay within the same capital ceiling")
    if (fills.timestamp.iloc[1:].to_numpy() < fills.complete_at.iloc[:-1].to_numpy()).any():
        raise ValueError("The position-sizing comparison requires non-overlapping entries")
    baseline_wins = int(fills.net_pct.gt(0).sum())
    results = {}
    for size in SIZES:
        outcome = contribution(fills, size)
        if outcome["wins"] != baseline_wins:
            raise ValueError("All positive sizing fractions must preserve win counts")
        exclusions = {}
        for month in sorted(fills.block_start.unique()):
            result = contribution(fills.loc[fills.block_start.ne(month)], size)
            exclusions[month.date().isoformat()] = {key: result[key] for key in ("n", "sum_net_pct", "net_delta_vs_same_notional_pct")}
        results[size] = {**outcome, "omit_each_month": exclusions}
    return results


def compare(seed, future, preceding, year):
    july = pd.Timestamp(year - 1, 7, 1)
    earlier = preceding.loc[preceding.signal_at.lt(july)] if preceding is not None else seed.iloc[:0]
    ledger = pd.concat([earlier, seed, future])
    if not ledger.index.is_unique:
        raise ValueError("The position-sizing ledger requires one forecast per candidate clock")
    wick = guards.wick_rule(seed)
    reports, outcomes = {}, {}
    for policy in POLICIES:
        if policy == "fixed_55":
            eligible = ledger.loc[ledger.probability.ge(TARGET)]
        else:
            eligible = ranges.apply(ledger, wick)
        admitted = pair.EXECUTION.DISJOINT(eligible.loc[eligible.index.isin(future.index)])
        prior = pair.EXECUTION.DISJOINT(eligible.loc[eligible.index.isin(seed.index)])
        if admitted.probability.lt(TARGET).any():
            raise ValueError("The original 55% entry probability must hold")
        fills, fit = weights(prior, eligible, admitted)
        reports[policy] = {"sizing_fit": fit, "sizes": measure(fills),
                           "by_regime": {state: {name: contribution(rows, name) for name in SIZES}
                                         for state, rows in fills.groupby("market_regime")}}
        outcomes[policy] = fills
    return {"clocks": len(future), "wick_guard": wick, "policies": reports}, outcomes


def main():
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage, preceding = {}, {}, None
    books = {name: [] for name in POLICIES}
    for load, options, years in sources:
        candidates, _ = load(**options)
        quoted, coverage[load.__name__] = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(quoted)
        for year in years:
            seed, future, proof = pooled.forecasts(ticker, clock, year)
            report, fills = compare(seed, future, preceding, year)
            results[str(year)] = {**report, "fit_audit": proof}
            preceding = future
            for policy, book in fills.items():
                books[policy].append(book)
            print(year, {policy: {name: (stats["n"], round(stats["sum_net_pct"], 2), round(stats["net_delta_vs_same_notional_pct"], 2))
                                  for name, stats in variant["sizes"].items()} for policy, variant in report["policies"].items()}, flush=True)
    aggregate = {policy: measure(pd.concat(parts).sort_values("timestamp")) for policy, parts in books.items()}
    write_json(OUTPUT, {"stage": "fixed_signals_with_causal_position_notional", "results": results, "all_years": aggregate,
                        "sources": coverage, "win_floor": TARGET, "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY,
                        "hold_minutes": TWO.movement.minute.HOLD_MINUTES, "fee_per_side": TWO.movement.archive.FEE,
                        "slippage_per_side": TWO.movement.archive.SLIP, "constant_allocation_fraction": BASE,
                        "min_allocation_fraction": MINIMUM, "max_allocation_fraction": 1.,
                        "protocol": ("Use identical non-overlapping positions, entry and exit prices, signals, costs and starting capital. "
                                     "Compare full and constant allocations with inverse ATR scaled against prior H2 or trailing monthly "
                                     "data. The adaptive alternative shrinks loss per ATR by regime and side using earlier settled "
                                     "positions. Fewer than 12 prior fills or three months falls back to the constant allocation. "
                                     "Use each fill's allocated fraction times its net return without compounding. Compare with equal "
                                     "allocation of the same total realized notional and equal allocation within month, regime and side "
                                     "as retrospective controls. Repeat the comparison after omitting every signal month.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
