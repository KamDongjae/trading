"""Test monthly correction of Binance long/short odds before selecting an entry."""
import argparse

import numpy as np
import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_context_calibration import fit_intercept, weighted_windows
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_monthly_direction.json")
CONTEXT = ["market_regime", "verdict"]


def score_period(ticker, clock, beginning, cutoff, ending):
    ticker = ticker.loc[ticker.signal_at.ge(beginning) & ticker.signal_at.lt(ending)]
    clock = clock.loc[clock.signal_at.ge(beginning) & clock.signal_at.lt(ending)]
    rows, _, fit = pair.fit_and_score(ticker, clock, cutoff, strength_probes=strength.STRENGTH_PROBES,
                                      **strength.MODELS["aligned_strength"])
    if any(check["native_decreased"] or check["reverse_increased"] for check in fit["full_score_strength_probes"].values()):
        raise ValueError("Stronger native evidence must preserve the original direction-score ordering")
    if not rows.index.is_unique or not rows.p_cost_move.gt(0).all():
        raise ValueError("Direction calibration requires unique proposals with positive movement probability")
    return rows, {**fit, "forecast_begin_kst": cutoff.isoformat()}


def adjust_direction(rows, shift):
    """Shift native conditional log odds and preserve total movement probability."""
    native, reverse = rows.p_native, rows.p_reverse
    shift = pd.Series(shift, index=rows.index, dtype=float)
    weight = np.exp(-shift)
    shifted = rows.p_cost_move * native / (native + weight * reverse)
    shifted = shifted.where(shift.ne(0), native)
    if not shifted.between(0, rows.p_cost_move + 1e-12).all():
        raise ValueError("Adjusted action probability exceeds the movement probability")
    return rows.assign(p_native=shifted, p_reverse=rows.p_cost_move - shifted)


def fit_context(history, offered):
    pooled = fit_intercept(history, 0.)
    shifts = pd.Series(pooled, index=offered.index, dtype=float)
    contexts = {}
    for (regime, side), proposals in offered.groupby(CONTEXT, observed=True, dropna=False):
        same_origin = history.verdict.eq(side)
        same_cell = same_origin & history.market_regime.eq(regime)
        outside_origin = history.loc[~same_origin]
        within_origin = history.loc[same_origin & ~same_cell]
        inside_cell = history.loc[same_cell]
        prior = fit_intercept(within_origin, fit_intercept(outside_origin, 0.))
        shift = fit_intercept(inside_cell, prior)
        shifts.loc[proposals.index] = shift
        contexts[f"{regime}/{side}"] = {"log_odds_shift": shift, "earlier_moving_proposals": len(inside_cell),
                                        "earlier_window_weight": float(weighted_windows(inside_cell).sum())}
    return pooled, shifts, contexts


def calibrate(ledger, future):
    moving = ledger.loc[ledger.cost_sized_move].copy()
    moving["probability"] = moving.p_native / moving.p_cost_move
    moving["logged_net"] = moving.net_pct
    pooled, contextual, audit = [], [], []
    for month, offered in future.groupby("block_start", sort=True):
        history = moving.loc[moving.complete_at.lt(month) & moving.signal_at.ge(month - pd.DateOffset(years=1))]
        common, shifts, contexts = fit_context(history, offered)
        pooled.append(adjust_direction(offered, common))
        contextual.append(adjust_direction(offered, shifts))
        audit.append({"month_kst": month.isoformat(), "latest_settled_kst": history.complete_at.max().isoformat() if len(history) else None,
                      "earlier_moving_proposals": len(history), "pooled_log_odds_shift": common, "cell_fits": contexts})
    return {"fixed": future, "pooled_monthly": pd.concat(pooled), "regime_and_native_direction_monthly": pd.concat(contextual)}, audit


def action(rows):
    return guards.add_wick(pair.choose_action(rows, reverse=True).drop(columns="expected_net"))


def compare_year(ticker, clock, year, preceding):
    start = pd.Timestamp(year, 1, 1)
    jan, july, end = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6), start + pd.DateOffset(years=1)
    h2, seed_fit = score_period(ticker, clock, jan, july, start)
    future, year_fit = score_period(ticker, clock, jan, start, end)
    seed = h2.loc[h2.complete_at.lt(start)]
    earlier = preceding.loc[preceding.signal_at.lt(july)] if preceding is not None else seed.iloc[:0]
    ledger = pd.concat([earlier, seed, future])
    if not ledger.index.is_unique:
        raise ValueError("The monthly fit ledger must contain each historic candidate only once")
    modes, audit = calibrate(ledger, future)
    wick = guards.wick_rule(action(seed))
    baseline = action(future)
    shared = pair.EXECUTION.DISJOINT(baseline)
    report, admitted = {}, {}
    for name, rows in modes.items():
        if len(rows) != len(future) or not rows.index.sort_values().equals(future.index.sort_values()):
            raise ValueError("Every variant must see the same quoted proposals")
        choices = action(rows)
        slots = choices.loc[shared.index]
        strategies = {"55": choices.loc[choices.probability.ge(TARGET)], "55_and_wick": ranges.apply(choices, wick)}
        if any(rows.probability.lt(TARGET).any() for rows in strategies.values()):
            raise ValueError("A variant admitted a trade below the 55% cost-adjusted probability floor")
        moving = rows.loc[rows.cost_sized_move]
        brier = ((moving.p_native / moving.p_cost_move) - moving.win_native.astype(float)).pow(2)
        report[name] = {
            "direction_brier_given_cost_sized_move": float(brier.mean()),
            "same_slots": {**observed_target(slots.net_pct), "ticker_changes": int(slots.ticker.ne(shared.ticker).sum()),
                           "direction_changes": int(slots.verdict.ne(shared.verdict).sum()),
                           "within_context_score_order": score_win_order(slots, "probability", strength.COMPARABLE)},
            "policies": {label: pair.policy_summary(selected) for label, selected in strategies.items()},
        }
        admitted[name] = strategies
    return ({"clocks": len(baseline), "shared_slots": len(shared), "latest_signal_kst": baseline.signal_at.max().isoformat(),
             "model_fits": {"h2_seed": seed_fit, "holdout": year_fit}, "monthly_calibration": audit,
             "fixed_wick": wick, "variants": report}, admitted, future)


def main():
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    reports, quotes, fills, preceding = {}, {}, {}, None
    for load, options, years in sources:
        candidates, _ = load(**options)
        quoted, quotes[load.__name__] = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(quoted)
        for year in years:
            report, admitted, preceding = compare_year(ticker, clock, year, preceding)
            reports[str(year)] = report
            for name, policies in admitted.items():
                for label, rows in policies.items():
                    fills.setdefault(name, {}).setdefault(label, []).append(rows)
            print(year, {name: {label: (metrics["one_position"]["n"], metrics["one_position"]["wins"],
                                        round(metrics["one_position"]["sum_net_pct"], 2))
                                for label, metrics in result["policies"].items()}
                         for name, result in report["variants"].items()}, flush=True)
    all_years = {name: {label: pair.policy_summary(pd.concat(rows)) for label, rows in policies.items()}
                 for name, policies in fills.items()}
    write_json(OUTPUT, {"stage": "monthly_direction_probability_before_four_way_selection", "results": reports,
                        "all_years": all_years, "quote_sources": quotes, "win_probability_floor": TARGET,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "protocol": ("Freeze the prior-year magnitude and direction fit. At each month boundary, use the last year of "
                                     "already settled out-of-sample directional forecasts with positive net return on either side. Fit "
                                     "an intercept pooled across proposals or nested outside origin, origin outside regime, and origin "
                                     "within regime. Shift the odds of native versus reverse before ranking both actions for both symbols. "
                                     "Use the same movement probability, candidate clocks, fees, 55% floor and optional adverse-wick ceiling. "
                                     "One-position policies and month omissions use realized four-hour net returns; equal-slot diagnostics "
                                     "use the same disjoint clocks before filtering.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
