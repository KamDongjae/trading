"""Evaluate side-probability separation as a gate on existing Binance entries."""
import argparse

import numpy as np
import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_liquidity as filters
import score_entry_binance_candle_monthly_direction as direction
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_prefill_range as ranges
from score_entry_net_policy_audit import TARGET, observed_target
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_direction_gap.json")
GAP = "opposite_side_probability_gap"
THRESHOLDS = (.10, .20)
FLOORS = tuple((GAP, value) for value in THRESHOLDS)


def score_gap(scored):
    """Compare the best action with the highest opposite-side win forecast on either ticker."""
    native_long = scored.verdict.eq("LONG")
    prices = pd.DataFrame({"p_long": scored.p_native.where(native_long, scored.p_reverse),
                           "p_short": scored.p_reverse.where(native_long, scored.p_native)})
    hours = prices.index.names[1:]
    best = prices.groupby(level=hours).max()
    spread = prices.p_long - prices.p_short
    agree = spread.gt(0).groupby(level=hours).all() | spread.lt(0).groupby(level=hours).all()
    choices = direction.action(scored).join(best, validate="one_to_one")
    if not np.allclose(choices.probability, choices[["p_long", "p_short"]].max(axis=1), rtol=0, atol=1e-12):
        raise ValueError("The gap must keep the exact chosen action and the associated entry probability")
    opposite = choices.p_short.where(choices.verdict.eq("LONG"), choices.p_long)
    gap = choices.probability - opposite
    if not gap.between(0., 1.).all():
        raise ValueError("The chosen action score must be at least its opposite-side alternative")
    return choices.assign(**{GAP: gap}, best_opposite_probability=opposite, both_tickers_agree=agree)


def period(ticker, clock, beginning, cutoff, end):
    scored, fit = direction.score_period(ticker, clock, beginning, cutoff, end)
    return score_gap(scored), fit


def counts(rows):
    fields = ["signal_at", "ticker", "verdict", "market_regime", "probability", "best_opposite_probability",
              GAP, "both_tickers_agree", "net_pct"]
    result = rows[fields].copy()
    result["signal_at"] = result.signal_at.map(pd.Timestamp.isoformat)
    return result.to_dict("records")


def compare(seed, future, preceding, beginning):
    july = beginning - pd.DateOffset(months=6)
    earlier = preceding.loc[preceding.signal_at.lt(july)] if preceding is not None else seed.iloc[:0]
    ledger = pd.concat([earlier, seed, future])
    if not ledger.index.is_unique:
        raise ValueError("Every directional comparison must use unique scored clocks")
    wick = guards.wick_rule(seed)
    eligible = future.loc[future.probability.ge(TARGET)]
    wick_base = ranges.apply(future, wick)
    monthly, audit = filters.monthly(ranges.apply(ledger, wick), wick_base, FLOORS)
    fixed = {"fixed_55": eligible, "fixed_55_and_wick": wick_base, "wick_with_certified_monthly_gap": monthly}
    matched, bands, records = {}, {}, {}
    for label, parent in (("fixed_55", eligible), ("fixed_55_and_wick", wick_base)):
        slots = pair.EXECUTION.DISJOINT(parent)
        records[label] = counts(slots)
        bins = pd.cut(slots[GAP], [-1., *THRESHOLDS, 1.1], labels=["below_10_points", "10_to_20_points", "20_points_or_more"], right=False)
        bands[label] = {str(key): observed_target(rows.net_pct) for key, rows in slots.groupby(bins, observed=True)}
        for value in THRESHOLDS:
            name = f"{label}_and_gap_{round(value * 100)}"
            fixed[name] = filters.screen(parent, GAP, value)
            matched[name] = ranges.same_count(slots, filters.screen(slots, GAP, value))
        fixed[f"{label}_and_tickers_agree"] = parent.loc[parent.both_tickers_agree]
        matched[f"{label}_and_tickers_agree"] = ranges.same_count(slots, slots.loc[slots.both_tickers_agree])
    wick_slots = pair.EXECUTION.DISJOINT(wick_base)
    matched["wick_with_certified_monthly_gap"] = ranges.same_count(wick_slots, wick_slots.loc[wick_slots.index.isin(monthly.index)])
    if any(rows.probability.lt(TARGET).any() for rows in fixed.values()):
        raise ValueError("Every gap policy must preserve the 55% gate")
    return {"clocks": len(future), "latest_signal_kst": future.signal_at.max().isoformat(), "wick_rule": wick,
            "monthly_decisions": audit, "score_gap_bands": bands, "same_count": matched, "original_fills": records,
            "policies": {name: pair.policy_summary(rows) for name, rows in fixed.items()}}, fixed


def main():
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage, fills, preceding = {}, {}, {}, None
    for load, options, years in sources:
        candidates, _ = load(**options)
        quoted, coverage[load.__name__] = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(quoted)
        for year in years:
            start = pd.Timestamp(year, 1, 1)
            jan, july = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6)
            h2, fit_before = period(ticker, clock, jan, july, start)
            future, fit = period(ticker, clock, jan, start, start + pd.DateOffset(years=1))
            record, strategies = compare(h2.loc[h2.complete_at.lt(start)], future, preceding, start)
            results[str(year)] = {**record, "fit_audit": {"h2": fit_before, "holdout": fit}}
            for name, rows in strategies.items():
                fills.setdefault(name, []).append(rows)
            preceding = future
            print(year, {name: (item["one_position"]["n"], item["one_position"]["wins"],
                                round(item["one_position"]["sum_net_pct"], 2)) for name, item in record["policies"].items()}, flush=True)
    aggregate = {name: pair.policy_summary(pd.concat(parts)) for name, parts in fills.items()}
    write_json(OUTPUT, {"stage": "opposite_side_win_probability_gap_on_frozen_choices", "results": results,
                        "all_years": aggregate, "sources": coverage, "gap_floors": THRESHOLDS, "win_floor": TARGET,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "protocol": ("Keep the same frozen, strength-aligned chosen instrument and direction. Compare its probability "
                                     "with the highest score for the opposite direction on either instrument. Test gaps of at least "
                                     "10 or 20 percentage points and whether both proposals favor the same direction. For the monthly "
                                     "policy, certify a gap only from earlier settled forecasts using profitable 55% outcomes and "
                                     "strictly better net profit and fewer losses after omitting each earlier month at equal trade "
                                     "counts. Keep the original wick policy when there is no certified floor. Report fixed one-position "
                                     "capacity and separate diagnostics matched on month, regime and side counts.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
