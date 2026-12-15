"""Score all eligible paired Binance clocks before reserving a four-hour position."""
import argparse

import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


TWO = pair.two
ORIGINAL = TWO.ORIGINAL_CALENDAR
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_candidate_calendar.json")


def pair_calendar(quoted):
    ticker, clock = pair.pair_features(quoted)
    original = ticker.loc["LONG", ORIGINAL].reindex(clock.index)
    if not original.equals(ticker.loc["SHORT", ORIGINAL].reindex(clock.index)):
        raise ValueError("Both origins must agree on the prior candidate calendar")
    return ticker, clock.assign(**{ORIGINAL: original})


def forecast(ticker, clock, beginning, cutoff, end, *, train_on_all):
    sample = ticker.loc[ticker.signal_at.ge(beginning) & ticker.signal_at.lt(end)]
    clocks = clock.loc[clock.signal_at.ge(beginning) & clock.signal_at.lt(end)]
    if not train_on_all:
        sample = sample.loc[sample[ORIGINAL] | sample.signal_at.ge(cutoff)]
        clocks = clocks.loc[clocks[ORIGINAL] | clocks.signal_at.ge(cutoff)]
    scored, _, fit = pair.fit_and_score(sample, clocks, cutoff, strength_probes=strength.STRENGTH_PROBES,
                                      **strength.MODELS["aligned_strength"])
    if any(probe["native_decreased"] or probe["reverse_increased"] for probe in fit["full_score_strength_probes"].values()):
        raise ValueError("The expanded calendar must preserve score-strength direction")
    return guards.add_wick(pair.choose_action(scored, reverse=True)), {**fit, "test_begin_kst": cutoff.isoformat()}


def policy_result(rows, prior_fills):
    fills = pair.EXECUTION.DISJOINT(rows)
    if (fills.timestamp.iloc[1:].to_numpy() < fills.complete_at.iloc[:-1].to_numpy()).any():
        raise ValueError("A policy admitted overlapping four-hour positions")
    added = fills.loc[~fills[ORIGINAL]]
    displaced = prior_fills.loc[~prior_fills.index.isin(fills.index)]
    return {**pair.policy_summary(rows), "extra_clock_fills": observed_target(added.net_pct),
            "original_clock_fills": observed_target(fills.loc[fills[ORIGINAL], "net_pct"]),
            "displaced_original_strategy_fills": observed_target(displaced.net_pct),
            "extra_fills_by_regime": {state: observed_target(group.net_pct) for state, group in added.groupby("market_regime")}}


def compare(ticker, clock, year, preceding):
    start = pd.Timestamp(year, 1, 1)
    jan, july, end = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6), start + pd.DateOffset(years=1)
    calibrations, offers, fits = {}, {}, {}
    for name, train_on_all in (("all_clocks_original_fit", False), ("all_clocks_refitted", True)):
        h2, h2_fit = forecast(ticker, clock, jan, july, start, train_on_all=train_on_all)
        future, holdout_fit = forecast(ticker, clock, jan, start, end, train_on_all=train_on_all)
        calibrations[name] = h2.loc[h2.complete_at.lt(start)]
        offers[name] = future
        fits[name] = {"prior_h2": h2_fit, "holdout": holdout_fit}

    old_fit = offers["all_clocks_original_fit"]
    if not old_fit.index.equals(offers["all_clocks_refitted"].index):
        raise ValueError("Both expanded models must be evaluated on the same paired quotes")
    original = old_fit.loc[old_fit[ORIGINAL]]
    earlier = calibrations["all_clocks_original_fit"]
    calibrations["original_calendar"] = earlier.loc[earlier[ORIGINAL]]
    offers["original_calendar"] = original
    wick = guards.wick_rule(calibrations["original_calendar"])
    reports, strategies = {}, {}
    for name, rows in offers.items():
        seed = calibrations[name]
        past = preceding[name].loc[preceding[name].signal_at.lt(july)] if name in preceding else seed.iloc[:0]
        ledger = pd.concat([past, seed, rows])
        if not ledger.index.is_unique:
            raise ValueError("Each calendar must have unique out-of-sample clocks")
        monthly, audit = pooled.pooled_monthly(ledger, rows)
        policies = {"fixed_55": rows.loc[rows.probability.ge(TARGET)], "fixed_55_and_wick": ranges.apply(rows, wick),
                    "monthly_regime_evidence": monthly}
        if any(result.probability.lt(TARGET).any() for result in policies.values()):
            raise ValueError("The wider calendar must preserve the 55% floor")
        strategies[name] = policies
        reports[name] = {"monthly_audit": audit, "score_order": score_win_order(pair.EXECUTION.DISJOINT(rows), "probability", strength.COMPARABLE)}

    reference = {name: pair.EXECUTION.DISJOINT(rows) for name, rows in strategies["original_calendar"].items()}
    slots = pair.EXECUTION.DISJOINT(original)
    for name, policies in strategies.items():
        reports[name]["policies"] = {label: policy_result(picked, reference[label]) for label, picked in policies.items()}
        same = offers[name].loc[slots.index]
        reports[name]["same_original_slots"] = {**observed_target(same.net_pct), "side_changes": int(same.verdict.ne(slots.verdict).sum()),
                                                "ticker_changes": int(same.ticker.ne(slots.ticker).sum()),
                                                "score_order": score_win_order(same, "probability", strength.COMPARABLE)}
    added = old_fit.loc[~old_fit[ORIGINAL]]
    return ({"original_clocks": len(original), "added_clocks": len(added), "latest_signal_kst": old_fit.signal_at.max().isoformat(),
             "added_clocks_by_regime": added.market_regime.value_counts().to_dict(), "fits": fits, "frozen_wick": wick,
             "variants": reports}, offers, strategies)


def main():
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage, preceding, fills = {}, {}, {}, {}
    for load, options, years in sources:
        candidates, _ = load(include_overlapping_pairs=True, **options)
        quoted, coverage[load.__name__] = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair_calendar(quoted)
        for year in years:
            report, preceding, strategies = compare(ticker, clock, year, preceding)
            results[str(year)] = report
            for name, policies in strategies.items():
                for label, rows in policies.items():
                    fills.setdefault(name, {}).setdefault(label, []).append(rows)
            print(year, report["original_clocks"], report["added_clocks"],
                  {name: {label: (metrics["one_position"]["n"], metrics["one_position"]["wins"],
                                  round(metrics["one_position"]["sum_net_pct"], 2))
                          for label, metrics in item["policies"].items()} for name, item in report["variants"].items()}, flush=True)
    total_reference = {label: pair.EXECUTION.DISJOINT(pd.concat(parts)) for label, parts in fills["original_calendar"].items()}
    aggregate = {name: {label: policy_result(pd.concat(parts), total_reference[label]) for label, parts in policies.items()}
                 for name, policies in fills.items()}
    write_json(OUTPUT, {"stage": "one_position_after_scoring_all_paired_candidates", "results": results, "all_years": aggregate,
                        "sources": coverage, "win_floor": TARGET, "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY,
                        "hold_minutes": TWO.movement.minute.HOLD_MINUTES, "fee_per_side": TWO.movement.archive.FEE,
                        "slippage_per_side": TWO.movement.archive.SLIP,
                        "protocol": ("Use the same frozen long-origin tail and the best proposal from each origin. Add hourly paired "
                                     "candidates skipped solely by the original four-hour spacing within regime. Compare the frozen "
                                     "aligned model on the existing and expanded calendars, then refit on the expanded prior-year "
                                     "calendar. Keep the same wick cap, entry delay, fees, non-overlapping four-hour positions and "
                                     "55% floor. Monthly rules use only already settled out-of-sample forecasts. Report substitutions "
                                     "of actual fills, including trades displaced by an earlier eligible expanded-calendar fill.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
