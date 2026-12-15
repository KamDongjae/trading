"""Compare cohort size and chronological refits on the same four-hour Binance actions."""
import argparse

import pandas as pd

import score_entry_binance_candle_pair_gate as pair
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_expanded_training.json")


def fit_window(ticker, clock, cutoff, until, lookback_months=None):
    earliest = cutoff - pd.DateOffset(months=lookback_months) if lookback_months else ticker.signal_at.min()
    ticker_window = ticker.loc[ticker.signal_at.ge(earliest) & ticker.signal_at.lt(until)]
    clock_window = clock.loc[clock.signal_at.ge(earliest) & clock.signal_at.lt(until)]
    scored, _, audit = pair.fit_and_score(ticker_window, clock_window, cutoff)
    chosen = pair.choose_action(scored, reverse=True)
    if not (chosen.signal_at.ge(cutoff) & chosen.signal_at.lt(until)).all():
        raise ValueError("Forecasts must stay within their declared prospective window")
    return chosen, {"model_effective_kst": cutoff.isoformat(), "last_date_exclusive_kst": until.isoformat(),
                    "training_signals_from_kst": earliest.isoformat(), **audit}


def quarterly(ticker, clock, begins, ends):
    outputs, evidence = [], []
    starts = pd.date_range(begins, ends, freq="QS", inclusive="left")
    for start in starts:
        until = min(ends, start + pd.DateOffset(months=3))
        if not clock.signal_at.between(start, until, inclusive="left").any():
            continue
        prediction, date = fit_window(ticker, clock, start, until)
        outputs.append(prediction)
        evidence.append(date)
    return pd.concat(outputs).sort_index(), evidence


def roll_regime_filters(ledger, future, probability_floors=pair.PROBABILITY_FLOORS):
    picks, evidence = [], []
    for month, orders in future.groupby("block_start", sort=True):
        earlier = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - pd.DateOffset(months=12))]
        if len(earlier) and earlier.complete_at.max() >= month:
            raise ValueError("A monthly decision cannot use an unsettled result")
        rules, forecast = pair.validate_region_cuts(earlier, orders, probability_floors)
        picks.append(forecast)
        evidence.append({"month_start_kst": month.isoformat(), "count_of_closed_predictions": len(earlier),
                         "newest_closed_outcome_kst": earlier.complete_at.max().isoformat() if len(earlier) else None,
                         "cuts": {name: info for name, info in rules.items() if info is not None}})
    return pd.concat(picks).sort_index() if picks else future.iloc[:0], evidence


def compare(methods, base_slots, prior):
    expected = methods["prior_h1_frozen"][0].index
    result = {}
    for method, (predicted, training_log) in methods.items():
        if not predicted.index.equals(expected):
            raise ValueError("Training variants must compare all of the same paired clocks")
        valid = predicted.loc[base_slots]
        known = pd.concat([prior, predicted]).sort_index()
        adaptive, monthly = roll_regime_filters(known, predicted)
        chosen = predicted.loc[predicted.probability.ge(TARGET)]
        state_side = (valid.market_regime + "/" + valid.verdict)
        result[method] = {"training_log": training_log, "identical_slot_outcome": observed_target(valid.net_pct),
                          "fixed_55": pair.policy_summary(chosen), "adapted_monthly_gate": pair.policy_summary(adaptive),
                          "chronological_gate_log": monthly, "score_order": score_win_order(predicted, "probability",
                                                                                          ("block_start", "market_regime", "verdict")),
                          "state_direction_same_slots": {name: observed_target(valid.loc[state_side.eq(name), "net_pct"])
                                                         for name in sorted(state_side.unique())},
                          "pre_holdout_validation_size": len(prior)}
    return result


def evaluate(ticker, clock, start):
    ends = start + pd.DateOffset(years=1)
    prior_h2 = start - pd.DateOffset(months=6)
    original, original_metadata = fit_window(ticker, clock, prior_h2, ends, lookback_months=6)
    baseline = original.loc[original.signal_at.ge(start)]
    prior = original.loc[original.complete_at.lt(start)]
    twelve_month, recent_meta = fit_window(ticker, clock, start, ends, lookback_months=12)
    methods = {"prior_h1_frozen": (baseline, [original_metadata]), "previous_year_frozen": (twelve_month, [recent_meta])}
    if ticker.signal_at.min() < start - pd.DateOffset(years=1):
        all_prior, metadata = fit_window(ticker, clock, start, ends)
        methods["all_prior_years_frozen"] = (all_prior, [metadata])
    methods["expanding_quarterly"] = quarterly(ticker, clock, start, ends)
    slots = pair.EXECUTION.DISJOINT(baseline).index
    return {"holdout_from_kst": start.isoformat(), "holdout_end_exclusive_kst": ends.isoformat(),
            "common_clocks": len(baseline), "common_slots": len(slots), "results": compare(methods, slots, prior)}


def main():
    earlier, _ = pair.two.earlier_clocks()
    first, coverage_first = pair.two.load_paths(earlier, fourth_minute=True)
    t1, c1 = pair.pair_features(first)
    old = evaluate(t1, c1, pair.two.vintage.HOLDOUT)
    modern, _ = pair.two.modern_clocks()
    later, coverage_later = pair.two.load_paths(modern, fourth_minute=True)
    t2, c2 = pair.pair_features(pd.concat([first, later], ignore_index=True))
    current = evaluate(t2, c2, pair.two.movement.HOLDOUT)
    results = {"2024": old, "2026": current}
    write_json(OUTPUT, {"stage": "historical_training_window_benchmark_on_identical_clocks", "results": results,
                        "quote_sources": {"2023_2024": coverage_first, "2025_2026": coverage_later},
                        "fee_per_side": pair.two.movement.archive.FEE, "slippage_per_side": pair.two.movement.archive.SLIP,
                        "protocol": ("Retain the same four candidate-direction choices and prefill features. The first variant reproduces "
                                     "a frozen model trained in the first six months of the previous year. Compare fitting on the entire "
                                     "previous year, all available preceding years, and expanding quarterly refits. Every fit excludes "
                                     "outcomes unsettled on its start date. For the monthly gate, use earlier predictions that were "
                                     "produced out of sample, starting with the previous year's second-half predictions from the "
                                     "six-month model. Keep the same five-minute entry, exact four-hour hold, fees and slippage.")})
    for name, source in results.items():
        print(name, source["common_slots"], {method: {k: (v[k]["one_position"]["n"], v[k]["one_position"]["wins"],
                                                          round(v[k]["one_position"]["sum_net_pct"], 2))
                                                   for k in ("fixed_55", "adapted_monthly_gate")}
                                             for method, v in source["results"].items()}, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
