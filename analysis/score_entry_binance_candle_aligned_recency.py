"""Compare quarterly model refits and wick updates on the aligned Binance score."""
import argparse

import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_aligned_recency.json")


def quarterly_forecasts(ticker, clock, annual, annual_fit, year):
    year_start = pd.Timestamp(year, 1, 1)
    intervals = pd.date_range(year_start, periods=5, freq="QS")
    outputs, evidence = [], []
    for start, end in zip(intervals[:-1], intervals[1:], strict=True):
        if start == year_start:
            rows = annual.loc[annual.signal_at.lt(end)]
            fit = annual_fit
        else:
            begins = start - pd.DateOffset(years=1)
            rows, fit, _ = strength.score_period(ticker, clock, begins, start, end, "aligned_strength")
            rows = guards.add_wick(rows)
        if fit["training_latest_outcome_kst"] >= start.isoformat() or not rows.signal_at.between(start, end, inclusive="left").all():
            raise ValueError("A quarterly score must train on strictly earlier settlements and predict only its own quarter")
        outputs.append(rows)
        evidence.append({"start_kst": start.isoformat(), "end_exclusive_kst": end.isoformat(), **fit})
    return pd.concat(outputs).sort_index(), evidence


def rolling_wick(ledger, offered):
    selections, audit = [], []
    quarters = offered.signal_at.dt.to_period("Q").dt.start_time
    for quarter, rows in offered.groupby(quarters, sort=True):
        history = ledger.loc[ledger.complete_at.lt(quarter) & ledger.signal_at.ge(quarter - pd.DateOffset(months=6))]
        rule = guards.wick_rule(history)
        selections.append(ranges.apply(rows, rule))
        audit.append({"quarter_kst": quarter.isoformat(), "settled_forecasts": len(history),
                      "latest_used_outcome_kst": history.complete_at.max().isoformat() if len(history) else None, "rule": rule})
    return pd.concat(selections), audit


def comparison(ticker, clock, year, previous):
    h2, fixed, fits = pooled.forecasts(ticker, clock, year)
    refreshed, quarterly_fits = quarterly_forecasts(ticker, clock, fixed, fits["holdout"], year)
    if not refreshed.index.equals(fixed.index):
        raise ValueError("The fixed and refreshed models must have exactly the same opportunity clocks")
    wick = guards.wick_rule(h2)
    fixed_55 = fixed.loc[fixed.probability.ge(TARGET)]
    refit_55 = refreshed.loc[refreshed.probability.ge(TARGET)]
    policies = {"annual_score_55": fixed_55, "annual_score_annual_wick": ranges.apply(fixed_55, wick),
                "quarterly_score_55": refit_55, "quarterly_score_annual_wick": ranges.apply(refit_55, wick)}
    wick_audits, pooled_audits = {}, {}
    for label, rows in (("annual", fixed), ("quarterly", refreshed)):
        prior = previous[label].loc[previous[label].signal_at.lt(h2.signal_at.min())] if label in previous else h2.iloc[:0]
        ledger = pd.concat([prior, h2, rows])
        if not ledger.index.is_unique:
            raise ValueError("No quarterly decision may reuse a clock label")
        policies[f"{label}_score_quarterly_wick"], wick_audits[label] = rolling_wick(ledger, rows)
        policies[f"{label}_score_pooled_monthly"], pooled_audits[label] = pooled.pooled_monthly(ledger, rows)
    if any(trades.probability.lt(TARGET).any() for trades in policies.values()):
        raise ValueError("All accepted strategies must respect the same minimum score")
    same = pair.EXECUTION.DISJOINT(fixed).index
    return {"clocks": len(fixed), "matched_slots": len(same), "last_signal_kst": fixed.signal_at.max().isoformat(),
            "frozen_fits": fits, "quarterly_fits": quarterly_fits, "wick_updates": wick_audits, "pooled_audits": pooled_audits,
            "policies": {policy: {**pair.policy_summary(rows), "risk": ranges.outcome(pair.EXECUTION.DISJOINT(rows))}
                         for policy,rows in policies.items()},
            "same_clock_diagnostic": {key: {**ranges.outcome(rows.loc[same]),
                                             "win_order": score_win_order(rows.loc[same], "probability", strength.COMPARABLE)}
                                      for key, rows in (("annual", fixed), ("quarterly", refreshed))}}, {"annual": fixed, "quarterly": refreshed}


def main():
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage, preceding = {}, {}, {}
    for source, args, years in sources:
        selected, _ = source(**args)
        quotes, coverage[source.__name__] = TWO.load_paths(selected, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(quotes)
        for year in years:
            result, preceding = comparison(ticker, clock, year, preceding)
            results[str(year)] = result
            print(year, {name: (p["risk"]["n"],p["risk"]["wins"],round(p["risk"]["sum_net_pct"],2))
                         for name,p in result["policies"].items()}, flush=True)
    write_json(OUTPUT, {"stage": "quarterly_refit_and_wick_refresh_on_aligned_binance_clocks", "results": results,
                        "quote_source": coverage, "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "hold_minutes": TWO.movement.minute.HOLD_MINUTES, "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY,
                        "protocol": ("On identical clocks compare a frozen prior-year model and the same model rebuilt each quarter "
                                     "using the trailing twelve months. Use only settlements earlier than the fit. Independently "
                                     "compare the prior-H2 frozen wick cap with an 80th-percentile cap refreshed quarterly from "
                                     "the last six months of settled predictions for that policy. Compare monthly regime scopes "
                                     "and keep costs, one-position booking, the direction-strength constraint and 55% floor fixed.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
