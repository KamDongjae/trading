"""Compare a frozen paired Binance calendar with independently booked short-origin clocks."""
import argparse

import pandas as pd

import score_entry_binance_candle_expanded_training as expanded
import score_entry_binance_candle_pair_gate as pair
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_short_calendar.json")
TWO = pair.two
EXTRA = "outside_long_calendar"


def forecast(ticker, clock, cutoff, until, months, *, refit_on_extra):
    beginning = cutoff - pd.DateOffset(months=months)
    ticker = ticker.loc[ticker.signal_at.ge(beginning) & ticker.signal_at.lt(until)]
    clock = clock.loc[clock.signal_at.ge(beginning) & clock.signal_at.lt(until)]
    features = pair.CLOCK_MOVES
    if refit_on_extra:
        features = [*features, "candidate_count"]
    else:
        eligible = ~clock[EXTRA] | clock.signal_at.ge(cutoff)
        clock = clock.loc[eligible]
        ticker = ticker.loc[ticker.index.droplevel("origin_key").isin(clock.index)]
    scores, _, fit = pair.fit_and_score(ticker, clock, cutoff, clock_fields=features)
    choices = pair.choose_action(scores, reverse=True)
    if (choices.signal_at.lt(cutoff) | choices.signal_at.ge(until)).any():
        raise ValueError("Every predicted clock must fall inside the forward window")
    return choices, {**fit, "cutoff_kst": cutoff.isoformat(), "training_from_kst": beginning.isoformat()}


def split_executed(rows):
    fills = pair.EXECUTION.DISJOINT(rows)
    if len(fills) > 1 and (fills.timestamp.iloc[1:].to_numpy() < fills.complete_at.iloc[:-1].to_numpy()).any():
        raise ValueError("The calendar booked overlapping positions")
    return {"old_calendar": observed_target(fills.loc[~fills[EXTRA], "net_pct"]),
            "short_only_calendar": observed_target(fills.loc[fills[EXTRA], "net_pct"]),
            "by_final_direction": {side: observed_target(fills.loc[fills.verdict.eq(side), "net_pct"]) for side in TWO.SIDES},
            "side_changes_from_original_signal": int(fills.reversed.sum())}


def summarize(rows):
    return {**pair.policy_summary(rows), "executed_by_origin": split_executed(rows)}


def evaluate(quoted, year):
    start = pd.Timestamp(year, 1, 1)
    end = start + pd.DateOffset(years=1)
    h2 = start - pd.DateOffset(months=6)
    paired, original = pair.pair_features(quoted.loc[~quoted[EXTRA]])
    keep = quoted[EXTRA] | pd.MultiIndex.from_frame(quoted[TWO.KEY]).isin(original.index)
    ticker, clock = pair.pair_features(quoted.loc[keep], allow_single=True)
    clock[EXTRA] = ~clock.index.isin(original.index)
    if (clock["candidate_count"].eq(1) != clock[EXTRA]).any():
        raise ValueError("Only short-origin clocks outside the original pair may have a single candidate")
    pd.testing.assert_frame_equal(clock.loc[original.index, original.columns], original, check_dtype=False)
    if not ticker.loc[ticker[EXTRA], "verdict"].eq("SHORT").all() or len(paired) != len(ticker.loc[~ticker[EXTRA]]):
        raise ValueError("Keep every original pair and add only independently qualified short candidates")

    controls, control_fit = forecast(ticker, clock, start, end, 12, refit_on_extra=False)
    refit, refit_fit = forecast(ticker, clock, start, end, 12, refit_on_extra=True)
    if not controls.index.equals(refit.index):
        raise ValueError("Expanded calendars must compare every identical test clock")
    baseline = controls.loc[~controls[EXTRA]]
    added = refit.loc[refit[EXTRA]]
    slots = pair.EXECUTION.DISJOINT(baseline).index
    new_slots = pair.EXECUTION.DISJOINT(added).index
    fixed = {"old_calendar_old_fit": pair.gate(baseline, TARGET, 0),
             "expanded_calendar_old_fit": pair.gate(controls, TARGET, 0),
             "expanded_calendar_expanded_fit": pair.gate(refit, TARGET, 0),
             "short_only_expanded_fit": pair.gate(added, TARGET, 0)}
    calibration, h2_fit = forecast(ticker, clock, h2, start, 6, refit_on_extra=True)
    past = calibration.loc[calibration.complete_at.lt(start)]
    monthly, monthly_audit = expanded.roll_regime_filters(pd.concat([past, refit]).sort_index(), refit)
    return {"holdout_start_kst": start.isoformat(), "holdout_end_exclusive_kst": end.isoformat(),
            "last_signal_kst": refit.signal_at.max().isoformat(), "old_calendar_clocks": len(baseline),
            "added_short_only_clocks": len(added), "unique_short_only_tickers": int(added.ticker.nunique()),
            "added_market_regimes": {name: int(n) for name, n in added.market_regime.value_counts().items()},
            "training": {"old_fit": control_fit, "expanded_fit": refit_fit, "prior_h2_calibration": h2_fit},
            "fixed_55": {name: summarize(rows) for name, rows in fixed.items()},
            "monthly_regime_direction": summarize(monthly), "monthly_rule_audit": monthly_audit,
            "same_original_slots": {"old_fit": observed_target(baseline.loc[slots].net_pct),
                                    "expanded_fit": observed_target(refit.loc[slots].net_pct)},
            "same_new_short_only_slots": {"old_fit": observed_target(controls.loc[new_slots].net_pct),
                                          "expanded_fit": observed_target(added.loc[new_slots].net_pct)},
            "score_order_on_expanded_calendar": score_win_order(refit, "probability", ("block_start", "market_regime", "verdict"))}


def load_calendar(builder):
    selected, tails = builder(include_short_only=True)
    quoted, coverage = TWO.load_paths(selected, fourth_minute=True)
    print(builder.__name__, {"attempted": len(selected), "quoted": len(quoted),
                             "new_short_attempted": int(selected[EXTRA].sum()), "new_short_quoted": int(quoted[EXTRA].sum())}, flush=True)
    return quoted, {"minute_coverage": coverage, "frozen_native_origin_tails": tails,
                    "new_short_clocks_attempted": int(selected[EXTRA].sum()), "new_short_clocks_quoted": int(quoted[EXTRA].sum())}


def main():
    older, old_coverage = load_calendar(TWO.earlier_clocks)
    historical = evaluate(older, 2024)
    print("2024 evaluated", flush=True)
    recent, recent_coverage = load_calendar(TWO.modern_clocks)
    current = evaluate(pd.concat([older, recent], ignore_index=True), 2026)
    results = {"2024": historical, "2026": current}
    write_json(OUTPUT, {"stage": "independent_short_calendar_forward_holdout", "results": results,
                        "source_coverage": {"2023_2024": old_coverage, "2025_2026": recent_coverage},
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Keep every original two-origin clock with complete price coverage. Add only short-origin clocks "
                                     "outside the original long calendar, after independent chronological four-hour booking by regime "
                                     "and calendar year. The short proposal must meet its historical regime tail. Try either direction "
                                     "on each admissible ticker. Compare a prior-year fit on the original clock set against the same "
                                     "model family refitted on the expanded set. The portfolio acts on at most one position at a time. "
                                     "Refresh regime and direction cuts monthly from previously settled predictions. The same-slot "
                                     "diagnostics omit the probability gate and use identical clocks within each comparison.")})
    for year, report in results.items():
        outcomes = {**report["fixed_55"], "monthly": report["monthly_regime_direction"]}
        print(year, report["old_calendar_clocks"], report["added_short_only_clocks"],
              {key: (row["one_position"]["n"], row["one_position"]["wins"], round(row["one_position"]["sum_net_pct"], 2))
               for key, row in outcomes.items()}, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
