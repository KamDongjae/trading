"""Test closed-minute range and adverse-wick vetoes on fixed Binance actions."""
import argparse
from functools import partial

import numpy as np
import pandas as pd

import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_prefill_loss_filter as controls
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_prefill_range.json")
TWO = pair.two
FIELDS = {"atr_ceiling": "atr_pct", "range_ceiling": "range_to_atr", "wick_ceiling": "adverse_wick_to_atr",
          "range_band": "range_to_atr"}
CEILINGS = (.50, .65, .80)
FLOORS = (.45, .50, TARGET)
OHLC = ["open", "high", "low", "close"]
COHORTS = {2024: TWO.earlier_clocks, 2025: partial(TWO.earlier_clocks, years=(2024, 2025)), 2026: TWO.modern_clocks}


def range_measurements(bars, atr):
    """Use just the four closed bars, normalizing their percent ranges by hourly ATR percent."""
    if bars.shape != (4, 4) or not (np.isfinite(bars).all() and (bars > 0).all() and np.isfinite(atr) and atr > 0):
        return (np.nan, np.nan, np.nan)
    opening, high, low, close = bars.T
    if (high < np.maximum(opening, close)).any() or (low > np.minimum(opening, close)).any():
        raise ValueError("Inconsistent OHLC in a closed Binance minute")
    first, last = opening[0], close[-1]
    scale = 100 / (first * atr)
    return ((high.max() - low.min()) * scale,
            (min(first, last) - low.min()) * scale,
            (high.max() - max(first, last)) * scale)


def attach_ranges(rows, frames):
    records = []
    for key, contract, signal, atr in zip(rows.index, rows.contract, rows.signal_at, rows.atr_pct, strict=True):
        day = (signal - TWO.movement.minute.KST).date().isoformat()
        expected = pd.date_range(signal, periods=4, freq="min")
        bars = frames[contract, day].reindex(expected)[OHLC].to_numpy(dtype=float)
        records.append((key, *range_measurements(bars, atr)))
    features = pd.DataFrame(records, columns=["row", "range_to_atr", "long_wick_to_atr", "short_wick_to_atr"]).set_index("row")
    return rows.join(features, how="left", validate="one_to_one")


def actions(ticker, clock, start, cutoff, end):
    tickers = ticker.loc[ticker.signal_at.ge(start) & ticker.signal_at.lt(end)]
    clocks = clock.loc[clock.signal_at.ge(start) & clock.signal_at.lt(end)]
    predicted, _, fit = pair.fit_and_score(tickers, clocks, cutoff)
    choices = pair.choose_action(predicted, reverse=True)
    return choices.assign(adverse_wick_to_atr=choices.long_wick_to_atr.where(choices.verdict.eq("LONG"), choices.short_wick_to_atr)), {
        **fit, "model_cutoff_kst": cutoff.isoformat(), "training_from_kst": start.isoformat()}


def rule(history, name, ceiling, floor):
    field = FIELDS[name]
    values = history[field].dropna()
    if values.empty:
        return None
    return {"name": name, "field": field, "upper_quantile": ceiling, "win_floor": floor,
            "maximum": float(values.quantile(ceiling)), "minimum": float(values.quantile(.20)) if name == "range_band" else 0.}


def apply(rows, guard):
    if guard is None:
        return rows.iloc[:0]
    return rows.loc[rows.probability.ge(guard["win_floor"]) & rows[guard["field"]].between(guard["minimum"], guard["maximum"])]


def outcome(rows):
    return {**controls.outcome(rows), "losses_at_least_5_pct": int(rows.net_pct.le(-5).sum())}


def learn(history):
    if len(history) < MIN_CALIBRATION or history.block_start.nunique() < 3:
        return None
    candidates = []
    shared_slots = pair.EXECUTION.DISJOINT(history)
    for name in FIELDS:
        for ceiling in CEILINGS:
            for floor in FLOORS:
                guard = rule(shared_slots, name, ceiling, floor)
                admitted = apply(history, guard)
                fills = pair.EXECUTION.DISJOINT(admitted)
                months = sorted(fills.block_start.unique())
                if len(fills) < MIN_CALIBRATION or len(months) < 3 or not target_hit(fills.net_pct):
                    continue
                worst = min(pair.EXECUTION.DISJOINT(admitted.loc[admitted.block_start.ne(month)]).net_pct.sum() for month in months)
                if worst <= 0 or not pair.EXECUTION.report_sample(admitted)["holdout_55_profit_and_omissions"]:
                    continue
                filtered = apply(shared_slots, guard)
                baseline = controls.matched_count(shared_slots, filtered, "probability")
                if len(filtered) < MIN_CALIBRATION or filtered.net_pct.sum() <= baseline.net_pct.sum():
                    continue
                if filtered.net_pct.lt(0).sum() > baseline.net_pct.lt(0).sum():
                    continue
                candidates.append({**guard, "calibration_fills": len(fills), "worst_month_omission_net_pct": float(worst),
                                   "same_count_net_improvement_pct": float(filtered.net_pct.sum() - baseline.net_pct.sum())})
    return max(candidates, key=lambda item: (item["worst_month_omission_net_pct"], item["calibration_fills"]), default=None)


def monthly(past, future):
    ledger = pd.concat([past, future])
    picks, audit = [], []
    for month, offered in future.groupby("block_start", sort=True):
        history = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - pd.DateOffset(months=12))]
        plans = {}
        for (state, side), cell in offered.groupby(["market_regime", "verdict"]):
            base = history.loc[history.market_regime.eq(state) & history.verdict.eq(side)]
            guard = learn(base)
            if guard is not None:
                plans[f"{state}/{side}"] = guard
                picks.append(apply(cell, guard))
        audit.append({"month_kst": month.isoformat(), "latest_settled_kst": history.complete_at.max().isoformat() if len(history) else None,
                      "rules": plans})
    return (pd.concat(picks) if picks else future.iloc[:0]), audit


def same_count(book, selected):
    reference = controls.matched_count(book, selected, "probability")
    omissions = {}
    for month in sorted(selected.block_start.unique()):
        before = reference.loc[reference.block_start.ne(month), "net_pct"]
        after = selected.loc[selected.block_start.ne(month), "net_pct"]
        omissions[month.date().isoformat()] = {"net_delta_pct": float(after.sum() - before.sum()),
                                                "loss_count_delta": int(after.lt(0).sum() - before.lt(0).sum())}
    return {"range_policy": outcome(selected), "same_count_probability_policy": outcome(reference), "omit_each_month": omissions}


def replay(quoted, start):
    ticker, clock = pair.pair_features(quoted)
    prior_jan, prior_july = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6)
    h2, h2_fit = actions(ticker, clock, prior_jan, prior_july, start)
    future, forward_fit = actions(ticker, clock, prior_jan, start, start + pd.DateOffset(years=1))
    past = h2.loc[h2.complete_at.lt(start)]
    past_slots = pair.EXECUTION.DISJOINT(past)
    future_slots = pair.EXECUTION.DISJOINT(future)
    fixed_rules = {name: rule(past_slots, name, .80, TARGET) for name in FIELDS}
    best = learn(past)
    rolling, audit = monthly(past, future)
    policies = {"fixed_55": future.loc[future.probability.ge(TARGET)],
                **{name: apply(future, guard) for name, guard in fixed_rules.items()},
                "frozen_outcome_selected": apply(future, best), "monthly_regime_direction": rolling}
    return {"holdout_from_kst": start.isoformat(), "last_signal_kst": future.signal_at.max().isoformat(),
            "clocks": len(future), "slots": len(future_slots), "missing_range_features": int(future.range_to_atr.isna().sum()),
            "model_fit": {"prior_h2": h2_fit, "previous_year": forward_fit}, "preset_h2_rules": fixed_rules,
            "same_state_direction_win_order": score_win_order(future_slots, "probability", ("block_start", "market_regime", "verdict")),
            "frozen_learned_rule": best, "monthly_calibration": audit,
            "policies": {name: {**pair.policy_summary(rows), "risk": outcome(pair.EXECUTION.DISJOINT(rows))}
                         for name, rows in policies.items()},
            "same_count_fixed_slots": {name: same_count(future_slots, apply(future_slots, guard))
                                       for name, guard in fixed_rules.items()}}


def main(year=None):
    results, sources = {}, {}
    years = tuple(COHORTS) if year is None else (year,)
    output = OUTPUT if year is None else OUTPUT.with_stem(f"{OUTPUT.stem}_{year}")
    for holdout in years:
        selected, _ = COHORTS[holdout]()
        quoted, sources[str(holdout)] = TWO.load_paths(selected, fourth_minute=True, extra_features=attach_ranges, ranges=True)
        report = results[str(holdout)] = replay(quoted, pd.Timestamp(holdout, 1, 1))
        print(holdout, {name: (policy["risk"]["n"], policy["risk"]["wins"], round(policy["risk"]["sum_net_pct"], 2),
                               policy["risk"]["losses_at_least_5_pct"]) for name, policy in report["policies"].items()}, flush=True)
    write_json(output, {"stage": "prior_closed_minute_range_and_wick_vetoes", "results": results, "source_coverage": sources,
                        "candidate_model_training_cutoffs_kst": {str(y): "2023-01-01" if y < 2026 else "2025-01-01" for y in years},
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "protocol": ("Freeze the prior-year cost-aware action choice and 4-hour quotes. Test ceilings on hourly ATR, "
                                     "the first four closed minute candles' combined high-to-low range divided by hourly ATR, and "
                                     "the selected direction's adverse wick divided by hourly ATR. Test a middle band of the same range. "
                                     "Preset percentile thresholds use only prior second-half forecasts. Learned rules use settled forecasts "
                                     "only and require profitable 55% wins with each calibration month omitted plus same-count improvement. "
                                     "The same-count diagnostics hold a preallocated slot book fixed and use retrospective month/regime/side quotas.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, choices=tuple(COHORTS), help="Write a separate report for one holdout")
    main(parser.parse_args().year)
