"""Test completed-minute liquidity floors on frozen Binance four-hour entry scores."""
import argparse

import numpy as np
import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_liquidity.json")
FIELDS = ("quote_turnover", "relative_btc_turnover", "trade_count")
QUANTILE = .20


def totals(frame, minutes):
    values = frame.reindex(minutes)[["quote_volume", "trades"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        return np.nan, np.nan
    return values.sum(axis=0)


def attach_liquidity(rows, frames):
    rows = ranges.attach_ranges(rows, frames)
    minute = TWO.movement.minute
    market = TWO.movement.confirmation.MARKET
    market_totals, features = {}, []
    for key, row in rows.iterrows():
        signal = row.signal_at
        day = (signal - minute.KST).date().isoformat()
        closed = pd.date_range(signal, periods=4, freq="min")
        if signal not in market_totals:
            market_totals[signal], _ = totals(frames[market, day], closed)
        turnover, trades = totals(frames[row.contract, day], closed)
        btc = market_totals[signal]
        features.append((key, turnover, turnover / btc if btc > 0 else np.nan, trades))
    liquidity = pd.DataFrame(features, columns=["row", *FIELDS]).set_index("row")
    return rows.join(liquidity, validate="one_to_one")


def liquidity_floors(rows):
    return {field: float(values.quantile(QUANTILE)) for field in FIELDS
            if len(values := rows[field].dropna()) >= MIN_CALIBRATION}


def screen(rows, field, floor):
    return rows.loc[rows[field].ge(floor)]


def certify(history, floors=None):
    book = pair.EXECUTION.DISJOINT(history)
    options = liquidity_floors(book).items() if floors is None else floors
    candidates = []
    for field, floor in options:
        keep = screen(book, field, floor)
        if len(keep) < MIN_CALIBRATION or keep.block_start.nunique() < 3:
            continue
        if not pair.policy_summary(screen(history, field, floor))["holdout_55_profit_and_omissions"]:
            continue
        comparison = ranges.same_count(book, keep)
        net = comparison["range_policy"]["sum_net_pct"] - comparison["same_count_probability_policy"]["sum_net_pct"]
        losses = comparison["range_policy"]["loss_count"] - comparison["same_count_probability_policy"]["loss_count"]
        if net <= 0 or losses >= 0 or any(v["net_delta_pct"] <= 0 or v["loss_count_delta"] >= 0
                                            for v in comparison["omit_each_month"].values()):
            continue
        candidates.append({"field": field, "minimum": floor, "calibration_slots": len(keep), "net_delta_pct": net,
                           "loss_count_delta": losses, "worst_month_omission_delta_pct":
                           min(v["net_delta_pct"] for v in comparison["omit_each_month"].values())})
    return max(candidates, key=lambda item: item["worst_month_omission_delta_pct"], default=None)


def monthly(ledger, future, floors=None):
    result, audit = [], []
    for month, offered in future.groupby("block_start", sort=True):
        previous = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - pd.DateOffset(years=1))]
        decisions, cache = {}, {}
        for (regime, side), rows in offered.groupby(["market_regime", "verdict"]):
            for scope in ((regime, side), (regime, None), (None, None)):
                if scope not in cache:
                    state, direction = scope
                    known = previous
                    if state is not None:
                        known = known.loc[known.market_regime.eq(state)]
                    if direction is not None:
                        known = known.loc[known.verdict.eq(direction)]
                    slots = len(pair.EXECUTION.DISJOINT(known))
                    cache[scope] = (slots, certify(known, floors) if slots >= MIN_CALIBRATION else None)
                slots, rule = cache[scope]
                if slots >= MIN_CALIBRATION:
                    break
            decisions[f"{regime}/{side}"] = {"support_scope": list(scope), "earlier_slots": slots, "rule": rule}
            result.append(screen(rows, rule["field"], rule["minimum"]) if rule is not None else rows)
        audit.append({"month_kst": month.isoformat(), "latest_settled_kst": previous.complete_at.max().isoformat() if len(previous) else None,
                      "decisions": decisions})
    return (pd.concat(result) if result else future.iloc[:0]), audit


def compare(seed, future, preceding, beginning):
    july = beginning - pd.DateOffset(months=6)
    earlier = preceding.loc[preceding.signal_at.lt(july)] if preceding is not None else seed.iloc[:0]
    ledger = pd.concat([earlier, seed, future])
    if not ledger.index.is_unique:
        raise ValueError("Each archived signal clock must occur only once in the liquidity ledger")
    wick = guards.wick_rule(seed)
    baseline = future.loc[future.probability.ge(TARGET)]
    wick_base = ranges.apply(future, wick)
    floors = liquidity_floors(pair.EXECUTION.DISJOINT(seed))
    strategies = {"fixed_55": baseline, "fixed_55_and_wick": wick_base}
    adaptive, audit = monthly(ranges.apply(ledger, wick), wick_base)
    strategies["wick_with_certified_monthly_floor"] = adaptive
    matched = {}
    for name, parent in (("fixed_55", baseline), ("fixed_55_and_wick", wick_base)):
        common = pair.EXECUTION.DISJOINT(parent)
        for field, floor in floors.items():
            label = f"{name}_and_{field}"
            strategies[label] = screen(parent, field, floor)
            matched[label] = ranges.same_count(common, screen(common, field, floor))
    shared_wick_slots = pair.EXECUTION.DISJOINT(wick_base)
    matched["wick_with_certified_monthly_floor"] = ranges.same_count(shared_wick_slots,
                                                                    shared_wick_slots.loc[shared_wick_slots.index.isin(adaptive.index)])
    if any(rows.probability.lt(TARGET).any() for rows in strategies.values()):
        raise ValueError("A liquidity screen must preserve the fixed minimum win probability")
    return {"clocks": len(future), "latest_signal_kst": future.signal_at.max().isoformat(),
            "missing_feature_counts": {field: int(future[field].isna().sum()) for field in FIELDS},
            "annual_floors": floors, "wick_guard": wick, "monthly_decisions": audit, "equal_trade_counts": matched,
            "policies": {name: {**pair.policy_summary(rows), "risk": ranges.outcome(pair.EXECUTION.DISJOINT(rows))}
                         for name, rows in strategies.items()}}, strategies


def main():
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage, fills, preceding = {}, {}, {}, None
    for load, options, years in sources:
        candidates, _ = load(**options)
        quoted, coverage[load.__name__] = TWO.load_paths(candidates, fourth_minute=True, extra_features=attach_liquidity,
                                                       ranges=True, flow=True)
        ticker, clock = pair.pair_features(quoted)
        for year in years:
            seed, future, fit_audit = pooled.forecasts(ticker, clock, year)
            report, strategies = compare(seed, future, preceding, pd.Timestamp(year, 1, 1))
            results[str(year)] = {**report, "fit_audit": fit_audit}
            for name, rows in strategies.items():
                fills.setdefault(name, []).append(rows)
            preceding = future
            print(year, {name: (p["risk"]["n"], p["risk"]["wins"], round(p["risk"]["sum_net_pct"], 2))
                         for name, p in report["policies"].items()}, flush=True)
    aggregate = {name: pair.policy_summary(pd.concat(parts)) for name, parts in fills.items()}
    write_json(OUTPUT, {"stage": "prefill_quote_turnover_and_execution_activity_floors", "results": results,
                        "all_years": aggregate, "sources": coverage, "win_floor": TARGET, "floor_quantile": QUANTILE,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "protocol": ("Use completed USD-M minute klines opened at signal time through minute three. Test quote "
                                     "turnover, turnover divided by BTC turnover over the same minutes, and transaction count. "
                                     "Compare preset lower-quintile floors from the prior H2 forecast book and monthly floors "
                                     "certified on earlier settlements. Monthly decisions require profitable 55% results and "
                                     "strictly better net return and fewer losses at matching month/regime/side counts after "
                                     "excluding any single earlier month. Try regime/direction, regime, then all markets when "
                                     "a cell has insufficient earlier trades. Keep the baseline wick policy where no floor is "
                                     "certified. Keep the scores, selected directions and costs identical across screens.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
