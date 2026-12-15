"""Check whether completed BTC hourly trend transitions improve four-hour Binance entries."""
import argparse

import numpy as np
import pandas as pd

import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


TWO = pair.two
ARCHIVE = TWO.movement.archive
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_market_transition.json")
HOUR = pd.Timedelta(hours=1)
DIRECTION_FIELDS = ("btc_four_hour_trend", "btc_previous_twenty_hour_trend", "btc_trend_acceleration")
RANGE_FIELDS = ("btc_transition", "btc_volatility_ratio", "btc_trend_efficiency")


def completed_btc_features(bars):
    hourly = bars.sort_index().asfreq("h")
    close = hourly.close.where(hourly.volume.gt(0) & hourly.close.gt(0))
    move = 100. * np.log(close).diff()
    fast = move.rolling(4).mean()
    previous = move.shift(4).rolling(20).mean()
    recent_vol = move.rolling(4).std()
    prior_vol = move.shift(4).rolling(20).std()
    efficiency = move.rolling(12).sum().abs() / move.abs().rolling(12).sum().replace(0., np.nan)
    state = fast.mul(previous).lt(0).astype(float).where(fast.notna() & previous.notna())
    values = pd.DataFrame({"btc_four_hour_trend": fast, "btc_previous_twenty_hour_trend": previous,
                           "btc_trend_acceleration": fast - previous, "btc_transition": state,
                           "btc_volatility_ratio": recent_vol / prior_vol.replace(0., np.nan), "btc_trend_efficiency": efficiency})
    return values.set_axis(values.index + HOUR).replace([np.inf, -np.inf], np.nan)


def load_btc():
    fields = ["open", "close", "volume"]
    old = pd.concat([ARCHIVE.history(year, "BTC")[fields] for year in (2022, 2023)])
    newer = ARCHIVE.history(2026, "BTC")[fields]
    overlap = old.index.intersection(newer.index)
    if overlap.empty:
        raise ValueError("Historical and current BTC quotes need a shared date range to verify alignment")
    if not np.allclose(old.loc[overlap, "close"], newer.loc[overlap, "close"], atol=1e-8, rtol=1e-10):
        raise ValueError("Historical BTC closes and the local archive disagree in their overlap")
    bars = pd.concat([old, newer])
    bars = bars.loc[~bars.index.duplicated(keep="last")].sort_index()
    return completed_btc_features(bars), {"first_bar_open_kst": bars.index.min().isoformat(),
                                         "last_bar_open_kst": bars.index.max().isoformat(), "matching_overlap_bars": len(overlap)}


def attach(ticker, clock, market):
    inputs = ticker.join(market, on="signal_at", validate="many_to_one")
    sign = np.where(inputs.verdict.eq("LONG"), 1., -1.)
    inputs[list(DIRECTION_FIELDS)] = inputs[list(DIRECTION_FIELDS)].mul(sign, axis=0)
    return inputs, clock.join(market[list(RANGE_FIELDS)], on="signal_at", validate="many_to_one")


def period(ticker, clock, begins, start, end, market_features):
    tape = ticker.loc[ticker.signal_at.ge(begins) & ticker.signal_at.lt(end)]
    hours = clock.loc[clock.signal_at.ge(begins) & clock.signal_at.lt(end)]
    options = dict(strength.MODELS["aligned_strength"])
    if market_features:
        options.update(move_fields=[*strength.VOLATILITY_INPUTS, *RANGE_FIELDS], direction_fields=[*pair.DIRECTION, *DIRECTION_FIELDS, *RANGE_FIELDS],
                       clock_fields=[*pair.CLOCK_MOVES, *RANGE_FIELDS])
    scored, _, meta = pair.fit_and_score(tape, hours, start, strength_probes=strength.STRENGTH_PROBES, **options)
    if any(result["native_decreased"] or result["reverse_increased"] for result in meta["full_score_strength_probes"].values()):
        raise ValueError("A BTC feature must preserve the existing direction-strength score invariant")
    return guards.add_wick(pair.choose_action(scored, reverse=True)), {**meta, "forecast_begin_kst": start.isoformat()}


def compare(ticker, clock, year, preceding):
    start = pd.Timestamp(year, 1, 1)
    jan, july, end = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6), start + pd.DateOffset(years=1)
    reports, offers = {}, {}
    for name, use_features in (("aligned_control", False), ("with_btc_transitions", True)):
        calibration, h2_fit = period(ticker, clock, jan, july, start, use_features)
        future, fit = period(ticker, clock, jan, start, end, use_features)
        h2 = calibration.loc[calibration.complete_at.lt(start)]
        earlier = preceding[name].loc[preceding[name].signal_at.lt(h2.signal_at.min())] if name in preceding else h2.iloc[:0]
        ledger = pd.concat([earlier, h2, future])
        if not ledger.index.is_unique:
            raise ValueError("Monthly decisions require one scored forecast per clock")
        monthly, _ = pooled.pooled_monthly(ledger, future)
        target = future.loc[future.probability.ge(TARGET)]
        wicked = ranges.apply(future, guards.wick_rule(h2))
        offers[name] = future
        cases = {"fixed_55": target, "fixed_55_and_wick": wicked, "pooled_monthly": monthly}
        switched = {"opposing_btc_trends": target.loc[target.btc_transition.eq(1.)],
                    "same_direction_btc_trends": target.loc[target.btc_transition.eq(0.)]}
        reports[name] = {"forecast_fits": {"calibration": h2_fit, "holdout": fit},
                         "btc_coverage": {"missing_any_on_holdout": int(future[[*DIRECTION_FIELDS, *RANGE_FIELDS]].isna().any(axis=1).sum()),
                                          "missing_any_on_h2": int(h2[[*DIRECTION_FIELDS, *RANGE_FIELDS]].isna().any(axis=1).sum())},
                         "policies": {policy: {**pair.policy_summary(rows), "risk": ranges.outcome(pair.EXECUTION.DISJOINT(rows))}
                                      for policy, rows in cases.items()},
                         "fixed_55_by_btc_trend_agreement": {key: ranges.outcome(pair.EXECUTION.DISJOINT(rows)) for key, rows in switched.items()}}
    control = offers["aligned_control"]
    if not offers["with_btc_transitions"].index.equals(control.index):
        raise ValueError("Compare both models at the same available ticker pairs and times")
    slots = pair.EXECUTION.DISJOINT(control).index
    for name, rows in offers.items():
        same = rows.loc[slots]
        reports[name]["same_clocks"] = {**ranges.outcome(same), "score_win_order": score_win_order(same, "probability", strength.COMPARABLE),
                                        "direction_changes": int(same.verdict.ne(control.loc[slots, "verdict"]).sum())}
    return {"clocks": len(control), "one_position_slots": len(slots), "last_signal_kst": control.signal_at.max().isoformat(),
            "models": reports}, offers


def main():
    market, btc_source = load_btc()
    sources = ((TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage, preceding = {}, {}, {}
    for load, args, years in sources:
        candidates, _ = load(**args)
        quoted, coverage[load.__name__] = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = attach(*pair.pair_features(quoted), market)
        for year in years:
            result, preceding = compare(ticker, clock, year, preceding)
            results[str(year)] = result
            print(year, {name: {k: (p["risk"]["n"], p["risk"]["wins"], round(p["risk"]["sum_net_pct"], 2))
                                for k, p in report["policies"].items()} for name, report in result["models"].items()}, flush=True)
    write_json(OUTPUT, {"stage": "completed_hourly_btc_transition_ablation", "results": results, "btc_source": btc_source,
                        "quote_coverage": coverage, "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": ARCHIVE.FEE, "slippage_per_side": ARCHIVE.SLIP,
                        "protocol": ("Only hourly BTC candles opened before the signal can contribute. Compare the four most recent returns "
                                     "with the disjoint 20 preceding returns, and add their disagreement, volatility ratio, and twelve-hour "
                                     "path efficiency. Freeze each action model on preceding settled outcomes, hold the 55% floor and costs "
                                     "fixed, and compare the same pairs. The monthly selector uses only chronologically earlier forecast outcomes.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
