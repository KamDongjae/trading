"""Audit adverse moves before previously scored, fully funded Binance entries."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_loss_stress as stress
import score_entry_binance_marginal_minute as minute
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


OUT = stress.OUT.with_stem("score_entry_binance_candle_funded_prefill_veto")
BAR_COUNT = 4
ONE_MINUTE = pd.Timedelta(minutes=1)
COLUMNS = ["open", "high", "low", "close", "volume"]
MARKET = "BTCUSDT"
PRIOR_QUANTILE = .20
FIXED_CUTS = {"signed_move_pct": -.5, "signed_relative_pct": -.5, "signed_adverse_range_pct": -1.}


def prefill_minutes(signal_at, fill_at):
    if signal_at != signal_at.floor("min") or signal_at + BAR_COUNT * ONE_MINUTE >= fill_at:
        raise ValueError("The last observed bar must close strictly before the modeled fill")
    return pd.date_range(signal_at, periods=BAR_COUNT, freq="min")


def bar_values(bars, minutes):
    quotes = bars.reindex(minutes)[COLUMNS].to_numpy(dtype=float)
    prices, volume = quotes[:, :4], quotes[:, 4]
    if (not np.isfinite(quotes).all() or (prices <= 0).any() or (volume < 0).any()
            or volume[0] <= 0 or volume[-1] <= 0):
        return None
    if (prices[:, 1] < prices.max(axis=1)).any() or (prices[:, 2] > prices.min(axis=1)).any():
        raise ValueError("Inconsistent OHLC on the USD-M prefill minutes")
    return prices


def prefill_features(asset, market, minutes, side):
    prices, index_prices = bar_values(asset, minutes), bar_values(market, minutes)
    if prices is None or index_prices is None:
        return None
    sign = {"LONG": 1., "SHORT": -1.}[side]
    opened = prices[0, 0]
    moved = (prices[-1, 3] / opened - 1.) * 100.
    index_move = (index_prices[-1, 3] / index_prices[0, 0] - 1.) * 100.
    extreme = prices[:, 2].min() if side == "LONG" else prices[:, 1].max()
    return {"signed_move_pct": sign * moved, "signed_relative_pct": sign * (moved - index_move),
            "signed_adverse_range_pct": min(0., sign * (extreme / opened - 1.) * 100.)}


def acquire(tape, *, readout=prefill_features, fields=tuple(FIXED_CUTS), flow=False):
    windows = {row.Index: prefill_minutes(row.signal_at, row.timestamp) for row in tape.itertuples()}
    utc_days = {index: tuple((minutes - minute.KST).strftime("%Y-%m-%d").unique()) for index, minutes in windows.items()}
    requests = {(contract, day) for row in tape.itertuples() for day in utc_days[row.Index]
                for contract in (row.contract, MARKET)}
    minute.CACHE.mkdir(parents=True, exist_ok=True)
    available, failures, sources = {}, {}, {}
    print(f"Checking {len(requests)} USD-M symbol-days for {len(tape)} prior selections", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for count, (key, bars, error, source) in enumerate(pool.map(partial(minute.acquire_day, ranges=True, flow=flow), sorted(requests)), 1):
            if bars is None:
                failures["/".join(key)] = error
            else:
                available[key] = bars
                sources[source] = sources.get(source, 0) + 1
            if count % 50 == 0:
                print(f"Checked {count}/{len(requests)} symbol-days", flush=True)

    features, missing = {}, {}
    for row in tape.itertuples():
        days = utc_days[row.Index]
        keys = [(contract, day) for contract in (row.contract, MARKET) for day in days]
        if any(key not in available for key in keys):
            missing[row.Index] = "missing_archive_day"
            continue
        asset = pd.concat([available[row.contract, day] for day in days])
        market = pd.concat([available[MARKET, day] for day in days])
        value = readout(asset, market, windows[row.Index], row.verdict)
        if value is None:
            missing[row.Index] = "incomplete_or_untraded_prefill_minutes"
            continue
        features[row.Index] = {**value, "last_feature_close": windows[row.Index][-1] + ONE_MINUTE}
    feature_frame = pd.DataFrame.from_dict(features, orient="index", columns=[*fields, "last_feature_close"])
    rows = tape.join(feature_frame).assign(missing_prefill=pd.Series(missing, dtype=str))
    return rows, {"required_symbol_days": len(requests), "sources": sources, "failed_days": failures}


def compare(book, selection):
    matched = stress.LIQUIDITY.original_at_selected_counts(book, selection)
    measures = stress.LIQUIDITY.contrast(selection, matched)
    omissions = measures["omit_each_month"]
    measures["all_month_omissions_reduce_losses_and_improve_net"] = len(omissions) > 1 and all(
        row["net_delta_pct"] > 0 and row["losing_trades_avoided"] > 0 for row in omissions.values())
    return measures


def policy_masks(rows, thresholds):
    context = list(rows[["market_regime", "verdict"]].itertuples(index=False, name=None))
    passes = {f"fixed_{field}": rows[field].ge(cutoff - 1e-10) for field, cutoff in FIXED_CUTS.items()}
    for field, cuts in thresholds.items():
        levels = [cuts[key]["cutoff"] for key in context]
        passes[f"prior_quantile_{field}"] = rows[field].ge(levels)
    passes["fixed_move_and_range"] = passes["fixed_signed_move_pct"] & passes["fixed_signed_adverse_range_pct"]
    return passes


def audit(tape, thresholds):
    rows = tape.loc[tape.last_feature_close.notna()]
    passes = policy_masks(rows, thresholds)
    return {"available": len(tape), "complete_prefill": len(rows), "missing": len(tape) - len(rows),
            "unfiltered": stress.AUDIT.quality(rows), "policies": {name: compare(rows, rows.loc[kept]) for name, kept in passes.items()}}


def run():
    exact, settings, references = stress.incoming()
    boundary = stress.PAYOFF.ORIGIN.BEFORE_2026
    rows, coverage = acquire(exact.loc[exact.signal_at.ge(stress.PAYOFF.ORIGIN.BEFORE_2025)])
    train = rows.loc[rows.complete_at.lt(boundary) & rows.last_feature_close.notna()]
    cuts = {field: stress.causal.prior_context_quantiles(train, field, PRIOR_QUANTILE) for field in FIXED_CUTS}
    test = rows.loc[rows.signal_at.ge(boundary)]
    primary = test.cohort.isin(stress.PAYOFF.joint.transfer.frontier.INDEPENDENT)
    expansion = test.cohort.str.startswith("new_quote_")
    latest = test.cohort.eq("independent_causal_gate")
    scopes = {"independent_2026": primary, "quote_extension_2026": expansion, "causal_gate_2026": latest,
              "combined_2026": primary | expansion | latest}
    results = {name: audit(test.loc[mask], cuts) for name, mask in scopes.items()}
    for name, result in results.items():
        print(name, f"{result['complete_prefill']}/{result['available']}", {
            policy: (stats["selected"]["verified"]["n"], stats["selected"]["verified"]["wins"],
                     round(stats["delta_net_pct"], 3), stats["losing_trades_avoided"])
            for policy, stats in result["policies"].items()}, flush=True)
    fields = ["signal_at", "timestamp", "complete_at", "contract", "cohort", "market_regime", "verdict", "probability",
              "net_pct", "last_feature_close", *FIXED_CUTS]
    missing = rows.loc[rows.last_feature_close.isna()]
    rated = rows.loc[rows.last_feature_close.notna()].copy()
    rated["last_feature_close"] = rated.last_feature_close.map(pd.Timestamp.isoformat)
    by_regime = {state: audit(group, cuts) for state, group in test.loc[scopes["combined_2026"]].groupby("market_regime")}
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "sources": references, "score_floor": TARGET,
                     "quote_coverage": coverage, "market_contract": MARKET, "prefill_closed_minutes": BAR_COUNT,
                     "training_clocks": len(train), "last_training_settlement_kst": train.complete_at.max().isoformat(),
                     "fixed_cuts": FIXED_CUTS, "prior_quantile": PRIOR_QUANTILE,
                     "prior_cutoffs": {field: {f"{state}/{side}": row for (state, side), row in limits.items()}
                                       for field, limits in cuts.items()},
                     "results": results, "combined_by_regime": by_regime,
                     "missing": stress.TRANSFER.settlement.records(missing, fields[:7] + ["missing_prefill"]),
                     "rated": stress.TRANSFER.settlement.records(rated, fields),
                     "protocol": ("Replay the first four closed one-minute candles from each original signal. Keep the original fifth-minute "
                                  "fill, four-hour exit, direction, fee, slippage and actual funding. Match each remaining count to the "
                                  "original ranking within cohort, month, regime and direction. Fit contextual quantiles on settled 2025 "
                                  "clocks only. All policy arms require both asset and BTC prices. The 2026 outcomes are chronologically "
                                  "held out of threshold fitting and were used in prior studies; this replay is not prospective evidence.")})


if __name__ == "__main__":
    run()
