"""Replay logged entry signals and test chronological regime-dependent score cuts."""
import argparse
import json

import pandas as pd

from binance_score_walkforward import ROOT
from replay_collector_auto_entry import EXCHANGES, FEE, SLIP, read_market
from score_entry_context import entry_returns, five_regimes, new_entry_signals


BLOCK = pd.Timedelta(days=3)
HORIZON = pd.Timedelta(hours=4)
QUOTE_TOLERANCE = pd.Timedelta(minutes=7)
MIN_TRAIN_SIGNALS = 30


def replay_entries(market, as_of, delay_by_regime=None):
    events = market.loc[new_entry_signals(market)].copy()
    events["market_regime"] = five_regimes(market).loc[events.index]
    return match_entry_quotes(market, events, as_of, delay_by_regime)


def match_entry_quotes(market, events, as_of, delay_by_regime=None):
    quotes = market[["timestamp", "ticker", "price"]].rename(
        columns={"timestamp": "fill_time", "price": "fill_price"}
    )
    delays = events.market_regime.map(delay_by_regime or {}).fillna(0)
    events = events.assign(entry_after=events.timestamp + pd.to_timedelta(delays, unit="min"))
    events = pd.merge_asof(events.sort_values("entry_after"), quotes, left_on="entry_after", right_on="fill_time",
                           by="ticker", direction="forward", allow_exact_matches=False,
                           tolerance=pd.Timedelta(minutes=15))
    late = events.fill_time.gt(events.timestamp + pd.Timedelta(minutes=15))
    events.loc[late, "fill_time"] = pd.NaT
    events.loc[late, "fill_price"] = float("nan")
    events["target"] = events.fill_time + HORIZON
    valid = events.target.notna() & events.target.le(as_of - QUOTE_TOLERANCE)
    exits = quotes.rename(columns={"fill_time": "exit_time", "fill_price": "exit_price"})
    mature = pd.merge_asof(events.loc[valid].sort_values("target"), exits, left_on="target",
                           right_on="exit_time", by="ticker", direction="nearest",
                           tolerance=QUOTE_TOLERANCE)
    side = mature.verdict.map({"LONG": 1, "SHORT": -1})
    mature["strength"] = mature.long_score.where(side.eq(1), mature.short_score)
    mature["gross_pct"], mature["net_pct"] = entry_returns(mature.verdict, mature.fill_price, mature.exit_price)
    return events, mature.sort_values("timestamp")


def statistics(rows):
    wins = rows.net_pct.dropna()
    return {
        "signals": len(rows), "matched": len(wins),
        "gross_win_pct": float(100 * rows.gross_pct.dropna().gt(0).mean()) if len(wins) else None,
        "net_win_pct": float(100 * wins.gt(0).mean()) if len(wins) else None,
        "mean_net_pct": float(wins.mean()) if len(wins) else None,
    }


def signal_score_bands(rows):
    known = rows.dropna(subset=["strength"])
    bands = known.strength.clip(0, 99.999).floordiv(10).mul(10).astype(int)
    table = {}
    for (side, band), group in known.groupby([known.verdict, bands]):
        table.setdefault(side, {})[str(band)] = statistics(group)
    return table


def train_cut(rows):
    known = rows.dropna(subset=["strength", "net_pct"])
    if len(known) < MIN_TRAIN_SIGNALS:
        return None
    candidates = []
    for cut in known.strength.quantile([0, 0.25, 0.5]).unique():
        keep = known.loc[known.strength.ge(cut)]
        if len(keep) >= MIN_TRAIN_SIGNALS:
            candidates.append((float(keep.net_pct.mean()), float(cut)))
    return max(candidates)[1] if candidates else None


def validate(events, start, as_of):
    blocks = []
    for left in pd.date_range(start, as_of - BLOCK - HORIZON - QUOTE_TOLERANCE, freq=BLOCK):
        sample = events[events.timestamp.between(left, left + BLOCK, inclusive="left")]
        if sample.empty:
            continue
        training = events[events.exit_time.lt(left)]
        fixed = train_cut(training)
        cuts = {name: train_cut(group) for name, group in training.groupby("market_regime")}
        applied = {name: cuts[name] for name in sample.market_regime.unique() if cuts.get(name) is not None}
        if fixed is None:
            fixed_rows = sample
            dynamic_rows = sample
        else:
            fixed_rows = sample[sample.strength.ge(fixed) | sample.strength.isna()]
            required = sample.market_regime.map(cuts).fillna(fixed)
            dynamic_rows = sample[sample.strength.ge(required) | sample.strength.isna()]
        blocks.append({
            "start_kst": str(left), "baseline": statistics(sample), "fixed": statistics(fixed_rows),
            "regime_specific": statistics(dynamic_rows), "fixed_cut": fixed, "regime_cuts": cuts,
            "applied_regime_cuts": applied,
            "selection_changes": len(fixed_rows.index.symmetric_difference(dynamic_rows.index)),
            "status": "insufficient_training" if fixed is None else (
                "tested" if applied else "fixed_fallback_only"
            ),
            "baseline_by_regime": {name: statistics(group) for name, group in sample.groupby("market_regime")},
            "dynamic_by_regime": {name: statistics(group) for name, group in dynamic_rows.groupby("market_regime")},
        })
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=pd.Timestamp, default=pd.Timestamp("2026-11-27"))
    parser.add_argument("--as-of", type=pd.Timestamp, required=True)
    args = parser.parse_args()
    report = {}
    for exchange in EXCHANGES:
        market = read_market(exchange, args.as_of)
        if "regime" not in market:
            market["regime"] = None
        signals, mature = replay_entries(market, args.as_of)
        original = signals[signals.timestamp.ge(args.start)]
        baseline = mature[mature.timestamp.ge(args.start)]
        report[exchange] = {
            "start_kst": str(args.start), "as_of_kst": str(args.as_of),
            "fill_assumption": "next exchange quote within 15 minutes; exit 4 hours after that quote",
            "fee_per_side": FEE, "slippage_per_side": SLIP,
            "baseline": statistics(baseline), "logged_signals": len(original),
            "no_fill_quote": int(original.fill_time.isna().sum()),
            "baseline_by_side": {side: statistics(group) for side, group in baseline.groupby("verdict")},
            "baseline_by_regime": {name: statistics(group) for name, group in baseline.groupby("market_regime")},
            "baseline_by_score_band": signal_score_bands(baseline),
            "walkforward": validate(mature, args.start, args.as_of),
        }
        print(exchange, report[exchange]["baseline"], flush=True)
    output = ROOT / "results/score_entry_signals_walkforward.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
