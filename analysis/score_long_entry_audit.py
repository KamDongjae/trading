"""Compare causal long entry prices on the same logged signal slots."""
import argparse
import json
from pathlib import Path

import pandas as pd

from score_entry_context import entry_returns
from score_entry_regime_audit import BLOCK, COVERAGE, ROOT, breakdown, filter_only_ceiling, read_market, study_signals
from score_entry_replacement_audit import paired_comparison, settle
from upbit_entry_exit_quotes import closest_trade


def replay(signals, market, deadline, discount=None, cost_edge=False):
    result = signals.copy()
    quotes = dict(tuple(market.groupby("ticker", sort=False)))
    for row in signals.itertuples():
        tape = quotes[row.ticker]
        elapsed = tape.timestamp - row.timestamp
        available = tape[elapsed.gt(pd.Timedelta(0)) & elapsed.le(pd.Timedelta(minutes=15))]
        accept = available.timestamp.ge(row.timestamp + pd.Timedelta(minutes=deadline))
        if discount is not None:
            accept |= available.price.le(row.price * (1 - discount))
        if cost_edge and pd.notna(row.exp4):
            projected = row.price * (1 + row.exp4 / 100)
            direction = pd.Series("LONG", index=available.index)
            _, edge = entry_returns(direction, available.price, projected)
            accept |= edge.gt(0)
        selected = available[accept].head(1)
        result.loc[row.Index, "fill_time"] = selected.timestamp.iloc[0] if len(selected) else pd.NaT
        result.loc[row.Index, "fill_price"] = selected.price.iloc[0] if len(selected) else float("nan")
    return result


def compare(reference, candidate):
    summary = breakdown(candidate)
    paired = paired_comparison(reference, candidate)
    count = int(reference.net_pct.notna().sum())
    coverage = summary["matched"] / count if count else None
    common = reference[["timestamp", "ticker", "net_pct"]].merge(
        candidate[["timestamp", "ticker", "net_pct"]], on=["timestamp", "ticker"],
        suffixes=("_baseline", "_candidate"), validate="one_to_one",
    ).dropna()
    return {
        **summary, "coverage_pct": 100 * coverage if coverage is not None else None,
        "paired": paired,
        "common_baseline_wins": int(common.net_pct_baseline.gt(0).sum()),
        "common_candidate_wins": int(common.net_pct_candidate.gt(0).sum()),
        "target_met": coverage is not None and coverage >= COVERAGE and (summary["net_win_pct"] or 0) > 55,
    }


def recover_upbit(rows, as_of):
    recovered = rows.copy()
    for row in rows[rows.target.notna() & rows.exit_time.isna()].itertuples():
        cache = ROOT / "results" / f"upbit_missing_{row.ticker}.json"
        if not cache.is_file():
            continue
        quote = closest_trade(json.loads(cache.read_text(encoding="utf-8")), row.ticker, row.target, as_of)
        if quote:
            time, price = quote
            gross, net = entry_returns(pd.Series(["LONG"]), pd.Series([row.fill_price]), price)
            recovered.loc[row.Index, ["exit_time", "gross_pct", "net_pct"]] = [time, gross.iat[0], net.iat[0]]
    return recovered


def audit(exchange, start, as_of):
    market = read_market(exchange, as_of)
    signals = study_signals(market, as_of)
    signals = signals.loc[signals.verdict.eq("LONG") & signals.timestamp.ge(start)].reset_index(drop=True)
    if signals.empty:
        return {"baseline": breakdown(signals), "blocks": []}
    candidates = {
        name: settle(replay(signals, market, **params), market, as_of)
        for name, params in {
            "wait_7m": {"deadline": 7},
            "pullback_20bps_or_7m": {"deadline": 7, "discount": .002},
            "pullback_35bps_or_10m": {"deadline": 10, "discount": .0035},
            "forecast_covers_cost_or_7m": {"deadline": 7, "cost_edge": True},
            "forecast_covers_cost_or_10m": {"deadline": 10, "cost_edge": True},
        }.items()
    }
    if exchange == "upbit":
        signals = recover_upbit(signals, as_of)
        candidates = {name: recover_upbit(rows, as_of) for name, rows in candidates.items()}

    def summarize(window):
        return {
            "baseline": breakdown(window), "filter_only_ceiling_pct": filter_only_ceiling(window),
            "candidates": {
                name: compare(window, rows[rows.index.isin(window.index)])
                for name, rows in candidates.items()
            },
        }

    blocks = []
    for begin in pd.date_range(start, as_of, freq=BLOCK):
        window = signals[signals.timestamp.between(begin, begin + BLOCK, inclusive="left")]
        if not window.empty:
            blocks.append({"start_kst": str(begin), **summarize(window)})
    return {
        **summarize(signals), "blocks": blocks,
        "regimes": {str(regime): summarize(group) for regime, group in signals.groupby("market_regime")},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=pd.Timestamp, default=pd.Timestamp("2026-11-27"))
    parser.add_argument("--as-of", type=pd.Timestamp, required=True)
    parser.add_argument("--exchange", choices=("binance", "bithumb", "upbit"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/score_long_entry_audit.json")
    args = parser.parse_args()
    exchanges = (args.exchange,) if args.exchange else ("binance", "bithumb", "upbit")
    result = {"start_kst": str(args.start), "as_of_kst": str(args.as_of)}
    result.update({exchange: audit(exchange, args.start, args.as_of) for exchange in exchanges})
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
