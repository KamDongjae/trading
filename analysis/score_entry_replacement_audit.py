"""Replay entry-price and replacement-direction rules on the same signal slots."""
import argparse
import json
from pathlib import Path

import pandas as pd

from score_entry_context import entry_returns
from score_entry_regime_audit import BLOCK, COVERAGE, ROOT, breakdown, read_market, study_signals


FAST_MARKETS = ("down", "surge", "crash")


def improve_fill(signals, market, improvement, deadline_minutes):
    result = signals.copy()
    quotes = {ticker: group for ticker, group in market.groupby("ticker", sort=False)}
    for row in signals[signals.market_regime.isin(FAST_MARKETS)].itertuples():
        tape = quotes[row.ticker]
        available = tape[tape.timestamp.gt(row.timestamp)
                         & tape.timestamp.le(row.timestamp + pd.Timedelta(minutes=15))]
        side = 1 if row.verdict == "LONG" else -1
        favorable = side * (available.price / row.price - 1) <= -improvement
        timed_out = available.timestamp.ge(row.timestamp + pd.Timedelta(minutes=deadline_minutes))
        acceptable = available[favorable | timed_out]
        if acceptable.empty:
            result.loc[row.Index, "fill_time"] = pd.NaT
            result.loc[row.Index, "fill_price"] = float("nan")
        else:
            selected = acceptable.iloc[0]
            result.loc[row.Index, "fill_time"] = selected.timestamp
            result.loc[row.Index, "fill_price"] = selected.price
    return result


def replace_direction(signals, feature):
    result = signals.copy()
    side = signals.verdict.map({"LONG": 1, "SHORT": -1})
    fast = signals.market_regime.isin(FAST_MARKETS)
    contrary_momentum = side * signals.chg_30m_pct < -0.10
    if feature == "score":
        contrary = side * (signals.long_score - signals.short_score) <= -10
    else:
        contrary = side * signals.exp4 < -0.20
    replace = fast & contrary_momentum & contrary
    result.loc[replace, "verdict"] = result.loc[replace, "verdict"].map({"LONG": "SHORT", "SHORT": "LONG"})
    return result


def replace_with_contemporaneous_signal(signals, market):
    result = signals.assign(execution_ticker=signals.ticker).copy()
    snapshots = dict(tuple(market[market.timestamp.isin(signals.timestamp)].groupby("timestamp")))
    tapes = {ticker: group for ticker, group in market.groupby("ticker", sort=False)}
    side = signals.verdict.map({"LONG": 1, "SHORT": -1})
    margin = side * (signals.long_score - signals.short_score)
    weak = signals.market_regime.isin(FAST_MARKETS) & (
        margin.lt(15) | (side * signals.chg_30m_pct).le(0)
    )
    for timestamp, rows in signals.loc[weak].groupby("timestamp"):
        snapshot = snapshots[timestamp].copy()
        used = set(signals.loc[signals.timestamp.eq(timestamp), "ticker"])
        snapshot["gap"] = snapshot.long_score - snapshot.short_score
        sign = snapshot.gap.gt(0).map({True: 1, False: -1})
        snapshot["edge"] = sign * snapshot.exp4
        candidates = snapshot[snapshot.gap.abs().ge(10) & snapshot.edge.ge(1.48)
                              & (sign * snapshot.chg_30m_pct).gt(0.10)].sort_values(
            ["edge", "ticker"], ascending=[False, True],
        )
        for row in rows.itertuples():
            unused = candidates[~candidates.ticker.isin(used)]
            if unused.empty:
                break
            alternative = unused.iloc[0]
            used.add(alternative.ticker)
            result.loc[row.Index, "execution_ticker"] = alternative.ticker
            result.loc[row.Index, "verdict"] = "LONG" if alternative.gap > 0 else "SHORT"
            tape = tapes[alternative.ticker]
            available = tape[tape.timestamp.gt(timestamp) & tape.timestamp.le(timestamp + pd.Timedelta(minutes=15))]
            result.loc[row.Index, "fill_time"] = available.timestamp.iloc[0] if len(available) else pd.NaT
            result.loc[row.Index, "fill_price"] = available.price.iloc[0] if len(available) else float("nan")
    return result


def settle(signals, market, as_of):
    targets = signals.drop(columns=["exit_time", "net_pct", "gross_pct", "target"]).copy()
    targets["target"] = targets.fill_time + pd.Timedelta(hours=4)
    valid = targets.target.le(as_of - pd.Timedelta(minutes=7))
    if "execution_ticker" not in targets:
        targets["execution_ticker"] = targets.ticker
    tape = market[["timestamp", "ticker", "price"]].rename(
        columns={"timestamp": "exit_time", "ticker": "execution_ticker", "price": "exit_price"}
    )
    matched = pd.merge_asof(targets.loc[valid].sort_values("target"), tape,
        left_on="target", right_on="exit_time", by="execution_ticker",
        direction="nearest", tolerance=pd.Timedelta(minutes=7))
    matched["gross_pct"], matched["net_pct"] = entry_returns(matched.verdict, matched.fill_price, matched.exit_price)
    return targets.merge(matched[["timestamp", "ticker", "exit_time", "gross_pct", "net_pct"]],
                         on=["timestamp", "ticker"], how="left", validate="one_to_one")


def paired_comparison(reference, candidate):
    fields = ["timestamp", "ticker", "verdict", "fill_time", "fill_price", "net_pct"]
    pair = reference[fields].merge(candidate[[*fields, "execution_ticker"]], on=["timestamp", "ticker"],
                                   suffixes=("_base", "_new"), validate="one_to_one")
    both = pair.dropna(subset=["net_pct_base", "net_pct_new"])
    changed = both[both.verdict_base.ne(both.verdict_new) | both.fill_time_base.ne(both.fill_time_new)
                   | both.ticker.ne(both.execution_ticker)]
    same_side = changed[changed.verdict_base.eq(changed.verdict_new) & changed.ticker.eq(changed.execution_ticker)]
    price_gain = same_side.verdict_base.map({"LONG": 1, "SHORT": -1}) * (
        1 - same_side.fill_price_new / same_side.fill_price_base)
    return {
        "same_slots_matched": len(both), "changed_and_matched": len(changed),
        "baseline_wins_on_changes": int(changed.net_pct_base.gt(0).sum()),
        "candidate_wins_on_changes": int(changed.net_pct_new.gt(0).sum()),
        "direction_changes": int(pair.verdict_base.ne(pair.verdict_new).sum()),
        "ticker_replacements": int(pair.ticker.ne(pair.execution_ticker).sum()),
        "mean_improvement_price_pct": float(100 * price_gain.mean()) if len(price_gain) else None,
    }


def test_exchange(market, start, as_of):
    signals = study_signals(market, as_of)
    boundaries = pd.date_range(start, as_of - BLOCK - pd.Timedelta(hours=4, minutes=22), freq=BLOCK)
    if len(boundaries) == 0:
        return {}
    end = boundaries[-1] + BLOCK
    signals = signals[signals.timestamp.between(start, end, inclusive="left")].reset_index(drop=True)
    candidates = {
        "price_wait_20bps": improve_fill(signals, market, 0.0020, 7),
        "price_wait_35bps": improve_fill(signals, market, 0.0035, 10),
        "replace_on_score_momentum": replace_direction(signals, "score"),
        "replace_on_forecast_momentum": replace_direction(signals, "forecast"),
        "replace_with_contemporaneous_signal": replace_with_contemporaneous_signal(signals, market),
    }
    result = {"baseline": breakdown(signals), "candidates": {}, "blocks": []}
    settled = {name: settle(rows, market, as_of) for name, rows in candidates.items()}
    for name, rows in settled.items():
        coverage = rows.net_pct.notna().sum() / signals.net_pct.notna().sum() if signals.net_pct.notna().any() else 0
        summary = breakdown(rows)
        result["candidates"][name] = {
            **summary, "coverage_pct": 100 * coverage, "paired": paired_comparison(signals, rows),
            "pooled_target_met": coverage >= COVERAGE and (summary["net_win_pct"] or 0) > 55
                                 and (summary["mean_net_pct"] or 0) > 0,
        }
    for boundary in boundaries:
        reference = signals[signals.timestamp.between(boundary, boundary + BLOCK, inclusive="left")]
        if reference.empty:
            continue
        result["blocks"].append({
            "start_kst": str(boundary), "baseline": breakdown(reference),
            **{name: breakdown(rows[rows.timestamp.between(boundary, boundary + BLOCK, inclusive="left")])
               for name, rows in settled.items()},
        })
    if result["blocks"]:
        last = result["blocks"][-1]
        for name, summary in result["candidates"].items():
            latest = last[name]
            summary["last_block_target_met"] = (
                latest["matched"] >= COVERAGE * last["baseline"]["matched"]
                and (latest["net_win_pct"] or 0) > 55 and (latest["mean_net_pct"] or 0) > 0
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=pd.Timestamp, default=pd.Timestamp("2026-11-27"))
    parser.add_argument("--as-of", type=pd.Timestamp, required=True)
    parser.add_argument("--exchange", choices=("binance", "bithumb"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/score_entry_replacement_audit.json")
    args = parser.parse_args()
    exchanges = (args.exchange,) if args.exchange else ("binance", "bithumb")
    results = {name: test_exchange(read_market(name, args.as_of), args.start, args.as_of) for name in exchanges}
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
