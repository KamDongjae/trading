"""Resolve missing Upbit exit quotes against official, time-bounded trade candles."""
import argparse
import json
from pathlib import Path

import pandas as pd
import requests

from score_entry_context import entry_returns


TOLERANCE = pd.Timedelta(minutes=7)
API = "https://api.upbit.com/v1/candles/minutes/1"


def closest_trade(candles, ticker, target, observed_at):
    quotes = []
    for row in candles:
        if row.get("market") != f"KRW-{ticker}":
            continue
        trade_time = pd.to_datetime(row["timestamp"], unit="ms", utc=True).tz_convert("Asia/Seoul").tz_localize(None)
        price = float(row["trade_price"])
        if trade_time <= observed_at and price > 0 and abs(trade_time - target) <= TOLERANCE:
            quotes.append((trade_time, price))
    return min(quotes, key=lambda q: (abs(q[0] - target), q[0]), default=None)


def official_entry_exit(ticker, target, observed_at):
    until = (target + TOLERANCE).ceil("min")
    response = requests.get(
        API, params={"market": f"KRW-{ticker}", "to": until.tz_localize("Asia/Seoul").isoformat(), "count": 25},
        timeout=8,
    )
    response.raise_for_status()
    candles = response.json()
    if not isinstance(candles, list):
        raise ValueError("Expected an official candle list")
    return closest_trade(candles, ticker, target, observed_at)


def recover_cached_exits(entries, observed_at, cache_dir):
    verified = entries.copy()
    notes = []
    missing = entries.fill_time.notna() & entries.exit_time.isna()
    missing &= entries.target.add(TOLERANCE).le(observed_at)
    for row in entries.loc[missing].itertuples():
        candle_file = cache_dir / f"upbit_missing_{row.ticker}.json"
        exists = candle_file.is_file()
        quote = (closest_trade(json.loads(candle_file.read_text(encoding="utf-8")), row.ticker, row.target, observed_at)
                 if exists else None)
        notes.append({"ticker": row.ticker, "target_kst": str(row.target),
                      "official_exit_kst": str(quote[0]) if quote else None, "source_available": exists})
        if quote:
            exit_time, price = quote
            gross, net = entry_returns(pd.Series([row.verdict]), pd.Series([row.fill_price]), pd.Series([price]))
            verified.loc[row.Index, ["exit_time", "gross_pct", "net_pct"]] = [exit_time, gross.iat[0], net.iat[0]]
            if "exit_price" in verified:
                verified.at[row.Index, "exit_price"] = price
    return verified, notes


def main():
    from score_entry_regime_audit import ROOT, breakdown, read_market, study_signals

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=pd.Timestamp, default=pd.Timestamp("2026-11-27"))
    parser.add_argument("--as-of", type=pd.Timestamp, required=True)
    args = parser.parse_args()
    events = study_signals(read_market("upbit", args.as_of), args.as_of)
    base = events[events.timestamp.ge(args.start)].copy()
    verified, notes = recover_cached_exits(base, args.as_of, ROOT / "results")
    report = {
        "baseline": breakdown(base), "with_official_fallback": breakdown(verified), "missing": notes,
        "completed_dec_6_cut": {
            "baseline": breakdown(base[base.timestamp.lt("2026-12-09")]),
            "with_official_fallback": breakdown(verified[verified.timestamp.lt("2026-12-09")]),
        },
    }
    output = ROOT / "results/score_upbit_exit_recovery.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
