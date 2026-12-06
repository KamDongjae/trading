"""Mine readable long and short rules, then evaluate them on a chronological holdout."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay_collector_auto_entry import ROOT, read_market

TRAIN_END = pd.Timestamp("2026-11-29")
TEST_START = pd.Timestamp("2026-12-03")
HORIZON = pd.Timedelta(hours=4)
FEATURES = {
    "bb_percent": ([0, 10, 20, 35, 50], [50, 65, 80, 90, 100]),
    "rsi": ([25, 30, 35, 40, 45], [55, 60, 65, 70, 75]),
    "atr_pct": ([.8, 1.2, 1.6, 2, 2.5, 3], [1, 1.5, 2, 2.5]),
    "ls_ratio": ([.8, 1, 1.2], [1.2, 1.5, 2, 2.5]),
    "vol_z": ([0, .5, 1], [.5, 1, 1.5, 2, 3]),
    "rsi_delta": ([-8, -4, 0], [0, 3, 6]),
    "chg_30m_pct": ([-1, -.5, 0], [0, .5, 1]),
    "recent_pct": ([-10, -5, -2, 0], [0, 2, 5, 10]),
    "oi_change_pct": ([-1, -.5, 0], [0, .5, 1]),
    "extension_pct": ([-3, -1, 0], [0, 1, 3]),
}


def load(exchange, as_of):
    market = read_market(exchange, as_of)
    stamps = market.timestamp.drop_duplicates()
    hourly = stamps[~stamps.dt.floor("h").duplicated()]
    rows = market[market.timestamp.isin(hourly) & market.timestamp.le(market.timestamp.max() - HORIZON)].copy()
    quotes = market[["ticker", "timestamp", "price"]].rename(columns={"timestamp": "exit", "price": "exit_price"})
    rows["target"] = rows.timestamp + HORIZON
    rows = pd.merge_asof(rows, quotes, left_on="target", right_on="exit", by="ticker",
                         direction="nearest", tolerance=pd.Timedelta(minutes=7))
    rows["return"] = 100 * (rows.exit_price / rows.price - 1)
    return rows.dropna(subset=["return"])


def wilson(wins, n):
    if not n:
        return None
    p = wins / n
    z = 1.96
    mid = p + z*z/(2*n)
    radius = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return (mid-radius)/(1+z*z/n)


def metrics(rows, mask, direction):
    selected = rows.loc[mask, ["ticker", "timestamp", "exit", "return"]]
    # An active four-hour position cannot be counted again on its next snapshot.
    cooldown = {}
    idx = []
    for i, ticker, entry, exit, _ in selected.itertuples():
        if ticker not in cooldown or entry >= cooldown[ticker]:
            cooldown[ticker] = exit
            idx.append(i)
    selected = selected.loc[idx]
    r = direction * selected["return"]
    gross = int(r.gt(0).sum())
    positive = int(r.gt(.30).sum())
    wins = {str(cost): round(float(r.gt(cost).mean()), 4) if len(r) else None for cost in (0, .30, 1.48)}
    return {"n": len(r), "snapshots": selected.timestamp.nunique(), "tickers": selected.ticker.nunique(),
            "days": selected.timestamp.dt.date.nunique(), "wins": wins,
            "gross_wins": gross, "net_wins": positive,
            "wilson_030": wilson(positive, len(r)),
            "avg_net_030": round(float((r-.30).mean()), 4) if len(r) else None,
            "avg_net_148": round(float((r-1.48).mean()), 4) if len(r) else None}


def atom_masks(rows, side):
    score = "long_score" if side == 1 else "short_score"
    score_values = (50, 55, 60, 65, 70) if side == 1 else (20, 25, 30, 35, 40, 45, 50)
    atoms = []
    for field, (lower, upper) in FEATURES.items():
        if field not in rows:
            continue
        display = "chg_30m" if field == "chg_30m_pct" else field
        for op, thresholds in (("<", lower), (">", upper)):
            for threshold in thresholds:
                s = rows[field]
                valid = s.notna() & s.ne(0) if field in ("ls_ratio", "oi_change_pct") else s.notna()
                atoms.append((field, f"{display} {op} {threshold:g}",
                              (valid & (s.lt(threshold) if op == "<" else s.gt(threshold))).to_numpy()))
    anchors = [(f"{score} >= {limit}", rows[score].ge(limit).to_numpy()) for limit in score_values]
    return anchors, atoms


def mine(rows, side, market):
    # Bithumb longs became sparse during the final November week. Bring more
    # pre-holdout days into development without moving the holdout boundary.
    cutoff = pd.Timestamp("2026-11-26") if market == "bithumb" and side == 1 else TRAIN_END
    train = rows.exit.lt(cutoff).to_numpy()
    dev = (rows.timestamp.ge(cutoff) & rows.exit.lt(TEST_START)).to_numpy()
    test = rows.timestamp.ge(TEST_START).to_numpy()
    anchors, atoms = atom_masks(rows, side)
    signed = side * rows["return"].to_numpy()
    winner = signed > .30
    pool = []
    # Prescreen on training only. Development and holdout apply the exact non-overlap rule.
    for anchor, base in anchors:
        with_anchor = [(field, text, base & mask) for field, text, mask in atoms]
        for extra in itertools.chain([()], ((a,) for a in with_anchor), itertools.combinations(with_anchor, 2)):
            if len(extra) == 2 and extra[0][0] == extra[1][0]:
                continue
            mask = base if not extra else extra[0][2] if len(extra) == 1 else extra[0][2] & extra[1][2]
            train_pick = mask & train
            n = int(train_pick.sum())
            if n < 35 or (mask & dev).sum() < 15:
                continue
            wins = int((train_pick & winner).sum())
            if wins / n < .54:
                continue
            expr = " && ".join([anchor, *(a[1] for a in extra)])
            pool.append((wilson(wins, n), expr, mask))
    pool.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
    chosen = []
    seen_dev = set()
    for _, expr, mask in pool[:350]:
        key = np.packbits(mask & dev).tobytes()
        if key in seen_dev:
            continue
        seen_dev.add(key)
        a, b = metrics(rows, mask & train, side), metrics(rows, mask & dev, side)
        if a["n"] < 20 or b["n"] < 12 or b["days"] < 2:
            continue
        chosen.append((expr, mask, a, b))
    chosen.sort(key=lambda x: (-min(x[2]["wilson_030"], x[3]["wilson_030"]),
                               -x[3]["wilson_030"], len(x[0])))
    results = [{"rule": expr, "train_exit_before": str(cutoff), "train": a, "development": b,
                "holdout": metrics(rows, mask & test, side)}
               for expr, mask, a, b in chosen[:4]]
    if side == 1:
        mask = (rows.long_score.ge(70) & (rows.bb_percent.lt(10) | rows.ls_ratio.gt(2))).to_numpy()
        results.append({"rule": "(bb_percent < 10 && long_score >= 70) || (ls_ratio > 2 && long_score >= 70)",
                        "example": True, "train_exit_before": str(cutoff), "train": metrics(rows, mask & train, side),
                        "development": metrics(rows, mask & dev, side), "holdout": metrics(rows, mask & test, side)})
    print(market, "LONG" if side == 1 else "SHORT", len(pool), len(chosen), flush=True)
    for row in results:
        print(row["rule"], [(row[s]["n"], row[s]["wins"], row[s]["avg_net_030"])
                            for s in ("train", "development", "holdout")], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", required=True, type=pd.Timestamp)
    parser.add_argument("--output", type=Path, default=ROOT / "results/collector_entry_conditions.json")
    parser.add_argument("--exchange", choices=("bithumb", "binance"))
    parser.add_argument("--direction", choices=("long", "short"))
    args = parser.parse_args()
    result = {"as_of_kst": str(args.as_of), "train_exit_before": str(TRAIN_END),
              "dev_exit_before": str(TEST_START), "holdout_entry_from": str(TEST_START), "markets": {}}
    for exchange in ((args.exchange,) if args.exchange else ("bithumb", "binance")):
        rows = load(exchange, args.as_of)
        print(exchange, len(rows), rows.timestamp.min(), rows.timestamp.max(), flush=True)
        result["markets"][exchange] = {
            name: mine(rows, side, exchange)
            for name, side in (("long", 1), ("short", -1)) if args.direction in (None, name)
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
