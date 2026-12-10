"""Offline sampled walk-forward replay of the forecast tab's direction rule."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import chart_forecast as cf
from score_entry_context import entry_returns

HOUR = pd.Timedelta(hours=1)


def walk_forward():
    sample_hours = cf._sample_hours
    cf._sample_hours = lambda hour, day, stride: (day % 28 < 7) | sample_hours(hour, day, stride)
    try:
        frame = cf.build_dataset(days=1096, dense_days=0, stride=6)
    finally:
        cf._sample_hours = sample_hours
    first = frame.ts.min()
    boundary = (first + pd.Timedelta(days=365)).ceil("D")
    last = frame.ts.max()
    predictions = []
    print(f"Hourly dataset {first} to {last}, rows={len(frame):,}", flush=True)
    while boundary <= last:
        end = boundary + pd.DateOffset(months=6)
        train = frame[frame.ts.between(boundary - pd.Timedelta(days=365), boundary - 24 * HOUR, inclusive="left")]
        train = train[(train.ts.dt.hour + train.ts.dt.dayofyear) % 3 == 0]
        test = frame[frame.ts.between(boundary, end, inclusive="left") & (frame.ts.dt.dayofyear % 28 < 7)]
        if not test.empty:
            # Older funding files can make a feature constant or entirely absent.
            features = [name for name in cf.BASE_FEATURES if train[name].nunique() >= 2]
            model = cf._new_model().set_params(max_iter=55, early_stopping=False)
            with threadpool_limits(limits=3):
                model.fit(train[features], train.y)
                probabilities = model.predict_proba(test[features])
            predictions.append(test[["ts", "ticker"]].assign(**{f"p{i}": probabilities[:, i] for i in range(4)}))
            print(f"Fold {boundary.date()} train={len(train):,} test={len(test):,}", flush=True)
        boundary = end
    return pd.concat(predictions), {"from_kst": str(first), "to_kst": str(last)}


def signal_rows(rows, policy):
    down, up = rows.p0 + rows.p1, rows.p2 + rows.p3
    long = up.gt(.75) & (policy != "legacy")
    combined_short = down.gt(.75) & (policy != "legacy")
    legacy_short = rows.p0.ge(.48) & (policy != "direction_only")
    direction = np.select([combined_short | legacy_short, long], ["SHORT", "LONG"], default="")
    strength = np.select([combined_short, legacy_short, long], [down, rows.p0, up], default=0.)
    return rows.assign(side=direction, strength=strength).loc[direction != ""]


def replay(predictions, bars, policy, all_24h):
    signals = signal_rows(predictions, policy)
    groups = dict(iter(signals.groupby("ts", sort=False)))
    seen, exits, prev, records = {}, {}, None, []
    previous = set()
    missing = 0
    for time in sorted(predictions.ts.unique()):
        group = groups.get(time)
        current = set() if group is None else set(zip(group.ticker, group.side))
        if group is not None and prev == time - HOUR:
            ready = {key for key in current - previous if time - seen.get(key, time - 6 * HOUR) >= 6 * HOUR}
            ordered = group.sort_values(["strength", "ticker"], ascending=[False, True])
            chosen = ordered[[key in ready for key in zip(ordered.ticker, ordered.side)]].head(3)
            for row in chosen.itertuples():
                if exits.get(row.ticker, time) > time:
                    continue
                hold = 24 if all_24h else 12 if row.side == "LONG" else 48
                path = bars[row.ticker].loc[time + HOUR: time + hold * HOUR]
                if len(path) != hold:
                    missing += 1
                    continue
                entry = path.open.iat[0]
                stop = entry * (.8 if row.side == "LONG" else 1.2)
                crossed = path.low.le(stop) if row.side == "LONG" else path.high.ge(stop)
                stopped = crossed.any()
                if stopped:
                    candle = path.loc[crossed].iloc[0]
                    close = min(candle.open, stop) if row.side == "LONG" else max(candle.open, stop)
                    exits[row.ticker] = candle.name
                else:
                    close = path.close.iat[-1]
                    exits[row.ticker] = path.index[-1]
                records.append((time, row.side, entry, close, stopped))
        for key in current:
            seen[key] = time
        prev, previous = time, current
    out = pd.DataFrame(records, columns=["ts", "side", "entry", "close", "stop"])
    out["gross"], out["net"] = entry_returns(out.side, out.entry, out.close)
    out["low_cost_net"] = out.gross - .15
    return out, len(signals), missing


def summary(rows):
    return {
        "trades": len(rows), "wins": int(rows.net.gt(0).sum()), "stops": int(rows.stop.sum()),
        "win_pct": float(100 * rows.net.gt(0).mean()) if len(rows) else None,
        "mean_net_pct": float(rows.net.mean()) if len(rows) else None,
        "mean_low_cost_pct": float(rows.low_cost_net.mean()) if len(rows) else None,
    }


def audit(predictions):
    history = Path(cf.pm.BINANCE_HISTORY_DIR)
    active = signal_rows(predictions, "combined").ticker.unique()
    bars = {}
    for ticker in active:
        frame = pd.read_csv(history / f"binance_{ticker}_1h.csv",
                            usecols=["ts_kst", "open", "high", "low", "close"], parse_dates=["ts_kst"])
        bars[ticker] = frame.drop_duplicates("ts_kst", keep="last").set_index("ts_kst").sort_index()
    report = {}
    for all_24h in (False, True):
        policies = {}
        for policy in ("legacy", "direction_only", "combined"):
            trades, signals, missing = replay(predictions, bars, policy, all_24h)
            policies[policy] = {**summary(trades), "signals": signals, "missing": missing,
                                "by_side": {str(key): summary(g) for key, g in trades.groupby("side")},
                                "by_year": {str(key): summary(g) for key, g in trades.groupby(trades.ts.dt.year)}
                                if not trades.empty else {}}
        report["24h" if all_24h else "long12h_short48h"] = policies
    return {"validation_start_kst": str(predictions.ts.min()), "validation_end_kst": str(predictions.ts.max()),
            "sampled_hours": int(predictions.ts.nunique()), "results": report}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", type=Path, help="Existing out-of-sample four-class predictions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    predictions, history = (pd.read_pickle(args.cached), {}) if args.cached else walk_forward()
    result = {**history, **audit(predictions)}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
