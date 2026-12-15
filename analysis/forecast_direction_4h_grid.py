"""Search forecast probability cutoffs with a chronological 4h holdout."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_direction_quick_replay import cf, entry_returns, signal_rows


HOUR = pd.Timedelta(hours=1).value


def market_paths(frame):
    entry = np.full(len(frame), np.nan)
    close = np.full(len(frame), np.nan)
    times = frame.ts.to_numpy(dtype="datetime64[ns]").view("int64")
    history = Path(cf.pm.BINANCE_HISTORY_DIR)
    for ticker, positions in frame.groupby("ticker", sort=False).indices.items():
        candles = pd.read_csv(history / f"binance_{ticker}_1h.csv",
                              usecols=["ts_kst", "open", "close"], parse_dates=["ts_kst"])
        candles = candles.drop_duplicates("ts_kst", keep="last").sort_values("ts_kst")
        stamps = candles.ts_kst.to_numpy(dtype="datetime64[ns]").view("int64")
        first = stamps.searchsorted(times[positions] + HOUR)
        possible = first + 3 < len(stamps)
        positions, first = positions[possible], first[possible]
        matches = (stamps[first] == times[positions] + HOUR) & (stamps[first + 3] == times[positions] + 4 * HOUR)
        positions, first = positions[matches], first[matches]
        entry[positions] = candles.open.to_numpy()[first]
        close[positions] = candles.close.to_numpy()[first + 3]
    long_net = entry_returns(pd.Series("LONG", index=frame.index), entry, close)[1].to_numpy()
    short_net = entry_returns(pd.Series("SHORT", index=frame.index), entry, close)[1].to_numpy()
    return times, long_net, short_net


def replays(frame):
    times, long_net, short_net = market_paths(frame)
    ticker, _ = pd.factorize(frame.ticker, sort=True)
    hour_is_fresh = np.r_[False, np.diff(np.unique(times)) == HOUR]
    time_ids = np.searchsorted(np.unique(times), times)
    consecutive = hour_is_fresh[time_ids]
    count = int(ticker.max()) + 1

    def run(side, strength):
        active = np.flatnonzero(side)
        groups = 2 * ticker[active] + (side[active] < 0)
        ordered = np.lexsort((times[active], groups))
        chain = active[ordered]
        keys = groups[ordered]
        cooldown = np.r_[True, (np.diff(keys) != 0) | (np.diff(times[chain]) >= 6 * HOUR)]
        ready = chain[cooldown & consecutive[chain]]
        ready = ready[np.lexsort((ticker[ready], -strength[ready], times[ready]))]
        if not len(ready):
            return np.empty(0, dtype=int), np.empty(0)
        rank = np.arange(len(ready)) - np.maximum.accumulate(
            np.where(np.r_[True, np.diff(times[ready]) != 0], np.arange(len(ready)), 0))
        end = np.full(count, np.iinfo("int64").min)
        executed = []
        pnl = []
        for index in ready[rank < 3]:
            coin = ticker[index]
            ts = times[index]
            net = long_net[index] if side[index] > 0 else short_net[index]
            if end[coin] <= ts and np.isfinite(net):
                executed.append(index)
                pnl.append(net)
                end[coin] = ts + 4 * HOUR
        return np.asarray(executed, dtype=int), np.asarray(pnl)

    return times, run


def summarize(net, counts):
    count = len(net)
    wins = int((net > 0).sum())
    return {"trades": count, "wins": wins, "win_pct": 100 * wins / count if count else None,
            "mean_net_pct": float(net.mean()) if count else None,
            **{f"retention_vs_{name}_pct": 100 * count / baseline if baseline else None
               for name, baseline in counts.items()}}


def audit(frame, split, refine=False):
    frame = frame.sort_values(["ts", "ticker"]).reset_index(drop=True)
    times, run = replays(frame)
    cutoff = split.value
    parts = {"development": lambda index: times[index] + 4 * HOUR < cutoff,
             "holdout": lambda index: times[index] >= cutoff, "pooled": lambda index: np.ones(len(index), dtype=bool)}

    def slice_trades(index, net):
        return {name: net[mask(index)] for name, mask in parts.items()}

    def replay_named(name):
        chosen = signal_rows(frame, name)
        side = np.zeros(len(frame), dtype=np.int8)
        strength = np.zeros(len(frame))
        side[chosen.index] = chosen.side.map({"LONG": 1, "SHORT": -1})
        strength[chosen.index] = chosen.strength
        return slice_trades(*run(side, strength))

    references = {name: replay_named(name) for name in ("legacy", "legacy_plus_70", "current")}

    def metrics(trades):
        return {name: summarize(net, {reference: len(rows[name]) for reference, rows in references.items()})
                for name, net in trades.items()}

    down = (frame.p0 + frame.p1).to_numpy()
    up = (frame.p2 + frame.p3).to_numpy()
    crash = frame.p0.to_numpy()
    candidates = []
    grid = {(cut / 100, cut / 100) for cut in range(55, 96)}
    grid.update(product((.55, .60, .65, .68, .70, .72, .75, .78, .82, .90, .96),
                        (.55, .60, .65, .68, .70, .72, .75, .78, .82, .90, .96)))
    legacy_signal = crash >= .48
    combinations = {("or", d, u) for d, u in grid} | {("confirm_legacy_short", d, u) for d, u in grid}
    if refine:
        combinations.update(("confirm_legacy_short", d / 400, u / 400)
                            for d, u in product(range(264, 277), range(273, 297)))
    for mode, down_cut, up_cut in sorted(combinations):
        down_signal = down > down_cut
        up_signal = up > up_cut
        if mode == "or":
            side = np.select([down_signal, up_signal, legacy_signal], [-1, 1, -1], default=0)
            strength = np.select([down_signal, up_signal, legacy_signal], [down, up, crash], default=0.)
        else:
            confirmed = down_signal & legacy_signal
            side = np.select([confirmed, up_signal], [-1, 1], default=0)
            strength = np.select([confirmed, up_signal], [down, up], default=0.)
        candidates.append({"mode": mode, "down_cut": down_cut, "up_cut": up_cut,
                           **metrics(slice_trades(*run(side, strength)))})
    return {**{name: metrics(trades) for name, trades in references.items()}, "candidates": candidates}


def passes(stats, reference):
    return ((stats[f"retention_vs_{reference}_pct"] or 0) >= 80 and (stats["win_pct"] or 0) > 55
            and (stats["mean_net_pct"] or 0) > 0)


def select(report):
    results = {}
    for reference in ("current", "legacy_plus_70", "legacy"):
        qualified = [c for c in report["candidates"] if passes(c["development"], reference)]
        eligible = [c for c in report["candidates"] if (c["development"][f"retention_vs_{reference}_pct"] or 0) >= 80]
        eligible.sort(key=lambda c: (c["development"]["mean_net_pct"], c["development"]["win_pct"]), reverse=True)
        qualified.sort(key=lambda c: (c["development"]["mean_net_pct"], c["development"]["win_pct"]), reverse=True)
        locked = qualified[0] if qualified else None
        results[reference] = {
            "development_qualified": len(qualified), "locked": locked,
            "locked_passes_holdout": bool(locked and passes(locked["holdout"], reference)),
            "best_development_mean_with_retention": eligible[0] if eligible else None,
            "best_development_win_with_retention": max(eligible, key=lambda c: c["development"]["win_pct"], default=None),
            "pooled_qualified_exploratory": [c for c in report["candidates"] if passes(c["pooled"], reference)],
            "both_periods_qualified": [c for c in qualified if passes(c["holdout"], reference)],
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--split", type=pd.Timestamp, default=pd.Timestamp("2026-06-11"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refine", action="store_true")
    args = parser.parse_args()
    frame = pd.read_pickle(args.predictions)
    print(f"Feature-free replay of {len(frame):,} forecasts", flush=True)
    out = audit(frame, args.split, args.refine)
    result = {"data_window": frame.attrs, "development_and_holdout_split_kst": str(args.split),
              "first_prediction_kst": str(frame.ts.min()), "last_prediction_kst": str(frame.ts.max()),
              **out, "selection": select(out)}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
