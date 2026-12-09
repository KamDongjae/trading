"""Evaluate the selected KRW long scores on data after the model selection cutoff."""
import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "3")

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from binance_score_walkforward import REPLACEMENT_FEATURES, ROOT, load_data, replacement_model


SELECTION_CUTOFF = pd.Timestamp("2026-12-09 14:55")
BLOCK = pd.Timedelta(days=3)
QUOTE_LAG = pd.Timedelta(hours=4, minutes=7)
MIN_BAND_COUNT = 24
REQUIRED_BLOCKS = 3
MODELS = {"upbit": "linear_relative_return", "bithumb": "tree_return_rank"}
EXCHANGES = ("upbit", "bithumb", "binance")
REFERENCE_ROUND_TRIP_COST_PCT = 0.30


def score_bands(frame, column):
    band = (frame[column].clip(0, 99.999) // 10).astype(int)
    stats = frame.groupby(band).r240.agg(["size", "mean", "median"])
    if len(stats) > 1:
        correlation = stats.index.to_series().corr(stats["mean"], method="spearman")
    else:
        correlation = float("nan")
    both = {3, 5} <= set(stats.index)
    delta = float(stats.at[5, "mean"] - stats.at[3, "mean"]) if both else None
    return {
        "spearman": float(correlation) if pd.notna(correlation) else None,
        "score50_minus_score30_pp": delta,
        "bands": {
            str(int(i) * 10): {
                "n": int(row["size"]), "mean_pct": float(row["mean"]),
                "median_pct": float(row["median"]),
            }
            for i, row in stats.iterrows()
        },
    }


def passes(old, new):
    if old["spearman"] is None or new["spearman"] is None:
        return False
    bands_supported = all(
        scores["bands"].get(band, {}).get("n", 0) >= MIN_BAND_COUNT
        for scores in (old, new)
        for band in ("30", "50")
    )
    return (bands_supported and new["spearman"] > max(0, old["spearman"])
            and new["score50_minus_score30_pp"] > 0)


def score_net_return(net_pct):
    """Equal expected net percentages always get equal scores on both sides."""
    return 50 + 50 * np.tanh(net_pct / 2)


def summarize_directions(future, signed_move):
    report = {}
    picks = np.select([signed_move > 0, signed_move < 0], ["LONG", "SHORT"], default="TIE")
    scores = future[["timestamp", "ticker"]].assign(
        long_score=score_net_return(signed_move - REFERENCE_ROUND_TRIP_COST_PCT),
        short_score=score_net_return(-signed_move - REFERENCE_ROUND_TRIP_COST_PCT),
        direction=picks,
    )
    latest = scores.timestamp.max()
    report["latest_snapshot_kst"] = str(latest)
    report["latest_scores"] = scores.loc[scores.timestamp.eq(latest)].drop(
        columns="timestamp"
    ).to_dict("records")
    report["direction_counts"] = pd.Series(picks).value_counts().to_dict()
    paired = future.r240.notna().to_numpy()
    report["paired_rows"] = int(paired.sum())
    rows = {}
    for side, sign in (("LONG", 1), ("SHORT", -1)):
        expected = sign * signed_move - REFERENCE_ROUND_TRIP_COST_PCT
        realized = sign * future.r240.to_numpy() - REFERENCE_ROUND_TRIP_COST_PCT
        bands = pd.DataFrame({"score": score_net_return(expected), "r240": realized})
        by_side = score_bands(bands[paired], "score")
        selected = paired & (picks == side)
        by_side["selected_paired_n"] = int(selected.sum())
        by_side["selected_mean_net_pct"] = float(realized[selected].mean()) if selected.any() else None
        rows[side] = by_side
    report["sides"] = rows
    report["shared_bands"] = {
        band: {
            "long_n": long_band["n"], "short_n": short_band["n"],
            "long_minus_short_net_pp": long_band["mean_pct"] - short_band["mean_pct"],
        }
        for band, long_band in rows["LONG"]["bands"].items()
        if (short_band := rows["SHORT"]["bands"].get(band)) is not None
    }
    supported = [band for band in report["shared_bands"].values()
                 if min(band["long_n"], band["short_n"]) >= MIN_BAND_COUNT]
    report["supported_shared_band_count"] = len(supported)
    report["mean_absolute_supported_gap_pp"] = (
        float(np.mean([abs(band["long_minus_short_net_pp"]) for band in supported]))
        if supported else None
    )
    return report


def recent_bias(calibrate, calibrated, future, predicted):
    # A snapshot enters the correction only after its latest realized quote.
    complete = pd.concat([
        calibrate[["timestamp", "exit"]].assign(error=calibrate.r240.to_numpy() - calibrated),
        future[["timestamp", "exit"]].assign(error=future.r240.to_numpy() - predicted),
    ]).dropna(subset=["exit", "error"])
    history = complete.groupby("timestamp").agg(available=("exit", "max"), error=("error", "median"))
    correction = {}
    for timestamp in future.timestamp.unique():
        known = history.loc[history.available.between(
            timestamp - pd.Timedelta(hours=24), timestamp, inclusive="left"
        ), "error"]
        correction[timestamp] = float(known.mean()) if len(known) >= 5 else 0.0
    return future.timestamp.map(correction).to_numpy()


def direction_report(data, selection_cutoff=SELECTION_CUTOFF):
    calibration_start = selection_cutoff - BLOCK
    train = data[data.exit.lt(calibration_start)]
    calibrate = data[data.timestamp.ge(calibration_start) & data.exit.le(selection_cutoff)]
    future = data[data.timestamp.gt(selection_cutoff)]
    if train.empty or calibrate.timestamp.nunique() < 5:
        return {"status": "insufficient_calibration"}
    model = replacement_model(nonlinear=False)
    groups = train.groupby("timestamp").r240
    weights = 1 / groups.transform("size")
    model.fit(train[REPLACEMENT_FEATURES], train.r240.clip(-10, 10),
              ridge__sample_weight=weights / weights.mean())
    signals = model.predict(calibrate[REPLACEMENT_FEATURES])
    calibration_weights = 1 / calibrate.groupby("timestamp").r240.transform("size")
    calibration = IsotonicRegression(out_of_bounds="clip").fit(
        signals, calibrate.r240, sample_weight=calibration_weights,
    )
    report = {
        "status": "collecting", "model_training_rows": len(train), "calibration_rows": len(calibrate),
        "cost_pct": REFERENCE_ROUND_TRIP_COST_PCT, "forecast_rows": len(future),
    }
    if future.empty:
        return report
    predicted = calibration.predict(model.predict(future[REPLACEMENT_FEATURES]))
    report.update(summarize_directions(future, predicted))
    adaptive = predicted + recent_bias(calibrate, calibration.predict(signals), future, predicted)
    report["recent_bias_challenger"] = summarize_directions(future, adaptive)
    return report


def evaluate(exchange, cutoff):
    data = load_data(cutoff, exchange, include_pending=True)
    shared = direction_report(data)
    if exchange not in MODELS:
        return {"status": shared["status"], "candidate": "shared_direction_scale",
                "paired_rows": shared.get("paired_rows", 0), "shared_direction": shared}
    train = data.loc[data.exit.le(SELECTION_CUTOFF)]
    future = data.loc[data.timestamp.gt(SELECTION_CUTOFF)].copy()
    if train.empty:
        return {"status": "no_training_labels", "candidate": MODELS[exchange]}

    nonlinear = exchange == "bithumb"
    model = replacement_model(nonlinear=nonlinear)
    returns = train.groupby("timestamp").r240
    weights = 1 / returns.transform("size")
    weights /= weights.mean()
    features = train[REPLACEMENT_FEATURES]
    if nonlinear:
        model.fit(features, returns.rank(pct=True) - 0.5, sample_weight=weights)
    else:
        relative = (train.r240 - returns.transform("median")).clip(-10, 10)
        model.fit(features, relative, ridge__sample_weight=weights)

    report = {
        "status": "collecting", "candidate": MODELS[exchange], "training_rows": len(train),
        "latest_snapshot_kst": str(data.timestamp.max()), "future_rows": len(future), "blocks": [],
        "shared_direction": shared,
    }
    if future.empty:
        return report
    predictions = model.predict(future[REPLACEMENT_FEATURES])
    future["replacement"] = 100 * pd.Series(predictions, index=future.index).groupby(
        future.timestamp
    ).rank(pct=True)
    labeled = future.dropna(subset=["r240", "long_score"])
    report["paired_rows"] = len(labeled)
    report["pending_rows"] = int(future.exit.isna().sum())
    complete_passes = []
    for start in pd.date_range(SELECTION_CUTOFF, future.timestamp.max(), freq=BLOCK):
        end = start + BLOCK
        sample = labeled[labeled.timestamp.between(start, end, inclusive="left")]
        complete = data.timestamp.max() >= end + QUOTE_LAG
        old = score_bands(sample, "long_score")
        new = score_bands(sample, "replacement")
        passed = complete and passes(old, new)
        report["blocks"].append({
            "start_kst": str(start), "end_kst_exclusive": str(end),
            "complete": bool(complete), "passed": bool(passed), "rows": len(sample),
            "current": old, "replacement": new,
        })
        if complete:
            complete_passes.append(passed)
    if len(complete_passes) >= REQUIRED_BLOCKS:
        report["status"] = ("passed" if all(complete_passes[-REQUIRED_BLOCKS:]) else "below_gate")
    return report


def write_report(path):
    cutoff = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    exchanges = {}
    for exchange in EXCHANGES:
        try:
            exchanges[exchange] = evaluate(exchange, cutoff)
        except (OSError, ValueError, KeyError) as exc:
            exchanges[exchange] = {"status": "error", "error": str(exc)}
    report = {
        "evaluated_at_kst": str(cutoff), "selection_cutoff_kst": str(SELECTION_CUTOFF),
        "required_complete_blocks": REQUIRED_BLOCKS, "min_rows_per_score_band": MIN_BAND_COUNT,
        "exchanges": exchanges,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(f"{cutoff:%Y-%m-%d %H:%M:%S} KST " +
          ", ".join(f"{name}={stats['status']} ({stats.get('paired_rows', 0)} paired)"
                    for name, stats in exchanges.items()), flush=True)
    return any(stats["status"] == "error" for stats in exchanges.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/score_replacement_monitor.json")
    parser.add_argument("--interval-minutes", type=int, default=0)
    args = parser.parse_args()
    if args.interval_minutes < 0:
        parser.error("--interval-minutes cannot be negative")
    if not args.interval_minutes:
        return int(write_report(args.output))
    while True:
        try:
            write_report(args.output)
        except OSError as exc:
            print(f"Report write failed: {exc}", flush=True)
        time.sleep(args.interval_minutes * 60)


if __name__ == "__main__":
    raise SystemExit(main())
