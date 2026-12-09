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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from binance_score_walkforward import REPLACEMENT_FEATURES, ROOT, load_data, replacement_model


SELECTION_CUTOFF = pd.Timestamp("2026-12-09 14:55")
BLOCK = pd.Timedelta(days=3)
QUOTE_LAG = pd.Timedelta(hours=4, minutes=7)
MIN_BAND_COUNT = 24
REQUIRED_BLOCKS = 3
MODELS = {"upbit": "linear_relative_return", "bithumb": "tree_return_rank"}
EXCHANGES = ("upbit", "bithumb", "binance")
DIRECTION_BIAS_COMPARISON_HOURS = (8,)
REFERENCE_ROUND_TRIP_COST_PCT = 0.30
MAX_PARITY_GAP_PP = 0.30
MIN_PARITY_BANDS = 3
MIN_DIRECTION_DISAGREEMENTS = 24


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


def compare_direction_choices(future, scores, picks):
    observed = future.r240.notna() & future.long_score.notna() & future.short_score.notna()
    matches = future.loc[observed, ["timestamp", "r240", "long_score", "short_score"]].copy()
    current = np.sign(matches.long_score - matches.short_score)
    replacement = np.select([picks == "LONG", picks == "SHORT"], [1, -1])[observed.to_numpy()]
    matches["current"] = current
    matches["replacement"] = replacement
    matches["margin"] = (scores.long_score - scores.short_score).abs()
    if "chg_30m_pct" in future:
        market_change = future.groupby("timestamp").chg_30m_pct.transform("median")
        matches["market_momentum"] = np.select(
            [market_change.loc[matches.index].gt(0), market_change.loc[matches.index].lt(0)],
            ["up", "down"], default="flat_or_missing",
        )

    def measure(rows, method):
        selected = rows[rows[method].ne(0)]
        correct = (selected[method] * selected.r240).gt(0)
        by_snapshot = correct.groupby(selected.timestamp).mean()
        return {
            "selected": len(selected), "long": int(selected[method].gt(0).sum()),
            "short": int(selected[method].lt(0).sum()),
            "correct": int(correct.sum()),
            "accuracy_by_snapshot": float(by_snapshot.mean()) if len(by_snapshot) else None,
        }

    comparable = matches[matches.current.ne(0) & matches.replacement.ne(0)]
    disagreement = comparable[comparable.current.ne(comparable.replacement)]
    ties_resolved = matches[matches.current.eq(0) & matches.replacement.ne(0)]
    margin_groups = pd.cut(matches.margin, [0, 5, 10, 20, 40, 100], right=True)
    confidence = {
        str(band): measure(group, "replacement")
        for band, group in matches.groupby(margin_groups, observed=True)
    }
    original_margin = (disagreement.long_score - disagreement.short_score).abs()
    original_confidence = pd.cut(original_margin, [0, 10, 30, 101], right=False, include_lowest=True)
    if "market_momentum" in disagreement:
        stress_cases = {
            f"{momentum}/{band}/{('long_to_short' if old == 1 else 'short_to_long')}": {
                method: measure(group, method) for method in ("current", "replacement")
            }
            for (momentum, band, old), group in disagreement.groupby(
                [disagreement.market_momentum, original_confidence, disagreement.current], observed=True
            )
        }
    else:
        stress_cases = {}
    return {
        "paired_rows": len(matches),
        "current_ties_resolved": measure(ties_resolved, "replacement"),
        "replacement_ties": int(matches.replacement.eq(0).sum()),
        "all": {method: measure(matches, method) for method in ("current", "replacement")},
        "both_directional": {method: measure(comparable, method) for method in ("current", "replacement")},
        "opposite_choices": {method: measure(disagreement, method) for method in ("current", "replacement")},
        "opposite_choices_by_market_and_margin": stress_cases,
        "replacement_by_score_margin": confidence,
    }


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
    report["direction_choice_comparison"] = compare_direction_choices(future, scores, picks)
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


def parity_blocks(future, signed_move, selection_cutoff, observed_through):
    assessments = []
    for start in pd.date_range(selection_cutoff, future.timestamp.max(), freq=BLOCK):
        end = start + BLOCK
        if observed_through < end + QUOTE_LAG:
            break
        included = future.timestamp.between(start, end, inclusive="left").to_numpy()
        sample = future[included]
        if sample.empty:
            assessments.append({"start_kst": str(start), "supported_bands": 0, "passed": False})
            continue
        results = summarize_directions(sample, signed_move[included])
        supported = sorted(
            int(label) for label, band in results["shared_bands"].items()
            if min(band["long_n"], band["short_n"]) >= MIN_BAND_COUNT
        )
        worst = max((abs(results["shared_bands"][str(label)]["long_minus_short_net_pp"])
                     for label in supported), default=None)
        correlations = {}
        for side in ("LONG", "SHORT"):
            means = pd.Series([results["sides"][side]["bands"][str(band)]["mean_pct"]
                               for band in supported], dtype=float)
            correlation = means.corr(pd.Series(supported, dtype=float), method="spearman") if len(means) > 1 else np.nan
            correlations[side] = float(correlation) if pd.notna(correlation) else None
        disagreement = results["direction_choice_comparison"]["opposite_choices"]
        direction_count = disagreement["current"]["selected"]
        uplift = None
        if direction_count >= MIN_DIRECTION_DISAGREEMENTS:
            uplift = 100 * (disagreement["replacement"]["accuracy_by_snapshot"] -
                            disagreement["current"]["accuracy_by_snapshot"])
        assessments.append({
            "start_kst": str(start), "supported_bands": len(supported), "worst_gap_pp": worst,
            "side_band_spearman": correlations,
            "opposite_choices": direction_count, "direction_accuracy_uplift_pp": uplift,
            "passed": len(supported) >= MIN_PARITY_BANDS and worst <= MAX_PARITY_GAP_PP
            and all(value is not None and value > 0 for value in correlations.values())
            and uplift is not None and uplift > 0,
        })
    return assessments


def recent_bias(calibrate, calibrated, future, predicted, hours=24, method="mean"):
    # A snapshot enters the correction only after its latest realized quote.
    complete = pd.concat([
        calibrate[["timestamp", "exit"]].assign(error=calibrate.r240.to_numpy() - calibrated),
        future[["timestamp", "exit"]].assign(error=future.r240.to_numpy() - predicted),
    ]).dropna(subset=["exit", "error"])
    history = complete.groupby("timestamp").agg(available=("exit", "max"), error=("error", "median"))
    correction = {}
    for timestamp in future.timestamp.unique():
        known = history.loc[history.available.between(
            timestamp - pd.Timedelta(hours=hours), timestamp, inclusive="left"
        )]
        value = 0.0
        if len(known) >= 5:
            if method == "median":
                value = known.error.median()
            elif method == "decay":
                age = (timestamp - known.available).dt.total_seconds() / 3600
                value = np.average(known.error, weights=np.exp2(-age / 3))
            else:
                value = known.error.mean()
        correction[timestamp] = float(value)
    return future.timestamp.map(correction).to_numpy()


def recent_strength(calibrate, calibrated, future, predicted):
    labeled = pd.concat([
        calibrate[["timestamp", "exit", "r240"]].assign(prediction=calibrated),
        future[["timestamp", "exit", "r240"]].assign(prediction=predicted),
    ]).dropna(subset=["exit", "r240"])
    groups = labeled.groupby("timestamp")
    forecast_center = groups.prediction.transform("median")
    outcome_center = groups.r240.transform("median")
    x = labeled.prediction - forecast_center
    y = (labeled.r240 - outcome_center).clip(-10, 10)
    history = labeled.assign(cov=x * y, var=x * x).groupby("timestamp").agg(
        available=("exit", "max"), cov=("cov", "mean"), var=("var", "mean"),
    )
    strength = {}
    for timestamp in future.timestamp.unique():
        known = history[history.available.between(
            timestamp - pd.Timedelta(hours=24), timestamp, inclusive="left"
        )]
        # Shrink the slope toward 1 and retain the direction of the original ranking.
        ratio = (known["cov"].sum() + 1) / (known["var"].sum() + 1)
        strength[timestamp] = float(np.clip(ratio, 0.5, 2)) if len(known) >= 8 else 1.0
    center = pd.Series(predicted, index=future.index).groupby(future.timestamp).transform("median")
    return (predicted - center.to_numpy()) * (future.timestamp.map(strength).to_numpy() - 1)


def direction_report(data, selection_cutoff=SELECTION_CUTOFF, comparison_hours=(),
                     strength=False, robust=(), classify=False, score_context=False,
                     market_context=False):
    market_columns = ["chg_30m_pct", "ema_gap", "trend", "atr_pct"]
    market_features = []
    if market_context:
        context = data.groupby("timestamp")[market_columns].transform("median").add_prefix("market_")
        market_features = list(context.columns)
        data = data.join(context)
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
    fitted_calibration = calibration.predict(signals)
    forecasts = {"fixed": predicted}
    for hours in (24, *comparison_hours):
        label = "recent_bias_challenger" if hours == 24 else f"recent_bias_{hours}h"
        forecasts[label] = predicted + recent_bias(calibrate, fitted_calibration, future, predicted, hours)
    if strength:
        bias_8h = forecasts.get("recent_bias_8h")
        if bias_8h is None:
            bias_8h = predicted + recent_bias(calibrate, fitted_calibration, future, predicted, 8)
        forecasts["strength_24h"] = bias_8h + recent_strength(calibrate, fitted_calibration, future, predicted)
    for method in robust:
        forecasts[f"recent_bias_8h_{method}"] = predicted + recent_bias(
            calibrate, fitted_calibration, future, predicted, 8, method,
        )
    if classify and train.r240.gt(0).nunique() == 2:
        classifier = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=200))
        classifier.fit(train[REPLACEMENT_FEATURES], train.r240.gt(0),
                       logisticregression__sample_weight=weights / weights.mean())
        calibration_prob = classifier.predict_proba(calibrate[REPLACEMENT_FEATURES])[:, 1]
        future_prob = classifier.predict_proba(future[REPLACEMENT_FEATURES])[:, 1]
        return_calibration = IsotonicRegression(out_of_bounds="clip").fit(
            calibration_prob, calibrate.r240, sample_weight=calibration_weights,
        )
        classifier_move = return_calibration.predict(future_prob)
        forecasts["direction_classifier"] = classifier_move
        forecasts["direction_classifier_8h"] = classifier_move + recent_bias(
            calibrate, return_calibration.predict(calibration_prob), future, classifier_move, 8,
        )
    context_models = {}
    if score_context:
        score_features = [*REPLACEMENT_FEATURES, "long_score", "short_score"]
        context_models["score_context"] = score_features
    if market_context:
        context_models["market_context"] = [*REPLACEMENT_FEATURES, *market_features]
    for name, score_features in context_models.items():
        contextual = replacement_model(nonlinear=False)
        contextual.fit(train[score_features], train.r240.clip(-10, 10),
                       ridge__sample_weight=weights / weights.mean())
        historical = contextual.predict(calibrate[score_features])
        contextual_calibration = IsotonicRegression(out_of_bounds="clip").fit(
            historical, calibrate.r240, sample_weight=calibration_weights,
        )
        contextual_move = contextual_calibration.predict(contextual.predict(future[score_features]))
        forecasts[name] = contextual_move
        forecasts[f"{name}_8h"] = contextual_move + recent_bias(
            calibrate, contextual_calibration.predict(historical), future, contextual_move, 8,
        )
    for name, moves in forecasts.items():
        summary = summarize_directions(future, moves)
        blocks = parity_blocks(future, moves, selection_cutoff, data.timestamp.max())
        summary["parity_blocks"] = blocks
        summary["parity_status"] = "collecting" if len(blocks) < REQUIRED_BLOCKS else (
            "passed" if all(block["passed"] for block in blocks[-REQUIRED_BLOCKS:]) else "below_gate"
        )
        if name == "fixed":
            report.update(summary)
        else:
            report[name] = summary
    return report


def evaluate(exchange, cutoff):
    data = load_data(cutoff, exchange, include_pending=True)
    shared = direction_report(data, comparison_hours=DIRECTION_BIAS_COMPARISON_HOURS)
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
        "max_parity_gap_pp": MAX_PARITY_GAP_PP, "min_parity_bands": MIN_PARITY_BANDS,
        "min_direction_disagreements": MIN_DIRECTION_DISAGREEMENTS,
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
