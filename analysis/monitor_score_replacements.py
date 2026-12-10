"""Evaluate the selected KRW long scores on data after the model selection cutoff."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

os.environ.setdefault("OMP_NUM_THREADS", "3")

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from binance_score_walkforward import PAST_RETURN_FEATURES, REPLACEMENT_FEATURES, ROOT, load_data, replacement_model
from score_prediction_journal import prospective_entry_statistics, record_and_settle, recover_upbit_exits
from score_long_followup import revalidate_journal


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
MIN_DIRECTION_SNAPSHOTS = 12
DIRECTION_ACCURACY_TARGET = 0.55
DIRECTION_RESEARCH_MODELS = {
    "upbit": ("recent_bias_8h", "regime_bias_48h", "incumbent_error_price_path"),
    "bithumb": ("recent_bias_8h", "regime_bias_48h", "direction_tree_8h",
                "incumbent_error_price_path", "adaptive_consensus"),
    "binance": ("recent_bias_8h", "trend_agreement_25"),
}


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
            "snapshots": len(by_snapshot),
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
        projected_move_pct=signed_move,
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
        direction_snapshots = disagreement["current"]["snapshots"]
        uplift = None
        accuracy = None
        if direction_count >= MIN_DIRECTION_DISAGREEMENTS and direction_snapshots >= MIN_DIRECTION_SNAPSHOTS:
            accuracy = disagreement["replacement"]["accuracy_by_snapshot"]
            uplift = 100 * (accuracy - disagreement["current"]["accuracy_by_snapshot"])
        assessments.append({
            "start_kst": str(start), "supported_bands": len(supported), "worst_gap_pp": worst,
            "side_band_spearman": correlations,
            "opposite_choices": direction_count, "direction_accuracy_uplift_pp": uplift,
            "direction_snapshots": direction_snapshots,
            "direction_accuracy": accuracy,
            "passed": len(supported) >= MIN_PARITY_BANDS and worst <= MAX_PARITY_GAP_PP
            and all(value is not None and value > 0 for value in correlations.values())
            and accuracy is not None and accuracy >= DIRECTION_ACCURACY_TARGET and uplift > 0,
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


def ticker_residual_corrections(calibrate, calibrated, future, predicted):
    rows = pd.concat([
        calibrate[["timestamp", "ticker", "exit", "r240"]].assign(prediction=calibrated),
        future[["timestamp", "ticker", "exit", "r240"]].assign(prediction=predicted),
    ]).dropna(subset=["exit", "r240"])
    by_snapshot = rows.groupby("timestamp")
    residual = rows.r240 - rows.prediction
    market_residual = residual.groupby(rows.timestamp).transform("median")
    history = rows.assign(available=by_snapshot.exit.transform("max"),
                          residual=(residual - market_residual).clip(-8, 8))
    history = history.groupby(["available", "ticker"], as_index=False).residual.agg(["sum", "count"])
    history = history.sort_values("available")
    history[["sum", "count"]] = history.groupby("ticker")[["sum", "count"]].cumsum()
    anchors = future[["timestamp", "ticker"]].assign(position=np.arange(len(future)))

    def totals(when):
        lookup = anchors.assign(query_time=when).sort_values("query_time")
        known = pd.merge_asof(
            lookup, history, left_on="query_time", right_on="available", by="ticker",
            direction="backward", allow_exact_matches=False,
        )
        return known.sort_values("position")[["sum", "count"]].fillna(0).to_numpy()

    newest = totals(anchors.timestamp)
    corrections = {}
    for hours in (48, 96):
        rolling = newest - totals(anchors.timestamp - pd.Timedelta(hours=hours))
        corrections[hours] = rolling[:, 0] / (rolling[:, 1] + 12)
    return corrections


def momentum_conditioned_bias(calibrate, calibrated, future, predicted, lookback_hours=48):
    rows = pd.concat([
        calibrate[["timestamp", "exit", "r240", "chg_30m_pct"]].assign(prediction=calibrated),
        future[["timestamp", "exit", "r240", "chg_30m_pct"]].assign(prediction=predicted),
    ])
    momentum = np.sign(rows.groupby("timestamp").chg_30m_pct.median()).fillna(0)
    labeled = rows.dropna(subset=["exit", "r240"])
    history = labeled.assign(residual=labeled.r240 - labeled.prediction).groupby("timestamp").agg(
        available=("exit", "max"), residual=("residual", "median"),
    ).join(momentum.rename("momentum"))
    offsets = {}
    for timestamp in future.timestamp.unique():
        known = history[history.available.between(
            timestamp - pd.Timedelta(hours=lookback_hours), timestamp, inclusive="left"
        )]
        matched = known.loc[known.momentum.eq(momentum.at[timestamp]), "residual"]
        # Keep the short-term forecast as the anchor and shrink sparse regime estimates toward zero.
        offsets[timestamp] = float((matched - known.residual.mean()).sum() / (len(matched) + 8)) if len(matched) else 0.0
    return future.timestamp.map(offsets).to_numpy()


def trend_consistent_scores(future, adaptive, weight):
    momentum = np.sign(future.groupby("timestamp").chg_30m_pct.transform("median")).fillna(0).to_numpy()
    score_gap = (future.long_score - future.short_score).fillna(0).clip(-100, 100).to_numpy()
    incumbent = np.sign(score_gap)
    conflict = (incumbent != 0) & (np.sign(adaptive) == -incumbent)
    aligned_with_incumbent = conflict & (momentum == incumbent)
    return adaptive + np.where(aligned_with_incumbent, weight * score_gap / 100, 0.0)


def incumbent_error_forecast(train, calibrate, future, market_features, fallback,
                             price_path=False, probability_score=False, extra_features=()):
    def features(frame):
        original = frame.long_score - frame.short_score
        side = np.sign(original).fillna(0)
        columns = [*REPLACEMENT_FEATURES, *market_features, *extra_features]
        if price_path:
            columns += PAST_RETURN_FEATURES
        values = frame[columns].copy()
        values["incumbent_margin"] = original.abs()
        values["incumbent_side"] = side
        values["momentum_alignment"] = side * frame["market_chg_30m_pct"]
        return values, side

    train_features, train_side = features(train)
    calibration_features, calibration_side = features(calibrate)
    future_features, future_side = features(future)
    train_mask = train_side.ne(0)
    calibration_mask = calibration_side.ne(0)
    target = (train_side[train_mask] * train.loc[train_mask, "r240"]).gt(0)
    if target.nunique() < 2 or calibration_mask.sum() < MIN_DIRECTION_DISAGREEMENTS:
        return None
    supported = train_features.loc[train_mask].nunique()
    columns = list(supported.index[supported.gt(1)])
    if not columns:
        return None
    timestamps = train.loc[train_mask, "timestamp"]
    weights = 1 / timestamps.groupby(timestamps).transform("size")
    model = HistGradientBoostingClassifier(
        max_iter=50, max_leaf_nodes=7, min_samples_leaf=120, l2_regularization=10,
        early_stopping=False, random_state=0,
    )
    model.fit(train_features.loc[train_mask, columns], target, sample_weight=weights / weights.mean())
    calibration_prob = model.predict_proba(calibration_features.loc[calibration_mask, columns])[:, 1]
    known_time = calibrate.loc[calibration_mask, "timestamp"]
    calibration_outcome = calibration_side[calibration_mask] * calibrate.loc[calibration_mask, "r240"]
    future_prob = model.predict_proba(future_features[columns])[:, 1]
    calibration_weights = 1 / known_time.groupby(known_time).transform("size")
    if probability_score:
        move = balanced_direction_value(calibration_prob, calibration_outcome, calibration_weights, future_prob)
    else:
        estimator = IsotonicRegression(out_of_bounds="clip").fit(
            calibration_prob, calibration_outcome, sample_weight=calibration_weights,
        )
        move = estimator.predict(future_prob)
    projected = future_side.to_numpy() * move
    return np.where(future_side.ne(0), projected, fallback)


def balanced_direction_value(calibration_prob, outcome, weights, future_prob):
    # Flat price moves carry half a success for each side. Equal-sized payoffs
    # map the difference in direction probabilities onto one common score scale.
    binary_outcome = (np.sign(outcome) + 1) / 2
    calibration = IsotonicRegression(out_of_bounds="clip").fit(
        calibration_prob, binary_outcome, sample_weight=weights,
    )
    magnitude = np.average(outcome.abs(), weights=weights)
    return magnitude * (2 * calibration.predict(future_prob) - 1)


def adaptive_consensus(future, forecasts):
    names = list(forecasts)
    estimates = np.column_stack(list(forecasts.values()))
    outcomes = future.r240.to_numpy()
    matched = future.exit.notna().to_numpy() & np.isfinite(outcomes)
    outcomes = np.sign(outcomes[matched, None])
    hits = pd.DataFrame((1 + np.sign(estimates[matched]) * outcomes) / 2, columns=names)
    settled = future.loc[matched, ["timestamp", "exit"]].reset_index(drop=True).join(hits)
    history = settled.groupby("timestamp").agg({"exit": "max", **dict.fromkeys(names, "mean")})
    prior = np.array([2.0 if name == "recent_bias_8h" else 1.0 for name in names])
    combined = np.empty(len(future))
    for timestamp, positions in future.groupby("timestamp").indices.items():
        recent = history.loc[history.exit.between(timestamp - pd.Timedelta(hours=48),
                                                   timestamp, inclusive="left"), names]
        weights = prior
        if len(recent) >= 8:
            accuracy = (recent.sum().to_numpy() + 4) / (len(recent) + 8)
            weights = prior * np.exp(8 * (accuracy - accuracy.max()))
        combined[positions] = estimates[positions] @ (weights / weights.sum())
    return combined


def forecast_disagreement(future, reference, challenger):
    reference_side = np.sign(reference)
    challenger_side = np.sign(challenger)
    opposite = (reference_side * challenger_side == -1) & future.r240.notna().to_numpy()
    outcomes = future.loc[opposite, "r240"].to_numpy()
    snapshots = future.loc[opposite, "timestamp"]
    reference_hit = reference_side[opposite] * outcomes > 0
    challenger_hit = challenger_side[opposite] * outcomes > 0
    uplift = pd.Series(challenger_hit.astype(int) - reference_hit.astype(int),
                       index=snapshots.index).groupby(snapshots).mean()
    return {
        "count": int(opposite.sum()), "reference_correct": int(reference_hit.sum()),
        "challenger_correct": int(challenger_hit.sum()), "snapshots": len(uplift),
        "uplift_by_snapshot_pp": float(100 * uplift.mean()) if len(uplift) else None,
    }


def causal_calibration_snapshot(calibrate, signals):
    split = calibrate.timestamp.min() + (calibrate.timestamp.max() - calibrate.timestamp.min()) / 2
    early = calibrate.exit.lt(split)
    late = calibrate.timestamp.ge(split)
    if early.sum() < MIN_BAND_COUNT or late.sum() < MIN_BAND_COUNT:
        return None
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(signals[early], calibrate.loc[early, "r240"])
    validation = calibrate[late]
    fixed_anchor = calibrator.predict(signals[late])
    anchor = fixed_anchor + recent_bias(
        calibrate[early], calibrator.predict(signals[early]), validation, fixed_anchor, 8,
    )
    return validation, anchor


def disagreement_forecasts(calibrate, signals, future, fallback):
    anchor_sample = causal_calibration_snapshot(calibrate, signals)
    if anchor_sample is None:
        return {}
    validation, anchor = anchor_sample

    def features(frame, projection):
        gap = frame.long_score - frame.short_score
        incumbent = np.sign(gap.fillna(0))
        momentum = frame.groupby("timestamp").chg_30m_pct.transform("median")
        inputs = pd.DataFrame({
            "incumbent_score_margin": gap.abs(),
            "projected_margin": np.abs(projection),
            "incumbent_market_alignment": incumbent * momentum,
            "incumbent_momentum": incumbent * frame.chg_30m_pct,
            "incumbent_rsi_change": incumbent * frame.rsi_delta,
            "incumbent_ema_gap": incumbent * frame.ema_gap,
            "volatility": frame.atr_pct,
            "incumbent": incumbent,
        }, index=frame.index)
        return inputs, incumbent, incumbent * projection < 0

    inputs, side, disagreement = features(validation, anchor)
    if (disagreement.sum() < 120
            or validation.loc[disagreement, "timestamp"].nunique() < MIN_DIRECTION_SNAPSHOTS):
        return {}
    target = side.loc[disagreement] * validation.loc[disagreement, "r240"]
    timestamps = validation.loc[disagreement, "timestamp"]
    weights = 1 / timestamps.groupby(timestamps).transform("size")
    weights /= weights.mean()
    future_inputs, future_side, _ = features(future, fallback)
    differing = future_side.to_numpy() * fallback < 0
    scorer = replacement_model(nonlinear=False)
    scorer.fit(inputs[disagreement], target.clip(-10, 10), ridge__sample_weight=weights)
    expectation = scorer.predict(future_inputs) * future_side.to_numpy()
    forecasts = {"disagreement_return": np.where(differing, expectation, fallback)}
    if target.gt(0).nunique() == 2:
        classifier = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=200))
        classifier.fit(inputs[disagreement], target.gt(0), logisticregression__sample_weight=weights)
        expectancy = (2 * classifier.predict_proba(future_inputs)[:, 1] - 1) * np.average(
            target.abs(), weights=weights,
        )
        forecasts["disagreement_probability"] = np.where(differing, expectancy * future_side, fallback)
    return forecasts


def side_value_forecast(calibrate, signals, fallback):
    anchor_sample = causal_calibration_snapshot(calibrate, signals)
    if anchor_sample is None:
        return None
    validation, anchor = anchor_sample
    sign = np.sign(anchor)
    applicable = sign != 0
    if min((sign == 1).sum(), (sign == -1).sum()) < MIN_BAND_COUNT:
        return None
    actual = validation.r240.to_numpy() * sign
    weights = (1 / validation.groupby("timestamp").r240.transform("size")).to_numpy()
    margin = np.abs(anchor)
    pooled = IsotonicRegression(out_of_bounds="clip").fit(
        margin[applicable], actual[applicable], sample_weight=weights[applicable],
    )
    forecast_sign = np.sign(fallback)
    revised = fallback.copy()
    for side in (1, -1):
        historical = sign == side
        targets = forecast_sign == side
        if not targets.any():
            continue
        fit = IsotonicRegression(out_of_bounds="clip").fit(
            margin[historical], actual[historical], sample_weight=weights[historical],
        )
        snapshots = validation.timestamp[historical].nunique()
        share = snapshots / (snapshots + 24)
        strength = np.abs(fallback[targets])
        revised[targets] = side * (share * fit.predict(strength) + (1 - share) * pooled.predict(strength))
    return revised


def market_relative_forecasts(data, train, calibrate, future):
    market_indicators = ["chg_30m_pct", "ema_gap", "trend", "atr_pct", *PAST_RETURN_FEATURES]
    indicators = data[["timestamp", *market_indicators]].copy()
    indicators["price_breadth_4h"] = data.past_4h.gt(0).where(data.past_4h.notna()).astype(float)
    indicators["current_long_breadth"] = data.long_score.gt(data.short_score).where(
        data.long_score.notna() & data.short_score.notna()
    ).astype(float)
    market = indicators.groupby("timestamp").median()
    groups = train.groupby("timestamp").r240
    snapshot_outcomes = groups.median()
    available_market = market.loc[snapshot_outcomes.index].notna().any()
    market = market.loc[:, available_market]
    market_regressor = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=20))
    market_regressor.fit(market.loc[snapshot_outcomes.index], snapshot_outcomes.clip(-6, 6))
    calibration_market = calibrate.groupby("timestamp").r240.median()
    calibration_market_signal = market_regressor.predict(market.loc[calibration_market.index])
    market_calibrator = IsotonicRegression(out_of_bounds="clip").fit(
        calibration_market_signal, calibration_market,
    )
    market_moves = pd.Series(market_calibrator.predict(market_regressor.predict(market)), index=market.index)

    coin_features = [*REPLACEMENT_FEATURES, *PAST_RETURN_FEATURES, "long_score", "short_score"]
    available_coin = train[coin_features].notna().any()
    coin_features = available_coin.index[available_coin].tolist()
    coin_regressor = replacement_model(nonlinear=False)
    weights = 1 / groups.transform("size")
    relative_target = (train.r240 - groups.transform("median")).clip(-10, 10)
    coin_regressor.fit(train[coin_features], relative_target, ridge__sample_weight=weights / weights.mean())
    anchor = coin_regressor.predict(calibrate[coin_features])
    calibration_weights = 1 / calibrate.groupby("timestamp").r240.transform("size")
    relative_calibrator = IsotonicRegression(out_of_bounds="clip").fit(
        anchor, calibrate.r240 - calibrate.timestamp.map(calibration_market),
        sample_weight=calibration_weights,
    )

    calibrated = calibrate.timestamp.map(market_moves).to_numpy() + relative_calibrator.predict(anchor)
    prediction = future.timestamp.map(market_moves).to_numpy() + relative_calibrator.predict(
        coin_regressor.predict(future[coin_features])
    )
    return {
        "market_relative": prediction,
        "market_relative_8h": prediction + recent_bias(calibrate, calibrated, future, prediction, 8),
    }


def multihorizon_forecasts(train, calibrate, future, calibration_4h, future_4h):
    calibration_outputs = {"4h": calibration_4h}
    future_outputs = {"4h": future_4h}
    for horizon in ("r60", "r120"):
        known = train.dropna(subset=[horizon])
        if known.timestamp.nunique() < MIN_DIRECTION_SNAPSHOTS:
            continue
        model = replacement_model(nonlinear=False)
        weights = 1 / known.groupby("timestamp")[horizon].transform("size")
        model.fit(known[REPLACEMENT_FEATURES], known[horizon].clip(-10, 10),
                  ridge__sample_weight=weights / weights.mean())
        calibration_outputs[horizon] = model.predict(calibrate[REPLACEMENT_FEATURES])
        future_outputs[horizon] = model.predict(future[REPLACEMENT_FEATURES])
    labels = calibrate.r240.gt(0)
    if len(calibration_outputs) == 1 or labels.nunique() < 2:
        return {}
    weights = 1 / calibrate.groupby("timestamp").r240.transform("size")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=200))
    model.fit(pd.DataFrame(calibration_outputs), labels,
              logisticregression__sample_weight=weights / weights.mean())
    signals = model.predict_proba(pd.DataFrame(calibration_outputs))[:, 1]
    expected = IsotonicRegression(out_of_bounds="clip").fit(signals, calibrate.r240, sample_weight=weights)
    predicted = expected.predict(model.predict_proba(pd.DataFrame(future_outputs))[:, 1])
    return {
        "multihorizon": predicted,
        "multihorizon_8h": predicted + recent_bias(calibrate, expected.predict(signals), future, predicted, 8),
    }


def direction_report(data, selection_cutoff=SELECTION_CUTOFF, comparison_hours=(),
                     strength=False, robust=(), classify=False, score_context=False,
                     market_context=False, regime_bias=False, tree_direction=False,
                     observed_through=None, error_direction=False, price_path=False, trend_agreement=False,
                     recent_training=False, probability_score=False, relative_context=False, consensus=False,
                     disagreement_model=False, peer_context=False, market_relative=False,
                     side_value=False, ticker_residual=False, seasonal_context=False, multihorizon=False):
    market_columns = ["chg_30m_pct", "ema_gap", "trend", "atr_pct"]
    market_features = []
    if any((market_context, tree_direction, error_direction, price_path, probability_score, relative_context,
            peer_context)):
        context = data.groupby("timestamp")[market_columns].transform("median").add_prefix("market_")
        market_features = list(context.columns)
        data = data.join(context)
    seasonal_features = []
    if seasonal_context:
        local_hour = data.timestamp.dt.hour.to_numpy() + data.timestamp.dt.minute.to_numpy() / 60
        phase = 2 * np.pi * local_hour / 24
        seasonality = pd.DataFrame({
            "hour_sin": np.sin(phase), "hour_cos": np.cos(phase),
            "session_sin": np.sin(3 * phase), "session_cos": np.cos(3 * phase),
            "weekend": (data.timestamp.dt.dayofweek >= 5).astype(float),
        }, index=data.index)
        seasonal_features = list(seasonality.columns)
        data = data.join(seasonality)
    rank_columns = []
    if relative_context:
        selected = ["chg_30m_pct", "rsi_delta", "ema_gap", "atr_pct", "vol_z"]
        ranks = data.groupby("timestamp")[selected].rank(pct=True).add_prefix("market_rank_")
        rank_columns = list(ranks.columns)
        data = data.join(ranks)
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
    if regime_bias:
        bias_8h = forecasts.get("recent_bias_8h")
        if bias_8h is None:
            bias_8h = predicted + recent_bias(calibrate, fitted_calibration, future, predicted, 8)
        for hours in (24, 48):
            forecasts[f"regime_bias_{hours}h"] = bias_8h + momentum_conditioned_bias(
                calibrate, fitted_calibration, future, predicted, hours,
            )
    if trend_agreement:
        bias_8h = forecasts.get("recent_bias_8h")
        if bias_8h is None:
            bias_8h = predicted + recent_bias(calibrate, fitted_calibration, future, predicted, 8)
        for weight in (0.25, 0.50):
            label = f"trend_agreement_{int(weight * 100)}"
            forecasts[label] = trend_consistent_scores(future, bias_8h, weight)
    if recent_training:
        recent = train[train.timestamp.ge(calibration_start - pd.Timedelta(days=7))]
        if 0 < len(recent) < len(train):
            recent_model = replacement_model(nonlinear=False)
            recent_weights = weights.loc[recent.index]
            recent_model.fit(recent[REPLACEMENT_FEATURES], recent.r240.clip(-10, 10),
                             ridge__sample_weight=recent_weights / recent_weights.mean())
            historical = recent_model.predict(calibrate[REPLACEMENT_FEATURES])
            recent_calibration = IsotonicRegression(out_of_bounds="clip").fit(
                historical, calibrate.r240, sample_weight=calibration_weights,
            )
            recent_move = recent_calibration.predict(recent_model.predict(future[REPLACEMENT_FEATURES]))
            forecasts["recent_training_7d"] = recent_move + recent_bias(
                calibrate, recent_calibration.predict(historical), future, recent_move, 8,
            )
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
    if (tree_direction or probability_score) and train.r240.gt(0).nunique() == 2:
        tree_features = [*REPLACEMENT_FEATURES, "long_score", "short_score", *market_features]
        classifier = HistGradientBoostingClassifier(
            max_iter=50, max_leaf_nodes=7, min_samples_leaf=120, l2_regularization=10,
            early_stopping=False, random_state=0,
        )
        classifier.fit(train[tree_features], train.r240.gt(0), sample_weight=weights / weights.mean())
        calibration_prob = classifier.predict_proba(calibrate[tree_features])[:, 1]
        future_prob = classifier.predict_proba(future[tree_features])[:, 1]
        return_calibration = IsotonicRegression(out_of_bounds="clip").fit(
            calibration_prob, calibrate.r240, sample_weight=calibration_weights,
        )
        tree_move = return_calibration.predict(future_prob)
        forecasts["direction_tree"] = tree_move
        forecasts["direction_tree_8h"] = tree_move + recent_bias(
            calibrate, return_calibration.predict(calibration_prob), future, tree_move, 8,
        )
        if probability_score:
            forecasts["direction_tree_probability"] = balanced_direction_value(
                calibration_prob, calibrate.r240, calibration_weights, future_prob,
            )
    if error_direction:
        error_move = incumbent_error_forecast(train, calibrate, future, market_features, predicted)
        if error_move is not None:
            forecasts["incumbent_error_tree"] = error_move
    if price_path:
        price_move = incumbent_error_forecast(train, calibrate, future, market_features, predicted, True)
        if price_move is not None:
            forecasts["incumbent_error_price_path"] = price_move
    if probability_score:
        error_probability = incumbent_error_forecast(
            train, calibrate, future, market_features, predicted, probability_score=True,
        )
        if error_probability is not None:
            forecasts["incumbent_error_probability"] = error_probability
    if relative_context:
        relative_move = incumbent_error_forecast(
            train, calibrate, future, market_features, predicted, extra_features=rank_columns,
        )
        if relative_move is not None:
            forecasts["incumbent_error_relative_context"] = relative_move
    if peer_context:
        peer_features = [name for name in data.columns if name.startswith("peer_")]
        peer_move = incumbent_error_forecast(train, calibrate, future, market_features, predicted,
                                             price_path=True, extra_features=peer_features)
        if peer_move is not None:
            forecasts["incumbent_error_peer_context"] = peer_move
    context_models = {}
    if score_context:
        score_features = [*REPLACEMENT_FEATURES, "long_score", "short_score"]
        context_models["score_context"] = score_features
    if market_context:
        context_models["market_context"] = [*REPLACEMENT_FEATURES, *market_features]
    if seasonal_context:
        context_models["seasonal_context"] = [*REPLACEMENT_FEATURES, *seasonal_features]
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
    if consensus:
        candidates = {
            name: forecasts[name] for name in ("recent_bias_8h", "regime_bias_48h", "direction_tree_8h",
                                               "incumbent_error_price_path", "trend_agreement_25")
            if name in forecasts
        }
        if candidates:
            forecasts["adaptive_consensus"] = adaptive_consensus(future, candidates)
    if disagreement_model:
        fallback = forecasts.get("recent_bias_8h")
        if fallback is None:
            fallback = predicted + recent_bias(calibrate, fitted_calibration, future, predicted, 8)
        corrections = disagreement_forecasts(calibrate, signals, future, fallback)
        for name, corrected in corrections.items():
            forecasts[name] = corrected
            forecasts[f"{name}_blend"] = (fallback + corrected) / 2
    if market_relative:
        forecasts.update(market_relative_forecasts(data, train, calibrate, future))
    if multihorizon:
        horizon_forecasts = multihorizon_forecasts(
            train, calibrate, future, signals, model.predict(future[REPLACEMENT_FEATURES]),
        )
        forecasts.update(horizon_forecasts)
        if "recent_bias_8h" in forecasts and "multihorizon_8h" in horizon_forecasts:
            forecasts["multihorizon_blend"] = (forecasts["recent_bias_8h"] + horizon_forecasts["multihorizon_8h"]) / 2
    if side_value:
        fallback = forecasts.get("recent_bias_8h")
        if fallback is None:
            fallback = predicted + recent_bias(calibrate, fitted_calibration, future, predicted, 8)
        revised = side_value_forecast(calibrate, signals, fallback)
        if revised is not None:
            forecasts["side_value"] = revised
    if ticker_residual:
        fallback = forecasts.get("recent_bias_8h")
        if fallback is None:
            fallback = predicted + recent_bias(calibrate, fitted_calibration, future, predicted, 8)
        for hours, adjustment in ticker_residual_corrections(
                calibrate, fitted_calibration, future, predicted).items():
            forecasts[f"ticker_residual_{hours}h"] = fallback + adjustment
    watermark = data.timestamp.max() if observed_through is None else observed_through
    for name, moves in forecasts.items():
        summary = summarize_directions(future, moves)
        if (name in ("adaptive_consensus", "side_value")
                or name.startswith(("disagreement_", "market_relative", "ticker_residual_", "seasonal_context",
                                    "multihorizon"))) and "recent_bias_8h" in forecasts:
            summary["disagreement_vs_8h"] = forecast_disagreement(future, forecasts["recent_bias_8h"], moves)
        if name == "incumbent_error_peer_context" and "incumbent_error_price_path" in forecasts:
            summary["disagreement_vs_price_path"] = forecast_disagreement(
                future, forecasts["incumbent_error_price_path"], moves,
            )
        blocks = parity_blocks(future, moves, selection_cutoff, watermark)
        summary["parity_blocks"] = blocks
        summary["parity_status"] = "collecting" if len(blocks) < REQUIRED_BLOCKS else (
            "passed" if all(block["passed"] for block in blocks[-REQUIRED_BLOCKS:]) else "below_gate"
        )
        if name == "fixed":
            report.update(summary)
        else:
            report[name] = summary
    return report


def rolling_direction_research(data, models):
    """Refit challengers before each new 3-day evaluation window."""
    latest = data.timestamp.max()
    starts = pd.date_range(SELECTION_CUTOFF, latest, freq=BLOCK)[-(REQUIRED_BLOCKS + 1):]
    research = {name: [] for name in models}
    latest_forecasts = {}
    for start in starts:
        end = start + BLOCK
        report = direction_report(
            data[data.timestamp.lt(end)], start, (8,),
            regime_bias=any(name.startswith("regime_bias_") for name in models),
            tree_direction=any(name.startswith("direction_tree") for name in models),
            observed_through=latest,
            price_path="incumbent_error_price_path" in models,
            trend_agreement=any(name.startswith("trend_agreement_") for name in models),
            probability_score=any(name.endswith("_probability") for name in models),
            consensus="adaptive_consensus" in models,
            multihorizon=any(name.startswith("multihorizon") for name in models),
        )
        for name, periods in research.items():
            summary = report.get(name, {})
            if summary.get("latest_scores"):
                latest_forecasts[name] = summary
            complete = latest >= end + QUOTE_LAG
            finalized = summary.get("parity_blocks", [])
            metrics = summary.get("direction_choice_comparison", {}).get("opposite_choices", {})
            selection = metrics.get("replacement", {})
            count = selection.get("selected", 0)
            periods.append({
                "start_kst": str(start), "end_kst_exclusive": str(end), "complete": bool(complete),
                "opposite_choices": count,
                "direction_snapshots": selection.get("snapshots", 0),
                "direction_accuracy": selection.get("accuracy_by_snapshot"),
                "direction_accuracy_by_row": selection["correct"] / count if count else None,
                "baseline_direction_accuracy": metrics.get("current", {}).get("accuracy_by_snapshot"),
                "checks": finalized[0] if complete and finalized else None,
                "disagreement_vs_8h": summary.get("disagreement_vs_8h"),
            })
    qualifying = [
        name for name, periods in research.items()
        if len(completed := [p for p in periods if p["complete"]]) >= REQUIRED_BLOCKS
        and all(p["checks"] and p["checks"]["passed"] for p in completed[-REQUIRED_BLOCKS:])
    ]
    complete_blocks = sum(latest >= start + BLOCK + QUOTE_LAG for start in starts)
    status = "passed" if qualifying else ("collecting" if complete_blocks < REQUIRED_BLOCKS else "below_target")
    return {"status": status, "qualifying_models": qualifying, "candidates": research}, latest_forecasts


def prospective_research(journal, models, observed_through):
    candidates = {}
    qualifying = []
    starts = pd.date_range(SELECTION_CUTOFF, observed_through, freq=BLOCK)[-(REQUIRED_BLOCKS + 1):]
    complete_starts = [start for start in starts if observed_through >= start + BLOCK + QUOTE_LAG]
    for model in models:
        forecasts = journal[journal.model.eq(model)]
        if len(starts) and not forecasts.empty:
            forecasts = forecasts[forecasts.timestamp.ge(starts[0])]
        assessments = [] if forecasts.empty or not len(starts) else parity_blocks(
            forecasts, forecasts.signed_move.to_numpy(), starts[0], observed_through,
        )
        by_start = {period["start_kst"]: period for period in assessments}
        completed = [by_start.get(str(start)) for start in complete_starts[-REQUIRED_BLOCKS:]]
        if len(completed) == REQUIRED_BLOCKS and all(period and period["passed"] for period in completed):
            qualifying.append(model)
        candidates[model] = {
            "forecast_count": len(forecasts), "settled_count": int(forecasts.exit.notna().sum()),
            "checks": assessments,
        }
        if not forecasts.empty:
            candidates[model]["direction_choices"] = summarize_directions(
                forecasts, forecasts.signed_move.to_numpy(),
            )["direction_choice_comparison"]["opposite_choices"]
    status = "passed" if qualifying else ("collecting" if len(complete_starts) < REQUIRED_BLOCKS else "below_target")
    return {"status": status, "qualifying_models": qualifying, "candidates": candidates}


def evaluate(exchange, cutoff, journal_path, source_revision):
    models = DIRECTION_RESEARCH_MODELS[exchange]
    data, quotes = load_data(cutoff, exchange, include_pending=True, return_quote_stream=True,
                             include_past_returns="incumbent_error_price_path" in models)
    shared = direction_report(data, comparison_hours=DIRECTION_BIAS_COMPARISON_HOURS)
    research, latest_forecasts = rolling_direction_research(data, models)
    latest = data.timestamp.max()
    prior_blocks = max(0, (latest - SELECTION_CUTOFF) // BLOCK - REQUIRED_BLOCKS)
    review_from = SELECTION_CUTOFF + prior_blocks * BLOCK
    frozen = record_and_settle(journal_path, exchange, data, quotes, latest_forecasts, cutoff,
                              lambda: pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None),
                              source_revision, review_from)
    prospective = prospective_research(frozen, models, latest)
    if exchange == "upbit":
        recover_upbit_exits(journal_path, cutoff, review_from)
    entries = prospective_entry_statistics(journal_path, exchange)
    if exchange not in MODELS:
        return {"status": shared["status"], "candidate": "shared_direction_scale",
                "paired_rows": shared.get("paired_rows", 0), "shared_direction": shared,
                "direction_research": research, "prospective_direction_research": prospective,
                "prospective_logged_entries": entries}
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
        "direction_research": research,
        "prospective_direction_research": prospective,
        "prospective_logged_entries": entries,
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
    revision = hashlib.sha256()
    for filename in ("binance_score_walkforward.py", "monitor_score_replacements.py",
                     "score_prediction_journal.py", "score_entry_context.py", "upbit_entry_exit_quotes.py"):
        revision.update((Path(__file__).parent / filename).read_bytes())
    source_revision = revision.hexdigest()
    journal_path = path.with_suffix(".sqlite")
    for exchange in EXCHANGES:
        try:
            exchanges[exchange] = evaluate(exchange, cutoff, journal_path, source_revision)
        except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
            exchanges[exchange] = {"status": "error", "error": str(exc)}
    research_status = {name: stats.get("prospective_direction_research", {}).get("status", "unavailable")
                       for name, stats in exchanges.items()}
    first_pass = None
    try:
        previous_report = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        previous_report = {}
    previous_longs = previous_report.get("long_revalidation") if isinstance(previous_report, dict) else None
    try:
        long_revalidation = revalidate_journal(journal_path, cutoff, previous_longs)
    except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
        long_revalidation = {**(previous_longs or {}), "error": str(exc)}
    from score_bithumb_shadow_long import scheduled_shadow
    prior_shadow = previous_report.get("bithumb_shadow_long") if isinstance(previous_report, dict) else None
    try:
        shadow_research = scheduled_shadow(cutoff, prior_shadow)
    except (OSError, ValueError, KeyError) as exc:
        shadow_research = {**(prior_shadow or {}), "error": str(exc)}
    if (isinstance(previous_report, dict)
            and previous_report.get("direction_accuracy_target") == DIRECTION_ACCURACY_TARGET
            and previous_report.get("prospective_journal") == journal_path.name):
        first_pass = previous_report.get("direction_goal_first_pass")
    reached = all(status == "passed" for status in research_status.values())
    if reached and first_pass is None:
        evidence = {}
        for name, stats in exchanges.items():
            result = stats["prospective_direction_research"]
            evidence[name] = {
                model: result["candidates"][model]["checks"][-REQUIRED_BLOCKS:]
                for model in result["qualifying_models"]
            }
        first_pass = {"verified_at_kst": str(cutoff), "candidates": evidence}
    report = {
        "evaluated_at_kst": str(cutoff), "selection_cutoff_kst": str(SELECTION_CUTOFF),
        "required_complete_blocks": REQUIRED_BLOCKS, "min_rows_per_score_band": MIN_BAND_COUNT,
        "max_parity_gap_pp": MAX_PARITY_GAP_PP, "min_parity_bands": MIN_PARITY_BANDS,
        "min_direction_disagreements": MIN_DIRECTION_DISAGREEMENTS,
        "min_direction_snapshots": MIN_DIRECTION_SNAPSHOTS,
        "direction_accuracy_target": DIRECTION_ACCURACY_TARGET,
        "direction_research_status": research_status,
        "direction_goal_reached": reached,
        "direction_goal_first_pass": first_pass,
        "direction_goal_scope": "legacy_opposite_direction_accuracy",
        "entry_goal": {
            "target_net_win_rate_4h": 0.55,
            "status": "prospective_entry_policy_unvalidated",
            "historical_entry_replay": "score_entry_signals_walkforward.json",
        },
        "prospective_journal": journal_path.name,
        "long_revalidation": long_revalidation,
        "bithumb_shadow_long": shadow_research,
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
