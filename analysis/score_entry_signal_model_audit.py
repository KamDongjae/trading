"""Chronological 4h validation of a score trained on actual logged entry signals."""
import argparse
import hashlib
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from score_entry_net_policy_audit import (
    BLOCK, EXCHANGES, MIN_CALIBRATION, QUOTE_TOLERANCE, ROOT, STATES, TARGET,
    criterion_table, kst_now, performance, score_bands,
)
from score_entry_regime_audit import read_market, study_signals
from simulation_review import write_json

FIELD_NAMES = (
    "signed_exp4", "logged_expected_net", "score_spread", "signal_score",
    "signed_change", "signed_market_change", "momentum_excess", "atr_pct", "vol_z",
    "rsi_directional", "bb_directional", "ema_gap_directional", "market_atr",
    "side_short",
) + tuple(f"regime_{name}" for name in STATES) + tuple(f"venue_{name}" for name in EXCHANGES)
BUNDLE_PATH = ROOT / "results/.cache/score_entry_signal_binance.joblib"


def prepare(venue, cutoff, *, market=None):
    if market is None:
        market = read_market(venue, cutoff)
    rows = study_signals(market, cutoff).dropna(subset=["net_pct"]).copy()
    rows["complete_at"] = rows.target + QUOTE_TOLERANCE
    rows["logged_net"] = rows.net_pct
    return feature_rows(venue, market, rows)


def feature_rows(venue, market, snapshots):
    observations = market.groupby("timestamp").agg(
        market_change=("chg_30m_pct", "median"), market_atr=("atr_pct", "median"),
    )
    rows = snapshots.join(observations, on="timestamp")
    side = rows.verdict.map({"LONG": 1, "SHORT": -1})
    rows["venue"] = venue
    rows["incumbent_score"] = rows.long_score.where(side.eq(1), rows.short_score)
    rows["signed_exp4"] = side * rows.exp4
    rows["logged_expected_net"] = rows.long_net4.where(side.eq(1), rows.short_net4)
    rows["score_spread"] = side * (rows.long_score - rows.short_score)
    rows["signal_score"] = rows.incumbent_score
    rows["signed_change"] = side * rows.chg_30m_pct
    rows["signed_market_change"] = side * rows.market_change
    rows["momentum_excess"] = rows.signed_change - rows.signed_market_change
    rows["rsi_directional"] = side * (rows.rsi - 50)
    rows["bb_directional"] = side * (rows.bb_percent - 50)
    rows["ema_gap_directional"] = side * 100 * (rows.price / rows.ema20 - 1)
    rows["side_short"] = side.eq(-1).astype(int)
    for name in STATES:
        rows[f"regime_{name}"] = rows.market_regime.eq(name).astype(int)
    for name in EXCHANGES:
        rows[f"venue_{name}"] = int(venue == name)
    names = ["timestamp", "ticker", "market_regime", "verdict", "venue", "incumbent_score", *FIELD_NAMES]
    result = rows[[*names, *(name for name in ("complete_at", "logged_net") if name in rows)]].copy()
    result[list(FIELD_NAMES)] = result[list(FIELD_NAMES)].replace([np.inf, -np.inf], np.nan)
    return result


def fit(training, *, fields=FIELD_NAMES, sample_weight=None):
    fields = list(fields)
    outcome = training.logged_net
    win = outcome.gt(0)
    if len(training) < MIN_CALIBRATION or win.nunique() < 2:
        return None
    transform = lambda estimator: make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(), estimator,
    )
    probability = transform(LogisticRegression(C=.10, max_iter=300))
    estimate = transform(Ridge(alpha=22))
    if sample_weight is None:
        probability.fit(training[fields], win)
        estimate.fit(training[fields], outcome.clip(-12, 12))
    else:
        probability.fit(training[fields], win, logisticregression__sample_weight=sample_weight)
        estimate.fit(training[fields], outcome.clip(-12, 12), ridge__sample_weight=sample_weight)
    return probability, estimate


def predict(fitted, future, *, fields=FIELD_NAMES):
    probability, estimate = fitted
    fields = list(fields)
    return np.column_stack((probability.predict_proba(future[fields])[:, 1], estimate.predict(future[fields])))


def blend(future, pooled, own, own_count, *, fields=FIELD_NAMES):
    base = predict(pooled, future, fields=fields)
    if own is None:
        return base
    weight = own_count / (own_count + 48)
    return (1 - weight) * base + weight * predict(own, future, fields=fields)


def market_stats(frame, flag):
    return {name: performance(group.logged_net) for name, group in frame.loc[flag].groupby("market_regime")}


def policy_index(frame):
    return {
        "actual_signals": pd.Series(True, index=frame.index),
        "fixed_probability": frame.probability.ge(TARGET),
        "fixed_probability_positive_forecast": frame.probability.ge(TARGET) & frame.expected_net.gt(0),
        "adaptive_regime": frame.probability.ge(frame.regime_cut),
    }


def decide(frame, past):
    criteria = criterion_table(past, require_expected_profit=False)
    return frame.market_regime.map({name: config["cut"] for name, config in criteria.items()}), criteria


def evaluate(data, start, as_of):
    history, boundaries = [], []
    included = data.loc[data.timestamp.ge(start)]
    for boundary in pd.date_range(start, as_of, freq=BLOCK):
        training = data.loc[data.complete_at.lt(boundary)]
        block = included.loc[included.timestamp.between(boundary, boundary + BLOCK, inclusive="left")]
        if block.empty:
            continue
        pooled = fit(training)
        if pooled is None:
            continue
        forecast = block.copy()
        forecast["probability"] = np.nan
        forecast["expected_net"] = np.nan
        forecast["venue_training_rows"] = 0
        forecast["pooled_training_rows"] = len(training)
        matured = pd.concat(history) if history else pd.DataFrame(columns=(*forecast.columns, "regime_cut"))
        matured = matured.loc[matured.complete_at.lt(boundary)]
        by_venue = {}
        for venue, sample in forecast.groupby("venue"):
            own = training.loc[training.venue.eq(venue)]
            forecast.loc[sample.index, ["probability", "expected_net"]] = blend(sample, pooled, fit(own), len(own))
            forecast.loc[sample.index, "venue_training_rows"] = len(own)
            cuts, criteria = decide(forecast.loc[sample.index], matured.loc[matured.venue.eq(venue)])
            forecast.loc[sample.index, "regime_cut"] = cuts
            by_venue[venue] = criteria
        forecast["block_start"] = boundary
        history.append(forecast)
        boundaries.append({"start": boundary.isoformat(), "venues": by_venue})
    if not history:
        return {}, boundaries, pd.DataFrame()
    joined = pd.concat(history, ignore_index=True)
    output = {}
    for venue, all_actual in included.groupby("venue"):
        evaluation = joined.loc[joined.venue.eq(venue)]
        if evaluation.empty:
            output[venue] = {"available": len(all_actual), "predicted": 0}
            continue
        result = {"available": len(all_actual), "predicted": len(evaluation), "policies": {}}
        for policy, selected in policy_index(evaluation).items():
            taken = evaluation.loc[selected]
            same_count = []
            blocks = {}
            for left, complete in evaluation.groupby("block_start"):
                chosen = taken.loc[taken.block_start.eq(left)]
                rank = complete.sort_values(["incumbent_score", "timestamp", "ticker"],
                                            ascending=[False, True, True], na_position="last")
                same_count.append(rank.head(len(chosen)))
                if not chosen.empty:
                    blocks[left.isoformat()] = performance(chosen.logged_net)
            without_block = {
                left.isoformat(): performance(taken.loc[taken.block_start.ne(left), "logged_net"])
                for left in sorted(taken.block_start.unique())
            }
            result["policies"][policy] = {
                "total": performance(taken.logged_net), "by_regime": market_stats(evaluation, selected),
                "locked_by_block": blocks, "leave_one_selected_block_out": without_block,
                "incumbent_score_at_same_count_per_block": performance(pd.concat(same_count).logged_net),
                "signal_coverage_pct": 100 * len(taken) / len(evaluation),
            }
        result["score_bands"] = score_bands(evaluation)
        result["score_bands_by_side"] = {v: score_bands(group) for v, group in evaluation.groupby("verdict")}
        output[venue] = result
    return output, boundaries, joined


def freeze_binance_bundle(data, scored, start, now, path):
    boundary = start + ((now - start) // BLOCK) * BLOCK
    past = data.loc[data.complete_at.lt(boundary)]
    own = past.loc[past.venue.eq("binance")]
    pooled = fit(past)
    if pooled is None:
        raise ValueError("Cannot freeze a candidate without both settled outcome classes")
    evidence = scored.loc[scored.venue.eq("binance") & scored.complete_at.lt(boundary)]
    criteria = criterion_table(evidence, require_expected_profit=False)
    provenance = pd.util.hash_pandas_object(
        past[["timestamp", "venue", "complete_at", "logged_net", *FIELD_NAMES]], index=False
    ).to_numpy().tobytes()
    revision = hashlib.sha256(
        Path(__file__).read_bytes() + provenance + repr((boundary, criteria)).encode("utf-8")
    ).hexdigest()
    bundle = {
        "venue": "binance", "block_start": boundary, "expires_at": boundary + BLOCK,
        "frozen_at": kst_now(), "last_known_outcome": past.complete_at.max(),
        "features": FIELD_NAMES, "pooled": pooled, "own": fit(own), "own_count": len(own),
        "criteria": criteria, "revision": revision,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(path)
    return {**{name: bundle[name].isoformat() for name in ("block_start", "expires_at", "frozen_at", "last_known_outcome")},
            "revision": revision}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=pd.Timestamp, default=pd.Timestamp("2026-10-23"))
    parser.add_argument("--as-of", type=pd.Timestamp)
    parser.add_argument("--output", default=ROOT / "results/score_entry_signal_model_audit.json",
                        type=lambda s: ROOT / s)
    parser.add_argument("--freeze-binance", action="store_true")
    args = parser.parse_args()
    if args.freeze_binance and args.as_of is not None:
        parser.error("--freeze-binance needs the current KST clock; omit --as-of")
    now = args.as_of if args.as_of is not None else kst_now()
    with threadpool_limits(limits=4):
        data = []
        for venue in EXCHANGES:
            entries = prepare(venue, now)
            data.append(entries)
            print("Loaded", venue, len(entries), "settled logged entries", flush=True)
        pooled = pd.concat(data, ignore_index=True)
        study, settings, scored = evaluate(pooled, args.start, now)
        bundle = freeze_binance_bundle(pooled, scored, args.start, now, BUNDLE_PATH) if args.freeze_binance else None
    report = {
        "start_kst": args.start.isoformat(), "observed_at_kst": now.isoformat(), "win_rate_target": TARGET,
        "method": "3-day chronological entry-only fit. Cross-venue logistic and Ridge models blend with same-venue models using past signal count. Each block uses only settled outcomes available before its start. The equal-count incumbent score comparison is a retrospective ranking check.",
        "exchanges": study, "criteria_history": settings, "binance_shadow_bundle": bundle,
    }
    write_json(args.output, report)
    for venue, item in study.items():
        print(venue, item["available"], item["predicted"],
              [(k, v["total"], v["signal_coverage_pct"]) for k, v in item.get("policies", {}).items()], flush=True)


if __name__ == "__main__":
    main()
