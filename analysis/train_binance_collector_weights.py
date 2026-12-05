"""Learn and validate relative 4-hour ranking weights from Binance Collector logs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from binance_score_walkforward import ROOT, load_data

FEATURES = (
    "atr_pct", "vol_z", "flow", "rsi", "rsi_delta", "bb_percent", "ls_ratio",
    "oi_change_pct", "funding", "chg_30m_pct", "ema_gap", "trend", "oi_price", "vol_price",
)
COST = 0.30
ALPHA = 500


def make_features(data):
    indicators = data.assign(
        flow=np.sign(data.cvd_1h) * np.log1p(data.cvd_1h.abs()),
        oi_price=data.oi_change_pct * data.chg_30m_pct,
        vol_price=data.vol_z * data.chg_30m_pct,
    )
    return indicators.groupby("timestamp")[list(FEATURES)].rank(pct=True).fillna(.5) - .5


def fit(features, realized):
    groups = realized.groupby("timestamp").r240
    target = (realized.r240 - groups.transform("median")).clip(-10, 10)
    weights = 1 / groups.transform("size")
    return Ridge(alpha=ALPHA).fit(features.loc[realized.index], target,
                                 sample_weight=weights / weights.mean())


def measure(data, side, baseline):
    data = data.dropna(subset=[baseline, "prediction"]).copy()
    data["new_score"] = 100 * (side * data.prediction).groupby(data.timestamp).rank(pct=True)
    data["outcome"] = side * data.r240
    paired = data.dropna(subset=["outcome"])
    score_columns = [baseline, "new_score"]
    ranks = paired.groupby("timestamp")[score_columns + ["outcome"]].rank()
    results = {}
    baskets = {}
    for score in score_columns:
        correlations = [
            group[score].corr(group.outcome)
            for _, group in ranks.groupby(paired.timestamp)
            if group[score].nunique() > 1 and group.outcome.nunique() > 1
        ]
        results[score] = {"ic": round(float(np.mean(correlations)), 4) if correlations else None}
        ordered = data.sort_values([score, "ticker"], ascending=[False, True])
        baskets[score] = {
            k: ordered.groupby("timestamp").head(k).groupby("timestamp").outcome.agg(["count", "mean"])
            for k in (1, 5)
        }
    for k in (1, 5):
        eligible = [
            basket[k].index[basket[k]["count"].eq(k)]
            for basket in baskets.values()
        ]
        common = eligible[0].intersection(eligible[1])
        for score in score_columns:
            net = baskets[score][k].loc[common, "mean"] - COST
            results[score][f"top{k}_sessions"] = len(net)
            results[score][f"top{k}_net_pct"] = round(float(net.mean()), 4) if len(net) else None
            if k == 5:
                results[score]["top5_p10_pct"] = round(float(net.quantile(.1)), 4) if len(net) else None
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-11-27", type=pd.Timestamp)
    parser.add_argument("--as-of", type=pd.Timestamp)
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "binance_collector_weights.json")
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days must be at least 1")
    data = load_data(args.as_of)
    if data.empty:
        parser.error("No mature Collector observations")
    features = make_features(data)
    evaluated = []
    folds = []
    for start in pd.date_range(args.start, data.timestamp.max(), freq=f"{args.days}D"):
        end = start + pd.Timedelta(days=args.days)
        training = data[data.exit.lt(start)]
        test = data[data.timestamp.between(start, end, inclusive="left")].copy()
        if training.empty or test.empty:
            continue
        model = fit(features, training)
        test["prediction"] = model.predict(features.loc[test.index])
        evaluated.append(test)
        folds.append({"start_kst": str(start), "end_exclusive_kst": str(end),
                      "train_rows": len(training), "test_rows": len(test),
                      "long_50": measure(test[test.long_score.ge(50)], 1, "long_score"),
                      "short_all": measure(test, -1, "short_score")})
    if not evaluated:
        parser.error("No evaluation folds with prior, realized training data")
    holdout = pd.concat(evaluated)
    training = data.dropna(subset=["r240", "exit"])
    model = fit(features, training)
    summary = {
        "source": "Binance Data Collector monthly live CSVs, 1h indicators, first snapshot each hour",
        "target": "4h return minus same-snapshot median, clipped to ±10 percentage points",
        "feature_transform": "within-snapshot percentile minus 0.5; missing is 0",
        "round_trip_cost_pct": COST,
        "ridge_alpha": ALPHA,
        "training": {"rows": len(training), "snapshots": training.timestamp.nunique(),
                     "first_entry_kst": str(training.timestamp.min()),
                     "last_realized_exit_kst": str(training.exit.max()),
                     "data_cutoff_kst": str(args.as_of) if args.as_of is not None else None},
        "weights": dict(zip(FEATURES, model.coef_.tolist())),
        "intercept": float(model.intercept_),
        "evaluation": {
            "snapshots": holdout.timestamp.nunique(),
            "long_50": measure(holdout[holdout.long_score.ge(50)], 1, "long_score"),
            "short_all": measure(holdout, -1, "short_score"),
            "folds": folds,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({k: v for k, v in summary["evaluation"].items() if k != "folds"}, indent=2))
    print(f"Trained on {len(training):,} rows; wrote {args.output}")


if __name__ == "__main__":
    main()
