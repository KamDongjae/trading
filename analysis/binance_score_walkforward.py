"""Compare collector rankings on chronological, common candidate sets."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from score_entry_context import five_regimes, new_entry_signals

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))  # [2026-12-30] data_paths: C:+D:\trading_data 둘 다 찾기
from data_paths import big_glob, big_path  # noqa: E402
FEATURES = "long_score short_score atr_pct vol_z cvd_1h rsi rsi_delta bb_percent ls_ratio oi_change_pct funding chg_30m_pct ema_gap trend".split()
REPLACEMENT_FEATURES = [name for name in FEATURES if name not in ("long_score", "short_score")]
PAST_RETURN_HOURS = (1, 4, 24)
PAST_RETURN_FEATURES = [f"past_{hours}h" for hours in PAST_RETURN_HOURS]
COSTS = (0.30, 0.45, 0.50)


def load_data(as_of, exchange="binance", include_pending=False, include_past_returns=False,
              return_quote_stream=False):
    columns = set(FEATURES) - {"ema_gap", "trend"}
    columns.update("timestamp ticker interval ema20 ema60 verdict exp4 regime".split())
    pattern, price_column = {
        "binance": ("market_data_log_binance_??????.csv", "price_usd"),
        "bithumb": ("market_data_log_v3_????????_????????.csv", "price_krw"),
        "upbit": ("claude_view/upbit_market_log_??????.csv", "price"),
    }[exchange]
    aliases = {"cvd_diff": "cvd_1h", "chg_30m": "chg_30m_pct"} if exchange == "upbit" else {}
    fields = columns | {price_column} | aliases.keys()
    paths = big_glob(pattern, ROOT)
    market = pd.concat([pd.read_csv(p, usecols=lambda col: col in fields, low_memory=False) for p in paths])
    market = market.rename(columns={source: dest for source, dest in aliases.items() if dest not in market})
    market["quote_price"] = market[price_column]
    if "interval" in market:
        market = market[market.interval.eq("1h")]
    market = market[market.quote_price.gt(0)].copy()
    for column in columns - set(market):
        market[column] = np.nan
    market.timestamp = pd.to_datetime(market.timestamp)
    if as_of is not None:
        market = market[market.timestamp.le(as_of)]
    if market.empty:
        raise ValueError("No market snapshots before --as-of")
    market = market.sort_values("timestamp").drop_duplicates(
        ["timestamp", "ticker"], keep="last"
    ).reset_index(drop=True)
    market["logged_entry_signal"] = new_entry_signals(market)
    market["market_regime"] = five_regimes(market)
    stamps = market.timestamp.drop_duplicates()
    stamps = stamps[~stamps.dt.floor("h").duplicated()]
    selected = market.timestamp.isin(stamps)
    if not include_pending:
        selected &= market.timestamp.le(market.timestamp.max() - pd.Timedelta(hours=4, minutes=7))
    data = market[selected].copy()
    quotes = market[["timestamp", "ticker", "quote_price"]].rename(columns={"timestamp": "quote_time"})
    if include_past_returns:
        for hours, feature in zip(PAST_RETURN_HOURS, PAST_RETURN_FEATURES, strict=True):
            target = data[["timestamp", "ticker"]].assign(
                target=data.timestamp - pd.Timedelta(hours=hours)
            )
            past = pd.merge_asof(target, quotes, left_on="target", right_on="quote_time",
                                 by="ticker", direction="backward", tolerance=pd.Timedelta(minutes=20))
            data[feature] = 100 * (data.quote_price.to_numpy() / past.quote_price.to_numpy() - 1)
    for minutes in (30, 60, 90, 120, 150, 180, 210, 240):
        target = data[["timestamp", "ticker"]].assign(
            target=data.timestamp + pd.Timedelta(minutes=minutes)
        )
        match = pd.merge_asof(target, quotes, left_on="target", right_on="quote_time",
                              by="ticker", direction="nearest", tolerance=pd.Timedelta(minutes=7))
        data[f"r{minutes}"] = 100 * (match.quote_price.to_numpy() / data.quote_price.to_numpy() - 1)
        if minutes == 240:
            data["exit"] = match.quote_time.to_numpy()
    path_returns = data[[f"r{m}" for m in range(30, 241, 30)]]
    data["short_mae"] = path_returns.max(axis=1, skipna=False).clip(lower=0)
    data["ema_gap"] = 100 * (data.quote_price / data.ema20 - 1)
    data["trend"] = 100 * (data.ema20 / data.ema60 - 1)
    valid_atr = data.atr_pct.where(data.atr_pct.gt(0))
    data["ema_raw"] = -data.ema_gap / valid_atr
    for floor, name in ((0.20, "ema_020"), (0.50, "ema_050")):
        data[name] = -data.ema_gap / valid_atr.clip(lower=floor)
    data["v3_short"] = -data.exp4
    diagnostics = big_glob("binance_score_diagnostics_??????.csv", ROOT)
    diagnostics += big_glob("binance_score_diagnostics_v2_??????.csv", ROOT)
    data["exp4_krw"] = np.nan
    if diagnostics and exchange == "binance":
        krw = pd.concat([pd.read_csv(p, usecols=["timestamp", "ticker", "exp4_krw"])
                         for p in diagnostics])
        krw.timestamp = pd.to_datetime(krw.timestamp)
        krw = krw.drop_duplicates(["timestamp", "ticker"], keep="last")
        data = data.drop(columns="exp4_krw").merge(krw, on=["timestamp", "ticker"], how="left")
    data = data.replace([np.inf, -np.inf], np.nan)
    if return_quote_stream:
        return data, quotes.assign(
            verdict=market.verdict, logged_entry_signal=market.logged_entry_signal,
            market_regime=market.market_regime,
        )
    return data


def compare(label, data, scores, side):
    data = data.dropna(subset=scores).copy()
    if data.empty:
        print(f"  {label}: no common candidates")
        return
    data["return"] = side * data.r240
    groups = data.groupby("timestamp")["return"]
    observations = groups.agg(["size", "count"])
    print(f"  {label}: candidates={len(data)}, sessions={len(observations)}, "
          f"multi={(observations['size'] >= 2).sum()}, unmatched={data['return'].isna().mean():.1%}")
    for score in scores:
        paired = data.dropna(subset=["return"])
        ranks = paired.groupby("timestamp")[[score, "return"]].rank()
        correlations = [g[score].corr(g["return"]) for _, g in ranks.groupby(paired.timestamp)
                        if g[score].nunique() > 1 and g["return"].nunique() > 1]
        ic = np.mean(correlations) if correlations else np.nan
        selected = data.sort_values([score, "ticker"], ascending=[False, True])
        values = []
        mae_top1 = mae_top5 = np.nan
        for k in (1, 3, 5):
            eligible = observations.index[(observations["size"] >= k)
                                          & observations["size"].eq(observations["count"])]
            top = selected[selected.timestamp.isin(eligible)].groupby("timestamp").head(k)
            basket = top.groupby("timestamp")["return"].mean()
            net = "/".join(f"{basket.mean() - cost:+.2f}" for cost in COSTS)
            values.append(f"T{k}={net} (n={len(basket)})")
            if k == 1 and side == -1:
                mae_top1 = top.short_mae.mean()
            if k == 5:
                tail = basket.quantile(.1) - COSTS[0]
                if side == -1:
                    mae_top5 = top.short_mae.mean()
        risk = f" MAE30m T1/T5={mae_top1:.2f}/{mae_top5:.2f}" if side == -1 else ""
        print(f"    {score:>12} IC={ic:+.3f} {' '.join(values)} P10={tail:+.2f}{risk}")


def report_score_bands(sample, scores, side):
    # Keep the existing score scale. Put replacement scores on a within-snapshot
    # percentile scale so the bands have a consistent interpretation across folds.
    baseline, *replacements = scores
    bands_data = sample[["timestamp", "r240", *scores]].copy()
    bands_data[replacements] = 100 * bands_data.groupby("timestamp")[replacements].rank(pct=True)
    bands_data = bands_data.dropna(subset=["r240", *scores])
    bands_data["outcome"] = side * bands_data.r240
    for score in [baseline, *replacements]:
        band = (bands_data[score].clip(0, 99.999) // 10).astype(int)
        stats = bands_data.groupby(band).outcome.agg(["size", "mean", "median"])
        comparisons = stats["mean"].diff()
        adjacent = comparisons[stats.index.to_series().diff().eq(1)]
        rank_corr = stats.index.to_series().corr(stats["mean"], method="spearman") if len(stats) > 1 else np.nan
        delta = stats.at[5, "mean"] - stats.at[3, "mean"] if {3, 5} <= set(stats.index) else np.nan
        print(f"    {score} band Spearman={rank_corr:+.3f} rising={adjacent.gt(0).sum()}/{len(adjacent)}"
              f" 50s-minus-30s={delta:+.2f} pp")
        print("      " + " | ".join(
            f"{index * 10}s n={int(row['size'])} avg={row['mean']:+.2f}% med={row['median']:+.2f}%"
            for index, row in stats.iterrows()
        ))


def replacement_model(nonlinear):
    if not nonlinear:
        return make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=500))
    return HistGradientBoostingRegressor(
        max_iter=60, max_leaf_nodes=7, min_samples_leaf=200, l2_regularization=10,
        early_stopping=False, random_state=0,
    )


def recalibrated_scores(train, sample, label, side):
    """Rank existing score bands by their observed direction return with shrinkage."""
    recent = train[train.timestamp.ge(sample.timestamp.min() - pd.Timedelta(days=14))]
    score = f"{label}_score"
    outcomes = side * recent.r240
    centered = outcomes - outcomes.groupby(recent.timestamp).transform("median")
    band = recent[score].clip(0, 99.999).floordiv(10)
    stats = centered.groupby(band).agg(["sum", "count"])
    # Higher bands can have only a few observations. Shrink toward the same
    # snapshot's median instead of fitting those bands to isolated price moves.
    estimates = stats["sum"] / (stats["count"] + 200)
    return sample[score].clip(0, 99.999).floordiv(10).map(estimates).fillna(0)


def compare_replacement_scores(data, start, end, risk_adjusted, rank_target, normalized=None,
                               recalibrate=False):
    train = data[data.exit.lt(start)]
    sample = data[data.timestamp.between(start, end, inclusive="left")].copy()
    if train.empty or sample.empty:
        return

    # Equal weight per snapshot, so snapshots with more listed coins do not dominate.
    groups = train.groupby("timestamp").r240
    weights = 1 / groups.transform("size")
    relative_return = (train.r240 - groups.transform("median")).clip(-10, 10)
    weights /= weights.mean()
    features = train[REPLACEMENT_FEATURES]
    candidates = sample[REPLACEMENT_FEATURES]
    linear = replacement_model(nonlinear=False)
    linear.fit(features, relative_return, ridge__sample_weight=weights)
    nonlinear = replacement_model(nonlinear=True)
    nonlinear.fit(features, relative_return, sample_weight=weights)
    for label, model in (("new_linear", linear), ("new_nonlinear", nonlinear)):
        sample[label] = model.predict(candidates)

    raw_scores = ["new_linear", "new_nonlinear"]
    if normalized is not None:
        model = Ridge(alpha=500)
        model.fit(normalized.loc[train.index], groups.rank(pct=True) - 0.5, sample_weight=weights)
        sample["market_rank"] = model.predict(normalized.loc[sample.index])
        raw_scores.append("market_rank")
    if rank_target:
        # Predict the realized position within the market, reducing the influence
        # of isolated large returns on how the model orders the rest of the coins.
        target_rank = groups.rank(pct=True) - 0.5
        nonlinear.fit(features, target_rank, sample_weight=weights)
        sample["new_rank"] = nonlinear.predict(candidates)
        raw_scores.append("new_rank")

    print(f"{start:%m-%d} to {end:%m-%d} (exclusive) | train={len(train)}")
    for label, side in (("long", 1), ("short", -1)):
        if side == -1:
            sample[raw_scores] *= -1
        scores = raw_scores.copy()
        if recalibrate:
            sample["recalibrated"] = recalibrated_scores(train, sample, label, side)
            scores.append("recalibrated")
        if risk_adjusted:
            path = train[[f"r{minutes}" for minutes in range(30, 241, 30)]]
            adverse_move = (-side * path).max(axis=1, skipna=False).clip(lower=0)
            utility = (side * train.r240 - 0.25 * adverse_move).dropna()
            if not utility.empty:
                target = (utility - utility.groupby(train.timestamp).transform("median")).clip(-10, 10)
                nonlinear.fit(features.loc[utility.index], target, sample_weight=weights.loc[utility.index])
                sample["new_risk"] = nonlinear.predict(candidates)
                scores.append("new_risk")
        print(f"  {label} score bands (4h direction return)")
        report_score_bands(sample, [f"{label}_score", *scores], side)
        compare(f"{label} all", sample, [f"{label}_score", *scores], side)
        if side == -1:
            compare("final SHORT", sample[sample.verdict.eq("SHORT")], ["v3_short", *scores], side)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-11-27")
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--as-of", type=pd.Timestamp, help="Latest allowed KST quote timestamp")
    parser.add_argument("--exchange", choices=("binance", "bithumb", "upbit"), default="binance")
    parser.add_argument("--replacement", action="store_true",
                        help="Compare new scores on the same candidate sets and basket sizes")
    parser.add_argument("--risk-adjusted", action="store_true",
                        help="Also compare direction-specific scores penalizing adverse moves")
    parser.add_argument("--rank-target", action="store_true",
                        help="Also train on the realized cross-sectional return rank")
    parser.add_argument("--market-ranked-inputs", action="store_true",
                        help="Compare within-snapshot ranked indicators against realized return rank")
    parser.add_argument("--recalibrate", action="store_true",
                        help="Compare score bands reordered by recent realized returns")
    args = parser.parse_args()
    if args.days <= 0:
        parser.error("--days must be positive")
    data = load_data(args.as_of, args.exchange)
    if data.empty:
        parser.error("No mature four-hour observations")
    print(f"{data.timestamp.min()} to {data.timestamp.max()} | {len(data)} observations")
    print("Net return costs: 0.30 / 0.45 / 0.50 percentage points. MAE uses 30-minute marks.")
    normalized = None
    if args.market_ranked_inputs:
        sys.path.insert(0, str(ROOT))
        from collector_score_features import make_features
        normalized = make_features(data)
    for start in pd.date_range(args.start, data.timestamp.max(), freq=f"{args.days}D"):
        end = start + pd.Timedelta(days=args.days)
        if args.replacement or args.risk_adjusted or args.rank_target or args.market_ranked_inputs or args.recalibrate:
            compare_replacement_scores(data, start, end, args.risk_adjusted, args.rank_target,
                                       normalized, args.recalibrate)
            continue
        train = data[data.exit.lt(start)]
        sample = data[data.timestamp.between(start, end, inclusive="left")].copy()
        print(f"{start:%m-%d} to {end:%m-%d} (exclusive)")
        longs = sample[sample.long_score.ge(50)]
        compare("long", longs, ["long_score", "ema_raw", "ema_020", "ema_050", "exp4"], 1)
        compare("long common KRW", longs, ["long_score", "ema_raw", "ema_020", "ema_050", "exp4_krw", "exp4"], 1)
        if not train.empty:
            model = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=500))
            model.fit(train[FEATURES], train.r240.clip(-15, 15))
            sample["ridge_short"] = -model.predict(sample[FEATURES])
            compare("final SHORT", sample[sample.verdict.eq("SHORT")], ["v3_short", "ridge_short"], -1)


if __name__ == "__main__":
    main()
