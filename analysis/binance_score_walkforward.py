"""Compare Binance collector rankings on chronological, common candidate sets."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = "long_score short_score atr_pct vol_z cvd_1h rsi rsi_delta bb_percent ls_ratio oi_change_pct funding chg_30m_pct ema_gap trend".split()
COSTS = (0.30, 0.45, 0.50)


def load_data(as_of):
    columns = set(FEATURES) - {"ema_gap", "trend"}
    columns.update("timestamp ticker interval price_usd ema20 ema60 verdict exp4".split())
    paths = sorted(ROOT.glob("market_data_log_binance_??????.csv"))
    market = pd.concat([pd.read_csv(p, usecols=list(columns), low_memory=False) for p in paths])
    market = market[market.interval.eq("1h") & market.price_usd.gt(0)].copy()
    market.timestamp = pd.to_datetime(market.timestamp)
    if as_of is not None:
        market = market[market.timestamp.le(as_of)]
    if market.empty:
        raise ValueError("No market snapshots before --as-of")
    market = market.sort_values("timestamp").drop_duplicates(["timestamp", "ticker"], keep="last")
    stamps = market.timestamp.drop_duplicates()
    stamps = stamps[~stamps.dt.floor("h").duplicated()]
    mature = market.timestamp.le(market.timestamp.max() - pd.Timedelta(hours=4, minutes=7))
    data = market[mature & market.timestamp.isin(stamps)].copy()
    quotes = market[["timestamp", "ticker", "price_usd"]].rename(
        columns={"timestamp": "quote_time", "price_usd": "quote_price"}
    )
    for minutes in (30, 60, 90, 120, 150, 180, 210, 240):
        target = data[["timestamp", "ticker"]].assign(
            target=data.timestamp + pd.Timedelta(minutes=minutes)
        )
        match = pd.merge_asof(target, quotes, left_on="target", right_on="quote_time",
                              by="ticker", direction="nearest", tolerance=pd.Timedelta(minutes=7))
        data[f"r{minutes}"] = 100 * (match.quote_price.to_numpy() / data.price_usd.to_numpy() - 1)
        if minutes == 240:
            data["exit"] = match.quote_time.to_numpy()
    path_returns = data[[f"r{m}" for m in range(30, 241, 30)]]
    data["short_mae"] = path_returns.max(axis=1, skipna=False).clip(lower=0)
    data["ema_gap"] = 100 * (data.price_usd / data.ema20 - 1)
    data["trend"] = 100 * (data.ema20 / data.ema60 - 1)
    valid_atr = data.atr_pct.where(data.atr_pct.gt(0))
    data["ema_raw"] = -data.ema_gap / valid_atr
    for floor, name in ((0.20, "ema_020"), (0.50, "ema_050")):
        data[name] = -data.ema_gap / valid_atr.clip(lower=floor)
    data["v3_short"] = -data.exp4
    diagnostics = sorted(ROOT.glob("binance_score_diagnostics_??????.csv"))
    diagnostics += sorted(ROOT.glob("binance_score_diagnostics_v2_??????.csv"))
    data["exp4_krw"] = np.nan
    if diagnostics:
        krw = pd.concat([pd.read_csv(p, usecols=["timestamp", "ticker", "exp4_krw"])
                         for p in diagnostics])
        krw.timestamp = pd.to_datetime(krw.timestamp)
        krw = krw.drop_duplicates(["timestamp", "ticker"], keep="last")
        data = data.drop(columns="exp4_krw").merge(krw, on=["timestamp", "ticker"], how="left")
    return data.replace([np.inf, -np.inf], np.nan)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-11-27")
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--as-of", type=pd.Timestamp, help="Latest allowed KST quote timestamp")
    args = parser.parse_args()
    if args.days <= 0:
        parser.error("--days must be positive")
    data = load_data(args.as_of)
    if data.empty:
        parser.error("No mature four-hour observations")
    print(f"{data.timestamp.min()} to {data.timestamp.max()} | {len(data)} observations")
    print("Net return costs: 0.30 / 0.45 / 0.50 percentage points. MAE uses 30-minute marks.")
    for start in pd.date_range(args.start, data.timestamp.max(), freq=f"{args.days}D"):
        end = start + pd.Timedelta(days=args.days)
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
