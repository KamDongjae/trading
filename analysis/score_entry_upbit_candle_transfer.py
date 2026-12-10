"""Test an Upbit 4h candidate from local candles, then score the separately logged signals."""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from score_entry_context import FEE, SLIP, entry_returns
from score_entry_net_policy_audit import ROOT, STATES, TARGET, criterion_table, kst_now, performance, score_bands
from score_entry_signals import HORIZON, QUOTE_TOLERANCE, read_market, replay_entries
from simulation_review import write_json
from upbit_entry_exit_quotes import recover_cached_exits

OUT = ROOT / "results/score_entry_upbit_candle_transfer.json"
PAIR_CACHE = ROOT / "results/.cache/upbit_candle_transfer_pairs"
PAIR_ENDPOINT = "https://api.upbit.com/v1/candles/minutes/60"
LOG_START = pd.Timestamp("2026-11-24 17:42:24")
WINDOWS = (
    ("2025-10-01", "2026-02-01"),
    ("2026-02-01", "2026-06-01"),
    ("2026-06-01", "2026-11-24"),
)
FEATURES = (
    "ret1", "ret4", "ret24", "ret72", "atr_pct", "volume_ratio", "rsi",
    "ema_gap", "ema_trend", "market_ret1", "market_ret4", "market_ret24",
    "market_atr", "market_bias", "relative_ret4",
) + tuple(f"state_{s}" for s in STATES)


def candles(path):
    raw = pd.read_csv(path, usecols=["ts_kst", "open", "high", "low", "close", "volume"],
                      parse_dates=["ts_kst"])
    return candle_features(raw, path.stem.split("_")[1])


def candle_features(rows, ticker):
    raw = rows.drop_duplicates("ts_kst").set_index("ts_kst").sort_index().asfreq("1h")
    raw.index = raw.index + pd.Timedelta(hours=1)
    raw.index.name = "timestamp"
    close = raw.close
    e20, e60, e120 = [close.ewm(span=hours, min_periods=hours, adjust=False).mean() for hours in (20, 60, 120)]
    delta = close.diff()
    strength = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    weakness = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    previous = close.shift()
    true_range = pd.concat([raw.high - raw.low, (raw.high - previous).abs(), (raw.low - previous).abs()], axis=1).max(axis=1)
    data = pd.DataFrame({
        **{f"ret{h}": close.pct_change(h, fill_method=None) * 100 for h in (1, 4, 24, 72)},
        "atr_pct": 100 * true_range.rolling(14).mean() / close,
        "volume_ratio": raw.volume / raw.volume.shift().rolling(24).median(),
        "rsi": 100 * strength / (strength + weakness).replace(0, np.nan),
        "ema_gap": 100 * (close / e20 - 1), "ema_trend": 100 * (e20 / e60 - 1),
        "bull": close.gt(e20) & e20.gt(e60) & e60.gt(e120),
        "bear": close.lt(e20) & e20.lt(e60) & e60.lt(e120),
        "entry_price": raw.open.shift(-1), "exit_price": raw.open.shift(-5),
    }, index=raw.index)
    usable = close.gt(0) & raw.volume.gt(0) & e120.notna()
    data = data.loc[usable].copy()
    data["ticker"] = ticker
    return data.reset_index()


def panel():
    data = pd.concat([candles(p) for p in sorted((ROOT / "history").glob("upbit_*_1h.csv"))], ignore_index=True)
    groups = data.groupby("timestamp")
    averages = groups[["ret1", "ret4", "ret24"]].median().add_prefix("market_")
    averages["market_atr"] = groups.atr_pct.mean()
    counts = groups[["bull", "bear"]].sum()
    averages["market_bias"] = (counts.bull - counts.bear) / (counts.bull + counts.bear).replace(0, np.nan)
    trend = averages.market_bias
    state = pd.Series("range", index=averages.index).mask(trend.ge(.15), "up").mask(trend.le(-.15), "down")
    hot = averages.market_atr.ge(2.0)
    state = state.mask(hot, "unknown").mask(hot & averages.market_ret1.gt(0), "surge").mask(hot & averages.market_ret1.lt(0), "crash")
    averages["market_regime"] = state.where(groups.size().ge(10), "unknown")
    data = data.join(averages, on="timestamp").sort_values("timestamp").reset_index(drop=True)
    data["relative_ret4"] = data.ret4 - data.market_ret4
    for name in STATES:
        data[f"state_{name}"] = data.market_regime.eq(name).astype(int)
    data[list(FEATURES)] = data[list(FEATURES)].replace([np.inf, -np.inf], np.nan)
    data["complete_at"] = data.timestamp + HORIZON
    for name in ("LONG", "SHORT"):
        _, data[f"net_{name.lower()}"] = entry_returns(
            pd.Series(name, index=data.index), data.entry_price, data.exit_price,
        )
    data["outcome"] = np.select([data.net_long.gt(0), data.net_short.gt(0)], [2, 0], default=1)
    return data


def fit_before(data, start):
    calibration_start = start - pd.Timedelta(days=90)
    labeled = data.loc[data.net_long.notna() & data.net_short.notna()]
    training = labeled.loc[labeled.complete_at.lt(calibration_start)]
    calibration = labeled.loc[labeled.timestamp.ge(calibration_start) & labeled.complete_at.lt(start)]
    model = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=15, min_samples_leaf=220,
                                           l2_regularization=1.0, early_stopping=False, random_state=41)
    model.fit(training[list(FEATURES)], training.outcome)
    assert set(model.classes_) == {0, 1, 2}
    forecast = score(model, calibration)
    rules = criterion_table(forecast, require_expected_profit=False)
    summary = {"training_n": len(training), "calibration_n": len(calibration),
               "last_training_outcome": training.complete_at.max().isoformat(),
               "last_calibration_outcome": calibration.complete_at.max().isoformat(), "regime_rules": rules}
    return model, rules, summary


def score(model, data, logged_direction=False):
    proba = pd.DataFrame(model.predict_proba(data[list(FEATURES)]), columns=model.classes_, index=data.index)
    long = data.verdict.eq("LONG") if logged_direction else proba[2].ge(proba[0])
    return data.assign(
        probability=proba[2].where(long, proba[0]),
        logged_net=data.logged_net if logged_direction else data.net_long.where(long, data.net_short),
    )


def select(data, rules, cooldown=False):
    minimum = data.market_regime.map({name: value["cut"] for name, value in rules.items()})
    proposed = data.loc[data.probability.ge(minimum)]
    if not cooldown:
        return proposed
    next_time, kept = {}, []
    for row in proposed.itertuples():
        if row.ticker not in next_time or row.timestamp >= next_time[row.ticker]:
            kept.append(row.Index)
            next_time[row.ticker] = row.timestamp + pd.Timedelta(hours=6)
    return proposed.loc[kept]


def official_pair_candles(ticker, before):
    address = f"KRW-{ticker}"
    label = hashlib.sha256(f"{address}/{before.isoformat()}".encode()).hexdigest()[:24]
    cache = PAIR_CACHE / f"{label}.json"
    if cache.is_file():
        quotes = json.loads(cache.read_text(encoding="utf-8"))
    else:
        quotes, until = [], before
        for _ in range(2):
            response = requests.get(
                PAIR_ENDPOINT, params={"market": address, "to": until.tz_localize("Asia/Seoul").isoformat(), "count": 200},
                timeout=8,
            )
            response.raise_for_status()
            batch = response.json()
            if not isinstance(batch, list) or any(row.get("market") != address for row in batch):
                raise ValueError("Official candle response does not match the requested market")
            if not batch:
                break
            quotes.extend(batch)
            until = min(pd.Timestamp(row["candle_date_time_kst"]) for row in batch)
        PAIR_CACHE.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(quotes), encoding="utf-8")
        temporary.replace(cache)
    raw = pd.DataFrame(
        ({"ts_kst": pd.Timestamp(row["candle_date_time_kst"]), "open": float(row["opening_price"]),
          "high": float(row["high_price"]), "low": float(row["low_price"]), "close": float(row["trade_price"]),
          "volume": float(row["candle_acc_trade_volume"])}
         for row in quotes if row.get("market") == address and pd.Timestamp(row["candle_date_time_kst"]) < before),
        columns=["ts_kst", "open", "high", "low", "close", "volume"],
    )
    return raw


def carry_official_features(reference, joined):
    market_cols = ["market_ret1", "market_ret4", "market_ret24", "market_atr", "market_bias",
                   "market_regime", *(f"state_{name}" for name in STATES)]
    market = reference.drop_duplicates("timestamp").set_index("timestamp")[market_cols]
    notes = []
    for row in joined.loc[joined.feature_at.isna()].itertuples(index=True):
        cap = row.timestamp.floor("h")
        try:
            raw = official_pair_candles(row.ticker, cap)
            eligible = candle_features(raw, row.ticker) if len(raw) else pd.DataFrame()
            last = eligible.timestamp.max() if not eligible.empty else pd.NaT
            if not eligible.empty:
                eligible = eligible.loc[eligible.timestamp.between(row.timestamp - pd.Timedelta(hours=1), row.timestamp)]
            if eligible.empty or eligible.timestamp.max() not in market.index:
                notes.append({"ticker": row.ticker, "at": row.timestamp.isoformat(), "status": "no_matching_completed_features",
                              "raw_candles": len(raw),
                              "last_completed_feature_at": last.isoformat() if pd.notna(last) else None})
                continue
            coin = eligible.iloc[-1]
            state = market.loc[coin.timestamp]
            combined = pd.concat([coin, state])
            combined["relative_ret4"] = coin.ret4 - state.market_ret4
            values = combined.loc[list(FEATURES)].astype(float).replace([np.inf, -np.inf], np.nan)
            joined.loc[row.Index, list(FEATURES)] = values.to_numpy()
            joined.at[row.Index, "market_regime"] = state.market_regime
            joined.at[row.Index, "feature_at"] = coin.timestamp
            notes.append({"ticker": row.ticker, "at": row.timestamp.isoformat(), "status": "official_pair_features",
                          "candle_at": coin.timestamp.isoformat(), "raw_candles": len(raw)})
        except (requests.RequestException, ValueError, KeyError) as error:
            note = {"ticker": row.ticker, "at": row.timestamp.isoformat(), "status": type(error).__name__}
            if isinstance(error, requests.HTTPError) and error.response is not None:
                note["http_status"] = error.response.status_code
            notes.append(note)
    return notes


def logged_test(data, model, rules, now, official_pairs):
    quotes = read_market("upbit", now)
    _, matched = replay_entries(quotes, now)
    matured = matched.loc[matched.timestamp.le(now - HORIZON - QUOTE_TOLERANCE - pd.Timedelta(minutes=15))]
    recovered, notes = recover_cached_exits(matured, now, ROOT / "results")
    usable = recovered.dropna(subset=["net_pct"]).copy()
    usable["logged_net"] = usable.net_pct
    usable["incumbent_score"] = usable.strength
    usable = usable[["timestamp", "ticker", "verdict", "logged_net", "incumbent_score"]]
    predictors = data[["timestamp", "ticker", "market_regime", *FEATURES]].rename(columns={"timestamp": "feature_at"})
    joined = pd.merge_asof(usable.sort_values("timestamp"), predictors.sort_values("feature_at"),
                           left_on="timestamp", right_on="feature_at", by="ticker", direction="backward",
                           tolerance=pd.Timedelta(hours=1))
    pair_history = carry_official_features(data, joined) if official_pairs else []
    joined = joined.dropna(subset=["feature_at"])
    assert joined.feature_at.le(joined.timestamp).all()
    scored = score(model, joined, logged_direction=True) if len(joined) else joined.assign(probability=np.nan)
    chosen = select(scored, rules)
    scored = scored.assign(
        regime_cut=scored.market_regime.map({name: value["cut"] for name, value in rules.items()})
    )
    return {"settled_logged_signals": len(usable), "with_available_historical_features": len(joined),
            "logged_reference": performance(scored.logged_net), "chosen": performance(chosen.logged_net),
            "score_order": score_bands(scored), "official_recovery": notes, "official_pair_history": pair_history,
            "selected": [{"at": row.timestamp.isoformat(), "ticker": row.ticker,
                          "probability": float(row.probability), "net_pct": float(row.logged_net)}
                         for row in chosen.itertuples()],
            "scored_logged_signals": [
                {"at": row.timestamp.isoformat(), "feature_at": row.feature_at.isoformat(), "ticker": row.ticker,
                 "side": row.verdict, "regime_proxy": row.market_regime, "probability": float(row.probability),
                 "regime_cut": float(row.regime_cut), "accepted": row.Index in chosen.index, "net_pct": float(row.logged_net)}
                for row in scored.itertuples()
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    parser.add_argument("--official-pair-history", action="store_true")
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    data = panel()
    print("Candle features",len(data),"rows",data.ticker.nunique(),"tickers",flush=True)
    historical = {}
    with threadpool_limits(limits=4):
        for a, b in WINDOWS:
            start, end = pd.Timestamp(a), pd.Timestamp(b)
            model, rules, metadata = fit_before(data, start)
            test = data.loc[data.timestamp.ge(start) & data.complete_at.lt(end) & data.net_long.notna()]
            scored = score(model, test)
            selected = select(scored, rules, cooldown=True)
            historical[a] = {
                **metadata, "test_exclusive_end": b, "eligible_rows": len(test), "selected": performance(selected.logged_net),
                "by_regime": {state: performance(group.logged_net) for state, group in selected.groupby("market_regime")},
            }
            print(a, historical[a]["selected"],flush=True)
        model, rules, metadata = fit_before(data, LOG_START)
        transfer = logged_test(data, model, rules, now, args.official_pair_history)
    report = {"observed_at_kst": now.isoformat(), "target": TARGET, "fee_per_side": FEE, "slippage_per_side": SLIP,
              "candle_proxy": "Closed 1h features only; entry at following candle open and 4h price outcome. Historical states use the available KRW coin set and 1h market motion as a proxy for observed 30m regime motion. The candle policies are not logged verdicts.",
              "historical_qualification": historical, "transfer_fit": metadata, "actual_logged_transfer": transfer}
    output = OUT.with_stem(OUT.stem + "_official") if args.official_pair_history else OUT
    write_json(output, report)
    print("Logged Upbit transfer", transfer["settled_logged_signals"], transfer["with_available_historical_features"],
          transfer["logged_reference"], transfer["chosen"],flush=True)


if __name__ == "__main__":
    main()
