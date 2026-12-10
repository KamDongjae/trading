"""Test a 4h score and five-state admission cuts on archived Binance USD forecasts."""
import argparse
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from score_entry_context import FEE, SLIP, entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, ROOT, STATES, TARGET, observed_target, score_win_order
from score_entry_policy_stability_audit import supported_cut, target_hit
from simulation_review import write_json

import binance_backtest14 as v3

OUTPUT = ROOT / "results/score_entry_binance_archive_4h.json"
CACHE = ROOT / "results/.cache"
ARCHIVES = {year: CACHE / f"trend-efficiency-{year}-{'archive' if year == 2023 else 'training'}"
            for year in (2021, 2022, 2023)}
FORECASTS = {year: path / f"v3-predictions-{year}.pkl" for year, path in ARCHIVES.items()}
FORECASTS[2024] = ROOT / "results/independent-validation/.cache-2024-full-year/binance_v3_preds_2024.pkl"
FORECASTS[2025] = ROOT / "results/independent-validation/.cache/binance_v3_preds_1-300_v2.pkl"
FIELDS = ("edge", "direction_prior", "atr_pct", "signed_r4", "signed_r24", "signed_market4", "signed_market24",
          "signed_rsi", "side_short", *(f"state_{s}" for s in STATES))
CONTEXT = ["block_start", "market_regime", "verdict"]
COOLDOWN = pd.Timedelta(hours=6)


def history(year, ticker, *, ranges=False):
    if year >= 2024:
        path = ROOT / "history_binance" / f"binance_{ticker}_1h.csv"
        fields = ["ts_kst", "open", "close", "volume"] + (["high", "low"] if ranges else [])
        bars = pd.read_csv(path, usecols=fields, parse_dates=["ts_kst"])
        bars = bars.set_index("ts_kst")
    else:
        dirs = {2021: (ARCHIVES[2021], ARCHIVES[2022]), 2022: (ARCHIVES[2022], ARCHIVES[2023]),
                2023: (ARCHIVES[2023],)}[year]
        bars = pd.concat([pd.read_pickle(path / f"{ticker}.pkl")["frame"] for path in dirs])
    bars = bars.sort_index().loc[:pd.Timestamp(f"{year}-12-31 23:00")]
    return bars.loc[~bars.index.duplicated(keep="last")]


def candle_readback(bars, times):
    # A missing bar must never become a valid entry, exit or 1h market move.
    bars = bars.asfreq("1h")
    valid = bars.volume.gt(0) & bars.open.gt(0) & bars.close.gt(0)
    close = bars.close.where(valid)
    ema20, ema60, ema120 = (close.ewm(span=n, adjust=False).mean() for n in (20, 60, 120))
    bollinger = 50 + 25 * (close - close.rolling(20).mean()) / close.rolling(20).std().replace(0, np.nan)
    clean_horizon = valid.rolling(4).sum().shift(-4).eq(4)
    return pd.DataFrame({
        "quote_close": close, "bollinger_pct": bollinger,
        "bull": (close > ema20) & (ema20 > ema60) & (ema60 > ema120),
        "bear": (close < ema20) & (ema20 < ema60) & (ema60 < ema120),
        "move1": 100 * close.pct_change(fill_method=None), "r4": 100 * close.pct_change(4, fill_method=None),
        "fill_price": bars.open.shift(-1).where(clean_horizon), "exit_price": close.shift(-4).where(clean_horizon),
    }).reindex(times.rename("ts"))


def market_states(rows):
    with_quote = rows.loc[rows.price_matches]
    groups = with_quote.groupby("ts").agg(bull=("bull", "sum"), bear=("bear", "sum"),
                                         atr=("atr_pct", "mean"), median1=("move1", "median"), market_r4=("r4", "mean"))
    bias = (groups.bull - groups.bear) / (groups.bull + groups.bear).replace(0, np.nan)
    labels = pd.Series("range", index=groups.index).mask(bias.ge(.15), "up").mask(bias.le(-.15), "down")
    rapid = groups.atr.ge(2)
    labels = labels.mask(rapid, "unknown").mask(rapid & groups.median1.gt(0), "surge")
    labels = labels.mask(rapid & groups.median1.lt(0), "crash")
    return groups.assign(market_regime=labels)


def archive_panel(year, *, forecast_path=None, readback=candle_readback):
    forecasts = pd.read_pickle(FORECASTS[year] if forecast_path is None else forecast_path)
    forecasts = forecasts.loc[forecasts.ts.dt.year.eq(year)].copy()
    quotes = []
    for ticker, group in forecasts.groupby("ticker", sort=False):
        tape = readback(history(year, ticker), pd.DatetimeIndex(group.ts))
        quotes.append(tape.assign(ticker=ticker).reset_index())
    rows = forecasts.merge(pd.concat(quotes, ignore_index=True), on=["ts", "ticker"], validate="one_to_one")
    rows["price_matches"] = np.isclose(rows.p, rows.quote_close, rtol=2e-6, atol=0)
    states = market_states(rows)
    rows = rows.join(states[["market_regime", "market_r4"]], on="ts")
    rows["market_regime"] = rows.market_regime.fillna("unknown")
    return forecasts, rows, states


def long_filters(rows):
    sideways = rows.market_regime.eq("range")
    strength = rows.r24.ge(4.0349) & rows.bollinger_pct.ge(85.5631)
    range_ok = rows.market_r4.le(1.5) & rows.r24.le(8) & rows.atr_pct.between(.8, 2.2)
    return strength & (~sideways | range_ok)


def with_outcomes(visible, year):
    cohort = visible.assign(timestamp=visible.ts + pd.Timedelta(hours=1))
    cohort["complete_at"] = cohort.timestamp + pd.Timedelta(hours=4)
    cohort["block_start"] = cohort.timestamp.dt.to_period("M").dt.start_time
    cohort = cohort.loc[cohort.complete_at.lt(pd.Timestamp(f"{year + 1}-01-01"))].copy()
    _, cohort["net_pct"] = entry_returns(cohort.verdict, cohort.fill_price, cohort.exit_price)
    sign = cohort.verdict.map({"LONG": 1, "SHORT": -1})
    cohort["edge"] = sign * cohort.exp4
    cohort["direction_prior"] = cohort.p_up.where(sign.eq(1), 1 - cohort.p_up)
    cohort["side_short"] = sign.eq(-1).astype(int)
    for name, source in (("r4", "r4"), ("r24", "r24"), ("market4", "mkt_r4"), ("market24", "mkt_r24"), ("rsi", "rsi")):
        cohort[f"signed_{name}"] = sign * cohort[source]
    for state in STATES:
        cohort[f"state_{state}"] = cohort.market_regime.eq(state).astype(int)
    return cohort


def year_events(year, *, panel=None):
    forecasts, rows, states = archive_panel(year) if panel is None else panel
    events = []
    for side in ("long", "short"):
        picked = v3.events(forecasts, side, age_min=600, atr_max=3.0, p_up_max=.50 if side == "short" else None)
        events.extend((ts, ticker, side.upper()) for ts, ticker, *_ in picked)
    keys = pd.DataFrame(events, columns=["ts", "ticker", "verdict"])
    keys["ts"] = pd.to_datetime(keys.ts)
    signals = keys.merge(rows, on=["ts", "ticker"], validate="many_to_one").sort_values(["ts", "ticker", "verdict"])
    signals["admitted"] = signals.verdict.eq("SHORT") | long_filters(signals)
    # Rearm from already observed guarded entries, including a signal lacking later fill quotes.
    visible = signals.loc[signals.admitted & signals.price_matches]
    gaps = visible.groupby(["ticker", "verdict"]).ts.diff()
    cohort = with_outcomes(visible.loc[gaps.isna() | gaps.ge(COOLDOWN)], year)
    stats = {"prediction_rows": len(rows), "prediction_months": sorted(map(str, forecasts.ts.dt.to_period("M").unique())),
             "quote_matches": int(rows.price_matches.sum()), "candles_by_regime": states.market_regime.value_counts().to_dict(),
             "entry_edges_before_long_filters": signals.verdict.value_counts().to_dict(),
             "eligible_after_rearm": cohort.verdict.value_counts().to_dict(),
             "settled_by_direction": cohort.loc[cohort.net_pct.notna(), "verdict"].value_counts().to_dict(),
             "unsettled_or_missing_candles": int(cohort.net_pct.isna().sum())}
    return cohort.dropna(subset=["net_pct"]), stats


def score_model(training, *, sample_weight=None):
    win = training.net_pct.gt(0)
    if len(training) < MIN_CALIBRATION or win.nunique() < 2:
        return None
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                          StandardScaler(), LogisticRegression(C=.10, max_iter=300))
    if sample_weight is not None:
        return model.fit(training[list(FIELDS)], win, logisticregression__sample_weight=sample_weight)
    return model.fit(training[list(FIELDS)], win)


def predict(rows, models):
    result = rows.assign(probability=np.nan)
    for side, group in rows.groupby("verdict"):
        model = models.get(side)
        if model is not None:
            result.loc[group.index, "probability"] = model.predict_proba(group[list(FIELDS)])[:, 1]
    return result


def cuts(calibration):
    source = calibration.loc[calibration.probability.notna()].assign(logged_net=calibration.net_pct)
    table = {}
    for side in ("LONG", "SHORT"):
        by_side = source.loc[source.verdict.eq(side)]
        pooled = supported_cut(by_side)
        table[side] = {}
        for state in STATES:
            local = by_side.loc[by_side.market_regime.eq(state)]
            own = supported_cut(local)
            contradiction = pooled and len(local) >= MIN_CALIBRATION and not target_hit(
                local.loc[local.probability.ge(pooled["cut"]), "net_pct"])
            chosen = own or (pooled if not contradiction else None)
            table[side][state] = {"state_samples": len(local), "side_samples": len(by_side),
                                  "source": "state_and_side" if own else ("side" if chosen else "unsupported"),
                                  "cut": chosen["cut"] if chosen else None}
    return table


def summary(rows):
    return {"all": observed_target(rows.net_pct),
            "by_side_and_state": {side: {state: observed_target(rows.loc[rows.verdict.eq(side) &
                rows.market_regime.eq(state), "net_pct"]) for state in STATES} for side in ("LONG", "SHORT")},
            "omit_entry_month": {month.isoformat(): observed_target(rows.loc[rows.block_start.ne(month), "net_pct"])
                                 for month in rows.block_start.unique()}}


def regime_concentration(rows):
    result = {}
    for (direction, state), group in rows.groupby(["verdict", "market_regime"]):
        days = group.timestamp.dt.normalize()
        count = days.value_counts()
        largest = count.index[0]
        worst = None
        for day in count.index:
            remaining = observed_target(group.loc[days.ne(day), "net_pct"])
            if worst is None or remaining["sum_net_pct"] < worst["remaining"]["sum_net_pct"]:
                worst = {"excluded_date_kst": day.date().isoformat(), "remaining": remaining}
        one_per_time = group.sort_values(["timestamp", "edge", "ticker"], ascending=[True, False, True])
        result.setdefault(direction, {})[state] = {
            "signal_days": len(count), "distinct_signal_hours": int(group.timestamp.nunique()),
            "largest_date_kst": largest.date().isoformat(), "largest_day": observed_target(group.loc[days.eq(largest), "net_pct"]),
            "without_largest_date": observed_target(group.loc[days.ne(largest), "net_pct"]),
            "worst_net_omitting_one_date": worst,
            "one_per_signal_hour": observed_target(one_per_time.drop_duplicates("timestamp").net_pct),
        }
    return result


def test_scores(rows, table):
    dynamic = pd.Series([table[side][state]["cut"] for side, state in zip(rows.verdict, rows.market_regime)],
                        index=rows.index, dtype=float)
    reports = {}
    for name, chosen in {"all_candidates": rows, "fixed_55": rows.loc[rows.probability.ge(TARGET)],
                         "adaptive_fixed_fallback": rows.loc[rows.probability.ge(dynamic.fillna(TARGET))],
                         "adaptive_evidence_only": rows.loc[rows.probability.ge(dynamic)]}.items():
        control = []
        for keys, picked in chosen.groupby(CONTEXT):
            block, state, direction = keys
            peers = rows.loc[rows.block_start.eq(block) & rows.market_regime.eq(state) & rows.verdict.eq(direction)]
            control.append(peers.sort_values(["edge", "timestamp", "ticker"], ascending=[False, True, True]).head(len(picked)))
        reference = pd.concat(control).net_pct if control else pd.Series(dtype=float)
        assert len(reference) == len(chosen)
        reports[name] = {**summary(chosen), "raw_edge_same_count": observed_target(reference)}
    common = rows.loc[rows.probability.notna()]
    return {"score_support": common.verdict.value_counts().to_dict(),
            "score_order": {column: score_win_order(common, column, CONTEXT) for column in ("edge", "probability")},
            "policies": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    scored, coverage = {}, {}
    for year in FORECASTS:
        scored[year], coverage[year] = year_events(year)
        print(year, coverage[year]["settled_by_direction"], coverage[year]["unsettled_or_missing_candles"], flush=True)
    earlier = pd.concat([scored[2021], scored[2022]], ignore_index=True)
    training = {"LONG": earlier.loc[earlier.verdict.eq("LONG")], "SHORT": scored[2023].loc[scored[2023].verdict.eq("SHORT")]}
    assert training["LONG"].complete_at.lt(pd.Timestamp("2023-01-01")).all()
    assert training["SHORT"].complete_at.lt(pd.Timestamp("2024-01-01")).all()
    models = {side: score_model(frame) for side, frame in training.items()}
    calibration = predict(scored[2023].loc[scored[2023].verdict.eq("LONG")], {"LONG": models["LONG"]})
    criteria = cuts(calibration)
    independent = {year: test_scores(predict(scored[year], models), criteria) for year in (2024, 2025)}
    result = {
        "stage": "archive_research_only", "target_win_rate": TARGET, "fee_per_side": FEE, "slippage_per_side": SLIP,
        "protocol": "Use locally cached quarterly time-ordered V3 USD forecasts and historical hourly bars. Reconstruct model edges with the archive's 600-day age guard, 3 percent ATR ceiling, and 6h same-side rearm. Apply the current USD long strength and range filters to those edges. A decision follows the signal bar close, enters at the next bar open, and exits after four complete observed candles. Rebuild state from current EMA breadth and average ATR, splitting high-volatility bars using contemporaneous median 1h momentum. Fit the long 4h profit score using 2021-2022 and choose long state or side cuts only on 2023. No short candidates met the strict edge through 2022, so train a separate short score on 2023 and evaluate its fixed 55 percent threshold without fitting a short adaptive cut. Both scores and any cuts are frozen for the 2024 and 2025 independent calendars. The old score comparison uses directed V3 expected edge, and the equal-count control is retrospective within month, state and side.",
        "scope": "Archived candidate reconstruction, no original historical verdict or sub-hour quotes. The available contract catalog omits delisted contracts outside it. The underlying V3 model continued its earlier scheduled refits, and its cached 2024 full-year run used a different minimum training count. No live orders or margin simulation.",
        "coverage": coverage, "training": {side: {**summary(frame), "score_fitted": models[side] is not None}
                                             for side, frame in training.items()},
        "calibration_2023_long": test_scores(calibration, criteria), "frozen_criteria": criteria,
        "independent": independent, "regime_concentration_2025": regime_concentration(scored[2025]),
    }
    write_json(OUTPUT, result)
    for year, results in independent.items():
        for name, stats in results["policies"].items():
            print(year, name, stats["all"], stats["raw_edge_same_count"], flush=True)


if __name__ == "__main__":
    main()
