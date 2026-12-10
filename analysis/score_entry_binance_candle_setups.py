"""Validate price-only Binance entry signals and market-state admission thresholds."""
import hashlib
import inspect
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
import score_entry_binance_hourly_2026 as holdout
import score_entry_binance_hourly_outcome_size as archive_cache
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import STATES, TARGET, observed_target, score_win_order
from simulation_review import write_json


OUTPUT = archive.ROOT / "results/score_entry_binance_candle_setups.json"
CACHE = archive.CACHE / "binance_candle_setups_4h.joblib"
TRAIN_END = pd.Timestamp("2025-01-01")
HOLDOUT_START = pd.Timestamp("2026-01-01")
YEARS = (2023, 2024, 2025, 2026)
FEATURES = ("breakout", "turn", "previous_relative", "relative4", "atr_pct", "volume_ratio",
            "market_strength", "ema_breadth", *(f"state_{state}" for state in STATES if state != "unknown"))
CONTEXT = ["setup", "verdict", "market_regime"]


def add_readback(bars, times):
    baseline = archive.candle_readback(bars, times)
    bars = bars.asfreq("1h")
    valid = bars.volume.gt(0) & bars.open.gt(0) & bars.close.gt(0)
    close = bars.close.where(valid)
    volume = bars.volume.where(valid)
    past = close.shift().rolling(24)
    signals = pd.DataFrame({"break_up": 100 * (close / past.max() - 1),
                            "break_down": 100 * (1 - close / past.min()),
                            "previous4": 100 * close.pct_change(4, fill_method=None).shift(),
                            "volume_ratio": np.log(volume / volume.shift().rolling(24).mean())})
    return baseline.join(signals.reindex(times), validate="one_to_one")


def indicators(panel, states, direction):
    sign = 1 if direction == "LONG" else -1
    scale = panel.atr_pct.clip(lower=.2)
    previous_market = panel.ts.map(states.market_r4.reindex(states.index - pd.Timedelta(hours=1)).set_axis(states.index))
    return panel.assign(breakout=panel["break_up" if sign == 1 else "break_down"] / scale,
                        turn=sign * panel.move1 / scale,
                        previous_relative=sign * (panel.previous4 - previous_market) / scale,
                        relative4=sign * (panel.r4 - panel.market_r4) / scale,
                        market_strength=sign * panel.market_r4 / scale,
                        ema_breadth=sign * panel.ema_breadth)


def signal_mask(rows):
    return {"close_breakout": rows.breakout.ge(.15) & rows.relative4.ge(.50),
            "relative_reversal": rows.previous_relative.le(-1.) & rows.turn.ge(.35)}


def year_rows(year, *, forecast_path=None):
    source = holdout.FORECAST_2026 if forecast_path is None and year == 2026 else forecast_path
    _, panel, states = archive.archive_panel(year, forecast_path=source, readback=add_readback)
    panel = panel.sort_values(["ticker", "ts"]).reset_index(drop=True)
    # At time t the most recent known market return is on the candle closed at t.
    breadth = (states.bull - states.bear) / (states.bull + states.bear).replace(0, np.nan)
    panel["ema_breadth"] = panel.ts.map(breadth)
    guard = (panel.age_d.ge(600) & panel.atr_pct.gt(0.) & panel.atr_pct.lt(3.) & panel.r168.lt(50.) & panel.price_matches
             & panel.market_regime.ne("unknown"))
    prior_time = panel.groupby("ticker", sort=False).ts.shift()
    consecutive = panel.ts.sub(prior_time).eq(pd.Timedelta(hours=1))
    consecutive &= panel.price_matches.groupby(panel.ticker, sort=False).shift(fill_value=False)
    parts = []
    for side in ("LONG", "SHORT"):
        features = indicators(panel, states, side)
        for setup, shape in signal_mask(features).items():
            # Require a fresh crossing. A blocked crossing does not qualify later in the same run.
            ongoing = shape.groupby(panel.ticker, sort=False).shift(fill_value=False)
            eligible = features.loc[shape & ~ongoing & consecutive & guard].assign(verdict=side, setup=setup)
            previous = eligible.groupby("ticker", sort=False).ts.diff()
            ready = eligible.loc[previous.isna() | previous.ge(archive.COOLDOWN)]
            rows = archive.with_outcomes(ready, year).dropna(subset=["net_pct"])
            strength = rows.breakout + rows.relative4 if setup == "close_breakout" else rows.turn - rows.previous_relative
            rows["signal_strength"] = strength
            parts.append(rows[["timestamp", "complete_at", "block_start", "ticker", "verdict", "setup", "market_regime",
                               "net_pct", "signal_strength", *FEATURES]])
    return pd.concat(parts, ignore_index=True)


def cache_key():
    builders = (add_readback, indicators, signal_mask, year_rows)
    recipe = repr((FEATURES, YEARS, [inspect.getsource(build) for build in builders]))
    return archive_cache.ledger_fingerprint(hashlib.sha256(recipe.encode()).hexdigest())


def load_panel():
    identity = cache_key()
    if CACHE.is_file():
        saved = joblib.load(CACHE)
        if saved["fingerprint"] == identity:
            print("Using unchanged confirmed candle-entry archive", flush=True)
            return saved["rows"]
    pieces = []
    for year in YEARS:
        sample = year_rows(year)
        pieces.append(sample)
        print(year, sample.groupby(["setup", "verdict"]).size().to_dict(), flush=True)
    rows = pd.concat(pieces, ignore_index=True)
    if cache_key() == identity:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE.with_name(f"{CACHE.name}.{os.getpid()}.tmp")
        joblib.dump({"fingerprint": identity, "rows": rows}, tmp, compress=3)
        tmp.replace(CACHE)
    return rows


def fit_models(training):
    models = {}
    sources = {}
    for (setup, direction), group in training.groupby(["setup", "verdict"]):
        weight = weighted_windows(group)
        model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler(),
                              LogisticRegression(C=.10, max_iter=300))
        model.fit(group[list(FEATURES)], group.net_pct.gt(0), logisticregression__sample_weight=weight / weight.mean())
        models[setup, direction] = model
        sources[f"{setup}/{direction}"] = {"training_samples": len(group),
                                          "last_outcome_kst": group.complete_at.max().isoformat()}
    return models, sources


def score(rows, models):
    scored = rows.assign(probability=np.nan)
    for cell, group in scored.groupby(["setup", "verdict"], sort=False):
        scored.loc[group.index, "probability"] = models[cell].predict_proba(group[list(FEATURES)])[:, 1]
    assert scored.probability.notna().all()
    return scored


def train(rows):
    training = rows.loc[rows.complete_at.lt(TRAIN_END)]
    assert training.timestamp.lt(TRAIN_END).all()
    models, sources = fit_models(training)
    return score(rows.loc[rows.timestamp.ge(TRAIN_END)], models), sources


def learn(earlier, cells):
    by_cell = dict(tuple(earlier.groupby(CONTEXT, sort=False, observed=True)))
    empty = earlier.iloc[:0]
    return {cell: holdout.robust_cut(by_cell.get(cell, empty)) for cell in cells}


def use(rows, cuts):
    limits = [cuts[cell]["cut"] if cuts[cell] is not None else np.inf for cell in rows[CONTEXT].itertuples(index=False, name=None)]
    return rows.loc[rows.probability.ge(limits)]


def collect(rows):
    return {"all": observed_target(rows.net_pct), "one_position": observed_target(holdout.disjoint(rows).net_pct),
            "by_cell": {"/".join(cell): observed_target(sub.net_pct) for cell, sub in rows.groupby(CONTEXT, observed=True)},
            "omit_entry_month": {month.isoformat(): observed_target(rows.loc[rows.block_start.ne(month), "net_pct"])
                                 for month in sorted(rows.block_start.unique())}}


def evaluate(history, current):
    assert history.complete_at.lt(HOLDOUT_START).all() and current.timestamp.ge(HOLDOUT_START).all()
    cells = tuple(dict.fromkeys(current[CONTEXT].itertuples(index=False, name=None)))
    static = learn(history, cells)
    pool = pd.concat([history, current], ignore_index=True)
    weeks = current.timestamp.dt.to_period("W-SUN").dt.start_time
    picked, logs = [], []
    for week, offers in current.groupby(weeks, sort=True):
        begin = max(week, HOLDOUT_START)
        earlier = pool.loc[pool.complete_at.lt(begin) & pool.timestamp.ge(begin - pd.DateOffset(months=6))]
        assert earlier.timestamp.lt(begin).all()
        settings = learn(earlier, cells)
        picked.append(use(offers, settings))
        logs.append({"week_start_kst": begin.isoformat(), "outcomes_used": len(earlier),
                     "last_outcome_kst": earlier.complete_at.max().isoformat() if len(earlier) else None,
                     "qualified_cuts": {"/".join(cell): cut for cell, cut in settings.items() if cut is not None}})
    policies = {"all_candidates": current, "fixed_55": current.loc[current.probability.ge(TARGET)],
                "frozen_2025": use(current, static), "weekly_6m": pd.concat(picked)}
    return {"calibration_cuts": {"/".join(cell): cut for cell, cut in static.items()}, "weekly_decisions": logs,
            "policies": {name: collect(sample) for name, sample in policies.items()},
            "rank_alignment": {score: {"all": score_win_order(current, score, (*CONTEXT, "block_start")),
                                       "by_cell": {"/".join(cell): score_win_order(sample, score, ("block_start",))
                                                   for cell, sample in current.groupby(CONTEXT, observed=True)}}
                               for score in ("signal_strength", "probability")}}


def main():
    with threadpool_limits(limits=4):
        rows = load_panel()
        scored, training = train(rows)
        history = scored.loc[scored.complete_at.lt(HOLDOUT_START)]
        current = scored.loc[scored.timestamp.ge(HOLDOUT_START)]
        outcomes = evaluate(history, current)
    write_json(OUTPUT, {"stage": "retrospective_walk_forward_research", "fee_per_side": archive.FEE,
                        "slippage_per_side": archive.SLIP, "target_win_rate": TARGET, "training": training,
                        "calibration_signals": len(history), "holdout_signals": len(current),
                        "protocol": "Use archived Binance universe and candle-derived market states. Create long and short signals from fresh relative breakouts or waning countertrend moves across all five known states. No forecasts enter candidate selection or fitting. Fit on 2023–2024 with capped time-window weights. Hold four hours from next open with the same fee and slippage. Compare 55% fixed, cuts selected from 2025 only, and weekly cuts from the last six calendar months of strictly earlier settled outcomes. Cuts use the established 55%, positive net, one-position and month-omission training checks. No live orders or settings touched.",
                        **outcomes})
    for name, p in outcomes["policies"].items():
        print(name, p["all"]["n"], p["all"]["wins"], round(p["all"]["sum_net_pct"], 2),
              p["one_position"]["n"], p["one_position"]["wins"], round(p["one_position"]["sum_net_pct"], 2), flush=True)


if __name__ == "__main__":
    main()
