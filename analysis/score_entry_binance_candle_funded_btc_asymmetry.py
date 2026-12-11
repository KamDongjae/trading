"""Test separate up- and down-Bitcoin exposure on exact funded four-hour signals."""
from functools import partial
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_btc_residual as residual
import score_entry_binance_candle_funded_ordered_calibration as ordered
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


JOINT, ORIGIN, SELECT = ordered.joint, ordered.ORIGIN, ordered.SELECT
OUT = ordered.OUT.with_stem("score_entry_binance_candle_funded_btc_asymmetry")
HOUR = residual.HOUR
LOOKBACK = residual.LOOKBACK
MIN_HOURS = residual.MIN_HOURS
MIN_PER_SIGN = 48
FIELDS = ("pooled_residual", "split_minus_pooled", "split_acceleration")
MODES = {"probability_only": (), "pooled_beta": FIELDS[:1], "separate_up_down_beta": FIELDS[:2],
         "separate_beta_with_acceleration": FIELDS}


def returns(path):
    data = pd.read_csv(path, usecols=["ts_kst", "open", "close", "volume"], parse_dates=["ts_kst"]).set_index("ts_kst")
    return residual.close_returns(data.loc[~data.index.duplicated(keep="last")])


def betas(history):
    asset, btc = np.clip(history, -5., 5.).T
    btc_centered, asset_centered = btc - btc.mean(), asset - asset.mean()
    total_var = btc_centered @ btc_centered
    if total_var <= 1e-12:
        return None
    pooled = float(np.clip((btc_centered @ asset_centered) / total_var, -1., 4.))
    pen = MIN_PER_SIGN * total_var / len(btc)
    estimates = []
    for bucket in (btc > 0., btc < 0.):
        if bucket.sum() < MIN_PER_SIGN:
            estimates.append(pooled)
            continue
        x, y = btc[bucket], asset[bucket]
        x, y = x - x.mean(), y - y.mean()
        estimates.append(float(np.clip((x @ y + pen * pooled) / (x @ x + pen), -1., 4.)))
    scale = max(.25, float(np.std(asset - pooled * btc, ddof=1)))
    return pooled, *estimates, scale


def conjoined(asset, market):
    return pd.concat([asset.rename("asset"), market.rename("btc")], axis=1, sort=True)


def inputs_at(quotes, signal):
    before = signal - 4 * HOUR
    fit_hours = quotes.loc[before - (LOOKBACK - 1) * HOUR:before].dropna()
    last_hours = pd.date_range(before + HOUR, signal, freq="h")
    recent = quotes.reindex(last_hours).to_numpy()
    if len(fit_hours) < MIN_HOURS or not np.isfinite(recent).all():
        return None
    fit = betas(fit_hours.to_numpy())
    if fit is None:
        return None
    pooled, up, down, scale = fit
    asset, btc = recent.T
    pooled_4h = (asset - pooled * btc).sum() / (2. * scale)
    split = asset - np.where(btc >= 0., up, down) * btc
    return {"pooled_residual": pooled_4h, "split_minus_pooled": split.sum() / (2. * scale) - pooled_4h,
            "split_acceleration": (split[-1] - split[:-1].mean()) / scale,
            "beta_all": pooled, "beta_up": up, "beta_down": down, "fit_hours": len(fit_hours),
            "latest_beta_hour": fit_hours.index[-1], "latest_signal_hour": last_hours[-1]}


def attach(tape):
    root = residual.ARCHIVE.ROOT / "history_binance"
    symbols = json.loads((root / "_symbols.json").read_text(encoding="utf-8-sig"))
    market = returns(root / "binance_BTC_1h.csv")
    observed = {}
    for count, (contract, rows) in enumerate(tape.groupby("contract"), start=1):
        ticker = symbols[contract]["coin"]
        quotes = conjoined(returns(root / f"binance_{ticker}_1h.csv"), market)
        for row in rows.itertuples():
            current = inputs_at(quotes, row.signal_at)
            if current is not None:
                observed[row.Index] = current
        if count % 100 == 0:
            print(f"Read closed prices for {count} USD-M contracts", flush=True)
    features = pd.DataFrame.from_dict(observed, orient="index")
    joined = tape.join(features, validate="one_to_one")
    covered = joined.dropna(subset=list(FIELDS))
    if (covered.latest_beta_hour.gt(covered.signal_at - 4 * HOUR).any()
            or not covered.signal_at.eq(covered.latest_signal_hour).all()):
        raise ValueError("Bitcoin and asset returns must be fully closed at their original signal")
    return covered, joined.loc[joined[list(FIELDS)].isna().any(axis=1)]


def design(rows, fields):
    movement, direction = ordered.design(rows)
    if not fields:
        return movement, direction
    factors = rows[list(fields)].to_numpy().clip(-4., 4.) / 4.
    states = np.column_stack([rows.market_regime.eq(state) for state in JOINT.CALIBRATION.STATES])
    by_state = (states[:, :, None] * factors[:, None, :]).reshape(len(rows), len(JOINT.CALIBRATION.STATES) * len(fields))
    return np.column_stack([movement, np.abs(factors)]), np.column_stack([direction, factors, by_state])


def score_at(tape, windows):
    frames, receipts = {ordered.BASE: tape}, {}
    for method, fields in MODES.items():
        fn = partial(design, fields=fields)
        batches, evidence = [], {}
        for cutoff, offers in windows.items():
            prior = JOINT.AUDIT.recent(tape.loc[tape.cohort.isin(ORIGIN.TRAIN)], cutoff)
            params, _ = ordered.fit(prior, 0., design_fn=fn)
            last = prior.complete_at.max()
            evidence[cutoff.isoformat()] = {"training_positions": len(prior), "last_training_exit_kst": last.isoformat() if pd.notna(last) else None}
            batches.append(ordered.score(offers, params, method, design_fn=fn))
        frames[method] = pd.concat(batches).sort_index()
        receipts[method] = evidence
    return frames, receipts


def run():
    original, costs, sources = JOINT.read_tapes()
    original = original.assign(probability=original[list(JOINT.PRIOR)].max(axis=1), method=ordered.BASE)
    tape, missing = attach(original)
    print(f"Covered {len(tape)}/{len(original)} exact signal clocks", flush=True)
    test_2025 = tape.cohort.isin(ORIGIN.new_year.NEW.values())
    after = tape.signal_at.ge(ORIGIN.BEFORE_2026)
    main = after & tape.cohort.isin(SELECT.frontier.INDEPENDENT)
    extension = tape.cohort.str.startswith("new_quote_")
    sample = tape.loc[main | extension]
    windows = {ORIGIN.BEFORE_2025: tape.loc[test_2025], ORIGIN.BEFORE_2026: sample}
    frozen, fits = score_at(tape, windows)
    monthly, monthly_fits = score_at(tape, dict(iter(tape.groupby("block_start"))))
    selection = {month: SELECT.select_rules(monthly, month) for month in sorted(sample.block_start.unique())}
    scopes = {"independent_2025": test_2025, "independent_2026": main, "quote_extension_2026": extension,
              "combined_independent_2026": main | extension}
    report = {}
    for name, mask in scopes.items():
        rows = tape.loc[mask]
        rated = {method: frame.loc[rows.index] for method, frame in frozen.items()}
        report[name] = {"clocks": len(rows), "methods": {method: ordered.compare(rows, ratings) for method, ratings in rated.items()},
                        "by_regime": {state: {method: ordered.compare(group, ratings.loc[group.index]) for method, ratings in rated.items()}
                                      for state, group in rows.groupby("market_regime")}}
        if name != "independent_2025":
            watched, selected = SELECT.apply_rules(monthly, rows, selection, "select_model")
            report[name]["monthly_certified"] = SELECT.evaluate(rows, watched, selected)
        print(name, {method: (result["same_original_direction_order"]["score_order_pct"],
                              result["same_original_direction_above_55"]["selected"]["verified"]["n"],
                              result["same_original_direction_above_55"]["selected"]["verified"]["win_pct"])
                     for method, result in report[name]["methods"].items()}, flush=True)
    fields = ["signal_at", "contract", *FIELDS, "beta_all", "beta_up", "beta_down", "fit_hours", "latest_beta_hour", "latest_signal_hour"]
    snapshot = tape[fields].to_json(orient="records", date_format="iso", double_precision=15)
    write_json(OUT, {**costs, "observed_at_kst": kst_now().isoformat(), "sources": sources,
                     "feature_sha256": sha256(snapshot.encode()).hexdigest(), "hourly_features": json.loads(snapshot),
                     "missing_by_cohort": missing.cohort.value_counts().to_dict(), "lookback_hours": LOOKBACK,
                     "min_joint_hours": MIN_HOURS, "min_hours_each_beta_sign": MIN_PER_SIGN, "score_floor": TARGET,
                     "frozen_fits": fits, "monthly_fits": monthly_fits,
                     "monthly_selection": {key.isoformat(): value for key, value in selection.items()}, "results": report,
                     "protocol": ("Use closed hourly returns only. End the fourteen-day beta fit before the four-hour feature window. "
                                  "Estimate upward and downward BTC exposure separately with shrinkage toward pooled beta. Compare BTC-adjusted "
                                  "returns on a common quoted cohort with exact original fills and funding. Fit candidate scores and varying "
                                  "regime cuts using only previous development settlements. The 2026 evaluation calendars were used in earlier studies.")})


if __name__ == "__main__":
    run()
