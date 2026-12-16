"""Test the closed pre-signal price path and taker flow on funded four-hour Binance candidates."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_two_minute_direction_replay as paired
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


SEVERITY, ARCHIVE, REF, STUDY, CROSS = paired.severity, paired.ARCHIVE, paired.REF, paired.STUDY, paired.cross
OUT = SEVERITY.OUT.with_stem("score_entry_binance_candle_closed_path_replay")
HOUR, MINUTE = pd.Timedelta(hours=1), pd.Timedelta(minutes=1)
INPUT_MINUTES, BIN_MINUTES = 60, 5
METHODS = ("closed_price_path", "closed_price_path_and_flow")
FIELDS = ["closed_move", "late_move", "path_efficiency", "close_location", "btc_move",
          "relative_flow", "late_relative_flow", "flow_with_price", "flow_against_price"]


def measure(tape, signal):
    bars = tape.reindex(pd.date_range(signal - HOUR, periods=INPUT_MINUTES, freq="min"))
    closes = bars.close.to_numpy()[BIN_MINUTES - 1::BIN_MINUTES]
    prices = np.r_[bars.open.iat[0], closes]
    quote, taker = (bars[key].to_numpy() for key in ("quote_volume", "taker_buy_quote"))
    if (not np.isfinite(prices).all() or not np.isfinite([quote, taker]).all() or (prices <= 0.).any()
            or (quote < 0.).any() or (taker < 0.).any() or (taker > quote * (1. + 1.e-7) + 1.e-6).any()):
        return None
    quote = quote.reshape(-1, BIN_MINUTES).sum(axis=1)
    taker = taker.reshape(-1, BIN_MINUTES).sum(axis=1).clip(max=quote)
    if (quote <= 0.).any():
        return None
    return np.diff(100. * np.log(prices)), quote, 2. * taker - quote


def read_closed_inputs(rows, observed):
    asset_clocks = rows[["contract", "signal_at"]]
    market_clocks = rows[["signal_at"]].assign(contract=paired.MARKET)
    clocks = pd.concat([asset_clocks, market_clocks]).drop_duplicates()
    first_day = (clocks.signal_at - HOUR - paired.MINUTE.KST).dt.strftime("%Y-%m-%d")
    last_day = (clocks.signal_at - MINUTE - paired.MINUTE.KST).dt.strftime("%Y-%m-%d")
    if not first_day.equals(last_day) or not rows.timestamp.gt(rows.signal_at).all():
        raise ValueError("Every pre-signal minute must precede the original modeled entry")
    by_day = clocks.groupby(["contract", first_day]).signal_at.agg(list).to_dict()

    def load(item):
        key, signals = item
        _, tape, error, source = paired.MINUTE.acquire_day(key, flow=True, observed=observed)
        measured = {signal: measure(tape, signal) for signal in signals} if tape is not None else {}
        return key, measured, error, source

    measurements, errors, sources = {}, [], Counter()
    print("Reading closed pre-signal minute paths across", len(by_day), "USD-M symbol-days", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for key, values, error, source in pool.map(load, by_day.items()):
            if error:
                errors.append({"contract": key[0], "utc_day": key[1], "error": error})
            else:
                sources[source] += 1
            measurements.update({(key[0], signal): value for signal, value in values.items() if value is not None})
    return measurements, {"required_symbol_days": len(by_day), "day_sources": dict(sources), "missing_days": errors}


def summarize_path(asset, btc, volatility):
    asset_move, asset_quote, asset_flow = asset
    btc_move, btc_quote, btc_flow = btc
    residual = asset_move - btc_move
    path = np.r_[0., residual.cumsum()]
    scale = max(.25, 2. * volatility)
    closes = path[-1]
    spread = path.max() - path.min()
    direction_efficiency = closes / max(1.e-8, np.abs(residual).sum())
    pressure = .5 * (asset_flow / asset_quote - btc_flow / btc_quote)
    agrees = pressure * residual > 0.
    disagrees = pressure * residual < 0.
    recent_pressure = .5 * (asset_flow[-3:].sum() / asset_quote[-3:].sum() - btc_flow[-3:].sum() / btc_quote[-3:].sum())
    return (np.tanh(closes / scale), np.tanh(residual[-3:].sum() / scale), direction_efficiency,
            (2. * (closes - path.min()) - spread) / max(1.e-8, spread), np.tanh(btc_move.sum() / scale),
            float(pressure.mean()), recent_pressure, float(np.where(agrees, pressure, 0.).mean()),
            float(np.where(disagrees, pressure, 0.).mean()))


def features(rows, measurements):
    values = {}
    for row in rows.itertuples():
        asset = measurements.get((row.contract, row.signal_at))
        btc = measurements.get((paired.MARKET, row.signal_at))
        if asset is not None and btc is not None:
            values[row.Index] = summarize_path(asset, btc, row.sd24)
    measured = pd.DataFrame.from_dict(values, orient="index", columns=FIELDS)
    return rows.join(measured, how="inner", validate="one_to_one")


def design(rows, method):
    columns = FIELDS[:5] if method == METHODS[0] else FIELDS
    return rows[columns].to_numpy()


def run():
    rows, terms, hashes = SEVERITY.source_rows()
    expanded_rows, prior_proof = paired.supplement(rows, terms)
    measurements, coverage = read_closed_inputs(expanded_rows, kst_now())
    expanded = features(expanded_rows, measurements)
    featured = expanded.loc[~expanded.training_extension]
    if featured.empty or not np.isfinite(expanded[FIELDS]).all(axis=None):
        raise ValueError("Verified traded minutes and finite inputs are needed for both the contract and BTC")
    coverage["by_cohort"] = {key: {"all": len(group), "covered": int(group.index.isin(featured.index).sum())}
                             for key, group in expanded_rows.loc[~expanded_rows.training_extension].groupby("cohort")}
    prior_proof["additional_positions_with_minute_paths"] = int(expanded.training_extension.sum())
    predictor = partial(paired.forecast, methods=METHODS, feature_design=design)
    with threadpool_limits(limits=2):
        forecasts, training = paired.walk(featured, predictor=predictor)
        transfer = paired.expanded_transfer(expanded, predictor=predictor, methods=METHODS)
    control = forecasts.pop(paired.CONTROL)
    filters = paired.confirmation_filters(control, forecasts, methods=METHODS)
    forecasts["confirm_hourly_strength"] = filters[paired.STRENGTH_FILTER]
    frames = {name: SEVERITY.admission_frames(control, predictions) for name, predictions in forecasts.items()}
    evidence = {"coverage": coverage, "training": training,
                "comparisons": {key: paired.compare(control, rated) for key, rated in forecasts.items()},
                "adaptive_six_hours": {key: ARCHIVE.observe(frames, key, cross_calendar=False) for key in sorted(control.cohort.unique())},
                "closed_inputs_sha256": STUDY.proof_hash(CROSS.RECORD(expanded, [*REF.KEYS, *FIELDS])),
                "expanded_prior_year": {**prior_proof, **transfer}}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
              "input_minutes": INPUT_MINUTES, "bin_minutes": BIN_MINUTES,
              "sources": {**hashes, "move_size_replay_sha256": sha256(SEVERITY.OUT.read_bytes()).hexdigest()},
              "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Use the 60 fully elapsed minutes ending at each signal, measured in nonoverlapping five-minute blocks. "
                       "Compare BTC-relative price continuation and the direction of price relative to traded taker flow. "
                       "Only the pre-entry direction model varies. Reuse the funded quotes, costs and timing, and match counts "
                       "by month, regime and predicted side. Six-hour candidate selection and confirmation see only past settlements. "
                       "Separately compare the original and expanded 2025 fit at the same January 2026 freeze, on the same later clocks."})
    for key, result in evidence["comparisons"].items():
        decision = result["at_55_equal_month_regime_side_count"]["all"]
        print(key, result["direction_same_contract"], "same count/paid", decision["trial"]["n"], decision["trial"]["wins"],
              round(decision["net_delta_pct_points"], 3), "passes", decision["passes"], flush=True)
    print("Evidence", coverage["by_cohort"], "six-hour entries",
          {key: row["positions"]["paid"]["n"] for key, row in evidence["adaptive_six_hours"].items()}, flush=True)
    print("Expanded 2025 fit", transfer["training"][-1], "same counts",
          {name: {key: transfer[name]["at_55_equal_month_regime_side_count"]["all"]["trial"][key]
                  for key in ("n", "wins", "sum_net_pct")} for name in ("walk_2025", "original_prior_frozen_2026", "frozen_2026")}, flush=True)


if __name__ == "__main__":
    run()
