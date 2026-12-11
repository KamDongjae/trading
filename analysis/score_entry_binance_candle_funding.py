"""Check whether strictly earlier USD-M funding improves four-hour entry forecasts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from urllib.parse import quote
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits
from urllib3.util.retry import Retry

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


TWO = pair.two
ARCHIVE = TWO.movement.archive
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_funding.json")
SOURCE = "https://data.binance.vision/data/futures/um/monthly/fundingRate"
CACHE = ARCHIVE.CACHE / "binance_funding"
MARKET = TWO.movement.confirmation.MARKET
KST = TWO.movement.minute.KST
MAX_AGE = pd.Timedelta(hours=24)
SIDE_FIELDS = ("signed_funding_bps", "signed_funding_vs_btc_bps")
MOVE_FIELDS = ("abs_funding_bps", "abs_funding_vs_btc_bps")
MODES = ("aligned_control", "funding_direction", "funding_direction_and_movement")


def parse_archive(payload):
    with ZipFile(BytesIO(payload)) as bundle:
        files = [name for name in bundle.namelist() if name.endswith(".csv")]
        if len(files) != 1:
            raise ValueError("Expected exactly one funding CSV in the monthly archive")
        with bundle.open(files[0]) as stream:
            table = pd.read_csv(stream, usecols=["calc_time", "last_funding_rate"])
    index = pd.to_datetime(table.calc_time, unit="ms") + KST
    rates = pd.Series(table.last_funding_rate.to_numpy(dtype=float), index=index)
    if rates.empty or not rates.index.is_unique or not np.isfinite(rates).all():
        raise ValueError("The monthly funding archive contains missing or duplicate records")
    return rates.sort_index()


def archive_month(key, cache):
    contract, month = key
    filename = f"{contract}-fundingRate-{month}.zip"
    target = cache / f"{sha256(filename.encode()).hexdigest()}.zip"
    if target.is_file():
        try:
            return key, parse_archive(target.read_bytes())
        except (BadZipFile, ValueError):
            pass
    url = f"{SOURCE}/{quote(contract, safe='')}/{quote(filename, safe='')}"
    with requests.Session() as session:
        session.mount("https://", requests.adapters.HTTPAdapter(max_retries=Retry(
            total=2, backoff_factor=.3, status_forcelist=(429, 500, 502, 503, 504))))
        checksum = session.get(f"{url}.CHECKSUM", timeout=(6, 12))
        if checksum.status_code == 404:
            return key, None
        checksum.raise_for_status()
        archive = session.get(url, timeout=(6, 12))
        archive.raise_for_status()
    if sha256(archive.content).hexdigest() != checksum.text.split()[0]:
        raise ValueError(f"Funding archive checksum mismatch: {filename}")
    records = parse_archive(archive.content)
    temporary = target.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_bytes(archive.content)
    temporary.replace(target)
    return key, records


def local_rates(coin):
    path = ARCHIVE.ROOT / "history_binance" / f"binance_{coin}_funding.csv"
    if not path.is_file():
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    table = pd.read_csv(path, usecols=["ts_kst", "funding_rate"], parse_dates=["ts_kst"]).dropna()
    rates = table.set_index("ts_kst").funding_rate.astype(float)
    return rates.loc[~rates.index.duplicated(keep="last") & np.isfinite(rates)].sort_index()


def load_funding(candidates, cache, lookback=MAX_AGE):
    symbol_file = ARCHIVE.ROOT / "history_binance/_symbols.json"
    catalog = json.loads(symbol_file.read_text(encoding="utf-8-sig"))
    contracts = {value["coin"]: key for key, value in catalog.items()}
    local = {MARKET: local_rates("BTC")}
    needed = set()
    dates = [(contracts.get(coin), coin, rows.timestamp) for coin, rows in candidates.groupby("ticker")]
    dates.append((MARKET, "BTC", candidates.timestamp))
    for contract, coin, signals in dates:
        if contract is None:
            continue
        if contract not in local:
            local[contract] = local_rates(coin)
        incumbent = local[contract]
        old = signals if incumbent.empty else signals.loc[signals.lt(incumbent.index.min() + lookback)]
        utc = old - KST
        months = pd.concat([utc, utc - lookback]).dt.to_period("M").astype(str).unique()
        needed.update((contract, month) for month in months)
    cache.mkdir(parents=True, exist_ok=True)
    fragments = {contract: {} for contract in local}
    missing = []
    print(f"Checking {len(needed)} funding archives", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for count, ((contract, month), rates) in enumerate(pool.map(lambda key: archive_month(key, cache), sorted(needed)), start=1):
            if rates is None:
                missing.append(f"{contract}/{month}")
            else:
                fragments[contract][month] = rates
            if count % 100 == 0:
                print(f"Funding archives checked {count} of {len(needed)}", flush=True)
    streams = {}
    for contract, parts in fragments.items():
        # Keep the exact archive timestamps in months also present in the local tape, which is rounded to seconds.
        historical_rates = pd.concat(parts.values()).sort_index() if parts else local[contract].iloc[:0]
        current = local[contract]
        current = current.loc[~(current.index - KST).strftime("%Y-%m").isin(parts)]
        combined = pd.concat([historical_rates, current]).sort_index()
        streams[contract] = combined.loc[~combined.index.duplicated(keep="last")]
    return streams, {"archive_months_requested": len(needed), "missing_archives": missing, "contract_tapes": len(streams)}


def latest_rate(tape, signals):
    earlier = tape.index.searchsorted(signals, side="left") - 1
    values = np.full(len(signals), np.nan)
    known = earlier >= 0
    if known.any():
        ages = signals[known] - tape.index[earlier[known]]
        values[known] = np.where(ages <= MAX_AGE, tape.to_numpy()[earlier[known]], np.nan)
    return values


def attach(rows, tapes):
    columns = []
    for contract, own in rows.groupby("contract", sort=False):
        times = pd.DatetimeIndex(own.signal_at)
        instrument = latest_rate(tapes[contract], times) * 10000
        market = latest_rate(tapes[MARKET], times) * 10000
        relative = instrument - market
        sign = np.where(own.verdict.eq("LONG"), 1., -1.)
        columns.append(pd.DataFrame(dict(zip((*SIDE_FIELDS, *MOVE_FIELDS),
                                              (sign * instrument, sign * relative, abs(instrument), abs(relative)), strict=True)),
                                    index=own.index))
    return rows.join(pd.concat(columns), validate="one_to_one")


def score_period(ticker, clock, beginning, cutoff, end, mode):
    prepared = ticker.loc[ticker.signal_at.ge(beginning) & ticker.signal_at.lt(end)]
    clocks = clock.loc[clock.signal_at.ge(beginning) & clock.signal_at.lt(end)]
    options = dict(strength.MODELS["aligned_strength"])
    if mode != "aligned_control":
        options["direction_fields"] = [*pair.DIRECTION, *SIDE_FIELDS]
    if mode == "funding_direction_and_movement":
        options["move_fields"] = [*strength.VOLATILITY_INPUTS, *MOVE_FIELDS]
    priced, _, report = pair.fit_and_score(prepared, clocks, cutoff, strength_probes=strength.STRENGTH_PROBES, **options)
    if any(p["native_decreased"] or p["reverse_increased"] for p in report["full_score_strength_probes"].values()):
        raise ValueError("The funding model must preserve directional strength ordering")
    coverage = int(prepared.loc[prepared.complete_at.lt(cutoff), list(SIDE_FIELDS)].notna().all(axis=1).sum())
    return priced, {**report, "training_funding_covered": coverage}


def period(ticker, clock, beginning, cutoff, end, mode):
    priced, report = score_period(ticker, clock, beginning, cutoff, end, mode)
    return guards.add_wick(pair.choose_action(priced, reverse=True)), report


def compare(ticker, clock, year, preceding):
    start = pd.Timestamp(year, 1, 1)
    jan, july, end = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6), start + pd.DateOffset(years=1)
    seeds, offers, fits, reports, fills = {}, {}, {}, {}, {}
    for name in MODES:
        seed, h2 = period(ticker, clock, jan, july, start, name)
        forward, fit = period(ticker, clock, jan, start, end, name)
        seeds[name], offers[name], fits[name] = seed.loc[seed.complete_at.lt(start)], forward, {"prior_h2": h2, "holdout": fit}
    baseline = offers["aligned_control"]
    slots = pair.EXECUTION.DISJOINT(baseline)
    wick = guards.wick_rule(seeds["aligned_control"])
    future = ticker.loc[ticker.signal_at.ge(start) & ticker.signal_at.lt(end)]
    covered = future[list(SIDE_FIELDS)].notna().all(axis=1).groupby(level=["clock_key", "regime_key"]).all()
    covered_slots = slots.index[slots.index.map(covered)]
    for name, rows in offers.items():
        if not rows.index.equals(baseline.index):
            raise ValueError("Every funding model must see the same entry opportunities")
        seed = seeds[name]
        earlier = preceding[name].loc[preceding[name].signal_at.lt(july)] if name in preceding else seed.iloc[:0]
        past = pd.concat([earlier, seed, rows])
        if not past.index.is_unique:
            raise ValueError("The monthly funding comparison requires unique forecasts")
        adaptive, audit = pooled.pooled_monthly(past, rows)
        admitted = {"fixed_55": rows.loc[rows.probability.ge(TARGET)], "fixed_55_and_wick": ranges.apply(rows, wick),
                    "monthly_regime_evidence": adaptive}
        if any(frame.probability.lt(TARGET).any() for frame in admitted.values()):
            raise ValueError("No funding-adjusted entry can pass below 55%")
        same = rows.loc[covered_slots]
        reports[name] = {"fit": fits[name], "monthly_audit": audit,
                         "same_funding_covered_slots": {**observed_target(same.net_pct),
                                                        "side_changes": int(same.verdict.ne(slots.loc[covered_slots, "verdict"]).sum()),
                                                        "score_order": score_win_order(same, "probability", strength.COMPARABLE)},
                         "policies": {label: pair.policy_summary(frame) for label, frame in admitted.items()}}
        fills[name] = admitted
    return ({"clocks": len(baseline), "both_tickers_funding_covered": int(covered.sum()), "same_covered_slots": len(covered_slots),
             "latest_signal_kst": baseline.signal_at.max().isoformat(), "frozen_wick": wick, "models": reports}, offers, fills)


def main(cache):
    inputs = ((historical.candidates_2023, {}, (2023,)),
              (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
              (TWO.modern_clocks, {}, (2026,)))
    results, sources, fills, preceding = {}, {}, {}, {}
    for load, options, years in inputs:
        candidates, _ = load(**options)
        with ThreadPoolExecutor(max_workers=1) as pool:
            funding = pool.submit(load_funding, candidates, cache)
            quoted, quotes = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
            tapes, coverage = funding.result()
        sources[load.__name__] = {"minute_quotes": quotes, "funding": coverage}
        ticker, clock = pair.pair_features(attach(quoted, tapes))
        for year in years:
            report, preceding, cases = compare(ticker, clock, year, preceding)
            results[str(year)] = report
            for name, frame in cases.items():
                for label, rows in frame.items():
                    fills.setdefault(name, {}).setdefault(label, []).append(rows)
            print(year, report["both_tickers_funding_covered"], {name: {label: (p["one_position"]["n"], p["one_position"]["wins"],
                                                                               round(p["one_position"]["sum_net_pct"], 2))
                                                                       for label, p in item["policies"].items()}
                                                               for name, item in report["models"].items()}, flush=True)
    totals = {name: {label: pair.policy_summary(pd.concat(parts)) for label, parts in cases.items()} for name, cases in fills.items()}
    write_json(OUTPUT, {"stage": "settled_binance_funding_as_prior_entry_information", "results": results, "all_years": totals,
                        "sources": sources, "funding_archive": SOURCE, "max_evidence_age_hours": MAX_AGE.total_seconds() / 3600,
                        "fee_per_side": ARCHIVE.FEE, "slippage_per_side": ARCHIVE.SLIP, "win_floor": TARGET,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Pair the last settled instrument and BTC funding rates strictly before the signal. "
                                     "Discard stale rates beyond 24 hours. Compare their directional values and their absolute "
                                     "values in separate model heads. Keep identical quotes, four-hour fills, fees, slippage, "
                                     "55% floor and one-position capacity. Funding is a historical signal feature. Return labels "
                                     "use the same fee/slippage convention as the existing frozen strategy. Monthly adjustments "
                                     "rely on earlier settlements. Shared-slot diagnostics use only clocks with both rates.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funding-cache", type=Path, default=CACHE)
    main(parser.parse_args().funding_cache)
