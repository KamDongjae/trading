"""Replay the already-selected Binance weekly entries at minute-resolution fills."""
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import local
from urllib.parse import quote
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import score_entry_binance_marginal_execution as execution
from simulation_review import write_json


archive = execution.archive
OUTPUT = archive.ROOT / "results/score_entry_binance_marginal_minute.json"
CACHE = archive.CACHE / "binance_marginal_minute_klines"
SOURCE = "https://data.binance.vision/data/futures/um/daily/klines"
KLINES_API = "https://fapi.binance.com/fapi/v1/klines"
DELAYS_MINUTES = (0, 2, 5, 15, 30, 60)
HOLD_MINUTES = 240
KST = pd.Timedelta(hours=9)
WORKER = local()


def price_fields(ranges=False, flow=False):
    fields = {1: "open", 4: "close", 5: "volume"}
    if ranges:
        fields.update({2: "high", 3: "low"})
    if flow:
        fields.update({7: "quote_volume", 8: "trades", 9: "taker_buy_volume", 10: "taker_buy_quote"})
    return dict(sorted(fields.items()))


def day_prices(payload, *, ranges=False, flow=False):
    fields = {0: "open_time", **price_fields(ranges, flow)}
    with ZipFile(io.BytesIO(payload)) as zipped:
        files = [name for name in zipped.namelist() if name.endswith(".csv")]
        if len(files) != 1:
            raise ValueError("Expected a single CSV in the USD-M minute archive")
        with zipped.open(files[0]) as csv:
            all_rows = pd.read_csv(csv, header=None, usecols=list(fields)).rename(columns=fields)
    stamp = pd.to_numeric(all_rows.open_time, errors="coerce")
    result = all_rows.loc[stamp.notna(), all_rows.columns.drop("open_time")].astype(float)
    result.index = pd.to_datetime(stamp.dropna().astype("int64"), unit="ms") + KST
    if result.empty or not result.index.is_unique:
        raise ValueError("The USD-M minute archive is empty or has duplicate minute timestamps")
    return result


def recent_day_prices(symbol, day, *, ranges=False, flow=False, observed=None):
    started = pd.Timestamp(day, tz="UTC")
    now = pd.Timestamp.now(tz="UTC")
    stop = now.normalize() if observed is None else min(now, observed.tz_localize("Asia/Seoul").tz_convert("UTC")).floor("min")
    end = min(started + pd.Timedelta(days=1), stop)
    if end <= started or (stop - started).days > 3:
        return None
    periods = (end - started) // pd.Timedelta(minutes=1)
    query = {"symbol": symbol, "interval": "1m", "startTime": int(started.timestamp() * 1000),
             "endTime": int(end.timestamp() * 1000) - 1, "limit": int(periods)}
    response = WORKER.http.get(KLINES_API, params=query, timeout=(7, 15))
    response.raise_for_status()
    raw = pd.DataFrame(response.json())
    expected = pd.date_range(started, periods=periods, freq="min").tz_localize(None)
    if len(raw) != len(expected) or raw.shape[1] < 7 or not np.array_equal(raw[6], raw[0] + 59_999):
        raise ValueError("The public USD-M API did not return a complete, closed minute archive")
    stamps = pd.DatetimeIndex(pd.to_datetime(raw[0], unit="ms"))
    if not stamps.equals(expected.as_unit(stamps.unit)):
        raise ValueError("The public USD-M API minute timestamps did not match the requested UTC window")
    fields = price_fields(ranges, flow)
    prices = raw[list(fields)].astype(float).rename(columns=fields)
    return prices.set_axis(stamps + KST)


def acquire_day(key, *, ranges=False, flow=False, observed=None):
    symbol, day = key
    filename = f"{symbol}-1m-{day}.zip"
    path = CACHE / f"{hashlib.sha256(filename.encode()).hexdigest()}.zip"
    if path.is_file():
        try:
            return key, day_prices(path.read_bytes(), ranges=ranges, flow=flow), None, "checksum_archive"
        except (BadZipFile, OSError, ValueError):
            pass
    if not hasattr(WORKER, "http"):
        WORKER.http = requests.Session()
        retry = Retry(total=2, backoff_factor=.4, status_forcelist=(429, 500, 502, 503, 504))
        WORKER.http.mount("https://", HTTPAdapter(max_retries=retry))
    prefix = f"{SOURCE}/{quote(symbol, safe='')}/1m/{quote(filename, safe='')}"
    try:
        digest = WORKER.http.get(prefix + ".CHECKSUM", timeout=(7, 12))
        if digest.status_code == 404:
            recent = recent_day_prices(symbol, day, ranges=ranges, flow=flow, observed=observed)
            if recent is not None:
                source = "public_rest_klines" if len(recent) == 1440 else "public_rest_closed_minutes"
                return key, recent, None, source
            return key, None, "archive_day_missing", None
        digest.raise_for_status()
        payload = WORKER.http.get(prefix, timeout=(7, 15))
        payload.raise_for_status()
        if hashlib.sha256(payload.content).hexdigest() != digest.text.split()[0]:
            raise ValueError("The ZIP does not match the exchange SHA-256 checksum")
        result = day_prices(payload.content, ranges=ranges, flow=flow)
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_bytes(payload.content)
        temp.replace(path)
        return key, result, None, "checksum_archive"
    except (requests.RequestException, BadZipFile, IndexError, OSError, ValueError) as error:
        return key, None, str(error), None


def windows(rows):
    last_delay = pd.Timedelta(minutes=max(DELAYS_MINUTES))
    return {row.Index: tuple((row.contract, day.date().isoformat()) for day in pd.date_range(
        (row.timestamp - KST).normalize(), (row.complete_at + last_delay - KST - pd.Timedelta(minutes=1)).normalize()))
            for row in rows.itertuples()}


def price_delays(rows, available, keys):
    by_delay = {offset: {} for offset in DELAYS_MINUTES}
    missing = {}
    for row in rows.itertuples():
        days = keys.get(row.Index, ())
        if not days or any(day not in available for day in days):
            missing[row.Index] = "missing_contract_or_day"
            continue
        bars = pd.concat([available[day] for day in days])
        if not bars.index.is_unique:
            missing[row.Index] = "duplicate_minute_across_files"
            continue
        tape = bars.reindex(pd.date_range(row.timestamp, periods=HOLD_MINUTES + max(DELAYS_MINUTES), freq="min"))
        prices = tape[["open", "close"]].to_numpy()
        volume = tape.volume.to_numpy()
        if not (np.isfinite(prices).all() and (prices > 0).all() and np.isfinite(volume).all() and (volume >= 0).all()):
            missing[row.Index] = "incomplete_minute_window"
            continue
        if any(volume[offset] <= 0 or volume[offset + HOLD_MINUTES - 1] <= 0 for offset in DELAYS_MINUTES):
            missing[row.Index] = "no_volume_at_modeled_fill"
            continue
        if hasattr(row, "fill_price") and hasattr(row, "exit_price") and not np.allclose(
                [prices[0, 0], prices[HOLD_MINUTES - 1, 1]], [row.fill_price, row.exit_price], atol=0., rtol=1e-13):
            missing[row.Index] = "original_hourly_fill_did_not_match_minute_quotes"
            continue
        if row.timestamp.year != (row.complete_at + pd.Timedelta(minutes=max(DELAYS_MINUTES))).year:
            missing[row.Index] = "settles_outside_entry_year"
            continue
        for offset in DELAYS_MINUTES:
            by_delay[offset][row.Index] = (prices[offset, 0], prices[offset + HOLD_MINUTES - 1, 1])
    if not {"fill_price", "exit_price"}.issubset(rows.columns) and by_delay[0]:
        original = pd.DataFrame.from_dict(by_delay[0], orient="index", columns=["entry", "exit"])
        _, replayed = archive.entry_returns(rows.loc[original.index, "verdict"], original.entry, original.exit)
        mismatched = original.index[~np.isclose(replayed, rows.loc[original.index, "net_pct"], rtol=0., atol=1e-10)]
        for index in mismatched:
            missing[index] = "original_hourly_net_did_not_match_minute_quotes"
            for quotes in by_delay.values():
                quotes.pop(index)
    return by_delay, missing


def summarize(rows, prices, missing):
    result = {}
    for year, group in rows.groupby(rows.timestamp.dt.year, sort=True):
        base = group.loc[group.index.isin(prices[0])]
        slot = execution.DISJOINT(base).index
        summaries = {}
        for offset, quotes in prices.items():
            endpoints = pd.DataFrame([quotes[index] for index in base.index], columns=["entry", "exit"], index=base.index, dtype=float)
            _, net = archive.entry_returns(base.verdict, endpoints.entry, endpoints.exit)
            if offset == 0 and not np.allclose(net, base.net_pct, atol=1e-10, rtol=0):
                raise ValueError("The original 4h net returns changed on the matched minute cohort")
            shift = pd.Timedelta(minutes=offset)
            positions = base.assign(timestamp=base.timestamp + shift, complete_at=base.complete_at + shift, net_pct=net)
            if not execution.DISJOINT(positions).index.equals(slot):
                raise ValueError("A constant delay changed the matched portfolio slots")
            summaries[str(offset)] = execution.report_sample(positions)
        result[str(year)] = {"originally_admitted": len(group), "matched_at_every_delay": len(base),
                             "unmatched": {str(key): int(value) for key, value in pd.Series(missing, dtype=str).reindex(group.index).value_counts().items()},
                             "by_entry_delay_minutes": summaries}
    return result


def weekly_admissions():
    original, _, reference = execution.read_reference()
    selected = []
    for year in (2025, 2026):
        begin = pd.Timestamp(f"{year}-01-01")
        offers = original.loc[original.timestamp.dt.year.eq(year)]
        receipt = reference["annual"][str(year)]
        choices = execution.selected_rows(offers, receipt, begin)
        execution.check_original(choices, receipt, original.loc[original.complete_at.lt(begin)])
        selected.append(choices["recent_6_months"])
    return pd.concat(selected), reference


def load_quote_windows(signals, *, market_contract=None, ranges=False, flow=False, observed=None, symbol_map=None):
    if symbol_map is None:
        symbol_map_path = archive.ROOT / "history_binance/_symbols.json"
        symbol_map = {record["coin"]: symbol for symbol, record in json.loads(symbol_map_path.read_text(encoding="utf-8-sig")).items()}
    rows = signals.assign(contract=signals.ticker.map(symbol_map))
    keys = windows(rows.loc[rows.contract.notna()])
    needed = {day for group in keys.values() for day in group}
    if market_contract is not None:
        market_days = (signals.timestamp - KST).dt.strftime("%Y-%m-%d")
        second_minute_days = (signals.timestamp + pd.Timedelta(minutes=1) - KST).dt.strftime("%Y-%m-%d")
        needed.update((market_contract, day) for day in set(market_days) | set(second_minute_days))
    needed = sorted(needed)
    CACHE.mkdir(parents=True, exist_ok=True)
    print("Checking", len(needed), "symbol-days for", len(rows), "sealed historical admissions", flush=True)
    available, errors, live_source = {}, [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        fetch_day = lambda key: acquire_day(key, ranges=ranges, flow=flow, observed=observed)
        for i, (key, prices, error, source) in enumerate(pool.map(fetch_day, needed), start=1):
            if prices is not None:
                available[key] = prices
                if source in ("public_rest_klines", "public_rest_closed_minutes"):
                    entry = {"symbol": key[0], "utc_day": key[1]}
                    if source == "public_rest_closed_minutes":
                        entry["closed_minutes"] = len(prices)
                    live_source.append(entry)
            else:
                errors.append({"symbol": key[0], "utc_day": key[1], "reason": error})
            if i % 50 == 0:
                print("Archive days checked", i, "of", len(needed), flush=True)
    coverage = {"required_symbol_days": len(needed), "missing_archive_days": errors, "rest_source_days": live_source}
    return rows, available, keys, coverage


def load_quotes(signals):
    rows, available, keys, coverage = load_quote_windows(signals)
    prices, missing = price_delays(rows, available, keys)
    return prices, missing, coverage


def main():
    rows, reference = weekly_admissions()
    prices, missing, source_coverage = load_quotes(rows)
    annual = summarize(rows, prices, missing)
    eligible = [str(offset) for offset in DELAYS_MINUTES if offset and annual["2025"]["by_entry_delay_minutes"][str(offset)]["holdout_55_profit_and_omissions"]]
    rule = min(eligible, key=int) if eligible else None
    result_2026 = annual["2026"]["by_entry_delay_minutes"][rule] if rule else None
    write_json(OUTPUT, {"stage": "retrospective_minute_execution_comparison", "score_revision": reference["score_revision"],
                        "source": SOURCE, "recent_days_rest_source": KLINES_API, "fee_per_side": archive.FEE,
                        "slippage_per_side": archive.SLIP, **source_coverage,
                        "offset_selected_on_2025_only": int(rule) if rule else None,
                        "independently_confirmed_in_2026": bool(result_2026 and result_2026["holdout_55_profit_and_omissions"]),
                        "annual": annual, "protocol": ("Keep the original six-month weekly strategy admissions. Read exchange USD-M "
                           "daily one-minute archives and check their SHA-256 on download. Recover an unpublished recent closed day "
                           "from the same exchange's minute API after checking all opening and closing timestamps. Use only signals with complete comparable quotes "
                           "at every delay and exact original opening and closing quote parity. Require positive trading volume at each "
                           "modeled entry and exit. Hold four hours from each delayed fill with unchanged costs. Select the shortest "
                           "positive delay meeting the unchanged 55%, profit, count and month-omission tests in 2025, then apply it "
                           "unchanged in 2026. These are modeled publication delays, with no claim of actual fills.")})
    for year, view in annual.items():
        print(year, view["matched_at_every_delay"], "of", view["originally_admitted"],
              {offset: (v["one_position"]["wins"], round(v["one_position"]["sum_net_pct"], 2))
               for offset, v in view["by_entry_delay_minutes"].items()}, flush=True)


if __name__ == "__main__":
    main()
