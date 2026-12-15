"""Warm the existing candle adapter for early, read-only hourly paper forecasts."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from threading import local
import time

import joblib
import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_feed as feed
from score_entry_net_policy_audit import kst_now


CACHE_NAME = "binance_candle_hourly_paper_history.joblib"
CACHE_DIRECTORY_FILE = feed.archive.CACHE / "binance_candle_hourly_cache_directory.json"


def cache_directory():
    if not CACHE_DIRECTORY_FILE.is_file():
        return feed.archive.CACHE
    settings = json.loads(CACHE_DIRECTORY_FILE.read_text(encoding="utf-8-sig"))
    directory = Path(settings["directory"])
    if not directory.is_absolute():
        raise ValueError("The hourly paper cache directory must be an absolute path")
    return directory


CACHE = cache_directory() / CACHE_NAME
PAST = pd.Timedelta(days=120)
SCAN_LOOKBACK = pd.Timedelta(hours=16)
FLOW_HISTORY_HOURS = 72
WORKER = local()


def compact(frames, end):
    start = end - PAST
    return {ticker: slim for ticker, full in frames.items() if not (slim := full.loc[start:]).empty}


def save(frames, parity, path=CACHE):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        joblib.dump({"frames": frames, "adapter_recipe": feed.build_recipe(), "parity": parity}, temp, compress=3)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def build():
    with threadpool_limits(limits=4):
        _, onboard, memes = feed.metadata()
        frames = feed.backtest.b2.load_dir(feed.history_source, "binance_*_1h.csv")
        if feed.candle_delta.is_file():
            for ticker, additional in joblib.load(feed.candle_delta).items():
                old = frames.get(ticker)
                frames[ticker] = additional if old is None else pd.concat([old, additional.loc[additional.index > old.index.max()]])
        end = frames["BTC"].index.max()
        slim = compact(frames, end)
        begin = end - SCAN_LOOKBACK
        original, original_states = feed.test_panel(frames, onboard, memes, begin, end)
        candidate, candidate_states = feed.test_panel(slim, onboard, memes, begin, end)
        pd.testing.assert_frame_equal(original_states, candidate_states, check_exact=False, rtol=1e-9, atol=1e-9)
        pd.testing.assert_frame_equal(feed.candidate_rows(original, original_states), feed.candidate_rows(candidate, candidate_states),
                                      check_exact=False, rtol=1e-9, atol=1e-9)
    parity = {"last_closed_hour_start_kst": end.isoformat(), "market_hours_compared": len(original_states),
              "candidate_rows_compared": len(feed.candidate_rows(original, original_states)), "kept_days": PAST.days}
    save(slim, parity)
    print("Hourly warm history parity", parity, flush=True)
    return parity


def active_contracts(session, catalog, onboard, memes, end, *, symbols=None):
    if symbols is None:
        symbols = feed.public(session, "/fapi/v1/exchangeInfo")["symbols"]
    active = {record["symbol"] for record in symbols if record.get("quoteAsset") == "USDT"
              and record.get("contractType") == "PERPETUAL" and record.get("status") == "TRADING"}
    age_limit = end - pd.Timedelta(days=feed.backtest.b4.AGE_D)
    return {symbol: record["coin"] for symbol, record in catalog.items() if symbol in active and record["coin"] in onboard
            and record["coin"] not in memes and record["coin"] not in feed.backtest.b3.STABLES
            and not feed.backtest.b3.is_multiplier(record["coin"]) and onboard[record["coin"]] <= age_limit}


def update_one(task):
    symbol, ticker, old, end = task
    if old is None or old.empty:
        return ticker, None, "missing_warm_history"
    history = pd.date_range(end=end, periods=FLOW_HISTORY_HOURS, freq="h")
    by_flow = old.get(feed.FLOW_COLUMN, pd.Series(dtype=float)).reindex(history)
    missing = history[by_flow.isna()]
    if not len(missing) and old.index.max() >= end:
        return ticker, None, None
    if not hasattr(WORKER, "session"):
        WORKER.session = requests.Session()
    try:
        start = min(old.index.max() + feed.HOUR, missing[0]) if len(missing) else old.index.max() + feed.HOUR
        fresh = feed.fetch_bars(WORKER.session, symbol, start, end, with_flow=True)
    except (requests.RequestException, KeyError, ValueError, RuntimeError) as error:
        return ticker, None, str(error)
    common = fresh.index.intersection(old.index)
    previous_quotes = old.loc[common].reindex(columns=feed.QUOTES)
    quote_match = np.isclose(previous_quotes, fresh.loc[common, feed.QUOTES], rtol=1e-12, atol=1e-12).all(axis=1)
    matches = common[quote_match]
    combined = pd.concat([old, fresh.loc[~fresh.index.isin(old.index)]]).sort_index()
    combined.loc[matches, feed.FLOW_COLUMN] = fresh.loc[matches, feed.FLOW_COLUMN]
    return ticker, combined.loc[end - PAST:], None


def scan(path=CACHE, *, market_metadata=None):
    started = time.monotonic()
    saved = joblib.load(path)
    if saved["adapter_recipe"] != feed.build_recipe():
        raise ValueError("Warm history must be revalidated against the current candle adapter")
    frames = saved["frames"]
    catalog, onboard, memes = feed.metadata()
    with requests.Session() as http:
        exchange = pd.to_datetime(int(feed.public(http, "/fapi/v1/time")["serverTime"]), unit="ms") + pd.Timedelta(hours=9)
        signal = min(kst_now(), exchange).floor("h")
        end = signal - feed.HOUR
        symbols = feed.public(http, "/fapi/v1/exchangeInfo")["symbols"]
        active = active_contracts(http, catalog, onboard, memes, end, symbols=symbols)
        if market_metadata is not None:
            market_metadata["exchange_symbols"] = symbols
    work = [(symbol, ticker, frames.get(ticker), end) for symbol, ticker in active.items()]
    updated, failures = 0, {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for ticker, latest, failure in pool.map(update_one, work):
            if failure:
                failures[ticker] = failure
            elif latest is not None:
                frames[ticker] = latest
                updated += 1
        retry = [task for task in work if task[1] in failures and failures[task[1]] != "missing_warm_history"]
        for ticker, latest, failure in pool.map(update_one, retry):
            if failure:
                failures[ticker] = failure
            else:
                failures.pop(ticker, None)
                if latest is not None:
                    frames[ticker] = latest
                    updated += 1
    state = {"signal_clock_kst": signal.isoformat(), "contracts": len(active), "updated_contracts": updated,
             "missing_contracts": len(failures), "failure_examples": dict(list(failures.items())[:8]), "warm_cache_parity": saved["parity"]}
    if not failures and active:
        with threadpool_limits(limits=4):
            panel, regimes = feed.test_panel(frames, onboard, memes, end - SCAN_LOOKBACK, end)
            candidates = feed.candidate_rows(panel, regimes)
    else:
        candidates = None
    state["scan_elapsed_seconds"] = round(time.monotonic() - started, 3)
    return signal, candidates, catalog, frames, state
