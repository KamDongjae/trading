"""Test known funding carry on the same funded Binance direction pairs."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from zipfile import BadZipFile

import joblib
import numpy as np
import pandas as pd
import requests

import score_entry_binance_candle_funded_joint_exclusive_direction as exclusive
import score_entry_binance_candle_funding as funding
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


BASE, CHOICE, PRIOR, SCORE, STUDY = exclusive.BASE, exclusive.CHOICE, exclusive.PRIOR, exclusive.SCORE, exclusive.STUDY
CONTEXT, SHADOW = exclusive.experiment.context, exclusive.shadow
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_joint_carry")
LOOKBACK = pd.Timedelta(hours=24)
HOUR = pd.Timedelta(hours=1)
LEVELS = ("funding_known", "prior_rate_bps", "prior_rate_vs_btc_bps", "prior_24h_bps", "funding_age_hours")
TIMING = ("regular_interval", "payment_within_hold", "projected_cost_bps")
CARRY_LEVELS = [f"{side}_{key}" for side in ("long", "short") for key in LEVELS]
CARRY_ALL = [*CARRY_LEVELS, *(f"{side}_{key}" for side in ("long", "short") for key in TIMING)]
METHODS = ("exclusive", "funding_levels", "funding_clock")
FLOORS = (0., .75)


def tapes(paid):
    requests_table = paid[["contract", "ticker", "signal_at"]].drop_duplicates()
    btc = requests_table[["signal_at"]].drop_duplicates().assign(contract="BTCUSDT", ticker="BTC")
    requested = pd.concat([requests_table, btc], ignore_index=True)
    catalog_path = funding.ARCHIVE.ROOT / "history_binance" / "_symbols.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8-sig"))
    coin_contracts = {}
    for contract, metadata in catalog.items():
        coin_contracts.setdefault(metadata["coin"], set()).add(contract)
    local, months = {}, set()
    for contract, rows in requested.groupby("contract"):
        if rows.ticker.nunique() != 1:
            raise ValueError("Funding history must use each exact original USD-M contract")
        coin = rows.ticker.iat[0]
        rates = (funding.local_rates(coin) if coin_contracts.get(coin) == {contract}
                 else pd.Series(dtype=float, index=pd.DatetimeIndex([])))
        local[contract] = rates
        needed = rows.signal_at if rates.empty else rows.loc[rows.signal_at.lt(rates.index.min() + LOOKBACK), "signal_at"]
        utc = needed - funding.KST
        for month in pd.concat([utc, utc - LOOKBACK]).dt.to_period("M").astype(str).unique():
            months.add((contract, month))
    archive = {contract: {} for contract in local}
    missing = {}
    funding.CACHE.mkdir(parents=True, exist_ok=True)

    def acquire(key):
        try:
            _, rates = funding.archive_month(key, funding.CACHE)
            return key, rates, None if rates is not None else "archive_month_missing"
        except (OSError, BadZipFile, ValueError, requests.RequestException) as failure:
            return key, None, str(failure)

    print(f"Checking {len(months)} exact-contract funding archives", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for number, ((contract, month), rates, reason) in enumerate(pool.map(acquire, sorted(months)), 1):
            if rates is None:
                missing[f"{contract}/{month}"] = reason
            else:
                archive[contract][month] = rates
            if number % 100 == 0:
                print(f"Funding archives checked {number} of {len(months)}", flush=True)
    combined = {}
    for contract, parts in archive.items():
        current = local[contract]
        current = current.loc[~(current.index - funding.KST).strftime("%Y-%m").isin(parts)]
        timeline = pd.concat([current, *parts.values()]).sort_index()
        combined[contract] = timeline.loc[~timeline.index.duplicated(keep="last")]
    return combined, {"contract_tapes": len(combined), "archive_month_checks": len(months), "unavailable_months": missing}


def prior_features(tape, signals, entries, exits, sign):
    values = {key: np.zeros(len(signals)) for key in (*LEVELS, *TIMING)}
    history = tape.index
    endpoint = history.searchsorted(signals, side="left")
    beginning = history.searchsorted(signals - LOOKBACK, side="left")
    rates = tape.to_numpy() * 10000.
    for i, (first, stop) in enumerate(zip(beginning, endpoint, strict=True)):
        if first == stop:
            continue
        last_stamp = history[stop - 1]
        values["funding_known"][i] = 1.
        values["prior_rate_bps"][i] = sign * rates[stop - 1]
        values["prior_24h_bps"][i] = sign * rates[first:stop].sum()
        values["funding_age_hours"][i] = (signals[i] - last_stamp) / HOUR
        if stop - first < 3:
            continue
        intervals = history[stop - 3:stop].to_series().diff().dropna()
        recent = intervals.iat[-1]
        projected = last_stamp + recent
        stable = recent >= HOUR and (intervals.max() - intervals.min()) <= pd.Timedelta(minutes=1) and projected >= signals[i]
        if not stable:
            continue
        values["regular_interval"][i] = 1.
        count = sum(entries[i] < projected + k * recent < exits[i] for k in range(1 + int((exits[i] - signals[i]) / recent)))
        values["payment_within_hold"][i] = count
        values["projected_cost_bps"][i] = count * sign * rates[stop - 1]
    return values


def attach(book, funding_tapes):
    btc_series = funding_tapes["BTCUSDT"]
    signals = pd.DatetimeIndex(book.signal_at)
    combined = {}
    for side, sign in (("long", 1.), ("short", -1.)):
        fields = []
        for contract, rows in book.groupby(f"{side}_contract", sort=False):
            times = pd.DatetimeIndex(rows.signal_at)
            own = prior_features(funding_tapes[contract], times, pd.DatetimeIndex(rows.timestamp), pd.DatetimeIndex(rows.complete_at), sign)
            market = sign * 10000. * funding.latest_rate(btc_series, times)
            own["prior_rate_vs_btc_bps"] = np.where((own["funding_known"] == 1.) & np.isfinite(market), own["prior_rate_bps"] - market, 0.)
            fields.append(pd.DataFrame(own, index=rows.index).add_prefix(f"{side}_"))
        combined[side] = pd.concat(fields).reindex(book.index)
    return book.join([combined["long"], combined["short"]]).assign(
        btc_prior_visible=np.isfinite(funding.latest_rate(btc_series, signals)))


def run():
    directional_raw, rare_raw = (path.read_bytes() for path in (PRIOR.OUT, CONTEXT.rare.OUT))
    source, rare = map(json.loads, (directional_raw, rare_raw))
    parent = SHADOW.load(joblib.load(SHADOW.universe.PLAN)["metadata"])
    if parent is None:
        raise ValueError("Use the existing frozen joint price and direction predictor")
    plan = parent["metadata"]
    if (plan["directional_source_sha256"] != sha256(directional_raw).hexdigest() or plan["replay_sha256"] != sha256(rare_raw).hexdigest()
            or rare["sources"]["directional"] != plan["directional_source_sha256"] or plan["expanded_revision"] != source["expanded_revision"]
            or any(item["status"] != "settled" or any(plan[key] != item[key] for key in SHADOW.universe.COSTS) for item in (source, rare))):
        raise ValueError("Preserve the same archives and funded-cost labels for both direction scores")
    paid = CONTEXT.observations(source, rare)
    payments, audit = tapes(paid)
    book = attach(CHOICE.pair(CHOICE.rescore.inputs(paid)), payments)
    earlier = book.loc[book.calendar.eq("prior_2025")]
    held = book.loc[~book.calendar.eq("prior_2025")]
    boundary = SCORE.REPLAY.BEFORE_2026
    fit = SCORE.fit_receipt(earlier, boundary)
    if fit != plan["fit"] or set(held.calendar) != set(PRIOR.CALENDARS[1:]):
        raise ValueError("Keep both separate evaluation calendars past the same frozen training period")
    base, counts = exclusive.learn(earlier, boundary)
    levels, _ = exclusive.learn(earlier, boundary, fields=[*CHOICE.INPUTS, *CARRY_LEVELS])
    timed, _ = exclusive.learn(earlier, boundary, fields=[*CHOICE.INPUTS, *CARRY_ALL])
    predictions = {**exclusive.predict(base, held), METHODS[1]: exclusive.predict(levels, held)["exclusive"],
                   METHODS[2]: exclusive.predict(timed, held)["exclusive"]}
    scored = exclusive.remap(CHOICE.forecast(parent["model"], held), predictions)
    results = {}
    for calendar, group in scored.groupby("calendar"):
        markets = {"all": group, **{state: group.loc[group.market_regime.eq(state)] for state in SCORE.STATES}}
        results[calendar] = {state: {method: {f"{floor:.2f}": exclusive.compare(sample, method, floor) for floor in FLOORS}
                                     for method in (BASE, *METHODS)} for state, sample in markets.items()}
    def beats_without_carry(arms, method, cut):
        candidate = arms[method][cut]
        changed = candidate["on_original_same_clocks"]
        control = arms[METHODS[0]][cut]["on_original_same_clocks"]
        omissions = changed["omit_month_net_delta_pct"]
        return (candidate["passes_with_same_count_improvement"] and changed["net_delta_pct"] > control["net_delta_pct"]
                and all(delta > control["omit_month_net_delta_pct"][month] for month, delta in omissions.items()))

    passing = {state: [f"{method}/{floor:.2f}" for method in METHODS[1:] for floor in FLOORS
                       if all(beats_without_carry(item[state], method, f"{floor:.2f}") for item in results.values())]
               for state in SCORE.STATES}
    coverage = {calendar: {"clocks": len(group), "both_prior_rates": int((group.long_funding_known.eq(1.) & group.short_funding_known.eq(1.)).sum()),
                           "btc_prior_visible": int(group.btc_prior_visible.sum()),
                           "both_intervals_inferred": int((group.long_regular_interval.eq(1.) & group.short_regular_interval.eq(1.)).sum())}
                for calendar, group in book.groupby("calendar")}
    features = book[["signal_at", "long_contract", "short_contract", "btc_prior_visible", *CARRY_ALL]].to_json(orient="records", date_format="iso")
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *SHADOW.universe.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "joint_revision": plan["revision"], "fit": {**fit, **counts},
                     "prior_funding_feature_sha256": sha256(features.encode()).hexdigest(),
                     "funding_coverage": coverage, "archive_audit": audit, "heldout_results": results, "passes_both_calendars_by_regime": passing,
                     "protocol": ("Use only funding rates with public settlement timestamps strictly before each signal. "
                                  "Infer the next funding timestamp only from two regular past intervals, never the actual future payment. "
                                  "Fit 2025 exclusive directions with and without prior funding and compare both 2026 quote tapes. "
                                  "Keep the same paired winners, fees, slippage, actual held funding, and original probability of any or both wins.")})
    print("Paired carry coverage", coverage, "passes by regime", passing, flush=True)


if __name__ == "__main__":
    run()
