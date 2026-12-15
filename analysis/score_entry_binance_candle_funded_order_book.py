"""Compare fixed historical Binance depth-imbalance cuts on disjoint funded positions."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from zipfile import BadZipFile

import pandas as pd
import requests

import score_entry_binance_candle_funded_liquidity_loss_score as liquidity
import score_entry_binance_candle_funded_top_sides as top
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


STUDY = top.STUDY
OUT = top.OUT.with_stem("score_entry_binance_candle_funded_order_book")
ARCHIVE = "https://data.binance.vision/data/futures/um/daily/bookDepth"
BANDS = (0.20, 1.0)
CUTS = (0.0, 0.10, 0.20)
READ_AT = pd.Timedelta(minutes=2)
MAX_AGE = pd.Timedelta(seconds=30)


def read_depth_day(contract, day, bands):
    response = requests.get(f"{ARCHIVE}/{contract}/{contract}-bookDepth-{day}.zip", timeout=(5, 15))
    response.raise_for_status()
    raw = response.content
    rows = pd.read_csv(BytesIO(raw), compression="zip", usecols=["timestamp", "percentage", "notional"], parse_dates=["timestamp"])
    readings = rows.loc[rows.percentage.abs().isin(bands)].pivot(index="timestamp", columns="percentage", values="notional")
    return sha256(raw).hexdigest(), readings.sort_index()


def read_day(contract, day, offers):
    digest, readings = read_depth_day(contract, day, BANDS)
    snapshots = []
    for offer in offers.itertuples():
        window = readings.loc[offer.read_at - MAX_AGE:offer.read_at]
        for band in BANDS:
            if not {-band, band}.issubset(window.columns):
                continue
            paired = window[[-band, band]].dropna()
            if paired.empty:
                continue
            selected = paired.iloc[-1]
            bid, ask = selected[-band], selected[band]
            if not 0 <= min(bid, ask) <= max(bid, ask) < float("inf") or bid + ask <= 0:
                continue
            snapshots.append({"position": offer.position, "band_pct_per_side": band, "snapshot_utc": selected.name,
                              "bid_notional": bid, "ask_notional": ask})
    return digest, snapshots


def measure(selected, base):
    evidence = liquidity.contrast(selected, base)
    evidence["passes_55_profit_and_omissions"] = (
        evidence["passes_profit_win_floor_and_month_omissions"] and STUDY.frontier.robust_at_cost(selected)
        and all(month["net_delta_pct"] > 0 for month in evidence["omit_each_month"].values()))
    return evidence


def compare(pool, snapshots):
    coverage, results = {}, {}
    for band in BANDS:
        available = snapshots.loc[snapshots.band_pct_per_side.eq(band)]
        matched = pool.merge(available, on="position", validate="one_to_one")
        direction = matched.verdict.map({"LONG": 1, "SHORT": -1})
        matched["depth_imbalance"] = direction * (matched.bid_notional - matched.ask_notional) / (
            matched.bid_notional + matched.ask_notional)
        band_key = str(band)
        coverage[band_key] = {"covered": len(matched), "eligible": len(pool), "by_regime_side": {
            f"{state}/{side}": {"covered": int(rows.position.isin(matched.position).sum()), "eligible": len(rows)}
            for (state, side), rows in pool.groupby(["market_regime", "verdict"])}}
        results[band_key] = {"matched_score_order": {field: score_win_order(matched, field, liquidity.GROUPS)
                                                    for field in ("probability", "depth_imbalance")}, "cuts": {}}
        for cut in CUTS:
            selected = matched.loc[matched.depth_imbalance.ge(cut)]
            base = liquidity.original_at_selected_counts(matched, selected)
            pair = measure(selected, base)
            pair["by_regime_side"] = {f"{state}/{side}": measure(
                rows, base.loc[base.market_regime.eq(state) & base.verdict.eq(side)])
                for (state, side), rows in selected.groupby(["market_regime", "verdict"])}
            results[band_key]["cuts"][str(cut)] = pair
    return {"coverage": coverage, "results": results}


def sealed_calendars():
    raw_top, raw_transfer = (path.read_bytes() for path in (top.OUT, STUDY.OUT))
    orig, separate = map(json.loads, (raw_top, raw_transfer))
    costs = {key: orig[key] for key in ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")}
    kept_top = {side: [{key: row[key] for key in top.FIELDS} for row in rows] for side, rows in orig["settled_arms"].items()}
    kept_transfer = [{key: row[key] for key in STUDY.FIELDS} for row in separate["settled_orders"]]
    if (orig["status"] != "settled" or separate["status"] != "settled" or costs["score_floor"] != TARGET
            or any(separate[key] != value for key, value in costs.items())
            or STUDY.proof_hash(kept_top) != orig["seal_sha256"]
            or STUDY.proof_hash(kept_transfer) != separate["sealed_plan_sha256"]):
        raise ValueError("The two independent calendars must preserve their sealed forecasts, paid outcomes and common costs")
    source = pd.DataFrame([row for side in orig["settled_arms"].values() for row in side])
    transfer = pd.DataFrame(separate["settled_orders"])
    intervals = STUDY.CALIBRATION.history.intervals
    reserved = intervals(pd.DataFrame(orig["reserved_clocks"]))[["timestamp", "complete_at"]]
    arms = {"top_sides": intervals(source),
            "disjoint_archive": top.balanced.without_overlap(intervals(transfer), reserved)}
    sources = {"top_sides": sha256(raw_top).hexdigest(), "transfer": sha256(raw_transfer).hexdigest()}
    return arms, {**costs, "revision": orig["revision"]}, sources


def run():
    arms, settings, sources = sealed_calendars()
    offers = pd.concat({name: STUDY.AUDIT.BOOK(rows.loc[rows.probability.ge(TARGET)]) for name, rows in arms.items()},
                       names=["scope"]).reset_index(level="scope").reset_index(drop=True).rename_axis("position").reset_index()
    if (offers.net_pct.isna().any() or offers.duplicated(["signal_at", "contract"]).any()
            or set(offers.scope) != set(arms)):
        raise ValueError("Every tested candidate needs a nonoverlapping forecast and a verified four-hour outcome")
    if not (offers.signal_at + READ_AT).lt(offers.timestamp).all():
        raise ValueError("Each order book read must be earlier than the modeled entry")
    offers["read_at"] = offers.signal_at - pd.Timedelta(hours=9) + READ_AT
    downloads, snapshots, failed = {}, [], {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {(contract, day): pool.submit(read_day, contract, day, group)
                   for (contract, day), group in offers.groupby(["contract", offers.read_at.dt.strftime("%Y-%m-%d")])}
        for (contract, day), future in futures.items():
            key = f"{contract}/{day}"
            try:
                downloads[key], found = future.result()
                snapshots.extend(found)
            except requests.HTTPError as error:
                failed[key] = f"HTTP {error.response.status_code}"
            except (requests.RequestException, OSError, ValueError, KeyError, BadZipFile) as error:
                failed[key] = type(error).__name__
    observed = pd.DataFrame(snapshots, columns=["position", "band_pct_per_side", "snapshot_utc", "bid_notional", "ask_notional"])
    report = {name: compare(rows, observed) for name, rows in offers.groupby("scope")}
    repeated = [f"{band}/{cut}" for band in map(str, BANDS) for cut in map(str, CUTS)
                if all(result["results"][band]["cuts"][cut]["passes_55_profit_and_omissions"] for result in report.values())]
    contexts = {}
    for band in map(str, BANDS):
        for cut in map(str, CUTS):
            first, second = (result["results"][band]["cuts"][cut]["by_regime_side"] for result in report.values())
            for context in sorted(first.keys() & second.keys()):
                if first[context]["passes_55_profit_and_omissions"] and second[context]["passes_55_profit_and_omissions"]:
                    contexts.setdefault(context, []).append(f"{band}/{cut}")
    fields = ["position", "scope", "signal_at", "timestamp", "contract", "verdict"]
    receipts = observed.merge(offers[fields], on="position", validate="many_to_one").drop(columns="position")
    for column in ("signal_at", "timestamp", "snapshot_utc"):
        receipts[column] = receipts[column].map(lambda stamp: stamp.isoformat())
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "sources": sources,
                     "archive_url": ARCHIVE, "day_sha256": downloads, "unavailable_days": failed,
                     "readings": receipts.to_dict("records"),
                     "results": report, "passes_both_samples": repeated, "passes_both_samples_by_regime_side": contexts,
                     "protocol": "Use the latest exchange snapshot at or before the second minute after each previously sealed signal and at most 30 seconds old. "
                                 "Test fixed directional imbalance on either side of the midpoint. Prices and funding are unchanged. "
                                 "Controls use the highest original probability at identical cohort, month, regime, side and count among observed candidates. "
                                 "Archive band totals measure displayed notional and differ from a public snapshot capped at twenty price levels."})
    print("Order book coverage", {name: {band: (item["covered"], item["eligible"]) for band, item in value["coverage"].items()}
                                  for name, value in report.items()}, flush=True)
    print("Passed both samples", repeated, "unavailable contract-days", len(failed), flush=True)


if __name__ == "__main__":
    run()
