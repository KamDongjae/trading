"""Compare hourly and delayed-minute direction labels on the same training rows."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_quarterly_refit as quarterly
import score_entry_binance_marginal_minute as minute
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


REF, STUDY, cross, refit = quarterly.REF, quarterly.STUDY, quarterly.cross, quarterly.refit
OUT = quarterly.OUT.with_stem("score_entry_binance_candle_minute_label_refit")
MINUTE = pd.Timedelta(minutes=1)
HOURLY = "quarterly_matched_hourly"
DELAYED = "quarterly_matched_minute"
ARMS = (quarterly.RAW, quarterly.FROZEN, HOURLY, DELAYED)


def cache_path(contract, day):
    digest = sha256(f"{contract}-1m-{day}.zip".encode()).hexdigest()
    return minute.CACHE / f"{digest}.zip"


def read_quotes(task):
    (contract, day), requests = task
    try:
        tape = minute.day_prices(cache_path(contract, day).read_bytes())
    except (BadZipFile, OSError, ValueError):
        return pd.Series(dtype=float), False
    bars = tape.reindex(requests.stamp)
    amounts = np.where(requests.field.eq("entry"), bars.open, bars.close)
    good = bars.volume.gt(0.) & np.isfinite(amounts) & (amounts > 0.)
    return pd.Series(np.where(good, amounts, np.nan), index=requests.index), True


def minute_labels(panel, held, terms, *, archive_paths=None):
    windows = panel[["signal_at", "timestamp", "complete_at"]].drop_duplicates()
    if not (windows.timestamp.eq(windows.signal_at) & (windows.complete_at - windows.timestamp).eq(
            terms["hold_minutes"] * MINUTE)).all():
        raise ValueError("The reference training rows must use the same holding duration")
    delay = terms["entry_delay_minutes"] * MINUTE
    shifted = windows.assign(timestamp=windows.timestamp + delay, complete_at=windows.complete_at + delay)
    disjoint = cross.dense.windows.separate_from(shifted, held[REF.WINDOW])
    candidate = panel.loc[panel.signal_at.isin(disjoint.signal_at)].copy()
    candidate["timestamp"] += delay
    candidate["complete_at"] += delay
    paths = {path.stem for path in minute.CACHE.glob("*.zip")} if archive_paths is None else archive_paths
    points = pd.concat([candidate[["contract"]].assign(stamp=stamps, field=field) for field, stamps in
                        (("entry", candidate.timestamp), ("exit", candidate.complete_at - MINUTE))])
    points = points.rename_axis("row").reset_index()
    points["day"] = (points.stamp - minute.KST).dt.strftime("%Y-%m-%d")
    days = points[["contract", "day"]].drop_duplicates()
    cached = [cache_path(contract, day).stem in paths for contract, day in days.itertuples(index=False, name=None)]
    possible = points.merge(days.loc[cached], on=["contract", "day"], how="inner", validate="many_to_one")
    possible = possible.loc[possible.groupby("row").field.transform("size").eq(2)].reset_index(drop=True)
    tasks = possible.groupby(["contract", "day"], sort=True)
    print("Reading", tasks.ngroups, "local contract-days for", possible.row.nunique(), "paired label candidates", flush=True)
    amounts = []
    damaged = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for count, (quotes, success) in enumerate(pool.map(read_quotes, tasks), 1):
            amounts.append(quotes)
            damaged += not success
            if count % 2500 == 0:
                print(count, "of", tasks.ngroups, "contract-days checked", flush=True)
    if not amounts:
        raise ValueError("No local minute archives cover both endpoints of the matched training rows")
    priced = possible.assign(quote=pd.concat(amounts)).pivot(index="row", columns="field", values="quote").dropna()
    paired = candidate.loc[priced.index].assign(minute_ratio=priced.exit / priced.entry)
    return paired, {"hourly_rows": len(panel), "rows_after_shifted_overlap_exclusion": len(candidate),
                    "with_both_days_cached": possible.row.nunique(), "contract_days_read": tasks.ngroups,
                    "damaged_or_unreadable": damaged, "paired_traded_endpoints": len(paired)}


def label_sign(ratio):
    change = ratio - 1.
    return np.sign(change.where(change.abs().gt(cross.depth.RAW.FLAT_TOLERANCE), 0.))


def forecasts(held, registration, terms, hashes):
    observed = kst_now()
    market = STUDY.PAYOFF.funded.market_history(observed, start=cross.START)
    offered = quarterly.full_features(held, market)
    panel, hourly_digest = quarterly.closed_panel(held, market)
    paired, coverage = minute_labels(panel, held, terms)
    frozen, costs = registration["raw_models"]
    predictions = {name: [] for name in ARMS}
    receipts = {}
    with threadpool_limits(limits=2):
        for start, stop in zip(quarterly.CUTS, (*quarterly.CUTS[1:], pd.Timestamp("2027-01-01")), strict=True):
            beginning = start - pd.DateOffset(years=1)
            known = paired.loc[paired.signal_at.ge(beginning) & paired.complete_at.lt(start)]
            block = offered.loc[offered.signal_at.ge(start) & offered.signal_at.lt(stop)]
            hourly, before = refit.direction_fit(known, start, beginning)
            delayed, after = refit.direction_fit(known.assign(proxy_price_ratio=known.minute_ratio), start, beginning)
            if start == REF.START:
                frozen_hourly = hourly
            fields = [*REF.KEYS, *REF.WINDOW, "proxy_price_ratio", "minute_ratio"]
            receipts[start.isoformat()] = {"hourly_fit": before, "minute_fit": after,
                "rows_with_different_direction": int(label_sign(known.proxy_price_ratio).ne(label_sign(known.minute_ratio)).sum()),
                "matched_labels_sha256": STUDY.proof_hash(cross.RECORD(known.sort_values(REF.KEYS), fields))}
            for name, fit in zip(ARMS, (frozen, frozen_hourly, hourly, delayed), strict=True):
                predictions[name].append(refit.quote_forecast(block, fit, costs))
            print(start.date(), len(known), "paired labels;", receipts[start.isoformat()]["rows_with_different_direction"],
                  "directions changed by delay;", len(block), "held contracts scored", flush=True)
    rated = {name: pd.concat(parts).sort_index() for name, parts in predictions.items()}
    raw = rated[quarterly.RAW]
    fields = ["probability", "price_up_probability", "price_down_probability"]
    if not raw.verdict.equals(held.verdict) or not np.allclose(raw[fields], held[fields], atol=1.e-10, rtol=0.):
        raise ValueError("Reproduce the registered forecasts before comparing minute-trained scores")
    plan = {name: cross.RECORD(rows, quarterly.FIELDS) for name, rows in rated.items()}
    return {**terms, "status": "forecasts_sealed", "observed_at_kst": observed.isoformat(), "sources": hashes,
            "coverage": coverage, "training": receipts, "hourly_windows_sha256": hourly_digest,
            "held_windows_sha256": held_digest(held), "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}


def held_digest(held):
    return STUDY.proof_hash(cross.RECORD(held, [*REF.KEYS, *REF.WINDOW]))


def run():
    held, registration, terms, hashes, _, _ = quarterly.inputs()
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
    else:
        report = forecasts(held, registration, terms, hashes)
        write_json(OUT, report)
    if (report["sources"] != hashes or any(report[k] != value for k, value in terms.items())
            or set(report["plan"]) != set(ARMS) or report["held_windows_sha256"] != held_digest(held)
            or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]):
        raise ValueError("Use the previously sealed forecasts on the same original exact held contracts")
    evidence = quarterly.evaluate(held, report)
    write_json(OUT, {**report, "status": "historical_validation", "evidence": evidence,
        "evidence_sha256": STUDY.proof_hash(evidence),
        "scope": "Use the intersection of locally retained minute archives and closed-hour training rows. Keep the exact same "
                 "pre-signal features, training contracts and dates, model parameters, and registered cost calibration. Compare "
                 "hourly price direction against the fifth-minute open to final-minute close labels at quarterly refits. Exclude "
                 "all training holds that overlap the 2026 evaluation holds before and after alignment. Minute training labels "
                 "use traded endpoints and omit funding. Exact funded outcome comparisons use the original sealed receipts. Local "
                 "archive availability can affect training representation. Six-hour admission remains subject to forward confirmation."})
    for name, result in evidence["comparisons"]["all"].items():
        match = result["same_original_55_clocks"]
        paid = match["trial"]
        print(name, result["directions_and_actual_win_rate"]["hits"], "price hits;", paid["wins"], "/", paid["n"],
              "wins on original 55-point clocks;", round(paid["sum_net_pct"], 2), "net return points", flush=True)


if __name__ == "__main__":
    run()
