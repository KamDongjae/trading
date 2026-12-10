"""Audit fixed four-hour returns with the actual USD-M funding settlements."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import score_entry_binance_candle_funding_protective_exits as archive
import score_entry_binance_candle_funding_recent_holdout as recent
from score_entry_context import SLIP, entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


FUNDING = recent.funding
OUTPUT = recent.OUTPUT.with_name("score_entry_binance_candle_funding_cashflow.json")
MAX_PRIOR_AGE = FUNDING.funding.MAX_AGE
OUTSIDE = pd.Timedelta(hours=9)
BOUNDARY = pd.Timedelta(minutes=1)
PAYING_CUTS_BPS = (5., 10., 25.)
SIDE = {"LONG": 1, "SHORT": -1}
CASH_FIELDS = ("funding_pct", "all_in_net_pct", "payments_while_open", "mark_open_estimates",
               "prior_paying_rate_bps", "last_prior_payment_kst", "error")
MARK_API = "https://fapi.binance.com/fapi/v1/markPriceKlines"


def epoch_ms(at):
    return (at - FUNDING.funding.KST).value // 10**6


def read_events(contract, start, end):
    parameters = {"symbol": contract, "startTime": epoch_ms(start), "endTime": epoch_ms(end), "limit": 100}
    for attempt in range(2):
        response = None
        try:
            response = requests.get(FUNDING.FUNDING_API, params=parameters, timeout=(4, 8))
            response.raise_for_status()
            entries = response.json()
            if not isinstance(entries, list) or len(entries) >= parameters["limit"]:
                raise ValueError(f"Incomplete funding response for {contract}")
            break
        except (requests.RequestException, ValueError):
            if attempt or (response is not None and response.status_code in (418, 429)):
                raise
    events = {}
    for event in entries:
        stamp = int(event["fundingTime"])
        rate = float(event["fundingRate"])
        raw_mark = event.get("markPrice")
        mark = float(raw_mark) if raw_mark not in ("", None) else np.nan
        if (event["symbol"] != contract or not parameters["startTime"] <= stamp <= parameters["endTime"]
                or not np.isfinite(rate) or (raw_mark not in ("", None) and (not np.isfinite(mark) or mark <= 0.))):
            raise ValueError(f"Unexpected funding event for {contract}")
        key = pd.Timestamp(stamp, unit="ms") + FUNDING.funding.KST
        if key in events:
            raise ValueError(f"Duplicate funding time for {contract}")
        events[key] = rate, mark
    return pd.DataFrame.from_dict(events, orient="index", columns=["rate", "mark"]).sort_index()


def mark_open(contract, stamp):
    minute = stamp.floor("min")
    if stamp - minute > pd.Timedelta(seconds=1):
        raise ValueError("A missing settlement mark falls outside the first second of its minute")
    start = epoch_ms(minute)
    response = requests.get(MARK_API, params={"symbol": contract, "interval": "1m", "startTime": start,
                                             "endTime": start + 59_999, "limit": 1}, timeout=(4, 8))
    response.raise_for_status()
    bars = response.json()
    if not isinstance(bars, list) or len(bars) != 1 or bars[0][0] != start or bars[0][6] != start + 59_999:
        raise ValueError("The mark candle does not match the settlement minute")
    value = float(bars[0][1])
    if not np.isfinite(value) or value <= 0.:
        raise ValueError("The settlement-minute mark candle has an invalid open")
    return value


def cashflows(row, entry, events, *, require_after, fill_missing_mark=mark_open):
    # Public settlement times can differ slightly from individual account postings.
    if (events.empty or events.index.min() >= row.timestamp or (require_after and events.index.max() <= row.complete_at)):
        raise ValueError("The public payment history could not establish coverage for the position")
    near_open = (abs(events.index - row.timestamp) <= BOUNDARY).any()
    near_exit = (abs(events.index - row.complete_at) <= BOUNDARY).any()
    if near_open or near_exit:
        raise ValueError("A public funding time is within one minute of a modeled fill")
    cash = events.loc[(events.index > row.timestamp) & (events.index < row.complete_at)].copy()
    missing = cash.index[cash.mark.isna()]
    for stamp in missing:
        cash.at[stamp, "mark"] = fill_missing_mark(row.contract, stamp)
    previous = events.loc[(events.index < row.signal_at) & (events.index >= row.signal_at - MAX_PRIOR_AGE), "rate"]
    side = SIDE[row.verdict]
    adjusted_entry = entry * (1 + side * SLIP)
    if not (np.isfinite(adjusted_entry) and adjusted_entry > 0.):
        raise ValueError("Invalid modeled entry price")
    result = -100 * side * float((cash.rate * cash.mark).sum()) / adjusted_entry
    return {"funding_pct": result, "all_in_net_pct": row.net_pct + result, "payments_while_open": len(cash),
            "mark_open_estimates": len(missing),
            "prior_paying_rate_bps": float(10_000 * side * previous.iat[-1]) if len(previous) else None,
            "last_prior_payment_kst": previous.index[-1].isoformat() if len(previous) else None}


def audit(rows, prices, source_clock, *, archived):
    def resolve(item):
        key, row = item
        if key not in prices:
            return key, {"error": "missing verified traded price path"}
        entry, exit = prices[key]
        try:
            _, net = entry_returns(pd.Series([row.verdict]), entry, exit)
            if not np.isclose(net.iat[0], row.net_pct, atol=1e-10, rtol=0.):
                raise ValueError("The traded prices do not reproduce the published four-hour P&L")
            start = row.signal_at - MAX_PRIOR_AGE
            end = min(row.complete_at + OUTSIDE, source_clock)
            if end < row.complete_at + BOUNDARY:
                raise ValueError("The position has no post-exit funding coverage yet")
            events = read_events(row.contract, start, end)
            return key, cashflows(row, entry, events, require_after=archived)
        except (KeyError, requests.RequestException, ValueError) as failure:
            return key, {"error": str(failure)}

    print("Auditing public funding events for", len(rows), "fixed positions", flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        outcomes = dict(pool.map(resolve, rows.iterrows()))
    details = pd.DataFrame.from_records(list(outcomes.values()), index=rows.index, columns=CASH_FIELDS)
    return rows.join(details, validate="one_to_one")


def comparison(rows):
    known = rows.loc[rows.all_in_net_pct.notna()]
    if len(known):
        nominal = observed_target(known.net_pct)
        settled = observed_target(known.all_in_net_pct)
        wins_to_losses = int((known.net_pct.gt(0.) & known.all_in_net_pct.le(0.)).sum())
        losses_to_wins = int((known.net_pct.le(0.) & known.all_in_net_pct.gt(0.)).sum())
        funding = float(known.funding_pct.sum())
    else:
        nominal = settled = observed_target(pd.Series(dtype=float))
        wins_to_losses = losses_to_wins = 0
        funding = 0.
    return {"source_count": len(rows), "compared_count": len(known), "payments": int(known.payments_while_open.sum()),
            "estimated_mark_count": int(known.mark_open_estimates.sum()),
            "price_costs_only": nominal, "with_funding": settled, "funding_sum_pct": funding,
            "wins_to_nonwins": wins_to_losses, "nonwins_to_wins": losses_to_wins}


def summarize(rows):
    all_trades = comparison(rows)
    no_month = {month.isoformat(): comparison(rows.loc[rows.block_start.ne(month)])
                for month in sorted(rows.block_start.unique())}
    passes = (len(rows) >= MIN_CALIBRATION and all_trades["compared_count"] == len(rows) and len(no_month) >= 2
              and not all_trades["estimated_mark_count"]
              and all(period["with_funding"]["meets_55_and_positive_net_in_this_sample"]
                      for period in (all_trades, *no_month.values())))
    return {"all": all_trades, "omitting_each_month": no_month, "passes_55_and_positive_net_with_funding": bool(passes),
            "by_market_and_side": {f"{market}/{side}": comparison(part)
                                   for (market, side), part in rows.groupby(["market_regime", "verdict"])}}


def cut_diagnostics(rows):
    eligible = rows.loc[rows.prior_paying_rate_bps.notna()]
    return {"with_prior_rate": len(eligible), "baseline": comparison(eligible),
            "veto_if_prior_paying_rate_at_least_bps": {
                f"{cut:g}": comparison(eligible.loc[eligible.prior_paying_rate_bps.lt(cut)]) for cut in PAYING_CUTS_BPS}}


def receipts(rows):
    fields = ["signal_at", "ticker", "contract", "market_regime", "verdict", "probability", "net_pct",
              *CASH_FIELDS]
    view = rows.reindex(columns=fields).assign(signal_at=lambda frame: frame.signal_at.map(pd.Timestamp.isoformat)).astype(object)
    return view.where(view.notna(), None).to_dict("records")


def recent_positions(raw):
    rows = pd.DataFrame(raw["signals"])
    for key in ("signal_at", "timestamp", "complete_at", "block_start"):
        rows[key] = pd.to_datetime(rows[key])
    catalog, _, _ = recent.history.feed.metadata()
    row_contract = {entry["coin"]: contract for contract, entry in catalog.items()}
    rows["contract"] = rows.ticker.map(row_contract)
    observed = recent.kst_now()
    period = raw["hold_minutes"]

    def quote(row):
        if pd.isna(row.contract):
            return row.Index, None
        try:
            tape = recent.acquire(row.contract, row.timestamp, observed, period, ranges=True)
            if len(tape) != period or min(tape.volume.iloc[[0, -1]]) <= 0.:
                return row.Index, None
            return row.Index, (float(tape.open.iat[0]), float(tape.close.iat[-1]))
        except (requests.RequestException, RuntimeError, ValueError):
            return row.Index, None

    with ThreadPoolExecutor(max_workers=6) as pool:
        prices = {index: values for index, values in pool.map(quote, rows.itertuples()) if values is not None}
    return rows, prices


def main(proposal_cache, baseline_cache, expanded_cache):
    references, books = archive.entry_books(proposal_cache, baseline_cache, expanded_cache)
    combined = pd.concat(books.values())
    fields = ["ticker", "contract", "verdict", "timestamp", "complete_at", "net_pct"]
    if combined.groupby(level=combined.index.names)[fields].nunique().gt(1).any(axis=None):
        raise ValueError("The same archived signal has different traded paths")
    archived = combined.loc[~combined.index.duplicated()].sort_index()
    paths, coverage = archive.BRACKETS.minute_paths(archived)
    prices = {key: (tape[0, 0], tape[-1, 3]) for key, (tape, _) in paths.items()}
    source_clock = min(recent.kst_now(), recent.movement.exchange_clock())
    results = audit(archived, prices, source_clock, archived=True)
    report = {}
    for name, book in books.items():
        sampled = results.loc[book.index]
        report[name] = {str(year): {**summarize(group), "prior_paying_rate_diagnostics": cut_diagnostics(group)}
                        for year, group in sampled.groupby(sampled.signal_at.dt.year)}
    recent_raw = recent.OUTPUT.read_bytes()
    recent_report = json.loads(recent_raw)
    later, later_prices = recent_positions(recent_report)
    if archived.complete_at.max() >= later.signal_at.min():
        raise ValueError("The recent holdout must begin after every archived position can close")
    later_results = audit(later, later_prices, source_clock, archived=False)
    above = later_results.loc[later_results.probability.ge(TARGET)]
    funding_errors = results.loc[results.all_in_net_pct.isna()]
    write_json(OUTPUT, {"status": "funding_cashflow_audit", "references": references, "recent_sha256": sha256(recent_raw).hexdigest(),
                        "source_clock_kst": source_clock.isoformat(), "funding_source": FUNDING.FUNDING_API, "mark_source": MARK_API,
                        "entry_delay_minutes": recent_report["entry_delay_minutes"], "hold_minutes": recent_report["hold_minutes"],
                        "fee_per_side": recent_report["fee_per_side"], "slippage_per_side": recent_report["slippage_per_side"],
                        "archive_quote_coverage": coverage, "archived": report, "archived_all": comparison(results),
                        "archived_comparison_errors": receipts(funding_errors),
                        "archived_estimated_marks": receipts(results.loc[results.mark_open_estimates.gt(0)]),
                        "recent_all": summarize(later_results),
                        "recent_55": summarize(above), "recent_prior_paying_rate_diagnostics": cut_diagnostics(above),
                        "recent_receipts": receipts(later_results),
                        "protocol": ("Use identical frozen trades and direction, traded-minute entry and close, and side-specific slipped "
                                     "entry notional. Add each strictly in-position actual funding rate times settlement mark, signed "
                                     "positive when received. Require public events on both sides of archived positions. For recent "
                                     "positions require a prior event and a complete query after close. Exclude "
                                     "a position if a funding timestamp is within one minute of either fill. A missing mark for a "
                                     "payment in the first second of its minute may use the public mark-candle open. Report those "
                                     "estimates and exclude their samples from declaring a validation pass. Reconcile the price-only "
                                     "P&L before observing funding. Compare on exactly the same covered positions. Prior-rate vetoes "
                                     "are diagnostics using only the latest rate known strictly before the signal. No policy is fitted "
                                     "on the recent holdout or modified by this audit.")})
    for name, group in {"archive": results, "recent": later_results, "recent_55": above}.items():
        print(name, comparison(group), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    arguments = parser.parse_args()
    main(arguments.proposal_cache, arguments.baseline_cache, arguments.expanded_cache)
