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
from score_entry_binance_funding_payments import BOUNDARY, FUNDING_API, MARK_API, MAX_PRIOR_AGE, cashflows, fetch_events, mark_open
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


OUTPUT = recent.OUTPUT.with_name("score_entry_binance_candle_funding_cashflow.json")
OUTSIDE = pd.Timedelta(hours=9)
PAYING_CUTS_BPS = (5., 10., 25.)
CASH_FIELDS = ("funding_pct", "all_in_net_pct", "payments_while_open", "mark_open_estimates",
               "prior_paying_rate_bps", "last_prior_payment_kst", "error")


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
            _, events = fetch_events(row.contract, start, end)
            return key, cashflows(row, entry, events, require_after=archived, fill_missing_mark=mark_open)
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
    view = rows.reindex(columns=fields).assign(
        signal_at=lambda frame: frame.signal_at.map(pd.Timestamp.isoformat, na_action="ignore")).astype(object)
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
                        "source_clock_kst": source_clock.isoformat(), "funding_source": FUNDING_API, "mark_source": MARK_API,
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
