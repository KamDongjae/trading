"""Observe paired candidates omitted by the primary hourly calendar."""
from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3

import joblib
import pandas as pd
import requests

import score_entry_binance_candle_combined_forward as combined
import score_entry_binance_candle_funding_calendar_forward as calendar_paper
import score_entry_binance_candle_funding_forward as funding
from simulation_review import write_json


DB = combined.DB.with_name("score_entry_binance_candle_funding_observation.sqlite")
REPORT = DB.with_suffix(".json")
REASONS = calendar_paper.INCLUDED
TWO = combined.TWO


def short_trigger_review(verified, plans, control):
    thresholds = control["metadata"]["source_thresholds"]
    extra = verified.loc[verified.observation_reason.eq("below_hourly_tail")].copy()
    supported = []
    for row in extra.itertuples():
        proposals = {item["verdict"]: funding.audit.finite_number(item.get("agreement")) for item in json.loads(row.candidates)}
        long, short = (proposals.get(side) for side in TWO.SIDES)
        if (long is not None and short is not None and long < thresholds[f"{row.regime}/LONG"]
                and short >= thresholds[f"{row.regime}/SHORT"]):
            supported.append(row.id)
    extra = extra.loc[extra.id.isin(supported)]
    extra["timestamp"] = pd.to_datetime(extra.fill_at, format="ISO8601")
    extra["complete_at"] = pd.to_datetime(extra.complete_at, format="ISO8601")
    groups = [combined.pair.EXECUTION.DISJOINT(block) for _, block in extra.groupby("regime")]
    booked = pd.concat(groups) if groups else extra
    enabled = [funding.monthly_eligible(plans[row.revision]["metadata"], row.regime, row.verdict,
                                        row.probability, row.adverse_wick_to_atr) for row in booked.itertuples()]
    monthly = combined.pair.EXECUTION.DISJOINT(booked.loc[pd.Series(enabled, index=booked.index, dtype=bool)])
    return {"eligible_origin_pairs": len(extra), "independent_regime_clocks": len(booked),
            "archived_monthly_rule": funding.audit.context_stats(monthly),
            "archived_monthly_by_regime": {state: funding.audit.context_stats(monthly.loc[monthly.regime.eq(state)])
                                           for state in funding.audit.REGIMES}}


def prepare(control, source, reason, observed):
    signal, rows, catalog = source
    meta = control["metadata"]
    fill = signal + combined.ENTRY
    if not pd.Timestamp(meta["registered_at_kst"]) < signal <= observed < fill:
        return None
    offered = rows.loc[rows.timestamp.eq(signal)].copy()
    if not set(TWO.SIDES).issubset(offered.verdict):
        return None
    bundles = [joblib.load(path) for path in (TWO.cohort.forward.BUNDLE, TWO.cohort.forward.EXTENDED_BUNDLE)]
    if [bundle["report"]["revision"] for bundle in bundles] != meta["candle_revisions"]:
        raise ValueError("The observed hourly candidates differ from the registered bundle revisions")
    offered["signal_strength"] = (offered.breakout + offered.relative4).where(
        offered.setup.eq("close_breakout"), offered.turn - offered.previous_relative)
    origins = TWO.preferred_origins(offered, [bundle["models"] for bundle in bundles], threads=1)
    if len(origins) != 2 or set(origins.verdict) != set(TWO.SIDES) or origins.market_regime.nunique() != 1:
        return None
    contracts = {item["coin"]: contract for contract, item in catalog.items()}
    columns = ["agreement", "signal_strength", "atr_pct", "relative4", "market_strength", "ema_breadth", "volume_ratio",
               *combined.pair.STATES]
    candidates = []
    for row in origins.set_index("verdict").loc[list(TWO.SIDES)].reset_index().to_dict("records"):
        values = {column: float(row[column]) if pd.notna(row[column]) else None for column in columns}
        candidates.append({**values, "verdict": row["verdict"], "ticker": row["ticker"], "contract": contracts[row["ticker"]]})
    return {"id": 0, "revision": meta["revision"], "regime": origins.market_regime.iat[0],
            "signal_at": signal.isoformat(), "candidates": json.dumps(candidates, allow_nan=False),
            "booked_at": observed.isoformat(), "ready_at": (signal + combined.PREFILL).isoformat(),
            "fill_at": fill.isoformat(), "complete_at": (fill + combined.HOLD).isoformat(), "observation_reason": reason}


def refresh(control, source, reason, fetch, exchange_clock, now, wait, *, journal=DB, output=REPORT, funding_report=None, funding_book=None):
    row, tapes, errors = None, {}, []
    status = "no_rejected_shared_candidate"
    if source is not None and reason in REASONS and funding.plan_store.month_path(source[0], funding.plan_store.PLANS).is_file():
        row = prepare(control, source, reason, now())
        if row is None:
            status = "no_eligible_same_hour_pair"
        else:
            signal, ready, fill = (pd.Timestamp(row[field]) for field in ("signal_at", "ready_at", "fill_at"))
            delay = (ready - now()).total_seconds()
            if delay > 0:
                wait(delay + .25)
            contracts = sorted({combined.MARKET, *(item["contract"] for item in json.loads(row["candidates"]))})
            for attempt in range(2):
                observed = now()
                if observed >= fill:
                    break
                try:
                    with ThreadPoolExecutor(max_workers=len(contracts)) as pool:
                        quotes = pool.map(lambda name: fetch(name, signal, 4, observed, ranges=True), contracts)
                        tapes = dict(zip(contracts, quotes, strict=True))
                    break
                except (ValueError, RuntimeError, requests.RequestException) as error:
                    errors.append({"signal_at_kst": row["signal_at"], "detail": str(error)})
                    if attempt or now() + pd.Timedelta(seconds=2) >= fill:
                        break
                    wait(2)
    result, observed_book = funding.refresh_with_audit(control, row, tapes, fetch, exchange_clock, now, journal=journal, output=None)
    proof = result.get("paper_audit", {})
    recent = [{key: value for key, value in receipt.items() if key != "admission"}
              for receipt in proof.get("recent_signals", [])]
    report = {"status": status if result["status"] == "no_shared_candidate" else result["status"],
              "observed_at_kst": now().isoformat(), "active_revision": proof.get("active_revision"),
              "primary_hourly_status": reason, "audit_status": proof.get("status"), "audited_signals": proof.get("audited_signals", 0),
              "violations": proof.get("violations", []), "strength_evidence": proof.get("strength_evidence"),
              "by_rejection_reason": proof.get("rejected_candidates", {}), "recent_signals": recent,
              "short_trigger_paper": proof.get("short_trigger_paper"),
              "quote_errors": errors + result.get("quote_errors", [])}
    if funding_report is not None:
        try:
            report["weekly_calendar_paper"] = calendar_paper.review(funding_report, funding_book, result, observed_book, now, journal=journal)
        except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as failure:
            report["weekly_calendar_paper"] = {"status": "unavailable", "detail": str(failure)}
    write_json(output, report)
    return report
