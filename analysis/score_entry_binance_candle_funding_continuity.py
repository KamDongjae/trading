"""Collect separate paired paper scores when a verified monthly funding plan is pending."""
import sqlite3
from zipfile import BadZipFile

import joblib
import pandas as pd
import requests

import score_entry_binance_candle_funding_forward as funding
from simulation_review import write_json


PLANS = funding.plan_store.PLANS.with_name("binance_funding_continuity")
DB = funding.DB.with_name("score_entry_binance_candle_funding_continuity.sqlite")
REPORT = DB.with_suffix(".json")
ROLE = "scoring_continuity"


def scheduled(approved, moment):
    month = moment.to_period("M").start_time.isoformat()
    return next((plan for plan in approved.values() if plan["metadata"]["month_kst"] == month
                 and pd.Timestamp(plan["metadata"]["registered_at_kst"]) < moment), None)


def validate(bridge, approved):
    meta = bridge["metadata"]
    source = approved.get(meta.get("source_revision"))
    if source is None:
        raise ValueError("Continuity scoring has no verified source archive")
    original = source["metadata"]
    if (meta.get("role") != ROLE or meta.get("source_month_kst") != original["month_kst"]
            or not original["month_kst"] < meta["month_kst"]
            or not pd.Timestamp(original["registered_at_kst"]) < pd.Timestamp(meta["registered_at_kst"])
            or meta["weights"] != original["weights"] or meta["wick_rule"] != original["wick_rule"]
            or set(meta["decisions"]) != set(original["decisions"])
            or any(item["rule"] is not None for item in meta["decisions"].values())
            or joblib.hash(bridge["funding_model"]) != joblib.hash(source["funding_model"])):
        raise ValueError("Continuity scoring does not reproduce the verified source archive")
    return bridge


def verified_plans(control, approved, directory=PLANS):
    loaded = funding.load_plans(control, directory, role=ROLE)
    return {revision: validate(plan, approved) for revision, plan in loaded.items()}


def reserve(control, source, month, observed, directory):
    path = funding.plan_store.month_path(month, directory)
    if path.is_file():
        return
    original = source["metadata"]
    metadata = {**original, "role": ROLE, "source_revision": original["revision"], "source_month_kst": original["month_kst"],
                "month_kst": month.isoformat(), "registered_at_kst": observed.isoformat(),
                "decisions": {context: {"source": ROLE, "rule": None} for context in original["decisions"]}}
    bridge = {"metadata": metadata, "funding_model": source["funding_model"]}
    metadata["revision"] = funding.plan_store.revision(bridge)
    try:
        funding.plan_store.save_plan(path, bridge, control)
    except (FileExistsError, ValueError):
        if not path.is_file():
            raise
        validate(funding.plan_store.load(path, control), {original["revision"]: source})


def refresh(control, approved, row, tapes, fetch, exchange_clock, now, *, directory=PLANS, journal=DB):
    observed = now()
    month = observed.to_period("M").start_time
    current = scheduled(approved, observed)
    if row is not None and scheduled(approved, pd.Timestamp(row["signal_at"])) is not None:
        row = None
    next_month = month + pd.DateOffset(months=1)
    if current is not None and scheduled(approved, next_month) is None:
        reserve(control, current, next_month, observed, directory)
    if current is None or row is not None:
        earlier = [plan for plan in approved.values() if plan["metadata"]["month_kst"] < month.isoformat()
                   and pd.Timestamp(plan["metadata"]["registered_at_kst"]) < observed]
        if earlier:
            source = max(earlier, key=lambda plan: plan["metadata"]["month_kst"])
            reserve(control, source, month, observed, directory)
    bridges = verified_plans(control, approved, directory)
    result = funding.refresh(control, row, tapes, fetch, exchange_clock, now, journal=journal, output=None, plans=bridges)
    if row is None and current is not None:
        result["status"] = "standby_approved_monthly_plan"
    pending = next((plan["metadata"] for plan in bridges.values() if plan["metadata"]["month_kst"] == next_month.isoformat()), None)
    return {**result, "mode": ROLE, "observed_at_kst": now().isoformat(), "next_month_reservation": pending}


def collect(control, approved, row, tapes, fetch, exchange_clock, now):
    try:
        return refresh(control, approved, row, tapes, fetch, exchange_clock, now)
    except (BadZipFile, KeyError, OSError, RuntimeError, TypeError, ValueError, requests.RequestException, sqlite3.Error) as error:
        return {"status": "unavailable", "observed_at_kst": now().isoformat(), "detail": str(error)}


def publish(report, baseline):
    measured = funding.publish_comparison(report, baseline, journal=DB, output=REPORT, policy_names=("fixed_wick",))
    if measured is None:
        write_json(REPORT, report)
    prepared = report.get("next_month_reservation")
    return {"status": report["status"], "paired_settled_clocks": measured["paired_settled_clocks"] if measured else 0,
            "reserved_next_month_kst": prepared["month_kst"] if prepared else None}
