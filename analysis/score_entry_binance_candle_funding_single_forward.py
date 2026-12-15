"""Seal and settle single-origin funding paper observations in a separate journal."""
import argparse
from hashlib import sha256
import json

import pandas as pd

import score_entry_binance_candle_funding_calendar_forward as calendar
import score_entry_binance_candle_funding_forward as funding
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


COMBINED = funding.combined
DB = funding.DB.with_name("score_entry_binance_candle_funding_single_forward.sqlite")
REPORT = DB.with_suffix(".json")
SOURCE_REASONS = frozenset({"no_long_origin", "short_origin_unavailable", "below_hourly_tail", "regime_slot_occupied"})
REASON = "single_origin_shadow"


def registration(control, observed, journal):
    identity = ("single_origin_funding_paper_v1", control["metadata"]["revision"], TARGET,
                int(COMBINED.ENTRY / COMBINED.MINUTE), int(COMBINED.HOLD / COMBINED.MINUTE), funding.audit.FEE, funding.audit.SLIP)
    revision = sha256(json.dumps(identity).encode()).hexdigest()
    return revision, calendar.registered_at(journal, revision, observed)


def summary(valid, start, observed):
    after = valid.loc[lambda rows: pd.to_datetime(rows.signal_at, format="ISO8601").gt(start)
                      & pd.to_datetime(rows.sealed_at, format="ISO8601").gt(start)]
    ready = after.assign(market_regime=after.regime, block_start=pd.to_datetime(after.signal_at, format="ISO8601").dt.to_period("M").dt.to_timestamp())
    origins = ready.candidates.map(lambda payload: json.loads(payload)[0]["verdict"])
    ready = ready.assign(origin=origins, native_direction=ready.verdict.eq(origins))
    settled = ready.loc[ready.settled_at.notna() & ready.net_pct.notna()]
    return {"verified_clocks": len(ready), "settled_clocks": len(settled),
            "overdue_settlements": int((pd.to_datetime(ready.complete_at, format="ISO8601").le(observed) & ready.settled_at.isna()).sum()),
            "by_origin": {side: funding.audit.context_stats(ready.loc[origins.eq(side)]) for side in funding.audit.SIDES},
            "native_direction": funding.audit.context_stats(ready.loc[ready.native_direction]),
            "reversed_direction": funding.audit.context_stats(ready.loc[~ready.native_direction]),
            "above_55": funding.audit.score_accuracy(settled.loc[settled.probability.ge(TARGET)], "probability"),
            "winner_score_order": score_win_order(settled, "probability", ("block_start", "market_regime", "verdict")),
            "fixed_55_paper_book": funding.audit.context_stats(ready.loc[ready.fixed_admitted.eq(1)]),
            "by_regime_and_direction": {f"{state}/{side}": funding.audit.context_stats(ready.loc[ready.market_regime.eq(state) & ready.verdict.eq(side)])
                                        for state in funding.audit.REGIMES for side in funding.audit.SIDES}}


def refresh(control, source, reason, fetch, exchange_clock, now, wait, *, journal=DB, output=REPORT):
    from score_entry_binance_candle_funding_observation import prepare, quote_before_fill

    observed = now()
    revision, start = registration(control, observed, journal)
    row, tapes, errors = None, {}, []
    status = "no_qualified_single_origin"
    if source is not None and reason in SOURCE_REASONS:
        if source[0] <= start:
            status = "before_single_origin_registration"
        elif funding.plan_store.month_path(source[0], funding.plan_store.PLANS).is_file():
            row = prepare(control, source, REASON, observed, origin_count=1)
            if row is not None:
                tapes, errors = quote_before_fill(row, fetch, now, wait)
    result, valid = funding.refresh_with_audit(control, row, tapes, fetch, exchange_clock, now, journal=journal, output=None, origin_count=1)
    proof = result.get("paper_audit", {})
    observed = now()
    report = {"status": status if result["status"] == "no_shared_candidate" else result["status"], "revision": revision,
              "registered_at_kst": start.isoformat(), "observed_at_kst": observed.isoformat(), "primary_status": reason,
              "audit_status": proof.get("status"), "violations": proof.get("violations", []),
              "strength_evidence": proof.get("strength_evidence"), "recent_signals": proof.get("recent_signals", []),
              "quote_errors": errors + result.get("quote_errors", []),
              **(summary(valid, start, observed) if valid is not None else {})}
    write_json(output, report)
    return {key: report.get(key) for key in ("status", "registered_at_kst", "verified_clocks", "settled_clocks", "audit_status", "violations")}


def register_existing(now=kst_now):
    control = COMBINED.load()
    if control is None or not funding.load_plans(control):
        raise ValueError("The single-origin observations require the registered funding score")
    observed = now()
    revision, start = registration(control, observed, DB)
    report = {"status": "awaiting_first_single_origin", "revision": revision, "registered_at_kst": start.isoformat(),
              "observed_at_kst": observed.isoformat(), "verified_clocks": 0, "settled_clocks": 0}
    if not REPORT.is_file() or json.loads(REPORT.read_bytes()).get("revision") != revision:
        write_json(REPORT, report)
    return json.loads(REPORT.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(register_existing(), allow_nan=False))
