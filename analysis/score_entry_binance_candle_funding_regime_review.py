"""Freeze monthly regime rules using only audited forward paper settlements."""
import inspect
import json

import joblib
import pandas as pd

import score_entry_binance_candle_paper_audit as audit
import score_entry_binance_candle_pooled_regime as pooled
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target


LOOKBACK_MONTHS = 12
SCHEMA = """
CREATE TABLE IF NOT EXISTS funding_regime_month (
    revision TEXT NOT NULL,
    month_start TEXT NOT NULL,
    frozen_at TEXT NOT NULL CHECK (frozen_at >= month_start),
    evidence TEXT NOT NULL,
    PRIMARY KEY (revision, month_start)
)
"""
CONTEXTS = pd.MultiIndex.from_product([audit.REGIMES, audit.SIDES], names=["market_regime", "verdict"]).to_frame(index=False)
EXECUTION = pooled.pair.EXECUTION


def fit(rows, month, observed):
    known = rows.loc[rows.settled_at.lt(month) & rows.settled_at.le(observed) & rows.net_pct.notna()
                     & rows.signal_at.ge(month - pd.DateOffset(months=LOOKBACK_MONTHS))]
    probe = CONTEXTS.assign(probability=TARGET, adverse_wick_to_atr=0.)
    _, decisions = pooled.forecast_month(known, probe)
    return {"settled_before_boundary": len(known),
            "last_settlement_at_kst": known.settled_at.max().isoformat() if len(known) else None,
            "decisions": decisions}


def eligible(rows, decisions):
    mask = pd.Series(False, index=rows.index)
    for context, decision in decisions.items():
        rule = decision["rule"]
        if rule is None:
            continue
        state, side = context.split("/")
        chosen = rows.market_regime.eq(state) & rows.verdict.eq(side) & rows.probability.ge(TARGET)
        wick = rule["wick_rule"]
        if wick is not None:
            chosen &= rows.adverse_wick_to_atr.between(wick["minimum"], wick["maximum"])
        mask |= chosen
    return rows.loc[mask]


def outcomes(booked):
    realized = booked.loc[booked.settled_at.notna() & booked.net_pct.notna()]
    omissions = {month.strftime("%Y-%m"): observed_target(realized.loc[realized.block_start.ne(month), "net_pct"])
                 for month in sorted(realized.block_start.unique())}
    record = observed_target(realized.net_pct)
    passed = (record["n"] >= MIN_CALIBRATION and bool(record["meets_55_and_positive_net_in_this_sample"])
              and len(omissions) >= 2 and all(item["meets_55_and_positive_net_in_this_sample"] for item in omissions.values()))
    return {"booked": len(booked), "awaiting_settlement": len(booked) - len(realized), "four_hour": record,
            "omit_signal_month": omissions, "passes_forward_validation": passed}


def normalize_book(verified, observed):
    rows = verified.rename(columns={"regime": "market_regime", "fill_at": "timestamp"})
    for field in ("signal_at", "timestamp", "complete_at", "sealed_at", "settled_at"):
        rows[field] = pd.to_datetime(rows[field], format="ISO8601")
    rows = rows.loc[rows.sealed_at.le(observed)].copy()
    future_settlements = rows.settled_at.gt(observed)
    rows.loc[future_settlements, "settled_at"] = pd.NaT
    rows.loc[future_settlements, "net_pct"] = float("nan")
    rows["block_start"] = rows.signal_at.dt.to_period("M").dt.start_time
    return rows


def review(db, verified, base_revision, now):
    observed = now()
    month = observed.to_period("M").start_time
    methods = (fit, eligible, pooled.forecast_month, pooled.choose_evidence, pooled.evidence,
               pooled.guards.independently_validate, pooled.guards.wick_rule, EXECUTION.DISJOINT)
    revision = joblib.hash((base_revision, LOOKBACK_MONTHS, TARGET, MIN_CALIBRATION, audit.REGIMES, audit.SIDES,
                            [inspect.getsource(method) for method in methods]))
    rows = normalize_book(verified, observed)
    db.execute(SCHEMA)
    if not db.execute("SELECT 1 FROM funding_regime_month WHERE revision=? AND month_start=?",
                      (revision, month.isoformat())).fetchone():
        evidence = fit(rows, month, observed)
        frozen = now()
        if frozen.to_period("M").start_time == month:
            with db:
                db.execute("INSERT OR IGNORE INTO funding_regime_month VALUES(?,?,?,?)",
                           (revision, month.isoformat(), frozen.isoformat(), json.dumps(evidence, allow_nan=False)))
    stored = db.execute("SELECT month_start, frozen_at, evidence FROM funding_regime_month WHERE revision=? ORDER BY month_start",
                        (revision,)).fetchall()
    calendar = [{"month_kst": start, "frozen_at_kst": frozen, **json.loads(evidence)} for start, frozen, evidence in stored]
    known, selected = [], []
    for plan in calendar:
        start, frozen = (pd.Timestamp(plan[key]) for key in ("month_kst", "frozen_at_kst"))
        scoped = rows.loc[rows.block_start.eq(start) & rows.signal_at.gt(frozen) & rows.sealed_at.gt(frozen)]
        known.append(scoped)
        selected.append(eligible(scoped, plan["decisions"]))
    covered = pd.concat(known) if known else rows.iloc[:0]
    booked = EXECUTION.DISJOINT(pd.concat(selected) if selected else rows.iloc[:0])
    registered = covered.loc[covered.monthly_admitted.eq(1)]
    by_context = {f"{state}/{side}": outcomes(booked.loc[booked.market_regime.eq(state) & booked.verdict.eq(side)])
                  for state in audit.REGIMES for side in audit.SIDES}
    next_month = month + pd.DateOffset(months=1)
    result = outcomes(booked)
    enough = result["four_hour"]["n"] >= MIN_CALIBRATION and len(result["omit_signal_month"]) >= 2
    status = "collecting_forward_evidence"
    if enough:
        status = "passed_forward_validation" if result["passes_forward_validation"] else "failed_forward_validation"
    return {"status": status, "revision": revision, "calendar_size": len(calendar), "current_month": next(
                (item for item in calendar if item["month_kst"] == month.isoformat()), None),
            "next_month_preview": {"month_kst": next_month.isoformat(), "as_of_kst": observed.isoformat(),
                                   **fit(rows, next_month, observed)},
            "covered_sealed_clocks": len(covered), "adaptive": result,
            "registered_monthly_on_covered_clocks": outcomes(registered), "adaptive_by_regime_and_side": by_context}
