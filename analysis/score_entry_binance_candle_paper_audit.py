"""Reconcile the combined Binance paper journal with its frozen rules and quotes."""
from collections import Counter
import json
from math import isclose, isfinite

import pandas as pd

from score_entry_context import FEE, SLIP, entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target


ARMS = ("fixed_admitted", "wick_admitted")
SIDES = ("LONG", "SHORT")
REGIMES = ("up", "down", "range", "surge", "crash")
TIMES = ("signal_at", "booked_at", "ready_at", "fill_at", "complete_at", "scored_at", "sealed_at", "settled_at")
RECENT = 48


def finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if isfinite(number) else None


def score_accuracy(scored, field, outcome="net_pct"):
    if scored.empty:
        return {"n": 0, "mean_probability_pct": None, "actual_win_pct": None, "brier": None}
    wins = scored[outcome].gt(0)
    return {"n": len(scored), "mean_probability_pct": float(100 * scored[field].mean()),
            "actual_win_pct": float(100 * wins.mean()), "brier": float((scored[field] - wins).pow(2).mean())}


def integrity(book, meta, observed, prefill, entry, hold, *, revisions=None, origin_count=2):
    """Independently reproduce each paper admission and check its settlement arithmetic."""
    times = book[list(TIMES)].apply(pd.to_datetime, format="ISO8601", errors="coerce")
    violations, receipts = [], []
    registered_plans = revisions or {None: meta}
    if any(item["fee_per_side"] != FEE or item["slippage_per_side"] != SLIP or item["wick_rule"]["win_floor"] != TARGET
           for item in registered_plans.values()):
        violations.append({"signal_id": None, "reason": "registered_costs_or_floor_mismatch"})
    scheduled = {arm: [] for arm in ARMS}
    ordered = book.sort_values(["sealed_at", "signal_at", "id"], na_position="last")
    for row in ordered.itertuples():
        t = times.loc[row.Index]
        errors = []
        observed_plan = registered_plans.get(row.revision, meta) if revisions is not None else meta
        registered = pd.Timestamp(observed_plan["registered_at_kst"])
        cap = observed_plan["wick_rule"]["maximum"]
        if revisions is not None and row.revision not in revisions:
            errors.append("unknown_paper_revision")
        if any(pd.notna(getattr(row, name)) and pd.isna(t[name]) for name in TIMES):
            errors.append("malformed_timestamp")
        if not (registered < t.signal_at <= t.booked_at < t.fill_at and t.ready_at == t.signal_at + prefill
                and t.fill_at == t.signal_at + entry and t.complete_at == t.fill_at + hold):
            errors.append("clock_or_booking_mismatch")
        sealed = pd.notna(t.sealed_at)
        p = finite_number(row.probability)
        wick = finite_number(row.adverse_wick_to_atr)
        if sealed:
            if not t.ready_at <= t.scored_at <= t.sealed_at < t.fill_at or t.sealed_at > observed:
                errors.append("late_or_invalid_seal")
            try:
                candidates = json.loads(row.candidates)
                origins = {x["verdict"] for x in candidates}
                matched = (origins.issubset(SIDES) and len(origins) == len(candidates) == origin_count
                           and any(x["ticker"] == row.ticker and x["contract"] == row.contract for x in candidates))
            except (TypeError, KeyError, ValueError):
                matched = False
            if not matched or row.regime not in REGIMES or row.verdict not in SIDES:
                errors.append("candidate_action_mismatch")
            if p is None or not 0. <= p <= 1. or wick is None or wick < 0.:
                errors.append("invalid_probability_or_wick")
        decisions = {}
        for arm in ARMS:
            allowed = False
            if not sealed:
                reason = "seal_pending" if observed < t.fill_at else "expired_without_seal"
            elif p is None or p < TARGET:
                reason = "below_55_percent"
            elif arm == "wick_admitted" and (wick is None or wick > cap):
                reason = "above_wick_limit"
            elif any(start < t.complete_at and end > t.fill_at for start, end in scheduled[arm]):
                reason = "position_slot_occupied"
            else:
                allowed, reason = True, "admitted"
            if bool(getattr(row, arm)) != allowed:
                errors.append(f"{arm}_decision_mismatch")
            if allowed:
                scheduled[arm].append((t.fill_at, t.complete_at))
            decisions[arm] = reason
        settled = pd.notna(t.settled_at)
        net = finite_number(row.net_pct)
        if settled:
            entry_price, exit_price = finite_number(row.entry_price), finite_number(row.exit_price)
            if (not sealed or not t.complete_at <= t.settled_at <= observed or net is None
                    or entry_price is None or exit_price is None or min(entry_price, exit_price) <= 0):
                errors.append("invalid_settlement")
            elif row.verdict in SIDES:
                _, replayed = entry_returns(pd.Series([row.verdict]), entry_price, exit_price)
                if not isclose(float(replayed.iat[0]), net, rel_tol=0., abs_tol=1e-10):
                    errors.append("settlement_return_mismatch")
        violations.extend({"signal_id": int(row.id), "reason": error} for error in errors)
        receipt = {"signal_at_kst": row.signal_at, "ticker": row.ticker, "side": row.verdict, "regime": row.regime,
                   "probability_pct": None if p is None else 100 * p,
                   "wick_as_percent_of_hourly_atr": None if wick is None else 100 * wick,
                   "sealed_at_kst": row.sealed_at, "modeled_entry_at_kst": row.fill_at, "modeled_exit_at_kst": row.complete_at,
                   "settled_at_kst": row.settled_at, "net_pct": net if settled else None}
        receipts.append({**{field: value if pd.notna(value) else None for field, value in receipt.items()}, "admission": decisions})

    by_context = {}
    valid = verified_rows(book, violations)
    for arm in ARMS:
        admitted = valid.loc[valid[arm].eq(1)]
        by_context[arm] = {f"{regime}/{side}": context_stats(admitted.loc[admitted.regime.eq(regime) & admitted.verdict.eq(side)])
                           for regime in REGIMES for side in SIDES}
    counts = {arm: dict(Counter(row["admission"][arm] for row in receipts)) for arm in ARMS}
    status = "mismatch" if violations else "passed" if len(book) else "awaiting_first_signal"
    return {"status": status, "audited_at_kst": observed.isoformat(), "audited_signals": len(book),
            "minimum_probability_pct": round(TARGET * 100, 8), "counts": counts, "violations": violations, "by_regime_direction": by_context,
            "recent_signals": sorted(receipts, key=lambda row: row["signal_at_kst"] or "", reverse=True)[:RECENT]}


def verified_rows(book, violations):
    invalid = {x["signal_id"] for x in violations}
    return book.iloc[:0] if None in invalid else book.loc[~book.id.isin(invalid)]


def context_stats(rows):
    settled = rows.loc[rows.settled_at.notna() & rows.net_pct.notna()]
    return {"admitted": len(rows), "minimum_sample_met": len(settled) >= MIN_CALIBRATION, **observed_target(pd.to_numeric(settled.net_pct))}
