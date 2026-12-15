"""Compare the weekly paper strategy with observed candidates outside its calendar."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import pandas as pd

import score_entry_binance_candle_funding_forward as funding
from score_entry_binance_candle_funding_weekly_forward import WEEK, regime
from score_entry_net_policy_audit import TARGET, kst_now, observed_target, score_win_order
from simulation_review import write_json


SCHEMA = """
CREATE TABLE IF NOT EXISTS funding_calendar_paper_trial (
    revision TEXT PRIMARY KEY,
    started_at TEXT NOT NULL
)
"""
INCLUDED = frozenset({"below_hourly_tail", "regime_slot_occupied"})
ADDITIONAL_SCORE_FLOORS = (.60, .625)


def connect_readonly(path):
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)


def calendar(path, revision, observed):
    with closing(connect_readonly(path)) as db:
        rows = db.execute("SELECT week_start,frozen_at,evidence FROM funding_regime_week WHERE revision=? AND frozen_at<=? ORDER BY week_start",
                          (revision, observed.isoformat())).fetchall()
    return [(pd.Timestamp(week), pd.Timestamp(frozen), json.loads(evidence)["decisions"]) for week, frozen, evidence in rows]


def registered_at(journal, revision, observed, *, before=None):
    with closing(sqlite3.connect(journal, timeout=5)) as db, db:
        db.execute(SCHEMA)
        if before is None or observed < before:
            db.execute("INSERT OR IGNORE INTO funding_calendar_paper_trial VALUES(?,?)", (revision, observed.isoformat()))
        recorded = db.execute("SELECT started_at FROM funding_calendar_paper_trial WHERE revision=?", (revision,)).fetchone()
        return pd.Timestamp(recorded[0]) if recorded is not None else None


def score_quality(offered):
    settled = offered.loc[offered.settled_at.notna() & offered.net_pct.notna()]
    by_context = {f"{state}/{side}": funding.audit.score_accuracy(settled.loc[settled.market_regime.eq(state) & settled.verdict.eq(side)], "probability")
                  for state in funding.audit.REGIMES for side in funding.audit.SIDES}
    return {"all_settled_offers": funding.audit.score_accuracy(settled, "probability"),
            "at_or_above_55": funding.audit.score_accuracy(settled.loc[settled.probability.ge(TARGET)], "probability"),
            "winner_score_order": score_win_order(settled, "probability", ("block_start", "market_regime", "verdict")),
            "by_regime_and_direction": by_context}


def settlement_delta(reference, challenger, observed):
    original_due, trial_due = [rows.loc[rows.complete_at.le(observed)] for rows in (reference, challenger)]
    overdue = sum(int((rows.settled_at.isna() | rows.net_pct.isna()).sum()) for rows in (original_due, trial_due))
    comparable = overdue == 0 and len(trial_due) > 0
    delta = float(trial_due.net_pct.sum() - original_due.net_pct.sum()) if comparable else None
    months = sorted(set(original_due.block_start.unique()) | set(trial_due.block_start.unique()))
    omit = {}
    if comparable:
        for month in months:
            base = original_due.loc[original_due.block_start.ne(month), "net_pct"]
            trial = trial_due.loc[trial_due.block_start.ne(month), "net_pct"]
            omit[month.strftime("%Y-%m")] = {"net_delta_pct": float(trial.sum() - base.sum()), "expanded": observed_target(trial)}
    return overdue, delta, omit


def score_thresholds(visible, candidates, start, observed):
    def latest(rows):
        return rows.loc[rows.signal_at.gt(start) & rows.sealed_at.gt(start)]

    source = latest(candidates)
    original = source.loc[source.cohort.eq("original")]
    extra = source.loc[source.cohort.eq("observed")]
    baseline = regime.EXECUTION.DISJOINT(original)
    full = regime.EXECUTION.DISJOINT(source)
    probes = latest(visible)
    settled = probes.loc[probes.cohort.eq("observed") & probes.settled_at.notna() & probes.net_pct.notna()]
    arms = {}
    for floor in ADDITIONAL_SCORE_FLOORS:
        above = extra.loc[extra.probability.ge(floor)]
        booked = regime.EXECUTION.DISJOINT(pd.concat([original, above]))
        additions = booked.loc[booked.cohort.eq("observed")]
        displaced = baseline.loc[~baseline.index.isin(booked.index)]
        stats = regime.outcomes(booked)
        additional_stats = regime.outcomes(additions)
        overdue, delta, omit = settlement_delta(baseline, booked, observed)
        _, delta_vs_floor, _ = settlement_delta(full, booked, observed)
        arms[f"{100 * floor:g}"] = {"probability_floor": floor, "eligible_extra_candidates": len(above),
                                     "eligible_contexts": {f"{market}/{side}": int(count) for (market, side), count in
                                                           above.groupby(["market_regime", "verdict"]).size().items()},
                                     "verified_probe_accuracy": funding.audit.score_accuracy(settled.loc[settled.probability.ge(floor)], "probability"),
                                     "book": stats, "additional_positions": additional_stats, "displaced_positions": regime.outcomes(displaced),
                                     "overdue_settlements": overdue, "matured_net_delta_vs_original_pct": delta,
                                     "matured_net_delta_vs_expanded_55_pct": delta_vs_floor, "matured_omit_each_month": omit,
                                     "passes_forward_validation": bool(stats["passes_forward_validation"] and additional_stats["passes_forward_validation"]
                                                                       and delta is not None and delta > 0. and len(omit) >= 2
                                                                       and all(item["net_delta_pct"] > 0. for item in omit.values()))}
    return {"registered_at_kst": start.isoformat(), "observable_extra_clocks": int(probes.cohort.eq("observed").sum()),
            "original_weekly": regime.outcomes(baseline), "expanded_55": regime.outcomes(full), "thresholds_pct": arms}


def compare(official, extra, snapshots, start, observed, *, threshold_start=None):
    """Book both paper portfolios from a flat position at trial registration."""
    official = regime.normalize_book(official, observed).assign(cohort="original", observation_reason=None)
    extra = regime.normalize_book(extra, observed).assign(cohort="observed")
    reasons = extra.funding_receipt.map(lambda value: json.loads(value).get("observation_reason"))
    extra = extra.assign(observation_reason=reasons).loc[reasons.isin(INCLUDED)]
    after_start = pd.concat([official, extra]).loc[lambda rows: rows.signal_at.gt(start) & rows.sealed_at.gt(start)]
    if after_start.duplicated(["cohort", "signal_at"]).any():
        raise ValueError("The comparison requires one verified proposal per hourly source and clock")
    offers = after_start.drop_duplicates("signal_at", keep="first").set_index("signal_at", drop=False).sort_index()
    clock_week = offers.signal_at.dt.to_period(WEEK).dt.start_time
    covered, admitted, above_floor = [], [], []
    for week, frozen, decisions in snapshots:
        assigned = offers.loc[clock_week.eq(week) & offers.signal_at.gt(frozen) & offers.sealed_at.gt(frozen)]
        covered.append(assigned)
        week_admitted = regime.eligible(assigned, decisions)
        admitted.append(week_admitted)
        for row in assigned.loc[assigned.probability.ge(TARGET)].itertuples():
            decision = decisions.get(f"{row.market_regime}/{row.verdict}", {})
            rule = decision.get("rule")
            wick = rule["wick_rule"] if rule is not None else None
            passed = row.Index in week_admitted.index
            above_floor.append({"signal_at_kst": row.signal_at.isoformat(), "cohort": row.cohort, "ticker": row.ticker,
                                "observation_reason": row.observation_reason,
                                "regime": row.market_regime, "direction": row.verdict, "probability": float(row.probability),
                                "weekly_evidence_source": decision.get("source"), "adverse_wick_to_atr": float(row.adverse_wick_to_atr),
                                "weekly_wick_range": [wick["minimum"], wick["maximum"]] if wick else None,
                                "weekly_decision": "eligible" if passed else "no_weekly_rule" if rule is None else "outside_weekly_wick"})
    visible = pd.concat(covered) if covered else offers.iloc[:0]
    candidates = pd.concat(admitted) if admitted else offers.iloc[:0]
    earlier = regime.EXECUTION.DISJOINT(candidates.loc[candidates.cohort.eq("original")])
    wider = regime.EXECUTION.DISJOINT(candidates)
    active = wider.loc[wider.cohort.eq("observed")]
    displaced = earlier.loc[~earlier.index.isin(wider.index)]
    recent = sorted(above_floor, key=lambda row: row["signal_at_kst"], reverse=True)[:funding.audit.RECENT]
    for row in recent:
        clock = pd.Timestamp(row["signal_at_kst"])
        row["booked_in_original"] = clock in earlier.index
        row["booked_in_expanded"] = clock in wider.index
    funnel, quality = {}, {}
    for name, bought in (("original", earlier), ("observed", active)):
        scanned = visible.loc[visible.cohort.eq(name)]
        quality[name] = score_quality(scanned)
        funnel[name] = {"verified_clocks_after_start": int(offers.cohort.eq(name).sum()), "covered_by_weekly_plan": len(scanned),
                        "above_55_percent": int(scanned.probability.ge(TARGET).sum()), "passed_weekly_rule": int(candidates.cohort.eq(name).sum()),
                        "booked": len(bought), "settled": int(bought.settled_at.notna().sum())}
    overdue, delta, omit = settlement_delta(earlier, wider, observed)
    expanded_stats = regime.outcomes(wider)
    qualified = bool(delta is not None and expanded_stats["passes_forward_validation"] and delta > 0.
                     and len(omit) >= 2 and all(item["net_delta_pct"] > 0. for item in omit.values()))
    by_context = {f"{state}/{side}": regime.outcomes(wider.loc[wider.market_regime.eq(state) & wider.verdict.eq(side)])
                  for state in funding.audit.REGIMES for side in funding.audit.SIDES}
    result = {"funnel": funnel, "duplicate_clock_observations_ignored": len(after_start) - len(offers),
            "recent_55_candidates": recent, "score_quality_before_wick_and_capacity": quality,
            "original_weekly": regime.outcomes(earlier), "expanded_weekly": expanded_stats,
            "added_observation_positions": regime.outcomes(active), "displaced_original_positions": regime.outcomes(displaced),
            "expanded_by_regime_and_direction": by_context,
            "overdue_settlement_slots_across_both_books": overdue, "matured_net_delta_pct": delta, "matured_omit_each_month": omit,
            "passes_forward_validation": qualified}
    if threshold_start is not None:
        result["additional_score_comparison"] = score_thresholds(visible, candidates, threshold_start, observed)
    return result


def review(funding_report, primary, observation_report, observed_rows, now, *, journal, official_path=funding.DB):
    if funding_report is None or primary is None or observed_rows is None:
        return {"status": "awaiting_audited_journals"}
    weekly = funding_report.get("weekly_regime_forward", {})
    if weekly.get("status") != "paper_comparison":
        return {"status": "awaiting_original_weekly_plan"}
    if funding_report["paper_audit"]["violations"] or observation_report["paper_audit"]["violations"]:
        return {"status": "journal_audit_failed"}
    observed = now()
    hold = int(funding.combined.HOLD / funding.combined.MINUTE)
    entry = int(funding.combined.ENTRY / funding.combined.MINUTE)
    identity = ("expanded_weekly_calendar_v1", weekly["revision"], TARGET, entry, hold, funding.audit.FEE, funding.audit.SLIP, sorted(INCLUDED))
    revision = sha256(json.dumps(identity).encode()).hexdigest()
    snapshots = calendar(official_path, weekly["revision"], observed)
    if not snapshots:
        return {"status": "awaiting_weekly_decisions"}
    start = registered_at(journal, revision, observed)
    threshold_revision = sha256(json.dumps(("additional_score_floors_v1", revision, ADDITIONAL_SCORE_FLOORS)).encode()).hexdigest()
    threshold_start = registered_at(journal, threshold_revision, observed)
    comparison = compare(primary, observed_rows, snapshots, start, observed, threshold_start=threshold_start)
    comparison["additional_score_comparison"]["revision"] = threshold_revision
    return {"status": "prospective_calendar_comparison", "revision": revision, "registered_at_kst": start.isoformat(),
            "observed_at_kst": observed.isoformat(), "original_weekly_revision": weekly["revision"],
            "win_floor": TARGET, "entry_delay_minutes": entry, "hold_minutes": hold, "position_limit": 1, "starts_flat": True,
            "fee_per_side": funding.audit.FEE, "slippage_per_side": funding.audit.SLIP,
            **comparison}


def replay_current(control, plans, path, observed):
    with closing(connect_readonly(path)) as db:
        book = funding.read_book(db)
    active = next((plan for plan in plans.values() if plan["metadata"]["month_kst"] == observed.to_period("M").start_time.isoformat()), None)
    proof = funding.audit_report(book, plans, control, observed, active)
    return proof, funding.audit.verified_rows(book, proof["violations"])


def register_existing(now=kst_now):
    import score_entry_binance_candle_funding_observation as observation

    control = funding.combined.load()
    if control is None:
        raise ValueError("Register the combined paper plan before starting the calendar comparison")
    plans = funding.load_plans(control)
    if not plans:
        raise ValueError("Register the funding paper plan before starting the calendar comparison")
    observed = now()
    reference = json.loads(funding.REPORT.read_text(encoding="utf-8"))
    official_proof, official = replay_current(control, plans, funding.DB, observed)
    observation_proof, extra = replay_current(control, plans, observation.DB, observed)
    report = review({**reference, "paper_audit": official_proof}, official, {"paper_audit": observation_proof}, extra,
                    lambda: observed, journal=observation.DB)
    older = json.loads(observation.REPORT.read_text(encoding="utf-8"))
    write_json(observation.REPORT, {**older, "weekly_calendar_paper": report})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-from-audited-journals", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(register_existing(), allow_nan=False))
