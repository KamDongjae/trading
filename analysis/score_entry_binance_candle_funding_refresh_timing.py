"""Compare calendar and signal-triggered refreshes on the frozen Binance funding scores."""
import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_funding_paper_plan as plan
import score_entry_binance_candle_funding_regime_age as phases
import score_entry_binance_candle_funding_regime_cut_walk as weekly
from score_entry_net_policy_audit import TARGET, observed_target
from simulation_review import write_json


OUTPUT = plan.blend.OUTPUT.with_name("score_entry_binance_candle_funding_refresh_timing.json")
WEEK_END = {"monday": "SUN", "tuesday": "MON", "wednesday": "TUE", "thursday": "WED",
            "friday": "THU", "saturday": "FRI", "sunday": "SAT"}
LOOKBACK = pd.DateOffset(months=12)
EXECUTION = plan.pair.EXECUTION


def boundaries(offers):
    signal = offers.signal_at
    month = signal.dt.to_period("M").dt.start_time
    weeks = {f"week_{name}": signal.dt.to_period(f"W-{end}").dt.start_time for name, end in WEEK_END.items()}
    early = offers.regime_phase.eq(phases.PHASES[0])
    transition = offers.confirmed_transition_at.where(early).fillna(month)
    if transition.gt(signal).any():
        raise ValueError("A regime refresh cannot be set by a future observation")
    return {"monthly": month, **weeks, "daily": signal.dt.normalize(),
            "weekly_during_first_four_hours": month.where(~early, weeks["week_monday"]),
            "refresh_at_observed_transition": transition}


def apply_calendars(ledger, offers):
    @cache
    def history(boundary):
        return ledger.loc[ledger.complete_at.lt(boundary) & ledger.signal_at.ge(boundary - LOOKBACK)]

    @cache
    def evidence(boundary, state=None, side=None):
        settled = history(boundary)
        if side is not None:
            settled = settled.loc[settled.verdict.eq(side)]
        if state is not None:
            settled = settled.loc[settled.market_regime.eq(state)]
        return plan.pooled.evidence(settled)

    results, receipts = {}, {}
    for policy, cutoffs in boundaries(offers).items():
        selected, report = [], []
        for (boundary, state, side), block in offers.groupby([cutoffs, "market_regime", "verdict"], sort=True):
            scope, rule = plan.pooled.choose_evidence(evidence(boundary, state, side), evidence(boundary, side=side), evidence(boundary))
            if rule is not None:
                guard = rule["wick_rule"]
                passed = block if guard is None else plan.ranges.apply(block, guard)
                selected.append(passed)
            report.append({"boundary_kst": boundary.isoformat(), "context": f"{state}/{side}", "scope": scope,
                           "offered": len(block), "rule": rule,
                           "latest_prior_settlement_kst": history(boundary).complete_at.max().isoformat() if len(history(boundary)) else None})
        results[policy] = pd.concat(selected) if selected else offers.iloc[:0]
        receipts[policy] = report
    return results, receipts


def delta_after_omissions(candidate, reference):
    first = candidate["omit_signal_month"]
    second = reference["omit_signal_month"]
    return {month: float(first.get(month, candidate)["one_position"]["sum_net_pct"]
                         - second.get(month, reference)["one_position"]["sum_net_pct"])
            for month in sorted(first.keys() | second.keys())}


def weekly_majority(offers, calendar_results):
    ballots = pd.DataFrame({day: offers.index.isin(calendar_results[f"week_{day}"].index) for day in WEEK_END}, index=offers.index)
    return offers.loc[ballots.sum(axis=1).gt(len(WEEK_END) // 2)]


def policy_result(rows, monday):
    booked = EXECUTION.DISJOINT(rows)
    return {**plan.pair.policy_summary(rows), "net_delta_vs_monday_pct": float(booked.net_pct.sum() - monday.net_pct.sum()),
            "new_vs_monday": observed_target(booked.loc[~booked.index.isin(monday.index), "net_pct"]),
            "removed_vs_monday": observed_target(monday.loc[~monday.index.isin(booked.index), "net_pct"]),
            "first_four_hours": observed_target(booked.loc[booked.regime_phase.eq(phases.PHASES[0]), "net_pct"])}


def compare(ledger, expected, weekly_reference, year):
    begin = pd.Timestamp(year, 1, 1)
    all_scores = ledger.loc[ledger.signal_at.ge(begin)]
    if len(all_scores) != expected["clocks"] or all_scores.signal_at.max().isoformat() != expected["latest_signal_kst"]:
        raise ValueError(f"{year}: the calendar changed the source forecast universe")
    candidates = all_scores.loc[all_scores.probability.ge(TARGET)]
    strategies, evidence = apply_calendars(ledger, candidates)
    strategies["weekly_majority"] = weekly_majority(candidates, strategies)
    strategies["fixed_55_and_wick"] = plan.ranges.apply(all_scores, expected["frozen_wick"])
    week = EXECUTION.DISJOINT(strategies["week_monday"])
    baseline = expected["models"]["monthly_regime_blend"]["policies"]
    controls = {"monthly": baseline["monthly_regime_evidence"], "week_monday": weekly_reference,
                "fixed_55_and_wick": baseline["fixed_55_and_wick"]}
    results = {}
    for name, rows in strategies.items():
        summary = policy_result(rows, week)
        if name in controls and summary["one_position"] != controls[name]["one_position"]:
            raise ValueError(f"{year}: {name} did not reproduce the original timing evidence")
        results[name] = summary
    monday = results["week_monday"]
    for result in results.values():
        result["net_delta_vs_monday_omitting_month_pct"] = delta_after_omissions(result, monday)
    return {"original_clocks": len(all_scores), "raw_55_candidates": len(candidates), "policies": results, "decision_receipts": evidence}


def main(baseline_cache):
    frozen = plan.blend.OUTPUT.read_bytes()
    source_sha = sha256(frozen).hexdigest()
    controls = json.loads(frozen)["results"]
    established = json.loads(weekly.OUTPUT.read_text(encoding="utf-8"))
    saved = joblib.load(baseline_cache)
    if source_sha != saved["source_sha256"] or source_sha != established["reference_sha256"]:
        raise ValueError("Use the published frozen score cache and its audited weekly experiment")
    ages = phases.archived_states()
    results = {}
    for year, scores in sorted(saved["forecasts"].items()):
        key = str(year)
        result = compare(phases.attach(scores, ages), controls[key], established["results"][key]["policies"]["weekly_55"], year)
        results[key] = result
        print(year, {name: (p["one_position"]["n"], p["one_position"]["wins"], round(p["one_position"]["sum_net_pct"], 2))
                     for name, p in result["policies"].items()}, flush=True)
    write_json(OUTPUT, {"reference_sha256": source_sha, "results": results, "win_floor": TARGET,
                        "fee_per_side": plan.funding.ARCHIVE.FEE, "slippage_per_side": plan.funding.ARCHIVE.SLIP,
                        "entry_delay_minutes": plan.TWO.cohort.PRIMARY_DELAY, "hold_minutes": plan.TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Hold score direction and cost fixed. Retain the original monthly and Monday controls, "
                                     "test each weekday as the weekly anchor, and test daily and observed-transition boundaries. "
                                     "At a boundary use only the preceding 12 months of already completed outcomes. The early "
                                     "hybrid uses weekly evidence only in the first four hours of an observed adjacent change; "
                                     "the transition hybrid freezes at the actual change. Both use monthly rules otherwise. The "
                                     "majority policy needs admission from four of the seven weekly anchors at the same clock. "
                                     "Reallocate one global four-hour position and omit each month in turn. The additional "
                                     "schedules are tested on the same archival years that motivated the follow-up.")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline-cache", type=Path, required=True)
    main(p.parse_args().baseline_cache)
