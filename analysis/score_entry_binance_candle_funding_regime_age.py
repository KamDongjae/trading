"""Compare early and established market regimes on verified four-hour funding scores."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_funding_paper_plan as plan
import score_entry_binance_candle_funding_regime_cut_walk as cut_study
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


OUTPUT = plan.blend.OUTPUT.with_name("score_entry_binance_candle_funding_regime_age.json")
HOUR = pd.Timedelta(hours=1)
EARLY_HOURS = 4
PHASES = ("first_four_hours", "established", "unknown_age")
EXECUTION = plan.pair.EXECUTION


def regime_age(candidates):
    state = candidates[["timestamp", "market_regime"]].drop_duplicates().set_index("timestamp").market_regime.sort_index()
    if not state.index.is_unique:
        raise ValueError("A historical hour has conflicting market regimes")
    valid_state = state.isin(plan.audit.REGIMES)
    contiguous = state.index.to_series().diff().eq(HOUR) & valid_state & valid_state.shift(fill_value=False)
    change = contiguous & state.ne(state.shift())
    runs = (~contiguous | change).cumsum()
    age = state.groupby(runs).cumcount() + 1
    start_known = change.groupby(runs).transform("first")
    phase = pd.Series("unknown_age", index=state.index)
    phase.loc[age.gt(EARLY_HOURS)] = "established"
    phase.loc[start_known & age.le(EARLY_HOURS)] = "first_four_hours"
    phase.loc[~valid_state] = "unknown_age"
    transition = state.index.to_series().groupby(runs, sort=False).transform("first").where(start_known)
    return pd.DataFrame({"state": state, "phase": phase, "transition_at": transition})


def attach(ledger, ages):
    matched = ledger.signal_at.map(ages.state).eq(ledger.market_regime)
    return ledger.assign(regime_age_matched=matched, regime_phase=ledger.signal_at.map(ages.phase).where(matched).fillna("unknown_age"),
                         confirmed_transition_at=ledger.signal_at.map(ages.transition_at).where(matched))


def fixed_same_count(fixed):
    slots = EXECUTION.DISJOINT(fixed)
    surviving = slots.loc[slots.regime_phase.ne(PHASES[0])]
    return plan.ranges.same_count(slots, surviving)


def rules_by_phase(ledger, future):
    output, audit = [], []
    for month, rows in future.groupby("block_start", sort=True):
        earlier = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - pd.DateOffset(months=12))]
        baseline, _ = plan.pooled.forecast_month(earlier, rows)
        counts = {}
        for phase, batch in rows.groupby("regime_phase"):
            history = earlier.loc[earlier.regime_phase.eq(phase)]
            support = len(EXECUTION.DISJOINT(history.loc[history.probability.ge(TARGET)]))
            if phase != "unknown_age" and support >= MIN_CALIBRATION:
                selected, _ = plan.pooled.forecast_month(history, batch)
                method = "same_phase_evidence"
            else:
                selected = baseline.loc[baseline.index.isin(batch.index)]
                method = "original_monthly_rules"
            output.append(selected)
            counts[phase] = {"prior_55_clocks": support, "method": method}
        audit.append({"month_kst": month.isoformat(), "last_prior_outcome_kst": earlier.complete_at.max().isoformat()
                      if len(earlier) else None, "phase_decisions": counts})
    return pd.concat(output), audit


def compare(ledger, reference, weekly_reference, year):
    future = ledger.loc[ledger.signal_at.ge(pd.Timestamp(year, 1, 1))]
    if len(future) != reference["clocks"] or future.signal_at.max().isoformat() != reference["latest_signal_kst"]:
        raise ValueError(f"{year}: the regime-phase score clocks differ from the frozen funding report")
    fixed = plan.ranges.apply(future, reference["frozen_wick"])
    monthly, _ = plan.pooled.pooled_monthly(ledger, future)
    weekly = pd.concat([plan.pooled.forecast_month(
        ledger.loc[ledger.complete_at.lt(week) & ledger.signal_at.ge(week - pd.DateOffset(months=12))], offered)[0]
                       for week, offered in future.groupby(future.signal_at.dt.to_period("W-SUN").dt.start_time, sort=True)])
    expected = reference["models"]["monthly_regime_blend"]["policies"]
    for rows, published in ((fixed, expected["fixed_55_and_wick"]),
                            (monthly, expected["monthly_regime_evidence"]), (weekly, weekly_reference)):
        if plan.pair.policy_summary(rows)["one_position"] != published["one_position"]:
            raise ValueError(f"{year}: a published baseline could not be reproduced")
    age_monthly, audit = rules_by_phase(ledger, future)
    arms = {"fixed_wick": fixed, "fixed_wick_after_first_four_hours": fixed.loc[fixed.regime_phase.ne(PHASES[0])],
            "monthly": monthly, "monthly_after_first_four_hours": monthly.loc[monthly.regime_phase.ne(PHASES[0])],
            "monthly_using_phase_evidence": age_monthly,
            "weekly": weekly, "weekly_after_first_four_hours": weekly.loc[weekly.regime_phase.ne(PHASES[0])]}
    if any(rows.probability.lt(TARGET).any() for rows in arms.values()):
        raise ValueError("A phase policy bypassed the original 55% score floor")
    scenarios = {}
    for name, offers in arms.items():
        occupied = EXECUTION.DISJOINT(offers)
        scenarios[name] = {**plan.pair.policy_summary(offers), "by_phase": {
            phase: observed_target(occupied.loc[occupied.regime_phase.eq(phase), "net_pct"]) for phase in PHASES}}
    return {"clocks": len(future), "matching_regime_clocks": int(future.regime_age_matched.sum()),
            "all_55_by_phase": {phase: observed_target(EXECUTION.DISJOINT(
                future.loc[future.regime_phase.eq(phase) & future.probability.ge(TARGET)]).net_pct) for phase in PHASES},
            "fixed_wick_same_count": fixed_same_count(fixed), "policies": scenarios, "monthly_phase_audit": audit}


def archived_states():
    two = plan.TWO
    old = two.vintage.vintage.load_earlier()
    modern = joblib.load(two.cohort.study.CACHE)["rows"]
    fields = ["timestamp", "market_regime"]
    return regime_age(pd.concat([old.loc[old.timestamp.lt("2023-01-01"), fields], modern.loc[modern.timestamp.ge("2023-01-01"), fields]]))


def main(cache):
    report = plan.blend.OUTPUT.read_bytes()
    sha = sha256(report).hexdigest()
    references = json.loads(report)["results"]
    anchor = json.loads(cut_study.OUTPUT.read_text(encoding="utf-8"))
    saved = joblib.load(cache)
    if saved["source_sha256"] != sha or anchor["reference_sha256"] != sha:
        raise ValueError("Use the verified funding-score cache and matching weekly study")
    states = archived_states()
    results = {}
    for year, book in sorted(saved["forecasts"].items()):
        key = str(year)
        result = compare(attach(book, states), references[key], anchor["results"][key]["policies"]["weekly_55"], year)
        results[key] = result
        print(year, result["matching_regime_clocks"], result["clocks"],
              {name: (p["one_position"]["n"], p["one_position"]["wins"], round(p["one_position"]["sum_net_pct"], 2))
               for name, p in result["policies"].items()}, flush=True)
    write_json(OUTPUT, {"reference_sha256": sha, "results": results, "first_hours_since_change": EARLY_HOURS,
                        "fee_per_side": plan.funding.ARCHIVE.FEE, "slippage_per_side": plan.funding.ARCHIVE.SLIP,
                        "entry_delay_minutes": plan.TWO.cohort.PRIMARY_DELAY, "hold_minutes": plan.TWO.movement.minute.HOLD_MINUTES,
                        "win_floor": TARGET, "protocol": ("Use archived hourly states already known when each score was published. "
                                     "An early regime needs an observed change between adjacent hours. Five or more adjacent hours "
                                     "in the same regime establish persistence. Gaps and disagreements leave age unknown, and "
                                     "unknown ages retain the original rules. Learn phase-specific rules only from earlier settled "
                                     "outcomes before each month, with the existing evidence and one-position checks.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    main(parser.parse_args().baseline_cache)
