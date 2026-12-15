"""Test whether regime age and observed market direction improve funded four-hour admissions."""

from hashlib import sha256

import pandas as pd

import score_entry_binance_candle_funded_regime_transition_direction as transition
import score_entry_binance_candle_funded_return_tail_veto as base
from score_entry_net_policy_audit import MIN_CALIBRATION, ROOT, kst_now
from simulation_review import write_json


OUT = base.OUT.with_stem("score_entry_binance_candle_funded_return_regime_phase")
EARLY, ESTABLISHED, UNKNOWN = transition.age.PHASES
PHASES = (EARLY, ESTABLISHED)
STATES = base.SCORE.STATES


def market_inputs(entries, market):
    context = market[["market_state", "regime_phase", "market_change_4h"]]
    matched = entries.join(context, on="signal_at", validate="many_to_one")
    exact = matched.market_regime.eq(matched.market_state)
    momentum = matched.market_change_4h.where(matched.verdict.eq("LONG"), -matched.market_change_4h)
    return matched.assign(phase=matched.regime_phase.where(exact).fillna(UNKNOWN),
                          aligned_market_momentum=exact & momentum.gt(0.))


def compare_phase_gate(entered, matching, selected):
    combined = base.FOUR.compare(entered, selected, selected)
    same_phase = base.FOUR.compare(matching, selected, selected)
    return {**combined, "same_phase_control": same_phase["same_count_native"],
            "net_delta_vs_same_phase_pct": same_phase["net_delta_at_same_count_pct"],
            "same_phase_omission_delta_pct": same_phase["net_delta_by_month_omission"],
            "passes_both_same_count_controls": bool(combined["passes_with_same_count_improvement"]
                                                    and same_phase["passes_with_same_count_improvement"])}


def compare(entered, risk_caps):
    result = {"fixed_55": base.FOUR.metric(entered),
              "unmatched_or_unknown_age": int(entered.phase.eq(UNKNOWN).sum()), "phases": {}}
    for phase in PHASES:
        matching = entered.loc[entered.phase.eq(phase)]
        aligned = matching.loc[matching.aligned_market_momentum]
        arms = {"phase_only": base.FOUR.compare(entered, matching, matching),
                "with_market_direction": compare_phase_gate(entered, matching, aligned)}
        if phase in risk_caps:
            cap = risk_caps[phase]
            safer = matching.loc[matching.severe_loss_probability.le(cap)]
            arms["with_low_tail_risk"] = {**compare_phase_gate(entered, matching, safer), "earlier_risk_ceiling": cap}
        result["phases"][phase] = arms
    return result


def evaluate(rounds, risk_caps):
    return {state: compare(base.scope(rounds, state), risk_caps) for state in ("all", *STATES)}


def qualifying(cases):
    return [(phase, policy) for phase, arms in cases["phases"].items() for policy, trial in arms.items()
            if trial.get("passes_both_same_count_controls", trial["passes_with_same_count_improvement"])]


def run():
    observed = pd.Timestamp(kst_now())
    source, hashes, fit, earlier, held = base.priced_books()
    market = transition.market_history(observed, start=earlier.signal_at.min() - pd.Timedelta(days=7), history=ROOT / "history_binance")
    if market.empty or not market.index.is_unique:
        raise ValueError("Each funded signal needs an unambiguous closed market clock")
    fields = ["market_state", "regime_phase", "market_change_4h"]
    timeline = market.loc[market.index.isin(pd.concat([earlier.signal_at, held.signal_at])), fields]
    hashes = {**hashes, "closed_phase_inputs_sha256": sha256(timeline.to_json(date_format="iso", orient="split").encode()).hexdigest()}
    walked = market_inputs(base.prior_picks(earlier), market)
    risk_caps = {phase: float(rows.severe_loss_probability.median()) for phase, rows in walked.groupby("phase")
                 if phase in PHASES and len(rows) >= MIN_CALIBRATION}
    prior = evaluate(walked, risk_caps)
    rules = {}
    for state in STATES:
        candidates = qualifying(prior[state])
        if candidates:
            def evidence(rule):
                phase, policy = rule
                best = prior[state]["phases"][phase][policy]
                return min(best["net_delta_by_month_omission"].values()), best["paid"]["n"]
            phase, policy = max(candidates, key=evidence)
            rules[state] = {"phase": phase, "policy": policy}
    by_calendar = {}
    for calendar, rows in held.groupby("calendar"):
        entered = base.entered_positions(base.ranked_positions(base.forecast(earlier, rows)))
        by_calendar[calendar] = evaluate(market_inputs(entered, market), risk_caps)
    passed = [state for state, rule in rules.items() if all(
        (rule["phase"], rule["policy"]) in qualifying(values[state]) for values in by_calendar.values())]
    keys = ("revision", "expanded_revision", *base.returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": observed.isoformat(),
                     "sources": hashes, "fit": fit, "rules_from_2025": rules, "earlier_out_of_time": prior,
                     "earlier_median_severe_loss_risk_by_phase": risk_caps,
                     "by_calendar": by_calendar, "passes_both_calendars_by_regime": passed})
    print("Funded phase rules fitted in 2025", rules, "passed both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
