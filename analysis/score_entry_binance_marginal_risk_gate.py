"""Bound fixed-clock selection and test causal adverse-move filters on the weekly strategy."""
import numpy as np
import pandas as pd

import score_entry_binance_marginal_minute as minute
from score_entry_net_policy_audit import MIN_CALIBRATION, STATES, observed_target
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


execution = minute.execution
archive = minute.archive
OUTPUT = archive.ROOT / "results/score_entry_binance_marginal_risk_gate.json"
CASES = {"adverse_4h_pct": (8., 10., 12., 15., 18., 22., 25.),
         "adverse_24h_pct": (12., 15., 18., 20., 25., 30., 35.),
         "adverse_4h_in_atr": (3., 4., 5., 6., 8.)}
RANKS = ("probability", "edge", "direction_prior", "relative_r4_per_atr", "relative_r24_per_atr", "low_atr")
SIDES = ("LONG", "SHORT")
REGIMES = tuple(state for state in STATES if state != "unknown")
HOLDOUT_START = pd.Timestamp("2026-01-01")
PRIMARY_DELAY = 2


def repriced(signals, prices, offset):
    rows = signals.loc[signals.index.isin(prices[0])]
    quotes = pd.DataFrame([prices[offset][i] for i in rows.index], columns=["entry", "exit"], index=rows.index, dtype=float)
    _, net = archive.entry_returns(rows.verdict, quotes.entry, quotes.exit)
    shift = pd.Timedelta(minutes=offset)
    return rows.assign(signal_at=rows.timestamp, timestamp=rows.timestamp + shift, complete_at=rows.complete_at + shift,
                       net_pct=net, adverse_4h_pct=-rows.signed_r4, adverse_24h_pct=-rows.signed_r24,
                       adverse_4h_in_atr=-rows.signed_r4 / rows.atr_pct.clip(lower=.2), low_atr=-rows.atr_pct)


def fixed_clock(rows):
    baseline = execution.DISJOINT(rows)
    offered = rows.loc[rows.timestamp.isin(baseline.timestamp)]
    sizes = offered.groupby("timestamp").ticker.size()
    result = {}
    for key in (*RANKS, "net_pct"):
        trades = execution.DISJOINT(offered, score=key)
        if not pd.Index(trades.timestamp).equals(pd.Index(baseline.timestamp)):
            raise ValueError("A rank changed the fixed portfolio time slots")
        name = "realized_net_upper_bound" if key == "net_pct" else key
        result[name] = {**observed_target(trades.net_pct), "different_symbol_slots": len(set(trades.index) - set(baseline.index))}
    worst = baseline.nsmallest(5, "net_pct")
    paired = offered.assign(won=offered.net_pct.gt(0)).groupby("timestamp").won.nunique().gt(1)
    return {"slots": len(baseline), "competing_slots": int(sizes.gt(1).sum()), "competing_slots_with_both_outcomes": int(paired.sum()),
            "largest_concurrent_batch": int(sizes.max()) if len(sizes) else 0, "ranks": result,
            "largest_losses": worst[["signal_at", "ticker", "verdict", "market_regime", "probability", "adverse_4h_pct",
                                    "adverse_24h_pct", "net_pct"]].assign(signal_at=worst.signal_at.map(pd.Timestamp.isoformat)).to_dict("records")}


def score_gate(rows, reference, field, limit):
    kept = rows.loc[rows[field].le(limit)]
    if len(kept) == len(rows):
        return None
    selected = execution.DISJOINT(kept)
    proof = {"field": field, "maximum": limit, "removed_offers": len(rows) - len(kept),
             "retained_slot": observed_target(selected.net_pct), "retained_all": observed_target(kept.net_pct),
             "slot_net_delta_pct": float(selected.net_pct.sum() - reference.net_pct.sum()), "qualified": False}
    months = rows.block_start.unique()
    if (len(selected) < MIN_CALIBRATION or len(months) < 2 or proof["slot_net_delta_pct"] <= 0
            or not target_hit(selected.net_pct) or not target_hit(kept.net_pct)):
        return proof
    deltas = []
    for month in months:
        before = execution.DISJOINT(rows.loc[rows.block_start.ne(month)])
        remainder = kept.loc[kept.block_start.ne(month)]
        after = execution.DISJOINT(remainder)
        improvement = after.net_pct.sum() - before.net_pct.sum()
        if improvement <= 0 or not target_hit(after.net_pct) or not target_hit(remainder.net_pct):
            return proof
        deltas.append(float(improvement))
    return {**proof, "qualified": True, "worst_slot_gain_omitting_one_month_pct": min(deltas)}


def fit_scope(rows, *, cases=CASES):
    if len(rows) < MIN_CALIBRATION:
        return None, []
    before = execution.DISJOINT(rows)
    options = [proof for field, limits in cases.items() for limit in limits if (proof := score_gate(rows, before, field, limit))]
    supported = [proof for proof in options if proof["qualified"]]
    choice = max(supported, key=lambda rule: (rule["worst_slot_gain_omitting_one_month_pct"], rule["retained_slot"]["n"]), default=None)
    return choice, options


def fit_profile(rows, *, local_regimes, cases=CASES):
    contexts = [(side, state) for side in SIDES for state in REGIMES] if local_regimes else [(side,) for side in SIDES]
    profile, audit = {}, {}
    for context in contexts:
        subset = rows.loc[rows.verdict.eq(context[0])]
        if local_regimes:
            subset = subset.loc[subset.market_regime.eq(context[1])]
        picked, tried = fit_scope(subset, cases=cases)
        if picked is not None:
            profile[context] = picked
        audit["/".join(context)] = tried
    return profile, audit


def apply_profile(rows, profile):
    allowed = pd.Series(True, index=rows.index)
    for context, rule in profile.items():
        applies = rows.verdict.eq(context[0])
        if len(context) == 2:
            applies &= rows.market_regime.eq(context[1])
        allowed.loc[applies] = rows.loc[applies, rule["field"]].le(rule["maximum"])
    return rows.loc[allowed]


def compare_guard(original, filtered):
    before = execution.DISJOINT(original)
    after = execution.DISJOINT(filtered)
    common = pd.Index(before.timestamp).intersection(after.timestamp)
    at_shared_before = before.loc[before.timestamp.isin(common)]
    at_shared_after = after.loc[after.timestamp.isin(common)]
    lost, gained = before.loc[~before.timestamp.isin(common)], after.loc[~after.timestamp.isin(common)]
    omissions = {}
    for month in sorted(original.block_start.unique()):
        earlier = execution.DISJOINT(original.loc[original.block_start.ne(month)])
        later = execution.DISJOINT(filtered.loc[filtered.block_start.ne(month)])
        omissions[month.date().isoformat()] = float(later.net_pct.sum() - earlier.net_pct.sum())
    return {"per_signal": execution.report_sample(filtered), "baseline_slot": observed_target(before.net_pct),
            "slot_net_gain_pct": float(after.net_pct.sum() - before.net_pct.sum()),
            "after_each_month_omission_slot_net_gain_pct": omissions,
            "filtered_out_offers": int(len(original) - len(filtered)),
            "equal_clock_and_trade_count": {"baseline": observed_target(at_shared_before.net_pct),
                                            "filtered": observed_target(at_shared_after.net_pct)},
            "no_longer_selected_slots": observed_target(lost.net_pct), "newly_selected_slots": observed_target(gained.net_pct)}


def monthly_profiles(scored, current, *, cases=CASES, local_regimes=False):
    parts, timeline = [], []
    work = current.signal_at.dt.to_period("M").dt.start_time
    for started, offered in current.groupby(work, sort=True):
        earlier = scored.loc[scored.complete_at.lt(started) & scored.signal_at.ge(started - pd.DateOffset(months=12))]
        profile, _ = fit_profile(earlier, local_regimes=local_regimes, cases=cases)
        parts.append(apply_profile(offered, profile))
        timeline.append({"month_kst": started.isoformat(), "last_settled_before_month_kst": earlier.complete_at.max().isoformat() if len(earlier) else None,
                         "limits": {"/".join(key): value for key, value in profile.items()}})
    return pd.concat(parts), timeline


def can_reverse(rows, prices):
    endpoints = pd.DataFrame([prices[index] for index in rows.index], index=rows.index, columns=["entry", "exit"], dtype=float)
    swapped = rows.verdict.map({"LONG": "SHORT", "SHORT": "LONG"})
    _, revised = archive.entry_returns(swapped, endpoints.entry, endpoints.exit)
    return rows.assign(reversed_verdict=swapped, reversed_net_pct=revised)


def reverse_rule(baseline, field, limit):
    # Restrict the direction change to the countertrend short pattern under investigation.
    switched = baseline.verdict.eq("SHORT") & baseline[field].gt(limit)
    revised = baseline.assign(verdict=baseline.verdict.where(~switched, baseline.reversed_verdict),
                               net_pct=baseline.net_pct.where(~switched, baseline.reversed_net_pct))
    base_switches = baseline.loc[switched]
    switches = revised.loc[switched]
    months = baseline.block_start.unique()
    omissions = {month.date().isoformat(): float((revised.net_pct - baseline.net_pct).loc[baseline.block_start.ne(month)].sum())
                 for month in sorted(months)}
    assessment = execution.report_sample(revised)
    qualifies = (assessment["holdout_55_profit_and_omissions"] and switches.block_start.nunique() >= 2
                 and target_hit(switches.net_pct) and min(omissions.values(), default=0) > 0)
    return {"field": field, "cut": limit, "qualifies_in_this_window": bool(qualifies), "reversed_signal_months": switches.block_start.nunique(),
            "original_positions_in_switched_slots": observed_target(base_switches.net_pct),
            "reversed_positions_in_switched_slots": observed_target(switches.net_pct), "all_fixed_slots": assessment["one_position"],
            "slot_net_delta_pct": float(revised.net_pct.sum() - baseline.net_pct.sum()),
            "slot_net_delta_omit_signal_month_pct": omissions}


def reversed_direction_test(prior, holdout, prices):
    calibration = can_reverse(execution.DISJOINT(prior), prices)
    candidates = [reverse_rule(calibration, feature, limit) for feature, limits in CASES.items() for limit in limits]
    chosen = max((rule for rule in candidates if rule["qualifies_in_this_window"]), default=None,
                 key=lambda rule: min(rule["slot_net_delta_omit_signal_month_pct"].values()))
    most_profitable = max(candidates, key=lambda rule: rule["all_fixed_slots"]["sum_net_pct"])
    test = can_reverse(execution.DISJOINT(holdout), prices)
    return {"grid_2025_only": candidates, "chosen_using_2025_only": chosen,
            "result_2026": reverse_rule(test, chosen["field"], chosen["cut"]) if chosen is not None else None,
            "highest_net_diagnostic_only": {"calibration_2025": most_profitable,
                                           "holdout_2026": reverse_rule(test, most_profitable["field"], most_profitable["cut"])}}


def main():
    original, reference = minute.weekly_admissions()
    quotes, missing, sources = minute.load_quotes(original)
    rows = repriced(original, quotes, PRIMARY_DELAY)
    past = rows.loc[rows.complete_at.lt(HOLDOUT_START)]
    current = rows.loc[rows.signal_at.ge(HOLDOUT_START)]
    baseline = {year: fixed_clock(window) for year, window in (("2025", past), ("2026", current))}
    reversed_direction = reversed_direction_test(past, current, quotes[PRIMARY_DELAY])
    profiles, report = {}, {}
    for name, local in (("fixed_side_limits", False), ("fixed_side_regime_limits", True)):
        profile, audit = fit_profile(past, local_regimes=local)
        profiles[name] = profile
        report[name] = {"frozen_from_2025": {"/".join(key): value for key, value in profile.items()},
                        "calibration_grid_2025": audit, "calibration_2025": compare_guard(past, apply_profile(past, profile)),
                        "holdout_2026": compare_guard(current, apply_profile(current, profile))}
        print(name, report[name]["frozen_from_2025"], flush=True)
    adaptive, timeline = monthly_profiles(rows, current)
    report["monthly_side_limits"] = {"decisions": timeline, "holdout_2026": compare_guard(current, adaptive)}
    sensitivity = {}
    for delay in (5, 15):
        shifted = repriced(original, quotes, delay)
        later = shifted.loc[shifted.signal_at.ge(HOLDOUT_START)]
        sensitivity[str(delay)] = {name: compare_guard(later, apply_profile(later, profile)) for name, profile in profiles.items()}
    write_json(OUTPUT, {"stage": "retrospective_matched_clock_and_adverse_move_validation", "primary_delay_minutes": PRIMARY_DELAY,
                        "score_revision": reference["score_revision"], "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP,
                        "matched_source": sources, "unmatched_signals": len(missing), "fixed_clock_results": baseline,
                        "same_clock_exploratory_short_to_long": reversed_direction,
                        "guard_results": report, "fixed_guard_holdout_sensitivity_minutes": sensitivity,
                        "protocol": ("Keep the archived six-month weekly strategy's signals and the original score, model a fill two minutes after "
                                     "the signal and hold four hours. For the fixed-clock experiment, rank only tickets offered at the same entry "
                                     "times. Its realized-return rank is a hindsight upper bound and is never a selection input. Calibrate adverse "
                                     "four- and twenty-four-hour movement limits on 2025 only, requiring 55% and positive net in all and slot-limited "
                                     "trades, twelve independent slots, and better slot net after each calendar-month omission. A separate adaptive "
                                     "diagnostic refits per side using only settled earlier outcomes. Reallocate seats in time order, and report the "
                                     "exact shared-clock, same-count comparison separately from skipped or freed capacity. Separately, test "
                                     "switching the selected countertrend short to long in the same slot at the identical raw prices, charging the "
                                     "long-side costs. Choose the trigger in 2025 only and preserve it for 2026. The largest-net 2025 rule is "
                                     "also an unchanged separate diagnostic even when it fails the qualification checks. All results model costs and fills.")})
    for name, result in report.items():
        sample = result["holdout_2026"]["per_signal"]["one_position"]
        print(name, sample["n"], sample["wins"], round(sample["sum_net_pct"], 3), flush=True)


if __name__ == "__main__":
    main()
