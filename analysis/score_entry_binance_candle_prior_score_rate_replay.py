"""Test entry cuts calibrated on earlier admission rates, without an end-of-month quota."""

from hashlib import sha256
import json

import pandas as pd

import score_entry_binance_candle_monthly_price_refresh_replay as monthly
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, INDEPENDENT = monthly.REF, monthly.STUDY, monthly.independent
POLICY = REF.paper.entry_policy
OUT = monthly.OUT.with_stem("score_entry_binance_candle_prior_score_rate_replay")
MODEL = monthly.VARIANTS[1]
WINDOWS = {"past_scores": None, "previous_three_months": pd.DateOffset(months=3)}
DECISIONS = ("signal_at", "complete_at", "contract", "market_regime", "cohort", "verdict", "probability", "fixed_side", "fixed_score", "eligible")


def fit_cut(past):
    old = past.fixed_score.ge(TARGET)
    ordered = past.loc[past.probability.ge(TARGET), "probability"].sort_values(ascending=False)
    quota = int(old.sum())
    cut = None
    if len(past) >= MIN_CALIBRATION and quota:
        cut = float(ordered.iloc[quota - 1]) if len(ordered) >= quota else TARGET
    return {"cut": cut, "past_forecasts": len(past), "past_fixed_admissions": quota,
            "past_trial_at_cut": int(past.probability.ge(cut).sum()) if cut is not None else 0,
            "latest_prior_signal_kst": past.signal_at.max().isoformat() if len(past) else None}


def seal_gate(scored):
    forecasts = scored.assign(fixed_score=scored.probability, fixed_side=scored.verdict,
                              probability=scored[f"{MODEL}_probability"], verdict=scored[f"{MODEL}_verdict"])
    decisions, fits = {}, {}
    for cohort, clock in forecasts.groupby("cohort", sort=True):
        for mode, lookback in WINDOWS.items():
            batches, notes = [], []
            for (month, state), offered in clock.groupby(["block_start", "market_regime"], sort=True):
                known = clock.loc[clock.complete_at.lt(month) & clock.market_regime.eq(state)]
                if lookback is not None:
                    known = known.loc[known.signal_at.ge(month - lookback)]
                fit = fit_cut(known)
                can_enter = offered.probability.ge(fit["cut"]) if fit["cut"] is not None else False
                batches.append(offered.assign(eligible=can_enter))
                notes.append({"cohort": cohort, "month_kst": month.isoformat(), "market_regime": state, **fit})
            decisions.setdefault(mode, []).extend(STUDY.settlement.records(pd.concat(batches).sort_values("signal_at"), list(DECISIONS)))
            fits.setdefault(mode, []).extend(notes)
    return {"decisions": decisions, "fits": fits}


def receipt_table(base, updated):
    fields = INDEPENDENT.RECEIPT_FIELDS
    records = {tuple(row[key] for key in REF.KEYS): row for row in base["new_exact_receipts"]}
    for row in updated["new_exact_receipts"]:
        key = tuple(row[field] for field in REF.KEYS)
        if key in records and row != records[key]:
            raise ValueError("The prior-score gate must use unchanged exact funding and price receipts")
        records[key] = row
    receipts = pd.DataFrame(records.values(), columns=fields)
    return receipts.assign(signal_at=pd.to_datetime(receipts.signal_at, format="ISO8601"))


def stats(rows):
    trial = rows.loc[rows.eligible]
    fixed = rows.loc[rows.fixed_score.ge(TARGET)]
    trial_net, fixed_net = trial.trial_net.dropna(), fixed.fixed_net.dropna()
    paid, control = observed_target(trial_net), observed_target(fixed_net)
    trimmed = observed_target(trial_net.drop(trial_net.idxmax()) if len(trial_net) else trial_net)
    values = rows.assign(admission_score=rows.probability.where(rows.eligible, 0.))
    ledger = STUDY.settlement.records(values, ["signal_at", "admission_score", "fixed_score", "trial_net", "fixed_net"])
    matched = POLICY.matched_trade_outcomes([{**row, "probability": row["admission_score"]} for row in ledger])
    months = trial.loc[trial.trial_net.notna(), "signal_at"].dt.to_period("M")
    omissions = {str(month): observed_target(trial_net.loc[months.ne(month)]) for month in sorted(months.unique())}
    direction = trial.loc[trial.price_sign.notna() & trial.price_sign.ne(0.)]
    correct = direction.price_sign.gt(0.).eq(direction.verdict.eq("LONG"))
    reference = direction.price_sign.gt(0.).eq(direction.fixed_side.eq("LONG"))
    missing_trial, missing_fixed = len(trial) - len(trial_net), len(fixed) - len(fixed_net)
    stable = (len(matched["omit_each_month"]) >= MIN_CONFIRMATION_MONTHS and all(
        result["net_delta_pct_points"] > 0. and result["losses_avoided"] > 0 for result in matched["omit_each_month"].values()))
    return {"admitted": len(trial), "fixed_admitted": len(fixed), "missing_trial": missing_trial, "missing_fixed": missing_fixed,
            "funded": paid, "fixed_at_55": control, "by_side": {side: int(trial.verdict.eq(side).sum()) for side in ("LONG", "SHORT")},
            "actual_price_directions": {"trial_correct": int(correct.sum()), "fixed_correct_on_same_clocks": int(reference.sum()),
                                        "nonflat": len(direction)},
            "funded_without_best_trade": trimmed, "matched_trade_count_and_cost": matched, "funded_omitting_each_month": omissions,
            "passes": bool(not missing_trial and not missing_fixed and paid["n"] >= MIN_CALIBRATION and len(omissions) >= MIN_CONFIRMATION_MONTHS
                           and matched["positions_per_arm"] >= MIN_CALIBRATION and stable and correct.sum() >= reference.sum()
                           and paid["meets_55_and_positive_net_in_this_sample"] and trimmed["meets_55_and_positive_net_in_this_sample"])}


def paid_ledger(records, receipts):
    ledger = pd.DataFrame(records, columns=DECISIONS)
    for field in ("signal_at", "complete_at"):
        ledger[field] = pd.to_datetime(ledger[field], format="ISO8601")
    settled = ledger.merge(receipts, how="left", on=REF.KEYS, validate="one_to_one")
    return settled.assign(trial_net=settled.long_net_pct.where(settled.verdict.eq("LONG"), settled.short_net_pct),
                          fixed_net=settled.long_net_pct.where(settled.fixed_side.eq("LONG"), settled.short_net_pct))


def summarize(plan, receipts):
    results = {}
    for variant, records in plan["decisions"].items():
        settled = paid_ledger(records, receipts)
        for cohort, sample in settled.groupby("cohort"):
            states = {"all": sample, **{state: sample.loc[sample.market_regime.eq(state)] for state in STATES}}
            results.setdefault(cohort, {})[variant] = {state: stats(rows) for state, rows in states.items()}
    return results


def confirmation_replay(rows):
    """Release historical cashflows at their first modeled hourly verification poll."""
    period = pd.Timedelta(hours=POLICY.REVIEW_HOURS)
    start = (rows.signal_at.min() - pd.Timedelta(seconds=1)).floor(period)
    end = rows.signal_at.max().floor(period)
    availability = (rows.complete_at + POLICY.READY_LAG).dt.ceil("h") + pd.Timedelta(minutes=5)
    history = rows.assign(released_at=availability)
    fields = ["signal_at", "price_sign", "verdict", "probability", "fixed_side", "fixed_score", "trial_net", "fixed_net"]
    evidence = {state: history.loc[history.market_regime.eq(state)] for state in POLICY.REGIMES}
    last_counts, rules, admitted = {}, {}, []
    transitions = {state: [] for state in POLICY.REGIMES}
    for block in pd.date_range(start, end, freq=period):
        for state, past in evidence.items():
            matured = past.loc[past.released_at.lt(block)]
            previous = rules.get(state, {})
            if last_counts.get(state) != len(matured) or previous.get("status") == "confirmation_failed":
                records = STUDY.settlement.records(matured, fields)
                current = POLICY.next_state(records, previous, block)
                rules[state] = current
                identity = ("status", "cut", "selected_at_kst")
                if any(previous.get(key) != current.get(key) for key in identity):
                    change = {"review_kst": block.isoformat(), **{key: current.get(key) for key in identity}}
                    if forward := current.get("forward"):
                        change["confirmation"] = {key: forward[key] for key in ("funded", "funded_without_best_trade",
                            "verified_trade_months", "extra_correct_price_directions_on_same_clocks", "passes")}
                    transitions[state].append(change)
                last_counts[state] = len(matured)
            current = rules[state]
            if current["status"] == "confirmed":
                picked = past.loc[past.signal_at.gt(block) & past.signal_at.le(block + period) & past.probability.ge(current["cut"])]
                admitted.extend(picked.signal_at)
    final = rows.assign(eligible=rows.signal_at.isin(admitted))
    return {"review_hours": POLICY.REVIEW_HOURS, "transitions_by_regime": transitions, "last_decision_by_regime": rules,
            "by_regime": {state: stats(final.loc[final.market_regime.eq(state)]) for state in POLICY.REGIMES}, "all": stats(final)}


def main():
    _, baseline, registered = REF.registered_models()
    base, _, _, sources = monthly.sources()
    raw = monthly.OUT.read_bytes()
    monthly_report = json.loads(raw)
    if monthly_report["status"] != "settled" or tuple(monthly_report["variants"]) != monthly.VARIANTS:
        raise ValueError("Use the already settled, frozen monthly scores for this prospective admission test")
    clocks, original = REF.verified_plan(base, registered, baseline)
    scored = INDEPENDENT.verified_plan(monthly_report, original, sources)
    if set(scored.signal_at) != set(clocks.signal_at):
        raise ValueError("All reserved clocks need an original and a monthly prediction")
    sources = {"underlying_calendar_sha256": sources["reference_quotes_sha256"], "monthly_scores_sha256": sha256(raw).hexdigest()}
    plan = seal_gate(scored)
    historical = monthly_report["by_calendar"][REF.SEPARATE]["range"][MODEL]
    report = {**{key: base[key] for key in ("revision", "expanded_revision", *REF.COST)},
              "status": "sealed_before_scoring_outcomes", "observed_at_kst": kst_now().isoformat(),
              "sources": sources, "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
              "monthly_range_reference": {"whole_55": historical["trial"]["funded_at_55"],
                  "same_month_trade_count": historical["same_count_and_cost_at_55"]["trial"]},
              "scope": "Use previous completed forecasts in the same regime and calendar to match the old score's historical admission rate. "
                       "Lock the next month's cut before looking up any returns for this gate. The signal still needs at least 55 points. "
                       "Compare through an expanding or three-month window on the already studied diagnostic calendar. "
                       "No trade is admitted while prior coverage is insufficient or historic admissions are zero."}
    write_json(OUT, report)
    receipts = receipt_table(base, monthly_report)
    results = summarize(plan, receipts)
    paper = paid_ledger(plan["decisions"]["past_scores"], receipts)
    confirmed = {cohort: confirmation_replay(rows) for cohort, rows in paper.groupby("cohort")}
    complete = all(not data["missing_trial"] and not data["missing_fixed"] for modes in results.values() for states in modes.values()
                   for data in states.values())
    write_json(OUT, {**report, "status": "settled" if complete else "incomplete_pricing", "by_calendar": results,
                     "confirmation_scope": "Begin with no earlier settlement seed and release each historical result at the first subsequent hourly verification poll.",
                     "six_hour_settlement_confirmation": confirmed})
    for cohort, modes in results.items():
        for variant, states in modes.items():
            print(cohort, variant, {state: (result["funded"]["wins"], result["funded"]["n"], result["funded"]["sum_net_pct"])
                                    for state, result in states.items()}, flush=True)
        print(cohort, "six-hour confirmation", confirmed[cohort]["all"]["admitted"],
              {state: rule["status"] for state, rule in confirmed[cohort]["last_decision_by_regime"].items()}, flush=True)


if __name__ == "__main__":
    main()
