"""Measure how much the weekly Binance screen contributes to missing long and extreme-regime coverage."""
import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_score_stability as stability
import score_entry_binance_marginal_confirmation as confirmation
import score_entry_binance_marginal_confirmation_shadow as shadow
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


risk = confirmation.risk
minute = confirmation.minute
execution = confirmation.execution
archive = execution.archive
OUTPUT = archive.ROOT / "results/score_entry_binance_marginal_coverage.json"
START = pd.Timestamp("2026-01-01")
CONTEXT = ["verdict", "market_regime"]
SIDES = ("LONG", "SHORT")
EXTREME = ("surge", "crash")


def focus(rows):
    return rows.loc[rows.market_regime.isin(risk.REGIMES) & (rows.verdict.eq("LONG") | rows.market_regime.isin(EXTREME))]


def separate_contexts(rows):
    result = {}
    for side in SIDES:
        for regime in risk.REGIMES:
            if side == "SHORT" and regime not in EXTREME:
                continue
            sample = rows.loc[rows.verdict.eq(side) & rows.market_regime.eq(regime)]
            result[f"{side}/{regime}"] = {"candidate_clocks": int(sample.signal_at.nunique()),
                                          "months": int(sample.block_start.nunique()), **execution.report_sample(sample)}
    return result


def learn_from(history):
    rules = {}
    for key, group in history.groupby(CONTEXT, observed=True):
        support = stability.pick_tail(group)
        if support is not None:
            rules[key] = support
    return rules


def apply_rules(rows, rules):
    accepted = [group.loc[group.probability.ge(rules[key]["cut"])]
                for key, group in rows.groupby(CONTEXT, observed=True) if key in rules]
    return pd.concat(accepted) if accepted else rows.iloc[:0]


def monthly(rows, current, field, *, probability_calibration=False):
    years = current.signal_at.dt.to_period("M").dt.start_time
    picked, timeline = [], []
    for boundary, offers in current.groupby(years, sort=True):
        earlier = rows.loc[rows.complete_at.lt(boundary) & rows.signal_at.ge(boundary - pd.DateOffset(months=12))]
        if probability_calibration:
            eligible, receipt = confirmation.calibrate(earlier, offers, field, contextual=True)
            chosen = eligible.loc[eligible.probability.ge(TARGET)]
        else:
            rules = learn_from(earlier.assign(probability=earlier[field]))
            chosen = apply_rules(offers.assign(probability=offers[field]), rules)
            receipt = {"/".join(key): proof for key, proof in rules.items()}
        picked.append(chosen)
        timeline.append({"month_kst": boundary.isoformat(), "last_closed_kst": earlier.complete_at.max().isoformat() if len(earlier) else None,
                         "earlier_records": len(earlier), "selected": len(chosen), "receipt": receipt})
    return (pd.concat(picked) if picked else current.iloc[:0]), timeline


def verify_model(reference):
    plan = joblib.load(shadow.PLAN)
    metadata = plan["metadata"]
    if metadata["legacy_revision"] != reference["score_revision"] or metadata["recipe"] != shadow.recipe():
        raise ValueError("The expanded replay must use the same model as the confirmation paper plan")
    return plan["model"], metadata["revision"]


def summarize(rows, receipts):
    past = rows.loc[rows.signal_at.dt.year.eq(2025) & rows.complete_at.lt(START)]
    current = rows.loc[rows.signal_at.ge(START)]
    known = rows.loc[rows.signal_at.ge(confirmation.CALIBRATION_START)]
    benchmarks = {}
    for year, sample in (("2025", past), ("2026", current)):
        base = sample.loc[sample.index.isin(receipts[year])]
        fixed = sample.loc[sample.probability.ge(TARGET)]
        benchmarks[year] = {"all_before_any_score_cut": separate_contexts(sample), "fixed_original_score_55": separate_contexts(fixed),
                            "registered_weekly_admission": separate_contexts(base),
                            "ranks_in_same_month_and_context": {field: score_win_order(sample, field, (*CONTEXT, "block_start"))
                                                               for field in ("edge", "probability", "confirmed_win_probability")}}
    results = {}
    for field in ("probability", "confirmed_win_probability"):
        frozen = learn_from(past.assign(probability=past[field]))
        picked = apply_rules(current.assign(probability=current[field]), frozen)
        tape, tail_notes = monthly(known, current, field)
        adjusted, calibration_notes = monthly(known, current, field, probability_calibration=True)
        results[field] = {"frozen_context_tail": {"rules_from_2025": {"/".join(key): value for key, value in frozen.items()},
                                                 "all": execution.report_sample(picked), "by_context": separate_contexts(picked)},
                          "monthly_context_tail": {"all": execution.report_sample(tape), "by_context": separate_contexts(tape),
                                                   "decisions": tail_notes},
                          "monthly_probability_calibration": {"all": execution.report_sample(adjusted), "by_context": separate_contexts(adjusted),
                                                              "decisions": calibration_notes}}
        print(field, {name: (v["all"]["one_position"]["n"], v["all"]["one_position"]["wins"], round(v["all"]["one_position"]["sum_net_pct"], 2))
                      for name, v in results[field].items()}, flush=True)
    return benchmarks, results


def main():
    original, _, reference = execution.read_reference()
    weekly, _ = minute.weekly_admissions()
    receipts = {str(year): rows.index for year, rows in weekly.groupby(weekly.timestamp.dt.year)}
    model, revision = verify_model(reference)
    expanded = focus(original)
    raw, windows, lookups, coverage = minute.load_quote_windows(expanded, market_contract=confirmation.MARKET)
    tape, missing = minute.price_delays(raw, windows, lookups)
    signals, feature_gaps = confirmation.observe(raw, tape[0], windows)
    rows = risk.repriced(raw.loc[signals.index].join(signals, validate="one_to_one"), tape, confirmation.PRIMARY_DELAY)
    with threadpool_limits(limits=4):
        rows["confirmed_win_probability"] = model.predict_proba(rows[confirmation.FEATURES])[:, 1]
    benchmarks, variants = summarize(rows, receipts)
    capacity = {str(year): {"offered": len(sample), "matched": int(sample.index.isin(rows.index).sum()),
                            "clocks": int(sample.timestamp.nunique())} for year, sample in expanded.groupby(expanded.timestamp.dt.year)}
    write_json(OUTPUT, {"stage": "retrospective_pre_cut_coverage_for_longs_and_extremes", "score_revision": reference["score_revision"],
                        "confirmation_revision": revision, "entry_delay_min": confirmation.PRIMARY_DELAY, "hold_min": minute.HOLD_MINUTES,
                        "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP, "source_coverage": coverage, "available": capacity,
                        "unmatched_price_windows": len(missing), "unavailable_confirmation": len(feature_gaps),
                        "benchmarks": benchmarks, "replay": variants,
                        "protocol": ("Start from the strict archived Binance initiation tape before either the original 55 percent score cut or "
                                     "the weekly state-pause rule. Evaluate all LONG and every surge/crash offer within the known regimes. "
                                     "Use the already frozen two-minute confirmation score, fill after five minutes, and hold for four hours with "
                                     "the same costs. Freeze tail cuts using 2025 only. Point-in-time monthly fits use only earlier resolved outcomes. "
                                     "Each side/regime must prove its own tail, with no borrowed tail from another regime. Report raw and one-position "
                                     "outcomes to expose clumped signals and show missing cells explicitly.")})


if __name__ == "__main__":
    main()
