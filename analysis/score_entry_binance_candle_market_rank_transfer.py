"""Replay market-context ranks against the earlier funded admission rate."""

import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_capacity_cut_replay as capacity
import score_entry_binance_candle_market_lead_lag as lead
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


PARENT, REPLAY = lead.PARENT, lead.REPLAY
OUT = lead.OUT.with_stem("score_entry_binance_candle_market_rank_transfer")
MODELS = (lead.RAW, lead.CALIBRATED, lead.MARKET)
CALENDARS = ("primary_2026", "other_calendars")
COMBINED = "chronological_2026"
WINDOW = pd.Timedelta(days=120)
FIELDS = [*PARENT.FIELDS, "price_score", "entry_grade", "review_at"]


def ranks(raw, forecasts, *, excluded=None):
    """Use one admission share for each side and regime, with no future receipts."""
    clocks = raw[["signal_at", "complete_at", "cohort"]]
    reviews = (clocks.signal_at - pd.Timedelta(nanoseconds=1)).dt.floor(PARENT.walk.CADENCE)
    ready = clocks.complete_at + PARENT.policy.READY_LAG
    reference = pd.Series(True, index=raw.index) if excluded is None else clocks.cohort.ne(excluded)
    if (not raw.index.is_monotonic_increasing or not clocks.signal_at.is_unique
            or not clocks.signal_at.is_monotonic_increasing or not ready.is_monotonic_increasing):
        raise ValueError("Expected one chronologically ordered settled nominee per original clock")

    values = {name: pd.Series(np.nan, index=raw.index) for name in forecasts}
    chronology = []
    for review, indices in reviews.groupby(reviews, sort=True).groups.items():
        right = ready.searchsorted(review, side="left")
        left = clocks.signal_at.searchsorted(review - WINDOW, side="left")
        earlier = clocks.iloc[left:right].index
        earlier = earlier[reference.loc[earlier]]
        if not ready.loc[earlier].lt(review).all() or not clocks.signal_at.loc[indices].gt(review).all():
            raise ValueError("An entry must use the previous completed six-hour reference")
        if len(earlier):
            baseline = raw.loc[earlier]
            groups = {}
            for name, rows in forecasts.items():
                newer = rows.loc[indices]
                older = rows.loc[earlier]
                for (state, side), offered in newer.groupby(["market_regime", "verdict"], sort=False):
                    if (state, side) not in groups:
                        groups[state, side] = capacity.earlier_group(baseline, state, side)
                    _, reference_raw = groups[state, side]
                    share = float(reference_raw.probability.ge(TARGET).mean()) if len(reference_raw) else 0.
                    _, reference_score = capacity.earlier_group(older, state, side)
                    if len(reference_score) and share > 0.:
                        values[name].loc[offered.index] = capacity.grade(offered.probability, reference_score.probability, share)
        chronology.append({"review_at_kst": review.isoformat(), "first_signal_kst": clocks.signal_at.loc[indices].min().isoformat(),
                           "most_recent_prior_receipt_kst": ready.loc[earlier].max().isoformat() if len(earlier) else None,
                           "reference_calendars": sorted(clocks.cohort.loc[earlier].unique()), "reference_clocks": len(earlier)})
    return {name: rows.assign(price_score=rows.probability, entry_grade=values[name], review_at=reviews)
            for name, rows in forecasts.items()}, chronology


def historical_summary(raw, arm, cut):
    selected = arm.loc[arm.entry_grade.ge(cut)]
    paid = PARENT.walk.settled_statistics([
        {"trial_net": row.net_pct, "fixed_net": raw.at[index, "net_pct"], "price_sign": row.price_sign,
         "signal_at": row.signal_at.isoformat(), "verdict": row.verdict} for index, row in selected.iterrows()
    ])
    # Compare the original absolute cutoff and the rank admissions at equal month/regime/side counts.
    graded = selected.assign(probability=selected.entry_grade)
    before, after = REPLAY.matched_entries(raw, graded, strata=REPLAY.GROUPS, trial_cut=cut)
    paired = REPLAY.robust_comparison(before, after)
    return {**paid, "same_month_regime_side_count_vs_original_55": paired,
            "selected_with_paid_score_below_55": int(selected.price_score.lt(TARGET).sum())}


def evaluate(raw, rated, target, *, separate):
    test = raw if target == COMBINED else raw.loc[raw.cohort.eq(target)]
    summary = {name: {f"{fraction:.2f}": historical_summary(test, arm.loc[test.index], cut)
                      for cut, fraction in zip(capacity.CUTS, capacity.KEEP, strict=True)} for name, arm in rated.items()}
    frames = {}
    for name, rows in rated.items():
        sample = rows.loc[rows.entry_grade.notna()]
        if not separate:
            sample = sample.assign(cohort=COMBINED)
        frames[name] = REPLAY.admission_frames(raw.loc[sample.index], sample.assign(probability=sample.entry_grade))
    walked = PARENT.walk.observe(frames, target, cross_calendar=separate, cuts=capacity.CUTS)
    for action in walked["actions"]:
        arm = rated[action["model"]].set_index("signal_at")
        original = arm.loc[pd.Timestamp(action["signal_at"])]
        action["entry_grade"] = action.pop("probability")
        action["paid_probability"] = float(original.price_score)
        action["rank_cut"] = action.pop("cut")
    return {"nominees": len(test), "graded": {name: int(arm.loc[test.index].entry_grade.notna().sum()) for name, arm in rated.items()},
            "fixed_retention_diagnostics": summary, "six_hour_rules": walked}


def main():
    _, carry, terms, hashes = PARENT.inputs()
    reference, reference_hash = PARENT.archive.source_book(PARENT.OUT, terms)
    source, market_hash = PARENT.archive.source_book(lead.OUT, terms)
    if (reference["sources"] != hashes or source["sources"][PARENT.OUT.name] != reference_hash
            or reference["funding_coverage"]["missing_across_all_calendars"]):
        raise ValueError("The market forecast and original exact receipt ledger must match")
    sealed = {name: PARENT.REF.PARSE(pd.DataFrame(source["plan"][name])) for name in MODELS}
    raw = sealed[lead.RAW]
    if not raw[PARENT.REF.KEYS].equals(PARENT.REF.PARSE(pd.DataFrame(reference["plan"][lead.RAW]))[PARENT.REF.KEYS]):
        raise ValueError("Use all original four-hour clocks on the exact same contracts")
    identity = [*PARENT.REF.CLOCK, "contract", "cohort"]
    for arm in sealed.values():
        if (not arm[identity].equals(raw[identity])
                or not np.allclose(arm.signed_strength, arm.price_up_probability - arm.price_down_probability,
                                   rtol=0., atol=1.e-10)
                or not arm.verdict.eq(np.where(arm.signed_strength.ge(0.), "LONG", "SHORT")).all()
                or not arm.probability.between(0., arm[["price_up_probability", "price_down_probability"]].max(axis=1) + 1.e-10).all()):
            raise ValueError("Each trade rank must be backed by a separate aligned physical forecast and paid score")
    forecasts = {name: arm.assign(cohort=arm.cohort.where(arm.cohort.eq("primary_2026"), "other_calendars"))
                 for name, arm in sealed.items()}
    control = forecasts[lead.RAW]
    cases = {name: ranks(control, forecasts, excluded=None if name == COMBINED else name) for name in (COMBINED, *CALENDARS)}
    plan = {target: {name: PARENT.CROSS.RECORD(rows.assign(review_at=rows.review_at.map(pd.Timestamp.isoformat)), FIELDS)
                     for name, rows in rated.items()} for target, (rated, _) in cases.items()}
    report = {**terms, "status": "sealed_before_outcomes", "observed_at_kst": kst_now().isoformat(),
              "sources": {PARENT.OUT.name: reference_hash, lead.OUT.name: market_hash},
              "plan": plan, "seal_sha256": PARENT.STUDY.proof_hash(plan),
              "reference_days": WINDOW.days, "retention_fractions": list(capacity.KEEP),
              "scope": "Use the earlier 120-day settled original admission share by market regime and side. Rank the frozen "
                       "registered, price-calibrated, and market-impulse models in their own past distributions. Use the "
                       "same past reference budget and original execution terms. Rank is an admissions input. Forecast "
                       "probability, price direction and the minimum realized funded win rate remain separate. Strict "
                       "transfer excludes the evaluated calendar from rank references and all rule training."}
    if OUT.exists():
        previous = json.loads(OUT.read_bytes())
        if any(previous[key] != report[key] for key in ("sources", "seal_sha256", "reference_days", "retention_fractions")):
            raise ValueError("Do not replace a sealed historical rank study")
        report["observed_at_kst"] = previous["observed_at_kst"]
    else:
        write_json(OUT, report)

    exact, coverage, _ = PARENT.settled_predictions(reference, carry)
    if coverage["missing_across_all_calendars"]:
        raise ValueError("Every evaluated signal requires the exact original price and funding")
    fixed = exact[lead.RAW].assign(cohort=control.cohort)
    evidence = {}
    for target, (rated, notes) in cases.items():
        settled = lead.study.score_funded(rated, fixed)
        comparison = evaluate(fixed, settled, target, separate=target != COMBINED)
        evidence[target] = {**comparison, "chronology": notes}
        row = comparison["fixed_retention_diagnostics"][lead.MARKET]["1.00"]["paid"]
        right = comparison["six_hour_rules"]["positions"]["paid"]
        print(target, "market rank", row["n"], row["wins"], round(row["sum_net_pct"], 2),
              "adaptive", right["n"], "wins", right["wins"], flush=True)
    write_json(OUT, {**report, "status": "historical_validation", "evidence": evidence,
                     "evidence_sha256": PARENT.STUDY.proof_hash(evidence)})


if __name__ == "__main__":
    main()
