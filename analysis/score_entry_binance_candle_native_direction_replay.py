"""Test separately trained price and funded-win heads on each native side leader."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_candidate_depth_price_replay as depth
import score_entry_binance_candle_funded_joint_price_side_specialists as diagnostics
import score_entry_binance_candle_monthly_price_refresh_replay as calendar
from score_entry_net_policy_audit import MIN_CALIBRATION, STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


RAW, REF, STUDY = calendar.RAW, calendar.REF, calendar.STUDY
OUT = RAW.OUT.with_stem("score_entry_binance_candle_native_direction_replay")
RECEIPTS = OUT.parent / ".cache/binance_native_direction_receipts.json"
MODEL = "price_only"
SIDES = ("LONG", "SHORT")
FAMILIES = ("pooled_native_leaders", "separate_native_leaders")
FLOORS = (.45, .50, TARGET)
FIELDS = [*REF.CLOCK, "cohort", "ticker", "contract", "verdict", "probability", "native_side", "aligned",
          "price_up_probability", "price_down_probability", "price_flat_probability"]
RECORD = STUDY.settlement.records


def build(known):
    pooled = RAW.fit(known, methods=(MODEL,))
    individual = {side: RAW.fit(diagnostics.role(known, side), methods=(MODEL,)) for side in SIDES}
    return {FAMILIES[0]: dict.fromkeys(SIDES, pooled), FAMILIES[1]: individual}


def forecast(models, offered):
    output = {}
    for family, side_models in models.items():
        output[family] = {}
        for side, fitted in side_models.items():
            native = diagnostics.role(offered, side)
            current = RAW.forecast(fitted, native, MODEL)
            output[family][side] = current.assign(native_side=side, aligned=current.verdict.eq(side))
    return output


def combine(proposals):
    offered = pd.concat(proposals.values(), ignore_index=True)
    ordered = offered.sort_values(["signal_at", "aligned", "probability", "contract", "native_side"],
                                  ascending=[True, False, False, True, True])
    return ordered.drop_duplicates("signal_at")


def historical():
    source, hashes, _, earlier, later = RAW.lag.admission.archive.priced_books()
    cutoff = RAW.SCORE.REPLAY.BEFORE_2026
    past = pd.concat([RAW.price_targets(group) for _, group, _ in RAW.lag.admission.fixed_snapshots(earlier)], ignore_index=True)
    known = past.loc[(past.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    origin = earlier.loc[(earlier.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    timing = {side: RAW.SCORE.fit_receipt(diagnostics.role(known, side), cutoff) for side in SIDES}
    models = build(known)
    comparison = {}
    for name, rows in later.groupby("calendar"):
        offered = RAW.lag.admission.snapshot(origin, rows)
        forecasts = forecast(models, offered)
        comparison[name] = evaluate(forecasts)
        print(name, {family: {side: data["by_side"][side]["all"]["0.550"]["funded"]["n"] for side in SIDES}
                     for family, data in comparison[name].items()}, flush=True)
    return source, hashes, models, timing, comparison


def actual_price_profile(rows):
    profile = {}
    for side in SIDES:
        native = diagnostics.role(rows, side)
        states = profile[side] = {}
        for state in ("all", *STATES):
            sample = native if state == "all" else native.loc[native.market_regime.eq(state)]
            states[state] = {"price_up": int(sample.price_sign.gt(0.).sum()), "price_down": int(sample.price_sign.lt(0.).sum()),
                             "price_flat": int(sample.price_sign.eq(0.).sum()),
                             "native_funded": observed_target(sample[f"{side.lower()}_net_pct"])}
    return profile


def verified_training_profiles(report):
    returns = RAW.lag.admission.archive.returns
    base, extra, hashes = returns.archive.sources()
    if hashes != report["training_sources"]:
        raise ValueError("Only the original exact funded archive may explain the side model's training outcomes")
    original = returns.calibration.contracts(returns.archive.context.observations(base, extra))
    priced = RAW.price_targets(returns.paid_labels(original, base["fee_per_side"], base["slippage_per_side"]))
    prior, *held = returns.PRIOR.CALENDARS
    earlier = priced.loc[priced.calendar.eq(prior)]
    available = [rows for month, rows in earlier.groupby("block_start", sort=True)
                 if RAW.AUDIT.recent(earlier, month).signal_at.nunique() >= 3 * MIN_CALIBRATION]
    history = pd.concat(available, ignore_index=True)
    cutoff = RAW.SCORE.REPLAY.BEFORE_2026
    known = history.loc[(history.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    if any(RAW.SCORE.fit_receipt(diagnostics.role(known, side), cutoff) != report["fit_by_side"][side] for side in SIDES):
        raise ValueError("The market breakdown must reproduce the exact specialist training clocks")
    return {"earlier_fit": actual_price_profile(known),
            "historical_calendars": {name: actual_price_profile(priced.loc[priced.calendar.eq(name)]) for name in held}}


def metrics(rows, side, cut):
    may_enter = rows.loc[rows.aligned & rows.probability.ge(cut)]
    payouts = may_enter.long_net_pct.where(may_enter.verdict.eq("LONG"), may_enter.short_net_pct)
    paid = observed_target(payouts.dropna())
    choices = rows.loc[rows.aligned & rows.verdict.eq(side)] if side in SIDES else rows.loc[rows.aligned]
    return {"offered_clocks": len(rows), "price_aligned_clocks": len(choices), "admitted": len(may_enter),
            "highest_aligned_score": float(choices.probability.max()) if len(choices) else None,
            "missing_settlements": int(payouts.isna().sum()), "funded": paid,
            "observed_55_and_positive_net": bool(not payouts.isna().any() and paid["n"] >= MIN_CALIBRATION
                                                 and paid["meets_55_and_positive_net_in_this_sample"])}


def evaluate(forecasts):
    result = {}
    for name, side_proposals in forecasts.items():
        both = combine(side_proposals)
        states = ("all", *STATES)
        result[name] = {"one_trade_per_clock": {state: metrics(RAW.lag.scope({"rows": both}, state)["rows"], None, TARGET)
                                                  for state in states},
                        "by_side": {side: {state: {f"{floor:.3f}": metrics(RAW.lag.scope({"rows": rows}, state)["rows"], side, floor)
                                                     for floor in (FLOORS if side == "LONG" else (TARGET,))}
                                            for state in states} for side, rows in side_proposals.items()}}
    return result


def independent_plan(identities, original, expanded, baseline, registered, models):
    offered = calendar.closed_leader_inputs(identities, original, expanded, baseline)
    expected = original.sort_values("signal_at").reset_index(drop=True)
    nominate = RAW.lag.nominate(offered)
    anchor = RAW.forecast(registered["model"], nominate, MODEL).sort_values("signal_at").reset_index(drop=True)
    if (not anchor[[*REF.KEYS,"verdict"]].equals(expected[[*REF.KEYS,"verdict"]])
            or not np.allclose(anchor.probability, expected.probability, atol=1.e-9, rtol=0.)):
        raise ValueError("Reproduce the registered score before constructing the alternate native-side forecasts")
    offered = offered.drop(columns="cohort").merge(expected[["signal_at", "cohort"]], on="signal_at", validate="many_to_one")
    estimated = forecast(models, offered)
    return {name: {side: RECORD(rows.sort_values("signal_at"), FIELDS) for side, rows in books.items()} for name, books in estimated.items()}


def compare_specialization(panel):
    pooled, separate = (panel[name] for name in FAMILIES)
    baseline = {"combined": combine(pooled), **pooled}
    candidate = {"combined": combine(separate), **separate}
    result = {}
    for side, expected in baseline.items():
        observed = candidate[side]
        groups = result[side] = {}
        for state in ("all", *STATES):
            old = expected if state == "all" else expected.loc[expected.market_regime.eq(state)]
            new = observed if state == "all" else observed.loc[observed.market_regime.eq(state)]
            controls = [arm.assign(probability=arm.probability.where(arm.aligned, 0.)) for arm in (old, new)]
            groups[state] = depth.leaders.compare(*controls, TARGET)
    return result


def settle(report, book, identities, original):
    if STUDY.proof_hash(report["plan"]) != report["seal_sha256"]:
        raise ValueError("All native-side forecasts must stay sealed before funding")
    choices = {name: {side: REF.PARSE(pd.DataFrame(rows)) for side, rows in arms.items()} for name, arms in report["plan"].items()}
    sources = REF.PARSE(pd.DataFrame(identities["plan"]))
    reference = original[[*REF.CLOCK, "cohort"]].reset_index(drop=True)
    staged = {}
    for name, proposals in choices.items():
        for side, rows in proposals.items():
            role = sources.loc[sources[f"{side.lower()}_leader"]].sort_values("signal_at")
            cols = [*REF.CLOCK, "cohort", "contract", "ticker"]
            if (not rows[cols].equals(role[cols].reset_index(drop=True)) or not rows[[*REF.CLOCK, "cohort"]].equals(reference)
                    or not rows.verdict.eq(np.where(rows.price_up_probability.ge(rows.price_down_probability), "LONG", "SHORT")).all()
                    or not rows.aligned.eq(rows.verdict.eq(side)).all()):
                raise ValueError("Check each forecast against its original side-specific USD-M leader and clock")
            floor = min(FLOORS) if side == "LONG" else TARGET
            staged[f"{name}/{side}"] = rows.loc[rows.aligned & rows.probability.ge(floor)]
    carried = [*book["new_exact_receipts"], *identities["new_exact_receipts"]]
    if report["status"] == "settled":
        coverage, new = report["funding_coverage"], report["new_exact_receipts"]
        paid = depth.leaders.receipt_rows([*carried, *new])
    else:
        paid, coverage, new = depth.price_plans(report, staged, carried, all_choices=True, cache=RECEIPTS)
    results, matched = {}, {}
    for cohort in original.cohort.unique():
        panel = {name: {side: rows.loc[rows.cohort.eq(cohort)].merge(paid, on=REF.KEYS, how="left", validate="one_to_one")
                        for side, rows in proposals.items()} for name, proposals in choices.items()}
        results[cohort] = evaluate(panel)
        matched[cohort] = compare_specialization(panel)
        for name, state in results[cohort].items():
            print(cohort, name, "long/short at 55", {side: state["by_side"][side]["all"]["0.550"]["funded"] for side in SIDES}, flush=True)
    write_json(OUT, {**report, "status": "settled" if not coverage["missing_exact"] else "incomplete_pricing",
                     "funding_coverage": coverage, "new_exact_receipts": new, "by_calendar": results, "same_count_comparisons": matched})


def main():
    book, identities, earlier, hashes = calendar.sources()
    expanded, baseline, registered = REF.registered_models()
    _, original = REF.verified_plan(book, registered, baseline)
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
    else:
        settings, inputs, models, timing, history = historical()
        if (any(earlier["sources"].get(key) != value for key, value in inputs.items()) or
                any(settings[key] != book[key] for key in ("revision", "expanded_revision", *REF.COST))):
            raise ValueError("Retain the original exact cost geometry and paid 2025 training archives")
        plan = independent_plan(identities, original, expanded, baseline, registered, models)
        report = {**{key: book[key] for key in ("revision", "expanded_revision", *REF.COST)}, "status": "sealed_before_pricing",
                  "observed_at_kst": kst_now().isoformat(), "sources": hashes, "training_sources": inputs, "fit_by_side": timing,
                  "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "historical": history,
                  "scope": "Learn price sign first and conditional funded wins second. Compare a pooled fit on both native leaders with "
                           "separate pre-2026 long-leader and short-leader fits. A candidate must support its own physical direction. "
                           "Only one aligned position at or above 55 may be selected. Lower floors are diagnostic, not entry rules."}
        write_json(OUT, report)
    if report["sources"] != hashes:
        raise ValueError("The source books changed after the native-side experiment was sealed")
    if report["status"] != "settled" or "same_count_comparisons" not in report:
        settle(report, book, identities, original)
        report = json.loads(OUT.read_bytes())
    if "actual_price_profiles" not in report:
        write_json(OUT, {**report, "actual_price_profiles": verified_training_profiles(report)})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
