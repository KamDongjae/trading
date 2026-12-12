"""Pair the cost-based opportunity forecast with the disagreement direction forecast."""

from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_joint_disagreement as direction
import score_entry_binance_candle_funded_joint_viability as viability
import score_entry_binance_candle_joint_disagreement_paper as direction_paper
import score_entry_binance_candle_joint_viability_paper as viability_paper
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


BASE, CHOICE, SCORE, STUDY, SHADOW = direction.BASE, direction.CHOICE, direction.SCORE, direction.STUDY, direction.SHADOW
DIRECTION, VIABILITY = direction_paper.MODEL, viability_paper.MODEL
FUSED, VETO = "combined_scores", "direction_with_both_opportunity_filters"
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_joint_combination")
ARMS = {BASE: (BASE, (0., .75)), DIRECTION: (DIRECTION, (0., .75)), VIABILITY: (VIABILITY, viability.FLOORS),
        FUSED: (FUSED, viability.FLOORS), VETO: (DIRECTION, (.70, .75, .80))}
FIRST_RULE_MONTH = pd.Timestamp("2025-08-01")


def combine(fixed, direction_fit, availability_fit):
    original = viability.OPPORTUNITY(fixed)
    chance = viability.predict_direct(availability_fit, fixed)
    rated = direction.adjust(fixed, direction_fit).assign(**{f"{BASE}_any": original, f"{DIRECTION}_any": original})
    scaled = viability.replace_opportunity(rated, VIABILITY, chance)
    scale = chance / original
    both = scaled[f"{VIABILITY}_both"]
    fused = {f"{FUSED}_long": scaled[f"{DIRECTION}_long"] * scale, f"{FUSED}_short": scaled[f"{DIRECTION}_short"] * scale,
             f"{FUSED}_both": both}
    union = fused[f"{FUSED}_long"] + fused[f"{FUSED}_short"] - both
    if not np.allclose(union, chance, atol=1e-10, rtol=0.):
        raise ValueError("The combination must retain the updated opportunity and the revised relative direction shares")
    return scaled.assign(**fused, **{f"{FUSED}_any": chance, f"{VETO}_any": np.minimum(original, chance)})


def assess(rows, arm, cut):
    method = ARMS[arm][0]
    scored = CHOICE.choose(rows, method, TARGET, False)
    chance = rows[f"{arm}_any"]
    proof = score_portfolio(rows, scored, chance, cut)
    return {**proof, "opportunity_brier": float((chance - viability.label(rows)).pow(2).mean()) if len(rows) and arm != VETO else None}


def score_portfolio(rows, scored, chance, cut):
    admitted = scored.admitted & chance.ge(cut)
    trial = scored.loc[admitted]
    report = CHOICE.measure(rows, scored.assign(admitted=admitted))
    incumbent = CHOICE.choose(rows, BASE, TARGET, False)
    baseline = CHOICE.raw_baseline(incumbent, trial)
    base_paid = STUDY.AUDIT.quality(baseline)["verified"]
    gap = report["paid"]["sum_net_pct"] - base_paid["sum_net_pct"]
    losses_avoided = base_paid["losses"] - report["paid"]["losses"]
    paired_losses = ~viability.label(trial)
    omissions = {month.isoformat(): float(trial.loc[trial.block_start.ne(month), "net_pct"].sum()
                                         - baseline.loc[baseline.block_start.ne(month), "net_pct"].sum())
                 for month in trial.block_start.unique()}
    return {**report, "same_count_joint": base_paid, "net_delta_vs_joint_same_count_pct": gap, "losses_avoided_vs_joint": losses_avoided,
            "omit_month_net_delta_vs_joint": omissions, "both_candidates_lost": int(paired_losses.sum()),
            "same_count_joint_both_lost": int((~viability.label(baseline)).sum()),
            "other_direction_won": int((~paired_losses & trial.net_pct.le(0.)).sum()),
            "passes_55_and_both_controls": bool(report["passes_with_same_count_improvement"] and gap > 0. and losses_avoided > 0
                                               and all(value > 0. for value in omissions.values()))}


def monthly_2025(earlier):
    predictions, _ = direction.reliability.historical_predictions(earlier)
    lag = STUDY.AUDIT.SETTLEMENT_LAG
    rows, receipts = [], []
    for month, scored in predictions.groupby("block_start", sort=True):
        if month < FIRST_RULE_MONTH:
            continue
        known = earlier.loc[(earlier.complete_at + lag).lt(month)]
        known_pred = predictions.loc[(predictions.complete_at + lag).lt(month)]
        direction_fit, proof = direction.fit(known_pred)
        availability_fit = viability.fit_direct(known, viability.INPUTS[VIABILITY])
        rows.append(combine(scored, direction_fit, availability_fit))
        receipts.append({"direction": {**SCORE.fit_receipt(known_pred, month), **proof}, "availability": SCORE.fit_receipt(known, month),
                         "untouched_month_clocks": len(scored)})
    return pd.concat(rows).sort_values("signal_at"), receipts


def rules_from_2025(monthly):
    rules = {}
    for state in viability.STATES:
        group = viability.scope(monthly, state)
        qualified = []
        for arm in (FUSED, VETO):
            for cut in ARMS[arm][1]:
                item = assess(group, arm, cut)
                if item["passes_55_and_both_controls"]:
                    qualified.append((min(item["omit_month_net_delta_vs_joint"].values()), item["paid"]["n"], -cut, arm, item))
        if qualified:
            _, _, neg_cut, arm, evidence = max(qualified, key=lambda entry: entry[:-1])
            rules[state] = {"arm": arm, "opportunity_floor": -neg_cut, "out_of_time_2025": evidence}
    return rules


def evaluate(scored, rules):
    report = {}
    for state in viability.STATES:
        rows = viability.scope(scored, state)
        options = {arm: {f"{cut:.2f}": assess(rows, arm, cut) for cut in cuts} for arm, (_, cuts) in ARMS.items()}
        if state in rules:
            selected = rules[state]
            options["frozen_2025_rule"] = options[selected["arm"]][f"{selected['opportunity_floor']:.2f}"]
        report[state] = options
    return report


def run():
    registration = SHADOW.load(joblib.load(SHADOW.universe.PLAN)["metadata"])
    if registration is None or registration.get("disagreement") is None or registration.get("viability") is None:
        raise ValueError("Register both component forecasts before evaluating their combination")
    meta = registration["metadata"]
    direction_plan, viability_plan = registration["disagreement"], registration["viability"]
    raw_direction, raw_viability = (path.read_bytes() for path in (direction.OUT, viability.OUT))
    if (sha256(raw_direction).hexdigest() != direction_plan["metadata"]["historical_sha256"]
            or sha256(raw_viability).hexdigest() != viability_plan["metadata"]["historical_source_sha256"]):
        raise ValueError("The registered separate forecasts must match the settled source studies")
    original_direction, original_viability = map(json.loads, (raw_direction, raw_viability))
    source, earlier, held = viability.study_book(meta)
    policy_book, receipts = monthly_2025(earlier)
    rules = rules_from_2025(policy_book)
    fixed = CHOICE.forecast(registration["model"], held)
    scored = combine(fixed, direction_plan["model"], viability_plan["model"])
    combined = {name: evaluate(rows, rules) for name, rows in scored.groupby("calendar")}
    for name, book in combined.items():
        for arm, reference in ((DIRECTION, original_direction), (VIABILITY, original_viability)):
            if book["all"][arm]["0.75"]["paid"] != reference["heldout_results"][name]["all"][arm]["0.75"]["paid"]:
                raise ValueError(f"The separate four-hour forecast must reproduce its original paid portfolio: {name} {arm}")
    passes = [state for state in rules if all(book[state]["frozen_2025_rule"]["passes_55_and_both_controls"] for book in combined.values())]
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *SHADOW.universe.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "joint_revision": meta["revision"], "fit": meta["fit"],
                     "component_revisions": {"direction": direction_plan["metadata"]["revision"], "viability": viability_plan["metadata"]["revision"]},
                     "monthly_2025_fits": receipts, "rules_from_2025": rules, "heldout_results": combined,
                     "passes_both_calendars_by_regime": passes,
                     "protocol": ("Keep the original exact four-hour opportunities. Compare the two registered components separately, "
                                  "multiply the direction model's conditional side probabilities by the direct any-win probability, or keep "
                                  "the direction score and require both opportunity forecasts above the same floor. Select each regime rule only "
                                  "on monthly out-of-time 2025 evidence using prior paid labels. The two later calendars are reused and remain "
                                  "separate. The equal-count original-score comparisons are retrospective within month and regime.")})
    print("Combined rules selected in 2025", list(rules), "passing both 2026 calendars", passes, flush=True)


if __name__ == "__main__":
    run()
