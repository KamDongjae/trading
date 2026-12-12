"""Test the paid win ranking of the already selected Binance directions."""

from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_joint_combination as combo
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


CHOICE, SCORE, STUDY, SHADOW = combo.CHOICE, combo.SCORE, combo.STUDY, combo.SHADOW
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_joint_rerank")
MODEL = combo.FUSED
METHODS = ("combined_original", "rank_with_components", "rank_with_context")
FLOORS = (0., .75, .80)
FIRST_CHECK = pd.Timestamp("2025-10-01")


def inputs(rows, contextual):
    long = rows.verdict.eq("LONG")
    chosen_sd = rows.long_sd24.where(long, rows.short_sd24)
    chosen_move = rows.long_r4.where(long, -rows.short_r4)
    adjusted = pd.DataFrame({"combined": offsets(rows.probability), "original_opportunity": offsets(rows[f"{combo.BASE}_any"]),
                             "direct_opportunity": offsets(rows[f"{MODEL}_any"]), "long": long.astype(float)}, index=rows.index)
    for state in SCORE.STATES:
        adjusted[f"regime_{state}"] = rows.market_regime.eq(state).astype(float)
    if not contextual:
        return adjusted
    raw = rows.long_probability.ge(rows.short_probability)
    return adjusted.assign(raw_agrees=raw.eq(long).astype(float), disagreement=rows.disagreement.astype(float),
                           direction_strength=(rows[f"{MODEL}_long"] - rows[f"{MODEL}_short"]).abs(),
                           aligned_move=chosen_move / (2. * chosen_sd).clip(lower=.25),
                           chosen_cost_ratio=rows.long_cost_to_volatility.where(long, rows.short_cost_to_volatility))


def rank(earlier, offers):
    held = CHOICE.choose(offers, MODEL, 0., False)
    previous = CHOICE.choose(earlier, MODEL, 0., False)
    winners = previous.net_pct.gt(0.)
    weights = weighted_windows(previous)
    predictions = {METHODS[0]: held.probability}
    for method, contextual in zip(METHODS[1:], (False, True), strict=True):
        past, future = (inputs(rows, contextual).replace([np.inf, -np.inf], np.nan) for rows in (previous, held))
        low, high = past.quantile(.01), past.quantile(.99)
        active = low.index[high.gt(low)]
        medians = past[active].median()
        train, test = (rows[active].clip(low[active], high[active], axis=1).fillna(medians) for rows in (past, future))
        with threadpool_limits(limits=1):
            scaler = StandardScaler().fit(train, sample_weight=weights)
            fit = LogisticRegression(C=.08, max_iter=400).fit(scaler.transform(train), winners, sample_weight=weights)
            predictions[method] = fit.predict_proba(scaler.transform(test))[:, 1]
    return held.assign(**predictions)


def measure(offers, picked, method, floor):
    probability = picked[method]
    scored = picked.assign(probability=probability, admitted=probability.ge(TARGET))
    chance = offers[f"{MODEL}_any"]
    result = combo.score_portfolio(offers, scored, chance, floor)
    at_opportunity = scored.loc[chance.ge(floor)]
    aligned = SCORE.REPLAY.concordance(at_opportunity, ("market_regime", "verdict"))
    control = SCORE.REPLAY.concordance(picked.loc[chance.ge(floor)], ("market_regime", "verdict"))
    a, b = aligned["score_order_pct"], control["score_order_pct"]
    return {**result, "opportunity_brier": float((chance - combo.viability.label(offers)).pow(2).mean()) if len(offers) else None,
            "winning_score_higher_at_opportunity_pct": a, "original_winning_score_higher_at_opportunity_pct": b,
            "paid_win_brier_at_opportunity": float((at_opportunity.probability - at_opportunity.net_pct.gt(0.)).pow(2).mean()) if len(at_opportunity) else None,
            "passes_55_with_improved_order_at_opportunity": bool(result["passes_55_and_both_controls"] and aligned["ordering_supported"]
                                                                 and b is not None and a > b)}


def monthly_rank(earlier):
    rows, base_receipts = combo.monthly_2025(earlier)
    samples, receipts = [], []
    for month, current in rows.groupby("block_start", sort=True):
        if month < FIRST_CHECK:
            continue
        known = rows.loc[(rows.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(month)]
        receipts.append({**SCORE.fit_receipt(known, month), "out_of_time_scores": len(current)})
        samples.append(rank(known, current))
    trial = pd.concat(samples).sort_values("signal_at")
    matched = rows.loc[trial.index]
    rules = {}
    for state in combo.viability.STATES:
        offers, picks = (combo.viability.scope(item, state) for item in (matched, trial))
        candidates = []
        for method in METHODS[1:]:
            for floor in FLOORS:
                record = measure(offers, picks, method, floor)
                if record["passes_55_with_improved_order_at_opportunity"]:
                    candidates.append((min(record["omit_month_net_delta_vs_joint"].values()), record["paid"]["n"], -floor, method, record))
        if candidates:
            _, _, neg_floor, method, proof = max(candidates, key=lambda item: item[:-1])
            rules[state] = {"method": method, "opportunity_floor": -neg_floor, "out_of_time_2025": proof}
    return rows, base_receipts, receipts, rules


def evaluate(scored, ranked, rules):
    results = {}
    for state in combo.viability.STATES:
        offers, picks = (combo.viability.scope(item, state) for item in (scored, ranked))
        options = {method: {f"{floor:.2f}": measure(offers, picks, method, floor) for floor in FLOORS} for method in METHODS}
        if state in rules:
            rule = rules[state]
            options["frozen_2025_rule"] = options[rule["method"]][f"{rule['opportunity_floor']:.2f}"]
        results[state] = options
    return results


def run():
    plan = SHADOW.load(joblib.load(SHADOW.universe.PLAN)["metadata"])
    if plan is None or plan.get("disagreement") is None or plan.get("viability") is None:
        raise ValueError("Register the original component plans to keep the same opportunities and directions")
    meta = plan["metadata"]
    raw = combo.OUT.read_bytes()
    reference = json.loads(raw)
    revisions = {"direction": plan["disagreement"]["metadata"]["revision"], "viability": plan["viability"]["metadata"]["revision"]}
    if (reference["status"] != "settled" or reference["joint_revision"] != meta["revision"]
            or reference["component_revisions"] != revisions or any(reference[k] != meta[k] for k in SHADOW.universe.COSTS)):
        raise ValueError("Ranking must use the identical frozen combined forecast, costs and quotes")
    source, earlier, held = combo.viability.study_book(meta)
    known, base_walk, rank_walk, rules = monthly_rank(earlier)
    fit = SCORE.fit_receipt(known, SCORE.REPLAY.BEFORE_2026)
    fitted = combo.combine(CHOICE.forecast(plan["model"], held), plan["disagreement"]["model"], plan["viability"]["model"])
    ranked = rank(known, fitted)
    results = {name: evaluate(rows, ranked.loc[rows.index], rules) for name, rows in fitted.groupby("calendar")}
    for name, group in results.items():
        for state, arms in group.items():
            original = reference["heldout_results"][name][state][MODEL]
            if any(arms[METHODS[0]][f"{floor:.2f}"]["paid"] != original[f"{floor:.2f}"]["paid"] for floor in FLOORS):
                raise ValueError("The unchanged combined score must reproduce each original paid portfolio")
    passes = [state for state in rules if all(group[state]["frozen_2025_rule"]["passes_55_with_improved_order_at_opportunity"]
                                             for group in results.values())]
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *SHADOW.universe.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "joint_revision": meta["revision"], "fit": fit,
                     "combination_sha256": sha256(raw).hexdigest(), "base_monthly_2025_fits": base_walk, "rank_monthly_2025_fits": rank_walk,
                     "rules_from_2025": rules, "heldout_results": results, "passes_both_calendars_by_regime": passes,
                     "protocol": ("Keep each combined forecast's original selected side and contract. Train the probability of a paid win using "
                                  "only prior monthly out-of-time 2025 combined predictions. Test pooled components and side-aware context, apply the same "
                                  "55% entry floor, and compare winning score ranks before and after the opportunity floor in both 2026 archives.")})
    print("Rank recalibration rules", list(rules), "passing both calendars", passes, flush=True)


if __name__ == "__main__":
    run()
