"""Learn the chance at least one of the two leaders covers four-hour costs."""

from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_joint_exclusive_direction as exclusive
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


BASE, CHOICE, PRIOR, SCORE, STUDY = exclusive.BASE, exclusive.CHOICE, exclusive.PRIOR, exclusive.SCORE, exclusive.STUDY
SHADOW, CONTEXT, OPPORTUNITY = exclusive.shadow, exclusive.experiment.context, exclusive.experiment.opportunity
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_joint_viability")
FLOORS = (0., .70, .75, .80)
STATES = ("all", *SCORE.STATES)
MARKET_FIELDS = ("btc_r4", "btc_r24", "same_contract", *(f"regime_{state}" for state in SCORE.STATES))
GEOMETRY_FIELDS = tuple(f"{side}_{field}" for side in ("long", "short") for field in ("probability", "cost_to_volatility", "r4", "r24", "range24", "atr_pct"))
INPUTS = {"direct_closed": CHOICE.INPUTS, "direct_cost_geometry": [*MARKET_FIELDS, *GEOMETRY_FIELDS]}
METHOD_FLOORS = {BASE: (0., .75), **dict.fromkeys(INPUTS, FLOORS)}


def cost_geometry(rows, costs):
    round_trip = 200. * (costs["fee_per_side"] + costs["slippage_per_side"])
    return rows.assign(**{f"{side}_cost_to_volatility": round_trip / (2. * rows[f"{side}_sd24"]).clip(lower=.25)
                          for side in ("long", "short")})


def label(rows):
    return rows[list(CHOICE.PAYOFFS)].gt(0.).any(axis=1)


def fit_direct(earlier, fields):
    y = label(earlier)
    if y.nunique() != 2:
        raise ValueError("The binary opportunity model needs both profitable and unprofitable earlier pairs")
    window_weight = weighted_windows(earlier)
    past = earlier[fields].replace([np.inf, -np.inf], np.nan)
    lo, hi = past.quantile(.01), past.quantile(.99)
    active = lo.index[hi.gt(lo)]
    medians = past[active].median()
    train = past[active].clip(lo[active], hi[active], axis=1).fillna(medians)
    with threadpool_limits(limits=1):
        scaler = StandardScaler().fit(train, sample_weight=window_weight)
        model = LogisticRegression(C=.08, max_iter=400).fit(scaler.transform(train), y, sample_weight=window_weight)
    return {"fields": list(active), "lower": lo[active], "upper": hi[active], "median": medians, "scaler": scaler, "model": model}


def predict_direct(fitted, offered):
    test = (offered[fitted["fields"]].replace([np.inf, -np.inf], np.nan)
            .clip(fitted["lower"], fitted["upper"], axis=1).fillna(fitted["median"]))
    with threadpool_limits(limits=1):
        result = fitted["model"].predict_proba(fitted["scaler"].transform(test))[:, 1]
    return pd.Series(result, index=offered.index)


def replace_opportunity(rows, method, chance):
    any_win = OPPORTUNITY(rows)
    if not any_win.gt(0.).all() or not chance.between(0., 1.).all() or not chance.index.equals(rows.index):
        raise ValueError("Joint probability updates must refer to the exact offered clocks")
    scale = chance / any_win
    adjusted = {f"{method}_{key}": rows[f"{BASE}_{key}"] * scale for key in ("long", "short", "both")}
    implied = adjusted[f"{method}_long"] + adjusted[f"{method}_short"] - adjusted[f"{method}_both"]
    if not np.allclose(implied.to_numpy(dtype=float), chance.to_numpy(dtype=float), rtol=0., atol=1e-10):
        raise ValueError("The three possible paid outcomes must sum to the new opportunity probability")
    return rows.assign(**adjusted, **{f"{method}_any": chance})


def forecasts(earlier, offered, original=None):
    fixed = CHOICE.forecast(CHOICE.fit(earlier) if original is None else original, offered)
    scored = fixed.assign(**{f"{BASE}_any": OPPORTUNITY(fixed)})
    for method, fields in INPUTS.items():
        scored = replace_opportunity(scored, method, predict_direct(fit_direct(earlier, fields), offered))
    return scored


def compare(rows, method, chance_floor):
    original = CHOICE.choose(rows, BASE, TARGET, False)
    revised = CHOICE.choose(rows, method, TARGET, False)
    if not original.verdict.equals(revised.verdict):
        raise ValueError("An opportunity model must preserve the original preferred direction")
    chance = rows[f"{method}_any"]
    admitted = revised.admitted & chance.ge(chance_floor)
    chosen = revised.loc[admitted]
    proof = CHOICE.measure(rows, revised.assign(admitted=admitted))
    control = CHOICE.raw_baseline(original, chosen)
    available, baseline_available = label(chosen), label(control)
    omissions = {month.isoformat(): float(chosen.loc[chosen.block_start.ne(month), "net_pct"].sum()
                                         - control.loc[control.block_start.ne(month), "net_pct"].sum())
                 for month in chosen.block_start.unique()}
    delta = float(chosen.net_pct.sum() - control.net_pct.sum())
    paired_losses, control_losses = int((~available).sum()), int((~baseline_available).sum())
    return {**proof, "opportunity_brier": float((chance - label(rows)).pow(2).mean()) if len(rows) else None,
            "both_candidates_lost": paired_losses, "other_direction_won": int((chosen.net_pct.le(0.) & available).sum()),
            "same_count_joint": STUDY.AUDIT.quality(control)["verified"], "same_count_joint_both_lost": control_losses,
            "net_delta_vs_joint_same_count_pct": delta, "omit_month_net_delta_vs_joint": omissions,
            "passes_55_and_both_controls": bool(proof["passes_with_same_count_improvement"] and paired_losses < control_losses
                                               and delta > 0. and all(gain > 0. for gain in omissions.values()))}


def walk(earlier):
    rows, receipts = [], []
    for month, offered in earlier.groupby("block_start", sort=True):
        if month.month < 5:
            continue
        past = earlier.loc[(earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(month)]
        receipts.append({**SCORE.fit_receipt(past, month), "out_of_time_clocks": len(offered)})
        rows.append(forecasts(past, offered))
    return pd.concat(rows).sort_values("signal_at"), receipts


def scope(rows, state):
    return rows if state == "all" else rows.loc[rows.market_regime.eq(state)]


def learn(walked):
    rules = {}
    for state in STATES:
        rows = scope(walked, state)
        candidates = []
        for method in INPUTS:
            for floor in FLOORS:
                result = compare(rows, method, floor)
                if result["passes_55_and_both_controls"]:
                    worst_omission = min(result["omit_month_net_delta_vs_joint"].values())
                    candidates.append((worst_omission, result["paid"]["n"], -floor, method, result))
        if candidates:
            _, _, neg_cut, method, proof = max(candidates, key=lambda candidate: candidate[:-1])
            rules[state] = {"method": method, "opportunity_floor": -neg_cut, "out_of_time_2025": proof}
    return rules


def evaluate(rows, rules):
    result = {}
    for state in STATES:
        sample = scope(rows, state)
        comparisons = {method: {f"{floor:.2f}": compare(sample, method, floor) for floor in floors}
                       for method, floors in METHOD_FLOORS.items()}
        if state in rules:
            rule = rules[state]
            comparisons["frozen_2025_rule"] = comparisons[rule["method"]][f"{rule['opportunity_floor']:.2f}"]
        result[state] = comparisons
    return result


def study_book(plan):
    raw, extra = (path.read_bytes() for path in (PRIOR.OUT, CONTEXT.rare.OUT))
    source, archive = map(json.loads, (raw, extra))
    if (sha256(raw).hexdigest() != plan["directional_source_sha256"] or sha256(extra).hexdigest() != plan["replay_sha256"]
            or archive["sources"]["directional"] != plan["directional_source_sha256"]
            or any(report["status"] != "settled" or any(plan[k] != report[k] for k in SHADOW.universe.COSTS)
                   for report in (source, archive))):
        raise ValueError("Keep the dated contract pairs and their exact funded execution costs")
    pairs = CHOICE.pair(CHOICE.rescore.inputs(CONTEXT.observations(source, archive)))
    pairs = cost_geometry(pairs, plan)
    earlier = pairs.loc[pairs.calendar.eq("prior_2025")]
    held = pairs.loc[~pairs.calendar.eq("prior_2025")]
    cutoff = SCORE.REPLAY.BEFORE_2026
    fit = SCORE.fit_receipt(earlier, cutoff)
    if fit != plan["fit"] or set(held.calendar) != set(PRIOR.CALENDARS[1:]) or held.signal_at.lt(cutoff).any():
        raise ValueError("The development set must precede both unchanged 2026 evaluation calendars")
    return source, earlier, held


def run():
    parent = SHADOW.load(joblib.load(SHADOW.universe.PLAN)["metadata"])
    if parent is None:
        raise ValueError("Use the registered two-leader predictor as the unchanged comparison")
    plan = parent["metadata"]
    source, earlier, held = study_book(plan)
    walked, receipts = walk(earlier)
    rules = learn(walked)
    tested = forecasts(earlier, held, original=parent["model"])
    results = {name: evaluate(rows, rules) for name, rows in tested.groupby("calendar")}
    passes = [state for state in rules if all(part[state]["frozen_2025_rule"]["passes_55_and_both_controls"] for part in results.values())]
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *SHADOW.universe.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "joint_revision": plan["revision"], "fit": plan["fit"],
                     "sources": {key: plan[key] for key in ("directional_source_sha256", "replay_sha256")},
                     "out_of_time_2025_fits": receipts, "rules_from_2025": rules, "heldout_results": results,
                     "passes_both_calendars_by_regime": passes,
                     "protocol": ("Fit a direct at-least-one-win probability on prior closed features or the fee and volatility geometry. "
                                  "Keep the registered relative long, short and joint outcome shares given a profitable opportunity. "
                                  "Use monthly out-of-time 2025 predictions to choose a rule and test both separate 2026 sets at the same actual costs. "
                                  "The equal-count controls rank retrospectively within month and regime, and provide benchmarks rather than entry policies.")})
    print("Direct opportunity rules", list(rules), "pass both 2026 calendars", passes, flush=True)


if __name__ == "__main__":
    run()
