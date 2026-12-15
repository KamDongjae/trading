"""Separate funded opportunity from lost direction and test cross-calendar updates."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_direction_market_context as context
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


CHOICE, PRIOR, SCORE, STUDY = context.CHOICE, context.PRIOR, context.SCORE, context.STUDY
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_joint_opportunity")
MODEL = "joint_tree"
HALF_LIFE_DAYS = 90.
OPPORTUNITY_FLOORS = (0., .70, .75, .80)
PAYOUTS = list(CHOICE.PAYOFFS)


def forecast(past, offered, boundary, *, recent=False):
    receipt = SCORE.fit_receipt(past, boundary)
    weight = None
    if recent:
        age = (boundary - past.complete_at).dt.total_seconds() / 86400.
        weight = np.exp2(-age / HALF_LIFE_DAYS)
        weight /= weight.mean()
    result = CHOICE.forecast(CHOICE.fit(past, recency_weight=weight), offered)
    return result, receipt


def opportunity(scored):
    longest, shortest, both = (scored[f"{MODEL}_{field}"] for field in ("long", "short", "both"))
    useful = longest + shortest - both
    if (not useful.between(-1e-10, 1. + 1e-10).all() or both.gt(longest + 1e-10).any() or both.gt(shortest + 1e-10).any()):
        raise ValueError("The probability of an available paid win must contain both individual outcomes")
    return useful.clip(0., 1.)


def measure(offered, floor):
    scored = CHOICE.choose(offered, MODEL, TARGET, False)
    useful = opportunity(offered)
    accepted = scored.admitted & useful.ge(floor)
    chosen = scored.loc[accepted]
    best = chosen[PAYOUTS].max(axis=1)
    losses = chosen.net_pct.le(0.)
    report = CHOICE.measure(offered, scored.assign(admitted=accepted))
    return {**report, "both_candidates_lost": int((~best.gt(0.) & losses).sum()),
            "other_direction_won": int((best.gt(0.) & losses).sum()),
            "best_possible_same_clock_win_pct": float(best.gt(0.).mean() * 100.) if len(best) else None,
            "best_possible_same_clock_net_pct": float(best.sum()),
            "opportunity_brier": float((useful - offered[PAYOUTS].max(axis=1).gt(0.)).pow(2).mean()) if len(offered) else None}


def learn(earlier):
    prior = {"fixed": [], "recent": []}
    for month, offered in earlier.groupby("block_start"):
        if month.month < 5:
            continue
        past = earlier.loc[(earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(month)]
        for mode in prior:
            predicted, _ = forecast(past, offered, month, recent=mode == "recent")
            prior[mode].append(predicted)
    rules = {}
    for state in SCORE.STATES:
        accepted = []
        for mode, forecasts in prior.items():
            sample = pd.concat(forecasts)
            sample = sample.loc[sample.market_regime.eq(state)]
            for floor in OPPORTUNITY_FLOORS:
                proof = measure(sample, floor)
                if proof["passes_with_same_count_improvement"]:
                    accepted.append((min(proof["net_delta_by_month_omission"].values()), proof["paid"]["n"], -floor, mode, proof))
        if accepted:
            _, _, floor, mode, proof = max(accepted, key=lambda row: row[:4])
            rules[state] = {"mode": mode, "opportunity_floor": -floor, "prior_out_of_time": proof}
    return rules


def cross_calendar(earlier, held, name):
    test = held.loc[held.calendar.eq(name)]
    reference = held.loc[~held.calendar.eq(name)]
    fixed, _ = forecast(earlier, test, SCORE.REPLAY.BEFORE_2026)
    fixed_recent, _ = forecast(earlier, test, SCORE.REPLAY.BEFORE_2026, recent=True)
    refreshed, receipts = [], []
    for month, offered in test.groupby("block_start"):
        mature = reference.loc[(reference.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(month)]
        eligible = pd.concat([earlier, mature]).sort_values("signal_at")
        scored, fit = forecast(eligible, offered, month, recent=True)
        refreshed.append(scored)
        receipts.append({**fit, "other_calendar_payouts": len(mature), "evaluation_clocks": len(offered),
                         "evaluation_calendar": name})
    rolling = pd.concat(refreshed).sort_values("signal_at")
    if not fixed.signal_at.equals(rolling.signal_at):
        raise ValueError("Score the exact same held-out opportunities in both arms")
    return {"fixed": fixed, "recent": fixed_recent, "recent_plus_prior_other_calendar": rolling}, receipts


def evaluate(forecasts, rules):
    result = {}
    for state in ("all", *SCORE.STATES):
        scopes = {name: rows if state == "all" else rows.loc[rows.market_regime.eq(state)] for name, rows in forecasts.items()}
        result[state] = {name: {f"{cut:.2f}": measure(sample, cut) for cut in OPPORTUNITY_FLOORS} for name, sample in scopes.items()}
        if state in rules:
            selected = rules[state]
            result[state]["frozen_2025_rule"] = measure(scopes[selected["mode"]], selected["opportunity_floor"])
    return result


def run():
    raw, extra_raw, anchor_raw = (path.read_bytes() for path in (PRIOR.OUT, context.rare.OUT, CHOICE.OUT))
    source, rare, anchor = map(json.loads, (raw, extra_raw, anchor_raw))
    references = {"directional_sha256": sha256(raw).hexdigest(), "extremes_sha256": sha256(extra_raw).hexdigest(),
                  "previous_score_sha256": sha256(anchor_raw).hexdigest()}
    if (rare["sources"]["directional"] != references["directional_sha256"]
            or anchor["directional_source_sha256"] != references["directional_sha256"]
            or any(item["status"] != "settled" or any(item[field] != source[field] for field in ("revision", "expanded_revision", *PRIOR.paper.COSTS))
                   for item in (rare, anchor))):
        raise ValueError("Opportunity comparisons must use the same two settled costed directional candidates")
    pairs = CHOICE.pair(CHOICE.rescore.inputs(context.observations(source, rare)))
    earlier = pairs.loc[pairs.calendar.eq("prior_2025")]
    held = pairs.loc[~pairs.calendar.eq("prior_2025")]
    fit = SCORE.fit_receipt(earlier, SCORE.REPLAY.BEFORE_2026)
    if fit != rare["fit"] or set(held.calendar) != set(PRIOR.CALENDARS[1:]):
        raise ValueError("Use both recorded test calendars and the enlarged 2025 book")
    baseline = PRIOR.PARSE(pd.DataFrame(anchor["predictions"])).set_index("signal_at", drop=False)
    matched = held.set_index("signal_at", drop=False).loc[baseline.index]
    columns = [*CHOICE.CLOCK, "long_contract", "short_contract", "long_probability", "short_probability", *PAYOUTS]
    if len(matched) != len(held) or not matched[columns].equals(baseline[columns]):
        raise ValueError("The clock diagnostic must reproduce every prior directional offer and its exact payoff")
    baseline[["long_ticker", "short_ticker"]] = matched[["long_ticker", "short_ticker"]]
    rules = learn(earlier)
    results, walks, former = {}, {}, {}
    for name in PRIOR.CALENDARS[1:]:
        forecasts, walks[name] = cross_calendar(earlier, held, name)
        results[name] = evaluate(forecasts, rules)
        original = baseline.loc[baseline.calendar.eq(name)].reset_index(drop=True)
        former[name] = {"all": measure(original, 0.), "by_regime": {
            state: measure(original.loc[original.market_regime.eq(state)], 0.) for state in SCORE.STATES}}
    repeated = [state for state in rules if all(
        report[state]["frozen_2025_rule"]["passes_with_same_count_improvement"] for report in results.values())]
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "references": references, "fit": fit, "recency_half_life_days": HALF_LIFE_DAYS,
                     "rules_from_2025": rules, "previous_joint_tree_at_55": former, "other_calendar_training_receipts": walks,
                     "heldout_results": results, "passes_both_calendars_by_regime": repeated,
                     "protocol": ("Keep the original one-position four-hour clocks. Distinguish a bad entry clock (both alternatives lose) "
                                  "from selecting the wrong direction when the other alternative paid costs. Estimate the union of both win "
                                  "events before entry and test opportunity thresholds while keeping the 55% side floor. Compare static "
                                  "2025 fits with 90-day recency weighting, and a monthly fit allowed to use settled outcomes solely from "
                                  "the other 2026 calendar. The same calendar never supplies its own 2026 model labels. "
                                  "Frozen rules select on 2025 only. The two archives have been used by previous studies.")})
    print("Opportunity rules passing both calendars", repeated, flush=True)


if __name__ == "__main__":
    run()
