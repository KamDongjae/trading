"""Separate changes in price direction from changes in funded trade admissions."""

from hashlib import sha256
import json

import numpy as np
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_raw_price_direction as raw
import score_entry_binance_candle_funded_raw_direction_regime_interactions as regime
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


OUT = raw.OUT.with_stem("score_entry_binance_candle_funded_raw_direction_admission_attribution")
POOLED, INTERACTION = regime.POOLED, "regime_interactions"
CANDIDATES = ("balanced", "both_confirm")


def predict(earlier, offered):
    models = regime.predict(earlier, offered, designs={INTERACTION: regime.interactions})
    pooled, adjusted = (models[name].reset_index(drop=True) for name in (POOLED, INTERACTION))
    if not pooled[[*raw.FOUR.KEYS, "price_sign"]].equals(adjusted[[*raw.FOUR.KEYS, "price_sign"]]):
        raise ValueError("Separate direction and admission only on identical contract, price and clock observations")
    columns = ["price_up_probability", "price_down_probability", "price_flat_probability", *raw.HEADS]
    mixed = pooled.assign(**((pooled[columns] + adjusted[columns]) / 2.).to_dict("series"))
    long = mixed.price_up_probability.ge(mixed.price_down_probability)
    confirmed = pooled.verdict.eq(adjusted.verdict)
    models["balanced"] = mixed.assign(verdict=np.where(long, "LONG", "SHORT"),
        probability=mixed.calibrated_long.where(long, mixed.calibrated_short),
        net_pct=mixed.long_net_pct.where(long, mixed.short_net_pct),
        native=mixed.long_leader.where(long, mixed.short_leader),
        both_confirmed_probability=pooled.probability.clip(upper=adjusted.probability).where(confirmed, 0.))
    return models


def attribution(panel):
    pooled, adjusted = (panel[name].set_index("signal_at") for name in (POOLED, INTERACTION))
    clocks = {name: model.index[model.probability.ge(TARGET)] for name, model in ((POOLED, pooled), (INTERACTION, adjusted))}
    cross = {f"{entry}_entry__{side}_side": raw.FOUR.metric(model.loc[available])
             for entry, available in clocks.items() for side, model in ((POOLED, pooled), (INTERACTION, adjusted))}
    selection = {}
    for entry, selected in (("both", clocks[POOLED].intersection(clocks[INTERACTION])),
                            ("pooled_only", clocks[POOLED].difference(clocks[INTERACTION])),
                            ("interaction_only", clocks[INTERACTION].difference(clocks[POOLED]))):
        selection[entry] = {name: {"funded": raw.FOUR.metric(model.loc[selected]),
                                  "price_direction": raw.measure_direction(model.loc[selected])}
                            for name, model in ((POOLED, pooled), (INTERACTION, adjusted))}
        selection[entry]["side_disagreements"] = int(pooled.loc[selected, "verdict"].ne(adjusted.loc[selected, "verdict"]).sum())
    same_side = pooled.verdict.eq(adjusted.verdict)
    changed = {name: raw.measure_direction(model.loc[~same_side]) for name, model in ((POOLED, pooled), (INTERACTION, adjusted))}
    return {"different_side_clocks": int((~same_side).sum()), "actual_direction_when_models_disagree": changed,
            "admission_overlap_and_replacements": selection, "crossed_admissions_and_directions": cross}


def candidate_metrics(panel, candidate, cut):
    ranked = panel["balanced"]
    score = "probability" if candidate == "balanced" else "both_confirmed_probability"
    entered = ranked.loc[ranked[score].ge(cut)]
    control = panel[POOLED]
    compared = raw.FOUR.compare(control, entered, ranked)
    paid = compared["paid"]
    fixed = raw.FOUR.compare(panel["fixed"], entered, ranked)
    matched = raw.FOUR.CHOICE.raw_baseline(control, entered)
    loss_delta = (matched.net_pct.le(0.).groupby(matched.block_start).sum()
                  - entered.net_pct.le(0.).groupby(entered.block_start).sum())
    omit_losses = {month.isoformat(): int(loss_delta.drop(month).sum()) for month in loss_delta.index}
    omit_payout = compared["net_delta_by_month_omission"]
    trimmed = raw.FOUR.metric(entered.drop(entered.net_pct.idxmax())) if len(entered) else paid
    old_on_entered = control.set_index("signal_at").loc[entered.signal_at]
    same_clock_correct = raw.measure_direction(entered)["correct"] - raw.measure_direction(old_on_entered)["correct"]
    return {"funded": paid, "funded_without_best_trade": trimmed, "gross_price_direction": raw.measure_direction(entered),
            "same_clock_price_directions_added": same_clock_correct,
            "same_count_pooled_net_delta_pct_points": compared["net_delta_at_same_count_pct"],
            "same_count_fixed_net_delta_pct_points": fixed["net_delta_at_same_count_pct"],
            "same_count_pooled_losses_avoided": compared["losses_avoided_at_same_count"],
            "same_count_pooled_net_delta_omit_each_month": omit_payout,
            "same_count_pooled_losses_avoided_omit_each_month": omit_losses,
            "passes": bool(compared["passes_with_same_count_improvement"] and fixed["passes_with_same_count_improvement"]
                           and len(omit_losses) >= 3 and min(omit_losses.values()) > 0
                           and same_clock_correct >= 0 and trimmed["meets_55_and_positive_net_in_this_sample"])}


def evaluations(panel, state):
    fixture = raw.lag.scope(panel, state)
    return {f"{name}/{cut:.3f}": candidate_metrics(fixture, name, cut) for name in CANDIDATES for cut in raw.lag.CUTS}


def run():
    source, hashes, _, earlier, held = raw.lag.admission.archive.priced_books()
    paid_report = regime.OUT.read_bytes()
    published = json.loads(paid_report)
    raw_report = raw.OUT.read_bytes()
    if sha256(raw_report).hexdigest() != published["sources"]["raw_price_direction_sha256"]:
        raise ValueError("Use the previously verified price-only and regime interaction reports")
    windows = held.drop_duplicates("signal_at").sort_values("timestamp")
    if windows.timestamp.shift(-1).lt(windows.complete_at).any():
        raise ValueError("The attribution calendars cannot have overlapping four-hour positions")
    mark = raw.SCORE.REPLAY.BEFORE_2026
    nominated, walked, folds = raw.train_walk(earlier, predictor=predict)
    settled = nominated.loc[(nominated.complete_at + raw.AUDIT.SETTLEMENT_LAG).lt(mark)]
    if raw.SCORE.fit_receipt(settled, mark) != json.loads(raw_report)["prior_fit"]:
        raise ValueError("The attribution must reproduce the earlier-only training sample")
    origin = earlier.loc[(earlier.complete_at + raw.AUDIT.SETTLEMENT_LAG).lt(mark)]
    states = ("all", *raw.SCORE.STATES)
    prior, rules = {state: evaluations(walked, state) for state in states}, {}
    for state, options in prior.items():
        eligible = [key for key, evidence in options.items() if evidence["passes"]]
        if eligible:
            rules[state] = max(eligible, key=lambda key: (min(options[key]["same_count_pooled_net_delta_omit_each_month"].values()),
                                                        options[key]["funded"]["n"]))
    print("Rules qualified before 2026", rules, flush=True)
    attribution_by_calendar, validation = {}, {}
    for calendar, offered in held.groupby("calendar"):
        current = raw.price_targets(raw.lag.nominate(raw.lag.admission.snapshot(origin, offered)))
        panel = predict(settled, current)
        groups = attribution_by_calendar[calendar] = {state: attribution(raw.lag.scope(panel, state)) for state in states}
        validation[calendar] = {state: evaluations(panel, state) for state in states}
        for state, group in groups.items():
            for name in (POOLED, INTERACTION):
                actual = group["crossed_admissions_and_directions"][f"{name}_entry__{name}_side"]
                expected = published["by_calendar"][calendar][state][f"{name}/{TARGET:.3f}"]["funded"]
                if any(not np.isclose(actual[key], expected[key], atol=1.e-10, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
                    raise ValueError("Crossed comparisons must reproduce both untouched model portfolios")
        print(calendar, {name: (item["n"], item["wins"], item["sum_net_pct"])
                         for name, item in groups["all"]["crossed_admissions_and_directions"].items()}, flush=True)
    passed = [state for state, key in rules.items() if all(groups[state][key]["passes"] for groups in validation.values())]
    compact = {calendar: {state: {name: {**{key: item["funded"][key] for key in ("n", "wins", "win_pct", "sum_net_pct")},
                                         **{key: item[key] for key in ("same_clock_price_directions_added", "same_count_pooled_net_delta_pct_points", "passes")}}
                                  for name, item in options.items() if name.endswith("/0.550") or name == rules.get(state)}
                          for state, options in by_state.items()} for calendar, by_state in validation.items()}
    write_json(OUT, {"status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        **{key: source[key] for key in ("revision", "expanded_revision", *raw.lag.RETURNS.PRIOR.paper.COSTS)},
        "score_floor": TARGET, "sources": {**hashes, "regime_interactions_sha256": sha256(paid_report).hexdigest()},
        "scope": "Previously priced disjoint 2026 cohorts, with identical contracts, fill clocks and round-trip costs. "
                 "Crossed admissions are counterfactual diagnostics. The balanced policies use only the two forecasts available before fill.",
        "folds": folds, "rules_from_2025": rules, "prior_tests": prior, "attribution_by_calendar": attribution_by_calendar,
        "by_calendar": validation, "policy_admissions_by_calendar": compact, "passes_both_calendars_by_regime": passed})
    print("Rules passing both calendars", passed, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
