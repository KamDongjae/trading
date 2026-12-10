"""Test causal tail-loss vetoes on the fixed Binance four-way action choices."""
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_prefill_loss_filter as controls
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from score_entry_opportunity_audit import fit_classifier
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_tail_risk.json")
LOSS_LIMITS = (5, 8)
RISK_CAPS = (.10, .15, .20, .25)
FIT_CAPS = (.15, .20, .25, .30)
FEATURES = ["agreement", "atr_pct", "volume_ratio", "abs_two", "abs_four", "abs_market_four",
            "signed_action_four", "signed_market_action", "signed_action_two", "is_short", *pair.STATES]


def action_features(rows, reverse):
    direction = rows.verdict.map({"LONG": 1, "SHORT": -1}) * (-1 if reverse else 1)
    signed_early = rows.confirmation_pct * (-1 if reverse else 1)
    returns = rows.long_return.where(direction.gt(0), rows.short_return)
    return rows.assign(signed_action_four=direction * rows.prefill_move_pct, signed_market_action=direction * rows.prefill_market_pct,
                       signed_action_two=signed_early, is_short=direction.lt(0).astype(int), action_net=returns)


def tail_forecasts(earlier, offered, start, *, use_wicks=False):
    if earlier.complete_at.ge(start).any() or offered.signal_at.lt(start).any():
        raise ValueError("Tail-risk models require settled outcomes before the first eligible forecast")
    values = offered.copy()
    fields = [*FEATURES, "range_to_atr", "adverse_wick_to_atr"] if use_wicks else FEATURES
    with threadpool_limits(limits=4):
        for name, reverse in (("native", False), ("reverse", True)):
            train = action_features(earlier, reverse)
            train = train.loc[train.action_net.le(0)]
            future = action_features(offered, reverse)
            if use_wicks:
                train = train.assign(adverse_wick_to_atr=train.short_wick_to_atr.where(train.is_short.eq(1), train.long_wick_to_atr))
                future = future.assign(adverse_wick_to_atr=future.short_wick_to_atr.where(future.is_short.eq(1), future.long_wick_to_atr))
            weights = weighted_windows(train)
            for size in LOSS_LIMITS:
                labeled = train.assign(severe=train.action_net.le(-size))
                model = fit_classifier(labeled, fields, "severe", sample_weight=weights)
                if model is None:
                    raise ValueError(f"Insufficient settled variation for the {name} loss model with threshold {size}%")
                conditional = model.predict_proba(future[fields])[:, 1]
                values[f"{name}_tail_{size}"] = (1 - values[f"p_{name}"]) * conditional
    # A loss of 8% is a subset of losses of 5%, even if the two estimated models disagree in a sparse region.
    for name in ("native", "reverse"):
        values[f"{name}_tail_8"] = values[f"{name}_tail_8"].clip(upper=values[f"{name}_tail_5"])
    return values


def actions_with_risk(scored):
    selected = pair.choose_action(scored, reverse=True)
    for size in LOSS_LIMITS:
        selected[f"tail_{size}"] = selected[f"reverse_tail_{size}"].where(selected.reversed, selected[f"native_tail_{size}"])
    return selected.assign(low_severe_risk=-selected.tail_5, low_atr=-selected.atr_pct)


def counts(rows):
    result = pair.policy_summary(rows)
    slots = pair.EXECUTION.DISJOINT(rows)
    result["severe_loss_counts"] = {str(size): int(slots.net_pct.le(-size).sum()) for size in LOSS_LIMITS}
    return result


def risk_quality(rows, size):
    severe = rows.net_pct.le(-size)
    p = rows[f"tail_{size}"]
    order = -p
    return {"actual_severe_pct": float(100 * severe.mean()), "mean_forecast_pct": float(100 * p.mean()),
            "brier": float((p - severe).pow(2).mean()),
            "low_risk_ranks_above_severe": score_win_order(rows.assign(net_pct=1 - 2 * severe.astype(int), low_risk=order), "low_risk",
                                                          ("block_start", "market_regime", "verdict"))}


def learn_risk_gate(history):
    candidates = []
    for floor in pair.PROBABILITY_FLOORS:
        available = history.loc[history.probability.ge(floor)]
        for cap in FIT_CAPS:
            accepted = available.loc[available.tail_5.le(cap)]
            if len(accepted) < MIN_CALIBRATION or not target_hit(accepted.net_pct):
                continue
            evidence = counts(accepted)
            if not evidence["holdout_55_profit_and_omissions"]:
                continue
            matched = controls.matched_count(available, accepted, "probability")
            if accepted.net_pct.sum() <= matched.net_pct.sum() or accepted.net_pct.le(-5).sum() >= matched.net_pct.le(-5).sum():
                continue
            candidates.append({"win_floor": floor, "tail_cap": cap, "calibration_n": evidence["one_position"]["n"],
                               "same_count_net_improvement_pct": float(accepted.net_pct.sum() - matched.net_pct.sum()),
                               "same_count_severe_losses_avoided": int(matched.net_pct.le(-5).sum() - accepted.net_pct.le(-5).sum())})
    return max(candidates, key=lambda rule: (rule["same_count_net_improvement_pct"], rule["calibration_n"]), default=None)


def apply_risk_gate(rows, rule):
    return rows.loc[rows.probability.ge(rule["win_floor"]) & rows.tail_5.le(rule["tail_cap"])] if rule else rows.iloc[:0]


def scope_results(before, after):
    original = after.loc[after.probability.ge(TARGET)]
    original_slots = pair.EXECUTION.DISJOINT(original)
    plan = learn_risk_gate(before)
    frozen_cells, choices = {}, []
    for (state, side), rows in after.groupby(["market_regime", "verdict"]):
        fit = learn_risk_gate(before.loc[before.market_regime.eq(state) & before.verdict.eq(side)])
        frozen_cells[f"{state}/{side}"] = fit
        choices.append(apply_risk_gate(rows, fit))
    selected = pair.EXECUTION.DISJOINT(after)
    target = selected.loc[selected.probability.ge(TARGET)]
    same_size = {name: counts(controls.matched_count(selected, target, field)) for name, field in (
        ("probability", "probability"), ("tail_probability", "low_severe_risk"), ("atr", "low_atr"))}
    policies = {"fixed_55": original, **{f"p_tail_5_at_most_{cap:g}": original.loc[original.tail_5.le(cap)] for cap in RISK_CAPS},
                "frozen_global_risk_gate": apply_risk_gate(after, plan),
                "frozen_regime_side_risk_gate": pd.concat(choices) if choices else after.iloc[:0]}
    return {"tail_quality": {str(size): risk_quality(after, size) for size in LOSS_LIMITS},
            "frozen_rule": plan, "frozen_cells": frozen_cells, "same_count_rank_diagnostic": same_size,
            "policies": {name: counts(scored) for name, scored in policies.items()},
            "realized_tail_exclusion_ceiling_only": counts(original_slots.loc[original_slots.net_pct.gt(-5)])}


def replay(candidates, start, boundary):
    full, source = pair.two.load_paths(candidates, fourth_minute=True)
    ticker, clock = pair.pair_features(full)
    scored, _, recipe = pair.fit_and_score(ticker, clock, start)
    earlier = ticker.loc[ticker.complete_at.lt(start)]
    risk = tail_forecasts(earlier, scored, start)
    chosen = actions_with_risk(risk)
    before = chosen.loc[chosen.complete_at.lt(boundary)]
    after = chosen.loc[chosen.signal_at.ge(boundary)]
    return {"source": source, **recipe, **scope_results(before, after)}


def main():
    current, _ = pair.two.modern_clocks()
    modern = replay(current, pair.two.movement.CALIBRATION, pair.two.movement.HOLDOUT)
    earlier, _ = pair.two.earlier_clocks()
    old = replay(earlier, pair.two.vintage.TRAINING_END, pair.two.vintage.HOLDOUT)
    results = {"2024": old, "2026": modern}
    write_json(OUTPUT, {"stage": "prior_settled_tail_loss_risk_on_fixed_four_way_actions", "results": results,
                        "loss_markers_net_pct": [-size for size in LOSS_LIMITS], "entry_delay_minutes": pair.two.cohort.PRIMARY_DELAY,
                        "hold_minutes": pair.two.movement.minute.HOLD_MINUTES, "fee_per_side": pair.two.movement.archive.FEE,
                        "slippage_per_side": pair.two.movement.archive.SLIP,
                        "protocol": ("After the original four-choice predictor chooses an instrument and side, estimate the probability of "
                                     "a 5% or 8% net loss. A model fit only on earlier first-half non-wins estimates severity conditional "
                                     "on not winning. Multiply its prediction by the probability of not winning. Directions, execution "
                                     "prices, costs and four-hour holding intervals stay fixed. Learn any risk rule only from prior second-half "
                                     "outcomes and compare discarded tickets against equal-count old-score selection. Equal-count rankings "
                                     "use the month's realized quotas and are descriptive only. The hindsight ceiling removes known "
                                     "realized losses to quantify room for improvement and may not be traded.")})
    for year, stats in results.items():
        print(year, {method: (v["one_position"]["n"], v["one_position"]["wins"], round(v["one_position"]["sum_net_pct"], 2),
                              v["severe_loss_counts"]["5"]) for method, v in stats["policies"].items()}, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
