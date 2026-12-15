"""Test whether breakout and reversal candidates need separate movement estimates."""
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_monthly_direction as direction
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_setup_direction as setup
import score_entry_binance_candle_strength_alignment as strength
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from score_entry_opportunity_audit import fit_classifier
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_setup_magnitude.json")
FEATURES = [*strength.VOLATILITY_INPUTS, setup.SETUP]
MODES = ("aligned_control", "pooled_setup_move", "specialized_setup_move")
LABEL = "cost_sized_move"


def replace_magnitude(rows, probability):
    earlier = rows.p_cost_move
    if not earlier.gt(0.).all() or not np.isfinite(probability).all() or not probability.between(0., 1.).all():
        raise ValueError("Probability components must be finite and coherent")
    share = rows.p_native / earlier
    native = probability * share
    return rows.assign(p_cost_move=probability, p_native=native, p_reverse=probability - native)


def setup_magnitude(history, offered):
    weights = weighted_windows(history)
    fitted = fit_classifier(history, FEATURES, LABEL, sample_weight=weights)
    if fitted is None:
        raise ValueError("The setup movement model requires earlier movement and no-movement outcomes")
    pooled_probability = pd.Series(fitted.predict_proba(offered[FEATURES])[:, 1], index=offered.index)
    adapted = pooled_probability.copy()
    evidence = {}
    for name in setup.SETUPS:
        local = history.loc[history.setup.eq(name)]
        count = int(local.cost_sized_move.sum())
        mass = float(weights.loc[local.index].sum())
        weight = 0.
        if min(count, len(local) - count) >= MIN_CALIBRATION:
            local_model = fit_classifier(local, strength.VOLATILITY_INPUTS, LABEL, sample_weight=weights)
            keep = offered.loc[offered.setup.eq(name)]
            weight = mass / (mass + setup.SHRINKAGE_WINDOWS)
            if len(keep):
                probability = local_model.predict_proba(keep[strength.VOLATILITY_INPUTS])[:, 1]
                adapted.loc[keep.index] = (1 - weight) * pooled_probability.loc[keep.index] + weight * probability
        evidence[name] = {"earlier_proposals": len(local), "cost_sized_moves": count,
                          "window_weight": mass, "specialized_fraction": weight}
    return {"aligned_control": offered, "pooled_setup_move": replace_magnitude(offered, pooled_probability),
            "specialized_setup_move": replace_magnitude(offered, adapted)}, evidence


def period(ticker, clock, beginning, cutoff, end):
    raw, fit = direction.score_period(ticker, clock, beginning, cutoff, end)
    history = ticker.loc[ticker.signal_at.ge(beginning) & ticker.complete_at.lt(cutoff)]
    with threadpool_limits(limits=4):
        arms, evidence = setup_magnitude(history, raw)
    return arms, {**fit, "setup_move_training": evidence}


def funnel(rows):
    result = {}
    for name, sample in rows.groupby("setup"):
        movement = sample.p_cost_move
        best = sample[["p_native", "p_reverse"]].max(axis=1)
        failed_move = movement.lt(TARGET)
        passed = best.ge(TARGET)
        no_direction = ~failed_move & ~passed
        if (failed_move & passed).any():
            raise ValueError("An action cannot qualify below its total movement probability")
        result[name] = {"proposals": len(sample), "true_cost_move_rate_pct": float(100 * sample.cost_sized_move.mean()),
                        "mean_predicted_cost_move_pct": float(100 * movement.mean()),
                        "brier_cost_move": float((movement - sample.cost_sized_move).pow(2).mean()),
                        "failed_movement_floor": int(failed_move.sum()), "failed_direction_floor": int(no_direction.sum()),
                        "action_at_least_55": int(passed.sum())}
    return result


def by_setup_choices(rows):
    return {name: direction.action(group) for name, group in rows.groupby("setup")}


def best_clock(rows):
    ranked = pd.concat(rows).sort_values(["probability", "ticker"], ascending=[False, True])
    return ranked.loc[~ranked.index.duplicated()].sort_index()


def compare(ticker, clock, year, preceding):
    start = pd.Timestamp(year, 1, 1)
    jan, july, end = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6), start + pd.DateOffset(years=1)
    calibration, fit_before = period(ticker, clock, jan, july, start)
    future, fit = period(ticker, clock, jan, start, end)
    control = direction.action(future["aligned_control"])
    fixed_slots = pair.EXECUTION.DISJOINT(control)
    settled_control = calibration["aligned_control"].loc[calibration["aligned_control"].complete_at.lt(start)]
    wick = guards.wick_rule(direction.action(settled_control))
    reports, next_ledger, fills = {}, {}, {}
    for name in MODES:
        raw = future[name]
        rows = direction.action(raw)
        if not rows.index.equals(control.index):
            raise ValueError("Each movement model must see the same aligned candidate clocks")
        h2 = calibration[name]
        earlier = by_setup_choices(h2.loc[h2.complete_at.lt(start)])
        separate = by_setup_choices(raw)
        adaptive, audit = [], {}
        for label, sample in separate.items():
            seed = earlier.get(label, sample.iloc[:0])
            past = preceding.get(name, {}).get(label, sample.iloc[:0])
            earlier_fold = past.loc[past.signal_at.lt(july)]
            ledger = pd.concat([earlier_fold, seed, sample])
            if not ledger.index.is_unique:
                raise ValueError("Each adaptive setup book needs unique earlier forecast clocks")
            selected, audit[label] = pooled.pooled_monthly(ledger, sample)
            adaptive.append(selected)
        reversal = separate.get("relative_reversal", rows.iloc[:0])
        arms = {"fixed_55": rows.loc[rows.probability.ge(TARGET)], "fixed_55_and_wick": ranges.apply(rows, wick),
                "reversal_only_55": reversal.loc[reversal.probability.ge(TARGET)],
                "setup_and_regime_monthly": best_clock(adaptive)}
        if any(choice.probability.lt(TARGET).any() for choice in arms.values()):
            raise ValueError("All setup decisions must preserve the 55% floor")
        same = rows.loc[fixed_slots.index]
        reports[name] = {"candidate_funnel": funnel(raw), "setup_monthly_evidence": audit,
                         "same_clocks": {**observed_target(same.net_pct), "side_changes": int(same.verdict.ne(fixed_slots.verdict).sum()),
                                         "score_order": score_win_order(same, "probability", strength.COMPARABLE)},
                         "policies": {label: {**pair.policy_summary(choices),
                                              "by_setup": {key: observed_target(group.net_pct)
                                                           for key, group in pair.EXECUTION.DISJOINT(choices).groupby("setup")}}
                                      for label, choices in arms.items()}}
        next_ledger[name] = separate
        fills[name] = arms
    return ({"clocks": len(control), "latest_signal_kst": control.signal_at.max().isoformat(), "frozen_wick": wick,
             "training": {"prior_h2": fit_before, "holdout": fit}, "models": reports}, next_ledger, fills)


def main():
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    reports, coverage, preceding, fills = {}, {}, {}, {}
    for load, options, years in sources:
        candidates, _ = load(**options)
        quoted, coverage[load.__name__] = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(setup.setup_strength(quoted))
        for year in years:
            report, preceding, chosen = compare(ticker, clock, year, preceding)
            reports[str(year)] = report
            for name, policies in chosen.items():
                for label, rows in policies.items():
                    fills.setdefault(name, {}).setdefault(label, []).append(rows)
            print(year, {name: {label: (metrics["one_position"]["n"], metrics["one_position"]["wins"],
                                        round(metrics["one_position"]["sum_net_pct"], 2))
                                for label, metrics in item["policies"].items()}
                         for name, item in report["models"].items()}, flush=True)
    aggregate = {name: {label: pair.policy_summary(pd.concat(parts)) for label, parts in policies.items()} for name, policies in fills.items()}
    write_json(OUTPUT, {"stage": "setup_conditioned_cost_movement_probability", "results": reports, "all_years": aggregate,
                        "sources": coverage, "win_floor": TARGET, "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY,
                        "hold_minutes": TWO.movement.minute.HOLD_MINUTES, "fee_per_side": TWO.movement.archive.FEE,
                        "slippage_per_side": TWO.movement.archive.SLIP,
                        "protocol": ("Keep the identical chosen-direction probability conditional on a cost-sized move. Compare "
                                     "the original movement model with a pooled model including setup and a shrinkage blend with "
                                     "setup-specific fits. The movement estimator only uses volatility and known setup type, so "
                                     "increasing a directional strength input at fixed prices preserves the old monotonic response. "
                                     "Count reversals blocked by the movement floor or resulting directional probability before "
                                     "ranking. Test reversals separately and monthly rules within setup and regime, with one final "
                                     "four-hour position. Apply identical costs, time and 55% score floor.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
