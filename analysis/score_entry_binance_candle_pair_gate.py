"""Forecast cost-sized moves before choosing between both directions on each candidate."""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_two_sided_entries as two
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from score_entry_opportunity_audit import fit_classifier
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


OUTPUT = two.OUTPUT.with_name("score_entry_binance_candle_pair_gate.json")
STATES = two.movement.STATE_FEATURES
TICKER_MOVES = ["atr_pct", "volume_ratio", "signal_strength", "abs_two", "abs_four", "abs_market_four", *STATES]
DIRECTION = [*two.FEATURES, "signed_four", "signed_market_four"]
CLOCK_MOVES = ["atr_pct", "volume_ratio", "abs_two", "abs_four", "abs_market_four", "ticker_spread", *STATES]
PROBABILITY_FLOORS = (.30, .35, .40, .45, .50, .55)
OPPORTUNITY_FLOORS = (.55, .65, .75, .85)
EXECUTION = two.cohort.execution


def pair_features(quoted, *, allow_single=False):
    index = pd.MultiIndex.from_frame(quoted[two.KEY], names=["clock_key", "regime_key"])
    quoted = quoted.set_axis(index)
    long = quoted.loc[quoted.verdict.eq("LONG")]
    short = quoted.loc[quoted.verdict.eq("SHORT")]
    if not (long.index.is_unique and short.index.is_unique):
        raise ValueError("A clock must have at most one proposal from each native direction")
    if not allow_single:
        common = long.index.intersection(short.index, sort=False)
        long, short = long.loc[common], short.loc[common]
    native = pd.concat([long, short], keys=two.SIDES, names=["origin_key"])
    side = np.where(native.verdict.eq("LONG"), 1, -1)
    ticker = native.assign(abs_two=native.confirmation_pct.abs(), abs_four=native.prefill_move_pct.abs(),
                           abs_market_four=native.prefill_market_pct.abs(), signed_four=side * native.prefill_move_pct,
                           signed_market_four=side * native.prefill_market_pct,
                           cost_sized_move=native.long_return.gt(0) | native.short_return.gt(0), win_native=native.net_pct.gt(0))
    if (ticker.long_return.gt(0) & ticker.short_return.gt(0)).any():
        raise ValueError("The same instrument cannot profit on both sides under the tested costs")
    if allow_single:
        return ticker.replace([np.inf, -np.inf], np.nan), available_clock_features(ticker)
    long = ticker.loc["LONG"]
    short = ticker.loc["SHORT"].loc[long.index]
    if not long.timestamp.equals(short.timestamp) or not long.complete_at.equals(short.complete_at):
        raise ValueError("Paired proposals must share one entry and settlement clock")
    clock = long[["timestamp", "signal_at", "complete_at", "market_regime", *STATES]].copy()
    for field in ("atr_pct", "volume_ratio", "abs_two", "abs_four", "abs_market_four"):
        clock[field] = np.maximum(long[field], short[field])
    clock["ticker_spread"] = (long.prefill_move_pct - short.prefill_move_pct).abs()
    clock["any_net_win"] = long.cost_sized_move | short.cost_sized_move
    return ticker.replace([np.inf, -np.inf], np.nan), clock.replace([np.inf, -np.inf], np.nan)


def available_clock_features(ticker):
    group = ticker.groupby(level=["clock_key", "regime_key"], sort=False)
    time_fields = ["timestamp", "signal_at", "complete_at"]
    if group[time_fields].nunique().gt(1).any(axis=None):
        raise ValueError("All available proposals must share one entry and settlement clock")
    clock = group[[*time_fields, "market_regime", *STATES]].first()
    for field in ("atr_pct", "volume_ratio", "abs_two", "abs_four", "abs_market_four"):
        clock[field] = group[field].max().where(group[field].count().eq(group.size()))
    moves = group.prefill_move_pct
    clock["candidate_count"] = group.size()
    clock["ticker_spread"] = (moves.max() - moves.min()).where(moves.count().eq(group.size()))
    clock["any_net_win"] = group.cost_sized_move.any()
    return clock.replace([np.inf, -np.inf], np.nan)


def fit_action_probabilities(past, move_fields, direction_fields, monotonic_fields):
    moving = past.loc[past.cost_sized_move]
    if moving.win_native.nunique() != 2:
        raise ValueError("The four-way score needs both winning directions in its settled examples")
    magnitudes = fit_classifier(past, move_fields, "cost_sized_move", sample_weight=weighted_windows(past))
    if magnitudes is None:
        raise ValueError("The earlier tape does not have both classes for the cost-move predictor")
    directional = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=6, min_samples_leaf=20, learning_rate=.05,
                                                  l2_regularization=8., early_stopping=False, random_state=0,
                                                  monotonic_cst={name: 1 for name in monotonic_fields})
    directional.fit(moving[direction_fields], moving.win_native, sample_weight=weighted_windows(moving))
    return magnitudes, directional


def fit_and_score(ticker, clock, cutoff, *, move_fields=TICKER_MOVES, direction_fields=DIRECTION, clock_fields=CLOCK_MOVES,
                  monotonic_fields=("confirmation_pct", "signed_four"), strength_probes=(), direction_model=None):
    past = ticker.loc[ticker.complete_at.lt(cutoff)]
    earlier_clock = clock.loc[clock.complete_at.lt(cutoff)]
    priced = ticker.loc[ticker.signal_at.ge(cutoff)].copy()
    offered = clock.loc[clock.signal_at.ge(cutoff)].copy()
    moving = past.loc[past.cost_sized_move]
    if past.complete_at.max() >= priced.signal_at.min():
        raise ValueError("The four-way score needs outcomes settled before the first test signal")
    with threadpool_limits(limits=4):
        if direction_model is None:
            magnitudes, directional = fit_action_probabilities(past, move_fields, direction_fields, monotonic_fields)
        else:
            magnitudes = fit_classifier(past, move_fields, "cost_sized_move", sample_weight=weighted_windows(past))
            if magnitudes is None or moving.win_native.nunique() != 2:
                raise ValueError("An alternative direction classifier requires prior outcomes of both classes")
            directional = direction_model.fit(moving[direction_fields], moving.win_native, sample_weight=weighted_windows(moving))
        availability = fit_classifier(earlier_clock, clock_fields, "any_net_win", sample_weight=weighted_windows(earlier_clock))
        if availability is None:
            raise ValueError("The earlier tape does not have both classes for the clock-availability predictor")
        scored_features = priced[direction_fields]
        probabilities = directional.predict_proba(scored_features)[:, 1]
        for column in monotonic_fields:
            stronger = scored_features.assign(**{column: scored_features[column] + .15})
            if (directional.predict_proba(stronger)[:, 1] < probabilities - 1e-12).any():
                raise ValueError(f"Stronger directional evidence reduced the native-direction probability: {column}")
        priced["p_cost_move"] = magnitudes.predict_proba(priced[move_fields])[:, 1]
        offered["p_opportunity"] = availability.predict_proba(offered[clock_fields])[:, 1]
        probe_report = full_score_probes(priced, magnitudes, directional, probabilities, move_fields, direction_fields, strength_probes)
    priced["p_native"] = priced.p_cost_move * probabilities
    priced["p_reverse"] = priced.p_cost_move - priced.p_native
    priced["p_opportunity"] = priced.index.droplevel("origin_key").map(offered.p_opportunity)
    if priced.p_opportunity.isna().any():
        raise ValueError("Every candidate must share its paired clock's availability score")
    past_payoff = {"native": past.net_pct, "reverse": past.long_return.where(past.verdict.eq("SHORT"), past.short_return)}
    payoff_fields = list(dict.fromkeys([*direction_fields, *move_fields]))
    with threadpool_limits(limits=4):
        for action, observed in past_payoff.items():
            gain = payoff_model(past, priced, observed, observed.gt(0), payoff_fields)
            loss = payoff_model(past, priced, -observed, observed.le(0), payoff_fields)
            priced[f"expected_loss_{action}"] = (1 - priced[f"p_{action}"]) * loss
            priced[f"expected_{action}"] = priced[f"p_{action}"] * gain - priced[f"expected_loss_{action}"]
    metadata = {"training_latest_outcome_kst": past.complete_at.max().isoformat(), "training_clocks": len(earlier_clock),
                "training_ticker_candidates": len(past), "moving_training_candidates": len(moving)}
    if probe_report:
        metadata["full_score_strength_probes"] = probe_report
    return priced, offered, metadata


def full_score_probes(rows, magnitudes, directional, conditional, move_fields, direction_fields, probes):
    """Check the two final action scores while varying strength and keeping other inputs fixed."""
    if not probes:
        return {}
    report = {}
    prior_native = rows.p_cost_move.to_numpy() * conditional
    prior_reverse = rows.p_cost_move.to_numpy() - prior_native
    for field, increment in probes:
        higher = rows[field] + increment
        if field == "agreement":
            higher = higher.clip(upper=1.)
        changed = higher.gt(rows[field]).to_numpy()
        if not changed.any():
            raise ValueError(f"No available increase for the strength probe: {field}")
        rows_up = rows.assign(**{field: higher})
        p_move = magnitudes.predict_proba(rows_up[move_fields])[:, 1]
        p_native = p_move * directional.predict_proba(rows_up[direction_fields])[:, 1]
        p_reverse = p_move - p_native
        native_delta = (p_native - prior_native)[changed]
        reverse_delta = (p_reverse - prior_reverse)[changed]
        report[field] = {"tested_candidates": int(changed.sum()), "native_decreased": int((native_delta < -1e-12).sum()),
                         "native_increased": int((native_delta > 1e-12).sum()), "reverse_increased": int((reverse_delta > 1e-12).sum()),
                         "mean_native_change_pp": float(native_delta.mean() * 100)}
    return report


def payoff_model(training, offered, amounts, conditioned, fields):
    sample = training.loc[conditioned]
    if sample.empty:
        raise ValueError("A payoff model requires prior wins and prior non-wins in both directions")
    observed = amounts.loc[sample.index]
    estimator = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=40.))
    weights = weighted_windows(sample)
    estimator.fit(sample[fields], observed.clip(upper=observed.quantile(.98)), ridge__sample_weight=weights / weights.mean())
    return np.clip(estimator.predict(offered[fields]), 0., None)


def choose_action(scored, *, reverse, rank_by_payoff=False):
    if rank_by_payoff:
        better_reversed = scored.expected_reverse.gt(scored.expected_native)
    else:
        better_reversed = scored.p_reverse.gt(scored.p_native) if reverse else pd.Series(False, index=scored.index)
    chosen = apply_direction(scored, better_reversed)
    chosen["expected_net"] = scored.expected_reverse.where(better_reversed, scored.expected_native)
    chosen["net_pct"] = chosen.long_return.where(chosen.verdict.eq("LONG"), chosen.short_return)
    field = "expected_net" if rank_by_payoff else "probability"
    ranked = chosen.sort_values([field, "ticker"], ascending=[False, True]).droplevel("origin_key")
    return ranked.loc[~ranked.index.duplicated()].sort_index()


def apply_direction(rows, reverse):
    return rows.assign(probability=rows.p_reverse.where(reverse, rows.p_native),
                       verdict=rows.verdict.where(~reverse, rows.verdict.map({"LONG": "SHORT", "SHORT": "LONG"})),
                       reversed=reverse)


def gate(rows, minimum_probability, minimum_opportunity):
    return rows.loc[rows.probability.ge(minimum_probability) & rows.p_opportunity.ge(minimum_opportunity)]


def learn_gate(scored, opportunity_floors, probability_floors=PROBABILITY_FLOORS):
    accepted = []
    for probability in probability_floors:
        for opportunity in opportunity_floors:
            signals = gate(scored, probability, opportunity)
            if len(signals) < MIN_CALIBRATION or not target_hit(signals.net_pct):
                continue
            info = EXECUTION.report_sample(signals)
            if info["holdout_55_profit_and_omissions"]:
                worst = min(s["one_position"]["sum_net_pct"] for s in info["omit_signal_month"].values())
                accepted.append({"minimum_probability": probability, "minimum_opportunity": opportunity,
                                 "slots_in_calibration": info["one_position"]["n"], "worst_omission_net_pct": worst})
    return max(accepted, key=lambda item: (item["worst_omission_net_pct"], item["slots_in_calibration"]), default=None)


def use_gate(scored, policy):
    return gate(scored, policy["minimum_probability"], policy["minimum_opportunity"]) if policy else scored.iloc[:0]


def validate_region_cuts(past, future, probability_floors=PROBABILITY_FLOORS):
    plans, accepted = {}, []
    for (state, side), rows in future.groupby(["market_regime", "verdict"]):
        history = past.loc[past.market_regime.eq(state) & past.verdict.eq(side)]
        fitted = learn_gate(history, OPPORTUNITY_FLOORS, probability_floors)
        plans[f"{state}/{side}"] = fitted
        accepted.append(use_gate(rows, fitted))
    return plans, pd.concat(accepted) if accepted else future.iloc[:0]


def reliability(rows):
    outcome = rows.any_net_win
    return {"n": len(rows), "real_cost_sized_clock_pct": float(100 * outcome.mean()),
            "brier": float((rows.p_opportunity - outcome).pow(2).mean()),
            "score_order": score_win_order(rows.assign(net_pct=outcome.astype(int) * 2 - 1), "p_opportunity",
                                           ("market_regime",))}


def policy_summary(rows):
    report = EXECUTION.report_sample(rows)
    net = EXECUTION.DISJOINT(rows).net_pct
    report["mean_net_per_win_pct"] = float(net.loc[net.gt(0)].mean()) if net.gt(0).any() else None
    report["mean_net_per_loss_pct"] = float(net.loc[net.lt(0)].mean()) if net.lt(0).any() else None
    return report


def experiment(selected, start, holdout):
    quoted, coverage = two.load_paths(selected, fourth_minute=True)
    ticker, clock = pair_features(quoted)
    scored, clock_score, training = fit_and_score(ticker, clock, start)
    native = choose_action(scored, reverse=False)
    free = choose_action(scored, reverse=True)
    economic = choose_action(scored, reverse=True, rank_by_payoff=True)
    earlier = free.loc[free.complete_at.lt(holdout)]
    later = free.loc[free.signal_at.ge(holdout)]
    economic_past = economic.loc[earlier.index]
    economic_later = economic.loc[later.index]
    native_holdout = native.loc[later.index]
    chosen_clocks = EXECUTION.DISJOINT(native_holdout).index
    same_slots = {"native": observed_target(native_holdout.loc[chosen_clocks].net_pct),
                  "four_actions": observed_target(later.loc[chosen_clocks].net_pct),
                  "expected_payoff_actions": observed_target(economic_later.loc[chosen_clocks].net_pct),
                  "reversals": int(later.loc[chosen_clocks].reversed.sum())}
    base_cut = learn_gate(earlier, (0.,))
    joint_cut = learn_gate(earlier, OPPORTUNITY_FLOORS)
    region_cuts, regional = validate_region_cuts(earlier, later)
    economic_cut = learn_gate(economic_past.loc[economic_past.expected_net.gt(0)], OPPORTUNITY_FLOORS)
    policies = {"native_55": gate(native_holdout, TARGET, 0.), "four_actions_55": gate(later, TARGET, 0.),
                "four_actions_55_with_opportunity_65": gate(later, TARGET, .65),
                "frozen_score_cut": use_gate(later, base_cut), "frozen_joint_gate": use_gate(later, joint_cut),
                "frozen_regime_direction_gate": regional,
                "four_actions_55_with_positive_payoff": gate(later.loc[later.expected_net.gt(0)], TARGET, 0.),
                "payoff_rank_55": gate(economic_later.loc[economic_later.expected_net.gt(0)], TARGET, 0.),
                "frozen_payoff_rank_gate": use_gate(economic_later.loc[economic_later.expected_net.gt(0)], economic_cut)}
    return {"quote_coverage": coverage, **training, "paired_holdout_clocks": len(later), "same_slots": same_slots,
            "availability_readback": reliability(clock_score.loc[clock_score.signal_at.ge(holdout)]),
            "score_order": score_win_order(later, "probability", ("block_start", "market_regime", "verdict")),
            "thresholds_frozen_from_prior_half": {"score_only": base_cut, "joint": joint_cut, "regimes": region_cuts, "payoff_rank": economic_cut},
            "policies": {name: policy_summary(rows) for name, rows in policies.items()}}


def main():
    current, _ = two.modern_clocks()
    modern = experiment(current, two.movement.CALIBRATION, two.movement.HOLDOUT)
    older, _ = two.earlier_clocks()
    earlier = experiment(older, two.vintage.TRAINING_END, two.vintage.HOLDOUT)
    results = {"2024": earlier, "2026": modern}
    write_json(OUTPUT, {"stage": "paired_cost_availability_before_direction_selection", "results": results,
                        "fee_per_side": two.movement.archive.FEE, "slippage_per_side": two.movement.archive.SLIP,
                        "entry_delay_minutes": two.cohort.PRIMARY_DELAY, "hold_minutes": two.movement.minute.HOLD_MINUTES,
                        "protocol": ("Use the highest-ranking long and short origin at the same signal clock with both price windows complete. "
                                     "Only the first four completed candles may inform the five-minute open entry. Forecast a cost-sized move "
                                     "per ticker and a separate opportunity probability that either ticker will move enough. Predict native "
                                     "direction conditional on a cost-sized move with a directional monotonic constraint, then compare all "
                                     "four ticker-direction combinations. A payoff variant also learns the typical size of positive and "
                                     "negative outcomes separately, then ranks expected net return. Fit models in the prior year's first half and freeze thresholds "
                                     "on its second half. Exposure before thresholding is compared at common capital slots; causal trading "
                                     "policies may abstain. Effects on other clocks are outside this matched sample.")})
    for year, data in results.items():
        print(year, data["paired_holdout_clocks"], {name: (v["one_position"]["n"], v["one_position"]["wins"], round(v["one_position"]["sum_net_pct"], 2))
                                                for name, v in data["policies"].items()}, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
