"""Separate movement that pays costs from long/short direction on the fixed minute candle tape."""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cost_movement as cost
import score_entry_binance_candle_long_minute_coverage as coverage
import score_entry_binance_marginal_confirmation as confirmation
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from score_entry_opportunity_audit import fit_classifier
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


minute = coverage.minute
execution = coverage.execution
archive = coverage.archive
OUTPUT = archive.ROOT / "results/score_entry_binance_candle_minute_movement.json"
CALIBRATION = pd.Timestamp("2025-07-01")
HOLDOUT = coverage.HOLDOUT
MOVE_LIMITS = (.50, .55, .60, .65, .70, .75)
DIRECTION_LIMITS = (.50, .55, .60, .65, .70)
REGIMES = list(coverage.QUANTILES)
STATE_FEATURES = [f"state_{state}" for state in REGIMES]
MOVEMENT_BASE = ["atr_pct", "volume_ratio", *STATE_FEATURES]
MOVEMENT_FEATURES = [*MOVEMENT_BASE, "signal_strength", "abs_market_strength", "abs_relative4", "first_two_minute_abs_pct", "btc_two_minute_abs_pct"]
DIRECTION_FEATURES = ["agreement", "signal_strength", "breakout", "turn", "previous_relative", "relative4", "market_strength",
                      "ema_breadth", "confirmation_pct", "relative_confirmation_pct", "worst_minute_pct", *STATE_FEATURES]
PAYOFF_FEATURES = list(dict.fromkeys([*DIRECTION_FEATURES, *MOVEMENT_FEATURES]))
PAYOFF_FLOORS = (-.5, -.25, 0., .25, .5)


def assemble(candidates, frames, keys):
    prices, no_prices = minute.price_delays(candidates, frames, keys)
    early, no_features = confirmation.observe(candidates, prices[0], frames)
    return label_minutes(candidates.loc[early.index].join(early, validate="one_to_one"), prices), no_prices, no_features


def label_minutes(candidates, prices):
    rows = coverage.reprice(candidates, prices, coverage.PRIMARY_DELAY)
    endpoints = pd.DataFrame([prices[coverage.PRIMARY_DELAY][key] for key in rows.index], index=rows.index, columns=["entry", "exit"])
    gross, long_net = archive.entry_returns(rows.verdict, endpoints.entry, endpoints.exit)
    _, short_net = archive.entry_returns(pd.Series("SHORT", index=rows.index), endpoints.entry, endpoints.exit)
    labels = cost.movement_labels(rows.assign(gross_pct=gross, net_pct=long_net, long_net_pct=long_net, short_net_pct=short_net), cost.quote_hurdles())
    if not (labels.cost_sized_move == (long_net.gt(0) | short_net.gt(0))).all() or (long_net.gt(0) & short_net.gt(0)).any():
        raise ValueError("The independently applied long and short costs disagree with the movement label")
    return movement_inputs(labels).assign(long_wins=long_net.gt(0))


def movement_inputs(rows):
    return rows.assign(first_two_minute_abs_pct=rows.confirmation_pct.abs(),
                       btc_two_minute_abs_pct=(rows.confirmation_pct - rows.relative_confirmation_pct).abs(),
                       abs_market_strength=rows.market_strength.abs(), abs_relative4=rows.relative4.abs())


def fit_models(training):
    weights = weighted_windows(training)
    moving = training.loc[training.cost_sized_move]
    specs = {
        "atr_movement": (training, MOVEMENT_BASE, "cost_sized_move"),
        "movement_probability": (training, MOVEMENT_FEATURES, "cost_sized_move"),
        "long_given_movement": (moving, DIRECTION_FEATURES, "long_wins"),
    }
    models = {}
    for field, (sample, cols, label) in specs.items():
        fit = fit_classifier(sample, cols, label, sample_weight=weights)
        if fit is None:
            raise ValueError(f"Insufficient earlier labeled examples to learn {field}")
        models[field] = fit
    return models


def score_direction(models, validation):
    specs = {"atr_movement": MOVEMENT_BASE, "movement_probability": MOVEMENT_FEATURES, "long_given_movement": DIRECTION_FEATURES}
    forecasts = {field: models[field].predict_proba(validation[cols])[:, 1] for field, cols in specs.items() if field in models}
    result = validation.assign(**forecasts)
    result["long_probability"] = result.movement_probability * result.long_given_movement
    result["short_probability"] = result.movement_probability * (1 - result.long_given_movement)
    is_long = result.long_probability.ge(result.short_probability)
    return result.assign(verdict=is_long.map({True: "LONG", False: "SHORT"}), probability=result[["long_probability", "short_probability"]].max(axis=1),
                         direction_confidence=result.long_given_movement.where(is_long, 1 - result.long_given_movement))


def forecast(training, validation):
    weights = weighted_windows(training)
    result = score_direction(fit_models(training), validation)
    for side in ("long", "short"):
        observed = training[f"{side}_net_pct"]
        lo, hi = observed.quantile([.01, .99])
        payoff = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler(), Ridge(alpha=30.))
        payoff.fit(training[PAYOFF_FEATURES], observed.clip(lo, hi), ridge__sample_weight=weights / weights.mean())
        result[f"expected_{side}_net_pct"] = payoff.predict(validation[PAYOFF_FEATURES])
    is_long = result.verdict.eq("LONG")
    return result.assign(net_pct=result.long_net_pct.where(is_long, result.short_net_pct),
                         expected_net_pct=result.expected_long_net_pct.where(is_long, result.expected_short_net_pct))


def gate(rows, move_floor, side_floor):
    return rows.loc[rows.movement_probability.ge(move_floor) & rows.direction_confidence.ge(side_floor)]


def training_rule(rows):
    candidates = []
    for move, side in product(MOVE_LIMITS, DIRECTION_LIMITS):
        picked = gate(rows, move, side)
        if len(picked) < MIN_CALIBRATION or picked.block_start.nunique() < 2:
            continue
        one = execution.DISJOINT(picked)
        if len(one) < MIN_CALIBRATION:
            continue
        qualified = bool(target_hit(picked.net_pct) and target_hit(one.net_pct))
        omissions = []
        if qualified:
            for month in picked.block_start.unique():
                only = picked.loc[picked.block_start.ne(month)]
                slotted = execution.DISJOINT(only)
                if not (target_hit(only.net_pct) and target_hit(slotted.net_pct)):
                    qualified = False
                    break
                omissions.append(float(slotted.net_pct.sum()))
        candidates.append({"minimum_movement_probability": move, "minimum_direction_confidence": side,
                           "qualifies": qualified, "slot": observed_target(one.net_pct),
                           "minimum_slot_net_leaving_a_month_pct": min(omissions) if qualified else None})
    robust = max((item for item in candidates if item["qualifies"]), default=None,
                 key=lambda item: (item["minimum_slot_net_leaving_a_month_pct"], item["slot"]["n"]))
    exploratory = max(candidates, default=None, key=lambda item: item["slot"]["sum_net_pct"])
    return robust, exploratory


def apply_rule(rows, rule):
    if rule is None:
        return rows.iloc[:0]
    return gate(rows, rule["minimum_movement_probability"], rule["minimum_direction_confidence"])


def same_clock_comparison(rows):
    one = execution.DISJOINT(rows)
    proof = execution.report_sample(rows)
    return {**{key: proof[key] for key in ("all", "one_position", "omit_signal_month", "holdout_55_profit_and_omissions")},
            "selected_directions_at_same_slots": {side: int(one.verdict.eq(side).sum()) for side in ("LONG", "SHORT")},
            "all_long_on_identical_slots": observed_target(one.long_net_pct), "all_short_on_identical_slots": observed_target(one.short_net_pct),
            "nonpositive_on_both_sides": int((one.long_net_pct.le(0) & one.short_net_pct.le(0)).sum()),
            "regimes": {state: {"chosen": observed_target(group.net_pct), "long": observed_target(group.long_net_pct),
                                "short": observed_target(group.short_net_pct)}
                        for state in REGIMES for group in [one.loc[one.market_regime.eq(state)]]}}


def payoff_tests(past, future):
    earlier = past.loc[past.probability.ge(TARGET)]
    later = future.loc[future.probability.ge(TARGET)]
    candidates = []
    for floor in PAYOFF_FLOORS:
        scoped = earlier.loc[earlier.expected_net_pct.gt(floor)]
        profile = execution.report_sample(scoped)
        candidates.append({"minimum_expected_net_pct": floor, "one_position": profile["one_position"],
                           "qualified_2025H2": profile["holdout_55_profit_and_omissions"]})
    best = max((item for item in candidates if item["qualified_2025H2"]), default=None,
               key=lambda item: item["one_position"]["sum_net_pct"])
    frozen = later.loc[later.expected_net_pct.gt(best["minimum_expected_net_pct"])] if best is not None else later.iloc[:0]
    return {"calibration_2025H2": candidates, "selected_using_2025H2_only": best,
            "fixed_positive_payoff_2026": same_clock_comparison(later.loc[later.expected_net_pct.gt(0)]),
            "frozen_payoff_from_2025H2_2026": same_clock_comparison(frozen)}


def monthly_replay(scored, future):
    periods = future.signal_at.dt.to_period("M").dt.start_time
    parts, timeline = [], []
    for started, offered in future.groupby(periods, sort=True):
        prior = scored.loc[scored.complete_at.lt(started)]
        decisions = {}
        for state, offers in offered.groupby("market_regime", observed=True):
            earlier = prior.loc[prior.market_regime.eq(state)]
            rule, _ = training_rule(earlier)
            if rule is not None:
                decisions[state] = rule
                parts.append(apply_rule(offers, rule))
        timeline.append({"month_kst": started.isoformat(), "latest_finished_kst": prior.complete_at.max().isoformat() if len(prior) else None,
                         "rules": decisions})
    return pd.concat(parts) if parts else future.iloc[:0], timeline


def ordered(rows, good, field):
    labels = rows.assign(net_pct=rows[good].astype(float).mul(2).sub(1))
    return score_win_order(labels, field, ("block_start", "market_regime"))


def ranking(rows):
    movement = ("atr_pct", "atr_movement", "movement_probability", "agreement", "first_two_minute_abs_pct")
    main = {f: ordered(rows, "cost_sized_move", f) for f in movement}
    possible = rows.loc[rows.cost_sized_move]
    return {"movement_ordering": main,
            "movement_brier": {f: float(np.mean((rows[f] - rows.cost_sized_move) ** 2)) for f in ("atr_movement", "movement_probability")},
            "direction_ordering_given_movement": {f: ordered(possible, "long_wins", f) for f in ("agreement", "long_given_movement")},
            "long_win_ordering": {f: ordered(rows, "long_wins", f) for f in ("signal_strength", "agreement", "long_probability")},
            "by_regime": {state: {"samples": len(group), "movement_observed": int(group.cost_sized_move.sum()),
                                  "movement_probability_order": ordered(group, "cost_sized_move", "movement_probability"),
                                  "direction_order_given_movement": ordered(group.loc[group.cost_sized_move], "long_wins", "long_given_movement")}
                          for state in REGIMES for group in [rows.loc[rows.market_regime.eq(state)]]}}


def main():
    candidates, _, revisions, fingerprint = coverage.candidate_book()
    raw, bars, lookups, sources = minute.load_quote_windows(candidates, market_contract=confirmation.MARKET)
    rows, price_gaps, early_gaps = assemble(raw, bars, lookups)
    training = rows.loc[rows.complete_at.lt(CALIBRATION)]
    with threadpool_limits(limits=4):
        scored = forecast(training, rows.loc[rows.signal_at.ge(CALIBRATION)])
    past = scored.loc[scored.complete_at.lt(HOLDOUT)]
    future = scored.loc[scored.signal_at.ge(HOLDOUT)]
    chosen, largest_net = training_rule(past)
    contexts = {}
    for state in REGIMES:
        rule, _ = training_rule(past.loc[past.market_regime.eq(state)])
        contexts[state] = rule
    protected = pd.concat([apply_rule(future.loc[future.market_regime.eq(state)], rule) for state, rule in contexts.items()])
    adaptive, timeline = monthly_replay(scored, future)
    tests = {"no_probability_cut": future, "fixed_55": future.loc[future.probability.ge(TARGET)],
             "frozen_global_from_2025H2": apply_rule(future, chosen), "frozen_regimes_from_2025H2": protected,
             "monthly_regimes": adaptive, "highest_net_2025H2_diagnostic": apply_rule(future, largest_net)}
    write_json(OUTPUT, {"stage": "retrospective_five_minute_cost_sized_movement_and_direction", "revisions": revisions,
                        "clock_book_fingerprint": fingerprint, "candidate_archive_days": sources,
                        "unmatched_price_windows": len(price_gaps), "unavailable_confirmation_windows": len(early_gaps),
                        "count": {"train_2025H1": len(training), "calibration_2025H2": len(past), "holdout_2026": len(future)},
                        "break_even_move_pct": cost.quote_hurdles(), "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP,
                        "entry_delay_minutes": coverage.PRIMARY_DELAY, "hold_minutes": minute.HOLD_MINUTES,
                        "score_diagnostics": {"calibration_2025H2": ranking(past), "holdout_2026": ranking(future)},
                        "rules_from_2025H2": {"global": chosen, "by_regime": contexts, "highest_net_diagnostic": largest_net},
                        "holdout_2026": {key: same_clock_comparison(value) for key, value in tests.items()}, "monthly_decisions": timeline,
                        "payoff_filter_after_fixed_55": payoff_tests(past, future),
                        "protocol": ("Keep the same fixed candle-derived opportunity clocks. Use only the first two closed ticker and BTC "
                                     "minute candles and the signal features already known before the five-minute modeled fill. Fit a probability "
                                     "that either market direction covers costs and a conditional direction probability when that happens, using "
                                     "only 2025 H1 outcomes. Multiply to get separate long and short net-win probabilities. Freeze gates using "
                                     "2025 H2, then test them on 2026. Monthly gate updates use only previously settled outcomes after training. "
                                     "Require 55%, positive net and at least twelve independent positions in calibration, with 55% and profit after "
                                     "leaving out each signal month. Each all-long/all-short counterfactual uses the same clocks and raw quotes "
                                     "with the exact side-specific cost. The payoff model learns on clipped 2025 H1 training returns and is "
                                     "evaluated on full returns. Its filter runs only after the 55 percent cutoff. The highest-net rule is a "
                                     "diagnostic even when it fails calibration.")})
    print("Coverage", len(training), len(past), len(future), "gaps", len(price_gaps), len(early_gaps), flush=True)
    for name, sample in tests.items():
        metric = same_clock_comparison(sample)["one_position"]
        print(name, metric["n"], metric["wins"], round(metric["sum_net_pct"], 2), flush=True)


if __name__ == "__main__":
    main()
