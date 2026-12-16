"""Learn actual four-hour price direction before applying a separate funded-win gate."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_direction_lag as lag
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


CAL, FOUR, AUDIT, SCORE = lag.CAL, lag.FOUR, lag.AUDIT, lag.SCORE
OUT = lag.OUT.with_stem("score_entry_binance_candle_funded_raw_price_direction")
RULE_DIAGNOSTICS = OUT.with_stem(OUT.stem + "_rule_diagnostics")
METHODS = ("price_only", "price_with_lag")
HEADS = ["calibrated_long", "calibrated_short"]
PRICE_INPUTS = {"r1": 2., "r4": 4., "relative24": 10., "btc_r4": 3., "btc_r24": 6.}
COST_INPUTS = {"sd24": 2., "range24": 5., "atr_pct": 3.}
FLAT_TOLERANCE = 1.e-12


def raw_direction(rows):
    move = rows.raw_price_ratio - 1.
    return np.sign(move.where(move.abs().gt(FLAT_TOLERANCE), 0.))


def price_features(rows, with_lag):
    states = [rows.market_regime.eq(state).to_numpy(dtype=float) for state in SCORE.STATES]
    prices = np.tanh(rows[list(PRICE_INPUTS)].to_numpy(dtype=float) / list(PRICE_INPUTS.values()))
    if not with_lag:
        return np.column_stack([*states, prices])
    pressure = np.tanh(rows[list(lag.FIELDS)].to_numpy(dtype=float) / 3.)
    return np.column_stack([*states, prices, pressure])


def cost_features(rows, mode):
    values = rows[list(COST_INPUTS)].to_numpy(dtype=float)
    return np.column_stack([CAL.design(rows, mode), np.log1p(values / list(COST_INPUTS.values()))])


def price_targets(rows):
    signed = raw_direction(rows)
    return rows.assign(price_sign=signed)


def cost_anchors(rows):
    return rows.assign(**{name: rows[head] for name, head in zip(CAL.HEADS, HEADS, strict=True)})


def fit(earlier, *, methods=METHODS):
    signed = earlier.loc[earlier.price_sign.ne(0.)]
    label = signed.price_sign.gt(0.)
    support = label.value_counts().reindex([False, True], fill_value=0)
    if support.min() < MIN_CALIBRATION:
        raise ValueError("The actual up and down labels each need enough earlier four-hour clocks")
    weights = weighted_windows(signed)
    price = {method: LogisticRegression(C=.10, max_iter=500).fit(price_features(signed, method == "price_with_lag"),
                                                               label, sample_weight=weights)
             for method in methods}
    anchored = cost_anchors(signed)
    # Each branch is trained on the realized price direction, and predicts both funded sides plus neither.
    costs = {sign: CAL.fit_adjustment(anchored.loc[anchored.price_sign.eq(sign)], lag.RETURNS.REGIME_MODE, design_matrix=cost_features)
             for sign in (-1., 1.)}
    flat = earlier.price_sign.eq(0.)
    weights = weighted_windows(earlier)
    flat_rate = float(weights.mul(flat).sum() / weights.sum())
    by_state = pd.DataFrame({"weight": weights, "flat": weights.mul(flat), "state": earlier.market_regime})
    state_totals = by_state.groupby("state")[["weight", "flat"]].sum()
    state_rate = (state_totals.flat + 24. * flat_rate) / (state_totals.weight + 24.)
    flat_paid = (earlier.loc[flat, list(CAL.PAYOFFS)].gt(0.).mul(weights.loc[flat], axis=0).sum() / weights.loc[flat].sum()).fillna(0.)
    return price, costs, flat_rate, state_rate, flat_paid.to_numpy()


def forecast(fitted, offered, method, *, price_design=price_features):
    models, cost_models, flat_rate, state_rate, flat_paid = fitted
    anchored = cost_anchors(offered)
    branches = {sign: CAL.apply_adjustment(anchored, coeff, lag.RETURNS.REGIME_MODE, design_matrix=cost_features)[HEADS].to_numpy()
                for sign, coeff in cost_models.items()}
    p_flat = offered.market_regime.map(state_rate).fillna(flat_rate).to_numpy()
    with_lag = method == "price_with_lag"
    up_given_move = models[method].predict_proba(price_design(offered, with_lag))[:, 1]
    p_up = (1. - p_flat) * up_given_move
    p_down = (1. - p_flat) * (1. - up_given_move)
    funded = p_up[:, None] * branches[1.] + p_down[:, None] * branches[-1.] + p_flat[:, None] * flat_paid
    return assign_price_forecast(offered, p_up, p_down, p_flat, funded)


def assign_price_forecast(offered, p_up, p_down, p_flat, funded):
    if (not np.isfinite(funded).all() or (funded < 0.).any() or (funded.sum(axis=1) > 1. + 1.e-10).any()):
        raise ValueError("Conditioned funded win probabilities must be a single coherent distribution")
    choose_long = p_up >= p_down
    return offered.assign(verdict=np.where(choose_long, "LONG", "SHORT"), probability=np.where(choose_long, funded[:, 0], funded[:, 1]),
        price_up_probability=p_up, price_down_probability=p_down, price_flat_probability=p_flat,
        raw_direction_confidence=np.maximum(p_up, p_down), calibrated_long=funded[:, 0], calibrated_short=funded[:, 1],
        native=np.where(choose_long, offered.long_leader, offered.short_leader),
        funded_gate_agrees=choose_long == (funded[:, 0] >= funded[:, 1]))


def predict(earlier, offered):
    fitted = fit(earlier)
    output = {"fixed": FOUR.top(CAL.actions(offered), ["probability"])}
    for method in METHODS:
        rows = forecast(fitted, offered, method)
        output[method] = rows.assign(net_pct=rows.long_net_pct.where(rows.verdict.eq("LONG"), rows.short_net_pct))
    return output


def nomination_history(earlier):
    return pd.concat([price_targets(lag.nominate(batch)) for _, batch, _ in lag.admission.fixed_snapshots(earlier)], ignore_index=True)


def measure_direction(book):
    nonflat = book.loc[book.price_sign.ne(0.)].copy()
    right = nonflat.verdict.eq("LONG").eq(nonflat.price_sign.gt(0.))
    return {"clocks": len(book), "flat": len(book) - len(nonflat), "correct": int(right.sum()),
            "gross_price_direction_accuracy_pct": float(100. * right.mean()) if len(nonflat) else None}


def compare(panel, mode, floor):
    reference, proposed = panel["fixed"], panel[mode]
    entered = proposed.loc[proposed.probability.ge(floor)]
    matched = FOUR.compare(reference, entered, proposed)
    incumbent_55 = reference.loc[reference.probability.ge(TARGET)]
    same_clock = proposed.set_index("signal_at").loc[incumbent_55.signal_at].reset_index()
    same_forced = same_clock.merge(incumbent_55[["signal_at", "contract", "verdict", "net_pct"]],
                                   on=FOUR.KEYS, validate="one_to_one", suffixes=("", "_fixed"))
    if len(same_forced) != len(incumbent_55) or len(reference) != len(proposed):
        raise ValueError("The raw-direction test must preserve the original instrument and clock")
    selected_reference = reference.set_index("signal_at").loc[entered.signal_at].reset_index()
    outcome_order = proposed.assign(net_pct=np.where(proposed.price_sign.eq(0.), np.nan,
        np.where(proposed.verdict.eq("LONG").eq(proposed.price_sign.gt(0.)), 1., -1.)))
    order = score_win_order(outcome_order, "raw_direction_confidence", ("market_regime", "verdict"))
    fixed_price, new_price = measure_direction(incumbent_55), measure_direction(same_clock)
    return {**matched, "score_floor": floor, "raw_direction_on_all_nominated": measure_direction(proposed),
            "fixed_direction_on_all_nominated": measure_direction(reference),
            "raw_direction_at_55": measure_direction(entered), "fixed_direction_on_same_admitted_clocks": measure_direction(selected_reference),
            "raw_direction_on_original_55_clocks": new_price, "fixed_direction_at_original_55": fixed_price,
            "raw_direction_strength_order": order, "funded_gate_direction_conflicts_at_55": int((~entered.funded_gate_agrees).sum()),
            "fixed_admitted_clock_net_delta_pct_points": float((same_forced.net_pct - same_forced.net_pct_fixed).sum()),
            "fixed_admitted_clock_losses_avoided": int(same_forced.net_pct_fixed.le(0.).sum()-same_forced.net_pct.le(0.).sum()),
            "different_directions_on_fixed_admitted_clocks": int(same_forced.verdict.ne(same_forced.verdict_fixed).sum()),
            "passes_direction_and_funded_target": bool(matched["passes_with_same_count_improvement"]
                and matched["losses_avoided_at_same_count"] > 0 and new_price["correct"] > fixed_price["correct"]
                and order["win_loss_pairs"] >= MIN_CALIBRATION and order["winning_score_higher_pct"] > 50.)}


def audit_rule(panel, mode, floor, recorded):
    proposed = panel[mode]
    entered = proposed.loc[proposed.probability.ge(floor)]
    measured = compare(panel, mode, floor)
    paid = measured["paid"]
    if any(paid[key] != recorded["paid"][key] for key in ("n", "wins", "sum_net_pct")):
        raise ValueError("A gate diagnostic must reproduce the original admitted payouts")
    monthly = {str(month.date()): FOUR.metric(entered.loc[entered.block_start.ne(month)])
               for month in sorted(entered.block_start.unique())}
    without_winner = FOUR.metric(entered.drop(entered.net_pct.idxmax())) if len(entered) else FOUR.metric(entered)
    before = measured["fixed_direction_at_original_55"]["correct"]
    after = measured["raw_direction_on_original_55_clocks"]["correct"]
    order = measured["raw_direction_strength_order"]
    matched = measured["net_delta_by_month_omission"]
    checks = {"sample_size": len(entered) >= MIN_CALIBRATION,
              "at_least_three_trade_months": len(monthly) >= 3,
              "funded_55_and_positive_net": bool(paid["meets_55_and_positive_net_in_this_sample"]),
              "funded_target_without_best_trade": bool(without_winner["meets_55_and_positive_net_in_this_sample"]),
              "funded_target_without_each_month": bool(monthly and all(item["meets_55_and_positive_net_in_this_sample"] for item in monthly.values())),
              "reliable_funded_score_order": measured["score_order"]["ordering_supported"],
              "same_count_net_improves_without_each_month": len(matched) >= 3 and min(matched.values()) > 0.,
              "fewer_same_count_losses": measured["losses_avoided_at_same_count"] > 0,
              "better_direction_on_original_clocks": after > before,
              "raw_direction_strength_orders_wins": order["win_loss_pairs"] >= MIN_CALIBRATION
                     and order["winning_score_higher_pct"] > 50.}
    if all(checks.values()) != recorded["passes_direction_and_funded_target"]:
        raise ValueError("Gate diagnostics must account for the original acceptance decision")
    return {"passed": all(checks.values()), "failed_checks": [key for key, passed in checks.items() if not passed],
            "funded": paid, "funded_without_best_trade": without_winner, "funded_without_each_month": monthly,
            "same_count_net_delta_without_each_month_pct_points": matched,
            "same_count_losses_avoided": measured["losses_avoided_at_same_count"], "additional_price_directions_correct": after - before}


def diagnose(dataset):
    _, _, _, past, _ = dataset
    raw = OUT.read_bytes()
    decision = json.loads(raw)
    _, earlier, _ = train_walk(past)
    diagnostics = {}
    for state, tests in decision["prior_tests"].items():
        panel = lag.scope(earlier, state)
        diagnostics[state] = {key: audit_rule(panel, key.split("/")[0], report["score_floor"], report)
                              for key, report in tests.items()}
    report = {"status": "earlier_gate_diagnostics", "observed_at_kst": kst_now().isoformat(),
              "funded_replay_sha256": sha256(raw).hexdigest(), "source": OUT.relative_to(lag.ROOT).as_posix(),
              "prior_threshold_tests_by_regime": diagnostics}
    write_json(RULE_DIAGNOSTICS, report)
    return report


def train_walk(earlier, *, predictor=predict):
    history, panels, fits = [], [], []
    for month, batch, return_proof in lag.admission.fixed_snapshots(earlier):
        current = price_targets(lag.nominate(batch))
        if history:
            past = AUDIT.recent(pd.concat(history, ignore_index=True), month)
            sizes = past.price_sign.value_counts()
            if min(sizes.get(1., 0), sizes.get(-1., 0)) >= MIN_CALIBRATION:
                panels.append(predictor(past, current))
                fits.append({"nomination": return_proof, "price_and_funding": SCORE.fit_receipt(past, month),
                             "price_up": int(sizes.get(1., 0)), "price_down": int(sizes.get(-1., 0))})
        history.append(current)
    if not panels:
        raise ValueError("Earlier settled price windows are required to freeze a directional rule")
    return pd.concat(history, ignore_index=True), {name: pd.concat([panel[name] for panel in panels], ignore_index=True)
                                                  for name in panels[0]}, fits


def run(dataset=None):
    source, hashes, upstream, past, held = lag.source_rows() if dataset is None else dataset
    cutoff = SCORE.REPLAY.BEFORE_2026
    history, earlier, folds = train_walk(past)
    eligible = history.loc[(history.complete_at + AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    origin = past.loc[(past.complete_at + AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    rules, seen = {}, {}
    for state in ("all", *SCORE.STATES):
        group = lag.scope(earlier, state)
        options = {f"{name}/{cut:.3f}": compare(group, name, cut) for name in METHODS for cut in lag.CUTS}
        possible = [(min(r["net_delta_by_month_omission"].values()), r["paid"]["n"], key)
                    for key,r in options.items() if r["passes_direction_and_funded_target"]]
        if possible:
            name, cut = max(possible)[2].split("/")
            rules[state] = {"mode": name, "floor": float(cut)}
        seen[state] = options
    results = {}
    for calendar, offers in held.groupby("calendar"):
        current = price_targets(lag.nominate(lag.admission.snapshot(origin, offers)))
        panel = predict(eligible, current)
        regimes = results[calendar] = {}
        for state in ("all", *SCORE.STATES):
            sample = lag.scope(panel, state)
            regimes[state] = {name: compare(sample, name, TARGET) for name in METHODS}
            if state in rules:
                regimes[state]["earlier_rule"] = compare(sample, **rules[state])
        for name in METHODS:
            item = regimes["all"][name]
            print(calendar, name, "raw direction on fixed 55 slots", item["raw_direction_on_original_55_clocks"],
                  "funded", (item["paid"]["n"], item["paid"]["wins"], item["paid"]["sum_net_pct"]), flush=True)
    passed = [state for state in rules if all(book[state]["earlier_rule"]["passes_direction_and_funded_target"] for book in results.values())]
    feature_rows = pd.concat([past, held], ignore_index=True)[["signal_at", "contract", "raw_price_ratio", *lag.FIELDS]]
    evidence = sha256(feature_rows.to_json(orient="split", date_format="iso", double_precision=15).encode()).hexdigest()
    summaries = {cal: {state: {name: {"funded": item["paid"], "price_direction_at_55": item["raw_direction_at_55"],
            "price_direction_on_same_original_55_clocks": item["raw_direction_on_original_55_clocks"],
            "original_price_direction_at_55": item["fixed_direction_at_original_55"],
            "funded_delta_same_count_pct_points": item["net_delta_at_same_count_pct"]}
            for name,item in book.items()} for state,book in regimes.items()} for cal,regimes in results.items()}
    write_json(OUT, {"status": "historical_validation", "observed_at_kst": kst_now().isoformat(), **{
        key: source[key] for key in ("revision", "expanded_revision", *lag.RETURNS.PRIOR.paper.COSTS)},
        "scope": "Previously used disjoint funded 2026 calendars. Outcomes through 2025 only for fit and admission rules. "
                 "Predict the actual 4-hour raw price sign first, then score the selected side's funded win probability.",
        "sources": {**hashes, "price_sign_and_lag_sha256": evidence}, "baseline_fit": upstream, "folds": folds,
        "prior_fit": SCORE.fit_receipt(eligible, cutoff), "rules_from_2025": rules, "prior_tests": seen,
        "by_calendar": results, "policy_admissions_by_calendar": summaries, "passes_both_calendars_by_regime": passed})
    print("Price-direction rules from 2025", rules, "passed both", passed, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
