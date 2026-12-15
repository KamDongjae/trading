"""Calibrate payout opportunity and direction after a contract has been nominated."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_month_robust_ranking as month_rank
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import read_json, write_json


ADMISSION, CAL, SCORE, AUDIT = month_rank.ADMISSION, month_rank.CAL, month_rank.SCORE, month_rank.AUDIT
FOUR = ADMISSION.FOUR
PARENT = "balanced_month_rank"
METHODS = ("opportunity", "direction", "joint")
OUT = month_rank.OUT.with_stem("score_entry_binance_candle_funded_nomination_calibration")


def nominate(actions):
    chosen = FOUR.top(actions, ["probability"]).copy()
    contracts = actions.drop_duplicates(["signal_at", "contract"])
    paid = contracts[["long_net_pct", "short_net_pct"]].gt(0.)
    if paid.all(axis=1).any():
        raise ValueError("The paired direction labels must be mutually exclusive")
    paid_contracts = paid.any(axis=1).groupby(contracts.signal_at).sum()
    ranked = actions.sort_values("probability", ascending=False).drop_duplicates(["signal_at", "contract"])
    second = ranked.loc[ranked.groupby("signal_at").cumcount().eq(1)].set_index("signal_at").probability
    chosen["runner_gap"] = chosen.probability - chosen.signal_at.map(second).fillna(chosen.probability)
    chosen["long_pays"] = chosen.long_net_pct.gt(0.)
    chosen["either_pays"] = chosen.long_pays | chosen.short_net_pct.gt(0.)
    chosen["other_contract_pays"] = chosen.signal_at.map(paid_contracts).gt(chosen.either_pays.astype(int))
    return chosen


def inputs(rows):
    movement = rows.calibrated_long + rows.calibrated_short
    direction = rows.calibrated_long.div(movement.where(movement.gt(0.), 1.)).where(movement.gt(0.), .5)
    states = np.column_stack([rows.market_regime.eq(state) for state in SCORE.STATES])
    local = np.tanh(rows[["r1", "r4", "relative24"]].to_numpy() / [2., 4., 10.])
    atr = np.tanh(rows.atr_pct.to_numpy() / 3.)
    separation = 2. * np.abs(direction - .5)
    opportunity = np.column_stack([np.ones(len(rows)), states, np.abs(local), atr, separation, 4. * rows.runner_gap])
    side = np.column_stack([np.ones(len(rows)), states, local, 3. * rows.flow4, 2. * rows.location24 - 1.])
    return movement, direction, opportunity, side


def fit_offset(base, design, label, weight):
    penalty = np.r_[2., np.full(design.shape[1] - 1, 12.)]

    def objective(parameters):
        logits = base + design @ parameters
        loss = weight @ (np.logaddexp(0., logits) - label * logits) + .5 * (penalty @ parameters**2)
        slope = design.T @ (weight * (expit(logits) - label)) + penalty * parameters
        return loss, slope

    fitted = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not fitted.success:
        raise ValueError(f"Nominated-contract calibration failed: {fitted.message}")
    return fitted.x


def readiness(rows):
    move = rows.either_pays.value_counts().reindex([False, True], fill_value=0)
    sides = rows.loc[rows.either_pays, "long_pays"].value_counts().reindex([False, True], fill_value=0)
    return min(move.min(), sides.min()) >= MIN_CALIBRATION


def forecast(known, offered):
    movement, direction, x, y = inputs(known)
    decisive = known.either_pays.to_numpy()
    weight = weighted_windows(known).to_numpy()
    beta = fit_offset(offsets(movement).to_numpy(), x, decisive.astype(float), weight)
    gamma = fit_offset(offsets(direction.loc[decisive]).to_numpy(), y[decisive],
                       known.loc[decisive, "long_pays"].to_numpy(float), weight[decisive])
    movement, direction, x, y = inputs(offered)
    revised_movement = expit(offsets(movement) + x @ beta)
    revised_direction = expit(offsets(direction) + y @ gamma)
    forecasts = ((revised_movement, direction), (movement, revised_direction), (revised_movement, revised_direction))
    return {method: CAL.actions(offered.assign(calibrated_long=move * long, calibrated_short=move * (1. - long)))
            for method, (move, long) in zip(METHODS, forecasts, strict=True)}


def build_book(actions):
    winners = nominate(actions)
    return winners, {"fixed": CAL.actions(winners), "raw": FOUR.native_control(actions)}


def error_breakdown(ranked, cut):
    accepted = ranked.loc[ranked.probability.ge(cut)]
    won = accepted.net_pct.gt(0.)
    wrong_side = ~won & accepted.either_pays
    wrong_contract = ~accepted.either_pays & accepted.other_contract_pays
    no_paid_side = ~accepted.either_pays & ~accepted.other_contract_pays
    return {"wins": int(won.sum()), "opposite_side_paid": int(wrong_side.sum()),
            "other_contract_only_paid": int(wrong_contract.sum()), "none_of_the_quoted_contracts_paid": int(no_paid_side.sum())}


def compare(books, method, state, cut):
    raw, fixed, offers = (ADMISSION.scope(books[name], state) for name in ("raw", "fixed", method))
    baseline, ranked = (FOUR.top(arm, ["probability"]) for arm in (fixed, offers))
    entered = ranked.loc[ranked.probability.ge(cut)]
    matched = FOUR.compare(baseline, entered, ranked)
    raw_match = FOUR.compare(raw, entered, ranked)
    scores = ADMISSION.returns.direction_order(offers)
    base = ADMISSION.returns.direction_order(fixed)["fixed"]["score_order_pct"]
    direction = scores["fixed"]["score_order_pct"]
    raw_direction = scores["raw"]["score_order_pct"]
    changed = ranked.set_index("signal_at").verdict.ne(baseline.set_index("signal_at").verdict)
    passes = (matched["passes_with_same_count_improvement"] and raw_match["passes_with_same_count_improvement"]
              and scores["fixed"]["ordering_supported"] and all(value is not None for value in (direction, base, raw_direction))
              and direction > max(base, raw_direction))
    return {"cut": cut, "paid": matched["paid"], "equal_count_vs_parent": matched, "equal_count_vs_raw": raw_match,
            "direction_order": scores, "parent_direction_order_pct": base, "nominated_directions_changed": int(changed.sum()),
            "entry_outcomes": error_breakdown(ranked, cut), "passes_55_profit_and_direction_order": bool(passes)}


def choose_rules(predictions, methods=METHODS):
    rules = {}
    for state in SCORE.STATES:
        qualified = []
        for method in methods:
            for cut in CAL.contract.pair.CUTS:
                check = compare(predictions, method, state, cut)
                if check["passes_55_profit_and_direction_order"]:
                    floor = min(*check["equal_count_vs_parent"]["net_delta_by_month_omission"].values(),
                                *check["equal_count_vs_raw"]["net_delta_by_month_omission"].values())
                    qualified.append((floor, check["paid"]["n"], -cut, method))
        if qualified:
            _, _, neg_cut, method = max(qualified)
            rules[state] = {"method": method, "cut": -neg_cut}
    return rules


def prior_replay(actions):
    chosen = nominate(actions)
    parts, receipts = [], {}
    for month, current in actions.groupby("block_start", sort=True):
        known = AUDIT.recent(chosen, month)
        if readiness(known):
            offered, reference = build_book(current)
            parts.append({**reference, **forecast(known, offered)})
            receipts[month.isoformat()] = SCORE.fit_receipt(known, month)
    if not parts:
        raise ValueError("Nominated-contract calibration requires out-of-time prior forecasts")
    return chosen, {name: pd.concat([book[name] for book in parts], ignore_index=True) for name in parts[0]}, receipts


def run():
    source, hashes, upstream, earlier, held = ADMISSION.archive.priced_books()
    windows = held[["calendar", "signal_at", "timestamp", "complete_at"]].drop_duplicates().sort_values("timestamp")
    if windows.timestamp.shift(-1).lt(windows.complete_at).any():
        raise ValueError("The verification calendars must use separate four-hour windows")
    previous = read_json(month_rank.OUT)
    if hashes != previous["sources"]:
        raise ValueError("The parent score must use the same funding and price receipts")
    with threadpool_limits(limits=1):
        training, prior, base_folds = month_rank.prior_forecasts(earlier)
        known, replay, folds = prior_replay(prior[PARENT])
        boundary = SCORE.REPLAY.BEFORE_2026
        fit = SCORE.fit_receipt(known, boundary)
        rules = choose_rules(replay)
        print("Pre-2026 nomination rules", rules, flush=True)
        coefficients, _ = month_rank.fit(training)
        results = {}
        for calendar, group in held.groupby("calendar"):
            parent = CAL.actions(ADMISSION.apply_recalibration(ADMISSION.snapshot(earlier, group), coefficients[PARENT]))
            offered, reference = build_book(parent)
            books = {**reference, **forecast(known, offered)}
            result = {state: {method: compare(books, method, state, TARGET) for method in ("fixed", *METHODS)}
                      for state in ("all", *SCORE.STATES)}
            expected = previous["by_calendar"][calendar]["all"][PARENT]["paid"]
            actual = result["all"]["fixed"]["paid"]
            if not all(np.isclose(actual[key], expected[key], atol=1.e-10, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
                raise ValueError("The unmodified nomination baseline must reproduce the earlier report")
            for state, rule in rules.items():
                result[state]["prior_rule"] = compare(books, state=state, **rule)
            results[calendar] = result
            print(calendar, {method: result["all"][method]["entry_outcomes"] for method in ("fixed", *METHODS)}, flush=True)
    passed = [state for state in rules if all(book[state]["prior_rule"]["passes_55_profit_and_direction_order"]
                                               for book in results.values())]
    keys = ("revision", "expanded_revision", *ADMISSION.returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": hashes, "upstream_fit": upstream, "nomination_fit": fit, "base_folds": base_folds,
                     "nomination_folds": folds, "rules_from_2025": rules, "by_calendar": results,
                     "passes_both_calendars_by_regime": passed})
    print("Nomination rules passing both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
