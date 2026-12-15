"""Train same-contract direction corrections on previously selected paper entries."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_return_tail_veto as tail
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import read_json, write_json


OUT = tail.OUT.with_stem("score_entry_binance_candle_funded_selected_direction")
METHODS = ("score_calibration", "price_and_flow")
CUTS = (0., TARGET, .60)
CLOSED_FIELDS = ("r1", "r4", "relative24", "flow4", "location24")


def prepare(entered):
    long = entered.verdict.eq("LONG")
    opposite_score = entered.calibrated_short.where(long, entered.calibrated_long)
    opposite_net = entered.short_net_pct.where(long, entered.long_net_pct)
    opportunity = entered.probability + opposite_score
    if not opportunity.between(TARGET, 1. + 1e-10).all() or (entered.net_pct.gt(0.) & opposite_net.gt(0.)).any():
        raise ValueError("The selected score needs one contract with mutually exclusive funded wins")
    return entered.assign(opposite_score=opposite_score, opposite_net=opposite_net, opportunity=opportunity)


def features(rows, method):
    score_gap = offsets(rows.opposite_score / rows.opportunity).to_numpy()[:, None]
    if method == "score_calibration":
        return score_gap
    direction = np.where(rows.verdict.eq("LONG"), -1., 1.)
    moves = np.tanh(rows[["r1", "r4", "relative24"]].to_numpy() / [2., 4., 10.])
    flow = rows.flow4.to_numpy()
    location = 2. * rows.location24.to_numpy() - 1.
    regime = np.column_stack([rows.market_regime.eq(state) for state in tail.SCORE.STATES])
    signed_evidence = np.column_stack([moves, 3. * flow, location]) * direction[:, None]
    return np.column_stack([score_gap, direction, signed_evidence, moves[:, 1] * flow, regime])


def informative(rows):
    return rows.loc[rows.net_pct.gt(0.) | rows.opposite_net.gt(0.)]


def ready(decisive):
    return decisive.opposite_net.gt(0.).value_counts().reindex([False, True], fill_value=0).min() >= MIN_CALIBRATION


def forecast(known, offered):
    decisive = informative(known)
    if not ready(decisive):
        raise ValueError("Both outcomes of the nominated direction need earlier settled examples")
    target = decisive.opposite_net.gt(0.)
    weight = weighted_windows(decisive)
    with threadpool_limits(limits=1):
        predicted = {}
        for method in METHODS:
            estimator = LogisticRegression(C=.08, max_iter=400)
            estimator.fit(features(decisive, method), target, sample_weight=weight)
            predicted[method] = offered.opportunity * estimator.predict_proba(features(offered, method))[:, 1]
    return offered.assign(**predicted)


def ordering(rows, method):
    reversed_side = rows.verdict.map({"LONG": "SHORT", "SHORT": "LONG"})
    original = rows.assign(raw_score=rows.probability, probability=rows.opportunity - rows[method])
    alternate = rows.assign(raw_score=rows.opposite_score, probability=rows[method], verdict=reversed_side, net_pct=rows.opposite_net)
    return tail.returns.direction_order(pd.concat([original, alternate], ignore_index=True))


def compare(rows, method, floor, direction_order):
    reverse = rows[method].ge(floor) & rows[method].gt(rows.opportunity - rows[method])
    net = rows.opposite_net.where(reverse, rows.net_pct)
    booked = rows.assign(net_pct=net)
    delta = net - rows.net_pct
    omissions = {month.isoformat(): float(delta.loc[rows.block_start.ne(month)].sum()) for month in rows.block_start.unique()}
    won_after = net.gt(0.)
    won_before = rows.net_pct.gt(0.)
    saved, lost = int((~won_before & won_after).sum()), int((won_before & ~won_after).sum())
    large_losses_saved = int(rows.net_pct.le(tail.LOSS).sum() - net.le(tail.LOSS).sum())
    qualified = (saved > lost and large_losses_saved >= 0 and len(omissions) >= 3 and min(omissions.values()) > 0.
                 and tail.returns.STUDY.frontier.robust_at_cost(booked) and direction_order["fixed"]["ordering_supported"])
    return {"paid": tail.FOUR.metric(booked), "reversed": int(reverse.sum()), "loss_to_win": saved, "win_to_loss": lost,
            "large_losses_avoided": large_losses_saved, "same_clock_net_delta_pct": float(delta.sum()),
            "net_delta_omitting_each_month_pct": omissions, "passes_55_profit_and_direction": bool(qualified)}


def evaluate(rows):
    result = {"original_same_clocks": tail.FOUR.metric(rows), "methods": {}}
    for method in METHODS:
        direction = ordering(rows, method)
        result["methods"][method] = {"score_order": direction, "cuts": {str(cut): compare(rows, method, cut, direction) for cut in CUTS}}
    return result


def select_rules(walk):
    forecasts = []
    for month, offered in walk.groupby("block_start"):
        known = tail.AUDIT.recent(walk, month)
        if ready(informative(known)):
            tail.SCORE.fit_receipt(known, month)
            forecasts.append(forecast(known, offered))
    prior = pd.concat(forecasts, ignore_index=True)
    evidence = {state: evaluate(tail.scope(prior, state)) for state in ("all", *tail.SCORE.STATES)}
    rules = {}
    for state, report in evidence.items():
        choices = [(min(trial["net_delta_omitting_each_month_pct"].values()), trial["paid"]["n"], method, cut)
                   for method, arm in report["methods"].items() for cut, trial in arm["cuts"].items()
                   if trial["passes_55_profit_and_direction"]]
        if choices:
            _, _, method, cut = max(choices)
            rules[state] = {"method": method, "cut": cut}
    return evidence, rules


def run():
    source, hashes, fit, earlier, held = tail.priced_books()
    if not all(np.isfinite(rows[list(CLOSED_FIELDS)]).all(axis=None) for rows in (earlier, held)):
        raise ValueError("Every original nomination needs closed price and taker-flow evidence")
    reference = read_json(tail.OUT)
    if reference["sources"] != hashes or reference["fit"] != fit:
        raise ValueError("Use the earlier verified tail study from the same priced archives")
    walk = prepare(tail.prior_picks(earlier))
    prior, rules = select_rules(walk)
    print("Earlier nominated entries", len(walk), "candidate rules", rules, flush=True)
    ceiling = reference["earlier_out_of_time_trials"]["all"]["0.5"]["risk_ceiling"]
    if not np.isclose(ceiling, walk.severe_loss_probability.quantile(.50), rtol=0., atol=1e-12):
        raise ValueError("The original earlier-only tail veto must reproduce its published score cutoff")
    report = {}
    for calendar, group in held.groupby("calendar"):
        entered = tail.entered_positions(tail.ranked_positions(tail.forecast(earlier, group)))
        scored = forecast(walk, prepare(entered))
        report[calendar] = {}
        for state in ("all", *tail.SCORE.STATES):
            rows = tail.scope(scored, state)
            report[calendar][state] = {"all_original_entries": evaluate(rows),
                                       "original_entries_after_tail_veto": evaluate(rows.loc[rows.severe_loss_probability.le(ceiling)])}
    passed = [state for state, rule in rules.items() if all(
        outcome[state]["all_original_entries"]["methods"][rule["method"]]["cuts"][rule["cut"]]["passes_55_profit_and_direction"]
        for outcome in report.values())]
    keys = ("revision", "expanded_revision", *tail.returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": hashes, "fit": fit, "earlier_nominations": len(walk), "earlier_tail_ceiling": ceiling,
                     "earlier_out_of_time_trials": prior, "rules_from_2025": rules,
                     "by_calendar": report, "passes_both_calendars_by_regime": passed})
    print("Selected-direction rules passed both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
