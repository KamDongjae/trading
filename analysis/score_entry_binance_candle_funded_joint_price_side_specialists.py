"""Test separate long and short score distributions on their own sealed nominations."""

from hashlib import sha256

import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_joint_price_and_win as joint
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


RAW = joint.raw
OUT = joint.OUT.with_stem("score_entry_binance_candle_funded_joint_price_side_specialists")
SIDES = ("LONG", "SHORT")
STATES = ("all", *RAW.SCORE.STATES)
METHOD = joint.VARIANTS[1]
FLOORS = {"LONG": (0., .40, .45, .475, .50, *joint.CUTS), "SHORT": joint.CUTS}


def role(rows, side):
    leaders = rows.loc[rows[f"{side.lower()}_leader"]]
    if leaders.signal_at.duplicated().any():
        raise ValueError("Retain only the original leader of the requested side for each clock")
    return leaders


def predict(known, offered):
    output = {}
    for side in SIDES:
        earlier, candidates = (role(rows, side) for rows in (known, offered))
        distribution = joint.fit(earlier, variants=(METHOD,))
        challenger = joint.forecast(distribution, candidates, METHOD)
        native = candidates.assign(verdict=side, probability=candidates[f"p_calibrated_{side.lower()}"],
                                   native=True, net_pct=candidates[f"{side.lower()}_net_pct"])
        output[side] = {"native": native, "specialist": challenger}
    return output


def review(arms, side, state, cut, *, guard=None):
    native, specialist = (arms[name] if state == "all" else arms[name].loc[arms[name].market_regime.eq(state)]
                          for name in ("native", "specialist"))
    admitted = specialist.verdict.eq(side) & specialist.probability.ge(cut)
    if guard is not None:
        admitted &= specialist[guard]
    entered = specialist.loc[admitted]
    same_side_scores = specialist.assign(verdict=side, net_pct=specialist[f"{side.lower()}_net_pct"],
                                         probability=specialist[f"calibrated_{side.lower()}"], native=True)
    result = RAW.FOUR.compare(native, entered, same_side_scores)
    same_count = RAW.FOUR.CHOICE.raw_baseline(native, entered)
    losses = (same_count.net_pct.le(0.).groupby(same_count.block_start).sum()
              - entered.net_pct.le(0.).groupby(entered.block_start).sum())
    omissions = {month.isoformat(): int(losses.drop(month).sum()) for month in losses.index}
    trimmed = RAW.FOUR.metric(entered.drop(entered.net_pct.idxmax())) if len(entered) else result["paid"]
    chosen = specialist.loc[specialist.verdict.eq(side)]
    price = RAW.measure_direction(entered)
    passed = (result["passes_with_same_count_improvement"] and len(omissions) >= 3 and min(omissions.values()) > 0
              and trimmed["meets_55_and_positive_net_in_this_sample"] and price["correct"] >= TARGET * (price["clocks"] - price["flat"]))
    return {"offered_clocks": len(specialist), "side_agrees_clocks": len(chosen),
            "maximum_agreed_score": float(chosen.probability.max()) if len(chosen) else None,
            "funded": result["paid"], "funded_without_best_trade": trimmed, "price_direction": price,
            "same_count_net_delta_pct_points": result["net_delta_at_same_count_pct"],
            "same_count_losses_avoided": result["losses_avoided_at_same_count"],
            "same_count_net_delta_omit_each_month": result["net_delta_by_month_omission"],
            "same_count_losses_avoided_omit_each_month": omissions, "passes": bool(passed)}


def evaluate(panel):
    return {side: {state: {f"{cut:.3f}": review(arms, side, state, cut) for cut in FLOORS[side]} for state in STATES}
            for side, arms in panel.items()}


def run():
    source, hashes, _, earlier, held = RAW.lag.admission.archive.priced_books()
    previous = joint.OUT.read_bytes()
    history, monthly, folds = [], [], []
    for month, offers, _ in RAW.lag.admission.fixed_snapshots(earlier):
        offered = RAW.price_targets(offers)
        if history:
            past = RAW.AUDIT.recent(pd.concat(history, ignore_index=True), month)
            if all(role(past, side).price_sign.value_counts().reindex([-1, 1], fill_value=0).min() >= MIN_CALIBRATION for side in SIDES):
                monthly.append(predict(past, offered))
                folds.append({side: RAW.SCORE.fit_receipt(role(past, side), month) for side in SIDES})
        history.append(offered)
    if not monthly:
        raise ValueError("The direction-specific labels must be available in earlier out-of-time folds")
    walked = {side: {name: pd.concat([fold[side][name] for fold in monthly], ignore_index=True) for name in ("native", "specialist")}
              for side in SIDES}
    prior = evaluate(walked)
    rules = {}
    for side, regimes in prior.items():
        for state, options in regimes.items():
            eligible = [cut for cut, item in options.items() if item["passes"]]
            if eligible:
                rules.setdefault(side, {})[state] = max(eligible, key=lambda cut: (min(options[cut]["same_count_net_delta_omit_each_month"].values()),
                                                                                 options[cut]["funded"]["n"]))
    mark = RAW.SCORE.REPLAY.BEFORE_2026
    known = RAW.AUDIT.recent(pd.concat(history, ignore_index=True), mark)
    origin = earlier.loc[(earlier.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(mark)]
    fits = {side: RAW.SCORE.fit_receipt(role(known, side), mark) for side in SIDES}
    held_clocks = held.drop_duplicates("signal_at").sort_values("timestamp")
    if held_clocks.timestamp.shift(-1).lt(held_clocks.complete_at).any():
        raise ValueError("The test calendars must preserve the verified non-overlapping clocks")
    results = {}
    for calendar, offers in held.groupby("calendar"):
        panel = predict(known, RAW.price_targets(RAW.lag.admission.snapshot(origin, offers)))
        group = results[calendar] = evaluate(panel)
        print(calendar, {side: {cut: (row["funded"]["wins"], row["funded"]["n"], row["funded"]["sum_net_pct"])
                                for cut, row in group[side]["all"].items() if float(cut) <= TARGET} for side in SIDES}, flush=True)
    passed = {side: [state for state, cut in selected.items() if all(groups[side][state][cut]["passes"] for groups in results.values())]
              for side, selected in rules.items()}
    compact = {calendar: {side: {state: {key: {**{name: item["funded"][name] for name in ("n", "wins", "win_pct", "sum_net_pct")},
                                               "maximum_agreed_score": item["maximum_agreed_score"], "passes": item["passes"]}
                                         for key, item in options.items() if key == f"{TARGET:.3f}" or key == rules.get(side, {}).get(state)
                                         or (side == "LONG" and key in ("0.000", "0.450", "0.500"))}
                                  for state, options in scopes.items()} for side, scopes in group.items()} for calendar, group in results.items()}
    write_json(OUT, {"status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        **{key: source[key] for key in ("revision", "expanded_revision", *RAW.lag.RETURNS.PRIOR.paper.COSTS)},
        "score_floor": TARGET, "sources": {**hashes, "joint_price_and_win_sha256": sha256(previous).hexdigest()},
        "scope": "Each side learns only its earlier exact native-leader outcomes and can only admit its own price direction. "
                 "The two sides are compared separately on the two existing exact-price 2026 calendars. Lower long score floors "
                 "are diagnostics with the same realized 55 percent win requirement.", "folds": folds, "fit_by_side": fits,
        "tested_score_floors": FLOORS,
        "rules_from_2025": rules, "prior_tests": prior, "by_calendar": results,
        "policy_admissions_by_calendar": compact, "passes_both_calendars_by_regime": passed})
    print("Earlier rules", rules, "repeatable in both original calendars", passed, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
