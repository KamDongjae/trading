"""Compare closed-market pressure and volatility gates on separate directional scores."""

from hashlib import sha256
import json

import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_joint_price_side_specialists as specialists
import score_entry_binance_candle_funded_market_pressure_phases as pressure
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


RAW = specialists.RAW
OUT = specialists.OUT.with_stem("score_entry_binance_candle_funded_side_pressure_and_volatility")
FLOORS = {"LONG": (.40, .45), "SHORT": (TARGET,)}
GUARDS = ("minimum_atr_for_cost", "middle_atr", "confirmed_trend", "reversal_pressure", "pressure_with_middle_atr")


def round_trip_hurdles(fee, slip):
    ratio = (1. + fee) / (1. - fee) * (1. + slip) / (1. - slip)
    return {"LONG": 100. * (ratio - 1.), "SHORT": 100. * (1. - 1. / ratio)}


def atr_bounds(rows):
    pooled = rows.atr_pct.quantile([.25, .75]).tolist()
    return {state: group.atr_pct.quantile([.25, .75]).tolist() if len(group) >= MIN_CALIBRATION else pooled
            for state, group in rows.groupby("market_regime")} | {"pooled": pooled}


def add_guards(scored, known, side, market, minimum_move):
    phase = pressure.closed_pressure(scored.assign(verdict=side), market).pressure_phase
    limits = atr_bounds(specialists.role(known, side))
    pairs = pd.DataFrame([limits.get(state, limits["pooled"]) for state in scored.market_regime],
                         columns=["lower", "upper"], index=scored.index)
    central = scored.atr_pct.between(pairs.lower, pairs.upper)
    return scored.assign(closed_market_pressure=phase,
        minimum_atr_for_cost=(2. * scored.atr_pct).ge(minimum_move), middle_atr=central,
        confirmed_trend=phase.eq("trend_confirmed"), reversal_pressure=phase.eq("reversal_pressure"),
        pressure_with_middle_atr=central & phase.isin(("trend_confirmed", "reversal_pressure")))


def predict(known, offered, market, hurdles):
    panel = specialists.predict(known, offered)
    for side, arms in panel.items():
        arms["specialist"] = add_guards(arms["specialist"], known, side, market, hurdles[side])
    return panel


def evaluate_policy(arms, side, state, cut, guard):
    evidence = specialists.review(arms, side, state, cut, guard=guard)
    ranked = arms["specialist"]
    if state != "all":
        ranked = ranked.loc[ranked.market_regime.eq(state)]
    eligible = ranked.loc[ranked.verdict.eq(side) & ranked.probability.ge(cut)]
    chosen = eligible if guard is None else eligible.loc[eligible[guard]]
    same_count = RAW.FOUR.CHOICE.raw_baseline(eligible, chosen)
    net = chosen.groupby("block_start").net_pct.sum() - same_count.groupby("block_start").net_pct.sum()
    losses = (same_count.net_pct.le(0.).groupby(same_count.block_start).sum()
              - chosen.net_pct.le(0.).groupby(chosen.block_start).sum())
    omit_net = {month.isoformat(): float(net.drop(month).sum()) for month in net.index}
    omit_losses = {month.isoformat(): int(losses.drop(month).sum()) for month in losses.index}
    complete_price = len(eligible.loc[eligible.closed_market_pressure.ne("unknown")])
    return {**evidence, "unfiltered_admissions": len(eligible), "admissions_with_closed_pressure": complete_price,
            "same_count_delta_vs_unguarded_pct_points": float(net.sum()), "same_count_losses_avoided_vs_unguarded": int(losses.sum()),
            "same_count_delta_omit_each_month_vs_unguarded_pct_points": omit_net,
            "same_count_losses_avoided_omit_each_month_vs_unguarded": omit_losses,
            "passes": bool(guard and evidence["passes"] and len(omit_net) >= 3 and min(omit_net.values()) > 0.
                           and min(omit_losses.values()) > 0)}


def compare(panel):
    return {side: {state: {f"{cut:.3f}/{guard or 'no_guard'}": evaluate_policy(arms, side, state, cut, guard)
                           for cut in FLOORS[side] for guard in (None, *GUARDS)}
                   for state in specialists.STATES} for side, arms in panel.items()}


def run():
    source, hashes, _, earlier, held = RAW.lag.admission.archive.priced_books()
    registered = specialists.OUT.read_bytes()
    previous = json.loads(registered)
    market = pressure.phases.market_history(kst_now(), start=pd.Timestamp("2024-12-28"))
    hurdles = round_trip_hurdles(source["fee_per_side"], source["slippage_per_side"])
    history, monthly = [], []
    for month, offers, _ in RAW.lag.admission.fixed_snapshots(earlier):
        offered = RAW.price_targets(offers)
        if history:
            known = RAW.AUDIT.recent(pd.concat(history, ignore_index=True), month)
            if all(specialists.role(known, side).price_sign.value_counts().reindex([-1, 1], fill_value=0).min() >= MIN_CALIBRATION
                   for side in specialists.SIDES):
                monthly.append(predict(known, offered, market, hurdles))
        history.append(offered)
    if not monthly:
        raise ValueError("Market and volatility gates need earlier out-of-time score observations")
    walked = {side: {name: pd.concat([fold[side][name] for fold in monthly], ignore_index=True) for name in ("native", "specialist")}
              for side in specialists.SIDES}
    prior, rules = compare(walked), {}
    for side, regimes in prior.items():
        for state, options in regimes.items():
            eligible = [key for key, item in options.items() if item["passes"]]
            if eligible:
                rules.setdefault(side, {})[state] = max(eligible, key=lambda key: (min(options[key]["same_count_delta_omit_each_month_vs_unguarded_pct_points"].values()),
                                                                                 options[key]["funded"]["n"]))
    print("Earlier funded gate rules", rules, flush=True)
    mark = RAW.SCORE.REPLAY.BEFORE_2026
    known = RAW.AUDIT.recent(pd.concat(history, ignore_index=True), mark)
    origin = earlier.loc[(earlier.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(mark)]
    clocks = held.drop_duplicates("signal_at").sort_values("timestamp")
    if clocks.timestamp.shift(-1).lt(clocks.complete_at).any():
        raise ValueError("The two held calendars must keep their original non-overlapping windows")
    result = {}
    for calendar, offers in held.groupby("calendar"):
        panel = predict(known, RAW.price_targets(RAW.lag.admission.snapshot(origin, offers)), market, hurdles)
        measured = result[calendar] = compare(panel)
        for side, states in measured.items():
            for state, options in states.items():
                for cut in FLOORS[side]:
                    name = f"{cut:.3f}"
                    actual = options[f"{name}/no_guard"]["funded"]
                    expected = previous["by_calendar"][calendar][side][state][name]["funded"]
                    if any(abs(actual[key] - expected[key]) > 1.e-9 for key in ("n", "wins", "sum_net_pct")):
                        raise ValueError("Each unchanged score floor must reproduce the original side specialist payment")
        print(calendar, {key: (row["funded"]["n"], row["funded"]["wins"], row["funded"]["sum_net_pct"])
                         for key, row in measured["LONG"]["all"].items()}, flush=True)
    qualified = {side: [state for state, key in selected.items() if all(cohort[side][state][key]["passes"] for cohort in result.values())]
                 for side, selected in rules.items()}
    compact = {calendar: {side: {state: {key: {**{field: item["funded"][field] for field in ("n", "wins", "win_pct", "sum_net_pct")},
                                               "same_count_delta_vs_unguarded_pct_points": item["same_count_delta_vs_unguarded_pct_points"],
                                               "passes": item["passes"]}
                                         for key, item in options.items() if key.startswith("0.450/") or key.startswith("0.550/")
                                         or key == rules.get(side, {}).get(state)}
                                for state, options in states.items()} for side, states in group.items()} for calendar, group in result.items()}
    write_json(OUT, {"status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        **{key: source[key] for key in ("revision", "expanded_revision", *RAW.lag.RETURNS.PRIOR.paper.COSTS)},
        "score_floor": TARGET, "sources": {**hashes, "side_specialist_report_sha256": sha256(registered).hexdigest()},
        "scope": "Reuse the original matched contracts, four-hour windows and all paid costs. Use only closed market pressure. "
                 "Market-specific ATR bounds use earlier native nominations and chosen gates are frozen before both reused 2026 calendars.",
        "round_trip_price_hurdles_pct_before_funding": hurdles, "rules_from_2025": rules,
        "prior_tests": prior, "by_calendar": result, "policy_admissions_by_calendar": compact, "passes_both_calendars_by_regime": qualified})
    print("Gates repeatable in both calendars", qualified, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
