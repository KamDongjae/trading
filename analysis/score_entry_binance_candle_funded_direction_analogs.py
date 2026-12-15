"""Test past market analogs as a correction for exact four-hour direction losses."""

from decimal import Decimal
from math import ceil

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_admission_recalibration as admission
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


RETURNS, ARCHIVE = admission.returns, admission.archive
CAL, FOUR, AUDIT, SCORE = admission.CAL, admission.FOUR, admission.AUDIT, admission.SCORE
OUT = RETURNS.OUT.with_stem("score_entry_binance_candle_funded_direction_analogs")
METHODS = ("direction_only", "direction_and_cost_coverage")
NEIGHBORS = 48
PRIOR_CLOCKS = 16.
DESCRIPTORS = {"r1": 2., "r4": 4., "r12": 8., "relative24": 10., "btc_r4": 3., "btc_r24": 6.,
               "atr_pct": 3., "flow4": .3, "trend_efficiency4": .5, "location24": .5}


def state_vector(rows):
    features = np.tanh(rows[list(DESCRIPTORS)].to_numpy(dtype=float) / list(DESCRIPTORS.values()))
    headroom = rows[["calibrated_long", "calibrated_short"]].to_numpy(dtype=float)
    if not np.isfinite(features).all() or not np.isfinite(headroom).all():
        raise ValueError("Analog search requires the same closed market inputs and sealed direction scores")
    return np.column_stack([features, headroom * 2.])


def analog_rates(known, offered):
    anchors = known.signal_at.to_numpy()
    states = known.market_regime.to_numpy()
    observed = known[["long_net_pct", "short_net_pct"]].gt(0.).to_numpy()
    if known.signal_at.nunique() < NEIGHBORS or observed.sum(axis=1).max() > 1:
        raise ValueError("The analog archive needs one pair of mutually exclusive outcomes on enough prior clocks")
    distance = cdist(state_vector(offered), state_vector(known), metric="sqeuclidean")
    distances = distance + (offered.market_regime.to_numpy()[:, None] != states)
    raw_long, raw_short = (offered[name].to_numpy() for name in ("calibrated_long", "calibrated_short"))
    opportunity = raw_long + raw_short
    direction = np.divide(raw_long, opportunity, out=np.full(len(offered), .5), where=opportunity > 0.)
    corrected_direction, corrected_opportunity, same_regime, decisive_count = [], [], [], []
    for idx, (gaps, state) in enumerate(zip(distances, offered.market_regime, strict=True)):
        order = np.argsort(gaps, kind="stable")
        _, unique = np.unique(anchors[order], return_index=True)
        neighbors = order[np.sort(unique)[:NEIGHBORS]]
        width = max(float(np.median(gaps[neighbors])), .05)
        weights = np.exp(-(gaps[neighbors] - gaps[neighbors[0]]) / width)
        won_long, won_short = observed[neighbors].T
        directional_mass = weights @ (won_long | won_short)
        corrected_direction.append((direction[idx] * PRIOR_CLOCKS + weights @ won_long) / (PRIOR_CLOCKS + directional_mass))
        corrected_opportunity.append((opportunity[idx] * PRIOR_CLOCKS + directional_mass) / (PRIOR_CLOCKS + weights.sum()))
        same_regime.append(int((states[neighbors] == state).sum()))
        decisive_count.append(int((won_long | won_short).sum()))
    return opportunity, np.array(corrected_direction), np.array(corrected_opportunity), same_regime, decisive_count


def forecast(known, offered):
    baseline, direction, coverage, same, decisive = analog_rates(known, offered)
    return {method: CAL.actions(offered.assign(calibrated_long=opportunity * direction,
                                                calibrated_short=opportunity * (1. - direction),
                                                same_regime_analogs=same, decisive_analogs=decisive))
            for method, opportunity in zip(METHODS, (baseline, coverage), strict=True)}


def prior(earlier):
    batches, panels, timing = [], {name: [] for name in ("fixed", *METHODS)}, {}
    for month, offered in earlier.groupby("block_start", sort=True):
        recent = AUDIT.recent(earlier, month)
        if recent.signal_at.nunique() < max(NEIGHBORS, 3 * MIN_CALIBRATION):
            continue
        scored = admission.snapshot(recent, offered)
        if batches:
            known = AUDIT.recent(pd.concat(batches, ignore_index=True), month)
            if known.signal_at.nunique() >= NEIGHBORS:
                timing[month.isoformat()] = SCORE.fit_receipt(known, month)
                for method, offers in {"fixed": CAL.actions(scored), **forecast(known, scored)}.items():
                    panels[method].append(offers)
        batches.append(scored)
    if not timing:
        raise ValueError("The case history needs earlier out-of-time forecasts before testing")
    return pd.concat(batches, ignore_index=True), {key: pd.concat(parts, ignore_index=True) for key, parts in panels.items()}, timing


def paid_loss_diagnosis(ranked, source, floor):
    selected = AUDIT.execute(ranked.loc[ranked.probability.ge(floor)], "probability")
    breakdown = RETURNS.failure_counts(selected)
    fee, slip = source["fee_per_side"], source["slippage_per_side"]
    cash = RETURNS.STUDY.frontier.price_components(selected.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"}), fee, slip)
    cash = RETURNS.STUDY.frontier.at_slippage(cash, slip, fee)
    if not np.allclose(cash.net_pct, selected.net_pct, rtol=0., atol=1.e-9):
        raise ValueError("Loss attribution must reproduce the sealed fee, slippage and funding payout")
    lost = selected.net_pct.le(0.)
    opposite = selected.short_net_pct.where(selected.verdict.eq("LONG"), selected.long_net_pct)
    favorable_before_cost = cash.price_move_pct.add(cash.paid_funding_pct).gt(0.)
    price_right = cash.price_move_pct.gt(0.)
    support = {name: {"median": float(selected[name].median()), "minimum": int(selected[name].min())}
               for name in ("same_regime_analogs", "decisive_analogs") if name in selected and len(selected)}
    return {**breakdown, "paid": FOUR.metric(selected), "analog_support": support,
            "wrong_price_direction_losses_net_pct": float(selected.loc[lost & ~price_right, "net_pct"].sum()),
            "right_price_direction_losses_net_pct": float(selected.loc[lost & price_right, "net_pct"].sum()),
            "net_losses_positive_before_execution": int((lost & favorable_before_cost).sum()),
            "losses_with_profitable_opposite": int((lost & opposite.gt(0.)).sum()),
            "minimum_additional_wins_at_same_count": max(0, ceil(Decimal(str(TARGET)) * len(selected)) - int(selected.net_pct.gt(0.).sum()))}


def choose_rules(walked):
    approved = {}
    for state in ("all", *SCORE.STATES):
        candidates = []
        for method in METHODS:
            for floor in CAL.contract.pair.CUTS:
                proof = admission.compare(walked, method, state, floor)
                if proof["passes_55_profit_and_direction_order"]:
                    worst = min(*proof["without_each_month_vs_raw"].values(), *proof["without_each_month_vs_fixed"].values())
                    candidates.append((worst, proof["paid"]["n"], -floor, method))
        if candidates:
            _, _, floor, method = max(candidates)
            approved[state] = {"method": method, "cut": -floor}
    return approved


def run():
    source, sources, base_fit, earlier, held = ARCHIVE.priced_books()
    windows = held.drop_duplicates("signal_at").sort_values("timestamp")
    if windows.timestamp.shift(-1).lt(windows.complete_at).any():
        raise ValueError("The independent comparisons need disjoint four-hour windows across both calendars")
    print("Building analogs from previously settled clocks", flush=True)
    with threadpool_limits(limits=1):
        known, out_of_time, timing = prior(earlier)
        rules = choose_rules(out_of_time)
        fit = SCORE.fit_receipt(known, SCORE.REPLAY.BEFORE_2026)
        result = {}
        for calendar, offered in held.groupby("calendar"):
            current = admission.snapshot(earlier, offered)
            recalibrated = admission.recalibrate(known, current)["all_quoted_contracts"]
            forecasts = {"fixed": CAL.actions(current), **forecast(known, current)}
            baseline = {"original": FOUR.native_control(forecasts["fixed"]),
                        "fixed": FOUR.top(forecasts["fixed"], ["probability"]),
                        "admission_recalibration": FOUR.top(recalibrated, ["probability"])}
            ranked = {**baseline, **{name: FOUR.top(forecasts[name], ["probability"]) for name in METHODS}}
            report = {}
            for state in ("all", *SCORE.STATES):
                report[state] = {"loss_diagnosis": {name: paid_loss_diagnosis(admission.scope(rows, state), source, TARGET)
                                                     for name, rows in ranked.items()},
                                 "comparison": {method: admission.compare(forecasts, method, state, TARGET) for method in METHODS}}
                if state in rules:
                    report[state]["prior_rule"] = admission.compare(forecasts, state=state, **rules[state])
            result[calendar] = report
    passed = [state for state in rules if all(calendar[state]["prior_rule"]["passes_55_profit_and_direction_order"]
                                               for calendar in result.values())]
    keys = ("revision", "expanded_revision", *RETURNS.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": sources, "base_fit": base_fit, "analog_fit": fit, "folds": timing, "analog_clocks": NEIGHBORS,
                     "prior_weight": PRIOR_CLOCKS, "rules_from_2025": rules, "by_calendar": result,
                     "passes_both_calendars_by_regime": passed})
    print("Prior market analog rules", rules, "passed both", passed, flush=True)


if __name__ == "__main__":
    run()
