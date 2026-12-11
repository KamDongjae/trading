"""Freeze pre-2025 scores and price additional disjoint 2025 evaluation windows."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_proposal_label_training as proposals
import score_entry_binance_candle_funded_unrecorded_direction as gaps
from score_entry_context import FEE, SLIP
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


SCORE, PRIOR, STUDY, TOP = proposals.score, gaps.prior, gaps.STUDY, gaps.TOP
OUT = SCORE.OUT.with_stem("score_entry_binance_candle_funded_2025_unrecorded_replay")
RECEIPTS = OUT.parent / ".cache/binance_2025_unrecorded_replay_receipts.json"
HEADS = ("p_calibrated_long", "p_calibrated_short")
ALTERNATIVES = {"exact_labels": ("exact_long", "exact_short"), "with_proposals": ("proposal_long", "proposal_short")}
FIELDS = [*TOP.CLOCK, "contract", "ticker", "cohort", "verdict", "original_side", "probability", *HEADS,
          *(field for pair in ALTERNATIVES.values() for field in pair), "selection_basis"]


def calendar(exact, now):
    blocked, refs = gaps.exclusions(exact, now, year=2025, output=OUT)
    market = STUDY.PAYOFF.funded.market_history(now).market_state.dropna()
    market = market.loc[market.index.year == 2025]
    hours = market.rename("market_regime").rename_axis("signal_at").reset_index()
    hours = hours.assign(timestamp=hours.signal_at + STUDY.ROTATION.ENTRY, block_start=hours.signal_at.dt.to_period("M").dt.start_time)
    hours["complete_at"] = hours.timestamp + STUDY.ROTATION.HOLD
    hours = hours.loc[(hours.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(PRIOR.END)]
    outside = TOP.balanced.without_overlap(hours, blocked)
    clocks = STUDY.AUDIT.BOOK(outside.assign(probability=0., ticker=""))[TOP.CLOCK].sort_values("timestamp")
    if clocks.empty or clocks.timestamp.shift(-1).lt(clocks.complete_at).any():
        raise ValueError("Use the remaining non-overlapping 2025 hours")
    counts = {tag: rows.market_regime.value_counts().reindex(SCORE.STATES, fill_value=0).to_dict()
              for tag, rows in (("market_hours", hours), ("outside_recorded_actions", outside), ("reserved_clocks", clocks))}
    return clocks, blocked, counts, refs


def lock_orders(clocks, exact, settings, refs, early, with_proposals):
    parent, parent_fit = PRIOR.frozen_scores(clocks, exact, settings, refs)
    if parent.empty or not parent.signal_at.is_unique:
        raise ValueError("Archive a single original contract before requesting any 2025 quote receipts")
    parent = parent.assign(original_side=parent.verdict, cohort="unused_2025_preyear_score")
    features = parent[SCORE.expansion.FEATURES]
    before = {"exact_labels": early, "with_proposals": with_proposals}
    proof = {name: SCORE.fit_receipt(rows, PRIOR.START) for name, rows in before.items()}
    crosses = parent.probability.ge(TARGET)
    differs = pd.Series(False, index=parent.index)
    for name, rows in before.items():
        fit = SCORE.expansion.fit_label_model(rows, "funded_label")
        with threadpool_limits(limits=1):
            estimates = fit.predict_proba(features)
        long_field, short_field = ALTERNATIVES[name]
        parent[long_field], parent[short_field] = estimates[:, 1], estimates[:, 2]
        crosses |= np.maximum(estimates[:, 1], estimates[:, 2]) >= TARGET
        differs |= (estimates[:, 1] >= estimates[:, 2]) != parent.verdict.eq("LONG")
    diagnostics = parent.signal_at.map(lambda stamp: sha256(f"2025-archived-low-score-v1:{stamp.isoformat()}".encode()).digest()[0] < 64)
    parent["selection_basis"] = np.select([crosses, differs], ["at_least_one_55", "below_floor_disagreement"], default="low_score_check")
    selected = parent.loc[crosses | differs | diagnostics].sort_values("timestamp")
    return selected, len(parent), {"original": parent_fit, **proof}


def prepare():
    settings, source_hashes, _, original, pool = SCORE.study_data()
    early, _, _, _ = SCORE.chronological_sets(original, pool)
    extra, _, _ = proposals.proposal_labels(pool, settings)
    enlarged = pd.concat([early, extra.loc[(extra.complete_at + SCORE.REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(PRIOR.START)]], ignore_index=True)
    exact, old_costs, refs = PRIOR.depth.joint.read_tapes()
    now = kst_now()
    clocks, blocked, availability, source_reports = calendar(exact, now)
    selected, scored, proof = lock_orders(clocks, exact, old_costs, refs, early, enlarged)
    plan = {"reserved_clocks": STUDY.settlement.records(clocks, TOP.CLOCK), "selected": STUDY.settlement.records(selected, FIELDS)}
    exclusions = STUDY.settlement.records(blocked, PRIOR.WINDOW)
    report = {**settings, "status": "sealed_before_pricing", "observed_at_kst": now.isoformat(), "fit_cutoff_kst": PRIOR.START.isoformat(),
              "sources": {**source_hashes, **refs, **source_reports}, "fit": proof, "calendar_availability": availability,
              "scored_clocks": scored, "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "excluded_windows": exclusions,
              "excluded_windows_sha256": STUDY.proof_hash(exclusions),
              "protocol": "Use two 2024-frozen architectures and the version supplemented with 2024 paid proposals. Select the original "
                          "top liquid contract on every previously unreserved 2025 clock. Freeze all signals if any model reaches 55 "
                          "points or changes the original direction, and include a deterministic quarter of low-score agreements for "
                          "score diagnostics. Pay both directions at unchanged costs. Compare each half-year separately."}
    write_json(OUT, report)
    print("Locked selection", len(clocks), scored, len(selected), selected.selection_basis.value_counts().to_dict(), flush=True)
    return report


def verify_plan(report):
    fixed_minutes = pd.Timedelta(minutes=1)
    if (report["fee_per_side"], report["slippage_per_side"], report["score_floor"],
            report["entry_delay_minutes"], report["hold_minutes"]) != (
            FEE, SLIP, TARGET, STUDY.ROTATION.ENTRY / fixed_minutes, STUDY.ROTATION.HOLD / fixed_minutes):
        raise ValueError("Retry only with the exact costs, score floor and timing in the original quote manifest")
    plan, blocked = report["plan"], report["excluded_windows"]
    if STUDY.proof_hash(plan) != report["seal_sha256"] or STUDY.proof_hash(blocked) != report["excluded_windows_sha256"]:
        raise ValueError("Use the unchanged pre-price clocks and contract selections")
    parse = STUDY.CALIBRATION.history.intervals
    orders = parse(pd.DataFrame(plan["selected"], columns=FIELDS))
    clocks = parse(pd.DataFrame(plan["reserved_clocks"], columns=TOP.CLOCK)).sort_values("timestamp")
    exclude = pd.DataFrame(blocked, columns=PRIOR.WINDOW).apply(pd.to_datetime, format="ISO8601")
    if (not orders.signal_at.is_unique or not pd.MultiIndex.from_frame(orders[TOP.CLOCK]).isin(pd.MultiIndex.from_frame(clocks[TOP.CLOCK])).all()
            or clocks.timestamp.shift(-1).lt(clocks.complete_at).any() or len(TOP.balanced.without_overlap(clocks, exclude)) != len(clocks)):
        raise ValueError("The pre-price evaluation clocks must be settled and disjoint from the earlier published archive")
    return orders


def assess(orders):
    baseline = orders
    scores = {"original": baseline}
    for name, pair in ALTERNATIVES.items():
        long, short = orders[pair[0]], orders[pair[1]]
        scores[name] = SCORE.AUDIT.revised(orders, np.column_stack([1. - long - short, long, short]))
    outcomes = {}
    for name, trace in scores.items():
        accepted = trace.loc[trace.probability.ge(TARGET)]
        evidence = SCORE.REPLAY.assess(baseline, trace, accepted)
        outcomes[name] = {**evidence, "absolute_55_profit_and_ordering": bool(
            STUDY.frontier.robust_at_cost(accepted) and evidence["score_order"]["ordering_supported"])}
        retained = accepted.drop(index=accepted.net_pct.idxmax()) if accepted.net_pct.gt(0.).any() else accepted
        outcomes[name]["after_removing_largest_win"] = STUDY.AUDIT.quality(retained)["verified"]
    return outcomes


def summarize(report, paid, coverage):
    rows = verify_plan(report)
    if STUDY.settlement.records(paid, FIELDS) != report["plan"]["selected"]:
        raise ValueError("Pricing must preserve every preselected contract, time and probability")
    verified = paid.loc[paid[["long_net_pct", "short_net_pct"]].notna().all(axis=1)].rename(
        columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    by_period = {"2025": verified, "jan_jun": verified.loc[verified.signal_at.dt.month.le(6)],
                 "jul_dec": verified.loc[verified.signal_at.dt.month.gt(6)]}
    results = {name: {"fixed_floor": assess(book), "by_regime": {state: assess(group) for state, group in book.groupby("market_regime")}}
               for name, book in by_period.items()}
    complete = len(verified) == len(rows)
    methods = ("original", *ALTERNATIVES)
    def qualifies(test, name):
        return test["absolute_55_profit_and_ordering"] and (name == "original" or test["passes_score_win_and_profit"])

    repeated = [name for name in methods if complete and all(qualifies(test["fixed_floor"][name], name) for test in results.values())]
    regimes = {state: [name for name in methods if complete and all(
        state in test["by_regime"] and qualifies(test["by_regime"][state][name], name) for test in results.values())]
               for state in SCORE.STATES}
    write_json(OUT, {**report, "status": "settled" if complete else "incomplete_pricing", "funding_coverage": coverage,
                     "verified_positions": len(verified), "results": results, "passes_both_halves": repeated, "passes_both_halves_by_regime": regimes,
                     "settled_orders": STUDY.settlement.records(paid, [*FIELDS, *STUDY.settlement.CASHFLOW_FIELDS])})
    print("Additional 2025 paid positions and repeated qualifying models", len(verified), len(rows), repeated, flush=True)


def settle(report):
    rows = verify_plan(report).assign(net_pct=np.nan)
    paid, coverage = STUDY.settlement.settle(rows, pd.Timestamp(report["observed_at_kst"]), RECEIPTS)
    summarize(report, paid, coverage)


if __name__ == "__main__":
    settle(json.loads(OUT.read_bytes()) if OUT.is_file() else prepare())
