"""Replay a fixed 55% cut with evidence-based pause and resume by state and side."""
import argparse
from itertools import product

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
import score_entry_binance_hourly_2026 as holdout
import score_entry_binance_hourly_outcome_size as data
import score_entry_binance_hourly_shadow as online
from score_entry_net_policy_audit import MIN_CALIBRATION, STATES, TARGET, observed_target
from score_entry_policy_stability_audit import target_hit
from score_entry_relative_strength import relative_features
from simulation_review import write_json

OUTPUT = archive.ROOT / "results/score_entry_binance_hourly_state_pause.json"
CELLS = tuple(product(("LONG", "SHORT"), STATES))


def loss_form(net):
    return bool(len(net) and net.gt(0).mean() < TARGET and net.sum() < 0)


def evidence(rows):
    settings = {}
    for side, state in CELLS:
        trades = rows.loc[rows.verdict.eq(side) & rows.market_regime.eq(state)]
        spaced = holdout.disjoint(trades)
        months = trades.block_start.unique()
        status = "insufficient"
        if len(spaced) >= MIN_CALIBRATION and len(months) >= 2:
            slices = [trades.net_pct, spaced.net_pct]
            slices.extend(trades.loc[trades.block_start.ne(m), "net_pct"] for m in months)
            if all(loss_form(sample) for sample in slices):
                status = "loss"
            elif all(target_hit(sample) for sample in slices):
                status = "profit"
            else:
                status = "mixed"
        settings[side, state] = {"status": status, "months": len(months), "all": observed_target(trades.net_pct),
                                 "nonoverlapping": observed_target(spaced.net_pct)}
    return settings


def compare(fixed, chosen):
    rejected = fixed.loc[~fixed.index.isin(chosen.index)]
    one = holdout.disjoint(chosen)
    return {**archive.summary(chosen), "omitted_vs_fixed": archive.summary(rejected),
            "one_position": archive.summary(one)}


def walk(scored, next_year):
    old = scored.loc[scored.probability.ge(TARGET)].copy()
    current = next_year.loc[next_year.probability.ge(TARGET)].copy().reset_index(drop=True)
    current["decision_week"] = current.timestamp.dt.to_period("W-SUN").dt.start_time
    pool = pd.concat([old, current], ignore_index=True)
    cutoff = pd.Timestamp("2026-01-01")
    assert old.complete_at.lt(cutoff).all() and current.timestamp.ge(cutoff).all()
    static = evidence(old)
    static_block = {cell for cell, score in static.items() if score["status"] == "loss"}
    paused = set(static_block)
    selected = {"frozen_before_2026": [], "expanding_weekly": [], "recent_6m_resume_on_profit": []}
    audits = []
    for week, offered in current.groupby("decision_week", sort=True):
        begin = max(week, cutoff)
        earlier = pool.loc[pool.complete_at.lt(begin)]
        assert earlier.timestamp.lt(begin).all()
        recent = earlier.loc[earlier.timestamp.ge(begin - pd.DateOffset(months=6))]
        all_evidence = evidence(earlier)
        recent_evidence = evidence(recent)
        expanding = {cell for cell, state in all_evidence.items() if state["status"] == "loss"}
        before = paused.copy()
        paused.update(cell for cell, state in recent_evidence.items() if state["status"] == "loss")
        paused.difference_update(cell for cell, state in recent_evidence.items() if state["status"] == "profit")
        keys = list(zip(offered.verdict, offered.market_regime))
        for policy, blocked in (("frozen_before_2026", static_block), ("expanding_weekly", expanding),
                                ("recent_6m_resume_on_profit", paused)):
            selected[policy].extend(offered.index[[key not in blocked for key in keys]])
        audits.append({"week_start_kst": begin.isoformat(), "latest_known_kst": earlier.complete_at.max().isoformat() if len(earlier) else None,
                       "available_fixed_entries": len(offered), "blocked_expanding": sorted(expanding),
                       "blocked_recent": sorted(paused), "newly_paused": sorted(paused - before), "resumed": sorted(before - paused),
                       "recent_evidence": {f"{side}/{state}": values for (side, state), values in recent_evidence.items()}})
    return {"static_evidence": {f"{s}/{m}": z for (s, m), z in static.items()}, "weekly_decisions": audits,
            "policies": {"fixed_55": compare(current, current),
                         **{name: compare(current, current.loc[indices]) for name, indices in selected.items()}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    original = joblib.load(online.BUNDLE)
    relative = joblib.load(online.ATR_BUNDLE)
    with threadpool_limits(limits=4):
        _, ledger, coverage = data.read_ledger(original)
        series = {"hourly_archive": ledger, "relative_atr": {
            year: online.score_inputs(relative_features(ledger[year]), relative) for year in (2024, 2025, 2026)}}
        analyses = {name: walk(pd.concat([rows[2024], rows[2025]], ignore_index=True), rows[2026]) for name, rows in series.items()}
    report = {"stage": "retrospective_walk_forward_research", "target_win_rate": TARGET,
              "hourly_revision": original["revision"], "relative_atr_revision": relative["revision"],
              "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP, "coverage": coverage,
              "protocol": "Do not alter the fixed 55 percent score cut or trade outcomes. Evaluate a side and market-state veto based on fully settled, hypothetical fixed-cut trades. Require at least twelve time-disjoint examples and two months. Negative evidence requires both negative net and win rate below 55 percent in the full and time-disjoint samples, and after leaving out each earlier month. Positive evidence requires both 55 percent and positive net under the same checks. Compare a static 2024-2025 veto, an expanding weekly veto, and a six-calendar-month rule that continues a pause until positive evidence. The first partial week starts January 1 and following weeks start Monday 00:00 KST. Hypothetical trades during a pause can inform later decisions once settled. The 2026 replay is chronological and retrospective and does not change live trade settings.",
              "variants": analyses}
    write_json(OUTPUT, report)
    for name, item in analyses.items():
        for rule, policy in item["policies"].items():
            totals = policy["all"]
            print(name, rule, totals["n"], totals["wins"], round(totals["sum_net_pct"], 2),
                  policy["one_position"]["all"]["n"], round(policy["one_position"]["all"]["sum_net_pct"], 2), flush=True)


if __name__ == "__main__":
    main()
