"""Replay probability calibration from already settled market-state and side outcomes."""
import argparse

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_opportunity_audit as opportunity
import score_entry_signal_model_audit as signal_model
from score_entry_context_calibration import PRIOR_WINDOWS, fit_cells, offsets, weighted_windows
from score_entry_directional_model_audit import CONTEXT, same_count
from score_entry_market_state_audit import score_ledgers
from score_entry_net_policy_audit import (
    BLOCK, EXCHANGES, ROOT, STATES, TARGET, kst_now, observed_target, score_win_order,
)
from score_entry_policy_stability_audit import START, choose_scores, policy_report
from score_entry_relative_cut_audit import MAX_SETTLEMENT_WINDOW, nonoverlapping_entries
from score_entry_signals import read_market
from simulation_review import write_json

OUTPUT = ROOT / "results/score_entry_context_calibration_audit.json"
METHODS = ("original", "venue_calibrated", "regime_side_calibrated")
POLICIES = ("fixed_reference", "current_adaptive")


def forecast(rows):
    rows = rows.assign(original=rows.probability, venue_calibrated=rows.probability,
                       regime_side_calibrated=rows.probability)
    decisions = []
    for begin, batch in rows.groupby("block_start", sort=True):
        past = rows.loc[rows.complete_at.lt(begin)]
        assert past.timestamp.lt(begin).all()
        venue_shift, settings = fit_cells(past)
        if venue_shift:
            rows.loc[batch.index, "venue_calibrated"] = expit(offsets(batch.probability) + venue_shift)
        cells = []
        for (regime, side), group in batch.groupby(["market_regime", "verdict"], sort=False):
            cell = settings[regime][side]
            shift = cell["shift"]
            if shift:
                rows.loc[group.index, "regime_side_calibrated"] = expit(offsets(group.probability) + shift)
            cells.append({"regime": regime, "direction": side, **cell})
        decisions.append({"start_kst": begin.isoformat(), "earlier_signals": len(past), "venue_shift": venue_shift,
                          "latest_settled_kst": past.complete_at.max().isoformat() if len(past) else None, "cells": cells})
    return rows, decisions


def state_side(rows):
    return {state: {side: observed_target(rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side), "logged_net"])
                    for side in ("LONG", "SHORT")} for state in STATES}


def score_quality(rows, column):
    known = rows.rename(columns={"logged_net": "net_pct"})
    weight = weighted_windows(known)
    score = known[column]
    win = known.net_pct.gt(0)
    return {"signals": len(known), "window_weight": float(weight.sum()),
            "window_weighted_predicted_win_pct": float(100 * np.average(score, weights=weight)),
            "window_weighted_observed_win_pct": float(100 * np.average(win, weights=weight)),
            "window_weighted_brier": float(np.average((score - win) ** 2, weights=weight)),
            "rank_in_same_block_state_and_side": score_win_order(known, column, CONTEXT),
            "rank_in_same_block": score_win_order(known, column, ("block_start",))}


def evaluate(ledger, now):
    rows, decisions = forecast(ledger)
    control = rows.assign(reference=rows.original)
    complete = rows.loc[rows.block_start.add(BLOCK + MAX_SETTLEMENT_WINDOW).le(now)]
    latest = complete.block_start.max() if not complete.empty else None
    report = {}
    for column in METHODS:
        scored, history = choose_scores(rows.assign(probability=rows[column]), now)
        policies = {}
        for policy in POLICIES:
            selected = scored.loc[scored[policy]]
            last = selected.loc[selected.block_start.eq(latest)]
            policies[policy] = {**policy_report(scored, selected, now),
                                "same_count_original_rank": same_count(control, selected),
                                "nonoverlapping_4h_outcomes": observed_target(nonoverlapping_entries(selected).logged_net),
                                "by_state_and_side": state_side(selected), "latest_by_state_and_side": state_side(last)}
        report[column] = {"score_quality": score_quality(scored, column), "policies": policies,
                          "latest_score_quality": score_quality(scored.loc[scored.block_start.eq(latest)], column)
                          if latest is not None else None, "thresholds": history}
    return {"scored_signals": len(rows), "latest_complete_block": latest.isoformat() if latest is not None else None,
            "replayed_by_state_and_side": state_side(rows), "models": report, "decisions": decisions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    with threadpool_limits(limits=4):
        direct, movement = [], []
        for venue in EXCHANGES:
            market = read_market(venue, now)
            direct.append(signal_model.prepare(venue, now, market=market))
            movement.append(opportunity.prepare(venue, now, market=market)[0])
            print(venue, len(direct[-1]), len(movement[-1]), flush=True)
        scores = score_ledgers(direct, movement, now)
    reports = ({venue: evaluate(rows, now) for venue, rows in scores.groupby("venue", sort=False)}
               if not scores.empty else {})
    write_json(OUTPUT, {
        "stage": "research_only", "observed_at_kst": now.isoformat(), "target_win_rate": TARGET,
        "protocol": "Freeze each adjustment at the start of its three-day test block. Fit an offset to the original out-of-fold log odds using only strictly earlier settled outcomes. Each fixed 4h22m time bucket has total weight one within its fitting sample. Compare a venue adjustment with a regime/side adjustment that shrinks toward the venue history outside its own cell. A cell with no history uses the venue adjustment. Both methods use the existing 55 percent fixed cutoff and separately fit the existing adaptive rule on their prior published scores. Use identical signals, fills and costs throughout.",
        "prior_windows": PRIOR_WINDOWS, "exchanges": reports,
    })
    for venue, stats in reports.items():
        for method, model in stats["models"].items():
            adaptive = model["policies"]["current_adaptive"]
            print(venue, method, model["score_quality"]["window_weighted_brier"],
                  adaptive["all"], adaptive["latest_complete_block"], flush=True)


if __name__ == "__main__":
    main()
