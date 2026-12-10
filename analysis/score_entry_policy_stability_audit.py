"""Replay regime cut selection using only previously settled out-of-fold scores."""
import argparse

import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_opportunity_audit as opportunity
import score_entry_signal_model_audit as signal_model
from score_entry_net_policy_audit import BLOCK, CUTS, HORIZON, MIN_CALIBRATION, QUOTE_TOLERANCE
from score_entry_net_policy_audit import (
    ROOT, STATES, TARGET, criterion_table, kst_now, learn_cut, performance, score_win_order,
)
from simulation_review import write_json

OUT = ROOT / "results/score_entry_policy_stability_audit.json"
START = pd.Timestamp("2026-10-23")


def target_hit(returns):
    n = len(returns)
    return bool(n and int(returns.gt(0).sum()) >= n * TARGET - 1e-12 and returns.sum() > 0)


def supported_cut(history):
    eligible = []
    for cut in CUTS:
        rows = history.loc[history.probability.ge(cut)]
        if len(rows) < MIN_CALIBRATION or not target_hit(rows.logged_net):
            continue
        blocks = rows.block_start.unique()
        if len(blocks) < 2:
            continue
        omissions = [rows.loc[rows.block_start.ne(label), "logged_net"] for label in blocks]
        if all(target_hit(values) for values in omissions):
            eligible.append((len(rows), min(float(values.mean()) for values in omissions), float(cut), len(blocks)))
    if not eligible:
        return None
    n, minimum, cutoff, blocks = max(eligible)
    return {"cut": cutoff, "picked_calibration_n": n, "calibration_blocks": blocks,
            "worst_calibration_omission_mean_net_pct": minimum}


def stable_table(history):
    pooled = supported_cut(history)
    table = {}
    for state in STATES:
        local = history.loc[history.market_regime.eq(state)]
        fitted = supported_cut(local) if state != "unknown" else None
        # A local contradiction is informative. A sparsely observed state can borrow a pooled check.
        pooled_contradicted = pooled is not None and len(local) >= MIN_CALIBRATION and not target_hit(
            local.loc[local.probability.ge(pooled["cut"]), "logged_net"]
        )
        if fitted:
            chosen, source = fitted, "regime"
        elif pooled and not pooled_contradicted:
            chosen, source = pooled, "pooled"
        else:
            chosen, source = {"cut": None}, "local_contradiction" if pooled_contradicted else "unverified"
        table[state] = {**chosen, "source": source, "local_labeled_n": len(local)}
    return table


def direction_table(history, current):
    table = {}
    for state in STATES:
        table[state] = {}
        for side in ("LONG", "SHORT"):
            same = history.loc[history.market_regime.eq(state) & history.verdict.eq(side)]
            cutoff = learn_cut(same, require_expected_profit=False) if state != "unknown" else None
            supported = cutoff is not None and same.loc[same.probability.ge(cutoff), "block_start"].nunique() >= 2
            table[state][side] = {
                "cut": float(cutoff) if supported else current[state]["cut"],
                "source": "regime_and_side" if supported else current[state]["calibration"],
                "local_labeled_n": len(same),
            }
    return table


def choose_scores(ledger, observed):
    ledger = ledger.sort_values(["timestamp", "ticker"]).copy()
    ledger["fixed_reference"] = ledger.probability.ge(TARGET)
    ledger["current_adaptive"] = False
    ledger["adaptive_regime_and_side"] = False
    ledger["stable_adaptive_fixed_fallback"] = False
    ledger["stable_adaptive_evidence_only"] = False
    decisions = []
    for begin, block in ledger.groupby("block_start", sort=True):
        prior = ledger.loc[ledger.complete_at.lt(begin)]
        assert prior.timestamp.lt(begin).all()
        current = criterion_table(prior, require_expected_profit=False)
        directional = direction_table(prior, current)
        stable = stable_table(prior)
        current_cut = block.market_regime.map({k: item["cut"] for k, item in current.items()})
        direction_cut = [directional[state][side]["cut"] for state, side in zip(block.market_regime, block.verdict)]
        stable_cut = pd.to_numeric(block.market_regime.map({k: item["cut"] for k, item in stable.items()}))
        ledger.loc[block.index, "current_adaptive"] = block.probability.ge(current_cut)
        ledger.loc[block.index, "adaptive_regime_and_side"] = block.probability.ge(direction_cut)
        ledger.loc[block.index, "stable_adaptive_fixed_fallback"] = block.probability.ge(stable_cut.fillna(TARGET))
        ledger.loc[block.index, "stable_adaptive_evidence_only"] = block.probability.ge(stable_cut.fillna(float("inf")))
        decisions.append({"start_kst": begin.isoformat(), "settled_input": len(prior),
                          "latest_known_result": prior.complete_at.max().isoformat() if len(prior) else None,
                          "completed_by_observation": bool(begin + BLOCK + HORIZON + QUOTE_TOLERANCE
                                                           + pd.Timedelta(minutes=15) <= observed),
                          "current": current, "by_direction": directional, "stable": stable})
    return ledger, decisions


def policy_report(ledger, selected, observed):
    complete = ledger.loc[ledger.block_start.add(BLOCK + HORIZON + QUOTE_TOLERANCE
                                                + pd.Timedelta(minutes=15)).le(observed)]
    matched = []
    for keys, group in selected.groupby(["block_start", "market_regime"]):
        start, regime = keys
        comparison = ledger.loc[ledger.block_start.eq(start) & ledger.market_regime.eq(regime)]
        matched.append(comparison.sort_values(["incumbent_score", "timestamp", "ticker"],
                                             ascending=[False, True, True]).head(len(group)))
    control = performance(pd.concat(matched).logged_net if matched else pd.Series(dtype=float))
    by_block = {}
    for begin, block in ledger.groupby("block_start"):
        kept = selected.loc[selected.block_start.eq(begin)]
        by_block[begin.isoformat()] = {"available": len(block), **performance(kept.logged_net),
                                      "target_hit": target_hit(kept.logged_net) if len(kept) else None}
    latest = complete.block_start.max() if len(complete) else None
    without = {
        label.isoformat(): performance(selected.loc[selected.block_start.ne(label), "logged_net"])
        for label in selected.block_start.unique()
    }
    return {
        "evaluated": len(ledger), "all": performance(selected.logged_net),
        "coverage_pct": 100 * len(selected) / len(ledger), "by_block": by_block,
        "latest_complete_block": ({"start_kst": latest.isoformat(), **by_block[latest.isoformat()]}
                                  if latest is not None else None),
        "completed_blocks_with_target_and_positive_net": sum(
            by_block[begin.isoformat()]["target_hit"] is True for begin in complete.block_start.unique()
        ),
        "completed_blocks_with_selected_signals": sum(
            by_block[begin.isoformat()]["n"] > 0 for begin in complete.block_start.unique()
        ),
        "leave_one_selected_test_block_out": without,
        "by_regime": {name: performance(selected.loc[selected.market_regime.eq(name), "logged_net"]) for name in STATES},
        "earlier_score_rank_same_count_and_regime": control,
    }


def score_alignment(ledger):
    labeled = ledger.rename(columns={"logged_net": "net_pct"})
    matched = labeled.dropna(subset=["net_pct", "incumbent_score", "probability"])
    context = ("block_start", "market_regime", "verdict")

    def compare(rows):
        return {
            "outcomes": performance(rows.net_pct),
            "incumbent": score_win_order(rows, "incumbent_score", context),
            "candidate": score_win_order(rows, "probability", context),
        }

    return {
        "labeled_signals": len(labeled), "matched_scores": len(matched),
        "all": compare(matched),
        "by_regime": {state: compare(matched.loc[matched.market_regime.eq(state)]) for state in STATES},
        "by_side": {side: compare(matched.loc[matched.verdict.eq(side)]) for side in ("LONG", "SHORT")},
        "leave_one_block_out": {block.isoformat(): compare(matched.loc[matched.block_start.ne(block)])
                                for block in matched.block_start.unique()},
    }


def evaluate(venue, source, ledger, now):
    rows = ledger.loc[ledger.venue.eq(venue)].copy()
    rows, decisions = choose_scores(rows, now)
    policies = {"incumbent": policy_report(rows, rows, now)}
    for name in ("fixed_reference", "current_adaptive", "adaptive_regime_and_side",
                 "stable_adaptive_fixed_fallback", "stable_adaptive_evidence_only"):
        policies[name] = policy_report(rows, rows.loc[rows[name]], now)
    return {"score_source": source, "decisions": decisions, "policies": policies,
            "score_alignment": score_alignment(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    with threadpool_limits(limits=4):
        signals = []
        for venue in signal_model.EXCHANGES:
            signals.append(signal_model.prepare(venue, now))
            print("Loaded existing-direction training", venue, len(signals[-1]), flush=True)
        _, _, scored = signal_model.evaluate(pd.concat(signals, ignore_index=True), START, now)
        del signals
        movement = []
        for venue in signal_model.EXCHANGES:
            movement.append(opportunity.prepare(venue, now)[0])
            print("Loaded movement training", venue, len(movement[-1]), flush=True)
        _, _, later = opportunity.evaluate(pd.concat(movement, ignore_index=True), START, now)
    later = later.rename(columns={"block": "block_start", "p_logged": "probability"})
    reports = {
        "binance": evaluate("binance", "existing_direction_logistic", scored, now),
        "bithumb": evaluate("bithumb", "movement_then_existing_direction", later, now),
        "upbit": evaluate("upbit", "existing_direction_logistic", scored, now),
    }
    out = {
        "observed_at_kst": now.isoformat(), "objective_win_rate": TARGET, "minimum_calibration_signals": MIN_CALIBRATION,
        "selection_protocol": "Base models produce 3-day rolling out-of-fold probabilities. Every candidate cutoff is calibrated only on earlier forecasts with completed outcomes before the next block. The stability variant checks each omitted preceding decision block while retaining the 55% target and positive net. Insufficient evidence either uses the stated fixed reference or abstains. The equal-count control is retrospective and matches the same block and market state.",
        "side_specific_protocol": "Fit separate cutoffs per market state and trade direction if accepted older forecasts contain at least 12 signals across two calibration blocks, with a 55% win rate and positive net. Otherwise use the corresponding existing adaptive cutoff.",
        "score_alignment_protocol": "Rank winning versus losing 4h signals after the same costs, within each 3-day forecast block, market state and trade direction. Identical scores count as half. Both scores use the same events. Pair counts are descriptive because they reuse events.",
        "exchanges": reports,
    }
    write_json(OUT, out)
    for venue, body in reports.items():
        print(venue, "score alignment", body["score_alignment"]["all"], flush=True)
        for policy, stats in body["policies"].items():
            print(venue, policy, stats["all"], stats["latest_complete_block"],
                  stats["completed_blocks_with_target_and_positive_net"],
                  stats["completed_blocks_with_selected_signals"], flush=True)


if __name__ == "__main__":
    main()
