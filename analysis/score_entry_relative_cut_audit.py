"""Test recent relative score cutoffs on unchanged, point-in-time entry forecasts."""
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_opportunity_audit as opportunity
import score_entry_signal_model_audit as signal_model
from score_entry_directional_model_audit import same_count
from score_entry_market_state_audit import score_ledgers
from score_entry_net_policy_audit import (
    CUTS, EXCHANGES, HORIZON, MIN_CALIBRATION, QUOTE_TOLERANCE, ROOT, TARGET, criterion_table,
    kst_now, observed_target, score_win_order,
)
from score_entry_policy_stability_audit import choose_scores, policy_report, supported_cut, target_hit
from score_entry_signals import read_market
from simulation_review import write_json

OUTPUT = ROOT / "results/score_entry_relative_cut_audit.json"
LOOKBACK = pd.Timedelta(days=21)
CONTEXT = ("block_start", "market_regime", "verdict")
MAX_SETTLEMENT_WINDOW = pd.Timedelta(minutes=15) + HORIZON + QUOTE_TOLERANCE


def comparison_groups(rows, state, verdict):
    side = rows.verdict.eq(verdict)
    return (
        ("regime_and_side", rows.loc[side & rows.market_regime.eq(state)]),
        ("side", rows.loc[side]),
        ("venue", rows),
    )


def empirical_ranks(scores, baseline):
    values = np.sort(baseline.to_numpy())
    left = np.searchsorted(values, scores, side="left")
    right = np.searchsorted(values, scores, side="right")
    return (left + right) / (2 * len(values))


def rank_reference(history, state, verdict):
    for name, group in comparison_groups(history, state, verdict):
        if len(group) >= MIN_CALIBRATION and group.block_start.nunique() >= 2:
            return name, group
    return "insufficient_history", history.iloc[:0]


def ordinary_cut(sample):
    for cut in CUTS:
        selected = sample.loc[sample.probability.ge(cut)]
        if len(selected) >= MIN_CALIBRATION and selected.block_start.nunique() >= 2 and target_hit(selected.logged_net):
            return cut
    return None


def percentile_cut(known, state, verdict, *, stable):
    for name, sample in comparison_groups(known, state, verdict):
        if stable:
            supported = supported_cut(sample)
            cut = supported["cut"] if supported else None
        else:
            cut = ordinary_cut(sample)
        if cut is not None:
            return {"cut": cut, "source": name, "calibration": len(sample)}
    return {"cut": None, "source": "recent_absolute", "calibration": len(known)}


def replay(ledger, now):
    rows, _ = choose_scores(ledger, now)
    rows = rows.assign(percentile=np.nan, recent_absolute=False, relative=False, relative_stable=False)
    decisions = []
    for begin, batch in rows.groupby("block_start", sort=True):
        past = rows.loc[rows.timestamp.ge(begin - LOOKBACK) & rows.complete_at.lt(begin)].copy()
        assert past.timestamp.lt(begin).all()
        recent = criterion_table(past, require_expected_profit=False)
        known = past.assign(probability=past.percentile).loc[past.percentile.notna()]
        info = []
        for (state, verdict), group in batch.groupby(["market_regime", "verdict"], sort=False):
            source, reference = rank_reference(past, state, verdict)
            ranks = empirical_ranks(group.probability, reference.probability) if len(reference) else None
            absolute = group.probability.ge(recent[state]["cut"]).to_numpy()
            relative = percentile_cut(known, state, verdict, stable=False)
            stable = percentile_cut(known, state, verdict, stable=True)
            rows.loc[group.index, "recent_absolute"] = absolute
            for column, rule in (("relative", relative), ("relative_stable", stable)):
                accepted = ranks >= rule["cut"] if ranks is not None and rule["cut"] is not None else absolute
                rows.loc[group.index, column] = accepted
            if ranks is not None:
                rows.loc[group.index, "percentile"] = ranks
            info.append({"regime": state, "direction": verdict, "signals": len(group),
                         "reference_source": source, "reference_signals": len(reference),
                         "recent_absolute_cut": recent[state]["cut"], "relative": relative,
                         "relative_stable": stable})
        decisions.append({"block_start": begin.isoformat(), "matured_recent_signals": len(past),
                          "matured_ranked_signals": len(known),
                          "last_known": past.complete_at.max().isoformat() if len(past) else None,
                          "criteria": info})
    return rows, decisions


def nonoverlapping_entries(selected):
    chosen = []
    next_observable = None
    ordered = selected.sort_values(["timestamp", "probability", "ticker"], ascending=[True, False, True])
    for index, signal in ordered.timestamp.items():
        if next_observable is None or signal >= next_observable:
            chosen.append(index)
            next_observable = signal + MAX_SETTLEMENT_WINDOW
    return selected.loc[chosen]


def evaluate(ledger, now):
    rows, decisions = replay(ledger, now)
    control = rows.assign(reference=rows.probability)
    policies = {}
    absolute = rows.loc[rows.recent_absolute]
    for name in ("current_adaptive", "recent_absolute", "relative", "relative_stable"):
        chosen = rows.loc[rows[name]]
        spaced = nonoverlapping_entries(chosen)
        policies[name] = {
            **policy_report(rows, chosen, now),
            "same_count_original_score_rank": same_count(control, chosen),
            "nonoverlapping_outcome_windows": observed_target(spaced.logged_net),
            "added_vs_recent_absolute": len(chosen.index.difference(absolute.index)),
            "removed_vs_recent_absolute": len(absolute.index.difference(chosen.index)),
        }
    matched = rows.loc[rows.percentile.notna()].rename(columns={"logged_net": "net_pct"})
    return {
        "scored_signals": len(rows), "ranked_signals": len(matched),
        "matched_score_alignment": {
            name: score_win_order(matched, name, CONTEXT) for name in ("probability", "percentile")
        },
        "policies": policies, "decisions": decisions,
    }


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
        ledgers = score_ledgers(direct, movement, now)
    exchanges = ({venue: evaluate(rows, now) for venue, rows in ledgers.groupby("venue", sort=False)}
                 if not ledgers.empty else {})
    write_json(OUTPUT, {
        "stage": "research_only", "observed_at_kst": now.isoformat(), "target_win_rate": TARGET,
        "lookback_days": LOOKBACK.days,
        "protocol": "Keep all scoring models, signals, fill and costs unchanged. Express each out-of-fold forecast as its midrank within older settled forecasts of the same state and side, then same side or venue when sparse. Each reference uses at least 12 events across two forecast blocks. Cut selection uses only previously published ranks for already settled outcomes in the last 21 days. The stability variant checks each prior block omission. If rank or cut support is unavailable, use the recent absolute cut. All decisions precede the 3-day test block.",
        "nonoverlap_protocol": "Select the earliest admissible event, then wait at least 4h 22min for the maximum assumed fill, holding, and settlement window. For exact-time ties use the highest original probability and then ticker order. This is a sensitivity check for overlapping exposure.",
        "exchanges": exchanges,
    })
    for venue, result in exchanges.items():
        ranks = result["ranked_signals"]
        print(venue, "ranked", ranks, "of", result["scored_signals"], flush=True)
        for name, stats in result["policies"].items():
            print(venue, name, stats["all"], stats["same_count_original_score_rank"], flush=True)


if __name__ == "__main__":
    main()
