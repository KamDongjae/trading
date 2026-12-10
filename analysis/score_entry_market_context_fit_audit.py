"""Validate continuous market context and equal snapshot contribution to score fitting."""
import argparse

import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_signal_model_audit as signal_model
from score_entry_auxiliary_journal_audit import matched_coverage_cut
from score_entry_directional_model_audit import CONTEXT, same_count
from score_entry_market_state_audit import QUOTE_COVERAGE, market_moves
from score_entry_net_policy_audit import BLOCK, EXCHANGES, ROOT, STATES, TARGET, kst_now, score_win_order
from score_entry_policy_stability_audit import START, choose_scores, policy_report
from score_entry_signals import read_market
from simulation_review import write_json

OUTPUT = ROOT / "results/score_entry_market_context_fit_audit.json"
CONTEXT_FIELDS = ("signed_median_1h", "signed_breadth_1h", "signed_median_4h", "signed_breadth_4h")
NEW_FIELDS = (*signal_model.FIELD_NAMES, *CONTEXT_FIELDS)
METHODS = {
    "reference": (signal_model.FIELD_NAMES, False),
    "market_context": (NEW_FIELDS, False),
    "balanced_snapshots": (signal_model.FIELD_NAMES, True),
    "market_context_balanced": (NEW_FIELDS, True),
}


def market_context(rows, market):
    quotes = market[["timestamp", "ticker", "price"]].sort_values("timestamp")
    counts = quotes.groupby("timestamp").size()
    earlier_max = counts.rolling("6h", closed="left").max()
    expected = earlier_max.where(earlier_max.gt(counts), counts)
    current = quotes.loc[quotes.timestamp.isin(rows.timestamp)]
    side = rows.verdict.map({"LONG": 1, "SHORT": -1})
    result = rows.copy()
    for hours in (1, 4):
        moves = market_moves(current, quotes, -pd.Timedelta(hours=hours))
        enough = moves.matches.ge(QUOTE_COVERAGE * expected.reindex(moves.index))
        visible = moves.where(enough, axis=0)
        result[f"signed_median_{hours}h"] = side * rows.timestamp.map(visible.median_move)
        result[f"signed_breadth_{hours}h"] = side * (2 * rows.timestamp.map(visible.breadth) - 1)
    return result


def cluster_weights(train):
    # Each venue/snapshot/direction contributes the same total fitting weight.
    sizes = train.groupby(["venue", "timestamp", "verdict"]).ticker.transform("size")
    weights = 1 / sizes
    return weights / weights.mean()


def fit(train, fields, balanced):
    weights = cluster_weights(train) if balanced and not train.empty else None
    return signal_model.fit(train, fields=fields, sample_weight=weights)


def forecasts(data, now):
    history, details = [], []
    for begin in pd.date_range(START, now, freq=BLOCK):
        test = data.loc[data.venue.isin(("binance", "upbit"))
                        & data.timestamp.between(begin, begin + BLOCK, inclusive="left")].copy()
        if test.empty:
            continue
        train = data.loc[data.complete_at.lt(begin)]
        assert train.timestamp.lt(begin).all()
        pooled = {name: fit(train, fields, weighted) for name, (fields, weighted) in METHODS.items()}
        if pooled["reference"] is None:
            continue
        for venue, sample in test.groupby("venue"):
            local = train.loc[train.venue.eq(venue)]
            for name, (fields, balanced) in METHODS.items():
                local_model = fit(local, fields, balanced)
                scores = signal_model.blend(sample, pooled[name], local_model, len(local), fields=fields)
                test.loc[sample.index, name] = scores[:, 0]
        sizes = train.groupby(["venue", "timestamp", "verdict"]).size()
        details.append({"block_start_kst": begin.isoformat(),
                        "latest_known_outcome_kst": train.complete_at.max().isoformat(),
                        "training_rows": len(train), "snapshot_direction_groups": len(sizes),
                        "largest_training_group": int(sizes.max())})
        history.append(test.assign(block_start=begin))
    return (pd.concat(history, ignore_index=True) if history else pd.DataFrame()), details


def calibrated_balanced_threshold(rows, now):
    baseline, _ = choose_scores(rows.assign(probability=rows.reference), now)
    source = baseline.assign(reference=baseline.balanced_snapshots,
                             original_admission=baseline.current_adaptive.astype(float))
    selected, decisions = [], []
    for begin, batch in source.groupby("block_start", sort=True):
        past = source.loc[source.complete_at.lt(begin)]
        assert past.timestamp.lt(begin).all()
        for (state, direction), group in batch.groupby(["market_regime", "verdict"], sort=False):
            cut, scope, support, target, matched = matched_coverage_cut(past, state, direction, "original_admission")
            ready = 0 < target < support
            kept = group.loc[group.reference.ge(cut) if ready else group.current_adaptive]
            selected.append(kept)
            decisions.append({"block_start_kst": begin.isoformat(), "market_regime": state, "direction": direction,
                              "scope": scope if ready else "original_admission",
                              "balanced_score_cut": cut if ready else None, "calibration_signals": support,
                              "baseline_calibration_count": target, "matched_calibration_count": matched,
                              "entries": len(kept)})
    chosen = pd.concat(selected) if selected else baseline.iloc[:0]
    return {**policy_report(baseline, chosen, now), "reference_rank_at_same_count": same_count(rows, chosen),
            "decisions": decisions}


def evaluate(rows, now):
    shared = rows.rename(columns={"logged_net": "net_pct"})
    policies = {}
    for name in METHODS:
        scored, cuts = choose_scores(rows.assign(probability=rows[name]), now)
        selected = {}
        for policy in ("fixed_reference", "current_adaptive", "stable_adaptive_evidence_only"):
            chosen = scored.loc[scored[policy]]
            selected[policy] = {**policy_report(scored, chosen, now),
                                "reference_rank_at_same_count": same_count(rows, chosen)}
        policies[name] = {"policies": selected, "thresholds": cuts}
    return {
        "signals": len(rows), "models": policies,
        "feature_support": {c: int(rows[c].notna().sum()) for c in CONTEXT_FIELDS},
        "rank_alignment": {name: score_win_order(shared, name, CONTEXT) for name in METHODS},
        "rank_by_side": {side: {name: score_win_order(shared.loc[shared.verdict.eq(side)], name, CONTEXT)
                                for name in METHODS} for side in ("LONG", "SHORT")},
        "rank_by_regime": {state: {name: score_win_order(shared.loc[shared.market_regime.eq(state)], name, CONTEXT)
                                    for name in METHODS} for state in STATES},
        "balanced_calibrated_to_original_coverage": calibrated_balanced_threshold(rows, now),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    with threadpool_limits(limits=4):
        batches = []
        for venue in EXCHANGES:
            tape = read_market(venue, now)
            observed = signal_model.prepare(venue, now, market=tape)
            batches.append(market_context(observed, tape))
            print(venue, len(observed), "with 1h/4h", batches[-1].signed_median_1h.notna().sum(),
                  batches[-1].signed_median_4h.notna().sum(), flush=True)
        predictions, training = forecasts(pd.concat(batches, ignore_index=True), now)
    reports = ({venue: evaluate(rows, now) for venue, rows in predictions.groupby("venue", sort=False)}
               if not predictions.empty else {})
    write_json(OUTPUT, {
        "stage": "research_only", "observed_at_kst": now.isoformat(), "target_win_rate": TARGET,
        "protocol": "Keep the existing direct model, costs, signals, chronological blocks and venue mixture unchanged. Add direction-aligned market median return and breadth over 1h and 4h using only current and earlier same-ticker quotes with at least 80 percent coverage. Separately, equalize the fitting loss contribution of each venue/snapshot/direction group without changing imputation or scaling. Compare the variants against the original score on the same test signals and at matched counts by block, market state and direction.",
        "coverage_protocol": "For the balanced-only score, use an earlier settled cohort to match the counts admitted by the original adaptive policy, keeping a fixed cutoff in each next block. Fit within earlier state and direction, with the existing side and venue fallbacks. If the earlier cohort has no support or admits all or none, keep the original policy for that group.",
        "training": training, "exchanges": reports,
    })
    for venue, item in reports.items():
        for name, model in item["models"].items():
            result = model["policies"]["current_adaptive"]
            print(venue, name, result["all"], result["reference_rank_at_same_count"], flush=True)
        matched = item["balanced_calibrated_to_original_coverage"]
        print(venue, "balanced with past coverage", matched["all"], matched["reference_rank_at_same_count"], flush=True)


if __name__ == "__main__":
    main()
