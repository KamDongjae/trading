"""Replay direction-specific 4h score models against the current score at equal costs."""
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_opportunity_audit as opportunity
import score_entry_signal_model_audit as signal_model
from score_entry_net_policy_audit import BLOCK, ROOT, STATES, TARGET, kst_now, performance, score_win_order
from score_entry_policy_stability_audit import START, choose_scores, policy_report
from simulation_review import write_json

OUTPUT = ROOT / "results/score_entry_directional_model_audit.json"
CONTEXT = ("block_start", "market_regime", "verdict")
SHRINKAGE = 48


def side_fit(data, movement):
    if movement:
        data = data.loc[data.cost_sized_move]
        classifier = opportunity.fit_classifier(data, signal_model.FIELD_NAMES, "logged_winner")
    else:
        fitted = signal_model.fit(data)
        classifier = fitted[0] if fitted is not None else None
    return classifier, len(data)


def side_probabilities(rows, reference, shared, local):
    classifier, pooled_n = shared
    if classifier is None:
        return reference.copy()
    features = rows[list(signal_model.FIELD_NAMES)]
    split = classifier.predict_proba(features)[:, 1]
    own, own_n = local
    if own is not None:
        weight = own_n / (own_n + SHRINKAGE)
        split = (1 - weight) * split + weight * own.predict_proba(features)[:, 1]
    weight = pooled_n / (pooled_n + SHRINKAGE)
    return (1 - weight) * reference + weight * split


def forecast(data, venues, start, now, *, movement=False):
    fit = opportunity.fit if movement else signal_model.fit
    history, boundaries = [], []
    for begin in pd.date_range(start, now, freq=BLOCK):
        batch = data.loc[data.venue.isin(venues) & data.timestamp.between(begin, begin + BLOCK, inclusive="left")]
        if batch.empty:
            continue
        train = data.loc[data.complete_at.lt(begin)]
        assert train.timestamp.lt(begin).all()
        base = fit(train)
        if base is None:
            continue
        shared = {side: side_fit(train.loc[train.verdict.eq(side)], movement)
                  for side in batch.verdict.unique()}
        for venue, signals in batch.groupby("venue", sort=False):
            own = train.loc[train.venue.eq(venue)]
            local_base = fit(own)
            if movement:
                prediction = opportunity.blend_movement(base, local_base, len(own), signals)
                chance_to_move, reference = prediction.T
            else:
                reference = signal_model.blend(signals, base, local_base, len(own))[:, 0]
                chance_to_move = np.ones(len(signals))
            scored = signals.assign(reference=reference, chance_to_move=chance_to_move, block_start=begin)
            scored["directional"] = scored.reference
            samples = {}
            for side, group in scored.groupby("verdict", sort=False):
                local = side_fit(own.loc[own.verdict.eq(side)], movement)
                scored.loc[group.index, "directional"] = side_probabilities(
                    group, group.reference.to_numpy(), shared[side], local,
                )
                samples[side] = {"pooled": shared[side][1], "same_venue": local[1],
                                 "has_side_model": shared[side][0] is not None}
            for column in ("reference", "directional"):
                scored[column] *= scored.chance_to_move
            history.append(scored)
            boundaries.append({"start_kst": begin.isoformat(), "venue": venue,
                               "training_outcomes": len(train),
                               "last_known": train.complete_at.max().isoformat(),
                               "side_training_outcomes": samples})
    return pd.concat(history, ignore_index=True) if history else pd.DataFrame(), boundaries


def alignment(ledger):
    records = ledger.rename(columns={"logged_net": "net_pct"})

    def compare(rows):
        return {name: score_win_order(rows, name, CONTEXT)
                for name in ("incumbent_score", "reference", "directional")}

    return {
        "all": compare(records),
        "by_side": {side: compare(records.loc[records.verdict.eq(side)]) for side in ("LONG", "SHORT")},
        "by_regime": {state: compare(records.loc[records.market_regime.eq(state)]) for state in STATES},
        "leave_one_block_out": {start.isoformat(): compare(records.loc[records.block_start.ne(start)])
                                for start in records.block_start.unique()},
    }


def same_count(reference, selected):
    controls = []
    for (start, state, side), sample in selected.groupby(list(CONTEXT)):
        pool = reference.loc[reference.block_start.eq(start) & reference.market_regime.eq(state)
                             & reference.verdict.eq(side)]
        controls.append(pool.sort_values(["reference", "timestamp", "ticker"],
                                         ascending=[False, True, True]).head(len(sample)).logged_net)
    return performance(pd.concat(controls) if controls else pd.Series(dtype=float))


def evaluate(ledger, now):
    if ledger.empty:
        return {}
    reports = {}
    for venue, group in ledger.groupby("venue", sort=False):
        # Each score stream learns its own thresholds from already available outcomes.
        base, reference_cuts = choose_scores(group.assign(probability=group.reference), now)
        split, directional_cuts = choose_scores(group.assign(probability=group.directional), now)
        policies = {}
        for name in ("fixed_reference", "current_adaptive", "stable_adaptive_evidence_only"):
            previous = base.loc[base[name]]
            candidate = split.loc[split[name]]
            policies[name] = {
                "reference": policy_report(base, previous, now),
                "directional": policy_report(split, candidate, now),
                "reference_rank_at_same_count_by_block_regime_and_side": same_count(base, candidate),
                "added_entries": len(candidate.index.difference(previous.index)),
                "removed_entries": len(previous.index.difference(candidate.index)),
            }
        reports[venue] = {
            "matched_signals": len(group), "alignment": alignment(group), "policies": policies,
            "criteria": {"reference": reference_cuts, "directional": directional_cuts},
        }
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    with threadpool_limits(limits=4):
        scores, training = [], []
        for prepare, venues, movement in (
            (signal_model.prepare, ("binance", "upbit"), False),
            (lambda venue, cutoff: opportunity.prepare(venue, cutoff)[0], ("bithumb",), True),
        ):
            batches = []
            for venue in signal_model.EXCHANGES:
                batch = prepare(venue, now)
                print("Loaded", venue, len(batch), "movement" if movement else "direct", flush=True)
                batches.append(batch)
            predicted, sources = forecast(pd.concat(batches, ignore_index=True), venues, START, now, movement=movement)
            scores.append(predicted)
            training.extend(sources)
    reports = evaluate(pd.concat(scores, ignore_index=True), now)
    result = {
        "observed_at_kst": now.isoformat(), "target_win_rate": TARGET, "stage": "research_only",
        "protocol": "Same signal, fill and cost as the reference, with 3-day chronological forecasts and only already settled training labels. A side-specific fit uses only the observed trade side and shrinks toward the existing score. For Bithumb the movement head stays the same and the direction head is split. Policy cuts are learned separately on matured out-of-fold scores. The fixed policy uses the same 55% score cut. The matched-count rank check retrospectively matches each block, state and side.",
        "training": training, "exchanges": reports,
    }
    write_json(OUTPUT, result)
    for venue, report in reports.items():
        print(venue, "alignment", report["alignment"]["all"], flush=True)
        for name, row in report["policies"].items():
            print(venue, name, row["reference"]["all"], row["directional"]["all"],
                  row["added_entries"], row["removed_entries"], flush=True)


if __name__ == "__main__":
    main()
