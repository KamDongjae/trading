"""Learn score order directly from settled winner/loser pairs at equal entry counts."""
import argparse

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_opportunity_audit as opportunity
import score_entry_signal_model_audit as signal_model
from score_entry_directional_model_audit import CONTEXT
from score_entry_market_state_audit import score_ledgers
from score_entry_net_policy_audit import BLOCK, EXCHANGES, ROOT, TARGET, kst_now, observed_target, score_win_order
from score_entry_policy_stability_audit import START, choose_scores, policy_report
from score_entry_relative_cut_audit import MAX_SETTLEMENT_WINDOW, nonoverlapping_entries
from score_entry_signals import read_market
from simulation_review import write_json

OUTPUT = ROOT / "results/score_entry_pair_rank_audit.json"
FIELDS = list(signal_model.FIELD_NAMES)
METHODS = {"paired_3day_context": "block_start", "paired_4h22m_context": "window"}
SNAPSHOT = ("timestamp", "market_regime", "verdict")
MIN_COMPARABLE_GROUPS = 6


def training_pairs(rows, values, time_key):
    differences, weights = [], []
    for _, group in rows.groupby(["venue", time_key, "market_regime", "verdict"], sort=False):
        win = group.logged_net.gt(0).to_numpy()
        if not win.any() or win.all():
            continue
        winners, losers = values[group.index[win]], values[group.index[~win]]
        pairs = (winners[:, None] - losers[None, :]).reshape(-1, values.shape[1])
        differences.append(pairs)
        weights.append(np.full(len(pairs), .5 / len(pairs)))
    return differences, weights


def fit(train, time_key, transformed):
    differences, weights = training_pairs(train, transformed, time_key)
    groups, pairs = len(differences), sum(map(len, differences))
    if groups < MIN_COMPARABLE_GROUPS:
        return None, groups, pairs
    positive = np.concatenate(differences)
    ranker = LogisticRegression(fit_intercept=False, C=.5, max_iter=300)
    ranker.fit(np.concatenate([positive, -positive]), np.repeat([1, 0], pairs),
               sample_weight=np.tile(np.concatenate(weights), 2))
    return ranker, groups, pairs


def forecast(training, reference):
    rows = reference.copy()
    for name in METHODS:
        rows[name] = np.nan
        rows[f"{name}_blend"] = np.nan
    status = []
    for begin, batch in rows.groupby("block_start", sort=True):
        train = training.loc[training.complete_at.lt(begin)].reset_index(drop=True)
        assert train.timestamp.lt(begin).all()
        if train.empty:
            continue
        transform = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                  StandardScaler())
        transformed = transform.fit_transform(train[FIELDS])
        future = transform.transform(batch[FIELDS])
        current_log_odds = logit(batch.probability.clip(1e-6, 1 - 1e-6))
        options = {}
        for name, key in METHODS.items():
            model, groups, pairs = fit(train, key, transformed)
            options[name] = {"comparable_groups": groups, "training_win_loss_pairs": pairs, "fitted": model is not None}
            if model is None:
                continue
            margin = model.decision_function(future)
            rows.loc[batch.index, name] = margin
            rows.loc[batch.index, f"{name}_blend"] = current_log_odds + .5 * margin
        status.append({"block_start_kst": begin.isoformat(), "latest_known_outcome_kst": train.complete_at.max().isoformat(),
                       "earlier_signals": len(train), "models": options})
    return rows, status


def equal_count(rows, selected, key, score):
    counts = selected.groupby(list(key), sort=False).size()
    scores = [score] if score == "probability" else [score, "probability"]
    work = rows.sort_values([*scores, "timestamp", "ticker"], ascending=[False] * len(scores) + [True, True])
    rank = work.groupby(list(key), sort=False).cumcount()
    limit = counts.reindex(work.set_index(list(key)).index, fill_value=0).to_numpy()
    kept = work.loc[rank.lt(limit)]
    assert kept.groupby(list(key)).size().sort_index().equals(counts.sort_index())
    return kept


def paired_selection(rows, adaptive, now, name, context):
    selected = equal_count(rows, adaptive, context, name)
    original = equal_count(rows, adaptive, context, "probability")
    before = original.index.difference(selected.index)
    after = selected.index.difference(original.index)
    assert len(before) == len(after)
    strata = rows.groupby(list(context)).size()
    budget = adaptive.groupby(list(context)).size().reindex(strata.index, fill_value=0)
    return {"candidate": policy_report(rows, selected, now), "original": policy_report(rows, original, now),
            "groups_with_partial_budget": int((budget.gt(0) & budget.lt(strata)).sum()),
            "swaps": len(after), "candidate_only": observed_target(rows.loc[after, "logged_net"]),
            "original_only": observed_target(rows.loc[before, "logged_net"]),
            "candidate_nonoverlapping_4h": observed_target(nonoverlapping_entries(selected.assign(probability=selected[name])).logged_net),
            "original_nonoverlapping_4h": observed_target(nonoverlapping_entries(original).logged_net)}


def evaluate(rows, now):
    baseline, _ = choose_scores(rows, now)
    report = {}
    for name in (*METHODS, *(f"{m}_blend" for m in METHODS)):
        eligible = baseline.loc[baseline[name].notna()]
        if eligible.empty:
            continue
        adaptive = eligible.loc[eligible.current_adaptive]
        settled = eligible.rename(columns={"logged_net": "net_pct"})
        crowded = adaptive.loc[adaptive.duplicated(list(SNAPSHOT), keep=False)]
        one_slot = (paired_selection(crowded, crowded.drop_duplicates(list(SNAPSHOT)), now, name, SNAPSHOT)
                    if not crowded.empty else None)
        report[name] = {
            "common_signals": len(eligible),
            "same_block_state_side_order": {m: score_win_order(settled, m, CONTEXT) for m in ("probability", name)},
            "same_snapshot_state_side_order": {m: score_win_order(settled, m, SNAPSHOT) for m in ("probability", name)},
            "exact_snapshot_count": paired_selection(eligible, adaptive, now, name, SNAPSHOT),
            "one_slot_in_crowded_snapshot": one_slot,
            "block_count_retrospective": paired_selection(eligible, adaptive, now, name, CONTEXT),
        }
    return {"scored_signals": len(rows), "models": report}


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
        reference = score_ledgers(direct, movement, now)
        training = pd.concat([m if venue == "bithumb" else d for venue, d, m in zip(EXCHANGES, direct, movement)],
                             ignore_index=True)
        training["block_start"] = START + ((training.timestamp - START) // BLOCK) * BLOCK
        training["window"] = training.timestamp.dt.floor(MAX_SETTLEMENT_WINDOW)
        scored, history = forecast(training, reference) if not reference.empty else (reference, [])
    reports = ({venue: evaluate(rows, now) for venue, rows in scored.groupby("venue", sort=False)}
               if not scored.empty else {})
    write_json(OUTPUT, {
        "stage": "research_only", "observed_at_kst": now.isoformat(), "target_win_rate": TARGET,
        "protocol": "Fit difference-based logistic ranks to pairs of a higher-than-zero 4h net signal and a nonwinning signal with the same venue, market state, direction and time bucket. Each mixed group has total training weight one. Fit using only outcomes settled before each three-day test block, with the original costs and signals. The blend adds half the rank margin to original log odds. Exact snapshot comparison preserves the original adaptive entry count in each current snapshot, state and direction. A one-slot diagnostic only uses snapshots with multiple baseline-accepted signals within the same state and side. The full three-day block ranking uses hindsight across separate snapshots. All comparisons use the common settled signal set.",
        "training": history, "exchanges": reports,
    })
    for venue, report in reports.items():
        for name, item in report["models"].items():
            for scope in ("exact_snapshot_count", "one_slot_in_crowded_snapshot", "block_count_retrospective"):
                p = item[scope]
                if p is not None:
                    print(venue, name, scope, p["swaps"], p["candidate"]["all"], p["original"]["all"], flush=True)


if __name__ == "__main__":
    main()
