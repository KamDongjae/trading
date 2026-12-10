"""Test training recency and chronological selection of a score fit."""
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_opportunity_audit as opportunity
import score_entry_signal_model_audit as signal_model
from score_entry_context_calibration import weighted_windows
from score_entry_directional_model_audit import CONTEXT, same_count
from score_entry_market_context_fit_audit import cluster_weights
from score_entry_net_policy_audit import BLOCK, EXCHANGES, MIN_CALIBRATION, ROOT, TARGET, kst_now, observed_target, score_win_order
from score_entry_policy_stability_audit import START, choose_scores, policy_report, target_hit
from score_entry_relative_cut_audit import nonoverlapping_entries
from score_entry_signals import read_market
from simulation_review import write_json

OUTPUT = ROOT / "results/score_entry_recency_audit.json"
METHODS = {"reference": (None, False), "decay_7d": (7, False), "decay_21d": (21, False),
           "snapshot_balanced": (None, True), "decay_7d_balanced": (7, True)}


def fit_weights(rows, begin, days, balanced):
    if rows.empty or (days is None and not balanced):
        return None
    multiplier = cluster_weights(rows) if balanced else pd.Series(1., index=rows.index)
    if days is not None:
        age_days = (begin - rows.timestamp).dt.total_seconds() / 86400
        multiplier *= np.exp2(-age_days / days)
    return multiplier / multiplier.mean()


def effective_size(rows, weights):
    return float(len(rows)) if weights is None else float(weights.sum() ** 2 / weights.pow(2).sum())


def fits(train, begin, estimator):
    models, support = {}, {}
    for name, (days, balanced) in METHODS.items():
        weights = fit_weights(train, begin, days, balanced)
        models[name] = estimator(train, sample_weight=weights)
        support[name] = effective_size(train, weights)
    return models, support


def forecasts(data, venues, now, *, movement=False):
    estimator = opportunity.fit if movement else signal_model.fit
    candidates = data.loc[data.venue.isin(venues)]
    predictions, details = [], []
    for begin in pd.date_range(START, now, freq=BLOCK):
        test = candidates.loc[candidates.timestamp.between(begin, begin + BLOCK, inclusive="left")]
        if test.empty:
            continue
        train = data.loc[data.complete_at.lt(begin)]
        assert train.timestamp.lt(begin).all()
        models, pooled_support = fits(train, begin, estimator)
        if models["reference"] is None:
            continue
        for venue, batch in test.groupby("venue", sort=False):
            own = train.loc[train.venue.eq(venue)]
            local, local_support = fits(own, begin, estimator)
            result = batch.assign(block_start=begin)
            for name in METHODS:
                if movement:
                    fitted = opportunity.blend_movement(models[name], local[name], len(own), batch)
                    result[name] = fitted[:, 0] * fitted[:, 1]
                else:
                    result[name] = signal_model.blend(batch, models[name], local[name], len(own))[:, 0]
            details.append({"venue": venue, "block_start_kst": begin.isoformat(),
                            "last_settled_kst": train.complete_at.max().isoformat(),
                            "pooled_signals": len(train), "local_signals": len(own),
                            "pooled_effective_signals": pooled_support, "local_effective_signals": local_support})
            predictions.append(result)
    return pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(), details


def select_fit(past):
    ends = past.block_start.unique()
    if len(ends) < 2:
        return "reference", {}
    original = past.loc[past.reference_selected]
    eligible = []
    evidence = {}
    for name in list(METHODS)[1:]:
        alternative = past.loc[past[f"{name}_selected"]]
        spaced = nonoverlapping_entries(alternative.assign(probability=alternative[name]))
        if len(alternative) < MIN_CALIBRATION or alternative.block_start.nunique() < 2:
            continue
        differences = []
        robust = True
        for end in ends:
            alternative_net = alternative.loc[alternative.block_start.ne(end), "logged_net"]
            original_net = original.loc[original.block_start.ne(end), "logged_net"]
            differences.append(float(alternative_net.sum() - original_net.sum()))
            robust &= target_hit(alternative_net)
        worst = min(differences)
        incremental = float(alternative.logged_net.sum() - original.logged_net.sum())
        qualified = robust and worst > 0 and target_hit(spaced.logged_net) and incremental > 0
        evidence[name] = {"known_selected": len(alternative), "known_nonoverlapping": len(spaced),
                          "incremental_trade_return_sum_pct": incremental,
                          "worst_omitted_block_increment_pct": worst, "qualified": qualified}
        if qualified:
            eligible.append((worst, incremental, name))
    return (max(eligible)[2] if eligible else "reference"), evidence


def policy_stats(ledger, selected, now, rank):
    selected = selected.assign(probability=rank.loc[selected.index])
    spaced = nonoverlapping_entries(selected)
    report = policy_report(ledger, selected, now)
    return {**report, "nonoverlapping_4h": observed_target(spaced.logged_net),
            "reference_rank_at_same_count": same_count(ledger, selected)}


def evaluate(ledger, now):
    rows = ledger.copy()
    policies, quality = {}, {}
    known = rows.rename(columns={"logged_net": "net_pct"})
    weight = weighted_windows(known)
    for name in METHODS:
        scored, _ = choose_scores(rows.assign(probability=rows[name]), now)
        rows[f"{name}_selected"] = scored.current_adaptive
        policies[name] = policy_stats(rows, rows.loc[rows[f"{name}_selected"]], now, rows[name])
        quality[name] = {"winning_score_order": score_win_order(known, name, CONTEXT),
                         "window_weighted_brier": float(np.average((known[name] - known.net_pct.gt(0)) ** 2, weights=weight))}
    decisions, selected = [], []
    adopted_rank = rows.reference.copy()
    for begin, block in rows.groupby("block_start", sort=True):
        past = rows.loc[rows.complete_at.lt(begin)]
        assert past.timestamp.lt(begin).all()
        method, evidence = select_fit(past)
        picked = block.loc[block[f"{method}_selected"]]
        selected.extend(picked.index)
        adopted_rank.loc[block.index] = block[method]
        decisions.append({"block_start_kst": begin.isoformat(), "method": method, "calibrated_on": len(past),
                          "latest_settled_kst": past.complete_at.max().isoformat() if len(past) else None,
                          "entries": len(picked), "earlier_evidence": evidence})
    policies["earlier_evidence_switch"] = policy_stats(rows, rows.loc[selected], now, adopted_rank)
    return {"scored_signals": len(rows), "score_quality": quality, "policies": policies, "decisions": decisions}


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
        a, first = forecasts(pd.concat(direct, ignore_index=True), ("binance", "upbit"), now)
        b, second = forecasts(pd.concat(movement, ignore_index=True), ("bithumb",), now, movement=True)
        scores = pd.concat([a, b], ignore_index=True)
    exchanges = ({venue: evaluate(rows, now) for venue, rows in scores.groupby("venue", sort=False)}
                 if not scores.empty else {})
    write_json(OUTPUT, {
        "stage": "research_only", "observed_at_kst": now.isoformat(), "target_win_rate": TARGET,
        "protocol": "Compare unchanged fits with 7-day and 21-day training half-lives, equal snapshot/direction weight, and 7-day half-life combined with snapshot balancing. Half-lives are measured from the signal timestamp. Preprocessing, local mixture, historical fills, costs and venue models remain identical. Fit only before each block and calculate each score's usual adaptive regime cutoff from its own earlier settled forecasts. A switch uses only previously settled results with at least 12 admissions in two blocks. It must improve total net return after every omission of an earlier block and meet 55 percent with positive net there and in a nonoverlapping sample. Select by worst incremental net or continue with the reference.",
        "training": [*first, *second], "exchanges": exchanges,
    })
    for venue, report in exchanges.items():
        for name, policy in report["policies"].items():
            print(venue, name, policy["all"], "last", policy["latest_complete_block"], flush=True)


if __name__ == "__main__":
    main()
