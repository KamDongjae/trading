"""Compare recorded regimes with point-in-time market breadth and price movement."""
import argparse

import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_opportunity_audit as opportunity
import score_entry_signal_model_audit as signal_model
from score_entry_context import five_regimes
from score_entry_directional_model_audit import same_count
from score_entry_net_policy_audit import (
    EXCHANGES, HORIZON, QUOTE_TOLERANCE, ROOT, STATES, TARGET, kst_now, score_win_order,
)
from score_entry_policy_stability_audit import START, choose_scores, policy_report
from score_entry_signals import read_market
from simulation_review import write_json

OUT = ROOT / "results/score_entry_market_state_audit.json"
LOOKBACK = "7D"
MIN_REFERENCES = 48
QUOTE_COVERAGE = .80
PAST_TOLERANCE = pd.Timedelta(minutes=15)


def market_moves(current, quotes, offset, *, exit_quotes=False):
    reference = current.assign(target=current.timestamp + offset).sort_values("target")
    history = quotes.rename(columns={"timestamp": "matched_at", "price": "matched_price"})
    matched = pd.merge_asof(
        reference, history, left_on="target", right_on="matched_at", by="ticker",
        direction="nearest" if exit_quotes else "backward",
        tolerance=QUOTE_TOLERANCE if exit_quotes else PAST_TOLERANCE,
    )
    if exit_quotes:
        changes = 100 * (matched.matched_price / matched.price - 1)
    else:
        changes = 100 * (matched.price / matched.matched_price - 1)
    # Flat quotes contribute half a vote; absent matched quotes contribute no vote.
    breadth = changes.gt(0).astype(float).where(changes.ne(0), .5).where(changes.notna())
    return matched.assign(change=changes, breadth=breadth).groupby("timestamp").agg(
        matches=("change", "count"), median_move=("change", "median"), breadth=("breadth", "mean"),
    )


def reconstructed_states(market, events):
    quotes = market[["timestamp", "ticker", "price"]].sort_values("timestamp")
    counts = quotes.groupby("timestamp").size()
    expected = counts.rolling("6h", closed="left").max()
    expected = expected.where(expected.ge(counts), counts).where(expected.notna())
    complete = counts.ge(QUOTE_COVERAGE * expected)
    anchors = counts.index[complete]
    anchors = anchors[~anchors.floor("30min").duplicated()]
    times = anchors.union(pd.DatetimeIndex(events))
    current = quotes.loc[quotes.timestamp.isin(times)]
    threshold = QUOTE_COVERAGE * expected.reindex(times)
    moves1 = market_moves(current, quotes, -pd.Timedelta(hours=1))
    moves4 = market_moves(current, quotes, -pd.Timedelta(hours=4))
    moves1 = moves1.where(moves1.matches.ge(threshold), axis=0)
    moves4 = moves4.where(moves4.matches.ge(threshold), axis=0)
    fast = moves1.median_move.abs().where(moves1.index.isin(anchors)).rolling(
        LOOKBACK, closed="left", min_periods=MIN_REFERENCES,
    ).quantile(.90)
    slow = moves4.median_move.abs().where(moves4.index.isin(anchors)).rolling(
        LOOKBACK, closed="left", min_periods=MIN_REFERENCES,
    ).median()
    trend_up = moves4.median_move.gt(slow) & moves4.breadth.ge(.60)
    trend_down = moves4.median_move.lt(-slow) & moves4.breadth.le(.40)
    fast_up = moves1.median_move.gt(fast) & moves1.breadth.ge(.70)
    fast_down = moves1.median_move.lt(-fast) & moves1.breadth.le(.30)
    usable = fast.notna() & slow.notna() & moves1.median_move.notna() & moves4.median_move.notna()
    states = pd.Series("range", index=moves1.index).mask(trend_up, "up").mask(trend_down, "down")
    states = states.mask(fast_up, "surge").mask(fast_down, "crash").where(usable, "unknown")
    return states, anchors, expected


def describe_market(market, states, anchors, expected, now):
    labeled = pd.DataFrame({"state": five_regimes(market), "timestamp": market.timestamp})
    counts = labeled.value_counts().rename("votes").reset_index()
    recorded = counts.sort_values(["votes", "state"], ascending=[False, True]).drop_duplicates("timestamp")
    recorded = recorded.set_index("timestamp").state.reindex(anchors)
    rebuilt = states.reindex(anchors)
    both = recorded.ne("unknown") & rebuilt.ne("unknown")

    quotes = market[["timestamp", "ticker", "price"]]
    # Use one snapshot in each four-hour interval for the market movement readback.
    starts = anchors[~anchors.floor("4h").duplicated()]
    starts = starts[starts + HORIZON + QUOTE_TOLERANCE <= now]
    future = market_moves(quotes.loc[quotes.timestamp.isin(starts)], quotes, HORIZON, exit_quotes=True)
    future = future.median_move.where(future.matches.ge(QUOTE_COVERAGE * expected.reindex(future.index))).dropna()
    result = {}
    for name, series in (("recorded", recorded), ("rebuilt", rebuilt)):
        result[name] = {}
        for state in STATES:
            scores = future.loc[series.reindex(future.index).eq(state)]
            result[name][state] = {
                "snapshots": int(series.eq(state).sum()), "settled_market_windows": len(scores),
                "mean_next_4h_market_pct": float(scores.mean()) if len(scores) else None,
                "next_4h_positive_pct": float(100 * scores.gt(0).mean()) if len(scores) else None,
            }
    agreement = None if not both.any() else float(100 * rebuilt[both].eq(recorded[both]).mean())
    return {"snapshots_compared": int(both.sum()), "agreement_pct": agreement, "market_movement_by_state": result}


def relabel(rows, state):
    inferred = rows.timestamp.map(state)
    known = inferred.notna() & inferred.ne("unknown")
    labels = inferred.where(known, rows.market_regime)
    return rows.assign(market_regime=labels, **{f"regime_{name}": labels.eq(name).astype(int) for name in STATES})


def evaluate(ledger, state, retrained_scores, now):
    keys = ["venue", "timestamp", "ticker"]
    retrained_scores = retrained_scores[[*keys, "probability"]].rename(columns={"probability": "refit_probability"})
    ledger = ledger.merge(retrained_scores, on=keys, how="left", validate="one_to_one")
    assert ledger.refit_probability.notna().all()
    recorded, previous_cuts = choose_scores(ledger, now)
    alternative = ledger.timestamp.map(state)
    restored = alternative.notna() & alternative.ne("unknown")
    revised, new_cuts = choose_scores(ledger.assign(market_regime=alternative.where(restored, ledger.market_regime)), now)
    retrained, refit_cuts = choose_scores(revised.assign(probability=revised.refit_probability), now)
    matched_context = recorded.assign(reference=recorded.probability)
    policies = {}
    for policy in ("current_adaptive", "adaptive_regime_and_side", "stable_adaptive_evidence_only"):
        original = recorded.loc[recorded[policy]]
        candidate = revised.loc[revised[policy]]
        refit = retrained.loc[retrained[policy]]
        policies[policy] = {
            "recorded": policy_report(recorded, original, now),
            "rebuilt": policy_report(revised, candidate, now),
            "rebuilt_with_refit": policy_report(retrained, refit, now),
            "same_count_original_score_rank": same_count(matched_context, matched_context.loc[candidate.index]),
            "same_count_original_score_rank_vs_refit": same_count(matched_context, matched_context.loc[refit.index]),
            "added": len(candidate.index.difference(original.index)),
            "removed": len(original.index.difference(candidate.index)),
        }
    comparison = ledger.rename(columns={"logged_net": "net_pct"})
    context = ("block_start", "market_regime", "verdict")
    return {
        "scored_signals": len(ledger), "known_rebuilt_state": int(restored.sum()),
        "state_changes": int((restored & alternative.ne(ledger.market_regime)).sum()),
        "filled_unknown": int((restored & ledger.market_regime.eq("unknown")).sum()),
        "by_state": pd.crosstab(ledger.market_regime, revised.reindex(ledger.index).market_regime).to_dict(orient="index"),
        "score_alignment_same_original_regime": {
            name: score_win_order(comparison, column, context)
            for name, column in (("recorded", "probability"), ("rebuilt_with_refit", "refit_probability"))
        },
        "policies": policies, "decisions": {"recorded": previous_cuts, "rebuilt": new_cuts, "refit": refit_cuts},
    }


def score_ledgers(direct, movement, now, *, start=START):
    _, _, direct_scores = signal_model.evaluate(pd.concat(direct, ignore_index=True), start, now)
    _, _, movement_scores = opportunity.evaluate(pd.concat(movement, ignore_index=True), start, now)
    ledgers = []
    if not direct_scores.empty:
        ledgers.append(direct_scores.loc[direct_scores.venue.ne("bithumb")])
    if not movement_scores.empty:
        ledgers.append(movement_scores.loc[movement_scores.venue.eq("bithumb")].rename(
            columns={"block": "block_start", "p_logged": "probability"},
        ))
    return pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    market_audits, states = {}, {}
    with threadpool_limits(limits=4):
        direct, movement = [], []
        for venue in EXCHANGES:
            market = read_market(venue, now)
            direct.append(signal_model.prepare(venue, now, market=market))
            movement.append(opportunity.prepare(venue, now, market=market)[0])
            event_times = pd.Index(direct[-1].timestamp).union(pd.Index(movement[-1].timestamp)).unique()
            state, anchors, expected = reconstructed_states(market, event_times)
            states[venue] = state
            market_audits[venue] = describe_market(market, state, anchors, expected, now)
            print(venue, len(event_times), len(anchors), market_audits[venue]["agreement_pct"], flush=True)
        ledgers = score_ledgers(direct, movement, now)
        retrained = score_ledgers(
            [relabel(rows, states[venue]) for venue, rows in zip(EXCHANGES, direct)],
            [relabel(rows, states[venue]) for venue, rows in zip(EXCHANGES, movement)], now,
        )
    reports = {}
    for venue in EXCHANGES:
        reports[venue] = {"market": market_audits[venue]}
        if not ledgers.empty:
            rows = ledgers.loc[ledgers.venue.eq(venue)]
            if not rows.empty:
                reports[venue]["entries"] = evaluate(rows, states[venue], retrained.loc[retrained.venue.eq(venue)], now)
    result = {
        "observed_at_kst": now.isoformat(), "stage": "research_only", "target_win_rate": TARGET,
        "regime_protocol": "Use same-ticker quote pairs available at the snapshot, with at least 80% of the recent universe. For 1h fast moves, require the prior seven-day 90th percentile of absolute basket movement and 70% breadth. Otherwise, for 4h trends require the prior median absolute movement and 60% breadth. The rolling thresholds only use prior half-hour samples with at least 48 usable measurements. Insufficient reconstruction falls back to the logged state. Market direction labels use future quotes only in a separate four-hour readback.",
        "policy_protocol": "Use identical signals, fills and costs. First hold the scores unchanged when rebuilding the gate. Then refit the scores and the gate with rebuilt regimes. Both forecasts and cuts use only previously settled labels. The matched-count rank control uses the recorded regime and direction.",
        "exchanges": reports,
    }
    write_json(OUT, result)
    for venue, report in reports.items():
        for name, stats in report.get("entries", {}).get("policies", {}).items():
            print(venue, name, stats["recorded"]["all"], stats["rebuilt"]["all"],
                  stats["rebuilt_with_refit"]["all"], flush=True)


if __name__ == "__main__":
    main()
