"""Check whether Upbit score-crossing labels improve held-out final verdicts."""
import argparse

import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_score_trigger_audit as triggers
import score_entry_signal_model_audit as signal_model
from score_entry_archive_audit import CONTEXT
from score_entry_auxiliary_journal_audit import separate_intervals
from score_entry_directional_model_audit import same_count
from score_entry_net_policy_audit import (
    BLOCK, EXCHANGES, QUOTE_TOLERANCE, ROOT, TARGET, kst_now, performance, score_win_order,
)
from score_entry_policy_stability_audit import START, choose_scores, policy_report
from score_entry_regime_audit import study_signals
from score_entry_signals import read_market
from simulation_review import write_json
from upbit_entry_exit_quotes import recover_cached_exits

OUT = ROOT / "results/score_entry_upbit_trigger_transfer_audit.json"
VENUE = "upbit"
SCORES = ("reference", "pooled_and_local_transfer", "local_only_transfer")
FEATURE_TOLERANCE = pd.Timedelta(minutes=15)


def transfer_rows(source, market):
    columns = ["timestamp", "ticker", "verdict", "market_regime", "score", "logged_net", "complete_at"]
    earlier = market.drop(columns=["verdict", "regime"])
    events = source[columns].rename(columns={"timestamp": "signal_at"}).sort_values("signal_at")
    matches = pd.merge_asof(events, earlier, left_on="signal_at", right_on="timestamp", by="ticker",
                            direction="backward", tolerance=FEATURE_TOLERANCE)
    matches = matches.dropna(subset=["timestamp"]).copy()
    assert matches.timestamp.le(matches.signal_at).all()
    matches["long_score"] = matches.long_score.mask(matches.verdict.eq("LONG"), matches.score)
    matches["short_score"] = matches.short_score.mask(matches.verdict.eq("SHORT"), matches.score)
    rows = signal_model.feature_rows(VENUE, market, matches)
    return rows.assign(feature_at=rows.timestamp, timestamp=matches.signal_at)


def forecasts(canonical, auxiliary, upbit_test, now):
    ledger, decisions = [], []
    for begin in pd.date_range(START, now, freq=BLOCK):
        sample = upbit_test.loc[upbit_test.timestamp.between(begin, begin + BLOCK, inclusive="left")].copy()
        if sample.empty:
            continue
        prior = canonical.loc[canonical.complete_at.lt(begin)]
        own = prior.loc[prior.venue.eq(VENUE)]
        shared = signal_model.fit(prior)
        if shared is None:
            continue
        candidates = auxiliary.loc[auxiliary.complete_at.lt(begin)]
        assert prior.timestamp.lt(begin).all() and candidates.timestamp.lt(begin).all()
        extra = separate_intervals(own, candidates)
        local = signal_model.fit(own)
        sample["reference"] = signal_model.blend(sample, shared, local, len(own))[:, 0]
        if extra.empty:
            sample["pooled_and_local_transfer"] = sample.reference
            sample["local_only_transfer"] = sample.reference
        else:
            augmented = signal_model.fit(pd.concat((prior, extra), ignore_index=True))
            specialist = signal_model.fit(pd.concat((own, extra), ignore_index=True))
            sample["pooled_and_local_transfer"] = signal_model.blend(sample, augmented, specialist, len(own))[:, 0]
            sample["local_only_transfer"] = signal_model.blend(sample, shared, specialist, len(own))[:, 0]
        ledger.append(sample.assign(block_start=begin))
        latest = prior.complete_at.max()
        if not extra.empty:
            latest = max(latest, extra.complete_at.max())
        decisions.append({
            "block_kst": begin.isoformat(), "canonical_training": len(prior), "canonical_upbit_training": len(own),
            "eligible_auxiliary": len(candidates), "nonoverlapping_auxiliary": len(extra),
            "latest_used_outcome_kst": latest.isoformat(),
        })
    return (pd.concat(ledger, ignore_index=True) if ledger else pd.DataFrame()), decisions


def measure(rows, now):
    cohort = rows.assign(net_pct=rows.logged_net)
    alignment = {name: score_win_order(cohort, name, CONTEXT) for name in SCORES}
    comparisons = {}
    for name in SCORES:
        scored, rules = choose_scores(rows.assign(probability=rows[name]), now)
        policies = {}
        for policy in ("fixed_reference", "current_adaptive", "stable_adaptive_evidence_only"):
            picked = scored.loc[scored[policy]]
            policies[policy] = {
                **policy_report(scored, picked, now), "original_rank_at_same_count": same_count(rows, picked),
            }
        comparisons[name] = {"policies": policies, "thresholds": rules}
    return {"all_events": performance(rows.logged_net), "alignment": alignment, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    panels = []
    with threadpool_limits(limits=4):
        for venue in EXCHANGES:
            market = read_market(venue, now)
            canonical = signal_model.prepare(venue, now, market=market)
            panels.append(canonical)
            print(venue, "canonical entries", len(canonical), flush=True)
            if venue == VENUE:
                raw = study_signals(market, now)
                recovered, records = recover_cached_exits(raw, now, ROOT / "results")
                valid = recovered.assign(cached_exit=raw.net_pct.isna()).dropna(subset=["net_pct"]).assign(
                    complete_at=lambda r: r.target + QUOTE_TOLERANCE, logged_net=lambda r: r.net_pct,
                )
                sample = signal_model.feature_rows(VENUE, market, valid).assign(cached_exit=valid.cached_exit)
                cohort, trigger_stats = triggers.prepare(triggers.read_trigger_log(), venue, market, now)
                auxiliary = transfer_rows(cohort, market)
                repeated = pd.MultiIndex.from_frame(auxiliary[["timestamp", "ticker"]]).isin(
                    pd.MultiIndex.from_frame(sample[["timestamp", "ticker"]]),
                )
                auxiliary = auxiliary.loc[~repeated]
                print("auxiliary signals with prior features and distinct identity", len(auxiliary), flush=True)
        scored, history = forecasts(pd.concat(panels, ignore_index=True), auxiliary, sample, now)
    versions = {}
    if not scored.empty:
        tape = scored.loc[~scored.cached_exit]
        if not tape.empty:
            versions["collector_quote_only"] = measure(tape, now)
        versions["including_cached_official_exit"] = measure(scored, now)
    write_json(OUT, {
        "stage": "research_only", "observed_at_kst": now.isoformat(), "target_win_rate": TARGET,
        "protocol": "Keep canonical final-verdict test signals, next-quote fills, 4h exits, costs and direct-score recipe fixed. Use distinct earlier score-trigger signals only during model training, with a previously visible same-ticker quote within 15 minutes for features and the contemporaneous server score for the logged direction. Use only outcomes already settled before the 3-day forecast block. Exclude auxiliary windows overlapping earlier canonical Upbit or selected auxiliary windows on the same ticker. Compare the unchanged model to supplementing the pooled and Upbit fit, and supplementing only the Upbit fit. Preserve the mixture weight based on canonical training size. Cached official exits are held out of model fitting; the collector-only evaluation is the primary comparison.",
        "auxiliary": {**trigger_stats, "used_features_candidates": len(auxiliary),
                      "excluded_duplicate_identity": int(repeated.sum()), "after_join": performance(auxiliary.logged_net)},
        "cached_exit_recovery": records, "training": history, "evaluations": versions,
        "paired_scores": [{"signal_kst": r.timestamp.isoformat(), "ticker": r.ticker,
                           "state": r.market_regime, "side": r.verdict, "cached_exit": bool(r.cached_exit),
                           "net_4h_pct": float(r.logged_net),
                           "probabilities": {key: float(getattr(r, key)) for key in SCORES}}
                          for r in scored.itertuples()],
    })
    for key, report in versions.items():
        print(key, report["all_events"], report["alignment"], flush=True)
        for name, decision in report["comparisons"].items():
            current = decision["policies"]["current_adaptive"]
            print(name, current["all"], current["original_rank_at_same_count"], flush=True)


if __name__ == "__main__":
    main()
