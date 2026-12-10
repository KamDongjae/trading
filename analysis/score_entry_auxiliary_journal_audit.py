"""Test earlier confirmed journal signals as training data for the six-hour verdict model."""
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_opportunity_audit as opportunity
from score_entry_archive_audit import CONTEXT, EARLY, confirmed_journal
from score_entry_context import snapshot_regimes
from score_entry_directional_model_audit import same_count
from score_entry_net_policy_audit import (
    BLOCK, EXCHANGES, MIN_CALIBRATION, ROOT, TARGET, kst_now, performance, score_win_order,
)
from score_entry_policy_stability_audit import START, choose_scores, policy_report
from score_entry_relative_cut_audit import comparison_groups
from score_entry_signals import read_market
from simulation_review import write_json

VENUE = "bithumb"
OUT = ROOT / "results/score_entry_auxiliary_journal_audit.json"
SCORES = ("reference", "all_confirmed", "nonoverlapping")


def auxiliary_signals(market, outcomes):
    qualified = outcomes.loc[~outcomes.canonical.eq(True) & outcomes.tape_verdict.eq(outcomes.verdict)].copy()
    identity = ["timestamp", "ticker"]
    prices = ["target", "fill_price", "exit_price", "net_pct"]
    original = market.drop(columns="verdict")
    joined = qualified[[*identity, *prices, "verdict", "market_regime", "strength"]].merge(
        original, on=identity, how="inner", validate="one_to_one",
    )
    exact = joined.long_score.where(joined.verdict.eq("LONG"), joined.short_score)
    verified = joined.loc[np.isclose(exact, joined.strength, rtol=1e-7, atol=1e-8)].copy()
    if verified.market_regime.eq("unknown").any():
        states = market.assign(inferred=snapshot_regimes(market)).drop_duplicates("timestamp").set_index("timestamp")
        verified["market_regime"] = verified.market_regime.where(
            verified.market_regime.ne("unknown"), verified.timestamp.map(states.inferred).fillna("unknown"),
        )
    return opportunity.feature_outcomes(VENUE, market, verified), {
        "journal_only_with_tape_verdict": len(qualified), "matching_snapshot_score": len(verified),
    }


def separate_intervals(reference, added):
    """Keep older extra outcomes that do not share an observation window on the same ticker."""
    stable = {}
    for ticker, group in reference.groupby("ticker", sort=False):
        stable[ticker] = group[["timestamp", "complete_at"]]
    accepted = []
    for ticker, group in added.sort_values(["timestamp", "ticker"]).groupby("ticker", sort=False):
        primary = stable.get(ticker)
        previous_end = None
        for signal in group.itertuples():
            if previous_end is not None and signal.timestamp < previous_end:
                continue
            if primary is not None and (
                primary.timestamp.lt(signal.complete_at) & primary.complete_at.gt(signal.timestamp)
            ).any():
                continue
            accepted.append(signal.Index)
            previous_end = signal.complete_at
    return added.loc[accepted]


def probability(training, test, venue_training_n):
    pooled = opportunity.fit(training)
    if pooled is None:
        return None
    own = training.loc[training.venue.eq(VENUE)]
    forecast = opportunity.blend_movement(pooled, opportunity.fit(own), venue_training_n, test)
    return forecast.prod(axis=1)


def forecasts(canonical, auxiliary, now):
    rows, scores = [], []
    for begin in pd.date_range(EARLY, now, freq=BLOCK):
        sample = canonical.loc[canonical.venue.eq(VENUE)
                               & canonical.timestamp.between(begin, begin + BLOCK, inclusive="left")].copy()
        if sample.empty:
            continue
        train = canonical.loc[canonical.complete_at.lt(begin)]
        own = train.loc[train.venue.eq(VENUE)]
        extra = auxiliary.loc[auxiliary.complete_at.lt(begin)]
        assert train.timestamp.lt(begin).all() and extra.timestamp.lt(begin).all()
        assert not pd.MultiIndex.from_frame(extra[["ticker", "timestamp"]]).intersection(
            pd.MultiIndex.from_frame(own[["ticker", "timestamp"]]),
        ).size
        base = probability(train, sample, len(own))
        if base is None:
            continue
        single = separate_intervals(own, extra)
        sample["reference"] = base
        for key, addition in (("all_confirmed", extra), ("nonoverlapping", single)):
            sample[key] = (probability(pd.concat([train, addition], ignore_index=True), sample, len(own))
                           if len(addition) else base)
        rows.append(sample.assign(block_start=begin))
        scores.append({
            "block_start_kst": begin.isoformat(), "canonical_training_rows": len(train),
            "canonical_bithumb_training_rows": len(own), "confirmed_extra_training_rows": len(extra),
            "nonoverlapping_extra_training_rows": len(single),
            "latest_canonical_outcome": train.complete_at.max().isoformat(),
            "latest_extra_outcome": extra.complete_at.max().isoformat() if len(extra) else None,
        })
    return (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()), scores


def matched_coverage_cut(history, state, side, model):
    for source, known in comparison_groups(history, state, side):
        if len(known) < MIN_CALIBRATION or known.block_start.nunique() < 2:
            continue
        target = int(known[model].ge(TARGET).sum())
        ordered = np.sort(known.reference.to_numpy())[::-1]
        if target == 0:
            cut = np.nextafter(ordered[0], np.inf)
        elif target == len(known):
            cut = ordered[-1]
        else:
            cut = (ordered[target - 1] + ordered[target]) / 2
        return float(cut), source, len(known), target, int(known.reference.ge(cut).sum())
    return TARGET, "fixed_reference", 0, 0, 0


def coverage_benchmark(rows, model, now):
    accepted, decisions = [], []
    for begin, batch in rows.groupby("block_start", sort=True):
        history = rows.loc[rows.complete_at.lt(begin)]
        assert history.timestamp.lt(begin).all()
        for (state, side), sample in batch.groupby(["market_regime", "verdict"], sort=False):
            cut, source, n, target, calibration_kept = matched_coverage_cut(history, state, side, model)
            chosen = sample.loc[sample.reference.ge(cut)]
            accepted.append(chosen)
            decisions.append({"block_start_kst": begin.isoformat(), "state": state, "direction": side, "cut": cut,
                              "source": source, "calibration_signals": n, "target_calibration_count": target,
                              "actual_calibration_count": calibration_kept, "selected_test_signals": len(chosen)})
    scored = rows.assign(probability=rows.reference)
    choices = pd.concat(accepted) if accepted else scored.iloc[:0]
    return {"policy": policy_report(scored, choices, now), "decisions": decisions}


def compare(rows, now):
    common = rows.assign(net_pct=rows.logged_net)
    alignment = {name: score_win_order(common, name, CONTEXT) for name in SCORES}
    criteria = {}
    if not rows.empty:
        for model in SCORES:
            scored, decisions = choose_scores(rows.assign(probability=rows[model]), now)
            by_policy = {}
            for policy in ("fixed_reference", "current_adaptive", "stable_adaptive_evidence_only"):
                selected = scored.loc[scored[policy]]
                by_policy[policy] = {
                    **policy_report(scored, selected, now),
                    "canonical_model_rank_at_same_count": same_count(rows, selected),
                }
            criteria[model] = {"policies": by_policy, "decisions": decisions}
    benchmarks = {model: coverage_benchmark(rows, model, now) for model in SCORES[1:]} if len(rows) else {}
    return {"available": len(rows), "rank_alignment": alignment, "criteria": criteria,
            "coverage_calibrated_canonical_scores": benchmarks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    with threadpool_limits(limits=4):
        canonical = []
        for venue in EXCHANGES:
            market = read_market(venue, now)
            rows, _ = opportunity.prepare(venue, now, market=market)
            canonical.append(rows)
            print(venue, "canonical", len(rows), flush=True)
            if venue == VENUE:
                _, outcomes = confirmed_journal(venue, market, now)
                auxiliary, source = auxiliary_signals(market, outcomes)
                print("confirmed extra", len(auxiliary), flush=True)
        predictions, training = forecasts(pd.concat(canonical, ignore_index=True), auxiliary, now)
    report = {
        "stage": "research_only", "venue": VENUE, "observed_at_kst": now.isoformat(), "target_win_rate": TARGET,
        "protocol": "Compare the existing Bithumb movement/direction score with versions trained on either all confirmed extra one-hour-rearm journal events or a subset whose same-ticker outcome windows do not overlap canonical training or one another. Auxiliary events require timestamp, tape verdict, displayed price and score agreement. All model fitting uses only settled prior labels. Hold the canonical six-hour test events, input features, outcomes, costs, fit recipe and venue weighting fixed. The main period uses October 23 and later forecasts for cutoff calibration; the earlier period is reported separately.",
        "coverage_benchmark_protocol": "For each future 3-day block, find a cutoff for the canonical score that approximately reproduces the count selected by each augmented model at 55 on only the already settled preceding forecasts. Calibrate within the same state and direction, falling back to the same direction or venue with at least 12 rows across two blocks. Keep the original 55 cutoff when no preceding reference qualifies. Ties can cause different calibration counts. No future entry count or outcomes are used.",
        "auxiliary_source": {**source, "all_outcomes": performance(auxiliary.logged_net),
                             "before_oct23": performance(auxiliary.loc[auxiliary.timestamp.lt(START), "logged_net"])},
        "training": training, "periods": {},
    }
    if not predictions.empty:
        report["periods"] = {
            "before_oct23": compare(predictions.loc[predictions.timestamp.lt(START)], now),
            "since_oct23": compare(predictions.loc[predictions.timestamp.ge(START)], now),
        }
    write_json(OUT, report)
    for period, diagnostics in report["periods"].items():
        print(period, diagnostics["rank_alignment"], flush=True)
        for model, data in diagnostics["criteria"].items():
            row = data["policies"]["current_adaptive"]
            print(model, row["all"], row["canonical_model_rank_at_same_count"], flush=True)
        for model, data in diagnostics["coverage_calibrated_canonical_scores"].items():
            print("past-coverage benchmark", model, data["policy"]["all"], flush=True)


if __name__ == "__main__":
    main()
