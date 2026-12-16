"""Price same-side alternatives ranked by the frozen joint four-hour score."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_training_holdout as holdout
import score_entry_binance_candle_funded_outcome_offsets_paper as observer
import score_entry_binance_candle_range_positioning_confirmation as range_test
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, CROSS, SEVERITY, ARCHIVE = holdout.REF, holdout.STUDY, holdout.CROSS, holdout.SEVERITY, holdout.ARCHIVE
PAPER = observer.baseline_paper
OUT = observer.replay.OUT.with_stem("score_entry_binance_candle_joint_candidate_depth_replay")
RECEIPTS = OUT.parent / ".cache/binance_joint_candidate_depth_receipts.json"
FRESH = "unused_2026_candidate_depth"
METHODS = ("highest_joint_score", "higher_by_2_5_points")
FIXED = "original_nominees"
SLOTS = ["signal_at", "verdict"]
SCORE_CUTS = (*observer.replay.CUTS, TARGET)
MIN_GAP = .025


def choose(scores):
    first = scores.loc[scores.raw_rank.eq(1)].sort_values(["probability", "contract"], ascending=[False, True]).drop_duplicates(SLOTS)
    candidates = scores.sort_values(["probability", "raw_rank", "contract"], ascending=[False, True, True]).drop_duplicates(SLOTS)
    control = first.set_index(SLOTS, drop=False)
    challengers = candidates.set_index(SLOTS, drop=False).reindex(control.index)
    advantage = challengers.probability - control.probability
    variants = {FIXED: control.reset_index(drop=True)}
    for name, threshold in zip(METHODS, (0., MIN_GAP), strict=True):
        changed = challengers.contract.ne(control.contract) & advantage.gt(threshold)
        variants[name] = pd.concat([control.loc[~changed], challengers.loc[changed]]).reindex(control.index).reset_index(drop=True)
    return variants


def freeze(used, cohorts, parent, baseline, plan, sources, terms):
    observed = kst_now()
    states = STUDY.PAYOFF.funded.market_history(observed, start=REF.START)
    fresh, available = holdout.reserve(states, used, min(observed, pd.Timestamp(parent["metadata"]["registered_at_kst"])))
    known_clocks = [REF.PARSE(pd.DataFrame(report["plan"]["clocks"])).assign(cohort=cohort) for cohort, report in cohorts.items()]
    clocks = pd.concat([*known_clocks, fresh.assign(cohort=FRESH)], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    print("Same-clock candidate menu", clocks.groupby(["cohort", "market_regime"]).size().to_dict(), flush=True)
    features = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK], since=REF.START,
                                          supplemental=CROSS.measurements)
    rated = CROSS.design(features, states).drop(columns="cohort").merge(clocks[["signal_at", "cohort"]], on="signal_at", validate="many_to_one")
    with threadpool_limits(limits=2):
        universe = CROSS.rate_candidates(parent["raw_models"], rated)
    ranked = universe.loc[universe.probability.ge(PAPER.RAW_FLOOR)].sort_values(
        [*SLOTS, "probability", "contract"], ascending=[True, True, False, True])
    ranked = ranked.assign(raw_rank=ranked.groupby(SLOTS).cumcount() + 1)
    menu = ranked.loc[ranked.raw_rank.le(3)].sort_values(REF.KEYS).reset_index(drop=True)
    for cohort, report in cohorts.items():
        earlier = REF.PARSE(pd.DataFrame(report["plan"]["nominees"])).sort_values(REF.KEYS).reset_index(drop=True)
        reproduced = menu.loc[menu.cohort.eq(cohort) & menu.raw_rank.eq(1)].reset_index(drop=True)
        identity, probabilities = [*REF.KEYS, "verdict"], ["probability", "price_up_probability", "price_down_probability"]
        if not earlier[identity].equals(reproduced[identity]) or not np.allclose(earlier[probabilities], reproduced[probabilities], rtol=0., atol=1.e-10):
            raise ValueError("The menu must reproduce the already sealed top candidate at each earlier clock")
    native = menu.price_up_probability.where(menu.verdict.eq("LONG"), menu.price_down_probability)
    offers = PAPER.paired.study.attach_prior(menu.assign(original_hurdle=menu.probability.div(native)))
    offers, _ = PAPER.curve.carry.funding_estimates(offers, PAPER.curve.carry.archive.CACHE)
    with threadpool_limits(limits=2):
        old = PAPER.scores(baseline, offers)[1]
        new = observer.score(plan, baseline, old, offers)
    new = new.assign(raw_score=menu.probability, raw_verdict=menu.verdict)
    picks = choose(new)
    fields = [*REF.CLOCK, "cohort", "contract", "ticker", "raw_score", "raw_verdict", "raw_rank", *holdout.SCORES]
    selection = {"clocks": CROSS.RECORD(clocks, [*REF.CLOCK, "cohort"]),
                 "fresh_exclusions_sha256": STUDY.proof_hash(holdout.time_windows(used)),
                 "scores": CROSS.RECORD(new, fields), "choices": {name: CROSS.RECORD(rows, fields) for name, rows in picks.items()},
                 "funding_schedule_sha256": STUDY.proof_hash(CROSS.RECORD(offers.assign(most_recent_rate_kst=offers.most_recent_rate_kst.map(
                     lambda stamp: stamp.isoformat() if pd.notna(stamp) else None)),
                     [*REF.KEYS, "most_recent_rate_kst", "schedule_status", "sum_median_prior_rate"]))}
    document = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": sources,
                "observer_revision": plan["metadata"]["revision"], "available_fresh_clocks": available,
                "plan": selection, "seal_sha256": STUDY.proof_hash(selection)}
    write_json(OUT, document)
    return document


def plans(report, used):
    plan = report["plan"]
    clocks = REF.PARSE(pd.DataFrame(plan["clocks"]))
    scores = REF.PARSE(pd.DataFrame(plan["scores"]))
    unused = clocks.loc[clocks.cohort.eq(FRESH)]
    if (STUDY.proof_hash(plan) != report["seal_sha256"] or not clocks.signal_at.is_unique
            or clocks.timestamp.shift(-1).lt(clocks.complete_at).any()
            or len(unused) != len(REF.TOP.balanced.without_overlap(unused, used))
            or plan["fresh_exclusions_sha256"] != STUDY.proof_hash(holdout.time_windows(used))
            or not clocks.timestamp.eq(clocks.signal_at + STUDY.ROTATION.ENTRY).all()
            or not clocks.complete_at.eq(clocks.timestamp + STUDY.ROTATION.HOLD).all()
            or scores.duplicated(REF.KEYS).any() or not scores.raw_score.ge(PAPER.RAW_FLOOR).all()
            or not scores.verdict.eq(np.where(scores.signed_strength.ge(0.), "LONG", "SHORT")).all()
            or not scores.probability.le(scores[["prefill_price_up", "prefill_price_down"]].max(axis=1)).all()):
        raise ValueError("All same-side alternatives must retain the sealed score, contract, and exact four-hour clock")
    selections = choose(scores)
    fields = list(plan["scores"][0])
    if {name: CROSS.RECORD(rows, fields) for name, rows in selections.items()} != plan["choices"]:
        raise ValueError("The profitable-ranking comparison must reproduce choices sealed before pricing")
    return selections


def paid_rows(rows, exact):
    result = rows.merge(exact, on=REF.KEYS, how="left", validate="one_to_one")
    for name in ("price_sign", "long_net_pct", "short_net_pct"):
        result[name] = pd.to_numeric(result[name])
    long = result.verdict.eq("LONG")
    return result.assign(net_pct=result.long_net_pct.where(long, result.short_net_pct),
                         direction_hit=result.price_sign.eq(np.where(long, 1, -1)))


def compare(fixed, candidate):
    if not fixed[SLOTS].equals(candidate[SLOTS]):
        raise ValueError("A substitute must have exactly the original calibrated direction and clock")
    changed = candidate.contract.ne(fixed.contract)
    paid = changed & fixed.net_pct.notna() & candidate.net_pct.notna()
    pairs = {"switched": int(changed.sum()), "verified_switched": int(paid.sum()),
             "fixed": observed_target(fixed.loc[paid, "net_pct"]), "trial": observed_target(candidate.loc[paid, "net_pct"]),
             "fixed_direction_hits": int(fixed.loc[paid, "direction_hit"].sum()), "trial_direction_hits": int(candidate.loc[paid, "direction_hit"].sum())}
    results = {}
    for cut in SCORE_CUTS:
        left, right = SEVERITY.matched_entries(fixed, candidate, strata=SEVERITY.GROUPS, fixed_cut=cut, trial_cut=cut)
        selected = SEVERITY.entries(candidate, cut)
        groups = {"all": (left, right, selected)}
        for state, side in right.groupby(["market_regime", "verdict"]).groups:
            groups[f"{state}/{side}"] = tuple(rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side)] for rows in (left, right, selected))
        results[f"{cut:.2f}"] = {}
        for key, (a, b, booked) in groups.items():
            metrics = SEVERITY.robust_comparison(a, b)
            gross = int(b.direction_hit.sum() - a.direction_hit.sum())
            absolute = observed_target(booked.net_pct)
            results[f"{cut:.2f}"][key] = {**metrics, "added_price_hits": gross, "all_ranked_at_cut": absolute,
                                            "passes": bool(metrics["passes"] and gross >= 0 and absolute["meets_55_and_positive_net_in_this_sample"])}
    return {"same_clock_switches": pairs, "same_count": results}


def policy_frames(fixed, trial):
    offered = trial.assign(fixed_score=fixed.probability, fixed_side=fixed.verdict, fixed_net=fixed.net_pct,
                           trial_net=trial.net_pct, score_valid=True, fill_at=trial.timestamp, cohort="held_2026")
    return {("all", state, side): CROSS.RECORD(rows.sort_values("signal_at"), ARCHIVE.FIELDS)
            for (state, side), rows in offered.groupby(["market_regime", "verdict"])}


def run():
    earlier, terms, hashes = SEVERITY.source_rows()
    extra, extra_hash = observer.replay.agreement.reference(holdout.OUT)
    extremes, extremes_hash = observer.replay.agreement.reference(range_test.OUT)
    cohorts = {holdout.COHORT: extra, range_test.COHORT: extremes}
    anchors = earlier.loc[earlier.signal_at.ge(REF.START), REF.WINDOW]
    used = pd.concat([anchors, *(REF.PARSE(pd.DataFrame(item["plan"]["clocks"]))[REF.WINDOW] for item in cohorts.values())]).drop_duplicates()
    ancestors, parent, _, _ = ARCHIVE.rank.source_reports()
    baseline = PAPER.load(parent["metadata"])
    joint = observer.load(parent["metadata"], baseline)
    if joint is None or any(joint["metadata"][key] != terms[key] for key in PAPER.paired.SETTINGS):
        raise ValueError("Use the registered observation model and original fees for all candidate menus")
    sources = {**hashes, "additional_holdout_sha256": extra_hash, "range_positioning_confirmation_sha256": extremes_hash,
               "registered_outcome_sha256": joint["metadata"]["replay_sha256"]}
    document = (json.loads(OUT.read_bytes()) if OUT.is_file() else
                freeze(used, cohorts, parent, baseline, joint, sources, terms))
    if document["sources"] != sources or document["observer_revision"] != joint["metadata"]["revision"]:
        raise ValueError("Do not change the market calendar or model after sealing the menu")
    selections = plans(document, used)
    prior = ARCHIVE.rank.nomination.receipts.distinct_receipts(*ancestors, *cohorts.values(), document)
    if document["status"] in ("priced", "historical_validation"):
        exact, coverage = CROSS.depth.leaders.receipt_rows(prior), document["funding_coverage"]
    else:
        exact, coverage, new = CROSS.depth.price_plans(document, selections, prior, all_choices=True, cache=RECEIPTS)
        document = {**document, "status": "incomplete_pricing" if coverage["missing_exact"] else "priced",
                    "funding_coverage": coverage, "new_exact_receipts": [*document.get("new_exact_receipts", []), *new]}
        write_json(OUT, document)
    paid = {name: paid_rows(rows, exact) for name, rows in selections.items()}
    incomplete = {clock for rows in paid.values() for clock in rows.loc[rows.net_pct.isna() | rows.price_sign.isna(), "signal_at"]}
    paid = {name: rows.loc[~rows.signal_at.isin(incomplete)] for name, rows in paid.items()}
    fixed = paid[FIXED]
    comparisons = {cohort: {name: compare(fixed.loc[fixed.cohort.eq(cohort)], paid[name].loc[paid[name].cohort.eq(cohort)])
                            for name in METHODS} for cohort in (*cohorts, FRESH)}
    adaptive = ARCHIVE.observe({name: policy_frames(fixed, paid[name]) for name in METHODS}, "held_2026", cross_calendar=False)
    evidence = {"comparisons": comparisons, "adaptive_six_hours": adaptive, "incomplete_clocks": len(incomplete),
                "frozen_at_kst": joint["metadata"]["fit_before_kst"], "latest_prior_settlement_kst": joint["metadata"]["latest_training_settlement_kst"]}
    write_json(OUT, {**document, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
              "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Extend the registered raw candidate menu from one to three per side, then admit a replacement only in the "
                       "same calibrated direction when its frozen joint score is higher. Test the ranking with either no minimum gap or "
                       "a 2.5-point gap across two earlier booked calendars and a new nonoverlapping 2026 calendar. Seal contracts before "
                       "pricing new fills and compare verified four-hour payoffs at the same clock, trade count and cost."})
    print("Exact coverage", coverage["required_contract_clocks"] - coverage["missing_exact"], "of", coverage["required_contract_clocks"], flush=True)
    for cohort, models in comparisons.items():
        for name, stats in models.items():
            print(cohort, name, "switches", stats["same_clock_switches"]["switched"], "wins at matching counts",
                  {cut: [(item["all"][arm]["n"], item["all"][arm]["wins"], round(item["all"][arm]["sum_net_pct"], 2))
                         for arm in ("fixed", "trial")] for cut, item in stats["same_count"].items()}, flush=True)
    print("Six-hour admissions", adaptive["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
