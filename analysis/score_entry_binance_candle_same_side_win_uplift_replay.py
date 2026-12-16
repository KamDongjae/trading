"""Test whether an already priced same-side alternative adds funded wins over the top nomination."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_pair_rank as rank
import score_entry_binance_candle_severity_direction_replay as severity
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, observed_target
from simulation_review import write_json


BASE, REF, STUDY, CROSS, ARCHIVE = rank.BASE, rank.REF, rank.STUDY, rank.cross, severity.archive
OUT = rank.OUT.with_stem("score_entry_binance_candle_same_side_win_uplift_replay")
ARMS = ("pooled", "paired_rank")
SWITCHES = ("funded_win_uplift", "funded_win_and_net_uplift")
KEYS = ["signal_at", "verdict"]


def booked_pairs():
    ancestors, _, hashes, terms = rank.source_reports()
    content = rank.OUT.read_bytes()
    book = json.loads(content)
    if (book["status"] != "settled" or book["sources"] != hashes or book["funding_coverage"]["missing_exact"]
            or STUDY.proof_hash(book["plan"]) != book["seal_sha256"]
            or STUDY.proof_hash(book["independent"]) != book["independent_sha256"]
            or any(book[key] != value for key, value in terms.items())):
        raise ValueError("Only compare the archived fixed nomination, its same-side alternative and exact funded receipts")
    records = rank.nomination.receipts.distinct_receipts(*ancestors, book)
    ledger = CROSS.depth.leaders.receipt_rows(records)
    arms = {}
    for name in ARMS:
        offered = REF.PARSE(pd.DataFrame(book["plan"][name])).sort_values(KEYS).reset_index(drop=True)
        arms[name] = rank.nomination.settle_choices(offered, ledger)
        if not np.isfinite(arms[name][["long_net_pct", "short_net_pct", "net_pct", "price_sign"]]).all(axis=None):
            raise ValueError("Every saved candidate must have both costs and traded minute prices")
    fields = [*KEYS, "market_regime", "timestamp", "complete_at", "cohort"]
    if not arms[ARMS[0]][fields].equals(arms[ARMS[1]][fields]):
        raise ValueError("Both selectors must have the same clock, market regime and selected side")
    return arms, terms, book, {**hashes, "pair_rank_sha256": sha256(content).hexdigest()}


def features(leader, challenger):
    def delta(field, scale):
        return np.tanh((challenger[field] - leader[field]) / scale)

    direction = leader.verdict.map({"LONG": 1., "SHORT": -1.})
    return np.column_stack([2. * (leader.initial_score - .5), 2. * (challenger.initial_score - .5),
                            2. * (leader.original_direction - .5), 2. * (challenger.original_direction - .5),
                            delta("sd24", 2.), delta("log_turnover", 2.),
                            direction * delta("r4", 4.), direction * delta("relative4", 4.), direction,
                            *(leader.market_regime.eq(state) for state in rank.REGIMES)])


def classes(leader, challenger):
    return leader.net_pct.gt(0.).astype(int) + 2 * challenger.net_pct.gt(0.).astype(int)


def fit(leader, challenger):
    distinct = leader.contract.ne(challenger.contract)
    earlier, rivals = leader.loc[distinct], challenger.loc[distinct]
    label = classes(earlier, rivals)
    if len(earlier) < MIN_CALIBRATION or not {1, 2}.issubset(set(label)):
        return None
    inputs = features(earlier, rivals)
    mass = 1. / earlier.groupby("signal_at").signal_at.transform("size")
    probabilities = LogisticRegression(C=.15, max_iter=300).fit(inputs, label, sample_weight=mass)
    gain = Ridge(alpha=12.).fit(inputs, (rivals.net_pct - earlier.net_pct).clip(-15., 15.), sample_weight=mass)
    adjustments = [BASE.fit_adjustments(rows, rank.registration.METHOD) for rows in (leader, challenger)]
    return probabilities, gain, adjustments


def forecast(leader, challenger, model):
    probability, gain, adjustments = model
    inputs = features(leader, challenger)
    raw = probability.predict_proba(inputs)
    by_class = {label: raw[:, i] for i, label in enumerate(probability.classes_)}
    no_probability = np.zeros(len(leader))
    leader_alone, challenger_alone, both = (by_class.get(label, no_probability) for label in (1, 2, 3))
    leader, challenger = (BASE.apply_adjustments(params, rows, rank.registration.METHOD)
                          for params, rows in zip(adjustments, (leader, challenger), strict=True))
    leader = leader.assign(probability=leader.probability.where(leader.direction_probability.ge(.5), -1.))
    joined = challenger.assign(win_uplift=challenger_alone - leader_alone, estimated_net_delta=gain.predict(inputs),
                               distinct=challenger.contract.ne(leader.contract),
                               challenger_win=np.minimum(challenger.direction_probability, challenger_alone + both))
    competitive = (joined.distinct & joined.direction_probability.ge(.5) & joined.challenger_win.ge(TARGET) & joined.win_uplift.gt(0.))
    alternatives = {}
    for name, switch in zip(SWITCHES, (competitive, competitive & joined.estimated_net_delta.gt(0.)), strict=True):
        substitute = joined.loc[switch, leader.columns].assign(probability=joined.loc[switch, "challenger_win"])
        alternatives[name] = pd.concat([leader.loc[~switch], substitute]).sort_index()
    return leader, alternatives


def alternative_ceiling(leader, challenger):
    changed = leader.contract.ne(challenger.contract)
    paired = {key: {} for key in ("all", *rank.REGIMES)}
    for state, details in paired.items():
        context = changed if state == "all" else changed & leader.market_regime.eq(state)
        for side in CROSS.SIDES:
            usable = context & leader.verdict.eq(side)
            label = classes(leader.loc[usable], challenger.loc[usable])
            counts = label.value_counts()
            details[side] = {"compared_pairs": len(label), "both_lose": int(counts.get(0, 0)), "leader_only_wins": int(counts.get(1, 0)),
                             "alternative_only_wins": int(counts.get(2, 0)), "both_win": int(counts.get(3, 0))}
    return paired


def equal_counts(fixed, trial):
    left, right = severity.matched_entries(fixed, trial, strata=severity.GROUPS)
    def matched_result(old, new):
        counts = severity.robust_comparison(old, new)
        hits = {"fixed": int(old.direction_hit.sum()), "trial": int(new.direction_hit.sum())}
        return {**counts, "direction_hits": hits, "passes": counts["passes"] and hits["trial"] >= hits["fixed"]}

    contexts = {"all": matched_result(left, right)}
    for (market, side), _ in trial.groupby(["market_regime", "verdict"]):
        scope = [book.loc[book.market_regime.eq(market) & book.verdict.eq(side)] for book in (left, right)]
        contexts[f"{market}/{side}"] = matched_result(*scope)
    return contexts


def adaptive_frames(fixed, variants):
    actual = fixed.set_index(KEYS).price_sign
    if not actual.index.is_unique:
        raise ValueError("Each clock and direction must have one original traded reference")
    output = {name: severity.admission_frames(fixed, candidate) for name, candidate in variants.items()}
    for tape in output.values():
        for rows in tape.values():
            for row in rows:
                row["fixed_price_sign"] = int(actual.at[pd.Timestamp(row["signal_at"]), row["verdict"]])
    return output


def run():
    arms, terms, parent, sources = booked_pairs()
    leader, challenger = (arms[name] for name in ARMS)
    ready = leader.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    earlier, later = ready.lt(REF.START), leader.signal_at.ge(REF.START)
    earlier_folds, training = [], []
    with threadpool_limits(limits=2):
        for month, group in leader.loc[earlier].groupby("block_start", sort=True):
            known = ready.lt(month)
            model = fit(leader.loc[known], challenger.loc[known])
            if model is not None:
                earlier_folds.append(forecast(group, challenger.loc[group.index], model))
                training.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": ready.loc[known].max().isoformat(),
                                 "training_pairs": int(known.sum())})
        model = fit(leader.loc[earlier], challenger.loc[earlier])
        if not earlier_folds or model is None:
            raise ValueError("Earlier exact paid comparisons must support both gain and loss from switching")
        fixed, variants = forecast(leader.loc[later], challenger.loc[later], model)
    for (cohort, side), book in fixed.groupby(["cohort", "verdict"]):
        evidence = parent["independent"][cohort][side]["all"]["baseline_55"]["funded"]
        numbers = observed_target(book.loc[book.probability.ge(TARGET), "net_pct"])
        if any(not np.isclose(numbers[key], evidence[key], rtol=0., atol=1.e-10) for key in ("n", "wins", "sum_net_pct")):
            raise ValueError("The fixed selection must reproduce the original paired-rank 55-point results")
    fixed_history = pd.concat([*(base for base, _ in earlier_folds), fixed.assign(cohort="held_2026")])
    variants_history = {name: pd.concat([*(rows[name] for _, rows in earlier_folds), variant.assign(cohort="held_2026")])
                        for name, variant in variants.items()}
    frames = adaptive_frames(fixed_history, variants_history)
    report = {"training": training, "frozen_at_kst": REF.START.isoformat(),
              "latest_prior_settlement_kst": ready.loc[earlier].max().isoformat(), "fit_pairs": int(earlier.sum()),
              "earlier_distinct_pairs": int(leader.loc[earlier, "contract"].ne(challenger.loc[earlier, "contract"]).sum()),
              "alternative_ceiling": alternative_ceiling(leader.loc[later], challenger.loc[later]), "comparisons": {},
              "adaptive_six_hours": ARCHIVE.observe(frames, "held_2026", cross_calendar=False)}
    for name, rows in variants.items():
        changed = rows.contract.ne(fixed.contract)
        if not rows[KEYS].equals(fixed[KEYS]):
            raise ValueError("A new selector may change the contract but must preserve the clock and signal direction")
        report["comparisons"][name] = {"switched_same_side": int(changed.sum()),
            "switched_paid": severity.outcome(fixed.loc[changed], rows.loc[changed]),
            "switched_direction_hits": {"fixed": int(fixed.loc[changed].direction_hit.sum()), "trial": int(rows.loc[changed].direction_hit.sum())},
            "same_count": equal_counts(fixed, rows)}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
              "sources": sources, "evidence": report, "evidence_sha256": STUDY.proof_hash(report),
              "scope": "Reserve the original top nominee and its already frozen alternative on each same-direction clock. Fit four "
                       "funded outcomes on 2025 pairs and predict the chance that only the alternative wins minus the chance that only "
                       "the leader wins. Require a direction-aligned 55-point alternative, optionally with positive forecast net uplift. "
                       "Retain the same four-hour costs. The outcome ceiling compares paid results after the fact and cannot select trades."})
    print("Earlier distinct pairs", report["earlier_distinct_pairs"], "later distinct pairs",
          int(leader.loc[later, "contract"].ne(challenger.loc[later, "contract"]).sum()), flush=True)
    for name, data in report["comparisons"].items():
        overall = data["same_count"]["all"]
        print(name, data["switched_same_side"], overall["trial"]["n"], overall["trial"]["wins"], overall["net_delta_pct_points"], flush=True)
    print("Adaptive admitted", report["adaptive_six_hours"]["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
