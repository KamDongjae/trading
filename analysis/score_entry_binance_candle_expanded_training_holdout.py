"""Check the frozen 432- and 823-label scores on additional four-hour clocks."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_break_even_paper as paper
import score_entry_binance_candle_expanded_exact_training_replay as training
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


ARCHIVE, REF, STUDY, CROSS, SEVERITY = training.ARCHIVE, training.REF, training.STUDY, training.CROSS, training.SEVERITY
OUT = training.OUT.with_stem("score_entry_binance_candle_expanded_training_holdout")
RECEIPTS = OUT.parent / ".cache/binance_expanded_training_holdout_receipts.json"
COHORT = "outside_previous_expanded_training_test"
EXTREMES = ("surge", "crash")
ARMS = ("fixed", "trial")
SCORES = ("verdict", "probability", "prefill_price_up", "prefill_price_down", "signed_strength")


def time_windows(clocks):
    return CROSS.RECORD(clocks.sort_values("timestamp"), REF.WINDOW)


def reserve(states, used, observed):
    clocks = states.loc[REF.START:, "market_state"].dropna().rename("market_regime").rename_axis("signal_at").reset_index()
    clocks = clocks.loc[clocks.market_regime.isin(paper.paired.policy.REGIMES)].assign(
        timestamp=lambda rows: rows.signal_at + STUDY.ROTATION.ENTRY,
        block_start=lambda rows: rows.signal_at.dt.to_period("M").dt.start_time)
    clocks["complete_at"] = clocks.timestamp + STUDY.ROTATION.HOLD
    clocks = clocks.loc[(clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
    available = REF.TOP.balanced.without_overlap(clocks, used)
    extremes = available.loc[available.market_regime.isin(EXTREMES)]
    extremes = STUDY.AUDIT.BOOK(extremes.assign(probability=0., ticker=""))
    blocked = pd.concat([used, extremes[REF.WINDOW]], ignore_index=True)
    ordinary = available.loc[~available.market_regime.isin(EXTREMES)]
    times, _ = REF.TOP.balanced.sample_clocks(ordinary, blocked, per_state=36, salt=COHORT)
    chosen = pd.concat([extremes[REF.CLOCK], ordinary.loc[ordinary.signal_at.isin(times), REF.CLOCK]], ignore_index=True)
    return chosen.sort_values("timestamp"), available.market_regime.value_counts().to_dict()


def freeze(parent, baseline, expanded, used, sources, terms):
    observed = kst_now()
    states = STUDY.PAYOFF.funded.market_history(observed, start=REF.START)
    clocks, available = reserve(states, used, observed)
    print("New nonoverlapping windows", clocks.market_regime.value_counts().to_dict(), "from", available, flush=True)
    features = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks, since=REF.START,
                                          supplemental=CROSS.measurements)
    rated = CROSS.design(features, states)
    with threadpool_limits(limits=2):
        nominees = pd.concat(CROSS.offer(parent["raw_models"], rated).values(), ignore_index=True)
    nominees = nominees.loc[nominees.probability.ge(paper.RAW_FLOOR)].sort_values(REF.KEYS).reset_index(drop=True)
    nominees = nominees.assign(cohort=COHORT)
    native = nominees.price_up_probability.where(nominees.verdict.eq("LONG"), nominees.price_down_probability)
    book = paper.paired.study.attach_prior(nominees.assign(original_hurdle=nominees.probability.div(native)))
    book, funding = paper.curve.carry.funding_estimates(book, paper.curve.carry.archive.CACHE)
    with threadpool_limits(limits=2):
        fixed, trial = (paper.scores(plan, book)[1] for plan in (baseline, expanded))
    selection = {"clocks": CROSS.RECORD(clocks, REF.CLOCK), "excluded_windows_sha256": STUDY.proof_hash(time_windows(used)),
                 "nominees": CROSS.RECORD(nominees, [*CROSS.FIELDS, "sd24"]),
                 "funding_schedule": CROSS.RECORD(book.assign(most_recent_rate_kst=book.most_recent_rate_kst.map(
                     lambda stamp: stamp.isoformat() if pd.notna(stamp) else None)),
                     [*REF.KEYS, "most_recent_rate_kst", "schedule_status", "sum_median_prior_rate"]),
                 "forecasts": {name: CROSS.RECORD(book[REF.KEYS].join(rows[list(SCORES)]), [*REF.KEYS, *SCORES])
                               for name, rows in zip(ARMS, (fixed, trial), strict=True)}}
    result = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": sources,
              "available_clocks": available, "funding_schedule_coverage": funding,
              "fit_before_kst": expanded["metadata"]["fit_before_kst"], "fixed_revision": baseline["metadata"]["revision"],
              "trial_revision": expanded["metadata"]["revision"], "plan": selection, "seal_sha256": STUDY.proof_hash(selection)}
    write_json(OUT, result)
    return result


def verify_plan(report, used):
    plan = report["plan"]
    clocks, nominees = (REF.PARSE(pd.DataFrame(plan[key])) for key in ("clocks", "nominees"))
    if (STUDY.proof_hash(plan) != report["seal_sha256"] or plan["excluded_windows_sha256"] != STUDY.proof_hash(time_windows(used))
            or clocks.empty or nominees.empty or not clocks.signal_at.is_unique or nominees.duplicated(REF.KEYS).any()
            or clocks.timestamp.shift(-1).lt(clocks.complete_at).any()
            or not clocks.timestamp.eq(clocks.signal_at + STUDY.ROTATION.ENTRY).all()
            or not clocks.complete_at.eq(clocks.timestamp + STUDY.ROTATION.HOLD).all()
            or len(REF.TOP.balanced.without_overlap(clocks, used)) != len(clocks)
            or not pd.MultiIndex.from_frame(nominees[REF.CLOCK]).isin(pd.MultiIndex.from_frame(clocks[REF.CLOCK])).all()):
        raise ValueError("Use the additional frozen nonoverlapping clocks and original four-hour execution")
    for row in plan["funding_schedule"]:
        if row["most_recent_rate_kst"] and row["most_recent_rate_kst"] >= row["signal_at"]:
            raise ValueError("The projected funding quotes may only use pre-signal settlements")
    return nominees


def settled_arms(report, nominees, exact, terms):
    settled = ARCHIVE.rank.nomination.settle_choices(nominees, exact)
    outcomes = ["price_sign", "long_net_pct", "short_net_pct", "long_funding_pct"]
    settled[outcomes] = settled[outcomes].apply(pd.to_numeric)
    paid = settled.dropna(subset=outcomes)
    labels = SEVERITY.label_moves(paid, terms).drop(columns=[*SCORES, "net_pct", "direction_hit"], errors="ignore")
    arms = []
    for name in ARMS:
        forecast = pd.DataFrame(report["plan"]["forecasts"][name])
        forecast["signal_at"] = pd.to_datetime(forecast.signal_at, format="ISO8601")
        if not forecast[REF.KEYS].equals(nominees[REF.KEYS]):
            raise ValueError("Both frozen models must forecast the same instruments in the same order")
        offers = labels.merge(forecast, on=REF.KEYS, how="left", validate="one_to_one")
        long = offers.verdict.eq("LONG")
        prices = offers.prefill_price_up.where(long, offers.prefill_price_down)
        if (not long.eq(offers.prefill_price_up.ge(offers.prefill_price_down)).all()
                or not long.eq(offers.signed_strength.ge(0.)).all() or not offers.probability.le(prices).all()):
            raise ValueError("Both pre-fill scores must agree with their price advantage and signed signal strength")
        arms.append(offers.assign(net_pct=offers.long_net_pct.where(long, offers.short_net_pct),
                                  direction_hit=offers.price_sign.eq(np.where(long, 1., -1.))))
    return tuple(arms)


def assess(report, nominees, exact, terms):
    fixed, trial = arms = settled_arms(report, nominees, exact, terms)
    comparison = paper.curve.paired.compare(fixed, trial)
    regimes = {state: {name: SEVERITY.directions(rows.loc[rows.market_regime.eq(state)])
                       for name, rows in zip(ARMS, arms, strict=True)}
               for state in paper.paired.policy.REGIMES}
    flipped = trial.loc[trial.verdict.ne(fixed.verdict)]
    switches = {}
    for state, positions in flipped.groupby("market_regime"):
        control = fixed.loc[positions.index]
        switches[state] = {"n": len(positions), "fixed_correct": int(control.direction_hit.sum()),
                           "trial_correct": int(positions.direction_hit.sum()),
                           "net_delta_pct_points": float((positions.net_pct - control.net_pct).sum())}
    return {"price_coverage_by_regime": {state: {"nominated": int(nominees.market_regime.eq(state).sum()),
                                                "exact": int(fixed.market_regime.eq(state).sum())} for state in regimes},
            "direction_by_regime": regimes, "switches_by_regime": switches, "comparison": comparison}


def run():
    rows, terms, source_hashes = SEVERITY.source_rows()
    held = rows.loc[rows.signal_at.ge(REF.START), REF.CLOCK].drop_duplicates().sort_values("timestamp")
    parent = paper.paired.registration.load()
    baseline = paper.load(parent["metadata"])
    expanded = paper.load_expanded(parent["metadata"], baseline)
    if baseline is None or expanded is None:
        raise ValueError("Register both exact-trained models before reserving the new holdout")
    replay_bytes = training.OUT.read_bytes()
    replay = sha256(replay_bytes).hexdigest()
    prior_sources = json.loads(replay_bytes)["sources"]
    if (replay != expanded["metadata"]["expanded_replay_sha256"]
            or any(prior_sources.get(key) != value for key, value in source_hashes.items())
            or any(baseline["metadata"][key] != terms[key] or expanded["metadata"][key] != terms[key] for key in paper.paired.SETTINGS)
            or any(pd.Timestamp(plan["metadata"]["fit_before_kst"]) != REF.START for plan in (baseline, expanded))):
        raise ValueError("Keep the frozen pre-2026 scores and original costs on every test")
    sources = {**prior_sources, "expanded_training_sha256": replay}
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else freeze(parent, baseline, expanded, held[REF.WINDOW], sources, terms)
    if (report["sources"] != sources or report["fixed_revision"] != baseline["metadata"]["revision"]
            or report["trial_revision"] != expanded["metadata"]["revision"]):
        raise ValueError("The offered instruments, model revisions, and earlier test windows are immutable")
    nominees = verify_plan(report, held[REF.WINDOW])
    prior = ARCHIVE.rank.nomination.receipts.distinct_receipts(report)
    if report["status"] in ("priced", "historical_validation"):
        exact, coverage = CROSS.depth.leaders.receipt_rows(prior), report["funding_coverage"]
    else:
        exact, coverage, new = CROSS.depth.price_plans(report, {"additional_2026": nominees}, prior, all_choices=True, cache=RECEIPTS)
        report = {**report, "status": "priced" if not coverage["missing_exact"] else "incomplete_pricing",
                  "funding_coverage": coverage, "new_exact_receipts": [*report.get("new_exact_receipts", []), *new]}
        write_json(OUT, report)
    evidence = assess(report, nominees, exact, terms)
    if sum(row["exact"] for row in evidence["price_coverage_by_regime"].values()) != len(nominees) - coverage["missing_exact"]:
        raise ValueError("The exact paid labels must match the sealed contract coverage")
    write_json(OUT, {**report, "status": "historical_validation" if not coverage["missing_exact"] else "incomplete_pricing",
              "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Use four-hour windows outside the original 957 expanded-training validation forecasts. Prioritize all "
                       "available nonoverlapping surge and crash windows and hash-sample up to 36 windows per ordinary regime. "
                       "Only raw nominees with scores of at least 35 are rated. Freeze contracts and both earlier-paid models before "
                       "collecting any new trade payoffs. The two models use the same actual funding, fees and minute fills."})
    print("Exact coverage", evidence["price_coverage_by_regime"], flush=True)
    print("Directions", {state: {name: row["price_hits"] for name, row in result.items()}
                           for state, result in evidence["direction_by_regime"].items()}, flush=True)
    matched = evidence["comparison"]["at_55_equal_month_regime_side_count"]["all"]
    print("Matched", {name: matched[name] for name in (*ARMS, "net_delta_pct_points", "losses_avoided", "passes")}, flush=True)


if __name__ == "__main__":
    run()
