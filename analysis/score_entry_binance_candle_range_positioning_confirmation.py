"""Price a separate calendar for the previously selected 55-point range short rule."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_training_holdout as holdout
import score_entry_binance_candle_relative_positioning_replay as positioning
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


REF, STUDY, CROSS, SEVERITY, ARCHIVE = holdout.REF, holdout.STUDY, holdout.CROSS, holdout.SEVERITY, holdout.ARCHIVE
PAPER = holdout.paper
OUT = positioning.OUT.with_stem("score_entry_binance_candle_range_positioning_confirmation")
RECEIPTS = OUT.parent / ".cache/binance_range_positioning_confirmation_receipts.json"
COHORT = "range_short_after_frozen_positioning_rule"


def chosen_rule(replay):
    history = replay["evidence"]["adaptive_six_hours"]["transitions"]
    eligible = [row for row in history if row["regime"] == "range" and row["side"] == "SHORT"]
    active = eligible[-1]
    if active["status"] != "awaiting_confirmation" or active["rule"]["gate"] != "all":
        raise ValueError("This calendar confirms only the earlier selected, still pending range short rule")
    return active["rule"]


def freeze(replay, rule, used, parent, baseline, sources, terms):
    observed = kst_now()
    boundary = pd.Timestamp(rule["trained_at_kst"])
    states = STUDY.PAYOFF.funded.market_history(observed, start=boundary)
    range_state = states.market_state.loc[states.market_state.eq("range") & (states.index > boundary)]
    clocks = range_state.rename("market_regime").rename_axis("signal_at").reset_index()
    clocks = clocks.assign(timestamp=clocks.signal_at + STUDY.ROTATION.ENTRY,
                           block_start=clocks.signal_at.dt.to_period("M").dt.start_time)
    clocks["complete_at"] = clocks.timestamp + STUDY.ROTATION.HOLD
    clocks = clocks.loc[(clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
    free = REF.TOP.balanced.without_overlap(clocks, used)
    chosen = STUDY.AUDIT.BOOK(free.assign(probability=0., ticker=""))[REF.CLOCK].sort_values("timestamp")
    print("Independent post-lock range clocks", len(chosen), "from", len(free), "unused hours", flush=True)
    features = STUDY.FRESH.score_features(chosen.iloc[:0].assign(contract=""), chosen, since=boundary,
                                          supplemental=CROSS.measurements)
    with threadpool_limits(limits=2):
        candidates = pd.concat(CROSS.offer(parent["raw_models"], CROSS.design(features, states)).values(), ignore_index=True)
    candidates = candidates.loc[candidates.probability.ge(PAPER.RAW_FLOOR)].sort_values(REF.KEYS).reset_index(drop=True).assign(cohort=COHORT)
    direction = candidates.price_up_probability.where(candidates.verdict.eq("LONG"), candidates.price_down_probability)
    book = PAPER.paired.study.attach_prior(candidates.assign(original_hurdle=candidates.probability.div(direction)))
    book, _ = PAPER.curve.carry.funding_estimates(book, PAPER.curve.carry.archive.CACHE)
    tapes, archive = positioning.acquire(book[REF.KEYS])
    measured = positioning.measurements(book[REF.KEYS], tapes)
    delay = replay["evidence"]["primary_delay_minutes"]
    coefficients = replay["evidence"]["fits"][str(delay)]["coefficients"][rule["model"]]
    with threadpool_limits(limits=2):
        control = book.assign(**PAPER.scores(baseline, book)[1], price_sign=np.nan, long_net_pct=np.nan, short_net_pct=np.nan)
        control = positioning.anchored(control, measured)
        trial = positioning.score(baseline["reference"], control, {rule["model"]: np.asarray(coefficients)}, delay, terms)[rule["model"]]
    forecasts = {name: CROSS.RECORD(rows, [*REF.KEYS, *holdout.SCORES])
                 for name, rows in zip(holdout.ARMS, (control, trial), strict=True)}
    status = book[REF.KEYS].join(control.both_lags_verified)
    plan = {"clocks": CROSS.RECORD(chosen, REF.CLOCK), "excluded_windows_sha256": STUDY.proof_hash(holdout.time_windows(used)),
            "nominees": CROSS.RECORD(candidates, [*CROSS.FIELDS, "sd24"]), "forecasts": forecasts,
            "funding_schedule": CROSS.RECORD(book.assign(most_recent_rate_kst=book.most_recent_rate_kst.map(
                lambda stamp: stamp.isoformat() if pd.notna(stamp) else None)),
                [*REF.KEYS, "most_recent_rate_kst", "schedule_status", "sum_median_prior_rate"]),
            "positioning_coverage": CROSS.RECORD(status, [*REF.KEYS, "both_lags_verified"])}
    report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": sources,
              "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "archive": archive,
              "rule": {key: rule[key] for key in ("model", "gate", "cut", "trained_at_kst")}}
    write_json(OUT, report)
    return report


def assess(report, nominees, exact, terms):
    fixed, test = holdout.settled_arms(report, nominees, exact, terms)
    floor = report["rule"]["cut"]
    short = [rows.loc[rows.verdict.eq("SHORT") & rows.probability.ge(floor)] for rows in (fixed, test)]
    matched = SEVERITY.robust_comparison(*SEVERITY.matched_entries(*short, strata=SEVERITY.GROUPS))
    return {"eligible_positions": {name: len(SEVERITY.entries(rows)) for name, rows in zip(holdout.ARMS, short, strict=True)},
            "funded_at_55": {name: PAPER.paired.observed_target(SEVERITY.entries(rows).net_pct)
                             for name, rows in zip(holdout.ARMS, short, strict=True)},
            "matched_monthly": matched, "direction_same_contract": {"fixed": SEVERITY.directions(fixed), "trial": SEVERITY.directions(test)}}


def run():
    prior_bytes, extra_bytes = positioning.OUT.read_bytes(), holdout.OUT.read_bytes()
    replay, extra = map(json.loads, (prior_bytes, extra_bytes))
    rule = chosen_rule(replay)
    if (replay["status"] != "historical_validation" or STUDY.proof_hash(replay["evidence"]) != replay["evidence_sha256"]
            or replay["sources"]["additional_holdout_sha256"] != sha256(extra_bytes).hexdigest()
            or rule["cut"] != 0.55):
        raise ValueError("Use the previously frozen 55-point positioning rule and its recorded holdout")
    rows, terms, hashes = SEVERITY.source_rows()
    excluded = pd.concat([rows.loc[rows.signal_at.ge(REF.START), REF.WINDOW], REF.PARSE(pd.DataFrame(extra["plan"]["clocks"]))[REF.WINDOW]])
    used = excluded.drop_duplicates().sort_values("timestamp")
    parent = PAPER.paired.registration.load()
    baseline = PAPER.load(parent["metadata"])
    if (baseline["metadata"]["revision"] != extra["fixed_revision"]
            or any(replay["sources"].get(key) != value for key, value in hashes.items())
            or any(replay[key] != value or extra[key] != value for key, value in terms.items())):
        raise ValueError("Preserve the original pre-2026 forecasts and costs")
    sources = {**hashes, "positioning_replay_sha256": sha256(prior_bytes).hexdigest(),
               "additional_holdout_sha256": sha256(extra_bytes).hexdigest(), "parent_revision": parent["metadata"]["revision"]}
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else freeze(replay, rule, used, parent, baseline, sources, terms)
    if (report["sources"] != sources or report["rule"]["trained_at_kst"] != rule["trained_at_kst"]
            or any(report[key] != value for key, value in terms.items())):
        raise ValueError("The selected model, cutoff and post-lock calendar are immutable after pricing")
    nominees = holdout.verify_plan(report, used)
    if not nominees.market_regime.eq("range").all() or not nominees.signal_at.gt(pd.Timestamp(rule["trained_at_kst"])).all():
        raise ValueError("Use only range nominations from clocks later than the frozen rule selection")
    prior = ARCHIVE.rank.nomination.receipts.distinct_receipts(report)
    exact, coverage, new = CROSS.depth.price_plans(report, {COHORT: nominees}, prior, all_choices=True, cache=RECEIPTS)
    output = {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "priced", "funding_coverage": coverage,
              "new_exact_receipts": [*report.get("new_exact_receipts", []), *new]}
    write_json(OUT, output)
    evidence = assess(output, nominees, exact, terms)
    write_json(OUT, {**output, "status": output["status"] if coverage["missing_exact"] else "historical_validation",
              "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Confirm one earlier selected range short rule on later four-hour windows outside both earlier test books. "
                       "Keep its existing 55-score cutoff and positioning coefficients. Freeze forecasts before collecting the new exact "
                       "minute and funding receipts. Compare the frozen scores at equal monthly trade counts and report month and best-trade omissions."})
    print("Additional exact coverage", coverage["required_contract_clocks"] - coverage["missing_exact"], "of", len(nominees),
          "reserved clocks", len(report["plan"]["clocks"]), flush=True)
    print("Separate range SHORT funded", evidence["funded_at_55"], "equal counts pass", evidence["matched_monthly"]["passes"], flush=True)


if __name__ == "__main__":
    run()
