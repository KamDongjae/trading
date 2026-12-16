"""Independently confirm the original 45-point post-funding entry rule at exact costs."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_post_funding_event as event
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, kst_now
from simulation_review import write_json


REF, STUDY, CROSS, SEVERITY, ARCHIVE = event.REF, event.STUDY, event.CROSS, event.SEVERITY, event.ARCHIVE
OUT = event.OUT.with_stem("score_entry_binance_candle_post_funding_confirmation")
RECEIPTS = OUT.parent / ".cache/binance_post_funding_confirmation_receipts.json"
CUT = .45
PER_MONTH_STATE = 8
RULE = {"minimum_score": CUT, "per_month_state": PER_MONTH_STATE, "strategy": "original_post_funding_model"}
COHORTS = ("first_half_confirmation", "second_half_confirmation")


def exclusions():
    rows, terms, hashes = SEVERITY.source_rows()
    files = {"original_events_sha256": event.OUT, "candidate_depth_sha256": event.depth.OUT}
    payloads = {name: path.read_bytes() for name, path in files.items()}
    original, depth = (json.loads(payloads[name]) for name in files)
    for report in (original, depth):
        if (report["status"] != "historical_validation" or report["funding_coverage"]["missing_exact"]
                or any(report[key] != value for key, value in terms.items())
                or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]
                or STUDY.proof_hash(report["evidence"]) != report["evidence_sha256"]):
            raise ValueError("All linked four-hour reference calendars must have verified scores and exact payouts")
    hashes.update({name: sha256(raw).hexdigest() for name, raw in payloads.items()})
    if original["sources"] != {key: value for key, value in hashes.items() if key != "original_events_sha256"}:
        raise ValueError("Use the same scored calendar and exact sources as the original post-funding study")
    prior = REF.PARSE(pd.DataFrame(original["plan"]["candidates"]))
    depth_clocks = REF.PARSE(pd.DataFrame(depth["plan"]["clocks"]))
    used = pd.concat([rows.loc[rows.signal_at.ge(REF.START), REF.WINDOW], depth_clocks[REF.WINDOW], prior[REF.WINDOW]]).drop_duplicates()
    return used, terms, hashes, original, prior


def freeze(used, terms, sources, original, old_scores):
    observed = kst_now()
    offers = event.candidates(observed)
    training = event.earlier_proxies(offers)
    if (len(training) != original["plan"]["training_proxy_clocks"]
            or training.complete_at.max().isoformat() != original["plan"]["latest_training_exit_kst"]):
        raise ValueError("The 2025 developmental sample must be identical before a new confirmation is priced")
    held = offers.loc[offers.signal_at.ge(REF.START) & (offers.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
    chosen, coverage = [], {}
    excluded = used
    for month, group in held.groupby("block_start", sort=True):
        clocks, available = event.HOLDOUT.sample_clocks(group, excluded, per_state=PER_MONTH_STATE, salt="fixed-post-funding-45-confirmation-v1")
        selected = group.loc[group.signal_at.isin(clocks)]
        coverage[month.isoformat()] = available
        if len(selected):
            chosen.append(selected)
            excluded = pd.concat([excluded, selected[REF.WINDOW]], ignore_index=True)
    calendar = pd.concat(chosen).sort_values("signal_at")
    calendar = calendar.assign(cohort=np.where(calendar.signal_at.lt(event.MIDYEAR), *COHORTS))
    if calendar.cohort.nunique() != len(COHORTS) or not calendar.proxy_ratio.isna().all():
        raise ValueError("Confirm both halves on unlabeled, previously unpriced four-hour windows")
    with threadpool_limits(limits=2):
        repeated = event.score(training, old_scores)
        forecast = event.score(training, calendar)
    numbers = [field for field in event.SCORES if field != "verdict"]
    if (not repeated.verdict.equals(old_scores.verdict)
            or not np.allclose(repeated[numbers], old_scores[numbers], rtol=0., atol=1.e-10)):
        raise ValueError("All earlier sealed direction and probability scores must reproduce before ranking new confirmations")
    forecast["paid_at"] = forecast.paid_at.map(pd.Timestamp.isoformat)
    plan = {"latest_training_exit_kst": training.complete_at.max().isoformat(), "training_proxy_clocks": len(training),
            "excluded_windows_sha256": STUDY.proof_hash(event.depth.holdout.time_windows(used)), "coverage": coverage,
            "candidates": CROSS.RECORD(forecast, list(event.PLAN_FIELDS)), "rule": RULE,
            "reproduced_original_scores": len(repeated)}
    report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": sources,
              "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
    write_json(OUT, report)
    return report


def compare(rows):
    arms = {name: event.arm(rows, name) for name in event.ARMS}
    model = arms["model"]
    entered = model.loc[model.probability.ge(CUT)]
    own = {**event.robust_model(entered),
           "correct_direction_net_losses": int((entered.direction_hit & entered.net_pct.le(0.)).sum())}
    checks = {"win_and_profit": bool(own["funded"]["meets_55_and_positive_net_in_this_sample"]),
              "without_best_trade": bool(own["without_best_trade"]["funded"]["meets_55_and_positive_net_in_this_sample"]),
              "each_month_omitted": len(own["omit_each_month"]) >= MIN_CONFIRMATION_MONTHS
                  and all(item["funded"]["meets_55_and_positive_net_in_this_sample"] for item in own["omit_each_month"].values())}
    paired = {name: SEVERITY.robust_comparison(control.loc[entered.index], entered) for name, control in arms.items() if name != "model"}
    return {"all_scored": event.measure(model), "fixed_cut": own, "on_same_contracts_and_clocks": paired,
            "checks": checks, "passes": len(entered) >= MIN_CALIBRATION and all(checks.values()) and all(test["passes"] for test in paired.values())}


def assess(paid):
    reports = {name: {"all": compare(rows), "regime_side": {f"{state}/{side}": compare(rows.loc[indices])
                                                     for (state, side), indices in rows.groupby(["market_regime", "verdict"]).groups.items()}}
               for name, rows in paid.groupby("cohort")}
    trial = event.arm(paid, "model").assign(cohort="fresh_post_funding")
    control = event.arm(paid, "price_continuation").assign(cohort="fresh_post_funding")
    adaptive = ARCHIVE.observe({"fixed_post_funding_recipe": SEVERITY.admission_frames(control, trial)}, "fresh_post_funding",
                               cross_calendar=False, cuts=(CUT,))
    return {"independent": reports, "adaptive_six_hours": adaptive, "adaptive_score_cut": CUT}


def run():
    used, terms, hashes, original, old_scores = exclusions()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else freeze(used, terms, hashes, original, old_scores)
    if report["sources"] != hashes or report["plan"]["rule"] != RULE or any(report[key] != value for key, value in terms.items()):
        raise ValueError("Keep the original 45-point confirmation rule, source calendar and economic terms unchanged")
    choices = event.valid_plan(report, used)
    saved = report.get("new_exact_receipts", [])
    receipts, coverage, new = CROSS.depth.price_plans(report, {"confirmation": choices}, saved, all_choices=True, cache=RECEIPTS)
    paid = choices.merge(receipts, on=REF.KEYS, how="left", validate="one_to_one").dropna(subset=["price_sign", "long_net_pct", "short_net_pct"])
    evidence = assess(paid)
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
                    "funding_coverage": coverage, "new_exact_receipts": [*saved, *new], "evidence": evidence,
                    "evidence_sha256": STUDY.proof_hash(evidence), "scope": "Reproduce every earlier score, then independently reserve monthly-regime "
                    "balanced four-hour clocks outside earlier booked calendars. Compare the original 45-point rule to price continuation and cooling "
                    "of the funding surprise on the exact same contract and clock, and check removal of the best trade and each calendar month."})
    print("Fresh exact contracts", len(paid), "of", len(choices), flush=True)
    for cohort, tested in evidence["independent"].items():
        paid_stats = tested["all"]["fixed_cut"]["funded"]
        print(cohort, paid_stats["wins"], "/", paid_stats["n"], "net average", paid_stats["mean_net_pct"],
              "passes", tested["all"]["passes"], flush=True)
    print("Six-hour admissions", evidence["adaptive_six_hours"]["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
