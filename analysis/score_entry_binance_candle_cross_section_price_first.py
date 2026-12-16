"""Verify price-first contract selection across all five fixed Binance market regimes."""

from hashlib import sha256
import json

import pandas as pd

import score_entry_binance_candle_cross_section_fresh_holds as fresh
import score_entry_binance_candle_direction_confidence as confidence
import score_entry_binance_candle_extreme_candidate_depth as depth
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


ARCHIVE, REPLAY, BASE = confidence.ARCHIVE, confidence.replay, confidence.BASE
REF, STUDY, cross = depth.REF, depth.STUDY, depth.cross
OUT = cross.OUT.with_stem("score_entry_binance_candle_cross_section_price_first")
CACHE = OUT.parent / ".cache/binance_cross_section_price_first_receipts.json"
STATES = confidence.REGIMES


def sources():
    archived, model, _, terms = ARCHIVE.rank.source_reports()
    cases, _, baseline_terms, _ = ARCHIVE.sources()
    fresh_bytes = fresh.OUT.read_bytes()
    recent = json.loads(fresh_bytes)
    if (terms != baseline_terms or any(recent[k] != v for k, v in terms.items()) or recent["status"] != "settled"
            or STUDY.proof_hash(recent["plan"]) != recent["seal_sha256"]
            or STUDY.proof_hash(recent["evidence"]) != recent["evidence_sha256"]
            or model["metadata"]["parent_revision"] != terms["revision"]
            or pd.Timestamp(model["metadata"]["training"]["latest_fit_exit_kst"]) >= cross.VALIDATION):
        raise ValueError("Keep the same frozen cross-section model, clocks and four-hour billed returns")
    early = pd.concat(BASE.history.check_plan(archived[0]).values(), ignore_index=True)
    recent_candidates = REF.PARSE(pd.DataFrame(recent["plan"]["forecasts"]))
    expected = REPLAY.entries(pd.concat([early, cases, recent_candidates], ignore_index=True)).sort_values("signal_at")
    if (not expected.signal_at.is_unique or expected.timestamp.shift(-1).lt(expected.complete_at).any()
            or not expected.market_regime.isin(STATES).all()):
        raise ValueError("Reserve exactly one original position per non-overlapping four-hour clock")
    files = (BASE.history.OUT, ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.extension.OUT, depth.OUT, depth.registration.PLAN)
    hashes = {**{path.name: sha256(path.read_bytes()).hexdigest() for path in files},
              fresh.OUT.name: sha256(fresh_bytes).hexdigest()}
    exact = (*archived, recent, *(json.loads(path.read_bytes()) for path in (ARCHIVE.rank.OUT, ARCHIVE.extension.OUT, depth.OUT)))
    stored = ARCHIVE.rank.nomination.receipts.distinct_receipts(*exact)
    return model, terms, hashes, expected, stored


def prepare(model, terms, hashes, expected):
    observed = kst_now()
    market = STUDY.PAYOFF.funded.market_history(observed, start=cross.VALIDATION)
    choices = depth.score_calendar(model, expected, market, include_second=False, include_tilt=True)
    plan = {arm: cross.RECORD(rows, depth.FIELDS) for arm, rows in choices.items()}
    policy = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": hashes,
              "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
              "scope": ("Keep each already-approved 55-point reference clock, side and four-hour hold. Compare the highest raw "
                        "funded score with a price-probability-priority rule and with a ranking that multiplies the raw funded "
                        "score by its price probability. Require the same 55-point floor, with a separate 52.5-point diagnostic. "
                        "Select a route by regime and side using only already settled 2025 pairs. The later calendar and paired "
                        "funded outcomes remain separate. Previously measured market clocks can have newly priced alternative "
                        "contracts, and the fresh calendar remains outside the original model-family holding windows.")}
    write_json(OUT, policy)
    return policy


def settled_tape(report, frames, stored, *, name, past):
    assets = {arm: positions.loc[positions.signal_at.lt(REF.START).eq(past)] for arm, positions in frames.items()}
    known = {tuple(row[key] for key in REF.KEYS): row for row in [*stored, *report.get(f"{name}_new_receipts", [])]}
    quotes, coverage, additions = cross.depth.price_plans(report, assets, list(known.values()), all_choices=True, cache=CACHE)
    report = {**report, f"{name}_new_receipts": [*report.get(f"{name}_new_receipts", []), *additions],
              f"{name}_quote_coverage": coverage}
    return report, assets, quotes


def main():
    model, terms, hashes, expected, stored = sources()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(model, terms, hashes, expected)
    tape = depth.validate(report, terms, hashes, expected)
    report, earlier, funding = settled_tape(report, tape, stored, name="earlier", past=True)
    if report["earlier_quote_coverage"]["missing_exact"]:
        write_json(OUT, {**report, "status": "incomplete_earlier_pricing"})
        raise ValueError("Every earlier rule-selection trade needs an exact settlement before testing 2026")
    _, _, routes = depth.learn(depth.price_choices(earlier, funding), STATES)
    selected = {"/".join(key): value for key, value in routes.items()}
    if report.get("rules_sealed_before_holdout_pricing", selected) != selected:
        raise ValueError("Reproduce the earlier regime-and-side rule before settling the independent contracts")
    report = {**report, "rules_sealed_before_holdout_pricing": selected, "status": "rules_sealed_before_holdout_pricing"}
    write_json(OUT, report)
    report, _, quotes = settled_tape(report, tape, [*stored, *report["earlier_new_receipts"]], name="held", past=False)
    proof = depth.assess(tape, quotes, states=STATES, compare_calendars=True)
    if proof["rule_by_regime_and_side"] != selected:
        raise ValueError("No later result may alter the rule chosen from 2025")
    write_json(OUT, {**report, "status": "incomplete_holdout_pricing" if report["held_quote_coverage"]["missing_exact"]
        else "historical_validation", "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof)})
    for label in ("all", "outside_cross_section_and_funded_vintages"):
        for arm, row in proof["independent_2026"][label].items():
            paid = row["trial"]
            print(label, arm, "funded", paid["wins"], paid["n"], "actual directions", row["trial_physical_hits"],
                  "equal-entry gain", round(row["net_delta_pct_points"], 3), "passes", row["passes"])


if __name__ == "__main__":
    main()
