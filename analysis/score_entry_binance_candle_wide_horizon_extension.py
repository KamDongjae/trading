"""Settle the reserved Binance calendar and test earlier-only six-hour rules."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_funded_regime_transition_direction as regimes
import score_entry_binance_candle_wide_horizon_followup as followup
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


OUT = followup.OUT.with_stem("score_entry_binance_candle_wide_horizon_extension")
REGISTRATION = followup.OUT.with_stem("score_entry_binance_candle_wide_horizon_reserved_extension")
CACHE = OUT.parent / ".cache/binance_wide_horizon_extension_receipts.json"
REF, STUDY, CROSS, WIDE = followup.REF, followup.STUDY, followup.CROSS, followup.wide
REPLAY, PICK = followup.REPLAY, followup.PICK
BOOK, CONTROL = "unused_wide_extension", followup.REGISTERED
FIXED_RULES = (WIDE.ARMS[1], WIDE.ARMS[2], WIDE.ARMS[3])
NOMINEE_FIELDS = [*REF.CLOCK, "cohort", "ticker", "contract", "verdict", "probability", "price_up_probability", "price_down_probability"]


def inputs():
    before, original, first, second, receipts, terms, sources = followup.inputs()
    material, earlier = REGISTRATION.read_bytes(), followup.OUT.read_bytes()
    frozen, previous = json.loads(material), json.loads(earlier)
    sources = {**sources, followup.OUT.name: sha256(earlier).hexdigest()}
    if (frozen["status"] != "calendar_sealed_before_pricing" or previous["status"] != "historical_validation"
            or frozen["sources"] != sources or STUDY.proof_hash(frozen["plan"]) != frozen["seal_sha256"]
            or STUDY.proof_hash(previous["plan"]) != previous["seal_sha256"]
            or any(frozen[key] != value for key, value in terms.items())):
        raise ValueError("Use the original extension registration and matching upstream terms")
    held, earlier_anchors = followup.reserve(original, first, second)
    old = pd.concat([held[REF.WINDOW], earlier_anchors["registered_leader"][REF.WINDOW]], ignore_index=True)
    clocks = REF.PARSE(pd.DataFrame(frozen["plan"]["clocks"]))
    observe = pd.Timestamp(frozen["evaluation_through_kst"])
    if (not clocks.signal_at.is_unique or not clocks.signal_at.is_monotonic_increasing
            or clocks.timestamp.shift(-1).lt(clocks.complete_at).any() or len(PICK.without_overlap(clocks, old)) != len(clocks)
            or not clocks.cohort.eq(BOOK).all() or clocks.market_regime.value_counts().to_dict() != frozen["clock_counts"]
            or not clocks.timestamp.eq(clocks.signal_at + STUDY.ROTATION.ENTRY).all()
            or not clocks.complete_at.eq(clocks.timestamp + STUDY.ROTATION.HOLD).all()
            or not (clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observe).all()):
        raise ValueError("The sealed extension must preserve separate, matured four-hour slots")
    manifest = {**sources, REGISTRATION.name: sha256(material).hexdigest()}
    return before, held, previous, [*receipts, *previous["new_exact_receipts"]], terms, manifest, clocks, observe, frozen


def nominate(clocks, observed, catalog):
    market = regimes.market_history(observed, start=REF.START)
    candles = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK], since=REF.START,
                                         supplemental=CROSS.measurements, catalog=catalog)
    panel = CROSS.design(candles, market)
    registered = registration.load()
    with threadpool_limits(limits=2):
        scored = CROSS.rate_candidates(registered["raw_models"], panel)
    ordered = scored.dropna(subset=["probability"]).sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
    leaders = ordered.drop_duplicates("signal_at").drop(columns="cohort").merge(clocks[["signal_at", "cohort", "market_regime"]],
        on=["signal_at", "market_regime"], how="inner", validate="one_to_one")
    if len(leaders) != len(clocks):
        raise ValueError("Each sealed extension clock needs its original market state and a registered liquid nominee")
    return leaders[NOMINEE_FIELDS], registered["metadata"]["revision"]


def paid_books(forecasts, quotes):
    books = {}
    for name, rows in forecasts.items():
        rows = rows.merge(quotes[[*REF.KEYS, *followup.PAID]], on=REF.KEYS, how="left", validate="one_to_one")
        long = rows.verdict.eq("LONG")
        books[name] = rows.assign(net_pct=rows.long_net_pct.where(long, rows.short_net_pct),
                                  direction_hit=rows.price_sign.eq(np.where(long, 1., -1.)))
    return books


def historical_walk(before, current, previous, quotes):
    registered, _, _, _ = WIDE.replay.archive.source_book()
    prior = {name: WIDE.rate_plan(before["plan"][name], registered, REF.KEYS) for name in FIXED_RULES}
    parsed = {name: REF.PARSE(pd.DataFrame(previous["plan"]["forecasts"]["registered_leader"][name]))
              for name in (CONTROL, *FIXED_RULES)}
    followup_exact = paid_books(parsed, quotes)
    later = {name: pd.concat([followup_exact[name], current[name]], ignore_index=True) for name in (CONTROL, *FIXED_RULES)}
    base = pd.concat([registered, later[CONTROL]], ignore_index=True)
    cases = {name: pd.concat([prior[name], later[name]], ignore_index=True) for name in FIXED_RULES}
    if not base.signal_at.is_unique or any(not slots[REF.KEYS].equals(base[REF.KEYS]) for slots in cases.values()):
        raise ValueError("Keep all policy history on the same registered contracts and disjoint observation clocks")
    arms = {name: REPLAY.admission_frames(base, rows.loc[rows.passes_loss_gate & rows.net_pct.notna()]) for name, rows in cases.items()}
    return WIDE.replay.archive.PARENT.walk.observe(arms, BOOK, cross_calendar=True, cuts=WIDE.replay.archive.PARENT.policy.CUTS)


def settle(report, carry, before, previous):
    raw = followup.DEPTH.leaders.receipt_rows([*carry, *report.get("new_exact_receipts", [])])
    ranges = raw.groupby(REF.KEYS)[followup.PAID].agg(["min", "max"])
    if (ranges.xs("max", level=1, axis=1) - ranges.xs("min", level=1, axis=1)).abs().gt(1.e-8).any(axis=None):
        raise ValueError("A reused contract-window has inconsistent exact settlements")
    cached = CROSS.RECORD(raw.drop_duplicates(REF.KEYS), [*REF.KEYS, *followup.PAID])
    forecasts = {name: REF.PARSE(pd.DataFrame(rows, columns=followup.FIELDS)) for name, rows in report["plan"]["forecasts"].items()}
    quotes, coverage, added = followup.DEPTH.price_plans({**report, "observed_at_kst": kst_now().isoformat()}, forecasts, cached,
                                                        all_choices=True, cache=CACHE)
    books = paid_books(forecasts, quotes)
    base = books[CONTROL]
    scopes = {"all": base.index}
    half = pd.Timestamp("2026-07-01")
    scopes.update({"first_half": base.loc[base.signal_at.lt(half)].index, "second_half": base.loc[base.signal_at.ge(half)].index})
    scopes.update({state: rows.index for state, rows in base.groupby("market_regime")})
    outcomes = {name: followup.report_scope(base.loc[index], {arm: rows.loc[index] for arm, rows in books.items()}) for name, index in scopes.items()}
    contexts = {}
    for state, anchor in base.groupby("market_regime"):
        contexts[state] = {}
        for side in ("LONG", "SHORT"):
            # Match counts only within the same market regime and the same chosen side.
            control = anchor.loc[anchor.verdict.eq(side)]
            eligible = {name: rows.loc[anchor.index].loc[lambda sample: sample.verdict.eq(side)] for name, rows in books.items()}
            contexts[state][side] = followup.report_scope(control, eligible)
    evidence = {"scopes": outcomes, "by_regime_and_side": contexts, "six_hour_rules": historical_walk(before, books, previous, quotes)}
    return evidence, coverage, added


def main():
    before, raw, previous, carried, terms, sources, clocks, observed, frozen = inputs()
    if OUT.exists():
        report = json.loads(OUT.read_bytes())
        if (report["sources"] != sources or report["calendar_seal_sha256"] != frozen["seal_sha256"]
                or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]):
            raise ValueError("A retry must preserve the reserved clocks and published candidates")
    else:
        catalog, catalog_proof = followup.quarterly.historical_catalog(frozen["registered_at_kst"])
        leaders, revision = nominate(clocks, observed, catalog)
        print("Nominated an incumbent before repricing or applying the wide models:", len(leaders), flush=True)
        plan = {"clocks": frozen["plan"]["clocks"], "nominees": CROSS.RECORD(leaders, NOMINEE_FIELDS)}
        report = {**terms, "sources": sources, "status": "nominees_sealed", "observed_at_kst": kst_now().isoformat(),
                  "calendar_seal_sha256": frozen["seal_sha256"], "nomination_revision": revision, "catalog": catalog_proof,
                  "nominees_sha256": STUDY.proof_hash(plan["nominees"]), "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
        write_json(OUT, report)
    if "forecasts" not in report["plan"]:
        leaders = REF.PARSE(pd.DataFrame(report["plan"]["nominees"], columns=NOMINEE_FIELDS))
        choices = followup.rerate(before, raw, {BOOK: leaders})[BOOK]
        plan = {**report["plan"], "forecasts": choices}
        report = {**report, "status": "sealed_before_pricing", "reproduced_original_wide_clocks": len(raw),
                  "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
        write_json(OUT, report)
    result, coverage, added = settle(report, carried, before, previous)
    write_json(OUT, {**report, "status": "historical_validation", "priced_at_kst": kst_now().isoformat(),
        "funding_coverage": coverage, "new_exact_receipts": [*report.get("new_exact_receipts", []), *added],
        "evidence": result, "evidence_sha256": STUDY.proof_hash(result)})
    for name, row in result["scopes"]["all"].items():
        position = row["at_55"]["paid"]
        print(name, row["price_hits"], "/", row["exact"], "direction hits;", position["wins"], "/", position["n"],
              "funded wins;", round(position["sum_net_pct"], 3), flush=True)
    print("Six-hour admissions", result["six_hour_rules"]["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    main()
