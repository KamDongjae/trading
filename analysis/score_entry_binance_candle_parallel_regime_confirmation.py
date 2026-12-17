"""Compare one pending rule with independent parallel confirmations on exact four-hour outcomes."""

from argparse import ArgumentParser
from bisect import bisect_left
from collections import defaultdict
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_admission_walk as walk
import score_entry_binance_candle_cost_consensus_transfer as archive
import score_entry_binance_candle_minute_label_refit as minute
import score_entry_binance_candle_raw_direction_policy as policy
from score_entry_net_policy_audit import kst_now, observed_target
from simulation_review import write_json


REF, STUDY, CROSS = archive.REF, archive.STUDY, archive.CROSS
OUT = archive.OUT.with_stem("score_entry_binance_candle_parallel_regime_confirmation")
CACHE = OUT.parent / ".cache/binance_parallel_regime_confirmation_receipts.json"
RAW = archive.clearance.ordered.RAW
CONSENSUS = archive.clearance.GUARDED
MODELS = (RAW, archive.clearance.ordered.CONTROL, CONSENSUS, minute.DELAYED)
PANEL = "exact_portfolio"
FIELDS = [*REF.CLOCK, "cohort", "ticker", "contract", "verdict", "probability",
          "price_up_probability", "price_down_probability", "signed_strength"]


def tape(rows):
    parsed = pd.DataFrame(rows)
    parsed["signal_at"] = pd.to_datetime(parsed.signal_at, format="ISO8601")
    return parsed


def inputs():
    _, main, terms, hashes = archive.clearance.archived.inputs()
    added, receipts, _, known = archive.reserve(main, terms)
    stems = {
        "main_cost": archive.clearance.OUT,
        "extra_cost": archive.OUT,
        "main_minute": minute.OUT,
        "extra_minute": minute.OUT.with_stem("score_entry_binance_candle_minute_label_transfer"),
        "paid_low_score": archive.OUT.with_stem("score_entry_binance_candle_low_raw_score_transfer"),
        "paid_frozen_minute": archive.OUT.with_stem("score_entry_binance_candle_minute_label_transfer_frozen_minute"),
    }
    source = {}
    for label, path in stems.items():
        source[label], known[path.name] = archive.source_book(path, terms)
    extra = source["extra_cost"]
    if any(extra["sources"][name] != digest for name, digest in known.items() if name in extra["sources"]):
        raise ValueError("The independent cost-consensus calendars changed")
    if not added[REF.KEYS].equals(REF.PARSE(pd.DataFrame(extra["plan"][RAW]))[REF.KEYS]):
        raise ValueError("Use the original distinct funded clocks for every tested model")
    known_paid = CROSS.RECORD(main, [*REF.KEYS, *archive.PAID])
    for file in source.values():
        receipts.extend(file.get("new_exact_receipts", []))
    # Keep the per-clock contract already fixed by the quarterly holdout. Some of the other books
    # record two candidates at one clock; using the shared original nominee prevents duplicate exposure.
    original_minute = tape(source["main_minute"]["plan"][minute.DELAYED])
    shared = pd.MultiIndex.from_frame(main[REF.KEYS]).isin(pd.MultiIndex.from_frame(original_minute[REF.KEYS]))
    primary = main.loc[shared].assign(cohort="primary_2026")
    if len(primary) != len(original_minute) or not primary.signal_at.is_unique or set(primary.signal_at) != set(main.signal_at):
        raise ValueError("Use the original minute-model contract on each shared primary clock")
    baseline = pd.concat([primary, added], ignore_index=True).sort_values("signal_at").reset_index(drop=True)
    if not baseline.signal_at.is_unique or baseline.timestamp.shift(-1).lt(baseline.complete_at).any():
        raise ValueError("Each compared clock must reserve the same independent four-hour window")
    identity = baseline[[*REF.CLOCK, "cohort", "ticker", "contract"]]
    predictions = {}
    for name in MODELS:
        if name == RAW:
            aligned = baseline.assign(signed_strength=baseline.price_up_probability - baseline.price_down_probability)[FIELDS]
        else:
            if name == minute.DELAYED:
                first, second = source["main_minute"]["plan"], source["extra_minute"]["plan"]
            else:
                first, second = source["main_cost"]["plan"]["2026"], source["extra_cost"]["plan"]
            rated = tape([*first[name], *second[name]])
            fields = ["verdict", "probability", "price_up_probability", "price_down_probability", "signed_strength"]
            aligned = identity.join(rated.set_index(REF.KEYS)[fields], on=REF.KEYS, validate="one_to_one")
        if (not aligned.probability.between(0., 1.).all()
                or not np.isfinite(aligned[["price_up_probability", "price_down_probability", "signed_strength"]]).all(axis=None)
                or not np.allclose(aligned.signed_strength, aligned.price_up_probability - aligned.price_down_probability)
                or not aligned.verdict.eq(np.where(aligned.signed_strength >= 0., "LONG", "SHORT")).all()):
            raise ValueError(f"Each sealed score must reproduce its physical price direction for {name}")
        predictions[name] = CROSS.RECORD(aligned, FIELDS)
    return predictions, [*receipts, *known_paid], terms, {**hashes, **known}


def settled_predictions(report, carry):
    plan = {arm: REF.PARSE(pd.DataFrame(rows)) for arm, rows in report["plan"].items()}
    fixed = plan[RAW]
    existing = CROSS.depth.leaders.receipt_rows([*carry, *report.get("new_exact_receipts", [])])
    checks = existing.groupby(REF.KEYS)[archive.PAID]
    if ((checks.max() - checks.min()).abs() > 1.e-8).any(axis=None):
        raise ValueError("A contract and clock have conflicting exact archive payoffs")
    original = CROSS.RECORD(existing.drop_duplicates(REF.KEYS), [*REF.KEYS, *archive.PAID])
    extra = fixed.loc[fixed.cohort.ne("primary_2026")]
    paid, coverage, added = CROSS.depth.price_plans(report, {"validation": extra}, original, all_choices=True, cache=CACHE)
    actual = fixed[REF.KEYS].merge(paid, on=REF.KEYS, how="left", validate="one_to_one")
    complete = actual[archive.PAID].notna().all(axis=1)
    coverage["missing_across_all_calendars"] = int((~complete).sum())
    coverage["excluded_before_replay"] = CROSS.RECORD(actual.loc[~complete], REF.KEYS)
    frames = {}
    for arm, offers in plan.items():
        if not offers[REF.KEYS].equals(fixed[REF.KEYS]):
            raise ValueError("Match all forecasts and actual outcomes by the same contract and clock")
        priced = offers.loc[complete].merge(paid, on=REF.KEYS, how="left", validate="one_to_one")
        long = priced.verdict.eq("LONG")
        frames[arm] = priced.assign(net_pct=priced.long_net_pct.where(long, priced.short_net_pct))
    return frames, coverage, added


def book_predictions(report, carry):
    frames, coverage, added = settled_predictions(report, carry)
    baseline = frames[RAW].assign(cohort=PANEL)
    return {arm: archive.REPLAY.admission_frames(baseline, rows.assign(cohort=PANEL))
            for arm, rows in frames.items()}, coverage, added


def parallel_confirmation(frames):
    proposals, transitions = [], []
    for state, side in sorted({(state, side) for cells in frames.values() for _, state, side in cells}):
        histories = {model: frame.get(("all", state, side), []) for model, frame in frames.items()}
        due = {name: [(pd.Timestamp(row["complete_at"]) + policy.READY_LAG).isoformat() for row in book]
               for name, book in histories.items()}
        timestamps = {name: [row["signal_at"] for row in book] for name, book in histories.items()}
        by_clock = {name: {row["signal_at"]: row for row in book} for name, book in histories.items()}
        clocks = sorted({clock for times in timestamps.values() for clock in times})
        signals = defaultdict(list)
        for clock in clocks:
            signals[pd.Timestamp(clock).floor(walk.CADENCE)].append(clock)
        reviews = set(signals)
        reviews |= {pd.Timestamp(ready).floor(walk.CADENCE) + walk.CADENCE for dates in due.values() for ready in dates}
        previous, bounds = {}, {}

        def propose(clock):
            choices = []
            for name, rule in previous.items():
                row = by_clock[name].get(clock)
                if rule["status"] == "confirmed" and row is not None and row["probability"] >= rule["cut"]:
                    margins = rule["training"]["matched_trade_count_and_cost"]["omit_each_month"]
                    worst_margin = min(item["net_delta_pct_points"] for item in margins.values())
                    choices.append((worst_margin, rule["training"]["verified_clocks"], name, row, rule))
            if choices:
                _, _, model, row, rule = max(choices, key=lambda choice: choice[:3])
                proposals.append({**row, "model": model, "cut": rule["cut"], "sealed_review_at_kst": rule["review_at_kst"]})

        for block in sorted(time for time in reviews if time <= pd.Timestamp(clocks[-1]).floor(walk.CADENCE)):
            now = block.isoformat()
            current = signals[block]
            if now in current:
                propose(now)
            for model, rows in histories.items():
                earlier = bisect_left(timestamps[model], (block - policy.LOOKBACK).isoformat())
                ready = bisect_left(due[model], now)
                original = previous.get(model, {})
                if (earlier, ready) == bounds.get(model) and original.get("status") not in policy.FAILED_STATES:
                    continue
                bounds[model] = earlier, ready
                rule = policy.next_state(rows[earlier:ready], original, block)
                previous[model] = {**rule, "review_at_kst": now}
                if rule["status"] != original.get("status"):
                    transitions.append({"regime": state, "side": side, "model": model, "status": rule["status"],
                                        "review_at_kst": now, "latest_receipt_kst": due[model][ready - 1] if ready else None,
                                        "rule": previous[model]})
            for clock in current:
                if clock > now:
                    propose(clock)
    booked = policy.disjoint_entries(sorted(proposals, key=lambda row: (row["signal_at"], -row["probability"], row["contract"])))
    if any(row["sealed_review_at_kst"] >= row["signal_at"] for row in booked):
        raise ValueError("Every decision must use evidence before the forecast clock")
    return {"positions": walk.settled_statistics(booked), "actions": booked, "transitions": transitions}


def cutoff_diagnostics(frames, archives):
    """Measure which checks fail on the fully settled archive, without selecting a rule."""
    contexts = {}
    for model, variants in frames.items():
        for (gate, state, side), rows in variants.items():
            if gate != "all":
                continue
            summary = contexts.setdefault(f"{state}/{side}", {})
            cuts = summary[model] = {}
            for floor in policy.CUTS:
                proof = policy.proof(rows, floor, diagnostics=True)
                admitted = policy.disjoint_entries([row for row in rows if row["probability"] >= floor])
                paid = proof["funded"]
                sign = 1. if side == "LONG" else -1.
                matched = proof["matched_trade_count_and_cost"]
                omissions = proof["funded_omit_each_entry_month"]
                by_archive = {}
                for archive_name in ("primary_2026", "other_calendars"):
                    net = pd.Series([row["trial_net"] for row in admitted if archives[row["signal_at"]] == archive_name], dtype=float)
                    outcome = observed_target(net)
                    by_archive[archive_name] = {key: outcome[key] for key in ("n", "wins", "sum_net_pct")}
                cuts[f"{floor:.3f}"] = {
                    "n": paid["n"], "wins": paid["wins"], "sum_net_pct": paid["sum_net_pct"],
                    "months": proof["verified_trade_months"], "matched_n": matched["positions_per_arm"],
                    "enough_evidence": proof["enough_evidence"],
                    "meets_win_and_net": paid["meets_55_and_positive_net_in_this_sample"],
                    "direction_hits": sum(row["price_sign"] == sign for row in admitted),
                    "right_direction_without_net_win": sum(row["price_sign"] == sign and row["trial_net"] <= 0. for row in admitted),
                    "by_archive": by_archive,
                    "without_best_trade": {key: proof["funded_without_best_trade"][key] for key in ("n", "wins", "sum_net_pct")},
                    "month_omissions_below_target": {month: {key: outcome[key] for key in ("n", "wins", "sum_net_pct")}
                                                     for month, outcome in omissions.items()
                                                     if not outcome["meets_55_and_positive_net_in_this_sample"]},
                    "failed_checks": proof["failed_checks"],
                }
    return contexts


def main(*, diagnostics_only=False):
    plan, receipts, terms, sources = inputs()
    initial = {**terms, "status": "sealed_before_quote", "observed_at_kst": kst_now().isoformat(), "sources": sources,
               "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if any(report[key] != initial[key] for key in ("sources", "seal_sha256", "plan", *terms)):
            raise ValueError("Keep the original prospective rules and offline input forecasts on each retry")
    else:
        if diagnostics_only:
            raise ValueError("Run and settle both chronological replays before extending their diagnostics")
        report = initial
        write_json(OUT, report)
    frames, coverage, new = book_predictions(report, receipts)
    complete = not coverage["missing_across_all_calendars"]
    if diagnostics_only:
        saved = report.get("evidence", {})
        if (not complete or new or report["status"] != "historical_validation" or not saved
                or STUDY.proof_hash(saved) != report.get("evidence_sha256")):
            raise ValueError("Diagnostics require a verified replay with the same complete receipts")
        result, coverage = saved, report["funding_coverage"]
    elif complete:
        result = {"single_pending_rule": walk.observe(frames, PANEL, cross_calendar=False, cuts=policy.CUTS),
                  "parallel_pending_rules": parallel_confirmation(frames)}
    else:
        result = {}
    archives = {row["signal_at"]: "primary_2026" if row["cohort"] == "primary_2026" else "other_calendars"
                for row in report["plan"][RAW]}
    diagnostics = cutoff_diagnostics(frames, archives) if complete else {}
    write_json(OUT, {**report, "status": "historical_validation" if complete else "incomplete_pricing",
        "new_exact_receipts": [*report.get("new_exact_receipts", []), *new], "funding_coverage": coverage,
        "evidence": result, "evidence_sha256": STUDY.proof_hash(result),
        "fixed_cut_archive_diagnostics": diagnostics, "diagnostics_sha256": STUDY.proof_hash(diagnostics),
        "scope": "All models receive the same funded contract-and-clock outcomes. Compare one frozen pending rule with "
                 "independent pending confirmations for each model within a side and regime. Use the same 55% realized win "
                 "gate, candidate cutoffs, minimum samples, chronological proofs and loss monitoring. Choose among models "
                 "only after confirmation, by the frozen training evidence. Use the originally locked quarterly nominee "
                 "when the other archive contains two candidates at one hour. Never open overlapping four-hour positions."})
    for name, proof in result.items():
        print(name, "booked", proof["positions"]["paid"]["n"], "confirmed transitions",
              sum(row["status"] == "confirmed" for row in proof["transitions"]), flush=True)
    print("Missing funded receipts:", coverage["missing_across_all_calendars"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics-only", action="store_true", help="Keep the previously verified chronological replay")
    main(diagnostics_only=parser.parse_args().diagnostics_only)
