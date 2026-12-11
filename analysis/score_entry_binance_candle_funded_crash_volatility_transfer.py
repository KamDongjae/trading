"""Reprice unused four-hour crash entries with the frozen volatility score and 55% cut."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import binance_public_hourly_backfill as backfill
import score_entry_binance_candle_funded_frozen_payoff_transfer as transfer
import score_entry_binance_candle_funded_volatility_score as volatility
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


AUDIT, DENSE, ROTATION = transfer.AUDIT, transfer.DENSE, transfer.ROTATION
OUT = volatility.OUT.with_stem("score_entry_binance_candle_funded_crash_volatility_transfer")
CASHFLOW_FIELDS = ["net_pct", "long_net_pct", "short_net_pct", "long_funding_pct", "original_net_pct"]
MODEL = "regime_residuals"


def unused_crash_clocks(args, book, refs, market, observed, years):
    first, end = pd.Timestamp(years[0], 1, 1), pd.Timestamp(years[-1] + 1, 1, 1)
    blocked, source_counts = transfer.prior_windows(args, book, refs, observed, since=first - ROTATION.HOLD)
    inputs = [transfer.archived_calendar(args, refs, year) for year in years]
    proposals, original = (pd.concat(parts, ignore_index=True) for parts in zip(*inputs, strict=True))
    candidates = original.loc[original.market_regime.eq("crash") & original.signal_at.ge(first) & original.signal_at.lt(end)
                              & (original.complete_at + AUDIT.SETTLEMENT_LAG).lt(observed)]
    unused = DENSE.windows.separate_from(candidates, blocked)
    fields = [*transfer.FIELDS, "probability"]
    legacy = unused[fields].reset_index(drop=True).assign(cohort=transfer.LEGACY)

    clocks = market.index[market.market_state.eq("crash") & (market.index >= first) & (market.index < end)]
    tape = pd.DataFrame({"signal_at": clocks, "timestamp": clocks + ROTATION.ENTRY,
                         "complete_at": clocks + ROTATION.ENTRY + ROTATION.HOLD, "market_regime": "crash"})
    tape = tape.loc[(tape.complete_at + AUDIT.SETTLEMENT_LAG).lt(observed)]
    wide_blocked = transfer.past_ranges.merge_windows(pd.concat([blocked, proposals], ignore_index=True))
    available = DENSE.windows.separate_from(tape, wide_blocked)
    sampled, _ = transfer.HOLDOUT.sample_clocks(available, wide_blocked, per_state=128, salt="crash-volatility-55-v1")
    wide = available.loc[available.signal_at.isin(sampled)].copy()
    wide["block_start"] = wide.signal_at.dt.to_period("M").dt.start_time
    counts = {name: frame.signal_at.dt.year.value_counts().to_dict() for name, frame in (
        ("original_offered", candidates), ("original_unused", legacy), ("wide_offered", tape),
        ("wide_unused", available), ("wide_nonoverlapping", wide))}
    print("Unused crash clocks by year:", counts, flush=True)
    return legacy, wide, {"excluded_prior_sources": source_counts, **counts}


def independently_scored(training, previous, proposals, prior):
    reproduced = pd.DataFrame(prior["predictions"][MODEL])
    reproduced["signal_at"] = pd.to_datetime(reproduced.signal_at, format="ISO8601")
    keys = ["signal_at", "contract", "cohort"]
    cols = ["signed_strength", "return_scale", "p_long", "p_short"]
    results = []
    with threadpool_limits(limits=2):
        for boundary, end, receipt in zip(DENSE.FOLDS, (*DENSE.FOLDS[1:], pd.Timestamp("2027-01-01")), prior["folds"], strict=True):
            past, calibration = volatility.fold_inputs(training, boundary)
            if (len(past), len(calibration)) != (receipt["trained"], receipt["calibrated"]):
                raise ValueError("The training and calibration intervals must reproduce the previous fit")
            old = previous.loc[previous.signal_at.ge(boundary) & previous.signal_at.lt(end)]
            new = proposals.loc[proposals.signal_at.ge(boundary) & proposals.signal_at.lt(end)]
            offered = pd.concat([old, new], ignore_index=True)
            rated, _ = volatility.fit_and_score(past, calibration, offered)
            proven = rated[MODEL].iloc[:len(old)].set_index(keys).sort_index()
            saved = reproduced.loc[reproduced.signal_at.ge(boundary) & reproduced.signal_at.lt(end)].set_index(keys).sort_index()
            if not (proven.index.equals(saved.index) and np.allclose(proven[cols], saved[cols], atol=1e-10, rtol=0.)):
                raise ValueError("The frozen yearly score failed to reproduce all previous predictions")
            results.append(rated[MODEL].iloc[len(old):])
    return pd.concat(results, ignore_index=True)


def score_2024(book, features, market, boundary, history):
    start = boundary - pd.DateOffset(years=1)
    hourly, _ = DENSE.closed_features(book, label_from=start, label_before=boundary, history=history)
    training, calibration = volatility.fold_inputs(volatility.add_context(hourly, market), boundary)
    with threadpool_limits(limits=2):
        scored, counts = volatility.fit_and_score(training, calibration, features)
    return scored[MODEL], {"trained": len(training), "calibrated": len(calibration),
                           "first_training_signal": training.signal_at.min().isoformat(),
                           "first_calibration_signal": calibration.signal_at.min().isoformat(),
                           "latest_training_exit": training.complete_at.max().isoformat(),
                           "latest_calibration_exit": calibration.complete_at.max().isoformat(),
                           "calibration_clocks_by_regime": counts}


def choose(rows):
    passing = rows.loc[rows.probability.ge(TARGET)].copy()
    ordered = (passing.sort_values(["probability", "contract"], ascending=[False, True])
               .drop_duplicates("signal_at").sort_values("timestamp"))
    booked = AUDIT.BOOK(ordered).sort_values("timestamp") if len(ordered) else ordered
    if booked.timestamp.shift(-1).lt(booked.complete_at).any():
        raise ValueError("Crash validation slots must remain separate")
    return booked.assign(confidence=booked.probability)


def records(rows, fields):
    details = rows[fields].copy()
    for key in {"signal_at", "timestamp", "complete_at", "block_start"}.intersection(fields):
        details[key] = details[key].map(pd.Timestamp.isoformat)
    return details.astype(object).where(details.notna(), None).to_dict("records")


def settle(booked, observed, cache):
    if booked.empty:
        results = booked.assign(**dict.fromkeys(CASHFLOW_FIELDS, np.nan))
        return results, {"planned_distinct_actions": 0, "minute_paths": 0, "exact_funding": 0}
    pools = {label: rows.drop(columns="net_pct").assign(chosen_side=rows.verdict, verdict="LONG")
             for label, rows in booked.groupby("cohort")}
    groups, coverage = ROTATION.settle(pools, booked.signal_at, observed, cache=cache)
    paid = pd.concat(groups.values()).sort_values("timestamp")
    resolved = paid.assign(verdict=paid.chosen_side, long_net_pct=paid.net_pct,
                           net_pct=paid.net_pct.where(paid.chosen_side.eq("LONG"), paid.short_net_pct),
                           original_net_pct=paid.net_pct.where(paid.original_side.eq("LONG"), paid.short_net_pct)
                           .where(paid.original_side.notna()))
    return resolved, coverage


def run(args):
    source = volatility.OUT.read_bytes()
    prior = json.loads(source)
    book, refs, archive_id, digest = volatility.evaluation_book(args)
    if (refs, archive_id, digest) != (prior["references"], prior["admission_report_sha256"], prior["transfer_receipt_sha256"]):
        raise ValueError("The crash extension requires the original volatility score evaluation archive")
    years = (2024,) if args.historical_2024 else (2025, 2026)
    first = pd.Timestamp(years[0], 1, 1)
    output = OUT.with_stem(OUT.stem + "_2024") if args.historical_2024 else OUT
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    market_start = first - pd.DateOffset(years=1)
    history = args.historical_archive if args.historical_2024 else None
    proof = {}
    if history is not None:
        source_history = ROTATION.ARCHIVE.ROOT / "history_binance"
        manifest = backfill.build(source_history, history)
        proof["earlier_hourly_archive"] = {"contracts": len(manifest["files"]), "source": manifest["source"],
                                          "monthly_files": sum(v["monthly_files"] for v in manifest["files"].values()),
                                          "missing_months": sum(len(v["missing_months"]) for v in manifest["files"].values()),
                                          "overlap_rows_compared": sum(v["local_overlap_rows"] for v in manifest["files"].values()),
                                          "overlap_differences_by_contract": {v["exchange"]: v["overlap_differences"]
                                                                              for v in manifest["files"].values()
                                                                              if v["overlap_differences"]},
                                          "manifest_sha256": sha256((history / "hourly_2023_manifest.json").read_bytes()).hexdigest()}
    market = transfer.payoff.funded.market_history(observed, start=market_start, history=history)
    legacy, wide, availability = unused_crash_clocks(args, book, refs, market, observed, years)
    features = transfer.score_features(legacy, wide, since=first)
    if features.empty:
        features = features.reindex(columns=[*transfer.FIELDS, "cohort", "probability", *DENSE.FEATURES])
    features = volatility.add_context(features, market).assign(long_net=np.nan, short_net=np.nan)
    if args.historical_2024:
        rated, earlier_fit = score_2024(book, features, market, first, history)
        proof["earlier_fit"] = earlier_fit
    else:
        hourly, previous = DENSE.closed_features(book)
        training, previous = volatility.add_context(hourly, market), volatility.add_context(previous, market)
        rated = independently_scored(training, previous, features, prior)
        proof["reproduced_previous_scores"] = len(previous)
    booked = choose(rated)
    fields = [*transfer.FIELDS, "cohort", "original_side", "market_state", "probability", "p_long", "p_short", "signed_strength"]
    plan = records(booked, fields)
    identity = sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    scored_clocks = {
        name: rows.groupby(rows.signal_at.dt.year).signal_at.nunique().to_dict()
        for name, rows in rated.groupby("cohort")
    }
    report = {"status": "sealed_before_funding", "observed_at_kst": observed.isoformat(), "references": refs,
              "volatility_report_sha256": sha256(source).hexdigest(), **proof,
              "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "hold_minutes": 240, "entry_delay_minutes": 5,
              "model": MODEL, "fixed_score_floor": TARGET, "by_calendar": availability, "sealed_plan_sha256": identity,
              "scored_clocks": scored_clocks,
              "scored_contract_candidates": {name: rows.signal_at.dt.year.value_counts().to_dict() for name, rows in rated.groupby("cohort")},
              "sealed_orders": plan,
              "protocol": ("Keep the same score recipe, disjoint training and calibration windows, and 55% probability cut. "
                           "Use previously unpriced original proposals and separate liquid-universe crash clocks, without "
                           "overlapping a known priced position. Book one eligible contract per slot before fetching minute prices "
                           "or paid funding. Reproduce the earlier scores in 2025 and 2026. Test 2024 using a separate pre-2024 fit.")}
    write_json(output, report)
    print("Crash positions sealed before reading minute prices:", booked.cohort.value_counts().to_dict(), flush=True)
    resolved, coverage = settle(booked, observed, args.new_receipts)
    audits = {}
    for year in years:
        annual = resolved.loc[resolved.signal_at.dt.year.eq(year)]
        audits[str(year)] = {}
        for calendar in (transfer.LEGACY, transfer.WIDE):
            rows = annual.loc[annual.cohort.eq(calendar)]
            proof = transfer.evidence(rows)
            if calendar == transfer.LEGACY:
                proof["original_on_same_clocks"] = AUDIT.quality(rows.assign(net_pct=rows.original_net_pct))
            audits[str(year)][calendar] = proof
    write_json(output, {**report, "status": "settled", "funding_coverage": coverage, "replications": audits,
                        "settled_orders": records(resolved, [*fields, *CASHFLOW_FIELDS])})


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--new-receipts", type=Path, required=True)
    parser.add_argument("--historical-2024", action="store_true")
    parser.add_argument("--historical-archive", type=Path)
    args = parser.parse_args()
    if args.historical_2024 and args.historical_archive is None:
        parser.error("--historical-2024 requires --historical-archive for the earlier Binance candles")
    run(args)
