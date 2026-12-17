"""Compare monotone, time-ordered score calibration with frozen Binance forecasts."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import isotonic_regression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_parallel_regime_confirmation as prior
import score_entry_binance_candle_payoff_weighted_direction as direction
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


OUT = prior.OUT.with_stem("score_entry_binance_candle_rolling_score_reliability")
RAW, STATIC, POOLED, LOCAL = prior.RAW, "frozen_2025_curve", "rolling_pooled_curve", "rolling_regime_curve"
EDGES = np.array([0., .20, .35, .45, .55, .65, .80, 1.])
MIDPOINTS = (EDGES[:-1] + EDGES[1:]) / 2.
PROBABILITIES = ("conditional_price_up", "long_clearance", "short_clearance")
LOOKBACK, HALF_LIFE = pd.Timedelta(days=180), pd.Timedelta(days=60)
BASE_WEIGHT, REGIME_WEIGHT = 24., 16.
FIELDS = [*prior.FIELDS, "calibration_calendar", "review_at_kst"]


def market_book(rows, costs):
    names = ("price_up_probability", "price_down_probability")
    if (not np.isfinite(rows[list(names)]).all(axis=None) or not rows[list(names)].ge(0.).all(axis=None)
            or not rows[list(names)].sum(axis=1).between(1.e-8, 1. + 1.e-10).all()):
        raise ValueError("Each forecast needs finite, jointly coherent price probabilities")
    book = direction.REPLAY.attach_prior(rows.assign(original_hurdle=rows.probability.div(
        rows.price_up_probability.where(rows.verdict.eq("LONG"), rows.price_down_probability))))
    chance = direction.confidence.conditional_costs(book, costs)
    return book.assign(conditional_price_up=book.original_up_nonflat, long_clearance=chance["LONG"], short_clearance=chance["SHORT"])


def fit_labels(rows):
    prices = rows.price_sign.to_numpy()
    if not np.isin(prices, [-1., 0., 1.]).all() or rows[["long_net_pct", "short_net_pct"]].isna().any(axis=None):
        raise ValueError("Calibrate only with fully verified price and funded outcomes")
    valid = np.column_stack([prices != 0., prices == 1., prices == -1.])
    outcomes = np.column_stack([prices == 1., rows.long_net_pct.gt(0.), rows.short_net_pct.gt(0.)])
    return valid, outcomes


def counts(slots, labels, valid, weight):
    result, success = [], []
    for codes, hits, supported in zip(slots.T, labels.T, valid.T, strict=True):
        mass = weight * supported
        result.append(np.bincount(codes, weights=mass, minlength=len(MIDPOINTS)))
        success.append(np.bincount(codes, weights=mass * hits, minlength=len(MIDPOINTS)))
    return np.stack(result), np.stack(success)


def estimate_curve(totals, successes, prior_values, prior_weight):
    effective = totals + prior_weight
    mean = (successes + prior_weight * prior_values) / effective
    return np.stack([isotonic_regression(column, weights=weight).x for column, weight in zip(mean, effective, strict=True)])


def transfer_curve(rows, curves):
    knots = np.r_[0., MIDPOINTS, 1.]
    return np.column_stack([np.interp(x, knots, np.r_[0., curve, 1.])
                            for x, curve in zip(rows[list(PROBABILITIES)].to_numpy().T, curves, strict=True)])


def clock_inputs(rows):
    groups = rows.groupby("signal_at").signal_at.transform("size")
    slots = np.searchsorted(EDGES[1:-1], rows[list(PROBABILITIES)].to_numpy(), side="right")
    return slots, *fit_labels(rows), 1. / groups.to_numpy()


def forecast(rows, curve_values):
    up_given_move, long_clear, short_clear = curve_values.T
    up = (1. - rows.original_flat) * up_given_move
    down = (1. - rows.original_flat) * (1. - up_given_move)
    long = up.ge(down)
    score = np.where(long, up * long_clear, down * short_clear)
    verdict = np.where(long, "LONG", "SHORT")
    if not (np.isfinite(score).all() and (score >= 0.).all() and (score <= np.maximum(up, down)).all()):
        raise ValueError("The entry score must stay within its calibrated physical direction probability")
    return rows.assign(verdict=verdict, price_up_probability=up, price_down_probability=down, signed_strength=up - down,
                       probability=score, original_up_nonflat=up_given_move,
                       direction_hit=rows.price_sign.eq(np.where(long, 1., -1.)),
                       net_pct=rows.long_net_pct.where(long, rows.short_net_pct))


def mature_tape(seed, held, *, strict):
    tape = pd.concat([seed.assign(calibration_calendar="seed_2025"), held], ignore_index=True)
    tape = tape.assign(ready_at=tape.complete_at + direction.STUDY.AUDIT.SETTLEMENT_LAG).sort_values("ready_at", ignore_index=True)
    ready = tape.ready_at.to_numpy()
    states, calendars = tape.market_regime.to_numpy(), tape.calibration_calendar.to_numpy()
    slots, labels, valid, weights = clock_inputs(tape)
    ratings = {name: np.empty((len(held), len(PROBABILITIES))) for name in (POOLED, LOCAL)}
    reviews = (held.signal_at - pd.Timedelta(nanoseconds=1)).dt.floor(prior.walk.CADENCE)
    receipts = []
    for (review, calendar), group in held.groupby([reviews, "calibration_calendar"], sort=True):
        left, right = ready.searchsorted([(review - LOOKBACK).to_datetime64(), review.to_datetime64()], side="left")
        earlier = np.arange(left, right)
        if strict:
            earlier = earlier[calendars[earlier] != calendar]
        if not group.signal_at.gt(review).all() or not (ready[earlier] < review.to_datetime64()).all():
            raise ValueError("Forecasts must use only receipts matured strictly before a completed six-hour review")
        age = (review.to_datetime64() - ready[earlier]) / np.timedelta64(1, "D")
        mass = np.exp2(-age / (HALF_LIFE / pd.Timedelta(days=1))) * weights[earlier]
        local_slots, local_labels, local_valid = slots[earlier], labels[earlier], valid[earlier]
        total, paid = counts(local_slots, local_labels, local_valid, mass)
        pooled = estimate_curve(total, paid, MIDPOINTS, BASE_WEIGHT)
        ratings[POOLED][group.index] = transfer_curve(group, pooled)
        for state, rows in group.groupby("market_regime"):
            local = states[earlier] == state
            n, hit = counts(local_slots[local], local_labels[local], local_valid[local], mass[local])
            # Neighboring regimes provide a prior, without counting the same labeled clock twice.
            others = estimate_curve(total - n, paid - hit, MIDPOINTS, BASE_WEIGHT)
            revised = estimate_curve(n, hit, others, REGIME_WEIGHT)
            ratings[LOCAL][rows.index] = transfer_curve(rows, revised)
        receipts.append({"review_at_kst": review.isoformat(), "test_calendar": calendar,
                         "last_receipt_at_kst": pd.Timestamp(ready[earlier[-1]]).isoformat() if len(earlier) else None,
                         "source_calendars": sorted(set(calendars[earlier])), "eligible_receipts": len(earlier)})
    return {name: forecast(held, values).assign(review_at_kst=reviews) for name, values in ratings.items()}, receipts


def frozen(seed, held):
    cutoff = prior.REF.START
    ready = seed.complete_at + direction.STUDY.AUDIT.SETTLEMENT_LAG
    if not ready.lt(cutoff).all():
        raise ValueError("The frozen calibration must not use any 2026 outcomes")
    recent = seed.loc[ready.ge(cutoff - LOOKBACK)]
    slots, labels, valid, weights = clock_inputs(recent)
    age = (cutoff - ready.loc[recent.index]).dt.total_seconds() / 86_400.
    total, success = counts(slots, labels, valid, weights * np.exp2(-age.to_numpy() / (HALF_LIFE / pd.Timedelta(days=1))))
    calibration = estimate_curve(total, success, MIDPOINTS, BASE_WEIGHT)
    return forecast(held, transfer_curve(held, calibration)).assign(review_at_kst=cutoff)


def compare(rows, models, control):
    results = {}
    raw = rows
    for mode, rated in models.items():
        offered = rated.loc[rows.index]
        reference = control.loc[rows.index]
        item = direction.confidence.summarize(offered, reference, raw, baseline_name="frozen_curve")
        fixed, same_volume = direction.REPLAY.matched_entries(raw, offered, strata=direction.REPLAY.GROUPS, trial_cut=0.)
        item["registered_volume_diagnostic"] = direction.REPLAY.robust_comparison(fixed, same_volume)
        results[mode] = item
    return results


def run():
    _, carry, terms, lineage = prior.inputs()
    parent, digest = prior.archive.source_book(prior.OUT, terms)
    if parent["sources"] != lineage or parent["funding_coverage"]["missing_across_all_calendars"]:
        raise ValueError("Use the original settled 2026 books and frozen forecast sources")
    seed, hashes = direction.confidence.training_book()
    exact, coverage, _ = prior.settled_predictions(parent, carry)
    base = exact[RAW].sort_values("signal_at", ignore_index=True)
    if coverage["missing_across_all_calendars"] or not base.signal_at.is_unique or not base.signal_at.ge(prior.REF.START).all():
        raise ValueError("Reproduce every unique 2026 forecast with both exact cash paths and original settlement timing")
    base = base.assign(calibration_calendar=base.cohort.where(base.cohort.eq("primary_2026"), "other_calendars"),
                       direction_hit=base.price_sign.eq(np.where(base.verdict.eq("LONG"), 1., -1.)))
    with threadpool_limits(limits=1):
        costs = direction.confidence.fit_costs(seed.loc[seed.price_sign.ne(0.)])
        seed = market_book(seed, costs)
        book = market_book(base, costs)
        control = frozen(seed, book)
        independent, chronology = mature_tape(seed, book, strict=True)
        operational, operational_chronology = mature_tape(seed, book, strict=False)
    plans = {STATIC: control, **independent, **{f"operational_{name}": rows for name, rows in operational.items()}}
    plan = {name: prior.CROSS.RECORD(rows.assign(review_at_kst=rows.review_at_kst.map(pd.Timestamp.isoformat)), FIELDS)
            for name, rows in plans.items()}
    report = {**terms, "status": "sealed_before_evaluation", "observed_at_kst": kst_now().isoformat(),
              "sources": {**hashes, prior.OUT.name: digest}, "plan": plan, "seal_sha256": prior.STUDY.proof_hash(plan),
              "settings": {"edges": EDGES.tolist(), "lookback_days": LOOKBACK.days, "half_life_days": HALF_LIFE.days,
                           "global_prior_weight_per_bin": BASE_WEIGHT, "regime_prior_weight_per_bin": REGIME_WEIGHT},
              "scope": "Re-estimate separate monotone reliability curves for price direction and side-specific cost clearance every "
                       "six hours. Only previously settled receipts enter calibration. Strict transfer excludes every receipt from "
                       "the evaluated calendar. The operational replay instead allows all earlier receipts. Month/side/regime counts, "
                       "costs, and the sealed original contract are held fixed for comparisons. These are historical results."}
    if OUT.is_file():
        old = json.loads(OUT.read_bytes())
        if any(old[key] != report[key] for key in ("sources", "seal_sha256", "settings")):
            raise ValueError("This run already observed the historical results of a different frozen experiment")
        report["observed_at_kst"] = old["observed_at_kst"]
    else:
        write_json(OUT, report)
    scopes = {"all": book, **dict(tuple(book.groupby("calibration_calendar", sort=True)))}
    scopes.update({f"{calendar}/{state}/{side}": rows for (calendar, state, side), rows in
                   book.groupby(["calibration_calendar", "market_regime", "verdict"], sort=True)})
    results = {name: compare(rows, {RAW: book, **plans}, control) for name, rows in scopes.items()}
    panel = "rolling_reliability"
    benchmark = book.assign(cohort=panel)
    frames = {name: direction.REPLAY.admission_frames(benchmark, rows.assign(cohort=panel))
              for name, rows in {STATIC: control, **operational}.items()}
    replay = prior.walk.observe(frames, panel, cross_calendar=False, cuts=prior.policy.CUTS)
    evidence = {"independent_and_operational": results, "strict_review_chronology": chronology,
                "operational_review_chronology": operational_chronology, "adaptive_admission": replay}
    write_json(OUT, {**report, "status": "historical_validation", "evidence": evidence, "evidence_sha256": prior.STUDY.proof_hash(evidence)})
    for calendar in ("primary_2026", "other_calendars"):
        print(calendar, {name: (row["actual_direction_hits"], row["admitted_at_55"]["n"], row["admitted_at_55"]["wins"],
                               round(row["admitted_at_55"]["sum_net_pct"], 2)) for name, row in results[calendar].items()}, flush=True)
    print("Adaptive trades", replay["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
