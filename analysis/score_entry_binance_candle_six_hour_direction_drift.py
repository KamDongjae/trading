"""Compare fixed and six-hour price-direction corrections on the same funded positions."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import score_entry_binance_candle_ordered_price_and_cost as ordered
from score_entry_context_calibration import fit_intercept
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


REF, STUDY, REPLAY = ordered.REF, ordered.STUDY, ordered.REPLAY
archived = ordered.archived
OUT = ordered.OUT.with_stem("score_entry_binance_candle_six_hour_direction_drift")
FIXED, ADAPTIVE = "frozen_direction_correction", "six_hour_direction_correction"
METHODS = (ordered.RAW, ordered.CONTROL, FIXED, ADAPTIVE)
RECENT = pd.Timedelta(days=90)
REVIEW = pd.Timedelta(hours=6)
REGIMES = archived.confidence.REGIMES


def direction_examples(book):
    rows = book.loc[book.price_sign.ne(0.)]
    return rows.assign(probability=rows.original_up_nonflat,
                       logged_net=rows.price_sign,
                       available_at=rows.complete_at + STUDY.AUDIT.SETTLEMENT_LAG)


def fit_direction(history):
    # For a sparse regime, shrink towards a pooled correction fit outside that regime.
    cells = []
    for state in REGIMES:
        inside = history.market_regime.eq(state)
        prior = fit_intercept(history.loc[~inside], 0.)
        current = fit_intercept(history.loc[inside], prior)
        cells.append((state, current, int(inside.sum())))
    return cells


def walk(history, offered):
    # An opportunity exactly on the review boundary uses the review preceding it.
    reviewed = (offered.signal_at - pd.Timedelta(microseconds=1)).dt.floor(REVIEW)
    receipts = {}
    pools = {}
    shifts = pd.Series(index=offered.index, dtype=float)
    for boundary, rows in offered.groupby(reviewed, sort=True):
        ready = history.loc[history.available_at.lt(boundary) & history.signal_at.ge(boundary - RECENT)]
        key = tuple(ready.index)
        if key not in pools:
            pools[key] = fit_direction(ready)
        rules = pools[key]
        shifts.loc[rows.index] = rows.market_regime.map({state: effect for state, effect, _ in rules})
        receipts[boundary.isoformat()] = {"prior_quotes": len(ready), "latest_receipt_at_kst":
            ready.available_at.max().isoformat() if len(ready) else None,
            "by_regime": {state: {"shift": value, "count": count} for state, value, count in rules}}
    if shifts.isna().any():
        raise ValueError("Every evaluated signal requires its earlier regime review")
    return shifts, receipts


def quote(rows, costs, shift):
    conditional = expit(logit(rows.original_up_nonflat.clip(1.e-6, 1. - 1.e-6)) + shift)
    up, down = (1. - rows.original_flat) * conditional, (1. - rows.original_flat) * (1. - conditional)
    hurdles = archived.confidence.conditional_costs(rows, costs)
    # Apply the same small common-mass smoothing as the registered research cost comparator.
    smoothed_up, smoothed_down = up * .99995 + 2.e-5, down * .99995 + 2.e-5
    long = smoothed_up.ge(smoothed_down)
    score = (up * hurdles["LONG"]).where(long, down * hurdles["SHORT"]) * .99995 + 1.e-5
    strength = smoothed_up - smoothed_down
    if not score.between(0., np.maximum(smoothed_up, smoothed_down)).all():
        raise ValueError("The funded score cannot exceed its matching physical direction probability")
    return rows.assign(verdict=np.where(long, "LONG", "SHORT"), probability=score,
                       signed_strength=strength, price_up_probability=smoothed_up, price_down_probability=smoothed_down,
                       flat_probability=1. - smoothed_up - smoothed_down)


def candidates(history, offered, cost_fit, cutoff, frozen):
    if not offered.signal_at.ge(cutoff).all() or not frozen.available_at.lt(cutoff).all():
        raise ValueError("Frozen direction and cost estimates must precede all evaluation signals")
    fixed_cells = fit_direction(frozen)
    fixed_shift = offered.market_regime.map({state: shift for state, shift, _ in fixed_cells})
    changing_shift, receipts = walk(history, offered)
    control = ordered.forecasts(offered, (cost_fit, {}, {}), cutoff)[ordered.CONTROL]
    return {ordered.CONTROL: control, FIXED: quote(offered, cost_fit, fixed_shift),
            ADAPTIVE: quote(offered, cost_fit, changing_shift)}, receipts


def evidence(priced, forecasts):
    stable = ordered.assess(priced, forecasts)
    control = archived.settle(priced, forecasts[ordered.CONTROL])
    scopes = {"all": control, **dict(ordered.refit.scopes(control))}
    for scope, fixed in scopes.items():
        for name in (FIXED, ADAPTIVE):
            trial = archived.settle(priced, forecasts[name]).loc[fixed.index]
            chooser = REPLAY.entries(fixed)
            shared = ordered.refit.comparison(chooser, trial.loc[chooser.index])
            count = ordered.refit.comparison(*REPLAY.matched_entries(fixed, trial, strata=REPLAY.GROUPS))
            stable[scope][name]["same_cost_control_55_clocks"] = shared
            stable[scope][name]["equal_count_vs_cost_control"] = count
    return stable


def main():
    earlier, held, terms, sources = archived.inputs()
    source = ordered.OUT.read_bytes()
    prior = json.loads(source)
    if (prior["status"] != "historical_validation" or STUDY.proof_hash(prior["plan"]) != prior["seal_sha256"]
            or any(prior[key] != value for key, value in terms.items())):
        raise ValueError("The original cost comparison must be sealed on identical four-hour positions")
    full_history = direction_examples(pd.concat([earlier, held], ignore_index=True))
    frozen = full_history.loc[full_history.available_at.lt(REF.START)]
    fitted = archived.confidence.fit_costs(frozen)
    held_plans, checked = {}, {}
    main, checked["2026"] = candidates(full_history, held, fitted, REF.START, frozen)
    held_plans["2026"] = main
    results = {"2026": evidence(held, main)}
    for regime, path in ordered.TRANSFER_ARCHIVES.items():
        offers, priced, stamp = ordered.contract.transfer_book(held, terms, path, regime)
        name = f"{regime}_transfer"
        scores, checked[name] = candidates(full_history, offers, fitted, REF.START, frozen)
        held_plans[name] = scores
        results[name] = evidence(archived.settle(priced, priced), scores)
        sources[path.name] = stamp["source_sha256"]
    fields = [*REF.KEYS, "verdict", "probability", *ordered.refit.PROBABILITIES, "signed_strength"]
    plan = {}
    for name, variants in held_plans.items():
        control = variants[ordered.CONTROL]
        benchmark = pd.DataFrame(prior["plan"][name][ordered.CONTROL])
        if (control.contract.tolist() != benchmark.contract.tolist() or control.verdict.tolist() != benchmark.verdict.tolist()
                or not np.allclose(control[fields[3:]], benchmark[fields[3:]], rtol=0., atol=1.e-10)):
            raise ValueError(f"The original cost control did not reproduce on {name}")
        plan[name] = {method: ordered.refit.cross.RECORD(book, fields) for method, book in variants.items()}
    original = {name: [] for name in METHODS}
    for month, offered in earlier.loc[earlier.signal_at.ge(archived.FIRST_VALIDATION)].groupby("block_start", sort=True):
        paid = full_history.loc[full_history.available_at.lt(month)]
        costs = archived.confidence.fit_costs(paid)
        rated, _ = candidates(full_history, offered, costs, month, paid)
        original[ordered.RAW].append(offered)
        for name, rows in rated.items():
            original[name].append(archived.settle(offered, rows))
    base = pd.concat([*original[ordered.RAW], held], ignore_index=True)
    frames = {}
    for method in METHODS:
        current = held if method == ordered.RAW else archived.settle(held, main[method])
        combined = pd.concat([*original[method], current], ignore_index=True).assign(cohort=ADAPTIVE)
        frames[method] = REPLAY.admission_frames(base, combined)
    results["six_hour_admissions"] = ordered.refit.ARCHIVE.observe(frames, ADAPTIVE, cross_calendar=False)
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": {**sources, ordered.OUT.name: sha256(source).hexdigest()}, "six_hour_reviews": checked,
        "lookback_days": RECENT.days, "frozen_paid_price_positions": len(frozen),
        "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "evidence": results, "evidence_sha256": STUDY.proof_hash(results),
        "scope": "Change only the conditional price direction odds within each regime. Compare a correction fixed on pre-2026 "
                 "receipts with one using the previous 90 days of already settled price outcomes at each six-hour review. "
                 "Both use the same pre-2026 cost clearance fit and preserve the original flat-price mass. The two external "
                 "calendars never update either correction, and their placements do not overlap the primary forecast tape."})
    for name in plan:
        for method in METHODS:
            sample = results[name]["all"][method]
            paid = sample["at_55"]["funded"]
            print(name, method, sample["directions"]["hits"], "price hits;", paid["wins"], "/", paid["n"],
                  "costed wins;", round(paid["sum_net_pct"], 2), "net pts", flush=True)
    print("Six-hour decisions", len(results["six_hour_admissions"]["actions"]), flush=True)


if __name__ == "__main__":
    main()
