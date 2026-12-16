"""Check whether pre-signal context drift can prevent failed four-hour admissions."""

from functools import partial
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_break_even_curve_replay as curve
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, kst_now, observed_target
from simulation_review import write_json


ARCHIVE, REF, STUDY, SEVERITY = curve.ARCHIVE, curve.REF, curve.STUDY, curve.severity
OUT = SEVERITY.OUT.with_stem("score_entry_binance_candle_regime_input_drift_replay")
REFERENCE = curve.CURVES[-1]
METHODS = ("outside_prior_input_support", "shifted_recent_context")
CONTEXT = ["market_regime", "verdict"]
NEIGHBORS = 5
SUPPORT_QUANTILE = .90
SHIFT_WINDOW = "28D"
SHIFT_FRACTION = .30


def inputs(rows):
    direction = rows.verdict.map({"LONG": 1., "SHORT": -1.})
    scale = curve.return_scale(rows)
    values = np.column_stack([np.log(scale), rows.log_turnover,
                              np.tanh(direction * rows.r4 / scale), np.tanh(direction * rows.relative4 / scale)])
    if not np.isfinite(values).all():
        raise ValueError("Only finite closed signal inputs can determine feature support")
    return values


def kth_distance(known, offered, scale, eligible):
    delta = (offered[:, None, :] - known[None, :, :]) / scale
    d2 = np.square(delta).mean(axis=2)
    return np.sqrt(np.partition(np.where(eligible, d2, np.inf), NEIGHBORS - 1, axis=1)[:, NEIGHBORS - 1])


def support(reference, offered):
    # Keep only one observation per signal clock inside a single regime and direction.
    clocks = reference.sort_values(["signal_at", "contract"]).drop_duplicates("signal_at")
    if len(clocks) < MIN_CALIBRATION or clocks.block_start.nunique() < MIN_CONFIRMATION_MONTHS:
        return np.full(len(offered), np.nan), None
    earlier, targets = inputs(clocks), inputs(offered)
    spread = np.maximum(.05, np.subtract(*np.quantile(earlier, [.75, .25], axis=0)))
    months = clocks.block_start.to_numpy()
    distances = kth_distance(earlier, earlier, spread, months[:, None] != months[None, :])
    finite = distances[np.isfinite(distances)]
    if len(finite) < MIN_CALIBRATION:
        return np.full(len(offered), np.nan), None
    boundary = float(np.quantile(finite, SUPPORT_QUANTILE))
    offered_distances = kth_distance(earlier, targets, spread, True)
    return offered_distances - boundary, {"reference_clocks": len(clocks), "outer_month_distances": len(finite), "distance_cap": boundary}


def condition(reference, offers):
    context_values, proof = [], {}
    for (state, side), group in offers.groupby(CONTEXT):
        known = reference.loc[reference.market_regime.eq(state) & reference.verdict.eq(side)]
        distance, fit = support(known, group)
        group = group.assign(support_distance=distance)
        proofs = {**(fit or {}), "signals": len(group), "assessed": int(group.support_distance.notna().sum()),
                  "outside_support": int(group.support_distance.gt(0).sum())}
        proof[f"{state}/{side}"] = proofs
        context_values.append(group)
    return pd.concat(context_values).sort_index(), proof


def recent_context(book):
    assignments = []
    for _, group in book.groupby(CONTEXT):
        distances = group.groupby("signal_at", sort=True).support_distance.max()
        outside = distances.gt(0.).where(distances.notna())
        past_fraction = outside.rolling(SHIFT_WINDOW, closed="left", min_periods=MIN_CALIBRATION).mean()
        assignments.append(group.assign(recent_outside_fraction=group.signal_at.map(past_fraction)))
    return pd.concat(assignments).sort_index()


def filtered(book):
    return {METHODS[0]: book.assign(probability=book.probability.mask(book.support_distance.gt(0.), -1.)),
            METHODS[1]: book.assign(probability=book.probability.mask(book.recent_outside_fraction.ge(SHIFT_FRACTION), -1.))}


def rule_readback(earlier, later):
    result = {}
    for key, book in (("earlier_2025_walk", earlier), ("later_2026_preconfirmation", later)):
        offered = book.loc[book.market_regime.eq("down") & book.verdict.eq("SHORT") & book.probability.ge(.60)]
        pick = ARCHIVE.rank.nomination.leaders(offered)
        result[key] = {"before": observed_target(pick.net_pct),
                       "after": {name: observed_target(rows.loc[rows.probability.ge(.60), "net_pct"]) for name, rows in filtered(pick).items()},
                       "pre_entry_medians": {"hourly_volatility_24h_pct": float(pick.sd24.median()),
                                             "recent_turnover_to_typical": float(np.exp(pick.log_turnover.median())),
                                             "four_hour_btc_relative_return_pct": float(pick.relative4.median())},
                       "distance_outside": int(pick.support_distance.gt(0).sum()),
                       "recent_context_outside": int(pick.recent_outside_fraction.ge(SHIFT_FRACTION).sum()),
                       "actual_direction_correct": int(pick.direction_hit.sum()),
                       "direction_correct_but_net_loss": int((pick.direction_hit & pick.net_pct.le(0.)).sum())}
    return result


def pending_confirmation(frames, replay, held_cohort):
    current = {(row["regime"], row["side"]): row for row in replay["transitions"]}
    evidence = []
    for (state, side), event in current.items():
        if event["status"] != "awaiting_confirmation":
            continue
        rule = event["rule"]
        rows = frames[rule["model"]][rule["gate"], state, side]
        held_signals = [row["signal_at"] for row in rows if row["cohort"] == held_cohort]
        review_at = pd.Timestamp(max(held_signals)).floor(ARCHIVE.CADENCE)
        lookback = (review_at - ARCHIVE.policy.LOOKBACK).isoformat()
        graded = [row for row in rows if row["signal_at"] >= lookback and row["signal_at"] > rule["trained_at_kst"]
                  and pd.Timestamp(row["complete_at"]) + ARCHIVE.policy.READY_LAG < review_at]
        result = ARCHIVE.policy.proof(graded, rule["cut"])
        evidence.append({"market_regime": state, "verdict": side, "model": rule["model"], "cut": rule["cut"],
                         "trained_at_kst": rule["trained_at_kst"], "last_review_boundary_kst": review_at.isoformat(),
                         "training_paid": rule["training"]["funded"], "later_paid": result["funded"],
                         "later_matched_count": result["matched_trade_count_and_cost"]["positions_per_arm"],
                         "enough_evidence": result["enough_evidence"]})
    return evidence


def run():
    original, terms, hashes = SEVERITY.source_rows()
    expanded, earlier = curve.paired.supplement(original, terms)
    weighted, _ = curve.carry.funding_estimates(expanded, curve.carry.archive.CACHE)
    rows = curve.price_labels(weighted, terms)
    ready = rows.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    past = rows.loc[ready.lt(REF.START)]
    later = rows.loc[rows.signal_at.ge(REF.START)]
    predict = partial(curve.forecast, terms=terms)
    with threadpool_limits(limits=2):
        prior_scores, past_fits = curve.causal_prior_scores(past, predict)
        later_scores = predict(past, later)
    earlier_book = prior_scores[REFERENCE]
    if not earlier_book.signal_at.lt(REF.START).all() or not ready.loc[earlier_book.index].lt(REF.START).all():
        raise ValueError("The feature support reference must be fully observable before the held year")
    earlier_parts = [condition(earlier_book.loc[ready.reindex(earlier_book.index).lt(month)], offered)[0]
                     for month, offered in earlier_book.groupby("block_start", sort=True)]
    held, support_fit = condition(earlier_book, later_scores[REFERENCE])
    observed = recent_context(pd.concat([*earlier_parts, held]))
    earlier_observed, held = (observed.loc[observed.signal_at.lt(REF.START)], observed.loc[observed.signal_at.ge(REF.START)])
    prior_incumbent = pd.concat([prior_scores[curve.paired.CONTROL], later_scores[curve.paired.CONTROL].assign(cohort="held_2026")])
    combined = pd.concat([earlier_observed, held.assign(cohort="held_2026")])
    comparison = {name: curve.paired.compare(held, scored) for name, scored in filtered(held).items()}
    frames = {name: SEVERITY.admission_frames(prior_incumbent, scored) for name, scored in {"unfiltered": combined, **filtered(combined)}.items()}
    active = ARCHIVE.observe(frames, "held_2026", cross_calendar=False)
    last_check = next((row["review_at_kst"] for row in active["transitions"]
                       if row["regime"] == "down" and row["side"] == "SHORT" and row["status"] == "confirmation_failed"), None)
    # Use the old review's original confirmation boundary, independent of the alternatives above.
    baseline_bytes = curve.OUT.read_bytes()
    baseline_report = json.loads(baseline_bytes)
    expected_id = STUDY.proof_hash(baseline_report["evidence"])
    if baseline_report["evidence_sha256"] != expected_id or any(baseline_report[key] != value for key, value in terms.items()):
        raise ValueError("Use the verified original break-even thresholds and cost terms")
    prior_audit = baseline_report["evidence"]["frozen_2025_validation"]["adaptive_six_hours"]
    failure = next(row for row in prior_audit["transitions"] if row["status"] == "confirmation_failed"
                   and row["regime"] == "down" and row["side"] == "SHORT")
    if failure["rule"]["model"] != REFERENCE or failure["rule"]["cut"] != .6:
        raise ValueError("The audit must keep the originally sealed down-market short model and score cut")
    boundary = failure["review_at_kst"]
    initial = pd.Timestamp(failure["rule"]["trained_at_kst"])
    receipt_delay = ARCHIVE.policy.READY_LAG
    before = earlier_observed.loc[earlier_observed.signal_at.ge(initial - ARCHIVE.policy.LOOKBACK)
                                  & (earlier_observed.complete_at + receipt_delay).lt(initial)]
    tested = held.loc[held.signal_at.gt(initial) & held.signal_at.ge(pd.Timestamp(boundary) - ARCHIVE.policy.LOOKBACK)
                      & (held.complete_at + receipt_delay).lt(pd.Timestamp(boundary))]
    notes = rule_readback(before, tested)
    for phase, key in (("training", "earlier_2025_walk"), ("forward", "later_2026_preconfirmation")):
        expected = failure["rule"][phase]["funded"]
        actual = notes[key]["before"]
        if ((actual["n"], actual["wins"]) != (expected["n"], expected["wins"])
                or not np.isclose(actual["sum_net_pct"], expected["sum_net_pct"], rtol=0., atol=1.e-10)):
            raise ValueError(f"Original 60-point rule mismatch in {phase}: "
                             f"expected {expected['wins']}/{expected['n']} wins, reproduced {actual['wins']}/{actual['n']}")
    evidence = {"training": past_fits, "feature_support_fit": support_fit, "comparisons": comparison,
                "adaptive_six_hours": active, "first_down_short_failed_review_kst": last_check,
                "pending_confirmations": pending_confirmation(frames, active, "held_2026"),
                "down_short_60_readback": notes, "original_confirmation_boundary_kst": boundary,
                "fit_at_kst": REF.START.isoformat(), "latest_prior_settlement_kst": ready.loc[past.index].max().isoformat()}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
              "sources": {**hashes, **earlier["sources"], "break_even_curve_sha256": sha256(baseline_bytes).hexdigest()},
              "support_settings": {"neighbors": NEIGHBORS, "quantile": SUPPORT_QUANTILE, "shift_window": SHIFT_WINDOW,
                                   "outside_fraction_trigger": SHIFT_FRACTION, "min_clocks": MIN_CALIBRATION},
              "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Fit a distance-to-fifth-neighbor envelope on earlier closed volatility, turnover and direction-adjusted "
                       "asset and BTC-relative returns. Set its cutoff from earlier leave-one-month-out distances. Compare dropping "
                       "signals outside that envelope and pausing after at least 30% of comparable signals in the preceding 28 days "
                       "were outside. Outcomes cannot update either gate. Evaluate the prior 60-point down-market short failure on "
                       "its original confirmation clocks and both gates at equal counts and funded costs on the entire later book."})
    print("Down-market short 60 readback", notes, flush=True)
    for name, values in comparison.items():
        row = values["at_55_equal_month_regime_side_count"]["all"]
        print(name, row["trial"]["n"], row["trial"]["wins"], round(row["net_delta_pct_points"], 3), row["passes"], flush=True)
    print("Adaptive replay", active["opportunity_clocks"], active["positions"]["paid"]["n"], flush=True)
    print("Pending independent confirmation", evidence["pending_confirmations"], flush=True)


if __name__ == "__main__":
    run()
