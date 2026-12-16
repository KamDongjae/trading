"""Calibrate a joint price and funded-outcome distribution around the frozen score."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_analog_net_gate_replay as analog
import score_entry_binance_candle_expanded_score_agreement_replay as agreement
import score_entry_binance_candle_expanded_training_holdout as holdout
import score_entry_binance_candle_range_positioning_confirmation as range_test
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now, observed_target
from simulation_review import write_json


CURVE, ARCHIVE, REF, STUDY, SEVERITY = agreement.CURVE, agreement.ARCHIVE, agreement.REF, agreement.STUDY, agreement.SEVERITY
OUT = agreement.OUT.with_stem("score_entry_binance_candle_funded_outcome_offsets_replay")
METHODS = ("keep_price_direction", "jointly_calibrate_direction_and_paid_outcome")
CUTS = (.45, .50)
LATER = "held_2026"
PRICE = np.repeat([-1., 0., 1.], 3)
PAID = np.tile([0., 1., -1.], 3)
CLASS_EFFECTS = np.column_stack([PRICE, np.abs(PRICE), PAID, np.abs(PAID), PRICE * PAID])


def prior_distribution(known, offers, terms):
    fee, slip = terms["fee_per_side"], terms["slippage_per_side"]
    carry = offers.sum_median_prior_rate.where(offers.schedule_status.eq("forecast"), 0.)
    probabilities = offers[["prefill_price_down", "original_flat", "prefill_price_up"]].to_numpy(dtype=float)
    joint = np.zeros((len(offers), 3, 3))
    for axis, column, side in ((0, 2, "SHORT"), (2, 1, "LONG")):
        boundary = CURVE.price_threshold(carry, side, fee, slip)
        chance = CURVE.survival(known, offers, boundary, side, local=True)
        joint[:, axis, column] = probabilities[:, axis] * chance
        joint[:, axis, 0] = probabilities[:, axis] * (1. - chance)
    joint[:, 1, 0] = probabilities[:, 1]
    expected = np.where(offers.verdict.eq("LONG"), joint[:, 2, 1], joint[:, 0, 2])
    if (not np.allclose(joint.sum(axis=(1, 2)), 1., rtol=0., atol=1.e-10)
            or not np.allclose(expected, offers.probability, rtol=0., atol=1.e-10)):
        raise ValueError("The prior forecast must reproduce the frozen price and cost-clearing probabilities")
    # Leave a small prior mass on rare funding wins against the price move, so exact labels can update them.
    smoothed = joint.reshape(len(offers), 9) + .001
    return np.log(smoothed / smoothed.sum(axis=1, keepdims=True))


def design(rows):
    strength = rows.prefill_price_up - rows.prefill_price_down
    volatility = CURVE.return_scale(rows)
    carry = rows.sum_median_prior_rate.where(rows.schedule_status.eq("forecast"), 0.)
    states = np.column_stack([rows.market_regime.eq(state) for state in ARCHIVE.policy.REGIMES])
    return np.column_stack([np.ones(len(rows)), states, strength, np.abs(strength), np.tanh(rows.relative4 / volatility),
                            np.tanh(rows.log_turnover), np.tanh(np.log(volatility)), np.tanh(100. * carry)])


def labels(rows):
    long, short = rows.long_net_pct.gt(0.), rows.short_net_pct.gt(0.)
    sign = rows.price_sign.to_numpy()
    if (not np.isin(sign, (-1., 0., 1.)).all() or not np.isfinite(rows[["long_net_pct", "short_net_pct"]]).all(axis=None)
            or (long & short).any()):
        raise ValueError("The joint fit requires exact price signs and mutually exclusive paid outcomes")
    return 3 * (sign.astype(int) + 1) + np.select([long, short], [1, 2], default=0)


def distribution(log_prior, inputs, coefficients):
    logits = log_prior + inputs @ coefficients @ CLASS_EFFECTS.T
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True)).reshape(len(inputs), 3, 3)


def fit(rows, prior, *, inputs=None):
    if inputs is None:
        inputs = design(rows)
    weight = weighted_windows(rows).to_numpy()
    observed = np.eye(9)[labels(rows)]
    shape = (inputs.shape[1], CLASS_EFFECTS.shape[1])
    shrinkage = 2. * MIN_CALIBRATION

    def objective(vector):
        coefficients = vector.reshape(shape)
        logits = prior + inputs @ coefficients @ CLASS_EFFECTS.T
        normalized = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -weight @ (normalized * observed).sum(axis=1) + .5 * shrinkage * np.dot(vector, vector)
        residual = (np.exp(normalized) - observed) * weight[:, None]
        gradient = (inputs.T @ residual @ CLASS_EFFECTS).ravel() + shrinkage * vector
        return loss, gradient

    result = minimize(objective, np.zeros(np.prod(shape)), method="L-BFGS-B", jac=True, options={"maxiter": 450})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"The frozen funded-outcome calibration failed to converge: {result.message}")
    return result.x.reshape(shape)


def forecast_fields(book, joint, *, retain_price):
    price = joint.sum(axis=2)
    if retain_price:
        fixed = book[["prefill_price_down", "original_flat", "prefill_price_up"]].to_numpy(dtype=float)
        joint = joint * (fixed / price)[:, :, None]
        price = fixed
    down, flat, up = price.T
    long = up >= down
    score = np.where(long, joint[:, 2, 1], joint[:, 0, 2])
    if not ((0. <= score) & (score <= np.maximum(up, down) + 1.e-10) & np.isfinite(score)).all():
        raise ValueError("The selected score must represent a matching price direction and paid outcome")
    return {"verdict": np.where(long, "LONG", "SHORT"), "probability": score, "prefill_price_up": up, "prefill_price_down": down,
            "original_flat": flat, "signed_strength": up - down}


def quote(book, joint, *, retain_price):
    scored = book.assign(**forecast_fields(book, joint, retain_price=retain_price))
    long = scored.verdict.eq("LONG")
    return scored.assign(direction_hit=book.price_sign.eq(np.where(long, 1, -1)), net_pct=book.long_net_pct.where(long, book.short_net_pct))


def earlier_base(year, terms):
    paid = year.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    blocks, anchors, chronology = [], [], []
    for month, offers in year.groupby("block_start", sort=True):
        known = year.loc[paid.lt(month) & ~year.added_low_score]
        if min(known.price_sign.eq(side).sum() for side in (-1, 1)) < MIN_CALIBRATION:
            continue
        fixed = CURVE.forecast(known, offers.assign(cohort="earlier_2025"), terms=terms)[CURVE.CURVES[-1]]
        blocks.append(fixed)
        anchors.append(prior_distribution(known, fixed, terms))
        chronology.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": paid.loc[known.index].max().isoformat(),
                           "fit_contracts": len(known), "offered": len(fixed)})
    return pd.concat(blocks, ignore_index=True), np.concatenate(anchors), chronology


def earlier_replay(book, priors):
    paid = book.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    history = {name: [] for name in METHODS}
    chronology = []
    for month, offers in book.groupby("block_start", sort=True):
        available = paid.lt(month)
        earlier = book.loc[available]
        if min(earlier.price_sign.eq(side).sum() for side in (-1, 1)) < MIN_CALIBRATION:
            continue
        fitted = fit(earlier, priors[available.to_numpy()])
        joint = distribution(priors[offers.index], design(offers), fitted)
        for name, retain in zip(METHODS, (True, False), strict=True):
            history[name].append(quote(offers, joint, retain_price=retain))
        chronology.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": paid.loc[earlier.index].max().isoformat(),
                           "out_of_time_fit_contracts": len(earlier), "offered": len(offers)})
    return {name: pd.concat(rows) for name, rows in history.items()}, chronology


def load_range(later, held, terms, sources):
    report, digest = agreement.reference(range_test.OUT)
    if report["sources"]["additional_holdout_sha256"] != sources["additional_holdout_sha256"] or any(report[k] != v for k, v in terms.items()):
        raise ValueError("Use the separate range calendar with the original four-hour economic terms")
    used = pd.concat([later[REF.WINDOW], REF.PARSE(pd.DataFrame(held["plan"]["clocks"]))[REF.WINDOW]]).drop_duplicates().sort_values("timestamp")
    nominees = holdout.verify_plan(report, used)
    exact = holdout.CROSS.depth.leaders.receipt_rows(ARCHIVE.rank.nomination.receipts.distinct_receipts(report))
    fixed, _ = holdout.settled_arms(report, nominees, exact, terms)
    if len(fixed) != len(nominees):
        raise ValueError("The latest distinct range calendar needs all exact two-sided payouts")
    return analog.additional_inputs(fixed, report), digest


def evaluate(base, prior, coefficients):
    joint = distribution(prior, design(base), coefficients)
    target = np.eye(9)[labels(base)]
    trials = {name: quote(base, joint, retain_price=keep) for name, keep in zip(METHODS, (True, False), strict=True)}
    report = {name: {"eligible_directions": {"fixed": SEVERITY.directions(base), "trial": SEVERITY.directions(trial)},
                     "outcomes": CURVE.paired.compare(base, trial)} for name, trial in trials.items()}
    brier = {name: float(np.square(model - target).sum(axis=1).mean()) for name, model in (
        ("prior", np.exp(prior)), ("calibrated", joint.reshape(len(base), 9)))}
    return trials, report, brier


def lower_cut_comparisons(fixed, trial):
    summaries = {}
    for cut in CUTS:
        used = SEVERITY.entries(trial, cut)
        anchors, selected = SEVERITY.matched_entries(fixed, trial, strata=SEVERITY.GROUPS, trial_cut=cut)
        contexts = {"all": (anchors, selected, used)}
        for state, side in selected.groupby(["market_regime", "verdict"]).groups:
            contexts[f"{state}/{side}"] = tuple(rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side)]
                                               for rows in (anchors, selected, used))
        results = {}
        for name, (base, candidate, full) in contexts.items():
            matched = SEVERITY.robust_comparison(base, candidate)
            hits = int(candidate.direction_hit.sum() - base.direction_hit.sum())
            funded = observed_target(full.net_pct)
            results[name] = {"funded_at_cut": funded, "same_count": matched, "same_count_extra_price_hits": hits,
                             "passes": bool(matched["passes"] and hits >= 0 and funded["meets_55_and_positive_net_in_this_sample"])}
        summaries[f"{cut:.2f}"] = results
    return summaries


def run():
    _, year, later, independent, terms, prior, separate, hashes = agreement.sources()
    parent = year.loc[~year.added_low_score]
    range_later, range_hash = load_range(later, separate, terms, hashes)
    with threadpool_limits(limits=2):
        source, base_prior, parent_chronology = earlier_base(year, terms)
        past_variants, chronology = earlier_replay(source, base_prior)
        fixed, expanded = [CURVE.forecast(known, later.assign(cohort=LATER), terms=terms)[CURVE.CURVES[-1]] for known in (parent, year)]
        reference = prior["evidence"]["vs_unblended_cost_curve"][agreement.TRAINING.ALTERNATIVES[1]]["direction_same_contract"]
        agreement.check_directions(reference, fixed, expanded)
        if not (source.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all():
            raise ValueError("The final calibration may only use out-of-time forecasts paid before 2026")
        coefficients = fit(source, base_prior)
        distinct = analog.additional_inputs(independent[0], separate)
        calendars = {LATER: fixed, distinct.cohort.iat[0]: distinct, range_later.cohort.iat[0]: range_later}
        held = {name: evaluate(rows, prior_distribution(parent, rows, terms), coefficients) for name, rows in calendars.items()}
    prior_cuts, later_cuts, earlier_choices = {}, {}, {}
    for name in METHODS:
        past = past_variants[name]
        prior_cuts[name] = lower_cut_comparisons(source.loc[past.index], past)
    for name, calendar in calendars.items():
        later_cuts[name] = {method: lower_cut_comparisons(calendar, held[name][0][method]) for method in METHODS}
    for name, cuts in prior_cuts.items():
        for cut, contexts in cuts.items():
            for context, result in contexts.items():
                if result["passes"]:
                    earlier_choices.setdefault(context, []).append({"method": name, "cut": cut})
    baseline = pd.concat([source, *(rows.assign(cohort=LATER) for rows in calendars.values())], ignore_index=True).set_index(REF.KEYS, drop=False)
    frames = {}
    for name in METHODS:
        offered = pd.concat([past_variants[name], *(value[0][name].assign(cohort=LATER) for value in held.values())],
                            ignore_index=True).set_index(REF.KEYS, drop=False)
        reference = baseline.loc[offered.index].reset_index(drop=True)
        frames[name] = SEVERITY.admission_frames(reference, offered.reset_index(drop=True))
    adaptive = ARCHIVE.observe(frames, LATER, cross_calendar=False)
    evidence = {"frozen_at_kst": REF.START.isoformat(), "latest_prior_settlement_kst": (source.complete_at.max() + STUDY.AUDIT.SETTLEMENT_LAG).isoformat(),
                "earlier_paired_forecasts": len(source), "training": chronology, "parent_chronology": parent_chronology,
                "frozen_coefficients": coefficients.tolist(),
                "joint_training_label_counts": np.bincount(labels(source), minlength=9).reshape(3, 3).tolist(),
                "joint_brier": {cohort: triple[2] for cohort, triple in held.items()},
                "comparisons": {cohort: triple[1] for cohort, triple in held.items()}, "adaptive_six_hours": adaptive,
                "lower_score_cuts": {"earlier_out_of_time": prior_cuts, "eligible_from_earlier": earlier_choices, "held": later_cuts}}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
              "sources": {**hashes, "range_positioning_confirmation_sha256": range_hash}, "evidence": evidence,
              "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Calibrate nine joint outcomes for a down, flat or up price and a paid short win, no win or long win. "
                       "Use the frozen break-even forecast as the prior and learn corrections on earlier 2025 out-of-time paid labels. "
                       "A selected score is the joint probability of its price direction and a funded win on that side. Evaluate a fixed "
                       "price direction and a recalibrated direction on three nonoverlapping earlier reserved 2026 calendars. The lower "
                       "model score cuts use the same 55% realized-win target and the existing 55-point baseline at equal trade counts."})
    print("Earlier joint outcome counts", evidence["joint_training_label_counts"], "six-hour admissions", adaptive["positions"]["paid"]["n"], flush=True)
    for cohort, outcomes in evidence["comparisons"].items():
        for name, item in outcomes.items():
            groups = item["outcomes"]["at_55_equal_month_regime_side_count"]
            print(cohort, name, "same-count outcomes", [(groups["all"][key]["n"], groups["all"][key]["wins"],
                  round(groups["all"][key]["sum_net_pct"], 3)) for key in ("fixed", "trial")],
                  "passing", [context for context, result in groups.items() if result["passes"]], flush=True)
    print("Earlier lower-score candidates", earlier_choices, flush=True)
    for cohort, models in later_cuts.items():
        for name, cuts in models.items():
            print(cohort, name, "lower-score actual win counts", {tag: (rows["all"]["funded_at_cut"]["n"],
                  rows["all"]["funded_at_cut"]["wins"], round(rows["all"]["funded_at_cut"]["sum_net_pct"], 2))
                  for tag, rows in cuts.items()}, "passing",
                  {tag: [context for context, row in rows.items() if row["passes"]] for tag, rows in cuts.items()}, flush=True)


if __name__ == "__main__":
    run()
