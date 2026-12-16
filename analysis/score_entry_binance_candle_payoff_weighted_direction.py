"""Test whether weighting expensive direction errors improves exact four-hour outcomes."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_direction_confidence as confidence
import score_entry_binance_candle_direction_refit as refit
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now
from simulation_review import write_json


BASE, REF, STUDY, REPLAY = refit.BASE, refit.REF, refit.STUDY, refit.REPLAY
OUT = refit.OUT.with_stem("score_entry_binance_candle_payoff_weighted_direction")
REGISTERED, BASELINE, WEIGHTED = "registered", "equal_weight_direction", "payoff_weighted_direction"
LEARNED = (BASELINE, WEIGHTED)
DESIGN = "regime_slopes"
FIRST_VALIDATION = pd.Timestamp("2025-07-01")


def inputs():
    known, extra = confidence.training_book()
    bank, _, _, terms, sources = refit.source_book()
    material = refit.OUT.read_bytes()
    prior = json.loads(material)
    if (prior["status"] != "historical_validation" or prior["sources"] != sources
            or STUDY.proof_hash(prior["plan"]) != prior["plan_sha256"]):
        raise ValueError("Use the verified original direction, cost and independently settled clocks")
    scored = dict(refit.attach_outcomes(bank, prior["plan"]))[refit.REGISTERED]
    held = REPLAY.attach_prior(scored.loc[scored.signal_at.ge(REF.START)])
    direction = held.price_up_probability.where(held.verdict.eq("LONG"), held.price_down_probability)
    if not direction.gt(0.).all() or not held.probability.between(0., direction + 1.e-10).all():
        raise ValueError("Rebuild the conditional cost hurdle from the exact registered score and price direction")
    held = held.assign(original_hurdle=held.probability.div(direction).clip(0., 1.))
    overlap = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    if not overlap.lt(REF.START).all() or held.empty or held.duplicated(REF.KEYS).any():
        raise ValueError("The exact training receipts must all be known before 2026 testing")
    return known, held, terms, {**extra, **sources, refit.OUT.name: sha256(material).hexdigest()}


def fit_research_adjustment(inputs, anchor, outcomes, weights, *, bounds=None):
    # The paper model seals the source of its optimizer. This study varies weights and bounds independently.
    prior = logit(anchor.to_numpy().clip(1.e-4, 1. - 1.e-4))
    labels = outcomes.to_numpy(dtype=float)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != labels.shape or not np.isfinite(weights).all() or not (weights > 0.).all():
        raise ValueError("Expected one finite positive weight per settled row")
    penalty = 12.

    def objective(coefficients):
        linear = prior + inputs @ coefficients
        loss = np.dot(weights, np.logaddexp(0., linear) - labels * linear) + .5 * penalty * np.dot(coefficients, coefficients)
        gradient = inputs.T @ (weights * (expit(linear) - labels)) + penalty * coefficients
        return loss, gradient

    fitted = minimize(objective, np.zeros(inputs.shape[1]), method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 500})
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise ValueError(f"Cannot fit a stable research correction: {fitted.message}")
    return fitted.x


def fit_directions(known):
    precise = known.loc[known.price_sign.ne(0.)]
    outcomes = precise.price_sign.gt(0.)
    if min(outcomes.sum(), (~outcomes).sum()) < MIN_CALIBRATION:
        raise ValueError("A fit needs enough earlier examples of both directions")
    original = weighted_windows(precise)
    distance = (precise.long_net_pct - precise.short_net_pct).abs()
    scale = float(distance.quantile(.90))
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError("The earlier exact net payoffs must supply a finite positive regret scale")
    weighted = original * (1. + 2. * (distance / scale).clip(upper=1.))
    weighted *= original.sum() / weighted.sum()
    directions = {
        BASELINE: BASE.regularized_adjustment(precise, outcomes, "original_up_nonflat", DESIGN, design_matrix=confidence.direction_design),
        WEIGHTED: fit_research_adjustment(confidence.direction_design(precise, DESIGN), precise.original_up_nonflat, outcomes, weighted),
    }
    return directions, confidence.fit_costs(precise), scale


def uncalibrated(rows, direction):
    return expit(logit(rows.original_up_nonflat.clip(1.e-4, 1. - 1.e-4)) + confidence.direction_design(rows, DESIGN) @ direction)


def calibration_inputs(rows, _):
    log_odds = logit(rows.raw_direction_estimate.clip(1.e-4, 1. - 1.e-4))
    return np.column_stack([np.ones(len(rows)), log_odds])


def calibrate(history):
    sample = history.loc[history.price_sign.ne(0.)]
    return fit_research_adjustment(calibration_inputs(sample, None), sample.raw_direction_estimate,
                                   sample.price_sign.gt(0.), weighted_windows(sample), bounds=((None, None), (-.75, 1.)))


def forecast(rows, raw, costs, correction):
    offered = rows.assign(raw_direction_estimate=raw)
    up_given_move = expit(logit(raw.clip(1.e-4, 1. - 1.e-4)) + calibration_inputs(offered, None) @ correction)
    up = (1. - rows.original_flat) * up_given_move
    down = (1. - rows.original_flat) * (1. - up_given_move)
    long = up.ge(down)
    hurdle = confidence.conditional_costs(rows, costs)
    funded = (up * hurdle["LONG"]).where(long, down * hurdle["SHORT"])
    if not np.isfinite(funded).all() or not funded.le(np.maximum(up, down)).all():
        raise ValueError("A funded score must be coherent with the physical price direction")
    return offered.assign(price_up_probability=up, price_down_probability=down, flat_probability=rows.original_flat,
                          verdict=np.where(long, "LONG", "SHORT"), signed_strength=up - down, probability=funded)


def fit_and_predict(known, held):
    available = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    prior_raw, chronological = {name: [] for name in LEARNED}, {name: [] for name in LEARNED}
    training = {}
    with threadpool_limits(limits=2):
        for cutoff, offered in known.loc[known.signal_at.ge(FIRST_VALIDATION)].groupby("block_start", sort=True):
            earlier = known.loc[available.lt(cutoff)]
            models, costs, scale = fit_directions(earlier)
            training[cutoff.isoformat()] = {"fit_positions": len(earlier), "held_positions": len(offered),
                "latest_receipt_kst": available.loc[earlier.index].max().isoformat(), "net_payoff_gap_90_pct": scale}
            for name, direction in models.items():
                raw = uncalibrated(offered, direction)
                past = pd.concat(prior_raw[name]) if prior_raw[name] else offered.iloc[:0]
                prior = past.loc[(past.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
                correction = calibrate(prior) if len(prior) >= 2 * MIN_CALIBRATION else np.zeros(2)
                chronological[name].append(forecast(offered, raw, costs, correction))
                prior_raw[name].append(offered.assign(raw_direction_estimate=raw))
        models, costs, scale = fit_directions(known)
        fitted = {name: calibrate(pd.concat(prior_raw[name])) for name in LEARNED}
        result = {name: forecast(held, uncalibrated(held, models[name]), costs, fitted[name]) for name in LEARNED}
    training[REF.START.isoformat()] = {"fit_positions": len(known), "latest_receipt_kst": available.max().isoformat(),
        "held_positions": len(held), "calibration_slots": {name: sum(map(len, pieces)) for name, pieces in prior_raw.items()},
        "calibration_adjustments": {name: fit.tolist() for name, fit in fitted.items()}, "net_payoff_gap_90_pct": scale}
    return {name: pd.concat(parts) for name, parts in chronological.items()}, result, training, scale


def settle(priced, forecasts):
    if not forecasts[REF.KEYS].equals(priced[REF.KEYS]):
        raise ValueError("Keep the exact same contract and holding clock for each model")
    long = forecasts.verdict.eq("LONG")
    return forecasts.assign(price_sign=priced.price_sign, net_pct=priced.long_net_pct.where(long, priced.short_net_pct),
                            direction_hit=priced.price_sign.eq(np.where(long, 1., -1.)))


def evidence(known, held, earlier, predictions, scale):
    results = {REGISTERED: held, **{name: settle(held, rows) for name, rows in predictions.items()}}
    groups = {"all": held, **dict(refit.scopes(held)), **{f"calendar/{key}": rows for key, rows in held.groupby("cohort")}}
    tail = (held.long_net_pct - held.short_net_pct).abs().ge(scale)
    comparisons = {}
    for scope, positions in groups.items():
        original = REPLAY.entries(positions)
        models = {}
        for name, rows in results.items():
            selected = rows.loc[positions.index]
            models[name] = {"all_forecasts": refit.direction_stats(selected), "at_55": refit.direction_stats(REPLAY.entries(selected)),
                "wrong_direction_on_large_payoff_gaps": int((tail.loc[selected.index] & ~selected.direction_hit).sum()),
                "same_registered_entries": refit.comparison(original, selected.loc[original.index]),
                "same_count_vs_registered_55": refit.comparison(*REPLAY.matched_entries(positions, selected, strata=REPLAY.GROUPS)),
                "same_count_vs_equal_weight_55": refit.comparison(*REPLAY.matched_entries(results[BASELINE].loc[positions.index],
                                                                                          selected, strata=REPLAY.GROUPS))}
        comparisons[scope] = models
    vintage = "payoff_weighted_chronology"
    policies = {}
    for name in (REGISTERED, *LEARNED):
        prior = known if name == REGISTERED else settle(known.loc[earlier[name].index], earlier[name])
        # Restrict all arms to the same out-of-time 2025 clocks and the same 2026 receipt calendar.
        learning = pd.concat([prior.loc[earlier[BASELINE].index], results[name]], ignore_index=True).assign(cohort=vintage)
        native = pd.concat([known.loc[earlier[BASELINE].index], held], ignore_index=True)
        policies[name] = REPLAY.admission_frames(native, learning)
    return {"independent_clocks": len(held), "comparisons": comparisons,
            "chronological_six_hour_review": refit.ARCHIVE.observe(policies, vintage, cross_calendar=False)}


def main():
    known, held, terms, sources = inputs()
    earlier, predictions, training, scale = fit_and_predict(known, held)
    fields = [*REF.CLOCK, "cohort", "contract", "verdict", "probability", *refit.PROBABILITIES, "signed_strength"]
    plan = {name: refit.cross.RECORD(rows, fields) for name, rows in predictions.items()}
    proof = evidence(known, held, earlier, predictions, scale)
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": sources,
        "training": training, "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
        "scope": "Fit the same gross price direction on identical exact 2025 receipts, with or without prioritizing the size of the "
                 "paid long versus short payoff gap. Limit the multiplier to three and keep total weight constant. Restore physical "
                 "probabilities with unweighted chronological validation and keep the same separate 2025 cost heads. Compare the original "
                 "contract, entry, four-hour exit, fee, slippage and funding on 2026 quotes not used for fitting. Diagnose both original 55-point "
                 "slots and matched counts by month, regime and side. Replay six-hour approval retrospective only."})
    for name, row in proof["comparisons"]["all"].items():
        paid = row["same_registered_entries"]["trial"]
        print(name, row["all_forecasts"]["hits"], "physical hits", row["wrong_direction_on_large_payoff_gaps"], "large mistakes",
              paid["wins"], "/", paid["n"], "paid wins at original clocks;", round(paid["sum_net_pct"], 2), "pp", flush=True)


if __name__ == "__main__":
    main()
