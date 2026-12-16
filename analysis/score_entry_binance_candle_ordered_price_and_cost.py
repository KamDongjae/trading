"""Jointly calibrate physical price direction and the chance of clearing exact four-hour costs."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

import score_entry_binance_candle_contract_direction_replay as contract
import score_entry_binance_candle_payoff_weighted_direction as archived
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


REF, STUDY, REPLAY, refit = archived.REF, archived.STUDY, archived.REPLAY, archived.refit
OUT = archived.OUT.with_stem("score_entry_binance_candle_ordered_price_and_cost")
RAW = archived.REGISTERED
CONTROL = "calibrated_cost_only"
SIGN = "ranked_loss_on_price_boundaries"
JOINT = "ranked_loss_on_price_and_funded_boundaries"
BOUNDARY_WEIGHTS = {SIGN: (0., .5, .5, 0.), JOINT: (.25, .25, .25, .25)}
METHODS = (RAW, CONTROL, SIGN, JOINT)
TRANSFER_ARCHIVES = {"range": contract.RANGE_ARCHIVE, "up": OUT.with_stem("score_entry_binance_candle_price_first_up_short_confirmation")}


def labels(rows):
    up, down = rows.price_sign.gt(0.), rows.price_sign.lt(0.)
    long_paid, short_paid = rows.long_net_pct.gt(0.), rows.short_net_pct.gt(0.)
    if (long_paid & short_paid).any() or not rows.price_sign.isin((-1., 0., 1.)).all():
        raise ValueError("Every exact clock must have one price sign and at most one funded winning side")
    # A positive payment can rescue a move in the wrong direction. Preserve the physical label
    # in the fit and still count this receipt in actual net P&L and the final win rate.
    group = np.select([down & short_paid, down, up & long_paid, up], [0, 1, 4, 3], default=2)
    return group, int(((long_paid & ~up) | (short_paid & ~down)).sum())


def cumulative_inputs(rows, costs):
    conditional = archived.confidence.conditional_costs(rows, costs)
    down, up = rows.price_down_probability, rows.price_up_probability
    cumulative = np.column_stack([down * conditional["SHORT"], down, 1. - up, 1. - up * conditional["LONG"]])
    if not np.isfinite(cumulative).all() or (np.diff(cumulative, axis=1) < -1.e-10).any():
        raise ValueError("The current direction and clearance estimates must form an ordered distribution")
    # Smooth all five masses equally so that probability zero does not become infinite log-odds.
    return logit(cumulative * (1. - 5.e-5) + np.arange(1., 5.) * 1.e-5)


def calibration_design(rows):
    return archived.confidence.direction_design(rows, "fixed_slope")


def spread(log_odds):
    distance = log_odds - log_odds[:, 1:3].mean(axis=1, keepdims=True)
    return np.minimum(distance, 0.), np.maximum(distance, 0.)


def corrected(log_odds, design, coefficients):
    left, right = spread(log_odds)
    return expit(log_odds + (design @ coefficients[:-2])[:, None] + left * coefficients[-2] + right * coefficients[-1])


def estimate(known, log_odds, grouped, method):
    design = calibration_design(known)
    left, right = spread(log_odds)
    truth = grouped[:, None] <= np.arange(4)
    weights = weighted_windows(known).to_numpy()[:, None] * np.asarray(BOUNDARY_WEIGHTS[method])
    penalties = np.array([2., *([6.] * (design.shape[1] - 1)), 5., 5.])

    def objective(coefficients):
        fitted = corrected(log_odds, design, coefficients)
        error = fitted - truth
        loss = np.sum(weights * error ** 2) + .5 * (penalties @ coefficients ** 2)
        gradient = 2. * weights * error * fitted * (1. - fitted)
        slope = np.array([(gradient * left).sum(), (gradient * right).sum()])
        return loss, np.r_[design.T @ gradient.sum(axis=1), slope] + penalties * coefficients

    limits = [(None, None)] * design.shape[1] + [(-.8, 1.5)] * 2
    fit = minimize(objective, np.zeros(len(penalties)), method="L-BFGS-B", jac=True, bounds=limits)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Could not fit the ordered distribution for {method}: {fit.message}")
    return fit.x


def fit_model(known, cutoff):
    ready = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    if known.empty or not ready.lt(cutoff).all():
        raise ValueError("Only earlier, matured receipts can train the direction and cost model")
    grouped, exceptions = labels(known)
    costs = archived.confidence.fit_costs(known.loc[known.price_sign.ne(0.)])
    anchor = cumulative_inputs(known, costs)
    fitted = {method: estimate(known, anchor, grouped, method) for method in BOUNDARY_WEIGHTS}
    audit = {"latest_receipt_kst": ready.max().isoformat(), "fit_positions": len(known),
             "outcome_class_counts": np.bincount(grouped, minlength=5).tolist(), "carry_only_or_opposite_paid_wins": exceptions,
             "coefficients": {method: coefficients.tolist() for method, coefficients in fitted.items()}}
    return costs, fitted, audit


def forecasts(offered, fitted, cutoff):
    if not offered.signal_at.ge(cutoff).all():
        raise ValueError("Forecasts must use the calibration already frozen at the signal time")
    costs, updates, _ = fitted
    anchor = cumulative_inputs(offered, costs)
    design = calibration_design(offered)
    distributions = {CONTROL: expit(anchor)}
    distributions.update({name: corrected(anchor, design, fit) for name, fit in updates.items()})
    answers = {}
    for method, cumulative in distributions.items():
        short_paid, down, not_up, not_long_paid = cumulative.T
        up, flat = 1. - not_up, not_up - down
        long = up >= down
        score = np.where(long, 1. - not_long_paid, short_paid)
        if (not np.isfinite(cumulative).all() or not (flat >= 0.).all() or not (score <= np.maximum(up, down)).all()
                or not np.allclose(up + flat + down, 1., rtol=0., atol=1.e-10)):
            raise ValueError("Each funded score must keep the larger physical direction and stay within its probability")
        answers[method] = offered.assign(verdict=np.where(long, "LONG", "SHORT"), probability=score,
            price_up_probability=up, flat_probability=flat, price_down_probability=down, signed_strength=up - down,
            forecast_long_paid=1. - not_long_paid, forecast_short_paid=short_paid)
    return answers


def assess(priced, predictions):
    rows = {RAW: priced, **{method: archived.settle(priced, rated) for method, rated in predictions.items()}}
    panels = {"all": priced, **dict(refit.scopes(priced)), **{f"calendar/{name}": data for name, data in priced.groupby("cohort")}}
    results = {}
    for name, control in panels.items():
        native = REPLAY.entries(control)
        results[name] = {}
        for method, rated in rows.items():
            trial = rated.loc[control.index]
            at_floor = REPLAY.entries(trial)
            won = at_floor.net_pct.gt(0.)
            results[name][method] = {"directions": refit.direction_stats(trial), "at_55": refit.direction_stats(at_floor),
                "at_55_wrong_price_and_nonwin": int((at_floor.price_sign.ne(0.) & ~at_floor.direction_hit & ~won).sum()),
                "at_55_right_price_and_nonwin": int((at_floor.direction_hit & ~won).sum()),
                "original_entry_clocks": contract.compare(native, trial.loc[native.index], remove_best_contract=True),
                "equal_trade_count": contract.compare(*REPLAY.matched_entries(control, trial, strata=REPLAY.GROUPS),
                                                      remove_best_contract=True)}
    return results


def main():
    known, held, terms, sources = archived.inputs()
    held_model = fit_model(known, REF.START)
    held_forecasts = forecasts(held, held_model, REF.START)
    rows = {method: [] for method in METHODS}
    timing = {}
    ready = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    for cutoff, offered in known.loc[known.signal_at.ge(archived.FIRST_VALIDATION)].groupby("block_start", sort=True):
        model = fit_model(known.loc[ready.lt(cutoff)], cutoff)
        timing[cutoff.isoformat()] = model[-1]
        rows[RAW].append(offered)
        for method, predicted in forecasts(offered, model, cutoff).items():
            rows[method].append(archived.settle(offered, predicted))
    cohort = "ordered_price_and_cost"
    native = pd.concat([*rows[RAW], held], ignore_index=True)
    frames = {}
    for method in METHODS:
        latest = archived.settle(held, held_forecasts[method]) if method in held_forecasts else held
        combined = pd.concat([*rows[method], latest], ignore_index=True).assign(cohort=cohort)
        frames[method] = REPLAY.admission_frames(native, combined)
    transfer_results, transfer_signals = {}, {}
    for regime, archive in TRANSFER_ARCHIVES.items():
        offered, priced, extra = contract.transfer_book(held, terms, archive, regime)
        rated = forecasts(offered, held_model, REF.START)
        priced = archived.settle(priced, priced)
        key = f"{regime}_transfer"
        transfer_results[key] = {**extra, "comparisons": assess(priced, rated)}
        transfer_signals[key] = rated
        sources[archive.name] = extra["source_sha256"]
    fields = [*REF.KEYS, "verdict", "probability", *refit.PROBABILITIES, "signed_strength", "forecast_long_paid", "forecast_short_paid"]
    plan = {name: {method: refit.cross.RECORD(data, fields) for method, data in predictions.items()}
            for name, predictions in {"2026": held_forecasts, **transfer_signals}.items()}
    evaluations = {"held_clocks": len(held), "comparisons": assess(held, held_forecasts), **transfer_results,
        "chronological_six_hours": refit.ARCHIVE.observe(frames, cohort, cross_calendar=False)}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": sources,
        "training": timing, "frozen_2025_fit": held_model[-1], "boundary_weights": BOUNDARY_WEIGHTS,
        "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "evidence": evaluations, "evidence_sha256": STUDY.proof_hash(evaluations),
        "scope": "Use ordered outcomes for down and paid, down without a funded win, flat, up without a funded win, and up "
                 "and paid. Compare an earlier-fitted cost control with the same ordered adjustment trained on price boundaries "
                 "alone or on all four boundaries. Keep side selection tied to physical probabilities. A funding-only or "
                 "opposite-direction win does not change the physical training label and is included in evaluation cashflows. "
                 "Fit only matured 2025 observations before 2026. Keep the added range and up holds disjoint from the main "
                 "sample and in their original nomination universes. The up archive only quotes original high-score shorts. Replay review with "
                 "only outcomes already settled at each six-hour cutoff."})
    for method, result in evaluations["comparisons"]["all"].items():
        observed = result["at_55"]["funded"]
        transferred = {regime: evaluations[f"{regime}_transfer"]["comparisons"][f"{regime}/SHORT"][method]["at_55"]["funded"]
                       for regime in TRANSFER_ARCHIVES}
        print(method, result["directions"]["hits"], "price hits;", observed["wins"], "/", observed["n"],
              "paid at 55;", round(observed["sum_net_pct"], 2), "pp; separate wins/trades",
              {regime: (paid["wins"], paid["n"]) for regime, paid in transferred.items()}, flush=True)


if __name__ == "__main__":
    main()
