"""Calibrate price direction and cost clearance on earlier, exactly funded new candidates."""

import argparse
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_2025_exact as history
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, cross = history.REF, history.STUDY, history.cross
OUT = history.OUT.with_stem("score_entry_binance_candle_cross_section_funded_calibration")
RECEIPTS = OUT.parent / ".cache/binance_cross_section_funded_calibration_receipts.json"
FLOOR = .525
CUTS = (TARGET, .575, .60)
FOLDS = pd.to_datetime(["2025-04-01", "2025-07-01", "2025-10-01", "2026-01-01"])
METHODS = ("exact_direction_and_cost", "exact_with_closed_volatility")
TECHNICAL = ("sd24", "range24", "r4", "relative4", "log_turnover")
FIELDS = [*cross.FIELDS, "initial_score", "direction_probability", "clears_cost_given_direction"]
PROTOCOL = ("Keep the 2024 contract nominations and use exact funded 2025 candidates to re-score the separately reserved "
            "2026 calendar. Both periods include only nominees with original scores at or above 52.5. Calibrated scores "
            "multiply the chance of the nominated price direction by the chance of a net win given that direction. "
            "Unusual wins against the actual price move are included in evaluation but not used to inflate those probabilities.")


def sources():
    paths = {"cross_section_2025_exact_sha256": history.OUT, "cross_section_sha256": cross.OUT,
             "reference_quotes_sha256": REF.OUT, "frozen_leaders_sha256": cross.depth.leaders.OUT}
    blobs = {name: path.read_bytes() for name, path in paths.items()}
    hashes = {name: sha256(blob).hexdigest() for name, blob in blobs.items()}
    earlier, later, quotes, leaders = map(json.loads, blobs.values())
    fields = ("revision", "expanded_revision", *REF.COST)
    if (any(item["status"] != "settled" for item in (earlier, later, quotes, leaders))
            or any(item[key] != earlier[key] for item in (later, quotes, leaders) for key in fields)
            or any(hashes.get(key) != val for key, val in earlier["sources"].items())
            or STUDY.proof_hash(later["plan"]) != later["seal_sha256"]):
        raise ValueError("Use the original sealed nominees, exact settlements and costs")
    return earlier, later, quotes, leaders, hashes, {key: earlier[key] for key in fields}


def price_earlier(earlier, hashes, settings):
    books = {side: rows.loc[rows.probability.ge(FLOOR)] for side, rows in history.check_plan(earlier).items()}
    sealed = {side: cross.RECORD(rows, cross.FIELDS) for side, rows in books.items()}
    seal = STUDY.proof_hash(sealed)
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if report["sources"] != hashes or report["training_screen_floor"] != FLOOR or report["training_seal_sha256"] != seal:
            raise ValueError("The earlier funded score population must remain frozen before pulling its outcomes")
    else:
        report = {**settings, "status": "sealed_before_pricing", "sources": hashes, "observed_at_kst": kst_now().isoformat(),
                  "training_screen_floor": FLOOR, "training_seal_sha256": seal, "scope": PROTOCOL}
        write_json(OUT, report)
    if report["status"] in ("2025_funded", "historical_validation"):
        return books, report
    _, coverage, new = cross.depth.price_plans(report, books, earlier["new_exact_receipts"], all_choices=True, cache=RECEIPTS)
    report = {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "2025_funded",
              "funding_coverage": coverage, "new_exact_receipts": new}
    write_json(OUT, report)
    return books, report


def combined_books(earlier, later, quotes, leaders, year_2025, report, *, additional_later=None, extra_receipts=(),
                   supplemental=None, extra_fields=(), prepared_features=None):
    before = pd.concat(year_2025.values(), ignore_index=True)
    after = pd.concat([REF.PARSE(pd.DataFrame(choices["wide"])) for choices in later["plan"].values()], ignore_index=True)
    after = after.loc[after.probability.ge(FLOOR) & after.cohort.eq(REF.SEPARATE)]
    if additional_later is not None:
        after = pd.concat([after, additional_later.loc[additional_later.probability.ge(FLOOR)]], ignore_index=True)
    paid_2025 = cross.depth.leaders.receipt_rows([*earlier["new_exact_receipts"], *report["new_exact_receipts"]])
    paid_2026 = cross.depth.leaders.receipt_rows([*(row for item in (quotes, leaders, later) for row in item["new_exact_receipts"]), *extra_receipts])
    # Load only the exact nominated historical contracts, and only fully closed candles available at their original signal time.
    identities = pd.concat([before, after], ignore_index=True)[[*REF.CLOCK, "contract", "ticker"]].drop_duplicates(REF.KEYS)
    features = prepared_features
    if features is None:
        features = STUDY.FRESH.score_features(identities, identities.iloc[:0][REF.CLOCK], since=cross.VALIDATION, supplemental=supplemental)
    fields = [*TECHNICAL, *extra_fields]
    inputs = features.set_index(REF.KEYS)[fields]
    books = []
    for plan, receipts in ((before, paid_2025), (after, paid_2026)):
        rows = plan.merge(receipts, on=REF.KEYS, validate="one_to_one", how="left").join(inputs, on=REF.KEYS, validate="one_to_one")
        missing = rows[[*fields, "price_sign", "long_net_pct", "short_net_pct"]].isna().sum()
        if missing.any():
            raise ValueError(f"Missing exact receipts or closed candidate features: {missing[missing.gt(0)].to_dict()}")
        long = rows.verdict.eq("LONG")
        native = rows.price_up_probability.where(long, rows.price_down_probability)
        net = rows.long_net_pct.where(long, rows.short_net_pct)
        if (not np.isfinite(native).all() or not rows.probability.le(native + 1.e-10).all()
                or not rows.verdict.eq(np.where(rows.price_up_probability.ge(rows.price_down_probability), "LONG", "SHORT")).all()):
            raise ValueError("The original nominee and its score must follow the stronger gross direction")
        books.append(rows.assign(initial_score=rows.probability, net_pct=net, direction_hit=rows.price_sign.eq(np.where(long, 1., -1.)),
                                 original_direction=native, original_hurdle=rows.probability.div(native)))
    return tuple(books)


def design(rows, with_volatility):
    sign = np.where(rows.verdict.eq("LONG"), 1., -1.)
    base = np.column_stack([np.ones(len(rows)), sign, *(rows.market_regime.eq(state) for state in STATES if state != "unknown")])
    if not with_volatility:
        return base
    return np.column_stack([base, np.tanh(rows.sd24 / 2.), np.tanh(rows.range24 / 8.), np.tanh(sign * rows.r4 / 4.),
                            np.tanh(sign * rows.relative4 / 4.), np.tanh(rows.log_turnover / 2.)])


def regularized_adjustment(rows, label, anchor, with_volatility, *, design_matrix=design, sample_weights=None, bounds=None):
    inputs = design_matrix(rows, with_volatility)
    prior = logit(rows[anchor].to_numpy().clip(1.e-4, 1 - 1.e-4))
    weights = weighted_windows(rows).to_numpy() if sample_weights is None else np.asarray(sample_weights, dtype=float)
    if weights.shape != (len(rows),) or not np.isfinite(weights).all() or not (weights > 0.).all():
        raise ValueError("Expected one finite positive weight per settled row")
    y = label.to_numpy(dtype=float)
    penalty = 12.

    def objective(coefficients):
        linear = prior + inputs @ coefficients
        loss = np.dot(weights, np.logaddexp(0., linear) - y * linear) + .5 * penalty * np.dot(coefficients, coefficients)
        gradient = inputs.T @ (weights * (expit(linear) - y)) + penalty * coefficients
        return loss, gradient

    fitted = minimize(objective, np.zeros(inputs.shape[1]), method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 500})
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise ValueError(f"Cannot fit a stable correction to the prior exact-funded score: {fitted.message}")
    return fitted.x


def fit_adjustments(known, method):
    use_volatility = method == METHODS[1]
    correct = known.loc[known.direction_hit]
    sign_fit = regularized_adjustment(known, known.direction_hit, "original_direction", use_volatility)
    cost_fit = regularized_adjustment(correct, correct.net_pct.gt(0.), "original_hurdle", use_volatility)
    return sign_fit, cost_fit


def apply_adjustments(fitted, offered, method):
    sign_fit, cost_fit = fitted
    use_volatility = method == METHODS[1]
    features = design(offered, use_volatility)
    direction = expit(logit(offered.original_direction.clip(1.e-4, 1. - 1.e-4)) + features @ sign_fit)
    hurdle = expit(logit(offered.original_hurdle.clip(1.e-4, 1. - 1.e-4)) + features @ cost_fit)
    return offered.assign(probability=direction * hurdle, direction_probability=direction, clears_cost_given_direction=hurdle)


def forecast(known, offered, method):
    return apply_adjustments(fit_adjustments(known, method), offered, method)


def performance(rows):
    paid = observed_target(rows.net_pct)
    return {"funded": paid, "gross_direction_hits": int(rows.direction_hit.sum()),
            "gross_hit_but_not_funded": int((rows.direction_hit & rows.net_pct.le(0.)).sum()),
            "funded_while_price_direction_wrong": int((~rows.direction_hit & rows.net_pct.gt(0.)).sum())}


def take_budget(rows, limits, ranking):
    keys = ["block_start", "market_regime", "verdict"]
    counts = limits.groupby(keys).size().rename("budget")
    ranked = rows.sort_values([*keys, ranking, "signal_at", "contract"], ascending=[True, True, True, False, True, True])
    ranked = ranked.join(counts, on=keys)
    kept = ranked.loc[ranked.groupby(keys).cumcount().lt(ranked.budget)]
    if len(kept) != len(limits):
        raise ValueError("Monthly cost and side/regime trade counts must remain equal")
    return kept


def matched_counts(rows, entered):
    baseline = take_budget(rows, entered, "initial_score")
    trial_month = entered.assign(loss=entered.net_pct.le(0.)).groupby("block_start").agg(net=("net_pct", "sum"), losses=("loss", "sum"))
    before_month = baseline.assign(loss=baseline.net_pct.le(0.)).groupby("block_start").agg(net=("net_pct", "sum"), losses=("loss", "sum"))
    addition = trial_month.net - before_month.net
    avoided = before_month.losses - trial_month.losses
    return {"positions_per_arm": len(baseline), "baseline": performance(baseline), "net_delta_pct_points": float(addition.sum()),
            "losses_avoided": int(avoided.sum()), "omit_each_month": {month.isoformat(): {
                "net_delta_pct_points": float(addition.drop(month).sum()), "losses_avoided": int(avoided.drop(month).sum())} for month in addition.index}}


def fixed_budget(report, later, quotes, leaders):
    records = report["independent_forecasts"]
    if STUDY.proof_hash(records) != report["independent_forecasts_sha256"]:
        raise ValueError("Test both rankings using the earlier sealed forecasts on the same calendar")
    receipts = cross.depth.leaders.receipt_rows([row for item in (quotes, leaders, later) for row in item["new_exact_receipts"]])
    result = {}
    for method, predictions in records.items():
        rows = REF.PARSE(pd.DataFrame(predictions)).merge(receipts, on=REF.KEYS, validate="one_to_one", how="left")
        long = rows.verdict.eq("LONG")
        net = rows.long_net_pct.where(long, rows.short_net_pct)
        if net.isna().any() or rows.price_sign.isna().any():
            raise ValueError("Every ranked candidate must reconcile to a funded receipt")
        result[method] = {}
        for side in cross.SIDES:
            offers = rows.loc[rows.verdict.eq(side)].assign(net_pct=net, direction_hit=rows.price_sign.eq(np.where(long, 1., -1.)))
            result[method][side] = {}
            for state in ("all", *STATES):
                scope = offers if state == "all" else offers.loc[offers.market_regime.eq(state)]
                control = scope.loc[scope.initial_score.ge(TARGET)]
                selected = take_budget(scope, control, "probability")
                result[method][side][state] = {**matched_counts(scope, selected), "calibrated_ranking": performance(selected),
                                              "changed_positions": int((~selected.index.isin(control.index)).sum())}
    return result


def evaluate(rows, cutoff):
    population = rows.loc[rows.probability.ge(cutoff)].copy()
    absolute = performance(population)
    _, omitted, stable = cross.stable_paid(population, "net_pct")
    best = population.net_pct.idxmax() if len(population) else None
    trimmed = observed_target(population.loc[population.index != best, "net_pct"])
    comparison = matched_counts(rows, population)
    sensitivity = comparison["omit_each_month"]
    raw_55 = rows.loc[rows.initial_score.ge(TARGET)]
    return {**absolute, "offered": len(rows), "offered_at_55_for_original": performance(raw_55),
            "funded_without_best_trade": trimmed, "funded_omit_month": omitted, "matched": comparison,
            "passes": bool(stable and trimmed["meets_55_and_positive_net_in_this_sample"] and len(sensitivity) >= MIN_CONFIRMATION_MONTHS
                           and all(item["net_delta_pct_points"] > 0. and item["losses_avoided"] > 0 for item in sensitivity.values()))}


def forecast_error(rows):
    realized = {"direction": rows.direction_hit, "funded_win": rows.net_pct.gt(0.)}
    fields = {"direction": ("original_direction", "direction_probability"), "funded_win": ("initial_score", "probability")}
    return {label: {key: float(np.square(rows[column] - actual).mean())
                    for key, column in zip(("original", "recalibrated"), fields[label], strict=True)}
            for label, actual in realized.items()}


def evaluate_by_regime(book):
    result = {}
    for side in cross.SIDES:
        rows = book.loc[book.verdict.eq(side)]
        result[side] = {}
        for state in ("all", *STATES):
            scope = rows if state == "all" else rows.loc[rows.market_regime.eq(state)]
            result[side][state] = {f"{floor:.3f}": evaluate(scope, floor) for floor in CUTS}
    return result


def learn(earlier, later):
    walk = {name: [] for name in METHODS}
    folds = []
    for start, end in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        known = earlier.loc[(earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(start)]
        offered = earlier.loc[earlier.signal_at.ge(start) & (earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(end)]
        if min(len(known), int(known.direction_hit.sum()), len(offered)) < MIN_CALIBRATION:
            raise ValueError("Each chronological calibration fold needs enough previously settled clocks")
        for name in METHODS:
            walk[name].append(forecast(known, offered, name))
        folds.append({"before_kst": start.isoformat(), "closed_by_kst": end.isoformat(), "training_count": len(known),
                      "training_price_hits": int(known.direction_hit.sum()), "scored": len(offered)})
    prior = {name: evaluate_by_regime(pd.concat(rows, ignore_index=True)) for name, rows in walk.items()}
    test = {name: forecast(earlier, later, name) for name in METHODS}
    candidates = {name: evaluate_by_regime(rows) for name, rows in test.items()}
    rules = {}
    for side in cross.SIDES:
        for state in STATES:
            choices = [(name, cut, result) for name, groups in prior.items() for cut, result in groups[side][state].items() if result["passes"]]
            if choices:
                name, cut, trained = max(choices, key=lambda row: row[2]["funded"]["n"])
                evidence = candidates[name][side][state][cut]
                rules[f"{side}/{state}"] = {"method": name, "floor": float(cut), "prior": trained, "independent": evidence,
                                            "passed": evidence["passes"]}
    for name, groups in candidates.items():
        print(name, {side: groups[side]["all"]["0.550"]["funded"] for side in cross.SIDES}, flush=True)
    plans = {name: cross.RECORD(rows, FIELDS) for name, rows in test.items()}
    return {"folds": folds, "training": performance(earlier), "prior_oos": prior, "independent_2026": candidates, "rules": rules,
            "independent_forecast_error": {name: forecast_error(rows) for name, rows in test.items()},
            "independent_forecasts": plans, "independent_forecasts_sha256": STUDY.proof_hash(plans)}


def main(price_only):
    earlier, later, quotes, leaders, hashes, settings = sources()
    choices, report = price_earlier(earlier, hashes, settings)
    if price_only or report["status"] not in ("2025_funded", "historical_validation"):
        return
    if report["status"] == "2025_funded":
        fits, independent = combined_books(earlier, later, quotes, leaders, choices, report)
        if not (fits.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all() or independent.signal_at.min() < REF.START:
            raise ValueError("All fitted receipts must have been available before any independent clock")
        report = {**report, "status": "historical_validation", "scope": PROTOCOL, **learn(fits, independent)}
    if "fixed_original_55_budget" not in report:
        write_json(OUT, {**report, "fixed_original_55_budget": fixed_budget(report, later, quotes, leaders)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--price-only", action="store_true")
    with threadpool_limits(limits=2):
        main(parser.parse_args().price_only)
