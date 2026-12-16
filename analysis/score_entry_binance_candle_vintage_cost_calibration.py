"""Measure price and execution-cost failures of nominees from three model vintages."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import score_entry_binance_candle_direction_refit as refit
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


ARCHIVE, BASE, REF, REPLAY, STUDY, cross = refit.ARCHIVE, refit.BASE, refit.REF, refit.REPLAY, refit.STUDY, refit.cross
OUT = refit.OUT.with_stem("score_entry_binance_candle_vintage_cost_calibration")
RAW, EXACT = "registered", "exact_calibration"
PRICE, COST, BOTH = "vintage_price", "vintage_cost", "vintage_price_and_cost"
METHODS = (RAW, EXACT, PRICE, COST, BOTH)
SUPPORTS = ("raw_price_support", "latest_12_months_support", "all_available_since_2024_support")
SCORE_BREAKS = (0., .525, TARGET, .575, .60, np.inf)


def inputs():
    book, _, parent, terms, hashes = refit.source_book()
    material = refit.OUT.read_bytes()
    report = json.loads(material)
    if (report["status"] != "historical_validation" or report["sources"] != hashes
            or report["model_revision"] != parent["metadata"]["revision"]
            or any(report[key] != value for key, value in terms.items())
            or STUDY.proof_hash(report["plan"]) != report["plan_sha256"]
            or STUDY.proof_hash(report["evidence"]) != report["evidence_sha256"]):
        raise ValueError("Use only the sealed chronological refit probabilities on the original funded labels")
    models = dict(refit.attach_outcomes(book, report["plan"]))
    original = models[refit.REGISTERED]
    long = original.verdict.eq("LONG")
    supports = {name: rows.price_up_probability.where(long, rows.price_down_probability)
                for name, rows in models.items()}
    anchor = supports[refit.REGISTERED]
    data = original.assign(raw_price_support=anchor, raw_cost_cover=original.probability.div(anchor),
                           latest_12_months_support=supports[refit.RECENT], all_available_since_2024_support=supports[refit.POOLED])
    selected = (data.sort_values(["probability", "contract"], ascending=[False, True])
                .drop_duplicates("signal_at").sort_values("signal_at"))
    if (not selected[list(SUPPORTS)].apply(lambda series: series.between(0., 1.)).all(axis=None)
            or not selected.raw_cost_cover.between(0., 1.).all()
            or selected.timestamp.shift(-1).lt(selected.complete_at).any()):
        raise ValueError("Keep one original nominee per non-overlapping clock with valid pre-entry evidence")
    return selected, terms, {**hashes, refit.OUT.name: sha256(material).hexdigest()}


def design(rows, with_vintages):
    columns = [np.ones(len(rows)), rows.verdict.eq("LONG"), *(rows.market_regime.eq(state) for state in refit.tails.confidence.REGIMES)]
    if with_vintages:
        anchor, recent, pooled = (rows[field] for field in SUPPORTS)
        columns.extend((4. * (recent - anchor), 4. * (pooled - anchor), 4. * (recent - pooled).abs()))
    return np.column_stack(columns)


def fit(known):
    correct = known.loc[known.direction_hit]
    if min(known.direction_hit.sum(), (~known.direction_hit).sum(), correct.net_pct.gt(0.).sum(),
           correct.net_pct.le(0.).sum()) < MIN_CALIBRATION:
        return None
    return {name: {extended: BASE.regularized_adjustment(rows, outcome, anchor, extended, design_matrix=design)
                   for extended in (False, True)}
            for name, rows, outcome, anchor in (("direction", known, known.direction_hit, "raw_price_support"),
                ("cost", correct, correct.net_pct.gt(0.), "raw_cost_cover"))}


def predict(rows, fitted):
    results = {RAW: rows}
    for mode, use_price, use_cost in ((EXACT, False, False), (PRICE, True, False), (COST, False, True), (BOTH, True, True)):
        direction = expit(logit(rows.raw_price_support.clip(1.e-4, 1. - 1.e-4)) + design(rows, use_price) @ fitted["direction"][use_price])
        cover = expit(logit(rows.raw_cost_cover.clip(1.e-4, 1. - 1.e-4)) + design(rows, use_cost) @ fitted["cost"][use_cost])
        score = np.minimum(direction * cover, rows.raw_price_support)
        if not np.isfinite(score).all() or not (score.le(direction) & score.le(rows.raw_price_support)).all():
            raise ValueError("The entry score must stay within the calibrated and published direction probabilities")
        results[mode] = rows.assign(probability=score, estimated_direction_hit=direction, estimated_cost_cover=cover)
    return results


def stages(rows):
    paid = rows.net_pct.gt(0.)
    right, flat = rows.direction_hit, rows.price_sign.eq(0.)
    return {**BASE.performance(rows), "wrong_direction_loss": int((~right & ~flat & ~paid).sum()),
            "flat_price_loss": int((flat & ~paid).sum()),
            "paid_win_probability_brier": float((rows.probability - paid).pow(2).mean()) if len(rows) else None}


def matched(fixed, trial):
    record = REPLAY.robust_comparison(fixed, trial)
    before, after = stages(fixed), stages(trial)
    return {**record, "reference_price_and_cost": before, "trial_price_and_cost": after,
            "passes": bool(record["passes"] and after["gross_direction_hits"] >= before["gross_direction_hits"])}


def compare(fixed, trial):
    raw_entries = REPLAY.entries(fixed)
    admissions = REPLAY.entries(trial)
    reference = BASE.take_budget(fixed, admissions, "probability")
    full_budget = BASE.take_budget(trial, raw_entries, "probability")
    return {"at_55": stages(admissions), "all_nominees": stages(trial),
            "equal_trade_count_at_variant_55": matched(reference, admissions),
            "equal_trade_count_at_original_55": {**matched(raw_entries, full_budget),
                "trial_below_55": int(full_budget.probability.lt(TARGET).sum())}}


def fit_forecasts(book):
    ready = book.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    past = book.loc[ready.lt(REF.START)]
    parts, notes = {method: [] for method in METHODS}, {}
    monthly = list(past.groupby("block_start"))
    for cutoff, test in [*monthly, (REF.START, book.loc[book.signal_at.ge(REF.START)])]:
        known = past.loc[ready.loc[past.index].lt(cutoff)]
        fitted = fit(known)
        if fitted is None and cutoff < REF.START:
            continue
        if fitted is None or test.empty or test.signal_at.lt(cutoff).any():
            raise ValueError("A chronological calibration requires earlier exact outcomes in both cost stages")
        for method, result in predict(test, fitted).items():
            parts[method].append(result)
        notes[cutoff.isoformat()] = {"fit_positions": len(known), "fit_correct_direction": int(known.direction_hit.sum()),
                                    "fit_right_direction_losses": int((known.direction_hit & known.net_pct.le(0.)).sum()),
                                    "latest_training_receipt_kst": ready.loc[known.index].max().isoformat(),
                                    "forecast_positions": len(test)}
    return {method: pd.concat(folds).sort_index() for method, folds in parts.items()}, notes


def comparisons(known, models):
    groups = {"all": known, **dict(refit.scopes(known))}
    if known.cohort.nunique() > 1:
        groups.update({f"calendar/{key}": group for key, group in known.groupby("cohort")})
    return {key: {name: compare(rows, part.loc[rows.index]) for name, part in models.items()} for key, rows in groups.items()}


def rules_from_prior(prior):
    routes = {}
    for scope, arms in prior.items():
        if "/" not in scope or scope.startswith("calendar/"):
            continue
        matched = {method: row["equal_trade_count_at_variant_55"] for method, row in arms.items()}
        eligible = {method: row["net_delta_pct_points"] for method, row in matched.items() if row["passes"]}
        routes[scope] = max(eligible, default=RAW, key=eligible.get)
    return routes


def run():
    book, terms, hashes = inputs()
    models, chronology = fit_forecasts(book)
    raw = models[RAW]
    training, held = raw.loc[raw.signal_at.lt(REF.START)], raw.loc[raw.signal_at.ge(REF.START)]
    earlier = comparisons(training, models)
    routes = rules_from_prior(earlier)
    results = comparisons(held, models)
    selected = pd.concat([models[routes[context]].loc[rows.index] for context, rows in refit.scopes(held)]).sort_index()
    if not selected.index.equals(held.index):
        raise ValueError("Keep every independent clock in the earlier-selected comparison")
    results["all"]["earlier_selected"] = compare(held, selected)
    operating = {method: REPLAY.admission_frames(raw, rows.assign(cohort=np.where(
        rows.signal_at.lt(REF.START), "prior_2025", "chronological_2026"))) for method, rows in models.items()}
    adaptive = ARCHIVE.observe(operating, "chronological_2026", cross_calendar=False)
    score_stages = {f"{lo:.3f}/{hi:.3f}": stages(held.loc[held.probability.ge(lo) & held.probability.lt(hi)])
                    for lo, hi in zip(SCORE_BREAKS[:-1], SCORE_BREAKS[1:], strict=True)}
    proof = {"fit_chronology": chronology, "held_positions": len(held), "earlier_out_of_time_positions": len(training),
             "earlier_2025": earlier, "frozen_method_by_context": routes, "independent_2026": results,
             "six_hour_admission": adaptive, "registered_score_band_outcomes": score_stages}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
                    "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
                    "scope": ("Freeze the original nominee, price direction and published signed strength at each clock. Use earlier "
                    "exact 4h receipts to calibrate the chance that the original side is right and the chance a correct side clears "
                    "existing fees, slippage and funding. Compare context-only calibration and adding the predictive differences from "
                    "newer candle-trained models to each probability separately. Fit only on earlier settled 2025 forecasts before "
                    "the independent 2026 forecasts. Match budgets within month, regime and side and separately replay six-hour "
                    "threshold reviews. The fixed original trade count diagnostic may include trial scores below 55.")})
    for method, record in results["all"].items():
        paid = record["at_55"]["funded"]
        budget = record["equal_trade_count_at_original_55"]
        print(method, "55-point:", paid["wins"], "/", paid["n"], "paid;", round(paid["sum_net_pct"], 3), "pp;",
              "original budget:", budget["trial"]["wins"], "/", budget["trial"]["n"], "paid;",
              round(budget["net_delta_pct_points"], 3), "pp vs original", flush=True)


if __name__ == "__main__":
    run()
