"""Translate a causal entry budget into a cutoff on the corrected Binance ranking."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_vintage_cost_calibration as vintage
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


ARCHIVE, BASE, REF, REPLAY, STUDY = vintage.ARCHIVE, vintage.BASE, vintage.REF, vintage.REPLAY, vintage.STUDY
OUT = vintage.OUT.with_stem("score_entry_binance_candle_capacity_cut_replay")
KEEP = (1., .75, .50, .25)
CUTS = tuple(1. / (1. + fraction) for fraction in KEEP)
CONTROL, TRIAL = "raw_ranking", "corrected_ranking"
REFERENCE_MONTHS = (18, 3)


def sources():
    book, terms, hashes = vintage.inputs()
    material = vintage.OUT.read_bytes()
    report = json.loads(material)
    if (report["status"] != "historical_validation" or report["sources"] != hashes
            or any(report[key] != value for key, value in terms.items())
            or STUDY.proof_hash(report["evidence"]) != report["evidence_sha256"]):
        raise ValueError("Require the original, earlier-fit probability forecasts and exact trade outcomes")
    models, chronology = vintage.fit_forecasts(book)
    fixed, latest = models[vintage.RAW], models[vintage.BOTH]
    held = fixed.loc[fixed.signal_at.ge(REF.START)]
    prior = report["evidence"]
    if (chronology != prior["fit_chronology"] or len(held) != prior["held_positions"]
            or not fixed[REF.KEYS].equals(latest[REF.KEYS]) or not fixed.verdict.equals(latest.verdict)):
        raise ValueError("Keep the same chronological forecast population and aligned score directions")
    corrected = latest.loc[held.index]
    reference = vintage.compare(held, corrected)["equal_trade_count_at_original_55"]
    expected = prior["independent_2026"]["all"][vintage.BOTH]["equal_trade_count_at_original_55"]
    if reference["trial"] != expected["trial"] or vintage.stages(REPLAY.entries(corrected)) != prior["independent_2026"]["all"][vintage.BOTH]["at_55"]:
        raise ValueError("Reproduce the published matched and absolute-cut control before reviewing new rules")
    return fixed.assign(raw_score=fixed.probability, calibrated_score=latest.probability), terms, {
        **hashes, vintage.OUT.name: sha256(material).hexdigest()}


def earlier_group(prior, market, side):
    same_side = prior.loc[prior.verdict.eq(side)]
    same_context = same_side.loc[same_side.market_regime.eq(market)]
    for label, sample in (("regime_and_side", same_context), ("side", same_side), ("pooled", prior)):
        if len(sample) >= MIN_CALIBRATION:
            return label, sample
    return "insufficient_history", prior.iloc[:0]


def grade(scores, reference, fraction):
    ordered = np.sort(reference.to_numpy())
    if not len(ordered) or fraction <= 0.:
        return np.zeros(len(scores))
    lower = np.searchsorted(ordered, scores.to_numpy(), side="left")
    upper = np.searchsorted(ordered, scores.to_numpy(), side="right")
    # At an exactly tied boundary, use the midrank consistently in both arms.
    upper_tail = 1. - (lower + upper) / (2. * len(ordered))
    return 1. / (1. + upper_tail / fraction)


def capacity_scores(book, reference_months, *, exclude_calendar=None):
    eligible = book.loc[book.raw_score.ge(BASE.FLOOR)]
    reference = eligible if exclude_calendar is None else eligible.loc[eligible.cohort.ne(exclude_calendar)]
    review_at = (book.signal_at - pd.Timedelta(nanoseconds=1)).dt.floor(ARCHIVE.CADENCE)
    lookback = pd.DateOffset(months=reference_months)
    results, notes = [], []
    for (review, state, side), offered in eligible.groupby([review_at, "market_regime", "verdict"]):
        prior = reference.loc[reference.signal_at.ge(review - lookback) & reference.signal_at.lt(review)]
        label, usable = earlier_group(prior, state, side)
        share = float(usable.raw_score.ge(TARGET).mean()) if len(usable) else 0.
        latest = usable.signal_at.max()
        if pd.notna(latest) and latest >= review:
            raise ValueError("The cutoff distribution must use only forecasts available before its review block")
        results.append(offered.assign(reference_ready=len(usable) > 0,
            raw_capacity_share=share, review_at=review,
            raw_grade=grade(offered.raw_score, usable.raw_score, share),
            calibrated_grade=grade(offered.calibrated_score, usable.calibrated_score, share)))
        notes.append({"review_at_kst": review.isoformat(), "first_forecast_kst": offered.signal_at.min().isoformat(),
                      "latest_reference_forecast_kst": latest.isoformat() if pd.notna(latest) else None,
                      "state": state, "side": side, "reference": label, "reference_count": len(usable),
                      "raw_admission_fraction": share, "forecast_positions": len(offered)})
    scored = pd.concat(results).sort_index()
    return scored, notes


def measures(control, trial):
    raw_55 = REPLAY.entries(control)
    fixed = BASE.take_budget(control, trial, "raw_score")
    return {"outcome": vintage.stages(trial), "reference_at_raw_55": vintage.stages(raw_55),
            "paired_same_count": vintage.matched(fixed, trial),
            "same_raw_55_clocks": int(trial.index.isin(raw_55.index).sum())}


def rules_diagnostic(full, forecasts):
    proof = {}
    for name, key in ((CONTROL, "raw_grade"), (TRIAL, "calibrated_grade")):
        proof[name] = {}
        for cut, fraction in zip(CUTS, KEEP, strict=True):
            selected = forecasts.loc[forecasts[key].ge(cut)]
            proof[name][f"{fraction:.2f}"] = measures(full, selected.assign(probability=selected.raw_score
                if name == CONTROL else selected.calibrated_score))
    return proof


def adaptive_control(fixed, grades, *, cohort, independent):
    # The review engine consumes a rank key as its cutoff input. The actual prediction stays in the original tape.
    frames = {mode: REPLAY.admission_frames(fixed, grades.assign(probability=grades[field],
              cohort=grades.cohort if independent else np.where(grades.signal_at.lt(REF.START), "prior_2025", cohort)))
              for mode, field in ((CONTROL, "raw_grade"), (TRIAL, "calibrated_grade"))}
    result = ARCHIVE.observe(frames, cohort, cross_calendar=independent, cuts=CUTS)
    for action in result["actions"]:
        if action["sealed_review_at_kst"] >= action["signal_at"]:
            raise ValueError("The action must follow its six-hour review")
        forecast = grades.loc[grades.signal_at.eq(pd.Timestamp(action["signal_at"]))].iloc[0]
        action["relative_entry_grade"] = action.pop("probability")
        action["paid_probability"] = float(forecast.raw_score if action["model"] == CONTROL else forecast.calibrated_score)
    return result


def replay(book, reference_months):
    held = book.loc[book.signal_at.ge(REF.START)]
    sections = {"chronological": (held, None),
                **{f"held/{name}": (group, name) for name, group in held.groupby("cohort", sort=True)}}
    results = {}
    for label, (test, excluded) in sections.items():
        forecasts, chronology = capacity_scores(book, reference_months, exclude_calendar=excluded)
        ready = forecasts.loc[forecasts.reference_ready]
        selected = ready.loc[ready.index.intersection(test.index)]
        regimes = dict(vintage.refit.scopes(test))
        metrics = {context: rules_diagnostic(scope, selected.loc[selected.index.intersection(scope.index)])
                   for context, scope in {"all": test, **regimes}.items()}
        operating = adaptive_control(book, ready, cohort=excluded or "chronological_2026", independent=excluded is not None)
        review_counts = pd.Series([item["reference"] for item in chronology]).value_counts().to_dict()
        results[label] = {"excluded_feedback_calendar": excluded, "all_held_clocks": len(test),
                          "covered_held_clocks": len(selected), "reference_review_counts": review_counts,
                          "chronology": chronology, "fixed_retention_diagnostics": metrics, "six_hour_rules": operating}
        example = metrics["all"][TRIAL]["1.00"]["outcome"]["funded"]
        print(reference_months, "months", label, "budget proxy", example["wins"], "/", example["n"], "paid", round(example["sum_net_pct"], 3),
              "pp; rule trades", operating["positions"]["paid"]["n"], flush=True)
    return results


def run():
    book, terms, hashes = sources()
    if not book.signal_at.is_unique or book.timestamp.shift(-1).lt(book.complete_at).any():
        raise ValueError("Capacity comparisons require a single preselected, non-overlapping position per clock")
    proof = {"historical_offers": len(book), "holdout_clocks": int(book.signal_at.ge(REF.START).sum()),
             "comparisons": {str(months): replay(book, months) for months in REFERENCE_MONTHS}}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                    "sources": hashes, "reference_months": REFERENCE_MONTHS, "common_raw_floor": BASE.FLOOR,
                    "requested_fractions_of_prior_raw_55_capacity": KEEP, "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
                    "scope": ("At each six-hour review, estimate how frequently the original 55-point cutoff previously admitted "
                    "candidates above the common 52.5-point archival support floor. Locate the equivalent percentile of the "
                    "raw and corrected scores in the same preceding 18-month or 3-month forecast distribution. Test fixed fractions of that "
                    "capacity and independently require earlier training plus subsequent confirmation before admitting a trade. "
                    "Keep published directions and paid four-hour receipts fixed. Each held calendar is excluded from both "
                    "reference distributions and outcome-based review feedback in its separate replay. The relative rank cutoff "
                    "is not a probability. Matched counts compare exact month, regime and side portfolios.")})


if __name__ == "__main__":
    run()
