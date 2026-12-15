"""Recalibrate payoff sizes on earlier original-score admissions and test two disjoint books."""
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_top_sides_breakeven as test
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


MODEL, STUDY = test.MODEL, test.STUDY
OUT = test.OUT.with_stem("score_entry_binance_candle_funded_breakeven_recalibration")
PRIOR_START, TEST_START = MODEL.ORIGIN.BEFORE_2025, MODEL.ORIGIN.BEFORE_2026


def original_probability(rows):
    return rows.p_calibrated_long.where(rows.verdict.eq("LONG"), rows.p_calibrated_short)


def predict(rows, p_model, size_models):
    with threadpool_limits(limits=1):
        raw = MODEL.predict(rows, p_model, size_models)[MODEL.SIZE_CONTROL]
    return raw.assign(probability=original_probability(raw))


def rescale(raw, gain_ratios, loss_ratios):
    context = list(raw[["market_regime", "verdict"]].itertuples(index=False, name=None))
    gained = raw.expected_gain * [gain_ratios[f"{state}/{side}/gain"] for state, side in context]
    lost = raw.expected_loss * [loss_ratios[f"{state}/{side}/loss"] for state, side in context]
    return raw.assign(expected_gain=gained, expected_loss=lost, break_even=lost / (gained + lost),
                      expected_net=raw.probability * gained - (1. - raw.probability) * lost)


def evaluate(rows):
    available = rows.loc[rows.expected_net.notna()]
    selected = available.loc[available.expected_net.gt(0.)]
    liquidity = MODEL.payoff.liquidity
    reference = liquidity.original_at_selected_counts(available, selected)
    proof = liquidity.contrast(selected, reference)
    return {**proof, "covered_at_55": STUDY.AUDIT.quality(available), "prediction_error": MODEL.expectancy_error(available),
            "selected_prediction_error": MODEL.expectancy_error(selected),
            "passes_55_profit_and_omissions": STUDY.frontier.robust_at_cost(selected)}


def older_calibration(archive, published):
    # Payoff forecasts for 2025 must be vintage 2024 estimates. Do not fit on the period used to measure their errors.
    with threadpool_limits(limits=1):
        probability, amounts, fit = MODEL.fit(archive, PRIOR_START)
    if fit != published["fit_clocks"][PRIOR_START.isoformat()] or not fit["last_settled_fit_kst"] < PRIOR_START.isoformat():
        raise ValueError("The starting payout model must reproduce the pre-2025 fit")
    earlier = archive.loc[archive.cohort.isin(MODEL.ORIGIN.TRAIN) & archive.signal_at.ge(PRIOR_START)
                          & (archive.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(TEST_START)
                          & original_probability(archive).ge(TARGET)]
    estimate = predict(earlier, probability, amounts)
    ratios = MODEL.size_multipliers(estimate)
    record = {"/".join(key): value for key, value in ratios.items()}
    return record, {"forecast_training_ended_before_kst": PRIOR_START.isoformat(), "fit": fit, "positions": len(estimate),
                    "latest_correction_exit_kst": estimate.complete_at.max().isoformat(),
                    "coverage": {"/".join(key): len(rows) for key, rows in estimate.groupby(["market_regime", "verdict"])}}


def raw_top_sides(source, registered):
    data = STUDY.CALIBRATION.history.intervals(pd.DataFrame(source["dated_forecasts"]))
    known = data.loc[data.probability.ge(TARGET) & data.break_even.notna()].copy()
    for category in ("gain", "loss"):
        factors = [registered[f"{state}/{side}/{category}"] for state, side in
                   known[["market_regime", "verdict"]].itertuples(index=False, name=None)]
        known[f"expected_{category}"] /= factors
    return known


def compare_sides(rows, registered, calibration):
    test_sets = {"registered": rescale(rows, registered, registered),
                 "original_score_gain_only": rescale(rows, calibration, registered),
                 "original_score_gain_and_loss": rescale(rows, calibration, calibration)}
    return {name: {f"{regime}/{side}": evaluate(rated.loc[rated.market_regime.eq(regime) & rated.verdict.eq(side)])
                   for regime in STUDY.CALIBRATION.STATES for side in test.top.sides.SIDES}
            for name, rated in test_sets.items()}


def run():
    source_bytes, replay_bytes, model_bytes = (path.read_bytes() for path in (test.top.OUT, test.OUT, MODEL.OUT))
    source, replay, published = map(json.loads, (source_bytes, replay_bytes, model_bytes))
    frozen = test.paper.load(joblib.load(test.top.pairs.paper.PLAN)["metadata"])
    archive, costs, references, _, features_digest = MODEL.inputs()
    if (replay["top_sides_sha256"] != sha256(source_bytes).hexdigest() or replay["magnitude_model"] != frozen["metadata"]
            or replay["score_floor"] != TARGET or published["btc_report_sha256"] != features_digest
            or published["sources"] != references or any(costs[key] != replay[key] for key in test.paper.COSTS)):
        raise ValueError("The calibration and both evaluations must share the registered model, feature provenance and fees")
    multiplier_info, fit = older_calibration(archive, published)
    multipliers = {key: value["factor"] for key, value in multiplier_info.items()}
    reserved = STUDY.CALIBRATION.history.intervals(pd.DataFrame(source["reserved_clocks"]))[["timestamp", "complete_at"]]
    mask = archive.signal_at.ge(TEST_START) & archive.origin.eq(MODEL.ORIGIN.LIQUID) & original_probability(archive).ge(TARGET)
    independent = test.top.balanced.without_overlap(archive.loc[mask], reserved)
    independent = predict(independent, frozen["probability"], frozen["sizes"])
    top_sides = raw_top_sides(replay, frozen["multipliers"])
    scopes = {"top_sides_all": top_sides, "top_sides_independent_times": top_sides.loc[top_sides.cohort.eq("outside_recorded_windows")],
              "disjoint_existing_archive": independent}
    results = {name: compare_sides(rows, frozen["multipliers"], multipliers) for name, rows in scopes.items()}
    reference = replay["results"]["all"]["down/SHORT"]["policies"]["original_55_and_positive_expectancy"]["selected"]["verified"]
    original = results["top_sides_all"]["registered"]["down/SHORT"]["selected"]["verified"]
    if not all(np.isclose(reference[key], original[key], rtol=0., atol=1e-10) for key in ("n", "wins", "sum_net_pct")):
        raise ValueError("The registered rule must reproduce its exact accepted positions before recalibration")
    write_json(OUT, {**costs, "observed_at_kst": kst_now().isoformat(), "original_model_revision": frozen["metadata"]["revision"],
                     "payoff_archive_sources": references, "top_sides_replay_sha256": sha256(replay_bytes).hexdigest(),
                     "correction_fit": fit, "ratios": multiplier_info, "results": results,
                     "protocol": ("Measure gain and loss correction on 2025 outcomes at the unadjusted 55 score using the payout model "
                                  "frozen before 2025. Apply the correction to the pre-2026 frozen payout model without fitting on 2026. "
                                  "Compare gain-only and both size corrections to the registered model at identical fixed four-hour "
                                  "returns and costs. The separate historical archive excludes overlapping top-side clocks.")})
    for scope, variants in results.items():
        print(scope, {name: tuple(values["down/SHORT"]["selected"]["verified"][key] for key in ("n", "wins", "mean_net_pct"))
                      for name, values in variants.items()}, flush=True)


if __name__ == "__main__":
    run()
