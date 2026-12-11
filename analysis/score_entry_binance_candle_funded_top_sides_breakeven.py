"""Test per-position break-even probabilities using the frozen paper payoff model."""
import argparse
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_btc_payoff_paper as paper
import score_entry_binance_candle_funded_combination_causal as causal
import score_entry_binance_candle_funded_top_sides as top
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


MODEL, STUDY = paper.model, top.STUDY
OUT = top.OUT.with_stem("score_entry_binance_candle_funded_top_sides_breakeven")
KEYS = ["signal_at", "contract", "verdict"]
STRESS_QUANTILE = .90


def inputs(source, published):
    original = joblib.load(top.pairs.paper.PLAN)
    metadata = original["metadata"]
    frozen = paper.load(metadata)
    if (source["status"] != "settled" or source["revision"] != metadata["revision"]
            or STUDY.proof_hash(source["sealed_arms"]) != source["seal_sha256"]
            or frozen["metadata"]["btc_payoff_sha256"] != sha256(published).hexdigest()
            or any(source[key] != metadata[key] for key in (*paper.COSTS, "score_floor"))):
        raise ValueError("The break-even test must reuse the registered coefficients and the fully funded sealed clock set")
    for side, records in source["settled_arms"].items():
        if [{field: row[field] for field in top.FIELDS} for row in records] != source["sealed_arms"][side]:
            raise ValueError("Earlier top candidates and their quotes cannot change")
    tape = STUDY.CALIBRATION.history.intervals(pd.DataFrame([row for rows in source["settled_arms"].values() for row in rows]))
    if (tape.duplicated(KEYS).any() or not np.allclose(
            tape.net_pct, tape.long_net_pct.where(tape.verdict.eq("LONG"), tape.short_net_pct), rtol=0., atol=1e-10)):
        raise ValueError("Each original candidate needs one exact funded price on its original side")
    return tape, original, frozen


def stress_factors(raw, cutoff):
    report = json.loads(raw)
    pairs = pd.DataFrame(report["predictions_at_or_above_55"][MODEL.BIAS_ADJUSTED])
    paid = pairs.loc[pairs.signal_at.ge(MODEL.ORIGIN.BEFORE_2025.isoformat()) & pairs.complete_at.lt(cutoff)
                     & pairs.net_pct.lt(0.) & pairs.expected_loss.gt(0.)]
    differences = paid.assign(actual_over_predicted=-paid.net_pct / paid.expected_loss)
    factors = causal.prior_context_quantiles(differences, "actual_over_predicted", STRESS_QUANTILE)
    return {key: max(1., row["cutoff"]) for key, row in factors.items()}, {
        "losses": len(differences), "latest_2025_exit_kst": differences.complete_at.max()}


def original_features(tape, base):
    candidate = tape[[*top.CLOCK, "contract", "ticker", "cohort", "verdict"]]
    window = STUDY.FRESH.score_features(candidate, candidate.iloc[:0], supplemental=MODEL.payoff.tails,
                                        include_turnover=True)
    inputs = window.assign(origin=STUDY.ORIGIN.LIQUID, long_net=np.nan, short_net=np.nan)
    with threadpool_limits(limits=1):
        probability = STUDY.fixed_calibration(STUDY.PAYOFF.predict_bands(base["payoff"], inputs), base["calibration"])
    on_sealed_side = probability.p_calibrated_long.where(inputs.verdict.eq("LONG"), probability.p_calibrated_short)
    probability = probability.assign(verdict=inputs.verdict, probability=on_sealed_side)
    reference = tape.set_index(KEYS).reindex(pd.MultiIndex.from_frame(probability[KEYS]))
    fields = ["probability", "p_calibrated_long", "p_calibrated_short"]
    if not np.allclose(reference[fields], probability[fields], rtol=0., atol=1e-10):
        raise ValueError("The original direction scores must reproduce before estimating the size of gains and losses")
    return probability


def forecasts(tape, base, frozen, stress):
    covered, _ = MODEL.btc.attach(original_features(tape, base))
    with threadpool_limits(limits=1):
        scores = pd.concat([MODEL.predict(rows, frozen["probability"], frozen["sizes"])[MODEL.SIZE_CONTROL]
                            for _, rows in covered.groupby("verdict")], ignore_index=True)
    keys = list(scores[["market_regime", "verdict"]].itertuples(index=False, name=None))
    sizes = {name: scores[f"expected_{name}"] * [frozen["multipliers"][f"{state}/{side}/{name}"] for state, side in keys]
             for name in ("gain", "loss")}
    loss, gain = sizes["loss"], sizes["gain"]
    stress_loss = loss * [stress[key] for key in keys]
    estimated = scores[KEYS].assign(btc_probability=scores.probability, expected_gain=gain, expected_loss=loss,
                                  break_even=loss / (gain + loss), stress_break_even=stress_loss / (gain + stress_loss))
    if (not np.isfinite(estimated[["expected_gain", "expected_loss", "break_even", "stress_break_even"]]).all(axis=None)
            or not (estimated.expected_gain.gt(0.) & estimated.expected_loss.gt(0.)).all()):
        raise ValueError("Each forecast must estimate a finite gain and loss before comparing it to the signal score")
    paid = tape.merge(estimated, on=KEYS, how="left", validate="one_to_one")
    paid["original_expected_net_pct"] = paid.probability * paid.expected_gain - (1. - paid.probability) * paid.expected_loss
    return paid


def evaluation(rows):
    known = rows.loc[rows.break_even.notna()].copy()
    baseline = known.loc[known.probability.ge(TARGET)]
    btc = known.loc[known.btc_probability.ge(TARGET)]
    variants = {
        "original_55_and_positive_expectancy": (baseline, baseline.probability.gt(baseline.break_even)),
        "original_55_and_positive_stressed_expectancy": (baseline, baseline.probability.gt(baseline.stress_break_even)),
        "btc_55": (known, known.btc_probability.ge(TARGET)),
        "btc_55_and_positive_expectancy": (btc, btc.btc_probability.gt(btc.break_even)),
    }
    results = {}
    for name, (pool, mask) in variants.items():
        chosen = pool.loc[mask]
        reference = MODEL.payoff.liquidity.original_at_selected_counts(pool, chosen)
        score = "btc_probability" if name.startswith("btc_") else "probability"
        results[name] = {**MODEL.payoff.liquidity.contrast(chosen, reference),
                         "passes_55_profit_and_omissions": STUDY.frontier.robust_at_cost(chosen),
                         "score_order": score_win_order(chosen, score, ("block_start", "cohort"))}
    return {"all_at_55": STUDY.AUDIT.quality(rows.loc[rows.probability.ge(TARGET)]),
            "covered_at_55": STUDY.AUDIT.quality(baseline),
            "break_even_head_above_55": int(baseline.break_even.gt(TARGET).sum()),
            "mean_break_even_pct": float(baseline.break_even.mean() * 100.) if len(baseline) else None,
            "policies": results}


def verify_disjoint_archive(report, source, frozen):
    earlier, costs, references, _, _ = MODEL.inputs()
    if any(costs[key] != frozen["metadata"][key] for key in paper.COSTS):
        raise ValueError("The previous funded archive uses different execution costs")
    blocked = STUDY.CALIBRATION.history.intervals(pd.DataFrame(source["reserved_clocks"]))[["timestamp", "complete_at"]]
    down = earlier.loc[earlier.signal_at.ge(MODEL.ORIGIN.BEFORE_2026) & earlier.origin.eq(MODEL.ORIGIN.LIQUID)
                       & earlier.market_regime.eq("down") & earlier.verdict.eq("SHORT") & earlier.p_calibrated_short.ge(TARGET)]
    separate = top.balanced.without_overlap(down, blocked)
    with threadpool_limits(limits=1):
        forecast = MODEL.predict(separate, frozen["probability"], frozen["sizes"])[MODEL.SIZE_CONTROL]
    gain = forecast.expected_gain * frozen["multipliers"]["down/SHORT/gain"]
    loss = forecast.expected_loss * frozen["multipliers"]["down/SHORT/loss"]
    ready = forecast.assign(probability=forecast.p_calibrated_short, break_even=loss / (gain + loss))
    selected = ready.loc[ready.probability.gt(ready.break_even)]
    liability = MODEL.payoff.liquidity
    measured = liability.contrast(selected, liability.original_at_selected_counts(ready, selected))
    return {**report, "disjoint_historical_archive": {"sources": references, "original_55": STUDY.AUDIT.quality(ready),
                                                     "positive_expectancy": measured,
                                                     "passes_55_profit_and_omissions": STUDY.frontier.robust_at_cost(selected)}}


def run():
    raw, raw_model = (path.read_bytes() for path in (top.OUT, MODEL.OUT))
    source = json.loads(raw)
    tape, base, frozen = inputs(source, raw_model)
    stress, evidence = stress_factors(raw_model, frozen["metadata"]["trained_before_kst"])
    paid = forecasts(tape, base, frozen, stress)
    results = {}
    for cohort in ["all", *sorted(set(paid.cohort))]:
        rows = paid if cohort == "all" else paid.loc[paid.cohort.eq(cohort)]
        results[cohort] = {f"{state}/{side}": evaluation(rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side)])
                           for state in STUDY.CALIBRATION.STATES for side in top.sides.SIDES}
    fields = [*top.FIELDS, "net_pct", "btc_probability", "expected_gain", "expected_loss", "break_even",
              "stress_break_even", "original_expected_net_pct"]
    write_json(OUT, {**{key: source[key] for key in (*paper.COSTS, "revision", "score_floor")},
                     "observed_at_kst": kst_now().isoformat(), "top_sides_sha256": sha256(raw).hexdigest(),
                     "magnitude_model": frozen["metadata"], "stress_quantile": STRESS_QUANTILE,
                     "stress_calibration": evidence, "stressed_loss_multiplier": {"/".join(key): value for key, value in stress.items()},
                     "results": results, "dated_forecasts": STUDY.settlement.records(paid, fields),
                     "protocol": ("Compare the existing 55 floor with requiring the registered pre-entry estimated break-even "
                                  "probability to be below the signal probability. Implied break-even equals estimated loss "
                                  "divided by estimated gain plus loss. Stress losses with earlier out-of-time 2025 loss "
                                  "errors before testing. Keep sealed sides, exact paid costs and four-hour returns.")})
    print(f"Computed pre-entry gain, loss and break-even estimates for {paid.break_even.notna().sum()}/{len(paid)} candidates", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-disjoint-archive", action="store_true", help="Test the frozen rule on the disjoint, previously priced archive")
    if parser.parse_args().check_disjoint_archive:
        raw, model_raw = (path.read_bytes() for path in (top.OUT, MODEL.OUT))
        source = json.loads(raw)
        _, _, frozen = inputs(source, model_raw)
        report = json.loads(OUT.read_bytes())
        if report["top_sides_sha256"] != sha256(raw).hexdigest() or report["magnitude_model"] != frozen["metadata"]:
            raise ValueError("The supplemental comparison needs the original frozen break-even report")
        write_json(OUT, verify_disjoint_archive(report, source, frozen))
    else:
        run()
