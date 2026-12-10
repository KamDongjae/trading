"""Compare monotone monthly calibrations of frozen Binance funding probabilities."""
import argparse
from hashlib import sha256
import json
from math import nextafter
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_funding_paper_plan as plan
import score_entry_binance_candle_paper_audit as audit
import score_entry_binance_candle_probability_readback as calibration
from score_entry_net_policy_audit import TARGET, observed_target
from simulation_review import write_json


OUTPUT = plan.blend.OUTPUT.with_name("score_entry_binance_candle_funding_probability_calibration.json")
EXECUTION = plan.pair.EXECUTION
METHODS = calibration.CALIBRATORS
BANDS = [0., .35, .45, TARGET, .65, .75, nextafter(1., 2.)]


def verify_order(scored):
    keys = ["block_start", "market_regime", "verdict"]
    ordered = scored.sort_values([*keys, "raw"])
    changes = ordered.groupby(keys)[["pooled", "by_context"]].diff()
    reversals = changes.lt(-1e-12).sum()
    if reversals.any():
        raise ValueError("Monthly calibration reversed signal-score order within a regime and side")
    return {method: int(count) for method, count in reversals.items()}


def reliability(scored):
    settled = EXECUTION.DISJOINT(scored)
    cells = {f"{state}/{side}": settled.loc[settled.market_regime.eq(state) & settled.verdict.eq(side)]
             for state in audit.REGIMES for side in audit.SIDES}
    return {"same_four_hour_slots": {method: calibration.accuracy(settled, method) for method in METHODS},
            "by_regime_and_side": {key: {method: calibration.accuracy(rows, method) for method in METHODS}
                                   for key, rows in cells.items()},
            "score_bands": {method: {str(interval): calibration.accuracy(rows, method) for interval, rows in
                                     settled.groupby(pd.cut(settled[method], BANDS, right=False, include_lowest=True), observed=False)}
                            for method in METHODS}}


def compare(ledger, reference, year):
    start = pd.Timestamp(year, 1, 1)
    source = ledger.assign(settled_at=ledger.complete_at)
    scored, receipts = calibration.monthly_scores(source, start, "probability")
    if len(scored) != reference["clocks"] or scored.signal_at.max().isoformat() != reference["latest_signal_kst"]:
        raise ValueError(f"{year}: calibration clocks differ from the published funding scores")
    order = verify_order(scored)
    wick = reference["frozen_wick"]
    fixed = plan.ranges.apply(scored, wick)
    monthly, _ = plan.pooled.pooled_monthly(source, scored)
    policies = {"raw_55_and_wick": fixed, "raw_monthly_rules": monthly,
                "raw_55": scored.loc[scored.raw.ge(TARGET)]}
    for method in ("pooled", "by_context"):
        adjusted = scored.assign(probability=scored[method])
        policies[f"{method}_55"] = adjusted.loc[adjusted.probability.ge(TARGET)]
        policies[f"{method}_55_and_wick"] = plan.ranges.apply(adjusted, wick)
    policies["raw_and_context_55_and_wick"] = fixed.loc[fixed.by_context.ge(TARGET)]
    controls = {"raw_55": "fixed_55", "raw_55_and_wick": "fixed_55_and_wick", "raw_monthly_rules": "monthly_regime_evidence"}
    results = {}
    for name, rows in policies.items():
        if rows.probability.lt(TARGET).any():
            raise ValueError(f"{year}: a calibrated arm admitted a probability below 55%")
        values = plan.pair.policy_summary(rows)
        if name in controls:
            expected = reference["models"]["monthly_regime_blend"]["policies"][controls[name]]["one_position"]
            if values["one_position"] != expected:
                raise ValueError(f"{year}: {name} did not reproduce the original policy")
        fills = EXECUTION.DISJOINT(rows)
        results[name] = {**values, "admitted_below_original_raw_55": observed_target(fills.loc[fills.raw.lt(TARGET), "net_pct"])}
    known = reliability(scored)
    return {"same_candidate_clocks": len(scored), "latest_signal_kst": scored.signal_at.max().isoformat(),
            "within_regime_direction_order_reversals": order, "policies": results,
            "reliability": known, "monthly_parameters": receipts}


def main(cache):
    archived = plan.blend.OUTPUT.read_bytes()
    reference = json.loads(archived)["results"]
    source_sha = sha256(archived).hexdigest()
    saved = joblib.load(cache)
    if saved["source_sha256"] != source_sha:
        raise ValueError("The frozen chronological scores do not match the published funding experiment")
    results = {}
    for year, rows in sorted(saved["forecasts"].items()):
        result = compare(rows, reference[str(year)], year)
        results[str(year)] = result
        print(year, {name: (arm["one_position"]["n"], arm["one_position"]["wins"], round(arm["one_position"]["sum_net_pct"], 2))
                     for name, arm in result["policies"].items()}, flush=True)
    write_json(OUTPUT, {"funding_reference_sha256": source_sha, "results": results, "minimum_probability": TARGET,
                        "fee_per_side": plan.funding.ARCHIVE.FEE, "slippage_per_side": plan.funding.ARCHIVE.SLIP,
                        "entry_delay_minutes": plan.TWO.cohort.PRIMARY_DELAY, "hold_minutes": plan.TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("At each monthly boundary fit increasing logistic calibration on the prior twelve months of "
                                     "completed 4-hour outcomes. Compare a shared adjustment and a partially pooled regime-direction "
                                     "adjustment at the same 55% probability floor. Keep every instrument choice, side, cost, minute "
                                     "quote and modeled holding period. Reproduce the three published uncalibrated policies and report "
                                     "reliability on identical one-position clocks. Report calibrator-only admissions below the "
                                     "original raw 55% threshold separately.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    main(parser.parse_args().baseline_cache)
