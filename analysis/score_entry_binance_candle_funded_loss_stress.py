"""Stress estimated loss sizes using pre-2026 errors and verify the fixed four-hour economics."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_combination_causal as causal
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


PAYOFF, TRANSFER, AUDIT = causal.PAYOFF, causal.TRANSFER, causal.AUDIT
LIQUIDITY = PAYOFF.liquidity
OUT = PAYOFF.OUT.with_stem("score_entry_binance_candle_funded_loss_stress")
MODE = "symmetric_volatility"
STRESS_QUANTILE = .90
SIZE_CAPS = (4., 6., 8., 10., 12.)
COST_KEYS = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")


def incoming():
    source = PAYOFF.OUT.read_bytes()
    sizing = json.loads(source)
    exact, costs, fingerprints = PAYOFF.joint.read_tapes()
    if (sizing["source_results_sha256"] != fingerprints or any(sizing[key] != value for key, value in costs.items())
            or sizing["exact_scored_clocks"] != len(exact)):
        raise ValueError("The stress analysis requires the same prior exact outcomes, model and fees")
    for row in sizing["chronology"][MODE]:
        last = row["last_settled_fit_kst"]
        if row["fit_before_kst"] > row["month_kst"] or (last and last >= row["fit_before_kst"]):
            raise ValueError("Estimated losses must precede every position's outcome")
    forecasts = pd.DataFrame(sizing["predictions_at_or_above_55"][MODE])
    forecasts["signal_at"] = pd.to_datetime(forecasts.signal_at, format="ISO8601")
    fields = ["signal_at", "contract", "cohort", "market_regime", "verdict"]
    truth = exact[fields + ["net_pct", "block_start", "timestamp", "complete_at"]]
    scores = forecasts.merge(truth, on=fields, how="left", suffixes=("", "_settled"), validate="one_to_one")
    if not np.allclose(scores.net_pct, scores.net_pct_settled, atol=1e-10, rtol=0.):
        raise ValueError("Measured losses must reconcile with the original four-hour settlement")
    raw_causal = causal.OUT.read_bytes()
    gate = json.loads(raw_causal)
    if gate["status"] != "settled" or any(gate[key] != costs[key] for key in COST_KEYS):
        raise ValueError("The entry-time comparison must use the same complete funded costs")
    for rule, arms in gate["settled_choices"].items():
        for side, prices in arms.items():
            registered = [{key: row[key] for key in causal.holdout.FIELDS} for row in prices]
            if registered != gate["sealed_choices"][rule][side]:
                raise ValueError("The recent stress sample must preserve its sealed trades")
    positive = PAYOFF.CALIBRATION.history.intervals(pd.DataFrame(gate["settled_choices"]["positive_expected_payoff"]["combined"]))
    positive["expected_gain"] = (positive.payoff_estimate + (1. - positive.probability) * positive.expected_loss) / positive.probability
    positive["cohort"] = "independent_causal_gate"
    joined = pd.concat([scores, positive], ignore_index=True).sort_values("timestamp", ignore_index=True)
    if (joined.timestamp.shift(-1).lt(joined.complete_at).any() or joined.net_pct.isna().any()
            or not joined.probability.ge(TARGET).all()):
        raise ValueError("All tested stress windows must be disjoint, fully priced and above the original score floor")
    refs = {"forecast_sha256": sha256(source).hexdigest(), "prior_entry_gate_sha256": sha256(raw_causal).hexdigest()}
    return joined, costs, refs


def stress_calibration(tape):
    historic = tape.signal_at.ge(PAYOFF.ORIGIN.BEFORE_2025) & tape.complete_at.lt(PAYOFF.ORIGIN.BEFORE_2026)
    known = tape.loc[historic & tape.net_pct.lt(0.) & tape.expected_loss.gt(0.)]
    calibrated = known.assign(actual_over_expected=-known.net_pct / known.expected_loss)
    cuts = causal.prior_context_quantiles(calibrated, "actual_over_expected", STRESS_QUANTILE)
    for item in cuts.values():
        item["multiplier"] = max(1., item.pop("cutoff"))
    return calibrated, cuts


def forecast(tape, calibration):
    factor = [calibration[key]["multiplier"] for key in tape[["market_regime", "verdict"]].itertuples(index=False, name=None)]
    stressed = tape.expected_loss * factor
    return tape.assign(stress_loss=stressed, stress_payoff=tape.probability * tape.expected_gain - (1. - tape.probability) * stressed)


def compare(all_trades, selected):
    comparator = LIQUIDITY.original_at_selected_counts(all_trades, selected)
    return LIQUIDITY.contrast(selected, comparator)


def assess(book):
    available = book.loc[book.expected_loss.notna()]
    losing = available.loc[available.net_pct.lt(0.)]
    below_cap = available.expected_loss.le(8.)
    signature = {"unmodified": AUDIT.quality(book), "diagnostic_losing_clocks": len(losing),
                 "losses_above_expected": int((-losing.net_pct > losing.expected_loss).sum()),
                 "losses_above_stressed": int((-losing.net_pct > losing.stress_loss).sum()),
                 "admissions": {"original_positive_payoff": compare(book, available.loc[available.payoff_estimate.gt(0.)]),
                                "expected_loss_no_more_than_8_pct": compare(book, available.loc[below_cap]),
                                "positive_payoff_and_loss_cap": compare(book, available.loc[available.payoff_estimate.gt(0.) & below_cap]),
                                "positive_stress_payoff": compare(book, available.loc[available.stress_payoff.gt(0.)]),
                                "stress_loss_no_more_than_8_pct": compare(book, available.loc[available.stress_loss.le(8.)])},
                 "unstressed_loss_cap_sensitivity": {str(cap): compare(book, available.loc[available.expected_loss.le(cap)]) for cap in SIZE_CAPS}}
    return signature


def run():
    tape, settings, references = incoming()
    prior, weights = stress_calibration(tape)
    test = forecast(tape.loc[tape.signal_at.ge(PAYOFF.ORIGIN.BEFORE_2026)], weights)
    frontier = PAYOFF.joint.transfer.frontier
    scopes = {"independent_2026": test.cohort.isin(frontier.INDEPENDENT),
              "separate_2026": test.cohort.eq(PAYOFF.CALIBRATION.TRANSFER),
              "independent_quote_extension_2026": test.cohort.str.startswith("new_quote_"),
              "independent_causal_gate_2026": test.cohort.eq("independent_causal_gate")}
    scopes["combined_independent_2026"] = scopes["independent_2026"] | scopes["independent_quote_extension_2026"] | scopes["independent_causal_gate_2026"]
    output = {}
    for name, mask in scopes.items():
        rows = test.loc[mask]
        evidence = assess(rows)
        output[name] = {"all": evidence, "by_regime": {state: assess(rows.loc[rows.market_regime.eq(state)])
                                                           for state in PAYOFF.CALIBRATION.STATES}}
        print(name, {policy: (result["selected"]["verified"]["n"], result["selected"]["verified"]["wins"], round(result["delta_net_pct"], 3),
                              result["severe_losses_avoided"]) for policy, result in evidence["admissions"].items()}, flush=True)
    fields = ["signal_at", "contract", "cohort", "market_regime", "verdict", "probability", "net_pct",
              "expected_gain", "expected_loss", "payoff_estimate", "stress_loss", "stress_payoff"]
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "sources": references, "score_floor": TARGET,
                     "calibration_before_kst": PAYOFF.ORIGIN.BEFORE_2026.isoformat(), "quantile": STRESS_QUANTILE,
                     "calibration_loss_clocks": len(prior), "last_calibration_exit_kst": prior.complete_at.max().isoformat(),
                     "multipliers": {f"{state}/{side}": value for (state, side), value in weights.items()}, "results": output,
                     "scored_trades": TRANSFER.settlement.records(test, fields),
                     "protocol": ("Calibrate a one-sided adverse amount from the 90th percentile of the ratio between exact 2025 "
                                  "losses and their earlier estimated conditional losing amounts. Shrink across other regimes within the "
                                  "same direction. Compare absolute conditional-loss ceilings and stressed expectancy at the existing "
                                  "55-point threshold, retaining the same original costs and equal context counts in held 2026 samples. "
                                  "The stress amount is conditional on losing; it is neither a realized stop nor a position-size change.")})


if __name__ == "__main__":
    run()
