"""Check whether a positive contribution from signal strength survives four holdouts."""
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_positive_strength.json")
STRENGTH = tuple(field for field, _ in strength.STRENGTH_PROBES)
MIN_LOG_ODDS_PER_SD = .05
COMPARISONS = {"tree_control": None, "nonnegative_logit": 0., "positive_strength_logit": MIN_LOG_ODDS_PER_SD}


class ConstrainedDirection:
    def __init__(self, minimum_slope):
        self.minimum_slope = minimum_slope

    def fit(self, data, outcome, sample_weight):
        self.transform = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True), StandardScaler())
        values = self.transform.fit_transform(data)
        design = np.column_stack((np.ones(len(values)), values))
        bounds = [(None, None)] * design.shape[1]
        for name in strength.ALL_CONSTRAINTS:
            bounds[data.columns.get_loc(name) + 1] = (self.minimum_slope if name in STRENGTH else 0., None)
        initial = np.array([lower if lower is not None else 0. for lower, _ in bounds])
        weights = sample_weight.to_numpy(dtype=float)
        weights = weights / weights.sum()
        target = outcome.to_numpy(dtype=float)
        ridge = 1. / (.12 * len(target))

        def objective(coefficients):
            logits = design @ coefficients
            penalized = coefficients.copy()
            penalized[0] = 0.
            loss = weights @ (np.logaddexp(0., logits) - target * logits) + .5 * ridge * (penalized @ penalized)
            gradient = design.T @ (weights * (expit(logits) - target)) + ridge * penalized
            return loss, gradient

        optimized = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 400})
        if not optimized.success or not np.isfinite(optimized.x).all():
            raise ValueError(f"The constrained direction fit did not converge: {optimized.message}")
        self.coefficients = optimized.x
        self.strength_coefficients = {name: float(self.coefficients[data.columns.get_loc(name) + 1]) for name in STRENGTH}
        return self

    def predict_proba(self, data):
        logits = self.coefficients[0] + self.transform.transform(data) @ self.coefficients[1:]
        native = expit(logits)
        return np.column_stack((1. - native, native))


def forecasts(ticker, clock, beginning, start, end, method):
    tape = ticker.loc[ticker.signal_at.ge(beginning) & ticker.signal_at.lt(end)]
    hours = clock.loc[clock.signal_at.ge(beginning) & clock.signal_at.lt(end)]
    slope = COMPARISONS[method]
    classifier = ConstrainedDirection(slope) if slope is not None else None
    scored, _, fit = pair.fit_and_score(tape, hours, start, strength_probes=strength.STRENGTH_PROBES,
                                        direction_model=classifier, **strength.MODELS["aligned_strength"])
    for field in fit["full_score_strength_probes"].values():
        if field["native_decreased"] or field["reverse_increased"]:
            raise ValueError("Signal strength can only favor its own direction")
        if method == "positive_strength_logit" and field["native_increased"] != field["tested_candidates"]:
            raise ValueError("The strictly positive direction score must respond to every eligible strength increase")
    if classifier is not None:
        fit["strength_coefficients_per_training_sd"] = classifier.strength_coefficients
    return guards.add_wick(pair.choose_action(scored, reverse=True)), {**fit, "forecast_from_kst": start.isoformat()}


def compare(ticker, clock, year, preceding):
    start = pd.Timestamp(year, 1, 1)
    jan, july, end = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6), start + pd.DateOffset(years=1)
    reports, scored = {}, {}
    for method in COMPARISONS:
        h2, prior_fit = forecasts(ticker, clock, jan, july, start, method)
        future, fit = forecasts(ticker, clock, jan, start, end, method)
        settled = h2.loc[h2.complete_at.lt(start)]
        prior = preceding[method].loc[preceding[method].signal_at.lt(settled.signal_at.min())] if method in preceding else settled.iloc[:0]
        ledger = pd.concat([prior, settled, future])
        if not ledger.index.is_unique:
            raise ValueError("Each policy needs one earlier forecast per ticker-pair clock")
        rolling, _ = pooled.pooled_monthly(ledger, future)
        fixed = future.loc[future.probability.ge(TARGET)]
        policies = {"fixed_55": fixed, "fixed_55_and_wick": ranges.apply(future, guards.wick_rule(settled)), "pooled_monthly": rolling}
        reports[method] = {"model_fit": {"earlier_h2": prior_fit, "holdout": fit},
                           "policies": {label: {**pair.policy_summary(rows), "risk": ranges.outcome(pair.EXECUTION.DISJOINT(rows))}
                                        for label, rows in policies.items()}}
        scored[method] = future
    control = scored["tree_control"]
    slots = pair.EXECUTION.DISJOINT(control).index
    for name, rows in scored.items():
        if not rows.index.equals(control.index):
            raise ValueError("Alternative directional scores must use the same quote clocks")
        trades = rows.loc[slots]
        reports[name]["same_slots"] = {**ranges.outcome(trades),
                                       "within_context_score_order": score_win_order(trades, "probability", strength.COMPARABLE)}
    return {"clocks": len(control), "same_slot_count": len(slots), "last_signal_kst": control.signal_at.max().isoformat(),
            "models": reports}, scored


def main():
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage, preceding = {}, {}, {}
    for source, args, years in sources:
        selected, _ = source(**args)
        quoted, coverage[source.__name__] = TWO.load_paths(selected, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(quoted)
        for year in years:
            result, preceding = compare(ticker, clock, year, preceding)
            results[str(year)] = result
            print(year, {m: {key: (p["risk"]["n"],p["risk"]["wins"],round(p["risk"]["sum_net_pct"],2))
                             for key,p in v["policies"].items()} for m,v in result["models"].items()}, flush=True)
    write_json(OUTPUT, {"stage": "strictly_positive_signal_strength_response", "results": results, "quote_sources": coverage,
                        "minimum_log_odds_slope_per_training_sd": MIN_LOG_ODDS_PER_SD,
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Keep the cost-sized move model and settled training windows identical. Replace the direction tree "
                                     "with logistic models whose probability is nondecreasing in directional evidence, and whose signal "
                                     "strength and model agreement also have a small fixed positive log-odds slope in the strict arm. "
                                     "Compare identical quote clocks, 55% admission, wick vetoes, and pooled monthly policies seeded by "
                                     "the same earlier dates and only settled predictions.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
