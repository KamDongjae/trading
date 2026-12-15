"""Forecast continuous exact four-hour payouts and calibrate them on earlier residuals."""

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_exit_paper as paper
import score_entry_binance_candle_funded_expanded_score_blend as blend
import score_entry_binance_candle_funded_proposal_label_training as source
import score_entry_binance_candle_funded_volatility_score as volatility
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now
from simulation_review import write_json


SCORE, REPLAY = source.score, source.REPLAY
OUT = source.OUT.with_stem("score_entry_binance_candle_funded_exact_residual_score")
METHODS = ("original", "registered_labels", "constant_pooled", "volatility_pooled", "volatility_by_regime", "frozen_location_by_regime")


def paid_edge(rows, costs):
    multiplier = (1. + costs["slippage_per_side"]) / (1. - costs["slippage_per_side"])
    long_same_notional = rows.long_net * multiplier
    combined_loss = -(long_same_notional + rows.short_net)
    if not np.isfinite(combined_loss).all() or not combined_loss.gt(0.).all():
        raise ValueError("Combined paid positions must have positive round-trip costs on the same entry notional")
    edge = (long_same_notional - rows.short_net) / combined_loss
    if not edge.gt(1.).equals(rows.long_net.gt(0.)) or not edge.lt(-1.).equals(rows.short_net.gt(0.)):
        raise ValueError("The paid edge must reproduce both profitable directions at the break-even boundaries")
    return edge


def scale(rows, costs, normalized):
    if not normalized:
        return np.ones(len(rows))
    slip, fee = costs["slippage_per_side"], costs["fee_per_side"]
    flat_cost = 100. * ((1. + fee) * (1. + slip) / (1. - slip) - (1. - fee))
    result = (2. * rows.sd24).clip(lower=volatility.MIN_RETURN_SCALE).to_numpy() / flat_cost
    if not np.isfinite(result).all():
        raise ValueError("Volatility must come from known, closed hourly prices")
    return result


def fit(rows, costs):
    edge = paid_edge(rows, costs)
    weights = weighted_windows(rows)
    features = rows[SCORE.expansion.FEATURES]
    trained = {}
    with threadpool_limits(limits=1):
        for method, normalized in (("constant", False), ("volatility", True)):
            model = make_pipeline(StandardScaler(), HuberRegressor(alpha=.18, max_iter=300, tol=1e-6))
            model.fit(features, edge / scale(rows, costs, normalized), huberregressor__sample_weight=weights)
            trained[method] = model
    return trained


def residuals(earlier, models, costs):
    signed = paid_edge(earlier, costs)
    return {method: earlier.assign(residual=signed / scale(earlier, costs, method == "volatility")
                                  - model.predict(earlier[SCORE.expansion.FEATURES])) for method, model in models.items()}


def probability(rows, model, reference, costs, *, normalized, by_regime):
    location = model.predict(rows[SCORE.expansion.FEATURES])
    boundary = 1. / scale(rows, costs, normalized)
    long_limit, short_limit = boundary - location, -boundary - location
    up, down = volatility.tails(volatility.empirical_cdf(reference), long_limit, short_limit)
    if by_regime:
        for state in SCORE.STATES:
            past = reference.loc[reference.market_regime.eq(state)]
            mask = rows.market_regime.eq(state).to_numpy()
            if not past.empty and mask.any():
                local_up, local_down = volatility.tails(volatility.empirical_cdf(past), long_limit[mask], short_limit[mask])
                n = past.signal_at.nunique()
                share = n / (n + volatility.CADENCE_SHRINKAGE)
                up[mask] = (1. - share) * up[mask] + share * local_up
                down[mask] = (1. - share) * down[mask] + share * local_down
    if not np.isfinite(up + down).all() or (up + down > 1. + 1e-12).any():
        raise ValueError("The common paid edge must have one coherent three-outcome forecast")
    return SCORE.AUDIT.revised(rows, np.column_stack([np.maximum(1. - up - down, 0.), up, down]))


def forecasts(held, fitted, frozen, history, registered, costs):
    with threadpool_limits(limits=1):
        heads = registered.predict_proba(held[SCORE.expansion.FEATURES])
        return {"original": held, "registered_labels": SCORE.AUDIT.revised(held, heads),
                "constant_pooled": probability(held, fitted["constant"], history["constant"], costs, normalized=False, by_regime=False),
                "volatility_pooled": probability(held, fitted["volatility"], history["volatility"], costs, normalized=True, by_regime=False),
                "volatility_by_regime": probability(held, fitted["volatility"], history["volatility"], costs, normalized=True, by_regime=True),
                "frozen_location_by_regime": probability(held, frozen["volatility"], history["volatility"], costs, normalized=True, by_regime=True)}


def earlier_scores(calibration, reference, frozen, classifier, costs):
    forecasts_by_month, chronology = [], {}
    for month, batch in calibration.groupby("block_start"):
        eligible = (reference["constant"].complete_at + REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(month)
        prior = {name: rows.loc[eligible] for name, rows in reference.items()}
        known = prior["constant"]
        if known.signal_at.nunique() >= MIN_CALIBRATION:
            forecasts_by_month.append(forecasts(batch, frozen, frozen, prior, classifier, costs))
            chronology[month.isoformat()] = {"scored": len(batch), "prior_residual_clocks": known.signal_at.nunique(),
                                             "latest_residual_exit_kst": known.complete_at.max().isoformat()}
    if not forecasts_by_month:
        raise ValueError("Earlier rule selection needs distinct monthly predictions and older residuals")
    return {name: pd.concat([month[name] for month in forecasts_by_month]) for name in METHODS}, chronology


def run():
    costs, sources, published, original, pool = SCORE.study_data()
    early, calibration, test, _ = SCORE.chronological_sets(original, pool)
    extra, coverage, refs = source.proposal_labels(pool, costs)
    train = pd.concat([pool, extra], ignore_index=True)
    earlier = train.loc[(train.complete_at + REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(REPLAY.BEFORE_2025)]
    error_rows = train.loc[train.signal_at.ge(REPLAY.BEFORE_2025)]
    timing = {"location_before_2025": SCORE.fit_receipt(earlier, REPLAY.BEFORE_2025),
              "location_before_2026": SCORE.fit_receipt(train, REPLAY.BEFORE_2026),
              "residuals_2025": SCORE.fit_receipt(error_rows, REPLAY.BEFORE_2026)}
    frozen = fit(earlier, costs)
    errors = residuals(error_rows, frozen, costs)
    initial = SCORE.expansion.fit_label_model(early, "funded_label")
    scored_2025, months = earlier_scores(calibration, errors, frozen, initial, costs)
    rules = REPLAY.choose_rules(scored_2025)
    _, parent, _ = SCORE.expansion.TOP.pairs.inputs(SCORE.expansion.TOP.pairs.paper.PLAN)
    locked = paper.load(parent["metadata"])
    if locked is None or locked["metadata"]["expanded_training_sha256"] != sources["expanded_training_sha256"]:
        raise ValueError("Use the registered exact-label score for the baseline")
    gaps, gap_sha = blend.newly_priced(parent, locked)
    held = pd.concat([test, gaps], ignore_index=True).sort_values("timestamp")
    if held.timestamp.shift(-1).lt(held.complete_at).any() or held.signal_at.lt(REPLAY.BEFORE_2026).any():
        raise ValueError("Every held 2026 window must be disjoint and later than both fitting stages")
    projected = forecasts(held, fit(train, costs), frozen, errors, locked["model"], costs)
    results = {scope: source.evaluate(rows, {name: values.loc[rows.index] for name, values in projected.items()}, rules,
                                     published["heldout_results"].get(scope), baseline_method="registered_labels")
               for scope, rows in held.groupby("scope")}
    if set(results) != {"disjoint_archive", "top_sides", "unrecorded_disagreements"}:
        raise ValueError("Preserve all three paid evaluation calendars")

    def passed(result, name):
        selected = result["earlier_selected"] if name == "earlier_selected" else result["fixed"][name]
        return selected["passes_score_win_and_profit"]

    methods = (*METHODS, "earlier_selected")
    all_gates = [name for name in methods if all(passed(result, name) for result in results.values())]
    regimes = {state: [name for name in methods if all(passed(item["by_regime"][state], name) for item in results.values())]
               for state in SCORE.STATES}
    write_json(OUT, {**costs, "status": "settled", "observed_at_kst": kst_now().isoformat(),
                     "sources": {**sources, **refs, "new_disagreements_sha256": gap_sha}, "fit": timing,
                     "proposal_coverage": coverage, "monthly_2025_predictions": months, "prior_rules": rules,
                     "heldout_results": results, "passes_all_samples": all_gates, "passes_all_samples_by_regime": regimes,
                     "protocol": "Convert both actual paid sides to the same entry notional. A signed paid edge over positive one "
                                 "or under negative one exactly represents a profitable long or short, including the original fee, "
                                 "slippage and funding. Estimate location on exact outcomes with a robust regression. Convert 2025 "
                                 "out-of-time errors into a pooled or regime-shrunk win probability, with constant or closed-hour "
                                 "volatility scaling. Certify cuts using earlier monthly scores and keep 2026 separate."})
    print("Exact continuous payout approaches passing held verification", all_gates, regimes, flush=True)


if __name__ == "__main__":
    run()
