"""Validate monotone Binance win probabilities on matched, fully funded outcomes."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_market_transition as transition
import score_entry_binance_candle_funding_payoff_gate as payoff
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


AUDIT = payoff.audited
OUTPUT = payoff.OUTPUT.with_stem("score_entry_binance_candle_funding_monotone_calibration")
MODELS = ("side_and_regime", "side_regime_and_risk")
REGIMES = ("up", "down", "surge", "crash")
MIN_EFFECTIVE_WINDOWS = 24
MIN_BY_OUTCOME = 4
SLOPE_LIMITS = (.15, 2.5)
FIRST_TEST = pd.Timestamp("2025-01-01")
EPS = 1e-6
BOOTSTRAP_DRAWS = 2048


def design(rows, mode):
    short = rows.verdict.eq("SHORT").astype(float)
    if not (rows.verdict.isin(("SHORT", "LONG")).all() and rows.probability.between(0., 1.).all()):
        raise ValueError("Calibration requires valid frozen probabilities and known candidate directions")
    context = {state: rows.market_regime.eq(state).astype(float) for state in REGIMES}
    features = {"intercept": 1., "raw_log_odds": logit(rows.probability.clip(EPS, 1. - EPS)), "short": short, **context,
                **{f"short_{name}": short * indicator for name, indicator in context.items()}}
    if mode == "side_regime_and_risk":
        features.update(loss_to_gain=np.log(rows.prior_loss / rows.prior_gain).clip(-3., 3.),
                        adverse_prefill_atr=rows.adverse_prefill_atr.clip(-3., 3.).fillna(0.),
                        contract_reversal=rows.contract_reversal.astype(float),
                        missing_contract_history=(~rows.contract_phase_verified).astype(float))
    matrix = pd.DataFrame(features, index=rows.index)
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Invalid pre-entry inputs for funded calibration")
    return matrix


def fit(history, mode):
    matrix = design(history, mode)
    values = matrix.to_numpy(dtype=float)
    labels = history.net_pct.gt(0.).to_numpy(dtype=float)
    weights = weighted_windows(history).to_numpy(dtype=float)
    base = np.zeros(len(matrix.columns))
    base[1] = 1.
    ridge = np.full_like(base, 6.)
    ridge[:3] = (3., 8., 4.)
    receipt = {"exact_outcomes": len(history), "wins": int(labels.sum()), "effective_windows": float(weights.sum())}
    trained = weights.sum() >= MIN_EFFECTIVE_WINDOWS and min(labels.sum(), len(labels) - labels.sum()) >= MIN_BY_OUTCOME
    if not trained:
        return base, {**receipt, "fit": "frozen_raw", "raw_score_slope": 1.}

    def objective(coefficients):
        z = values @ coefficients
        change = coefficients - base
        loss = np.dot(weights, np.logaddexp(0., z) - labels * z) + .5 * np.dot(ridge, change * change)
        gradient = values.T @ (weights * (expit(z) - labels)) + ridge * change
        return float(loss), gradient

    bounds = [(None, None)] * len(base)
    bounds[1] = SLOPE_LIMITS
    model = minimize(objective, base, jac=True, bounds=bounds, method="L-BFGS-B")
    if not model.success or not np.isfinite(model.x).all():
        raise ValueError(f"Unable to fit a monotone funded win score: {model.message}")
    return model.x, {**receipt, "fit": "regularized_logistic", "raw_score_slope": float(model.x[1]),
                     "last_exit_kst": history.complete_at.max().isoformat(),
                     "coefficients": {key: float(value) for key, value in zip(matrix.columns, model.x, strict=True)}}


def constrain_competing_scores(rows, values):
    scored = pd.Series(values, index=rows.index)
    competitors = [rows.signal_at, rows.contract]
    if rows[["signal_at", "contract", "verdict"]].duplicated().any():
        raise ValueError("A contract cannot supply duplicate same-side scores at a single clock")
    total = scored.groupby(competitors, sort=False).transform("sum").clip(lower=1.)
    projected = scored / total
    if projected.groupby(competitors, sort=False).sum().gt(1. + EPS).any():
        raise ValueError("Opposite outcomes on the same instrument must conserve win probability")
    return projected, int(total.gt(1.).sum())


def forecast(panel, mode):
    parts, receipts = [], []
    for month, offered in panel.groupby("block_start", sort=True):
        prior = AUDIT.recent(panel, month).dropna(subset=["net_pct"])
        coefficients, receipt = fit(prior, mode)
        values = expit(design(offered, mode).to_numpy() @ coefficients)
        raised = offered.assign(probability=offered.probability.add(.01).clip(upper=1.))
        bumped = expit(design(raised, mode).to_numpy() @ coefficients)
        if (bumped < values - 1e-12).any():
            raise ValueError("Raising the raw score reduced a calibrated probability at the same inputs")
        probability, adjusted = constrain_competing_scores(offered, values)
        parts.append(offered.assign(calibrated=probability))
        receipts.append({"month_kst": month.isoformat(), "projected_same_instrument_scores": adjusted,
                         "monotonic_score_probes": len(offered), **receipt})
    return pd.concat(parts).sort_index(), receipts


def paired_brier(held):
    common = AUDIT.execute(held.dropna(subset=["net_pct", "calibrated"]), "probability")
    wins = common.net_pct.gt(0.)
    gains = (common.probability - wins) ** 2 - (common.calibrated - wins) ** 2
    blocks = gains.groupby(common.signal_at.dt.to_period("W-SUN")).agg(["sum", "size"])
    if len(blocks) < 3:
        return {"known_slots": len(common), "weekly_blocks": len(blocks), "raw_minus_calibrated_brier": None,
                "week_resampled_95_interval": None}
    sample = np.random.default_rng(104).integers(len(blocks), size=(BOOTSTRAP_DRAWS, len(blocks)))
    totals = blocks["sum"].to_numpy()[sample].sum(axis=1)
    denominators = blocks["size"].to_numpy()[sample].sum(axis=1)
    return {"known_slots": len(common), "weekly_blocks": len(blocks), "raw_minus_calibrated_brier": float(gains.mean()),
            "week_resampled_95_interval": [float(edge) for edge in np.quantile(totals / denominators, [.025, .975])]}


def yearly_results(scored, entries, weekly):
    result = {}
    for year, sample in scored.loc[scored.signal_at.ge(FIRST_TEST)].groupby(scored.signal_at.dt.year):
        baseline = sample.loc[sample.probability.ge(TARGET)]
        above = sample.loc[sample.calibrated.ge(TARGET)]
        payoff_positive = above.loc[payoff.expected_payoff(above.calibrated, above.prior_gain, above.prior_loss, 0.).gt(0.)]
        admitted = entries.loc[entries.signal_at.dt.year.eq(year)]
        baseline_book = AUDIT.execute(baseline, "probability")
        incumbent = weekly.loc[weekly.signal_at.dt.year.eq(year)]
        alternatives = {"estimated_55": above, "estimated_55_and_positive_payoff": payoff_positive, "validated_monthly_cut": admitted}
        score_context = ("block_start", "market_regime", "verdict")
        result[str(year)] = {"fixed_raw_55": AUDIT.quality(baseline_book),
                             "estimated_55": AUDIT.compare(above, "calibrated", baseline),
                             "estimated_55_and_positive_payoff": AUDIT.compare(payoff_positive, "calibrated", baseline),
                             "validated_monthly_cut": AUDIT.compare(admitted, "calibrated", baseline),
                             "on_identical_candidate_slots": AUDIT.direction_order(sample),
                             "paired_brier": paired_brier(sample),
                             "same_count_on_original_55_book": payoff.same_count(baseline_book, "calibrated"),
                             "score_order_by_regime_and_side": {f"{state}/{side}": {field: score_win_order(group, field, score_context)
                                                               for field in ("probability", "calibrated")}
                                                               for (state, side), group in sample.groupby(["market_regime", "verdict"])}}
        result[str(year)]["incremental_over_verified_weekly"] = {
            "baseline": AUDIT.quality(AUDIT.execute(incumbent, "probability")),
            "alternatives": {key: transition.assessment(incumbent, offers.loc[~offers.signal_at.isin(incumbent.signal_at)])
                             for key, offers in alternatives.items()}}
    return result


def main(args):
    ledger, refs, coverage = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    source = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    panel = payoff.add_features(ledger, args.expanded_cache, source)
    weekly, weekly_refs = transition.weekly_source(panel, refs)
    years = sorted({int(ledger.signal_at.dt.year.min()), int(ledger.signal_at.dt.year.max())})
    markets = {ticker: transition.hourly_archive(ticker, years) for ticker in transition.MARKETS}
    panel = transition.contract_context(transition.phases(panel, markets), years)
    comparable = {str(year): int(group.contract_phase_verified.sum()) for year, group in panel.groupby(panel.signal_at.dt.year)}
    print("Verified contract features", comparable, flush=True)
    results = {}
    for mode in MODELS:
        with threadpool_limits(limits=1):
            scored, model_history = forecast(panel, mode)
        admitted, threshold_history = AUDIT.walk(scored, holdout=FIRST_TEST)
        annual = yearly_results(scored, admitted, weekly)
        results[mode] = {"annual": annual, "monthly_fits": model_history, "monthly_thresholds": threshold_history}
        print(mode, {key: (value["verified"]["n"], value["verified"]["wins"], round(value["verified"]["sum_net_pct"], 2))
                     for key, value in annual["2026"].items() if "verified" in value}, flush=True)
    write_json(OUTPUT, {"references": {**refs, **weekly_refs}, "funding_coverage": coverage, "contract_history_coverage": comparable,
                        "holdout_starts_kst": FIRST_TEST.isoformat(), "minimum_raw_score_slope": SLOPE_LIMITS[0],
                        "maximum_raw_score_slope": SLOPE_LIMITS[1], "minimum_effective_windows": MIN_EFFECTIVE_WINDOWS,
                        "win_floor": TARGET, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5,
                        "hold_minutes": 240, "results": results,
                        "protocol": ("Recalibrate each month with exact net outcomes settled before the month. Anchor the parameters "
                                     "to the raw forecast and require a positive probability slope at fixed context. Preserve opposing "
                                     "win probability mass when both sides refer to the same instrument. Compare regime and side "
                                     "adjustments with a model that includes pre-entry risk. Report paired ranking and probability "
                                     "accuracy, weekly-resampled Brier differences, identical 4h booking logic, and gates fit on previous "
                                     "out-of-time scores only. Test incremental net returns against the verified weekly portfolio.")})


if __name__ == "__main__":
    main(AUDIT.arguments(__doc__, include_audit_only=False))
