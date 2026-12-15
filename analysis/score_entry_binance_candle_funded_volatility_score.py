"""Fit volatility-scaled four-hour returns and verify the resulting funded entry scores."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_frozen_payoff_transfer as transfer
import score_entry_binance_candle_funded_payoff_distribution as payoff
from score_entry_binance_candle_funded_score_order_gate import concordance
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, DENSE = payoff.AUDIT, payoff.dense
OUT = payoff.OUT.with_stem("score_entry_binance_candle_funded_volatility_score")
STATES = payoff.direction.STATES
BOUNDARY = payoff.direction.BOUNDARY
FEATURES = (*DENSE.FEATURES, *payoff.funded.LEVEL_FIELDS)
CADENCE_SHRINKAGE = 120
MIN_RETURN_SCALE = .25
COST_UP = 100 * np.log((1 + AUDIT.FEE) * (1 + AUDIT.SLIP) / ((1 - AUDIT.FEE) * (1 - AUDIT.SLIP)))


def add_context(rows, market):
    context = market[["market_state", *payoff.funded.LEVEL_FIELDS]]
    return rows.join(context, on="signal_at", validate="many_to_one").assign(
        return_scale=lambda current: 2. * current.sd24.clip(lower=MIN_RETURN_SCALE / 2.))


def weights(rows):
    per_clock = rows.groupby("signal_at").signal_at.transform("size")
    weight = 1. / per_clock.to_numpy()
    return weight / weight.mean()


def proxy_return(rows):
    # Invert the exact affine return applied by entry_returns to the long-side price ratio.
    ratio_after_slippage = (rows.proxy_long_net / 100 + 1 + AUDIT.FEE) / (1 - AUDIT.FEE)
    return 100. * np.log(ratio_after_slippage * (1 + AUDIT.SLIP) / (1 - AUDIT.SLIP))


def empirical_cdf(rows):
    ordered = rows.sort_values("residual")
    mass = np.r_[0., weights(ordered).cumsum()]
    return ordered.residual.to_numpy(), mass / mass[-1]


def tails(distribution, long_barrier, short_barrier):
    values, mass = distribution
    return 1. - mass[np.searchsorted(values, long_barrier, side="right")], mass[np.searchsorted(values, short_barrier)]


def fit_and_score(training, validation, offered, *, features=FEATURES):
    if training.empty or validation.empty or offered.empty:
        raise ValueError("Each fold needs separate return fitting, calibration and exact-price validation")
    model = HistGradientBoostingRegressor(max_iter=85, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=3.,
                                          early_stopping=False, random_state=24)
    scale = training.return_scale
    columns = list(features)
    model.fit(training[columns], (proxy_return(training) / scale).clip(-8, 8), sample_weight=weights(training))
    residual = proxy_return(validation) / validation.return_scale - model.predict(validation[columns])
    reference = validation.assign(residual=residual)
    estimate = pd.Series(model.predict(offered[columns]), index=offered.index)
    long_barrier = COST_UP / offered.return_scale - estimate
    short_barrier = -COST_UP / offered.return_scale - estimate
    pool_up, pool_down = tails(empirical_cdf(reference), long_barrier, short_barrier)
    local_up, local_down = pool_up.copy(), pool_down.copy()
    counts = {}
    for regime in STATES:
        by_regime = reference.loc[reference.market_state.eq(regime)]
        n = by_regime.signal_at.nunique()
        counts[regime] = n
        if n:
            match = offered.market_state.eq(regime).to_numpy()
            up, down = tails(empirical_cdf(by_regime), long_barrier[match], short_barrier[match])
            proportion = n / (n + CADENCE_SHRINKAGE)
            local_up[match] = (1. - proportion) * pool_up[match] + proportion * up
            local_down[match] = (1. - proportion) * pool_down[match] + proportion * down
    scored = {}
    for name, (up, down) in {"pooled_residuals": (pool_up, pool_down), "regime_residuals": (local_up, local_down)}.items():
        if (up + down > 1. + 1e-12).any():
            raise ValueError("Both sides cannot win on the same underlying cost-adjusted price path")
        long = up >= down
        scored[name] = offered.assign(signed_strength=estimate, p_long=up, p_short=down,
                                      probability=np.maximum(up, down), original_side=offered.verdict,
                                      verdict=np.where(long, "LONG", "SHORT"),
                                      net_pct=offered.long_net.where(long, offered.short_net))
    return scored, counts


def choose_cut(earlier, *, order_context=()):
    rank = concordance(earlier, order_context)
    if not rank["ordering_supported"]:
        return None
    eligible = []
    for cut in payoff.PRIOR_CUTS:
        selected = earlier.loc[earlier.probability.ge(cut)]
        if len(selected) < MIN_CALIBRATION:
            break
        test = payoff.direction.costs.robust(selected)
        if test["passed_55_and_profit"]:
            omit_best = AUDIT.quality(selected.drop(index=selected.net_pct.idxmax()))
            if AUDIT.qualifies(omit_best):
                worst = min(record["verified"]["sum_net_pct"] for record in test["omit_each_month"].values())
                eligible.append({"cut": cut, "n": len(selected), "worst_month_out_net_pct": worst,
                                 "score_order_pct": rank["score_order_pct"]})
    return max(eligible, default=None, key=lambda result: (result["worst_month_out_net_pct"], result["n"]))


def adaptive(scored, dates, *, freeze_at=None, training_cohorts=payoff.direction.TRAIN_COHORTS):
    calibrated = scored.loc[scored.cohort.isin(training_cohorts)]
    trace, applied = [], []
    for month, offers in dates.groupby("block_start", sort=True):
        boundary = month if freeze_at is None else freeze_at
        lookback = AUDIT.recent(calibrated, boundary).dropna(subset=["net_pct"])
        rules = {}
        for state in STATES:
            for side in ("LONG", "SHORT"):
                earlier = lookback.loc[lookback.verdict.eq(side)]
                regime = earlier.loc[earlier.market_regime.eq(state)]
                local = len(regime) >= MIN_CALIBRATION and regime.block_start.nunique() >= 3
                training = regime if local else earlier
                rule = choose_cut(training)
                rules[f"{state}/{side}"] = {"scope": "regime/side" if local else "side", "history_n": len(training), "rule": rule}
                if rule is not None:
                    selected = offers.loc[offers.market_regime.eq(state) & offers.verdict.eq(side) & offers.probability.ge(rule["cut"])]
                    applied.append(selected.assign(cut=rule["cut"]))
        latest = lookback.complete_at.max()
        trace.append({"month_kst": month.isoformat(), "latest_eligible_exit_kst": latest.isoformat() if pd.notna(latest) else None,
                      "decisions": rules})
    return (pd.concat(applied).sort_values("timestamp") if applied else dates.iloc[:0]), trace


def summary(rows):
    return {"result": payoff.direction.costs.robust(rows),
            "score_order": score_win_order(rows, "probability", ("block_start", "market_regime", "verdict")),
            "market_regimes": {regime: AUDIT.quality(rows.loc[rows.market_regime.eq(regime)]) for regime in STATES},
            "verification_brier": float(((rows.probability - rows.net_pct.gt(0)) ** 2).mean()) if len(rows) else None}


def validation(book, scored):
    future = scored.loc[scored.signal_at.ge(BOUNDARY)]
    calibrated = future.cohort.isin(payoff.direction.TRAIN_COHORTS)
    samples = {"historical_archive_2026": future.loc[calibrated],
               "independent_2026": future.loc[~calibrated & ~future.cohort.eq("prior_model_selected_transfer")],
               "prior_model_selected_transfer": future.loc[future.cohort.eq("prior_model_selected_transfer")]}
    predictions, decisions = adaptive(scored, future)
    checks = {}
    for label, rows in samples.items():
        original = book.set_index(["signal_at", "contract"]).reindex(pd.MultiIndex.from_frame(rows[["signal_at", "contract"]]))
        original = rows.assign(probability=original.probability.to_numpy(), verdict=original.verdict.to_numpy(), net_pct=original.net_pct.to_numpy())
        fixed = rows.loc[rows.probability.ge(TARGET)]
        new = predictions.loc[predictions.index.isin(rows.index)]
        checks[label] = {"original_on_identical_clocks": summary(original), "modeled_direction_every_clock": summary(rows),
                         "fixed_probability_55": summary(fixed), "prior_certified_adaptive": summary(new)}
    return checks, decisions


def evaluation_book(args):
    original, refs, archive_id, _ = payoff.independent_book(args)
    source = transfer.OUT.read_bytes()
    prior = json.loads(source)
    if prior["status"] != "settled" or prior["references"] != refs or prior["funding_coverage"]["exact_funding"] != len(prior["settled_orders"]):
        raise ValueError("The model-selected transfer requires a complete and matching archive")
    extra = pd.DataFrame(prior["settled_orders"]).rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    for key in ("signal_at", "timestamp", "complete_at", "block_start"):
        extra[key] = pd.to_datetime(extra[key], format="ISO8601")
    extra = extra.assign(cohort="prior_model_selected_transfer", probability=extra.confidence)
    book = pd.concat([original, extra[original.columns]], ignore_index=True).sort_values("timestamp", ignore_index=True)
    if book.timestamp.shift(-1).lt(book.complete_at).any():
        raise ValueError("Every evaluation position needs a separate four-hour holding window")
    return book, refs, archive_id, sha256(source).hexdigest()


def fold_inputs(hourly, boundary):
    cutoff = boundary - pd.DateOffset(months=3)
    training = hourly.loc[hourly.signal_at.ge(boundary - pd.DateOffset(years=1)) & hourly.complete_at.lt(cutoff)]
    calibration = hourly.loc[hourly.signal_at.ge(cutoff) & hourly.complete_at.lt(boundary)]
    return training, calibration


def run(args):
    book, refs, archive_id, transfer_digest = evaluation_book(args)
    market = payoff.funded.market_history(kst_now())
    hourly, exact = DENSE.closed_features(book)
    training, exact = add_context(hourly, market), add_context(exact, market)
    if len(book) != len(exact) or exact[["long_net", "short_net"]].isna().any(axis=None):
        raise ValueError("The scores must cover the whole exact-price evaluation book")
    output = {name: [] for name in ("pooled_residuals", "regime_residuals")}
    receipts = []
    with threadpool_limits(limits=2):
        for boundary, end in zip(DENSE.FOLDS, (*DENSE.FOLDS[1:], pd.Timestamp("2027-01-01")), strict=True):
            older, calibration = fold_inputs(training, boundary)
            test = exact.loc[exact.signal_at.ge(boundary) & exact.signal_at.lt(end)]
            rates, regime_count = fit_and_score(older, calibration, test)
            for model, rows in rates.items():
                output[model].append(rows)
            receipts.append({"test_from_kst": boundary.isoformat(), "trained": len(older), "calibrated": len(calibration),
                             "latest_training_exit": older.complete_at.max().isoformat(),
                             "latest_calibration_exit": calibration.complete_at.max().isoformat(),
                             "calibration_clocks_by_regime": regime_count, "scored_exact": len(test)})
            print("Frozen fold", boundary.date(), len(older), len(calibration), "exact tests", len(test), flush=True)
    reports, traces, predictions = {}, {}, {}
    for name, parts in output.items():
        rated = pd.concat(parts).sort_values("timestamp")
        reports[name], traces[name] = validation(book, rated)
        fields = ["signal_at", "contract", "market_regime", "market_state", "cohort", "verdict", "signed_strength",
                  "return_scale", "p_long", "p_short", "net_pct"]
        predictions[name] = rated[fields].assign(signal_at=rated.signal_at.map(pd.Timestamp.isoformat))
        predictions[name] = predictions[name].astype(object).where(predictions[name].notna(), None).to_dict("records")
    write_json(OUT, {"references": refs, "admission_report_sha256": archive_id, "transfer_receipt_sha256": transfer_digest,
                     "observed_at_kst": kst_now().isoformat(), "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "entry_delay_minutes": 5, "hold_minutes": 240, "realized_win_floor": TARGET,
                     "regime_calibration_prior_clocks": CADENCE_SHRINKAGE, "folds": receipts, "adaptive_decisions": traces,
                     "results": reports, "predictions": predictions,
                     "protocol": ("Train on volatility-scaled log returns from closed-hour history. Estimate both tails at the "
                                  "fee and slippage break-even barriers using a later, disjoint pre-test calibration window. Compare "
                                  "pooled and regime-calibrated residuals at identical actual funded settlement costs. Learn monthly "
                                  "admission only on prior settled archive positions, with order, profitability and omission gates. "
                                  "Separate clocks never calibrate the thresholds. The extra transfer set was selected by a prior model.")})


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", type=Path, required=True)
    run(parser.parse_args())
