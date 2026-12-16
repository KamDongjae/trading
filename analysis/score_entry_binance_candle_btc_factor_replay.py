"""Test a BTC-market and coin-specific decomposition on exact four-hour entries."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_btc_residual as residual
import score_entry_binance_candle_horizon_direction_replay as horizon
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


BASE, REF, STUDY, cross = horizon.BASE, horizon.REF, horizon.STUDY, horizon.cross
context, paired, timing = horizon.context, horizon.paired, horizon.timing
OUT = cross.OUT.with_stem("score_entry_binance_candle_btc_factor_replay")
VALIDATE_ERRORS_FROM = pd.Timestamp("2024-10-01")
MARKET_FIELDS = (*cross.MARKET, "btc_r4", "btc_r24", "btc_scale")
ASSET_FIELDS = (*cross.FEATURES, "btc_beta", "observed_beta")
ARMS = ("registered_direction", "direct_return", "btc_and_coin_return")


def return_model(*, market=False):
    return HistGradientBoostingRegressor(max_iter=65, max_leaf_nodes=15, min_samples_leaf=40 if market else 125,
                                         l2_regularization=10., early_stopping=False, random_state=41)


def features(book):
    bitcoin = cross.dense.market.bars(REF.CATALOG.with_name("binance_BTC_1h.csv"))
    closed_btc = residual.close_returns(bitcoin)
    btc_scale = (2. * cross.dense.asset_features(bitcoin).sd24).clip(lower=.25).shift(freq=pd.Timedelta(hours=1))
    valid_closes = bitcoin.close.rolling(4).count().shift(-3).eq(4)
    market_curve = 100. * np.log(bitcoin.close.shift(-3).div(bitcoin.open)).where(valid_closes)

    def supplemental(bars):
        beta = residual.residual_features(residual.close_returns(bars), closed_btc).btc_beta
        # The common reader advances everything by one hour to when that bar is closed.
        return cross.measurements(bars).join(beta.shift(freq=-residual.HOUR))

    training, validation, parent_revision = horizon.historical_panel(book, supplemental=supplemental, extra_fields=("btc_beta",), warmup_days=16)

    def scales(rows):
        return rows.assign(observed_beta=rows.btc_beta.notna(), btc_beta=rows.btc_beta.fillna(0.),
                           btc_scale=rows.signal_at.map(btc_scale), asset_scale=(2. * rows.sd24).clip(lower=.25))

    training = scales(training).assign(asset_return=100. * np.log(training.proxy_price_ratio),
                                       btc_return=training.signal_at.map(market_curve))
    training = training.dropna(subset=["asset_return", "btc_return", "btc_scale"])
    validation = scales(validation)
    if validation[["btc_scale", "asset_scale"]].isna().any(axis=None):
        raise ValueError("Each matched candidate requires contemporaneous hourly BTC and contract volatility")
    return training, validation, parent_revision


def fit_models(training):
    fit = training.loc[training.complete_at.lt(VALIDATE_ERRORS_FROM)]
    errors = training.loc[training.signal_at.ge(VALIDATE_ERRORS_FROM)].copy()
    if fit.empty or errors.empty or not errors.complete_at.lt(cross.VALIDATION).all():
        raise ValueError("Estimate four-hour return distributions on an earlier fit and a disjoint late-2024 error sample")
    market = fit.drop_duplicates("signal_at")
    magnitude = (fit.asset_return / fit.asset_scale).clip(-10., 10.)
    coin = ((fit.asset_return - fit.btc_beta * fit.btc_return) / fit.asset_scale).clip(-10., 10.)
    weights = 1. / fit.groupby("signal_at").contract.transform("size")
    btc = return_model(market=True).fit(market[list(MARKET_FIELDS)], (market.btc_return / market.btc_scale).clip(-10., 10.))
    direct = return_model().fit(fit[list(ASSET_FIELDS)], magnitude, sample_weight=weights / weights.mean())
    specific = return_model().fit(fit[list(ASSET_FIELDS)], coin, sample_weight=weights / weights.mean())
    expected_btc = btc_forecast(btc, errors)
    forecast = errors[list(ASSET_FIELDS)]
    error_weights = 1. / errors.groupby("signal_at").contract.transform("size")
    # The BTC error and specific error describe the same historical clock.
    # Keep their dependence when summing a possible market and asset move.
    residuals = errors.assign(weight=error_weights,
        btc_error=errors.btc_return.div(errors.btc_scale) - expected_btc,
        direct_error=errors.asset_return.div(errors.asset_scale) - direct.predict(forecast),
        coin_error=(errors.asset_return - errors.btc_beta * errors.btc_return).div(errors.asset_scale) - specific.predict(forecast))
    training_proof = {"fit_windows": len(fit), "fit_btc_clocks": len(market), "error_windows": len(errors), "error_clocks": errors.signal_at.nunique(),
                      "fit_last_completed_kst": fit.complete_at.max().isoformat(), "error_first_signal_kst": errors.signal_at.min().isoformat(),
                      "error_last_completed_kst": errors.complete_at.max().isoformat(), "fit_windows_with_observed_beta": int(fit.observed_beta.sum())}
    return (btc, direct, specific), residuals, training_proof


def btc_forecast(model, rows):
    clocks = rows.drop_duplicates("signal_at")
    forecasts = pd.Series(model.predict(clocks[list(MARKET_FIELDS)]), index=clocks.signal_at)
    return rows.signal_at.map(forecasts)


def direction_distribution(models, errors, offered):
    btc, direct, specific = models
    signals = offered[list(ASSET_FIELDS)]
    market_mean = btc_forecast(btc, offered).mul(offered.btc_scale).to_numpy()
    direct_mean = direct.predict(signals)
    coin_mean = specific.predict(signals)
    scale = offered.asset_scale.to_numpy()
    market_weight = (offered.btc_beta * offered.btc_scale / offered.asset_scale).to_numpy()
    market_center = (offered.btc_beta.to_numpy() * market_mean / scale)
    error_btc = errors.btc_error.to_numpy()
    error_coin = errors.coin_error.to_numpy()
    error_direct = errors.direct_error.to_numpy()
    states = errors.market_regime.to_numpy()
    weights = errors.weight.to_numpy()
    p_direct, p_split = [], []
    for start in range(0, len(offered), 24):
        key = slice(start, start + 24)
        supporting = np.where(offered.market_regime.to_numpy()[key, None] == states, 1., .25) * weights
        direct_moves = direct_mean[key, None] + error_direct
        split_moves = (coin_mean[key, None] + market_center[key, None]) + error_coin + market_weight[key, None] * error_btc
        denominator = supporting.sum(axis=1) + 1.
        for moves, result in ((direct_moves, p_direct), (split_moves, p_split)):
            up = ((moves > 0.) * supporting).sum(axis=1)
            result.extend((up + .5) / denominator)
    return offered.assign(btc_expected_move=market_mean, asset_expected_move=direct_mean * scale,
                          coin_expected_move=coin_mean * scale, direct_up_nonflat=p_direct, split_up_nonflat=p_split)


def calibration(book, forecasts):
    book = book.join(forecasts[["btc_expected_move", "asset_expected_move", "coin_expected_move", "direct_up_nonflat", "split_up_nonflat",
                                "btc_beta", "observed_beta"]], validate="one_to_one")
    movement = book.price_up_probability + book.price_down_probability
    labels = {"registered_direction": book.price_up_probability.div(movement),
              "direct_return": book.direct_up_nonflat, "btc_and_coin_return": book.split_up_nonflat}
    scorecards = {}
    for name, up in labels.items():
        current = book.assign(original_up_nonflat=up, original_flat=(1. - movement).clip(0., 1.))
        earlier = current.loc[current.complete_at.add(STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START)]
        test = current.loc[current.signal_at.ge(REF.START)]
        fit = paired.fit(earlier, "hourly")
        scorecards[name] = paired.score(test, fit, "hourly")
    return scorecards, book


def btc_check(book):
    clocks = book.drop_duplicates("signal_at").assign(contract="BTCUSDT", ticker="BTC").reset_index(drop=True)
    paths, coverage = timing.quote_paths(clocks, observed=pd.Timestamp(kst_now()))
    actual = {index: float(100. * np.log(tape[timing.BASE + timing.HOLD - 1, 1] / tape[timing.BASE, 0])) for index, tape in paths.items()
              if tape[timing.BASE, 2] > 0. and tape[timing.BASE + timing.HOLD - 1, 2] > 0.}
    observed = clocks.assign(actual_btc_move=clocks.index.map(actual))
    statistics = {}
    for name, rows in observed.groupby("cohort"):
        paid = rows.dropna(subset=["actual_btc_move"])
        correct = np.sign(paid.actual_btc_move).eq(np.sign(paid.btc_expected_move))
        statistics[name] = {"reserved_clocks": len(rows), "verified_4h_btc_moves": len(paid), "btc_direction_hits": int(correct.sum()),
                            "direction_accuracy_pct": float(100. * correct.mean()) if len(paid) else None}
    return statistics, coverage


def compare_split(scorecards):
    old, revised = (scorecards[name] for name in ("direct_return", "btc_and_coin_return"))
    if not old[REF.KEYS].equals(revised[REF.KEYS]):
        raise ValueError("Compare both forecasts on the same paid contracts")
    paired_rows = revised.assign(incumbent_side=old.verdict, incumbent_net=old.net_pct, incumbent_price_hit=old.direction_hit)
    output = {}
    for cohort, rows in paired_rows.groupby("cohort"):
        delta = rows.net_pct - rows.incumbent_net
        output[cohort] = {**paired.position_summary(rows),
                          "without_largest_improvement_pct_points": float(delta.sum() - max(0., delta.max())),
                          "older_known_beta": int(rows.observed_beta.sum())}
    return output


def match_entry_counts(scorecards):
    def leaders(rows):
        ranked = rows.sort_values(["probability", "signal_at", "contract"], ascending=[False, True, True])
        return ranked.drop_duplicates(["signal_at", "verdict"])

    direct = leaders(scorecards["direct_return"])
    split = leaders(scorecards["btc_and_coin_return"])
    results = {}
    for cohort, trial in split.groupby("cohort"):
        original = direct.loc[direct.cohort.eq(cohort)]
        results[cohort] = {side: context.nomination.compare_admitted_counts(trial.loc[trial.verdict.eq(side)],
                                                                          original.loc[original.verdict.eq(side)])
                           for side in cross.SIDES}
    return results


def main():
    old, costs, hashes = context.archivable_inputs()
    training, offered, revision = features(old)
    print("Comparable frozen four-hour candidates", len(offered), "closed training records", len(training), flush=True)
    with threadpool_limits(limits=2):
        models, errors, settled_fit = fit_models(training)
        forecasts = direction_distribution(models, errors, offered)
        scorecards, market_book = calibration(old, forecasts)
    btc, btc_coverage = btc_check(market_book)
    methods = {name: {cohort: paired.summarize(rows) for cohort, rows in tape.groupby("cohort")} for name, tape in scorecards.items()}
    fields = [*cross.FIELDS, "incumbent_side", "prefill_price_up", "prefill_price_down", "signed_strength"]
    proof = {"training": {**settled_fit, "parent_revision": revision, "calibration_paid_end_kst": (
                old.loc[old.signal_at.lt(REF.START), "complete_at"].max() + STUDY.AUDIT.SETTLEMENT_LAG).isoformat()},
             "unadjusted_predictions": cross.RECORD(forecasts, [*REF.KEYS, "btc_expected_move", "asset_expected_move", "coin_expected_move",
                 "btc_beta", "observed_beta", "direct_up_nonflat", "split_up_nonflat"]),
             "funded_4h_forecasts": {name: cross.RECORD(rows, fields) for name, rows in scorecards.items()}}
    comparisons = compare_split(scorecards)
    write_json(OUT, {**costs, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
                     "proof": proof, "proof_sha256": STUDY.proof_hash(proof), "btc_exact_price_direction": btc,
                     "btc_minute_quote_coverage": btc_coverage, "model_at_55": methods, "same_contract_split_vs_direct": comparisons,
                     "same_55_entry_counts_split_vs_direct": match_entry_counts(scorecards),
                     "scope": "Train forecasts on early 2024 closed-hour returns and learn paired price errors from October through December 2024. "
                              "Use earlier closed BTC exposure for the coin and model its own movement separately. Combine the BTC and coin forecasts "
                              "with earlier paired errors; later realized BTC is used only to review forecast accuracy. Fit both funded cost heads on "
                              "earlier 2025 exact settlements. All 2026 trades use the original four-hour timing and costs."})
    print("Exact BTC direction", btc, flush=True)
    for cohort, row in comparisons.items():
        print(cohort, "direction change", row["more_correct_directions"], "net delta", row["net_delta_pct_points"],
              "without largest gain", row["without_largest_improvement_pct_points"], flush=True)


if __name__ == "__main__":
    main()
