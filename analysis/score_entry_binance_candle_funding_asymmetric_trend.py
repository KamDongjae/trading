"""Test independent long and short coefficients on closed-hour Binance context."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_direct_outcomes as direct
import score_entry_binance_candle_funding_severe_risk as risk
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


PLAN = direct.PLAN
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_asymmetric_trend.json")
BASE_FIELDS = tuple(dict.fromkeys((*direct.DIRECTION, *direct.MOVEMENT)))
HOUR_FIELDS = ("hourly_relative_4h", "hourly_relative_24h", "hourly_efficiency_24h", "hourly_range_position_24h",
               "hourly_range_compression", "hourly_log_turnover_24h")
MODES = ("separate_baseline", "separate_hourly", "separate_hourly_by_regime")


def closed_returns(close):
    values = {}
    for hours in (4, 24):
        complete = close.notna().rolling(hours + 1).sum().eq(hours + 1)
        values[hours] = (100 * close.pct_change(hours, fill_method=None)).where(complete)
    return pd.DataFrame(values)


def market_returns(latest_year):
    archive = PLAN.TWO.movement.archive
    bars = pd.concat([archive.history(year, "BTC")[["close", "volume"]] for year in (2023, latest_year)])
    hourly = bars.loc[~bars.index.duplicated(keep="last")].sort_index().asfreq("1h")
    close = hourly.close.where(hourly.close.gt(0.) & hourly.volume.gt(0.))
    return closed_returns(close)


def closed_features(bars, rows, market):
    hourly = bars.asfreq("1h")
    valid = hourly.close.gt(0.) & hourly.volume.gt(0.) & hourly.high.ge(hourly.close) & hourly.low.le(hourly.close) & hourly.low.gt(0.)
    close = hourly.close.where(valid)
    high = hourly.high.where(valid)
    low = hourly.low.where(valid)
    asset = closed_returns(close)
    log_move = np.log(close).diff()
    travel = log_move.abs().rolling(24).sum()
    efficiency = log_move.rolling(24).sum().div(travel.where(travel.gt(0.))).clip(-1, 1)
    low_24, high_24 = low.rolling(24).min(), high.rolling(24).max()
    spread = (high_24 - low_24).replace(0., np.nan)
    position = (2 * (close - low_24) / spread - 1).clip(-1, 1)
    compression = (high.rolling(4).max() - low.rolling(4).min()) / spread
    turnover = np.log1p((hourly.volume * close).rolling(24).median())
    relative = asset - market.reindex(asset.index)
    features = pd.DataFrame({"hourly_relative_4h": relative[4], "hourly_relative_24h": relative[24],
                             "hourly_efficiency_24h": efficiency, "hourly_range_position_24h": position,
                             "hourly_range_compression": compression, "hourly_log_turnover_24h": turnover})
    matched = features.reindex(rows.signal_at - pd.Timedelta(hours=1)).set_axis(rows.index)
    matched["hourly_relative_4h"] = (matched.hourly_relative_4h / rows.atr_pct).clip(-2, 2)
    matched["hourly_relative_24h"] = (matched.hourly_relative_24h / (4 * rows.atr_pct)).clip(-2, 2)
    matched["hourly_log_turnover_24h"] = ((matched.hourly_log_turnover_24h - 12.) / 4.).clip(-2, 2)
    return matched


def design(rows, fields):
    result = np.column_stack([np.ones(len(rows)), rows[list(fields)].fillna(0.).to_numpy()])
    if not np.isfinite(result).all():
        raise ValueError("Prior-only feature encoding must produce finite values")
    return result


def logits(matrix, offset, params):
    adjusted = matrix @ params.reshape(2, matrix.shape[1]).T
    return offset + np.column_stack([adjusted, np.zeros(len(matrix))])


def fit(train, fields, prior):
    weights = weighted_windows(train).to_numpy()
    mass = float(weights.sum())
    counts = train.outcome.value_counts().reindex(range(len(direct.CLASSES)), fill_value=0)
    evidence = {"earlier_proposals": len(train), "effective_windows": mass,
                "observed_outcomes": {key: int(value) for key, value in zip(direct.CLASSES, counts, strict=True)}}
    if mass < MIN_CALIBRATION or counts.min() < 2:
        return prior, {**evidence, "fitted": False}
    matrix, offset = design(train, fields), direct.prior_logits(train, True)
    labels = np.eye(len(direct.CLASSES))[train.outcome.to_numpy(dtype=int)]

    def objective(params):
        value = logits(matrix, offset, params)
        diff = params - prior
        loss = np.dot(weights, logsumexp(value, axis=1) - (labels * value).sum(axis=1))
        residual = weights[:, None] * (softmax(value, axis=1) - labels)[:, :2]
        grad = (residual.T @ matrix).ravel()
        return float(loss + .5 * direct.PRIOR * (diff @ diff)), grad + direct.PRIOR * diff

    shape = len(direct.MONOTONE)
    free = [(None, None)] * (len(fields) - shape)
    bounds = ([(None, None), *[(0., None)] * shape, *free]
              + [(None, None), *[(None, 0.)] * shape, *free])
    result = minimize(objective, prior, method="L-BFGS-B", jac=True, bounds=bounds)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"The separate directional fit failed: {result.message}")
    return result.x, {**evidence, "fitted": True}


def apply(rows, fields, params):
    matrix, offset = design(rows, fields), direct.prior_logits(rows, True)
    scored = softmax(logits(matrix, offset, params), axis=1)
    if not np.isfinite(scored).all() or not np.allclose(scored.sum(axis=1), 1., atol=1e-12, rtol=0.):
        raise ValueError("The separate outcome probabilities must form a valid three-class distribution")
    return pd.DataFrame(scored, index=rows.index, columns=direct.CLASSES)


def walk_forward(ledger):
    book, receipts = [], []
    for month, rows in ledger.groupby("block_start", sort=True):
        known = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - direct.components.LOOKBACK)]
        models = {"separate_baseline": BASE_FIELDS, "separate_hourly": (*BASE_FIELDS, *HOUR_FIELDS)}
        notes, forecasts, common = {}, {}, {}
        for mode, fields in models.items():
            prior = np.zeros(2 * (len(fields) + 1))
            fitted, evidence = fit(known, fields, prior)
            common[mode], notes[mode] = fitted, evidence
            forecasts[mode] = apply(rows, fields, fitted) if evidence["fitted"] else rows[list(direct.CLASSES)]
        by_state, updates = [], {}
        fields = models["separate_hourly"]
        for state, group in rows.groupby("market_regime"):
            local, info = fit(known.loc[known.market_regime.eq(state)], fields, common["separate_hourly"])
            by_state.append(apply(group, fields, local) if info["fitted"] else forecasts["separate_hourly"].loc[group.index])
            updates[state] = info
        forecasts["separate_hourly_by_regime"] = pd.concat(by_state).loc[rows.index]
        columns = {f"{mode}_{label}": p[label] for mode, p in forecasts.items() for label in direct.CLASSES}
        book.append(rows.assign(**columns))
        latest = known.complete_at.max()
        receipts.append({"month_kst": month.isoformat(), "latest_known_settlement_kst": latest.isoformat() if pd.notna(latest) else None,
                         "global_fits": notes, "regime_fits": updates})
    return pd.concat(book), receipts


def main(proposal_cache, baseline_cache, expanded_cache):
    hashes, reference, baseline_scores, earlier_fits = direct.score_archive(proposal_cache, expanded_cache)
    direct_report = direct.OUTPUT.read_bytes()
    published = json.loads(direct_report)
    if published["references"] != hashes or published["fit_receipts"] != earlier_fits:
        raise ValueError("The previous direct models must reproduce the saved comparison before use as controls")
    original = joblib.load(baseline_cache)
    weekly = json.loads(direct.timing.OUTPUT.read_text(encoding="utf-8"))
    if any(source != hashes["funding_sha256"] for source in (original["source_sha256"], weekly["reference_sha256"])):
        raise ValueError("Both admission controls must match the same frozen funding forecasts")
    market = market_returns(int(baseline_scores.signal_at.dt.year.max()))
    observed = risk.contract_history(baseline_scores, readback=lambda bars, rows: closed_features(bars, rows, market),
                                     fields=HOUR_FIELDS, ranges=True)
    coverage = observed[list(HOUR_FIELDS)].notna().all(axis=1).groupby(observed.signal_at.dt.year).agg(["sum", "size"])
    with threadpool_limits(limits=2):
        scores, receipts = walk_forward(observed)
    results = {}
    for year, rows in scores.groupby(scores.signal_at.dt.year, sort=True):
        controls = published["results"][str(year)]
        forecasts = direct.compare(rows, original["forecasts"][year], weekly["results"][str(year)], reference[str(year)], year, modes=MODES)
        results[str(year)] = {**{key: controls[key] for key in ("existing", "direct_anchored")}, **forecasts}
        for name, data in forecasts.items():
            lp = data["sides"]["LONG"]; long = lp["only_side_55_with_wick"]["portfolio"]
            both = data["both_sides_55_and_wick"]["portfolio"]
            print(year, name, "long above 55", lp["55_before_wick"], "long after wick", long["n"], long["wins"],
                  round(long["sum_net_pct"], 2), "combined", both["n"], both["wins"], round(both["sum_net_pct"], 2), flush=True)
    monthly = direct.original_weekly(scores, weekly, modes=MODES)
    write_json(OUTPUT, {"references": {**hashes, "direct_report_sha256": sha256(direct_report).hexdigest()}, "fit_receipts": receipts,
                        "complete_hourly_features": {str(year): {"complete": int(x["sum"]), "total": int(x["size"])} for year, x in coverage.iterrows()},
                        "results": results, "original_calendar_adaptive_weekly": monthly, "win_floor": TARGET,
                        "entry_delay_minutes": PLAN.TWO.cohort.PRIMARY_DELAY, "hold_minutes": PLAN.TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": PLAN.funding.ARCHIVE.FEE, "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "protocol": ("Use the frozen three-outcome probabilities as offsets with independently fitted long and short coefficients. "
                                     "Fit on earlier settled observations only. Compare the same fields as the symmetric model and then add "
                                     "BTC-relative four- and twenty-four-hour changes, trend efficiency, range location, range compression and "
                                     "approximate quote turnover. All hourly inputs stop at the candle closed when the signal appeared. Missing "
                                     "features are set to neutral. Signed strength must increase or preserve its supported direction probability. "
                                     "Keep 55% entry, costs, the completed four-hour outcome, and one active position. Refit the weekly entry "
                                     "conditions using earlier settled model forecasts on the original calendar.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
