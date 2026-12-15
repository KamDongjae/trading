"""Test whether price, open interest and crowded positioning identify funded Binance tail losses."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import score_entry_binance_candle_funded_downside_rank as downside
import score_entry_binance_candle_funded_session_admission as admission
import score_entry_binance_candle_funding_positioning as positioning
import score_entry_binance_marginal_minute as minute
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, HOLDOUT, MODEL = downside.AUDIT, admission.HOLDOUT, downside.MODEL
OUT = downside.OUT.with_stem("score_entry_binance_candle_funded_positioning_tail")
FIRST = admission.FIRST_TEST
TRAIN = "prior_high_score"
NATIVE = "high_score_2026"
TRANSFER = "balanced_holdout_2026"
SESSION_TRANSFER = "seasonal_transfer_2026"
PRICE_FIELDS = ("adverse_price", "adverse_order_flow")
OI_FIELDS = (*PRICE_FIELDS, "opposed_oi_contraction", "opposed_crowded_expansion")
BUILD_FIELDS = (*OI_FIELDS, "relative_oi_build")
BUILD_LIMIT_PCT = 10.


def source_books(args, observed):
    raw, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    high = AUDIT.execute(raw.loc[raw.probability.ge(TARGET)], "probability").dropna(subset=["net_pct"])
    high = high.loc[high.signal_at.ge(pd.Timestamp("2025-01-01"))]
    original = json.loads(downside.published.OUT.read_bytes())
    published = original["results"]["funded_archive_annual"]["2026"]["portfolios"]["fixed_55"]["portfolio"]
    measured = AUDIT.quality(high.loc[high.signal_at.ge(FIRST)])["verified"]
    if refs != original["references"] or not all(np.isclose(measured[k], published[k], atol=1e-10, rtol=0)
                                                for k in ("n", "wins", "sum_net_pct")):
        raise ValueError("The original 2026 high-score entries must reproduce before any positioning model is evaluated")
    transfer, proof = admission.quote_veto_holdout(refs, observed, args.expanded_cache, args.holdout_receipts)
    seasonal, season_sources, season_refs = admission.read_books()
    if refs != season_refs:
        raise ValueError("The seasonal transfer does not match the frozen funded price archive")
    seasonal = seasonal.loc[seasonal.signal_at.ge(FIRST)]
    fields = ["signal_at", "timestamp", "complete_at", "block_start", "contract", "market_regime", "verdict", "probability", "net_pct"]
    rows = pd.concat([high[fields].assign(cohort=np.where(high.signal_at.lt(FIRST), TRAIN, NATIVE)),
                      transfer[fields].assign(cohort=TRANSFER), seasonal[fields].assign(cohort=SESSION_TRANSFER)], ignore_index=True)
    rows = rows.sort_values("signal_at").reset_index(drop=True)
    catalog = json.loads((admission.ROTATION.ARCHIVE.ROOT / "history_binance/_symbols.json").read_text(encoding="utf-8-sig"))
    ticker = rows.contract.map({contract: entry["coin"] for contract, entry in catalog.items()})
    if ticker.isna().any():
        raise ValueError("A settled contract is missing from the archived ticker map")
    if rows.signal_at.diff().dropna().lt(admission.ROTATION.HOLD).any():
        raise ValueError("The priced transfer and high-score contracts overlap")
    return rows.assign(ticker=ticker), refs, proof, season_sources


def quote_window(rows, observed):
    query = rows[["contract", "ticker", "signal_at"]].copy()
    query["timestamp"] = query.signal_at - positioning.LOOKBACK - positioning.LAGS[-1] - positioning.STEP - pd.Timedelta(minutes=1)
    query["complete_at"] = query.signal_at - positioning.LAGS[0] - positioning.STEP
    both = pd.concat([query, query.assign(contract=positioning.BTC, ticker="BTC")], ignore_index=True).drop_duplicates()
    mapped, quotes, _, proof = minute.load_quote_windows(both, observed=observed)
    if not mapped.contract.equals(both.contract):
        raise ValueError("The minute price calendar changed a frozen USD-M ticker")
    return quotes, proof


def closed_return(quotes, contract, labels):
    minutes = labels[[0, -1]] + minute.KST - pd.Timedelta(minutes=1)
    values = []
    for stamp in minutes:
        key = (contract, (stamp - minute.KST).date().isoformat())
        tape = quotes.get(key)
        if tape is None or stamp not in tape.index:
            return np.nan
        candle = tape.loc[stamp]
        if not np.isfinite(candle.close) or candle.close <= 0 or not np.isfinite(candle.volume) or candle.volume <= 0:
            return np.nan
        values.append(candle.close)
    return 100. * np.log(values[1] / values[0])


def measured(rows, oi_tapes, quotes, lag):
    tape = positioning.features(rows, oi_tapes, lag)
    readings = []
    for row in tape.itertuples():
        labels = positioning.labels(row.signal_at, lag)
        asset = closed_return(quotes, row.contract, labels)
        bitcoin = closed_return(quotes, positioning.BTC, labels)
        adverse = (bitcoin - asset) * (1. if row.verdict == "LONG" else -1.)
        readings.append(adverse)
    adverse = pd.Series(readings, index=tape.index).clip(lower=0., upper=8.) / 2.
    flow = (-tape.signed_flow / .25).clip(0., 4.)
    contraction = (-tape.oi_above_btc / 3.).clip(0., 4.)
    crowded = (tape.signed_top_position / .25).clip(0., 4.)
    expansion = (tape.oi_above_btc / 3.).clip(0., 4.)
    return tape.assign(adverse_price=adverse, adverse_order_flow=flow, opposed_oi_contraction=adverse * contraction,
                       opposed_crowded_expansion=adverse * expansion * crowded, relative_oi_build=expansion)


def matrix(rows, fields, base):
    intercepts = pd.DataFrame({"intercept": 1., "prior_logit": logit(base), "short": rows.verdict.eq("SHORT").astype(float),
                               **{state: rows.market_regime.eq(state).astype(float) for state in MODEL.REGIMES}}, index=rows.index)
    return intercepts.join(rows[list(fields)])


def rolling(tape, *, feature_sets=None, evaluation_start=FIRST):
    source = tape.loc[tape.cohort.isin([TRAIN, NATIVE])]
    if feature_sets is None:
        feature_sets = {"price_only": PRICE_FIELDS, "price_and_oi": OI_FIELDS, "price_oi_and_build": BUILD_FIELDS}
    scores, receipts = [], []
    for month, future in tape.groupby("block_start"):
        if evaluation_start is not None and month < evaluation_start:
            continue
        prior = admission.in_scope(source, month)
        losses = prior.loc[prior.net_pct.le(0)].assign(severe=lambda rows: rows.net_pct.le(downside.LOSS))
        base = (losses.severe.sum() + .5) / (len(losses) + 1.)
        forecasts, fits = {}, {}
        for key, fields in feature_sets.items():
            def design(rows, head, context):
                return matrix(rows, fields, base)

            if losses.empty:
                fit = {"fit": "prior_no_calibration", "latest_exit_kst": None}
            else:
                terms, fit = MODEL.fit(losses, "severe", False, design_fn=design, nonnegative_fields=fields)
            conditional = base if fit["fit"] == "prior_no_calibration" else expit(design(future, "severe", False).to_numpy() @ terms)
            forecasts[key] = (1. - future.probability) * conditional
            fits[key] = fit
        scores.append(future.assign(**{f"tail_{key}": values for key, values in forecasts.items()}))
        receipts.append({"month_kst": month.isoformat(), "prior_positions": len(prior), "prior_severe": int(losses.severe.sum()),
                         "latest_prior_exit_kst": prior.complete_at.max().isoformat() if len(prior) else None, "fits": fits})
    return pd.concat(scores).sort_index(), receipts


def report_group(rows):
    deep = rows.net_pct.le(downside.LOSS)
    outcomes = {}
    for model in ("price_only", "price_and_oi", "price_oi_and_build"):
        probability = rows[f"tail_{model}"]
        choices = downside.frozen_allocation(rows.assign(low_tail_probability=-probability, net_score=rows.probability - 2. * probability))
        outcomes[model] = {"predicted_large_losses": float(probability.sum()), "brier": float((probability - deep).pow(2).mean()),
                           "risk_ranking": score_win_order(rows.assign(net_pct=np.where(deep, -1., 1.), low_risk=-probability),
                                                          "low_risk", tuple(downside.KEYS)), "same_count": choices}
    cases = rows.loc[deep, ["signal_at", "contract", "market_regime", "verdict", "net_pct", "oi_above_btc", "signed_top_position",
                          *BUILD_FIELDS, "tail_price_only", "tail_price_and_oi", "tail_price_oi_and_build"]]
    cases = cases.assign(signal_at=cases.signal_at.map(pd.Timestamp.isoformat))
    hot = rows.oi_above_btc.ge(BUILD_LIMIT_PCT)
    veto = downside.same_count_report(rows, rows.loc[~hot])
    return {"verified_positions": len(rows), "large_losses": int(deep.sum()), "severe_cases": cases.to_dict("records"),
            "alternatives": outcomes, "relative_oi_build_veto": {"exclude_at_or_above_pct": BUILD_LIMIT_PCT,
                       "excluded_positions": int(hot.sum()), "excluded_large_losses": int((hot & deep).sum()), "same_count": veto}}


def run(args):
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    rows, refs, baseline, season_sources = source_books(args, observed)
    archive, digest, failed = positioning.archived_metrics(rows, args.metrics_cache)
    quotes, quote_coverage = quote_window(rows, observed)
    measured_lags = {str(int(lag.total_seconds() / 60)): measured(rows, archive, quotes, lag) for lag in positioning.LAGS}
    complete = rows.index
    for tape in measured_lags.values():
        complete = complete.intersection(tape.index[tape.metrics_verified & np.isfinite(tape[list(BUILD_FIELDS)]).all(axis=1)])
    if complete.empty:
        raise ValueError("Neither delay has a common complete price and position calendar")
    result = {}
    for lag, tape in measured_lags.items():
        forecasts, specs = rolling(tape.loc[complete])
        result[lag] = {"fit_history": specs, "validation": {label: report_group(book) for label, book in forecasts.groupby("cohort")}}
    write_json(OUT, {"references": refs, "observed_at_kst": observed.isoformat(), "baseline_transfer_funding": baseline,
                     "seasonal_transfer_sources": season_sources,
                     "source_metrics_sha256": digest, "metric_errors": failed, "price_coverage": quote_coverage,
                     "offered_by_cohort": rows.cohort.value_counts().to_dict(), "matched_by_cohort": rows.loc[complete].cohort.value_counts().to_dict(),
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "minimum_win_rate": TARGET, "large_loss_at_or_below_pct": downside.LOSS, "results": result,
                     "protocol": ("Compare the identical committed contracts and actions under both publication lags. Test adverse "
                                  "moves accompanied by relative open-interest contraction or by expanding crowded exposure. "
                                  "Separate the expansion level from the adverse-price interaction and apply a fixed 10-percentage-point veto. "
                                  "Close each 4h feature interval before the metrics timestamp. Train risk only on earlier native "
                                  "high-score settlements. Keep both transfer calendars out of fitting. Compare at equal "
                                  "offline trade counts per month, regime and side; a better ranking alone does not authorize trading.")})
    print("Matched prices and positioning at both delays", len(complete), "of", len(rows), flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--metrics-cache", type=Path, required=True)
    parser.add_argument("--holdout-receipts", type=Path, required=True)
    run(parser.parse_args())
