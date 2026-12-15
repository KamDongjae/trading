"""Attribute large funded losses and test whether pre-entry premium changes identify them."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_downside_rank as downside
import score_entry_binance_candle_funded_online_sizing as book_source
import score_entry_binance_candle_funded_vwap_direction as direction
from score_entry_binance_funding_payments import epoch_ms
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


AUDIT = direction.AUDIT
OUT = downside.OUT.with_stem("score_entry_binance_candle_funded_premium_tail")
PREMIUM = "https://fapi.binance.com/fapi/v1/premiumIndexKlines"
INDEX = "https://fapi.binance.com/fapi/v1/indexPriceKlines"
MINUTE = pd.Timedelta(minutes=1)
LOOKBACK_MINUTES = 60
KNOWN_MINUTES = 4
LOSS = downside.LOSS
PREMIUM_FIELDS = ("adverse_premium", "adverse_repricing", "adverse_last_change", "absolute_premium_range")
RISK_MODES = {"historical_tail": (), "history_and_recent_premium": PREMIUM_FIELDS}
CAP_QUANTILES = (.70, .80, .90)


def candle_values(entries, start, end):
    expected = np.arange(epoch_ms(start), epoch_ms(end), 60_000)
    frame = np.asarray([entry[:7] for entry in entries], dtype=float)
    if (frame.shape != (len(expected), 7) or not np.isfinite(frame).all()
            or not np.array_equal(frame[:, 0], expected)
            or not np.array_equal(frame[:, 6], expected + 59_999)):
        raise ValueError("Public minute bars are missing or do not match the exact closed window")
    return frame[:, 1:5]


def read_window(endpoint, parameter, contract, start, end):
    params = {parameter: contract, "interval": "1m", "startTime": epoch_ms(start),
              "endTime": epoch_ms(end) - 1, "limit": int((end - start) // MINUTE)}
    for attempt in range(2):
        try:
            response = requests.get(endpoint, params=params, timeout=(4, 10))
            response.raise_for_status()
            return candle_values(response.json(), start, end)
        except requests.HTTPError as error:
            if attempt or error.response.status_code < 500:
                raise
        except (requests.Timeout, requests.ConnectionError, ValueError):
            if attempt:
                raise


def premium_values(candles):
    before, current = candles[:LOOKBACK_MINUTES], candles[LOOKBACK_MINUTES:]
    return {"level_bps": 10_000. * current[:, 3].mean(),
            "repricing_bps": 10_000. * (current[:, 3].mean() - np.median(before[:, 3])),
            "last_change_bps": 10_000. * (current[-1, 3] - before[-1, 3]),
            "range_bps": 10_000. * (np.quantile(before[:, 1], .95) - np.quantile(before[:, 2], .05))}


def attach_premium(book, cache):
    cached = json.loads(cache.read_bytes()) if cache.is_file() else {}
    jobs = {(row.contract, row.signal_at) for row in book.itertuples()}

    def get(job):
        contract, at = job
        key = f"{contract}/{at.isoformat()}"
        start, end = at - LOOKBACK_MINUTES * MINUTE, at + KNOWN_MINUTES * MINUTE
        try:
            entries = cached.get(key)
            if entries is not None:
                readings = np.asarray(entries, dtype=float)
                if readings.shape != (LOOKBACK_MINUTES + KNOWN_MINUTES, 4) or not np.isfinite(readings).all():
                    readings = read_window(PREMIUM, "symbol", contract, start, end)
            else:
                readings = read_window(PREMIUM, "symbol", contract, start, end)
            return key, readings, None
        except (requests.RequestException, ValueError) as error:
            return key, None, str(error)

    summary, errors = {}, []
    print("Checking official pre-entry premium bars for", len(jobs), "fixed funded contracts", flush=True)
    with ThreadPoolExecutor(max_workers=7) as pool:
        for i, (key, bars, error) in enumerate(pool.map(get, sorted(jobs)), 1):
            if bars is not None:
                cached[key] = bars.tolist()
                summary[key] = premium_values(bars)
            else:
                errors.append({"key": key, "error": error})
            if i % 100 == 0:
                print("Premium windows checked", i, "of", len(jobs), flush=True)
                write_json(cache, cached)
    write_json(cache, cached)
    keys = book.contract + "/" + book.signal_at.map(pd.Timestamp.isoformat)
    quotes = pd.DataFrame.from_dict(summary, orient="index").reindex(keys).set_axis(book.index)
    adverse = book.verdict.map({"LONG": -1., "SHORT": 1.})
    return book.join(quotes).assign(adverse_premium=quotes.level_bps * adverse / 10.,
                                   adverse_repricing=quotes.repricing_bps * adverse / 10.,
                                   adverse_last_change=quotes.last_change_bps * adverse / 10.,
                                   absolute_premium_range=quotes.range_bps / 10.), errors


def read_index_loss(row):
    candles = read_window(INDEX, "pair", row.contract, row.timestamp, row.complete_at)
    start, finish = candles[0, 0], candles[-1, 3]
    if min(start, finish) <= 0.:
        raise ValueError("Index return requires positive endpoint prices")
    sign = 1. if row.verdict == "LONG" else -1.
    slipped_ratio = (1. + sign * (row.price_net_pct / 100. + AUDIT.FEE)) / (1. - sign * AUDIT.FEE)
    traded_ratio = slipped_ratio * (1. + sign * AUDIT.SLIP) / (1. - sign * AUDIT.SLIP)
    trade = 100. * sign * (traded_ratio - 1.)
    index = 100. * sign * (finish / start - 1.)
    index_path = 100. * sign * (candles[:, 3] / start - 1.)
    breaches = np.flatnonzero(index_path <= LOSS)
    changes = trade - index
    friction = row.price_net_pct - trade
    if not np.isclose(index + changes + friction + row.funding_pct, row.net_pct, atol=1e-10, rtol=0.):
        raise ValueError("Index move, difference from traded futures, and trading costs did not reconcile")
    return {"funded_net_pct": row.net_pct, "index_move_signed_pct": index, "traded_futures_minus_index_pct": changes,
            "execution_friction_pct": friction, "funding_pct": row.funding_pct,
            "first_index_close_past_loss_pct_minute": int(breaches[0] + 1) if len(breaches) else None}


def attribute(book):
    high = book.loc[book.cohort.eq(downside.NATIVE_TEST)]
    heavy = high.loc[high.net_pct.le(LOSS)].sort_values("net_pct")
    gross_losses = float(-high.net_pct.clip(upper=0.).sum())
    cases = []
    for row in heavy.itertuples():
        identity = {"signal_at_kst": row.signal_at.isoformat(), "contract": row.contract, "side": row.verdict,
                    "market_regime": row.market_regime, "raw_score": row.probability, "funded_net_pct": row.net_pct,
                    "prefill_premium_bps": row.level_bps if pd.notna(row.level_bps) else None,
                    "mean_premium_change_from_prior_hour_bps": row.repricing_bps if pd.notna(row.repricing_bps) else None}
        try:
            cases.append({**identity, **read_index_loss(row), "error": None})
        except (requests.RequestException, ValueError) as error:
            cases.append({**identity, "error": str(error)})
    total = -float(heavy.net_pct.sum())
    verified = [case for case in cases if case["error"] is None]
    return {"booked_high_score_positions": len(high), "winning_trades": int(high.net_pct.gt(0.).sum()),
            "sum_gains_pct": float(high.net_pct.clip(lower=0.).sum()), "sum_losses_pct": -gross_losses,
            "net_pct": float(high.net_pct.sum()), "severe_losses_pct": -total,
            "severe_losses_share_of_all_losses_pct": 100. * total / gross_losses,
            "net_after_omitting_severe_in_hindsight_pct": float(high.net_pct.sum()) + total, "cases": cases,
            "index_verified_cases": len(verified), "index_return_sum_pct": sum(x["index_move_signed_pct"] for x in verified),
            "futures_minus_index_sum_pct": sum(x["traded_futures_minus_index_pct"] for x in verified)}


def risk_inputs(rows, extra):
    return pd.DataFrame({"score": 2. * rows.probability,
                         "past_tail_frequency": 3. * rows.tail_given_loss_prior,
                         "past_tail_excess": np.log1p(rows.tail_excess_per_trade),
                         "short": rows.verdict.eq("SHORT").astype(float),
                         **{state: rows.market_regime.eq(state).astype(float) for state in direction.STATES},
                         **{k: rows[k].clip(-5., 5.) for k in extra}}, index=rows.index)


def fit_walk(book):
    train = book.loc[book.cohort.isin(direction.TRAIN_COHORTS)]
    output, notes = [], []
    for month, due in book.groupby("block_start"):
        prior = AUDIT.recent(train, month).loc[lambda x: x.net_pct.le(0.)]
        severe = prior.net_pct.le(LOSS)
        fallback = float((.5 + severe.sum()) / (1. + len(prior)))
        score = {}
        for name, fields in RISK_MODES.items():
            if len(prior) >= MIN_CALIBRATION and min(severe.sum(), (~severe).sum()) >= 4:
                with threadpool_limits(limits=1):
                    model = LogisticRegression(C=.25).fit(risk_inputs(prior, fields), severe)
                    conditional = model.predict_proba(risk_inputs(due, fields))[:, 1]
            else:
                conditional = fallback
            score[name] = (1. - due.probability) * conditional
        output.append(due.assign(**score))
        notes.append({"month_kst": month.isoformat(), "known_non_wins": len(prior), "known_severe_losses": int(severe.sum()),
                      "latest_training_exit_kst": prior.complete_at.max().isoformat() if len(prior) else None})
    return pd.concat(output).sort_values("timestamp"), notes


def prior_cap(history, model):
    if len(history) < MIN_CALIBRATION:
        return None
    accepted = []
    for cap in sorted(set(history[model].quantile(CAP_QUANTILES))):
        survived = history.loc[history[model].le(cap)]
        if len(survived) < MIN_CALIBRATION or survived.net_pct.sum() <= 0. or survived.net_pct.gt(0.).mean() < TARGET:
            continue
        scored = downside.same_count_report(history, survived)
        if (scored["filtered"]["passed_55_and_profit"] and scored["net_delta_pct"] > 0. and scored["deep_losses_avoided"] > 0
                and all(v["net_delta_pct"] > 0. and v["deep_loss_count_delta"] <= 0 for v in scored["omit_each_month"].values())):
            accepted.append((cap, len(survived)))
    return max(accepted, default=None)


def compare_risk(ledger, held, model, caps):
    train = ledger.loc[ledger.cohort.isin(direction.TRAIN_COHORTS)]
    screened, certified, receipts = [], [], []
    for month, offered in held.groupby("block_start"):
        past = AUDIT.recent(train, month)
        for (regime, side), batch in offered.groupby(["market_regime", "verdict"]):
            earlier = past.loc[past.market_regime.eq(regime) & past.verdict.eq(side)]
            context = earlier if len(earlier) >= MIN_CALIBRATION else past.loc[past.verdict.eq(side)]
            cap = float(context[model].quantile(.80)) if len(context) >= MIN_CALIBRATION else 1.
            screened.append(batch.loc[batch[model].le(cap)])
            key = (month, regime, side)
            if key not in caps:
                caps[key] = prior_cap(earlier, model)
            passed = caps[key]
            if passed is not None:
                certified.append(batch.loc[batch[model].le(passed[0])])
            receipts.append({"month_kst": month.isoformat(), "regime": regime, "side": side,
                             "prior_same_context": len(earlier), "empirical_cap": cap, "certified_cap": passed})
    high_loss = held.net_pct.le(LOSS)
    can_rank = high_loss.nunique() == 2
    return {"settled_opportunities": len(held), "large_losses": int(high_loss.sum()),
            "tail_probability_brier": float((held[model] - high_loss).pow(2).mean()),
            "severe_loss_base_rate": float(high_loss.mean()),
            "severe_loss_average_precision": float(average_precision_score(high_loss, held[model])) if can_rank else None,
            "severe_loss_roc_auc": float(roc_auc_score(high_loss, held[model])) if can_rank else None,
            "diagnostic_exclude_above_prior_80th_percentile": downside.same_count_report(held, pd.concat(screened)),
            "certified_from_prior_settled_contexts": downside.same_count_report(
                held, pd.concat(certified) if certified else held.iloc[:0]), "monthly_contexts": receipts}


def run(args):
    book, refs, risk_identity = book_source.read_risk(args)
    positioned, failures = attach_premium(book, args.premium_cache)
    kept = positioned.dropna(subset=[*book_source.MODEL_FIELDS, *PREMIUM_FIELDS])
    scored, audit = fit_walk(kept)
    attribution = attribute(positioned)
    result = {}
    for mode in RISK_MODES:
        caps = {}
        result[mode] = {name: compare_risk(scored, held, mode, caps)
                        for name, held in scored.loc[scored.signal_at.ge(direction.BOUNDARY)].groupby("cohort")}
    write_json(OUT, {"references": refs, "downside_source_sha256": risk_identity, "observed_at_kst": kst_now().isoformat(),
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "hold_minutes": 240, "entry_delay_minutes": 5,
                     "source_endpoints": [PREMIUM, INDEX], "severe_loss_pct": LOSS, "required_realized_win_rate": TARGET,
                     "attribution": attribution, "offered": book.cohort.value_counts().to_dict(),
                     "verified_for_risk": kept.cohort.value_counts().to_dict(), "quote_errors": failures,
                     "monthly_fits": audit, "results": result,
                     "protocol": ("Decompose the largest original higher-score losses into underlying index move, the difference in "
                                  "traded futures return, execution costs and exact funding. Compare downside models at a common "
                                  "price and funding basis. New evidence uses the last 60 pre-signal minutes and only four "
                                  "fully closed pre-fill minutes of the exchange premium. Transfer calendars never enter "
                                  "fitting. Learn each risk veto on earlier settled trades and compare equal counts and month omissions.")})
    print("Verified premium risk on", len(kept), "funded positions and attributed", len(attribution["cases"]), "large losses", flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--premium-cache", type=Path, required=True)
    run(parser.parse_args())
