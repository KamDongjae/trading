"""Test whether actual buyer and seller execution prices improve fixed-clock USD-M direction."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import score_entry_binance_candle_funded_downside_rank as downside
import score_entry_binance_candle_funded_persistent_loss as persistent
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_marginal_minute as minute
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT = persistent.AUDIT
OUT = persistent.OUT.with_stem("score_entry_binance_candle_funded_vwap_direction")
BOUNDARY = pd.Timestamp("2026-01-01")
WINDOW = pd.Timedelta(minutes=24)
DECISION = pd.Timedelta(minutes=4)
PHASE = pd.Timedelta(minutes=1)
BTC = "BTCUSDT"
STATES = ("up", "down", "range", "surge", "crash")
TRAIN_COHORTS = ("session", downside.NATIVE_TRAIN, downside.NATIVE_TEST)
CUTS = (.55, .60, .65)
FIELDS = ["open", "close", "high", "low", "volume", "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote"]
PRICE_FIELDS = ("relative_move", "earlier_move", "pre_signal_range")
FLOW_FIELDS = ("vwap_distance", "taker_spread", "participants_underwater", "flow_acceleration", "turnover_growth")
MODES = {"earlier_scores": (), "closed_minute_prices": PRICE_FIELDS, "buyer_and_seller_vwap": (*PRICE_FIELDS, *FLOW_FIELDS)}


def load_book(args):
    session, digest = persistent.read_book(args.receipts)
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    original = json.loads(downside.published.OUT.read_bytes())
    if original["references"] != refs:
        raise ValueError("The original scores and cashflows must match the published funded archive")
    high = AUDIT.execute(ledger.loc[ledger.probability.ge(TARGET)], "probability")
    high = high.loc[high.signal_at.ge("2025-01-01")].copy()
    for year, rows in high.groupby(high.signal_at.dt.year):
        published = original["results"]["funded_archive_annual"][str(year)]["portfolios"]["fixed_55"]["portfolio"]
        measured = AUDIT.quality(rows)["verified"]
        if not all(np.isclose(published[k], measured[k], atol=1e-10, rtol=0.) for k in ("n", "wins", "sum_net_pct")):
            raise ValueError("The sealed high-score baseline changed")
    high["cohort"] = np.where(high.signal_at.lt(BOUNDARY), downside.NATIVE_TRAIN, downside.NATIVE_TEST)
    fields = ["signal_at", "timestamp", "complete_at", "block_start", "contract", "ticker", "market_regime", "verdict",
              "probability", "net_pct", "price_net_pct", "funding_pct", "payments_while_open", "cohort"]
    combined = pd.concat([session[fields], high[fields]], ignore_index=True).sort_values("signal_at", ignore_index=True)
    if (combined.timestamp.shift(-1).lt(combined.complete_at).any()
            or combined[["net_pct", "price_net_pct", "funding_pct"]].isna().any(axis=None)):
        raise ValueError("The original positions need disjoint time slots and exact settlement")
    return combined, refs, digest


def measure_minutes(bars):
    clean = bars[FIELDS].dropna()
    real = (clean[["open", "close", "high", "low", "volume", "quote_volume", "trades"]].gt(0.).all(axis=1)
            & clean.high.ge(clean[["open", "close"]].max(axis=1)) & clean.low.le(clean[["open", "close"]].min(axis=1))
            & clean.taker_buy_volume.between(0., clean.volume) & clean.taker_buy_quote.between(0., clean.quote_volume))
    clean = clean.loc[real]
    current = clean.reindex(bars.index[-4:]).dropna()
    before = clean.loc[clean.index < bars.index[-4]]
    if len(current) != 4 or len(before) < 18:
        return None
    last = current.close.iat[-1]
    volume, quote, buy_volume, buy_quote = current[["volume", "quote_volume", "taker_buy_volume", "taker_buy_quote"]].sum()
    if not (0. < buy_volume < volume and 0. < buy_quote < quote):
        return None
    buyer_vwap, seller_vwap = buy_quote / buy_volume, (quote - buy_quote) / (volume - buy_volume)
    buy_share = buy_volume / volume
    sell_underwater = max(0., 100. * np.log(last / seller_vwap))
    buy_underwater = max(0., 100. * np.log(buyer_vwap / last))
    typical = 100. * np.log(before.high / before.low).median()
    return {"scale": max(typical, .02), "move": 100. * np.log(last / current.open.iat[0]),
            "earlier": 100. * np.log(before.close.iat[-1] / before.open.iat[0]),
            "range": 100. * np.log(current.high.max() / current.low.min()),
            "vwap_distance": 100. * np.log(last / (quote / volume)),
            "taker_spread": 100. * np.log(buyer_vwap / seller_vwap),
            "participants_underwater": (1. - buy_share) * sell_underwater - buy_share * buy_underwater,
            "flow_acceleration": buy_share - before.taker_buy_volume.sum() / before.volume.sum(),
            "turnover_growth": np.log(current.quote_volume.mean() / before.quote_volume.mean())}


def read_quotes(book, observed):
    requested = book.assign(timestamp=book.signal_at - WINDOW)
    btc = requested.assign(contract=BTC, ticker="BTC", complete_at=requested.signal_at + DECISION)
    query = pd.concat([requested, btc], ignore_index=True).sort_values("complete_at", ascending=False)
    query = query.drop_duplicates(["contract", "timestamp"])
    mapped, tapes, keys, coverage = minute.load_quote_windows(query, ranges=True, flow=True, observed=observed)
    if not mapped.contract.equals(query.contract):
        raise ValueError("A minute quote does not match its original USD-M contract")
    tasks = dict(zip(zip(query.contract, query.timestamp, strict=True), (keys[idx] for idx in query.index), strict=True))

    def tape(contract, at):
        days = tasks[contract, at]
        parts = [tapes[key] for key in days if key in tapes]
        return pd.concat(parts) if parts else None

    features, missing = [], []
    for row in book.itertuples():
        earlier = row.signal_at - WINDOW
        asset, market = tape(row.contract, earlier), tape(BTC, earlier)
        if asset is not None and market is not None:
            times = pd.date_range(earlier, periods=28, freq="min")
            stock, benchmark = measure_minutes(asset.reindex(times)), measure_minutes(market.reindex(times))
            endpoints = asset.reindex([row.timestamp, row.complete_at - PHASE])
            entered, closed = endpoints.open.iloc[0], endpoints.close.iloc[1]
            if stock and benchmark and np.isfinite([entered, closed]).all() and min(entered, closed) > 0.:
                side = 1. if row.verdict == "LONG" else -1.
                opposite = "SHORT" if side > 0. else "LONG"
                _, check = entry_returns(pd.Series([row.verdict, opposite]), entered, closed)
                if not np.isclose(check.iat[0], row.price_net_pct, atol=1e-10, rtol=0.):
                    raise ValueError(f"Fixed quote and settlement differ for {row.contract} at {row.signal_at}")
                opposite_funding = -row.funding_pct * (1. + side * AUDIT.SLIP) / (1. - side * AUDIT.SLIP)
                alternate = check.iat[1] + opposite_funding
                scale = stock["scale"]
                record = {"relative_move": (stock["move"] - benchmark["move"]) / scale,
                          "earlier_move": (stock["earlier"] - benchmark["earlier"]) / scale,
                          "pre_signal_range": scale,
                          **{k: (stock[k] - benchmark[k]) / scale for k in FLOW_FIELDS[:3]},
                          **{k: stock[k] - benchmark[k] for k in FLOW_FIELDS[3:]},
                          "long_net": row.net_pct if side > 0. else alternate,
                          "short_net": alternate if side > 0. else row.net_pct}
                features.append((row.Index, record))
                continue
        missing.append({"signal_at_kst": row.signal_at.isoformat(), "contract": row.contract, "cohort": row.cohort})
    known = book.join(pd.DataFrame.from_dict(dict(features), orient="index"), how="inner")
    if known.long_net.gt(0.).mul(known.short_net.gt(0.)).any():
        raise ValueError("Opposite positions cannot both make money on the same funded fill")
    return known.assign(outcome=np.select([known.long_net.gt(0.), known.short_net.gt(0.)], ["LONG", "SHORT"], default="neither")), coverage, missing


def matrix(rows, fields):
    original = rows.verdict.map({"LONG": 1., "SHORT": -1.}) * rows.probability
    return pd.DataFrame({"original": original * 2., "strength": rows.probability * 2.,
                         **{f"state_{state}": rows.market_regime.eq(state).astype(float) for state in STATES},
                         **{field: rows[field].clip(-5., 5.) for field in fields}}, index=rows.index)


def forecast(book, *, modes=MODES):
    history = book.loc[book.cohort.isin(TRAIN_COHORTS)]
    forecasts = {name: [] for name in modes}
    notes = []
    for month, batch in book.groupby("block_start"):
        prior = AUDIT.recent(history, month)
        class_count = prior.outcome.value_counts().reindex(["LONG", "SHORT", "neither"], fill_value=0)
        if len(prior) < 2 * MIN_CALIBRATION or class_count.min() < 4:
            continue
        for name, fields in modes.items():
            classifier = LogisticRegression(C=.35).fit(matrix(prior, fields), prior.outcome)
            estimate = pd.DataFrame(classifier.predict_proba(matrix(batch, fields)), columns=classifier.classes_, index=batch.index)
            is_long = estimate.LONG.ge(estimate.SHORT)
            estimates = batch.assign(original_net=batch.net_pct, original_side=batch.verdict, verdict=np.where(is_long, "LONG", "SHORT"),
                                     net_pct=batch.long_net.where(is_long, batch.short_net),
                                     confidence=estimate.LONG.where(is_long, estimate.SHORT), p_long=estimate.LONG, p_short=estimate.SHORT)
            forecasts[name].append(estimates)
        notes.append({"month_kst": month.isoformat(), "earlier": len(prior), "latest_exit_kst": prior.complete_at.max().isoformat(),
                      "outcomes": class_count.to_dict()})
    return {name: pd.concat(parts) for name, parts in forecasts.items()}, notes


def walk_cuts(scores):
    history = scores.loc[scores.cohort.isin(TRAIN_COHORTS)]
    parts, evidence = [], []
    for month, batch in scores.loc[scores.signal_at.ge(BOUNDARY)].groupby("block_start"):
        prior = AUDIT.recent(history, month)
        for (state, side), test in batch.groupby(["market_regime", "verdict"]):
            context = prior.loc[prior.market_regime.eq(state) & prior.verdict.eq(side)]
            good = []
            for cut in CUTS:
                before = context.loc[context.confidence.ge(cut)]
                if len(before) >= MIN_CALIBRATION and costs.robust(before)["passed_55_and_profit"]:
                    good.append(cut)
            chosen = min(good) if good else None
            picks = test.loc[test.confidence.ge(chosen)] if chosen is not None else test.iloc[:0]
            parts.append(picks)
            evidence.append({"month": month.isoformat(), "regime": state, "side": side,
                             "earlier_predictions": len(context), "cut": chosen, "selected_clocks": len(picks)})
    return (pd.concat(parts) if parts else scores.iloc[:0]), evidence


def compare(rows):
    originally = rows.assign(net_pct=rows.original_net, verdict=rows.original_side)
    same = rows.loc[rows.confidence.ge(TARGET)]
    delta = rows.net_pct - rows.original_net
    one_win = rows.long_net.gt(0.) | rows.short_net.gt(0.)
    return {"original": costs.robust(originally), "new_direction": costs.robust(rows),
            "changed_sides": int(rows.original_side.ne(rows.verdict).sum()), "net_delta_pct": float(delta.sum()),
            "net_delta_omit_each_month_pct": {when.isoformat(): float(delta.loc[rows.block_start.ne(when)].sum())
                                              for when in sorted(rows.block_start.unique())},
            "score_order": score_win_order(rows, "confidence", ("block_start", "market_regime", "verdict")),
            "choose_correct_when_one_side_wins": {"eligible": int(one_win.sum()), "correct": int(rows.net_pct.gt(0.).sum())},
            "best_possible_same_contract": AUDIT.quality(rows.assign(net_pct=rows[["long_net", "short_net"]].max(axis=1))),
            "at_predicted_55": costs.robust(same), "original_at_same_predicted_55_clocks": costs.robust(originally.loc[same.index])}


def run(args):
    book, refs, digest = load_book(args)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    known, quote_proof, missing = read_quotes(book, observed)
    forecasts, notes = forecast(known)
    outcomes = {}
    for model, scores in forecasts.items():
        picks, decisions = walk_cuts(scores)
        future = scores.loc[scores.signal_at.ge(BOUNDARY)]
        outcomes[model] = {"by_cohort": {
            name: {**compare(rows), "by_regime_and_direction": {
                f"{regime}/{side}": compare(group) for (regime, side), group in rows.groupby(["market_regime", "verdict"])},
                   "admitted_from_prior_context": costs.robust(picks.loc[picks.cohort.eq(name)])}
            for name, rows in future.groupby("cohort")}, "context_decisions": decisions}
    write_json(OUT, {"references": refs, "admission_report_sha256": digest, "observed_at_kst": observed.isoformat(),
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "hold_minutes": 240, "entry_delay_minutes": 5,
                     "win_floor": TARGET, "offered": book.cohort.value_counts().to_dict(), "matched": known.cohort.value_counts().to_dict(),
                     "minute_quote_coverage": quote_proof, "missing": missing, "monthly_fit": notes, "results": outcomes,
                     "protocol": ("Fixed four-hour funded positions, with the original and opposite payoff reconciled to actual "
                                  "minute prices at the same fills. Measure the difference between buyer and seller execution prices "
                                  "in four closed minutes and prior turnover during the previous 24 minutes, relative to BTC. Fit "
                                  "three mutually exclusive outcomes from already settled original and session clocks, excluding both "
                                  "transfer calendars. Approve regime and direction cutoffs only from earlier out-of-time predictions.")})
    print("Verified forecasts and fixed-clock prices on", len(known), "of", len(book), "positions", flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", type=Path, required=True)
    run(parser.parse_args())
