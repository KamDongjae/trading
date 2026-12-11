"""Check funded protective exits on the fixed, calibrated USD-M entry signals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import score_entry_binance_candle_funded_atr_trailing as trailing
import score_entry_binance_candle_funded_exact_payoff_calibration as calibration
from score_entry_binance_funding_payments import MAX_PRIOR_AGE, cashflows, fetch_events, parse_events, position_payments
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


EARLY, STOP, AUDIT = trailing.early, trailing.STOP, calibration.AUDIT
OUT = calibration.OUT.with_stem("score_entry_binance_candle_funded_calibrated_exits")
FIXED = EARLY.FIXED
POLICIES = {**trailing.POLICIES, "net_stop_3": {"stop": 3.},
            "stop_5_take_5": {"stop": 5., "take": 5.}, "stop_5_take_8": {"stop": 5., "take": 8.},
            "closed_30m_net_minus_2": {"checkpoint": 30}, "confirmed_minus_5": {"confirmed_stop": 5.}}
MODE = "regime_monthly"


def book():
    source = calibration.OUT.read_bytes()
    report = json.loads(source)
    settings = {key: report[key] for key in calibration.SETTINGS}
    rows = pd.DataFrame(report["predictions"][MODE])
    rows = rows.loc[rows.probability.ge(TARGET)].copy()
    signals = pd.to_datetime(rows.signal_at, format="ISO8601")
    rows = rows.assign(signal_at=signals, timestamp=signals + pd.Timedelta(minutes=settings["entry_delay_minutes"]),
                       block_start=signals.dt.to_period("M").dt.start_time)
    rows["complete_at"] = rows.timestamp + pd.Timedelta(minutes=settings["hold_minutes"])
    rows = rows.sort_values("timestamp")
    if rows.timestamp.shift(-1).lt(rows.complete_at).any() or rows.net_pct.isna().any():
        raise ValueError("The calibrated entries must be non-overlapping and previously settled")
    ticker = json.loads((calibration.fresh.ROTATION.ARCHIVE.ROOT / "history_binance/_symbols.json").read_text(encoding="utf-8-sig"))
    rows["ticker"] = rows.contract.map({key: meta["coin"] for key, meta in ticker.items()})
    if rows.ticker.isna().any():
        raise ValueError("The closed-hour volatility needs the original USD-M ticker mapping")
    fields, ceilings, fingerprint = calibration.previous_risk(settings)
    risk = rows.join(fields, on=calibration.KEYS).join(ceilings, on=["block_start", "market_regime", "verdict"])
    p = risk.liquidity_long.where(risk.verdict.eq("LONG"), risk.liquidity_short)
    rows["with_prior_liquidity_ceiling"] = risk.risk_ceiling.isna() | p.le(risk.risk_ceiling)
    return EARLY.position_index(rows), settings, sha256(source).hexdigest(), fingerprint


def closed_atr(rows):
    base = calibration.fresh.ROTATION.ARCHIVE.ROOT / "history_binance"
    pieces = []
    for ticker, selected in rows.groupby("ticker"):
        bars = calibration.DENSE.market.bars(base / f"binance_{ticker}_1h.csv")
        previous = bars.close.shift()
        raw = pd.concat([bars.high - bars.low, (bars.high - previous).abs(), (bars.low - previous).abs()], axis=1)
        true_range = raw.max(axis=1).where(previous.notna() & bars.close.notna())
        percent = 100. * true_range.rolling(24).mean() / bars.close
        observed = percent.shift(freq=calibration.DENSE.HOUR).reindex(selected.signal_at)
        pieces.append(observed.set_axis(selected.index))
    result = pd.concat(pieces).reindex(rows.index)
    if not np.isfinite(result).all() or not result.gt(0.).all():
        raise ValueError("ATR rules require 24 completed price ranges before the calibrated signal")
    return np.log(result)


def verify_funding(rows, paths, observed, cache):
    saved = json.loads(cache.read_bytes()) if cache.is_file() else {}

    def read(row):
        idx = row.Index
        if idx not in paths:
            return idx, None, None, "missing full minute path"
        array, _ = paths[idx]
        start, end = row.signal_at - MAX_PRIOR_AGE, min(row.complete_at + AUDIT.CASH.OUTSIDE, observed)
        key = f"{row.contract}/{start.isoformat()}/{end.isoformat()}"
        side = 1. if row.verdict == "LONG" else -1.
        price_net = STOP.net_at_price(array[0, 0], array[-1, 3], side)
        try:
            entries = saved.get(key)
            if entries is None:
                entries, events = fetch_events(row.contract, start, end)
            else:
                events = parse_events(entries, row.contract, start, end)
            paid = cashflows(row._replace(net_pct=price_net), array[0, 0], events, require_after=True)
            if not np.isclose(paid["all_in_net_pct"], row.net_pct, atol=1e-9, rtol=0.):
                raise ValueError("The original full-hold trade does not reconcile with the exact price and funding events")
            journal = position_payments(row, array[0, 0], events)
            return idx, (price_net, paid["funding_pct"], paid["payments_while_open"], journal), (key, entries), None
        except (ValueError, requests.RequestException) as exc:
            return idx, None, None, str(exc)

    paid, events, errors = {}, {}, []
    print("Verifying paid funding for", len(rows), "calibrated entries", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for n, (idx, evidence, receipt, error) in enumerate(pool.map(read, rows.itertuples()), 1):
            if error is None:
                price_net, funding_net, payment_count, journal = evidence
                paid[idx] = (price_net, funding_net, payment_count)
                events[idx] = journal
                saved[receipt[0]] = receipt[1]
            else:
                errors.append({"signal_at": idx[0].isoformat(), "contract": idx[1], "side": idx[2], "error": error})
            if n % 50 == 0:
                print("Funding windows checked", n, "of", len(rows), flush=True)
    write_json(cache, saved)
    columns = ["price_net_pct", "funding_pct", "payments_while_open"]
    shell = pd.DataFrame.from_dict(paid, orient="index", columns=columns).reindex(rows.index)
    return rows.join(shell, validate="one_to_one"), events, errors


def simulate(bars, minutes, side, atr, *, confirmed_stop=None, **rule):
    if confirmed_stop is None:
        return trailing.simulate(bars, minutes, side, atr, **rule)
    net = STOP.net_at_price(bars[0, 0], bars[:, 3], side)
    breach = net <= -confirmed_stop
    confirmed = np.flatnonzero(breach[2:] & breach[1:-1] & breach[:-2] & (minutes[2:] - minutes[:-2] == 2)) + 2
    if len(confirmed):
        later = np.searchsorted(minutes, minutes[confirmed[0]] + 2)
        if later < len(bars):
            return float(bars[later, 0]), int(minutes[later]), "confirmed_stop", False
    return float(bars[-1, 3]), int(minutes[-1]), "held_4h", False


def paired_result(rows, treatment, baseline):
    proof = trailing.compare(rows, treatment, baseline)
    sample = treatment.reindex(rows.index).dropna(subset=["net_pct"])
    delta = sample.net_pct - baseline.net_pct.reindex(sample.index)
    omit_best = sample.loc[sample.index.difference([sample.net_pct.idxmax()])] if sample.net_pct.gt(0.).any() else sample
    retained = AUDIT.quality(omit_best)
    improvement = float(delta.sum() - max(0., delta.max())) if len(delta) else 0.
    return {**proof, "after_removing_largest_win": retained, "increment_without_largest_improvement_pct": improvement,
            "qualified": bool(proof["passed_55_profit_and_month_omissions"] and improvement > 0. and AUDIT.qualifies(retained))}


def approved(rows, variants):
    if len(rows) < MIN_CALIBRATION or rows.block_start.nunique() < 3:
        return FIXED
    successes = []
    for name, trades in variants.items():
        if name != FIXED:
            report = paired_result(rows, trades, variants[FIXED])
            if report["qualified"]:
                worst = min(proof["net_delta_pct"] for proof in report["omit_each_month"].values())
                successes.append((worst, report["increment_vs_fixed_net_pct"], name))
    return max(successes)[2] if successes else FIXED


def walk(training, test, variants, *, freeze_at=None):
    outcomes, evidence = [], []
    decisions = {}
    for month, panel in test.groupby("block_start"):
        cutoff = month if freeze_at is None else freeze_at
        prior = AUDIT.recent(training, cutoff)
        for (state, side), rows in panel.groupby(["market_regime", "verdict"]):
            by_side = prior.loc[prior.verdict.eq(side)]
            by_state = by_side.loc[by_side.market_regime.eq(state)]
            local = len(by_state) >= MIN_CALIBRATION and by_state.block_start.nunique() >= 3
            source = by_state if local else by_side
            key = cutoff, state if local else None, side
            if key not in decisions:
                decisions[key] = approved(source, variants)
            rule = decisions[key]
            outcomes.append(variants[rule].reindex(rows.index))
            evidence.append({"month_kst": month.isoformat(), "calibration_boundary_kst": cutoff.isoformat(), "market": state,
                             "side": side, "policy": rule, "trained": len(source), "scope": "regime/side" if local else "side",
                             "latest_prior_exit": source.complete_at.max().isoformat() if len(source) else None, "offered": len(rows)})
    return (pd.concat(outcomes) if outcomes else variants[FIXED].iloc[:0]), evidence


def run(args):
    signals, settings, digest, liquidity_digest = book()
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    signals = signals.assign(log_atr=closed_atr(signals))
    paths, coverage = AUDIT.CASH.archive.BRACKETS.minute_paths(signals, observed=observed)
    verified, events, errors = verify_funding(signals, paths, observed, args.event_cache)
    covered = verified.dropna(subset=["price_net_pct"])
    alternatives, reconciled = EARLY.funded_exits(covered, paths, events, policies=POLICIES, simulator=simulate)
    if len(reconciled) != len(signals):
        raise ValueError(f"Verified {len(reconciled)} of {len(signals)} original price/funding receipts. {errors[:8]}")
    fixed = alternatives[FIXED]
    prior = signals.loc[signals.complete_at.lt(calibration.BOUNDARY)]
    future = signals.loc[signals.signal_at.ge(calibration.BOUNDARY)]
    older = future.cohort.isin(calibration.TRAIN_COHORTS)
    transfer = future.cohort.eq(calibration.TRANSFER)
    independent = future.loc[~(older | transfer)]
    separate = future.loc[transfer]
    lookback = signals.loc[signals.cohort.isin(calibration.TRAIN_COHORTS)]
    frozen, frozen_rules = walk(prior, future, alternatives, freeze_at=calibration.BOUNDARY)
    monthly, monthly_rules = walk(lookback, future, alternatives)
    samples = {"earlier_2024_2025": prior, "archive_2026": future.loc[older], "independent_2026": independent,
               "independent_liquidity_2026": independent.loc[independent.with_prior_liquidity_ceiling],
               "payoff_selected_transfer_2026": separate, "transfer_liquidity_2026": separate.loc[separate.with_prior_liquidity_ceiling]}
    variants = {**alternatives, "frozen_before_2026": frozen, "monthly_prior_settlements": monthly}
    stats = {key: {rule: paired_result(sample, arm, fixed) for rule, arm in (alternatives if key == "earlier_2024_2025" else variants).items()}
             for key, sample in samples.items()}
    for key, report in stats.items():
        print(key, {rule: (score["pessimistic_funding"]["verified"]["wins"],
                           round(score["pessimistic_funding"]["verified"]["sum_net_pct"], 2), score["qualified"])
                    for rule, score in report.items()}, flush=True)
    write_json(OUT, {**settings, "observed_at_kst": observed.isoformat(), "entry_model": MODE, "entry_report_sha256": digest,
                     "liquidity_ceiling_sha256": liquidity_digest, "verified_fixed_four_hour": len(reconciled),
                     "minute_quote_coverage": coverage, "exact_timestamp_errors": errors, "exit_rules": POLICIES, "results": stats,
                     "prior_exit_decisions": {"frozen": frozen_rules, "monthly": monthly_rules},
                     "protocol": ("Keep the original calibrated entry, side and occupied four-hour slot. Apply resting stop and "
                                  "take levels with conservative gap prices; confirmations use closed traded minutes and a later "
                                  "opening print. Reconcile every fixed four-hour funded outcome before comparing early exits. "
                                  "Use adverse funding when a settlement can overlap an exit. Require earlier positive 55% wins, "
                                  "paired improvement after every monthly omission and stability without the largest win or gain.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-cache", type=Path, required=True)
    run(parser.parse_args())
