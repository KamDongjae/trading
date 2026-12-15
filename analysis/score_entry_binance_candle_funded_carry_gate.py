"""Test a pre-entry funding forecast on unchanged four-hour Binance trades."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_cost_frontier as frontier
import score_entry_binance_candle_funded_liquidity_loss_score as liquidity
import score_entry_binance_candle_funding as archive
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


AUDIT, ORIGIN = frontier.AUDIT, frontier.origin
OUT = frontier.OUT.with_stem("score_entry_binance_candle_funded_carry_gate")
KEYS = frontier.KEYS
CAPS = (.10, .25, .50)
PERIODS = 3
MAX_INTERVAL = pd.Timedelta(hours=12)
BOUNDARY = frontier.calibration.BOUNDARY


def quote_schedule(tape, signal, entry, exit_at):
    edge = tape.index.searchsorted(signal, side="left")
    prior = tape.iloc[max(0, edge - PERIODS):edge]
    if len(prior) < PERIODS:
        return np.nan, np.nan, None, None, "too_few_prior_payments"
    last = prior.index[-1]
    slots = prior.index.round("min")
    gaps = slots[1:] - slots[:-1]
    interval = gaps[-1]
    if (interval < pd.Timedelta(minutes=30) or interval > MAX_INTERVAL
            or not (gaps == interval).all() or signal - last >= interval + pd.Timedelta(minutes=1)):
        return np.nan, np.nan, last, None, "schedule_not_current"
    origin_at = slots[-1]
    future = pd.date_range(origin_at + interval, exit_at + pd.Timedelta(minutes=1), freq=interval)
    if ((abs(future - entry) <= pd.Timedelta(minutes=1)) | (abs(future - exit_at) <= pd.Timedelta(minutes=1))).any():
        return np.nan, np.nan, last, None, "predicted_payment_near_fill"
    count = int(((future > entry) & (future < exit_at)).sum())
    return count * float(prior.iat[-1]), count * float(prior.median()), last, count, "forecast"


def funding_estimates(tape, cache):
    symbols = json.loads((archive.ARCHIVE.ROOT / "history_binance/_symbols.json").read_text(encoding="utf-8-sig"))
    ledger = tape.assign(ticker=tape.contract.map({k: v["coin"] for k, v in symbols.items()}))
    if ledger.ticker.isna().any():
        raise ValueError("Each original USD-M contract needs its original funding history")
    streams, coverage = archive.load_funding(ledger.assign(timestamp=ledger.signal_at), cache,
                                             lookback=PERIODS * MAX_INTERVAL + pd.Timedelta(minutes=1))
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    result = [quote_schedule(streams.get(row.contract, empty), row.signal_at, row.timestamp, row.complete_at)
              for row in ledger.itertuples()]
    fields = ["sum_last_prior_rate", "sum_median_prior_rate", "most_recent_rate_kst", "forecast_payments", "schedule_status"]
    features = pd.DataFrame(result, columns=fields, index=ledger.index)
    if not (features.most_recent_rate_kst.dropna() < ledger.signal_at.reindex(features.most_recent_rate_kst.dropna().index)).all():
        raise ValueError("Every funding input must exist strictly before the signal")
    return ledger.join(features), coverage


def modeled_payoffs(estimated, signals, settings):
    quotes = estimated.set_index(KEYS)[["block_start", "timestamp", "complete_at", "raw_price_ratio", "funding_before_slipped_entry_pct",
                                       "sum_last_prior_rate", "sum_median_prior_rate", "most_recent_rate_kst",
                                       "forecast_payments", "schedule_status"]]
    identity = signals.assign(signal_at=pd.to_datetime(signals.signal_at, format="ISO8601"))
    rows = identity.join(quotes, on=KEYS, validate="one_to_one")
    rows = frontier.at_slippage(rows, settings["slippage_per_side"], settings["fee_per_side"])
    if not np.allclose(rows.net_pct, identity.net_pct, atol=1e-9, rtol=0.):
        raise ValueError("Forecasted funding comparisons must retain every original funded net return")
    side = rows.verdict.map({"LONG": 1., "SHORT": -1.})
    scale = 100. * side / (1. + side * settings["slippage_per_side"])
    return rows.assign(estimated_carry_cost=scale * rows.sum_last_prior_rate,
                       median_rate_estimate=scale * rows.sum_median_prior_rate, actual_carry_cost=-rows.paid_funding_pct)


def gate(rows, threshold):
    return rows.loc[~rows.estimated_carry_cost.gt(threshold)]


def comparison(offers, chosen):
    earlier = liquidity.original_at_selected_counts(offers, chosen)
    proof = liquidity.contrast(chosen, earlier)
    total_old = AUDIT.quality(offers)
    return {**proof, "configured_cost_before_filter": total_old,
            "removed_with_known_forecast": len(offers) - len(chosen),
            "unknown_funding_forecast": int(chosen.estimated_carry_cost.isna().sum()),
            "actual_paid_funding_cost": float(chosen.actual_carry_cost.sum()),
            "same_count_paid_funding_cost": float(earlier.actual_carry_cost.sum())}


def approved(rows):
    if len(rows) < MIN_CALIBRATION or rows.block_start.nunique() < PERIODS:
        return None
    choices = []
    for cap in CAPS:
        admitted = gate(rows, cap)
        if len(admitted) == len(rows):
            continue
        proof = comparison(rows, admitted)
        if proof["passes_profit_win_floor_and_month_omissions"] and proof["losing_trades_avoided"] >= 0:
            floor = min(s["net_delta_pct"] for s in proof["omit_each_month"].values())
            choices.append((floor, proof["delta_net_pct"], cap))
    return max(choices)[-1] if choices else None


def monthly(rows, history_cohorts):
    earlier = rows.loc[rows.cohort.isin(history_cohorts)]
    picks, receipts = [], []
    for month, offers in rows.loc[rows.signal_at.ge(BOUNDARY)].groupby("block_start"):
        history = AUDIT.recent(earlier, month)
        choices = {}
        for (regime, side), candidates in offers.groupby(["market_regime", "verdict"]):
            previous = history.loc[history.verdict.eq(side)]
            cell = previous.loc[previous.market_regime.eq(regime)]
            use_regime = len(cell) >= MIN_CALIBRATION and cell.block_start.nunique() >= PERIODS
            source = cell if use_regime else previous
            cap = approved(source)
            picks.append(gate(candidates, cap) if cap is not None else candidates)
            choices[f"{regime}/{side}"] = {"cap": cap, "prior_trades": len(source), "scope": "regime/side" if use_regime else "side"}
        latest = history.complete_at.max()
        receipts.append({"month": month.isoformat(), "last_closed_used": latest.isoformat() if pd.notna(latest) else None,
                         "decisions": choices})
    return (pd.concat(picks).sort_values("timestamp") if picks else rows.iloc[:0]), receipts


def error_report(rows):
    complete = rows.loc[rows.estimated_carry_cost.notna()]
    errors = {name: float((complete[name] - complete.actual_carry_cost).abs().mean()) if len(complete) else None
              for name in ("estimated_carry_cost", "median_rate_estimate")}
    errors["zero_expected_cost"] = float(complete.actual_carry_cost.abs().mean()) if len(complete) else None
    # Count whether a cost above the gate was actually paid.
    threshold = .25
    forecast = complete.estimated_carry_cost.gt(threshold)
    actual = complete.actual_carry_cost.gt(threshold)
    return {"positions": len(rows), "with_regular_schedule": len(complete),
            "mean_abs_error_pct": errors, "schedule_notes": rows.schedule_status.value_counts().to_dict(),
            "cost_above_0_25": {"forecast": int(forecast.sum()), "actual": int(actual.sum()), "both": int((forecast & actual).sum())}}


def report(book, history_cohorts):
    fixed = book.loc[book.probability.ge(TARGET)]
    adaptive, decisions = monthly(fixed, history_cohorts)
    diagnostics = {}
    holdout = fixed.loc[fixed.signal_at.ge(BOUNDARY)]
    cohorts = {"independent_2026": holdout.loc[holdout.cohort.isin(frontier.INDEPENDENT)],
               "separate_2026": holdout.loc[holdout.cohort.eq(frontier.calibration.TRANSFER)],
               "fresh_2025": fixed.loc[fixed.cohort.isin(ORIGIN.new_year.NEW.values())]}
    for title, rows in cohorts.items():
        if rows.empty:
            continue
        options = {f"fixed_cap_{cap:.2f}": comparison(rows, gate(rows, cap)) for cap in CAPS}
        if title != "fresh_2025":
            options["applying_only_earlier_qualified_caps"] = comparison(rows, adaptive.loc[adaptive.index.isin(rows.index)])
        diagnostics[title] = {"forecast_verification": error_report(rows), "policies": options}
    return diagnostics, decisions


def run(args):
    base, settings, references = ORIGIN.inputs()
    raw = frontier.price_components(base, settings["fee_per_side"], settings["slippage_per_side"])
    tape, coverage = funding_estimates(raw, args.funding_archive)
    scored, digests = frontier.source_tables(settings)
    results, audit, evidence = {}, {}, {}
    for name in ("monthly_regime", "origin_and_regime"):
        rows = modeled_payoffs(tape, scored[name], settings)
        history = frontier.calibration.TRAIN_COHORTS if name == "monthly_regime" else ORIGIN.TRAIN
        results[name], audit[name] = report(rows, history)
        features = ["signal_at", "contract", "cohort", "market_regime", "verdict", "probability", "net_pct",
                    "estimated_carry_cost", "actual_carry_cost", "most_recent_rate_kst", "forecast_payments", "schedule_status"]
        data = rows[features].copy()
        for key in ("signal_at", "most_recent_rate_kst"):
            data[key] = data[key].map(lambda date: date.isoformat() if pd.notna(date) else None)
        evidence[name] = data.astype(object).where(data.notna(), None).to_dict("records")
        print(name, {scope: {key: (v["selected"]["verified"]["n"], v["selected"]["verified"]["wins"],
                                   round(v["selected"]["verified"]["sum_net_pct"], 3))
                             for key, v in cohort["policies"].items()} for scope, cohort in results[name].items()}, flush=True)
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "reference_hashes": references,
                     "sourced_prediction_sha256": digests, "origin_funding_tape": coverage,
                     "assessed_clocks": len(tape), "static_funding_cost_caps_pct": CAPS, "raw_win_floor": TARGET,
                     "results": results, "earlier_cap_decisions": audit, "funding_estimates": evidence,
                     "protocol": ("Infer a regular future payment schedule from the last three funding observations strictly "
                                  "before each signal. Compare the last prior rate with the median as a forecast diagnostic. "
                                  "Veto only when a fixed or earlier-certified cost ceiling is exceeded. Keep actual paid "
                                  "funding and the same four-hour fills, fixed fees and slippage for evaluation. Compare "
                                  "equal counts within cohort, month, market regime and direction.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funding-archive", type=Path, required=True)
    run(parser.parse_args())
