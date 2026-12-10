"""Reprice the Binance state-pause and weekly-cut strategies at a later tradable open."""
import json
import math

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_delayed as delayed
import score_entry_binance_hourly_marginal_cuts as marginal
import score_entry_binance_hourly_outcome_size as ledger
import score_entry_binance_hourly_shadow as online
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from score_entry_relative_strength import relative_features
from simulation_review import write_json


archive = marginal.archive
OUTPUT = archive.ROOT / "results/score_entry_binance_marginal_execution.json"
DISJOINT = marginal.validation.disjoint


def selected_rows(rows, receipt, start, *, decision_timestamp="timestamp"):
    cells = rows.verdict + "/" + rows.market_regime
    paused = {"/".join(pair) for pair in receipt["reference_paused_cells"]}
    defaults = pd.Series(TARGET, index=rows.index).mask(cells.isin(paused), math.inf)
    weeks = rows[decision_timestamp].dt.to_period("W-SUN").dt.start_time.clip(lower=start)
    selections = {"state_pause": rows.loc[rows.probability.ge(defaults)]}
    for policy in marginal.LOOKBACKS:
        cuts = defaults.copy()
        receipts = receipt["policies"][policy]["weekly_decisions"]
        known_weeks = {pd.Timestamp(entry["week_start_kst"]) for entry in receipts}
        if set(weeks.unique()) != known_weeks:
            raise ValueError(f"{policy} decisions do not cover exactly the offered signal weeks")
        for entry in receipts:
            current = weeks.eq(pd.Timestamp(entry["week_start_kst"]))
            changes = {key: math.inf if value["cut"] == "paused" else value["cut"]
                       for key, value in entry["changed_cells"].items()}
            cuts.loc[current] = cells.loc[current].map(changes).fillna(defaults.loc[current])
        selections[policy] = rows.loc[rows.probability.ge(cuts)]
    return selections


def read_reference():
    bundle = joblib.load(online.ATR_BUNDLE)
    report = json.loads(marginal.OUTPUT.read_text(encoding="utf-8-sig"))
    if report["score_revision"] != bundle["revision"]:
        raise ValueError("The published control used a different ATR score")
    if (report["fee_per_side"], report["slippage_per_side"]) != (archive.FEE, archive.SLIP):
        raise ValueError("Both modeled executions must use the same registered costs")
    if ledger.LEDGER_CACHE.is_file():
        snapshot = joblib.load(ledger.LEDGER_CACHE)
        raw = snapshot["scored"]
        coverage = snapshot["coverage"]
    else:
        _, raw, coverage = ledger.read_ledger(joblib.load(online.BUNDLE))
    with threadpool_limits(limits=4):
        signals = pd.concat([online.score_inputs(relative_features(raw[year]), bundle) for year in (2024, 2025, 2026)],
                            ignore_index=True)
    return signals, coverage, report


def report_sample(rows):
    months = sorted(rows.block_start.unique())
    all_rows = observed_target(rows.net_pct)
    one = observed_target(DISJOINT(rows).net_pct)
    omissions = {}
    for month in months:
        remaining = rows.loc[rows.block_start.ne(month)]
        omissions[month.date().isoformat()] = {"all": observed_target(remaining.net_pct),
                                              "one_position": observed_target(DISJOINT(remaining).net_pct)}
    floor = all(v["meets_55_and_positive_net_in_this_sample"] for item in omissions.values() for v in item.values())
    qualifies = (min(all_rows["n"], one["n"]) >= MIN_CALIBRATION and len(omissions) >= 2 and floor
                 and all_rows["meets_55_and_positive_net_in_this_sample"] and one["meets_55_and_positive_net_in_this_sample"])
    return {"all": all_rows, "one_position": one, "holdout_55_profit_and_omissions": bool(qualifies),
            "omit_signal_month": omissions, "by_side_and_regime": archive.summary(rows)["by_side_and_state"],
            "without_largest_trade": observed_target(rows.net_pct.drop(rows.net_pct.idxmax())) if len(rows) else None}


def matched_report(original, shifted):
    after = shifted.loc[shifted.index.intersection(original.index, sort=False)]
    before = original.loc[after.index]
    if not before.timestamp.add(delayed.HOUR).equals(after.timestamp):
        raise ValueError("The later trial must shift every retained fill by exactly one hour")
    if not DISJOINT(before).index.equals(DISJOINT(after).index):
        raise ValueError("The matched execution comparison used different single-position entries")
    if not np.allclose(before.net_pct, after.original_net_pct, rtol=0, atol=1e-10):
        raise ValueError("The matched cohort did not reproduce the baseline net returns")
    return {"total_original_admissions": len(original), "unmatched": len(original) - len(after),
            "original_open": report_sample(before), "one_hour_later_open": report_sample(after),
            "matched_later_minus_original_net_pct": float(after.net_pct.sum() - before.net_pct.sum())}


def check_original(offers, receipts, history):
    prior = marginal.evidence(history.loc[history.probability.ge(TARGET)])
    paused = {cell for cell, item in prior.items() if item["status"] == "loss"}
    if paused != {tuple(cell) for cell in receipts["reference_paused_cells"]}:
        raise ValueError("The old state pauses did not reproduce")
    for policy, signals in offers.items():
        historical = receipts["policies"][policy]
        for actual, expected in ((observed_target(signals.net_pct), historical["all"]),
                                 (observed_target(DISJOINT(signals).net_pct), historical["one_position"]["all"])):
            if actual != expected:
                raise ValueError(f"Reconstructed entries for {policy} differ from the registered report")
        for decision in historical.get("weekly_decisions", []):
            latest = decision["last_outcome_kst"]
            if latest is not None and pd.Timestamp(latest) >= pd.Timestamp(decision["week_start_kst"]):
                raise ValueError(f"The archived {policy} receipts include outcomes from their own decision week")


def score_order(rows):
    context = ("block_start", "market_regime", "verdict")
    return {field: score_win_order(rows, field, context) for field in ("edge", "probability")}


def verify_year(original, shifted, published, year):
    begin = pd.Timestamp(f"{year}-01-01")
    end = pd.Timestamp(f"{year + 1}-01-01")
    old_entry = original.loc[original.timestamp.ge(begin) & original.timestamp.lt(end)]
    late_entry = shifted.loc[shifted.signal_at.ge(begin) & shifted.signal_at.lt(end)]
    old_history = original.loc[original.complete_at.lt(begin)]
    late_history = shifted.loc[shifted.complete_at.lt(begin)]
    published_year = published["annual"][str(year)]
    old_policies = selected_rows(old_entry, published_year, begin)
    check_original(old_policies, published_year, old_history)

    late_readback = marginal.walk(late_history, late_entry, begin, decision_timestamp="signal_at")
    late_policies = selected_rows(late_entry, late_readback, begin, decision_timestamp="signal_at")
    paired = {name: matched_report(rows, late_entry) for name, rows in old_policies.items()}
    later = {name: report_sample(rows) for name, rows in late_policies.items()}
    return {"frozen_original_entry_choices": paired,
            "retrained_weekly_thresholds_on_later_outcomes": {"reference_paused_cells": late_readback["reference_paused_cells"],
                                                            "policies": later,
                                                            "decisions": {mode: late_readback["policies"][mode]["weekly_decisions"]
                                                                          for mode in marginal.LOOKBACKS}},
            "score_order_on_same_offers": {"original_open": score_order(old_entry.loc[late_entry.index]),
                                           "later_open": score_order(late_entry)}}


def main():
    original, source, published = read_reference()
    shifted, coverage = delayed.attach_delayed_outcomes(original)
    print("Verified paired quote coverage", coverage, flush=True)
    annual = {str(year): verify_year(original, shifted, published, year) for year in (2025, 2026)}
    for year, data in annual.items():
        revised = data["retrained_weekly_thresholds_on_later_outcomes"]["policies"]
        for name, row in data["frozen_original_entry_choices"].items():
            versions = (row["original_open"], row["one_hour_later_open"], revised[name])
            print(year, name, [(v["one_position"]["n"], v["one_position"]["wins"], round(v["one_position"]["sum_net_pct"], 2))
                               for v in versions], "unmatched", row["unmatched"], flush=True)
    write_json(OUTPUT, {"stage": "retrospective_legacy_strategy_execution_alignment", "score_revision": published["score_revision"],
                        "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP, "target_win_rate": TARGET,
                        "prior_signal_ledger_coverage": source, "matched_quote_coverage": coverage, "annual": annual,
                        "protocol": ("Replay the registered Binance USD-M relative ATR score and state-pause/weekly rules on the same "
                                     "strict archive entries. Check the original year-by-year decisions and outcomes against the existing report. "
                                     "Reprice those identical admissions one hour later while holding four hours from each fill. Require contiguous "
                                     "candles, matching original net returns, and closing within the entry year. In a separate chronological replay, "
                                     "recompute only state pauses and weekly score cuts using strictly earlier settled delayed outcomes. Weekly decisions "
                                     "use the signal timestamp and portfolio slots use the modeled entry timestamp. Same costs apply through every arm. "
                                     "The delayed archive assumes that the score could be published in the signal hour and contains no live fills.")})


if __name__ == "__main__":
    main()
