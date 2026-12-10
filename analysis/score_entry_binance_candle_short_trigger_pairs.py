"""Test paired score clocks admitted by a qualifying native short proposal."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_candidate_calendar as calendar
import score_entry_binance_candle_funding_paper_plan as plan
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


TWO = plan.TWO
BLEND = plan.blend
ORIGINAL = TWO.ORIGINAL_CALENDAR
OUTPUT = BLEND.OUTPUT.with_name("score_entry_binance_candle_short_trigger_pairs.json")


def forecast_proposals(ticker, clocks, year, reference):
    start = pd.Timestamp(year, 1, 1)
    end = start + pd.DateOffset(years=1)
    latest = pd.Timestamp(reference["latest_signal_kst"])
    admitted = clocks.loc[clocks.signal_at.le(latest) & (clocks[ORIGINAL] | clocks.signal_at.ge(start))]
    eligible = ticker.loc[ticker.index.droplevel("origin_key").isin(admitted.index)]
    scores, fit = BLEND.score_period(eligible, admitted, start - pd.DateOffset(years=1), start, end)
    if fit["price"]["training_clocks"] != reference["training"]["holdout"]["price"]["training_clocks"]:
        raise ValueError(f"{year}: the expanded calendar changed the original training clocks")
    weights = {(pd.Timestamp(month["month_kst"]), regime): item["funding_weight"]
               for month in reference["training_months"] for regime, item in month["by_regime"].items()}
    keys = list(zip(scores.block_start, scores.market_regime, strict=True))
    requested = pd.Series([weights.get(key, 0.) for key in keys], index=scores.index)
    usable = scores[list(plan.funding.SIDE_FIELDS)].notna().all(axis=1)
    blended = BLEND.blended(scores, requested.where(usable, 0.))
    return blended, {"training": fit, "native_proposals_without_a_weight_receipt": sum(key not in weights for key in keys)}


def forecast(ticker, clocks, year, reference):
    proposals, evidence = forecast_proposals(ticker, clocks, year, reference)
    return BLEND.direction.action(proposals), evidence


def compare(scored, control, reference, extra_history, year):
    start = pd.Timestamp(year, 1, 1)
    baseline = scored.loc[scored[ORIGINAL]]
    expected = control.loc[control.signal_at.ge(start)]
    if not baseline.index.equals(expected.index):
        raise ValueError(f"{year}: the expanded tape lost part of the original quoted calendar")
    pd.testing.assert_frame_equal(baseline[["ticker", "verdict", "probability", "net_pct"]],
                                  expected[["ticker", "verdict", "probability", "net_pct"]], rtol=0., atol=1e-12)
    extra = scored.loc[~scored[ORIGINAL]]
    old_fixed = plan.ranges.apply(baseline, reference["frozen_wick"])
    old_monthly, _ = plan.pooled.pooled_monthly(control, baseline)
    for name, rows in (("fixed_55_and_wick", old_fixed), ("monthly_regime_evidence", old_monthly)):
        expected_fills = reference["models"]["monthly_regime_blend"]["policies"][name]["one_position"]
        if plan.pair.policy_summary(rows)["one_position"] != expected_fills:
            raise ValueError(f"{year}: the unchanged policy did not reproduce its frozen return evidence ({name})")
    new_fixed = plan.ranges.apply(scored, reference["frozen_wick"])
    new_monthly, _ = plan.pooled.pooled_monthly(control, scored)
    distinct = extra.iloc[:0]
    earlier = pd.concat([extra_history, extra]) if extra_history is not None else extra
    if not extra.empty:
        distinct, _ = plan.pooled.pooled_monthly(earlier, extra)
    alternatives = {"original_fixed_wick": (old_fixed, old_fixed), "expanded_fixed_wick": (new_fixed, old_fixed),
                    "original_monthly": (old_monthly, old_monthly), "expanded_monthly": (new_monthly, old_monthly),
                    "separately_validated_short_trigger": (pd.concat([old_monthly, distinct]), old_monthly)}
    if any(rows.probability.lt(TARGET).any() for rows, _ in alternatives.values()):
        raise ValueError("An alternative bypassed the original 55% probability floor")
    output = {}
    for name, (rows, old) in alternatives.items():
        original_fills = plan.pair.EXECUTION.DISJOINT(old)
        result = calendar.policy_result(rows, original_fills)
        output[name] = {**result, "net_delta_pct": result["one_position"]["sum_net_pct"] - float(original_fills.net_pct.sum())}
    return {"original_clocks": len(baseline), "extra_clocks": len(extra),
            "extra_by_regime": extra.market_regime.value_counts().to_dict(),
            "extra_score_order": score_win_order(plan.pair.EXECUTION.DISJOINT(extra), "probability", plan.strength.COMPARABLE),
            "extra_at_or_above_55": observed_target(plan.pair.EXECUTION.DISJOINT(extra.loc[extra.probability.ge(TARGET)]).net_pct),
            "policies": output}, earlier


def main(funding_cache, baseline_cache):
    report = BLEND.OUTPUT.read_bytes()
    records = json.loads(report)["results"]
    baseline = joblib.load(baseline_cache)
    source_sha = sha256(report).hexdigest()
    if baseline["source_sha256"] != source_sha:
        raise ValueError("The cached baseline must match the published funding blend experiment")
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    previous, results = None, {}
    for builder, options, years in sources:
        ticker, clocks = plan.archived_panel(builder, funding_cache, include_short_trigger_pairs=True, **options)
        original = ticker.loc["LONG", ORIGINAL].reindex(clocks.index)
        if not original.equals(ticker.loc["SHORT", ORIGINAL].reindex(clocks.index)):
            raise ValueError("Both quotes must belong to the same original or additional decision clock")
        clocks = clocks.assign(**{ORIGINAL: original})
        for year in years:
            reference = records[str(year)]
            actions, metadata = forecast(ticker, clocks, year, reference)
            result, previous = compare(actions, baseline["forecasts"][year], reference, previous, year)
            results[str(year)] = {**result, **metadata, "latest_signal_kst": reference["latest_signal_kst"]}
            print(year, result["original_clocks"], result["extra_clocks"],
                  {name: (p["one_position"]["n"], p["one_position"]["wins"], round(p["one_position"]["sum_net_pct"], 2))
                   for name, p in result["policies"].items()}, flush=True)
    write_json(OUTPUT, {"baseline_report_sha256": source_sha, "results": results, "win_floor": TARGET,
                        "fee_per_side": plan.funding.ARCHIVE.FEE, "slippage_per_side": plan.funding.ARCHIVE.SLIP,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Add a pair only when its native short passes the older threshold and the native long fails. "
                                     "Book these extra clocks independently by market regime and retain both origin proposals. "
                                     "Train and fit funding weights on the original calendar, retain its exact scores and fills, "
                                     "and use price-only when an older monthly funding weight was unavailable. All strategy arms "
                                     "compete for one four-hour position. The separate eligibility check learns only from completed "
                                     "earlier four-hour outcomes on the added clocks.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funding-cache", type=Path, default=plan.funding.CACHE)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.funding_cache, args.baseline_cache)
