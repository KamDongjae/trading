"""Test whether the same funded wick policy transfers across years and contracts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_funding_paper_plan as plan
import score_entry_binance_candle_paper_audit as audit
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from simulation_review import write_json


OUT = plan.blend.OUTPUT.with_name("score_entry_binance_candle_funding_wick_transfer.json")
DISJOINT = plan.pair.EXECUTION.DISJOINT
RULES = ("fixed_55_and_wick", "monthly_regime_evidence")
CONTEXTS = [(state, side) for state in audit.REGIMES for side in audit.SIDES]


def context_book(rows, state, side):
    return rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side)]


def reliability(positions):
    overall = observed_target(positions.net_pct)
    omissions = {
        name: {str(key): observed_target(positions.loc[positions[field].ne(key), "net_pct"])
               for key in sorted(positions[field].unique())}
        for name, field in (("omit_month", "block_start"), ("omit_contract", "contract"))
    }
    robust = (len(positions) >= MIN_CALIBRATION
              and all(len(periods) >= 2 for periods in omissions.values())
              and all(item["meets_55_and_positive_net_in_this_sample"]
                      for item in (overall, *(sample for periods in omissions.values() for sample in periods.values()))))
    return {"portfolio": overall, **omissions, "passes_55_profit_and_omissions": bool(robust)}


def verify_archive(saved, expected, year):
    start = pd.Timestamp(year, 1, 1)
    future = saved.loc[saved.signal_at.dt.year.eq(year)].copy()
    if (len(future) != expected["clocks"] or future.signal_at.max().isoformat() != expected["latest_signal_kst"]
            or not future.signal_at.is_unique or not future.complete_at.gt(future.timestamp).all()):
        raise ValueError(f"Archived funding clocks differ for {year}")
    fixed = plan.ranges.apply(future, expected["frozen_wick"])
    adaptive, _ = plan.pooled.pooled_monthly(saved, future)
    policies = dict(zip(RULES, (fixed, adaptive), strict=True))
    historical = expected["models"]["monthly_regime_blend"]["policies"]
    for name, rows in policies.items():
        replay = observed_target(DISJOINT(rows).net_pct)
        if replay != historical[name]["one_position"] or not rows.probability.ge(TARGET).all():
            raise ValueError(f"The {year} {name} policy does not reproduce the published settlement")
    return start, future, policies


def yearly(previous, start, future, policies):
    wick = policies[RULES[0]]
    priors = previous.loc[previous.complete_at.lt(start)]
    prior_contexts, held_contexts = {}, {}
    candidate = pd.Series(False, index=wick.index)
    confirmed = pd.Series(False, index=wick.index)
    for state, side in CONTEXTS:
        key = f"{state}/{side}"
        previous_positions = DISJOINT(context_book(priors, state, side))
        evidence = reliability(previous_positions)
        prior_contexts[key] = evidence
        available = context_book(wick, state, side)
        held_contexts[key] = reliability(DISJOINT(available))
        if evidence["portfolio"]["meets_55_and_positive_net_in_this_sample"]:
            candidate.loc[available.index] = True
        if evidence["passes_55_profit_and_omissions"]:
            confirmed.loc[available.index] = True
    variants = {**policies, "positive_earlier_contexts": wick.loc[candidate],
                "verified_earlier_contexts": wick.loc[confirmed]}
    return {"latest_prior_exit_kst": priors.complete_at.max().isoformat() if len(priors) else None,
            "earlier_contexts": prior_contexts, "fixed_wick_heldout_contexts": held_contexts,
            "score_order_on_all_offers": score_win_order(DISJOINT(future), "probability", ("block_start", "market_regime", "verdict")),
            "policies": {name: reliability(DISJOINT(rows)) for name, rows in variants.items()}}


def main(cache):
    raw = plan.blend.OUTPUT.read_bytes()
    source = sha256(raw).hexdigest()
    reference = json.loads(raw)
    saved = joblib.load(cache)
    if saved["source_sha256"] != source or set(saved["forecasts"]) != {int(y) for y in reference["results"]}:
        raise ValueError("Expected the proven chronological score cache for the funding comparison")
    wick_history, results = [], {}
    for year, forecasts in sorted(saved["forecasts"].items()):
        start, future, policies = verify_archive(forecasts, reference["results"][str(year)], year)
        previous = pd.concat(wick_history, ignore_index=True) if wick_history else future.iloc[:0]
        result = yearly(previous, start, future, policies)
        results[str(year)] = result
        wick_history.append(policies[RULES[0]])
        print(year, {name: (item["portfolio"]["n"], item["portfolio"]["wins"], round(item["portfolio"]["sum_net_pct"], 2),
                            item["passes_55_profit_and_omissions"]) for name, item in result["policies"].items()}, flush=True)
    write_json(OUT, {"source_sha256": source, "minimum_positions": MIN_CALIBRATION, "win_floor": TARGET,
                     "fee_per_side": reference["fee_per_side"], "slippage_per_side": reference["slippage_per_side"],
                     "entry_delay_minutes": reference["entry_delay_minutes"], "hold_minutes": reference["hold_minutes"],
                     "annual": results,
                     "protocol": ("Reproduce the published one-position books. Hold the same offer, direction, score, wick and costs. "
                                  "Choose candidate market context only from earlier completed years at each January boundary. "
                                  "Report both the exploratory screen and the screen requiring the existing minimum sample, 55% wins, "
                                  "positive net return, and survival of each month and contract omission. Held-out omissions remove "
                                  "previously booked positions without reassigning the slot to another trade.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    main(parser.parse_args().baseline_cache)
