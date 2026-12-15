"""Compare conditional-direction changes with the funded incumbent weekly strategy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_realized_scores as scores
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


OVERLAP = scores.overlap
BOOK = scores.BOOK
OUTPUT = scores.OUTPUT.with_stem("score_entry_binance_candle_funding_direction_weekly")
ACTION = ["signal_at", "market_regime", "verdict", "contract"]
PERIOD = ["block_start", "market_regime", "verdict", scores.ORIGINAL]


def compare(base, challenger):
    before = BOOK(base)
    after = BOOK(challenger)
    common = before.index.intersection(after.index)
    added = after.loc[~after.index.isin(common)]
    removed = before.loc[~before.index.isin(common)]
    delta = float(after.net_pct.sum() - before.net_pct.sum())
    if not np.isclose(delta, added.net_pct.sum() - removed.net_pct.sum(), rtol=0., atol=1e-10):
        raise ValueError("The changed positions must reconcile to the full portfolio")
    months = sorted(set(base.block_start) | set(challenger.block_start))
    omissions = {}
    for month in months:
        reference = BOOK(base.loc[base.block_start.ne(month)])
        selected = BOOK(challenger.loc[challenger.block_start.ne(month)])
        result = observed_target(selected.net_pct)
        omissions[month.isoformat()] = {"result": result, "net_delta_pct": float(selected.net_pct.sum() - reference.net_pct.sum()),
                                       "loss_delta": int(selected.net_pct.le(0.).sum() - reference.net_pct.le(0.).sum())}
    result = observed_target(after.net_pct)
    passed = (len(after) >= MIN_CALIBRATION and result["meets_55_and_positive_net_in_this_sample"]
              and delta > 0. and len(omissions) >= 3
              and all(view["net_delta_pct"] > 0. and view["result"]["meets_55_and_positive_net_in_this_sample"]
                      for view in omissions.values()))
    return {"settled_candidates": len(after), "result": result, "delta_pct": delta, "loss_count": int(after.net_pct.le(0.).sum()),
            "big_loss_count": int(after.net_pct.le(-8.).sum()), "added": observed_target(added.net_pct),
            "displaced": observed_target(removed.net_pct), "added_clocks": added.signal_at.map(pd.Timestamp.isoformat).tolist(),
            "displaced_clocks": removed.signal_at.map(pd.Timestamp.isoformat).tolist(), "omit_each_month": omissions,
            "passes_vs_weekly": bool(passed)}


def main(baseline_cache):
    score_input = scores.OUTPUT.read_bytes()
    realized = json.loads(score_input)
    weekly_input = OVERLAP.timing.OUTPUT.read_bytes()
    weekly = json.loads(weekly_input)
    funded_input = scores.cash.OUTPUT.read_bytes()
    funded = json.loads(funded_input)
    baseline = joblib.load(baseline_cache)
    expected_hash = realized["references"]["funding_sha256"]
    if (baseline["source_sha256"] != expected_hash or weekly["reference_sha256"] != expected_hash
            or funded["references"]["funding_sha256"] != expected_hash):
        raise ValueError("Regional weekly choices and realized cashflows must use the registered score archive")
    ledger = pd.DataFrame(realized["verified_rank_ledger"])
    for field in ("signal_at", "timestamp", "complete_at", "block_start"):
        ledger[field] = pd.to_datetime(ledger[field])
    qualified = ledger.loc[ledger.probability.ge(TARGET)]
    chosen, monthly = scores.monthly(qualified, "direction_probability", scores.DIRECTION_FLOORS)
    if monthly != realized["monthly_decisions"]["direction_probability"]:
        raise ValueError("The direction cut decisions must reproduce the published time-ordered fits")
    decision = pd.DataFrame(monthly).assign(
        block_start=lambda rows: pd.to_datetime(rows.month_kst),
        cut=lambda rows: rows.rule.map(lambda rule: rule["cut"] if rule is not None else None))
    decision = decision.rename(columns={"original_calendar": scores.ORIGINAL, "direction": "verdict"})[[*PERIOD, "cut"]]
    annual = {}
    for year, published in sorted(funded["archived"]["original_weekly_regime_evidence"].items()):
        base_rows = baseline["forecasts"][int(year)]
        raw = base_rows.loc[base_rows.signal_at.dt.year.eq(int(year)) & base_rows.probability.ge(TARGET)]
        offered = OVERLAP.downside.weekly_choices(raw, weekly["results"][year])
        expected = weekly["results"][year]["policies"]["week_monday"]["one_position"]
        if observed_target(BOOK(offered).net_pct) != expected:
            raise ValueError(f"{year}: the incumbent no longer reproduces its original weekly fills")
        on_year = qualified.loc[qualified.signal_at.dt.year.eq(int(year)) & qualified[scores.ORIGINAL]]
        join_fields = [*ACTION, "probability", "net_pct"]
        matches = offered[join_fields].reset_index(drop=True).merge(on_year, on=ACTION, how="left",
                                                                  suffixes=("_price_forecast", ""), validate="one_to_one")
        if (matches.net_pct.isna().any() or not np.allclose(matches.probability_price_forecast, matches.probability, atol=1e-12, rtol=0.)
                or not np.allclose(matches.net_pct_price_forecast, matches.price_net_pct, atol=1e-10, rtol=0.)):
            raise ValueError(f"{year}: every offered weekly action needs exact, same-action public cashflow coverage")
        matched = matches.merge(decision, on=PERIOD, validate="many_to_one")
        base = matched.set_index(ACTION, drop=False)
        benchmark = BOOK(base)
        if observed_target(benchmark.net_pct) != published["all"]["with_funding"]:
            raise ValueError(f"{year}: the funded incumbent changed")
        extra = chosen.loc[chosen.signal_at.dt.year.eq(int(year)) & chosen[scores.ORIGINAL]
                           & ~chosen.signal_at.isin(base.signal_at)].set_index(ACTION, drop=False)
        passed = base.direction_probability.ge(base.cut)
        arms = {"incumbent": base, "require_both": base.loc[passed],
                "veto_only_where_rule_is_supported": base.loc[base.cut.isna() | passed],
                "offer_additions_with_incumbent_priority_on_same_clock": pd.concat([base, extra])}
        annual[year] = {"weekly_offers": len(base), "distinct_direction_offers": len(extra),
                        "arms": {name: compare(base, arm) for name, arm in arms.items()}}
        print(year, {name: (test["result"]["n"], test["result"]["wins"], round(test["result"]["sum_net_pct"], 2),
                            test["passes_vs_weekly"]) for name, test in annual[year]["arms"].items()}, flush=True)
    write_json(OUTPUT, {"status": "conditional_direction_vs_weekly", "price_archive_sha256": expected_hash,
                        "weekly_sha256": sha256(weekly_input).hexdigest(), "verified_scores_sha256": sha256(score_input).hexdigest(),
                        "funding_comparison_sha256": sha256(funded_input).hexdigest(), "annual": annual,
                        **{key: funded[key] for key in ("entry_delay_minutes", "hold_minutes", "fee_per_side", "slippage_per_side")},
                        "protocol": ("Recover the already published weekly offers before enforcing position capacity. "
                                     "Require exact matching instruments, slots, original forecasts and all-in returns. "
                                     "Reproduce the previously fixed monthly conditional rules from earlier settlements only. "
                                     "Test an intersection, a supported-context veto and incremental offers from the original "
                                     "calendar. Existing weekly offers have same-clock priority. No position is reserved for a "
                                     "later unknown weekly signal. Rebook the portfolios after omitting each calendar month.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    main(parser.parse_args().baseline_cache)
