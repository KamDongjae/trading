"""Test funded intraminute exits on the same causally admitted high-score trades."""
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_entry_and_exit as exits
import score_entry_binance_candle_funding_causal_tail as tail
from score_entry_net_policy_audit import TARGET
from simulation_review import write_json


TIMING = exits.timing
AUDIT = TIMING.audit
OUT = exits.OUT.with_stem("score_entry_binance_candle_funded_tail_exits")
STOPS = (3., 5., 7.)
TAKES = (3., 5., 8.)
POLICIES = {"hold_4h": {}, **{f"stop_{s:g}": {"stop": s} for s in STOPS},
            **{f"take_{t:g}": {"take": t} for t in TAKES},
            **{f"stop_{s:g}_take_{t:g}": {"stop": s, "take": t} for s in STOPS for t in TAKES}}
MEDIAN = "prior_quantile_0.50"


def check_same_trades(reference, candidate):
    if not reference.index.equals(candidate.index):
        raise ValueError("Exit recipes must preserve each exact admitted instrument and direction")
    if not reference[["timestamp", "complete_at"]].equals(candidate[["timestamp", "complete_at"]]):
        raise ValueError("Exit recipes must preserve the entry prices' times and reserved four-hour positions")


def result(reference, candidate):
    check_same_trades(reference, candidate)
    report = TIMING.compare(reference, candidate)
    return {"baseline": report["original"], "exit_policy": report["new_entry"],
            "net_delta_pct": report["matched_net_delta_pct"], "omit_each_month": report["omit_each_month"],
            "losses_avoided": int(reference.net_pct.le(0.).sum() - candidate.net_pct.le(0.).sum()),
            "large_losses_avoided": int(reference.net_pct.le(-8.).sum() - candidate.net_pct.le(-8.).sum()),
            "exit_reasons": candidate.exit_reason.value_counts().to_dict(),
            "ambiguous_funding": int(candidate.ambiguous_funding.sum()), "same_barriers_minute": int(candidate.same_bar.sum()),
            "passed": report["passed"]}


def selected_exits(held, broader, prices, *, freeze):
    picks, receipts = [], []
    for month, rows in held.groupby("block_start", sort=True):
        boundary = tail.TEST if freeze else month
        past = AUDIT.recent(broader, boundary)
        decisions = {}
        for side, group in rows.groupby("verdict"):
            side_history = past.loc[past.verdict.eq(side)]
            pooled_rule = TIMING.learn(side_history, prices)
            for state, offers in group.groupby("market_regime"):
                local = side_history.loc[side_history.market_regime.eq(state)]
                support = tail.supported(local)
                history = local if support else side_history
                policy = (TIMING.learn(local, prices) if support else pooled_rule) or TIMING.FIXED
                picks.append(prices[policy].loc[offers.index])
                decisions[f"{state}/{side}"] = {"policy": policy, "history_scope": "regime_side" if support else "side",
                                                "prior_positions": len(history), "latest_prior_exit_kst": (
                                                    history.complete_at.max().isoformat() if len(history) else None),
                                                "assigned_positions": len(offers)}
        receipts.append({"month_kst": month.isoformat(), "training_boundary_kst": boundary.isoformat(), "decisions": decisions})
    return pd.concat(picks).loc[held.index], receipts


def main(args):
    source = json.loads(tail.OUT.read_bytes())
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    if refs != source["references"] or (AUDIT.FEE, AUDIT.SLIP) != (source["fee_per_side"], source["slippage_per_side"]):
        raise ValueError("The exit trial must reuse the verified entry calendar and full cost basis")
    rated, _ = AUDIT.forecast(ledger, "probability")
    enrolled = AUDIT.execute(rated.loc[rated.calibrated.ge(TARGET)], "calibrated")
    book = tail.quantile_archive(enrolled).loc[lambda data: data.probability.ge(TARGET)]
    book = book.set_index(AUDIT.ACTION, drop=False).rename_axis(["clock_key", "contract_key", "side_key"])
    threshold = book[f"regime_side/{MEDIAN}"].fillna(book[f"side/{MEDIAN}"])
    held = book.loc[book.signal_at.ge(tail.TEST) & book.probability.ge(threshold)]
    published = source["predefined_quantile_comparisons_without_past_performance_gate"][MEDIAN]["result"]
    if AUDIT.quality(held) != published:
        raise ValueError("The median signal must reproduce before applying any new exit policy")
    paths, coverage = TIMING.quote_paths(book, include_ranges=True)
    variants, errors = exits.price(book, paths, entry_rules=(TIMING.FIXED,), exit_rules=POLICIES)
    baseline = variants[TIMING.FIXED].loc[book.index.intersection(variants[TIMING.FIXED].index)]
    if errors or not baseline.index.equals(book.index) or not np.allclose(baseline.net_pct, book.net_pct, atol=1e-10, rtol=0.):
        raise ValueError(f"The original funded close must reconcile for all {len(book)} clocks. "
                         f"Confirmed {len(baseline)} clocks with {len(errors)} funding errors.")
    held = baseline.loc[held.index]
    raw_55 = baseline.loc[baseline.signal_at.ge(tail.TEST)]
    diagnostic = {}
    for label, original in (("median_entries", held), ("all_raw_55", raw_55)):
        diagnostic[label] = {policy: result(original, arm.loc[original.index]) for policy, arm in variants.items()}
    walkforward = {}
    for name, freeze in (("frozen_pre_2026", True), ("monthly_walk_forward", False)):
        strategy, decisions = selected_exits(held, baseline, variants, freeze=freeze)
        walkforward[name] = {"result": result(held, strategy), "decisions": decisions}
    write_json(OUT, {"references": refs, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "entry_delay_minutes": TIMING.BASE, "max_hold_minutes": TIMING.HOLD,
                     "exact_repriced_clocks": len(baseline), "minute_coverage": coverage, "policies": POLICIES,
                     "held_median_clock_ids": [clock.isoformat() for clock in held.signal_at],
                     "diagnostic_grid": diagnostic, "selected_with_earlier_outcomes": walkforward,
                     "protocol": ("Keep instrument, direction, fill and four-hour capital slot fixed. Reconcile the original full hold, "
                         "then price net brackets on traded minute OHLC with adverse gaps and stop-first handling. Use exact funding while "
                         "open and the worse outcome when the exit minute and funding timestamp coincide. Train on earlier paid raw-55 "
                         "positions only. Test on the causal median-score admissions; the static grid is descriptive.")})
    print("Matched median entry clocks", len(held), "of", len(raw_55), "raw-55 validation clocks", flush=True)


if __name__ == "__main__":
    main(AUDIT.argument_parser(__doc__, include_audit_only=False).parse_args())
