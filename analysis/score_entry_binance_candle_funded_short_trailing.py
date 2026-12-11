"""Test close-confirmed trailing exits with exact funding on fixed four-hour shorts."""
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_tail_exits as tail
from score_entry_binance_candle_funding_causal_tail import TEST
from score_entry_net_policy_audit import TARGET
from simulation_review import write_json


AUDIT, TIMING, EXITS = tail.AUDIT, tail.TIMING, tail.exits
OUT = tail.OUT.with_stem("score_entry_binance_candle_funded_short_trailing")
POLICIES = {"hold_4h": {}, "lock_1_5_after_3": {"activate": 3., "lock": 1.5},
            "trail_2_back_1": {"activate": 2., "giveback": 1.},
            "trail_3_back_1_5": {"activate": 3., "giveback": 1.5},
            "trail_4_back_2": {"activate": 4., "giveback": 2.},
            "stop_7_trail_3_back_2": {"activate": 3., "giveback": 2., "initial_stop": 7.}}


def simulate(bars, minutes, side, atr, *, activate, giveback=None, lock=None, initial_stop=None):
    """Move the stop using only the previously completed traded minute's close."""
    entry = bars[0, 0]
    stop = EXITS.stop
    closed = stop.net_at_price(entry, bars[:, 3], side)
    previous_peak = np.r_[-np.inf, np.maximum.accumulate(closed[:-1])]
    activated = previous_peak >= activate
    start_floor = -initial_stop if initial_stop is not None else -np.inf
    protected = previous_peak - giveback if giveback is not None else lock
    visible_floor = np.where(activated, np.maximum(start_floor, protected), start_floor)
    open_net = stop.net_at_price(entry, bars[:, 0], side)
    worst_net = stop.net_at_price(entry, bars[:, 2] if side == 1 else bars[:, 1], side)
    gaps = open_net <= visible_floor
    hits = np.flatnonzero(gaps | (worst_net <= visible_floor))
    if not len(hits):
        return bars[-1, 3], int(minutes[-1]), "held_4h", False
    first = hits[0]
    source = "locked" if activated[first] and lock is not None else "trailed" if activated[first] else "initial_stop"
    price = bars[first, 0] if gaps[first] else stop.level_for_net(entry, visible_floor[first], side)
    return price, int(minutes[first]), f"{source}_gap" if gaps[first] else source, False


def main(args):
    baseline_report = json.loads(tail.OUT.read_bytes())
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    if refs != baseline_report["references"] or (AUDIT.FEE, AUDIT.SLIP) != (baseline_report["fee_per_side"], baseline_report["slippage_per_side"]):
        raise ValueError("Trailing exits must preserve the reconciled funding and price cost archives")
    scored, _ = AUDIT.forecast(ledger, "probability")
    confirmed = AUDIT.execute(scored.loc[scored.calibrated.ge(TARGET)], "calibrated")
    booked = confirmed.loc[confirmed.verdict.eq("SHORT") & confirmed.probability.ge(TARGET)]
    booked = booked.set_index(AUDIT.ACTION, drop=False).rename_axis(["clock_key", "contract_key", "side_key"])
    paths, coverage = TIMING.quote_paths(booked, include_ranges=True)
    variants, failures = EXITS.price(booked, paths, entry_rules=(TIMING.FIXED,), exit_rules=POLICIES, simulator=simulate)
    base = variants[TIMING.FIXED]
    if failures or not base.index.equals(booked.index) or not np.allclose(base.net_pct, booked.net_pct, atol=1e-10, rtol=0.):
        raise ValueError(f"All {len(booked)} original funded positions must reconcile. Verified {len(base)}, failures {len(failures)}.")
    held = base.loc[base.signal_at.ge(TEST)]
    prior = baseline_report["diagnostic_grid"]["all_raw_55"][TIMING.FIXED]["baseline"]["verified"]
    if len(held) != prior["n"] or not np.isclose(held.net_pct.sum(), prior["sum_net_pct"], rtol=0., atol=1e-10):
        raise ValueError("The same 2026 raw-55 book must reproduce before rebooking exits")
    median = held.loc[held.signal_at.map(pd.Timestamp.isoformat).isin(baseline_report["held_median_clock_ids"])]
    fixed, learned = {}, {}
    for name, rows in (("raw_55", held), ("median_entries", median)):
        fixed[name] = {policy: tail.result(rows, variant.loc[rows.index]) for policy, variant in variants.items()}
    for name, freeze in (("pre_2026", True), ("monthly", False)):
        selected, receipts = tail.selected_exits(held, base, variants, freeze=freeze)
        learned[name] = {"raw_55": tail.result(held, selected), "median_entries": tail.result(median, selected.loc[median.index]),
                        "fit_receipts": receipts}
    write_json(OUT, {"references": refs, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "entry_delay_minutes": TIMING.BASE, "hold_minutes": TIMING.HOLD, "exact_positions": len(base),
                     "minute_coverage": coverage, "comparison_recipes": POLICIES, "fixed_policy_diagnostics": fixed,
                     "rules_chosen_from_earlier_outcomes": learned,
                     "protocol": ("Use the identical funded entry and reserve its four-hour slot. Establish a floor only after the previous "
                         "traded minute has closed, then use the worse traded open for gaps. Recompute cash paid before each exit and use "
                         "the worse case if funding coincides with an exit minute. Compare fixed lock and trailing alternatives, and separate "
                         "pre-2026 or monthly rules selected without the pending outcomes.")})
    print("Trailing exits compared on", len(held), "exact SHORT admissions and", len(median), "median admissions", flush=True)


if __name__ == "__main__":
    main(AUDIT.argument_parser(__doc__, include_audit_only=False).parse_args())
