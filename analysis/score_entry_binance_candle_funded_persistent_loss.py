"""Compare persistent adverse-close exits on the same funded Binance entries."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_context_replay as context
import score_entry_binance_candle_funded_early_exits as early
import score_entry_binance_candle_funded_session_admission as admission
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


AUDIT, STOP = admission.AUDIT, early.stop
OUT = admission.OUT.with_stem("score_entry_binance_candle_funded_persistent_loss")
FIXED = early.FIXED
RECEIPTS = (*context.ARCHIVES.values(), "session_movement_2025_2026", "session_direction_2026", "balanced_2026_holdout")
POLICIES = {FIXED: {}, "intraminute_stop_5": {"stop": 5.},
            "five_closes_below_minus_4": {"limit": 4., "window": 5, "required": 5},
            "five_closes_below_minus_6": {"limit": 6., "window": 5, "required": 5},
            "eight_of_ten_closes_below_minus_4": {"limit": 4., "window": 10, "required": 8}}
FIRST_CONFIRMATION_MINUTE = 10


def simulate(bars, minutes, side, atr, *, stop=None, limit=None, window=None, required=None):
    if limit is None:
        return STOP.simulate(bars, minutes, side, atr, stop=stop)
    scheduled = np.zeros(int(minutes[-1]), dtype=bool)
    breaches = np.zeros(len(scheduled), dtype=bool)
    scheduled[minutes - 1] = True
    breaches[minutes - 1] = STOP.net_at_price(bars[0, 0], bars[:, 3], side) <= -limit
    observed = np.convolve(scheduled, np.ones(window, dtype=int), mode="valid")
    under = np.convolve(breaches, np.ones(window, dtype=int), mode="valid")
    ends = np.arange(window, len(scheduled) + 1)
    hits = ends[(ends >= FIRST_CONFIRMATION_MINUTE) & (observed == window) & (under >= required) & breaches[ends - 1]]
    if len(hits):
        fill = np.searchsorted(minutes, hits[0], side="right")
        if fill < len(bars):
            return float(bars[fill, 0]), int(minutes[fill]), "persistent_adverse_closes", False
    return float(bars[-1, 3]), int(minutes[-1]), "held_4h", False


def read_book(receipt_dir):
    source = admission.OUT.read_bytes()
    report = json.loads(source)
    if (report["fee_per_side"], report["slippage_per_side"], report["entry_delay_minutes"], report["hold_minutes"]) != (AUDIT.FEE, AUDIT.SLIP, 5, 240):
        raise ValueError("The exit study must preserve the original entry timing and transaction costs")
    rows = pd.DataFrame(report["observations"])
    fields = ["signal_at", "contract", "funding_pct", "payments_while_open", "verdict", "mark_open_estimates"]
    receipts = pd.concat([pd.DataFrame(json.loads((receipt_dir / f"{name}_receipts.json").read_bytes())["receipts"])[fields]
                          for name in RECEIPTS], ignore_index=True)
    if not receipts.verdict.eq("LONG").all() or not receipts.mark_open_estimates.eq(0).all():
        raise ValueError("The baseline needs original funding receipts without estimated marks")
    rows = rows.merge(receipts.drop(columns=["verdict", "mark_open_estimates"]), on=["signal_at", "contract"], validate="one_to_one")
    if len(rows) != len(report["observations"]):
        raise ValueError("Missing full-position funding receipts")
    for field in ("signal_at", "timestamp", "complete_at", "block_start"):
        rows[field] = pd.to_datetime(rows[field], format="ISO8601")
    paid = rows.funding_pct.where(rows.verdict.eq("LONG"), -rows.funding_pct * (1. + AUDIT.SLIP) / (1. - AUDIT.SLIP))
    return early.position_index(rows.assign(funding_pct=paid, price_net_pct=rows.net_pct - paid, log_atr=0.)), sha256(source).hexdigest()


def quote_exits(book, observed):
    paths, coverage = AUDIT.CASH.archive.BRACKETS.minute_paths(book, observed=observed)
    if len(paths) != len(book):
        raise ValueError(f"The minute archive repriced {len(paths)} of {len(book)} original positions: {coverage['missing_archive_days']}")
    flags = pd.Series(False, index=book.index)
    with_atr = book.assign(atr_pct=1.)
    for plan, parameters in POLICIES.items():
        if plan != FIXED:
            decisions = STOP.apply_exits(with_atr, paths, parameters, simulator=simulate)
            flags |= decisions.exit_reason.ne("held_4h")
    events, problems = early.funding_events(book.loc[flags], paths)
    variants, reconciled = early.funded_exits(book, paths, events, policies=POLICIES, simulator=simulate)
    if len(reconciled) != len(book):
        raise ValueError("The four-hour reference did not reproduce for every entry")
    return variants, coverage, problems


def compare(rows, trial, fixed):
    report = early.compare(rows, trial, fixed)
    left, right = fixed.loc[rows.index], trial.loc[rows.index]
    matched = left.net_pct.notna() & right.net_pct.notna()
    right, left = right.loc[matched], left.loc[matched]
    return {**report, "large_losses_avoided": int(left.net_pct.le(-8.).sum() - right.net_pct.le(-8.).sum()),
            "fixed_winners_lost": int((left.net_pct.gt(0) & right.net_pct.le(0)).sum()),
            "fixed_losses_turned_into_wins": int((left.net_pct.le(0) & right.net_pct.gt(0)).sum())}


def adaptive(history, test, variants):
    choices, audit = [], []
    for boundary, batch in test.groupby("block_start"):
        past = admission.in_scope(history, boundary)
        rules = {}
        for (state, side), rows in batch.groupby(["market_regime", "verdict"]):
            prior = past.loc[past.market_regime.eq(state) & past.verdict.eq(side)]
            name = early.select(prior, variants) or FIXED
            choices.append(variants[name].loc[rows.index])
            rules[f"{state}/{side}"] = {"prior_closed": len(prior), "rule": name,
                                       "latest_exit": prior.complete_at.max().isoformat() if len(prior) else None}
        audit.append({"month": boundary.isoformat(), "rules": rules})
    return pd.concat(choices).reindex(test.index) if choices else test.iloc[:0], audit


def run(receipt_dir):
    book, source_hash = read_book(receipt_dir)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    variants, coverage, errors = quote_exits(book, observed)
    later = book.loc[book.signal_at.ge(admission.FIRST_TEST)]
    session_history = book.loc[book.cohort.eq("session")]
    results = {}
    for name, rows in later.groupby("cohort"):
        selected, audit = adaptive(session_history, rows, variants)
        variants_for_rows = {**variants, "chosen_from_earlier_session_outcomes": selected}
        score_arms, _ = admission.walk(session_history, rows)
        above_prior = score_arms["prior_median_score"]
        results[name] = {"monthly_policy_decisions": audit,
                         "all_2026_entries": {key: compare(rows, outcome, variants[FIXED]) for key, outcome in variants_for_rows.items()},
                         "above_prior_median": {key: compare(above_prior, outcome, variants[FIXED]) for key, outcome in variants_for_rows.items()},
                         "same_entries_by_regime": {state: {key: compare(group, outcome, variants[FIXED]) for key, outcome in variants_for_rows.items()}
                                                    for state, group in rows.groupby("market_regime")}}
    write_json(OUT, {"admission_report_sha256": source_hash, "observed_at_kst": observed.isoformat(), "full_hold_reconciled": len(book),
                     "minute_coverage": coverage, "funding_timestamp_errors": errors,
                     "entry_delay_minutes": 5, "slot_minutes": 240, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "rules": POLICIES, "earliest_confirmation_minute": FIRST_CONFIRMATION_MINUTE, "results_2026": results,
                     "protocol": ("Hold instrument, entry, side and reserved four-hour slot fixed. Compare an intraminute net stop with "
                                  "persistent cost-adjusted losses established by completed traded-minute closes. A confirmed signal "
                                  "can fill at the next traded open. Missing minutes do not count as confirmation. Use exact paid "
                                  "funding and the adverse case when funding falls inside the exit minute. Choose any adaptive "
                                  "rule from earlier settled session outcomes only; reuse the separate pre-entry studies as transfer books.")})
    print("Verified fixed four-hour positions", len(book), "including", len(later), "in 2026", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt-dir", type=Path, required=True)
    run(parser.parse_args().receipt_dir)
