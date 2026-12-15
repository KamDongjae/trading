"""Test confirmed index-driven exits against identical funded Binance entry clocks."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import score_entry_binance_candle_funded_early_exits as early
import score_entry_binance_candle_funded_persistent_loss as persistent
import score_entry_binance_candle_funded_premium_tail as premium
import score_entry_binance_candle_funded_vwap_direction as direction
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


AUDIT = direction.AUDIT
OUT = premium.OUT.with_stem("score_entry_binance_candle_funded_index_exits")
FIXED = early.FIXED
HOLD_MINUTES = 240
CONFIRMATION_MINUTES = 3
JUMP_WINDOW = 10
DECISION_BUFFER_MINUTES = 1
POLICIES = {
    FIXED: ("hold", None),
    "traded_3_closes_minus_5": ("traded", 5.),
    "index_3_closes_minus_3": ("index", 3.),
    "index_3_closes_minus_5": ("index", 5.),
    "index_3_closes_minus_8": ("index", 8.),
    "both_3_closes_minus_5": ("both", 5.),
    "traded_fast_adverse_reversal": ("traded_jump", 3.),
    "index_fast_adverse_reversal": ("index_jump", 3.),
}


def read_index_paths(book, cache):
    ledger = json.loads(cache.read_bytes()) if cache.is_file() else {}

    def read(row):
        key = f"{row.contract}/{row.timestamp.isoformat()}/{row.complete_at.isoformat()}"
        try:
            if key in ledger:
                levels = np.asarray(ledger[key], dtype=float)
            else:
                levels = np.array([])
            if levels.shape != (HOLD_MINUTES + 1,) or not np.isfinite(levels).all() or (levels <= 0.).any():
                candles = premium.read_window(premium.INDEX, "pair", row.contract, row.timestamp, row.complete_at)
                levels = np.r_[candles[0, 0], candles[:, 3]]
                if (levels <= 0.).any():
                    raise ValueError("The official index requires positive price levels")
            return row.Index, key, levels, None
        except (requests.RequestException, ValueError) as error:
            return row.Index, key, None, str(error)

    found, errors = {}, []
    print("Checking official index paths for", len(book), "fixed positions", flush=True)
    with ThreadPoolExecutor(max_workers=7) as pool:
        for count, (index, key, levels, error) in enumerate(pool.map(read, book.itertuples()), 1):
            if levels is not None:
                found[index] = levels
                ledger[key] = levels.tolist()
            else:
                errors.append({"key": key, "error": error})
            if count % 100 == 0:
                print("Closed index windows checked", count, "of", len(book), flush=True)
                write_json(cache, ledger)
    write_json(cache, ledger)
    return found, errors


def filled_exit(bars, minutes, index, side, source, threshold):
    if source == "hold":
        return float(bars[-1, 3]), HOLD_MINUTES, "held_4h"
    traded = np.full(HOLD_MINUTES + 1, np.nan)
    traded[0] = bars[0, 0]
    traded[minutes] = bars[:, 3]
    adverse_index = 100. * side * (index[1:] / index[0] - 1.)
    adverse_traded = 100. * side * (traded[1:] / traded[0] - 1.)
    if source.endswith("_jump"):
        levels = index if source == "index_jump" else traded
        cumulative = adverse_index if source == "index_jump" else adverse_traded
        move = 100. * side * (levels[JUMP_WINDOW + 1:] / levels[1:-JUMP_WINDOW] - 1.)
        hits = np.flatnonzero((move <= -threshold) & (cumulative[JUMP_WINDOW:] <= -2.)) + JUMP_WINDOW + 1
    else:
        breach = adverse_index <= -threshold if source == "index" else adverse_traded <= -threshold
        if source == "both":
            breach &= adverse_index <= -threshold
        counts = np.convolve(breach.astype(int), np.ones(CONFIRMATION_MINUTES, dtype=int), mode="valid")
        hits = np.flatnonzero(counts == CONFIRMATION_MINUTES) + CONFIRMATION_MINUTES
    if len(hits):
        # An elapsed minute is a closed bar. Fill can use a later traded open, never the confirming close.
        earliest_open = hits[0] + DECISION_BUFFER_MINUTES
        location = np.searchsorted(minutes, earliest_open + 1, side="left")
        if location < len(bars):
            return float(bars[location, 0]), int(minutes[location]), source
    return float(bars[-1, 3]), HOLD_MINUTES, "held_4h"


def replay(book, trade_paths, index_paths):
    output = {}
    for label, (source, threshold) in POLICIES.items():
        rules = []
        for key, row in book.iterrows():
            bars, minutes = trade_paths[key]
            side = 1. if row.verdict == "LONG" else -1.
            exit_price, exit_minute, reason = filled_exit(bars, minutes, index_paths[key], side, source, threshold)
            price_net = early.stop.net_at_price(bars[0, 0], exit_price, side)
            rules.append((price_net, exit_minute, reason, exit_minute - 1 if reason != "held_4h" else HOLD_MINUTES))
        frame = pd.DataFrame(rules, index=book.index, columns=["price_net_pct", "exit_minute", "exit_reason", "elapsed_minutes"])
        output[label] = book.drop(columns="price_net_pct").join(frame, validate="one_to_one").assign(both_barriers=False)
    if not np.allclose(output[FIXED].price_net_pct, book.price_net_pct, atol=1e-10, rtol=0.):
        raise ValueError("The same traded futures minute prices must reproduce the original four-hour net price return")
    to_query = book.index[np.any([value.exit_reason.ne("held_4h").to_numpy() for value in output.values()], axis=0)]
    events, funding_errors = early.funding_events(book.loc[to_query], trade_paths)
    for label, rows in output.items():
        held = rows.exit_reason.eq("held_4h")
        bounds = pd.DataFrame([early.replay_funding_bounds(row, events.get(key)) for key, row in rows.iterrows()],
                              columns=["lower", "upper", "ambiguous"], index=rows.index)
        bounds.loc[held, ["lower", "upper"]] = np.column_stack([rows.loc[held, "funding_pct"]] * 2)
        bounds.loc[held, "ambiguous"] = False
        output[label] = rows.assign(net_pct=rows.price_net_pct + bounds.lower,
                                    optimistic_net_pct=rows.price_net_pct + bounds.upper,
                                    ambiguous_funding=bounds.ambiguous)
    if not np.allclose(output[FIXED].net_pct, book.net_pct, atol=1e-10, rtol=0.):
        raise ValueError("The fixed position must match the original funding-adjusted payout")
    return output, funding_errors


def summarize(test, variants, training):
    adaptive, decisions = persistent.adaptive(training, test, variants)
    result = {}
    for name, rows in {**variants, "chosen_from_earlier_context": adaptive}.items():
        matched = rows.reindex(test.index).dropna(subset=["net_pct"])
        result[name] = {**persistent.compare(test, rows, variants[FIXED]),
                        "mean_hold_minutes": float(matched.elapsed_minutes.mean()) if len(matched) else None,
                        "by_regime_and_side": {f"{regime}/{side}": persistent.compare(group, rows, variants[FIXED])
                                               for (regime, side), group in test.groupby(["market_regime", "verdict"])}}
    return {"rules": result, "prior_policy_choices": decisions}


def describe_tail(book, variants):
    tail = book.loc[book.cohort.eq(premium.downside.NATIVE_TEST) & book.net_pct.le(premium.LOSS)]
    cases = []
    for key, row in tail.iterrows():
        ident = {"contract": row.contract, "side": row.verdict, "signal_at_kst": row.signal_at.isoformat(),
                 "fixed_4h_net_pct": row.net_pct}
        cases.append({**ident, "rules": {
            name: {"net_pct": float(path.at[key, "net_pct"]) if key in path.index and pd.notna(path.at[key, "net_pct"]) else None,
                   "hold_minutes": int(path.at[key, "elapsed_minutes"]) if key in path.index else None}
            for name, path in variants.items()}})
    return cases


def same_score_transfer(test):
    return test.loc[~test.cohort.isin(direction.TRAIN_COHORTS) & test.probability.ge(TARGET)]


def run(args):
    rows, refs, digest = direction.load_book(args)
    book = early.position_index(rows)
    source = premium.OUT.read_bytes()
    baseline = json.loads(source)
    if baseline["references"] != refs or baseline["offered"] != book.cohort.value_counts().to_dict():
        raise ValueError("Index exit testing must preserve the contracts and funded clocks used in loss attribution")
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    with ThreadPoolExecutor(max_workers=2) as pool:
        trade_job = pool.submit(AUDIT.CASH.archive.BRACKETS.minute_paths, book, observed=observed)
        index_job = pool.submit(read_index_paths, book, args.index_cache)
        trade_paths, quote_coverage = trade_job.result()
        index_paths, index_errors = index_job.result()
    complete = book.loc[book.index.isin(trade_paths) & book.index.isin(index_paths)]
    variants, funding_errors = replay(complete, trade_paths, index_paths)
    training = complete.loc[complete.cohort.isin(direction.TRAIN_COHORTS)]
    test = book.loc[book.signal_at.ge(direction.BOUNDARY)]
    results = {name: summarize(positions, variants, training) for name, positions in test.groupby("cohort")}
    relevant = same_score_transfer(test)
    if len(relevant):
        results["independent_scores_55_or_higher"] = summarize(relevant, variants, training)
    write_json(OUT, {"references": refs, "admission_report_sha256": digest, "premium_attribution_sha256": sha256(source).hexdigest(),
                     "observed_at_kst": observed.isoformat(), "index_source": premium.INDEX, "entry_delay_minutes": 5,
                     "slot_minutes": HOLD_MINUTES, "realized_win_floor": TARGET, "fee_per_side": AUDIT.FEE,
                     "slippage_per_side": AUDIT.SLIP, "confirmation_minutes": CONFIRMATION_MINUTES,
                     "decision_buffer_minutes": DECISION_BUFFER_MINUTES, "rules": POLICIES,
                     "offered": book.cohort.value_counts().to_dict(), "index_and_futures_verified": complete.cohort.value_counts().to_dict(),
                     "futures_quote_coverage": quote_coverage, "index_errors": index_errors, "funding_timestamp_errors": funding_errors,
                     "high_score_severe_loss_cases": describe_tail(book, variants), "results": results,
                     "protocol": ("Every entry, side and reserved four-hour slot stays fixed. Confirm a threshold or rapid "
                                  "adverse move from closed index or traded minute prices, then model the next eligible futures open "
                                  "after a one-minute buffer. Reuse exact funding on full holds and use the adverse end of any "
                                  "funding ambiguity on earlier exits. Choose context-specific policies only from earlier funded "
                                  "trades. Compare the original fixed four-hour win rate with each policy's win rate by exit.")})
    print("Checked index-triggered exits on", len(complete), "of", len(book), "original funded positions", flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--index-cache", type=Path, required=True)
    run(parser.parse_args())
