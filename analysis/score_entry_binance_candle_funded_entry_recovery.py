"""Test close-confirmed recovery from an adverse move before funded Binance entries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import score_entry_binance_candle_funded_downside_rank as downside
import score_entry_binance_candle_funded_entry_timing as timing
import score_entry_binance_candle_funded_persistent_loss as persistent
import score_entry_binance_candle_funded_score_order_gate as order_gate
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, observed_target
from simulation_review import write_json


OUT = timing.OUT.with_stem("score_entry_binance_candle_funded_entry_recovery")
AUDIT = timing.audit
ADVERSE_PCT = .75
RECOVERY_FRACTION = .50
FIXED, WAIT, RECOVERY, FALLBACK = "fixed_5m", "triggered_15m", "recovery_only", "recovery_or_15m"


def entry_offsets(path, side):
    sign = 1. if side == "LONG" else -1.
    moves = sign * 100. * (path[:timing.LAST - 1, 1] / path[0, 0] - 1.)
    signal_moves = moves[:timing.BASE - 1]
    real = path[:len(moves), 2] > 0.
    if not real[0] or not real[timing.BASE - 2]:
        return None
    if signal_moves[-1] > -ADVERSE_PCT:
        return {name: timing.BASE for name in (FIXED, WAIT, RECOVERY, FALLBACK)}
    recovery = None
    for offset in range(timing.BASE + 1, timing.LAST + 1):
        previous, latest = offset - 3, offset - 2
        trough = moves[:previous][real[:previous]].min()
        if real[previous] and real[latest] and moves[latest] > moves[previous] > trough * (1. - RECOVERY_FRACTION):
            recovery = offset
            break
    return {FIXED: timing.BASE, WAIT: timing.LAST, RECOVERY: recovery,
            FALLBACK: recovery if recovery is not None else timing.LAST}


def original_positions(receipt_dir):
    session, session_hash = persistent.read_book(receipt_dir)
    source = downside.OUT.read_bytes()
    saved = json.loads(source)
    if (saved["admission_report_sha256"] != session_hash
            or saved["high_score_report_sha256"] != sha256(order_gate.OUT.read_bytes()).hexdigest()):
        raise ValueError("The fixed cohort evidence changed")
    high = pd.DataFrame(saved["scored_positions"])
    high = high.loc[high.cohort.isin((downside.NATIVE_TRAIN, downside.NATIVE_TEST)),
                    ["signal_at", "contract", "cohort", "market_regime", "verdict", "probability", "net_pct"]].copy()
    contracts = json.loads((timing.minute.archive.ROOT / "history_binance/_symbols.json").read_text(encoding="utf-8-sig"))
    high["ticker"] = high.contract.map({contract: record["coin"] for contract, record in contracts.items()})
    high["signal_at"] = pd.to_datetime(high.signal_at, format="ISO8601")
    high["timestamp"] = high.signal_at + timing.BASE * timing.MINUTE
    high["complete_at"] = high.timestamp + timing.HOLD * timing.MINUTE
    high["block_start"] = high.signal_at.dt.to_period("M").dt.start_time
    book = pd.concat([session, persistent.early.position_index(high)]).sort_index()
    if book.net_pct.isna().any() or book.ticker.isna().any() or book.signal_at.diff().dropna().lt(timing.HOLD * timing.MINUTE).any():
        raise ValueError("The original fixed positions must have verified outcomes and nonoverlapping four-hour windows")
    return book, sha256(source).hexdigest()


def reserve_windows(book):
    accepted = []
    next_entry = pd.Timestamp.min
    for row in book.itertuples():
        if row.timestamp >= next_entry:
            accepted.append(row.Index)
            next_entry = row.signal_at + (timing.LAST + timing.HOLD) * timing.MINUTE
    return book.loc[accepted]


def price_entries(book, paths):
    def process(row):
        path = paths.get(row.Index)
        if path is None:
            return row.Index, None, "Missing complete minute path"
        offsets = entry_offsets(path, row.verdict)
        if offsets is None:
            return row.Index, None, "No trades at the signal reference or last observed minute"
        _, estimate = timing.entry_returns(pd.Series([row.verdict]), path[timing.BASE, 0],
                                          path[timing.BASE + timing.HOLD - 1, 1])
        if pd.notna(row.price_net_pct) and not np.isclose(estimate.iat[0], row.price_net_pct, atol=1e-10, rtol=0.):
            raise ValueError(f"Minute quotes disagree with the original price return for {row.Index}")
        values = {timing.BASE: row.net_pct, None: np.nan}
        if offsets[WAIT] != timing.BASE:
            try:
                _, events = timing.fetch_events(row.contract, row.signal_at - timing.MAX_PRIOR_AGE,
                                                row.signal_at + (timing.HOLD + timing.LAST) * timing.MINUTE + AUDIT.CASH.OUTSIDE)
                for offset in set(offsets.values()) - values.keys():
                    payment = timing.position(row, path, events, offset)
                    values[offset] = payment["net_pct"]
                    if payment["error"]:
                        return row.Index, None, payment["error"]
                fixed = timing.position(row, path, events, timing.BASE)
                if not np.isclose(fixed["net_pct"], row.net_pct, atol=1e-10, rtol=0.):
                    return row.Index, None, fixed["error"] or "Funding differs from the original fixed entry"
            except (requests.RequestException, ValueError) as failure:
                return row.Index, None, str(failure)
        return row.Index, {name: values[offset] for name, offset in offsets.items()}, None

    with ThreadPoolExecutor(max_workers=5) as pool:
        priced = list(pool.map(process, book.itertuples()))
    records = {key: values for key, values, _ in priced if values is not None}
    errors = [{"signal_at_kst": key[0].isoformat(), "contract": key[1], "reason": reason}
              for key, _, reason in priced if reason is not None]
    return pd.DataFrame(list(records.values()), index=book.index[book.index.isin(records)],
                        columns=[FIXED, WAIT, RECOVERY, FALLBACK]), errors


def evaluate(rows, name):
    def compare(sample):
        filled = sample[name].dropna()
        fixed = sample.loc[filled.index, FIXED]
        result = observed_target(filled)
        return {"trial": result, "fixed_on_same_fills": observed_target(fixed),
                "fixed_all_slots": observed_target(sample[FIXED]),
                "net_delta_same_fills_pct": float(filled.sum() - fixed.sum()),
                "net_delta_all_slots_pct": float(filled.sum() - sample[FIXED].sum()),
                "large_losses_avoided_same_fills": int(fixed.le(-8.).sum() - filled.le(-8.).sum())}

    annual = compare(rows)
    omissions = {month.isoformat(): compare(rows.loc[rows.block_start.ne(month)])
                 for month in sorted(rows.block_start.unique())}
    passed = (annual["trial"]["n"] >= MIN_CALIBRATION and len(omissions) >= 3
              and all(item["trial"]["meets_55_and_positive_net_in_this_sample"] and item["net_delta_all_slots_pct"] > 0.
                      and item["net_delta_same_fills_pct"] > 0.
                      for item in (annual, *omissions.values())))
    return {**annual, "omitting_each_month": omissions, "passes_55_profit_and_improvement": bool(passed)}


def run(receipt_dir):
    book, source_hash = original_positions(receipt_dir)
    spaced = reserve_windows(book)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    paths, coverage = timing.quote_paths(spaced, observed=observed)
    values, errors = price_entries(spaced, paths)
    results = {}
    for (year, cohort), offered in spaced.groupby([spaced.signal_at.dt.year, "cohort"]):
        rows = offered.join(values, how="inner", validate="one_to_one")
        full = int((book.signal_at.dt.year.eq(year) & book.cohort.eq(cohort)).sum())
        rules = {name: evaluate(rows, name) for name in (WAIT, RECOVERY, FALLBACK)}
        qualified = [name for name, result in rules.items() if result["passes_55_profit_and_improvement"]]
        results[f"{year}/{cohort}"] = {"original_signals": full, "reserved_slots": len(offered), "verified_slots": len(rows),
                                      "rules": rules, "qualified_rules": qualified if len(rows) == len(offered) else []}
    write_json(OUT, {"observed_at_kst": observed.isoformat(), "cohort_evidence_sha256": source_hash,
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "realized_win_floor": TARGET,
                     "maximum_entry_delay_minutes": timing.LAST, "hold_minutes": timing.HOLD,
                     "adverse_pct": ADVERSE_PCT, "recovery_fraction": RECOVERY_FRACTION,
                     "minute_coverage": coverage, "unverified": errors, "results": results,
                     "protocol": ("Reserve signal slots through the latest possible exit before testing outcomes. At minute five, "
                                  "wait if the last observable close has moved adversely from the signal open. Buy or sell after "
                                  "two improving closes above half the prior adverse excursion, with one full intervening minute. "
                                  "Compare skipping unconfirmed orders, using a fixed late entry, and using the late entry only as "
                                  "a fallback. Every actually filled trial holds 240 minutes with its own funding.")})
    print(f"Repriced {len(values)} of {len(spaced)} reserved slots across {len(results)} year/cohort groups", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funding-receipts", required=True, type=Path)
    run(parser.parse_args().funding_receipts)
