"""Test close-confirmed entry timing with exactly four hours and audited USD-M funding."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import requests

import score_entry_binance_candle_funding_break_even as breakeven
import score_entry_binance_candle_funding_broader_calibration as audit
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_marginal_minute as minute
from score_entry_binance_funding_payments import MAX_PRIOR_AGE, cashflows, fetch_events
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


OUT = audit.OUTPUT.with_stem("score_entry_binance_candle_funded_entry_timing")
MINUTE = pd.Timedelta(minutes=1)
HOLD = 240
BASE = 5
LAST = 15
FIXED = "fixed_5m"
RULES = {FIXED: (BASE, None), "fixed_10m": (10, None), "fixed_15m": (15, None),
         "pullback_025_until_15m": (None, -.25), "pullback_050_until_15m": (None, -.50)}


def quote_paths(book, *, include_ranges=False, observed=None):
    canonical = book.assign(timestamp=book.signal_at)
    quoted, frames, keys, proof = minute.load_quote_windows(canonical, ranges=True, observed=observed)
    if not quoted.index.equals(book.index) or quoted.contract.ne(book.contract).any():
        raise ValueError("The archive must map each ticker to its original funded USD-M contract")
    paths = {}
    for index, row in book.iterrows():
        days = keys.get(index, ())
        if not days or any(day not in frames for day in days):
            continue
        bars = pd.concat([frames[day] for day in days]).reindex(pd.date_range(row.signal_at, periods=HOLD + LAST, freq="min"))
        fields = ["open", "close", "volume", "high", "low"] if include_ranges else ["open", "close", "volume"]
        prices = bars[fields].to_numpy(dtype=float)
        if not (np.isfinite(prices).all() and (prices[:, :2] > 0.).all() and (prices[:, 2] >= 0.).all()):
            continue
        if include_ranges and not ((prices[:, 3] >= prices[:, :2].max(axis=1)).all()
                                   and (prices[:, 4] > 0.).all() and (prices[:, 4] <= prices[:, :2].min(axis=1)).all()):
            raise ValueError("The archived entry window contains invalid intraminute highs or lows")
        paths[index] = prices
    return paths, proof


def fill_offset(path, side, rule):
    fixed, pullback = RULES[rule]
    if fixed is not None:
        return fixed
    sign = 1. if side == "LONG" else -1.
    reference = path[3, 1]
    for offset in range(BASE + 1, LAST + 1):
        # Leave one full minute between the observed close and the modeled entry open.
        if sign * 100. * (path[offset - 2, 1] / reference - 1.) <= pullback:
            return offset
    return None


def position(row, path, events, offset):
    if offset is None:
        return None
    close_index = offset + HOLD - 1
    entry, exit = path[offset, 0], path[close_index, 1]
    opened = row.signal_at + offset * MINUTE
    complete = opened + HOLD * MINUTE
    _, value = entry_returns(pd.Series([row.verdict]), entry, exit)
    price = float(value.iat[0])
    record = {"timestamp": opened, "complete_at": complete, "delay_minutes": offset, "price_net_pct": price}
    try:
        if min(path[offset, 2], path[close_index, 2]) <= 0.:
            raise ValueError("No traded price at a modeled fill boundary")
        funding = cashflows(row._replace(timestamp=opened, complete_at=complete, net_pct=price), entry, events, require_after=True)
        return {**record, "net_pct": funding["all_in_net_pct"], "funding_pct": funding["funding_pct"], "error": None}
    except (ValueError, KeyError) as failure:
        return {**record, "net_pct": np.nan, "funding_pct": np.nan, "error": str(failure)}


def price_variants(book, paths):
    available = book.loc[book.index.isin(paths)].dropna(subset=["net_pct"])

    def price(row):
        path = paths[row.Index]
        try:
            _, events = fetch_events(row.contract, row.signal_at - MAX_PRIOR_AGE,
                                     row.signal_at + (HOLD + LAST) * MINUTE + audit.CASH.OUTSIDE)
        except (requests.RequestException, ValueError) as failure:
            return row.Index, None, str(failure)
        trades = {rule: position(row, path, events, fill_offset(path, row.verdict, rule)) for rule in RULES}
        if not np.isclose(trades[FIXED]["net_pct"], row.net_pct, atol=1e-10, rtol=0.):
            return row.Index, None, "The fixed entry does not reproduce the original exact net return"
        return row.Index, trades, None

    with ThreadPoolExecutor(max_workers=5) as pool:
        priced = list(pool.map(price, available.itertuples()))
    accepted = {key: trades for key, trades, _ in priced if trades is not None}
    errors = [{"key": [index[0].isoformat(), *index[1:]], "reason": error} for index, _, error in priced if error]
    variants = {}
    for rule in RULES:
        changes = {key: paths[rule] for key, paths in accepted.items() if paths[rule] is not None}
        values = pd.DataFrame(changes.values(), index=pd.MultiIndex.from_tuples(changes, names=book.index.names),
                              columns=["timestamp", "complete_at", "delay_minutes", "price_net_pct", "net_pct", "funding_pct", "error"])
        original = book.loc[values.index].drop(columns=["timestamp", "complete_at", "price_net_pct", "net_pct", "funding_pct"])
        variants[rule] = original.join(values, validate="one_to_one")
    return variants, errors


def compare(reference, trial):
    filled = audit.BOOK(trial)
    baseline = reference.loc[filled.index]
    net = float(filled.net_pct.sum() - reference.net_pct.sum())
    omissions = {}
    for month in sorted(reference.block_start.unique()):
        revised = audit.BOOK(trial.loc[trial.block_start.ne(month)])
        control = reference.loc[reference.block_start.ne(month)]
        result = audit.quality(revised)
        omissions[month.isoformat()] = {"result": result, "total_net_delta_pct": float(revised.net_pct.sum() - control.net_pct.sum())}
    revised = audit.quality(filled)
    passed = (len(filled) >= MIN_CALIBRATION and len(omissions) >= 3 and audit.qualifies(revised) and net > 0.
              and all(audit.qualifies(item["result"]) and item["total_net_delta_pct"] > 0. for item in omissions.values()))
    return {"original": audit.quality(reference), "original_on_same_filled_signals": audit.quality(baseline),
            "new_entry": revised, "total_net_delta_pct": net,
            "matched_net_delta_pct": float(filled.net_pct.sum() - baseline.net_pct.sum()),
            "excluded_by_trigger_or_spacing": len(reference) - len(filled), "omit_each_month": omissions, "passed": bool(passed)}


def learn(history, variants):
    if len(history) < MIN_CALIBRATION or history.block_start.nunique() < 3:
        return None
    available = []
    for name, rows in variants.items():
        if name == FIXED:
            continue
        check = compare(history, rows.loc[rows.index.isin(history.index)])
        if check["passed"]:
            worst = min(i["total_net_delta_pct"] for i in check["omit_each_month"].values())
            available.append((worst, check["total_net_delta_pct"], name))
    return max(available)[-1] if available else None


def walk(reference, variants):
    chosen, receipts = [], []
    for month, offers in reference.loc[reference.signal_at.ge(breakeven.FIRST_TEST)].groupby("block_start", sort=True):
        prior = audit.recent(reference.assign(complete_at=reference.complete_at + (LAST - BASE) * MINUTE), month)
        decisions = {}
        for side, batch in offers.groupby("verdict"):
            past = prior.loc[prior.verdict.eq(side)]
            fallback = learn(past, variants)
            for state, rows in batch.groupby("market_regime"):
                local = past.loc[past.market_regime.eq(state)]
                support = len(local) >= MIN_CALIBRATION and local.block_start.nunique() >= 3
                selected = (learn(local, variants) if support else fallback) or FIXED
                chosen.append(variants[selected].loc[variants[selected].index.isin(rows.index)])
                decisions[f"{state}/{side}"] = {"policy": selected, "scope": "regime_side" if support else "side", "local_slots": len(local)}
        receipts.append({"month_kst": month.isoformat(), "latest_possible_training_exit_kst": prior.complete_at.max().isoformat() if len(prior) else None,
                         "decisions": decisions})
    return pd.concat(chosen), receipts


def main(args):
    source_bytes = breakeven.OUT.read_bytes()
    source = json.loads(source_bytes)
    ledger, refs, coverage = audit.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    fields = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
    if refs != source["references"] or tuple(source[key] for key in fields) != (audit.FEE, audit.SLIP, BASE, HOLD):
        raise ValueError("The execution test must reproduce the original funded calendar, fees and four-hour hold")
    scored, _ = audit.forecast(ledger, "probability")
    reference = audit.execute(scored.loc[scored.calibrated.ge(TARGET)], "calibrated")
    reference = reference.set_index(audit.ACTION, drop=False).rename_axis(["clock_key", "contract_key", "side_key"])
    paths, price_coverage = quote_paths(reference)
    variants, errors = price_variants(reference, paths)
    fixed = variants[FIXED]
    adaptive, receipts = walk(fixed, variants)
    annual = {}
    for year, source_group in reference.groupby(reference.signal_at.dt.year):
        ref = fixed.loc[fixed.signal_at.dt.year.eq(year)]
        sign = ref.verdict.map({"LONG": 1., "SHORT": -1.})
        flat_ratio = (1 - sign * audit.SLIP) / (1 + sign * audit.SLIP)
        flat_price_net = 100. * (sign * (flat_ratio - 1.) - audit.FEE * (1. + flat_ratio))
        gross_positive = ref.price_net_pct.gt(flat_price_net + 1e-10)
        annual[str(year)] = {"reference_slots": len(source_group), "exact_baseline_reconciled": len(ref),
                             "positive_gross_but_not_after_costs": int((gross_positive & ref.net_pct.le(0.)).sum()),
                             "rules": {name: compare(ref, variant.loc[variant.signal_at.dt.year.eq(year)]) for name, variant in variants.items()},
                             "monthly_adaptive": compare(ref, adaptive.loc[adaptive.signal_at.dt.year.eq(year)])}
    write_json(OUT, {"references": refs, "source_break_even_sha256": sha256(source_bytes).hexdigest(),
                     **{key: source[key] for key in fields}, "funding_coverage": coverage, "minute_paths": price_coverage,
                     "funding_errors": errors, "monthly_thresholds": receipts, "annual": annual,
                     "protocol": ("Freeze the calibrated-55 signal, instrument and direction. Either enter at a fixed later minute or "
                         "after a closed-minute pullback known a full minute before entry. Hold four hours from each actual simulated "
                         "entry and value its own exact funding events. Learn monthly context-specific entry timing only from prior "
                         "settlements and require 55%, positive net and stable month omissions.")})
    print("Reconciled fixed entries", len(fixed), "of", len(reference), flush=True)


if __name__ == "__main__":
    main(audit.argument_parser(__doc__, include_audit_only=False).parse_args())
