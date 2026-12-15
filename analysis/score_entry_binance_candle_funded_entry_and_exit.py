"""Reconcile a delayed entry with bracket exits inside the same four-hour risk window."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import requests

import score_entry_binance_candle_funded_entry_timing as timing
import score_entry_binance_candle_funding_broader_calibration as audit
import score_entry_binance_candle_net_stop as stop
from score_entry_binance_funding_payments import MAX_PRIOR_AGE, exit_funding_bounds, fetch_events, position_payments
from score_entry_context import entry_returns
from score_entry_net_policy_audit import TARGET
from simulation_review import write_json


OUT = timing.OUT.with_stem("score_entry_binance_candle_funded_entry_and_exit")
ENTRY = (timing.FIXED, "pullback_050_until_15m")
EXITS = {"hold_4h": {}, "take_8": {"take": 8.}, "stop_7": {"stop": 7.}, "take_8_stop_7": {"take": 8., "stop": 7.}}


def policy_name(entry, exit):
    return entry if exit == "hold_4h" else f"{entry}__{exit}"


def evaluate_exit(original, full, path, events, offset, policy, *, simulator=stop.simulate):
    if not policy or pd.isna(full["net_pct"]):
        return {**full, "optimistic_net_pct": full["net_pct"], "exit_minute": timing.HOLD,
                "exit_reason": "held_4h" if not policy else "unverified_funding", "ambiguous_funding": False, "same_bar": False}
    segment = path[offset:offset + timing.HOLD]
    traded = np.flatnonzero(segment[:, 2] > 0.)
    bars = segment[traded][:, [0, 3, 4, 1]]
    sign = 1 if original.verdict == "LONG" else -1
    price, minute, reason, both = simulator(bars, traded + 1, sign, None, **policy)
    if reason == "held_4h":
        return {**full, "optimistic_net_pct": full["net_pct"], "exit_minute": timing.HOLD,
                "exit_reason": reason, "ambiguous_funding": False, "same_bar": both}
    entry = segment[0, 0]
    _, net = entry_returns(pd.Series([original.verdict]), entry, price)
    hold = original._replace(timestamp=full["timestamp"], complete_at=full["complete_at"])
    amounts = position_payments(hold, entry, events)
    cutoff = full["timestamp"] + int(minute) * timing.MINUTE
    low, high, ambiguous = exit_funding_bounds(amounts, cutoff)
    return {**full, "net_pct": float(net.iat[0]) + low, "optimistic_net_pct": float(net.iat[0]) + high,
            "price_net_pct": float(net.iat[0]), "funding_pct": low, "exit_minute": int(minute), "exit_reason": reason,
            "ambiguous_funding": ambiguous, "same_bar": both}


def price(book, paths, *, entry_rules=ENTRY, exit_rules=EXITS, simulator=stop.simulate):
    available = book.loc[book.index.isin(paths)].dropna(subset=["net_pct"])

    def one(row):
        path = paths[row.Index]
        try:
            _, events = fetch_events(row.contract, row.signal_at - MAX_PRIOR_AGE,
                                     row.signal_at + (timing.LAST + timing.HOLD) * timing.MINUTE + audit.CASH.OUTSIDE)
        except (requests.RequestException, ValueError) as failure:
            return row.Index, {}, str(failure)
        base = timing.position(row, path, events, timing.BASE)
        if not np.isclose(base["net_pct"], row.net_pct, rtol=0., atol=1e-10):
            return row.Index, {}, "The fixed funded position must reproduce the earlier audited outcome"
        priced = {}
        for entry in entry_rules:
            offset = timing.fill_offset(path, row.verdict, entry)
            if offset is None:
                continue
            full = base if entry == timing.FIXED else timing.position(row, path, events, offset)
            for exit, recipe in exit_rules.items():
                priced[policy_name(entry, exit)] = evaluate_exit(row, full, path, events, offset, recipe, simulator=simulator)
        return row.Index, priced, None

    with ThreadPoolExecutor(max_workers=5) as pool:
        outcomes = list(pool.map(one, available.itertuples()))
    columns = ["timestamp", "complete_at", "delay_minutes", "price_net_pct", "net_pct", "funding_pct", "error",
               "optimistic_net_pct", "exit_minute", "exit_reason", "ambiguous_funding", "same_bar"]
    variants = {}
    for entry in entry_rules:
        for exit in exit_rules:
            name = policy_name(entry, exit)
            entries = {index: values[name] for index, values, _ in outcomes if name in values}
            data = pd.DataFrame(entries.values(), index=pd.MultiIndex.from_tuples(entries, names=book.index.names), columns=columns)
            base = book.loc[data.index].drop(columns=["timestamp", "complete_at", "price_net_pct", "net_pct", "funding_pct"])
            variants[name] = base.join(data, validate="one_to_one")
    return variants, [{"signal_at": index[0].isoformat(), "contract": index[1], "side": index[2], "error": error}
                      for index, _, error in outcomes if error]


def reports(reference, variants, baseline):
    adaptive, receipts = timing.walk(reference, variants)
    result = {}
    for year, original in reference.groupby(reference.signal_at.dt.year):
        expected = baseline["annual"][str(year)]
        if expected["exact_baseline_reconciled"] != len(original):
            raise ValueError("The entry/exit comparison must reproduce the previously priced fixed cohort")
        annual = {}
        for entry in ENTRY:
            base = variants[entry].loc[variants[entry].signal_at.dt.year.eq(year)]
            entry_verified = audit.quality(audit.BOOK(base))["verified"]
            prior = expected["rules"][entry]["new_entry"]["verified"]
            if (entry_verified["n"], entry_verified["wins"]) != (prior["n"], prior["wins"]) or not np.isclose(
                    entry_verified["sum_net_pct"], prior["sum_net_pct"], rtol=0., atol=1e-10):
                raise ValueError("The combined policy must preserve the tested entry-only outcomes")
            for exit in EXITS:
                name = policy_name(entry, exit)
                trial = variants[name].loc[variants[name].signal_at.dt.year.eq(year)]
                if not trial.index.equals(base.index) or not trial[["timestamp", "complete_at"]].equals(base[["timestamp", "complete_at"]]):
                    raise ValueError("Changing an exit must preserve its quoted entry and reserved four-hour slot")
                booked = audit.BOOK(trial)
                annual[name] = {"vs_fixed_5m_hold": timing.compare(original, trial),
                                "vs_same_entry_hold": timing.compare(audit.BOOK(base), trial),
                                "early_exits": int(booked.exit_minute.lt(timing.HOLD).sum()),
                                "ambiguous_funding_minutes": int(booked.ambiguous_funding.sum()),
                                "both_barriers_in_same_minute": int(booked.same_bar.sum()),
                                "optimistic_funding": audit.quality(booked.assign(net_pct=booked.optimistic_net_pct))}
        result[str(year)] = {"policies": annual, "adaptive": timing.compare(original, adaptive.loc[adaptive.signal_at.dt.year.eq(year)])
                             if year >= timing.breakeven.FIRST_TEST.year else None}
    return result, receipts


def main(args):
    source_bytes = timing.OUT.read_bytes()
    previous = json.loads(source_bytes)
    ledger, refs, coverage = audit.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    settings = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
    if refs != previous["references"] or tuple(previous[key] for key in settings) != (audit.FEE, audit.SLIP, timing.BASE, timing.HOLD):
        raise ValueError("The entry/exit test must use the original funded positions, fees and four-hour deadline")
    scored, _ = audit.forecast(ledger, "probability")
    chosen = audit.execute(scored.loc[scored.calibrated.ge(TARGET)], "calibrated")
    book = chosen.set_index(audit.ACTION, drop=False).rename_axis(["clock_key", "contract_key", "side_key"])
    paths, quotes = timing.quote_paths(book, include_ranges=True)
    variants, errors = price(book, paths)
    outcomes, policy_history = reports(variants[timing.FIXED], variants, previous)
    write_json(OUT, {"references": refs, "source_entry_timing_sha256": sha256(source_bytes).hexdigest(),
                     **{key: previous[key] for key in settings}, "funding_coverage": coverage, "minute_coverage": quotes,
                     "funding_errors": errors, "monthly_policy_decisions": policy_history, "annual": outcomes,
                     "protocol": ("Keep the original five-minute or previously tested causal pullback entry. Replay price triggers "
                         "on traded minute OHLC and use stop-first ordering when both barriers appear in one bar. Account for "
                         "funding on the actual held segment, with pessimistic treatment inside ambiguous exit minutes. Preserve the "
                         "four-hour booking slot. Fit monthly entry and exit pairs from earlier settled data only.")})
    print("2026 joint entry/exits", {name: (v["vs_fixed_5m_hold"]["new_entry"]["verified"]["n"],
                                            v["vs_fixed_5m_hold"]["new_entry"]["verified"]["wins"],
                                            v["vs_fixed_5m_hold"]["new_entry"]["verified"]["sum_net_pct"])
                                    for name, v in outcomes["2026"]["policies"].items()}, flush=True)


if __name__ == "__main__":
    main(audit.argument_parser(__doc__, include_audit_only=False).parse_args())
