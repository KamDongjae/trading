"""Track a fixed net take-profit beside the weekly Binance four-hour paper exits."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import score_entry_binance_candle_combined_forward as combined
import score_entry_binance_candle_funding_paper_plan as plans
import score_entry_binance_candle_net_stop as stop
from score_entry_binance_funding_payments import cashflows, exit_funding_bounds, position_payments
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, observed_target
from simulation_review import write_json


REGISTRATION = plans.PLANS.with_name("binance_funding_weekly_take8.json")
TAKE = 8.
PERIODS = int(combined.HOLD / combined.MINUTE)
SCHEMA = """
CREATE TABLE IF NOT EXISTS funding_weekly_take_exit (
    trial_revision TEXT NOT NULL,
    signal_id INTEGER NOT NULL REFERENCES combined_signal(id),
    observed_at TEXT NOT NULL,
    exit_bar_close_at TEXT NOT NULL,
    exit_price REAL NOT NULL CHECK (exit_price > 0),
    net_pct REAL NOT NULL,
    exit_reason TEXT NOT NULL,
    PRIMARY KEY (trial_revision, signal_id)
)
"""


def register(evidence, output=REGISTRATION, now=kst_now):
    archive = evidence.read_bytes()
    report = json.loads(archive)
    archive_digest = sha256(archive).hexdigest()
    if output.is_file():
        registered = json.loads(output.read_text(encoding="utf-8"))
        if registered["archive_sha256"] != archive_digest:
            raise ValueError("The weekly take-profit trial already has a frozen historical receipt")
        return registered
    if (report["exit_policies"]["take_8"] != {"take": TAKE} or report["hold_minutes"] != PERIODS
            or (report["fee_per_side"], report["slippage_per_side"]) != (stop.FEE, stop.SLIP)):
        raise ValueError("The historical trial must use the same held entry, fees and net take-profit")
    result = report["results"]["original_weekly_regime_evidence"]
    for_year = max(result)
    foundation = plans.blend.OUTPUT.read_bytes()
    if sha256(foundation).hexdigest() != report["references"]["funding_sha256"]:
        raise ValueError("The historical exit receipt must use the registered funding forecasts")
    known = json.loads(foundation)["results"]
    archive_latest = max(pd.Timestamp(row["latest_signal_kst"]) for row in known.values()) + combined.ENTRY + combined.HOLD
    registered = now()
    if archive_latest >= registered:
        raise ValueError("Every archived four-hour outcome must be known before the prospective exit trial starts")
    recent = result[for_year]
    base = recent["every_published_four_hour_result"]
    take = recent["fixed_brackets"]["take_8"]
    if (not take["passes"] or take["wins"] < base["wins"] or base["n"] != take["n"]
            or recent["complete_minute_paths"] != base["n"]):
        raise ValueError("The take-profit paper comparison needs a complete matched historical improvement")
    settings = {"archive_sha256": archive_digest, "registered_at_kst": registered.isoformat(), "take_net_pct": TAKE,
                "hold_minutes": PERIODS, "fee_per_side": stop.FEE, "slippage_per_side": stop.SLIP,
                "archive_latest_settlement_kst": archive_latest.isoformat(),
                "historical_year": for_year, "historical_weekly_matches": base["n"],
                "historical_weekly_wins": base["wins"], "historical_net_delta_pct": take["delta_net_pct"],
                "historical_month_omission_minimum_delta_pct": take["worst_month_omission_delta_pct"],
                "earlier_weekly_matches": sum(row["complete_minute_paths"] for year, row in result.items() if year != for_year)}
    write_json(output, settings)
    return settings


def settle(order, fetch, observed, *, simulator=stop.simulate, policy=None):
    tape = fetch(order.contract, order.timestamp, PERIODS, observed, ranges=True)
    if len(tape) != PERIODS:
        raise ValueError("The exit comparison requires every closed minute in the unchanged position window")
    data = tape[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    if not (np.isfinite(data).all() and (data[:, :4] > 0).all() and (data[:, 4] >= 0).all() and data[[0, -1], 4].min() > 0
            and (data[:, 1] >= data[:, :4].max(axis=1)).all() and (data[:, 2] <= data[:, :4].min(axis=1)).all()):
        raise ValueError("The exit comparison requires consistent traded-minute OHLC quotes")
    if order.verdict not in ("LONG", "SHORT"):
        raise ValueError("The verified weekly paper record must have a position direction")
    side = 1 if order.verdict == "LONG" else -1
    entry = float(data[0, 0])
    if not (np.isclose(entry, order.entry_price, atol=0, rtol=1e-12)
            and np.isclose(data[-1, 3], order.exit_price, atol=0, rtol=1e-12)
            and np.isclose(stop.net_at_price(entry, order.exit_price, side), order.net_pct, atol=1e-10, rtol=0)):
        raise ValueError("The minute quotes do not reproduce the recorded four-hour trade")
    traded = np.flatnonzero(data[:, 4] > 0)
    recipe = {"take": TAKE} if policy is None else policy
    price, minute, reason, _ = simulator(data[traded, :4], traded + 1, side, None, **recipe)
    return (order.timestamp + minute * combined.MINUTE).isoformat(), float(price), float(stop.net_at_price(entry, price, side)), reason


def registered_trial(path, observed, weekly_revision):
    if not path.is_file():
        return None, {"status": "not_registered"}
    content = path.read_bytes()
    settings = json.loads(content)
    if (settings["take_net_pct"], settings["hold_minutes"], settings["fee_per_side"], settings["slippage_per_side"]) != (TAKE, PERIODS, stop.FEE, stop.SLIP):
        raise ValueError("The frozen paper take-profit configuration has incompatible trade settings")
    registered = pd.Timestamp(settings["registered_at_kst"])
    if registered > observed:
        return None, {"status": "not_yet_registered"}
    revision = sha256(content + weekly_revision.encode()).hexdigest()
    return registered, {"status": "paper_comparison", "revision": revision, "registered_at_kst": settings["registered_at_kst"],
                        "take_net_pct": TAKE}


def review(db, booked, weekly_revision, fetch, now, *, path=REGISTRATION):
    observed = now()
    registered, report = registered_trial(path, observed, weekly_revision)
    if registered is None:
        return report
    revision = report["revision"]
    db.execute(SCHEMA)
    eligible = booked.loc[booked.signal_at.gt(registered) & booked.sealed_at.gt(registered)]
    complete = eligible.loc[eligible.settled_at.notna() & eligible.complete_at.le(observed)]
    recorded = {row[0]: row[1] for row in db.execute("SELECT signal_id,net_pct FROM funding_weekly_take_exit WHERE trial_revision=?", (revision,))}
    errors = []
    for order in complete.loc[~complete.id.isin(recorded)].sort_values("complete_at").head(12).itertuples():
        try:
            result = settle(order, fetch, observed)
        except (KeyError, ValueError, requests.RequestException) as error:
            errors.append({"signal_id": int(order.id), "detail": str(error)})
            continue
        with db:
            db.execute("INSERT OR IGNORE INTO funding_weekly_take_exit VALUES (?,?,?,?,?,?,?)",
                       (revision, int(order.id), now().isoformat(), *result))
    recorded = dict(db.execute("SELECT signal_id,net_pct FROM funding_weekly_take_exit WHERE trial_revision=?", (revision,)))
    compared = complete.assign(take_net_pct=complete.id.map(recorded))
    matched = compared.loc[compared.take_net_pct.notna()]
    fixed, take = observed_target(matched.net_pct), observed_target(matched.take_net_pct)
    omissions = {}
    for month in sorted(matched.block_start.unique()):
        other = matched.loc[matched.block_start.ne(month)]
        omissions[month.strftime("%Y-%m")] = {"delta_net_pct": float((other.take_net_pct - other.net_pct).sum()),
                                             "take_profit": observed_target(other.take_net_pct)}
    passed = (take["n"] >= MIN_CALIBRATION and bool(take["meets_55_and_positive_net_in_this_sample"]) and take["wins"] >= fixed["wins"]
              and len(omissions) >= 2 and all(item["delta_net_pct"] > 0. and item["take_profit"]["meets_55_and_positive_net_in_this_sample"]
                                              for item in omissions.values()))
    return {**report, "admitted_weekly_signals": len(eligible), "awaiting_four_hour_settlement": len(eligible) - len(complete),
            "awaiting_matching_minute_window": len(complete) - len(matched), "fixed_four_hour": fixed, "take_profit": take,
            "net_delta_pct": float((matched.take_net_pct - matched.net_pct).sum()), "omit_signal_month": omissions,
            "passes_forward_validation": bool(passed), "quote_errors": errors}


def funded_review(db, book, payments, weekly_revision, observed, *, path=REGISTRATION):
    registered, report = registered_trial(path, observed, weekly_revision)
    if registered is None:
        return report
    sealed = pd.to_datetime(book.sealed_at, format="ISO8601")
    admitted = book.loc[book.weekly_admitted & book.signal_at.gt(registered) & sealed.gt(registered)]
    complete = admitted.loc[admitted.settled_at.notna() & admitted.complete_at.le(observed)]
    receipt_table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='funding_weekly_take_exit'").fetchone()
    quotes = {} if receipt_table is None else {
        row[0]: row[1:] for row in db.execute("SELECT signal_id,exit_bar_close_at,net_pct,exit_reason "
                                            "FROM funding_weekly_take_exit WHERE trial_revision=?", (report["revision"],))}
    matched, ambiguous, missing_quotes = [], 0, 0
    for row in complete.itertuples():
        if row.id not in quotes:
            missing_quotes += 1
            continue
        events, _ = payments[(row.contract, row.signal_at.isoformat(), row.complete_at.isoformat())]
        if events is None:
            continue
        bar_close, price_net, reason = quotes[row.id]
        bar_close = pd.Timestamp(bar_close)
        if not row.timestamp < bar_close <= row.complete_at:
            raise ValueError("The take-profit fill is outside its registered four-hour position")
        fixed = cashflows(row, row.entry_price, events)
        low = high = fixed["funding_pct"]
        if reason != "held_4h":
            low, high, overlaps = exit_funding_bounds(position_payments(row, row.entry_price, events), bar_close)
            ambiguous += int(overlaps)
        matched.append((row.signal_at.strftime("%Y-%m"), fixed["all_in_net_pct"], price_net + low, price_net + high))
    compared = pd.DataFrame(matched, columns=["month", "fixed", "take", "take_upper"])
    fixed, take, upper = (observed_target(compared[name]) for name in ("fixed", "take", "take_upper"))
    delta = compared["take"] - compared["fixed"]
    omissions = {}
    for month in sorted(compared.month.unique()):
        kept = compared.month.ne(month)
        omissions[month] = {"delta_net_pct": float(delta.loc[kept].sum()), "take_profit": observed_target(compared.loc[kept, "take"])}
    passed = (len(compared) == len(complete) and take["n"] >= MIN_CALIBRATION and len(omissions) >= 3
              and take["meets_55_and_positive_net_in_this_sample"] and take["wins"] >= fixed["wins"]
              and delta.sum() > 0. and all(item["delta_net_pct"] > 0. and item["take_profit"]["meets_55_and_positive_net_in_this_sample"]
                                            for item in omissions.values()))
    return {**report, "admitted_weekly_signals": len(admitted), "awaiting_four_hour_settlement": len(admitted) - len(complete),
            "awaiting_matching_minute_window": missing_quotes, "awaiting_verified_funding": len(complete) - missing_quotes - len(compared),
            "funding_overlap_exit_bars": ambiguous, "fixed_four_hour": fixed, "take_profit": take, "take_profit_upper": upper,
            "net_delta_pct": float(delta.sum()), "omit_signal_month": omissions, "passes_forward_validation": bool(passed)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-evidence", required=True, type=Path)
    print(json.dumps(register(parser.parse_args().register_evidence), allow_nan=False))
