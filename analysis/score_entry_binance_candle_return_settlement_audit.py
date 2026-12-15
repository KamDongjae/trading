"""Independently reproduce a frozen four-hour paper result from its boundary quotes and funding receipt."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import sqlite3

import joblib
import pandas as pd

import score_entry_binance_candle_calibrated_paper as paper
import score_entry_binance_candle_return_scale_paper as return_paper
from score_entry_binance_candle_funding_paper_costs import READY_LAG
from score_entry_binance_candle_four_action_paper import PAYOUTS
from score_entry_binance_candle_movement_forward import exchange_clock
from score_entry_binance_candle_universe_calibration_paper import side_revision
from score_entry_binance_funding_payments import BOUNDARY, MAX_PRIOR_AGE, parse_events
from score_entry_binance_marginal_confirmation_shadow import fetch_closed
from score_entry_net_policy_audit import ROOT, TARGET, kst_now
from simulation_review import write_json


MINUTE = pd.Timedelta(minutes=1)
ROLES = ("long", "short")


def position_returns(entry, exit_price, fee, slip, cash, side):
    entry_after_slippage = entry * (1. + side * slip)
    exit_after_slippage = exit_price * (1. - side * slip)
    fees = (entry_after_slippage + exit_after_slippage) * fee
    move = side * (exit_after_slippage - entry_after_slippage)
    return 100. * (move - fees) / entry_after_slippage, -100. * side * cash / entry_after_slippage


def reconcile_contract(db, contract, start, end, signal, observed, fee, slip, quote):
    funding = db.execute("""SELECT attempted_at,query_through,events FROM paper_funding_payment_window
                            WHERE contract=? AND signal_at=? AND complete_at=?""",
                         (contract, signal.isoformat(), end.isoformat())).fetchone()
    if funding is None or funding["events"] is None:
        raise ValueError(f"The verified funding receipt is missing for {contract}")
    query_through = pd.Timestamp(funding["query_through"])
    if not end + READY_LAG <= query_through <= pd.Timestamp(funding["attempted_at"]) <= observed:
        raise ValueError(f"Funding history does not cover the exact completed window for {contract}")
    events = parse_events(json.loads(funding["events"]), contract, signal - MAX_PRIOR_AGE, query_through)
    if events.empty or events.index.min() >= start or ((abs(events.index - start) <= BOUNDARY)
                                                       | (abs(events.index - end) <= BOUNDARY)).any():
        raise ValueError(f"Ambiguous or missing funding timing for {contract}")
    held = events.loc[(events.index > start) & (events.index < end)]
    if held.mark.isna().any():
        raise ValueError(f"The held funding payments need exact marks for {contract}")
    open_bar = quote(contract, start, 1, observed)
    close_bar = quote(contract, end - MINUTE, 1, observed)
    entry, exit_price = float(open_bar.open.iat[0]), float(close_bar.close.iat[0])
    if not all(isfinite(price) and price > 0. for price in (entry, exit_price, open_bar.volume.iat[0], close_bar.volume.iat[0])):
        raise ValueError(f"Both boundary bars must have traded prices for {contract}")
    cash = float((held.rate * held.mark).sum())
    amounts = {name: position_returns(entry, exit_price, fee, slip, cash, direction)
               for name, direction in (("long", 1), ("short", -1))}
    return {"entry_open": entry, "exit_close": exit_price, "funding_events_while_held": len(held),
            "funding_receipt_sha256": sha256(funding["events"].encode()).hexdigest(),
            **{name: {"price_after_fees_and_slippage_pct": price, "funding_pct": payment, "net_pct": price + payment}
               for name, (price, payment) in amounts.items()}}


def verify(db, plan, now, *, signal=None, quote=fetch_closed, clock=exchange_clock):
    params = (plan["revision"], plan["joint_revision"])
    sql = """SELECT f.signal_at,f.sealed_at,f.probabilities,j.decided_at,j.fill_at,j.universe_revision,
                    j.long_contract,j.short_contract
             FROM paper_joint_return_scale_forecast f JOIN paper_calibrated_joint_direction j
             ON f.joint_revision=j.revision AND f.signal_at=j.signal_at
             WHERE f.revision=? AND f.joint_revision=?"""
    if signal is not None:
        params += (signal.isoformat(),)
        sql += " AND f.signal_at=?"
    forecast = db.execute(sql + " ORDER BY f.signal_at LIMIT 1", params).fetchone()
    if forecast is None:
        return {"status": "awaiting_sealed_score", "revision": plan["revision"]}
    signal, sealed, decided, start = (pd.Timestamp(forecast[field]) for field in ("signal_at", "sealed_at", "decided_at", "fill_at"))
    end = start + pd.Timedelta(minutes=plan["hold_minutes"])
    if not pd.Timestamp(plan["registered_at_kst"]) < signal <= decided <= sealed < start < end:
        raise ValueError("The frozen score and the original fill have inconsistent timing")
    if start - signal != pd.Timedelta(minutes=plan["entry_delay_minutes"]) or end - start != pd.Timedelta(hours=4):
        raise ValueError("The frozen paper score must keep the original arrival delay and four-hour hold")
    result = {"revision": plan["revision"], "joint_revision": plan["joint_revision"], "signal_at_kst": signal.isoformat(),
              "sealed_at_kst": sealed.isoformat(), "fill_at_kst": start.isoformat(), "complete_at_kst": end.isoformat(),
              "earliest_funding_readback_kst": (end + READY_LAG).isoformat(), "observed_at_kst": now.isoformat(),
              "hold_minutes": plan["hold_minutes"], "fee_per_side": plan["fee_per_side"], "slippage_per_side": plan["slippage_per_side"]}
    if now < end + READY_LAG:
        return {**result, "status": "awaiting_funding_window" if now >= end else "awaiting_four_hour_close"}
    paid = db.execute("SELECT * FROM paper_joint_four_action_payout WHERE revision=? AND signal_at=?",
                      (plan["joint_revision"], signal.isoformat())).fetchone()
    if paid is None:
        return {**result, "status": "awaiting_paper_receipt"}
    observed = min(now, clock())
    if not end + READY_LAG <= pd.Timestamp(paid["verified_at"]) <= observed:
        raise ValueError("The funded receipt was saved outside the verified close window")
    computed, published_heads, actions = {}, {}, []
    scores = json.loads(forecast["probabilities"])
    fields = {role: {side: f"{role}_leader_{side}_probability" for side in ROLES} for role in ROLES}
    if set(scores) != {field for fields_by_side in fields.values() for field in fields_by_side.values()}:
        raise ValueError("The frozen score must contain both sides for both leaders")
    for role in ROLES:
        revision = side_revision({"revision": forecast["universe_revision"]}, role.upper())
        row = db.execute("SELECT * FROM calibrated_paper_signal WHERE revision=? AND signal_at=?", (revision, signal.isoformat())).fetchone()
        contract = forecast[f"{role}_contract"]
        if (row is None or row["contract"] != contract or row["verdict"] != role.upper()
                or pd.Timestamp(row["fill_at"]) != start or pd.Timestamp(row["complete_at"]) != end
                or not signal <= pd.Timestamp(row["sealed_at"]) <= decided < start
                or not end <= pd.Timestamp(row["settled_at"]) <= observed):
            raise ValueError(f"The {role} leader does not match its original sealed price journal")
        if contract not in computed:
            computed[contract] = reconcile_contract(db, contract, start, end, signal, observed, plan["fee_per_side"], plan["slippage_per_side"], quote)
        settled = computed[contract]
        if (not isclose(settled["entry_open"], row["entry_price"], rel_tol=0., abs_tol=1.e-10)
                or not isclose(settled[role]["price_after_fees_and_slippage_pct"], row["net_pct"], rel_tol=0., abs_tol=1.e-9)):
            raise ValueError(f"Independent boundary quotes disagree with the paper price settlement for {contract}")
        heads = [scores[fields[role][side]] for side in ROLES]
        if not all(isfinite(value) and 0. <= value <= 1. for value in heads) or sum(heads) > 1. + 1.e-10:
            raise ValueError(f"Invalid mutually exclusive frozen scores for {contract}")
        if published_heads.setdefault(contract, heads) != heads:
            raise ValueError(f"The same contract has two different frozen probability pairs: {contract}")
        for side, probability in zip(ROLES, heads, strict=True):
            net = computed[contract][side]["net_pct"]
            field = f"{role}_leader_{side}_pct"
            if field not in PAYOUTS.values() or not isclose(net, paid[field], rel_tol=0., abs_tol=1.e-9):
                raise ValueError(f"Independent quotes and funding disagree with {field} for {contract}")
            actions.append({"contract": contract, "direction": side.upper(), "leader_role": role,
                            "probability": probability, "net_pct": net})
    highest = min(actions, key=lambda item: (-item["probability"], item["leader_role"].upper() != item["direction"],
                                             item["contract"], item["direction"]))
    return {**result, "status": "verified", "payout_verified_at_kst": paid["verified_at"],
            "exchange_observed_at_kst": observed.isoformat(), "contracts": computed,
            "funded_actions": actions, "highest_score": highest, "highest_score_meets_55": highest["probability"] >= TARGET}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signal-kst", type=pd.Timestamp)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plan = joblib.load(return_paper.PLAN)
    now = pd.Timestamp(kst_now())
    with closing(sqlite3.connect(paper.DB.as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        result = verify(db, plan, now, signal=args.signal_kst)
    output = args.output or ROOT / "results/verification" / f"binance_return_settlement_{now.date()}.json"
    write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
