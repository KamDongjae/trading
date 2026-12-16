"""Independently reproduce a frozen four-hour paper result from its boundary quotes and funding receipt."""

import argparse
from collections import Counter
from contextlib import closing
from functools import cache
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import sqlite3

import joblib
import pandas as pd
import requests

import score_entry_binance_candle_admission_recalibration_paper as recalibration
import score_entry_binance_candle_return_scale_paper as return_paper
from score_entry_binance_candle_funding_paper_costs import READY_LAG
from score_entry_binance_candle_four_action_paper import PAYOUTS
from score_entry_binance_candle_universe_calibration_paper import COSTS, side_revision
from score_entry_binance_funding_payments import BOUNDARY, MAX_PRIOR_AGE, parse_events
from score_entry_binance_marginal_confirmation_shadow import fetch_closed
from score_entry_net_policy_audit import ROOT, STATES, TARGET, kst_now, observed_target, score_win_order
from simulation_review import write_json


MINUTE = pd.Timedelta(minutes=1)
ROLES = ("long", "short")
PAIR_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_joint_score_pair_audit (
    fixed_revision TEXT NOT NULL,
    trial_revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    market_regime TEXT NOT NULL,
    evidence TEXT NOT NULL,
    PRIMARY KEY (fixed_revision, trial_revision, signal_at)
);
"""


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


def verify(db, plan, now, *, signal=None, quote=fetch_closed, clock=None):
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
    if clock is None:
        from score_entry_binance_candle_movement_forward import exchange_clock

        clock = exchange_clock
    observed = min(now, clock())
    if not end + READY_LAG <= pd.Timestamp(paid["verified_at"]) <= observed:
        raise ValueError("The funded receipt was saved outside the verified close window")
    computed, published_heads, actions, regimes = {}, {}, [], set()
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
        regimes.add(row["market_regime"])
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
    if len(regimes) != 1:
        raise ValueError("The published direction leaders must share a market regime")
    return {**result, "status": "verified", "payout_verified_at_kst": paid["verified_at"],
            "exchange_observed_at_kst": observed.isoformat(), "market_regime": regimes.pop(), "contracts": computed,
            "funded_actions": actions, "highest_score": highest, "highest_score_meets_55": highest["probability"] >= TARGET}


def verify_pair(db, fixed, trial, now, *, signal=None, quote=fetch_closed, clock):
    if (trial["baseline_revision"] != fixed["revision"] or trial["joint_revision"] != fixed["joint_revision"]
            or any(trial[key] != fixed[key] for key in COSTS)):
        raise ValueError("The paired scores must share the original clock, benchmark and costs")
    quotes, exchange = cache(quote), cache(clock)
    alternative = verify(db, trial, now, signal=signal, quote=quotes, clock=exchange)
    if alternative["status"] == "awaiting_sealed_score":
        return alternative
    original = verify(db, fixed, now, signal=pd.Timestamp(alternative["signal_at_kst"]), quote=quotes, clock=exchange)
    if (original["status"] != alternative["status"] or original["fill_at_kst"] != alternative["fill_at_kst"]
            or original["sealed_at_kst"] > alternative["sealed_at_kst"]):
        raise ValueError("The comparison needs both on-time scores for one fill")
    matched = {"status": alternative["status"], "signal_at_kst": alternative["signal_at_kst"],
               "fill_at_kst": alternative["fill_at_kst"], "complete_at_kst": alternative["complete_at_kst"],
               "observed_at_kst": now.isoformat(), "baseline_revision": fixed["revision"], "trial_revision": trial["revision"],
               "fixed_sealed_at_kst": original["sealed_at_kst"], "trial_sealed_at_kst": alternative["sealed_at_kst"]}
    if matched["status"] == "verified":
        if original["contracts"] != alternative["contracts"] or original["market_regime"] != alternative["market_regime"]:
            raise ValueError("The score comparison must reconcile to identical independent outcomes")
        matched.update(market_regime=original["market_regime"], contracts=original["contracts"],
                        fixed=original["highest_score"], trial=alternative["highest_score"],
                        fixed_funded_actions=original["funded_actions"], trial_funded_actions=alternative["funded_actions"])
    return matched


def disjoint_signals(paired, hold):
    """Reserve the first available window on the sealed calendar, before considering receipts."""
    reserved = []
    next_fill = None
    for row in paired:
        fill = pd.Timestamp(row["fill_at"])
        if next_fill is None or fill >= next_fill:
            reserved.append(row["signal_at"])
            next_fill = fill + hold
    return reserved


def realized_price_directions(proofs, arm, floor=TARGET):
    counts = Counter()
    for proof in proofs:
        choice = proof[arm]
        if choice["probability"] < floor:
            continue
        contract = proof.get("contracts", {}).get(choice["contract"])
        if contract is None:
            counts["missing_boundary_prices"] += 1
            continue
        movement = contract["exit_close"] - contract["entry_open"]
        if movement == 0.:
            counts["flat"] += 1
        elif (movement > 0.) == (choice["direction"] == "LONG"):
            counts["right"] += 1
            counts["right_but_net_nonpositive"] += int(choice["net_pct"] <= 0.)
        else:
            counts["wrong"] += 1
            counts["wrong_but_net_positive"] += int(choice["net_pct"] > 0.)
    directional = counts["right"] + counts["wrong"]
    return {**{key: counts[key] for key in ("right", "wrong", "flat", "missing_boundary_prices",
                                            "right_but_net_nonpositive", "wrong_but_net_positive")},
            "direction_accuracy_pct_excluding_flat": 100. * counts["right"] / directional if directional else None}


def paired_metrics(proofs):
    common = [proof for proof in proofs if all(proof[arm]["probability"] >= TARGET for arm in ("fixed", "trial"))]
    summary = {"verified_clocks": len(proofs), "both_admitted_at_55": len(common)}
    for arm in ("fixed", "trial"):
        outcomes = pd.Series([proof[arm]["net_pct"] for proof in proofs if proof[arm]["probability"] >= TARGET], dtype=float)
        joint = pd.Series([proof[arm]["net_pct"] for proof in common], dtype=float)
        actions = pd.DataFrame([{"signal_at": proof["signal_at_kst"], **action}
                                for proof in proofs for action in proof[f"{arm}_funded_actions"]],
                               columns=["signal_at", "contract", "probability", "net_pct"])
        summary[arm] = {"at_55": {**observed_target(outcomes), "losses": int(outcomes.le(0.).sum())},
                        "on_both_admitted_clocks": {**observed_target(joint), "losses": int(joint.le(0.).sum())},
                        "realized_price_direction_at_55": realized_price_directions(proofs, arm),
                        "paid_direction_order": score_win_order(actions, "probability", ("signal_at", "contract"))}
    summary["trial_minus_fixed_on_both_admitted_pct_points"] = (
        sum(proof["trial"]["net_pct"] - proof["fixed"]["net_pct"] for proof in common) if common else None)
    return summary


def disjoint_summary(reservations, due, verified):
    proofs = [verified[signal] for signal in reservations if signal in verified]
    due_signals = {row["signal_at"] for row in due}
    return {"rule": "first sealed fill, then first fill at or after each four-hour exit",
            "reserved_clocks": len(reservations), "due_clocks": sum(signal in due_signals for signal in reservations),
            "due_without_independent_receipt": sum(signal in due_signals and signal not in verified for signal in reservations),
            "first_reserved_signal_kst": reservations[0] if reservations else None,
            "latest_verified_signal_kst": proofs[-1]["signal_at_kst"] if proofs else None,
            "all": paired_metrics(proofs),
            "by_regime": {state: paired_metrics([proof for proof in proofs if proof["market_regime"] == state]) for state in STATES}}


def refresh_pairs(db, fixed, trial, observed, checked, *, quote=fetch_closed, clock):
    db.execute(PAIR_SCHEMA)
    keys = fixed["revision"], trial["revision"]
    paired = db.execute("""SELECT trial.signal_at, j.fill_at, outcome.verified_at, audit.evidence
                           FROM paper_joint_return_scale_forecast trial
                           JOIN paper_joint_return_scale_forecast fixed ON fixed.joint_revision=trial.joint_revision
                               AND fixed.signal_at=trial.signal_at AND fixed.revision=?
                           JOIN paper_calibrated_joint_direction j ON j.revision=trial.joint_revision AND j.signal_at=trial.signal_at
                           LEFT JOIN paper_joint_four_action_payout outcome ON outcome.revision=j.revision AND outcome.signal_at=j.signal_at
                               AND outcome.verified_at<=?
                           LEFT JOIN paper_joint_score_pair_audit audit ON audit.fixed_revision=fixed.revision
                               AND audit.trial_revision=trial.revision AND audit.signal_at=trial.signal_at AND audit.observed_at<=?
                           WHERE trial.revision=? AND trial.joint_revision=? AND trial.sealed_at<=? AND fixed.sealed_at<=?
                           ORDER BY j.fill_at, trial.signal_at""",
                        (keys[0], checked.isoformat(), checked.isoformat(), keys[1], trial["joint_revision"],
                         observed.isoformat(), observed.isoformat())).fetchall()
    hold = pd.Timedelta(minutes=trial["hold_minutes"])
    reservations = disjoint_signals(paired, hold)
    reserved_signals = set(reservations)
    due = [row for row in paired if pd.Timestamp(row["fill_at"]) + hold <= observed]
    verified = {row["signal_at"]: json.loads(row["evidence"]) for row in due if row["evidence"] is not None}
    funded = [row for row in due if row["verified_at"] is not None]
    todo = [row for row in funded if row["signal_at"] not in verified]
    todo.sort(key=lambda row: row["signal_at"] not in reserved_signals)
    errors = []
    for row in todo[:2]:
        try:
            proof = verify_pair(db, fixed, trial, checked, signal=pd.Timestamp(row["signal_at"]), quote=quote, clock=clock)
            if proof["status"] != "verified":
                raise ValueError(f"Independently funded comparison is {proof['status']}")
            with db:
                db.execute("INSERT OR IGNORE INTO paper_joint_score_pair_audit VALUES (?,?,?,?,?,?)",
                           (*keys, row["signal_at"], checked.isoformat(), proof["market_regime"], json.dumps(proof, allow_nan=False)))
                saved = db.execute("""SELECT evidence FROM paper_joint_score_pair_audit
                                      WHERE fixed_revision=? AND trial_revision=? AND signal_at=? AND observed_at<=?""",
                                   (*keys, row["signal_at"], checked.isoformat())).fetchone()
            if saved is not None:
                verified[row["signal_at"]] = json.loads(saved["evidence"])
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, requests.RequestException, sqlite3.Error) as error:
            errors.append({"signal_at_kst": row["signal_at"], "detail": str(error)})
    by_regime = Counter(proof["market_regime"] for proof in verified.values())
    summary = {"status": "verified_samples" if verified else "awaiting_independent_pair",
               "matched_clocks": len(paired), "awaiting_four_hours": len(paired) - len(due), "funded_clocks": len(funded),
               "independently_verified_clocks": len(verified), "funded_awaiting_independent_audit": len(funded) - len(verified),
               "verified_by_regime": {state: by_regime[state] for state in STATES},
               "retryable_errors": errors, "disjoint_four_hour_cohort": disjoint_summary(reservations, due, verified)}
    if verified:
        latest = verified[max(verified)]
        summary["latest"] = {key: latest[key] for key in
                             ("signal_at_kst", "complete_at_kst", "observed_at_kst", "market_regime", "fixed", "trial")}
    return summary


def raw_direction_settlement_audit(db, raw, fixed, recalibrated, observed, checked):
    meta = raw["metadata"]
    if (meta["baseline_revision"] != fixed["revision"] or meta["joint_revision"] != fixed["joint_revision"]
            or recalibrated["baseline_revision"] != fixed["revision"] or recalibrated["joint_revision"] != fixed["joint_revision"]
            or any(meta[key] != fixed[key] or recalibrated[key] != fixed[key] for key in COSTS)):
        raise ValueError("The raw direction audit needs the same fixed model and original execution costs")
    rows = db.execute("""SELECT raw.*,audit.evidence
                         FROM paper_raw_price_direction_forecast raw
                         LEFT JOIN paper_joint_score_pair_audit audit ON audit.fixed_revision=? AND audit.trial_revision=?
                           AND audit.signal_at=raw.signal_at AND audit.observed_at<=?
                         WHERE raw.revision=? AND raw.joint_revision=? AND raw.sealed_at<=?
                         ORDER BY raw.fill_at,raw.signal_at""",
                      (fixed["revision"], recalibrated["revision"], checked.isoformat(), meta["revision"],
                       meta["joint_revision"], observed.isoformat())).fetchall()
    hold = pd.Timedelta(minutes=meta["hold_minutes"])
    reserved = disjoint_signals(rows, hold)
    due, verified = set(), {}
    for row in rows:
        signal, sealed, fill = (pd.Timestamp(row[key]) for key in ("signal_at", "sealed_at", "fill_at"))
        if not pd.Timestamp(meta["registered_at_kst"]) < signal <= sealed < fill or fill - signal != pd.Timedelta(minutes=meta["entry_delay_minutes"]):
            raise ValueError("The raw forecast must preserve the original signal and pre-entry clock")
        if fill + hold > observed:
            continue
        due.add(row["signal_at"])
        if row["evidence"] is None:
            continue
        proof = json.loads(row["evidence"])
        choice = json.loads(row["forecast"])
        benchmark = proof["fixed"]
        if (proof["status"] != "verified" or proof["signal_at_kst"] != row["signal_at"]
                or pd.Timestamp(proof["fill_at_kst"]) != fill or pd.Timestamp(proof["complete_at_kst"]) != fill + hold
                or pd.Timestamp(proof["fixed_sealed_at_kst"]) > sealed or benchmark["contract"] != row["contract"]
                or benchmark["direction"] != choice["fixed_side"]
                or not isclose(benchmark["probability"], choice["fixed_score"], rel_tol=0., abs_tol=1.e-12)):
            raise ValueError("Independent prices must refer to the identical frozen raw nomination and benchmark")
        direction = "LONG" if choice["price_up_probability"] >= choice["price_down_probability"] else "SHORT"
        if direction != choice["verdict"] or not isclose(choice["probability"], choice[f"calibrated_{direction.lower()}"],
                                                          rel_tol=0., abs_tol=1.e-12):
            raise ValueError("The raw funded score and price strength must follow the same direction")
        price = proof["contracts"][row["contract"]]
        net = price[direction.lower()]["net_pct"]
        verified[row["signal_at"]] = {"signal_at_kst": row["signal_at"], "sealed_at_kst": row["sealed_at"],
            "complete_at_kst": proof["complete_at_kst"], "market_regime": proof["market_regime"],
            "contracts": proof["contracts"], "fixed": benchmark,
            "raw": {"contract": row["contract"], "direction": direction, "probability": choice["probability"], "net_pct": net},
            "raw_direction_probabilities": {key: choice[key] for key in ("price_up_probability", "price_down_probability",
                                                                         "price_flat_probability") if key in choice},
            "raw_admitted_at_55": choice["probability"] >= TARGET, "adaptive_admitted": choice.get("adaptive_entry", {}).get("eligible", False),
            "entry_open": price["entry_open"], "exit_close": price["exit_close"],
            "actual_price_change_pct": 100. * (price["exit_close"] / price["entry_open"] - 1.),
            "funding_receipt_sha256": price["funding_receipt_sha256"]}

    sample = [verified[signal] for signal in reserved if signal in verified]

    def outcomes(proofs):
        return {arm: {"price_direction_on_all_verified": realized_price_directions(proofs, arm, floor=0.),
                      "price_direction_at_55": realized_price_directions(proofs, arm),
                      "funded_at_55": observed_target(pd.Series([proof[arm]["net_pct"] for proof in proofs
                                                                if proof[arm]["probability"] >= TARGET], dtype=float))}
                for arm in ("raw", "fixed")}

    summary = {"status": "verified_samples" if verified else "awaiting_independent_receipt", "published_clocks": len(rows),
               **{key: meta[key] for key in COSTS},
               "awaiting_four_hours": len(rows) - len(due), "independently_verified_clocks": len(verified),
               "disjoint_reserved_clocks": len(reserved), "disjoint_verified_clocks": len(sample),
               "due_without_independent_receipt": len(due) - len(verified), "disjoint_four_hour_outcomes": outcomes(sample)}
    if verified:
        summary["latest_verified"] = {key: value for key, value in verified[max(verified)].items() if key != "contracts"}
    return summary


def main():
    import score_entry_binance_candle_calibrated_paper as paper
    from score_entry_binance_candle_movement_forward import exchange_clock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signal-kst", type=pd.Timestamp)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--paired", action="store_true", help="Verify the registered fixed and recalibrated scores on one clock")
    args = parser.parse_args()
    plan = joblib.load(return_paper.PLAN)
    now = pd.Timestamp(kst_now())
    with closing(sqlite3.connect(paper.DB.as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        if args.paired:
            trial = recalibration.load(plan)
            if trial is None:
                parser.error("The paper recalibration is not registered")
            result = verify_pair(db, plan, trial, now, signal=args.signal_kst, clock=exchange_clock)
        else:
            result = verify(db, plan, now, signal=args.signal_kst, clock=exchange_clock)
    label = "admission_pair_settlement" if args.paired else "return_settlement"
    output = args.output or ROOT / "results/verification" / f"binance_{label}_{now.date()}.json"
    write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
