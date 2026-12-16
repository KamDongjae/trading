"""Select and confirm six-hour regime rules on immutable forward USD-M observations."""

import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_direction_pair_choice as choice
from score_entry_binance_candle_raw_direction_policy import FAILED_STATES, recent_performance, restore_confirmation_times
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, TARGET


AUDIT, STATES = choice.STUDY.AUDIT, choice.SCORE.STATES
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_joint_policy_payout (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    verified_at TEXT NOT NULL,
    long_net_pct REAL NOT NULL,
    short_net_pct REAL NOT NULL,
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (revision, signal_at) REFERENCES paper_calibrated_joint_direction(revision, signal_at)
);
CREATE TABLE IF NOT EXISTS paper_joint_policy_review (
    revision TEXT NOT NULL,
    block_at TEXT NOT NULL,
    sealed_at TEXT NOT NULL CHECK (sealed_at >= block_at),
    rules TEXT NOT NULL,
    PRIMARY KEY (revision, block_at)
);
CREATE TABLE IF NOT EXISTS paper_joint_policy_admission (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    block_at TEXT NOT NULL,
    decided_at TEXT NOT NULL,
    fill_at TEXT NOT NULL,
    complete_at TEXT NOT NULL,
    contract TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('LONG', 'SHORT')),
    probability REAL NOT NULL CHECK (probability BETWEEN 0.55 AND 1),
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (revision, signal_at) REFERENCES paper_calibrated_joint_direction(revision, signal_at),
    FOREIGN KEY (revision, block_at) REFERENCES paper_joint_policy_review(revision, block_at),
    CHECK (signal_at <= decided_at AND decided_at < fill_at AND fill_at < complete_at)
);
"""


def record_payouts(db, revision, offers, verified_at):
    verified = offers.loc[offers.complete_at.le(verified_at) & offers[list(choice.PAYOFFS)].notna().all(axis=1)]
    if not np.isfinite(verified[list(choice.PAYOFFS)].to_numpy(dtype=float)).all():
        raise ValueError("The joint policy needs two finite funded outcomes for each payout")
    with db:
        db.executemany("INSERT OR IGNORE INTO paper_joint_policy_payout VALUES (?,?,?,?,?)",
                       [(revision, row.signal_at.isoformat(), verified_at.isoformat(), float(row.long_net_pct), float(row.short_net_pct))
                        for row in verified.itertuples()])


def payout_book(db, revision, offers, observed):
    known = pd.read_sql_query("""SELECT signal_at,verified_at,long_net_pct,short_net_pct FROM paper_joint_policy_payout
                               WHERE revision=? AND verified_at<=?""", db, params=(revision, observed.isoformat()))
    for field in ("signal_at", "verified_at"):
        known[field] = pd.to_datetime(known[field], format="ISO8601")
    book = offers.drop(columns=list(choice.PAYOFFS)).merge(known, on="signal_at", how="left", validate="one_to_one")
    present = book.verified_at.notna()
    if not book.loc[present, "complete_at"].le(book.loc[present, "verified_at"]).all():
        raise ValueError("A joint payout receipt cannot precede the four-hour exit")
    return book


def proof(offers, rule, *, qualifying_only=False):
    model, cut, payoff = rule["model"], rule["cut"], rule["positive_expected_net"]
    scored = choice.choose(offers, model, cut, payoff)
    booked = AUDIT.execute(scored.loc[scored.admitted], "probability")
    verified = booked.dropna(subset=["long_net_pct", "short_net_pct"])
    enough_trades = len(verified) >= MIN_CALIBRATION and verified.block_start.nunique() >= MIN_CONFIRMATION_MONTHS
    robust = enough_trades and choice.STUDY.frontier.robust_at_cost(verified)
    if qualifying_only and (not robust or len(booked) != len(verified)):
        return None
    ranked = AUDIT.execute(scored, "probability")
    ordered = ranked.dropna(subset=["long_net_pct", "short_net_pct"])
    order = choice.SCORE.REPLAY.concordance(ordered, ("verdict",))
    control = choice.choose(offers, "raw", 0., False).set_index("signal_at")
    delta = verified.net_pct.to_numpy() - control.loc[verified.signal_at, "net_pct"].to_numpy()
    omissions = {month.isoformat(): float(delta[verified.block_start.ne(month)].sum()) for month in verified.block_start.unique()}
    due_unverified = max(len(booked) - len(verified), len(ranked) - len(ordered))
    enough = enough_trades and due_unverified == 0
    improved = model == "raw" or (bool(omissions) and min(omissions.values()) > 0.)
    passed = bool(enough and robust and order["ordering_supported"] and improved)
    quality = AUDIT.quality(verified)["verified"]
    return {"verified_positions": len(verified), "unverified_clocks": due_unverified, "months": int(verified.block_start.nunique()),
            "latest_verified_at_kst": ordered.verified_at.max().isoformat() if len(ordered) else None,
            "win_pct": quality["win_pct"], "sum_net_pct": quality["sum_net_pct"], "score_order": order,
            "worst_net_pct_after_month_omission": float(verified.net_pct.sum() - verified.groupby("block_start").net_pct.sum().max())
            if len(verified) else None, "same_clock_net_delta_pct": float(delta.sum()), "same_clock_net_omission_delta_pct": omissions,
            "enough_verified_sample": bool(enough), "passes_55_profit_and_score": passed}


def choose_rule(offers, arms):
    candidates = []
    if offers.signal_at.nunique() >= MIN_CALIBRATION and offers.block_start.nunique() >= MIN_CONFIRMATION_MONTHS:
        methods = dict.fromkeys([("raw", False), *arms.values()])
        for model, positive in methods:
            for cut in choice.CUTS:
                rule = {"model": model, "cut": cut, "positive_expected_net": positive}
                checked = proof(offers, rule, qualifying_only=True)
                if checked is not None and checked["passes_55_profit_and_score"]:
                    candidates.append((checked["worst_net_pct_after_month_omission"], checked["verified_positions"], -cut, rule, checked))
    return max(candidates, key=lambda item: item[:3])[-2:] if candidates else (None, None)


def next_state(book, previous, arms, selected_at):
    rule = previous.get("rule")
    if rule and previous["status"] not in FAILED_STATES:
        start = pd.Timestamp(previous["candidate_selected_at_kst"])
        future = book.loc[book.signal_at.gt(start)]
        checked = proof(future, rule)
        if not checked["enough_verified_sample"]:
            state = "awaiting_confirmation"
        else:
            state = "confirmed" if checked["passes_55_profit_and_score"] else "confirmation_failed"
        result = {**previous, "status": state, "forward": checked}
        if confirmation := previous.get("confirmed_at_kst"):
            recent = future.loc[future.signal_at.gt(pd.Timestamp(confirmation))]
            scored = choice.choose(recent, rule["model"], rule["cut"], rule["positive_expected_net"])
            positions = AUDIT.execute(scored.loc[scored.admitted], "probability").sort_values("signal_at")
            monitor = recent_performance(positions.net_pct)
            result["post_confirmation"] = monitor
            if monitor["enough_evidence"] and not monitor["passes"]:
                result["status"] = "performance_failed"
        elif state == "confirmed":
            result["confirmed_at_kst"] = selected_at.isoformat()
        return result
    rule, training = choose_rule(AUDIT.recent(book, selected_at), arms)
    verified = book.verified_at.notna()
    return {"status": "awaiting_confirmation" if rule else "awaiting_training", "rule": rule,
            "training": training, "candidate_selected_at_kst": selected_at.isoformat() if rule else None,
            "known_paired_clocks": int(verified.sum()), "forward": None}


def review(db, revision, arms, offers, checked_at):
    record_payouts(db, revision, offers, checked_at)
    block = checked_at.floor("6h").isoformat()
    latest = db.execute("""SELECT block_at,sealed_at,rules FROM paper_joint_policy_review
                           WHERE revision=? AND block_at<=? AND sealed_at<=? ORDER BY block_at DESC LIMIT 1""",
                        (revision, block, checked_at.isoformat())).fetchone()
    book = payout_book(db, revision, offers, checked_at)
    # Keep the normal settlement lag so awaiting quotes do not bias the most recent review block.
    eligible = book.loc[(book.complete_at + AUDIT.SETTLEMENT_LAG).lt(checked_at)]
    if latest is None or latest["block_at"] != block:
        previous = {} if latest is None else json.loads(latest["rules"])
        if latest is not None:
            restore_confirmation_times(previous, db.execute("""SELECT sealed_at,rules FROM paper_joint_policy_review
                                       WHERE revision=? AND sealed_at<=? ORDER BY block_at""", (revision, latest["sealed_at"])),
                                       selected_field="candidate_selected_at_kst")
        rules = {state: next_state(eligible.loc[eligible.market_regime.eq(state)], previous.get(state, {}), arms, checked_at)
                 for state in STATES}
        with db:
            db.execute("INSERT OR IGNORE INTO paper_joint_policy_review VALUES (?,?,?,?)",
                       (revision, block, checked_at.isoformat(), json.dumps(rules, allow_nan=False)))
            latest = db.execute("SELECT block_at,sealed_at,rules FROM paper_joint_policy_review WHERE revision=? AND block_at=?",
                                (revision, block)).fetchone()
        if latest["sealed_at"] > checked_at.isoformat():
            raise ValueError("A joint paper rule cannot be read before its review was sealed")
    recent = AUDIT.recent(eligible, checked_at).dropna(subset=["verified_at"])
    readiness = {}
    for state in STATES:
        paid = recent.loc[recent.market_regime.eq(state)]
        months = int(paid.block_start.nunique())
        readiness[state] = {"verified_training_clocks": len(paid), "verified_training_months": months,
                            "training_input_minimum_met": len(paid) >= MIN_CALIBRATION and months >= MIN_CONFIRMATION_MONTHS}
    return {"status": "reviewed", "cadence_hours": 6, "block_kst": latest["block_at"], "sealed_at_kst": latest["sealed_at"],
            "by_regime": json.loads(latest["rules"]), "verification_as_of_kst": checked_at.isoformat(),
            "minimum_verified_positions_per_rule": MIN_CALIBRATION, "minimum_verified_months_per_rule": MIN_CONFIRMATION_MONTHS,
            "training_readiness": readiness}


def admit(db, revision, row, now, forecast_seal):
    signal = row.signal_at.iat[0]
    state = row.market_regime.iat[0]
    latest = db.execute("""SELECT block_at,rules FROM paper_joint_policy_review WHERE revision=? AND sealed_at<?
                           ORDER BY block_at DESC LIMIT 1""", (revision, signal.isoformat())).fetchone()
    if latest is None:
        return {"status": "awaiting_review", "admitted": False}
    evidence = json.loads(latest["rules"])[state]
    if evidence["status"] != "confirmed":
        return {"status": evidence["status"], "admitted": False}
    rule = evidence["rule"]
    selected = choice.choose(row, rule["model"], rule["cut"], rule["positive_expected_net"]).iloc[0]
    if not selected.admitted or selected.probability < TARGET:
        return {"status": "below_active_gate", "admitted": False}
    decided = max(now(), forecast_seal)
    if decided >= selected.timestamp:
        return {"status": "missed_paper_fill", "admitted": False}
    inserted = db.execute("""INSERT OR IGNORE INTO paper_joint_policy_admission
           SELECT ?,?,?,?,?,?,?,?,? WHERE NOT EXISTS (
                SELECT 1 FROM paper_joint_policy_admission WHERE revision=? AND fill_at<? AND complete_at>?)""",
                          (revision, selected.signal_at.isoformat(), latest["block_at"], decided.isoformat(), selected.timestamp.isoformat(),
                           selected.complete_at.isoformat(), selected.contract, selected.verdict, float(selected.probability),
                           revision, selected.complete_at.isoformat(), selected.timestamp.isoformat())).rowcount
    return {"status": "paper_admitted" if inserted else "capacity_already_allocated", "admitted": bool(inserted)}


def realized(db, revision, offers, observed, verified_through):
    raw = pd.read_sql_query("""SELECT a.signal_at,a.decided_at AS admitted_at,a.fill_at AS entry,a.complete_at AS exit_at,
                                     a.contract,a.verdict,a.probability,r.sealed_at AS rule_seal
                              FROM paper_joint_policy_admission a LEFT JOIN paper_joint_policy_review r
                              ON a.revision=r.revision AND a.block_at=r.block_at
                              WHERE a.revision=? AND a.decided_at<=? ORDER BY a.signal_at""", db, params=(revision, observed.isoformat()))
    for field in ("signal_at", "admitted_at", "entry", "exit_at", "rule_seal"):
        raw[field] = pd.to_datetime(raw[field], format="ISO8601")
    placed = raw.merge(payout_book(db, revision, offers, verified_through), on="signal_at", validate="one_to_one")
    if len(placed) != len(raw):
        raise ValueError("Every adaptive admission needs its immutable joint hour")
    long = placed.verdict.eq("LONG")
    expected = placed.long_contract.where(long, placed.short_contract)
    if (not placed.contract.eq(expected).all() or not placed.rule_seal.lt(placed.signal_at).all()
            or not placed.decided_at.le(placed.admitted_at).all() or not placed.admitted_at.lt(placed.timestamp).all()
            or not placed.entry.eq(placed.timestamp).all() or not placed.exit_at.eq(placed.complete_at).all()
            or placed.timestamp.shift(-1).lt(placed.complete_at).any()):
        raise ValueError("Adaptive admissions must preserve the selected raw leaders and one four-hour slot")
    paired = placed.assign(net_pct=placed.long_net_pct.where(long, placed.short_net_pct))
    due = paired.complete_at.le(observed)
    paid = paired.loc[due].dropna(subset=["net_pct"])
    return {"admitted": len(paired), "awaiting_exit": int((~due).sum()), "unverified_due": int(due.sum()) - len(paid),
            "paid": AUDIT.quality(paid)["verified"],
            "by_regime": {state: AUDIT.quality(paid.loc[paid.market_regime.eq(state)])["verified"] for state in STATES}}
