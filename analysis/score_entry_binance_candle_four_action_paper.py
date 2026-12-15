"""Record both funded directions on both pre-fill Binance paper leaders."""

import numpy as np
import pandas as pd

from score_entry_net_policy_audit import STATES, observed_target


PAYOUTS = {"long_net_pct": "long_leader_long_pct", "long_opposite_net_pct": "long_leader_short_pct",
           "short_net_pct": "short_leader_short_pct", "short_opposite_net_pct": "short_leader_long_pct"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_joint_four_action_payout (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    verified_at TEXT NOT NULL,
    long_leader_long_pct REAL NOT NULL,
    long_leader_short_pct REAL NOT NULL,
    short_leader_short_pct REAL NOT NULL,
    short_leader_long_pct REAL NOT NULL,
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (revision, signal_at) REFERENCES paper_calibrated_joint_direction(revision, signal_at)
);
"""


def record(db, revision, offers, now):
    paid = offers.loc[offers.complete_at.le(now) & offers[list(PAYOUTS)].notna().all(axis=1)]
    same = paid.long_contract.eq(paid.short_contract)
    if (not np.isfinite(paid[list(PAYOUTS)].to_numpy(dtype=float)).all()
            or not np.allclose(paid.loc[same, "long_net_pct"], paid.loc[same, "short_opposite_net_pct"], rtol=0., atol=1e-10)
            or not np.allclose(paid.loc[same, "short_net_pct"], paid.loc[same, "long_opposite_net_pct"], rtol=0., atol=1e-10)):
        raise ValueError("The same contract must reconcile both funded sides across the two ledgers")
    with db:
        db.executemany("""INSERT OR IGNORE INTO paper_joint_four_action_payout
                     (revision,signal_at,verified_at,long_leader_long_pct,long_leader_short_pct,short_leader_short_pct,short_leader_long_pct)
                     VALUES (?,?,?,?,?,?,?)""", ((revision, signal.isoformat(), now.isoformat(), *amounts)
                                                 for signal, *amounts in paid[["signal_at", *PAYOUTS]].itertuples(index=False, name=None)))


def read(db, revision, offers, observed):
    stored = pd.read_sql_query("""SELECT signal_at,verified_at,long_leader_long_pct,long_leader_short_pct,
                                        short_leader_long_pct,short_leader_short_pct
                                 FROM paper_joint_four_action_payout WHERE revision=? AND verified_at<=?""",
                               db, params=(revision, observed.isoformat()))
    for field in ("signal_at", "verified_at"):
        stored[field] = pd.to_datetime(stored[field], format="ISO8601")
    stored = stored.astype({field: float for field in PAYOUTS.values()})
    records = offers.merge(stored, on="signal_at", validate="one_to_one")
    if len(records) != len(stored) or not records.complete_at.le(records.verified_at).all():
        raise ValueError("A four-action receipt needs the original forecast and completed holding window")
    return records


def position_evidence(offers, stored, booked, observed):
    verified = booked[["signal_at", "verdict"]].merge(stored, on="signal_at", validate="one_to_one")
    chosen = verified.long_leader_long_pct.where(verified.verdict.eq("LONG"), verified.short_leader_short_pct)
    native_best = verified[["long_leader_long_pct", "short_leader_short_pct"]].max(axis=1)
    four_best = verified[list(PAYOUTS.values())].max(axis=1)
    losses = chosen.le(0.)
    return {"published_clocks": len(offers), "verified_clocks": len(stored),
            "distinct_leader_clocks": int(stored.long_contract.ne(stored.short_contract).sum()),
            "due_without_four_action_receipts": int(offers.complete_at.le(observed).sum()) - len(stored),
            "raw_55_positions": len(booked), "raw_55_funded": observed_target(chosen),
            "best_two_native_in_hindsight": observed_target(native_best), "best_four_in_hindsight": observed_target(four_best),
            "raw_losses_with_profitable_non_native_only": int((losses & native_best.le(0.) & four_best.gt(0.)).sum()),
            "raw_losses_with_no_profitable_action": int((losses & four_best.le(0.)).sum())}


def summarize(db, revision, offers, booked, observed, checked):
    if not set(PAYOUTS).issubset(offers.columns):
        return {"status": "awaiting_opposite_funding"}
    record(db, revision, offers, checked)
    stored = read(db, revision, offers, checked)
    by_regime = {state: position_evidence(offers.loc[offers.market_regime.eq(state)], stored.loc[stored.market_regime.eq(state)],
                                         booked.loc[booked.market_regime.eq(state)], observed) for state in STATES}
    return {"status": "observing", "revision": revision,
            "overall": position_evidence(offers, stored, booked, observed), "by_regime": by_regime}
