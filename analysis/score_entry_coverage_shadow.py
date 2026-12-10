"""Evaluate a frozen alternate cutoff against the original prospective score log."""
from contextlib import closing
import json

import pandas as pd

from score_entry_net_policy_audit import STATES, observed_target, pre_entry_mask
from score_entry_policy_shadow import connect


def registration(path, exchange, block):
    if not path.is_file():
        return None
    with closing(connect(path)) as database:
        row = database.execute(
            "SELECT score_revision, registered_at, expires_at FROM policy_coverage_trial WHERE exchange=? AND block_start=?",
            (exchange, block.isoformat()),
        ).fetchone()
    if row is None:
        return None
    return {"block_start_kst": block.isoformat(), "score_revision": row[0],
            "registered_at_kst": row[1], "expires_at_kst": row[2]}


def register(path, *, exchange, block, revision, frozen_at, expires, plan):
    known = pd.Timestamp(plan["latest_calibration_outcome_kst"])
    if not known < block <= frozen_at < expires:
        raise ValueError("Coverage trial must use pre-block outcomes and freeze before expiration")
    encoded = json.dumps(plan, ensure_ascii=False, sort_keys=True, allow_nan=False)
    with closing(connect(path)) as database, database:
        result = database.execute(
            "INSERT INTO policy_coverage_trial (exchange, block_start, score_revision, registered_at, expires_at, plan) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            (exchange, block.isoformat(), revision, frozen_at.isoformat(), expires.isoformat(), encoded),
        )
        saved = database.execute(
            "SELECT score_revision, registered_at, expires_at, plan FROM policy_coverage_trial "
            "WHERE exchange=? AND block_start=?",
            (exchange, block.isoformat()),
        ).fetchone()
        if saved[0] != revision or saved[2] != expires.isoformat() or saved[3] != encoded:
            raise ValueError("A different prospective cutoff is already frozen for this block")
    return {"block_start_kst": block.isoformat(), "registered_at_kst": saved[1], "expires_at_kst": saved[2],
            "score_revision": revision, "newly_registered": result.rowcount == 1, "plan": plan}


def report_trial(records, now, active_revision, revision, block, registered, expires, plan):
    signal = pd.to_datetime(records.signal_at, format="ISO8601")
    published = pd.to_datetime(records.published_at, format="ISO8601")
    start, stop = pd.Timestamp(registered), pd.Timestamp(expires)
    rows = records.loc[records.model_revision.eq(revision) & signal.gt(start) & published.ge(signal)
                       & published.lt(stop)].copy()
    cuts = plan["cuts"]
    baseline = rows.cost_win_probability.ge(plan["baseline_cut"])
    candidate_cut = [cuts[state][side]["cut"] for state, side in zip(rows.regime, rows.verdict)]
    selected = rows.cost_win_probability.ge(candidate_cut)
    primary = pre_entry_mask(rows)

    def stats(flag):
        accepted = rows.loc[flag]
        measured = rows.loc[flag & primary]
        return {
            "publications": len(accepted), "pre_entry_4h": observed_target(measured.net_pct),
            "by_regime": {s: observed_target(measured.loc[measured.regime.eq(s), "net_pct"]) for s in STATES},
            "by_side": {s: observed_target(measured.loc[measured.verdict.eq(s), "net_pct"]) for s in ("LONG", "SHORT")},
        }

    status = "closed_to_new_signals" if now >= stop else (
        "collecting" if revision == active_revision else "score_revision_replaced"
    )
    return {
        "block_start_kst": block, "registered_at_kst": registered, "expires_at_kst": expires,
        "score_revision": revision, "status": status,
        "plan": plan, "eligible_publications": len(rows), "matched_pre_entry_outcomes": int(primary.sum()),
        "baseline": stats(baseline), "calibrated_cut": stats(selected),
        "paired": {
            "both": observed_target(rows.loc[primary & baseline & selected, "net_pct"]),
            "baseline_only": observed_target(rows.loc[primary & baseline & ~selected, "net_pct"]),
            "candidate_only": observed_target(rows.loc[primary & ~baseline & selected, "net_pct"]),
        },
    }


def readback(path, exchange, records, now, active_revision):
    with closing(connect(path)) as database:
        trials = database.execute(
            "SELECT score_revision, block_start, registered_at, expires_at, plan FROM policy_coverage_trial "
            "WHERE exchange=? ORDER BY block_start",
            (exchange,),
        ).fetchall()
    return [report_trial(records, now, active_revision, revision, block, start, end, json.loads(plan))
            for revision, block, start, end, plan in trials]
