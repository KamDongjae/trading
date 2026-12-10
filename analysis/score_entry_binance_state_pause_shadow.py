"""Freeze and track a static regime veto as a prospective readback only."""
from contextlib import closing
import json

import joblib
import pandas as pd

from score_entry_net_policy_audit import ROOT, TARGET, kst_now, observed_target, pre_entry_mask
from score_entry_policy_shadow import connect
from simulation_review import write_json

PLAN = ROOT / "results/.cache/score_entry_binance_relative_atr_state_pause.json"
VALIDATION = ROOT / "results/score_entry_binance_hourly_state_pause.json"


def freeze(model_path):
    bundle = joblib.load(model_path)
    if PLAN.is_file():
        saved = json.loads(PLAN.read_text(encoding="utf-8-sig"))
        if saved["relative_atr_revision"] != bundle["revision"]:
            raise ValueError("State pause plan is already frozen for a different score revision")
        print("Already registered", saved["registered_at_kst"], saved["paused_cells"], flush=True)
        return
    analysis = json.loads(VALIDATION.read_text(encoding="utf-8-sig"))
    if analysis["relative_atr_revision"] != bundle["revision"]:
        raise ValueError("The pause validation and monitored score revisions differ")
    evidence = analysis["variants"]["relative_atr"]
    cells = [key.split("/", 1) for key, values in evidence["static_evidence"].items() if values["status"] == "loss"]
    fixed = evidence["policies"]["fixed_55"]
    paused = evidence["policies"]["frozen_before_2026"]
    gains = [value["sum_net_pct"] - fixed["omit_entry_month"][month]["sum_net_pct"]
             for month, value in paused["omit_entry_month"].items()]
    if not cells or not gains or min(gains) <= 0 or not all(x["meets_55_and_positive_net_in_this_sample"]
            for x in paused["omit_entry_month"].values()):
        raise ValueError("No validated static state pause for forward comparison")
    if paused["one_position"]["all"]["sum_net_pct"] <= fixed["one_position"]["all"]["sum_net_pct"]:
        raise ValueError("Static pause did not improve the single-position validation")
    saved = {"relative_atr_revision": bundle["revision"], "registered_at_kst": kst_now().isoformat(),
             "selection_data_end_exclusive_kst": "2026-01-01T00:00:00", "threshold": TARGET, "paused_cells": cells,
             "validation_2026": {"fixed": fixed["all"], "with_pause": paused["all"],
                                  "minimum_improvement_omitting_one_month_pct": min(gains)}}
    write_json(PLAN, saved)
    print("Registered", saved["registered_at_kst"], cells, flush=True)


def readback(journal, scope, revision, now):
    if not PLAN.is_file():
        return {"status": "awaiting_plan"}
    plan = json.loads(PLAN.read_text(encoding="utf-8-sig"))
    if plan["relative_atr_revision"] != revision:
        return {"status": "score_revision_differs", "plan": plan}
    registered = pd.Timestamp(plan["registered_at_kst"])
    if registered > now:
        return {"status": "awaiting_plan_at_poll"}
    with closing(connect(journal)) as db:
        rows = pd.read_sql_query("""
            SELECT signal_at, verdict, regime, net_pct, published_at, fill_at, projected_accepted
            FROM policy_signal
            WHERE exchange=? AND model_revision=? AND signal_at>?
            ORDER BY signal_at, ticker
            """, db, params=(scope, revision, plan["registered_at_kst"]))
    cells = set(map(tuple, plan["paused_cells"]))
    stopped = pd.Series([pair in cells for pair in zip(rows.verdict, rows.regime)], index=rows.index, dtype=bool)
    fixed = rows.projected_accepted.eq(1)
    settled = fixed & pre_entry_mask(rows)
    return {"status": "collecting", "plan": plan, "signals_seen_since_registration": len(rows),
            "fixed_55_publications": int(fixed.sum()), "paused_publications": int((fixed & stopped).sum()),
            "fixed_55_pre_entry": observed_target(rows.loc[settled, "net_pct"]),
            "with_pause_pre_entry": observed_target(rows.loc[settled & ~stopped, "net_pct"]),
            "paused_outcomes": observed_target(rows.loc[settled & stopped, "net_pct"])}


if __name__ == "__main__":
    from score_entry_binance_hourly_shadow import ATR_BUNDLE

    freeze(ATR_BUNDLE)
