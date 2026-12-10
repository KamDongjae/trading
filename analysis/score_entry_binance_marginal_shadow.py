"""Record weekly ATR threshold decisions and score future Binance signals in shadow."""
from contextlib import closing
import json
import math

import pandas as pd

from score_entry_binance_state_pause_shadow import PLAN as PAUSE_PLAN
from score_entry_net_policy_audit import ROOT, TARGET, kst_now, observed_target, pre_entry_mask, score_win_order
from score_entry_policy_shadow import connect
from simulation_review import write_json


TRIAL = ROOT / "results/.cache/score_entry_binance_relative_atr_weekly_cuts.json"
FIELDS = ["timestamp", "complete_at", "ticker", "verdict", "market_regime", "probability", "net_pct"]
MODE = "recent_6_months"


def week_start(timestamp):
    return timestamp.to_period("W-SUN").start_time


def freeze():
    import joblib
    from threadpoolctl import threadpool_limits

    import score_entry_binance_hourly_marginal_cuts as trial
    import score_entry_binance_hourly_outcome_size as archive
    import score_entry_binance_hourly_shadow as online
    from score_entry_relative_strength import relative_features

    atr = joblib.load(online.ATR_BUNDLE)
    if TRIAL.is_file():
        saved = json.loads(TRIAL.read_text(encoding="utf-8-sig"))
        if saved["score_revision"] != atr["revision"]:
            raise ValueError("Weekly trial is frozen for a different score revision")
        print("Already registered", saved["registered_at_kst"], flush=True)
        return
    static = json.loads(PAUSE_PLAN.read_text(encoding="utf-8-sig"))
    report = json.loads(trial.OUTPUT.read_text(encoding="utf-8-sig"))
    older, current = (report["annual"][year] for year in ("2025", "2026"))
    if (report["score_revision"] != atr["revision"] or static["relative_atr_revision"] != atr["revision"]
            or sorted(static["paused_cells"]) != sorted(current["reference_paused_cells"])):
        raise ValueError("Weekly trial validation differs from the registered score or baseline")
    base = current["policies"]["state_pause"]
    tested = current["policies"][MODE]
    single = tested["one_position"]["all"]
    minimum = min(tested["omit_test_month_delta"].values())
    if (not tested["all"]["meets_55_and_positive_net_in_this_sample"]
            or not single["meets_55_and_positive_net_in_this_sample"]
            or minimum <= 0 or single["sum_net_pct"] <= base["one_position"]["all"]["sum_net_pct"]
            or older["policies"][MODE]["all"]["sum_net_pct"] < older["policies"]["state_pause"]["all"]["sum_net_pct"]):
        raise ValueError("Weekly trial did not qualify for prospective comparison")
    with threadpool_limits(limits=4):
        _, ledger, _ = archive.read_ledger(joblib.load(online.BUNDLE))
        rows = online.score_inputs(relative_features(ledger[2026]), atr)
    registered = kst_now()
    begin = week_start(registered)
    seed = rows.loc[rows.timestamp.ge(begin - pd.DateOffset(months=trial.RECENT_MONTHS)) & rows.complete_at.lt(registered), FIELDS]
    # Recreate the actual tested handoff before registering it on the live journal.
    last_week = tested["weekly_decisions"][-1]
    checked = pd.Timestamp(last_week["week_start_kst"])
    known = rows.loc[rows.timestamp.ge(checked - pd.DateOffset(months=trial.RECENT_MONTHS)) & rows.complete_at.lt(checked)]
    _, changes = trial.weekly_levels(known, set(map(tuple, static["paused_cells"])))
    if changes != last_week["changed_cells"] or seed.empty:
        raise ValueError("The current archive does not reproduce the last validated weekly decision")
    saved = {"score_revision": atr["revision"], "registered_at_kst": registered.isoformat(), "policy": MODE,
             "lookback_months": trial.RECENT_MONTHS, "paused_cells": static["paused_cells"],
             "validation_2026": {"state_pause": base["all"], "weekly_cut": tested["all"],
                                  "minimum_gain_omitting_one_month_pct": minimum},
             "archive_seed": json.loads(seed.to_json(orient="records", date_format="iso", date_unit="us"))}
    write_json(TRIAL, saved)
    print("Registered", saved["registered_at_kst"], "seed rows:", len(seed), flush=True)


def record_week(db, scope, plan, week, now, rows):
    from score_entry_binance_hourly_marginal_cuts import weekly_levels

    key = (scope, plan["score_revision"], plan["registered_at_kst"], week.isoformat())
    query = """
        SELECT decision FROM policy_atr_weekly_cut
        WHERE exchange=? AND model_revision=? AND trial_start=? AND week_start=?
    """
    saved = db.execute(query, key).fetchone()
    if saved is not None:
        return
    oldest = week - pd.DateOffset(months=plan["lookback_months"])
    prior = pd.DataFrame.from_records(plan["archive_seed"], columns=FIELDS)
    for field in ("timestamp", "complete_at"):
        prior[field] = pd.to_datetime(prior[field], format="ISO8601")
    live = rows.loc[pre_entry_mask(rows) & rows.complete_at.lt(week), FIELDS]
    past = pd.concat([prior, live], ignore_index=True) if not live.empty else prior
    known = past.loc[past.timestamp.ge(oldest) & past.complete_at.lt(week)].copy()
    known["block_start"] = known.timestamp.dt.to_period("M").dt.start_time
    _, changes = weekly_levels(known, set(map(tuple, plan["paused_cells"])))
    decision = {"week_start_kst": week.isoformat(), "recorded_at_kst": max(now, kst_now()).isoformat(),
                "changed_cells": changes, "settled_training_signals": len(known),
                "last_outcome_kst": known.complete_at.max().isoformat() if len(known) else None}
    db.execute("INSERT OR IGNORE INTO policy_atr_weekly_cut VALUES (?, ?, ?, ?, ?)", (*key, json.dumps(decision)))


def compare(rows, decisions, paused):
    from score_entry_binance_hourly_2026 import disjoint

    baseline = pd.Series(False, index=rows.index)
    accepted = baseline.copy()
    scored = baseline.copy()
    cells = rows.verdict + "/" + rows.market_regime
    defaults = pd.Series(TARGET, index=rows.index).mask(cells.isin(paused), math.inf)
    weeks = rows.timestamp.dt.to_period("W-SUN").dt.start_time
    for decision in decisions:
        window = weeks.eq(pd.Timestamp(decision["week_start_kst"])) & rows.timestamp.gt(pd.Timestamp(decision["recorded_at_kst"]))
        levels = {key: math.inf if value["cut"] == "paused" else value["cut"] for key, value in decision["changed_cells"].items()}
        scores = rows.loc[window, "probability"]
        scored.loc[window] = True
        baseline.loc[window] = scores.ge(defaults.loc[window])
        accepted.loc[window] = scores.ge(cells.loc[window].map(levels).fillna(defaults.loc[window]))
    timed = pre_entry_mask(rows)
    base = rows.loc[timed & baseline]
    selected = rows.loc[timed & accepted]
    matched = rows.loc[timed & scored].copy()
    matched["month"] = matched.timestamp.dt.to_period("M")
    return {"comparable_publications": int(scored.sum()), "baseline_publications": int(baseline.sum()),
            "weekly_publications": int(accepted.sum()), "state_pause_pre_entry": observed_target(base.net_pct),
            "weekly_cut_pre_entry": observed_target(selected.net_pct),
            "one_position_pre_entry": {"state_pause": observed_target(disjoint(base).net_pct),
                                       "weekly_cut": observed_target(disjoint(selected).net_pct)},
            "score_order": score_win_order(matched, "probability", ("month", "market_regime", "verdict")),
            "added_vs_baseline": observed_target(rows.loc[timed & accepted & ~baseline, "net_pct"]),
            "removed_vs_baseline": observed_target(rows.loc[timed & baseline & ~accepted, "net_pct"])}


def readback(journal, scope, revision, now):
    if not TRIAL.is_file():
        return {"status": "awaiting_plan"}
    plan = json.loads(TRIAL.read_text(encoding="utf-8-sig"))
    public = {key: value for key, value in plan.items() if key != "archive_seed"}
    if plan["score_revision"] != revision:
        return {"status": "score_revision_differs", "plan": public}
    if pd.Timestamp(plan["registered_at_kst"]) > now:
        return {"status": "awaiting_plan_at_poll"}
    with closing(connect(journal)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS policy_atr_weekly_cut (
                exchange TEXT NOT NULL, model_revision TEXT NOT NULL, trial_start TEXT NOT NULL,
                week_start TEXT NOT NULL, decision TEXT NOT NULL,
                PRIMARY KEY (exchange, model_revision, trial_start, week_start)
            )
        """)
        rows = pd.read_sql_query("""
            SELECT signal_at AS timestamp, outcome_known_at AS complete_at, verdict, regime AS market_regime,
                   ticker, published_at, fill_at, cost_win_probability AS probability, net_pct
            FROM policy_signal
            WHERE exchange=? AND model_revision=? AND signal_at>? AND published_at<=?
        """, db, params=(scope, revision, plan["registered_at_kst"], now.isoformat()))
        for field in ("timestamp", "complete_at"):
            rows[field] = pd.to_datetime(rows[field], format="ISO8601")
        rows.loc[rows.complete_at.isna() | rows.complete_at.gt(now), "net_pct"] = math.nan
        current_week = week_start(now)
        record_week(db, scope, plan, current_week, now, rows)
        decisions = [json.loads(item) for item, in db.execute("""
            SELECT decision FROM policy_atr_weekly_cut
            WHERE exchange=? AND model_revision=? AND trial_start=? AND week_start<=? ORDER BY week_start
        """, (scope, revision, plan["registered_at_kst"], current_week.isoformat()))]
    baseline_paused = {"/".join(cell) for cell in plan["paused_cells"]}
    return {"status": "collecting", "plan": public, "weeks_recorded": len(decisions), "current_week": decisions[-1],
            **compare(rows, decisions, baseline_paused)}


if __name__ == "__main__":
    freeze()
