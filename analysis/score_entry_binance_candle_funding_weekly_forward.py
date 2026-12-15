"""Freeze weekly paper criteria from verified archived and already settled forward scores."""
import argparse
from hashlib import sha256
from io import BytesIO
import inspect
import json
from pathlib import Path
import sqlite3

import joblib
import pandas as pd

import score_entry_binance_candle_funding_paper_plan as plan
import score_entry_binance_candle_funding_regime_review as regime
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


SEED = plan.PLANS.with_name("binance_funding_weekly_seed.json")
WEEK = "W-SUN"
SCHEMA = """
CREATE TABLE IF NOT EXISTS funding_regime_week (
    revision TEXT NOT NULL,
    week_start TEXT NOT NULL,
    frozen_at TEXT NOT NULL CHECK (frozen_at >= week_start),
    evidence TEXT NOT NULL,
    PRIMARY KEY (revision, week_start)
)
"""
FIELDS = ("signal_at", "timestamp", "complete_at", "block_start", "market_regime", "verdict", "ticker",
          "probability", "adverse_wick_to_atr", "net_pct")


def register_seed(cache, control, directory=plan.PLANS, output=SEED, now=kst_now):
    if control is None:
        raise ValueError("Register the baseline combined paper scorer before installing weekly evidence")
    compressed = cache.read_bytes()
    report = plan.blend.OUTPUT.read_bytes()
    source_sha = sha256(report).hexdigest()
    saved = joblib.load(BytesIO(compressed))
    if saved["source_sha256"] != source_sha:
        raise ValueError("The weekly seed must reproduce the published funding-score archive")
    sources = [plan.load(path, control) for path in sorted(directory.glob("????-??.zip"))]
    official = next((bundle["metadata"] for bundle in reversed(sources)
                     if bundle["metadata"].get("role") is None and bundle["metadata"]["evidence_sha256"] == source_sha), None)
    if official is None:
        raise ValueError("The weekly seed has no approved monthly model with the same evidence")
    year = max(saved["forecasts"])
    reference = json.loads(report)["results"][str(year)]
    rows = saved["forecasts"][year]
    future = rows.loc[rows.signal_at.ge(pd.Timestamp(year, 1, 1))]
    if len(future) != reference["clocks"] or future.signal_at.max().isoformat() != reference["latest_signal_kst"]:
        raise ValueError("The weekly seed changed the verified decision clocks")
    fixed = plan.ranges.apply(future, reference["frozen_wick"])
    expected = reference["models"]["monthly_regime_blend"]["policies"]["fixed_55_and_wick"]["one_position"]
    if plan.pair.policy_summary(fixed)["one_position"] != expected or rows.complete_at.max() >= now():
        raise ValueError("The weekly seed must reproduce the published four-hour settlements using earlier prices")
    settings = {"base_revision": control["metadata"]["revision"], "source_plan_revision": official["revision"],
                "configured_at_kst": now().isoformat(), "cache_path": str(cache.resolve()), "source_sha256": source_sha,
                "cache_sha256": sha256(compressed).hexdigest(), "year": year, "scored_clocks": len(rows),
                "latest_archive_settlement_kst": rows.complete_at.max().isoformat()}
    write_json(output, settings)
    return settings


def load_seed(path, base_revision):
    settings = json.loads(path.read_text(encoding="utf-8"))
    if settings["base_revision"] != base_revision:
        raise ValueError("The historical seed uses a different frozen score revision")
    binary = Path(settings["cache_path"]).read_bytes()
    if sha256(binary).hexdigest() != settings["cache_sha256"]:
        raise ValueError("The historical weekly seed checksum has changed")
    saved = joblib.load(BytesIO(binary))
    rows = saved["forecasts"][settings["year"]]
    if (saved["source_sha256"] != settings["source_sha256"] or len(rows) != settings["scored_clocks"]
            or rows.complete_at.max().isoformat() != settings["latest_archive_settlement_kst"]):
        raise ValueError("The historical seed no longer matches its validation receipt")
    return settings, rows[list(FIELDS)].assign(settled_at=rows.complete_at)


def calendar_revision(base_revision, settings):
    methods = (regime.fit, regime.eligible, regime.pooled.forecast_month, regime.pooled.evidence,
               regime.pooled.choose_evidence, regime.pooled.guards.independently_validate)
    return joblib.hash((base_revision, settings["cache_sha256"], WEEK, TARGET, [inspect.getsource(method) for method in methods]))


def stored_calendar(db, revision):
    stored = db.execute("SELECT week_start, frozen_at, evidence FROM funding_regime_week WHERE revision=? ORDER BY week_start",
                        (revision,)).fetchall()
    return [{"week_kst": start, "frozen_at_kst": frozen, **json.loads(evidence)} for start, frozen, evidence in stored]


def portfolio(live, calendar, observed):
    covered, chosen = [], []
    signal_week = live.signal_at.dt.to_period(WEEK).dt.start_time
    for snapshot in calendar:
        start, frozen = (pd.Timestamp(snapshot[field]) for field in ("week_kst", "frozen_at_kst"))
        if frozen > observed:
            continue
        fresh = live.loc[signal_week.eq(start) & live.signal_at.gt(frozen) & live.sealed_at.gt(frozen)]
        covered.append(fresh)
        chosen.append(regime.eligible(fresh, snapshot["decisions"]))
    common = pd.concat(covered) if covered else live.iloc[:0]
    booked = regime.EXECUTION.DISJOINT(pd.concat(chosen) if chosen else live.iloc[:0])
    return common, booked


def review(db, verified, base_revision, now, *, seed=SEED, fetch=None):
    if not seed.is_file():
        return {"status": "historical_seed_not_registered"}
    settings, archive = load_seed(seed, base_revision)
    observed = now()
    if pd.Timestamp(settings["configured_at_kst"]) > observed:
        return {"status": "historical_seed_not_yet_registered"}
    week = observed.to_period(WEEK).start_time
    live = regime.normalize_book(verified, observed)
    if len(live):
        archive = archive.loc[archive.signal_at.lt(live.signal_at.min())]
    revision = calendar_revision(base_revision, settings)
    db.execute(SCHEMA)
    if not db.execute("SELECT 1 FROM funding_regime_week WHERE revision=? AND week_start=?",
                      (revision, week.isoformat())).fetchone():
        start = week - pd.DateOffset(months=regime.LOOKBACK_MONTHS)
        archived_priors = archive.loc[archive.settled_at.lt(week) & archive.signal_at.ge(start)]
        live_priors = live.loc[live.settled_at.lt(week) & live.signal_at.ge(start), [*FIELDS, "settled_at"]]
        known = pd.concat([archived_priors, live_priors], ignore_index=True)
        evidence = {**regime.fit(known, week, observed), "archived_settlements": len(archived_priors),
                    "forward_settlements": len(live_priors)}
        frozen = now()
        if frozen.to_period(WEEK).start_time == week:
            with db:
                db.execute("INSERT OR IGNORE INTO funding_regime_week VALUES(?,?,?,?)",
                           (revision, week.isoformat(), frozen.isoformat(), json.dumps(evidence, allow_nan=False)))
    calendar = stored_calendar(db, revision)
    common, booked = portfolio(live, calendar, observed)
    result = regime.outcomes(booked)
    reference = regime.outcomes(common.loc[common.monthly_admitted.eq(1)])
    report = {"status": "paper_comparison", "revision": revision, "source_plan_revision": settings["source_plan_revision"],
              "current_week": next((item for item in calendar if item["week_kst"] == week.isoformat()), None),
              "snapshots": len(calendar), "covered_sealed_clocks": len(common), "weekly": result,
              "registered_monthly_on_same_clocks": reference}
    if fetch is not None:
        import score_entry_binance_candle_funding_exit_forward as exit_review

        try:
            report["take_8_paper"] = exit_review.review(db, booked, revision, fetch, now)
        except (KeyError, OSError, ValueError, sqlite3.Error) as error:
            report["take_8_paper"] = {"status": "unavailable", "detail": str(error)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-seed", type=Path, required=True)
    print(json.dumps(register_seed(parser.parse_args().register_seed, plan.combined.load()), allow_nan=False))
