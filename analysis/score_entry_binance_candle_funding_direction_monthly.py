"""Freeze the next month's conditional direction rules from known funded outcomes."""
from hashlib import sha256
import json

import pandas as pd

import score_entry_binance_candle_funding_continuity as continuity
import score_entry_binance_candle_funding_direction_forward as direction
from score_entry_binance_funding_payments import BOUNDARY, MAX_PRIOR_AGE, cashflows, parse_events
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET


SCHEMA = """
CREATE TABLE IF NOT EXISTS funding_direction_month_revision (
    seed_revision TEXT NOT NULL,
    month_start TEXT NOT NULL,
    funding_revision TEXT NOT NULL,
    trial_json TEXT NOT NULL,
    PRIMARY KEY (seed_revision, month_start, funding_revision)
);
"""
ARCHIVE_SCHEMA = """
CREATE TABLE IF NOT EXISTS funding_direction_seed_archive (
    seed_revision TEXT PRIMARY KEY,
    archive_json BLOB NOT NULL
);
"""
RECIPE = "conditional_direction_monthly_v1"
TRAINING = ("signal_at", "timestamp", "complete_at", "block_start", "ticker", "contract", "market_regime", "verdict",
            "probability", "direction_probability", "net_pct", "known_at", "cohort")


def pin_archive(db, seed, path=None):
    db.execute(ARCHIVE_SCHEMA)
    key = (seed["trial_revision"],)
    read = "SELECT archive_json FROM funding_direction_seed_archive WHERE seed_revision=?"
    stored = db.execute(read, key).fetchone()
    if stored is None:
        if path is None:
            import score_entry_binance_candle_funding_realized_scores as realized

            path = realized.OUTPUT
        source = path.read_bytes()
        if sha256(source).hexdigest() != seed["research_sha256"]:
            raise ValueError("The monthly direction rule needs the exact archive pinned by its registration")
        with db:
            db.execute("INSERT OR IGNORE INTO funding_direction_seed_archive VALUES(?,?)", (*key, source))
        stored = db.execute(read, key).fetchone()
    data = stored[0]
    if sha256(data).hexdigest() != seed["research_sha256"]:
        raise ValueError("The saved monthly direction archive failed its checksum")
    return data


def archived_settlements(seed, data):
    evidence = json.loads(data)
    terms = {"modeled_entry_delay_minutes": "entry_delay_minutes", "hold_minutes": "hold_minutes",
             "fee_per_side": "fee_per_side", "slippage_per_side": "slippage_per_side"}
    if any(evidence[key] != seed[value] for key, value in terms.items()):
        raise ValueError("The historical outcome costs do not match the registered trial")
    rows = pd.DataFrame(evidence["verified_rank_ledger"])
    if len(rows) != evidence["exact_verified"]:
        raise ValueError("The monthly direction archive has missing verified outcomes")
    selected = rows.loc[rows.on_original_calendar & rows.probability.ge(TARGET)].copy()
    for field in ("signal_at", "timestamp", "complete_at", "block_start"):
        selected[field] = pd.to_datetime(selected[field], format="ISO8601")
    registered = pd.Timestamp(seed["registered_at_kst"])
    if selected.complete_at.ge(registered).any():
        raise ValueError("The seeded evidence contains outcomes after its registration")
    return selected.assign(known_at=registered, cohort="archive")[list(TRAINING)]


def official_settlements(db, book, month, observed, control, plans):
    rows = direction.funding.regime_review.normalize_book(book, observed)
    rows = rows.loc[rows.settled_at.lt(month) & rows.probability.ge(TARGET) & rows.net_pct.notna()]
    settled = []
    for row in rows.itertuples():
        key = (row.contract, row.signal_at.isoformat(), row.complete_at.isoformat())
        stored = db.execute("SELECT attempted_at,query_through,events FROM paper_funding_payment_window "
                            "WHERE contract=? AND signal_at=? AND complete_at=? AND events IS NOT NULL", key).fetchone()
        if stored is None:
            continue
        confirmed, query_through = map(pd.Timestamp, stored[:2])
        if not row.complete_at + 2 * BOUNDARY <= query_through <= confirmed < month:
            continue
        events = parse_events(json.loads(stored[2]), row.contract, row.signal_at - MAX_PRIOR_AGE, query_through)
        cash = cashflows(row, row.entry_price, events)
        probability = direction.replay_probability(row, control, plans[row.revision])
        receipt = {field: getattr(row, field) for field in TRAINING if field not in ("direction_probability", "known_at", "cohort")}
        settled.append({**receipt, "direction_probability": probability, "net_pct": cash["all_in_net_pct"],
                        "known_at": max(row.settled_at, confirmed), "cohort": "official"})
    return pd.DataFrame(settled, columns=TRAINING)


def fit_month(archive, live, month):
    import score_entry_binance_candle_funding_realized_scores as realized

    rows = pd.concat([part for part in (archive, live) if len(part)], ignore_index=True) if len(archive) or len(live) else archive.copy()
    older = rows.loc[rows.known_at.lt(month) & rows.complete_at.lt(month) & rows.signal_at.ge(month - realized.LOOKBACK)].copy()
    if set(older.loc[older.cohort.eq("archive"), "signal_at"]) & set(older.loc[older.cohort.eq("official"), "signal_at"]):
        raise ValueError("Frozen and forward samples must not count the same market clock twice")
    if older.duplicated(["cohort", "market_regime", "verdict", "signal_at"]).any():
        raise ValueError("The monthly fit requires one candidate per signal and direction")
    older = older.sort_values(["signal_at", "market_regime", "verdict", "ticker"])
    decisions = {}
    for side in direction.funding.audit.SIDES:
        side_rows = older.loc[older.verdict.eq(side)]
        pooled = realized.fit_cut(side_rows, "direction_probability", realized.DIRECTION_FLOORS)
        for state in direction.funding.audit.REGIMES:
            specific = side_rows.loc[side_rows.market_regime.eq(state)]
            local = realized.fit_cut(specific, "direction_probability", realized.DIRECTION_FLOORS)
            scope, evidence = ("regime_direction", local) if local["n"] >= MIN_CALIBRATION else ("direction", pooled)
            decisions[f"{state}/{side}"] = {"scope": scope, **evidence}
    available = older.known_at.max() if len(older) else month - pd.Timedelta(microseconds=1)
    return {"decisions": decisions, "latest_fitting_settlement_kst": available.isoformat(),
            "training_counts": {key: int(older.cohort.eq(key).sum()) for key in ("archive", "official")},
            "training_sha256": sha256(older.to_json(orient="split", date_format="iso", double_precision=15).encode()).hexdigest()}


def active_model(plans, month, observed):
    current = {role: [] for role in (None, continuity.ROLE)}
    for revision, plan in plans.items():
        meta = plan["metadata"]
        role = meta.get("role")
        if role in current and meta["month_kst"] == month.isoformat() and pd.Timestamp(meta["registered_at_kst"]) <= observed:
            current[role].append(revision)
    for revisions in current.values():
        if len(revisions) > 1:
            raise ValueError("More than one funding revision is registered for the same scoring role and month")
        if revisions:
            return revisions[0]
    return None


def saved_trials(db, seed):
    db.execute(SCHEMA)
    key = (seed["trial_revision"],)
    stored = db.execute("SELECT trial_json FROM funding_direction_month_revision WHERE seed_revision=?", key).fetchall()
    legacy = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='funding_direction_month'").fetchone()
    if legacy:
        stored.extend(db.execute("SELECT trial_json FROM funding_direction_month WHERE seed_revision=?", key).fetchall())
    return [json.loads(item[0]) for item in stored]


def snapshot(db, seed, control, plans, official, observed, now, *, archive_path=None):
    month = observed.to_period("M").start_time
    month_key = month.isoformat()
    if month_key <= seed["month_kst"]:
        return seed, {"status": "seed_month", "month_kst": month_key}
    current = active_model(plans, month, observed)
    if current is None:
        return None, {"status": "funding_model_not_registered", "month_kst": month_key}
    role = plans[current]["metadata"].get("role") or "approved"
    stored = [trial for trial in saved_trials(db, seed) if trial["month_kst"] == month_key and trial["funding_revision"] == current]
    if len({trial["trial_revision"] for trial in stored}) > 1:
        raise ValueError("Conflicting direction snapshots for the same month and scoring revision")
    if not stored:
        if official is None:
            return None, {"status": "awaiting_verified_official_journal", "month_kst": month_key}
        archive = archived_settlements(seed, pin_archive(db, seed, archive_path))
        live = official_settlements(db, official, month, observed, control, plans)
        fitted = fit_month(archive, live, month)
        registered = now()
        if not observed <= registered < month + pd.DateOffset(months=1):
            return None, {"status": "month_changed_during_fit", "month_kst": month_key}
        fields = ("combined_revision", "research_sha256", "raw_win_floor", "fee_per_side", "slippage_per_side",
                  "entry_delay_minutes", "hold_minutes")
        trial = {**{field: seed[field] for field in fields}, **fitted, "status": "paper_observation",
                 "month_kst": month_key, "registered_at_kst": registered.isoformat(), "funding_revision": current,
                 "seed_revision": seed["trial_revision"], "fit_recipe": RECIPE}
        trial["trial_revision"] = direction.signature(trial)
        direction.validate_trial(trial, control, plans)
        key = (seed["trial_revision"], month_key, current)
        with db:
            db.execute("INSERT OR IGNORE INTO funding_direction_month_revision VALUES(?,?,?,?)", (*key, json.dumps(trial, allow_nan=False)))
        saved = db.execute("SELECT trial_json FROM funding_direction_month_revision "
                           "WHERE seed_revision=? AND month_start=? AND funding_revision=?", key).fetchone()
        stored = [json.loads(saved[0])]
    trial = direction.validate_trial(stored[0], control, plans)
    if trial["funding_revision"] != current or trial["seed_revision"] != seed["trial_revision"] or trial["month_kst"] != month_key:
        raise ValueError("The stored direction snapshot does not match this calendar or model")
    counts = {side: sum(decision["rule"] is not None for key, decision in trial["decisions"].items() if key.endswith(f"/{side}"))
              for side in direction.funding.audit.SIDES}
    status = "frozen_for_paper" if any(counts.values()) else "no_supported_context"
    return trial, {"status": status, "scoring_role": role, "month_kst": month_key, "registered_at_kst": trial["registered_at_kst"],
                   "trial_revision": trial["trial_revision"], "latest_fitting_settlement_kst": trial["latest_fitting_settlement_kst"],
                   "training_counts": trial["training_counts"], "supported_contexts_by_direction": counts, "decisions": trial["decisions"]}


def previous(db, seed, month, control, plans, *, current_revision=None):
    candidates = [trial for trial in saved_trials(db, seed) if trial["month_kst"] < month.isoformat()
                  or (trial["month_kst"] == month.isoformat() and current_revision is not None
                      and trial["funding_revision"] != current_revision)]
    if not candidates:
        return seed
    trial = max(candidates, key=lambda candidate: (candidate["month_kst"], candidate["registered_at_kst"]))
    return direction.validate_trial(trial, control, plans)


def next_model_readiness(plans, observed):
    month = observed.to_period("M").start_time + pd.DateOffset(months=1)
    key = month.isoformat()
    current = active_model(plans, month, observed)
    if current is None:
        return {"month_kst": key, "status": "funding_model_not_registered"}
    meta = plans[current]["metadata"]
    if meta.get("role") == continuity.ROLE:
        return {"month_kst": key, "status": "paper_continuity_ready", "funding_revision": current,
                "source_funding_revision": meta["source_revision"], "approved_model_registered": False}
    return {"month_kst": key, "status": "funding_model_verified", "funding_revision": current, "approved_model_registered": True}
