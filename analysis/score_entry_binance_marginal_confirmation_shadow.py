"""Record both monthly Binance scores before a modeled entry and settle four hours later."""
import argparse
from collections import Counter
from contextlib import closing
import inspect
import json
import math
import sqlite3

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_binance_marginal_confirmation as confirmation
from score_entry_binance_candle_forward import save_once
from score_entry_binance_marginal_shadow import TRIAL as WEEKLY_TRIAL
from score_entry_context import entry_returns
from score_entry_context_calibration import fit_cells, offsets
from score_entry_net_policy_audit import ROOT, STATES, TARGET, kst_now, score_win_order
from simulation_review import write_json


PLAN = ROOT / "results/.cache/score_entry_binance_confirmation_forward.joblib"
JOURNAL = ROOT / "results/score_entry_binance_confirmation_forward.sqlite"
OUTPUT = JOURNAL.with_suffix(".json")
WINDOW = pd.Timedelta(minutes=confirmation.FEATURE_MINUTES)
ENTRY_DELAY = pd.Timedelta(minutes=confirmation.PRIMARY_DELAY)
HOLD = pd.Timedelta(minutes=confirmation.minute.HOLD_MINUTES)
BATCH = 8
FIELDS = {"original": "probability", "confirmation": "confirmed_win_probability"}
SEED_COLUMNS = ["signal_at", "timestamp", "complete_at", "ticker", "verdict", "market_regime", "net_pct", *FIELDS.values()]
SCHEMA = """
CREATE TABLE IF NOT EXISTS confirmation_signal (
    id INTEGER PRIMARY KEY,
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    contract TEXT NOT NULL,
    verdict TEXT NOT NULL,
    regime TEXT NOT NULL,
    atr_pct REAL NOT NULL,
    original_probability REAL NOT NULL,
    queued_at TEXT NOT NULL,
    feature_start TEXT NOT NULL,
    feature_close TEXT NOT NULL,
    fill_at TEXT NOT NULL,
    complete_at TEXT NOT NULL,
    raw_confirmed REAL,
    original_calibrated REAL,
    confirmed_calibrated REAL,
    published_at TEXT,
    settled_at TEXT,
    net_pct REAL,
    entry_price REAL,
    exit_price REAL,
    last_settlement_attempt TEXT,
    UNIQUE (revision, signal_at, ticker, verdict),
    CHECK (published_at IS NULL OR (feature_close <= published_at AND published_at < fill_at)),
    CHECK (settled_at IS NULL OR (published_at IS NOT NULL AND settled_at >= complete_at))
);
CREATE TABLE IF NOT EXISTS confirmation_month (
    revision TEXT NOT NULL,
    month_start TEXT NOT NULL,
    settings TEXT NOT NULL,
    PRIMARY KEY (revision, month_start)
);
"""


def recipe():
    definitions = (confirmation.minute_impulse, confirmation.confirmation_features, confirmation.train, fit_cells, entry_returns)
    return joblib.hash((confirmation.FEATURES, WINDOW, ENTRY_DELAY, HOLD, TARGET, [inspect.getsource(f) for f in definitions]))


def freeze():
    if PLAN.is_file():
        saved = joblib.load(PLAN)
        if saved["metadata"]["recipe"] != recipe():
            raise ValueError("The registered confirmation plan uses different score settings")
        print("Already registered", saved["metadata"]["registered_at_kst"], flush=True)
        return saved
    archive = json.loads(confirmation.OUTPUT.read_text(encoding="utf-8-sig"))
    weekly = json.loads(WEEKLY_TRIAL.read_text(encoding="utf-8-sig"))
    model, rows, training_count, reference, _, _, _, _, _ = confirmation.historical_study()
    legacy_revision = reference["score_revision"]
    if archive["score_revision"] != legacy_revision or weekly["score_revision"] != legacy_revision:
        raise ValueError("The archive, confirmation and weekly strategy must use the same original score revision")
    past = rows.loc[rows.complete_at.lt(confirmation.HOLDOUT_START)]
    current = rows.loc[rows.signal_at.ge(confirmation.HOLDOUT_START)]
    replay = confirmation.calibration_trials(rows, past, current)
    evidence = {}
    for label, field in FIELDS.items():
        actual = replay[field]["monthly_context"]["holdout_2026"]["per_signal"]
        known = archive["pre_entry_probability_recalibration"][field]["monthly_context"]["holdout_2026"]["per_signal"]
        if actual["one_position"] != known["one_position"] or not actual["holdout_55_profit_and_omissions"]:
            raise ValueError(f"The archived {label} score did not reproduce its registered 4h validation")
        evidence[label] = actual["one_position"]
    registered = kst_now()
    seed = rows.loc[rows.complete_at.lt(registered), SEED_COLUMNS].copy()
    if len(seed) != len(rows) or seed.empty:
        raise ValueError("The archived seed must already be fully settled at registration")
    version = recipe()
    metadata = {"revision": joblib.hash((version, legacy_revision, weekly["registered_at_kst"], model, seed)),
                "recipe": version, "registered_at_kst": registered.isoformat(), "legacy_revision": legacy_revision,
                "weekly_registered_at_kst": weekly["registered_at_kst"], "training_2024": training_count,
                "seeded_archived_observations": len(seed), "historical_2026_one_position": evidence,
                "probability_cut": TARGET, "minute_delay": confirmation.PRIMARY_DELAY, "hold_minutes": int(HOLD / pd.Timedelta(minutes=1))}
    saved = save_once(PLAN, {"metadata": metadata, "model": model, "seed": seed})
    if saved["metadata"]["revision"] != metadata["revision"]:
        raise ValueError("Another confirmation plan was already registered")
    print("Registered", saved["metadata"]["registered_at_kst"], saved["metadata"]["revision"], flush=True)
    return saved


def queue(db, candidates, weekly, metadata, now, symbols):
    if candidates.empty or weekly.get("status") != "collecting":
        return
    if weekly["plan"]["registered_at_kst"] != metadata["weekly_registered_at_kst"]:
        return
    decision = weekly["current_week"]
    blocked = {tuple(cell) for cell in weekly["plan"]["paused_cells"]}
    changes = {cell: info["cut"] for cell, info in decision["changed_cells"].items()}
    earliest = max(pd.Timestamp(metadata["registered_at_kst"]), pd.Timestamp(decision["recorded_at_kst"]))
    items = []
    for row in candidates.itertuples(index=False):
        if not earliest < row.timestamp <= now or row.timestamp.to_period("W-SUN").start_time != pd.Timestamp(decision["week_start_kst"]):
            continue
        symbol = symbols.get(row.ticker)
        default = math.inf if (row.verdict, row.market_regime) in blocked else TARGET
        cut = changes.get(f"{row.verdict}/{row.market_regime}", default)
        if (not symbol or row.verdict not in ("LONG", "SHORT") or row.market_regime not in STATES or cut == "paused"
                or not np.isfinite([row.probability, row.atr_pct]).all() or not row.probability >= cut or row.atr_pct <= 0):
            continue
        feature_start = row.timestamp.ceil("min")
        fill = feature_start + ENTRY_DELAY
        items.append((metadata["revision"], row.timestamp.isoformat(), row.ticker, symbol, row.verdict, row.market_regime,
                      float(row.atr_pct), float(row.probability), now.isoformat(), feature_start.isoformat(),
                      (feature_start + WINDOW).isoformat(), fill.isoformat(), (fill + HOLD).isoformat()))
    db.executemany("""INSERT OR IGNORE INTO confirmation_signal (revision, signal_at, ticker, contract, verdict, regime,
                     atr_pct, original_probability, queued_at, feature_start, feature_close, fill_at, complete_at)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", items)


def fetch_closed(symbol, started, periods, now, *, ranges=False):
    finish = started + pd.Timedelta(minutes=periods)
    if finish > now:
        raise ValueError("A minute window has not yet closed")
    start_ms = started.tz_localize("Asia/Seoul").value // 1_000_000
    expected = start_ms + 60_000 * np.arange(periods)
    response = requests.get(confirmation.minute.KLINES_API, timeout=(3, 5),
                            params={"symbol": symbol, "interval": "1m", "limit": periods,
                                    "startTime": int(expected[0]), "endTime": int(expected[-1] + 59_999)})
    response.raise_for_status()
    tape = pd.DataFrame(response.json())
    if len(tape) != periods or tape.shape[1] < 7 or not np.array_equal(tape[0], expected) or not np.array_equal(tape[6], expected + 59_999):
        raise ValueError("The completed minute window was incomplete or mistimed")
    fields = {1: "open", 4: "close", 5: "volume"}
    if ranges:
        fields.update({2: "high", 3: "low"})
    return tape[list(fields)].astype(float).rename(columns=fields)


def month_settings(db, month, plan):
    revision = plan["metadata"]["revision"]
    key = (revision, month.isoformat())
    prior = db.execute("SELECT settings FROM confirmation_month WHERE revision=? AND month_start=?", key).fetchone()
    if prior is not None:
        return json.loads(prior[0])
    oldest = month - pd.DateOffset(months=12)
    archive = plan["seed"]
    archive = archive.loc[archive.signal_at.ge(oldest) & archive.complete_at.lt(month)]
    live = pd.read_sql_query("""SELECT signal_at, fill_at AS timestamp, settled_at AS complete_at, ticker, verdict,
                           regime AS market_regime, net_pct, original_probability AS probability,
                           raw_confirmed AS confirmed_win_probability FROM confirmation_signal
                           WHERE revision=? AND settled_at<? AND signal_at>=? AND net_pct IS NOT NULL""", db,
                           params=(revision, month.isoformat(), oldest.isoformat()))
    for name in ("signal_at", "timestamp", "complete_at"):
        live[name] = pd.to_datetime(live[name], format="ISO8601")
    known = pd.concat([archive, live], ignore_index=True) if len(live) else archive
    table = {}
    for label, field in FIELDS.items():
        _, shifts = fit_cells(known.assign(probability=known[field].astype(float), logged_net=known.net_pct.astype(float)))
        table[label] = shifts
    settings = {"month_kst": month.isoformat(), "prior_archived": len(archive), "prior_paper": len(live),
                "last_outcome_before_month_kst": known.complete_at.max().isoformat() if len(known) else None, "shifts": table}
    db.execute("INSERT OR IGNORE INTO confirmation_month VALUES (?, ?, ?)", (*key, json.dumps(settings)))
    return json.loads(db.execute("SELECT settings FROM confirmation_month WHERE revision=? AND month_start=?", key).fetchone()[0])


def publication(row, plan, markets, fetch):
    opened = pd.Timestamp(row["feature_start"])
    now = kst_now()
    if opened not in markets:
        markets[opened] = confirmation.minute_impulse(fetch(confirmation.MARKET, opened, confirmation.FEATURE_MINUTES, now))
    market = markets[opened]
    ticker = market if row["contract"] == confirmation.MARKET else confirmation.minute_impulse(
        fetch(row["contract"], opened, confirmation.FEATURE_MINUTES, now))
    if market is None or ticker is None:
        raise ValueError("No complete traded pre-entry minute candles")
    features = confirmation.confirmation_features(row["verdict"], row["atr_pct"], ticker, market)
    features.update(probability=row["original_probability"], atr_pct=row["atr_pct"], side_short=int(row["verdict"] == "SHORT"))
    features.update({f"state_{state}": int(row["regime"] == state) for state in confirmation.risk.REGIMES})
    with threadpool_limits(limits=1):
        raw = plan["model"].predict_proba(pd.DataFrame([features])[confirmation.FEATURES])[0, 1]
    return float(raw)


def publish_ready(db, plan, pending, fetch):
    errors, markets = Counter(), {}
    for row in pending:
        try:
            if kst_now() >= pd.Timestamp(row["fill_at"]):
                continue
            raw = publication(row, plan, markets, fetch)
        except (requests.RequestException, ValueError) as error:
            errors[type(error).__name__] += 1
            continue
        month = pd.Timestamp(row["signal_at"]).to_period("M").start_time
        settings = month_settings(db, month, plan)["shifts"]
        probability = {"original": row["original_probability"], "confirmation": raw}
        adjusted = [float(expit(offsets(pd.Series([probability[lane]])).iat[0] + settings[lane][row["regime"]][row["verdict"]]["shift"]))
                    for lane in FIELDS]
        stored = db.execute("""UPDATE confirmation_signal SET raw_confirmed=?, original_calibrated=?, confirmed_calibrated=?
                            WHERE id=? AND published_at IS NULL AND fill_at>?""", (raw, *adjusted, row["id"], kst_now().isoformat()))
        db.commit()
        if stored.rowcount:
            # Acknowledge this score after its commit, before starting the next network request.
            sealed = kst_now().isoformat()
            db.execute("""UPDATE confirmation_signal SET published_at=? WHERE id=? AND published_at IS NULL
                           AND feature_close<=? AND fill_at>?""", (sealed, row["id"], sealed, sealed))
            db.commit()
    return errors


def settle_ready(db, rows, fetch):
    errors = Counter()
    for row in rows:
        now = kst_now()
        db.execute("UPDATE confirmation_signal SET last_settlement_attempt=? WHERE id=?", (now.isoformat(), row["id"]))
        db.commit()
        try:
            bars = fetch(row["contract"], pd.Timestamp(row["fill_at"]), int(HOLD / pd.Timedelta(minutes=1)), now)
            values = bars[["open", "close", "volume"]].to_numpy()
            if not (np.isfinite(values).all() and (values[:, :2] > 0).all() and (values[:, 2] >= 0).all()
                    and min(values[0, 2], values[-1, 2]) > 0):
                raise ValueError("The modeled 4h window lacks valid prices or trading at its endpoints")
        except (requests.RequestException, ValueError) as error:
            errors[type(error).__name__] += 1
            continue
        entry, exit_price = float(values[0, 0]), float(values[-1, 1])
        _, net = entry_returns(pd.Series([row["verdict"]]), entry, exit_price)
        db.execute("""UPDATE confirmation_signal SET settled_at=?, entry_price=?, exit_price=?, net_pct=?
                    WHERE id=? AND published_at IS NOT NULL AND settled_at IS NULL""",
                   (kst_now().isoformat(), entry, exit_price, float(net.iat[0]), row["id"]))
        db.commit()
    return errors


def report(db, metadata, now, errors):
    revision = metadata["revision"]
    all_rows = pd.read_sql_query("""SELECT * FROM confirmation_signal WHERE revision=? ORDER BY fill_at, ticker""", db, params=(revision,))
    matured = all_rows.loc[all_rows.net_pct.notna()].copy()
    matured["timestamp"] = pd.to_datetime(matured.fill_at, format="ISO8601")
    matured["complete_at"] = pd.to_datetime(matured.complete_at, format="ISO8601")
    matured["market_regime"] = matured.regime
    matured["block_start"] = pd.to_datetime(matured.signal_at, format="ISO8601").dt.to_period("M").dt.start_time
    published = all_rows.published_at.notna()
    latest = db.execute("SELECT settings FROM confirmation_month WHERE revision=? ORDER BY month_start DESC LIMIT 1", (revision,)).fetchone()
    metrics = {}
    for lane, name in (("original", "original_calibrated"), ("confirmation", "confirmed_calibrated")):
        kept = matured.loc[matured[name].ge(TARGET)].assign(probability=lambda rows: rows[name])
        metrics[lane] = {**confirmation.execution.report_sample(kept),
                         "winner_ranking_on_same_offers": score_win_order(matured, name, ("block_start", "market_regime", "verdict")),
                         "accepted_before_fill": int((published & pd.to_numeric(all_rows[name], errors="coerce").ge(TARGET)).sum())}
    return {"status": "collecting" if len(all_rows) else "awaiting_weekly_signal", "observed_at_kst": now.isoformat(),
            "execution": "paper_minute_open_and_four_hour_close", "plan": metadata, "eligible_received": len(all_rows),
            "published_before_fill": int(published.sum()), "paired_settled": len(matured),
            "expired_before_publication": int((~published & pd.to_datetime(all_rows.fill_at, format="ISO8601").le(now)).sum()),
            "latest_calibration": json.loads(latest[0]) if latest else None, "quote_errors_this_poll": dict(errors), "scores": metrics}


def refresh(candidates, weekly, legacy_revision, *, plan_path=None, journal=None, output=None, fetch=None, symbols=None):
    plan_path, journal, output = plan_path or PLAN, journal or JOURNAL, output or OUTPUT
    fetch = fetch or fetch_closed
    if not plan_path.is_file():
        return {"status": "awaiting_registration"}
    plan = joblib.load(plan_path)
    metadata = plan["metadata"]
    if metadata["legacy_revision"] != legacy_revision or metadata["recipe"] != recipe():
        return {"status": "frozen_revision_differs", "plan": metadata}
    if symbols is None and not candidates.empty:
        dictionary = json.loads((ROOT / "history_binance/_symbols.json").read_text(encoding="utf-8-sig"))
        symbols = {record["coin"]: symbol for symbol, record in dictionary.items()}
    now = kst_now()
    journal.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(journal, timeout=15)) as db:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        with db:
            queue(db, candidates, weekly, metadata, now, symbols or {})
            month_settings(db, now.to_period("M").start_time, plan)
        revision = metadata["revision"]
        pending = db.execute("""SELECT * FROM confirmation_signal WHERE revision=? AND published_at IS NULL
                              AND feature_close<=? AND fill_at>? ORDER BY fill_at, ticker LIMIT ?""",
                             (revision, now.isoformat(), now.isoformat(), BATCH)).fetchall()
        errors = publish_ready(db, plan, pending, fetch)
        observed = kst_now()
        settled = db.execute("""SELECT * FROM confirmation_signal WHERE revision=? AND published_at IS NOT NULL
                              AND settled_at IS NULL AND complete_at<=? ORDER BY last_settlement_attempt, complete_at, ticker LIMIT ?""",
                             (revision, observed.isoformat(), BATCH)).fetchall()
        errors.update(settle_ready(db, settled, fetch))
        readback = report(db, metadata, kst_now(), errors)
    write_json(output, readback)
    return readback


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", required=True, help="Register a separate prospective paper comparison")
    parser.parse_args()
    freeze()
