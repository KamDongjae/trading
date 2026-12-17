"""Compare two timings of 0.5% movement confirmation on the same paper forecasts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import inspect
import json
import sqlite3
import time

import joblib
import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_combined_forward as combined_trial
import score_entry_binance_candle_funding_paper_costs as funding_costs
import score_entry_binance_candle_hourly_cache as history
import score_entry_binance_candle_entry_price_limit as price_limit
import score_entry_binance_candle_regime_forward as regime_trial
import score_entry_binance_candle_score_forward as score_trial
import score_entry_binance_marginal_confirmation_shadow as quotes
from score_entry_context import entry_returns
from score_entry_net_policy_audit import ROOT, TARGET, kst_now, score_win_order
from simulation_review import write_json


movement = price_limit.movement
confirmation = price_limit.confirmation
execution = price_limit.execution
minute = movement.minute
coverage = movement.coverage
PLAN = ROOT / "results/.cache/binance_candle_movement_forward.joblib"
DB = ROOT / "results/score_entry_binance_candle_movement_forward.sqlite"
REPORT = DB.with_suffix(".json")
FEATURE_WINDOW = pd.Timedelta(minutes=confirmation.FEATURE_MINUTES)
FILL_DELAY = pd.Timedelta(minutes=price_limit.START_MINUTE)
MINUTE = pd.Timedelta(minutes=1)
PREFILL_LEAD = price_limit.PREFILL_LEAD_MINUTES * MINUTE
HOLD = pd.Timedelta(minutes=minute.HOLD_MINUTES)
SCHEMA = """
CREATE TABLE IF NOT EXISTS movement_signal (
    id INTEGER PRIMARY KEY,
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    regime TEXT NOT NULL,
    ticker TEXT NOT NULL,
    contract TEXT NOT NULL,
    setup TEXT NOT NULL,
    booked_at TEXT NOT NULL,
    fill_at TEXT NOT NULL,
    complete_at TEXT NOT NULL,
    features TEXT NOT NULL,
    published_at TEXT,
    verdict TEXT,
    probability REAL,
    movement_probability REAL,
    anchor_price REAL,
    entered_confirmation INTEGER,
    entry_raw_price REAL,
    exit_raw_price REAL,
    settled_at TEXT,
    net_pct REAL,
    last_quote_attempt TEXT,
    UNIQUE(revision, signal_at, regime),
    CHECK (published_at IS NULL OR published_at < fill_at),
    CHECK (settled_at IS NULL OR (published_at IS NOT NULL AND settled_at >= complete_at))
);
CREATE TABLE IF NOT EXISTS movement_prefill_plan (
    revision TEXT PRIMARY KEY,
    registered_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS movement_prefill_decision (
    revision TEXT NOT NULL REFERENCES movement_prefill_plan(revision),
    signal_id INTEGER NOT NULL REFERENCES movement_signal(id),
    bar_closed_at TEXT NOT NULL,
    acknowledged_at TEXT,
    fill_at TEXT NOT NULL,
    signed_move_pct REAL NOT NULL,
    qualified INTEGER NOT NULL CHECK (qualified IN (0, 1)),
    PRIMARY KEY(revision, signal_id),
    CHECK (acknowledged_at >= bar_closed_at AND acknowledged_at < fill_at)
);
"""


def recipe():
    stages = (coverage.candidate_book, movement.movement_inputs, movement.fit_models, movement.score_direction,
              confirmation.minute_impulse, confirmation.confirmation_features, entry_returns)
    return joblib.hash((TARGET, FEATURE_WINDOW, FILL_DELAY, HOLD, [inspect.getsource(fn) for fn in stages]))


def freeze(path=PLAN):
    if path.is_file():
        saved = joblib.load(path)
        if saved["metadata"]["recipe"] != recipe():
            raise ValueError("The previously registered movement comparison uses different score rules")
        print("Movement paper trial already registered", saved["metadata"]["registered_at_kst"], flush=True)
        return saved
    historical = json.loads(price_limit.OUTPUT.read_text(encoding="utf-8-sig"))
    confirmation_test = historical["results"]["movement_probability_55"]["five_minute_direction_confirmation"]
    gate = confirmation_test["fixed_from_calibration"]
    if not gate or gate["minimum_directional_move_pct"] != .5 or gate["expiry_minutes"] != price_limit.START_MINUTE:
        raise ValueError("The prospective rule must match the archived 0.5% confirmation at five minutes")
    offers, levels, revisions, fingerprint = coverage.candidate_book()
    if revisions != historical["movement_source"]["revisions"] or fingerprint != historical["movement_source"]["clock_book_fingerprint"]:
        raise ValueError("The minute tape differs from the verified historical experiment")
    candidates, frames, lookup, _ = minute.load_quote_windows(offers, market_contract=confirmation.MARKET)
    tape, _ = minute.price_delays(candidates, frames, lookup)
    features, _ = confirmation.observe(candidates, tape[0], frames)
    labeled = movement.label_minutes(candidates.loc[features.index].join(features, validate="one_to_one"), tape)
    earlier = labeled.loc[labeled.complete_at.lt(movement.CALIBRATION)]
    later = labeled.loc[labeled.signal_at.ge(movement.CALIBRATION)]
    with threadpool_limits(limits=4):
        fitted = movement.fit_models(earlier)
        models = {field: fitted[field] for field in ("movement_probability", "long_given_movement")}
        forecasts = movement.score_direction(models, later)
    proposed = forecasts.loc[forecasts.probability.ge(TARGET)].copy()
    is_long = proposed.verdict.eq("LONG")
    proposed["net_pct"] = proposed.long_net_pct.where(is_long, proposed.short_net_pct)
    raw_clock = proposed.assign(timestamp=proposed.signal_at)
    signed = features.confirmation_pct * price_limit.long_short_sign(raw_clock)
    book = price_limit.build_book(raw_clock, tape, features.assign(confirmation_pct=signed))
    checks = ((book.loc[book.all_test_fills_settled_by.lt(movement.HOLDOUT)], gate["one_position"]),
              (book.loc[book.signal_at.ge(movement.HOLDOUT)], confirmation_test["holdout_for_fixed_rule"]["simulated"]["one_position"]))
    planned = {"minimum_directional_move_pct": .5, "expiry_minutes": price_limit.START_MINUTE}
    for sample, expected in checks:
        replay = execution.report_sample(price_limit.run_policy(sample, planned))["one_position"]
        if replay != expected:
            raise ValueError("The paper model did not reproduce the prior settled-reference strategy")
    current = kst_now()
    metadata = {"revision": joblib.hash((recipe(), revisions, fingerprint, models, planned)), "recipe": recipe(),
                "registered_at_kst": current.isoformat(), "candle_revisions": revisions, "clock_book_fingerprint": fingerprint,
                "regime_cutoffs": levels, "qualification_probability": TARGET, "direction_move_pct": .5,
                "entry_delay_minutes": price_limit.START_MINUTE, "hold_minutes": minute.HOLD_MINUTES,
                "training_through_kst": movement.CALIBRATION.isoformat(), "training_records": len(earlier),
                "historical_reproduction": {"2025H2": checks[0][1], "2026": checks[1][1]}}
    saved = quotes.save_once(path, {"metadata": metadata, "models": models})
    if saved["metadata"]["revision"] != metadata["revision"]:
        raise ValueError("Another movement plan was already registered")
    print("Movement paper trial registered", current.isoformat(), metadata["revision"], flush=True)
    return saved


def hourly_candidate(rows, signal, metadata, bundles):
    live = rows.loc[rows.timestamp.eq(signal) & rows.verdict.eq("LONG")].copy()
    if live.empty:
        return None
    if [bundle["report"]["revision"] for bundle in bundles] != metadata["candle_revisions"]:
        raise ValueError("The live candle score revisions differ from the predeclared book")
    live["signal_strength"] = (live.breakout + live.relative4).where(live.setup.eq("close_breakout"), live.turn - live.previous_relative)
    with threadpool_limits(limits=1):
        scores = [coverage.study.score(live, bundle["models"]).probability for bundle in bundles]
    live["agreement"] = pd.concat(scores, axis=1).min(axis=1)
    champion = live.sort_values(["agreement", "ticker", "setup"], ascending=[False, True, True]).iloc[0]
    return champion if champion.agreement >= metadata["regime_cutoffs"][champion.market_regime] else None


def book(db, candidate, signal, catalog, metadata, observed):
    if candidate is None or not pd.Timestamp(metadata["registered_at_kst"]) < signal or observed >= signal + FILL_DELAY:
        return False
    symbol = next((key for key, val in catalog.items() if val["coin"] == candidate.ticker), None)
    if symbol is None:
        raise ValueError("No authoritative contract mapping for the chosen long-origin candle signal")
    if db.execute("""SELECT 1 FROM movement_signal WHERE revision=? AND regime=? AND signal_at>? AND signal_at<=?""",
                  (metadata["revision"], candidate.market_regime, (signal - HOLD).isoformat(), signal.isoformat())).fetchone():
        return False
    future_fields = {"first_two_minute_abs_pct", "btc_two_minute_abs_pct", "confirmation_pct", "relative_confirmation_pct", "worst_minute_pct"}
    derived = {"abs_market_strength", "abs_relative4"}
    fields = set(movement.MOVEMENT_FEATURES + movement.DIRECTION_FEATURES) - future_fields - derived
    values = {field: float(candidate[field]) if pd.notna(candidate[field]) else None for field in fields}
    cursor = db.execute("""INSERT OR IGNORE INTO movement_signal (revision, signal_at, regime, ticker, contract, setup,
                         booked_at, fill_at, complete_at, features) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                        (metadata["revision"], signal.isoformat(), candidate.market_regime, candidate.ticker, symbol, candidate.setup,
                         observed.isoformat(), (signal + FILL_DELAY).isoformat(), (signal + FILL_DELAY + HOLD).isoformat(), json.dumps(values)))
    db.commit()
    return bool(cursor.rowcount)


def publish(db, plan, row, observed, fetch, exchange_clock):
    signal = pd.Timestamp(row["signal_at"])
    fill = pd.Timestamp(row["fill_at"])
    if not signal + FEATURE_WINDOW <= observed < fill:
        return False
    tape = fetch(row["contract"], signal, confirmation.FEATURE_MINUTES, observed)
    main = confirmation.minute_impulse(tape)
    market_tape = tape if row["contract"] == confirmation.MARKET else fetch(
        confirmation.MARKET, signal, confirmation.FEATURE_MINUTES, observed)
    market = confirmation.minute_impulse(market_tape)
    if main is None or market is None:
        raise ValueError("The first two candles lack valid completed ticker and market quotes")
    data = json.loads(row["features"])
    data.update(confirmation.confirmation_features("LONG", data["atr_pct"], main, market))
    data["market_anchor_price"] = float(market_tape.close.iat[-1])
    with threadpool_limits(limits=1):
        forecast = movement.score_direction(plan["models"], movement.movement_inputs(pd.DataFrame([data]))).iloc[0]
    cursor = db.execute("""UPDATE movement_signal SET verdict=?, probability=?, movement_probability=?, anchor_price=?, features=?
                         WHERE id=? AND published_at IS NULL AND fill_at>?""", (forecast.verdict, float(forecast.probability),
                         float(forecast.movement_probability), float(tape.close.iat[-1]), json.dumps(data), row["id"], kst_now().isoformat()))
    db.commit()
    if not cursor.rowcount:
        return False
    # Query exchange time after durable score storage, then conservatively compare it with the local acknowledgement.
    sealed = max(kst_now(), exchange_clock()).isoformat()
    acknowledged = db.execute("""UPDATE movement_signal SET published_at=? WHERE id=? AND published_at IS NULL AND fill_at>?""",
                               (sealed, row["id"], sealed))
    db.commit()
    return bool(acknowledged.rowcount)


def register_prefill(db, plan, now):
    metadata = plan["metadata"]
    cut = metadata["direction_move_pct"]
    revision = joblib.hash((metadata["revision"], "closed_one_minute_bar", PREFILL_LEAD, TARGET, cut))
    db.execute("INSERT OR IGNORE INTO movement_prefill_plan VALUES(?, ?)", (revision, now.isoformat()))
    db.commit()
    registered = db.execute("SELECT registered_at FROM movement_prefill_plan WHERE revision=?", (revision,)).fetchone()[0]
    return {"revision": revision, "registered_at_kst": registered, "direction_move_pct": cut,
            "reference_known_before_fill_minutes": price_limit.PREFILL_LEAD_MINUTES}


def record_prefill(db, policy, row, observed, fetch, exchange_clock):
    fill = pd.Timestamp(row["fill_at"])
    ready = fill - PREFILL_LEAD
    if (row["published_at"] is None or row["signal_at"] <= policy["registered_at_kst"]
            or row["probability"] < TARGET or not ready <= observed < fill):
        return False
    price = float(fetch(row["contract"], ready - MINUTE, 1, observed).close.iat[0])
    if not np.isfinite(price) or price <= 0:
        raise ValueError("The fourth closed minute has no usable reference price")
    signed_move = {"LONG": 1, "SHORT": -1}[row["verdict"]] * 100 * (price / row["anchor_price"] - 1)
    qualified = signed_move >= policy["direction_move_pct"] - 1e-10
    db.execute("INSERT OR IGNORE INTO movement_prefill_decision VALUES(?,?,?,NULL,?,?,?)",
               (policy["revision"], row["id"], ready.isoformat(), row["fill_at"], signed_move, int(qualified)))
    db.commit()
    # Acquire exchange-time proof after the decision itself is on disk.
    sealed = max(kst_now(), exchange_clock())
    if not ready <= sealed < fill:
        return False
    cursor = db.execute("""UPDATE movement_prefill_decision SET acknowledged_at=?
                         WHERE revision=? AND signal_id=? AND acknowledged_at IS NULL""",
                        (sealed.isoformat(), policy["revision"], row["id"]))
    db.commit()
    return bool(cursor.rowcount)


def settle(db, plan, now, fetch):
    errors = []
    rows = db.execute("""SELECT * FROM movement_signal WHERE revision=? AND published_at IS NOT NULL AND complete_at<=?
                      AND settled_at IS NULL ORDER BY last_quote_attempt, complete_at LIMIT 12""",
                      (plan["metadata"]["revision"], now.isoformat())).fetchall()
    for row in rows:
        db.execute("UPDATE movement_signal SET last_quote_attempt=? WHERE id=?", (now.isoformat(), row["id"]))
        db.commit()
        try:
            tape = fetch(row["contract"], pd.Timestamp(row["fill_at"]), minute.HOLD_MINUTES, now)
            values = tape[["open", "close", "volume"]].to_numpy(dtype=float)
            if not (np.isfinite(values).all() and (values[:, :2] > 0).all() and (values[:, 2] >= 0).all()
                    and min(values[0, 2], values[-1, 2]) > 0):
                raise ValueError("The modeled four-hour window contains unusable prices")
            entry, exit_price = float(values[0, 0]), float(values[-1, 1])
            sign = 1 if row["verdict"] == "LONG" else -1
            confirmed = bool(100 * sign * (entry / row["anchor_price"] - 1.) >= plan["metadata"]["direction_move_pct"] - 1e-10)
            _, net = entry_returns(pd.Series([row["verdict"]]), entry, exit_price)
        except (ValueError, requests.RequestException) as error:
            errors.append(type(error).__name__)
            continue
        db.execute("""UPDATE movement_signal SET settled_at=?, entry_raw_price=?, exit_raw_price=?, net_pct=?, entered_confirmation=?
                    WHERE id=? AND published_at IS NOT NULL AND settled_at IS NULL""",
                   (kst_now().isoformat(), entry, exit_price, float(net.iat[0]), int(confirmed), row["id"]))
        db.commit()
    return errors


def summarize(db, plan, prefill, scan, errors, now, score_plan, score_status):
    rows = pd.read_sql_query("SELECT * FROM movement_signal WHERE revision=?", db, params=(plan["metadata"]["revision"],))
    published = rows.published_at.notna()
    matured = rows.loc[rows.net_pct.notna()].copy()
    matured["timestamp"] = pd.to_datetime(matured.fill_at, format="ISO8601")
    matured["complete_at"] = pd.to_datetime(matured.complete_at, format="ISO8601")
    matured["block_start"] = pd.to_datetime(matured.signal_at, format="ISO8601").dt.to_period("M").dt.start_time
    matured["market_regime"] = matured.regime
    base = matured.loc[matured.probability.ge(TARGET)]
    filtered = base.loc[base.entered_confirmation.eq(1)]
    decisions = pd.read_sql_query("""SELECT signal_id AS id, qualified FROM movement_prefill_decision
                                     WHERE revision=? AND acknowledged_at IS NOT NULL""", db, params=(prefill["revision"],))
    comparable = base.merge(decisions, on="id", validate="one_to_one")
    required = rows.loc[published & pd.to_numeric(rows.probability).ge(TARGET) & rows.signal_at.gt(prefill["registered_at_kst"])]
    due = required.loc[pd.to_datetime(required.fill_at, format="ISO8601").le(now)]
    early = comparable.loc[comparable.qualified.eq(1)]
    prefill_result = {
        "plan": prefill, "recorded_before_fill": len(decisions), "qualified_before_fill": int(decisions.qualified.sum()),
        "expired_without_completed_decision": int((~due.id.isin(decisions.id)).sum()),
        "settled_on_common_decision_clocks": len(comparable), "fixed_55": execution.report_sample(comparable),
        "fixed_55_with_direction_confirmation": execution.report_sample(early),
        "fixed_55_with_confirmation_at_modeled_fill": execution.report_sample(comparable.loc[comparable.entered_confirmation.eq(1)]),
    }
    return {"stage": "prospective_movement_confirmation_paper", "observed_at_kst": now.isoformat(), "plan": plan["metadata"], "scan": scan,
            "opportunity_clocks_recorded": len(rows), "published_before_fill": int(published.sum()), "settled": len(matured),
            "expired_unpublished": int((~published & pd.to_datetime(rows.fill_at, format="ISO8601").le(now)).sum()),
            "fixed_55": execution.report_sample(base), "fixed_55_with_direction_confirmation": execution.report_sample(filtered),
            "one_minute_before_fill": prefill_result,
            "fixed_direction_score_comparison": score_trial.summarize(db, score_plan, rows, now, score_status),
            "win_pair_order": score_win_order(matured, "probability", ("block_start", "market_regime", "verdict")),
            "quote_errors_this_poll": dict(Counter(errors))}


def exchange_clock():
    with requests.Session() as http:
        data = history.feed.public(http, "/fapi/v1/time")
    return pd.to_datetime(int(data["serverTime"]), unit="ms") + pd.Timedelta(hours=9)


def refresh():
    with ThreadPoolExecutor(max_workers=2) as observers:
        return refresh_hour(observers)


def calibrated_paper_review(signal, catalog, frames, exchange_symbols=None):
    import score_entry_binance_candle_calibrated_paper as calibrated

    try:
        return calibrated.refresh(signal, catalog, frames, exchange_clock, exchange_symbols=exchange_symbols)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, requests.RequestException, sqlite3.Error) as error:
        return {"status": "unavailable", "detail": str(error)}


def cross_section_paper_review(source):
    try:
        import score_entry_binance_candle_cross_section_paper as cross_section

        return cross_section.refresh(source, exchange_clock, wait_for_maturing=True)
    except (EOFError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError, requests.RequestException, sqlite3.Error) as error:
        return {"status": "unavailable", "detail": str(error)}


def refresh_hour(observers):
    plan = freeze()
    if not history.CACHE.is_file():
        history.build()
    DB.parent.mkdir(parents=True, exist_ok=True)
    cached = None
    combined_source = None
    calibrated_source = (None, {}, {})
    errors = []
    with closing(sqlite3.connect(DB, timeout=15)) as db:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        db.executescript(score_trial.SCHEMA)
        db.executescript(regime_trial.SCHEMA)
        prefill = register_prefill(db, plan, kst_now())
        try:
            score_plan = score_trial.load(plan)
            score_status = {"state": "registered" if score_plan is not None else "not_registered"}
        except (OSError, EOFError, KeyError, ValueError) as error:
            score_plan = None
            score_status = {"state": "unavailable", "detail": str(error)}
        policy_revision = None
        policy_status = {"state": "waiting_for_score_plan"}
        if score_plan is not None:
            try:
                policy_revision = regime_trial.monthly_snapshot(db, score_plan, kst_now())
            except (KeyError, ValueError, sqlite3.Error) as error:
                db.rollback()
                policy_status = {"state": "unavailable", "detail": str(error)}
        try:
            market_metadata = {}
            signal, candidates, catalog, frames, info = history.scan(market_metadata=market_metadata)
            calibrated_source = (signal, catalog, frames, market_metadata.get("exchange_symbols"))
            cached = (frames, info["warm_cache_parity"])
            info["status"] = "source_incomplete"
            if candidates is not None:
                combined_source = (signal, candidates, catalog)
                if kst_now() >= signal + FILL_DELAY:
                    info["status"] = "after_entry_deadline"
                elif signal <= pd.Timestamp(plan["metadata"]["registered_at_kst"]):
                    info["status"] = "before_registration"
                else:
                    picked = hourly_candidate(candidates, signal, plan["metadata"], [joblib.load(path) for path in (
                        coverage.forward.BUNDLE, coverage.forward.EXTENDED_BUNDLE)])
                    recorded = book(db, picked, signal, catalog, plan["metadata"], kst_now())
                    info["status"] = "booked" if recorded else "no_new_eligible_slot"
                    info["qualified_clock_candidate"] = picked is not None
        except (KeyError, OSError, RuntimeError, ValueError, requests.RequestException) as error:
            info = {"status": "source_unavailable", "failure": str(error)}
        calibrated_review = observers.submit(calibrated_paper_review, *calibrated_source)
        cross_section_review = observers.submit(cross_section_paper_review, calibrated_source)
        latest = db.execute("""SELECT * FROM movement_signal WHERE revision=? AND published_at IS NULL AND fill_at>?
                            ORDER BY signal_at DESC LIMIT 1""", (plan["metadata"]["revision"], kst_now().isoformat())).fetchone()
        if latest is not None:
            delay = (pd.Timestamp(latest["signal_at"]) + FEATURE_WINDOW - kst_now()).total_seconds()
            if delay > 0:
                time.sleep(delay + .25)
            for attempt in range(2):
                try:
                    info["prediction_published"] = publish(db, plan, latest, kst_now(), quotes.fetch_closed, exchange_clock)
                    break
                except (ValueError, requests.RequestException, RuntimeError) as error:
                    errors.append(type(error).__name__)
                    if attempt or kst_now() + pd.Timedelta(seconds=2) >= pd.Timestamp(latest["fill_at"]):
                        break
                    time.sleep(2)
        unmeasured = db.execute("""SELECT s.* FROM movement_signal s
                                    LEFT JOIN movement_prefill_decision p ON p.signal_id=s.id AND p.revision=?
                                    WHERE s.revision=? AND s.published_at IS NOT NULL AND s.probability>=?
                                    AND s.signal_at>? AND s.fill_at>? AND p.acknowledged_at IS NULL
                                    ORDER BY s.signal_at DESC LIMIT 1""", (prefill["revision"], plan["metadata"]["revision"], TARGET,
                                                                        prefill["registered_at_kst"], kst_now().isoformat())).fetchone()
        if unmeasured is not None:
            fill = pd.Timestamp(unmeasured["fill_at"])
            delay = (fill - PREFILL_LEAD - kst_now()).total_seconds()
            if delay > 0:
                time.sleep(delay + .25)
            for attempt in range(2):
                try:
                    info["prefill_recorded"] = record_prefill(db, prefill, unmeasured, kst_now(), quotes.fetch_closed, exchange_clock)
                    break
                except (ValueError, requests.RequestException, RuntimeError) as error:
                    errors.append(type(error).__name__)
                    if attempt or kst_now() + pd.Timedelta(seconds=2) >= fill:
                        break
                    time.sleep(2)
        if score_plan is not None:
            score_status.update(score_trial.poll(db, score_plan, quotes.fetch_closed, exchange_clock))
        try:
            combined = combined_trial.refresh(combined_source, quotes.fetch_closed, exchange_clock)
            combined_status = {key: combined[key] for key in ("status", "booked", "sealed", "settled") if key in combined}
            if "ledger_audit" in combined:
                verified = combined["ledger_audit"]
                combined_status["ledger_audit"] = {"status": verified["status"], "audited_signals": verified["audited_signals"],
                                                    "violations": len(verified["violations"])}
        except (KeyError, OSError, RuntimeError, ValueError, requests.RequestException, sqlite3.Error) as error:
            combined_status = {"status": "unavailable", "detail": str(error)}
        errors.extend(settle(db, plan, kst_now(), quotes.fetch_closed))
        report = summarize(db, plan, prefill, info, errors, kst_now(), score_plan, score_status)
        if policy_revision is not None:
            try:
                policy_status = regime_trial.summarize(db, score_plan, policy_revision)
            except (KeyError, ValueError, sqlite3.Error) as error:
                policy_status = {"state": "unavailable", "detail": str(error)}
        report["adaptive_market_regime_paper"] = policy_status
        report["combined_score_paper"] = combined_status
    try:
        report["funding_cashflow_paper"] = funding_costs.refresh(exchange_clock)
    except (KeyError, OSError, TypeError, ValueError, requests.RequestException, sqlite3.Error) as error:
        report["funding_cashflow_paper"] = {"status": "unavailable", "detail": str(error)}
    calibrated = calibrated_review.result()
    report["calibrated_liquid_universe_paper"] = {key: calibrated[key] for key in (
        "status", "detail", "scan", "published_before_fill", "settled_with_funding") if key in calibrated}
    cross_section = cross_section_review.result()
    report["cross_section_paper"] = {key: cross_section[key] for key in (
        "status", "detail", "scan", "observed_at_kst", "published_clocks", "independent_contract_receipts",
        "settlement_followup") if key in cross_section}
    for name in ("move_size_trial", "break_even_trial", "expanded_training_trial", "funded_outcome_trial"):
        if paired := cross_section.get(name):
            report["cross_section_paper"][name] = {key: paired[key] for key in (
                "status", "revision", "published_candidates", "missing_forecasts", "invalid_pairs", "raw_support_floor",
                "training_contracts", "baseline_revision", "observational_only") if key in paired}
    for name in ("contract_rank_observation", "extreme_price_first_observation"):
        if rank := cross_section.get(name):
            report["cross_section_paper"][name] = {key: rank[key] for key in (
                "status", "revision", "primary_clocks_by_regime", "secondary_published_clocks", "invalid_pairs", "observational_only") if key in rank}
    for name in ("wide_horizon_paper", "wide_vintage_consensus_paper"):
        if observer := cross_section.get(name):
            report["cross_section_paper"][name] = {key: observer[key] for key in (
                "status", "revision", "first_signal_kst", "slots", "qualifying_contexts", "sealed_paper_admissions") if key in observer}
    write_json(REPORT, report)
    if cached is not None:
        try:
            history.save(*cached)
        except OSError as error:
            report["cache_write_error"] = str(error)
            write_json(REPORT, report)
    print(info["status"], info.get("scan_elapsed_seconds"), report["published_before_fill"], report["settled"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true", help="Validate and register the historical rule only")
    mode.add_argument("--prepare", action="store_true", help="Build and validate the warm hourly cache only")
    mode.add_argument("--register-scores", action="store_true", help="Freeze the fixed-direction score comparison")
    mode.add_argument("--replay-regimes", action="store_true", help="Replay the monthly market-regime proposal rules on archived quotes")
    mode.add_argument("--replay-regimes-current-archive", action="store_true", help="Replay updated archived clocks into a separate report")
    mode.add_argument("--audit-funding-costs", action="store_true", help="Reconcile funding on already settled paper positions")
    args = parser.parse_args()
    if args.freeze:
        freeze()
    elif args.prepare:
        history.build()
    elif args.register_scores:
        plan = score_trial.register(freeze())
        print("Score comparison registered", plan["metadata"]["registered_at_kst"], plan["metadata"]["revision"], flush=True)
    elif args.replay_regimes or args.replay_regimes_current_archive:
        base = freeze()
        plan = score_trial.load(base)
        if plan is None:
            raise ValueError("Register the fixed-direction scores first")
        regime_trial.historical(base, plan, require_registered_book=not args.replay_regimes_current_archive)
    elif args.audit_funding_costs:
        print(json.dumps(funding_costs.refresh(exchange_clock)), flush=True)
    else:
        refresh()
