"""Freeze the combined Binance paper policy and compare it before each modeled fill."""
import argparse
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

import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_paper_audit as audit
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_context import entry_returns
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


TWO = pair.two
MARKET = TWO.movement.confirmation.MARKET
CUTOFF = TWO.movement.HOLDOUT
MINUTE = pd.Timedelta(minutes=1)
PREFILL = 4 * MINUTE
ENTRY = TWO.cohort.PRIMARY_DELAY * MINUTE
HOLD = TWO.movement.minute.HOLD_MINUTES * MINUTE
PLAN = TWO.movement.archive.CACHE / "binance_candle_combined_forward.joblib"
DB = TWO.OUTPUT.with_name("score_entry_binance_candle_combined_forward.sqlite")
REPORT = DB.with_suffix(".json")
AUDIT_REPORT = REPORT.with_stem(f"{REPORT.stem}_audit")
SCHEMA = """
CREATE TABLE IF NOT EXISTS combined_signal (
    id INTEGER PRIMARY KEY,
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    regime TEXT NOT NULL,
    candidates TEXT NOT NULL,
    booked_at TEXT NOT NULL,
    ready_at TEXT NOT NULL,
    fill_at TEXT NOT NULL,
    complete_at TEXT NOT NULL,
    ticker TEXT,
    contract TEXT,
    verdict TEXT,
    probability REAL,
    adverse_wick_to_atr REAL,
    scored_at TEXT,
    sealed_at TEXT,
    fixed_admitted INTEGER NOT NULL DEFAULT 0 CHECK (fixed_admitted IN (0,1)),
    wick_admitted INTEGER NOT NULL DEFAULT 0 CHECK (wick_admitted IN (0,1)),
    settled_at TEXT,
    entry_price REAL,
    exit_price REAL,
    net_pct REAL,
    UNIQUE(revision, signal_at, regime),
    CHECK (sealed_at IS NULL OR (ready_at <= scored_at AND scored_at <= sealed_at AND sealed_at < fill_at)),
    CHECK (sealed_at IS NOT NULL OR (fixed_admitted = 0 AND wick_admitted = 0)),
    CHECK (settled_at IS NULL OR (sealed_at IS NOT NULL AND settled_at >= complete_at))
);
"""


def recipe():
    methods = (pair.fit_action_probabilities, pair.apply_direction, score_actions, guards.add_wick, ranges.range_measurements,
               queue, live_inputs, record, settle, TWO.movement.confirmation.minute_impulse,
               TWO.movement.confirmation.confirmation_features, entry_returns)
    return joblib.hash((pair.DIRECTION, strength.VOLATILITY_INPUTS, strength.ALL_CONSTRAINTS, TARGET, PREFILL, ENTRY, HOLD,
                        [inspect.getsource(method) for method in methods]))


def score_actions(past_model, rows):
    magnitude, direction = past_model
    p_move = magnitude.predict_proba(rows[strength.VOLATILITY_INPUTS])[:, 1]
    native = p_move * direction.predict_proba(rows[pair.DIRECTION])[:, 1]
    return rows.assign(p_native=native, p_reverse=p_move-native)


def load(path=PLAN):
    if not path.is_file():
        return None
    saved = joblib.load(path)
    if saved["metadata"]["recipe"] != recipe():
        raise ValueError("The combined paper plan does not match the current scoring recipe")
    return saved


def register(path=PLAN):
    saved = load(path)
    if saved is not None:
        return saved
    recipe_id = recipe()
    reference = json.loads(guards.OUTPUT.read_text(encoding="utf-8"))["results"]["2026"]
    candidates, tails = TWO.modern_clocks()
    quoted, _ = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
    ticker, clock = pair.pair_features(quoted)
    jan, july = CUTOFF - pd.DateOffset(years=1), CUTOFF - pd.DateOffset(months=6)
    early, _, _ = strength.score_period(ticker, clock, jan, july, CUTOFF, "aligned_strength")
    wick = guards.wick_rule(guards.add_wick(early.loc[early.complete_at.lt(CUTOFF)]))
    trained = ticker.loc[ticker.signal_at.ge(jan) & ticker.complete_at.lt(CUTOFF)]
    holdout = ticker.loc[ticker.signal_at.ge(CUTOFF)]
    if trained.complete_at.max() >= holdout.signal_at.min():
        raise ValueError("All model outcomes must be settled before the paper holdout")
    with threadpool_limits(limits=4):
        models = pair.fit_action_probabilities(trained, strength.VOLATILITY_INPUTS, pair.DIRECTION, strength.ALL_CONSTRAINTS)
        priced = score_actions(models, holdout)
    picks = guards.add_wick(pair.apply_direction(priced, priced.p_reverse.gt(priced.p_native)))
    ordered = picks.sort_values(["probability", "ticker"], ascending=[False, True]).droplevel("origin_key")
    chosen = ordered.loc[~ordered.index.duplicated()].sort_index()
    chosen["net_pct"] = chosen.long_return.where(chosen.verdict.eq("LONG"), chosen.short_return)
    if reference["clocks"] != len(chosen):
        raise ValueError("The paper plan did not reproduce the archived clock coverage")
    gates = {"fixed_55": chosen.loc[chosen.probability.ge(TARGET)], "fixed_55_and_wick": ranges.apply(chosen, wick)}
    evidence = {name: pair.EXECUTION.report_sample(rows)["one_position"] for name, rows in gates.items()}
    expected = reference["models"]["aligned_strength"]["policies"]
    if any(result != expected[name]["one_position"] for name, result in evidence.items()):
        raise ValueError("The paper plan did not reproduce both frozen holdout policies")
    revisions = [joblib.load(bundle)["report"]["revision"] for bundle in (TWO.cohort.forward.BUNDLE, TWO.cohort.forward.EXTENDED_BUNDLE)]
    if recipe() != recipe_id:
        raise ValueError("The scoring recipe changed during registration")
    meta = {"revision": joblib.hash((recipe_id, revisions, models, tails, wick)), "recipe": recipe_id,
            "registered_at_kst": kst_now().isoformat(), "candle_revisions": revisions, "source_thresholds": tails,
            "wick_rule": wick, "training_latest_outcome_kst": trained.complete_at.max().isoformat(),
            "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
            "archived_2026_parity": evidence}
    saved = TWO.cohort.forward.save_once(path, {"metadata": meta, "models": models})
    if saved["metadata"]["revision"] != meta["revision"]:
        raise ValueError("Another combined paper revision was already registered")
    return saved


def queue(db, plan, signal, rows, catalog, now):
    meta = plan["metadata"]
    if not pd.Timestamp(meta["registered_at_kst"]) < signal <= now() < signal + ENTRY:
        return "outside_booking_window"
    offered = rows.loc[rows.timestamp.eq(signal) & rows.market_regime.isin(TWO.cohort.QUANTILES) & rows.verdict.isin(TWO.SIDES)].copy()
    if offered.empty:
        return "no_hourly_candidates"
    bundles = [joblib.load(path) for path in (TWO.cohort.forward.BUNDLE, TWO.cohort.forward.EXTENDED_BUNDLE)]
    if [model["report"]["revision"] for model in bundles] != meta["candle_revisions"]:
        raise ValueError("The live hourly candidates differ from the registered bundle revisions")
    offered["signal_strength"] = (offered.breakout + offered.relative4).where(offered.setup.eq("close_breakout"),
                                                                          offered.turn - offered.previous_relative)
    with threadpool_limits(limits=1):
        first, second = [TWO.cohort.study.score(offered, bundle["models"]) for bundle in bundles]
    offered = TWO.cohort.agreement.add_combinations(first, second.probability)
    best = offered.sort_values(["agreement", "ticker", "setup"], ascending=[False, True, True]).drop_duplicates("verdict")
    long = best.loc[best.verdict.eq("LONG")]
    if long.empty:
        return "no_long_origin"
    state = long.market_regime.iat[0]
    if not best.market_regime.eq(state).all():
        raise ValueError("Both prospective origins must share the same market regime")
    if long.agreement.iat[0] < meta["source_thresholds"][f"{state}/LONG"]:
        return "below_hourly_tail"
    symbols = {record["coin"]: contract for contract, record in catalog.items()}
    fields = {"agreement", "signal_strength", "atr_pct", "relative4", "market_strength", "ema_breadth", "volume_ratio", *pair.STATES}
    candidates = []
    for side in TWO.SIDES:
        for row in best.loc[best.verdict.eq(side)].to_dict("records"):
            values = {field: float(row[field]) if pd.notna(row[field]) else None for field in fields}
            candidates.append({**values, "verdict": side, "ticker": row["ticker"], "contract": symbols[row["ticker"]]})
    observed = now()
    if observed >= signal + ENTRY:
        return "outside_booking_window"
    with db:
        cursor = db.execute("""INSERT OR IGNORE INTO combined_signal
            (revision, signal_at, regime, candidates, booked_at, ready_at, fill_at, complete_at)
            SELECT ?,?,?,?,?,?,?,? WHERE NOT EXISTS (
                SELECT 1 FROM combined_signal WHERE revision=? AND regime=? AND signal_at>? AND signal_at<=?)""",
                            (meta["revision"], signal.isoformat(), state, json.dumps(candidates, allow_nan=False), observed.isoformat(),
                             (signal + PREFILL).isoformat(), (signal + ENTRY).isoformat(), (signal + ENTRY + HOLD).isoformat(),
                             meta["revision"], state, (signal - HOLD).isoformat(), signal.isoformat()))
    if not cursor.rowcount:
        return "regime_slot_occupied"
    return "paired_booked" if len(candidates) == 2 else "short_origin_unavailable"


def live_inputs(candidates, tapes):
    confirmation = TWO.movement.confirmation
    market = tapes[MARKET]
    market_impulse = confirmation.minute_impulse(market.iloc[:2])
    market_move = 100 * (market.close.iat[3] / market.close.iat[1] - 1)
    if market_impulse is None or not np.isfinite(market_move) or market.close.iat[3] <= 0:
        raise ValueError("Invalid completed market candles before fill")
    rows = []
    for candidate in candidates:
        tape = tapes[candidate["contract"]]
        ticker = confirmation.minute_impulse(tape.iloc[:2])
        sign = 1 if candidate["verdict"] == "LONG" else -1
        span, long, short = ranges.range_measurements(tape[ranges.OHLC].to_numpy(dtype=float), candidate["atr_pct"])
        if ticker is None or not np.isfinite([span, long, short]).all():
            raise ValueError("Invalid completed ticker candles before fill")
        features = confirmation.confirmation_features(candidate["verdict"], candidate["atr_pct"], ticker, market_impulse)
        move = 100 * (tape.close.iat[3] / tape.close.iat[1] - 1)
        rows.append({**candidate, **features, "short_origin": int(sign < 0), "signed_four": sign * move,
                     "signed_market_four": sign * market_move, "abs_two": abs(features["confirmation_pct"]),
                     "abs_four": abs(move), "abs_market_four": abs(market_move),
                     "long_wick_to_atr": long, "short_wick_to_atr": short})
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)


def record(db, plan, row, fetch, exchange_clock, now):
    signal, ready, fill = (pd.Timestamp(row[field]) for field in ("signal_at", "ready_at", "fill_at"))
    observed = now()
    if not ready <= observed < fill:
        return "outside_score_window"
    candidates = json.loads(row["candidates"])
    if len(candidates) != 2:
        return "short_origin_unavailable"
    if row["scored_at"] is None:
        contracts = sorted({MARKET, *(candidate["contract"] for candidate in candidates)})
        with ThreadPoolExecutor(max_workers=len(contracts)) as pool:
            quotes = pool.map(lambda contract: fetch(contract, signal, 4, observed, ranges=True), contracts)
            tapes = dict(zip(contracts, quotes, strict=True))
        features = live_inputs(candidates, tapes)
        with threadpool_limits(limits=1):
            scores = score_actions(plan["models"], features)
        choices = guards.add_wick(pair.apply_direction(scores, scores.p_reverse.gt(scores.p_native)))
        best = choices.sort_values(["probability", "ticker"], ascending=[False, True], kind="stable").iloc[0]
        scored = now()
        if scored >= fill:
            return "score_after_fill"
        with db:
            db.execute("""UPDATE combined_signal SET ticker=?, contract=?, verdict=?, probability=?, adverse_wick_to_atr=?, scored_at=?
                          WHERE id=? AND scored_at IS NULL""", (best.ticker, best.contract, best.verdict, float(best.probability),
                                                               float(best.adverse_wick_to_atr), scored.isoformat(), row["id"]))
    sealed = max(exchange_clock(), now())
    if not ready <= sealed < fill:
        return "seal_after_fill"
    try:
        db.execute("BEGIN IMMEDIATE")
        score = db.execute("SELECT * FROM combined_signal WHERE id=?", (row["id"],)).fetchone()
        locked_at = max(sealed, now())
        if locked_at >= fill:
            db.rollback()
            return "seal_after_fill"
        overlap = db.execute("""SELECT COALESCE(MAX(fixed_admitted),0), COALESCE(MAX(wick_admitted),0) FROM combined_signal
                               WHERE revision=? AND fill_at<? AND complete_at>? AND id<>?""",
                             (row["revision"], row["complete_at"], row["fill_at"], row["id"])).fetchone()
        qualifying = score["probability"] >= TARGET
        wick = score["adverse_wick_to_atr"] <= plan["metadata"]["wick_rule"]["maximum"]
        cursor = db.execute("""UPDATE combined_signal SET sealed_at=?, fixed_admitted=?, wick_admitted=?
                              WHERE id=? AND scored_at IS NOT NULL AND sealed_at IS NULL""",
                            (locked_at.isoformat(), int(qualifying and not overlap[0]), int(qualifying and wick and not overlap[1]), row["id"]))
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return "sealed_before_fill" if cursor.rowcount else "already_sealed"


def settle(db, revision, fetch, now):
    observed = now()
    errors = []
    rows = db.execute("""SELECT * FROM combined_signal WHERE revision=? AND sealed_at IS NOT NULL
                         AND settled_at IS NULL AND complete_at<=? ORDER BY complete_at LIMIT 12""",
                      (revision, observed.isoformat())).fetchall()
    for row in rows:
        try:
            tape = fetch(row["contract"], pd.Timestamp(row["fill_at"]), int(HOLD / MINUTE), observed)
            values = tape[["open", "close", "volume"]].to_numpy(dtype=float)
            if not (values.shape == (int(HOLD / MINUTE), 3) and np.isfinite(values).all() and (values[:, :2] > 0).all() and (values[:, 2] >= 0).all()
                    and min(values[0, 2], values[-1, 2]) > 0):
                raise ValueError("Unusable four-hour paper quote window")
            entry, exit_price = float(values[0, 0]), float(values[-1, 1])
            _, net = entry_returns(pd.Series([row["verdict"]]), entry, exit_price)
            with db:
                db.execute("""UPDATE combined_signal SET settled_at=?, entry_price=?, exit_price=?, net_pct=?
                              WHERE id=? AND settled_at IS NULL AND sealed_at IS NOT NULL""",
                           (now().isoformat(), entry, exit_price, float(net.iat[0]), row["id"]))
        except (ValueError, requests.RequestException) as error:
            errors.append({"signal_at_kst": row["signal_at"], "detail": str(error)})
    return errors


def audit_existing(path=PLAN, journal=DB, output=AUDIT_REPORT):
    plan = load(path)
    if plan is None:
        raise ValueError("Register the combined paper strategy before auditing its journal")
    meta = plan["metadata"]
    with closing(sqlite3.connect(f"{journal.resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as db:
        book = pd.read_sql_query("SELECT * FROM combined_signal WHERE revision=?", db, params=(meta["revision"],))
    report = {"revision": meta["revision"], **audit.integrity(book, meta, kst_now(), PREFILL, ENTRY, HOLD)}
    write_json(output, report)
    return report


def refresh(source, fetch, exchange_clock, *, now=kst_now, wait=time.sleep, path=PLAN, journal=DB, output=REPORT):
    plan = load(path)
    if plan is None:
        return {"status": "not_registered"}
    meta = plan["metadata"]
    journal.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(journal, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        queue_status = status = queue(db, plan, *source, now) if source is not None else "no_hourly_scan"
        row = db.execute("""SELECT * FROM combined_signal WHERE revision=? AND sealed_at IS NULL AND fill_at>?
                           ORDER BY signal_at DESC LIMIT 1""", (meta["revision"], now().isoformat())).fetchone()
        errors = []
        shared_tapes = {}

        def shared_fetch(contract, signal, count, observed, **options):
            candles = fetch(contract, signal, count, observed, **options)
            shared_tapes[contract] = candles
            return candles

        if row is not None and len(json.loads(row["candidates"])) == 2:
            delay = (pd.Timestamp(row["ready_at"]) - now()).total_seconds()
            if delay > 0:
                wait(delay + .25)
            for attempt in range(2):
                try:
                    status = record(db, plan, row, shared_fetch, exchange_clock, now)
                    break
                except (ValueError, RuntimeError, requests.RequestException) as error:
                    errors.append({"signal_at_kst": row["signal_at"], "detail": str(error)})
                    status = "score_quote_unavailable"
                    if attempt or now() + MINUTE / 30 >= pd.Timestamp(row["fill_at"]):
                        break
                    wait(2)
                    row = db.execute("SELECT * FROM combined_signal WHERE id=?", (row["id"],)).fetchone()
        challenger = None
        auxiliary = None
        funding_book = None
        continuity = None
        if path == PLAN and journal == DB:
            try:
                import score_entry_binance_candle_funding_continuity as funding_continuity
                import score_entry_binance_candle_funding_forward as funding_forward

                registered = funding_forward.load_plans(plan)
                needs_continuity = row is not None and funding_continuity.scheduled(registered, pd.Timestamp(row["signal_at"])) is None
                if needs_continuity:
                    continuity = funding_continuity.collect(plan, registered, row, shared_tapes, fetch, exchange_clock, now)
                auxiliary, funding_book = funding_forward.refresh_with_audit(plan, row, shared_tapes, fetch, exchange_clock, now,
                                                                            output=None, plans=registered)
                proof = auxiliary.get("paper_audit", {})
                challenger = {"status": auxiliary["status"], "audited_signals": proof.get("audited_signals", 0),
                              "monthly_paper_outcomes": proof.get("monthly_paper_outcomes")}
                if continuity is None:
                    continuity = funding_continuity.collect(plan, registered, None, {}, fetch, exchange_clock, now)
            except Exception as failure:
                challenger = {"status": "unavailable", "detail": str(failure)}
        errors.extend(settle(db, meta["revision"], fetch, now))
        book = pd.read_sql_query("SELECT * FROM combined_signal WHERE revision=?", db, params=(meta["revision"],))
        observed = now()
        ledger_audit = audit.integrity(book, meta, observed, PREFILL, ENTRY, HOLD)
        verified = audit.verified_rows(book, ledger_audit["violations"])
        if auxiliary is not None:
            try:
                compared = funding_forward.publish_comparison(auxiliary, verified)
                if compared is not None:
                    challenger["prospective_comparison"] = {key: compared[key] for key in ("status", "paired_settled_clocks")}
            except Exception as failure:
                challenger["prospective_comparison"] = {"status": "unavailable", "detail": str(failure)}
        if continuity is not None:
            try:
                challenger["scoring_continuity"] = funding_continuity.publish(continuity, verified)
            except (KeyError, OSError, ValueError, sqlite3.Error) as failure:
                challenger["scoring_continuity"] = {"status": "unavailable", "detail": str(failure)}
        settled = verified.loc[verified.settled_at.notna()].copy()
        settled["net_pct"] = pd.to_numeric(settled.net_pct)
        settled["market_regime"] = settled.regime
        settled["block_start"] = pd.to_datetime(settled.signal_at, format="ISO8601").dt.to_period("M").dt.to_timestamp()
        settled["timestamp"] = pd.to_datetime(settled.fill_at, format="ISO8601")
        settled["complete_at"] = pd.to_datetime(settled.complete_at, format="ISO8601")
        report = {"status": status, "observed_at_kst": observed.isoformat(), "plan": meta, "booked": len(book),
                  "sealed": int(book.sealed_at.notna().sum()), "settled": len(settled), "quote_errors": errors,
                  "ledger_audit": ledger_audit, "funding_challenger": challenger,
                  "score_order": score_win_order(settled, "probability", ("block_start", "market_regime", "verdict")),
                  "paper_outcomes": {field: pair.policy_summary(settled.loc[settled[field].eq(1)])
                                     for field in ("fixed_admitted", "wick_admitted")}}
    write_json(output, report)
    if path == PLAN and journal == DB:
        import score_entry_binance_candle_funding_observation as observation

        observed_source = source
        if source is not None and book.signal_at.eq(source[0].isoformat()).any():
            observed_source = None
        try:
            observation.refresh(plan, observed_source, queue_status, fetch, exchange_clock, now, wait,
                                funding_report=auxiliary, funding_book=funding_book, single_source=source)
        except (KeyError, OSError, RuntimeError, ValueError, requests.RequestException, sqlite3.Error) as failure:
            write_json(observation.REPORT, {"status": "unavailable", "observed_at_kst": now().isoformat(),
                                            "primary_hourly_status": queue_status, "detail": str(failure)})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--freeze", action="store_true", help="Check the holdout and register the model")
    command.add_argument("--audit", action="store_true", help="Verify the existing journal without fetching or changing prices")
    if parser.parse_args().audit:
        report = audit_existing()
        print("Combined journal audit", report["status"], report["audited_signals"], AUDIT_REPORT, flush=True)
    else:
        plan = register()
        print("Combined paper plan", json.dumps(plan["metadata"]), flush=True)
