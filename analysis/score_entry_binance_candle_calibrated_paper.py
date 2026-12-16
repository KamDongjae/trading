"""Observe the frozen liquid-universe Binance strategy before the five-minute paper fill."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import cache
import json
import sqlite3
from pathlib import Path
from threading import local

import joblib
import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_book_depth_paper as book_depth
import score_entry_binance_candle_breakeven_paper as breakeven
import score_entry_binance_candle_btc_adaptive_paper as btc_adaptive
import score_entry_binance_candle_btc_payoff_paper as btc_payoff
import score_entry_binance_candle_calibrated_liquidity_paper as liquidity
import score_entry_binance_candle_calibrated_sides_paper as sides
import score_entry_binance_candle_expanded_exit_paper as expanded
import score_entry_binance_candle_funded_calibrated_transfer as study
import score_entry_binance_candle_funded_breadth_recovery as breadth
import score_entry_binance_candle_funding_paper_costs as funding
import score_entry_binance_candle_hourly_cache as hourly
import score_entry_binance_candle_joint_direction_shadow as joint_direction
import score_entry_binance_candle_leader_rank_paper as leader_rank
import score_entry_binance_candle_market_pressure as pressure
import score_entry_binance_candle_universe_calibration_paper as universe_paper
from score_entry_context import FEE, SLIP, entry_returns
from score_entry_binance_funding_payments import opposite_returns
from score_entry_net_policy_audit import ROOT, TARGET, kst_now
from score_entry_binance_candle_funded_score_order_gate import concordance
from score_entry_binance_marginal_confirmation_shadow import fetch_closed
from simulation_review import write_json


PLAN = ROOT / "results/.cache/binance_calibrated_transfer_paper.joblib"
DB = ROOT / "results/score_entry_binance_candle_calibrated_paper.sqlite"
REPORT = DB.with_suffix(".json")
HOUR = pd.Timedelta(hours=1)
FLOW_HOURS = 26
WORKER = local()
ERRORS = (OSError, KeyError, TypeError, ValueError, RuntimeError, requests.RequestException, sqlite3.Error)
SCHEMA = """
CREATE TABLE IF NOT EXISTS calibrated_paper_signal (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    fill_at TEXT NOT NULL,
    complete_at TEXT NOT NULL,
    market_regime TEXT NOT NULL,
    contract TEXT NOT NULL,
    ticker TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('LONG', 'SHORT')),
    probability REAL NOT NULL CHECK (probability BETWEEN 0 AND 1),
    p_long REAL NOT NULL CHECK (p_long BETWEEN 0 AND 1),
    p_short REAL NOT NULL CHECK (p_short BETWEEN 0 AND 1),
    sealed_at TEXT,
    admitted INTEGER NOT NULL DEFAULT 0 CHECK (admitted IN (0, 1)),
    attempted_at TEXT,
    settled_at TEXT,
    entry_price REAL,
    net_pct REAL,
    PRIMARY KEY (revision, signal_at),
    CHECK (sealed_at IS NULL OR (sealed_at >= signal_at AND sealed_at < fill_at)),
    CHECK (admitted = 0 OR sealed_at IS NOT NULL),
    CHECK (settled_at IS NULL OR (sealed_at IS NOT NULL AND settled_at >= complete_at))
);
CREATE TABLE IF NOT EXISTS calibrated_paper_market_scan (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    last_checked_at TEXT NOT NULL,
    market_regime TEXT,
    breadth_contracts INTEGER,
    scan_status TEXT NOT NULL,
    joint_status TEXT NOT NULL,
    PRIMARY KEY (revision, signal_at),
    CHECK (first_seen_at >= signal_at AND last_checked_at >= first_seen_at)
);
"""


def register(args, path=PLAN):
    if path.is_file():
        return joblib.load(path)
    _, original, costs, calibration, proof = study.registered_inputs(args)
    archive = json.loads(study.OUT.read_bytes())
    if archive["status"] != "settled" or archive["prior_model"] != proof or archive["score_floor"] != TARGET:
        raise ValueError("The paper score must match the frozen and settled independent verification")
    payoff, payoff_proof = study.frozen_payoff_fit(original)
    if payoff_proof != archive["prior_payoff_fit"]:
        raise ValueError("The paper model must reproduce the verified hourly payoff forecast")
    metadata = {**{key: costs[key] for key in ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")},
                "score_floor": TARGET, "prior_model": proof, "payoff_proof": payoff_proof,
                "training_cutoff_kst": study.ORIGIN.BEFORE_2026.isoformat()}
    metadata["revision"] = joblib.hash((metadata, calibration, payoff))
    metadata["registered_at_kst"] = kst_now().isoformat()
    return storage.save_once(path, {"metadata": metadata, "calibration": calibration, "payoff": payoff})


def market_regime(frames, closed):
    context = []
    for coin in breadth.UNIVERSE:
        bars = frames.get(coin)
        if bars is None or closed not in bars.index:
            continue
        feature = breadth.hourly_features(bars.loc[:closed].asfreq("h")).iloc[[-1]]
        if feature[["close", "atr_pct"]].notna().all(axis=None):
            context.append(feature.assign(ts=closed, price_matches=True))
    if len(context) < 18:
        raise ValueError(f"only {len(context)} breadth contracts have the required closed hour")
    return breadth.rotation.ARCHIVE.market_states(pd.concat(context)).at[closed, "market_regime"], len(context)


def record_market_scan(db, revision, signal, started, checked, context, scan_status, joint_status):
    state, coverage = context if context is not None else (None, None)
    state = state if state in study.CALIBRATION.STATES else None
    with db:
        db.execute("""INSERT INTO calibrated_paper_market_scan VALUES (?,?,?,?,?,?,?,?)
                      ON CONFLICT(revision, signal_at) DO UPDATE SET
                        market_regime=COALESCE(calibrated_paper_market_scan.market_regime, excluded.market_regime),
                        breadth_contracts=CASE WHEN calibrated_paper_market_scan.market_regime IS NULL
                            THEN COALESCE(excluded.breadth_contracts, calibrated_paper_market_scan.breadth_contracts)
                            ELSE calibrated_paper_market_scan.breadth_contracts END,
                        scan_status=excluded.scan_status, joint_status=excluded.joint_status,
                        last_checked_at=excluded.last_checked_at
                      WHERE excluded.last_checked_at >= calibrated_paper_market_scan.last_checked_at""",
                   (revision, signal.isoformat(), started.isoformat(), checked.isoformat(), state, coverage, scan_status, joint_status))


def market_scan_coverage(db, revision, joint_revision, observed):
    seen = pd.read_sql_query("""SELECT signal_at,market_regime,breadth_contracts,scan_status,joint_status FROM calibrated_paper_market_scan
                               WHERE revision=? AND first_seen_at<=? ORDER BY signal_at""",
                             db, params=(revision, observed.isoformat()))
    if seen.empty:
        return {"status": "awaiting_first_hour"}
    seen.signal_at = pd.to_datetime(seen.signal_at, format="ISO8601")
    start = seen.signal_at.iat[0]
    deadline = (observed - study.ROTATION.ENTRY).floor("h")
    elapsed = seen.loc[seen.signal_at.le(deadline)]
    expected = max(0, (deadline - start) // HOUR + 1)
    parent = pd.read_sql_query("""SELECT signal_at,market_regime FROM calibrated_paper_signal
                                 WHERE revision=? AND signal_at>=? AND sealed_at<=?""",
                               db, params=(revision, start.isoformat(), observed.isoformat()))
    parent.signal_at = pd.to_datetime(parent.signal_at, format="ISO8601")
    checked = elapsed.merge(parent, on="signal_at", how="left", validate="one_to_one", suffixes=("", "_sealed"))
    if joint_revision is not None:
        joint = pd.read_sql_query("""SELECT signal_at FROM paper_calibrated_joint_direction
                                    WHERE revision=? AND signal_at>=? AND decided_at<=?""",
                                  db, params=(joint_revision, start.isoformat(), observed.isoformat()))
        checked["joint_sealed"] = checked.signal_at.isin(pd.to_datetime(joint.signal_at, format="ISO8601"))
    regimes = {}
    for state in study.CALIBRATION.STATES:
        rows = checked.loc[checked.market_regime.eq(state)]
        sealed = int(rows.market_regime_sealed.notna().sum())
        joint_sealed = int(rows.joint_sealed.sum()) if joint_revision is not None else None
        minimum_breadth = rows.breadth_contracts.min()
        regimes[state] = {"classified_hours": len(rows), "sealed_baseline": sealed, "sealed_joint": joint_sealed,
                          "missing_joint_seal": len(rows) - joint_sealed if joint_sealed is not None else None,
                          "minimum_breadth_contracts": int(minimum_breadth) if pd.notna(minimum_breadth) else None,
                          "full_breadth_hours": int(rows.breadth_contracts.eq(len(breadth.UNIVERSE)).sum()),
                          "scan_statuses": rows.scan_status.value_counts().to_dict(),
                          "joint_statuses": rows.joint_status.value_counts().to_dict()}
    known = checked.market_regime.isin(study.CALIBRATION.STATES)
    conflicts = known & checked.market_regime_sealed.notna() & checked.market_regime.ne(checked.market_regime_sealed)
    pending = seen.loc[seen.signal_at.gt(deadline)]
    open_slot = None
    if not pending.empty:
        latest = pending.iloc[-1]
        open_slot = {"signal_at_kst": latest.signal_at.isoformat(), "market_regime": latest.market_regime,
                     "breadth_contracts": int(latest.breadth_contracts) if pd.notna(latest.breadth_contracts) else None,
                     "scan_status": latest.scan_status, "joint_status": latest.joint_status}
    return {"status": "observing", "first_observed_signal_at_kst": start.isoformat(), "verification_as_of_kst": observed.isoformat(),
            "elapsed_hourly_slots": expected, "slots_without_scan_attempt": expected - len(elapsed),
            "attempted_without_known_regime": int((~known).sum()), "regime_conflicts_with_sealed_signal": int(conflicts.sum()),
            "open_publication_window": open_slot, "reference_breadth_contracts": len(breadth.UNIVERSE), "by_regime": regimes}


def read_flow(symbol, signal, *, hours=FLOW_HOURS, min_hours=None, cached=None):
    columns = [*hourly.feed.QUOTES, hourly.feed.FLOW_COLUMN]
    if cached is not None and set(columns).issubset(cached.columns):
        index = pd.date_range(end=signal - HOUR, periods=hours, freq="h")
        closed = cached[columns].reindex(index)
        if closed.notna().all(axis=None):
            return breadth.rotation.clean_hours(closed)
    if not hasattr(WORKER, "session"):
        WORKER.session = requests.Session()
    first = signal - hours * HOUR
    start = hourly.feed.milliseconds(first)
    end = hourly.feed.milliseconds(signal)
    records = hourly.feed.public(WORKER.session, "/fapi/v1/klines", {"symbol": symbol, "interval": "1h", "limit": hours,
                                                                    "startTime": start, "endTime": end - 1})
    raw = pd.DataFrame(records)
    count = len(raw)
    expected = end - (count - np.arange(count)) * 3_600_000
    if (not (hours if min_hours is None else min_hours) <= count <= hours
            or raw.shape[1] < 11 or not np.array_equal(raw[0], expected)
            or not np.array_equal(raw[6], expected + 3_599_999)):
        raise ValueError("the requested public USD-M hours were incomplete")
    fields = {1: "open", 2: "high", 3: "low", 4: "close", 5: "volume", 7: "value", 10: "taker_buy_value"}
    bars = raw[list(fields)].astype(float).rename(columns=fields)
    bars.index = pd.date_range(signal - count * HOUR, periods=count, freq="h")
    return breadth.rotation.clean_hours(bars)


def find_candidate(plan, signal, catalog, frames, *, paired=False, candidate_details=None, exchange_symbols=None, market_context=None):
    state, coverage = market_context if market_context is not None else market_regime(frames, signal - HOUR)
    if state not in study.CALIBRATION.STATES:
        return None, None, {"status": "undefined_market_regime", "breadth_contracts": coverage}
    subtype_file = hourly.feed.history_source / "_subtypes.json"
    types = json.loads(subtype_file.read_text(encoding="utf-8-sig")) if subtype_file.is_file() else {}
    earliest = hourly.feed.milliseconds(signal - FLOW_HOURS * HOUR)
    if exchange_symbols is None:
        with requests.Session() as http:
            exchange_symbols = hourly.feed.public(http, "/fapi/v1/exchangeInfo")["symbols"]
    active = {item["symbol"] for item in exchange_symbols if item.get("contractType") == "PERPETUAL" and item.get("status") == "TRADING"
              and item.get("quoteAsset") == "USDT" and int(item.get("onboardDate", earliest)) <= earliest}
    symbols = {symbol: item["coin"] for symbol, item in catalog.items() if symbol in active and (types.get(item["coin"]) or ["COIN"])[-1] == "COIN"}

    def pull(symbol):
        try:
            history = read_flow(symbol, signal, cached=frames.get(symbols[symbol]))
            return symbol, study.DENSE.asset_features(history).iloc[[-1]].set_axis([signal]), None
        except ERRORS as error:
            return symbol, None, str(error)

    latest, failed = {}, {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for names in (sorted(symbols), None):
            for symbol, features, error in pool.map(pull, names if names is not None else tuple(failed)):
                if error is None:
                    latest[symbol] = features
                    failed.pop(symbol, None)
                else:
                    failed[symbol] = error
    info = {"status": "incomplete_contract_scan", "market_regime": state, "breadth_contracts": coverage,
            "contracts": len(symbols), "closed_histories": len(latest), "failed_contracts": len(failed),
            "failure_examples": dict(list(failed.items())[:4])}
    if failed or "BTCUSDT" not in latest:
        return None, None, info
    btc = latest["BTCUSDT"][["r4", "r24"]].rename(columns={"r4": "btc_r4", "r24": "btc_r24"})
    liquid = [features.assign(signal_at=signal, market_regime=state, contract=symbol, ticker=symbols[symbol],
                              origin=study.ORIGIN.LIQUID, long_net=np.nan, short_net=np.nan)
              for symbol, features in latest.items() if features.typical.iat[0] >= study.DENSE.market.MIN_QUOTE]
    if not liquid:
        return None, None, {**info, "status": "no_liquid_candidates"}
    rows = study.DENSE.market_inputs(pd.concat(liquid, ignore_index=True), btc).dropna(subset=study.DENSE.FEATURES)
    if rows.empty:
        return None, None, {**info, "status": "no_complete_features"}
    with threadpool_limits(limits=1):
        scores = study.fixed_calibration(study.PAYOFF.predict_bands(plan["payoff"], rows), plan["calibration"])
    choice = scores.sort_values(["probability", "contract"], ascending=[False, True]).iloc[0]
    contender = study.rank_liquidity(study.near_score_pool(scores, choice)) if paired and choice.probability >= TARGET else None
    offers = sides.best_offers(scores)
    if candidate_details is not None:
        candidate_details["closed_candidate"] = rows.loc[rows.contract.eq(choice.contract)]
        candidate_details["closed_book"] = rows
        short = scores.loc[scores.contract.eq(offers["SHORT"]["contract"])].iloc[0]
        candidate_details["SHORT"] = short.copy()
        candidate_details["SHORT"].loc[["verdict", "probability"]] = ["SHORT", offers["SHORT"]["probability"]]
    return choice, contender, {**info, "status": "scored", "scored_candidates": len(scores),
                              "direction_candidates": offers, "unmapped_active_contracts": len(active - catalog.keys())}


def publish(db, plan, row, signal, now, exchange_clock, *, comparison=None, contender=None):
    timing = plan["metadata"]
    fill = signal + pd.Timedelta(minutes=timing["entry_delay_minutes"])
    close = fill + pd.Timedelta(minutes=timing["hold_minutes"])
    key = timing["revision"], signal.isoformat()
    if not pd.Timestamp(timing["registered_at_kst"]) < signal <= now() < fill:
        return "outside_publication_window"
    def record(revision, selected):
        db.execute("""INSERT OR IGNORE INTO calibrated_paper_signal
                    (revision, signal_at, fill_at, complete_at, market_regime, contract, ticker, verdict, probability, p_long, p_short)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                   (revision, key[1], fill.isoformat(), close.isoformat(), selected.market_regime, selected.contract,
                    selected.ticker, selected.verdict, float(selected.probability), float(selected.p_calibrated_long),
                    float(selected.p_calibrated_short)))

    comparison_revision = None
    with db:
        record(key[0], row)
        original = db.execute("SELECT * FROM calibrated_paper_signal WHERE revision=? AND signal_at=?", key).fetchone()
        if comparison is not None and contender is not None and pd.Timestamp(comparison["registered_at_kst"]) < signal:
            same_context = contender.verdict == original["verdict"] and contender.market_regime == original["market_regime"]
            within_band = (contender.probability >= TARGET
                           and original["probability"] - study.LIQUIDITY_SCORE_BAND - 1e-12 <= contender.probability <= original["probability"] + 1e-12)
            if same_context and within_band:
                comparison_revision = comparison["revision"]
                record(comparison_revision, contender)
    pending = original["sealed_at"] is None
    if comparison_revision is not None:
        paired = db.execute("SELECT sealed_at FROM calibrated_paper_signal WHERE revision=? AND signal_at=?",
                            (comparison_revision, key[1])).fetchone()
        pending = pending or paired["sealed_at"] is None
    if not pending:
        return "sealed_before_fill"
    sealed = max(now(), exchange_clock())
    if sealed >= fill:
        return "missed_paper_fill"
    with db:
        db.execute("""UPDATE calibrated_paper_signal SET sealed_at=?, admitted=CASE WHEN probability>=? AND NOT EXISTS (
                    SELECT 1 FROM calibrated_paper_signal AS earlier WHERE earlier.revision=? AND earlier.signal_at<?
                    AND earlier.admitted=1 AND earlier.complete_at>?) THEN 1 ELSE 0 END
                    WHERE revision=? AND signal_at=? AND sealed_at IS NULL""",
                   (sealed.isoformat(), timing["score_floor"], *key, fill.isoformat(), *key))
        if comparison_revision is not None:
            db.execute("""UPDATE calibrated_paper_signal SET sealed_at=?, admitted=(SELECT admitted FROM calibrated_paper_signal
                        WHERE revision=? AND signal_at=?) WHERE revision=? AND signal_at=? AND sealed_at IS NULL""",
                       (sealed.isoformat(), *key, comparison_revision, key[1]))
    return "sealed_before_fill"


def settle(db, revision, observed, now, fetch):
    rows = db.execute("""SELECT * FROM calibrated_paper_signal WHERE revision=? AND sealed_at IS NOT NULL
                      AND complete_at<=? AND settled_at IS NULL ORDER BY attempted_at, complete_at LIMIT 12""",
                      (revision, observed.isoformat())).fetchall()
    errors = []
    for row in rows:
        key = revision, row["signal_at"]
        with db:
            db.execute("UPDATE calibrated_paper_signal SET attempted_at=? WHERE revision=? AND signal_at=?", (observed.isoformat(), *key))
        start, end = pd.Timestamp(row["fill_at"]), pd.Timestamp(row["complete_at"])
        try:
            tape = fetch(row["contract"], start, int((end - start) / pd.Timedelta(minutes=1)), observed)
            prices = tape[["open", "close", "volume"]].to_numpy(dtype=float)
            if not (np.isfinite(prices).all() and (prices[:, :2] > 0).all() and (prices[:, 2] >= 0).all()
                    and min(prices[0, 2], prices[-1, 2]) > 0):
                raise ValueError("the paper interval has no verified traded entry or exit")
            entry = float(prices[0, 0])
            _, net = entry_returns(pd.Series([row["verdict"]]), entry, float(prices[-1, 1]))
            with db:
                db.execute("""UPDATE calibrated_paper_signal SET settled_at=?, entry_price=?, net_pct=?
                            WHERE revision=? AND signal_at=? AND settled_at IS NULL""", (now().isoformat(), entry, float(net.iat[0]), *key))
        except ERRORS as error:
            errors.append({"signal_at": row["signal_at"], "detail": str(error)})
    return errors


def position_book(db, revision):
    book = pd.read_sql_query("""SELECT *, fill_at AS timestamp FROM calibrated_paper_signal
                             WHERE revision=? AND sealed_at IS NOT NULL ORDER BY signal_at""", db, params=(revision,))
    for key in ("signal_at", "timestamp", "complete_at", "sealed_at", "settled_at"):
        book[key] = pd.to_datetime(book[key], format="ISO8601")
    return book.assign(block_start=book.signal_at.dt.to_period("M").dt.start_time)


def funded_book(db, revision, observed, exchange_clock, *, both_sides=False):
    book = position_book(db, revision)
    windows = funding.payment_windows(db, book, observed, exchange_clock, funding.fetch_events)
    verified = funding.settled_funding(book, windows)
    if both_sides:
        paid = verified.loc[verified.net_pct.notna()]
        _, price, payments = opposite_returns(paid)
        book = book.join((price + payments).rename("opposite_net_pct"), validate="one_to_one")
    return book.drop(columns="net_pct").join(verified[["net_pct", "price_net_pct", "funding_pct", "month"]], validate="one_to_one")


def summarize(paid, observed):
    states = {}
    for regime in study.CALIBRATION.STATES:
        rows = paid.loc[paid.market_regime.eq(regime)]
        accepted = rows.loc[rows.admitted.eq(1)]
        ranking = study.AUDIT.BOOK(rows, score="probability").dropna(subset=["net_pct"])
        states[regime] = {"admitted": funding.paper_position_sample(accepted, observed, True),
                          "score_order": concordance(ranking, ("verdict",)),
                          "published_signals": len(rows)}
    return {"published_before_fill": len(paid), "settled_with_funding": int(paid.net_pct.notna().sum()), "market_regimes": states}


def refresh(signal, catalog, frames, exchange_clock, *, now=kst_now, quote=fetch_closed, path=PLAN, journal=DB, output=REPORT,
            comparison_path=liquidity.REGISTRATION, btc_path=btc_payoff.PLAN, breakeven_path=breakeven.EVIDENCE,
            book_quote=book_depth.fetch, expanded_path=expanded.PLAN, expanded_quote=fetch_closed, loss_veto_path=expanded.loss_veto.PLAN,
            universe_path=universe_paper.PLAN, joint_direction_path=joint_direction.PLAN, leader_rank_path=leader_rank.PLAN,
            exchange_symbols=None):
    if not path.is_file():
        return {"status": "not_registered"}
    plan = joblib.load(path)
    timing = plan["metadata"]
    if (timing["fee_per_side"], timing["slippage_per_side"]) != (FEE, SLIP):
        raise ValueError("The paper journal costs differ from the registered research costs")
    status = {"status": "outside_publication_window"}
    comparison = None
    comparison_result = {"status": "not_registered"}
    btc_plan = None
    btc_result = {"status": "not_registered"}
    btc_scan = {"status": "outside_publication_window"}
    adaptive_scan = {"status": "outside_publication_window"}
    side_scan = {"status": "outside_publication_window"}
    pressure_scan = {"status": "outside_publication_window"}
    book_scan = {"status": "outside_publication_window"}
    break_even_scan = {"status": "outside_publication_window"}
    break_even_result = {"status": "not_registered"}
    break_even_evidence = None
    expanded_plan = None
    expanded_scan = {"status": "outside_publication_window"}
    expanded_result = {"status": "not_registered"}
    loss_veto_plan = None
    loss_veto_scan = {"status": "not_registered"}
    universe_plan = None
    universe_scan = {"status": "not_registered"}
    universe_result = {"status": "not_registered"}
    joint_plan = None
    joint_scan = {"status": "not_registered"}
    joint_result = {"status": "not_registered"}
    rank_plan = None
    rank_result = {"status": "not_registered"}
    try:
        comparison = liquidity.load(timing, comparison_path)
    except ERRORS as error:
        comparison_result = {"status": "unavailable", "detail": str(error)}
    with closing(sqlite3.connect(journal, timeout=15)) as db:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA + funding.SCHEMA + pressure.SCHEMA + book_depth.SCHEMA)
        try:
            expanded_plan = expanded.load(timing, expanded_path)
            if expanded_plan is not None:
                db.executescript(expanded.SCHEMA)
        except (*ERRORS, EOFError) as error:
            expanded_result = {"status": "unavailable", "detail": str(error)}
            expanded_plan = None
        if expanded_plan is not None:
            try:
                loss_veto_plan = expanded.loss_veto.load(expanded_plan["metadata"], loss_veto_path)
                if loss_veto_plan is not None:
                    loss_veto_scan = {"status": "outside_publication_window"}
            except (*ERRORS, EOFError) as error:
                loss_veto_scan = {"status": "unavailable", "detail": str(error)}
            try:
                universe_plan = universe_paper.load(expanded_plan["metadata"], universe_path)
                if universe_plan is not None:
                    db.executescript(universe_paper.SCHEMA)
                    universe_scan = {"status": "outside_publication_window"}
            except (*ERRORS, EOFError) as error:
                universe_plan = None
                universe_result = universe_scan = {"status": "unavailable", "detail": str(error)}
            if universe_plan is not None:
                try:
                    joint_plan = joint_direction.load(universe_plan, joint_direction_path)
                    if joint_plan is not None:
                        joint_direction.setup(db)
                        joint_scan = {"status": "outside_publication_window"}
                except (*ERRORS, EOFError) as error:
                    joint_plan = None
                    joint_result = joint_scan = {"status": "unavailable", "detail": str(error)}
                try:
                    rank_plan = leader_rank.load(universe_plan, leader_rank_path)
                except (*ERRORS, EOFError) as error:
                    rank_result = {"status": "unavailable", "detail": str(error)}
        try:
            btc_plan = btc_payoff.load(timing, btc_path)
            if btc_plan is not None:
                db.executescript(btc_payoff.SCHEMA + btc_adaptive.SCHEMA)
        except ERRORS as error:
            btc_result = {"status": "unavailable", "detail": str(error)}
            btc_plan = None
        try:
            break_even_evidence = breakeven.registered(btc_plan, breakeven_path)
            if break_even_evidence is not None:
                db.executescript(breakeven.SCHEMA)
        except ERRORS as error:
            break_even_result = {"status": "unavailable", "detail": str(error)}
            break_even_evidence = None
        started = now()
        if signal is not None and pd.Timestamp(timing["registered_at_kst"]) < signal <= started < signal + study.ROTATION.ENTRY:
            market_context = None
            coverage_context = None
            try:
                market_context = market_regime(frames, signal - HOUR)
                classified = now()
                if classified < signal + study.ROTATION.ENTRY:
                    coverage_context = market_context
                try:
                    record_market_scan(db, timing["revision"], signal, started, classified, coverage_context, "classified", joint_scan["status"])
                except sqlite3.Error as error:
                    print(f"Calibrated market coverage could not record the classification: {error}", flush=True)
                candidates = {} if break_even_evidence is not None or expanded_plan is not None else None
                choice, contender, status = find_candidate(plan, signal, catalog, frames, paired=comparison is not None,
                                                           candidate_details=candidates, exchange_symbols=exchange_symbols, market_context=market_context)
                if choice is not None:
                    def cached_flow(contract, hour, **options):
                        return read_flow(contract, hour, cached=frames.get(catalog[contract]["coin"]), **options)

                    def read_hours(contract, hour):
                        return cached_flow(contract, hour, hours=btc_payoff.HOURS, min_hours=btc_payoff.MIN_HOURS)

                    status["status"] = publish(db, plan, choice, signal, now, exchange_clock, comparison=comparison, contender=contender)
                    if status["status"] == "sealed_before_fill" and "direction_candidates" in status:
                        try:
                            side_scan = {"status": sides.publish(db, timing, status["direction_candidates"], signal, now, exchange_clock)}
                        except ERRORS as error:
                            side_scan = {"status": "unavailable", "detail": str(error)}
                    if expanded_plan is not None and status["status"] == "sealed_before_fill" and "closed_candidate" in candidates:
                        try:
                            original = db.execute("""SELECT contract,market_regime,sealed_at FROM calibrated_paper_signal
                                                     WHERE revision=? AND signal_at=? AND sealed_at IS NOT NULL""",
                                                  (timing["revision"], signal.isoformat())).fetchone()
                            expanded_choice = expanded.candidate(expanded_plan, candidates["closed_candidate"])
                            if original is None or (expanded_choice.contract, expanded_choice.market_regime) != (original[0], original[1]):
                                expanded_scan = {"status": "different_parent_forecast"}
                            else:
                                root_seal = pd.Timestamp(original["sealed_at"])
                                state = publish(db, expanded_plan, expanded_choice, signal, lambda: max(now(), root_seal), exchange_clock)
                                expanded_scan = {"status": state, "contract": expanded_choice.contract, "direction": expanded_choice.verdict,
                                                 "probability": float(expanded_choice.probability)}
                                if state == "sealed_before_fill":
                                    expanded_scan["direction_pair"] = expanded.direction.seal(db, expanded_plan["metadata"], signal, now, exchange_clock)
                                    if expanded_scan["direction_pair"] == "paired_before_fill":
                                        try:
                                            expanded_scan["adaptive_threshold"] = expanded.adaptive.seal(db, expanded_plan["metadata"], signal, now, exchange_clock)
                                        except (*ERRORS, pd.errors.DatabaseError) as error:
                                            expanded_scan["adaptive_threshold"] = {"status": "unavailable", "detail": str(error)}
                                        if loss_veto_plan is not None:
                                            try:
                                                loss_veto_scan = expanded.loss_veto.publish(db, loss_veto_plan, candidates["closed_candidate"],
                                                                                           signal, now, exchange_clock)
                                            except ERRORS as error:
                                                loss_veto_scan = {"status": "unavailable", "detail": str(error)}
                                        if universe_plan is not None and "closed_book" in candidates:
                                            try:
                                                universe_scan = universe_paper.publish(db, universe_plan, expanded_plan["model"],
                                                                                       candidates["closed_book"], signal, now, exchange_clock,
                                                                                       rank_plan=rank_plan)
                                            except ERRORS as error:
                                                universe_scan = {"status": "unavailable", "detail": str(error)}
                                            if joint_plan is not None and universe_scan["status"] == "sealed_before_fill":
                                                try:
                                                    joint_scan = joint_direction.publish(db, joint_plan, universe_plan, candidates["closed_book"],
                                                                                         signal, now, exchange_clock, cached_flow)
                                                except ERRORS as error:
                                                    joint_scan = {"status": "unavailable", "detail": str(error)}
                        except ERRORS as error:
                            expanded_scan = {"status": "unavailable", "detail": str(error)}
                    if side_scan["status"] == "sealed_before_fill":
                        try:
                            reading = pressure.read_closed(frames, signal)
                            pressure_scan = {"status": pressure.publish(db, timing, signal, reading, now)}
                        except ERRORS as error:
                            pressure_scan = {"status": "unavailable", "detail": str(error)}
                    if btc_plan is not None and status["status"] == "sealed_before_fill":
                        try:
                            btc_scan = btc_payoff.publish(db, btc_plan, choice, signal, now, exchange_clock, read_hours)
                        except ERRORS as error:
                            btc_scan = {"status": "source_unavailable", "detail": str(error)}
                        if btc_scan["status"] == "sealed_before_fill":
                            try:
                                adaptive_scan = btc_adaptive.publish(db, btc_plan, signal, now, exchange_clock)
                            except ERRORS as error:
                                adaptive_scan = {"status": "unavailable", "detail": str(error)}
                    if break_even_evidence is not None and side_scan["status"] == "sealed_before_fill":
                        try:
                            break_even_scan = breakeven.publish(db, btc_plan, break_even_evidence["sha256"], candidates.get("SHORT"), signal,
                                                               now, exchange_clock, read_hours)
                        except ERRORS as error:
                            break_even_scan = {"status": "unavailable", "detail": str(error)}
                    if side_scan["status"] == "sealed_before_fill":
                        try:
                            book_scan = book_depth.publish(db, timing, signal, now, book_quote)
                        except ERRORS as error:
                            book_scan = {"status": "unavailable", "detail": str(error)}
            except ERRORS as error:
                status = {"status": "source_unavailable", "detail": str(error)}
            try:
                record_market_scan(db, timing["revision"], signal, started, now(), coverage_context, status["status"], joint_scan["status"])
            except sqlite3.Error as error:
                print(f"Calibrated market coverage could not record the scan: {error}", flush=True)
        observed = min(now(), exchange_clock())
        cached_quote = cache(quote)
        errors = settle(db, timing["revision"], observed, now, cached_quote)
        baseline = funded_book(db, timing["revision"], observed, exchange_clock)
        if btc_plan is not None:
            try:
                prospective, pairs = btc_payoff.paired_book(db, btc_plan, baseline)
                btc_result = {**btc_payoff.summarize(btc_plan, prospective, pairs, observed), "scan": btc_scan}
            except ERRORS as error:
                btc_result = {"status": "unavailable", "detail": str(error), "scan": btc_scan}
            else:
                try:
                    btc_adaptive.record_outcomes(db, btc_plan["metadata"]["revision"], pairs, max(now(), observed))
                    btc_result["adaptive"] = {**btc_adaptive.summarize(db, btc_plan, pairs, observed), "scan": adaptive_scan}
                except ERRORS as error:
                    btc_result["adaptive"] = {"status": "unavailable", "detail": str(error), "scan": adaptive_scan}
        if comparison is not None:
            try:
                errors.extend(settle(db, comparison["revision"], observed, now, cached_quote))
                alternative = funded_book(db, comparison["revision"], observed, exchange_clock)
                comparison_result = liquidity.summarize(comparison, baseline, alternative)
            except ERRORS as error:
                comparison_result = {"status": "unavailable", "detail": str(error)}
        side_books = {}
        try:
            for side in sides.SIDES:
                trial = sides.revision(timing["revision"], side)
                errors.extend(settle(db, trial, observed, now, cached_quote))
                side_books[side] = funded_book(db, trial, observed, exchange_clock)
            side_result = sides.summarize(side_books, timing, observed, side_scan)
            if break_even_evidence is not None:
                try:
                    break_even_result = breakeven.summarize(db, btc_plan, side_books["SHORT"], observed, break_even_scan)
                    break_even_result["disjoint_archive_passed"] = break_even_evidence["disjoint_archive_passed"]
                except ERRORS as error:
                    break_even_result = {"status": "unavailable", "detail": str(error), "scan": break_even_scan}
        except ERRORS as error:
            side_result = {"status": "unavailable", "detail": str(error), "scan": side_scan}
        try:
            pressure_result = pressure.summarize(db, timing, side_books, observed, pressure_scan)
        except ERRORS as error:
            pressure_result = {"status": "unavailable", "detail": str(error), "scan": pressure_scan}
        try:
            book_result = book_depth.summarize(db, timing, side_books, observed, book_scan)
        except ERRORS as error:
            book_result = {"status": "unavailable", "detail": str(error), "scan": book_scan}
        if expanded_plan is not None:
            @cache
            def ranged_quotes(contract, start, periods, time):
                return expanded_quote(contract, start, periods, time, ranges=True)

            def exit_quotes(contract, start, periods, time, *, ranges=True):
                return ranged_quotes(contract, start, periods, time)

            try:
                expanded_timing = expanded_plan["metadata"]
                expanded_errors = settle(db, expanded_timing["revision"], observed, now, ranged_quotes)
                expanded_book = position_book(db, expanded_timing["revision"])
                expanded_result = {**expanded.review(db, expanded_timing, expanded_book, observed, exchange_clock, exit_quotes,
                                                    now=now, loss_veto_plan=loss_veto_plan),
                                   "scan": expanded_scan, "retryable_pricing_errors": expanded_errors}
                risk = expanded_result["paid_loss_veto"]
                if loss_veto_plan is None and loss_veto_scan["status"] == "unavailable":
                    risk.update(loss_veto_scan)
                risk["scan"] = loss_veto_scan
            except (*ERRORS, AttributeError) as error:
                expanded_result = {"status": "unavailable", "detail": str(error), "scan": expanded_scan}
        if universe_plan is not None:
            universe_books, universe_errors = {}, []
            try:
                for arm in universe_paper.ARMS:
                    revision = universe_paper.revision(universe_plan, arm)
                    universe_errors.extend(settle(db, revision, observed, now, cached_quote))
                    universe_books[arm] = funded_book(db, revision, observed, exchange_clock)
                universe_result = universe_paper.summarize(db, universe_plan, universe_books, observed)
            except (*ERRORS, pd.errors.DatabaseError) as error:
                universe_result = {"status": "unavailable", "detail": str(error)}
            universe_result["retryable_pricing_errors"] = universe_errors
            side_leaders, side_errors = {}, []
            try:
                for side in universe_paper.SIDE_HEADS:
                    revision = universe_paper.side_revision(universe_plan, side)
                    side_errors.extend(settle(db, revision, observed, now, cached_quote))
                    side_leaders[side] = funded_book(db, revision, observed, exchange_clock, both_sides=True)
                direction_result = universe_paper.side_summary(side_leaders, universe_plan, observed)
            except (*ERRORS, pd.errors.DatabaseError) as error:
                direction_result = {"status": "unavailable", "detail": str(error)}
            universe_result["raw_directional_leaders"] = {**direction_result, "retryable_pricing_errors": side_errors}
            if rank_plan is not None:
                rank_books, pricing_errors = {}, []
                try:
                    for side in universe_paper.SIDE_HEADS:
                        revision = leader_rank.revision(rank_plan, side)
                        pricing_errors.extend(settle(db, revision, observed, now, cached_quote))
                        rank_books[side] = funded_book(db, revision, observed, exchange_clock, both_sides=True)
                    rank_result = leader_rank.summarize(rank_plan, side_leaders, rank_books, observed)
                except (*ERRORS, pd.errors.DatabaseError) as error:
                    rank_result = {"status": "unavailable", "detail": str(error)}
                rank_result["retryable_pricing_errors"] = pricing_errors
            universe_result["candidate_rank_comparison"] = rank_result
            if joint_plan is not None:
                try:
                    joint_result = joint_direction.summarize(db, joint_plan, universe_plan, side_leaders, observed, now=now)
                except (*ERRORS, pd.errors.DatabaseError) as error:
                    joint_result = {"status": "unavailable", "detail": str(error)}
                else:
                    if joint_plan.get("admission_recalibration") is not None:
                        from score_entry_binance_candle_return_settlement_audit import raw_direction_settlement_audit, refresh_pairs

                        try:
                            joint_result["paired_settlement_audit"] = refresh_pairs(
                                db, joint_plan["return_scale"], joint_plan["admission_recalibration"],
                                observed, now(), quote=quote, clock=exchange_clock)
                        except ERRORS as error:
                            joint_result["paired_settlement_audit"] = {"status": "unavailable", "detail": str(error)}
                        raw_observer = joint_result.get("raw_price_direction_observer", {})
                        if joint_plan.get("raw_price_direction") is not None and raw_observer.get("status") in ("observing", "awaiting_first_publication"):
                            try:
                                raw_observer["independent_settlement_audit"] = raw_direction_settlement_audit(
                                    db, joint_plan["raw_price_direction"], joint_plan["return_scale"],
                                    joint_plan["admission_recalibration"], observed, now())
                            except ERRORS as error:
                                raw_observer["independent_settlement_audit"] = {"status": "unavailable", "detail": str(error)}
            universe_result["joint_direction_shadow"] = {**joint_result, "scan": joint_scan}
        universe_result = {**universe_result, "scan": universe_scan}
        try:
            joint_revision = joint_plan["metadata"]["revision"] if joint_plan is not None else None
            coverage = market_scan_coverage(db, timing["revision"], joint_revision, observed)
        except (*ERRORS, pd.errors.DatabaseError) as error:
            coverage = {"status": "unavailable", "detail": type(error).__name__}
        result = {**timing, "observed_at_kst": observed.isoformat(), "scan": status, "retryable_pricing_errors": errors,
                  **summarize(baseline, observed), "market_observation_coverage": coverage,
                  "liquidity_comparison": comparison_result, "btc_payoff_comparison": btc_result,
                  "liquid_direction_comparison": side_result, "break_even_comparison": break_even_result,
                  "market_pressure_comparison": pressure_result, "order_book_comparison": book_result,
                  "expanded_exit_paper": expanded_result, "calibrated_universe_paper": universe_result}
    write_json(output, result)
    return result


def registration_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--register-liquidity", action="store_true")
    mode.add_argument("--scan-only", action="store_true")
    for name in ("proposal-cache", "expanded-cache", "funding-cache", "receipts"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    if args.register_liquidity:
        record = liquidity.register(joblib.load(PLAN)["metadata"])
        print("Registered liquidity comparison", record["revision"], record["registered_at_kst"], flush=True)
        return
    if args.scan_only:
        saved = joblib.load(hourly.CACHE)
        signal = saved["frames"]["BTC"].index.max() + HOUR
        catalog, _, _ = hourly.feed.metadata()
        choice, contender, status = find_candidate(joblib.load(PLAN), signal, catalog, saved["frames"], paired=True)
        print(json.dumps({"signal_at": signal.isoformat(), **status, "choice": choice.contract if choice is not None else None,
                          "score": float(choice.probability) if choice is not None else None,
                          "liquidity_choice": contender.contract if contender is not None else None}), flush=True)
        return
    if any(getattr(args, key) is None for key in ("proposal_cache", "expanded_cache", "funding_cache", "receipts")):
        parser.error("registration requires the earlier proposal, funding, and settlement archives")
    plan = register(args)
    detail = plan["metadata"]
    print("Registered", detail["revision"], detail["registered_at_kst"], flush=True)


if __name__ == "__main__":
    registration_cli()
