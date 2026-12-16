"""Journal pre-fill broad Binance forecasts and verify their exact four-hour paper outcomes."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
import sqlite3
from threading import local
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_feed as feed
import score_entry_binance_candle_raw_direction_policy as entry_policy
import score_entry_binance_candle_cross_section_regime_models as regime_models
from score_entry_binance_candle_funding_paper_costs import READY_LAG
from score_entry_binance_funding_payments import MAX_PRIOR_AGE, cashflows, fetch_events
from score_entry_binance_marginal_confirmation_shadow import fetch_closed
from score_entry_context import FEE, SLIP, entry_returns
from score_entry_net_policy_audit import STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


BASE, cross = registration.funded, registration.cross
MARKET = registration.STUDY.PAYOFF.funded
ROOT = registration.cross.OUT.parent
DB = ROOT / "score_entry_binance_candle_cross_section_paper.sqlite"
REPORT = DB.with_suffix(".json")
HOUR, HOLD, DELAY = pd.Timedelta(hours=1), pd.Timedelta(hours=4), pd.Timedelta(minutes=5)
PRICES = [*feed.QUOTES, feed.FLOW_COLUMN]
THREAD = local()
MAX_SETTLEMENTS_PER_POLL = 12
FIELDS = ["contract", "ticker", "verdict", "probability", "price_up_probability", "price_down_probability"]
SCHEMA = """
CREATE TABLE IF NOT EXISTS cross_section_clock (
    revision TEXT NOT NULL, signal_at TEXT NOT NULL, sealed_at TEXT NOT NULL,
    fill_at TEXT NOT NULL, complete_at TEXT NOT NULL, market_regime TEXT NOT NULL,
    contracts_in_rank INTEGER NOT NULL, forecasts TEXT NOT NULL,
    PRIMARY KEY(revision, signal_at),
    CHECK (signal_at <= sealed_at AND sealed_at < fill_at AND fill_at < complete_at)
);
CREATE TABLE IF NOT EXISTS cross_section_receipt (
    revision TEXT NOT NULL, signal_at TEXT NOT NULL, contract TEXT NOT NULL,
    verified_at TEXT NOT NULL, evidence TEXT NOT NULL,
    PRIMARY KEY(revision, signal_at, contract)
);
CREATE TABLE IF NOT EXISTS cross_section_settlement_retry (
    revision TEXT NOT NULL, signal_at TEXT NOT NULL, contract TEXT NOT NULL,
    last_attempt_at TEXT NOT NULL, error TEXT NOT NULL,
    PRIMARY KEY(revision, signal_at, contract)
);
""" + entry_policy.SCHEMA


def liquid_members(catalog, symbols, signal):
    path = feed.history_source / "_subtypes.json"
    kinds = json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}
    oldest_onboard = (signal - 25 * HOUR).tz_localize("Asia/Seoul").value // 1_000_000
    return {item["symbol"]: catalog[item["symbol"]]["coin"] for item in symbols if item["symbol"] in catalog
            and item.get("quoteAsset") == "USDT" and item.get("contractType") == "PERPETUAL" and item.get("status") == "TRADING"
            and int(item.get("onboardDate") or 0) <= oldest_onboard
            and (kinds.get(catalog[item["symbol"]]["coin"]) or ["COIN"])[-1] == "COIN"}


def close_contract(task):
    contract, ticker, warm, end, onboard, deadline = task
    start = end - 29 * HOUR
    span = pd.date_range(start, end, freq="h")
    old = warm.loc[:end].reindex(columns=PRICES) if warm is not None else pd.DataFrame(columns=PRICES, index=pd.DatetimeIndex([]))
    if old.reindex(span).notna().all(axis=None):
        return ticker, old, None
    if deadline is not None and kst_now() >= deadline:
        return ticker, None, "publication_window_closed"
    if ticker in MARKET.breadth.UNIVERSE and len(old):
        start = min(start, max(old.index[-1] + HOUR, end - pd.Timedelta(days=21)))
    if onboard is not None:
        start = max(start, onboard.ceil("h"))
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
    try:
        fresh = feed.fetch_bars(THREAD.session, contract, start, end, with_flow=True)
        common = fresh.index.intersection(old.index)
        match = np.isclose(old.loc[common, feed.QUOTES], fresh.loc[common, feed.QUOTES], rtol=1.e-10, atol=1.e-10).all(axis=1)
        if not match.all():
            raise ValueError("Warm and public closed prices differ")
        refreshed = pd.concat([old.loc[old.index < start], fresh]).sort_index()
        if end not in refreshed.index:
            raise ValueError("Last closed hour is missing")
        return ticker, refreshed, None
    except (KeyError, ValueError, requests.RequestException, RuntimeError) as error:
        return ticker, None, str(error)


def feature_matrix(members, frames, signal):
    end = signal - HOUR
    state = MARKET.market_history(signal, start=signal - 8 * HOUR, frames=frames)
    if signal not in state.index or pd.isna(state.at[signal, "market_state"]) or "BTC" not in frames:
        raise ValueError("Full closed Binance breadth and BTC context must be available before selecting a candidate")
    parts = []
    btc = None
    for contract, ticker in members.items():
        window = frames[ticker].loc[end - 29 * HOUR:end].reindex(pd.date_range(end=end, periods=30, freq="h"))
        valid = window.volume.gt(0.) & window.low.gt(0.) & window.low.le(window[["open", "close"]].min(axis=1))
        valid &= window.high.ge(window[["open", "close"]].max(axis=1))
        window = window.where(valid)
        features = cross.dense.asset_features(window).join(cross.measurements(window))
        previous = features.iloc[[-1]].assign(signal_at=signal, contract=contract, ticker=ticker)
        if ticker == "BTC":
            btc = previous.set_index("signal_at")[["r4", "r24"]].rename(columns={"r4": "btc_r4", "r24": "btc_r24"})
        if previous.typical.iat[0] >= cross.dense.market.MIN_QUOTE:
            parts.append(previous)
    if not parts or btc is None:
        raise ValueError("No liquid closed-candle candidates or BTC context were available")
    rows = cross.dense.market_inputs(pd.concat(parts, ignore_index=True), btc).dropna(subset=cross.dense.FEATURES)
    return cross.design(rows, state)


def candidates(plan, rows):
    raw = cross.offer(plan["raw_models"], rows)
    nominated = pd.concat(raw.values(), ignore_index=True)
    long = nominated.verdict.eq("LONG")
    direction = nominated.price_up_probability.where(long, nominated.price_down_probability)
    anchored = nominated.assign(original_direction=direction, original_hurdle=nominated.probability.div(direction))
    eligible = anchored.loc[anchored.probability.ge(plan["metadata"]["calibration_floor"])]
    scored = BASE.apply_adjustments(plan["funded_adjustment"], eligible, registration.METHOD) if len(eligible) else eligible
    scores = {row.contract: float(row.probability) if row.direction_probability >= .5 else None for row in scored.itertuples()}
    return [{**row, "funded_score": scores.get(row["contract"])} for row in nominated[FIELDS].to_dict("records")]


def rank_universe(plan, signal, catalog, warm, symbols, *, deadline=None):
    members = liquid_members(catalog, symbols, signal)
    if not members:
        raise ValueError("Binance returned no active contracts for the registered broad universe")
    onboard = {item["symbol"]: pd.to_datetime(int(item["onboardDate"]), unit="ms") + pd.Timedelta(hours=9)
               for item in symbols if item.get("onboardDate")}
    tasks = ((contract, ticker, warm.get(ticker), signal - HOUR, onboard.get(contract), deadline) for contract, ticker in members.items())
    with ThreadPoolExecutor(max_workers=12) as pool:
        data = list(pool.map(close_contract, tasks))
    failures = {ticker: issue for ticker, _, issue in data if issue}
    if failures:
        state = {"status": "incomplete_universe", "expected_contracts": len(members), "missing_contracts": len(failures),
                 "errors": dict(list(failures.items())[:6])}
        return None, [], state
    with threadpool_limits(limits=2):
        rated = feature_matrix(members, {ticker: bars for ticker, bars, _ in data}, signal)
        forecasts = candidates(plan, rated)
    return rated, forecasts, {"status": "ranked", "ranked_contracts": len(rated), "available_contracts": len(members)}


def publish(db, plan, source, now, clock, specialist=None):
    signal, catalog, warm, symbols = source
    revision = plan["metadata"]["revision"]
    if signal is None or symbols is None or not pd.Timestamp(plan["metadata"]["registered_at_kst"]) < signal <= now() < signal + DELAY:
        return {"status": "outside_publication_window"}
    if db.execute("SELECT 1 FROM cross_section_clock WHERE revision=? AND signal_at=?", (revision, signal.isoformat())).fetchone():
        return {"status": "already_sealed"}
    rated, forecasts, scan = rank_universe(plan, signal, catalog, warm, symbols, deadline=signal + DELAY)
    if rated is None:
        return scan
    if not forecasts:
        return {"status": "no_liquid_candidate"}
    state = rated.market_regime.iat[0]
    for choice in forecasts:
        score = choice["funded_score"]
        context = f"{revision}/{choice['verdict']}"
        choice["adaptive_entry"] = ({"status": "outside_funded_score_support", "eligible": False} if score is None else
                                    entry_policy.admission(db, context, signal, state, score))
    variants = {revision: forecasts}
    if specialist is not None and pd.Timestamp(specialist["metadata"]["registered_at_kst"]) < signal:
        try:
            shorts = regime_models.paper_shorts(specialist, plan, rated, forecasts)
            if shorts:
                variants[specialist["metadata"]["revision"]] = shorts
        except (KeyError, TypeError, ValueError) as error:
            scan["regime_specialist_error"] = str(error)
    sealed = max(now(), clock())
    if not signal <= sealed < signal + DELAY:
        return {"status": "missed_publication", "ranked_contracts": len(rated)}
    with db:
        db.executemany("INSERT OR IGNORE INTO cross_section_clock VALUES (?,?,?,?,?,?,?,?)", [(
            key, signal.isoformat(), sealed.isoformat(), (signal + DELAY).isoformat(), (signal + DELAY + HOLD).isoformat(),
            state, len(rated), json.dumps(choices, allow_nan=False)) for key, choices in variants.items()])
    return {**scan, "status": "sealed_before_fill", "sealed_at_kst": sealed.isoformat()}


def receipt(row, choice, checked, quote, payments):
    signal, start, end = (pd.Timestamp(row[key]) for key in ("signal_at", "fill_at", "complete_at"))
    contract, direction = choice["contract"], choice["verdict"]
    bars = quote(contract, start, 240, checked)
    entry, exit_price = float(bars.open.iat[0]), float(bars.close.iat[-1])
    if not np.isfinite([entry, exit_price]).all() or min(entry, exit_price) <= 0. or not bars.volume.iloc[[0, -1]].gt(0.).all():
        raise ValueError("The exact entry and exit minutes require traded prices")
    items, events = payments(contract, signal - MAX_PRIOR_AGE, checked)
    _, before = entry_returns(pd.Series([direction]), entry, exit_price)
    info = SimpleNamespace(signal_at=signal, timestamp=start, complete_at=end, contract=contract, verdict=direction, net_pct=float(before.iat[0]))
    funding = cashflows(info, entry, events)
    return {"entry_open": entry, "exit_close": exit_price, "price_change_pct": 100. * (exit_price / entry - 1.),
            "net_before_funding_pct": info.net_pct, **funding,
            "funding_events_sha256": sha256(json.dumps(items, sort_keys=True, allow_nan=False).encode()).hexdigest()}


def settle(db, revision, checked, quote, payments):
    matured = db.execute("SELECT * FROM cross_section_clock WHERE revision=? AND complete_at<=? ORDER BY signal_at",
                         (revision, (checked - READY_LAG).isoformat())).fetchall()
    retried = {tuple(row[:2]): row[2] for row in db.execute(
        "SELECT signal_at,contract,last_attempt_at FROM cross_section_settlement_retry WHERE revision=?", (revision,))}
    pending = []
    for row in matured:
        known = {record[0] for record in db.execute("SELECT contract FROM cross_section_receipt WHERE revision=? AND signal_at=?",
                                                   (revision, row["signal_at"]))}
        for choice in json.loads(row["forecasts"]):
            if choice["contract"] not in known:
                pending.append((row, choice))
    pending.sort(key=lambda item: (retried.get((item[0]["signal_at"], item[1]["contract"]), ""), item[0]["signal_at"], item[1]["contract"]))
    errors = []
    for row, choice in pending[:MAX_SETTLEMENTS_PER_POLL]:
        key = (revision, row["signal_at"], choice["contract"])
        try:
            proof = receipt(row, choice, checked, quote, payments)
        except (KeyError, ValueError, requests.RequestException, RuntimeError) as error:
            errors.append({"contract": choice["contract"], "signal_at": row["signal_at"], "error": str(error)})
            with db:
                db.execute("INSERT INTO cross_section_settlement_retry VALUES (?,?,?,?,?) "
                           "ON CONFLICT(revision,signal_at,contract) DO UPDATE SET last_attempt_at=excluded.last_attempt_at,error=excluded.error",
                           (*key, checked.isoformat(), str(error)))
            continue
        with db:
            db.execute("INSERT OR IGNORE INTO cross_section_receipt VALUES (?,?,?,?,?)", (*key, checked.isoformat(), json.dumps(proof, allow_nan=False)))
            db.execute("DELETE FROM cross_section_settlement_retry WHERE revision=? AND signal_at=? AND contract=?", key)
    return errors


def adaptive_paper(db, revision, clocks, snapshots, exact, observed):
    rules = {}
    for side in cross.SIDES:
        inputs = {state: [] for state in entry_policy.REGIMES}
        for item in clocks:
            state = item["market_regime"]
            if state not in inputs:
                continue
            choice = next((offer for offer in snapshots[item["signal_at"]] if offer["verdict"] == side), None)
            if choice is None:
                continue
            actual = exact.get((item["signal_at"], choice["contract"]))
            funded = actual["all_in_net_pct"] if actual is not None else None
            change = actual["price_change_pct"] if actual is not None else None
            score = choice["funded_score"]
            inputs[state].append({"signal_at": item["signal_at"], "fill_at": item["fill_at"], "complete_at": item["complete_at"],
                                  "probability": score if score is not None else 0., "score_valid": score is not None,
                                  "fixed_score": choice["probability"], "price_sign": int(np.sign(change)) if change is not None else None,
                                  "trial_net": funded, "fixed_net": funded, "verdict": side, "fixed_side": side})
        rules[side] = entry_policy.review(db, f"{revision}/{side}", inputs, observed)

    # One funded candidate per clock, and no second position while the first four-hour position remains open.
    admitted = {"all": [], **{state: [] for state in STATES}}
    available_at = pd.Timestamp.min
    for item in clocks:
        start = pd.Timestamp(item["fill_at"])
        if start < available_at:
            continue
        candidates = [choice for choice in snapshots[item["signal_at"]] if choice.get("adaptive_entry", {}).get("eligible")]
        if not candidates:
            continue
        choice = min(candidates, key=lambda row: (-row["funded_score"], row["contract"]))
        actual = exact.get((item["signal_at"], choice["contract"]))
        net = actual["all_in_net_pct"] if actual is not None else None
        admitted["all"].append(net)
        admitted[item["market_regime"]].append(net)
        available_at = pd.Timestamp(item["complete_at"])
    return {"rules_by_side": rules, "comparison_scope": "Apply each arm's score cutoff before reserving non-overlapping four-hour "
            "positions within each side and regime. Match monthly counts among those positions.",
            "admissions": {state: {"admitted": len(group),
             "funded": observed_target(pd.Series([item for item in group if item is not None], dtype=float))}
             for state, group in admitted.items()}}


def audit(db, meta, observed, *, report_adaptive=True):
    clocks = db.execute("SELECT * FROM cross_section_clock WHERE revision=? AND sealed_at<=? ORDER BY signal_at",
                        (meta["revision"], observed.isoformat())).fetchall()
    exact = {(row["signal_at"], row["contract"]): json.loads(row["evidence"]) for row in db.execute(
        "SELECT * FROM cross_section_receipt WHERE revision=? AND verified_at<=?", (meta["revision"], observed.isoformat()))}
    snapshots = {row["signal_at"]: json.loads(row["forecasts"]) for row in clocks}
    nominations = [offer for offers in snapshots.values() for offer in offers]
    aligned = sum(row["verdict"] == ("LONG" if row["price_up_probability"] >= row["price_down_probability"] else "SHORT")
                  for row in nominations)
    due = {row["signal_at"] for row in clocks if pd.Timestamp(row["complete_at"]) + READY_LAG <= observed}
    unsettled = sum((signal, offer["contract"]) not in exact for signal in due for offer in snapshots[signal])
    sides = {}
    for field in ("probability", "funded_score"):
        directions, entries = [], []
        next_observation, next_entry = pd.Timestamp.min, pd.Timestamp.min
        for item in clocks:
            offered = [row for row in snapshots[item["signal_at"]] if row[field] is not None]
            if not offered:
                continue
            best = min(offered, key=lambda row: (-row[field], row["contract"], row["verdict"]))
            start, end = (pd.Timestamp(item[key]) for key in ("fill_at", "complete_at"))
            evidence = exact.get((item["signal_at"], best["contract"]))
            note = {**best, "signal_at": item["signal_at"], "market_regime": item["market_regime"], "actual": evidence}
            if start >= next_observation:
                directions.append(note)
                next_observation = end
            if best[field] >= TARGET and start >= next_entry:
                entries.append(note)
                next_entry = end
        results = {}
        for state in ("all", *STATES):
            chosen = entries if state == "all" else [row for row in entries if row["market_regime"] == state]
            checked = [row for row in directions if row["actual"] and (state == "all" or row["market_regime"] == state)]
            hits = sum((row["actual"]["price_change_pct"] > 0 and row["verdict"] == "LONG") or
                       (row["actual"]["price_change_pct"] < 0 and row["verdict"] == "SHORT") for row in checked)
            paid = observed_target(pd.Series([row["actual"]["all_in_net_pct"] for row in chosen if row["actual"]], dtype=float))
            results[state] = {"admitted_at_55": len(chosen), "funded_at_55": paid, "disjoint_direction_checks": len(checked),
                              "actual_price_direction_hits": hits}
        sides[field] = {"reserved_nonoverlapping_clocks": len(directions), "by_regime": results, "latest": directions[-1] if directions else None}
    result = {"status": "observing" if clocks else "awaiting_first_publication", "mode": "paper_only", "revision": meta["revision"],
            "registered_at_kst": meta["registered_at_kst"], "published_clocks": len(clocks), "independent_contract_receipts": len(exact),
            "score_floor": TARGET, "hold_minutes": 240, "entry_delay_minutes": 5, "fee_per_side": FEE, "slippage_per_side": SLIP,
            "settlement_coverage": {"clocks_awaiting_settlement_window": len(clocks) - len(due),
                                    "clocks_due": len(due), "due_nominations_without_exact_receipts": unsettled},
            "sealed_score_direction_alignment": {"nominations": len(nominations), "aligned": aligned},
            "latest_forecasts": snapshots[clocks[-1]["signal_at"]] if clocks else [], "by_score": sides}
    if report_adaptive:
        result["adaptive_thresholds"] = adaptive_paper(db, meta["revision"], clocks, snapshots, exact, observed)
    return result


def refresh(source, clock, *, now=kst_now, journal=DB, output=REPORT, quote=fetch_closed, payments=fetch_events,
            model_path=registration.PLAN, specialist_path=regime_models.PAPER_PLAN):
    plan = registration.load(model_path)
    if plan is None:
        return {"status": "not_registered"}
    specialist, specialist_error = None, None
    try:
        if specialist_path is not None:
            specialist = regime_models.load_paper(plan["metadata"]["revision"], specialist_path)
    except (KeyError, TypeError, ValueError, OSError, EOFError) as error:
        specialist_error = str(error)
    journal.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(journal, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        try:
            scan = publish(db, plan, source, now, clock, specialist)
        except (KeyError, ValueError, requests.RequestException, RuntimeError) as error:
            scan = {"status": "unavailable", "error": str(error)}
        observed = min(now(), clock())
        issues = settle(db, plan["metadata"]["revision"], observed, quote, payments)
        result = {**audit(db, plan["metadata"], observed), "observed_at_kst": observed.isoformat(), "scan": scan,
                  "latest_settlement_errors": issues[:8], "settlement_error_count": len(issues)}
        if specialist is not None:
            meta = specialist["metadata"]
            trial_issues = settle(db, meta["revision"], observed, quote, payments)
            result["regime_specialist_paper"] = {**audit(db, meta, observed, report_adaptive=False), "side": "SHORT",
                "parent_revision": meta["parent_revision"], "settlement_error_count": len(trial_issues), "latest_settlement_errors": trial_issues[:4]}
        elif specialist_error is not None:
            result["regime_specialist_paper"] = {"status": "unavailable", "error": specialist_error}
    write_json(output, result)
    return result
