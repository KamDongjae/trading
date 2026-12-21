"""Journal pre-fill broad Binance forecasts and verify their exact four-hour paper outcomes."""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
import sqlite3
from threading import local
from time import sleep
from types import SimpleNamespace

import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_feed as feed
import score_entry_binance_candle_prospective_validation as prospective
import score_entry_binance_candle_raw_direction_policy as entry_policy
import score_entry_binance_candle_raw_short_paper as raw_short_paper
import score_entry_binance_candle_cross_section_regime_models as regime_models
import score_entry_binance_candle_wide_horizon_paper as wide_horizon
import score_entry_binance_candle_wide_vintage_consensus_paper as consensus
from score_entry_binance_candle_funding_paper_costs import READY_LAG
from score_entry_binance_funding_payments import MAX_PRIOR_AGE, cashflows, fetch_events
from score_entry_binance_marginal_confirmation_shadow import fetch_closed
from score_entry_context import FEE, SLIP, entry_returns
from score_entry_net_policy_audit import MIN_CONFIRMATION_MONTHS, STATES, TARGET, kst_now, observed_target, score_win_order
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
MAX_SETTLEMENT_WAIT = pd.Timedelta(minutes=7)
UNTRADED_ENDPOINT = "untraded_endpoint: "
RANK_OBSERVER_RECIPE = "second_raw_contract_same_side_per_regime_4h_v1"
EXTREME_PRICE_RECIPE = "highest_price_probability_same_side_extreme_raw55_4h_v1"
EXTREME_PRICE_KEY = "extreme_price_first_observation"
EXTREME_STATES = ("surge", "crash")
MIN_SCORE_BAND_RECEIPTS = 24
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


class UntradedEndpoint(ValueError):
    """A complete closed price path had no trade in a required fill minute."""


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
    return score_nominations(plan, pd.concat(raw.values(), ignore_index=True))


def score_nominations(plan, nominated):
    long = nominated.verdict.eq("LONG")
    direction = nominated.price_up_probability.where(long, nominated.price_down_probability)
    anchored = nominated.assign(original_direction=direction, original_hurdle=nominated.probability.div(direction))
    eligible = anchored.loc[anchored.probability.ge(plan["metadata"]["calibration_floor"])]
    scored = BASE.apply_adjustments(plan["funded_adjustment"], eligible, registration.METHOD) if len(eligible) else eligible
    scores = {row.contract: (float(row.probability), float(row.direction_probability)) for row in scored.itertuples()
              if row.direction_probability >= .5}
    forecasts = []
    for row in nominated[FIELDS].to_dict("records"):
        score, direction_chance = scores.get(row["contract"], (None, None))
        forecasts.append({**row, "funded_score": score, "funded_direction_probability": direction_chance})
    return forecasts


def rank_observer_revision(parent_revision, recipe=RANK_OBSERVER_RECIPE):
    return sha256(f"{parent_revision}/{recipe}".encode()).hexdigest()[:24]


def ranked_nominations(plan, rated):
    raw = cross.rate_candidates(plan["raw_models"], rated).sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
    depth = raw.groupby(["signal_at", "verdict"]).cumcount()
    primary = pd.concat([raw.loc[depth.eq(0) & raw.verdict.eq(side)] for side in cross.SIDES], ignore_index=True)
    secondary = raw.loc[depth.eq(1)].reset_index(drop=True)
    return score_nominations(plan, primary), score_nominations(plan, secondary)


def rank_universe(plan, signal, catalog, warm, symbols, *, deadline=None, wide_plan=None):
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
        return None, [], [], state
    frames = {ticker: bars for ticker, bars, _ in data}
    with threadpool_limits(limits=2):
        rated = feature_matrix(members, frames, signal)
        forecasts, alternatives = ranked_nominations(plan, rated)
        scan = {"status": "ranked", "ranked_contracts": len(rated), "available_contracts": len(members)}
        if wide_plan is not None and forecasts and wide_horizon.due(wide_plan, signal):
            if deadline is None or kst_now() < deadline:
                try:
                    choice, trial = wide_horizon.nominated_forecast(wide_plan, forecasts, frames, signal, rated.market_regime.iat[0])
                    choice[wide_horizon.TRIAL_KEY] = trial
                    scan[wide_horizon.KEY] = "candidate_scored"
                    if consensus.TRIAL_KEY in trial:
                        scan[consensus.KEY] = "candidate_scored"
                    elif issue := trial.get("vintage_consensus_error"):
                        scan[consensus.KEY] = "scoring_error"
                        scan[f"{consensus.KEY}_error"] = issue
                except (KeyError, TypeError, ValueError, OSError) as error:
                    scan[wide_horizon.KEY] = "scoring_error"
                    scan[f"{wide_horizon.KEY}_error"] = str(error)
            else:
                scan[wide_horizon.KEY] = "publication_window_closed"
    return rated, forecasts, alternatives, scan


def extreme_price_alternative(plan, rated, forecasts):
    fixed = min(forecasts, key=lambda row: (-row["probability"], row["contract"]))
    if fixed["probability"] < TARGET:
        return []
    with threadpool_limits(limits=2):
        universe = cross.rate_candidates(plan["raw_models"], rated)
    same_side = universe.loc[universe.verdict.eq(fixed["verdict"])]
    strongest = cross.strongest_price_direction(same_side, TARGET)
    return score_nominations(plan, strongest.loc[strongest.contract.ne(fixed["contract"])])


def reserve_observation(db, variants, revision, state, signal, alternatives, *, empty_status):
    if not alternatives:
        return empty_status
    recent = db.execute("SELECT MAX(complete_at) FROM cross_section_clock WHERE revision=? AND market_regime=? AND signal_at<?",
                        (revision, state, signal.isoformat())).fetchone()[0]
    if recent is not None and pd.Timestamp(recent) > signal + DELAY:
        return "regime_observation_still_open"
    variants[revision] = [{**choice, "adaptive_entry": {"status": "observational_only", "eligible": False}}
                          for choice in alternatives]
    return "candidate_scored"


def publish(db, plan, source, now, clock, specialist=None, move_size_plan=None, break_even_plan=None,
            expanded_training_plan=None, funded_outcome_plan=None, wide_plan=None):
    signal, catalog, warm, symbols = source
    revision = plan["metadata"]["revision"]
    if signal is None or symbols is None or not pd.Timestamp(plan["metadata"]["registered_at_kst"]) < signal <= now() < signal + DELAY:
        return {"status": "outside_publication_window"}
    if db.execute("SELECT 1 FROM cross_section_clock WHERE revision=? AND signal_at=?", (revision, signal.isoformat())).fetchone():
        return {"status": "already_sealed"}
    wide_options = {"wide_plan": wide_plan} if wide_plan is not None else {}
    rated, forecasts, alternatives, scan = rank_universe(plan, signal, catalog, warm, symbols, deadline=signal + DELAY, **wide_options)
    if rated is None:
        return scan
    if not forecasts:
        return {"status": "no_liquid_candidate"}
    state = rated.market_regime.iat[0]
    variants = {revision: forecasts}
    if wide_plan is not None:
        for choice in forecasts:
            if entry := choice.get(wide_horizon.TRIAL_KEY):
                trial = entry["trial"]
                context = wide_horizon.policy_revision(wide_plan["metadata"], trial["verdict"])
                entry["paper_entry"] = entry_policy.admission(db, context, signal, state, trial["score"])
                if (pair := entry.get(consensus.TRIAL_KEY)) and (agreement := pair["trial"]):
                    context = consensus.policy_revision(wide_plan["consensus"]["metadata"], agreement["verdict"])
                    pair["paper_entry"] = entry_policy.admission(db, context, signal, state, agreement["score"])
    if move_size_plan is not None:
        import score_entry_binance_candle_move_size_paper as move_size

        try:
            comparison = move_size.rate(db, move_size_plan, rated, forecasts, signal, state)
            for choice in forecasts:
                if choice["contract"] in comparison:
                    choice[move_size.KEY] = comparison[choice["contract"]]
            scan["move_size_trial_candidates"] = len(comparison)
        except (KeyError, TypeError, ValueError) as error:
            scan["move_size_trial_error"] = str(error)
    if break_even_plan is not None:
        import score_entry_binance_candle_break_even_paper as break_even

        try:
            fetch = fetch_events if now() < signal + DELAY - pd.Timedelta(minutes=1) else None
            comparisons, issues = break_even.observe(db, break_even_plan, rated, forecasts, signal, state,
                                                      expanded=expanded_training_plan, funded_outcome=funded_outcome_plan, fetch=fetch)
            for key, comparison in comparisons.items():
                for choice in forecasts:
                    if choice["contract"] in comparison:
                        choice[key] = comparison[choice["contract"]]
                scan[f"{key}_candidates"] = len(comparison)
            scan.setdefault("break_even_trial_candidates", 0)
            scan.update({f"{key}_error": error for key, error in issues.items()})
        except (KeyError, TypeError, ValueError, sqlite3.Error) as error:
            scan["break_even_trial_error"] = str(error)
    if specialist is not None and pd.Timestamp(specialist["metadata"]["registered_at_kst"]) < signal:
        try:
            shorts = regime_models.paper_shorts(specialist, plan, rated, forecasts)
            if shorts:
                variants[specialist["metadata"]["revision"]] = shorts
            scan["regime_specialist_status"] = "candidate_scored" if shorts else "no_supported_short_nominee"
        except (KeyError, TypeError, ValueError) as error:
            scan["regime_specialist_status"] = "scoring_error"
            scan["regime_specialist_error"] = str(error)
    for key, choices in variants.items():
        for choice in choices:
            score = choice["funded_score"]
            context = f"{key}/{choice['verdict']}"
            choice["adaptive_entry"] = ({"status": "outside_funded_score_support", "eligible": False} if score is None else
                                        entry_policy.admission(db, context, signal, state, score))
    scan["contract_rank_observation"] = reserve_observation(db, variants, rank_observer_revision(revision), state, signal,
                                                            alternatives, empty_status="no_second_contract")
    if state in EXTREME_STATES:
        try:
            scan[EXTREME_PRICE_KEY] = reserve_observation(db, variants, rank_observer_revision(revision, EXTREME_PRICE_RECIPE),
                state, signal, extreme_price_alternative(plan, rated, forecasts), empty_status="no_different_eligible_contract")
        except (KeyError, TypeError, ValueError) as error:
            scan[EXTREME_PRICE_KEY] = "scoring_error"
            scan[f"{EXTREME_PRICE_KEY}_error"] = str(error)
    sealed = max(now(), clock())
    if not signal <= sealed < signal + DELAY:
        return {**scan, "status": "missed_publication"}
    with db:
        db.executemany("INSERT OR IGNORE INTO cross_section_clock VALUES (?,?,?,?,?,?,?,?)", [(
            key, signal.isoformat(), sealed.isoformat(), (signal + DELAY).isoformat(), (signal + DELAY + HOLD).isoformat(),
            state, len(rated), json.dumps(choices, allow_nan=False)) for key, choices in variants.items()])
    if scan.get("regime_specialist_status") == "candidate_scored":
        scan["regime_specialist_status"] = "sealed_before_fill"
    if scan["contract_rank_observation"] == "candidate_scored":
        scan["contract_rank_observation"] = "sealed_before_fill"
    if scan.get(EXTREME_PRICE_KEY) == "candidate_scored":
        scan[EXTREME_PRICE_KEY] = "sealed_before_fill"
    if scan.get(wide_horizon.KEY) == "candidate_scored":
        scan[wide_horizon.KEY] = "sealed_before_fill"
    if scan.get(consensus.KEY) == "candidate_scored":
        scan[consensus.KEY] = "sealed_before_fill"
    return {**scan, "status": "sealed_before_fill", "sealed_at_kst": sealed.isoformat()}


def receipt(row, choice, checked, quote, payments):
    signal, start, end = (pd.Timestamp(row[key]) for key in ("signal_at", "fill_at", "complete_at"))
    contract, direction = choice["contract"], choice["verdict"]
    bars = quote(contract, start, 240, checked)
    entry, exit_price = float(bars.open.iat[0]), float(bars.close.iat[-1])
    endpoint_volume = bars.volume.iloc[[0, -1]].to_numpy()
    if not np.isfinite([entry, exit_price, *endpoint_volume]).all() or min(entry, exit_price) <= 0. or (endpoint_volume < 0.).any():
        raise ValueError("The exact entry and exit minutes require traded prices")
    if (endpoint_volume == 0.).any():
        absent = [name for name, value in zip(("entry", "exit"), endpoint_volume, strict=True) if value == 0.]
        raise UntradedEndpoint(f"{UNTRADED_ENDPOINT}{' and '.join(absent)} minute had zero volume")
    items, events = payments(contract, signal - MAX_PRIOR_AGE, checked)
    def settled(side):
        _, before = entry_returns(pd.Series([side]), entry, exit_price)
        info = SimpleNamespace(signal_at=signal, timestamp=start, complete_at=end, contract=contract,
                               verdict=side, net_pct=float(before.iat[0]))
        return {"net_before_funding_pct": info.net_pct, **cashflows(info, entry, events)}

    funding = settled(direction)
    alternate = {}
    if any(key in choice for key in ("move_size_trial", "break_even_trial", "expanded_training_trial", "funded_outcome_trial",
                                     wide_horizon.TRIAL_KEY)):
        opposite = "LONG" if direction == "SHORT" else "SHORT"
        alternate = {"net_by_side": {direction: funding["all_in_net_pct"], opposite: settled(opposite)["all_in_net_pct"]}}
    held = events.loc[(events.index > start) & (events.index < end)].sort_index()
    held_payments = [(stamp.isoformat(), float(event.rate), float(event.mark)) for stamp, event in held.iterrows()]
    return {"entry_open": entry, "exit_close": exit_price, "price_change_pct": 100. * (exit_price / entry - 1.),
            **funding, **alternate,
            "position_funding_sha256": sha256(json.dumps(held_payments, allow_nan=False).encode()).hexdigest(),
            "funding_events_sha256": sha256(json.dumps(items, sort_keys=True, allow_nan=False).encode()).hexdigest()}


def settle(db, revision, checked, quote, payments):
    matured = db.execute("SELECT * FROM cross_section_clock WHERE revision=? AND complete_at<=? ORDER BY signal_at",
                         (revision, (checked - READY_LAG).isoformat())).fetchall()
    retried = {tuple(row[:2]): (row[2], row[3]) for row in db.execute(
        "SELECT signal_at,contract,last_attempt_at,error FROM cross_section_settlement_retry WHERE revision=?", (revision,))}
    pending = []
    for row in matured:
        known = {record[0] for record in db.execute("SELECT contract FROM cross_section_receipt WHERE revision=? AND signal_at=?",
                                                   (revision, row["signal_at"]))}
        for choice in json.loads(row["forecasts"]):
            previous = retried.get((row["signal_at"], choice["contract"]), ("", ""))
            if choice["contract"] not in known and not previous[1].startswith(UNTRADED_ENDPOINT):
                pending.append((row, choice))
    pending.sort(key=lambda item: (retried.get((item[0]["signal_at"], item[1]["contract"]), ("", ""))[0], item[0]["signal_at"], item[1]["contract"]))
    errors = []
    for row, choice in pending[:MAX_SETTLEMENTS_PER_POLL]:
        key = (revision, row["signal_at"], choice["contract"])
        try:
            proof = receipt(row, choice, checked, quote, payments)
        except (KeyError, ValueError, requests.RequestException, RuntimeError) as error:
            if not isinstance(error, UntradedEndpoint):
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


def adaptive_readiness(rows, observed, calibration_floor):
    with_score = [row for row in rows if row["score_valid"]]
    reserved = entry_policy.disjoint_entries([row for row in with_score if row["probability"] >= TARGET])
    due = [row for row in reserved if pd.Timestamp(row["complete_at"]) + READY_LAG <= observed]
    settled = [row for row in due if row["trial_net"] is not None and row["price_sign"] is not None]
    raw_scores = [row["fixed_score"] for row in rows if row["fixed_score"] is not None]
    return {"published_nominations": len(rows), "highest_raw_score": max(raw_scores, default=None),
            "at_raw_calibration_floor": sum(score >= calibration_floor for score in raw_scores), "with_funded_score": len(with_score),
            "at_55_nonoverlapping": len(reserved), "at_55_awaiting_maturity": len(reserved) - len(due),
            "at_55_missing_receipts": len(due) - len(settled), "at_55_exact_settlements": len(settled),
            "at_55_settled_months": len({row["signal_at"][:7] for row in settled})}


def adaptive_paper(db, revision, clocks, snapshots, exact, observed, *, calibration_floor):
    rules, readiness = {}, {}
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
        readiness[side] = {state: adaptive_readiness(rows, observed, calibration_floor) for state, rows in inputs.items()}
    return {"rules_by_side": rules, "comparison_scope": "Apply each arm's score cutoff before reserving non-overlapping four-hour "
            "positions within each side and regime. Match monthly counts among those positions.",
            "current_evidence": {"as_of_kst": observed.isoformat(), "raw_calibration_floor": calibration_floor,
                                 "funded_entry_floor": TARGET, "minimum_positions": entry_policy.MIN_CALIBRATION,
                                 "minimum_months": entry_policy.MIN_CONFIRMATION_MONTHS, "by_side": readiness},
            "admissions": adaptive_admissions(clocks, snapshots, exact)}


def adaptive_admissions(clocks, snapshots, exact):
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
    return {state: {"admitted": len(group), "funded": observed_target(pd.Series([item for item in group if item is not None], dtype=float))}
            for state, group in admitted.items()}


def read_book(db, revision, observed):
    clocks = db.execute("SELECT * FROM cross_section_clock WHERE revision=? AND sealed_at<=? ORDER BY signal_at",
                        (revision, observed.isoformat())).fetchall()
    exact = {(row["signal_at"], row["contract"]): json.loads(row["evidence"]) for row in db.execute(
        "SELECT * FROM cross_section_receipt WHERE revision=? AND verified_at<=?", (revision, observed.isoformat()))}
    snapshots = {row["signal_at"]: json.loads(row["forecasts"]) for row in clocks}
    return clocks, snapshots, exact


def same_contract_outcome(row, fixed, trial, fixed_actual, trial_actual, observed):
    if fixed_actual is None or trial_actual is None:
        status = "awaiting_four_hours" if pd.Timestamp(row["complete_at"]) + READY_LAG > observed else "missing_receipt"
    else:
        hash_key = ("position_funding_sha256" if "position_funding_sha256" in fixed_actual and "position_funding_sha256" in trial_actual
                    else "funding_events_sha256")
        shared = ("entry_open", "exit_close", "price_change_pct", hash_key)
        status = "verified" if all(key in fixed_actual and fixed_actual[key] == trial_actual.get(key) for key in shared) else "receipt_mismatch"
    note = {key: row[key] for key in ("signal_at", "fill_at", "complete_at", "market_regime")}
    note.update(status=status, contract=trial["contract"], changed_direction=fixed["verdict"] != trial["verdict"])
    for label, choice, actual in (("fixed", fixed, fixed_actual), ("trial", trial, trial_actual)):
        note[label] = {key: choice[key] for key in ("verdict", "funded_score")}
        if status == "verified":
            sign = 1 if choice["verdict"] == "LONG" else -1
            note[label].update(price_hit=sign * actual["price_change_pct"] > 0., net_pct=actual["all_in_net_pct"])
    if status == "verified":
        note["price_change_pct"] = trial_actual["price_change_pct"]
    return note


def specialist_comparison(db, meta, parent_book, trial_book, observed):
    fixed_clocks, fixed_forecasts, fixed_receipts = parent_book
    trial_clocks, trial_forecasts, trial_receipts = trial_book
    joined = {row["signal_at"]: row for row in trial_clocks}
    same_contract, choices, invalid = [], [], 0
    for row in fixed_clocks:
        signal = row["signal_at"]
        if signal <= meta["registered_at_kst"]:
            continue
        recorded = joined.pop(signal, None)
        old = fixed_forecasts[signal]
        trial = next(iter(trial_forecasts.get(signal, ())), None)
        mismatch = None
        price_sign, fixed_side = None, "SHORT"
        if recorded is not None:
            fields = ("sealed_at", "fill_at", "complete_at", "market_regime")
            fixed = next((choice for choice in old if trial is not None and choice["contract"] == trial["contract"]), None)
            if (fixed is None or not all(row[key] == recorded[key] for key in fields)
                    or trial["verdict"] != "SHORT" or trial.get("incumbent_verdict") != fixed["verdict"]):
                invalid += 1
                continue
            key = (signal, trial["contract"])
            pair = same_contract_outcome(row, fixed, trial, fixed_receipts.get(key), trial_receipts.get(key), observed)
            same_contract.append(pair)
            if pair["status"] == "receipt_mismatch":
                mismatch = key
            elif pair["status"] == "verified":
                price_sign, fixed_side = int(np.sign(pair["price_change_pct"])), fixed["verdict"]
        fixed_short = next((choice for choice in old if choice["verdict"] == "SHORT"), None)
        comparison = {key: row[key] for key in ("signal_at", "fill_at", "complete_at", "market_regime")}
        comparison.update(price_sign=price_sign, fixed_side=fixed_side, verdict="SHORT")
        for arm, field, choice, receipts in (("fixed", "fixed_score", fixed_short, fixed_receipts), ("trial", "probability", trial, trial_receipts)):
            key = (signal, choice["contract"]) if choice is not None else None
            actual = receipts.get(key) if key != mismatch else None
            comparison[field] = choice["funded_score"] if choice is not None else None
            comparison[f"{arm}_net"] = actual["all_in_net_pct"] if actual is not None else None
        comparison["score_valid"] = comparison["probability"] is not None
        comparison["probability"] = comparison["probability"] if comparison["score_valid"] else 0.
        if price_sign is None:
            comparison["trial_net"] = None
        choices.append(comparison)
    comparisons = {}
    for state in ("all", *entry_policy.REGIMES):
        pairs = same_contract if state == "all" else [row for row in same_contract if row["market_regime"] == state]
        clocks = choices if state == "all" else [row for row in choices if row["market_regime"] == state]
        mature = [row for row in clocks if pd.Timestamp(row["complete_at"]) + READY_LAG <= observed]
        reserved = entry_policy.disjoint_entries(pairs)
        settled = [row for row in reserved if row["status"] == "verified"]
        outcomes = {arm: {"price_direction_hits": sum(row[arm]["price_hit"] for row in settled),
                           "funded": observed_target(pd.Series([row[arm]["net_pct"] for row in settled], dtype=float))}
                    for arm in ("fixed", "trial")}
        comparisons[state] = {"published_clocks": len(clocks), "clocks_awaiting_four_hours": len(clocks) - len(mature),
                 "same_contract": {"published_pairs": len(pairs), "reserved_nonoverlapping_pairs": len(reserved),
                     "pairs_settled": len(settled), "settled_direction_changes": sum(row["changed_direction"] for row in settled), **outcomes},
                 "both_at_55_same_count": entry_policy.matched_trade_outcomes(mature)}
    training = {state: [row for row in choices if row["market_regime"] == state] for state in entry_policy.REGIMES}
    rules = entry_policy.review(db, f"{meta['revision']}/SHORT", training, observed)
    adaptive = {"rules_by_side": {"SHORT": rules}, "admissions": adaptive_admissions(trial_clocks, trial_forecasts, trial_receipts)}
    evidence = {"by_regime": comparisons, "invalid_clock_pairs": invalid + len(joined),
            "latest_same_contract": same_contract[-1] if same_contract else None,
            "same_contract_receipt_mismatches": sum(row["status"] == "receipt_mismatch" for row in same_contract),
            "scope": "Use pre-fill forecasts after registration. The same-contract audit requires both receipts. "
                     "The two short rankings use the 55-point cutoff and match monthly counts among non-overlapping four-hour positions."}
    return evidence, adaptive


def price_direction_verification(clocks, snapshots, exact, due, untraded=()):
    """Check every paper nomination against independently settled prices."""
    labels = ("correct", "opposite", "flat", "awaiting_four_hours", "missing_receipt", "untraded_endpoint")
    paid_labels = ("wins", "losses_or_break_even", "correct_direction_losses_or_break_even",
                   "opposite_direction_losses_or_break_even", "correct_direction_lost_after_funding")
    totals = Counter(dict.fromkeys(labels, 0))
    paid = Counter(dict.fromkeys(paid_labels, 0))
    by_regime = {}
    recent_opposite = deque(maxlen=5)
    for item in clocks:
        signal = item["signal_at"]
        for row in snapshots[signal]:
            side = row["verdict"]
            actual = exact.get((signal, row["contract"]))
            if signal not in due:
                result = "awaiting_four_hours"
            elif actual is None:
                result = "untraded_endpoint" if (signal, row["contract"]) in untraded else "missing_receipt"
            else:
                change = actual["price_change_pct"]
                correct = (side == "LONG" and change > 0.) or (side == "SHORT" and change < 0.)
                result = "flat" if change == 0. else "correct" if correct else "opposite"
                won = actual["all_in_net_pct"] > 0.
                paid["wins" if won else "losses_or_break_even"] += 1
                if not won and result != "flat":
                    paid[f"{result}_direction_losses_or_break_even"] += 1
                    if correct and actual["net_before_funding_pct"] > 0.:
                        paid["correct_direction_lost_after_funding"] += 1
                if result == "opposite":
                    recent_opposite.append({"signal_at": signal, "contract": row["contract"], "verdict": side,
                        "market_regime": item["market_regime"], "price_up_probability": row["price_up_probability"],
                        "price_down_probability": row["price_down_probability"], "raw_score": row["probability"],
                        "funded_score": row["funded_score"], "price_change_pct": change,
                        "all_in_net_pct": actual["all_in_net_pct"]})
            totals[result] += 1
            group = by_regime.setdefault(item["market_regime"], {}).setdefault(side, Counter())
            group[result] += 1
    settled = totals["correct"] + totals["opposite"] + totals["flat"]
    return {"scope": "Every sealed nomination, including below-entry candidates and overlapping four-hour windows.",
            "basis": "The signal side compared with the actual price change from the paper fill to the four-hour exit.",
            "settled": settled, "accuracy_pct": 100. * totals["correct"] / settled if settled else None, "outcomes": dict(totals),
            "after_costs_and_funding": dict(paid),
            "by_regime_and_side": {state: {side: {label: counts[label] for label in labels} for side, counts in groups.items()}
                                   for state, groups in by_regime.items()},
            "latest_opposite": list(recent_opposite)}


def fixed_score_by_context(clocks, snapshots, exact, due, field):
    """Reserve each regime and side's fixed-cut entries before looking up outcomes."""
    candidates = {}
    for item in clocks:
        signal = item["signal_at"]
        offered = sorted((row for row in snapshots[signal] if row[field] is not None and row[field] >= TARGET),
                         key=lambda row: (-row[field], row["contract"]))
        leaders = {}
        for row in offered:
            leaders.setdefault(row["verdict"], row)
        for side, row in leaders.items():
            scope = candidates.setdefault(item["market_regime"], {}).setdefault(side, [])
            scope.append({"signal_at": signal, "fill_at": item["fill_at"], "complete_at": item["complete_at"],
                          "contract": row["contract"]})
    results = {}
    for state, sides in candidates.items():
        for side, offers in sides.items():
            reserved = entry_policy.disjoint_entries(offers)
            receipts = [exact.get((row["signal_at"], row["contract"])) for row in reserved if row["signal_at"] in due]
            settled = [row for row in receipts if row is not None]
            funds = observed_target(pd.Series([row["all_in_net_pct"] for row in settled], dtype=float))
            direction = 1 if side == "LONG" else -1
            results.setdefault(state, {})[side] = {"reserved": len(reserved), "awaiting_four_hours": len(reserved) - len(receipts),
                "missing_receipts": len(receipts) - len(settled), "funded": funds,
                "performance_gate": entry_policy.funded_performance_gate(funds),
                "price_direction_hits": sum(direction * row["price_change_pct"] > 0. for row in settled)}
    return {"scope": "Independent paper portfolios per regime and side; positions can overlap across portfolios.",
            "by_regime_and_side": results}


def score_band_order(sample):
    bands = {str(band): observed_target(rows.net_pct) for band, rows in sample.groupby("band")}
    supported = [band for band, result in bands.items() if result["n"] >= MIN_SCORE_BAND_RECEIPTS]
    inversions = []
    for lower, higher in zip(supported, supported[1:]):
        win_delta = bands[higher]["win_pct"] - bands[lower]["win_pct"]
        net_delta = bands[higher]["mean_net_pct"] - bands[lower]["mean_net_pct"]
        if win_delta < 0. or net_delta < 0.:
            inversions.append({"lower_band": int(lower), "higher_band": int(higher),
                               "win_rate_delta_pp": win_delta, "mean_net_delta_pp": net_delta})
    return bands, supported, inversions


def within_side_score_order(clocks, snapshots, exact, due, field):
    """Measure whether larger scores rank funded outcomes within each regime and side."""
    candidates = {(state, side): [] for state in entry_policy.REGIMES for side in cross.SIDES}
    for clock in clocks:
        signal, state = clock["signal_at"], clock["market_regime"]
        if state not in entry_policy.REGIMES:
            continue
        leaders = {}
        offered = (row for row in snapshots[signal] if row[field] is not None
                   and np.isfinite(row[field]) and 0. <= row[field] <= 1.)
        for row in sorted(offered, key=lambda item: (-item[field], item["contract"])):
            leaders.setdefault(row["verdict"], row)
        for side, row in leaders.items():
            candidates[state, side].append({**clock, "contract": row["contract"], "score": row[field]})
    results = {}
    for (state, side), offers in candidates.items():
        # Reserve the clocks before checking maturity and receipts, so a failed settlement cannot backfill a winner.
        reserved = entry_policy.disjoint_entries(offers)
        due_rows = [row for row in reserved if row["signal_at"] in due]
        paid = []
        for row in due_rows:
            receipt = exact.get((row["signal_at"], row["contract"]))
            if receipt is not None and np.isfinite(receipt["all_in_net_pct"]):
                paid.append((row["signal_at"][:7], row["score"], receipt["all_in_net_pct"]))
        sample = pd.DataFrame(paid, columns=["month", "score", "net_pct"])
        sample["band"] = (sample.score.astype(float).mul(100).clip(upper=99.999) // 10).astype(int) * 10
        bands, supported, inversions = score_band_order(sample)
        order = score_win_order(sample, "score", ("month",))
        omitted = {}
        status = "insufficient_data"
        if len(supported) >= 2 and sample.month.nunique() >= MIN_CONFIRMATION_MONTHS and len(paid) == len(due_rows):
            if inversions:
                status = "inverted"
            else:
                for month in sorted(sample.month.unique()):
                    remaining = sample.loc[sample.month.ne(month)]
                    _, remaining_bands, remaining_inversions = score_band_order(remaining)
                    omitted[month] = {"supported_bands": remaining_bands, "inversions": remaining_inversions,
                                      "ranking": score_win_order(remaining, "score", ("month",))}
                checks = [{"supported_bands": supported, "inversions": [], "ranking": order}, *omitted.values()]
                status = "supported" if all(len(check["supported_bands"]) >= 2 and not check["inversions"]
                    and (check["ranking"]["winning_score_higher_pct"] or 0.) > 50. for check in checks) else "unconfirmed"
        results.setdefault(state, {})[side] = {"status": status, "reserved": len(reserved), "settled": len(paid),
            "awaiting_four_hours": len(reserved) - len(due_rows), "missing_receipts": len(due_rows) - len(paid),
            "months": int(sample.month.nunique()), "bands": bands, "supported_bands": [int(b) for b in supported],
            "observed_inversions": inversions, "win_loss_order_within_month": order, "without_each_month": omitted}
    return {"minimum_4h_receipts_per_band": MIN_SCORE_BAND_RECEIPTS, "minimum_months": MIN_CONFIRMATION_MONTHS,
            "basis": "Nonoverlapping sealed paper offers with exact fee, slippage and funding outcomes per regime and side.",
            "by_regime_and_side": results}


def contract_rank_audit(parent_revision, primary_book, secondary_book, observed, *, recipe=RANK_OBSERVER_RECIPE):
    parent_clocks, parent_forecasts, parent_receipts = primary_book
    clocks, forecasts, receipts = secondary_book
    by_clock = {row["signal_at"]: row for row in parent_clocks}
    contexts = {state: {side: {"published_pairs": 0, "awaiting_four_hours": 0, "due_without_both_receipts": 0,
                               "traded": [], "both_at_funded_55": []} for side in cross.SIDES} for state in entry_policy.REGIMES}
    price_first = recipe == EXTREME_PRICE_RECIPE
    bad = 0
    for clock in clocks:
        signal, state = clock["signal_at"], clock["market_regime"]
        old = by_clock.get(signal)
        matching = ("sealed_at", "fill_at", "complete_at", "market_regime")
        if (state not in contexts or (price_first and state not in EXTREME_STATES)
                or old is None or any(clock[key] != old[key] for key in matching)):
            bad += 1
            continue
        for alternate in forecasts[signal]:
            side = alternate["verdict"]
            if side not in contexts[state]:
                bad += 1
                continue
            fixed = next((row for row in parent_forecasts[signal] if row["verdict"] == side), None)
            if (fixed is None or fixed["contract"] == alternate["contract"] or fixed["probability"] < alternate["probability"]
                    or ("LONG" if alternate["price_up_probability"] >= alternate["price_down_probability"] else "SHORT") != side
                    or alternate.get("adaptive_entry") != {"status": "observational_only", "eligible": False}):
                bad += 1
                continue
            if price_first:
                price = "price_up_probability" if side == "LONG" else "price_down_probability"
                if (alternate["probability"] < TARGET or alternate[price] <= fixed[price]
                        or fixed != min(parent_forecasts[signal], key=lambda row: (-row["probability"], row["contract"]))):
                    bad += 1
                    continue
            cell = contexts[state][side]
            cell["published_pairs"] += 1
            if pd.Timestamp(clock["complete_at"]) + READY_LAG > observed:
                cell["awaiting_four_hours"] += 1
                continue
            left = parent_receipts.get((signal, fixed["contract"]))
            right = receipts.get((signal, alternate["contract"]))
            if left is None or right is None:
                cell["due_without_both_receipts"] += 1
                continue
            pair = (left, right)
            cell["traded"].append(pair)
            if all(row["funded_score"] is not None and row["funded_score"] >= TARGET for row in (fixed, alternate)):
                cell["both_at_funded_55"].append(pair)

    def summarize(pairs, side):
        direction = 1. if side == "LONG" else -1.
        return {name: {"actual_price_hits": sum(direction * item["price_change_pct"] > 0. for item in outcomes),
                       "funded": observed_target(pd.Series([item["all_in_net_pct"] for item in outcomes], dtype=float))}
                for name, outcomes in zip(("top_rank", "price_first" if price_first else "second_rank"),
                                          zip(*pairs, strict=True) if pairs else ((), ()), strict=True)}

    by_context = {state: {side: {**{key: value for key, value in cell.items() if isinstance(value, int)},
                                 "all_exact": summarize(cell["traded"], side),
                                 "both_at_funded_55": summarize(cell["both_at_funded_55"], side)} for side, cell in arms.items()}
                  for state, arms in contexts.items()}
    observed_hours = pd.DatetimeIndex([pd.Timestamp(row["signal_at"]) for row in parent_clocks]).sort_values()
    expected = len(pd.date_range(observed_hours[0], observed_hours[-1], freq="h")) if len(observed_hours) else 0
    return {"status": "observing" if clocks else "awaiting_first_publication", "mode": "paper_only", "observational_only": True,
            "parent_revision": parent_revision, "revision": rank_observer_revision(parent_revision, recipe), "recipe": recipe,
            "primary_elapsed_clock_slots": expected, "primary_published_clock_slots": len(parent_clocks),
            "primary_clocks_by_regime": {state: sum(row["market_regime"] == state for row in parent_clocks) for state in entry_policy.REGIMES},
            "secondary_published_clocks": len(clocks), "invalid_pairs": bad, "by_regime_and_side": by_context}


def audit(db, meta, observed, *, report_adaptive=True, book=None):
    clocks, snapshots, exact = read_book(db, meta["revision"], observed) if book is None else book
    nominations = [offer for offers in snapshots.values() for offer in offers]
    aligned = sum(row["verdict"] == ("LONG" if row["price_up_probability"] >= row["price_down_probability"] else "SHORT")
                  for row in nominations)
    due = {row["signal_at"] for row in clocks if pd.Timestamp(row["complete_at"]) + READY_LAG <= observed}
    untraded = {(at, contract) for at, contract, error in db.execute(
        "SELECT signal_at,contract,error FROM cross_section_settlement_retry WHERE revision=?", (meta["revision"],))
        if error.startswith(UNTRADED_ENDPOINT)}
    verification = price_direction_verification(clocks, snapshots, exact, due, untraded)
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
            priced_entries = [row for row in chosen if row["actual"]]
            hits, entry_hits = (sum((1 if row["verdict"] == "LONG" else -1) * row["actual"]["price_change_pct"] > 0.
                                    for row in sample) for sample in (checked, priced_entries))
            paid = observed_target(pd.Series([row["actual"]["all_in_net_pct"] for row in priced_entries], dtype=float))
            results[state] = {"admitted_at_55": len(chosen), "funded_at_55": paid, "disjoint_direction_checks": len(checked),
                              "performance_gate": entry_policy.funded_performance_gate(paid),
                              "actual_price_direction_hits": hits, "actual_price_direction_hits_at_55": entry_hits}
        sides[field] = {"reserved_nonoverlapping_clocks": len(directions), "by_regime": results,
                        "latest": directions[-1] if directions else None,
                        "fixed_55_by_context": fixed_score_by_context(clocks, snapshots, exact, due, field)}
        if report_adaptive:
            sides[field]["within_side_score_order"] = within_side_score_order(clocks, snapshots, exact, due, field)
    result = {"status": "observing" if clocks else "awaiting_first_publication", "mode": "paper_only", "revision": meta["revision"],
            "registered_at_kst": meta["registered_at_kst"], "published_clocks": len(clocks), "independent_contract_receipts": len(exact),
            "score_floor": TARGET, "hold_minutes": 240, "entry_delay_minutes": 5, "fee_per_side": FEE, "slippage_per_side": SLIP,
            "settlement_coverage": {"clocks_awaiting_settlement_window": len(clocks) - len(due), "clocks_due": len(due),
                                    "due_nominations_without_exact_receipts": verification["outcomes"]["missing_receipt"] + verification["outcomes"]["untraded_endpoint"],
                                    "due_nominations_without_traded_endpoints": verification["outcomes"]["untraded_endpoint"]},
            "sealed_score_direction_alignment": {"nominations": len(nominations), "aligned": aligned,
                "basis": "Internal forecast consistency only. The signal side agrees with the larger pre-fill model probability. "
                         "Realized accuracy and after-cost wins are measured independently below."},
            "price_direction_verification": verification,
            "latest_forecasts": snapshots[clocks[-1]["signal_at"]] if clocks else [], "by_score": sides}
    if report_adaptive:
        result["adaptive_thresholds"] = adaptive_paper(db, meta["revision"], clocks, snapshots, exact, observed,
                                                       calibration_floor=meta["calibration_floor"])
    return result


def settle_after_maturity(db, revisions, observed, now, clock, quote, payments, wait):
    issues = {revision: settle(db, revision, observed, quote, payments) for revision in revisions}
    if wait is None:
        return observed, issues, None
    start = (observed - READY_LAG).isoformat()
    end = (observed + MAX_SETTLEMENT_WAIT - READY_LAG).isoformat()
    upcoming = [db.execute("SELECT MAX(complete_at) FROM cross_section_clock "
                           "WHERE revision=? AND complete_at>? AND complete_at<=?", (revision, start, end)).fetchone()[0]
                for revision in revisions]
    times = [pd.Timestamp(value) + READY_LAG for value in upcoming if value is not None]
    if not times:
        return observed, issues, None
    ready_at = max(times)
    delay = (ready_at - now()).total_seconds()
    if delay > 0.:
        wait(delay + .25)
    try:
        followup = min(now(), clock())
    except (KeyError, ValueError, RuntimeError, requests.RequestException) as error:
        return observed, issues, {"status": "clock_unavailable", "ready_at_kst": ready_at.isoformat(), "error": str(error)}
    if followup < ready_at:
        return observed, issues, {"status": "awaiting_exchange_maturity", "ready_at_kst": ready_at.isoformat()}
    for revision in revisions:
        issues[revision] = settle(db, revision, followup, quote, payments)
    return followup, issues, {"status": "checked", "ready_at_kst": ready_at.isoformat()}


def refresh(source, clock, *, now=kst_now, journal=DB, output=REPORT, quote=fetch_closed, payments=fetch_events,
            model_path=registration.PLAN, specialist_path=regime_models.PAPER_PLAN, wait_for_maturing=False,
            move_size_path=None, break_even_path=None, expanded_training_path=None, funded_outcome_path=None,
            wide_model_path=wide_horizon.FROZEN, vintage_consensus_path=consensus.FROZEN):
    import score_entry_binance_candle_break_even_paper as break_even
    import score_entry_binance_candle_funded_outcome_offsets_paper as funded_outcome
    import score_entry_binance_candle_move_size_paper as move_size

    plan = registration.load(model_path)
    if plan is None:
        return {"status": "not_registered"}
    wide_plan, wide_error = None, None
    try:
        if wide_model_path is not None:
            wide_plan = wide_horizon.load(plan["metadata"], wide_model_path)
    except (KeyError, TypeError, ValueError, OSError, EOFError) as error:
        wide_error = str(error)
    consensus_plan, consensus_error = None, None
    if wide_plan is not None and vintage_consensus_path is not None:
        try:
            consensus_plan = consensus.load(wide_plan["metadata"], vintage_consensus_path)
            if consensus_plan is not None:
                wide_plan["consensus"] = consensus_plan
        except (KeyError, TypeError, ValueError, OSError, EOFError) as error:
            consensus_error = str(error)
    specialist, specialist_error = None, None
    try:
        if specialist_path is not None:
            specialist = regime_models.load_paper(plan["metadata"]["revision"], specialist_path)
    except (KeyError, TypeError, ValueError, OSError, EOFError) as error:
        specialist_error = str(error)
    move_size_plan, move_size_error = None, None
    try:
        move_size_plan = move_size.load(plan["metadata"], move_size.PLAN if move_size_path is None else move_size_path)
    except (KeyError, TypeError, ValueError, OSError, EOFError) as error:
        move_size_error = str(error)
    break_even_plan, break_even_error = None, None
    try:
        break_even_plan = break_even.load(plan["metadata"], break_even.PLAN if break_even_path is None else break_even_path)
    except (KeyError, TypeError, ValueError, OSError, EOFError) as error:
        break_even_error = str(error)
    expanded_plan, expanded_error = None, None
    try:
        expanded_path = break_even.EXPANDED_PLAN if expanded_training_path is None else expanded_training_path
        expanded_plan = break_even.load_expanded(plan["metadata"], break_even_plan, expanded_path)
    except (KeyError, TypeError, ValueError, OSError, EOFError) as error:
        expanded_error = str(error)
    outcome_plan, outcome_error = None, None
    try:
        outcome_path = funded_outcome.PLAN if funded_outcome_path is None else funded_outcome_path
        outcome_plan = funded_outcome.load(plan["metadata"], break_even_plan, outcome_path)
    except (KeyError, TypeError, ValueError, OSError, EOFError) as error:
        outcome_error = str(error)
    journal.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(journal, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        try:
            wide_options = {"wide_plan": wide_plan} if wide_plan is not None else {}
            scan = publish(db, plan, source, now, clock, specialist, move_size_plan, break_even_plan, expanded_plan, outcome_plan,
                           **wide_options)
        except (KeyError, ValueError, requests.RequestException, RuntimeError) as error:
            scan = {"status": "unavailable", "error": str(error)}
        observed = min(now(), clock())
        revision = plan["metadata"]["revision"]
        revisions = [revision] if specialist is None else [revision, specialist["metadata"]["revision"]]
        observed, issues, followup = settle_after_maturity(db, revisions, observed, now, clock, quote, payments,
                                                           sleep if wait_for_maturing else None)
        parent_book = read_book(db, revision, observed)
        result = {**audit(db, plan["metadata"], observed, book=parent_book), "observed_at_kst": observed.isoformat(), "scan": scan,
                  "latest_settlement_errors": issues[revision][:8], "settlement_error_count": len(issues[revision])}
        try:
            spec = prospective.load_registration(plan["metadata"])
            if spec is not None:
                result["prospective_validation"] = prospective.audit(spec, parent_book, observed, READY_LAG)
        except (KeyError, TypeError, ValueError, OSError) as error:
            result["prospective_validation"] = {"status": "unavailable", "error": str(error)}
        if wide_plan is not None:
            try:
                result[wide_horizon.KEY] = wide_horizon.audit(db, wide_plan["metadata"], parent_book, observed, READY_LAG)
            except (KeyError, TypeError, ValueError, OSError, sqlite3.Error) as error:
                wide_error = str(error)
        if wide_error is not None:
            result[wide_horizon.KEY] = {"status": "unavailable", "error": wide_error}
        if consensus_plan is not None:
            try:
                result[consensus.KEY] = consensus.audit(db, consensus_plan, wide_plan["metadata"], parent_book, observed, READY_LAG)
            except (KeyError, TypeError, ValueError, OSError, sqlite3.Error) as error:
                consensus_error = str(error)
        if consensus_error is not None:
            result[consensus.KEY] = {"status": "unavailable", "error": consensus_error}
        if followup is not None:
            result["settlement_followup"] = followup
        try:
            raw_short = raw_short_paper.audit(plan["metadata"], parent_book, observed, READY_LAG)
            if raw_short is not None:
                result["raw_short_paper"] = raw_short
        except (KeyError, TypeError, ValueError, OSError, EOFError) as error:
            result["raw_short_paper"] = {"status": "unavailable", "error": str(error)}
        if move_size_plan is not None:
            try:
                result[move_size.KEY] = move_size.audit(db, move_size_plan["metadata"], parent_book, observed, READY_LAG)
            except (KeyError, TypeError, ValueError, sqlite3.Error) as error:
                move_size_error = str(error)
        if move_size_error is not None:
            result[move_size.KEY] = {"status": "unavailable", "error": move_size_error}
        if break_even_plan is not None:
            try:
                result[break_even.KEY] = break_even.audit(db, break_even_plan, parent_book, observed, READY_LAG)
            except (KeyError, TypeError, ValueError, sqlite3.Error) as error:
                break_even_error = str(error)
        if break_even_error is not None:
            result[break_even.KEY] = {"status": "unavailable", "error": break_even_error}
        if expanded_plan is not None:
            try:
                result[break_even.EXPANDED_KEY] = break_even.audit(db, expanded_plan, parent_book, observed, READY_LAG,
                                                                 forecast_key=break_even.EXPANDED_KEY)
            except (KeyError, TypeError, ValueError, sqlite3.Error) as error:
                expanded_error = str(error)
        if expanded_error is not None:
            result[break_even.EXPANDED_KEY] = {"status": "unavailable", "error": expanded_error}
        if outcome_plan is not None:
            try:
                result[funded_outcome.KEY] = funded_outcome.audit(outcome_plan, parent_book, observed, READY_LAG)
            except (KeyError, TypeError, ValueError, sqlite3.Error) as error:
                outcome_error = str(error)
        if outcome_error is not None:
            result[funded_outcome.KEY] = {"status": "unavailable", "error": outcome_error}
        if specialist is not None:
            meta = specialist["metadata"]
            trial_issues = issues[meta["revision"]]
            trial_book = read_book(db, meta["revision"], observed)
            paired, adaptive = specialist_comparison(db, meta, parent_book, trial_book, observed)
            result["regime_specialist_paper"] = {**audit(db, meta, observed, report_adaptive=False, book=trial_book), "side": "SHORT",
                "paired_comparison": paired, "adaptive_thresholds": adaptive,
                "parent_revision": meta["parent_revision"], "settlement_error_count": len(trial_issues), "latest_settlement_errors": trial_issues[:4]}
        elif specialist_error is not None:
            result["regime_specialist_paper"] = {"status": "unavailable", "error": specialist_error}
        for key, recipe in (("contract_rank_observation", RANK_OBSERVER_RECIPE), (EXTREME_PRICE_KEY, EXTREME_PRICE_RECIPE)):
            trial_revision = rank_observer_revision(revision, recipe)
            try:
                trial_book = read_book(db, trial_revision, observed)
                result[key] = contract_rank_audit(revision, parent_book, trial_book, observed, recipe=recipe)
                clocks, forecasts, exact = trial_book
                pending = any((row["signal_at"], choice["contract"]) not in exact for row in clocks
                              if pd.Timestamp(row["complete_at"]) + READY_LAG <= observed for choice in forecasts[row["signal_at"]])
                if pending:
                    # Let the six-hour review read the primary snapshot while optional quotes settle.
                    write_json(output, result)
                    errors = settle(db, trial_revision, observed, quote, payments)
                    trial_book = read_book(db, trial_revision, observed)
                    result[key] = {**contract_rank_audit(revision, parent_book, trial_book, observed, recipe=recipe),
                                   "settlement_error_count": len(errors)}
            except (KeyError, TypeError, ValueError, sqlite3.Error) as error:
                result[key] = {"status": "unavailable", "error": str(error)}
    write_json(output, result)
    return result
