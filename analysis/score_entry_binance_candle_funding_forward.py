"""Record and settle the funding challenger on the existing paper entry clock."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import sqlite3

import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_calibration_paper as calibration_paper

import score_entry_binance_candle_combined_forward as combined
import score_entry_binance_candle_funding as funding
import score_entry_binance_candle_funding_paper_plan as plan_store
import score_entry_binance_candle_funding_regime_review as regime_review
import score_entry_binance_candle_funding_weekly_forward as weekly_review
import score_entry_binance_candle_paper_audit as audit
import score_entry_binance_candle_paper_pairs as comparison
from simulation_review import write_json


DB = combined.DB.with_name("score_entry_binance_candle_funding_forward.sqlite")
REPORT = DB.with_suffix(".json")
FUNDING_API = "https://fapi.binance.com/fapi/v1/fundingRate"
DETAIL_SCHEMA = """
CREATE TABLE IF NOT EXISTS funding_decision (
    signal_id INTEGER PRIMARY KEY REFERENCES combined_signal(id),
    baseline_signal_id INTEGER NOT NULL,
    monthly_admitted INTEGER NOT NULL CHECK (monthly_admitted IN (0,1)),
    requested_weight REAL NOT NULL CHECK (requested_weight BETWEEN 0 AND 1),
    applied_weight REAL NOT NULL CHECK (applied_weight BETWEEN 0 AND requested_weight),
    funding_receipt TEXT NOT NULL
);
"""


def recent_funding(contract, signal):
    utc = (signal - funding.KST).tz_localize("UTC")
    end = int(utc.timestamp() * 1000) - 1
    duration = int(funding.MAX_AGE.total_seconds() * 1000)
    response = requests.get(FUNDING_API, params={"symbol": contract, "startTime": end - duration + 1, "endTime": end, "limit": 100},
                            timeout=(3, 4))
    response.raise_for_status()
    entries = response.json()
    if not isinstance(entries, list):
        raise ValueError("Unexpected Binance funding response")
    if len(entries) == 100:
        raise ValueError("The funding response did not cover the complete observation window")
    rates = []
    for item in entries:
        stamp = int(item["fundingTime"])
        rate = float(item["fundingRate"])
        if item["symbol"] != contract or not end - duration < stamp <= end or not np.isfinite(rate):
            raise ValueError("Unexpected funding event in the requested window")
        rates.append((stamp, rate))
    if not rates:
        return None
    stamp, rate = max(rates)
    return pd.Timestamp(stamp, unit="ms") + funding.KST, rate


def score_actions(plan, control, features, weight):
    with threadpool_limits(limits=1):
        scored = combined.score_actions(control["models"], features)
        scores = scored.assign(applied_weight=0.)
        if weight:
            magnitude, price_model = control["models"]
            cost_move = magnitude.predict_proba(features[combined.strength.VOLATILITY_INPUTS])[:, 1]
            price = price_model.predict_proba(features[combined.pair.DIRECTION])[:, 1]
            funding_q = plan["funding_model"].predict_proba(features[plan_store.FUNDING_DIRECTION])[:, 1]
            applied = weight * features[list(funding.SIDE_FIELDS)].notna().all(axis=1)
            native = cost_move * ((1 - applied) * price + applied * funding_q)
            scores = scored.assign(p_native=native, p_reverse=cost_move - native, applied_weight=applied)
    return scores


def rank_actions(plan, control, features, weight):
    scores = score_actions(plan, control, features, weight)
    picks = combined.guards.add_wick(combined.pair.apply_direction(scores, scores.p_reverse.gt(scores.p_native)))
    return picks.sort_values(["probability", "ticker"], ascending=[False, True], kind="stable").iloc[0]


def direction_margin(scores):
    long_origin = scores.verdict.eq("LONG")
    long = scores.p_native.where(long_origin, scores.p_reverse)
    short = scores.p_reverse.where(long_origin, scores.p_native)
    return float(long.max() - short.max())


def probe_strength(plan, control, inputs, weight):
    reference = score_actions(plan, control, inputs, weight)
    base_margin = direction_margin(reference)
    results = {}
    for field, increment in combined.strength.STRENGTH_PROBES:
        raised = inputs[field] + increment
        if field == "agreement":
            raised = raised.clip(upper=1.)
        changed = raised.gt(inputs[field])
        scores = score_actions(plan, control, inputs.assign(**{field: raised}), weight)
        checks = {"tested_candidates": int(changed.sum()),
                  "native_decreased": int(scores.p_native.loc[changed].lt(reference.p_native.loc[changed] - 1e-12).sum()),
                  "reverse_increased": int(scores.p_reverse.loc[changed].gt(reference.p_reverse.loc[changed] + 1e-12).sum()),
                  "decision_margin_probes": 0, "direction_margin_moved_against_signal": 0}
        for side, sign in (("LONG", 1.), ("SHORT", -1.)):
            bumped = changed & inputs.verdict.eq(side)
            if not bumped.any():
                continue
            # Predictions are row-local. Hold the other origin's scores fixed when probing this direction.
            tested = reference.assign(p_native=scores.p_native.where(bumped, reference.p_native),
                                      p_reverse=scores.p_reverse.where(bumped, reference.p_reverse))
            checks["decision_margin_probes"] += 1
            checks["direction_margin_moved_against_signal"] += int(sign * (direction_margin(tested) - base_margin) < -1e-12)
        results[field] = checks
    return results


def paper_action(plan, control, row, tapes, fetch_funding):
    signal = pd.Timestamp(row["signal_at"])
    features = combined.live_inputs(json.loads(row["candidates"]), tapes).assign(signal_at=signal)
    weight = plan["metadata"]["weights"][row["regime"]]
    observed = {}
    if weight:
        contracts = sorted({funding.MARKET, *features.contract})

        def quote(contract):
            try:
                result = fetch_funding(contract, signal)
                if result is not None:
                    stamp, rate = result
                    if not signal - funding.MAX_AGE <= stamp < signal or not np.isfinite(rate):
                        raise ValueError("The funding observation was stale or unavailable at signal time")
                return result
            except (KeyError, TypeError, ValueError, requests.RequestException):
                return None

        with ThreadPoolExecutor(max_workers=len(contracts)) as pool:
            observed = dict(zip(contracts, pool.map(quote, contracts), strict=True))
        timelines = {name: pd.Series([value[1]], index=pd.DatetimeIndex([value[0]])) if value is not None
                     else pd.Series(dtype=float, index=pd.DatetimeIndex([])) for name, value in observed.items()}
        features = funding.attach(features, timelines)
    chosen = rank_actions(plan, control, features, weight)
    receipts = {name: {"settled_at_kst": result[0].isoformat(), "rate": result[1]} if result is not None else None
                for name, result in observed.items()}
    replay = features.drop(columns="signal_at").astype(object)
    return chosen, weight, {"funding": receipts, "score_inputs": replay.where(replay.notna(), None).to_dict("records")}


def monthly_eligible(meta, regime, side, probability, wick):
    rule = meta["decisions"][f"{regime}/{side}"]["rule"]
    if rule is None or probability < combined.TARGET:
        return False
    guard = rule["wick_rule"]
    return guard is None or guard["minimum"] <= wick <= guard["maximum"]


def record(db, plan, control, row, tapes, exchange_clock, now, fetch_funding=recent_funding):
    meta = plan["metadata"]
    signal, ready, fill = (pd.Timestamp(row[key]) for key in ("signal_at", "ready_at", "fill_at"))
    if now() < ready or now() >= fill or signal <= pd.Timestamp(meta["registered_at_kst"]):
        return "outside_challenger_window"
    if row["revision"] != meta["base_revision"] or row["regime"] not in meta["weights"]:
        raise ValueError("The baseline candidate does not match the frozen challenger")
    if db.execute("SELECT 1 FROM combined_signal WHERE revision=? AND signal_at=? AND regime=?",
                  (meta["revision"], row["signal_at"], row["regime"])).fetchone():
        return "already_sealed"
    choice, weight, receipts = paper_action(plan, control, row, tapes, fetch_funding)
    try:
        trial = calibration_paper.capture(choice, meta, signal, row["regime"])
        if trial is not None:
            receipts["calibration_trial"] = trial
    except (KeyError, OSError, TypeError, ValueError) as failure:
        receipts["calibration_error"] = str(failure)
    if "observation_reason" in row.keys():
        receipts["observation_reason"] = row["observation_reason"]
    scored = now()
    sealed = max(exchange_clock(), now())
    if not ready <= scored <= sealed < fill:
        return "challenger_missed_seal"
    try:
        db.execute("BEGIN IMMEDIATE")
        final = max(sealed, now())
        if final >= fill:
            db.rollback()
            return "challenger_missed_seal"
        busy = db.execute("""SELECT COALESCE(MAX(fixed_admitted),0),COALESCE(MAX(wick_admitted),0),COALESCE(MAX(monthly_admitted),0)
                             FROM combined_signal s JOIN funding_decision d ON d.signal_id=s.id
                             WHERE s.fill_at<? AND s.complete_at>?""", (row["complete_at"], row["fill_at"])).fetchone()
        probability = float(choice.probability)
        wick = float(choice.adverse_wick_to_atr)
        passes = probability >= combined.TARGET
        admits = (int(passes and not busy[0]), int(passes and wick <= meta["wick_rule"]["maximum"] and not busy[1]),
                  int(monthly_eligible(meta, row["regime"], choice.verdict, probability, wick) and not busy[2]))
        insert = db.execute("""INSERT OR IGNORE INTO combined_signal
            (revision,signal_at,regime,candidates,booked_at,ready_at,fill_at,complete_at,ticker,contract,verdict,
             probability,adverse_wick_to_atr,scored_at,sealed_at,fixed_admitted,wick_admitted)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (meta["revision"], row["signal_at"], row["regime"], row["candidates"], row["booked_at"], row["ready_at"],
                             row["fill_at"], row["complete_at"], choice.ticker, choice.contract, choice.verdict,
                             probability, wick, scored.isoformat(), final.isoformat(), *admits[:2]))
        if insert.rowcount:
            db.execute("INSERT INTO funding_decision VALUES (?,?,?,?,?,?)",
                       (insert.lastrowid, row["id"], admits[2], weight, float(choice.applied_weight), json.dumps(receipts, allow_nan=False)))
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return "sealed_before_fill" if insert.rowcount else "already_sealed"


def audit_report(book, plans, control, observed, active, *, origin_count=2, include_opposite_scores=False):
    metadata_by_revision = {revision: plan["metadata"] for revision, plan in plans.items()}
    first = min(metadata_by_revision.values(), key=lambda meta: meta["registered_at_kst"])
    check = audit.integrity(book, first, observed, combined.PREFILL, combined.ENTRY, combined.HOLD,
                            revisions=metadata_by_revision, origin_count=origin_count)
    probes = {}
    observation_reasons = {}
    opposite_scores = {}
    calibration_scores, calibration_errors = {}, []
    if len(book):
        monthly_positions = []
        receipt_by_id = {str(row["signal_at_kst"]): row for row in check["recent_signals"]}
        for row in book.sort_values(["sealed_at", "id"]).itertuples():
            if row.revision not in metadata_by_revision:
                continue
            metadata = metadata_by_revision[row.revision]
            signal = pd.Timestamp(row.signal_at)
            passed = monthly_eligible(metadata, row.regime, row.verdict, row.probability, row.adverse_wick_to_atr)
            busy = any(start < row.complete_at and end > row.fill_at for start, end in monthly_positions)
            if not pd.Timestamp(metadata["registered_at_kst"]) < signal or metadata["month_kst"] != signal.to_period("M").start_time.isoformat():
                check["violations"].append({"signal_id": int(row.id), "reason": "funding_plan_not_registered_for_signal"})
            if (row.requested_weight != metadata["weights"][row.regime]
                    or row.applied_weight not in (0., row.requested_weight)):
                check["violations"].append({"signal_id": int(row.id), "reason": "unexpected_funding_weight"})
            try:
                receipt = json.loads(row.funding_receipt)
                if "observation_reason" in receipt:
                    reason = receipt["observation_reason"]
                    if not isinstance(reason, str) or not reason:
                        raise ValueError("Invalid observation reason")
                    observation_reasons[row.id] = reason
                    if row.signal_at in receipt_by_id:
                        receipt_by_id[row.signal_at]["observation_reason"] = reason
                receipts = receipt["funding"]
                if any(item is not None and not signal - funding.MAX_AGE <= pd.Timestamp(item["settled_at_kst"]) < signal
                       for item in receipts.values()):
                    check["violations"].append({"signal_id": int(row.id), "reason": "funding_event_not_known_before_signal"})
                if row.applied_weight and any(receipts.get(contract) is None for contract in (row.contract, funding.MARKET)):
                    check["violations"].append({"signal_id": int(row.id), "reason": "funding_weight_without_observations"})
                inputs = pd.DataFrame(receipt["score_inputs"])
                if row.requested_weight:
                    columns = [*funding.SIDE_FIELDS, *funding.MOVE_FIELDS]
                    tapes = {key: pd.Series([item["rate"]], index=pd.DatetimeIndex([item["settled_at_kst"]])) if item is not None
                             else pd.Series(dtype=float, index=pd.DatetimeIndex([])) for key, item in receipts.items()}
                    restored = funding.attach(inputs.drop(columns=columns).assign(signal_at=signal), tapes)
                    if not np.allclose(inputs[columns].to_numpy(dtype=float), restored[columns].to_numpy(dtype=float),
                                       equal_nan=True, rtol=0, atol=1e-10):
                        check["violations"].append({"signal_id": int(row.id), "reason": "funding_receipt_does_not_reproduce_inputs"})
                replay = rank_actions(plans[row.revision], control, inputs, row.requested_weight)
                if (replay.ticker != row.ticker or replay.contract != row.contract or replay.verdict != row.verdict
                        or not np.allclose([replay.probability, replay.adverse_wick_to_atr, replay.applied_weight],
                                           [row.probability, row.adverse_wick_to_atr, row.applied_weight], rtol=0, atol=1e-12)):
                    check["violations"].append({"signal_id": int(row.id), "reason": "recorded_score_does_not_reproduce"})
                if include_opposite_scores:
                    # Both probabilities come from the same winning origin and frozen input row.
                    opposite = float(replay.p_native if replay.reversed else replay.p_reverse)
                    if not 0. <= opposite <= replay.probability or replay.probability + opposite > 1. + 1e-12:
                        check["violations"].append({"signal_id": int(row.id), "reason": "invalid_opposite_side_probability"})
                    else:
                        opposite_scores[row.id] = opposite
                try:
                    expected_trial = calibration_paper.capture(replay, metadata, signal, row.regime)
                    trial = receipt.get("calibration_trial")
                    if "calibration_error" in receipt or not calibration_paper.same_receipt(trial, expected_trial):
                        raise ValueError("Calibration receipt does not reproduce the frozen pre-entry score")
                    if trial is not None:
                        calibration_scores[row.id] = trial
                except (KeyError, OSError, TypeError, ValueError) as failure:
                    calibration_errors.append({"signal_id": int(row.id), "detail": str(failure)})
                strength_check = probe_strength(plans[row.revision], control, inputs, row.requested_weight)
                probes[row.id] = strength_check
                if any(result["native_decreased"] or result["reverse_increased"] for result in strength_check.values()):
                    check["violations"].append({"signal_id": int(row.id), "reason": "score_strength_direction_violation"})
                if any(result["direction_margin_moved_against_signal"] for result in strength_check.values()):
                    check["violations"].append({"signal_id": int(row.id), "reason": "decision_margin_strength_violation"})
            except (KeyError, TypeError, ValueError):
                check["violations"].append({"signal_id": int(row.id), "reason": "invalid_score_receipt"})
            if bool(row.monthly_admitted) != bool(passed and not busy):
                check["violations"].append({"signal_id": int(row.id), "reason": "monthly_admission_mismatch"})
            if passed and not busy:
                monthly_positions.append((row.fill_at, row.complete_at))
            if row.signal_at in receipt_by_id:
                receipt_by_id[row.signal_at]["admission"]["monthly_admitted"] = (
                    "admitted" if passed and not busy else "position_slot_occupied" if passed else "monthly_rule_declined")
    check["status"] = "failed" if check["violations"] else "passed"
    valid = audit.verified_rows(book, check["violations"])
    calibration_scores = {int(signal_id): calibration_scores[signal_id] for signal_id in valid.id if signal_id in calibration_scores}
    check["calibration_audit"] = {"sealed_candidates": len(calibration_scores), "errors": calibration_errors}
    if include_opposite_scores:
        check["opposite_scores"] = {int(signal_id): opposite_scores[signal_id] for signal_id in valid.id if signal_id in opposite_scores}
        check["calibration_scores"] = calibration_scores
    check["monthly_paper_outcomes"] = audit.context_stats(valid.loc[valid.monthly_admitted.eq(1)])
    if observation_reasons:
        from score_entry_binance_candle_funding_observation import short_trigger_review

        valid = valid.assign(observation_reason=valid.id.map(observation_reasons))
        check["rejected_candidates"] = {
            reason: {"scored": len(group), "all_scores": audit.observed_target(group.net_pct.dropna()),
                     "at_or_above_55_percent": audit.observed_target(
                         group.loc[group.probability.ge(combined.TARGET), "net_pct"].dropna())}
            for reason, group in valid.groupby("observation_reason")
        }
        check["short_trigger_paper"] = short_trigger_review(valid, plans, control)
    check["strength_evidence"] = {
        "tested_signals": len(probes),
        "probes": {field: {name: sum(row[field][name] for row in probes.values())
                           for name in ("tested_candidates", "native_decreased", "reverse_increased", "decision_margin_probes",
                                        "direction_margin_moved_against_signal")}
                   for field, _ in combined.strength.STRENGTH_PROBES},
    }
    check["active_revision"] = active["metadata"]["revision"] if active is not None else None
    return check


def load_plans(control, directory=plan_store.PLANS, *, role=None):
    loaded = [plan_store.load(path, control) for path in sorted(directory.glob("????-??.zip"))]
    if any(plan["metadata"].get("role") != role for plan in loaded):
        raise ValueError("A paper scoring archive was found in the wrong directory")
    return {plan["metadata"]["revision"]: plan for plan in loaded}


def read_book(db):
    return pd.read_sql_query("SELECT s.*,d.monthly_admitted,d.requested_weight,d.applied_weight,d.funding_receipt "
                             "FROM combined_signal s JOIN funding_decision d ON d.signal_id=s.id", db)


def refresh_with_audit(control, row, tapes, fetch, exchange_clock, now, *, directory=plan_store.PLANS,
                       journal=DB, output=REPORT, plans=None, origin_count=2):
    if origin_count not in (1, 2) or (origin_count == 1 and journal == DB):
        raise ValueError("One-origin observations require their own paper journal")
    if plans is None:
        plans = load_plans(control, directory)
    if not plans:
        return {"status": "not_registered"}, None
    current_month = now().to_period("M").start_time.isoformat()
    active = next((plan for plan in plans.values() if plan["metadata"]["month_kst"] == current_month), None)
    status = "no_shared_candidate" if active is not None else "current_month_not_registered"
    journal.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(journal, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(combined.SCHEMA + DETAIL_SCHEMA)
        if row is not None and active is not None:
            signal = pd.Timestamp(row["signal_at"])
            required = {combined.MARKET, *(candidate["contract"] for candidate in json.loads(row["candidates"]))}
            if signal <= pd.Timestamp(active["metadata"]["registered_at_kst"]):
                status = "before_challenger_registration"
            elif len(json.loads(row["candidates"])) != origin_count or not required.issubset(tapes):
                status = "shared_quote_window_unavailable"
            else:
                status = record(db, active, control, row, tapes, exchange_clock, now)
        errors = []
        for revision in plans:
            errors.extend(combined.settle(db, revision, fetch, now))
        book = read_book(db)
        check = audit_report(book, plans, control, now(), active, origin_count=origin_count)
        valid = audit.verified_rows(book, check["violations"])
        adaptive = None
        weekly = None
        if journal == DB:
            try:
                adaptive = regime_review.review(db, valid, control["metadata"]["revision"], now)
                preview = adaptive["next_month_preview"]
                preview["scoring_plan_registered"] = any(plan["metadata"]["month_kst"] == preview["month_kst"]
                                                         for plan in plans.values())
            except (KeyError, ValueError, sqlite3.Error) as error:
                adaptive = {"status": "unavailable", "detail": str(error)}
            try:
                weekly = weekly_review.review(db, valid, control["metadata"]["revision"], now, fetch=fetch)
            except (KeyError, OSError, ValueError, sqlite3.Error) as error:
                weekly = {"status": "unavailable", "detail": str(error)}
    report = {"status": status, "audited_at_kst": now().isoformat(), "active_plan": active["metadata"] if active else None,
              "paper_audit": check, "quote_errors": errors}
    if adaptive is not None:
        report["adaptive_regime_forward"] = adaptive
    if weekly is not None:
        report["weekly_regime_forward"] = weekly
    if output is not None:
        write_json(output, report)
    return report, valid


def refresh(control, row, tapes, fetch, exchange_clock, now, *, directory=plan_store.PLANS, journal=DB, output=REPORT, plans=None):
    report, _ = refresh_with_audit(control, row, tapes, fetch, exchange_clock, now,
                                   directory=directory, journal=journal, output=output, plans=plans)
    return report


def publish_comparison(report, baseline, *, journal=DB, output=REPORT, policy_names=comparison.POLICIES):
    if "paper_audit" not in report:
        return None
    with closing(sqlite3.connect(f"{journal.resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as db:
        rows = pd.read_sql_query("SELECT s.*,d.baseline_signal_id,d.monthly_admitted FROM combined_signal s "
                                 "JOIN funding_decision d ON d.signal_id=s.id", db)
    valid = audit.verified_rows(rows, report["paper_audit"]["violations"])
    compared = comparison.evidence(baseline, valid, policy_names=policy_names)
    write_json(output, {**report, "prospective_comparison": compared})
    return compared
