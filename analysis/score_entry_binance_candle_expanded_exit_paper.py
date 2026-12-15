"""Collect prospective funded exits on the expanded-label model's paper forecasts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_expanded_adaptive_paper as adaptive
import score_entry_binance_candle_expanded_direction_paper as direction
import score_entry_binance_candle_funded_calibrated_exits as exits
import score_entry_binance_candle_funded_score_order_gate as ordering
import score_entry_binance_candle_funding_exit_forward as quote_exit
import score_entry_binance_candle_funding_paper_costs as funding
import score_entry_binance_candle_paid_loss_veto_paper as loss_veto
from score_entry_binance_funding_payments import cashflows, exit_funding_bounds, position_payments
from score_entry_net_policy_audit import ROOT, TARGET, kst_now


PLAN = ROOT / "results/.cache/binance_expanded_exit_paper.joblib"
PROFILES = {exits.FIXED: {}, "take_3": {"take": 3.}, "take_6": {"take": 6.}}
COSTS = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_expanded_exit_outcome (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    contract TEXT NOT NULL,
    policy TEXT NOT NULL,
    exit_at TEXT NOT NULL,
    exit_reason TEXT NOT NULL,
    net_pct REAL NOT NULL,
    optimistic_net_pct REAL NOT NULL,
    ambiguous_funding INTEGER NOT NULL CHECK (ambiguous_funding IN (0, 1)),
    PRIMARY KEY (revision, signal_at, policy),
    CHECK (optimistic_net_pct >= net_pct)
);
""" + direction.SCHEMA + adaptive.SCHEMA + loss_veto.SCHEMA


def revision(metadata, model):
    return joblib.hash(({key: value for key, value in metadata.items() if key != "revision"}, model))


def load(parent, path=PLAN):
    if not path.is_file():
        return None
    plan = joblib.load(path)
    timing = plan["metadata"]
    if (timing["revision"] != revision(timing, plan["model"]) or timing["policies"] != PROFILES
            or timing["parent_revision"] != parent["revision"] or any(timing[key] != parent[key] for key in COSTS)
            or (timing["fee_per_side"], timing["slippage_per_side"], timing["hold_minutes"])
            != (quote_exit.stop.FEE, quote_exit.stop.SLIP, quote_exit.PERIODS)
            or list(plan["model"].feature_names_in_) != timing["features"]
            or not np.array_equal(plan["model"].classes_, [0, 1, 2])
            or pd.Timestamp(timing["last_training_exit_kst"]) >= pd.Timestamp(timing["training_cutoff_kst"])
            or pd.Timestamp(timing["training_cutoff_kst"]) >= pd.Timestamp(timing["registered_at_kst"])):
        raise ValueError("The expanded-model paper registration differs from the frozen model, features or costs")
    return plan


def register(parent_path, path=PLAN, *, now=kst_now):
    import score_entry_binance_candle_funded_expanded_entry_exits as history
    import score_entry_binance_candle_funded_label_training_expansion as expansion

    parent = joblib.load(parent_path)["metadata"]
    if path.is_file():
        return load(parent, path)
    raw, audit_raw, exit_raw = (item.read_bytes() for item in (expansion.OUT, expansion.audit.OUT, history.MONTHLY_OUT))
    historic, label_audit, exit_trial = map(json.loads, (raw, audit_raw, exit_raw))
    sources = {"expanded_training_sha256": sha256(raw).hexdigest(), "audited_labels_sha256": sha256(audit_raw).hexdigest()}
    if (historic["status"] != "settled" or exit_trial["status"] != "settled" or exit_trial["sources"] != sources
            or historic["revision"] != parent["revision"] or exit_trial["revision"] != parent["revision"]
            or any(historic[key] != parent[key] or exit_trial[key] != parent[key] for key in COSTS)
            or any(item not in exit_trial["retrospective_take_profit_sensitivity"]["top_sides"] for item in ("take_3", "take_6"))):
        raise ValueError("Register only the exact evaluated model, fees and paper exit recipes")
    existing, _, references = expansion.audit.concentration.candidates()
    if any(historic["sources"][key] != value for key, value in references.items()):
        raise ValueError("The earlier expanded training ledger has changed")
    source = expansion.paired_history(existing, label_audit)
    old = source.loc[source.scope.eq("prior")]
    added = expansion.STUDY.CALIBRATION.history.intervals(pd.DataFrame(historic["label_receipts"]))
    train = pd.concat([old, added], ignore_index=True)
    lag = expansion.REPLAY.joint.AUDIT.SETTLEMENT_LAG
    cutoff = expansion.REPLAY.BEFORE_2026
    latest = train.complete_at.max()
    if not (train.complete_at + lag).lt(cutoff).all():
        raise ValueError("The paper model can only fit outcomes settled before 2026")
    model = expansion.fit_label_model(train, "funded_label")
    held = source.loc[~source.scope.eq("prior")]
    with threadpool_limits(limits=1):
        replay = expansion.audit.revised(held, model.predict_proba(held[expansion.FEATURES]))
    for scope, baseline in historic["heldout_results"].items():
        selected = replay.loc[replay.scope.eq(scope) & replay.probability.ge(TARGET)]
        old = baseline["fixed"]["funded_training"]["selected"]["verified"]
        new = expansion.STUDY.AUDIT.quality(selected)["verified"]
        if not all(np.isclose(new[key], old[key], atol=1e-10, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
            raise ValueError("The candidate policy does not reproduce the recorded held-out admissions")
    metadata = {**{key: parent[key] for key in COSTS}, **sources, "parent_revision": parent["revision"],
                "exit_evidence_sha256": sha256(exit_raw).hexdigest(), "training_positions": len(train),
                "features": expansion.FEATURES, "training_cutoff_kst": cutoff.isoformat(),
                "last_training_exit_kst": latest.isoformat(), "registered_at_kst": now().isoformat(), "policies": PROFILES,
                "earlier_exit_recipe_passed": exit_trial["earlier_recipe_passes_both_holdouts"]}
    metadata["revision"] = revision(metadata, model)
    storage.save_once(path, {"metadata": metadata, "model": model})
    return load(parent, path)


def candidate(plan, features):
    if len(features) != 1:
        raise ValueError("Score the incumbent contract at the same signal clock used in historical tests")
    fields = plan["metadata"]["features"]
    with threadpool_limits(limits=1):
        scores = plan["model"].predict_proba(features[fields])[0]
    long, short = (float(value) for value in scores[1:])
    if not np.isfinite(scores).all() or not np.isclose(scores.sum(), 1., rtol=0., atol=1e-10):
        raise ValueError("The expanded model must predict one normalized three-outcome forecast")
    return features.assign(
        p_calibrated_long=long, p_calibrated_short=short, verdict="LONG" if long >= short else "SHORT",
        probability=max(long, short)).iloc[0]


def close_position(row, events, observed, fetch, original_direction):
    tape = fetch(row.contract, row.timestamp, quote_exit.PERIODS, observed, ranges=True)
    checkout = SimpleNamespace(contract=row.contract, timestamp=row.timestamp, verdict=row.verdict, entry_price=row.entry_price,
                               exit_price=float(tape.close.iloc[-1]), net_pct=row.net_pct)
    full = cashflows(row, row.entry_price, events)
    amounts = position_payments(row, row.entry_price, events)
    result = []
    for name, policy in PROFILES.items():
        closed, _, price_net, reason = quote_exit.settle(checkout, lambda *args, **kwargs: tape, observed, policy=policy)
        if not row.timestamp < pd.Timestamp(closed) <= row.complete_at:
            raise ValueError("The expanded model exit falls outside its sealed four-hour window")
        low = high = full["funding_pct"]
        ambiguous = False
        if reason != "held_4h":
            low, high, ambiguous = exit_funding_bounds(amounts, pd.Timestamp(closed))
        result.append((name, closed, reason, price_net + low, price_net + high, int(ambiguous)))
    original_net = None
    if original_direction is not None:
        original_net = (full["all_in_net_pct"] if original_direction == row.verdict else
                        direction.original_return(row, original_direction, checkout.exit_price, events))
    return result, original_net


def review(db, timing, book, observed, exchange_clock, fetch, *, funding_fetch=None, now=kst_now, loss_veto_plan=None):
    revision_key = timing["revision"]
    pairs = direction.paired_signals(db, timing)
    original_sides = pairs.original_direction.to_dict()
    keyframe = pd.read_sql_query("""SELECT signal_at,contract,policy,exit_at,exit_reason,net_pct,optimistic_net_pct,ambiguous_funding
                                    FROM paper_expanded_exit_outcome WHERE revision=?""", db, params=(revision_key,))
    if len(keyframe):
        keyframe["signal_at"] = pd.to_datetime(keyframe.signal_at, format="ISO8601")
    closed = book.loc[book.settled_at.notna() & book.complete_at.le(observed)]
    missing = closed.loc[~closed.signal_at.isin(keyframe.signal_at)]
    windows = funding.payment_windows(db, missing, observed, exchange_clock, funding_fetch or funding.fetch_events)
    pending_funding = [{"contract": key[0], "signal_at": key[1], "detail": reason}
                       for key, (events, reason) in windows.items() if events is None]
    errors = []
    ready = [row for row in missing.sort_values("complete_at").itertuples()
             if windows[(row.contract, row.signal_at.isoformat(), row.complete_at.isoformat())][0] is not None]
    for row in ready[:12]:
        key = (row.contract, row.signal_at.isoformat(), row.complete_at.isoformat())
        events, _ = windows[key]
        try:
            outcomes, original_net = close_position(row, events, observed, fetch, original_sides.get(row.signal_at))
        except funding.ERRORS as error:
            errors.append({"signal_at": key[1], "contract": row.contract, "detail": str(error)})
            continue
        with db:
            db.executemany("INSERT OR IGNORE INTO paper_expanded_exit_outcome VALUES (?,?,?,?,?,?,?,?,?)",
                           [(revision_key, key[1], row.contract, *item) for item in outcomes])
            if original_net is not None:
                db.execute("""UPDATE paper_expanded_direction_pair SET original_net_pct=?
                              WHERE revision=? AND signal_at=? AND original_net_pct IS NULL""", (original_net, revision_key, key[1]))
                db.execute("INSERT OR IGNORE INTO paper_expanded_policy_receipt VALUES (?,?,?)",
                           (revision_key, key[1], max(now(), observed).isoformat()))
    db.execute("SAVEPOINT read_expanded_settlement")
    try:
        sealed = pd.read_sql_query("""SELECT signal_at,contract,policy,exit_at,exit_reason,net_pct,optimistic_net_pct,ambiguous_funding
                                      FROM paper_expanded_exit_outcome WHERE revision=?""", db, params=(revision_key,))
        pairs = direction.paired_signals(db, timing)
        receipts = adaptive.pair_receipts(db, revision_key)
        verification_as_of = max(now(), observed)
    finally:
        db.execute("RELEASE read_expanded_settlement")
    pairs = pairs.loc[pairs.index.isin(book.signal_at)]
    sealed["signal_at"] = pd.to_datetime(sealed.signal_at, format="ISO8601")
    labels = ["signal_at", "contract"]
    variants = {name: book.drop(columns="net_pct").join(
        sealed.loc[sealed.policy.eq(name)].set_index(labels).drop(columns="policy"), on=labels, validate="one_to_one").assign(both_barriers=False)
        for name in PROFILES}
    fixed = variants[exits.FIXED]
    matched = fixed.net_pct.notna()
    if (not all(rows.net_pct.notna().equals(matched) for rows in variants.values())
            or len(sealed) != len(PROFILES) * int(matched.sum())):
        raise ValueError("All funded exits must match the same sealed candidate contract and clock")
    completed = book.loc[book.admitted.eq(1) & book.complete_at.le(observed)]
    admitted = book.loc[book.admitted.eq(1)]
    sample = {}
    for label in (None, *ordering.holdout.STATES):
        eligible = completed if label is None else completed.loc[completed.market_regime.eq(label)]
        forecasts = fixed if label is None else fixed.loc[fixed.market_regime.eq(label)]
        statistics = {}
        for name, rows in variants.items():
            result = exits.paired_result(eligible, rows, fixed)
            qualification = ordering.concordance(rows.loc[eligible.index].dropna(subset=["net_pct"]), ("market_regime", "verdict"))
            qualified = result["qualified"]
            if name == exits.FIXED:
                months = result["omit_each_month"]
                qualified = (result["unverified"] == 0 and len(eligible) >= exits.MIN_CALIBRATION and len(months) >= 3
                             and exits.AUDIT.qualifies(result["pessimistic_funding"])
                             and exits.AUDIT.qualifies(result["after_removing_largest_win"])
                             and all(exits.AUDIT.qualifies(item["outcome"]) for item in months.values()))
            result["score_order"] = qualification
            result["qualified"] = bool(qualified)
            result["passes_forward_validation"] = bool(qualified and qualification["ordering_supported"])
            statistics[name] = result
        sample[label or "all"] = {"by_policy": statistics,
                                  "fixed_four_hour_score_order": ordering.concordance(forecasts.loc[forecasts.net_pct.notna()], ("market_regime", "verdict"))}
    try:
        adaptive_report = adaptive.summarize(db, timing, fixed, pairs, observed, as_of=verification_as_of, receipts=receipts)
    except (*funding.ERRORS, sqlite3.Error, pd.errors.DatabaseError) as error:
        adaptive_report = {"status": "unavailable", "detail": str(error)}
    risk_report = {"status": "not_registered"}
    if loss_veto_plan is not None:
        try:
            paid_pairs = adaptive.verified_pairs(receipts, fixed, pairs, observed, verification_as_of)
            risk_report = loss_veto.summarize(db, loss_veto_plan, paid_pairs, observed, verification_as_of)
        except (*funding.ERRORS, sqlite3.Error, pd.errors.DatabaseError) as error:
            risk_report = {"status": "unavailable", "detail": str(error)}
    return {"status": "collecting_outcomes" if len(book) else "awaiting_candidates", "revision": revision_key,
            "registered_at_kst": timing["registered_at_kst"], "sealed_forecasts": len(book), "reserved_positions": len(admitted),
            "earlier_exit_recipe_passed": timing["earlier_exit_recipe_passed"], "policies": timing["policies"],
            "awaiting_four_hours": len(admitted) - len(completed), "verified_candidates": int(matched.sum()),
            "verified_reserved_positions": int(matched.loc[completed.index].sum()), "quote_errors": errors,
            "awaiting_verified_funding": len(pending_funding), "funding_status_examples": pending_funding[:8],
            "direction_comparison": direction.report(fixed, pairs, observed),
            "adaptive_thresholds": adaptive_report, "paid_loss_veto": risk_report, "all": sample.pop("all"), "by_regime": sample}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", required=True)
    parser.add_argument("--parent", type=Path, default=PLAN.with_name("binance_calibrated_transfer_paper.joblib"))
    args = parser.parse_args()
    print(json.dumps(register(args.parent)["metadata"], allow_nan=False))
