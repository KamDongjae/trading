"""Seal joint Binance USD-M direction forecasts and settle them against the funded paper book."""

from hashlib import sha256
from io import BytesIO
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_admission_recalibration_paper as admission_paper
import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_four_action_paper as four_action_paper
import score_entry_binance_candle_joint_disagreement_paper as disagreement_paper
import score_entry_binance_candle_joint_exclusive_paper as exclusive_paper
import score_entry_binance_candle_joint_opportunity_paper as opportunity_paper
import score_entry_binance_candle_joint_viability_paper as viability_paper
import score_entry_binance_candle_raw_price_direction_paper as price_direction_paper
import score_entry_binance_candle_return_scale_paper as return_scale_paper
import score_entry_binance_candle_universe_calibration_paper as universe
from score_entry_net_policy_audit import ROOT, TARGET, kst_now


PLAN = ROOT / "results/.cache/binance_joint_direction_shadow.joblib"
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_calibrated_joint_direction (
    revision TEXT NOT NULL,
    universe_revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    fill_at TEXT NOT NULL,
    decided_at TEXT NOT NULL,
    long_contract TEXT NOT NULL,
    short_contract TEXT NOT NULL,
    forecast TEXT NOT NULL,
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (universe_revision, signal_at) REFERENCES paper_calibrated_universe_pair(revision, signal_at),
    CHECK (signal_at <= decided_at AND decided_at < fill_at)
);
"""
FIELDS = ("long_expected_net", "short_expected_net", *(f"joint_{model}_{side}" for model in ("linear", "tree")
                                                       for side in ("long", "short", "both")))
ARMS = {"joint_tree": ("joint_tree", False), "joint_tree_positive_net": ("joint_tree", True),
        "joint_linear": ("joint_linear", False), "joint_linear_positive_net": ("joint_linear", True)}


def load(parent, path=PLAN):
    if not path.is_file():
        return None
    saved = joblib.load(path)
    meta = saved["metadata"]
    if (meta["revision"] != universe.identity(meta) or meta["universe_revision"] != parent["revision"]
            or meta["expanded_revision"] != parent["expanded_revision"] or any(meta[key] != parent[key] for key in universe.COSTS)
            or meta["arms"] != {arm: list(rule) for arm, rule in ARMS.items()} or meta["score_floor"] != TARGET
            or meta["model_sha256"] != sha256(saved["model_bytes"]).hexdigest()):
        raise ValueError("Use the frozen joint forecast with its original directional leaders, policy rules and costs")
    result = {"metadata": meta, "model": joblib.load(BytesIO(saved["model_bytes"]))}
    try:
        result["opportunity"] = opportunity_paper.load(meta)
    except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
        result["opportunity_error"] = str(error)
    try:
        result["exclusive"] = exclusive_paper.load(meta, result.get("opportunity"))
    except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
        result["exclusive_error"] = str(error)
    try:
        result["viability"] = viability_paper.load(meta)
    except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
        result["viability_error"] = str(error)
    try:
        result["disagreement"] = disagreement_paper.load(meta, result.get("opportunity"))
    except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
        result["disagreement_error"] = str(error)
    try:
        result["return_scale"] = return_scale_paper.load(meta)
    except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
        result["return_scale_error"] = str(error)
    try:
        result["admission_recalibration"] = admission_paper.load(result.get("return_scale"))
    except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
        result["admission_recalibration_error"] = str(error)
    try:
        result["raw_price_direction"] = price_direction_paper.load(result.get("return_scale"))
    except (OSError, EOFError, KeyError, TypeError, ValueError) as error:
        result["raw_price_direction_error"] = str(error)
    return result


def register(parent, *, path=PLAN, now=kst_now):
    from score_entry_binance_candle_funded_direction_market_context import CHOICE, PRIOR, SCORE, observations, rare

    if path.is_file():
        return load(parent, path)
    paid_raw, replay_raw = PRIOR.OUT.read_bytes(), rare.OUT.read_bytes()
    paid, replay = json.loads(paid_raw), json.loads(replay_raw)
    source_sha = sha256(paid_raw).hexdigest()
    if (replay["sources"]["directional"] != source_sha
            or any(report["status"] != "settled" or report["expanded_revision"] != parent["expanded_revision"]
                   or any(report[key] != parent[key] for key in universe.COSTS) for report in (paid, replay))):
        raise ValueError("Freeze the settled historical forecasts with the original leaders and four-hour costs")
    rows = observations(paid, replay)
    before = SCORE.REPLAY.BEFORE_2026
    expected = PRIOR.PARSE(pd.DataFrame(replay["predictions"])).sort_values("signal_at").reset_index(drop=True)
    earlier = rows.calendar.eq("prior_2025")
    held = rows.calendar.eq("earlier_2026") & rows.signal_at.isin(expected.signal_at)
    paired = CHOICE.pair(CHOICE.rescore.inputs(rows.loc[earlier | held]))
    training = paired.loc[paired.calendar.eq("prior_2025")]
    if SCORE.fit_receipt(training, before) != replay["fit"]:
        raise ValueError("Reconstruct the same fully settled earlier clock pairs")
    model = CHOICE.fit(training)
    check = CHOICE.forecast(model, paired.loc[paired.calendar.eq("earlier_2026")]).reset_index(drop=True)
    identity_fields = [*CHOICE.CLOCK, "long_contract", "short_contract", "long_probability", "short_probability", *CHOICE.PAYOFFS]
    if not check[identity_fields].equals(expected[identity_fields]) or not np.allclose(
            check[list(FIELDS)], expected[list(FIELDS)], rtol=0., atol=1e-10):
        raise ValueError("The registered model must reproduce all historical held-out forecasts")
    serialized = BytesIO()
    joblib.dump(model, serialized, compress=3)
    model_bytes = serialized.getvalue()
    meta = {**{key: parent[key] for key in universe.COSTS}, "universe_revision": parent["revision"],
            "expanded_revision": parent["expanded_revision"], "fit": replay["fit"], "historical_replay_clocks": len(check),
            "directional_source_sha256": source_sha, "replay_sha256": sha256(replay_raw).hexdigest(),
            "registered_at_kst": now().isoformat(), "model_sha256": sha256(model_bytes).hexdigest(),
            "arms": {arm: list(rule) for arm, rule in ARMS.items()}}
    meta["revision"] = universe.identity(meta)
    storage.save_once(path, {"metadata": meta, "model_bytes": model_bytes})
    return load(parent, path)


def closed_inputs(parent, leaders, closed, signal, read_flow):
    from score_entry_binance_candle_funded_direction_pair_choice import pair, rescore

    rows = closed.set_index("contract", verify_integrity=True)
    features = list(rescore.SCORE.expansion.FEATURES)
    additions = ("trend_efficiency4", "trend_efficiency24", "atr_pct", *rescore.liquidity.ADD_FIELDS)
    histories = {contract: rescore.measurements(read_flow(contract, signal, hours=72, min_hours=26))
                 for contract in dict.fromkeys(row["contract"] for row in leaders)}
    offers = []
    for leader in leaders:
        contract, side = leader["contract"], leader["verdict"]
        candidate = rows.loc[contract]
        history = histories[contract]
        if (candidate.signal_at != signal or candidate.market_regime != leader["market_regime"]
                or candidate.ticker != leader["ticker"] or history.index[-1] != signal - pd.Timedelta(hours=1)
                or leader["sealed_at"] != parent["decided_at"]):
            raise ValueError("Each joint input needs the same closed hour, contract and seal as its raw directional leader")
        latest = history.iloc[-1]
        offers.append({"signal_at": signal, "timestamp": pd.Timestamp(leader["fill_at"]), "complete_at": pd.Timestamp(leader["complete_at"]),
                       "block_start": signal.to_period("M").start_time, "market_regime": leader["market_regime"],
                       "contract": contract, "ticker": leader["ticker"], "verdict": side,
                       "probability": leader["probability"], "net_pct": np.nan,
                       "calendar": "forward", "scope": "forward", "cohort": "forward",
                       **candidate[features].to_dict(), **latest[list(additions)].to_dict(),
                       **{key: latest[f"{side.lower()}_{key}"] for key in rescore.liquidity.SIDE_FIELDS},
                       "log_quote_volume": np.log(candidate.typical),
                       "prior_log_odds": float(rescore.offsets(pd.Series([leader["probability"]])).iat[0]),
                       **{f"regime_{state}": float(leader["market_regime"] == state) for state in rescore.SCORE.STATES}})
    return pair(pd.DataFrame(offers)).iloc[[0]]


def setup(db):
    import score_entry_binance_candle_joint_direction_policy as adaptive

    db.executescript(SCHEMA + adaptive.SCHEMA + opportunity_paper.SCHEMA + exclusive_paper.SCHEMA + viability_paper.SCHEMA
                     + disagreement_paper.SCHEMA + four_action_paper.SCHEMA + return_scale_paper.SCHEMA
                     + price_direction_paper.SCHEMA)


def publish(db, plan, parent, closed, signal, now, exchange_clock, read_flow):
    from score_entry_binance_candle_funded_direction_pair_choice import forecast
    import score_entry_binance_candle_joint_direction_policy as adaptive

    meta = plan["metadata"]
    key = meta["revision"], signal.isoformat()

    def saved():
        return db.execute("""SELECT joint.decided_at, admission.signal_at IS NOT NULL AS admitted
                             FROM paper_calibrated_joint_direction joint LEFT JOIN paper_joint_policy_admission admission
                             ON joint.revision=admission.revision AND joint.signal_at=admission.signal_at
                             WHERE joint.revision=? AND joint.signal_at=?""", key).fetchone()

    existing = saved()
    if existing is not None:
        return {"status": "sealed_before_fill", "decided_at_kst": existing["decided_at"], "adaptive_admitted": bool(existing["admitted"])}
    entry = signal + pd.Timedelta(minutes=meta["entry_delay_minutes"])
    if not pd.Timestamp(meta["registered_at_kst"]) < signal <= now() < entry:
        return {"status": "outside_publication_window"}
    pair_seal = db.execute("SELECT decided_at FROM paper_calibrated_universe_pair WHERE revision=? AND signal_at=?",
                           (parent["revision"], key[1])).fetchone()
    if pair_seal is None:
        return {"status": "missing_raw_pair"}
    leaders = [db.execute("""SELECT * FROM calibrated_paper_signal
                             WHERE revision=? AND signal_at=? AND verdict=? AND admitted=0""",
                          (universe.side_revision(parent, side), key[1], side)).fetchone() for side in universe.SIDE_HEADS]
    exit_at = entry + pd.Timedelta(minutes=meta["hold_minutes"])
    if any(row is None or row["fill_at"] != entry.isoformat() or row["complete_at"] != exit_at.isoformat() for row in leaders):
        raise ValueError("Both raw directional leaders need the original paper fill and exit clocks")
    data = closed_inputs(pair_seal, leaders, closed, signal, read_flow)
    design = forecast(plan["model"], data)
    predicted = design.iloc[0]
    payload = json.dumps({field: float(predicted[field]) for field in FIELDS}, allow_nan=False)
    checked = max(exchange_clock(), pd.Timestamp(pair_seal["decided_at"]))
    adaptive_scan = None
    opportunity_scan = None
    exclusive_scan = None
    observations = {"viability_scan": None, "disagreement_scan": None, "return_scale_scan": None,
                    "admission_recalibration_scan": None, "raw_price_direction_scan": None}
    with db:
        db.execute("BEGIN IMMEDIATE")
        decided = max(now(), checked)
        if decided < entry:
            inserted = db.execute("INSERT OR IGNORE INTO paper_calibrated_joint_direction VALUES (?,?,?,?,?,?,?,?)",
                                  (key[0], parent["revision"], key[1], entry.isoformat(), decided.isoformat(), predicted.long_contract,
                                   predicted.short_contract, payload)).rowcount
            if inserted:
                adaptive_scan = adaptive.admit(db, key[0], design, now, decided)
                if plan.get("opportunity") is not None:
                    opportunity_scan = opportunity_paper.publish(db, plan["opportunity"], design, decided, now)
                    if plan.get("exclusive") is not None and opportunity_scan.get("paper_admitted"):
                        db.execute("SAVEPOINT exclusive_direction")
                        try:
                            exclusive_scan = exclusive_paper.publish(db, plan["exclusive"], design, opportunity_scan, now)
                        except (KeyError, TypeError, ValueError, RuntimeError, sqlite3.Error) as error:
                            db.execute("ROLLBACK TO exclusive_direction")
                            exclusive_scan = {"status": "unavailable", "detail": str(error)}
                        finally:
                            db.execute("RELEASE exclusive_direction")
                for name, observer in (("viability", viability_paper), ("disagreement", disagreement_paper)):
                    if plan.get(name) is None:
                        continue
                    db.execute("SAVEPOINT shadow_observation")
                    try:
                        observations[f"{name}_scan"] = observer.publish(db, plan[name], design, decided, now)
                    except (KeyError, TypeError, ValueError, RuntimeError, sqlite3.Error) as error:
                        db.execute("ROLLBACK TO shadow_observation")
                        observations[f"{name}_scan"] = {"status": "unavailable", "detail": str(error)}
                    finally:
                        db.execute("RELEASE shadow_observation")
                if plan.get("return_scale") is not None:
                    db.execute("SAVEPOINT return_scale_observation")
                    try:
                        observations["return_scale_scan"] = return_scale_paper.publish(db, plan["return_scale"], data, leaders, decided, now)
                    except (KeyError, TypeError, ValueError, RuntimeError, sqlite3.Error) as error:
                        db.execute("ROLLBACK TO return_scale_observation")
                        observations["return_scale_scan"] = {"status": "unavailable", "detail": str(error)}
                    finally:
                        db.execute("RELEASE return_scale_observation")
                if plan.get("admission_recalibration") is not None:
                    db.execute("SAVEPOINT admission_recalibration_observation")
                    try:
                        observations["admission_recalibration_scan"] = admission_paper.publish(
                            db, plan["admission_recalibration"], data, leaders, now)
                    except (KeyError, TypeError, ValueError, RuntimeError, sqlite3.Error) as error:
                        db.execute("ROLLBACK TO admission_recalibration_observation")
                        observations["admission_recalibration_scan"] = {"status": "unavailable", "detail": str(error)}
                    finally:
                        db.execute("RELEASE admission_recalibration_observation")
                if plan.get("raw_price_direction") is not None:
                    db.execute("SAVEPOINT raw_price_direction_observation")
                    try:
                        observations["raw_price_direction_scan"] = price_direction_paper.publish(db, plan["raw_price_direction"], data, leaders, now)
                    except (KeyError, TypeError, ValueError, RuntimeError, sqlite3.Error) as error:
                        db.execute("ROLLBACK TO raw_price_direction_observation")
                        observations["raw_price_direction_scan"] = {"status": "unavailable", "detail": str(error)}
                    finally:
                        db.execute("RELEASE raw_price_direction_observation")
        existing = saved()
    if existing is None:
        return {"status": "missed_paper_fill"}
    return {"status": "sealed_before_fill", "decided_at_kst": existing["decided_at"],
            "adaptive_admitted": bool(existing["admitted"]), "adaptive_scan": adaptive_scan,
            "opportunity_scan": opportunity_scan, "exclusive_direction_scan": exclusive_scan, **observations}


def paired_book(db, plan, parent, sides, observed, *, settled_through=None):
    meta = plan["metadata"]
    settled_through = observed if settled_through is None else settled_through
    if settled_through < observed:
        raise ValueError("The settlement cutoff cannot precede the observation cutoff")
    raw = pd.read_sql_query("""SELECT s.*, p.decided_at AS raw_decided_at
                              FROM paper_calibrated_joint_direction s LEFT JOIN paper_calibrated_universe_pair p
                              ON s.universe_revision=p.revision AND s.signal_at=p.signal_at
                              WHERE s.revision=? ORDER BY s.signal_at""", db, params=(meta["revision"],))
    for key in ("signal_at", "fill_at", "decided_at", "raw_decided_at"):
        raw[key] = pd.to_datetime(raw[key], format="ISO8601")
    if (not raw.universe_revision.eq(parent["revision"]).all() or not raw.raw_decided_at.le(raw.decided_at).all()
            or not raw.decided_at.lt(raw.fill_at).all() or not raw.signal_at.gt(pd.Timestamp(meta["registered_at_kst"])).all()):
        raise ValueError("Compare only immutable joint forecasts sealed after registration and before their original fill")
    offer = raw.drop(columns="forecast").join(pd.DataFrame.from_records(raw.forecast.map(json.loads), columns=FIELDS))
    if not np.isfinite(offer[list(FIELDS)].to_numpy(dtype=float)).all():
        raise ValueError("Every sealed forecast needs all of its original probabilities and projected payouts")
    offer = offer.loc[offer.decided_at.le(observed)].copy()
    offer["timestamp"] = offer.fill_at
    offer["block_start"] = offer.signal_at.dt.to_period("M").dt.start_time
    offer["complete_at"] = offer.timestamp + pd.Timedelta(minutes=meta["hold_minutes"])
    for side, book in sides.items():
        label = side.lower()
        rows = book.set_index("signal_at", verify_integrity=True).reindex(offer.signal_at).set_axis(offer.index)
        if (not offer[f"{label}_contract"].eq(rows.contract).all() or not rows.timestamp.eq(offer.timestamp).all()
                or not rows.complete_at.eq(offer.complete_at).all() or not rows.sealed_at.eq(offer.raw_decided_at).all()):
            raise ValueError("Each forward payout must belong to the original sealed leader and shared clock")
        if side == "LONG":
            offer["market_regime"] = rows.market_regime
        elif not offer.market_regime.eq(rows.market_regime).all():
            raise ValueError("The two settled directions must share their original market regime")
        offer[f"{label}_ticker"] = rows.ticker
        offer[f"{label}_probability"] = rows.probability
        for direction in ("long", "short"):
            name = f"p_{direction}"
            if name in rows:
                offer[f"{label}_leader_raw_{direction}_probability"] = rows[name]
        complete = offer.complete_at.le(observed) & rows.settled_at.le(settled_through)
        offer[f"{label}_net_pct"] = rows.net_pct.where(complete)
        if "opposite_net_pct" in rows:
            offer[f"{label}_opposite_net_pct"] = rows.opposite_net_pct.where(complete)
    return offer


def summarize(db, plan, parent, sides, observed, *, now=kst_now):
    from score_entry_binance_candle_funded_direction_pair_choice import SCORE, STUDY, choose
    import score_entry_binance_candle_joint_direction_policy as adaptive

    if set(sides) != set(universe.SIDE_HEADS):
        raise ValueError("Both raw directional journals are needed to review the joint forecasts")
    checked = now()
    offered = paired_book(db, plan, parent, sides, observed, settled_through=checked)
    raw = choose(offered, "raw", 0., False).set_index("signal_at")
    funded = offered.loc[offered[["long_net_pct", "short_net_pct"]].notna().all(axis=1)]

    def results(booked, ranked):
        exact = booked.loc[booked.signal_at.isin(funded.signal_at)]
        control = raw.loc[exact.signal_at]
        paid = STUDY.AUDIT.quality(exact)["verified"]
        baseline = STUDY.AUDIT.quality(control)["verified"]
        order = SCORE.REPLAY.concordance(ranked.loc[ranked.signal_at.isin(funded.signal_at)], ("market_regime", "verdict"))
        gain = exact.set_index("signal_at").net_pct - control.net_pct
        omit = {month.isoformat(): float(gain.loc[exact.block_start.ne(month).to_numpy()].sum()) for month in exact.block_start.unique()}
        due_without_funding = int(booked.complete_at.le(observed).sum()) - len(exact)
        return {"positions": len(booked), "due_without_both_funded": due_without_funding,
                "verified": paid, "raw_same_clocks": baseline, "net_delta_same_clocks_pct": float(gain.sum()),
                "losses_avoided": baseline["losses"] - paid["losses"], "net_delta_omitting_each_month_pct": omit,
                "score_order": order, "passes_55_net_and_score": bool(
                    due_without_funding == 0 and STUDY.frontier.robust_at_cost(exact) and order["ordering_supported"])}

    comparisons = {}
    for arm, (model, payoff_gate) in ARMS.items():
        scored = choose(offered, model, TARGET, payoff_gate)
        booked = STUDY.AUDIT.execute(scored.loc[scored.admitted], "probability")
        ranked = STUDY.AUDIT.execute(scored, "probability")
        comparisons[arm] = {"overall": results(booked, ranked), "by_regime": {
            state: results(booked.loc[booked.market_regime.eq(state)], ranked.loc[ranked.market_regime.eq(state)])
            for state in SCORE.STATES}}
    recent = None
    if not offered.empty:
        last = offered.iloc[-1]
        recent = {"signal_at_kst": last.signal_at.isoformat(), "decided_at_kst": last.decided_at.isoformat(),
                  **{key: last[key] for key in ("market_regime", "long_contract", "short_contract")},
                  **{field: float(last[field]) for field in FIELDS}}
    revision = plan["metadata"]["revision"]
    policy = adaptive.review(db, revision, ARMS, offered, checked)
    try:
        raw_book = STUDY.AUDIT.execute(raw.loc[raw.probability.ge(TARGET)].reset_index(), "probability")
        four_action = four_action_paper.summarize(db, revision, offered, raw_book, observed, checked)
    except (KeyError, TypeError, ValueError, pd.errors.DatabaseError, sqlite3.Error) as error:
        four_action = {"status": "unavailable", "detail": str(error)}
    score_observations = {}
    for name, reference in (("return_scale", None), ("admission_recalibration", plan.get("return_scale"))):
        report = {"status": "not_registered"}
        if f"{name}_error" in plan:
            report = {"status": "unavailable", "detail": plan[f"{name}_error"]}
        elif plan.get(name) is not None:
            try:
                report = return_scale_paper.summarize(db, plan[name], offered, observed, checked, reference=reference)
            except (KeyError, TypeError, ValueError, pd.errors.DatabaseError, sqlite3.Error) as error:
                report = {"status": "unavailable", "detail": str(error)}
        score_observations[f"{name}_observer"] = report
    raw_price = {"status": "not_registered"}
    if "raw_price_direction_error" in plan:
        raw_price = {"status": "unavailable", "detail": plan["raw_price_direction_error"]}
    elif plan.get("raw_price_direction") is not None:
        try:
            raw_price = price_direction_paper.summarize(db, plan["raw_price_direction"], parent, offered, observed, checked, update_policy=True)
        except (KeyError, TypeError, ValueError, pd.errors.DatabaseError, sqlite3.Error) as error:
            raw_price = {"status": "unavailable", "detail": str(error)}
    trial = {"status": "not_registered"}
    if "opportunity_error" in plan:
        trial = {"status": "unavailable", "detail": plan["opportunity_error"]}
    elif plan.get("opportunity") is not None:
        try:
            trial = opportunity_paper.summarize(db, plan["opportunity"], offered, observed)
        except (KeyError, TypeError, ValueError, pd.errors.DatabaseError) as error:
            trial = {"status": "unavailable", "detail": str(error)}
    exclusive = {"status": "not_registered"}
    if "exclusive_error" in plan:
        exclusive = {"status": "unavailable", "detail": plan["exclusive_error"]}
    elif plan.get("exclusive") is not None:
        try:
            exclusive = exclusive_paper.summarize(db, plan["exclusive"], offered, observed)
        except (KeyError, TypeError, ValueError, pd.errors.DatabaseError) as error:
            exclusive = {"status": "unavailable", "detail": str(error)}
    observations = {}
    for name, observer, options in (("viability", viability_paper, {"anchor": plan.get("opportunity")}), ("disagreement", disagreement_paper, {})):
        result = {"status": "not_registered"}
        if f"{name}_error" in plan:
            result = {"status": "unavailable", "detail": plan[f"{name}_error"]}
        elif plan.get(name) is not None:
            try:
                result = observer.summarize(db, plan[name], offered, observed, **options)
            except (KeyError, TypeError, ValueError, pd.errors.DatabaseError) as error:
                result = {"status": "unavailable", "detail": str(error)}
        observations[f"{name}_observer"] = result
    return {"status": "observing", "mode": "paper_only", "revision": revision,
            "registered_at_kst": plan["metadata"]["registered_at_kst"], "decisions_before_fill": len(offered),
            "both_directions_funded": len(funded), "verified_through_kst": checked.isoformat(), "recent": recent, "comparisons": comparisons,
            "opportunity_filter": trial,
            "exclusive_direction_comparison": exclusive,
            "four_action_observation": four_action,
            "raw_price_direction_observer": raw_price,
            **score_observations,
            **observations,
            "adaptive_thresholds": {**policy, "paper_positions": adaptive.realized(db, revision, offered, observed, checked)}}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", required=True)
    args = parser.parse_args()
    parent = joblib.load(universe.PLAN)["metadata"]
    saved = register(parent)
    print(json.dumps(saved["metadata"], ensure_ascii=False), flush=True)
