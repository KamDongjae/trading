"""Seal the cost-to-volatility opportunity forecasts for untouched paper hours."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_universe_calibration_paper as universe
from score_entry_net_policy_audit import ROOT, TARGET, kst_now


PLAN = ROOT / "results/.cache/binance_joint_viability_paper.joblib"
MODEL = "direct_cost_geometry"
FLOOR = .75
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_joint_viability_forecast (
    revision TEXT NOT NULL,
    joint_revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    decided_at TEXT NOT NULL,
    fill_at TEXT NOT NULL,
    probability_any REAL NOT NULL CHECK (probability_any BETWEEN 0 AND 1),
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (joint_revision, signal_at) REFERENCES paper_calibrated_joint_direction(revision, signal_at),
    CHECK (signal_at <= decided_at AND decided_at < fill_at)
);
"""


def load(parent, path=PLAN):
    if not path.is_file():
        return None
    saved = joblib.load(path)
    meta = saved["metadata"]
    content = saved["model_bytes"]
    if (meta["revision"] != universe.identity(meta) or meta["joint_revision"] != parent["revision"]
            or meta["model"] != MODEL or meta["opportunity_floor"] != FLOOR or meta["fit"] != parent["fit"]
            or any(meta[key] != parent[key] for key in universe.COSTS) or sha256(content).hexdigest() != meta["model_sha256"]
            or pd.Timestamp(meta["registered_at_kst"]) <= pd.Timestamp(parent["registered_at_kst"])):
        raise ValueError("The opportunity observer requires the exact original joint forecasts, timestamps and costs")
    return {"metadata": meta, "model": joblib.load(BytesIO(content))}


def register(parent, *, path=PLAN, now=kst_now):
    import score_entry_binance_candle_funded_joint_viability as study

    if path.is_file():
        return load(parent, path)
    raw = study.OUT.read_bytes()
    report = json.loads(raw)
    if (report["status"] != "settled" or report["joint_revision"] != parent["revision"] or report["fit"] != parent["fit"]
            or report["expanded_revision"] != parent["expanded_revision"] or any(report[key] != parent[key] for key in universe.COSTS)
            or any(report["sources"][key] != parent[key] for key in ("directional_source_sha256", "replay_sha256"))
            or set(report["heldout_results"]) != set(study.PRIOR.CALENDARS[1:])):
        raise ValueError("The archived opportunity study must follow the same frozen parent and two held-out calendars")
    _, earlier, held = study.study_book(parent)
    fitted = study.fit_direct(earlier, study.INPUTS[MODEL])
    cut = f"{FLOOR:.2f}"
    history = {}
    for name, rows in held.groupby("calendar"):
        book = report["heldout_results"][name]["all"]
        original = book[study.BASE][cut]["opportunity_brier"]
        revised = book[MODEL][cut]["opportunity_brier"]
        predicted = study.predict_direct(fitted, rows)
        reproduced = float((predicted - study.label(rows)).pow(2).mean())
        if not 0. <= revised < original or not np.isclose(reproduced, revised, atol=1e-10, rtol=0.):
            raise ValueError("Freeze the opportunity fit only if it reproduces the lower held-out prediction error in both archives")
        history[name] = {"clocks": len(rows), "original_brier": original, "trial_brier": revised,
                         "passed_win_and_profit": book[MODEL][cut]["passes_55_and_both_controls"]}
    serialized = BytesIO()
    joblib.dump(fitted, serialized, compress=3)
    content = serialized.getvalue()
    meta = {**{key: parent[key] for key in universe.COSTS}, "joint_revision": parent["revision"], "model": MODEL,
            "opportunity_floor": FLOOR, "fit": parent["fit"], "registered_at_kst": now().isoformat(),
            "historical_source_sha256": sha256(raw).hexdigest(), "historical_validation": history,
            "model_sha256": sha256(content).hexdigest()}
    meta["revision"] = universe.identity(meta)
    storage.save_once(path, {"metadata": meta, "model_bytes": content})
    return load(parent, path)


def publish(db, plan, forecast, forecast_seal, now):
    import score_entry_binance_candle_funded_joint_viability as study

    meta = plan["metadata"]
    row = forecast.iloc[0]
    if not pd.Timestamp(meta["registered_at_kst"]) < row.signal_at:
        return {"status": "outside_publication_window"}
    chance = study.predict_direct(plan["model"], study.cost_geometry(forecast, meta))
    decided = max(now(), forecast_seal)
    if not row.signal_at <= decided < row.timestamp:
        return {"status": "missed_paper_fill"}
    key = meta["revision"], row.signal_at.isoformat()
    db.execute("INSERT OR IGNORE INTO paper_joint_viability_forecast VALUES (?,?,?,?,?,?)",
               (key[0], meta["joint_revision"], key[1], decided.isoformat(), row.timestamp.isoformat(), float(chance.iat[0])))
    sealed = db.execute("SELECT decided_at, probability_any FROM paper_joint_viability_forecast WHERE revision=? AND signal_at=?", key).fetchone()
    adjusted = study.replace_opportunity(forecast, MODEL, pd.Series(sealed["probability_any"], index=forecast.index))
    selected = study.CHOICE.choose(adjusted, MODEL, TARGET, False).iloc[0]
    return {"status": "sealed_before_fill", "decided_at_kst": sealed["decided_at"], "trial_opportunity": sealed["probability_any"],
            "trial_side_score": float(selected.probability), "trial_qualified": bool(selected.admitted and sealed["probability_any"] >= FLOOR)}


def summarize(db, plan, offers, observed, *, anchor):
    import score_entry_binance_candle_funded_joint_viability as study

    meta = plan["metadata"]
    raw = pd.read_sql_query("""SELECT signal_at,decided_at AS trial_seal,fill_at AS trial_fill,probability_any
                               FROM paper_joint_viability_forecast WHERE revision=? AND joint_revision=? AND decided_at<=?
                               ORDER BY signal_at""", db, params=(meta["revision"], meta["joint_revision"], observed.isoformat()))
    for field in ("signal_at", "trial_seal", "trial_fill"):
        raw[field] = pd.to_datetime(raw[field], format="ISO8601")
    sample = raw.merge(offers, on="signal_at", validate="one_to_one")
    if (len(sample) != len(raw) or not sample.signal_at.gt(pd.Timestamp(meta["registered_at_kst"])).all()
            or not sample.decided_at.le(sample.trial_seal).all() or not sample.trial_seal.lt(sample.trial_fill).all()
            or not sample.trial_fill.eq(sample.timestamp).all()):
        raise ValueError("Each new score must match the original two leaders and their post-registration, before-fill clock")
    adjusted = study.replace_opportunity(sample, MODEL, sample.probability_any)
    actual = study.CHOICE.choose(adjusted, study.BASE, TARGET, False)
    trial = study.CHOICE.choose(adjusted, MODEL, TARGET, False)
    if not actual.verdict.equals(trial.verdict):
        raise ValueError("An opportunity trial cannot change the direction of the original forecast")
    common = sample.assign(original_any=study.OPPORTUNITY(sample))
    paid_pairs = common.dropna(subset=list(study.CHOICE.PAYOFFS))
    latest = None
    if len(common):
        first = common.iloc[-1]
        latest = {"signal_at_kst": first.signal_at.isoformat(), "sealed_at_kst": first.trial_seal.isoformat(),
                  "regime": first.market_regime, "original_opportunity": float(first.original_any), "trial_opportunity": float(first.probability_any),
                  "contract": actual.contract.iat[-1], "direction": actual.verdict.iat[-1], "original_side_score": float(actual.probability.iat[-1]),
                  "trial_side_score": float(trial.probability.iat[-1])}
    if anchor is None or anchor["joint_revision"] != meta["joint_revision"] or anchor["opportunity_floor"] != FLOOR:
        raise ValueError("The opportunity observer needs the original single-slot paper allocations")
    allocations = pd.read_sql_query("""SELECT signal_at,fill_at,complete_at,contract,verdict,probability
                                        FROM paper_joint_opportunity_decision
                                        WHERE revision=? AND joint_revision=? AND admitted=1 AND decided_at<=?""", db,
                                    params=(anchor["revision"], meta["joint_revision"], observed.isoformat()))
    for field in ("signal_at", "fill_at", "complete_at"):
        allocations[field] = pd.to_datetime(allocations[field], format="ISO8601")
    registered = pd.Timestamp(meta["registered_at_kst"])
    inherited = allocations.loc[allocations.signal_at.le(registered) & allocations.complete_at.gt(registered), "complete_at"].max()
    future_allocations = allocations.loc[allocations.signal_at.gt(registered)]
    matched = future_allocations.set_index("signal_at").reindex(actual.signal_at).set_axis(actual.index)
    original_book = actual.loc[matched.fill_at.notna()]
    expected = matched.loc[original_book.index]
    if not all(expected[original].eq(original_book[current]).all() for original, current in (
        ("fill_at", "timestamp"), ("complete_at", "complete_at"), ("contract", "contract"), ("verdict", "verdict"), ("probability", "probability")
    )):
        raise ValueError("The baseline must match the original sealed contract, probability, and paper allocation")
    missing = future_allocations.loc[~future_allocations.signal_at.isin(original_book.signal_at)].merge(
        offers[["signal_at", "market_regime"]], on="signal_at", how="left", validate="one_to_one")
    clear_after = registered if pd.isna(inherited) else inherited
    qualified = trial.admitted & sample.probability_any.ge(FLOOR) & trial.timestamp.ge(clear_after)
    trial_book = study.STUDY.AUDIT.execute(trial.loc[qualified], "probability")

    def positions(rows, uncovered=0):
        paid = rows.dropna(subset=list(study.CHOICE.PAYOFFS))
        rank = study.SCORE.REPLAY.concordance(paid, ("market_regime", "verdict"))
        due = int(rows.complete_at.le(observed).sum())
        return {"booked": len(rows), "unpaired_original_admissions": uncovered, "due_without_both_funded": due - len(paid),
                "verified": study.STUDY.AUDIT.quality(paid)["verified"], "score_order": rank,
                "passes_55_net_and_order": bool(uncovered == 0 and due == len(paid) and study.STUDY.frontier.robust_at_cost(paid)
                                                and rank["ordering_supported"])}

    groups = {}
    for state in study.STATES:
        outcomes = study.scope(paid_pairs, state)
        label = study.label(outcomes)
        uncovered = len(study.scope(missing, state))
        groups[state] = {"decisions": len(study.scope(common, state)), "funded_pairs": len(outcomes),
                         "original_brier": float((outcomes.original_any - label).pow(2).mean()) if len(outcomes) else None,
                         "trial_brier": float((outcomes.probability_any - label).pow(2).mean()) if len(outcomes) else None,
                         "original_075": positions(study.scope(original_book, state), uncovered),
                         "trial_075": positions(study.scope(trial_book, state))}
    return {**meta, "status": "observing", "mode": "shadow_only", "latest": latest,
            "inherited_position_until_kst": None if pd.isna(inherited) else inherited.isoformat(),
            "overall": groups.pop("all"), "by_regime": groups}


if __name__ == "__main__":
    import argparse

    import score_entry_binance_candle_joint_direction_shadow as joint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", required=True)
    parser.parse_args()
    parent = joint.load(joblib.load(universe.PLAN)["metadata"])
    if parent is None:
        raise ValueError("Register the original paired paper forecast first")
    print(json.dumps(register(parent["metadata"])["metadata"], ensure_ascii=False), flush=True)
