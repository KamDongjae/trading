"""Observe the preregistered downside veto on new funded paper signals."""

import argparse
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_adaptive_paper as adaptive
import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_funded_liquidity_loss_score as liquidity
from score_entry_net_policy_audit import ROOT, kst_now


PLAN = ROOT / "results/.cache/binance_paid_loss_veto_paper.joblib"
SIDES = ("LONG", "SHORT")
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_paid_loss_veto_forecast (
    revision TEXT NOT NULL,
    expanded_revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    decided_at TEXT NOT NULL CHECK (decided_at >= signal_at),
    complete_at TEXT NOT NULL,
    severe_probability REAL NOT NULL CHECK (severe_probability BETWEEN 0 AND 1),
    risk_ceiling REAL NOT NULL CHECK (risk_ceiling BETWEEN 0 AND 1),
    control_admitted INTEGER NOT NULL CHECK (control_admitted IN (0, 1)),
    veto_admitted INTEGER NOT NULL CHECK (veto_admitted IN (0, 1)),
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (expanded_revision, signal_at) REFERENCES paper_expanded_direction_pair(revision, signal_at),
    CHECK (veto_admitted=0 OR severe_probability<=risk_ceiling)
);
"""


def band_probabilities(models, features, pooled, prior_share, rows, side):
    model, classes = models[side]
    probability = np.zeros((len(rows), 3))
    if model is None:
        probability[:, classes[0]] = 1.
    else:
        with threadpool_limits(limits=1):
            probability[:, list(classes)] = model.predict_proba(rows[features])
    return (1. - prior_share) * probability + prior_share * np.asarray(pooled)


def identity(metadata, models):
    return joblib.hash(({key: value for key, value in metadata.items() if key != "revision"}, models))


def load(parent, path=PLAN):
    if not path.is_file():
        return None
    plan = joblib.load(path)
    meta, models = plan["metadata"], plan["models"]
    proof = meta["fit"]
    if (identity(meta, models) != meta["revision"] or parent["revision"] != meta["expanded_revision"] or meta["features"] != parent["features"]
            or any(meta[key] != parent[key] for key in ("score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes"))
            or not pd.Timestamp(proof["latest_exit_kst"]) < pd.Timestamp(proof["cutoff_kst"]) < pd.Timestamp(meta["registered_at_kst"])
            or set(meta["ceilings"]) != {f"{state}/{side}" for state in adaptive.STATES for side in SIDES}
            or any(not 0. <= cap <= 1. for cap in meta["ceilings"].values()) or set(models) != set(SIDES)):
        raise ValueError("The downside observation needs the frozen risk model, complete thresholds and matching win-score revision")
    return plan


def register(path=PLAN, *, now=kst_now):
    from score_entry_binance_candle_funded_paid_loss_veto import OUT, SCORE, REPLAY, training, fit_risk

    _, registered, _ = SCORE.expansion.TOP.pairs.inputs(SCORE.expansion.TOP.pairs.paper.PLAN)
    locked = training.paper.load(registered["metadata"])
    if locked is None:
        raise ValueError("Register the expanded win-score model before the downside observation")
    parent = locked["metadata"]
    if path.is_file():
        return load(parent, path)
    raw = OUT.read_bytes()
    report = json.loads(raw)
    settings, sources, _, original, pool = SCORE.study_data()
    early, _, _, timing = SCORE.chronological_sets(original, pool)
    if (report["status"] != "settled" or report["expanded_revision"] != parent["revision"]
            or any(report[key] != settings[key] for key in ("revision", *SCORE.COSTS))
            or any(report["sources"][key] != value for key, value in sources.items())):
        raise ValueError("The downside observation must reproduce the audited same-cost study")
    extra, receipt = training.additional_features(settings, sources, timing, early, pool)
    models, proof = fit_risk(pd.concat([pool, extra], ignore_index=True), REPLAY.BEFORE_2026)
    if report["additional_training"]["sha256"] != receipt["sha256"] or proof != report["fit"]["before_2026"]:
        raise ValueError("The paid-label input and final fit differ from the evaluated study")
    caps = report["cutoffs"]["registered_training"]["severe_probability"]
    meta = {**{key: parent[key] for key in SCORE.COSTS}, "expanded_revision": parent["revision"], "features": parent["features"],
            "registered_at_kst": now().isoformat(), "fit": proof, "ceilings": {key: value["cutoff"] for key, value in caps.items()},
            "study_sha256": sha256(raw).hexdigest()}
    meta["revision"] = identity(meta, models)
    storage.save_once(path, {"metadata": meta, "models": models})
    return load(parent, path)


def publish(db, plan, features, signal, now, exchange_clock):
    meta = plan["metadata"]
    key = meta["revision"], signal.isoformat()

    def saved():
        return db.execute("""SELECT decided_at,severe_probability,risk_ceiling,control_admitted,veto_admitted
                             FROM paper_paid_loss_veto_forecast WHERE revision=? AND signal_at=?""", key).fetchone()

    entry = saved()
    if entry is not None:
        return {"status": "sealed_before_fill", **dict(entry)}
    offer = db.execute("""SELECT pair.paired_at,s.fill_at,s.complete_at,s.market_regime,s.contract,s.verdict,s.probability
                         FROM paper_expanded_direction_pair pair JOIN calibrated_paper_signal s
                           ON s.revision=pair.revision AND s.signal_at=pair.signal_at
                         WHERE pair.revision=? AND pair.signal_at=? AND s.sealed_at<=pair.paired_at AND pair.paired_at<s.fill_at""",
                       (meta["expanded_revision"], key[1])).fetchone()
    if (offer is None or signal <= pd.Timestamp(meta["registered_at_kst"])
            or not signal <= now() < pd.Timestamp(offer["fill_at"])):
        return {"status": "outside_publication_window"}
    if len(features) != 1 or tuple(features[["signal_at", "contract", "market_regime"]].iloc[0]) != (
            signal, offer["contract"], offer["market_regime"]):
        raise ValueError("The risk forecast must use the closed features of the same paired contract")
    side = offer["verdict"]
    proof = meta["fit"]
    probability = band_probabilities(plan["models"], meta["features"], proof["pooled_band_prior"], proof["pooled_prior_share"], features, side)
    risk = float(probability[0, 1:].sum())
    ceiling = meta["ceilings"][f"{offer['market_regime']}/{side}"]
    eligible = offer["probability"] >= meta["score_floor"]
    decided = max(now(), exchange_clock(), pd.Timestamp(offer["paired_at"]))
    if not np.isfinite(risk) or not 0. <= risk <= 1.:
        raise ValueError("The risk model produced an invalid loss probability")
    if decided >= pd.Timestamp(offer["fill_at"]):
        return {"status": "missed_paper_fill"}
    with db:
        db.execute("""INSERT OR IGNORE INTO paper_paid_loss_veto_forecast VALUES (?,?,?,?,?,?,?,
                      ? AND NOT EXISTS (SELECT 1 FROM paper_paid_loss_veto_forecast p WHERE p.revision=? AND p.control_admitted=1
                                        AND p.complete_at>? AND p.signal_at<?),
                      ? AND NOT EXISTS (SELECT 1 FROM paper_paid_loss_veto_forecast p WHERE p.revision=? AND p.veto_admitted=1
                                        AND p.complete_at>? AND p.signal_at<?))""",
                   (key[0], meta["expanded_revision"], key[1], decided.isoformat(), offer["complete_at"], risk, ceiling,
                    int(eligible), key[0], offer["fill_at"], key[1], int(eligible and risk <= ceiling), key[0], offer["fill_at"], key[1]))
        entry = saved()
    return {"status": "sealed_before_fill", **dict(entry)}


def summarize(db, plan, paired, observed, as_of):
    meta = plan["metadata"]
    seals = pd.read_sql_query("""SELECT signal_at,decided_at,severe_probability,risk_ceiling,control_admitted,veto_admitted
                                 FROM paper_paid_loss_veto_forecast WHERE revision=? AND expanded_revision=? ORDER BY signal_at""",
                              db, params=(meta["revision"], meta["expanded_revision"]))
    for field in ("signal_at", "decided_at"):
        seals[field] = pd.to_datetime(seals[field], format="ISO8601")
    seals = seals.loc[seals.decided_at.le(as_of)]
    rows = paired.merge(seals, on="signal_at", validate="one_to_one").assign(cohort="prospective_paid_loss_veto")
    if (len(rows) != len(seals) or not (rows.decided_at.ge(rows.paired_at) & rows.decided_at.lt(rows.timestamp)).all()
            or not rows.signal_at.gt(pd.Timestamp(meta["registered_at_kst"])).all()):
        raise ValueError("The prospective comparison needs every original pre-fill decision and paired settlement")

    def sample(book):
        due = book.loc[book.complete_at.le(observed)]
        exact = due.dropna(subset=["net_pct"])
        return {"admitted": len(book), "awaiting_four_hours": len(book) - len(due), "unverified": len(due) - len(exact),
                "paid": adaptive.audit.quality(exact)["verified"], "score_order": adaptive.ordering.concordance(exact, ("market_regime", "verdict"))}

    def outcomes(offers):
        baseline = offers.loc[offers.control_admitted.eq(1)].sort_values("timestamp")
        filtered = offers.loc[offers.veto_admitted.eq(1)].sort_values("timestamp")
        if any(book.complete_at.shift().gt(book.timestamp).any() or not book.probability.ge(meta["score_floor"]).all() for book in (baseline, filtered)):
            raise ValueError("Every registered comparison arm must respect the same score floor and one four-hour slot")
        mature_veto = filtered.loc[filtered.complete_at.le(observed)]
        control = baseline.loc[baseline.complete_at.le(observed)]
        groups = list(liquidity.GROUPS)
        required = mature_veto.groupby(groups).size()
        available = control.groupby(groups).size().reindex(required.index, fill_value=0)
        quotas = available.clip(upper=required).rename("matched_count")
        ranked = mature_veto.sort_values(["probability", "timestamp"], ascending=[False, True]).join(quotas, on=groups)
        matched = ranked.loc[ranked.groupby(groups).cumcount().lt(ranked.matched_count)]
        match = None
        result = sample(filtered)
        if len(matched):
            benchmark = liquidity.original_at_selected_counts(control, matched)
            if benchmark.net_pct.notna().all() and matched.net_pct.notna().all():
                match = liquidity.contrast(matched, benchmark)
        passed = bool(match and match["passes_profit_win_floor_and_month_omissions"] and match["severe_losses_avoided"] > 0
                      and adaptive.frontier.robust_at_cost(mature_veto) and adaptive.frontier.robust_at_cost(matched)
                      and result["score_order"]["ordering_supported"])
        return {"sealed_pairs": len(offers), "at_score_floor": int(offers.probability.ge(meta["score_floor"]).sum()),
                "rejected_for_loss_risk": int((offers.probability.ge(meta["score_floor"]) & offers.severe_probability.gt(offers.risk_ceiling)).sum()),
                "fixed_55": sample(baseline), "loss_veto": result, "matched_positions": len(matched),
                "same_count_comparison": match, "passes_forward_validation": passed}

    return {"status": "observing", "revision": meta["revision"], "registered_at_kst": meta["registered_at_kst"],
            "score_floor": meta["score_floor"], "verification_as_of_kst": as_of.isoformat(), "decisions_before_fill": len(seals),
            "overall": outcomes(rows), "by_regime": {state: outcomes(rows.loc[rows.market_regime.eq(state)]) for state in adaptive.STATES}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", required=True, action="store_true")
    parser.parse_args()
    print(json.dumps(register()["metadata"], allow_nan=False), flush=True)
