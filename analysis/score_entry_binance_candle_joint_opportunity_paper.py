"""Prospectively compare the historical opportunity filter on the frozen paper forecasts."""

from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_universe_calibration_paper as universe
from score_entry_net_policy_audit import ROOT, TARGET, kst_now


PLAN = ROOT / "results/.cache/binance_joint_opportunity_paper.joblib"
SOURCE = ROOT / "results/score_entry_binance_candle_funded_joint_opportunity.json"
FLOOR = .75
MODEL = "joint_tree"
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_joint_opportunity_decision (
    revision TEXT NOT NULL,
    joint_revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    decided_at TEXT NOT NULL,
    fill_at TEXT NOT NULL,
    complete_at TEXT NOT NULL,
    contract TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('LONG', 'SHORT')),
    probability REAL NOT NULL CHECK (probability BETWEEN 0 AND 1),
    opportunity REAL NOT NULL CHECK (opportunity BETWEEN 0 AND 1),
    admitted INTEGER NOT NULL CHECK (admitted IN (0, 1)),
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (joint_revision, signal_at) REFERENCES paper_calibrated_joint_direction(revision, signal_at),
    CHECK (signal_at <= decided_at AND decided_at < fill_at AND fill_at < complete_at),
    CHECK (admitted = 0 OR (probability >= 0.55 AND opportunity >= 0.75))
);
"""


def load(parent, path=PLAN):
    if not path.is_file():
        return None
    seal = joblib.load(path)
    if (seal["revision"] != universe.identity(seal) or seal["joint_revision"] != parent["revision"]
            or any(seal[key] != parent[key] for key in universe.COSTS) or seal["score_floor"] != TARGET
            or seal["opportunity_floor"] != FLOOR or seal["model"] != MODEL
            or pd.Timestamp(seal["registered_at_kst"]) <= pd.Timestamp(parent["registered_at_kst"])):
        raise ValueError("The opportunity comparison needs its frozen original model, costs and publication time")
    return seal


def register(parent, *, path=PLAN, source=SOURCE, now=kst_now):
    if path.is_file():
        return load(parent, path)
    raw = source.read_bytes()
    study = json.loads(raw)
    if (study["status"] != "settled" or study["expanded_revision"] != parent["expanded_revision"]
            or study["fit"] != parent["fit"] or any(study[key] != parent[key] for key in universe.COSTS)
            or study["references"]["directional_sha256"] != parent["directional_source_sha256"]
            or study["references"]["extremes_sha256"] != parent["replay_sha256"]
            or set(study["heldout_results"]) != {"earlier_2026", "disjoint_2026"}):
        raise ValueError("Use only the two full held-out opportunity tapes for this precise frozen joint model")
    prior = {}
    for calendar, result in study["heldout_results"].items():
        test = result["all"]["fixed"][f"{FLOOR:.2f}"]
        paid = test["paid"]
        if paid["sum_net_pct"] <= 0. or test["net_delta_at_same_count_pct"] <= 0.:
            raise ValueError("Both archives must reproduce the original opportunity filter's profit comparison")
        prior[calendar] = {key: paid[key] for key in ("n", "wins", "win_pct", "sum_net_pct")}
    receipt = {**{key: parent[key] for key in universe.COSTS}, "model": MODEL, "opportunity_floor": FLOOR,
               "joint_revision": parent["revision"], "registered_at_kst": now().isoformat(),
               "historical_source_sha256": sha256(raw).hexdigest(), "historical_comparison": prior}
    receipt["revision"] = universe.identity(receipt)
    storage.save_once(path, receipt)
    return load(parent, path)


def publish(db, seal, forecast, forecast_seal, now):
    from score_entry_binance_candle_funded_joint_opportunity import opportunity
    from score_entry_binance_candle_funded_direction_pair_choice import choose

    first = forecast.iloc[0]
    if not pd.Timestamp(seal["registered_at_kst"]) < first.signal_at:
        return {"status": "outside_publication_window"}
    winner = choose(forecast, MODEL, TARGET, False).iloc[0]
    offered = float(opportunity(forecast).iat[0])
    valid = bool(winner.admitted and offered >= FLOOR)
    decided = max(now(), forecast_seal)
    if not first.signal_at <= decided < first.timestamp:
        return {"status": "missed_paper_fill"}
    key = seal["revision"], first.signal_at.isoformat()
    db.execute("""INSERT OR IGNORE INTO paper_joint_opportunity_decision
                  SELECT ?,?,?,?,?,?,?,?,?,?,? AND NOT EXISTS (
                    SELECT 1 FROM paper_joint_opportunity_decision
                    WHERE revision=? AND admitted=1 AND fill_at<? AND complete_at>?)""",
               (key[0], seal["joint_revision"], key[1], decided.isoformat(), first.timestamp.isoformat(), first.complete_at.isoformat(),
                winner.contract, winner.verdict, float(winner.probability), offered, int(valid), key[0],
                first.complete_at.isoformat(), first.timestamp.isoformat()))
    saved = db.execute("SELECT probability,opportunity,admitted FROM paper_joint_opportunity_decision WHERE revision=? AND signal_at=?",
                       key).fetchone()
    return {"status": "sealed_before_fill", "probability": saved["probability"], "opportunity": saved["opportunity"],
            "passed_probability_cuts": valid, "paper_admitted": bool(saved["admitted"])}


def summarize(db, seal, offers, observed):
    from score_entry_binance_candle_funded_joint_opportunity import opportunity
    from score_entry_binance_candle_funded_direction_pair_choice import PAYOFFS, SCORE, STUDY, choose

    raw = pd.read_sql_query("""SELECT signal_at,decided_at AS trial_decided_at,fill_at AS trial_fill_at,complete_at AS trial_complete_at,
                                    contract AS trial_contract,verdict AS trial_side,probability AS trial_probability,opportunity,admitted AS trial_admitted
                              FROM paper_joint_opportunity_decision WHERE revision=? AND joint_revision=? AND decided_at<=?
                              ORDER BY signal_at""", db, params=(seal["revision"], seal["joint_revision"], observed.isoformat()))
    for field in ("signal_at", "trial_decided_at", "trial_fill_at", "trial_complete_at"):
        raw[field] = pd.to_datetime(raw[field], format="ISO8601")
    sample = raw.merge(offers, on="signal_at", validate="one_to_one")
    selected = choose(sample, MODEL, TARGET, False)
    if (len(sample) != len(raw) or not sample.signal_at.gt(pd.Timestamp(seal["registered_at_kst"])).all()
            or not sample.trial_decided_at.ge(sample.decided_at).all() or not sample.trial_decided_at.lt(sample.timestamp).all()
            or not sample.trial_fill_at.eq(sample.timestamp).all()
            or not sample.trial_complete_at.eq(sample.complete_at).all() or not sample.trial_contract.eq(selected.contract).all()
            or not sample.trial_side.eq(selected.verdict).all() or not sample.trial_probability.eq(selected.probability).all()
            or not np.allclose(sample.opportunity.to_numpy(dtype=float), opportunity(sample).to_numpy(dtype=float), atol=1e-12, rtol=0.)):
        raise ValueError("Every opportunity decision must match the post-registration, before-fill joint forecast")
    qualified = selected.admitted & sample.opportunity.ge(FLOOR)
    expected = STUDY.AUDIT.execute(selected.loc[qualified], "probability")
    trial = selected.loc[selected.trial_admitted.eq(1)]
    if set(expected.signal_at) != set(trial.signal_at):
        raise ValueError("The opportunity journal must honor the original single-slot capacity")
    baseline = STUDY.AUDIT.execute(selected.loc[selected.admitted], "probability")

    def stats(rows):
        exact = rows.dropna(subset=list(PAYOFFS))
        due = int(rows.complete_at.le(observed).sum())
        losses = exact.net_pct.le(0.)
        other_won = exact[list(PAYOFFS)].max(axis=1).gt(0.)
        rank = SCORE.REPLAY.concordance(exact, ("verdict", "market_regime"))
        return {"booked": len(rows), "due_without_both_funded": due - len(exact), "verified": STUDY.AUDIT.quality(exact)["verified"],
                "both_lost": int((losses & ~other_won).sum()), "other_direction_won": int((losses & other_won).sum()),
                "score_order": rank, "passes_55_net_and_order": bool(due == len(exact) and
                    STUDY.frontier.robust_at_cost(exact) and rank["ordering_supported"])}

    return {**seal, "status": "observing", "mode": "paper_only", "decisions_before_fill": len(sample),
            "at_both_probability_cuts": int(qualified.sum()), "overall": {"original_55": stats(baseline), "opportunity_75": stats(trial)},
            "by_regime": {state: {"original_55": stats(baseline.loc[baseline.market_regime.eq(state)]),
                                 "opportunity_75": stats(trial.loc[trial.market_regime.eq(state)])} for state in SCORE.STATES}}


if __name__ == "__main__":
    import argparse
    import score_entry_binance_candle_joint_direction_shadow as joint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", required=True)
    parser.parse_args()
    parent = joint.load(joblib.load(universe.PLAN)["metadata"])
    if parent is None:
        raise ValueError("Register the frozen joint directional forecast first")
    print(json.dumps(register(parent["metadata"]), ensure_ascii=False), flush=True)
