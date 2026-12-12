"""Record only the alternate direction on the frozen opportunity paper clocks."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_universe_calibration_paper as universe
from score_entry_net_policy_audit import ROOT, TARGET, kst_now


PLAN = ROOT / "results/.cache/binance_joint_exclusive_direction_paper.joblib"
SOURCE = ROOT / "results/score_entry_binance_candle_funded_joint_exclusive_direction.json"
MODEL = "exclusive"
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_joint_exclusive_direction (
    revision TEXT NOT NULL,
    opportunity_revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    decided_at TEXT NOT NULL,
    fill_at TEXT NOT NULL,
    long_probability REAL NOT NULL CHECK (long_probability BETWEEN 0 AND 1),
    short_probability REAL NOT NULL CHECK (short_probability BETWEEN 0 AND 1),
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (opportunity_revision, signal_at) REFERENCES paper_joint_opportunity_decision(revision, signal_at),
    CHECK (signal_at <= decided_at AND decided_at < fill_at)
);
"""


def load(parent, opportunity, path=PLAN):
    if opportunity is None or not path.is_file():
        return None
    saved = joblib.load(path)
    meta = saved["metadata"]
    if (meta["revision"] != universe.identity(meta) or meta["joint_revision"] != parent["revision"]
            or meta["opportunity_revision"] != opportunity["revision"] or meta["model"] != MODEL
            or meta["model_sha256"] != sha256(saved["model_bytes"]).hexdigest()
            or any(meta[key] != parent[key] for key in universe.COSTS)):
        raise ValueError("The conditional direction observer needs its original joint model, costs and opportunity clock rule")
    return {"metadata": meta, "model": joblib.load(BytesIO(saved["model_bytes"]))}


def register(parent, opportunity, model, *, path=PLAN, source=SOURCE, now=kst_now):
    if opportunity is None:
        raise ValueError("Register the clock-selecting opportunity trial first")
    if path.is_file():
        return load(parent, opportunity, path)
    blob = source.read_bytes()
    study = json.loads(blob)
    if (study["status"] != "settled" or study["joint_revision"] != parent["revision"]
            or study["expanded_revision"] != parent["expanded_revision"]
            or study["sources"]["directional_sha256"] != parent["directional_source_sha256"]
            or study["sources"]["extreme_replay_sha256"] != parent["replay_sha256"]
            or any(study[key] != parent[key] for key in universe.COSTS)
            or any(study["fit"][key] != value for key, value in parent["fit"].items())
            or set(study["heldout_results"]) != {"earlier_2026", "disjoint_2026"}):
        raise ValueError("Register only the conditional fit using the exact original source and costs")
    results = {}
    cut = f"{opportunity['opportunity_floor']:.2f}"
    for name, cohort in study["heldout_results"].items():
        item = cohort["all"][MODEL][cut]["on_original_same_clocks"]
        if (item["net_delta_pct"] <= 0. or not item["omit_month_net_delta_pct"]
                or min(item["omit_month_net_delta_pct"].values()) <= 0. or item["paid"]["sum_net_pct"] <= 0.):
            raise ValueError("The direction comparison must improve same-clock net in each cohort including every omitted month")
        results[name] = {"n": item["paid"]["n"], "win_pct": item["paid"]["win_pct"], "same_clock_net_delta_pct": item["net_delta_pct"]}
    serialized = BytesIO()
    joblib.dump({**model, "models": {MODEL: model["models"][MODEL]}}, serialized, compress=3)
    content = serialized.getvalue()
    meta = {**{key: parent[key] for key in universe.COSTS}, "joint_revision": parent["revision"], "opportunity_revision": opportunity["revision"],
            "registered_at_kst": now().isoformat(), "model": MODEL, "model_sha256": sha256(content).hexdigest(),
            "historical_source_sha256": sha256(blob).hexdigest(), "historical_same_clock": results}
    meta["revision"] = universe.identity(meta)
    storage.save_once(path, {"metadata": meta, "model_bytes": content})
    return load(parent, opportunity, path)


def publish(db, plan, forecast, opportunity_scan, now):
    from score_entry_binance_candle_funded_joint_exclusive_direction import BASE, predict

    meta = plan["metadata"]
    row = forecast.iloc[0]
    if not opportunity_scan["paper_admitted"] or not pd.Timestamp(meta["registered_at_kst"]) < row.signal_at:
        return {"status": "outside_same_clock_book"}
    ref = db.execute("""SELECT decided_at FROM paper_joint_opportunity_decision WHERE revision=? AND signal_at=? AND admitted=1""",
                     (meta["opportunity_revision"], row.signal_at.isoformat())).fetchone()
    if ref is None:
        raise ValueError("The direction observer requires the already allocated opportunity clock")
    share = float(predict(plan["model"], forecast)[MODEL][0])
    both = float(row[f"{BASE}_both"])
    exclusive = max(0., float(row[f"{BASE}_long"] + row[f"{BASE}_short"] - 2. * both))
    long, short = both + exclusive * share, both + exclusive * (1. - share)
    decided = max(now(), pd.Timestamp(ref["decided_at"]))
    if decided >= row.timestamp:
        return {"status": "missed_paper_fill"}
    db.execute("INSERT OR IGNORE INTO paper_joint_exclusive_direction VALUES (?,?,?,?,?,?,?)",
               (meta["revision"], meta["opportunity_revision"], row.signal_at.isoformat(), decided.isoformat(), row.timestamp.isoformat(), long, short))
    return {"status": "sealed_before_fill", "direction": "LONG" if long >= short else "SHORT", "probability": max(long, short)}


def summarize(db, plan, offers, observed):
    from score_entry_binance_candle_funded_direction_pair_choice import PAYOFFS, SCORE, STUDY
    from score_entry_binance_candle_funded_joint_exclusive_direction import BASE

    meta = plan["metadata"]
    raw = pd.read_sql_query("""SELECT c.*,o.verdict AS baseline_side,o.decided_at AS baseline_seal,o.admitted AS baseline_admitted
                              FROM paper_joint_exclusive_direction c LEFT JOIN paper_joint_opportunity_decision o
                              ON c.opportunity_revision=o.revision AND c.signal_at=o.signal_at
                              WHERE c.revision=? AND c.decided_at<=? ORDER BY c.signal_at""",
                            db, params=(meta["revision"], observed.isoformat()))
    for field in ("signal_at", "decided_at", "fill_at", "baseline_seal"):
        raw[field] = pd.to_datetime(raw[field], format="ISO8601")
    sample = raw.rename(columns={"decided_at": "trial_seal", "fill_at": "trial_fill", "long_probability": "trial_long",
                                 "short_probability": "trial_short"}).merge(offers, on="signal_at", validate="one_to_one")
    if (len(sample) != len(raw) or not sample.signal_at.gt(pd.Timestamp(meta["registered_at_kst"])).all()
            or not sample.baseline_admitted.eq(1).all() or not sample.baseline_seal.le(sample.trial_seal).all()
            or not sample.trial_seal.lt(sample.trial_fill).all() or not sample.trial_fill.eq(sample.timestamp).all()
            or not np.allclose((sample.trial_long + sample.trial_short).to_numpy(dtype=float),
                               (sample[f"{BASE}_long"] + sample[f"{BASE}_short"]).to_numpy(dtype=float), rtol=0., atol=1e-10)):
        raise ValueError("The alternate direction must preserve each admitted clock and its pre-fill opportunity probability")
    long = sample.trial_long.ge(sample.trial_short)
    compared = sample.assign(verdict=np.where(long, "LONG", "SHORT"), probability=sample.trial_long.where(long, sample.trial_short),
                             net_pct=sample.long_net_pct.where(long, sample.short_net_pct),
                             baseline_net=sample.long_net_pct.where(sample.baseline_side.eq("LONG"), sample.short_net_pct))

    def measure(rows):
        paid = rows.dropna(subset=list(PAYOFFS))
        delta = paid.net_pct - paid.baseline_net
        ordered = SCORE.REPLAY.concordance(paid, ("market_regime", "verdict"))
        return {"clocks": len(rows), "changed_direction": int(rows.verdict.ne(rows.baseline_side).sum()),
                "below_win_floor": int(rows.probability.lt(TARGET).sum()), "with_funding": STUDY.AUDIT.quality(paid)["verified"],
                "same_clock_baseline": STUDY.AUDIT.quality(paid.assign(net_pct=paid.baseline_net))["verified"],
                "same_clock_net_delta_pct": float(delta.sum()), "score_order": ordered}

    return {**meta, "status": "observing", "mode": "same_clock_counterfactual", "overall": measure(compared),
            "by_regime": {state: measure(compared.loc[compared.market_regime.eq(state)]) for state in SCORE.STATES}}
