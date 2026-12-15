"""Observe direction disagreements without changing the original paper allocations."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_universe_calibration_paper as universe
from score_entry_net_policy_audit import ROOT, TARGET, kst_now


PLAN = ROOT / "results/.cache/binance_joint_disagreement_paper.joblib"
MODEL = "disagreement_win"
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_joint_disagreement_forecast (
    revision TEXT NOT NULL,
    joint_revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    decided_at TEXT NOT NULL,
    fill_at TEXT NOT NULL,
    long_share REAL NOT NULL CHECK (long_share BETWEEN 0 AND 1),
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (joint_revision, signal_at) REFERENCES paper_calibrated_joint_direction(revision, signal_at),
    CHECK (signal_at <= decided_at AND decided_at < fill_at)
);
"""


def load(parent, anchor, path=PLAN):
    if anchor is None or not path.is_file():
        return None
    saved = joblib.load(path)
    meta, content = saved["metadata"], saved["model_bytes"]
    if (meta["revision"] != universe.identity(meta) or meta["joint_revision"] != parent["revision"]
            or meta["opportunity_revision"] != anchor["revision"] or meta["model"] != MODEL
            or meta["opportunity_floor"] != anchor["opportunity_floor"] or sha256(content).hexdigest() != meta["model_sha256"]
            or any(meta[key] != parent[key] for key in universe.COSTS)
            or pd.Timestamp(meta["registered_at_kst"]) <= pd.Timestamp(anchor["registered_at_kst"])):
        raise ValueError("Use the exact registered parent, opportunity allocation, and unchanged four-hour costs")
    return {"metadata": meta, "model": joblib.load(BytesIO(content))}


def register(parent, anchor, *, path=PLAN, now=kst_now):
    import score_entry_binance_candle_funded_joint_disagreement as study

    meta = parent["metadata"]
    if anchor is None:
        raise ValueError("Register the original opportunity allocation before observing its alternate directions")
    if path.is_file():
        return load(meta, anchor, path)
    raw = study.OUT.read_bytes()
    report = json.loads(raw)
    if (report["status"] != "settled" or report["joint_revision"] != meta["revision"] or report["expanded_revision"] != meta["expanded_revision"]
            or any(report[key] != meta[key] for key in universe.COSTS) or set(report["heldout_results"]) != set(study.PRIOR.CALENDARS[1:])):
        raise ValueError("Use the paid disagreement study tied to the original model and both evaluation calendars")
    _, earlier, held = study.viability.study_book(meta)
    prior, receipts = study.reliability.historical_predictions(earlier)
    model, evidence = study.fit(prior)
    fit = {**study.SCORE.fit_receipt(prior, study.SCORE.REPLAY.BEFORE_2026), **evidence}
    if fit != report["fit"] or receipts != report["out_of_time_2025_forecasts"]:
        raise ValueError("The observer must reproduce the out-of-time 2025 training and exact direction disagreements")
    verified = {}
    floor = anchor["opportunity_floor"]
    rows = study.adjust(study.CHOICE.forecast(parent["model"], held), model)
    for calendar, test in rows.groupby("calendar"):
        reference = report["heldout_results"][calendar]["all"][MODEL][f"{floor:.2f}"]
        reproduced = study.compare(test, MODEL, floor)
        fixed = reproduced["on_original_same_clocks"]
        if (fixed["net_delta_pct"] <= 0. or not fixed["omit_month_net_delta_pct"] or min(fixed["omit_month_net_delta_pct"].values()) <= 0.
                or reproduced["net_delta_without_largest_direction_improvement_pct"] <= 0.
                or fixed != reference["on_original_same_clocks"]):
            raise ValueError("The frozen fit must reproduce the same-clock gain in both archives, including the omission checks")
        verified[calendar] = {"clocks": fixed["paid"]["n"], "net_delta_pct": fixed["net_delta_pct"],
                              "fixed_clock_win_pct": fixed["paid"]["win_pct"], "win_floor_admissions_pct": reproduced["paid"]["win_pct"],
                              "passed_win_and_profit": reproduced["passes_55_net_score_and_same_clock_gain"]}
    serialized = BytesIO()
    joblib.dump(model, serialized, compress=3)
    content = serialized.getvalue()
    seal = {**{key: meta[key] for key in universe.COSTS}, "joint_revision": meta["revision"], "opportunity_revision": anchor["revision"],
            "opportunity_floor": floor, "model": MODEL, "fit": fit, "registered_at_kst": now().isoformat(),
            "model_sha256": sha256(content).hexdigest(), "historical_sha256": sha256(raw).hexdigest(), "historical_validation": verified}
    seal["revision"] = universe.identity(seal)
    storage.save_once(path, {"metadata": seal, "model_bytes": content})
    return load(meta, anchor, path)


def publish(db, plan, forecast, forecast_seal, now):
    import score_entry_binance_candle_funded_joint_disagreement as study

    meta = plan["metadata"]
    row = forecast.iloc[0]
    if not pd.Timestamp(meta["registered_at_kst"]) < row.signal_at:
        return {"status": "outside_publication_window"}
    adjusted = study.adjust(forecast, plan["model"])
    share = float(adjusted[f"{MODEL}_exclusive_long"].iat[0])
    decided = max(now(), forecast_seal)
    if not row.signal_at <= decided < row.timestamp:
        return {"status": "missed_paper_fill"}
    key = meta["revision"], row.signal_at.isoformat()
    db.execute("INSERT OR IGNORE INTO paper_joint_disagreement_forecast VALUES (?,?,?,?,?,?)",
               (key[0], meta["joint_revision"], key[1], decided.isoformat(), row.timestamp.isoformat(), share))
    saved = db.execute("SELECT decided_at,long_share FROM paper_joint_disagreement_forecast WHERE revision=? AND signal_at=?", key).fetchone()
    return {"status": "sealed_before_fill", "decided_at_kst": saved["decided_at"], "conditional_long_share": saved["long_share"],
            "disagreement": bool(adjusted.disagreement.iat[0])}


def summarize(db, plan, offers, observed):
    import score_entry_binance_candle_funded_joint_disagreement as study

    meta = plan["metadata"]
    raw = pd.read_sql_query("""SELECT signal_at,decided_at AS trial_seal,fill_at AS trial_fill,long_share
                               FROM paper_joint_disagreement_forecast WHERE revision=? AND joint_revision=? AND decided_at<=?
                               ORDER BY signal_at""", db, params=(meta["revision"], meta["joint_revision"], observed.isoformat()))
    for field in ("signal_at", "trial_seal", "trial_fill"):
        raw[field] = pd.to_datetime(raw[field], format="ISO8601")
    sample = raw.merge(offers, on="signal_at", validate="one_to_one")
    registered = pd.Timestamp(meta["registered_at_kst"])
    if (len(sample) != len(raw) or not sample.signal_at.gt(registered).all() or not sample.decided_at.le(sample.trial_seal).all()
            or not sample.trial_seal.lt(sample.trial_fill).all() or not sample.trial_fill.eq(sample.timestamp).all()):
        raise ValueError("Use only frozen same-pair direction estimates sealed before the original fill")
    original_share = study.reliability.long_share(sample)
    shares = sample.long_share.astype(float)
    disagreements = study.differing(sample)
    if not np.allclose(shares.loc[~disagreements].to_numpy(dtype=float), original_share.loc[~disagreements].to_numpy(dtype=float),
                       atol=1e-10, rtol=0.):
        raise ValueError("The disagreement observer must preserve the original forecast when directions agree")
    revised = study.exclusive.remap(sample, {"exclusive": original_share, MODEL: shares}) if len(sample) else sample.assign(
        **{f"{MODEL}_{side}": sample[f"{study.BASE}_{side}"] for side in ("long", "short")})
    baseline = study.CHOICE.choose(sample, study.BASE, TARGET, False)
    trial = study.CHOICE.choose(revised, MODEL, TARGET, False)
    allotted = pd.read_sql_query("""SELECT signal_at,contract,verdict,probability FROM paper_joint_opportunity_decision
                                    WHERE revision=? AND joint_revision=? AND admitted=1 AND signal_at>? AND decided_at<=?""",
                                 db, params=(meta["opportunity_revision"], meta["joint_revision"], registered.isoformat(), observed.isoformat()))
    allotted["signal_at"] = pd.to_datetime(allotted.signal_at, format="ISO8601")
    matched = allotted.set_index("signal_at").reindex(sample.signal_at).set_axis(sample.index)
    admitted = matched.verdict.notna()
    if (not matched.loc[admitted, "verdict"].eq(baseline.loc[admitted, "verdict"]).all()
            or not matched.loc[admitted, "contract"].eq(baseline.loc[admitted, "contract"]).all()
            or not matched.loc[admitted, "probability"].eq(baseline.loc[admitted, "probability"]).all()):
        raise ValueError("Compare only the original opportunity portfolio's actual contract, direction and score")
    rated = trial.assign(baseline_net=baseline.net_pct, changed=trial.verdict.ne(baseline.verdict),
                         disagreement=disagreements, baseline_admitted=admitted)

    def measure(rows, missing=0):
        exact = rows.dropna(subset=list(study.CHOICE.PAYOFFS))
        delta = exact.net_pct - exact.baseline_net
        rank = study.SCORE.REPLAY.concordance(exact, ("market_regime", "verdict"))
        due = int(rows.complete_at.le(observed).sum())
        return {"clocks": len(rows), "disagreements": int(rows.disagreement.sum()), "funded_pairs": len(exact),
                "due_without_both_funded": due - len(exact), "changed_direction": int(rows.changed.sum()),
                "changed_direction_below_55": int((rows.changed & rows.probability.lt(TARGET)).sum()),
                "original": study.STUDY.AUDIT.quality(exact.assign(net_pct=exact.baseline_net))["verified"],
                "trial": study.STUDY.AUDIT.quality(exact)["verified"], "score_order": rank,
                "net_delta_pct": float(delta.sum()), "passes_55_net_and_order": bool(missing == 0 and due == len(exact)
                    and not rows.probability.lt(TARGET).any() and study.STUDY.frontier.robust_at_cost(exact) and rank["ordering_supported"])}

    booked = rated.loc[rated.baseline_admitted]
    missing = allotted.loc[~allotted.signal_at.isin(booked.signal_at)].merge(offers[["signal_at", "market_regime"]], on="signal_at", how="left")
    latest = None
    if len(sample):
        row, past, alternate = sample.iloc[-1], baseline.iloc[-1], trial.iloc[-1]
        latest = {"signal_at_kst": row.signal_at.isoformat(), "sealed_at_kst": row.trial_seal.isoformat(),
                  "regime": row.market_regime, "disagreement": bool(disagreements.iat[-1]), "base_position_admitted": bool(admitted.iat[-1]),
                  "original_direction": past.verdict, "original_score": float(past.probability),
                  "trial_direction": alternate.verdict, "trial_score": float(alternate.probability)}
    return {**meta, "status": "observing", "mode": "shadow_only", "latest": latest, "all_observations": measure(rated),
            "unpaired_original_admissions": len(missing), "original_admitted_clocks": measure(booked, len(missing)),
            "by_regime": {state: measure(booked.loc[booked.market_regime.eq(state)], int(missing.market_regime.eq(state).sum()))
                          for state in study.SCORE.STATES}}


if __name__ == "__main__":
    import argparse

    import score_entry_binance_candle_joint_direction_shadow as joint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", required=True)
    parser.parse_args()
    parent = joint.load(joblib.load(universe.PLAN)["metadata"])
    if parent is None:
        raise ValueError("Register the original paired paper forecast first")
    print(json.dumps(register(parent, parent.get("opportunity"))["metadata"], ensure_ascii=False), flush=True)
