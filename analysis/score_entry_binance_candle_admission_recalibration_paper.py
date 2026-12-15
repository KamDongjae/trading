"""Observe the earlier-funded admission recalibration alongside its live paper baseline."""

from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_return_scale_paper as baseline
import score_entry_binance_candle_universe_calibration_paper as universe
from score_entry_net_policy_audit import ROOT, kst_now


PLAN = ROOT / "results/.cache/binance_admission_recalibration_paper.joblib"
MODE = "all_quoted_contracts"


def load(parent, path=PLAN):
    if parent is None or not path.is_file():
        return None
    plan = joblib.load(path)
    if (plan["revision"] != universe.identity(plan) or plan["baseline_revision"] != parent["revision"]
            or plan["joint_revision"] != parent["joint_revision"] or plan["sources"] != parent["sources"]
            or plan["mode"] != MODE or any(plan[key] != parent[key] for key in universe.COSTS)
            or pd.Timestamp(plan["registered_at_kst"]) <= pd.Timestamp(parent["registered_at_kst"])):
        raise ValueError("The paper recalibration must use the original fixed observation and costs")
    return plan


def register(parent, *, path=PLAN, now=kst_now):
    import score_entry_binance_candle_funded_admission_recalibration as model

    if path.is_file():
        return load(parent, path)
    validation_bytes = model.OUT.read_bytes()
    validation = json.loads(validation_bytes)
    first, extra, sources = model.returns.archive.sources()
    if (sources != parent["sources"] or sources != validation["sources"]
            or validation["status"] != "historical_validation"
            or any(first[key] != parent[key] or validation[key] != parent[key] for key in universe.COSTS)):
        raise ValueError("Register with the same independently checked archive and funding costs")
    rows = model.returns.archive.context.observations(first, extra)
    earlier = model.CAL.contracts(rows.loc[rows.calendar.eq(model.returns.PRIOR.CALENDARS[0])])
    cutoff = model.SCORE.REPLAY.BEFORE_2026
    if model.SCORE.fit_receipt(earlier, cutoff) != parent["fit"]:
        raise ValueError("The earlier settled sample must reproduce the registered fixed model")
    earlier = model.returns.paid_labels(earlier, first["fee_per_side"], first["slippage_per_side"])
    print("Rebuilding the frozen 2025 inputs for the paper recalibration", flush=True)
    earlier = model.returns.archive.context.RE.inputs(earlier)
    with threadpool_limits(limits=1):
        known = pd.concat([rows for _, rows, _ in model.fixed_snapshots(earlier)], ignore_index=True)
        fit = model.SCORE.fit_receipt(known, cutoff)
        if fit != validation["recalibration_fit"]:
            raise ValueError("Use the same out-of-time score population as the earlier validation")
        coefficients = model.fit_recalibration(known)
    plan = {**{key: parent[key] for key in universe.COSTS}, "mode": MODE, "sources": sources,
            "joint_revision": parent["joint_revision"], "baseline_revision": parent["revision"],
            "registered_at_kst": now().isoformat(), "fit": fit, "coefficients": coefficients.tolist(),
            "validation_sha256": sha256(validation_bytes).hexdigest()}
    plan["revision"] = universe.identity(plan)
    storage.save_once(path, plan)
    return load(parent, path)


def publish(db, plan, paired, leaders, now):
    import score_entry_binance_candle_funded_admission_recalibration as model

    pair = paired.iloc[0]
    if pd.Timestamp(plan["registered_at_kst"]) >= pair.signal_at:
        return {"status": "outside_registration_window"}
    parent = db.execute("""SELECT sealed_at,probabilities FROM paper_joint_return_scale_forecast
                           WHERE revision=? AND joint_revision=? AND signal_at=?""",
                        (plan["baseline_revision"], plan["joint_revision"], pair.signal_at.isoformat())).fetchone()
    if parent is None:
        return {"status": "missing_fixed_forecast"}
    features = baseline.leader_features(paired, leaders, ("r4", "relative24", "atr_pct"))
    probabilities = json.loads(parent[1])
    scores = features.assign(signal_at=pair.signal_at, long_net_pct=np.nan, short_net_pct=np.nan)
    for side in model.SIDES:
        scores[f"calibrated_{side}"] = [probabilities[f"{role}_leader_{side}_probability"] for role in model.SIDES]
    adjusted = model.apply_recalibration(model.entry_flags(scores), np.asarray(plan["coefficients"]))
    return baseline.seal(db, plan, pair, adjusted, pd.Timestamp(parent[0]), now)


if __name__ == "__main__":
    import argparse
    import score_entry_binance_candle_joint_direction_shadow as joint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", required=True)
    parser.parse_args()
    parent = baseline.load(joblib.load(joint.PLAN)["metadata"])
    print(json.dumps(register(parent), ensure_ascii=False), flush=True)
