"""Register the exact cross-section models for prospective Binance paper observation."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_funded_calibration as funded
from score_entry_binance_candle_forward import save_once
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


REF, STUDY, cross = funded.REF, funded.STUDY, funded.cross
PLAN = cross.OUT.parent / ".cache/binance_cross_section_paper.joblib"
RECEIPT = cross.OUT.parent / "score_entry_binance_candle_cross_section_paper_registration.json"
METHOD = funded.METHODS[1]


def load(path=PLAN):
    if not path.is_file():
        return None
    pack = joblib.load(path)
    models = pack["model_bytes"]
    meta = pack["metadata"]
    digest = STUDY.proof_hash({key: value for key, value in meta.items() if key != "revision"})
    if meta["revision"] != digest[:24] or sha256(models).hexdigest() != meta["models_sha256"]:
        raise ValueError("The prospective paper registration or serialized models do not match their digest")
    if (not meta["parent_revision"] or meta["features"] != list(cross.FEATURES) or meta["calibration_method"] != METHOD
            or (meta["fee_per_side"], meta["slippage_per_side"], meta["hold_minutes"], meta["entry_delay_minutes"], meta["score_floor"])
            != (cross.FEE, cross.SLIP, 240, 5, funded.TARGET)):
        raise ValueError("The stored model, features and original four-hour costs must match the registered paper plan")
    return {"metadata": meta, **joblib.load(BytesIO(models))}


def fit_models():
    earlier, later, quotes, leaders, hashes, settings = funded.sources()
    funded_bytes = funded.OUT.read_bytes()
    prior = json.loads(funded_bytes)
    if prior["status"] != "historical_validation" or prior["sources"] != hashes:
        raise ValueError("Use the previously verified exact-funded inputs and fixed calibration")
    hashes["funded_calibration_sha256"] = sha256(funded_bytes).hexdigest()
    observed = kst_now()
    states = STUDY.PAYOFF.funded.market_history(observed, start=cross.START)
    old_calendar, direction, training = funded.history.original_fit(quotes, later, states)
    check = old_calendar.drop_duplicates(["block_start", "market_regime"])
    features = STUDY.FRESH.score_features(check.iloc[:0].assign(contract=""), check[REF.CLOCK], since=REF.START,
                                          supplemental=cross.measurements)
    aligned = cross.design(features, states).drop(columns="cohort").merge(check[["signal_at", "cohort"]], on="signal_at", validate="many_to_one")
    funded.history.reproduce(check, cross.offer(direction, aligned), later)
    prior_books = funded.history.check_plan(earlier)
    needed = {side: rows.loc[rows.probability.ge(funded.FLOOR)] for side, rows in prior_books.items()}
    paid, held = funded.combined_books(earlier, later, quotes, leaders, needed, prior)
    if not (paid.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all():
        raise ValueError("Freeze the funded calibration using 2025 outcomes only")
    adjustment = funded.fit_adjustments(paid, METHOD)
    replay = funded.apply_adjustments(adjustment, held, METHOD).sort_values(REF.KEYS)
    frozen = REF.PARSE(pd.DataFrame(prior["independent_forecasts"][METHOD])).sort_values(REF.KEYS)
    scores = ["probability", "direction_probability", "clears_cost_given_direction"]
    if (not replay[REF.KEYS].reset_index(drop=True).equals(frozen[REF.KEYS].reset_index(drop=True))
            or not np.allclose(replay[scores], frozen[scores], atol=1.e-10, rtol=0.)):
        raise ValueError("The registered funded correction must reproduce every previously sealed out-of-time score")
    metadata = {**{key: value for key, value in settings.items() if key != "revision"}, "parent_revision": settings["revision"],
                "sources": hashes, "features": list(cross.FEATURES), "calibration_method": METHOD, "calibration_floor": funded.FLOOR,
                "training": {**training, "funded_2025": len(paid), "latest_calibration_receipt_kst": (
                                  paid.complete_at.max() + STUDY.AUDIT.SETTLEMENT_LAG).isoformat(),
                             "reproduced_raw_signal_clocks": len(check), "reproduced_funded_candidate_clocks": len(replay)},
                "registered_at_kst": kst_now().isoformat(), "mode": "paper_only"}
    return {"raw_models": direction, "funded_adjustment": adjustment}, metadata


def main():
    saved = load()
    if saved is None:
        fitted, metadata = fit_models()
        stream = BytesIO()
        joblib.dump(fitted, stream, compress=3)
        model_bytes = stream.getvalue()
        metadata["models_sha256"] = sha256(model_bytes).hexdigest()
        metadata["revision"] = STUDY.proof_hash(metadata)[:24]
        save_once(PLAN, {"metadata": metadata, "model_bytes": model_bytes})
        saved = load()
        if saved["metadata"] != metadata:
            raise ValueError("Another process registered a different prospective model during training")
    write_json(RECEIPT, saved["metadata"])
    print("Prospective paper models registered", saved["metadata"]["revision"], saved["metadata"]["training"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
