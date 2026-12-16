"""Lock a break-even score comparison before new four-hour paper fills."""

from hashlib import sha256
from inspect import getsource
import json
from pickle import UnpicklingError

import joblib
import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_break_even_curve_replay as curve
import score_entry_binance_candle_move_size_paper as paired
from score_entry_binance_candle_forward import save_once
from score_entry_binance_funding_payments import fetch_events
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


PLAN = paired.ROOT / ".cache/binance_cross_section_break_even_paper.joblib"
RECEIPT = paired.ROOT / "score_entry_binance_candle_cross_section_break_even_paper_registration.json"
KEY = "break_even_trial"
RAW_FLOOR = .35
CURVE = curve.CURVES[-1]
REFERENCE_FIELDS = [*curve.REF.KEYS, "market_regime", "sd24", "relative4", "log_turnover", "price_sign", "price_magnitude"]
FUNDING_LOOKBACK = curve.carry.PERIODS * curve.carry.MAX_INTERVAL + pd.Timedelta(minutes=1)
STUDY = curve.STUDY


def recipe():
    steps = (curve.cost_curve_scores, curve.survival, curve.return_scale, curve.analog_inputs, curve.price_threshold,
             curve.carry.quote_schedule, paired.study.conditional_up, paired.study.paid.predict, paired.study.paid.design,
             paired.nominee_inputs)
    return sha256(repr((CURVE, RAW_FLOOR, [getsource(item) for item in steps])).encode()).hexdigest()


def load(parent, path=PLAN):
    if not path.is_file():
        return None
    try:
        payload = joblib.load(path)
    except UnpicklingError as error:
        raise ValueError("The optional break-even paper model could not be read") from error
    meta, coefficients, reference = (payload[key] for key in ("metadata", "coefficients", "reference"))
    proof = STUDY.proof_hash({key: value for key, value in meta.items() if key != "revision"})
    if (meta["revision"] != proof[:24] or meta["mode"] != "paper_only" or meta["parent_revision"] != parent["revision"]
            or any(meta[key] != parent[key] for key in paired.SETTINGS) or meta["recipe_sha256"] != recipe()
            or meta["latest_training_settlement_kst"] >= meta["fit_before_kst"] or meta["fit_before_kst"] >= meta["registered_at_kst"]
            or meta["raw_support_floor"] != RAW_FLOOR or meta["coefficient_sha256"] != STUDY.proof_hash(coefficients)
            or meta["reference_sha256"] != STUDY.proof_hash(curve.CROSS.RECORD(reference, REFERENCE_FIELDS))):
        raise ValueError("The break-even observer requires the frozen earlier outcomes, parent and execution rules")
    vectors = {name: np.asarray(coefficients[name]) for name in paired.VECTORS}
    costs = {side: (np.asarray(beta), prior) for side, (beta, prior) in coefficients["costs"].items()}
    fitted = {**vectors, "costs": costs, "prior": coefficients["prior"]}
    return {"metadata": meta, "reference": reference, "fitted": fitted}


def register(parent, *, path=PLAN, receipt=RECEIPT):
    saved = load(parent, path)
    if saved is None:
        original, terms, hashes = paired.study.source_rows()
        expanded, earlier = curve.paired.supplement(original, terms)
        material = curve.OUT.read_bytes()
        historical = json.loads(material)
        fit = historical["evidence"]["frozen_2025_validation"]
        if (historical["status"] != "historical_validation" or any(parent[key] != terms[key] for key in paired.SETTINGS)
                or historical["evidence_sha256"] != STUDY.proof_hash(historical["evidence"])
                or historical["sources"] != {**hashes, "move_size_replay_sha256": sha256(paired.study.OUT.read_bytes()).hexdigest()}
                or earlier["sources"] != fit["proof"]["sources"]):
            raise ValueError("Use the verified break-even replay and the original execution terms")
        ready = expanded.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
        frozen = curve.price_labels(expanded.loc[ready.lt(curve.REF.START)], terms)
        latest = ready.loc[frozen.index].max().isoformat()
        if len(frozen) != fit["fit_count"] or latest != fit["latest_prior_settlement_kst"]:
            raise ValueError("Reproduce the earlier calibration population before freezing any new forecasts")
        reference = frozen[REFERENCE_FIELDS]
        with threadpool_limits(limits=2):
            fitted, _ = paired.study.fit_forecasts(frozen)
        coefficients = {**{name: fitted[name].tolist() for name in paired.VECTORS}, "prior": fitted["prior"],
                        "costs": {side: [beta.tolist(), prior] for side, (beta, prior) in fitted["costs"].items()}}
        meta = {**{key: parent[key] for key in paired.SETTINGS}, "mode": "paper_only", "parent_revision": parent["revision"],
                "registered_at_kst": kst_now().isoformat(), "fit_before_kst": curve.REF.START.isoformat(),
                "latest_training_settlement_kst": latest, "training_contracts": len(frozen),
                "policy_namespace": "break_even", "raw_support_floor": RAW_FLOOR, "recipe_sha256": recipe(),
                "break_even_replay_sha256": sha256(material).hexdigest(),
                "coefficient_sha256": STUDY.proof_hash(coefficients),
                "reference_sha256": STUDY.proof_hash(curve.CROSS.RECORD(reference, REFERENCE_FIELDS))}
        meta["revision"] = STUDY.proof_hash(meta)[:24]
        save_once(path, {"metadata": meta, "reference": reference, "coefficients": coefficients})
        saved = load(parent, path)
    write_json(receipt, saved["metadata"])
    return saved["metadata"]


def projected_funding(contract, signal, fill, complete, fetch):
    if fetch is None:
        return {"schedule_status": "publication_deadline", "sum_median_prior_rate": 0.}
    try:
        _, tape = fetch(contract, signal - FUNDING_LOOKBACK, signal - pd.Timedelta(milliseconds=1))
        _, rate, latest, _, status = curve.carry.quote_schedule(tape["rate"], signal, fill, complete)
    except (KeyError, ValueError, requests.RequestException):
        return {"schedule_status": "public_rate_unavailable", "sum_median_prior_rate": 0.}
    return {"schedule_status": status, "sum_median_prior_rate": float(rate) if status == "forecast" else 0.,
            "latest_prior_rate_kst": latest.isoformat() if latest is not None else None}


def rate(db, plan, rated, forecasts, signal, state, *, fetch=fetch_events):
    meta = plan["metadata"]
    if not pd.Timestamp(meta["registered_at_kst"]) < signal or state not in paired.policy.REGIMES:
        return {}
    book = paired.nominee_inputs(rated, forecasts, state, RAW_FLOOR)
    if book.empty:
        return {}
    fill = signal + pd.Timedelta(minutes=meta["entry_delay_minutes"])
    close = fill + pd.Timedelta(minutes=meta["hold_minutes"])
    funding = {index: projected_funding(contract, signal, fill, close, fetch) for index, contract in book.contract.items()}
    book = book.join(pd.DataFrame.from_dict(funding, orient="index"))
    fitted = plan["fitted"]
    current = book.assign(original_up_nonflat=paired.study.conditional_up(book, fitted))
    baseline = (np.zeros_like(fitted["pooled"]), fitted["costs"])
    fixed = pd.DataFrame(paired.study.paid.predict(current, baseline, "hourly"), index=book.index)
    trial = curve.cost_curve_scores(plan["reference"], current, fixed, meta, methods=(CURVE,))[CURVE]
    output = {}
    for index, offer in fixed.iterrows():
        arm = {"verdict": offer.verdict, "price_up": float(offer.prefill_price_up), "price_down": float(offer.prefill_price_down),
               "strength": float(offer.signed_strength)}
        score = float(trial.at[index])
        adaptive = paired.policy.admission(db, paired.context_key(meta, offer.verdict), signal, state, score)
        output[book.at[index, "contract"]] = {"revision": meta["revision"], "funding": funding[index],
            "fixed": {**arm, "score": float(offer.probability)}, "trial": {**arm, "score": score, "adaptive_entry": adaptive}}
    return output


def audit(db, plan, book, observed, ready_lag):
    meta = plan["metadata"]
    result = paired.audit(db, meta, book, observed, ready_lag, forecast_key=KEY, raw_floor=RAW_FLOOR)
    return {**result, "raw_support_floor": RAW_FLOOR, "training_contracts": meta["training_contracts"], "fit_before_kst": meta["fit_before_kst"]}


if __name__ == "__main__":
    plan = paired.registration.load()
    meta = register(plan["metadata"])
    print("Registered from", meta["training_contracts"], "earlier funded contracts", meta["revision"], meta["registered_at_kst"], flush=True)
