"""Lock a break-even score comparison before new four-hour paper fills."""

from hashlib import sha256
from inspect import getsource
import json
import sqlite3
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
EXPANDED_PLAN = paired.ROOT / ".cache/binance_cross_section_expanded_training_paper.joblib"
EXPANDED_RECEIPT = paired.ROOT / "score_entry_binance_candle_cross_section_expanded_training_paper_registration.json"
EXPANDED_KEY = "expanded_training_trial"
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


def freeze(parent, frozen, latest, path, namespace, sources):
    reference = frozen[REFERENCE_FIELDS]
    with threadpool_limits(limits=2):
        fitted, _ = paired.study.fit_forecasts(frozen)
    coefficients = {**{name: fitted[name].tolist() for name in paired.VECTORS}, "prior": fitted["prior"],
                    "costs": {side: [beta.tolist(), prior] for side, (beta, prior) in fitted["costs"].items()}}
    meta = {**{key: parent[key] for key in paired.SETTINGS}, "mode": "paper_only", "parent_revision": parent["revision"],
            "registered_at_kst": kst_now().isoformat(), "fit_before_kst": curve.REF.START.isoformat(),
            "latest_training_settlement_kst": latest, "training_contracts": len(frozen),
            "policy_namespace": namespace, "raw_support_floor": RAW_FLOOR, "recipe_sha256": recipe(), **sources,
            "coefficient_sha256": STUDY.proof_hash(coefficients),
            "reference_sha256": STUDY.proof_hash(curve.CROSS.RECORD(reference, REFERENCE_FIELDS))}
    meta["revision"] = STUDY.proof_hash(meta)[:24]
    save_once(path, {"metadata": meta, "reference": reference, "coefficients": coefficients})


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
        freeze(parent, frozen, latest, path, "break_even", {"break_even_replay_sha256": sha256(material).hexdigest()})
        saved = load(parent, path)
    write_json(receipt, saved["metadata"])
    return saved["metadata"]


def load_expanded(parent, original, path=EXPANDED_PLAN):
    saved = load(parent, path)
    if saved is not None and (original is None or saved["metadata"]["baseline_revision"] != original["metadata"]["revision"]):
        raise ValueError("The expanded training observer must keep its frozen 432-label comparison")
    return saved


def register_expanded(parent, original, *, path=EXPANDED_PLAN, receipt=EXPANDED_RECEIPT):
    import score_entry_binance_candle_expanded_exact_training_replay as larger

    saved = load_expanded(parent, original, path)
    if saved is None:
        rows, terms, hashes = paired.study.source_rows()
        earlier, proof = curve.paired.supplement(rows, terms)
        material = larger.OUT.read_bytes()
        replay = json.loads(material)
        evidence = replay["evidence"]
        baseline = original["metadata"]
        expected = {**hashes, **proof["sources"], "break_even_curve_sha256": baseline["break_even_replay_sha256"]}
        if (replay["status"] != "historical_validation" or replay["sources"] != expected
                or any(replay[key] != value for key, value in terms.items()) or replay["funding_coverage"]["missing_exact"]
                or STUDY.proof_hash(replay["plan"]) != replay["seal_sha256"]
                or STUDY.proof_hash(evidence) != replay["evidence_sha256"]):
            raise ValueError("The expanded observer requires every sealed training quote in the verified earlier replay")
        selected = curve.REF.PARSE(pd.DataFrame(replay["plan"]["positions"]))
        exact, _ = larger.receive(replay, selected)
        score_rows, measured = larger.add_training(earlier, selected, exact, terms)
        ready = score_rows.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
        frozen = curve.price_labels(score_rows.loc[ready.lt(curve.REF.START)], terms)
        latest = ready.loc[frozen.index].max().isoformat()
        if measured != evidence["measured"] or len(frozen) != evidence["expanded_fit"] or latest != evidence["latest_prior_settlement_kst"]:
            raise ValueError("The additional paid labels must reproduce the earlier frozen candidate")
        freeze(parent, frozen, latest, path, "expanded_break_even",
               {"baseline_revision": baseline["revision"], "expanded_replay_sha256": sha256(material).hexdigest()})
        saved = load_expanded(parent, original, path)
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


def scores(plan, book):
    fitted = plan["fitted"]
    current = book.assign(original_up_nonflat=paired.study.conditional_up(book, fitted))
    baseline = (np.zeros_like(fitted["pooled"]), fitted["costs"])
    fixed = pd.DataFrame(paired.study.paid.predict(current, baseline, "hourly"), index=book.index)
    trial = curve.cost_curve_scores(plan["reference"], current, fixed, plan["metadata"], methods=(CURVE,))[CURVE]
    return fixed, fixed.assign(probability=trial)


def forecast_pairs(db, fixed, trial, book, funding, signal, state, meta):
    def arm(row):
        return {"verdict": row.verdict, "price_up": float(row.prefill_price_up), "price_down": float(row.prefill_price_down),
                "strength": float(row.signed_strength), "score": float(row.probability)}

    output = {}
    for index, offer in fixed.iterrows():
        other = trial.loc[index]
        if meta.get("observational_only"):
            adaptive = {"status": "observational_only", "eligible": False}
        else:
            adaptive = paired.policy.admission(db, paired.context_key(meta, other.verdict), signal, state, float(other.probability))
        output[book.at[index, "contract"]] = {"revision": meta["revision"], "funding": funding[index],
            "fixed": arm(offer), "trial": {**arm(other), "adaptive_entry": adaptive}}
    return output


def observe(db, plan, rated, forecasts, signal, state, *, expanded=None, funded_outcome=None, fetch=fetch_events):
    meta = plan["metadata"]
    if not pd.Timestamp(meta["registered_at_kst"]) < signal or state not in paired.policy.REGIMES:
        return {}, {}
    book = paired.nominee_inputs(rated, forecasts, state, RAW_FLOOR)
    if book.empty:
        return {}, {}
    fill = signal + pd.Timedelta(minutes=meta["entry_delay_minutes"])
    close = fill + pd.Timedelta(minutes=meta["hold_minutes"])
    funding = {index: projected_funding(contract, signal, fill, close, fetch) for index, contract in book.contract.items()}
    book = book.join(pd.DataFrame.from_dict(funding, orient="index"))
    fixed, trial = scores(plan, book)
    result = {KEY: forecast_pairs(db, fixed, trial, book, funding, signal, state, meta)}
    issues = {}
    if expanded is not None and pd.Timestamp(expanded["metadata"]["registered_at_kst"]) < signal:
        try:
            updated = scores(expanded, book)[1]
            result[EXPANDED_KEY] = forecast_pairs(db, trial, updated, book, funding, signal, state, expanded["metadata"])
        except (KeyError, TypeError, ValueError, sqlite3.Error) as error:
            issues[EXPANDED_KEY] = str(error)
    if funded_outcome is not None and pd.Timestamp(funded_outcome["metadata"]["registered_at_kst"]) < signal:
        import score_entry_binance_candle_funded_outcome_offsets_paper as observer

        try:
            updated = observer.score(funded_outcome, plan, trial, book)
            result[observer.KEY] = forecast_pairs(db, trial, updated, book, funding, signal, state, funded_outcome["metadata"])
        except (KeyError, TypeError, ValueError, sqlite3.Error) as error:
            issues[observer.KEY] = str(error)
    return result, issues


def rate(db, plan, rated, forecasts, signal, state, *, fetch=fetch_events):
    comparisons, _ = observe(db, plan, rated, forecasts, signal, state, fetch=fetch)
    return comparisons.get(KEY, {})


def audit(db, plan, book, observed, ready_lag, *, forecast_key=KEY):
    meta = plan["metadata"]
    result = paired.audit(db, meta, book, observed, ready_lag, forecast_key=forecast_key, raw_floor=RAW_FLOOR)
    return {**result, "raw_support_floor": RAW_FLOOR, "training_contracts": meta["training_contracts"], "fit_before_kst": meta["fit_before_kst"],
            **({"baseline_revision": meta["baseline_revision"]} if "baseline_revision" in meta else {})}


if __name__ == "__main__":
    plan = paired.registration.load()
    meta = register(plan["metadata"])
    print("Registered from", meta["training_contracts"], "earlier funded contracts", meta["revision"], meta["registered_at_kst"], flush=True)
