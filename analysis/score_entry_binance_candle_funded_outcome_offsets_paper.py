"""Observe frozen joint outcome forecasts without creating entry rules."""

from hashlib import sha256
from inspect import getsource
import json
from pickle import UnpicklingError

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_break_even_paper as baseline_paper
import score_entry_binance_candle_funded_outcome_offsets_replay as replay
from score_entry_binance_candle_forward import save_once
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


PAIRED, STUDY = baseline_paper.paired, baseline_paper.STUDY
KEY = "funded_outcome_trial"
PLAN = PAIRED.ROOT / ".cache/binance_cross_section_funded_outcome_paper.joblib"
RECEIPT = PAIRED.ROOT / "score_entry_binance_candle_cross_section_funded_outcome_paper_registration.json"


def recipe():
    steps = (replay.prior_distribution, replay.design, replay.distribution, replay.forecast_fields)
    ingredients = [replay.CLASS_EFFECTS.tolist(), tuple(replay.ARCHIVE.policy.REGIMES), [getsource(step) for step in steps]]
    return STUDY.proof_hash(ingredients)


def load(parent, baseline, path=PLAN):
    if not path.is_file():
        return None
    if baseline is None:
        raise ValueError("The funded outcome observer requires its frozen break-even comparison")
    try:
        plan = joblib.load(path)
    except UnpicklingError as error:
        raise ValueError("The optional funded outcome model could not be read") from error
    meta = plan["metadata"]
    control = baseline["metadata"]
    coefficients = np.asarray(plan["coefficients"], dtype=float)
    seal = STUDY.proof_hash({key: value for key, value in meta.items() if key != "revision"})
    shape = (len(replay.ARCHIVE.policy.REGIMES) + 7, replay.CLASS_EFFECTS.shape[1])
    if (meta["revision"] != seal[:24] or meta["mode"] != "paper_only" or meta["observational_only"] is not True
            or meta["parent_revision"] != parent["revision"] or meta["baseline_revision"] != control.get("revision")
            or meta["baseline_reference_sha256"] != control.get("reference_sha256")
            or any(meta[key] != parent[key] for key in PAIRED.SETTINGS) or meta["recipe_sha256"] != recipe()
            or meta["raw_support_floor"] != baseline_paper.RAW_FLOOR or meta["fit_before_kst"] != control["fit_before_kst"]
            or not meta["latest_training_settlement_kst"] < meta["fit_before_kst"] < meta["registered_at_kst"]
            or coefficients.shape != shape or not np.isfinite(coefficients).all()
            or meta["coefficient_sha256"] != STUDY.proof_hash(plan["coefficients"])):
        raise ValueError("The paper forecast requires the unmodified earlier calibration and fixed execution baseline")
    return {"metadata": meta, "coefficients": coefficients}


def register(parent, baseline, *, path=PLAN, receipt=RECEIPT):
    saved = load(parent, baseline, path)
    if saved is None:
        material = replay.OUT.read_bytes()
        report = json.loads(material)
        evidence = report["evidence"]
        control = baseline["metadata"]
        if (report["status"] != "historical_validation" or any(report[key] != parent[key] for key in PAIRED.SETTINGS)
                or report["sources"]["break_even_curve_sha256"] != control["break_even_replay_sha256"]
                or STUDY.proof_hash(evidence) != report["evidence_sha256"]
                or evidence["frozen_at_kst"] != control["fit_before_kst"]
                or evidence["latest_prior_settlement_kst"] >= evidence["frozen_at_kst"]):
            raise ValueError("Use a verified, chronological funded outcome calibration with the registered break-even model")
        coefficients = evidence["frozen_coefficients"]
        meta = {**{key: parent[key] for key in PAIRED.SETTINGS}, "mode": "paper_only", "observational_only": True,
                "parent_revision": parent["revision"], "baseline_revision": control["revision"],
                "baseline_reference_sha256": control["reference_sha256"], "registered_at_kst": kst_now().isoformat(),
                "fit_before_kst": evidence["frozen_at_kst"], "latest_training_settlement_kst": evidence["latest_prior_settlement_kst"],
                "training_contracts": evidence["earlier_paired_forecasts"], "raw_support_floor": baseline_paper.RAW_FLOOR,
                "recipe_sha256": recipe(), "coefficient_sha256": STUDY.proof_hash(coefficients),
                "replay_sha256": sha256(material).hexdigest()}
        meta["revision"] = STUDY.proof_hash(meta)[:24]
        save_once(path, {"metadata": meta, "coefficients": coefficients})
        saved = load(parent, baseline, path)
    write_json(receipt, saved["metadata"])
    return saved["metadata"]


def score(plan, baseline, fixed, book):
    offers = book.assign(**fixed)
    prior = replay.prior_distribution(baseline["reference"], offers, plan["metadata"])
    joint = replay.distribution(prior, replay.design(offers), plan["coefficients"])
    return offers.assign(**replay.forecast_fields(offers, joint, retain_price=False))


def audit(plan, book, observed, ready_lag):
    meta = plan["metadata"]
    rows, expected, invalid = PAIRED.records(book, meta, observed, ready_lag, forecast_key=KEY, raw_floor=meta["raw_support_floor"])
    if any(row["trial"]["adaptive_entry"]["eligible"] for row in rows):
        raise ValueError("Observational forecasts cannot carry an adaptive entry approval")
    by_regime = {state: [row for row in rows if row["market_regime"] == state] for state in PAIRED.policy.REGIMES}
    entries = {}
    for state, candidates in by_regime.items():
        entries[state] = {}
        for side in PAIRED.SIDES:
            comparable = PAIRED.entry_comparison(candidates, side)
            matured = [row for row in comparable if pd.Timestamp(row["complete_at"]) + ready_lag <= observed]
            entries[state][side] = {
                "fixed_at_55": PAIRED.entry_results(comparable, observed, ready_lag, "fixed_score", "fixed_net"),
                "trial_by_cut": {f"{cut:.2f}": {
                    "funded": PAIRED.entry_results(comparable, observed, ready_lag, "probability", "trial_net", cut=cut),
                    "equal_count_vs_fixed_55": PAIRED.policy.matched_trade_outcomes(matured, trial_cut=cut)}
                    for cut in (*replay.CUTS, meta["score_floor"])}}
    fields = ("revision", "baseline_revision", "parent_revision", "registered_at_kst", "mode", "observational_only",
              "raw_support_floor", "training_contracts", "fit_before_kst", *PAIRED.SETTINGS)
    return {**{key: meta[key] for key in fields}, "status": "observing" if rows else "awaiting_first_supported_clock",
            "supported_parent_candidates": expected, "published_candidates": len(rows), "invalid_pairs": invalid,
            "missing_forecasts": expected - len(rows) - invalid, "same_contract": {"all": PAIRED.price_comparison(rows),
                **{state: PAIRED.price_comparison(group) for state, group in by_regime.items()}}, "hypothetical_entries": entries}


if __name__ == "__main__":
    parent = PAIRED.registration.load()["metadata"]
    plan = register(parent, baseline_paper.load(parent))
    print("Registered observational funded outcome paper model", plan["revision"], plan["registered_at_kst"], flush=True)
