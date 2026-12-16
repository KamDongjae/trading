"""Seal pooled and move-size direction forecasts on the same prospective paper nominees."""

from hashlib import sha256
from inspect import getsource
import json
from pickle import UnpicklingError

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_raw_direction_policy as policy
import score_entry_binance_candle_severity_direction_replay as study
from score_entry_binance_candle_forward import save_once
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


ROOT = registration.cross.OUT.parent
PLAN = ROOT / ".cache/binance_cross_section_move_size_paper.joblib"
RECEIPT = ROOT / "score_entry_binance_candle_cross_section_move_size_paper_registration.json"
KEY = "move_size_trial"
SIDES = registration.cross.SIDES
ARMS = ("fixed", "trial")
RAW_FLOOR = study.archive.CUTS[0]
CUTS = study.archive.CUTS
SETTINGS = ("fee_per_side", "slippage_per_side", "hold_minutes", "entry_delay_minutes", "score_floor")
VECTORS = ("pooled", "magnitude", "ordinary", "large")


def recipe():
    steps = (study.fit_forecasts, study.conditional_up, study.forecast_inputs, study.paid.design, study.paid.predict,
             study.paid.BASE.regularized_adjustment)
    return sha256(repr((study.paid.REGIMES, [getsource(step) for step in steps])).encode()).hexdigest()


def load(parent, path=PLAN):
    if not path.is_file():
        return None
    try:
        stored = joblib.load(path)
    except UnpicklingError as error:
        raise ValueError("The optional paper model could not be read") from error
    meta, coefficients = stored["metadata"], stored["coefficients"]
    digest = study.archive.STUDY.proof_hash({key: value for key, value in meta.items() if key != "revision"})
    if (meta["revision"] != digest[:24] or meta["coefficients_sha256"] != study.archive.STUDY.proof_hash(coefficients)
            or meta["parent_revision"] != parent["revision"] or any(meta[key] != parent[key] for key in SETTINGS)
            or meta["mode"] != "paper_only" or meta["recipe_sha256"] != recipe() or meta["raw_support_floor"] != RAW_FLOOR
            or meta["candidate_cuts"] != list(CUTS) or meta["latest_training_settlement_kst"] >= meta["registered_at_kst"]):
        raise ValueError("The paired paper forecasts must use the registered parent, earlier settlements and frozen model")
    vector = {name: np.asarray(coefficients[name], dtype=float) for name in VECTORS}
    costs = {side: (np.asarray(coefficients["costs"][side][0], dtype=float), coefficients["costs"][side][1]) for side in SIDES}
    return {"metadata": meta, "fitted": {**vector, "costs": costs, "prior": coefficients["prior"]}}


def register(parent, *, path=PLAN, receipt=RECEIPT):
    saved = load(parent, path)
    if saved is None:
        started = kst_now()
        rows, terms, hashes = study.source_rows()
        historical = study.OUT.read_bytes()
        comparison = json.loads(historical)
        replay_sources = {**hashes, "admission_walk_sha256": sha256(study.archive.OUT.read_bytes()).hexdigest()}
        if (comparison["status"] != "historical_validation" or comparison["sources"] != replay_sources
                or comparison["evidence_sha256"] != study.archive.STUDY.proof_hash(comparison["evidence"])
                or any(terms[key] != parent[key] for key in SETTINGS)):
            raise ValueError("Use the original execution window and costs in both paper forecasts")
        paid_at = rows.complete_at + study.archive.STUDY.AUDIT.SETTLEMENT_LAG
        earlier = rows.loc[paid_at.lt(started) & rows.probability.ge(RAW_FLOOR)]
        windows = earlier[["timestamp", "complete_at"]].drop_duplicates().sort_values("timestamp")
        if windows.timestamp.shift(-1).lt(windows.complete_at).any():
            raise ValueError("Model fitting requires separate four-hour market windows")
        with threadpool_limits(limits=2):
            fitted, support = study.fit_forecasts(earlier)
        coefficients = {**{name: fitted[name].tolist() for name in VECTORS}, "prior": fitted["prior"],
                        "costs": {side: [beta.tolist(), prior] for side, (beta, prior) in fitted["costs"].items()}}
        meta = {**{key: parent[key] for key in SETTINGS}, "parent_revision": parent["revision"], "mode": "paper_only",
                "registered_at_kst": kst_now().isoformat(), "latest_training_settlement_kst": paid_at.loc[earlier.index].max().isoformat(),
                "training_contracts": len(earlier), "training_clocks": len(windows), "support": support,
                "raw_support_floor": RAW_FLOOR, "candidate_cuts": list(CUTS), "recipe_sha256": recipe(),
                "source_hashes": {**hashes, "move_size_replay_sha256": sha256(historical).hexdigest()},
                "coefficients_sha256": study.archive.STUDY.proof_hash(coefficients)}
        meta["revision"] = study.archive.STUDY.proof_hash(meta)[:24]
        save_once(path, {"metadata": meta, "coefficients": coefficients})
        saved = load(parent, path)
    write_json(receipt, saved["metadata"])
    return saved["metadata"]


def context_key(meta, side):
    return f"{meta.get('policy_namespace', 'move_size')}/{meta['revision']}/{side}"


def nominee_inputs(rated, forecasts, state, raw_floor):
    quoted = pd.DataFrame([offer for offer in forecasts if offer["probability"] >= raw_floor])
    if quoted.empty:
        return quoted
    technical = ["r4", "relative4", "sd24", "log_turnover", "market_regime"]
    rows = quoted.join(rated.set_index("contract", verify_integrity=True)[technical], on="contract", validate="one_to_one")
    if not rows.market_regime.eq(state).all() or not np.isfinite(rows[technical[:-1]]).all(axis=None):
        raise ValueError("Each fixed nominee needs its complete closed-hour input")
    native = rows.price_up_probability.where(rows.verdict.eq("LONG"), rows.price_down_probability)
    return study.attach_prior(rows.assign(original_hurdle=rows.probability.div(native)))


def rate(db, plan, rated, forecasts, signal, state):
    meta = plan["metadata"]
    if not pd.Timestamp(meta["registered_at_kst"]) < signal or state not in policy.REGIMES:
        return {}
    book = nominee_inputs(rated, forecasts, state, RAW_FLOOR)
    if book.empty:
        return {}
    paired = {contract: {"revision": meta["revision"]} for contract in book.contract}
    for arm, (offered, fitted) in zip(ARMS, study.forecast_inputs(book, plan["fitted"]), strict=True):
        prediction = study.paid.predict(offered, fitted, "hourly")
        for row in offered.assign(**prediction).itertuples():
            note = {"verdict": row.verdict, "score": float(row.probability), "price_up": float(row.prefill_price_up),
                    "price_down": float(row.prefill_price_down), "strength": float(row.signed_strength)}
            if arm == "trial":
                note["adaptive_entry"] = policy.admission(db, context_key(meta, row.verdict), signal, state, note["score"])
            paired[row.contract][arm] = note
    return paired


def aligned(choice):
    up, down, score, signed = (choice[key] for key in ("price_up", "price_down", "score", "strength"))
    return (0. <= score <= max(up, down) <= 1. and 0. <= min(up, down) and up + down <= 1. + 1.e-10
            and np.isclose(signed, up - down, rtol=0., atol=1.e-10)
            and choice["verdict"] == ("LONG" if up >= down else "SHORT"))


def records(book, meta, observed, ready_lag, *, forecast_key=KEY, raw_floor=RAW_FLOOR):
    clocks, snapshots, exact = book
    picked, expected, invalid = [], 0, 0
    for clock in clocks:
        signal = clock["signal_at"]
        if signal <= meta["registered_at_kst"] or clock["market_regime"] not in policy.REGIMES:
            continue
        start, stop = (pd.Timestamp(clock[key]) for key in ("fill_at", "complete_at"))
        due = stop + ready_lag <= observed
        timed = (signal <= clock["sealed_at"] < clock["fill_at"]
                 and start - pd.Timestamp(signal) == pd.Timedelta(minutes=meta["entry_delay_minutes"])
                 and stop - start == pd.Timedelta(minutes=meta["hold_minutes"]))
        for quote in snapshots[signal]:
            if quote["probability"] < raw_floor:
                continue
            expected += 1
            pair = quote.get(forecast_key)
            if pair is None or pair["revision"] != meta["revision"]:
                continue
            if not timed or not all(aligned(pair[arm]) for arm in ARMS):
                invalid += 1
                continue
            receipt = exact.get((signal, quote["contract"])) if due else None
            sides = receipt.get("net_by_side", {}) if receipt else {}
            label = int(np.sign(receipt["price_change_pct"])) if all(side in sides for side in SIDES) else None
            picked.append({**{key: clock[key] for key in ("signal_at", "fill_at", "complete_at", "market_regime")},
                "contract": quote["contract"], "raw_score": quote["probability"], "due": due, "price_sign": label,
                **{arm: {**pair[arm], "net": sides.get(pair[arm]["verdict"])} for arm in ARMS}})
    return picked, expected, invalid


def price_comparison(rows):
    winners = {}
    for row in sorted(rows, key=lambda item: (-item["raw_score"], item["contract"])):
        winners.setdefault(row["signal_at"], row)
    booked = policy.disjoint_entries(list(winners.values()))
    paid = [row for row in booked if row["price_sign"] is not None]
    return {"reserved": len(booked), "settled": len(paid), "due_without_both_costed_sides": sum(row["due"] for row in booked) - len(paid),
            "direction_switches": sum(row["trial"]["verdict"] != row["fixed"]["verdict"] for row in paid),
            **{arm: {"direction_hits": sum(row["price_sign"] == (1 if row[arm]["verdict"] == "LONG" else -1) for row in paid),
                      "funded": observed_target(pd.Series([row[arm]["net"] for row in paid], dtype=float))} for arm in ARMS}}


def entry_comparison(rows, side):
    offers = {arm: {} for arm in ARMS}
    for arm in ARMS:
        scored = [row for row in rows if row[arm]["verdict"] == side]
        for row in sorted(scored, key=lambda item: (-item[arm]["score"], item["contract"])):
            offers[arm].setdefault(row["signal_at"], row)
    result = []
    for signal in sorted(offers["fixed"].keys() | offers["trial"].keys()):
        fixed, trial = (offers[arm].get(signal) for arm in ARMS)
        row = trial if trial is not None else fixed
        result.append({**{key: row[key] for key in ("signal_at", "fill_at", "complete_at", "price_sign")},
            "fixed_side": row["fixed"]["verdict"], "verdict": side, "score_valid": trial is not None,
            "fixed_score": fixed["fixed"]["score"] if fixed is not None else None,
            "fixed_net": fixed["fixed"]["net"] if fixed is not None else None,
            "probability": trial["trial"]["score"] if trial is not None else 0.,
            "trial_net": trial["trial"]["net"] if trial is not None else None,
            "confirmed_before_signal": bool(trial and trial["trial"]["adaptive_entry"]["eligible"])})
    return result


def entry_results(entries, observed, ready_lag, score, net, *, cut=TARGET):
    reserved = policy.disjoint_entries([row for row in entries if row[score] is not None and row[score] >= cut])
    due = [row for row in reserved if pd.Timestamp(row["complete_at"]) + ready_lag <= observed]
    paid = observed_target(pd.Series([row[net] for row in due if row[net] is not None], dtype=float))
    return {"reserved": len(reserved), "awaiting_four_hours": len(reserved) - len(due),
            "due_without_receipt": len(due) - paid["n"], "funded": paid}


def audit(db, meta, book, observed, ready_lag, *, forecast_key=KEY, raw_floor=RAW_FLOOR):
    rows, expected, invalid = records(book, meta, observed, ready_lag, forecast_key=forecast_key, raw_floor=raw_floor)
    comparisons = {state: [row for row in rows if row["market_regime"] == state] for state in policy.REGIMES}
    funded, rules = {}, {}
    for side in SIDES:
        groups = {state: entry_comparison(group, side) for state, group in comparisons.items()}
        rules[side] = policy.review(db, context_key(meta, side), groups, observed, cuts=CUTS)
        funded[side] = {}
        for state, entries in groups.items():
            observed_entries = [row for row in entries if pd.Timestamp(row["complete_at"]) + ready_lag <= observed]
            hypothetical = policy.disjoint_entries([row for row in entries if row["confirmed_before_signal"]])
            funded[side][state] = {"at_55_equal_count": policy.matched_trade_outcomes(observed_entries),
                "fixed_at_55": entry_results(entries, observed, ready_lag, "fixed_score", "fixed_net"),
                "trial_at_55": entry_results(entries, observed, ready_lag, "probability", "trial_net"),
                "confirmed_paper_entries": len(hypothetical), "confirmed_paper_funded": observed_target(pd.Series(
                    [row["trial_net"] for row in hypothetical if row["trial_net"] is not None], dtype=float))}
    return {"status": "observing" if rows else "awaiting_first_supported_clock", "mode": "paper_only",
            "scope": "Matched forecasts use identical contracts and fills. Entry portfolios are independent per regime and side.",
            **{key: meta[key] for key in ("revision", "parent_revision", "registered_at_kst", *SETTINGS)},
            "supported_parent_candidates": expected, "published_candidates": len(rows), "invalid_pairs": invalid,
            "missing_forecasts": expected - len(rows) - invalid,
            "same_contract": {"all": price_comparison(rows), **{state: price_comparison(group) for state, group in comparisons.items()}},
            "paper_by_side_and_regime": funded, "adaptive_rules": rules}


if __name__ == "__main__":
    value = register(registration.load()["metadata"])
    print("Pre-fill paired paper model registered", value["revision"], value["training_contracts"], value["registered_at_kst"], flush=True)
