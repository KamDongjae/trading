"""Seal pre-entry calibration comparisons alongside the existing USD-M paper candidate."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from score_entry_context import FEE, SLIP
from score_entry_net_policy_audit import ROOT, TARGET, kst_now, observed_target, score_win_order
from simulation_review import write_json


PLANS = ROOT / "strategies" / "binance_funding_paper_calibration"
SOURCE = ROOT / "results" / "score_entry_binance_candle_funding_move_and_direction.json"
STATES = ("up", "down", "surge", "crash")
MODES = ("raw_probability", "direction_only", "move_and_direction")
CONTEXT = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "win_floor")
VALUES = (FEE, SLIP, 5, 240, TARGET)


def signature(trial):
    content = {key: value for key, value in trial.items() if key != "revision"}
    return sha256(json.dumps(content, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate(trial):
    month, registered, trained = (pd.Timestamp(trial[key]) for key in ("month_kst", "registered_at_kst", "latest_training_exit_kst"))
    if (trial["revision"] != signature(trial) or tuple(trial[key] for key in CONTEXT) != VALUES
            or not trained < month == month.to_period("M").start_time <= registered < month + pd.DateOffset(months=1)):
        raise ValueError("The frozen calibration plan does not match its training window, signature or execution costs")
    fields = {"direction": {"intercept", "prefill_move_atr", *STATES}, "movement": {"intercept", "prior_logit", *STATES}}
    for head, keys in fields.items():
        values = trial[head]
        if set(values) != keys or not all(isfinite(value) for value in values.values()):
            raise ValueError(f"Invalid frozen {head} coefficients")
    if trial["movement"]["prior_logit"] <= 0.:
        raise ValueError("The movement calibration must preserve score direction")
    return trial


def capture(choice, metadata, signal, regime, *, directory=PLANS):
    path = directory / f"{signal:%Y-%m}.json"
    if not path.is_file():
        return None
    trial = validate(json.loads(path.read_bytes()))
    if (trial["funding_revision"] != metadata["revision"] or trial["combined_revision"] != metadata["base_revision"]
            or trial["month_kst"] != signal.to_period("M").start_time.isoformat()
            or signal <= pd.Timestamp(trial["registered_at_kst"])):
        return None
    p = float(choice.probability)
    movement = float(choice.p_native + choice.p_reverse)
    if not 0. <= p <= movement <= 1. or movement == 0:
        raise ValueError("Raw paper probabilities must conserve cost-sized movement")
    raw_long = (p if choice.verdict == "LONG" else movement - p) / movement
    shift = -1 if choice.short_origin else 1
    prefill = float(np.clip(shift * choice.signed_four / choice.atr_pct, -2., 2.))
    if regime not in (*STATES, "range"):
        raise ValueError("A frozen calibration needs a known five-state market regime")
    d, m = trial["direction"], trial["movement"]
    q = float(expit(logit(np.clip(raw_long, .001, .999)) + d["intercept"] + d.get(regime, 0.) + d["prefill_move_atr"] * prefill))
    revised = float(expit(m["intercept"] + m.get(regime, 0.) + m["prior_logit"] * logit(np.clip(movement, .025, .975))))
    side = q if choice.verdict == "LONG" else 1. - q
    return {"revision": trial["revision"], "scores": {MODES[0]: [p, movement - p],
            MODES[1]: [movement * side, movement * (1. - side)], MODES[2]: [revised * side, revised * (1. - side)]}}


def same_receipt(recorded, expected):
    if expected is None or recorded is None:
        return expected is recorded
    if recorded["revision"] != expected["revision"] or set(recorded["scores"]) != set(MODES):
        return False
    return all(len(recorded["scores"][name]) == 2 and np.allclose(recorded["scores"][name], expected["scores"][name], rtol=0., atol=1e-12)
               for name in MODES)


def readiness(observed, funding_plans, *, directory=PLANS):
    path = directory / f"{observed:%Y-%m}.json"
    if not path.is_file():
        return {"status": "not_registered"}
    try:
        trial = validate(json.loads(path.read_bytes()))
        plan = funding_plans[trial["funding_revision"]]["metadata"]
        if (plan["base_revision"] != trial["combined_revision"] or plan["month_kst"] != trial["month_kst"]
                or pd.Timestamp(trial["registered_at_kst"]) > observed):
            raise ValueError("The frozen calibration is outside the active funding scorer's time window")
    except (KeyError, OSError, ValueError, TypeError) as failure:
        return {"status": "unavailable", "detail": str(failure)}
    return {"status": "registered", **{key: trial[key] for key in ("revision", "registered_at_kst", "latest_training_exit_kst")}}


def summarize(book, funded, execute):
    eligible = book.loc[book.calibration_receipt.notna()]
    samples = {}
    for mode in MODES:
        probabilities = pd.DataFrame([receipt["scores"][mode] for receipt in eligible.calibration_receipt],
                                     index=eligible.index, columns=["picked_probability", "reverse_probability"])
        reverse = probabilities.reverse_probability.gt(probabilities.picked_probability)
        preferred = probabilities.max(axis=1)
        scored = eligible.assign(probability=preferred, verdict=eligible.verdict.where(~reverse, eligible.verdict.map({"LONG": "SHORT", "SHORT": "LONG"})))
        orders = execute(scored.loc[scored.probability.ge(TARGET)])
        measured = funded.loc[funded.index.intersection(eligible.index)]
        selected = measured.net_pct.where(~reverse.reindex(measured.index), measured.opposite_net_pct)
        exact_scores = probabilities.loc[measured.index]
        original_won = measured.net_pct.gt(0.)
        either_won = original_won | measured.opposite_net_pct.gt(0.)
        accuracy = None if measured.empty else {
            "original_side_brier": float((exact_scores.picked_probability - original_won).pow(2).mean()),
            "movement_brier": float((exact_scores.sum(axis=1) - either_won).pow(2).mean()),
            "score_order": score_win_order(measured.assign(trial_probability=exact_scores.picked_probability),
                                           "trial_probability", ("month", "regime", "verdict"))}
        grouped = scored.assign(funded_net_pct=selected)
        contexts = {f"{regime}/{side}": {"sealed": len(rows), "above_55": int(rows.probability.ge(TARGET).sum()),
                    "funded": observed_target(rows.funded_net_pct.dropna())} for (regime, side), rows in grouped.groupby(["regime", "verdict"])}
        samples[mode] = {"above_55": int(preferred.ge(TARGET).sum()), "booked_positions": len(orders),
                         "funded_positions": observed_target(selected.loc[selected.index.intersection(orders.index)]),
                         "all_funded_pairs": observed_target(selected), "score_accuracy": accuracy, "by_regime_and_side": contexts}
    return {"sealed_candidates": len(eligible), "modes": samples}


def register(source, control, plans, timestamp):
    month = timestamp.to_period("M").start_time
    plan = next((item["metadata"] for item in plans.values() if item["metadata"]["month_kst"] == month.isoformat()), None)
    if plan is None:
        raise ValueError("Register the matching monthly funding paper model first")
    historical = source.read_bytes()
    report = json.loads(historical)
    if tuple(report[name] for name in CONTEXT[:-1]) != VALUES[:-1]:
        raise ValueError("The archived calibration and paper execution must use the same costs and horizon")
    d, m = (next(item for item in report[key] if item["month_kst"] == month.isoformat())
            for key in ("monthly_direction_fits", "monthly_movement_fits"))
    details = {"month_kst": month.isoformat(), "registered_at_kst": timestamp.isoformat(),
               "combined_revision": control["metadata"]["revision"], "funding_revision": plan["revision"],
               "source_sha256": sha256(historical).hexdigest(), "direction": d["coefficients"], "movement": m["coefficients"],
               "latest_training_exit_kst": max(d["latest_exact_exit_kst"], m["latest_exit_kst"]), **dict(zip(CONTEXT, VALUES, strict=True))}
    details["revision"] = signature(details)
    validate(details)
    path = PLANS / f"{month:%Y-%m}.json"
    if path.exists():
        raise ValueError("The monthly paper calibration is already frozen")
    write_json(path, details)
    return path, details


if __name__ == "__main__":
    import score_entry_binance_candle_funding_forward as funding

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    control = funding.combined.load()
    path, details = register(args.source, control, funding.load_plans(control), kst_now())
    print(path.name, details["revision"], details["registered_at_kst"], flush=True)
