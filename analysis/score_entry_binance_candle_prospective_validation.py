"""Register an independent, non-overlapping validation grid for sealed Binance paper forecasts."""

from hashlib import sha256
import json
from math import isclose, isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

import score_entry_binance_candle_raw_direction_policy as policy
from score_entry_net_policy_audit import ROOT, TARGET, kst_now, observed_target


DIRECTORY = ROOT / "results"
FAMILY = "score_entry_binance_candle_cross_section"
PARENT = DIRECTORY / f"{FAMILY}_paper_registration.json"
REGISTRATION = DIRECTORY / f"{FAMILY}_prospective_validation_registration.json"
TRIALS = {name: f"{name}_trial" for name in ("break_even", "expanded_training", "funded_outcome")}
ARMS = ("registered", "funded_score", *TRIALS)
TERMS = ("revision", "fee_per_side", "slippage_per_side", "hold_minutes", "entry_delay_minutes", "score_floor")
SCHEME = "fixed_grid_same_contract_v1"


def fingerprint(payload):
    return sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def create_registration(parent, trials, checked):
    if parent["mode"] != "paper_only" or parent["hold_minutes"] != 240 or parent["score_floor"] != TARGET:
        raise ValueError("The benchmark must be the registered four-hour paper model at the same score floor")
    revisions = {}
    for name, trial in trials.items():
        if (trial["parent_revision"] != parent["revision"] or trial["mode"] != "paper_only"
                or any(trial[key] != parent[key] for key in TERMS[1:])
                or pd.Timestamp(trial["registered_at_kst"]) >= checked):
            raise ValueError(f"Preserve the earlier paper-only {name} forecast and original execution assumptions")
        revisions[name] = trial["revision"]
    if set(revisions) != set(TRIALS) or pd.Timestamp(parent["registered_at_kst"]) >= checked:
        raise ValueError("All forecast models must already be registered before the study is opened")
    stamp = checked.floor("h") + pd.Timedelta(hours=1)
    payload = {**{key: parent[key] for key in TERMS[1:]}, "parent_revision": parent["revision"], "trial_revisions": revisions,
               "registered_at_kst": checked.isoformat(), "first_signal_kst": stamp.isoformat(),
               "protocol": SCHEME, "mode": "paper_only", "minimum_positions": policy.MIN_CALIBRATION,
               "minimum_entry_months": policy.MIN_CONFIRMATION_MONTHS}
    return {**payload, "validation_revision": fingerprint(payload)[:24]}


def load_registration(parent, path=REGISTRATION):
    if not path.is_file():
        return None
    saved = json.loads(path.read_bytes())
    payload = {key: value for key, value in saved.items() if key != "validation_revision"}
    registered = pd.Timestamp(saved["registered_at_kst"])
    start = pd.Timestamp(saved["first_signal_kst"])
    if (saved["protocol"] != SCHEME or fingerprint(payload)[:24] != saved["validation_revision"]
            or saved["mode"] != "paper_only" or saved["parent_revision"] != parent["revision"]
            or any(saved[key] != parent[key] for key in TERMS[1:]) or set(saved["trial_revisions"]) != set(TRIALS)
            or start != registered.floor("h") + pd.Timedelta(hours=1)
            or saved["minimum_positions"] != policy.MIN_CALIBRATION or saved["minimum_entry_months"] != policy.MIN_CONFIRMATION_MONTHS):
        raise ValueError("The prospective validation calendar or forecast registrations changed")
    return saved


def register(path=REGISTRATION):
    parent = json.loads(PARENT.read_bytes())
    if (existing := load_registration(parent, path)) is not None:
        return existing
    trials = {name: json.loads((DIRECTORY / f"{FAMILY}_{name}_paper_registration.json").read_bytes()) for name in TRIALS}
    spec = create_registration(parent, trials, kst_now())
    # Publish the complete document once, even if two processes try to reserve the next grid.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as artifact:
        temporary = Path(artifact.name)
        json.dump(spec, artifact, ensure_ascii=False, indent=2, allow_nan=False)
    try:
        os.link(temporary, path)
    except FileExistsError:
        return load_registration(parent, path)
    finally:
        temporary.unlink()
    return spec


def forecast(side, score, up, down, strength=None):
    if score is None:
        return None
    signed = up - down
    if (not all(isfinite(number) for number in (up, down, score)) or min(up, down) < 0.
            or up + down > 1. + 1.e-10 or not 0. <= score <= max(up, down) + 1.e-10
            or side != ("LONG" if up >= down else "SHORT")
            or (strength is not None and not isclose(strength, signed, rel_tol=0., abs_tol=1.e-10))):
        raise ValueError("A pre-entry score must support its stated price direction")
    return {"verdict": side, "score": score}


def forecasts(choice, revisions):
    side, up, down = (choice[key] for key in ("verdict", "price_up_probability", "price_down_probability"))
    funded, direction = choice.get("funded_score"), choice.get("funded_direction_probability")
    if funded is not None and direction is not None and (not isfinite(direction) or not .5 <= direction <= 1.
                                                        or not isfinite(funded) or not 0. <= funded <= direction):
        raise ValueError("A calibrated funded score must respect its matched calibrated direction")
    result = {"registered": forecast(side, choice["probability"], up, down),
              "funded_score": {"verdict": side, "score": funded} if funded is not None and direction is not None else None}
    for name, key in TRIALS.items():
        entry = choice.get(key)
        result[name] = None
        if entry is not None and entry["revision"] == revisions[name]:
            trial = entry["trial"]
            result[name] = forecast(trial["verdict"], trial["score"], trial["price_up"], trial["price_down"], trial["strength"])
    return result


def eligible_slots(spec, book, observed, ready_lag, *, decode=None):
    first = pd.Timestamp(spec["first_signal_kst"])
    duration = pd.Timedelta(minutes=spec["hold_minutes"])
    delay = pd.Timedelta(minutes=spec["entry_delay_minutes"])
    clocks, snapshots, exact = book
    opened = max(0, (observed - first) // duration + 1)
    expired = max(0, (observed - first - delay) // duration + 1)
    rows = []
    last_complete = None
    for clock in sorted(clocks, key=lambda item: item["signal_at"]):
        signal = pd.Timestamp(clock["signal_at"])
        if signal < first or signal > observed or (signal - first) % duration:
            continue
        sealed, fill, complete = (pd.Timestamp(clock[key]) for key in ("sealed_at", "fill_at", "complete_at"))
        if (not signal <= sealed < fill or sealed > observed or fill != signal + delay or complete != fill + duration
                or (last_complete is not None and fill < last_complete) or clock["market_regime"] not in policy.REGIMES):
            raise ValueError("Validation accepts only a pre-fill seal on its originally reserved, disjoint clock")
        choices = snapshots[clock["signal_at"]]
        if not choices:
            continue
        # Retain the contract with the highest sealed raw score even if a rival has a receipt or a larger trial score.
        choice = min(choices, key=lambda offer: (-offer["probability"], offer["contract"]))
        arms = forecasts(choice, spec["trial_revisions"]) if decode is None else decode(choice)
        due = complete + ready_lag <= observed
        receipt = exact.get((clock["signal_at"], choice["contract"])) if due else None
        reward = receipt.get("net_by_side", {}) if receipt is not None else {}
        if receipt is not None and choice["verdict"] not in reward:
            reward = {**reward, choice["verdict"]: receipt["all_in_net_pct"]}
        move = receipt["price_change_pct"] if receipt is not None else None
        if (move is not None and not isfinite(move)) or not all(isfinite(value) for value in reward.values()):
            raise ValueError("Validation requires finite exact receipts at the original execution terms")
        sign = None if move is None else int(move > 0.) - int(move < 0.)
        rows.append({**{key: clock[key] for key in ("signal_at", "fill_at", "complete_at", "market_regime")},
                     "contract": choice["contract"], "due": due, "price_sign": sign, "arms": arms, "net_by_side": reward})
        last_complete = complete
    absent = expired - sum(pd.Timestamp(row["fill_at"]) <= observed for row in rows)
    return rows, {"opened": opened, "sealed": len(rows), "missing_after_fill": absent, "eligible_for_settlement": sum(row["due"] for row in rows)}


def settled_diagnosis(rows):
    counts = {"right_direction_and_win": 0, "right_direction_but_nonpositive": 0, "opposite_or_flat_and_win": 0,
              "opposite_or_flat_and_nonpositive": 0}
    for row in rows:
        right = row["price_sign"] == (1 if row["verdict"] == "LONG" else -1)
        won = row["trial_net"] > 0.
        if right:
            key = "right_direction_and_win" if won else "right_direction_but_nonpositive"
        else:
            key = "opposite_or_flat_and_win" if won else "opposite_or_flat_and_nonpositive"
        counts[key] += 1
    required = (round(TARGET * 100) * len(rows) + 99) // 100
    optimistic = len(rows) - counts["opposite_or_flat_and_nonpositive"]
    return {**counts, "wins_needed_for_55": required, "max_wins_if_correct_direction_losses_were_rescued": optimistic,
            "wins_still_needed_at_that_limit": max(0, required - optimistic)}


def price_direction_counts(rows):
    hits = sum(row["price_sign"] == (1 if row["verdict"] == "LONG" else -1) for row in rows)
    flat = sum(row["price_sign"] == 0 for row in rows)
    return {"settled": len(rows), "correct": hits, "opposite": len(rows) - hits - flat, "flat": flat}


def results(rows, *, arm_names=ARMS):
    summary, confirmed = {}, []
    for name in arm_names:
        contexts = {}
        selected, directional = [], []
        for row in rows:
            trial, fixed = (row["arms"][key] for key in (name, "registered"))
            fixed_side, trial_side = fixed["verdict"], trial["verdict"] if trial is not None else fixed["verdict"]
            for side in dict.fromkeys((fixed_side, trial_side)):
                has_trial = trial is not None and trial_side == side
                details = {**{key: row[key] for key in ("signal_at", "fill_at", "complete_at", "price_sign")},
                           "due": row["due"], "probability": trial["score"] if has_trial else 0.,
                           "fixed_score": fixed["score"] if side == fixed_side else None,
                           "score_valid": has_trial, "trial_net": row["net_by_side"].get(side) if has_trial else None,
                           "fixed_net": row["net_by_side"].get(fixed_side), "verdict": side, "fixed_side": fixed_side}
                if row["due"]:
                    contexts.setdefault((row["market_regime"], side), []).append(details)
                if has_trial and row["price_sign"] is not None:
                    directional.append(details)
                if details["probability"] >= TARGET:
                    selected.append(details)
        paid = [row for row in selected if row["trial_net"] is not None]
        diagnosis = settled_diagnosis(paid)
        hits = diagnosis["right_direction_and_win"] + diagnosis["right_direction_but_nonpositive"]
        funded = observed_target(pd.Series([row["trial_net"] for row in paid], dtype=float))
        profile = {"forecast_slots": sum(row["arms"][name] is not None for row in rows), "admitted_at_55": len(selected),
                   "admitted_awaiting_maturity": sum(not row["due"] for row in selected),
                   "admitted_due_without_receipt": sum(row["due"] for row in selected) - len(paid),
                   "settled_price_hits_at_55": hits, "settled_at_55": funded, "performance_gate": policy.funded_performance_gate(funded),
                   "price_directions_including_below_55": price_direction_counts(directional),
                   "settlement_diagnosis": diagnosis,
                   "by_regime_and_side": {}}
        for (state, side), group in contexts.items():
            evidence = policy.proof(group, TARGET, diagnostics=True)
            context = f"{state}/{side}"
            admitted = [row for row in group if row["probability"] >= TARGET and row["trial_net"] is not None]
            priced = [row for row in group if row["score_valid"] and row["price_sign"] is not None]
            profile["by_regime_and_side"][context] = {"settled": evidence["funded"], "months": evidence["verified_trade_months"],
                                                     "matched_n": evidence["matched_trade_count_and_cost"]["positions_per_arm"],
                                                     "performance_gate": evidence["performance_gate"],
                                                     "enough_evidence": evidence["enough_evidence"], "failed_checks": evidence["failed_checks"],
                                                     "price_directions_including_below_55": price_direction_counts(priced),
                                                     "settlement_diagnosis": settled_diagnosis(admitted)}
            if name != "registered" and evidence["passes"]:
                confirmed.append({"arm": name, "context": context, "cut": TARGET})
        summary[name] = profile
    return summary, confirmed


def audit(spec, book, observed, ready_lag):
    rows, counts = eligible_slots(spec, book, observed, ready_lag)
    profiles, confirmations = results(rows)
    regimes = {state: {"sealed": 0, "eligible_for_settlement": 0} for state in policy.REGIMES}
    for row in rows:
        state = regimes[row["market_regime"]]
        state["sealed"] += 1
        state["eligible_for_settlement"] += row["due"]
    return {"status": "observing" if rows else "awaiting_first_signal", "mode": spec["mode"],
            "validation_revision": spec["validation_revision"], "first_signal_kst": spec["first_signal_kst"], "as_of_kst": observed.isoformat(),
            "slots": counts, "slots_by_regime": regimes, "arms": profiles, "qualifying_contexts": confirmations,
            "selection_sha256": fingerprint([{key: row[key] for key in ("signal_at", "contract", "arms")} for row in rows])}


if __name__ == "__main__":
    print(json.dumps(register(), ensure_ascii=False, indent=2))
