"""Compare the fixed annual-model agreement gate with the newer wide model in paper."""

from hashlib import sha256
from io import BytesIO

import joblib
import pandas as pd

import score_entry_binance_candle_prospective_validation as prospective
import score_entry_binance_candle_raw_direction_policy as policy
from score_entry_net_policy_audit import observed_target


KEY = "wide_vintage_consensus_paper"
TRIAL_KEY = "vintage_consensus"
ARM = "same_side_conservative"
PROTOCOL = "frozen_wide_vintage_agreement_same_contract_v1"
ROOT = prospective.DIRECTORY
FROZEN = ROOT / ".cache/binance_wide_vintage_consensus_paper.joblib"
RECEIPT = ROOT / "score_entry_binance_candle_wide_vintage_consensus_paper_registration.json"
TERMS = prospective.TERMS[1:]


def first_slot(wide, registered):
    anchor = pd.Timestamp(wide["first_signal_kst"])
    duration = pd.Timedelta(minutes=wide["hold_minutes"])
    return anchor + max(0, (registered - anchor) // duration + 1) * duration


def load(wide, path=FROZEN):
    if not path.is_file():
        return None
    packed = joblib.load(path)
    meta, model_bytes = packed["metadata"], packed["model_bytes"]
    payload = {name: value for name, value in meta.items() if name != "revision"}
    registered = pd.Timestamp(meta["registered_at_kst"])
    if (meta["revision"] != prospective.fingerprint(payload)[:24] or meta["protocol"] != PROTOCOL
            or meta["mode"] != "paper_only" or wide["mode"] != "paper_only"
            or meta["parent_revision"] != wide["parent_revision"] or meta["wide_revision"] != wide["revision"]
            or any(meta[key] != wide[key] for key in TERMS) or registered <= pd.Timestamp(wide["registered_at_kst"])
            or pd.Timestamp(meta["first_signal_kst"]) != first_slot(wide, registered)
            or meta["older_model_sha256"] != sha256(model_bytes).hexdigest()):
        raise ValueError("The fixed annual models or agreed execution terms changed after registration")
    model = joblib.load(BytesIO(model_bytes))
    if model["features"] != wide["features"]:
        raise ValueError("The two vintages must use the same closed features")
    return {"metadata": meta, **model}


def decode(item):
    return prospective.forecast(item["verdict"], item["score"], item["price_up"], item["price_down"], item["strength"])


def agreement(older, newer):
    for item in (older, newer):
        decode(item)
    if older["verdict"] != newer["verdict"]:
        return None
    up = (older["price_up"] + newer["price_up"]) / 2.
    down = (older["price_down"] + newer["price_down"]) / 2.
    combined = {"verdict": newer["verdict"], "score": min(older["score"], newer["score"]),
                "price_up": up, "price_down": down, "strength": up - down}
    decode(combined)
    return combined


def policy_revision(meta, side):
    return f"{meta['revision']}/{ARM}/{side}"


def audit(db, plan, wide, book, observed, ready_lag):
    meta = plan["metadata"]

    def forecasts(choice):
        current = choice.get("wide_horizon_trial", {})
        control = decode(current["trial"]) if current.get("revision") == wide["revision"] else None
        observed_trial = current.get(TRIAL_KEY)
        if observed_trial is not None:
            if control is None or observed_trial["revision"] != meta["revision"]:
                raise ValueError("Each consensus record needs the fixed wide comparison at the same clock")
            combined = agreement(observed_trial["older"], current["trial"])
            if combined != observed_trial["trial"]:
                raise ValueError("The sealed agreement forecast differs from its two constituent models")
        return {"registered": control, ARM: decode(combined) if observed_trial is not None and combined else None,
                "attempted": observed_trial is not None,
                "paper_entry": observed_trial.get("paper_entry") if observed_trial is not None else None}

    rows, slots = prospective.eligible_slots(meta, book, observed, ready_lag, decode=forecasts)
    paired = [row for row in rows if row["arms"]["attempted"]]
    arms, diagnostics = prospective.results(paired, arm_names=("registered", ARM))
    arms[wide["model_method"]] = arms.pop("registered")
    slots.update(compared=len(paired), agreed=arms[ARM]["forecast_slots"],
                 disagreed=len(paired) - arms[ARM]["forecast_slots"],
                 compared_due=sum(row["due"] for row in paired))
    incompletely_compared = sum(pd.Timestamp(row["fill_at"]) <= observed for row in rows if not row["arms"]["attempted"])
    slots["missing_comparisons_after_fill"] = slots["missing_after_fill"] + incompletely_compared
    contexts = {side: {state: [] for state in policy.REGIMES} for side in ("LONG", "SHORT")}
    admitted, outcomes = 0, []
    for row in paired:
        fixed, trial = row["arms"]["registered"], row["arms"][ARM]
        side = fixed["verdict"]
        net = row["net_by_side"].get(side)
        if row["due"]:
            contexts[side][row["market_regime"]].append({
                **{key: row[key] for key in ("signal_at", "fill_at", "complete_at", "price_sign")},
                "fixed_score": fixed["score"], "fixed_side": side, "fixed_net": net, "verdict": side,
                "probability": trial["score"] if trial else 0., "score_valid": trial is not None,
                "trial_net": net if trial else None})
        rule = row["arms"]["paper_entry"]
        if rule and rule.get("eligible"):
            if trial is None or rule["review_sealed_at_kst"] >= row["signal_at"] or trial["score"] < rule["cut"]:
                raise ValueError("Consensus paper admission must follow a rule sealed before the same signal")
            admitted += 1
            if net is not None:
                outcomes.append(net)
    rules = {side: policy.review(db, policy_revision(meta, side), states, observed) for side, states in contexts.items()}
    return {"status": "observing" if paired else ("awaiting_comparison" if slots["opened"] else "awaiting_first_signal"),
            "mode": meta["mode"], "revision": meta["revision"], "parent_revision": meta["parent_revision"],
            "wide_revision": meta["wide_revision"], "first_signal_kst": meta["first_signal_kst"],
            "as_of_kst": observed.isoformat(), "slots": slots, "arms": arms, "qualifying_contexts": diagnostics,
            "rules_by_side": rules, "sealed_paper_admissions": {"count": admitted, "settled": observed_target(pd.Series(outcomes, dtype=float))},
            "selection_sha256": prospective.fingerprint([{key: row[key] for key in ("signal_at", "contract", "arms")} for row in paired])}
