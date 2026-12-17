"""Freeze the validated wide 4h score and observe it on future paper contracts."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_prospective_validation as prospective
import score_entry_binance_candle_raw_direction_policy as policy
import score_entry_binance_candle_wide_vintage_consensus_paper as consensus
from score_entry_binance_candle_forward import save_once
from score_entry_net_policy_audit import kst_now, observed_target
from simulation_review import write_json


KEY = "wide_horizon_paper"
TRIAL_KEY = "wide_horizon_trial"
ROOT = registration.RECEIPT.parent
PROOF = ROOT / "score_entry_binance_candle_wide_horizon_extension.json"
HISTORICAL = ROOT / "score_entry_binance_candle_wide_horizon_replay.json"
FROZEN = ROOT / ".cache/binance_wide_horizon_paper.joblib"
RECEIPT = ROOT / "score_entry_binance_candle_wide_horizon_paper_registration.json"
TERMS = prospective.TERMS[1:]
HOUR = pd.Timedelta(hours=1)
PROTOCOL = "frozen_wide_4h_same_contract_grid_v1"
ARM = "wide_4h"
HISTORY = ROOT.parent / "history_binance"
BAR_COLUMNS = ["open", "high", "low", "close", "volume"]


def load(parent, path=FROZEN):
    if not path.is_file():
        return None
    pack = joblib.load(path)
    metadata, model_bytes = pack["metadata"], pack["model_bytes"]
    digest = prospective.fingerprint({name: value for name, value in metadata.items() if name != "revision"})
    first = pd.Timestamp(metadata["first_signal_kst"])
    registered = pd.Timestamp(metadata["registered_at_kst"])
    if (metadata["revision"] != digest[:24] or sha256(model_bytes).hexdigest() != metadata["models_sha256"]
            or metadata["parent_revision"] != parent["revision"] or metadata["protocol"] != PROTOCOL
            or metadata["mode"] != "paper_only" or parent["mode"] != "paper_only"
            or first != registered.floor("h") + HOUR or any(metadata[key] != parent[key] for key in TERMS)):
        raise ValueError("The fixed wide paper model or execution terms changed after registration")
    return {"metadata": metadata, **joblib.load(BytesIO(model_bytes))}


def due(plan, signal):
    first = pd.Timestamp(plan["metadata"]["first_signal_kst"])
    hold = pd.Timedelta(minutes=plan["metadata"]["hold_minutes"])
    return signal >= first and (signal - first) % hold == pd.Timedelta(0)


def build(parent):
    import score_entry_binance_candle_wide_horizon_replay as wide

    wide_bytes, extension_bytes = HISTORICAL.read_bytes(), PROOF.read_bytes()
    history, extension = json.loads(wide_bytes), json.loads(extension_bytes)
    for source in (history, extension):
        if (source["status"] != "historical_validation" or any(source[key] != parent[key] for key in TERMS)
                or wide.replay.STUDY.proof_hash(source["plan"]) != source["seal_sha256"]
                or wide.replay.STUDY.proof_hash(source["evidence"]) != source["evidence_sha256"]):
            raise ValueError("Register only the previously tested model at the original execution terms")
    original_path = wide.replay.archive.PARENT.OUT
    original = json.loads(original_path.read_bytes())
    material = wide.replay.archive.PARENT.REF.PARSE(pd.DataFrame(original["plan"]["registered"]))
    decoded, _ = wide.replay.attach(material)
    panel, _, _ = wide.build_panel(wide.replay.HISTORY)
    with threadpool_limits(limits=2):
        models, costs, _ = wide.fit_panel(panel, widths=(4,), fit_payoff=False)
        rated = score(decoded, {"price_model": models[4], "cost_models": costs, "features": wide.INPUTS})
    expected = pd.DataFrame(history["plan"]["wide_4h"])
    expected["signal_at"] = pd.to_datetime(expected.signal_at, format="ISO8601")
    keys = wide.replay.archive.PARENT.REF.KEYS
    columns = ["probability", "price_up_probability", "price_down_probability", "signed_strength"]
    if (not rated[[*keys, "verdict"]].reset_index(drop=True).equals(expected[[*keys, "verdict"]])
            or not np.allclose(rated[columns], expected[columns], rtol=0., atol=1.e-9)):
        raise ValueError("The prospective model must reproduce every held contract, side and score")
    checked = kst_now()
    return {"price_model": models[4], "cost_models": costs, "features": wide.INPUTS}, {
        **{key: parent[key] for key in TERMS}, "parent_revision": parent["revision"], "protocol": PROTOCOL,
        "mode": "paper_only", "model_method": "wide_4h", "registered_at_kst": checked.isoformat(),
        "first_signal_kst": (checked.floor("h") + HOUR).isoformat(), "features": wide.INPUTS,
        "reproduced_historical_clocks": len(rated), "training_contract_windows": len(panel),
        "source_sha256": {HISTORICAL.name: sha256(wide_bytes).hexdigest(), PROOF.name: sha256(extension_bytes).hexdigest()},
    }


def register():
    parent = json.loads(registration.RECEIPT.read_bytes())
    if (loaded := load(parent)) is None:
        fitted, metadata = build(parent)
        stream = BytesIO()
        joblib.dump(fitted, stream, compress=3)
        serialized = stream.getvalue()
        metadata["models_sha256"] = sha256(serialized).hexdigest()
        metadata["revision"] = prospective.fingerprint(metadata)[:24]
        save_once(FROZEN, {"metadata": metadata, "model_bytes": serialized})
        loaded = load(parent)
    write_json(RECEIPT, loaded["metadata"])
    return loaded["metadata"]


def score(rows, plan):
    from score_entry_binance_candle_wide_horizon_replay import direction_score

    inputs = rows[plan["features"]].astype("float32")
    cost = {side: model.predict_proba(inputs)[:, 1] for side, model in plan["cost_models"].items()}
    down, up, long, probability = direction_score(plan["price_model"].predict_proba(inputs), cost)
    return rows.assign(verdict=np.where(long, "LONG", "SHORT"), price_up_probability=up, price_down_probability=down,
                       signed_strength=up - down, probability=probability)


def closed_forecast(feature, plan):
    row = score(feature, plan).iloc[0]
    forecast = {"verdict": row.verdict, "score": float(row.probability), "price_up": float(row.price_up_probability),
                "price_down": float(row.price_down_probability), "strength": float(row.signed_strength)}
    prospective.forecast(forecast["verdict"], forecast["score"], forecast["price_up"], forecast["price_down"], forecast["strength"])
    return forecast


def bars_through(ticker, live, signal, directory):
    local = pd.read_csv(directory / f"binance_{ticker}_1h.csv", usecols=["ts_kst", *BAR_COLUMNS])
    local["ts_kst"] = pd.to_datetime(local.ts_kst, format="ISO8601")
    end = signal - HOUR
    history = local.drop_duplicates("ts_kst", keep="last").set_index("ts_kst").sort_index().loc[:end]
    checked = live.loc[:end, BAR_COLUMNS].sort_index()
    common = history.index.intersection(checked.index)
    if not np.allclose(history.loc[common, BAR_COLUMNS], checked.loc[common, BAR_COLUMNS], rtol=1.e-9, atol=1.e-10):
        raise ValueError(f"Pre-fill archive disagrees with closed public bars for {ticker}")
    closed = pd.concat([history.loc[~history.index.isin(checked.index)], checked]).sort_index().asfreq("h")
    recent = closed.reindex(pd.date_range(end=end, periods=25, freq="h"))
    if not np.isfinite(recent[BAR_COLUMNS].to_numpy()).all() or not recent.volume.gt(0.).all():
        raise ValueError(f"The chosen wide paper contract needs its 25 latest traded closed hours: {ticker}")
    return closed


def nominated_forecast(plan, choices, frames, signal, state, *, directory=HISTORY):
    import prob_model

    if not due(plan, signal):
        return None
    choice = min(choices, key=lambda item: (-item["probability"], item["contract"]))
    ticker = choice["ticker"]
    candle = bars_through(ticker, frames[ticker], signal, directory)
    btc = candle if ticker == "BTC" else bars_through("BTC", frames["BTC"], signal, directory)
    feature = prob_model.build_features(candle).iloc[[-1]].assign(btc_r24=100. * (btc.close.iat[-1] / btc.close.iat[-25] - 1.))
    for regime in policy.REGIMES:
        feature[f"market_{regime}"] = float(state == regime)
    if not np.isfinite(feature[plan["features"]].to_numpy()).all():
        raise ValueError("The chosen contract has incomplete wide pre-fill features")
    forecast = closed_forecast(feature, plan)
    entry = {"revision": plan["metadata"]["revision"], "trial": forecast}
    if (previous := plan.get("consensus")) is not None and due(previous, signal):
        try:
            older = closed_forecast(feature, previous)
            entry[consensus.TRIAL_KEY] = {"revision": previous["metadata"]["revision"], "older": older,
                                         "trial": consensus.agreement(older, forecast)}
        except (KeyError, ValueError, TypeError) as error:
            entry["vintage_consensus_error"] = str(error)
    return choice, entry


def policy_revision(metadata, side):
    return f"{metadata['revision']}/{ARM}/{side}"


def audit(db, metadata, book, observed, ready_lag):
    def decode(choice):
        fixed = prospective.forecast(choice["verdict"], choice["probability"], choice["price_up_probability"], choice["price_down_probability"])
        score = None
        entry = choice.get(TRIAL_KEY)
        if entry is not None and entry["revision"] == metadata["revision"]:
            trial = entry["trial"]
            score = prospective.forecast(trial["verdict"], trial["score"], trial["price_up"], trial["price_down"], trial["strength"])
        return {"registered": fixed, ARM: score}

    rows, counts = prospective.eligible_slots(metadata, book, observed, ready_lag, decode=decode)
    profiles, confirmations = prospective.results(rows, arm_names=("registered", ARM))
    contexts = {side: {state: [] for state in policy.REGIMES} for side in ("LONG", "SHORT")}
    locked, realized = [], []
    first, delay = pd.Timestamp(metadata["first_signal_kst"]), pd.Timedelta(minutes=metadata["entry_delay_minutes"])
    hold = pd.Timedelta(minutes=metadata["hold_minutes"])
    expired = max(0, (observed - first - delay) // hold + 1)
    counts["wide_sealed"] = profiles[ARM]["forecast_slots"]
    counts["wide_missing_after_fill"] = expired - sum(row["arms"][ARM] is not None and pd.Timestamp(row["fill_at"]) <= observed for row in rows)
    counts["wide_eligible_for_settlement"] = sum(row["arms"][ARM] is not None and row["due"] for row in rows)
    for row in rows:
        trial, base = row["arms"][ARM], row["arms"]["registered"]
        if trial is None:
            continue
        base_side, trial_side = base["verdict"], trial["verdict"]
        for side in dict.fromkeys((base_side, trial_side)):
            trial_same, fixed_same = side == trial_side, side == base_side
            if row["due"]:
                contexts[side][row["market_regime"]].append({
                    **{key: row[key] for key in ("signal_at", "fill_at", "complete_at", "price_sign")},
                    "probability": trial["score"] if trial_same else 0., "fixed_score": base["score"] if fixed_same else None,
                    "score_valid": trial_same, "trial_net": row["net_by_side"].get(trial_side) if trial_same else None,
                    "fixed_net": row["net_by_side"].get(base_side), "verdict": side, "fixed_side": base_side})
        choice = next(item for item in book[1][row["signal_at"]] if item["contract"] == row["contract"])
        rule = choice[TRIAL_KEY].get("paper_entry", {})
        if rule.get("eligible"):
            if rule["review_sealed_at_kst"] >= row["signal_at"] or trial["score"] < rule["cut"]:
                raise ValueError("A wide paper admission must use a rule sealed before its signal")
            locked.append(row)
            if row["due"] and trial_side in row["net_by_side"]:
                realized.append(row["net_by_side"][trial_side])
    rules = {side: policy.review(db, policy_revision(metadata, side), states, observed) for side, states in contexts.items()}
    status = "observing" if counts["wide_sealed"] else ("awaiting_first_wide_forecast" if expired else "awaiting_first_signal")
    return {"status": status,
            "mode": "paper_only", "revision": metadata["revision"], "parent_revision": metadata["parent_revision"],
            "first_signal_kst": metadata["first_signal_kst"], "as_of_kst": observed.isoformat(), "slots": counts,
            "arms": profiles, "qualifying_contexts": confirmations, "rules_by_side": rules,
            "sealed_paper_admissions": {"count": len(locked), "settled": observed_target(pd.Series(realized, dtype=float))}}


if __name__ == "__main__":
    result = register()
    print(result["revision"], result["first_signal_kst"], result["reproduced_historical_clocks"], flush=True)
