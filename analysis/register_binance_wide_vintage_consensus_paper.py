"""Reproduce the sealed annual comparison before registering fresh agreement forecasts."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_prospective_validation as prospective
import score_entry_binance_candle_wide_horizon_paper as wide
import score_entry_binance_candle_wide_horizon_vintage as vintage
import score_entry_binance_candle_wide_vintage_consensus_paper as consensus
from score_entry_binance_candle_forward import save_once
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


def match(offers, expected):
    keys = [*vintage.REF.KEYS, "market_regime", "cohort", "verdict", "passes_loss_gate"]
    values = ["probability", "price_up_probability", "price_down_probability", "signed_strength"]
    target = pd.DataFrame(expected)
    target["signal_at"] = pd.to_datetime(target.signal_at, format="ISO8601")
    if (not offers[keys].reset_index(drop=True).equals(target[keys])
            or not np.allclose(offers[values], target[values], rtol=0., atol=1.e-9)):
        raise ValueError("Rebuilt vintages must reproduce every sealed nomination, forecast and eligibility decision")


def build(current):
    source, frozen_current, terms, sources, _ = vintage.sources()
    prior_bytes = vintage.OUT.read_bytes()
    report = json.loads(prior_bytes)
    if (report["status"] != "historical_validation" or report["sources"] != sources
            or current["metadata"] != frozen_current["metadata"]
            or report["current_model_revision"] != current["metadata"]["revision"]
            or any(report[key] != terms[key] for key in terms)
            or prospective.fingerprint(report["plan"]) != report["seal_sha256"]
            or prospective.fingerprint(report["evidence"]) != report["evidence_sha256"]):
        raise ValueError("Register only the fixed historical agreement comparison and its exact cost terms")
    w = vintage.WIDE
    panel, _, _ = w.build_panel(w.replay.HISTORY, start=vintage.EARLY, fit_before=vintage.CUTOFF)
    final_label = panel.clock.max() + 24 * w.HOUR
    if len(panel) != report["older_fit"]["rows"] or final_label.isoformat() != report["older_fit"]["last_24h_label_kst"]:
        raise ValueError("The earlier vintage must preserve its original training dates and coverage")
    decoded, _ = w.replay.attach(source)
    old_validation = decoded.loc[decoded.cohort.eq("exact_2025")]
    comparison = decoded.loc[decoded.signal_at.ge(w.replay.START)]
    if len(decoded) != len(source) or old_validation.empty or comparison.empty or not final_label < vintage.CUTOFF < old_validation.signal_at.min():
        raise ValueError("Use the complete frozen calendars after the earlier vintage's last training outcome")
    with threadpool_limits(limits=2):
        prices, cost, _ = w.fit_panel(panel, widths=(4,), fit_payoff=False)
        older = {"price_model": prices[4], "cost_models": cost, "features": w.INPUTS}
        match(vintage.choose(old_validation, vintage.directional_prices(older, old_validation)), report["plan"]["older_2025_test"])
        forecasts = vintage.pairs(comparison, vintage.directional_prices(older, comparison),
                                   vintage.directional_prices(current, comparison))
    for label, frame in forecasts.items():
        match(frame, report["plan"][label])
    print(f"Reproduced {len(old_validation)} exact 2025 forecasts and {len(comparison)} matched 2026 forecasts.", flush=True)
    registered = kst_now()
    meta = current["metadata"]
    return older, {
        **{key: meta[key] for key in consensus.TERMS}, "parent_revision": meta["parent_revision"], "wide_revision": meta["revision"],
        "mode": "paper_only", "protocol": consensus.PROTOCOL, "registered_at_kst": registered.isoformat(),
        "first_signal_kst": consensus.first_slot(meta, registered).isoformat(),
        "historical_report_sha256": sha256(prior_bytes).hexdigest(), "historical_forecasts_sha256": report["seal_sha256"],
        "training_contract_windows": len(panel), "reproduced_2025_clocks": len(old_validation),
        "reproduced_2026_clocks": len(comparison),
    }


def register():
    parent = json.loads(registration.RECEIPT.read_bytes())
    current = wide.load(parent)
    if current is None:
        raise ValueError("Register the newer wide paper model first")
    if (existing := consensus.load(current["metadata"])) is None:
        older, meta = build(current)
        buffer = BytesIO()
        joblib.dump(older, buffer, compress=3)
        model_bytes = buffer.getvalue()
        meta["older_model_sha256"] = sha256(model_bytes).hexdigest()
        meta["revision"] = prospective.fingerprint(meta)[:24]
        save_once(consensus.FROZEN, {"metadata": meta, "model_bytes": model_bytes})
        existing = consensus.load(current["metadata"])
    write_json(consensus.RECEIPT, existing["metadata"])
    return existing["metadata"]


if __name__ == "__main__":
    result = register()
    print(result["revision"], result["first_signal_kst"], result["reproduced_2026_clocks"], flush=True)
