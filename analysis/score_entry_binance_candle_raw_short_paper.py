"""Observe the frozen raw Binance short cutoff on new pre-fill paper forecasts."""

from hashlib import sha256
import json

import joblib
import pandas as pd

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_raw_direction_policy as policy
from score_entry_binance_candle_forward import save_once
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, TARGET, kst_now, observed_target
from simulation_review import regime_specialist_holdout_snapshot, write_json


RESULTS = registration.cross.OUT.parent
PATH = RESULTS / ".cache/binance_cross_section_raw_short_paper.joblib"
RECEIPT = RESULTS / "score_entry_binance_candle_cross_section_raw_short_paper_registration.json"
CUT, STATE = .575, "down"


def load(parent_revision):
    if not PATH.is_file():
        return None
    metadata = joblib.load(PATH)
    sealed = {key: value for key, value in metadata.items() if key != "revision"}
    if (registration.STUDY.proof_hash(sealed)[:24] != metadata["revision"] or metadata["parent_revision"] != parent_revision
            or metadata["mode"] != "paper_only" or metadata["side"] != "SHORT" or metadata["regime"] != STATE or metadata["cut"] != CUT):
        raise ValueError("Use the originally registered raw-short hypothesis and parent revision")
    return metadata


def register():
    parent = registration.load()["metadata"]
    metadata = load(parent["revision"])
    if metadata is None:
        parent_digest = sha256(registration.cross.OUT.read_bytes()).hexdigest()
        study = regime_specialist_holdout_snapshot(RESULTS.parent, parent_digest)
        supported = study["by_calendar"]["outside_cross_section_tests"][STATE]["raw_fixed_cuts"]["SHORT"][f"{CUT:.3f}"]
        if study["status"] != "settled" or study["funding_coverage"]["missing_exact"] or not supported["passes"]:
            raise ValueError("Register only after the frozen cutoff passes the new historical comparison")
        earlier = RESULTS / "score_entry_binance_candle_cross_section_2025_exact.json"
        earlier_bytes = earlier.read_bytes()
        reference = json.loads(earlier_bytes)["exact_2025"]["SHORT"][STATE][f"{CUT:.3f}"]
        source = RESULTS.parent / study["source"]
        sealed = {"registered_at_kst": kst_now().isoformat(), "parent_revision": parent["revision"], "mode": "paper_only",
                  "side": "SHORT", "regime": STATE, "cut": CUT, "required_win_rate": TARGET,
                  "calendar_2026": {"sha256": sha256(source.read_bytes()).hexdigest(), "funded": supported["funded"], "passed": supported["passes"]},
                  "calendar_2025": {"sha256": sha256(earlier_bytes).hexdigest(), "funded": reference["funded"], "passed": reference["passes"]}}
        metadata = save_once(PATH, {**sealed, "revision": registration.STUDY.proof_hash(sealed)[:24]})
    write_json(RECEIPT, metadata)
    return metadata


def audit(parent, book, observed, ready_lag):
    metadata = load(parent["revision"])
    if metadata is None:
        return None
    start = pd.Timestamp(metadata["registered_at_kst"])
    clocks, snapshots, receipts = book
    eligible, candidates = [], []
    screened, inconsistent = 0, 0
    for row in clocks:
        signal, published, fill, end = (pd.Timestamp(row[key]) for key in ("signal_at", "sealed_at", "fill_at", "complete_at"))
        if signal <= start or row["market_regime"] != STATE:
            continue
        if (not signal <= published < fill or fill - signal != pd.Timedelta(minutes=parent["entry_delay_minutes"])
                or end - fill != pd.Timedelta(minutes=parent["hold_minutes"])):
            inconsistent += 1
            continue
        screened += 1
        for choice in snapshots[row["signal_at"]]:
            if choice["verdict"] != "SHORT":
                continue
            if choice["price_down_probability"] <= choice["price_up_probability"]:
                inconsistent += 1
                continue
            actual = receipts.get((row["signal_at"], choice["contract"]))
            note = {key: row[key] for key in ("signal_at", "fill_at", "complete_at", "sealed_at")}
            net = actual["all_in_net_pct"] if actual else None
            note.update(contract=choice["contract"], probability=choice["probability"], fixed_score=choice["funded_score"],
                        trial_net=net, fixed_net=net, price_hit=actual["price_change_pct"] < 0. if actual else None)
            candidates.append(note)
            if choice["probability"] >= CUT:
                eligible.append(note)
    reserved = policy.disjoint_entries(eligible)
    mature = [row for row in reserved if pd.Timestamp(row["complete_at"]) + ready_lag <= observed]
    checked = [row for row in mature if row["trial_net"] is not None]
    paid = pd.DataFrame([{"net_pct": row["trial_net"], "block_start": row["signal_at"][:7], "contract": row["contract"]}
                         for row in checked], columns=["net_pct", "block_start", "contract"])
    verified = observed_target(paid.net_pct)
    months = int(paid.block_start.nunique())
    mature_candidates = [row for row in candidates if pd.Timestamp(row["complete_at"]) + ready_lag <= observed]
    enough = len(checked) >= MIN_CALIBRATION and months >= MIN_CONFIRMATION_MONTHS and len(checked) == len(mature)
    robust = enough and registration.STUDY.frontier.robust_at_cost(paid)
    state = "awaiting_forward_evidence" if not enough else ("absolute_target_met" if robust else "forward_target_failed")
    return {"status": state, "revision": metadata["revision"], "parent_revision": parent["revision"], "registered_at_kst": start.isoformat(),
            "mode": metadata["mode"], "regime": STATE, "side": "SHORT", "raw_score_cut": CUT, "screened_market_clocks": screened,
            "short_candidates": len(candidates), "eligible_clocks": len(eligible), "reserved_nonoverlapping": len(reserved),
            "awaiting_maturity": len(reserved) - len(mature), "missing_exact_receipts": len(mature) - len(checked),
            "inconsistent_forecasts": inconsistent, "settled_months": months, "funded": verified, "price_direction_hits": sum(row["price_hit"] for row in checked),
            "same_trade_count_at_registered_cuts": policy.matched_trade_outcomes(mature_candidates, CUT), "latest_admitted": reserved[-3:]}


if __name__ == "__main__":
    result = register()
    print(result["mode"], result["regime"], result["cut"], result["registered_at_kst"], result["revision"], flush=True)
