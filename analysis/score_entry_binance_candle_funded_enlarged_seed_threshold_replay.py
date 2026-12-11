"""Replay the two-stage paper cutoff with additional settled 2025 history."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_2025_unrecorded_replay as earlier
import score_entry_binance_candle_funded_adaptive_threshold_replay as selector
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


OUT = selector.OUT.with_stem("score_entry_binance_candle_funded_enlarged_seed_threshold_replay")
MODE = "enlarged_2025_seed"


def additional_paid(settings, sources, timing):
    raw = earlier.OUT.read_bytes()
    report = json.loads(raw)
    if (report["status"] != "settled"
            or any(report[key] != settings[key] for key in ("revision", *selector.score.COSTS))
            or any(report["sources"][key] != sources[key] for key in ("expanded_training_sha256", "exact_labels_sha256"))):
        raise ValueError("The additional 2025 study must use the same archived cost and exact label inputs")
    start, end = selector.score.REPLAY.BEFORE_2025, selector.score.REPLAY.BEFORE_2026
    parent = report["fit"]["original"]
    if (report["fit_cutoff_kst"] != start.isoformat() or report["fit"]["exact_labels"] != timing["fit_before_2025"]
            or any(pd.Timestamp(stamp) >= start for stamp in (parent["training"]["last_closed_kst"], parent["latest_calibration_exit_kst"]))):
        raise ValueError("The seed scores must be fitted before their 2025 outcomes")

    expected = earlier.verify_plan(report)
    tape = earlier.STUDY.CALIBRATION.history.intervals(pd.DataFrame(report["settled_orders"]))
    coverage = report["funding_coverage"]
    if not len(expected) or not len(tape) == len(expected) == report["verified_positions"] == coverage["exact_funding"]:
        raise ValueError("Require precise funded outcomes for every sealed 2025 contract")
    if earlier.STUDY.settlement.records(tape, earlier.FIELDS) != report["plan"]["selected"]:
        raise ValueError("The funded positions must match the sealed scores, times and contracts")
    lag = selector.score.REPLAY.joint.AUDIT.SETTLEMENT_LAG
    if not (tape.signal_at.ge(start) & (tape.complete_at + lag).lt(end)).all():
        raise ValueError("The seed positions must be verifiable before the 2026 test")
    rows = tape.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    if not np.isfinite(rows[["long_net", "short_net", *selector.blend.HEADS, *selector.blend.EXACT]]).all(axis=None):
        raise ValueError("Each added seed clock needs both paid outcomes and both scores")
    return rows, {"sha256": sha256(raw).hexdigest(), "positions": len(rows),
                  "by_regime": rows.market_regime.value_counts().to_dict(), "selection_basis": tape.selection_basis.value_counts().to_dict()}


def run():
    settings, sources, timing, revision, seed, cases = selector.replay_inputs()
    baseline_raw = selector.OUT.read_bytes()
    baseline = json.loads(baseline_raw)
    if (baseline["status"] != "settled" or baseline["sources"] != sources or baseline["expanded_revision"] != revision
            or baseline["fit"] != timing or any(baseline[key] != settings[key] for key in ("revision", *selector.score.COSTS))):
        raise ValueError("Compare with the settled control on the same 2026 archives, model and costs")
    additional, receipt = additional_paid(settings, sources, timing)
    additional = additional[selector.COLUMNS]
    enlarged = pd.concat([seed, additional], ignore_index=True).sort_values("timestamp")
    if not enlarged.signal_at.is_unique or enlarged.timestamp.shift(-1).lt(enlarged.complete_at).any():
        raise ValueError("The prior sample and added 2025 sample must have disjoint clocks and windows")
    print("Settled 2025 position counts", len(seed), len(additional), len(enlarged), flush=True)

    by_scope, earlier_seed_comparison = {}, {}
    for scope, held in cases.groupby("scope"):
        control = baseline["by_scope"][scope]["earlier_2025_seed"]
        if (control["seed_clocks"] != len(seed)
                or [row["signal_at"] for row in control["sealed_decisions"]] != held.signal_at.map(pd.Timestamp.isoformat).tolist()):
            raise ValueError(f"The 2025 control and 2026 test clocks must remain fixed for {scope}")
        outcome = selector.replay(enlarged, held[selector.COLUMNS], settings)
        if outcome["fixed_policies"] != control["fixed_policies"]:
            raise ValueError(f"The 2026 fixed-cut control changed for {scope}")
        by_scope[scope] = {MODE: outcome}
        earlier_seed_comparison[scope] = {key: control[key] for key in ("seed_clocks", "test_clocks", "first_candidate_rule", "first_qualified_rule", "first_admitted")}
        earlier_seed_comparison[scope]["adaptive"] = control["adaptive"]["overall"]
        print(scope, "test clocks", outcome["test_clocks"], "candidate", outcome["first_candidate_rule"] is not None,
              "confirmed", outcome["first_qualified_rule"] is not None, "paid", outcome["adaptive"]["overall"]["paid"]["n"], flush=True)

    states = selector.adaptive.STATES
    observed = [modes[MODE]["adaptive"] for modes in by_scope.values()]
    write_json(OUT, {**settings, "status": "settled", "observed_at_kst": kst_now().isoformat(), "sources": sources,
                     "expanded_revision": revision, "fit": timing, "additional_2025_seed": receipt,
                     "baseline_replay_sha256": sha256(baseline_raw).hexdigest(), "earlier_seed_comparison": earlier_seed_comparison,
                     "by_scope": by_scope, "passes_all_samples": {MODE: all(item["overall"]["passes_forward_validation"] for item in observed)},
                     "passes_all_samples_by_regime": {state: all(item["by_regime"][state]["passes_forward_validation"] for item in observed)
                                                      for state in states},
                     "protocol": "Add newly priced, pre-2025 scored and funded windows to the existing 2025 selection history. "
                                 "Keep the original 2026 direction scores, groups, dates, fees, slippage and funded payouts. "
                                 "Choose cuts from earlier verified outcomes and confirm each with later 2026 outcomes. "
                                 "The added 2025 coverage includes all archived score crossings or direction disagreements plus "
                                 "a deterministic sample of low-score agreements. The 2026 disagreement sample is selected by direction. "
                                 "All replay decisions are written to temporary SQLite ledgers."})


if __name__ == "__main__":
    run()
