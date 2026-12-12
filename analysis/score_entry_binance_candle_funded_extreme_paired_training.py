"""Expand pre-2026 paired candidate evidence for surge and crash regimes."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_universe_paired_switch as switch
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


CALIBRATION, SCORE, STUDY, PAIR = switch.CALIBRATION, switch.SCORE, switch.STUDY, switch.PAIR
PRIOR, TOP = switch.EXTREME.PRIOR, CALIBRATION.TOP
OUT = switch.OUT.with_stem("score_entry_binance_candle_funded_extreme_paired_training")
RECEIPTS = OUT.parent / ".cache/binance_extreme_paired_training_receipts.json"
STATES = PRIOR.STATES


def training_clocks(existing, observed):
    market = STUDY.PAYOFF.funded.market_history(observed).market_state.loc[PRIOR.START:PRIOR.END]
    hours = market.loc[market.isin(STATES)].rename("market_regime").rename_axis("signal_at").reset_index()
    hours["timestamp"] = hours.signal_at + STUDY.ROTATION.ENTRY
    hours["complete_at"] = hours.timestamp + STUDY.ROTATION.HOLD
    hours["block_start"] = hours.signal_at.dt.to_period("M").dt.start_time
    hours = hours.loc[(hours.complete_at + SCORE.REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(PRIOR.END)]
    available = TOP.balanced.without_overlap(hours, existing[PRIOR.WINDOW])
    selected = STUDY.AUDIT.BOOK(available.assign(probability=0., ticker=""))[TOP.CLOCK].sort_values("timestamp")
    if selected.empty or selected.timestamp.shift(-1).lt(selected.complete_at).any():
        raise ValueError("Supplemental earlier pairs need distinct extreme market clocks")
    counts = {name: rows.market_regime.value_counts().reindex(STATES, fill_value=0).to_dict()
              for name, rows in (("settleable_hours", hours), ("outside_earlier_pairs", available), ("reserved", selected))}
    return selected, counts


def prepare(source, existing, sources):
    observed = kst_now()
    clocks, coverage = training_clocks(existing, observed)
    clocks = clocks.assign(scope="extreme_prior_2025", cohort="extreme_prior_2025")
    print("Supplemental extreme training clocks", coverage["reserved"], flush=True)
    settings, hashes, _, original, pool = SCORE.study_data()
    earlier, _, _, timing = SCORE.chronological_sets(original, pool)
    if timing["fit_before_2025"] != source["prior_score_fit"] or any(source["sources"][key] != value for key, value in hashes.items()):
        raise ValueError("The two 2025 candidate menus need their same already-frozen exact score")
    exact, costs, references = PRIOR.depth.joint.read_tapes()
    if any(settings[key] != value for key, value in costs.items() if key in SCORE.COSTS):
        raise ValueError("Reconstruct only the identical traded-price and funding model")
    parent, parent_fit, market = PRIOR.frozen_scores(clocks[TOP.CLOCK], exact, costs, references, include_market=True)
    end = PRIOR.START
    if any(pd.Timestamp(stamp) >= end for stamp in (parent_fit["training"]["last_closed_kst"], parent_fit["latest_calibration_exit_kst"])):
        raise ValueError("The original candidate forecast must be fitted before its 2025 choices")
    model = SCORE.expansion.fit_label_model(earlier, "funded_label")
    full = CALIBRATION.leaders_from_book(clocks, market, model)
    with threadpool_limits(limits=1):
        arms = model.predict_proba(parent[SCORE.expansion.FEATURES])
    fixed = parent.drop(columns=["scope", "cohort"], errors="ignore").merge(
        clocks[["signal_at", "scope", "cohort"]], on="signal_at", validate="one_to_one")
    if not fixed.signal_at.equals(parent.signal_at.reset_index(drop=True)) or not fixed.signal_at.is_unique or len(fixed) != len(full):
        raise ValueError("The original score and full-universe score must choose one candidate on each sealed earlier clock")
    fixed = fixed.assign(verdict=np.where(arms[:, 1] >= arms[:, 2], "LONG", "SHORT"), probability=arms[:, 1:].max(axis=1),
                         p_calibrated_long=arms[:, 1], p_calibrated_short=arms[:, 2])
    choices = {"fixed": STUDY.settlement.records(fixed, PAIR.FIELDS), "full": STUDY.settlement.records(full, CALIBRATION.FIELDS)}
    report = {**{key: source[key] for key in ("revision", "expanded_revision", *SCORE.COSTS)}, "status": "sealed_before_pricing", "sources": sources,
              "observed_at_kst": observed.isoformat(), "calendar_availability": coverage, "earlier_parent_fit": parent_fit,
              "earlier_exact_fit": timing["fit_before_2025"], "sealed_choices": choices, "seal_sha256": STUDY.proof_hash(choices),
              "protocol": "Pick chronologically disjoint 2025 extreme market clocks outside the prior paired-training holds. "
                          "Earlier exploratory records may use those market times. Reuse the two pre-2025 models and freeze either the original top "
                          "contract scored by the exact-label model or the top contract across the full book. Settle both choices at identical costs. "
                          "Add the paid pairs to the previous earlier model and keep the switch thresholds and all 2026 test choices fixed."}
    write_json(OUT, report)
    return report


def price(report, earlier_full):
    plans = report["sealed_choices"]
    if STUDY.proof_hash(plans) != report["seal_sha256"]:
        raise ValueError("Reprice the same earlier choices when exact funding or quotes need a retry")
    orders = {name: [{**row, "original_side": row["verdict"]} for row in rows] for name, rows in plans.items()}
    reuse = PAIR.receipts_for_plans({"earlier_leaders": earlier_full}, plans)
    receipts, coverage = TOP.pairs.prices(orders, reuse, RECEIPTS, pd.Timestamp(report["observed_at_kst"]))
    frames = {}
    for name in ("fixed", "full"):
        rows = STUDY.CALIBRATION.history.intervals(pd.DataFrame(plans[name])).join(receipts, on=PAIR.KEYS, validate="one_to_one")
        frames[name] = rows.assign(net_pct=rows.long_net_pct.where(rows.verdict.eq("LONG"), rows.short_net_pct))
    info = {"reused_receipts": len(reuse), "funding_coverage": coverage}
    if any(rows.net_pct.isna().any() for rows in frames.values()):
        write_json(OUT, {**report, **info, "status": "incomplete_pricing"})
        raise ValueError("Every supplemental fixed and full earlier choice needs an exact settlement")
    booked = {name: STUDY.settlement.records(rows, [*(PAIR.FIELDS if name == "fixed" else CALIBRATION.FIELDS), *PAIR.PAYMENTS, "net_pct"])
              for name, rows in frames.items()}
    return frames["fixed"].assign(selection_basis="all_supplemental_extreme_clocks"), frames["full"], {**info, "settled_training_choices": booked}


def run():
    source_raw = CALIBRATION.OUT.read_bytes()
    source, source_sha = json.loads(source_raw), sha256(source_raw).hexdigest()
    baseline_raw = switch.OUT.read_bytes()
    baseline = json.loads(baseline_raw)
    before = switch.load_fixed(source)
    if baseline["status"] != "settled" or baseline["calibration_sha256"] != source_sha or before[2] != baseline["paid_sources"]:
        raise ValueError("Use the same prior paid comparison and unchanged independent 2026 clocks")
    refs = {"baseline_switch_sha256": sha256(baseline_raw).hexdigest(), "calibration_sha256": source_sha, **before[2]}
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(source, before[0], refs)
    if report["sources"] != refs:
        raise ValueError("The original paired training, later evaluations and sealed extreme extension must remain pinned")
    _, verified_sha, earlier, held = switch.edge.inputs()
    if verified_sha != source_sha:
        raise ValueError("The baseline score calibration changed during the extended preparation")
    fixed, full, settlement = price(report, earlier)
    earlier_subset = earlier.loc[~earlier.signal_at.isin(full.signal_at)]
    projections, diagnostics, trained, _ = switch.choose(earlier_subset, held, source, supplemental=(fixed, full), fixed_sources=before)
    measures, qualified = switch.assess(projections)
    result = switch.records(projections, diagnostics, measures, qualified)
    if result["settled_choices"]["full_calibrated"] != baseline["settled_choices"]["full_calibrated"]:
        raise ValueError("The 2026 full-book forecasts must be identical after adding earlier pairs")
    write_json(OUT, {**report, **settlement, **result, "status": "settled", "training": trained, "test_clocks": len(held),
                     "previous_pair_support": baseline["training"]["context"], "previous_switches": sum(row["switch_to_full"] for row in baseline["switch_forecasts"])})
    print("Expanded extreme paired calibration", trained["time"]["positions"], len(held), int(diagnostics.switch_to_full.sum()), qualified, flush=True)


if __name__ == "__main__":
    run()
