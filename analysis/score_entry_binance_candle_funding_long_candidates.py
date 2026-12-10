"""Test additional native long instruments on the unchanged weekly funding calendar."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_action_rank as rank
import score_entry_binance_candle_funding_components as components
import score_entry_binance_candle_funding_downside as downside
import score_entry_binance_candle_funding_forward as forward
import score_entry_binance_candle_funding_refresh_timing as timing
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, observed_target
from simulation_review import write_json


PLAN = forward.plan_store
TWO = PLAN.TWO
COHORT = TWO.cohort
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_long_candidates.json")
CALIBRATION_HOLDOUT = pd.Timestamp("2026-07-01")


def extra_candidates(original):
    raw = joblib.load(COHORT.study.CACHE)["rows"]
    sample = raw.loc[raw.timestamp.isin(original.signal_at) & raw.verdict.eq("LONG") & raw.market_regime.isin(COHORT.QUANTILES)]
    models = [joblib.load(path)["models"] for path in (COHORT.forward.BUNDLE, COHORT.forward.EXTENDED_BUNDLE)]
    with threadpool_limits(limits=3):
        first, second = [COHORT.study.score(sample, model) for model in models]
    scored = COHORT.agreement.add_combinations(first, second.probability)
    keys = ["timestamp", "market_regime", "verdict"]
    order = scored.sort_values(["agreement", "ticker", "setup"], ascending=[False, True, True]).drop_duplicates([*keys, "ticker"])
    order = order.assign(native_rank=order.groupby(keys, sort=False).cumcount() + 1)
    same = order.loc[order.native_rank.eq(1)].set_index(["timestamp", "market_regime"]).ticker.reindex(original.loc["LONG"].index)
    if not same.equals(original.loc["LONG"].ticker):
        raise ValueError("Reconstructed top LONG alternatives changed the existing scheduled instrument")
    return order.loc[order.native_rank.isin([2, 3])].copy()


def scored_at_frozen_weights(rows, paper, control, reference):
    weights = {(entry["month_kst"], state): rule["funding_weight"] for entry in reference["training_months"]
               for state, rule in entry["by_regime"].items()}
    results = []
    for (month, regime), group in rows.groupby(["block_start", "market_regime"]):
        weight = weights[(month.isoformat(), regime)]
        results.append(forward.score_actions(paper, control, group, weight))
    return pd.concat(results).reindex(rows.index)


def compare(base, more):
    booked = rank.BOOK(base)
    challenger = rank.BOOK(more)
    changes = challenger.loc[~challenger.index.isin(booked.index)]
    new = changes.loc[~changes.index.isin(base.index)]
    rebooked = changes.loc[changes.index.isin(base.index)]
    displaced = booked.loc[~booked.index.isin(challenger.index)]
    if not new.verdict.eq("LONG").all():
        raise ValueError("The overlay may add only long entries")
    report = PLAN.pair.policy_summary(challenger)
    months = sorted(set(booked.block_start.unique()) | set(challenger.block_start.unique()))
    omissions = {month.isoformat(): float(challenger.loc[challenger.block_start.ne(month), "net_pct"].sum()
                                           - booked.loc[booked.block_start.ne(month), "net_pct"].sum()) for month in months}
    delta = float(challenger.net_pct.sum() - booked.net_pct.sum())
    return {"control": PLAN.pair.policy_summary(booked), "expanded": report, "added_longs": observed_target(new.net_pct),
            "rebooked_control": observed_target(rebooked.net_pct),
            "displaced_control": observed_target(displaced.net_pct), "net_delta_pct": delta, "omit_month_delta_pct": omissions,
            "passes_relative_holdout": bool(report["holdout_55_profit_and_omissions"] and delta > 0.
                                            and omissions and min(omissions.values()) > 0.)}


def add_open_clocks(base, offered):
    return pd.concat([base, offered.loc[~offered.index.isin(base.index)]])


def component_diagnostics(rows):
    moved = rows.loc[rows.move]

    def accuracy(group, probability, outcome):
        if group.empty:
            return {"n": 0, "predicted_pct": None, "observed_pct": None, "brier": None}
        weight = weighted_windows(group)
        predicted = group[probability]
        actual = group[outcome].astype(float)
        return {"n": len(group), "predicted_pct": float(100 * np.average(predicted, weights=weight)),
                "observed_pct": float(100 * np.average(actual, weights=weight)),
                "brier": float(np.average((predicted - actual).pow(2), weights=weight))}

    return {"movement": accuracy(rows, "movement_probability", "move"),
            "direction_given_movement": accuracy(moved, "conditional_probability", "long_win"),
            "four_hour_long_win": accuracy(rows, "probability", "long_win")}


def calibrate_long_pool(stored, extra, preceding, old_weekly):
    top = stored.loc["LONG"].assign(native_rank=1)
    extra = extra.assign(p_cost_move=extra.p_native + extra.p_reverse)
    ledger = pd.concat([top, extra], ignore_index=True)
    if ledger.duplicated([*rank.KEY, "ticker"]).any() or not ledger.verdict.eq("LONG").all():
        raise ValueError("Each instrument may enter the native-long calibration pool once per clock")
    ledger = components.inputs(ledger.assign(cost_sized_move=ledger.long_return.gt(0.) | ledger.short_return.gt(0.)))
    extended = ledger.loc[ledger.native_rank.gt(1)]
    heldout = extended.loc[extended.signal_at.ge(CALIBRATION_HOLDOUT)]
    base = old_weekly.loc[old_weekly.signal_at.ge(CALIBRATION_HOLDOUT)]
    forecasts, receipts = components.score_months(ledger, heldout)
    for receipt in receipts:
        if receipt["latest_known_settlement_kst"] is None or receipt["latest_known_settlement_kst"] >= receipt["month_kst"]:
            raise ValueError("Each native-long calibration must precede its holdout month")

    results = {}
    for mode in components.MODES:
        actions = components.actions(forecasts, mode)
        longs = actions.loc[actions.verdict.eq("LONG")]
        if mode == "raw" and not np.allclose(longs.probability, forecasts.p_native, rtol=0., atol=1e-12):
            raise ValueError("The unchanged native-long score must reproduce the published score")
        approved = longs.loc[longs.probability.ge(TARGET)]
        weekly = rank.best(rank.weekly_eligible(preceding, approved), "probability")
        report = compare(base, add_open_clocks(base, weekly))
        results[mode] = {"all": components.funnel(longs), "reliability": component_diagnostics(longs),
                         "by_regime": {state: {"funnel": components.funnel(group), "reliability": component_diagnostics(group)}
                                       for state, group in longs.groupby("market_regime")},
                         "long_only_at_55": observed_target(rank.BOOK(rank.best(approved, "probability")).net_pct),
                         "weekly_eligible_clocks": len(weekly), "weekly_overlay": report}
        print("Additional LONG calibration", mode, "max probability", round(100 * longs.probability.max(), 2),
              "weekly eligible", len(weekly), "net delta", round(report["net_delta_pct"], 2), flush=True)
    return {"holdout_start_kst": CALIBRATION_HOLDOUT.isoformat(), "later_quoted_alternatives": len(heldout),
            "monthly_calibration": receipts, "modes": results}


def run(funding_cache, proposal_cache, baseline_cache):
    content = PLAN.blend.OUTPUT.read_bytes()
    source = sha256(content).hexdigest()
    proposal = joblib.load(proposal_cache)
    baseline = joblib.load(baseline_cache)
    weekly = json.loads(timing.OUTPUT.read_text(encoding="utf-8"))
    if not source == proposal["source_sha256"] == baseline["source_sha256"] == weekly["reference_sha256"]:
        raise ValueError("Candidate quotes must match the registered funding forecasts")
    control = forward.combined.load()
    month = pd.Timestamp("2026-12-01")
    paper = PLAN.load(PLAN.month_path(month, PLAN.PLANS), control)
    if paper["metadata"]["evidence_sha256"] != source:
        raise ValueError("The paper model must share the verified funding-score source")
    stored = proposal["proposals"][2026]
    reference = json.loads(content)["results"]["2026"]
    preceding = baseline["forecasts"][2026]
    checks = scored_at_frozen_weights(stored, paper, control, reference)
    if not np.allclose(checks[["p_native", "p_reverse"]], stored[["p_native", "p_reverse"]], rtol=0., atol=1e-12):
        raise ValueError("Active model files did not reproduce the earlier-only 2026 funding scores")
    same = PLAN.blend.direction.action(stored)
    pd.testing.assert_frame_equal(same[["ticker", "verdict", "probability", "net_pct"]],
                                  preceding.loc[preceding.signal_at.dt.year.eq(2026), ["ticker", "verdict", "probability", "net_pct"]],
                                  rtol=0., atol=1e-12)
    candidates = extra_candidates(stored)
    print("Additional native candidates", candidates.native_rank.value_counts().sort_index().to_dict(), flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        funding_task = pool.submit(PLAN.funding.load_funding, candidates, funding_cache)
        quoted, quote_receipt = TWO.load_paths(candidates, fourth_minute=True, extra_features=PLAN.ranges.attach_ranges, ranges=True)
        tapes, funding_receipt = funding_task.result()
    if quoted.empty:
        raise ValueError("The additional long candidates have no complete minute quotes")
    if not quoted.verdict.eq("LONG").all():
        raise ValueError("Only native-long alternatives are part of this comparison")
    funded = PLAN.funding.attach(quoted, tapes)
    features = funded.assign(abs_two=funded.confirmation_pct.abs(), abs_four=funded.prefill_move_pct.abs(),
                             abs_market_four=funded.prefill_market_pct.abs(), signed_four=funded.prefill_move_pct,
                             signed_market_four=funded.prefill_market_pct)
    scored = scored_at_frozen_weights(features, paper, control, reference)
    new = scored.assign(probability=scored.p_native, net_pct=scored.long_return, adverse_wick_to_atr=scored.long_wick_to_atr)
    eligible = new.loc[new.probability.ge(TARGET)]
    original_above = same.loc[same.probability.ge(TARGET)]
    old_weekly = downside.weekly_choices(original_above, weekly["results"]["2026"])
    expected = weekly["results"]["2026"]["policies"]["week_monday"]["one_position"]
    if observed_target(rank.BOOK(old_weekly).net_pct) != expected:
        raise ValueError("The original weekly strategy changed in the extra-long comparison")
    best_weekly = rank.best(rank.weekly_eligible(preceding, eligible), "probability")
    wick = reference["frozen_wick"]
    old_fixed = PLAN.ranges.apply(same, wick)
    fixed_reference = reference["models"]["monthly_regime_blend"]["policies"]["fixed_55_and_wick"]["one_position"]
    if observed_target(rank.BOOK(old_fixed).net_pct) != fixed_reference:
        raise ValueError("The fixed 55% and wick control changed in the extra-long comparison")
    best_fixed = rank.best(PLAN.ranges.apply(eligible, wick), "probability")
    arms = {"extra_long_fixed_55_and_wick": (old_fixed, best_fixed), "extra_long_original_weekly": (old_weekly, best_weekly)}
    results = {label: compare(old, add_open_clocks(old, offered)) for label, (old, offered) in arms.items()}
    print("Quoted alternatives", len(new), "above 55", len(eligible), "eligible weekly", len(best_weekly), flush=True)
    for name, value in results.items():
        print(name, value["added_longs"]["n"], value["added_longs"]["wins"], round(value["net_delta_pct"], 2), flush=True)
    fields = ["signal_at", "ticker", "market_regime", "native_rank", "probability", "net_pct", "adverse_wick_to_atr"]
    details = eligible[fields].assign(signal_at=lambda rows: rows.signal_at.map(pd.Timestamp.isoformat)).to_dict("records")
    calibration = calibrate_long_pool(stored, new, preceding, old_weekly)
    write_json(OUTPUT, {"funding_archive_sha256": source, "model_revision": paper["metadata"]["revision"], "holdout_year": 2026,
                        "original_long_candidate_clocks": len(stored.loc["LONG"]), "alternative_clocks_by_rank": candidates.native_rank.value_counts().to_dict(),
                        "quoted_alternatives": len(new), "at_or_above_55": details, "weekly_eligible_clocks": len(best_weekly),
                        "results": results, "long_pool_component_calibration": calibration,
                        "quote_coverage": quote_receipt, "funding_coverage": funding_receipt,
                        "win_floor": TARGET, "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY,
                        "hold_minutes": TWO.movement.minute.HOLD_MINUTES, "fee_per_side": PLAN.funding.ARCHIVE.FEE,
                        "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "protocol": ("Replay the second and third distinct native-long instruments on the original 2026 hourly calendar. "
                                     "Use the verified prior-year models and historical monthly funding weights. The extra candidates "
                                     "can open only LONG positions at a clock without an incumbent in the corresponding strategy, "
                                     "and compete chronologically for one four-hour slot. Keep existing entry delay, costs, 55% floor "
                                     "and week-specific market-regime rules. Report any displaced trades and month omissions. In the "
                                     "July onward walk-forward test, fit monotone movement and conditional long-direction calibrations "
                                     "on all available native-long ranks, using outcomes settled before each month. Compare all four "
                                     "adjustments on the same rank-two and rank-three alternatives and apply the same 55% and weekly rules.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funding-cache", type=Path, required=True)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    args = parser.parse_args()
    run(args.funding_cache, args.proposal_cache, args.baseline_cache)
