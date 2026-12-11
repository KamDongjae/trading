"""Price alternatives to the top Binance score on the same closed, funded four-hour clocks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_calibrated_paper as paper
import score_entry_binance_candle_funded_calibrated_transfer as study
import score_entry_binance_candle_rotation_candidate_pool as paired
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


FRESH, AUDIT = study.FRESH, study.AUDIT
OUT = study.OUT.with_stem("score_entry_binance_candle_funded_calibrated_pair_selection")
BAND = .05
TREND = {"up": "LONG", "surge": "LONG", "down": "SHORT", "crash": "SHORT"}
RULES = ("near_score_liquidity", "near_score_lower_tail", "market_direction_diagnostic")
FIELDS = [*study.FIELDS, "typical", "estimated_severe_loss"]
TIMINGS = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")


def inputs(path):
    raw = study.OUT.read_bytes()
    archive = json.loads(raw)
    plan = joblib.load(path)
    settings = {field: archive[field] for field in TIMINGS}
    if (archive["status"] != "settled" or any(plan["metadata"][key] != value for key, value in settings.items())
            or plan["metadata"]["prior_model"] != archive["prior_model"] or plan["metadata"]["payoff_proof"] != archive["prior_payoff_fit"]):
        raise ValueError("The paired test must reproduce the same frozen scores and exact funded costs")
    if study.proof_hash(archive["sealed_orders"]) != archive["sealed_plan_sha256"]:
        raise ValueError("The original candidate calendar must match the archived settlement seal")
    original = study.CALIBRATION.history.intervals(pd.DataFrame(archive["settled_orders"]))
    old = original.loc[original.cohort.eq(FRESH.WIDE) & original.probability.ge(TARGET)]
    if not old.signal_at.is_unique or old.empty or old.net_pct.isna().any():
        raise ValueError("Every original liquid-universe admission needs its own paid outcome")
    return old, plan, {**settings, "baseline_sha256": sha256(raw).hexdigest()}


def same_direction(rows, side):
    long = side == "LONG"
    return rows.assign(verdict=side, probability=rows.p_calibrated_long if long else rows.p_calibrated_short,
                       estimated_severe_loss=rows.p_large_long_loss if long else rows.p_large_short_loss)


def rank(batch, field, ascending):
    return batch.sort_values([field, "probability", "contract"], ascending=[ascending, False, True]).iloc[0]


def choose(batch, current):
    same_side = same_direction(batch, current.verdict)
    near = same_side.loc[same_side.probability.ge(max(TARGET, current.probability - BAND) - 1e-12)]
    if near.empty or not near.contract.eq(current.contract).any():
        raise ValueError("An alternative pool must include the initially selected contract")
    direction = TREND.get(current.market_regime)
    return {"near_score_liquidity": rank(near, "typical", False),
            "near_score_lower_tail": rank(near, "estimated_severe_loss", True),
            "market_direction_diagnostic": (rank(same_direction(batch, direction), "probability", False) if direction else
                                            near.loc[near.contract.eq(current.contract)].iloc[0])}


def locked_candidates(old, plan):
    wide = old[["signal_at", "timestamp", "complete_at", "block_start", "market_regime"]].reset_index(drop=True)
    features = FRESH.score_features(old.iloc[:0], wide, include_turnover=True)
    features = features.assign(origin=study.ORIGIN.LIQUID, original_side=None, long_net=np.nan, short_net=np.nan)
    with threadpool_limits(limits=2):
        calculated = study.fixed_calibration(study.PAYOFF.predict_bands(plan["payoff"], features), plan["calibration"])
    top = calculated.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True]).drop_duplicates("signal_at")
    prior = old.set_index("signal_at").sort_index()
    top = top.set_index("signal_at").sort_index()
    if (not top.index.equals(prior.index) or not (top[["contract", "verdict"]] == prior[["contract", "verdict"]]).all(axis=None)
            or not np.allclose(top[["probability", "p_calibrated_long", "p_calibrated_short"]],
                               prior[["probability", "p_calibrated_long", "p_calibrated_short"]], atol=1e-10, rtol=0.)):
        raise ValueError("The paired selection must exactly reproduce all original best-score decisions")
    variants = {key: [] for key in RULES}
    for stamp, group in calculated.groupby("signal_at"):
        for arm, choice in choose(group, prior.loc[stamp]).items():
            variants[arm].append(choice)
    return {arm: study.settlement.records(pd.DataFrame(choices), FIELDS) for arm, choices in variants.items()}, len(calculated)


def prices(plan, old, cache, observed):
    all_choices = pd.DataFrame([row for orders in plan.values() for row in orders])
    all_choices = study.CALIBRATION.history.intervals(all_choices).drop_duplicates(["signal_at", "contract"])
    keys = ["signal_at", "contract"]
    base_index = pd.MultiIndex.from_frame(old[keys])
    new_keys = pd.MultiIndex.from_frame(all_choices[keys])
    new = all_choices.loc[~new_keys.isin(base_index)].assign(net_pct=np.nan)
    paid, proof = study.settlement.settle(new, observed, cache)
    fields = [*keys, "long_net_pct", "short_net_pct", "long_funding_pct"]
    receipts = pd.concat([old[fields], paid[fields]], ignore_index=True).set_index(keys)
    if not receipts.index.is_unique:
        raise ValueError("Each paired contract and clock must have exactly one settlement")
    return receipts, proof


def compare(current, alternative, diagnostic):
    paired_result = paired.matched_comparison(alternative, current, same_side=not diagnostic)
    old = current.set_index("signal_at")
    new = alternative.set_index("signal_at")
    changed = old.contract.ne(new.contract) | old.verdict.ne(new.verdict)
    changed_pair = paired.matched_comparison(new.loc[changed].reset_index(), old.loc[changed].reset_index(), same_side=not diagnostic)
    ranks = pd.concat([old.loc[changed].reset_index(), new.loc[changed].reset_index()], ignore_index=True)
    return {**paired_result, "changed_direction": int(old.verdict.ne(new.verdict).sum()),
            "below_fixed_score_floor": int(alternative.probability.lt(TARGET).sum()), "changed_only": changed_pair,
            "score_order_on_changed_same_side_pairs": score_win_order(ranks, "probability", ("signal_at", "verdict")),
            "positive_net_at_55_after_omissions": (paired_result["matched_funded_count"] == len(current)
                                                  and study.frontier.robust_at_cost(alternative)),
            "net_improves_after_each_month_omission": bool(paired_result["omit_each_month_net_delta_pct"] and
                                                         min(paired_result["omit_each_month_net_delta_pct"].values()) > 0.)}


def run(args):
    old, model, source = inputs(args.paper_plan)
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if report["baseline_sha256"] != source["baseline_sha256"] or study.proof_hash(report["sealed_choices"]) != report["sealed_choices_sha256"]:
            raise ValueError("The sealed alternate selection does not match its original calendar")
    else:
        plan, scanned = locked_candidates(old, model)
        now = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
        report = {**source, "status": "sealed_alternatives", "observed_at_kst": now.isoformat(), "scanned_contract_clocks": scanned,
                  "matched_top_score_clocks": len(old), "score_band_width": BAND, "score_floor": TARGET,
                  "sealed_choices_sha256": study.proof_hash(plan), "sealed_choices": plan}
        write_json(OUT, report)
    settled, coverage = prices(report["sealed_choices"], old, args.new_receipts, pd.Timestamp(report["observed_at_kst"]))
    results, trades = {}, {}
    for name, plan in report["sealed_choices"].items():
        tested = study.CALIBRATION.history.intervals(pd.DataFrame(plan)).join(settled, on=["signal_at", "contract"], validate="one_to_one")
        tested["net_pct"] = tested.long_net_pct.where(tested.verdict.eq("LONG"), tested.short_net_pct)
        diagnostic = name == "market_direction_diagnostic"
        results[name] = {"all": compare(old, tested, diagnostic),
                         "by_regime": {state: compare(old.loc[old.market_regime.eq(state)], tested.loc[tested.market_regime.eq(state)], diagnostic)
                                       for state in study.CALIBRATION.STATES}}
        trades[name] = study.settlement.records(tested, [*FIELDS, "net_pct", "long_net_pct", "short_net_pct", "long_funding_pct"])
        line = results[name]["all"]
        print(name, line["matched_funded_count"], line["changed_contract"], line["changed_direction"],
              round(line["net_delta_pct"], 3), line["losses_avoided"], flush=True)
    status = "settled" if coverage["exact_funding"] == coverage["planned_distinct_actions"] else "incomplete_funding_or_prices"
    write_json(OUT, {**report, "status": status, "funding_coverage": coverage, "results": results, "settled_choices": trades,
                     "protocol": ("Match every previously priced liquid-universe 55-point entry on the identical four-hour clock. "
                                  "Freeze alternatives before loading their unseen prices and funding. In the same direction, rank by "
                                  "prior quote turnover or frozen downside probability within five score points and at least 55 points. "
                                  "The market-direction comparison can score below the floor and measures the effect of choosing the "
                                  "strongest available direction aligned with the regime, with no side constraint in a range. "
                                  "Reused contracts retain their exact funded long and short returns. Report leave-one-month differences.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-plan", type=Path, default=paper.PLAN)
    parser.add_argument("--new-receipts", type=Path, required=True)
    run(parser.parse_args())
