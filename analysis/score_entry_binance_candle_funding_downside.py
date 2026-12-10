"""Reprice frozen payoff estimates using the funding score and verify downside controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_paper_plan as plan
import score_entry_binance_candle_funding_refresh_timing as timing
import score_entry_binance_candle_payout_ranking as payout
import score_entry_binance_candle_prefill_loss_filter as controls
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


OUTPUT = plan.blend.OUTPUT.with_name("score_entry_binance_candle_funding_downside.json")
EXECUTION = plan.pair.EXECUTION
LOOKBACK = pd.DateOffset(months=12)
TAIL = -5.
LOSS_LIMIT_QUANTILE = .75


def reprice(scored):
    native = scored.p_cost_move * scored.q_price
    original_probability = (scored.p_cost_move-native).where(scored.reversed, native)
    original_loss = scored.expected_loss_reverse.where(scored.reversed, scored.expected_loss_native)
    original_net = scored.expected_reverse.where(scored.reversed, scored.expected_native)
    funded_probability = scored.p_reverse.where(scored.reversed, scored.p_native)
    if not original_probability.between(0., 1., inclusive="neither").all() or not np.allclose(
        funded_probability, scored.probability, rtol=0, atol=1e-12
    ):
        raise ValueError("The payoff risk must use the originally chosen funded action")
    loss = original_loss / (1. - original_probability)
    gain = (original_net + original_loss) / original_probability
    if not np.isfinite([gain, loss]).all() or gain.lt(-1e-10).any() or loss.lt(0.).any():
        raise ValueError("The frozen conditional payoffs must be finite non-negative amounts")
    weighted_loss = (1. - funded_probability) * loss
    return scored.assign(expected_downside=weighted_loss, expected_net=funded_probability * gain.clip(lower=0.) - weighted_loss,
                         low_expected_loss=-weighted_loss, low_atr=-scored.atr_pct,
                         loss_adjusted_net=funded_probability * gain.clip(lower=0.) - (1 + payout.LOSS_MARGIN) * weighted_loss)


def same_count(book):
    contexts = ["block_start", "market_regime", "verdict"]
    quota = book.groupby(contexts, sort=False).cumcount()
    size = book.groupby(contexts, sort=False).probability.transform("size")
    reference = book.loc[quota.lt((size+1)//2)]
    fields = ("probability", "low_expected_loss", "expected_net", "loss_adjusted_net", "low_atr")
    choices = {field: controls.matched_count(book, reference, field) for field in fields}
    baseline = choices["probability"]
    return {field: {**controls.outcome(rows), "tail_losses": int(rows.net_pct.le(TAIL).sum()),
                    "net_delta_vs_probability_pct": float(rows.net_pct.sum()-baseline.net_pct.sum()),
                    "omit_each_month_net_delta_pct": {month.strftime("%Y-%m"): float(
                        rows.loc[rows.block_start.ne(month), "net_pct"].sum()-baseline.loc[baseline.block_start.ne(month), "net_pct"].sum())
                        for month in sorted(rows.block_start.unique())}}
            for field, rows in choices.items()}


def risk_evidence(history):
    slots = EXECUTION.DISJOINT(history.loc[history.probability.ge(TARGET)])
    result = {"eligible_history_slots": len(slots), "rule": None}
    if len(slots) < MIN_CALIBRATION:
        return result
    cap = float(slots.expected_downside.quantile(LOSS_LIMIT_QUANTILE))
    chosen = slots.loc[slots.expected_downside.le(cap)]
    months = chosen.block_start.unique()
    if len(chosen) < MIN_CALIBRATION or len(months) < 3 or not target_hit(chosen.net_pct):
        return result
    matched = controls.matched_count(slots, chosen, "probability")
    avoided = int(matched.net_pct.le(TAIL).sum()-chosen.net_pct.le(TAIL).sum())
    differences = []
    for month in months:
        net = chosen.loc[chosen.block_start.ne(month), "net_pct"]
        before = matched.loc[matched.block_start.ne(month), "net_pct"]
        change = float(net.sum()-before.sum())
        if not target_hit(net) or change <= 0 or net.le(TAIL).sum() > before.le(TAIL).sum():
            return result
        differences.append(change)
    if avoided > 0:
        result["rule"] = {"max_expected_downside_pct": cap, "past_calibration_trades": len(chosen),
                          "same_count_tail_losses_avoided": avoided, "worst_month_omission_net_gain_pct": min(differences)}
    return result


def weekly_choices(offers, reference):
    mark = offers.signal_at.dt.to_period("W-SUN").dt.start_time
    receipts = {(pd.Timestamp(item["boundary_kst"]), item["context"]): item["rule"]
                for item in reference["decision_receipts"]["week_monday"]}
    decisions = []
    for (boundary, state, side), group in offers.groupby([mark, "market_regime", "verdict"]):
        rule = receipts[boundary, f"{state}/{side}"]
        if rule is not None:
            wick = rule["wick_rule"]
            decisions.append(group if wick is None else plan.ranges.apply(group, wick))
    return pd.concat(decisions) if decisions else offers.iloc[:0]


def apply_caps(ledger, weekly):
    receipts, choices = [], []
    for month, offered in weekly.groupby("block_start", sort=True):
        history = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - LOOKBACK)]
        broad = risk_evidence(history)
        by_side = {side: risk_evidence(history.loc[history.verdict.eq(side)]) for side in offered.verdict.unique()}
        decisions = {}
        for (state, side), batch in offered.groupby(["market_regime", "verdict"]):
            local = risk_evidence(history.loc[history.market_regime.eq(state) & history.verdict.eq(side)])
            scope, rule = plan.pooled.choose_evidence(local, by_side[side], broad)
            choices.append(batch if rule is None else batch.loc[batch.expected_downside.le(rule["max_expected_downside_pct"])])
            decisions[f"{state}/{side}"] = {"source": scope, "rule": rule}
        receipts.append({"month_kst": month.isoformat(), "prior_outcomes": len(history),
                         "last_settled_kst": history.complete_at.max().isoformat() if len(history) else None,
                         "decisions": decisions})
    return pd.concat(choices) if choices else weekly.iloc[:0], receipts


def prior_medians(ledger, offers):
    fields = ("probability", "loss_adjusted_net")
    ranked = {field: [] for field in fields}
    receipts = []
    for month, upcoming in offers.groupby("block_start", sort=True):
        earlier = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - LOOKBACK) & ledger.probability.ge(TARGET)]
        history = EXECUTION.DISJOINT(earlier)
        rules = {}
        for (state, side), rows in upcoming.groupby(["market_regime", "verdict"]):
            side_prior = history.loc[history.verdict.eq(side)]
            scopes = (("regime_direction", side_prior.loc[side_prior.market_regime.eq(state)]), ("direction", side_prior),
                      ("portfolio", history))
            for scope, sample in scopes:
                if len(sample) < MIN_CALIBRATION or sample.block_start.nunique() < 3:
                    continue
                cuts = {field: float(sample[field].median()) for field in fields}
                for field, cut in cuts.items():
                    ranked[field].append(rows.loc[rows[field].ge(cut)])
                rules[f"{state}/{side}"] = {"source": scope, "slots": len(sample), "cutoffs": cuts}
                break
        receipts.append({"month_kst": month.isoformat(), "last_known_settlement_kst": earlier.complete_at.max().isoformat()
                         if not earlier.empty else None, "decisions": rules})
    return {field: pd.concat(rows) if rows else offers.iloc[:0] for field, rows in ranked.items()}, receipts


def compare(book, frozen, reference, year):
    ledger = reprice(book)
    future = ledger.loc[ledger.signal_at.ge(pd.Timestamp(year, 1, 1))]
    if len(future) != frozen["clocks"] or future.signal_at.max().isoformat() != frozen["latest_signal_kst"]:
        raise ValueError(f"{year}: the payout forecast calendar differs from the published funding ledger")
    at_floor = future.loc[future.probability.ge(TARGET)]
    fixed = plan.ranges.apply(at_floor, frozen["frozen_wick"])
    weekly = weekly_choices(at_floor, reference)
    expected_fixed = frozen["models"]["monthly_regime_blend"]["policies"]["fixed_55_and_wick"]["one_position"]
    if (plan.pair.policy_summary(fixed)["one_position"] != expected_fixed or plan.pair.policy_summary(weekly)["one_position"]
            != reference["policies"]["week_monday"]["one_position"]):
        raise ValueError(f"{year}: a payoff comparator failed to reproduce its control")
    risk_veto, receipts = apply_caps(ledger, weekly)
    prospective, median_receipts = prior_medians(ledger, at_floor)
    policies = {"fixed_wick": fixed, "fixed_wick_positive_payout": payout.payout_cut(fixed, 0.),
                "weekly": weekly, "weekly_positive_payout": payout.payout_cut(weekly, 0.),
                "weekly_margin_payout": payout.payout_cut(weekly, payout.LOSS_MARGIN), "weekly_validated_downside_cap": risk_veto,
                "prior_median_probability": prospective["probability"], "prior_median_loss_adjusted_payout": prospective["loss_adjusted_net"]}
    if any(rows.probability.lt(TARGET).any() for rows in policies.values()):
        raise ValueError("A payout rule bypassed the frozen 55% probability requirement")
    results = {}
    for name, offers in policies.items():
        occupied = EXECUTION.DISJOINT(offers)
        results[name] = {**plan.pair.policy_summary(offers), "losses_at_least_five_pct": int(occupied.net_pct.le(TAIL).sum())}
    return {"clocks": len(future), "policies": results, "same_count_ranking": same_count(EXECUTION.DISJOINT(at_floor)),
            "downside_cap_audit": receipts, "prior_median_audit": median_receipts}


def main(cache):
    source = plan.blend.OUTPUT.read_bytes()
    digest = sha256(source).hexdigest()
    base = json.loads(source)["results"]
    reference = json.loads(timing.OUTPUT.read_text(encoding="utf-8"))
    saved = joblib.load(cache)
    if saved["source_sha256"] != digest or reference["reference_sha256"] != digest:
        raise ValueError("Use the verified forecasts and matching weekly decisions")
    results = {}
    for year, book in sorted(saved["forecasts"].items()):
        result = compare(book, base[str(year)], reference["results"][str(year)], year)
        results[str(year)] = result
        print(year, {name: (p["one_position"]["n"], p["one_position"]["wins"], round(p["one_position"]["sum_net_pct"], 2),
                            p["losses_at_least_five_pct"]) for name, p in result["policies"].items()}, flush=True)
    write_json(OUTPUT, {"reference_sha256": digest, "results": results, "severe_loss_net_pct": TAIL,
                        "risk_cap_quantile": LOSS_LIMIT_QUANTILE, "win_floor": TARGET,
                        "fee_per_side": plan.funding.ARCHIVE.FEE, "slippage_per_side": plan.funding.ARCHIVE.SLIP,
                        "entry_delay_minutes": plan.TWO.cohort.PRIMARY_DELAY, "hold_minutes": plan.TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Reconstruct conditional gain and loss amounts from the original model and multiply them by "
                                     "the frozen funding-aware probabilities. Keep the chosen instrument, side and 55 percent "
                                     "floor. The matched ranking retains half-rounded-up quotas per month, regime and side on "
                                     "the same one-position clocks. This quota is descriptive. The weekly downside overlay "
                                     "only activates after past one-position 55 percent, profitability, and equal-count severe "
                                     "loss evidence, including each calendar-month omission. A separate executable replay freezes "
                                     "each median using already completed one-position scores in the prior 12 months. It compares "
                                     "half retention targets for probability and payout using the same historical sample, before any "
                                     "new candidates arrive.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    main(parser.parse_args().baseline_cache)
