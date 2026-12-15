"""Locate the Binance long probability bottleneck and test causal component calibration."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

import score_entry_binance_candle_funding_action_rank as rank
import score_entry_binance_candle_funding_paper_plan as plan
from score_entry_binance_candle_paper_audit import REGIMES, SIDES
from score_entry_binance_candle_probability_readback import temperature
from score_entry_context_calibration import fit_intercept, offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from simulation_review import write_json


OUTPUT = plan.blend.OUTPUT.with_name("score_entry_binance_candle_funding_components.json")
LOOKBACK = pd.DateOffset(months=12)
MODES = ("raw", "movement_only", "direction_only", "both")


def inputs(proposals):
    long_win = proposals.long_return.gt(0)
    short_win = proposals.short_return.gt(0)
    move = long_win | short_win
    if (long_win & short_win).any() or not move.equals(proposals.cost_sized_move.astype(bool)):
        raise ValueError("An actual cost-sized price move must pay for exactly one direction")
    if not proposals.p_cost_move.gt(0).all() or not np.allclose(
        proposals.p_native + proposals.p_reverse, proposals.p_cost_move, rtol=0, atol=1e-12
    ):
        raise ValueError("The frozen directional probabilities must sum to the movement probability")
    long = proposals.verdict.eq("LONG")
    return proposals.assign(move=move, long_win=long_win,
                            long_share=proposals.p_native.where(long, proposals.p_reverse) / proposals.p_cost_move)


def fit_component(history, field, label, offered):
    sample = history.assign(probability=history[field], logged_net=history[label].astype(int))
    effective = float(weighted_windows(sample).sum())
    receipt = {"earlier_proposals": len(sample), "effective_windows": effective}
    if effective < MIN_CALIBRATION or sample.logged_net.nunique() != 2:
        return offered[field], {**receipt, "fitted": False}

    slope, intercept = temperature(sample)
    scaled = sample.assign(probability=expit(slope * offsets(sample.probability)))
    adjusted = pd.Series(index=offered.index, dtype=float)
    shifts = {}
    for (state, origin), rows in offered.groupby(["market_regime", "verdict"]):
        mask = scaled.market_regime.eq(state) & scaled.verdict.eq(origin)
        local = scaled.loc[mask]
        shift = fit_intercept(local, fit_intercept(scaled.loc[~mask], intercept)) if len(local) else intercept
        adjusted.loc[rows.index] = expit(slope * offsets(rows[field]) + shift)
        shifts[f"{state}/{origin}"] = {"earlier_proposals": len(local), "intercept": shift}
    if slope <= 0 or not adjusted.between(0, 1).all():
        raise ValueError("Calibration must preserve component order and valid probabilities")
    return adjusted, {**receipt, "fitted": True, "slope": slope, "pooled_intercept": intercept, "contexts": shifts}


def score_months(ledger, future):
    frames, receipts = [], []
    for month, offered in future.groupby("block_start", sort=True):
        history = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - LOOKBACK)]
        p_move, move_fit = fit_component(history, "p_cost_move", "move", offered)
        q_long, direction_fit = fit_component(history.loc[history.move], "long_share", "long_win", offered)
        frames.append(offered.assign(calibrated_move=p_move, calibrated_long_share=q_long))
        receipts.append({"month_kst": month.isoformat(),
                         "latest_known_settlement_kst": history.complete_at.max().isoformat() if len(history) else None,
                         "movement": move_fit, "direction_given_movement": direction_fit})
    return pd.concat(frames), receipts


def actions(scored, mode):
    move = scored.calibrated_move if mode in ("movement_only", "both") else scored.p_cost_move
    share = scored.calibrated_long_share if mode in ("direction_only", "both") else scored.long_share
    both = []
    for side, probability, conditional, net, wick in (
        ("LONG", move * share, share, scored.long_return, scored.long_wick_to_atr),
        ("SHORT", move * (1 - share), 1 - share, scored.short_return, scored.short_wick_to_atr),
    ):
        both.append(scored.assign(origin_side=scored.verdict, verdict=side, probability=probability,
                                  movement_probability=move, conditional_probability=conditional,
                                  net_pct=net, adverse_wick_to_atr=wick))
    return pd.concat(both, ignore_index=True)


def funnel(rows):
    def clocks(mask):
        return len(rows.loc[mask, rank.KEY].drop_duplicates())

    move = rows.movement_probability.ge(TARGET)
    direction = rows.conditional_probability.ge(TARGET)
    clears = rows.probability.ge(TARGET)
    return {"quoted_clocks": len(rows[rank.KEY].drop_duplicates()), "movement_can_reach_55": clocks(move),
            "direction_can_reach_55": clocks(direction), "both_components_reach_55_on_one_action": clocks(move & direction),
            "product_reaches_55": clocks(clears), "maximum_final_probability_pct": 100 * float(rows.probability.max()) if len(rows) else None,
            "same_clock_best_side_score_order": score_win_order(rank.best(rows, "probability"), "probability", ("block_start",))}


def summarize(rows):
    fills = rank.BOOK(rows)
    result = plan.pair.policy_summary(fills)
    return {"portfolio": result["one_position"], "by_side_and_regime": result["by_side_and_regime"],
            "holdout_55_profit_and_omissions": result["holdout_55_profit_and_omissions"],
            "omit_signal_month": {month: evidence["one_position"] for month, evidence in result["omit_signal_month"].items()}}


def compare(scored, reference, frozen, year):
    raw = plan.blend.direction.action(scored)
    columns = ["ticker", "verdict", "probability", "net_pct"]
    expected = frozen.loc[frozen.signal_at.ge(pd.Timestamp(year, 1, 1))]
    pd.testing.assert_frame_equal(raw[columns], expected[columns], rtol=0, atol=1e-12)
    results = {}
    for mode in MODES:
        offered = actions(scored, mode)
        selected = rank.best(offered, "probability")
        above = selected.loc[selected.probability.ge(TARGET)]
        wick = reference["frozen_wick"]
        accepted = plan.ranges.apply(selected, wick)
        if mode == "raw":
            pd.testing.assert_frame_equal(above[columns], raw.loc[raw.probability.ge(TARGET), columns], rtol=0, atol=1e-12)
            expected_policies = reference["models"]["monthly_regime_blend"]["policies"]
            if summarize(accepted)["portfolio"] != expected_policies["fixed_55_and_wick"]["one_position"]:
                raise ValueError(f"{year}: the unchanged 55% and wick policy must reproduce the published fills")
        scopes, side_controls = {}, {}
        real_move = offered["move"]
        for side in SIDES:
            side_rows = offered.loc[offered.verdict.eq(side)]
            best_side = rank.best(side_rows, "probability")
            scopes[side] = {"all_regimes": funnel(side_rows), **{
                state: funnel(side_rows.loc[side_rows.market_regime.eq(state)]) for state in REGIMES}}
            side_controls[side] = {"regardless_of_competing_direction": summarize(plan.ranges.apply(best_side, wick)),
                                   "score_order_within_month_and_regime": score_win_order(best_side, "probability", ("block_start", "market_regime"))}
        results[mode] = {"by_side": scopes, "side_only_55_and_wick": side_controls,
                         "portfolios": {"fixed_55": summarize(above), "fixed_55_and_wick": summarize(accepted)},
                         "score_reliability_on_identical_proposals": {
                             "movement_brier": float(((offered.movement_probability - real_move) ** 2).mean()),
                             "direction_brier_given_movement": float(((offered.loc[real_move, "conditional_probability"]
                                                                        - offered.loc[real_move, "net_pct"].gt(0)) ** 2).mean()),
                             "final_long_brier": float(((offered.loc[offered.verdict.eq("LONG"), "probability"]
                                                         - offered.loc[offered.verdict.eq("LONG"), "net_pct"].gt(0)) ** 2).mean()),
                             "final_short_brier": float(((offered.loc[offered.verdict.eq("SHORT"), "probability"]
                                                          - offered.loc[offered.verdict.eq("SHORT"), "net_pct"].gt(0)) ** 2).mean())}}
    return results


def main(proposal_cache, baseline_cache):
    published = plan.blend.OUTPUT.read_bytes()
    source_sha = sha256(published).hexdigest()
    pairs = joblib.load(proposal_cache)
    baseline = joblib.load(baseline_cache)
    if source_sha != pairs["source_sha256"] or source_sha != baseline["source_sha256"]:
        raise ValueError("Both archived inputs must reproduce the published funding-score evidence")
    proposals = {year: inputs(frame) for year, frame in sorted(pairs["proposals"].items())}
    ledger = pd.concat(proposals.values())
    if not ledger.index.is_unique:
        raise ValueError("A frozen origin proposal must appear at most once across years")
    reference = json.loads(published)["results"]
    results = {}
    for year, future in proposals.items():
        rows, receipts = score_months(ledger, future)
        modes = compare(rows, reference[str(year)], baseline["forecasts"][year], year)
        results[str(year)] = {"clocks": len(rows[rank.KEY].drop_duplicates()), "modes": modes, "causal_fits": receipts}
        for name, summary in modes.items():
            long = summary["by_side"]["LONG"]["all_regimes"]
            book = summary["portfolios"]["fixed_55_and_wick"]["portfolio"]
            print(year, name, "long p55", long["product_reaches_55"], "max", round(long["maximum_final_probability_pct"], 2),
                  "portfolio", book["n"], book["wins"], round(book["sum_net_pct"], 2), flush=True)
    write_json(OUTPUT, {"reference_sha256": source_sha, "minimum_probability": TARGET, "results": results,
                        "fee_per_side": plan.funding.ARCHIVE.FEE, "slippage_per_side": plan.funding.ARCHIVE.SLIP,
                        "entry_delay_minutes": plan.TWO.cohort.PRIMARY_DELAY, "hold_minutes": plan.TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Keep every quoted origin and its four-hour outcomes. At each monthly boundary use only completed "
                                     "proposals from the preceding year. Separately fit positive-slope probability corrections for movement "
                                     "large enough to cover costs and for a long win given movement. Use regime and origin offsets with "
                                     "partial pooling and fall back to the raw component when earlier evidence is sparse. Pre-2023 full "
                                     "two-origin probabilities are unavailable. Keep minute quotes, costs, the 55% floor and the frozen "
                                     "wick policy fixed. Compare both-direction and one-side policies with the same one-position limit.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache)
