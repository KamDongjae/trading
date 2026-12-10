"""Validate per-signal payout ranking above the unchanged Binance 55% floor."""
import argparse

import numpy as np
import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_payout_ranking.json")
LOSS_MARGIN = .25


def add_downside(rows):
    forecast = rows.expected_loss_reverse.where(rows.reversed, rows.expected_loss_native)
    return rows.assign(expected_downside=forecast)


def payout_cut(rows, margin):
    return rows.loc[rows.probability.ge(TARGET) & rows.expected_net.gt(margin * rows.expected_downside)]


def evidence(rows):
    eligible = rows.loc[rows.probability.ge(TARGET)]
    slots = pair.EXECUTION.DISJOINT(eligible)
    result = {"eligible_history_slots": len(slots), "rule": None}
    if len(slots) < MIN_CALIBRATION:
        return result
    options = []
    for margin in (0., LOSS_MARGIN):
        chosen = payout_cut(rows, margin)
        if len(chosen) < MIN_CALIBRATION or chosen.block_start.nunique() < 3 or not target_hit(chosen.net_pct):
            continue
        report = pair.EXECUTION.report_sample(chosen)
        if report["holdout_55_profit_and_omissions"]:
            worst = min(x["one_position"]["sum_net_pct"] for x in report["omit_signal_month"].values())
            options.append({"loss_margin": margin, "worst_prior_omission_net_pct": worst,
                            "settled_slots": report["one_position"]["n"]})
    result["rule"] = max(options, key=lambda x: (x["worst_prior_omission_net_pct"], x["settled_slots"]), default=None)
    return result


def monthly_payout(ledger, future):
    trades, audits = [], []
    for month, upcoming in future.groupby("block_start", sort=True):
        history = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - pd.DateOffset(months=12))]
        broad = evidence(history)
        direction = {side: evidence(history.loc[history.verdict.eq(side)]) for side in upcoming.verdict.unique()}
        decisions = {}
        for (state, side), rows in upcoming.groupby(["market_regime", "verdict"]):
            specific = evidence(history.loc[history.market_regime.eq(state) & history.verdict.eq(side)])
            source, selected = pooled.choose_evidence(specific, direction[side], broad)
            if selected is not None:
                trades.append(payout_cut(rows, selected["loss_margin"]))
                decisions[f"{state}/{side}"] = {"source": source, **selected}
        audits.append({"month_kst": month.isoformat(), "latest_settled_kst": history.complete_at.max().isoformat() if len(history) else None,
                       "selected": decisions})
    return (pd.concat(trades) if trades else future.iloc[:0]), audits


def compare(ticker, clock, year, preceding):
    h2_raw, future_raw, fit = pooled.forecasts(ticker, clock, year)
    h2, future = add_downside(h2_raw), add_downside(future_raw)
    earlier = preceding.loc[preceding.signal_at.lt(h2.signal_at.min())] if preceding is not None else h2.iloc[:0]
    ledger = pd.concat([earlier, h2, future])
    if not ledger.index.is_unique or not np.isfinite(ledger.expected_downside).all() or ledger.expected_downside.lt(0).any():
        raise ValueError("The payoff ledger requires one forecast at each clock and finite loss estimates")
    wick = guards.wick_rule(h2)
    rolling, _ = pooled.pooled_monthly(ledger, future)
    monthly, audit = monthly_payout(ledger, future)
    standard = future.loc[future.probability.ge(TARGET)]
    policies = {"fixed_55": standard, "fixed_55_and_wick": ranges.apply(standard, wick),
                "positive_expected_net": payout_cut(future, 0.), "payout_with_loss_margin": payout_cut(future, LOSS_MARGIN),
                "wick_and_positive_expected_net": payout_cut(ranges.apply(standard, wick), 0.),
                "pooled_monthly": rolling, "pooled_monthly_positive_expected_net": payout_cut(rolling, 0.),
                "monthly_payout": monthly}
    slots = pair.EXECUTION.DISJOINT(future)
    eligible = slots.loc[slots.probability.ge(TARGET)].copy()
    eligible["loss_adjusted_net"] = eligible.expected_net - LOSS_MARGIN*eligible.expected_downside
    return {"clocks": len(future), "last_signal_kst": future.signal_at.max().isoformat(), "fits": fit,
            "monthly_payout_audit": audit,
            "policies": {name: {**pair.policy_summary(rows), "risk": ranges.outcome(pair.EXECUTION.DISJOINT(rows))}
                         for name, rows in policies.items()},
            "same_count": {name: ranges.same_count(eligible, payout_cut(eligible, margin))
                           for name, margin in (("positive_expected_net", 0.), ("payout_with_loss_margin", LOSS_MARGIN))},
            "same_slot_rank_quality": {field: score_win_order(eligible, field, ("block_start", "market_regime", "verdict"))
                                       for field in ("probability", "expected_net", "loss_adjusted_net")}}, future


def main():
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage, preceding = {}, {}, None
    for source, args, years in sources:
        selected, _ = source(**args)
        quoted, coverage[source.__name__] = TWO.load_paths(selected, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(quoted)
        for year in years:
            result, preceding = compare(ticker, clock, year, preceding)
            results[str(year)] = result
            print(year, {name: (p["risk"]["n"],p["risk"]["wins"],round(p["risk"]["sum_net_pct"],2))
                         for name,p in result["policies"].items()}, flush=True)
    write_json(OUTPUT, {"stage": "trade_specific_break_even_payout_ranking", "results": results, "quote_coverage": coverage,
                        "loss_margin": LOSS_MARGIN, "fee_per_side": TWO.movement.archive.FEE,
                        "slippage_per_side": TWO.movement.archive.SLIP, "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY,
                        "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Use the unchanged aligned model to select the instrument, side and 55% floor. Estimate gains and "
                                     "losses for each action from settled training windows, using the same capped ridge payout fits as "
                                     "the four-way model. Test positive expected net and a positive margin after adding 25% to the "
                                     "loss contribution. The monthly selector chooses between those gates with at least 12 settled "
                                     "positions and positive 55% outcomes after each month omission. Equal-count diagnostics match "
                                     "month, regime and direction quotas without changing modeled four-hour quotes.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
