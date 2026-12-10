"""Compare completed-minute taker flow with the same price-only Binance model."""
import argparse

import numpy as np
import pandas as pd

import score_entry_binance_candle_expanded_training as expanded
import score_entry_binance_candle_pair_gate as base
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


OUTPUT = base.OUTPUT.with_name("score_entry_binance_candle_taker_flow.json")
FLOW_COLUMNS = ["quote_volume", "taker_buy_quote", "trades"]
MOVE_FLOW = ["abs_taker_4", "minute_volume_acceleration", "log_quote_total", "log_trade_total"]
SIDE_FLOW = ["signed_taker_4", "signed_taker_change", "relative_taker_4"]
CLOCK_FLOW = [*MOVE_FLOW, "taker_divergence"]


def flow_measurement(tape):
    data = tape[FLOW_COLUMNS].to_numpy(dtype=float)
    if len(data) != 4 or not np.isfinite(data).all() or (data < 0).any():
        return None
    quote, buy, trades = data.T
    total = float(quote.sum())
    first, last = float(quote[:2].sum()), float(quote[2:].sum())
    if total <= 0 or trades.sum() <= 0 or (buy > quote * (1 + 1e-7) + 1e-6).any():
        return None
    imbalance = 2 * float(np.clip(buy.sum() / total, 0., 1.)) - 1
    change = np.nan
    if first > 0 and last > 0:
        change = 2 * (float(np.clip(buy[2:].sum() / last, 0., 1.)) - float(np.clip(buy[:2].sum() / first, 0., 1.)))
    return imbalance, change, np.log((last + 1) / (first + 1)), np.log1p(total), np.log1p(trades.sum())


def attach_flow(rows, frames):
    records = []
    minute = base.two.movement.minute
    market_contract = base.two.movement.confirmation.MARKET
    for index, row in rows.iterrows():
        stamp = row.signal_at
        end = stamp + pd.Timedelta(minutes=3)
        day = (stamp - minute.KST).date().isoformat()
        expected = pd.date_range(stamp, end, freq="min")
        market = frames[(market_contract, day)].reindex(expected)
        instrument = frames[(row.contract, day)].reindex(expected)
        tick, btc = flow_measurement(instrument), flow_measurement(market)
        if tick is None or btc is None:
            continue
        imbalance, change, turnover, volume, count = tick
        direction = 1 if row.verdict == "LONG" else -1
        records.append((index, imbalance, abs(imbalance), turnover, volume, count,
                        direction * imbalance, direction * change, direction * (imbalance - btc[0])))
    features = pd.DataFrame(records, columns=["row_id", "taker_imbalance", *MOVE_FLOW, *SIDE_FLOW]).set_index("row_id")
    return rows.join(features, how="inner", validate="one_to_one")


def flow_clocks(ticker, clocks):
    long, short = [ticker.loc[side].reindex(clocks.index) for side in base.two.SIDES]
    clocks = clocks.copy()
    for col in MOVE_FLOW:
        clocks[col] = np.maximum(long[col], short[col])
    return clocks.assign(taker_divergence=(long.taker_imbalance - short.taker_imbalance).abs())


def actions(ticker, clock, cutoff, use_flow):
    arguments = {} if not use_flow else {
        "move_fields": [*base.TICKER_MOVES, *MOVE_FLOW], "direction_fields": [*base.DIRECTION, *SIDE_FLOW],
        "clock_fields": [*base.CLOCK_MOVES, *CLOCK_FLOW], "monotonic_fields": ("confirmation_pct", "signed_four", "signed_taker_4")}
    scored, offered, metadata = base.fit_and_score(ticker, clock, cutoff, **arguments)
    return base.choose_action(scored, reverse=True), offered, metadata


def mark_fixed(predicted):
    return base.policy_summary(predicted.loc[predicted.probability.ge(TARGET)])


def replay(selected, begins):
    quoted, coverage = base.two.load_paths(selected, fourth_minute=True, extra_features=attach_flow, flow=True)
    ticker, clock = base.pair_features(quoted)
    clock = flow_clocks(ticker, clock)
    previous_july = begins - pd.DateOffset(months=6)
    first_jan = begins - pd.DateOffset(years=1)
    ticker = ticker.loc[ticker.signal_at.ge(first_jan)]
    clock = clock.loc[clock.signal_at.ge(first_jan)]
    older_ticker = ticker.loc[ticker.signal_at.lt(begins)]
    older_clock = clock.loc[clock.signal_at.lt(begins)]
    comparisons = {}
    all_predictions = {}
    for name, use_flow in (("price_only", False), ("with_taker_flow", True)):
        past, _, prior_meta = actions(older_ticker, older_clock, previous_july, use_flow)
        later, opportunity, current_meta = actions(ticker, clock, begins, use_flow)
        prior = past.loc[past.complete_at.lt(begins)]
        monthly, decisions = expanded.roll_regime_filters(pd.concat([prior, later]), later)
        comparisons[name] = {"preceding_h2_model": prior_meta, "holdout_model": current_meta,
                             "fixed_55": mark_fixed(later), "rolling_state_direction": base.policy_summary(monthly),
                             "score_order": score_win_order(later, "probability", ("block_start", "market_regime", "verdict")),
                             "candidate_volatility_probability": base.reliability(opportunity), "threshold_log": decisions}
        all_predictions[name] = later
    control = all_predictions["price_only"]
    alternative = all_predictions["with_taker_flow"]
    if not control.index.equals(alternative.index):
        raise ValueError("Price-only and taker-flow models must be evaluated on the same clocks")
    slots = base.EXECUTION.DISJOINT(control).index
    for name, scored in all_predictions.items():
        comparisons[name]["common_slot_performance"] = observed_target(scored.loc[slots].net_pct)
    return {"coverage": coverage, "paired_candidate_clocks": len(control), "common_capital_slots": len(slots), "models": comparisons}


def main():
    recent, _ = base.two.modern_clocks()
    newer = replay(recent, base.two.movement.HOLDOUT)
    previous, _ = base.two.earlier_clocks()
    older = replay(previous, base.two.vintage.HOLDOUT)
    results = {"2024": older, "2026": newer}
    write_json(OUTPUT, {"stage": "completed_minute_taker_volume_ablation", "results": results,
                        "fee_per_side": base.two.movement.archive.FEE, "slippage_per_side": base.two.movement.archive.SLIP,
                        "entry_delay_minutes": base.two.cohort.PRIMARY_DELAY, "hold_minutes": base.two.movement.minute.HOLD_MINUTES,
                        "protocol": ("Use the initial four fully closed USD-M minute klines and their quote turnover, number of trades, "
                                     "and taker-buy quote volume. Compare price-only and flow-augmented models on the same covered samples "
                                     "with the same trailing historical year, same five-minute entry opportunities and four-hour costs. "
                                     "Models may choose different arms at equal clocks. Regime/side threshold selection uses only earlier "
                                     "out-of-sample predictions whose outcomes completed before the monthly decision. Earlier outcomes "
                                     "are used only in their own chronological vintages.")})
    for year, data in results.items():
        print(year, data["common_capital_slots"], {model: {k: (v[k]["one_position"]["n"], v[k]["one_position"]["wins"],
                                                             round(v[k]["one_position"]["sum_net_pct"], 2))
                                                      for k in ("fixed_55", "rolling_state_direction")}
                                                 for model, v in data["models"].items()}, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
