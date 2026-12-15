"""Replay cost-adjusted stops and causal early exits on the fixed four-way choices."""
import argparse

import numpy as np
import pandas as pd

import score_entry_binance_candle_minute_brackets as brackets
import score_entry_binance_candle_pair_gate as pair
from score_entry_binance_hourly_exit_paths import exit_price
from score_entry_context import entry_returns
from score_entry_net_policy_audit import TARGET
from simulation_review import write_json


OUTPUT = brackets.OUTPUT.with_name("score_entry_binance_candle_net_stop.json")
FIXED = brackets.FIXED
FEE = pair.two.movement.archive.FEE
SLIP = pair.two.movement.archive.SLIP
POLICIES = {FIXED: {}, "net_stop_3": {"stop": 3.}, "net_stop_5": {"stop": 5.}, "net_stop_7": {"stop": 7.},
            "net_stop_5_take_3": {"stop": 5., "take": 3.}, "net_stop_5_take_5": {"stop": 5., "take": 5.},
            "early_15m_net_minus_2": {"checkpoint": 15}, "early_30m_net_minus_2": {"checkpoint": 30},
            "early_60m_net_minus_2": {"checkpoint": 60}, "net_stop_5_then_30m_net_minus_2": {"stop": 5., "checkpoint": 30},
            "atr_stop_x1_5": {"atr_multiplier": 1.5}, "atr_stop_x2": {"atr_multiplier": 2.}}


def net_at_price(entry, price, side):
    ratio = price * (1 - side * SLIP) / (entry * (1 + side * SLIP))
    return 100 * ((side - FEE) * ratio - (side + FEE))


def level_for_net(entry, target, side):
    ratio = (target / 100 + side + FEE) / (side - FEE)
    result = ratio * entry * (1 + side * SLIP) / (1 - side * SLIP)
    if result <= 0:
        raise ValueError("Net trigger does not imply a positive executable price")
    return result


def atr_stop_pct(entry, side, atr, multiplier):
    return float(np.clip(multiplier * atr - net_at_price(entry, entry, side), 3., 7.))


def simulate(bars, minutes, side, atr, *, stop=None, take=None, checkpoint=None, atr_multiplier=None):
    entry = bars[0, 0]
    if atr_multiplier is not None:
        stop = atr_stop_pct(entry, side, atr, atr_multiplier)
    raw_stop = None if stop is None else 100 * side * (1 - level_for_net(entry, -stop, side) / entry)
    raw_take = None if take is None else 100 * side * (level_for_net(entry, take, side) / entry - 1)
    price, bar, reason, both = exit_price(bars, side, raw_take, raw_stop)
    if checkpoint is not None:
        before = int(np.searchsorted(minutes, checkpoint, side="right"))
        # The checkpoint uses its preceding traded close. The actual fill needs a later traded open.
        if 0 < before < bar and net_at_price(entry, bars[before - 1, 3], side) <= -2.:
            price, bar, reason, both = bars[before, 0], before + 1, "early_reversal", False
    return price, int(minutes[bar - 1]), reason, both


def simulate_trailing(bars, minutes, side, atr, *, activate, giveback=None, lock=None, initial_stop=None):
    """Move the stop using only the previously completed traded minute's close."""
    entry = bars[0, 0]
    closed = net_at_price(entry, bars[:, 3], side)
    previous_peak = np.r_[-np.inf, np.maximum.accumulate(closed[:-1])]
    activated = previous_peak >= activate
    start_floor = -initial_stop if initial_stop is not None else -np.inf
    protected = previous_peak - giveback if giveback is not None else lock
    visible_floor = np.where(activated, np.maximum(start_floor, protected), start_floor)
    open_net = net_at_price(entry, bars[:, 0], side)
    worst_net = net_at_price(entry, bars[:, 2] if side == 1 else bars[:, 1], side)
    gaps = open_net <= visible_floor
    hits = np.flatnonzero(gaps | (worst_net <= visible_floor))
    if not len(hits):
        return bars[-1, 3], int(minutes[-1]), "held_4h", False
    first = hits[0]
    source = "locked" if activated[first] and lock is not None else "trailed" if activated[first] else "initial_stop"
    price = bars[first, 0] if gaps[first] else level_for_net(entry, visible_floor[first], side)
    return price, int(minutes[first]), f"{source}_gap" if gaps[first] else source, False


def apply_exits(rows, paths, policy, *, simulator=simulate):
    records = []
    for index, row in rows.iterrows():
        bars, minutes = paths[index]
        side = 1 if row.verdict == "LONG" else -1
        records.append((bars[0, 0], *simulator(bars, minutes, side, row.atr_pct, **policy)))
    data = pd.DataFrame(records, index=rows.index, columns=["entry", "exit", "exit_minute", "exit_reason", "both_barriers"])
    _, pnl = entry_returns(rows.verdict, data.entry, data.exit)
    return rows.assign(net_pct=pnl, exit_minute=data.exit_minute, exit_reason=data.exit_reason, both_barriers=data.both_barriers)


def test(orders, boundary):
    paths, coverage = brackets.minute_paths(orders)
    usable = orders.loc[orders.index.isin(paths)]
    exits = {key: apply_exits(usable, paths, recipe) for key, recipe in POLICIES.items()}
    if not np.allclose(exits[FIXED].net_pct, usable.net_pct, atol=1e-10, rtol=0):
        raise ValueError("Four-hour price and net returns differ from the frozen action ledger")
    calibration = usable.loc[usable.complete_at.lt(boundary)]
    cuts, adapted = pair.validate_region_cuts(calibration, usable)
    scopes = {"all_actions": usable, "score_55": usable.loc[usable.probability.ge(TARGET)], "preselected_regime_gate": adapted}
    return {"quote_coverage": coverage, "missing_paths": len(orders) - len(usable), "preselected_regime_cuts": cuts,
            "entry_modes": {name: brackets.compare_entry_book(rows, exits, boundary) for name, rows in scopes.items()}}


def setup(selected, training_end):
    quoted, source = pair.two.load_paths(selected, fourth_minute=True)
    ticker, clocks = pair.pair_features(quoted)
    scored, _, training = pair.fit_and_score(ticker, clocks, training_end)
    chosen = pair.choose_action(scored, reverse=True)
    return chosen, {"quotes": source, **training}


def main():
    current, _ = pair.two.modern_clocks()
    actions, modern_source = setup(current, pair.two.movement.CALIBRATION)
    modern = test(actions, pair.two.movement.HOLDOUT)
    older, _ = pair.two.earlier_clocks()
    actions, old_source = setup(older, pair.two.vintage.TRAINING_END)
    prior = test(actions, pair.two.vintage.HOLDOUT)
    results = {"2024": {**prior, "source": old_source}, "2026": {**modern, "source": modern_source}}
    write_json(OUTPUT, {"stage": "net_stop_loss_and_early_reversal_with_fixed_four_way_choices", "fee_per_side": FEE,
                        "slippage_per_side": SLIP, "policies": POLICIES, "results": results,
                        "protocol": ("Freeze the selected instrument, direction, entry open and four-hour capital slot. Prices at the "
                                     "brackets are derived by solving the same fee and slippage formula for net return. An adverse gap "
                                     "uses the worse opening price, a favorable gap is capped at the take level, and stops take priority "
                                     "if both barriers are reached inside one minute. Checkpoint exits may use only the last traded "
                                     "close known by that checkpoint and execute at the next traded open. The held-four-hour trade "
                                     "remains the fixed baseline. Tune any frozen rule solely on the preceding half-year. Track all "
                                     "static alternatives as diagnostics on the same slots.")})
    for year, data in results.items():
        for name, book in data["entry_modes"].items():
            print(year, name, book["holdout_slots"], book["frozen_pooled_bracket"],
                  {k: (row["wins"], round(row["sum_net_pct"], 2)) for k, row in book["independently_evaluated_exit_grid"].items()}, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
