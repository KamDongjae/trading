"""Replay protective exits on the same alignment-scored Binance entry slots."""
import argparse

import numpy as np
import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_minute_brackets as brackets
import score_entry_binance_candle_net_stop as net_stop
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_aligned_exits.json")
FIXED = brackets.FIXED
POLICIES = {FIXED: {}, "stop_3": {"stop": 3.}, "stop_5": {"stop": 5.}, "stop_5_take_5": {"stop": 5., "take": 5.},
            "atr_stop_x2": {"atr_multiplier": 2.}}
LOCK_TRIGGER_NET = 3.
LOCK_INITIAL_STOP = 5.


def lock_after_close(bars, minutes, side, atr):
    initial = net_stop.simulate(bars, minutes, side, atr, stop=LOCK_INITIAL_STOP)
    entry = bars[0, 0]
    closes = net_stop.net_at_price(entry, bars[:, 3], side)
    eligible = np.flatnonzero((closes >= LOCK_TRIGGER_NET - 1e-10) & (minutes < initial[1]))
    if not len(eligible):
        return initial
    level = net_stop.level_for_net(entry, 0., side)
    for bar in range(int(eligible[0]) + 1, len(bars)):
        opening, high, low, _ = bars[bar]
        if side * (opening - level) <= 0:
            return float(opening), int(minutes[bar]), "lock_gap", False
        adverse = low if side > 0 else high
        if side * (adverse - level) <= 0:
            return float(level), int(minutes[bar]), "lock_break_even", False
    return initial


def lock_exits(rows, paths):
    records = []
    for key, row in rows.iterrows():
        bars, minutes = paths[key]
        side = 1 if row.verdict == "LONG" else -1
        records.append((bars[0, 0], *lock_after_close(bars, minutes, side, row.atr_pct)))
    data = pd.DataFrame(records, index=rows.index, columns=["entry", "exit", "exit_minute", "exit_reason", "both_barriers"])
    _, net = entry_returns(rows.verdict, data.entry, data.exit)
    net = net.mask(np.isclose(net, 0., atol=1e-10, rtol=0.), 0.)
    return rows.assign(net_pct=net, exit_minute=data.exit_minute, exit_reason=data.exit_reason, both_barriers=data.both_barriers)


def exit_choice(slots, exits):
    rule = brackets.choose(slots, exits) if len(slots) >= MIN_CALIBRATION else FIXED
    return {"eligible_history_slots": len(slots), "rule": None if rule == FIXED else rule}


def monthly(history, future, exits):
    evidence, results = [], []
    for month, opportunities in future.groupby("block_start", sort=True):
        known = history.loc[history.complete_at.lt(month) & history.signal_at.ge(month - pd.DateOffset(months=12))]
        broad = exit_choice(known, exits)
        sides = {side: exit_choice(known.loc[known.verdict.eq(side)], exits) for side in opportunities.verdict.unique()}
        modes = {}
        for (state, side), rows in opportunities.groupby(["market_regime", "verdict"]):
            local = exit_choice(known.loc[known.market_regime.eq(state) & known.verdict.eq(side)], exits)
            source, rule = pooled.choose_evidence(local, sides[side], broad)
            mode = rule or FIXED
            modes[f"{state}/{side}"] = {"source": source if rule else "hold_4h", "exit_rule": mode}
            results.append(exits[mode].loc[rows.index])
        evidence.append({"month_kst": month.isoformat(), "latest_settlement_kst": known.complete_at.max().isoformat() if len(known) else None,
                         "selection": modes})
    combined = pd.concat(results).loc[future.index] if results else exits[FIXED].loc[future.index]
    return combined, evidence


def scope(prior, offered, exits):
    past = pair.EXECUTION.DISJOINT(prior)
    slots = pair.EXECUTION.DISJOINT(offered)
    baseline = exits[FIXED].loc[slots.index]
    updated, audit = monthly(pd.concat([past, slots]), slots, exits)
    return {"prior_slots": len(past), "holdout_slots": len(slots), "static": brackets.comparisons(slots, exits),
            "monthly_exit": brackets.evidence(baseline, updated), "monthly_exit_audit": audit}


def compare(ticker, clock, year, preceding):
    h2, future, fitted = pooled.forecasts(ticker, clock, year)
    old = preceding.loc[preceding.signal_at.lt(h2.signal_at.min())] if preceding is not None else h2.iloc[:0]
    prior = pd.concat([old, h2])
    accepted = pd.concat([prior, future]).loc[lambda rows: rows.probability.ge(TARGET)]
    if not accepted.index.is_unique:
        raise ValueError("A fixed entry book must contain one action per clock")
    paths, coverage = brackets.minute_paths(accepted)
    usable = accepted.loc[accepted.index.isin(paths)]
    exits = {name: net_stop.apply_exits(usable, paths, rule) for name, rule in POLICIES.items()}
    exits["stop_5_close_3_lock_breakeven"] = lock_exits(usable, paths)
    if not np.allclose(exits[FIXED].net_pct, usable.net_pct, rtol=0, atol=1e-10):
        raise ValueError("Replayed four-hour paths changed the verified entry outcomes")
    if any(not x.complete_at.equals(usable.complete_at) for x in exits.values()):
        raise ValueError("Every exit variant must reserve the unchanged four-hour slot")
    cut = pd.Timestamp(year, 1, 1)
    old, upcoming = usable.loc[usable.complete_at.lt(cut)], usable.loc[usable.signal_at.ge(cut)]
    wick = guards.wick_rule(h2)
    modes = {"fixed_55": scope(old, upcoming, exits), "fixed_55_and_wick": scope(ranges.apply(old, wick), ranges.apply(upcoming, wick), exits)}
    return {"score_fit": fitted, "entry_clocks": len(future), "unusable_paths": len(accepted) - len(usable),
            "attempted_paths": len(accepted), "exit_quote_coverage": coverage, "modes": modes}, future


def main():
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, quote_coverage, preceding = {}, {}, None
    for load, args, years in sources:
        selected, _ = load(**args)
        prices, quote_coverage[load.__name__] = TWO.load_paths(selected, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(prices)
        for year in years:
            report, preceding = compare(ticker, clock, year, preceding)
            results[str(year)] = report
            print(year, {scope: {label: (v["n"],v["wins"],round(v["sum_net_pct"],2)) for label,v in data["static"].items()}
                         for scope,data in report["modes"].items()}, flush=True)
    write_json(OUTPUT, {"stage": "protective_exits_on_aligned_fixed_four_hour_entry_slots", "results": results, "entry_coverage": quote_coverage,
                        "fee_per_side": net_stop.FEE, "slippage_per_side": net_stop.SLIP,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Reserve all original 4-hour slots on the same eligible score and wick entry books. Price "
                                     "the early exits at cost-adjusted levels; a stop gaps to the worse open and takes priority in "
                                     "a minute where both fixed barriers can trigger. The break-even lock is enabled only after a "
                                     "traded minute closes at least 3% in net profit, and cannot alter the stop inside that minute. "
                                     "Monthly rules use earlier completed positions only and compare equal risk slots.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
