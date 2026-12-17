"""Replay take-profit and stop-loss rules on identical five-minute Binance entries."""
import argparse

import numpy as np
import pandas as pd

import score_entry_binance_candle_probability_readback as readback
import score_entry_binance_candle_regime_forward as regime
from score_entry_binance_candle_exits import pair_metrics
from score_entry_binance_hourly_exit_paths import BAR_COLUMNS, exit_price
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


OUTPUT = regime.OUTPUT.with_name("score_entry_binance_candle_minute_brackets.json")
FIXED = "fixed_4h"
TAKES = (2., 3., 4., 5., 6., 8., 10.)
STOPS = (1.5, 2., 3., 5.)
BRACKETS = {FIXED: (None, None), **{f"take_{v:g}": (v, None) for v in TAKES},
            **{f"stop_{v:g}": (None, v) for v in STOPS},
            **{f"take_{t:g}_stop_{s:g}": (t, s) for t in (2., 3., 5., 8.) for s in (1.5, 2., 3.)}}


def minute_paths(scored, *, observed=None, symbol_map=None):
    source = regime.loss.direct.minute
    rows, frames, keys, coverage = source.load_quote_windows(scored, ranges=True, observed=observed, symbol_map=symbol_map)
    paths = {}
    for index, row in rows.iterrows():
        days = keys.get(index, ())
        if not days or any(day not in frames for day in days):
            continue
        tape = pd.concat([frames[day] for day in days])
        if not tape.index.is_unique:
            raise ValueError("A minute path contains duplicate timestamps")
        tape = tape.reindex(pd.date_range(row.timestamp, periods=source.HOLD_MINUTES, freq="min"))
        data = tape[[*BAR_COLUMNS, "volume"]].to_numpy(dtype=float)
        if not (np.isfinite(data).all() and (data[:, :4] > 0).all() and (data[:, 4] >= 0).all()
                and data[0, 4] > 0 and data[-1, 4] > 0):
            continue
        prices, highs, lows = data[:, :4], data[:, 1], data[:, 2]
        if (highs < prices.max(axis=1)).any() or (lows > prices.min(axis=1)).any():
            raise ValueError("A Binance candle contains an inconsistent price range")
        prints = np.flatnonzero(data[:, 4] > 0)
        paths[index] = (prices[prints], prints + 1)
    return paths, coverage


def apply_exit(rows, paths, take, stop):
    directions = rows.verdict.map({"LONG": 1, "SHORT": -1})
    prices = []
    for key, sign in directions.items():
        bars, minutes = paths[key]
        price, bar, reason, both = exit_price(bars, sign, take, stop)
        prices.append((bars[0, 0], price, int(minutes[bar - 1]), reason, both))
    tape = pd.DataFrame(prices, index=rows.index, columns=["fill_price", "exit_price", "exit_minute", "exit_reason", "both_barriers"])
    _, net = entry_returns(rows.verdict, tape.fill_price, tape.exit_price)
    return rows.assign(net_pct=net, exit_minute=tape.exit_minute, exit_reason=tape.exit_reason, both_barriers=tape.both_barriers)


def evidence(reference, alternative):
    results = pair_metrics(reference, alternative)
    results["exit_reasons"] = alternative.exit_reason.value_counts().to_dict()
    results["ambiguous_minutes"] = int(alternative.both_barriers.sum())
    results["mean_minutes_held"] = float(alternative.exit_minute.mean()) if len(alternative) else None
    results["severe_loss_counts"] = {str(size): int(alternative.net_pct.le(-size + 1e-10).sum()) for size in (5, 8)}
    if len(alternative):
        omissions = [alternative.loc[alternative.block_start.ne(m), "net_pct"] for m in alternative.block_start.unique()]
        results["omissions_keep_55_and_profit"] = len(omissions) >= 2 and all(target_hit(remaining) for remaining in omissions)
    else:
        results["omissions_keep_55_and_profit"] = False
    results["passes"] = bool(results["n"] >= MIN_CALIBRATION and results["meets_55_and_positive_net_in_this_sample"]
                             and results["delta_net_pct"] > 0 and results["omissions_keep_55_and_profit"]
                             and results["worst_month_omission_delta_pct"] > 0 and results["delta_without_largest_improvement_pct"] > 0)
    return results


def comparisons(entries, exits):
    fixed = exits[FIXED].loc[entries.index]
    return {name: evidence(fixed, trial.loc[entries.index]) for name, trial in exits.items()}


def choose(entries, exits):
    table = comparisons(entries, exits)
    eligible = {name: metric for name, metric in table.items() if name != FIXED and metric["passes"]}
    return max(eligible, key=lambda name: (eligible[name]["worst_month_omission_delta_pct"], eligible[name]["delta_net_pct"]), default=FIXED)


def compare_entry_book(scored, exits, boundary):
    allocation = regime.loss.direct.execution.DISJOINT
    past = allocation(scored.loc[scored.complete_at.lt(boundary)])
    holdout = allocation(scored.loc[scored.signal_at.ge(boundary)])
    chosen = choose(past, exits)
    cases = {f"{state}/{side}": choose(sample, exits) for (state, side), sample in past.groupby(["market_regime", "verdict"])}
    planned = (holdout.market_regime + "/" + holdout.verdict).map(cases).fillna(FIXED)
    fixed = exits[FIXED].loc[holdout.index]
    saved = fixed
    if len(holdout):
        saved = pd.concat([exits[policy].loc[holdout.index[planned.eq(policy)]] for policy in planned.unique()]).loc[holdout.index]
    return {"calibration_slots": len(past), "holdout_slots": len(holdout), "frozen_pooled_bracket": chosen,
            "frozen_brackets_by_regime_and_side": cases,
            "frozen_pooled_holdout": evidence(fixed, exits[chosen].loc[holdout.index]), "frozen_context_holdout": evidence(fixed, saved),
            "frozen_context_holdout_by_regime": {state: evidence(fixed.loc[fixed.market_regime.eq(state)], saved.loc[saved.market_regime.eq(state)])
                                                  for state in regime.loss.STATES},
            "independently_evaluated_exit_grid": comparisons(holdout, exits)}


def test_vintage(history, boundary):
    paths, coverage = minute_paths(history)
    valid = history.loc[history.index.isin(paths)]
    models = {name: apply_exit(valid, paths, take, stop) for name, (take, stop) in BRACKETS.items()}
    if not np.allclose(valid.net_pct, models[FIXED].net_pct, atol=1e-10, rtol=0):
        raise ValueError("The unchanged four-hour return differs from the archived entry ledger")
    first_month = valid.block_start.min()
    calibrated, _ = readback.monthly_scores(valid, first_month, "probability")
    accepted = calibrated.loc[calibrated.pooled.ge(TARGET)]
    scopes = {"all_direction_predictions": valid, "original_55": valid.loc[valid.probability.ge(TARGET)],
              "direct_55": valid.loc[valid.direct_probability.ge(TARGET)].assign(probability=lambda rows: rows.direct_probability),
              "pooled_calibration_55": accepted.assign(probability=accepted.pooled)}
    return {"quote_coverage": coverage, "missing_minute_paths": len(history) - len(valid),
            "analysis": {key: compare_entry_book(rows, models, boundary) for key, rows in scopes.items()}}


def main():
    import score_entry_binance_candle_movement_forward as paper
    import score_entry_binance_candle_score_forward as score

    base = paper.freeze()
    plan = score.load(base)
    if plan is None:
        raise ValueError("Register the comparison scores before testing their exit paths")
    modern, fingerprint, _ = regime.historical_scores(base, plan, require_registered_book=False)
    modern_replay = test_vintage(modern, regime.loss.limits.END)
    older, sources = readback.old_vintage()
    older_replay = test_vintage(older, readback.vintage.HOLDOUT)
    results = {"2024": older_replay, "2026": modern_replay}
    write_json(OUTPUT, {"stage": "same_signal_exit_brackets_within_a_fixed_four_hour_slot", "policies": BRACKETS,
                        "fee_per_side": regime.loss.limits.archive.FEE, "slippage_per_side": regime.loss.limits.archive.SLIP,
                        "2024_archive": sources, "2026_fingerprint": fingerprint,
                        "registered_2026_fingerprint": base["metadata"]["clock_book_fingerprint"], "results": results,
                        "protocol": ("Keep the exact same direction, five-minute open and four-hour capital reservation for every exit. "
                                     "Triggers are raw price changes from entry. Walk one-minute high/low ranges from the public Binance "
                                     "archive; ignore bars without trades, stop first if both barriers touch inside one minute, use the open "
                                     "for adverse gaps, cap favorable gaps at the limit, and apply identical side-dependent costs. Tune "
                                     "pooled and regime/side exits on earlier years only. A robust gain needs positive net and 55 percent "
                                     "wins, improvement after removing each signal month, and improvement after removing the largest "
                                     "single advantage. The exact four-hour return remains a separate benchmark.")})
    for year, replay in results.items():
        for entries, report in replay["analysis"].items():
            v = report["frozen_pooled_holdout"]
            print(year, entries, report["frozen_pooled_bracket"], v["n"], v["wins"], round(v["sum_net_pct"], 2), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
