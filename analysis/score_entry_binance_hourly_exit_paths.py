"""Test matched four-hour exit paths with conservative hourly barrier fills."""
import argparse

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
import score_entry_binance_hourly_2026 as holdout
import score_entry_binance_hourly_transfer as transfer
from score_entry_binance_hourly_shadow import BUNDLE
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json

OUTPUT = archive.ROOT / "results/score_entry_binance_hourly_exit_paths.json"
BAR_COLUMNS = ["open", "high", "low", "close"]
POLICIES = {"fixed_4h": (None, None), "take_2": (2., None), "take_3": (3., None), "take_5": (5., None),
            "stop_2": (None, 2.), "stop_3": (None, 3.), "take_3_stop_2": (3., 2.), "take_5_stop_3": (5., 3.)}


def price_paths(year, rows):
    paths = {}
    for ticker, group in rows.groupby("ticker", sort=False):
        prices = archive.history(year, ticker, ranges=True)
        valid = prices[BAR_COLUMNS].gt(0).all(axis=1) & prices.volume.gt(0)
        valid &= prices.high.ge(prices[["open", "close", "low"]].max(axis=1))
        valid &= prices.low.le(prices[["open", "close", "high"]].min(axis=1))
        usable = prices[BAR_COLUMNS].where(valid, axis=0)
        for key, stamp in group.timestamp.items():
            candles = usable.reindex(pd.date_range(stamp, periods=4, freq="h"))
            if candles.notna().all().all():
                paths[key] = candles.to_numpy()
                if "fill_price" in group:
                    assert np.isclose(paths[key][0, 0], group.loc[key, "fill_price"], rtol=1e-10)
                if "exit_price" in group:
                    assert np.isclose(paths[key][-1, 3], group.loc[key, "exit_price"], rtol=1e-10)
    return paths


def exit_price(path, sign, take=None, stop=None, *, take_first=False):
    entry = path[0, 0]
    take_level = entry * (sign + take / 100) if take is not None else float("inf")
    stop_level = entry * (sign - stop / 100) if stop is not None else -float("inf")
    for hour, (open_, high, low, _) in enumerate(path, start=1):
        at_open = sign * open_
        best = sign * (high if sign > 0 else low)
        worst = sign * (low if sign > 0 else high)
        if at_open <= stop_level:
            return open_, hour, "stop_gap", False
        if at_open >= take_level:
            return sign * take_level, hour, "take", False
        if worst <= stop_level:
            both = best >= take_level
            if both and take_first:
                return sign * take_level, hour, "take", True
            return sign * stop_level, hour, "stop", both
        if best >= take_level:
            return sign * take_level, hour, "take", False
    return path[-1, 3], len(path), "held_4h", False


def simulate(rows, paths, take, stop, *, take_first=False):
    side = rows.verdict.map({"LONG": 1, "SHORT": -1})
    result = pd.DataFrame([exit_price(paths[key], direction, take, stop, take_first=take_first)
                           for key, direction in side.items()],
                          columns=["barrier_exit", "reserved_hours", "exit_reason", "both_in_one_bar"], index=rows.index)
    _, net = entry_returns(rows.verdict, rows.fill_price, result.barrier_exit)
    return rows.assign(net_pct=net, complete_at=rows.timestamp + pd.to_timedelta(result.reserved_hours, unit="h"),
                       exit_reason=result.exit_reason, both_in_one_bar=result.both_in_one_bar)


def choose(exits):
    selections = {}
    original = exits["fixed_4h"]
    for (side, state), base in original.groupby(["verdict", "market_regime"]):
        options = []
        dates = base.block_start.unique()
        if len(base) < MIN_CALIBRATION or len(dates) < 2:
            continue
        for name, frame in exits.items():
            if name == "fixed_4h":
                continue
            selected = frame.loc[base.index]
            spaced = holdout.disjoint(selected)
            if len(spaced) < MIN_CALIBRATION or not target_hit(spaced.net_pct) or not target_hit(selected.net_pct):
                continue
            deltas = []
            for m in dates:
                remaining = selected.loc[selected.block_start.ne(m), "net_pct"]
                control = base.loc[base.block_start.ne(m), "net_pct"]
                if not target_hit(remaining) or remaining.sum() <= control.sum():
                    break
                deltas.append(float(remaining.sum() - control.sum()))
            if len(deltas) == len(dates):
                options.append((min(deltas), float(selected.net_pct.sum() - base.net_pct.sum()), name))
        if options:
            floor, advantage, name = max(options)
            selections.setdefault(side, {})[state] = {"policy": name, "calibration_n": len(base),
                                                      "incremental_net_pct": advantage,
                                                      "worst_month_omission_increment_pct": floor}
    return selections


def report(frame):
    return {**archive.summary(frame), "one_position": archive.summary(holdout.disjoint(frame)),
            "exit_reasons": frame.exit_reason.value_counts().to_dict(), "both_barriers_same_hour": int(frame.both_in_one_bar.sum())}


def evaluate(scored, paths, rules):
    eligible = scored.loc[scored.index.isin(paths)].reset_index(drop=False).rename(columns={"index": "event_key"})
    path_index = {index: paths[key] for index, key in eligible.event_key.items()}
    trades = {name: simulate(eligible, path_index, *setting) for name, setting in POLICIES.items()}
    base = trades["fixed_4h"]
    assert np.allclose(eligible.net_pct, base.net_pct, atol=1e-12, rtol=0)
    selected = []
    for (side, state), history in base.groupby(["verdict", "market_regime"]):
        policy = rules.get(side, {}).get(state, {}).get("policy", "fixed_4h")
        selected.append(trades[policy].loc[history.index])
    mixed = pd.concat(selected) if selected else base.iloc[:0]
    result = {name: report(frame) for name, frame in {**trades, "frozen_exit_by_state_direction": mixed}.items()}
    return {"entered": len(scored), "complete_ohlc": len(eligible), "policies": result}, trades


def scoped_modes(scored):
    return {"all_strict_entry_edges": scored, "fixed_55_entry_edges": scored.loc[scored.probability.ge(TARGET)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    bundle = joblib.load(BUNDLE)
    coverage, data, paths = {}, {}, {}
    with threadpool_limits(limits=4):
        for year in (2024, 2025, 2026):
            panel = archive.archive_panel(year, forecast_path=holdout.FORECAST_2026 if year == 2026 else None)
            rows, coverage[year] = archive.year_events(year, panel=panel)
            del panel
            data[year] = scoped_modes(transfer.apply_calibration(archive.predict(rows, bundle["models"]), bundle["log_odds_shift"]))
            paths[year] = price_paths(year, rows)
            print(year, coverage[year]["settled_by_direction"], "complete OHLC", len(paths[year]), flush=True)
    results = {}
    for mode in data[2026]:
        annual, training = {}, {name: [] for name in POLICIES}
        for year in (2024, 2025):
            annual[year], trades = evaluate(data[year][mode], paths[year], {})
            for name, frame in trades.items():
                assert frame.complete_at.lt(pd.Timestamp("2026-01-01")).all()
                training[name].append(frame)
        history = {name: pd.concat(slices, ignore_index=True) for name, slices in training.items()}
        rules = choose(history)
        annual[2026], _ = evaluate(data[2026][mode], paths[2026], rules)
        results[mode] = {"frozen_exits": rules, "annual": annual}
    write_json(OUTPUT, {
        "stage": "archive_risk_exit_research_only", "score_revision": bundle["revision"], "target_win_rate": TARGET,
        "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP, "coverage": coverage, "test_grid_gross_pct": POLICIES,
        "protocol": "Use unchanged archived entry events, next-open fills, and round-trip costs. Compare fixed four-hour closing exits against a small predetermined grid of take-profit and stop-loss price movements within those same four hours. At a stop gap use the opening price. Credit take-profit at most at its threshold. If both barriers touch inside the same candle and neither triggered at its open, count the stop. Reserve the portfolio slot until the triggering hour closes. Score only pairs with four complete OHLC candles. Freeze state and direction exit choices on 2024-2025 after requiring a positive 55 percent-or-better sample, at least twelve nonoverlapping trades, and better total return than the fixed exit after every calendar-month omission. Apply those choices to 2026. Other 2026 policies are diagnostics and do not modify the standard 4h score target. No leverage, funding, or real orders.",
        "variants": results,
    })
    for mode, value in results.items():
        print(mode, "frozen", value["frozen_exits"], flush=True)
        for policy, p in value["annual"][2026]["policies"].items():
            print(policy, p["all"], p["one_position"]["all"], flush=True)


if __name__ == "__main__":
    main()
