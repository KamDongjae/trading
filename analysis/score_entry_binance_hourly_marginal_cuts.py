"""Test changes to the Binance ATR cut against the state-pause reference."""
from itertools import product
import math

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
import score_entry_binance_hourly_2026 as validation
import score_entry_binance_hourly_outcome_size as data
import score_entry_binance_hourly_shadow as online
from score_entry_binance_hourly_state_pause import compare, evidence, loss_form
from score_entry_net_policy_audit import MIN_CALIBRATION, STATES, TARGET, observed_target, score_win_order
from score_entry_policy_stability_audit import target_hit
from score_entry_relative_strength import relative_features
from simulation_review import write_json


OUTPUT = archive.ROOT / "results/score_entry_binance_hourly_marginal_cuts.json"
CUTS = (.45, .50, TARGET, .60, .65, .70, .75, math.inf)
CELLS = tuple(product(("LONG", "SHORT"), (state for state in STATES if state != "unknown")))
RECENT_MONTHS = 6
LOOKBACKS = {"expanding": None, "recent_6_months": RECENT_MONTHS}


def encode_cut(cut):
    return cut if math.isfinite(cut) else "paused"


def choose_cut(rows, default):
    """Approve only changes supported by the outcomes they add or remove."""
    if len(rows) < MIN_CALIBRATION:
        return default, None
    baseline = rows.loc[rows.probability.ge(default)]
    base_slot = validation.disjoint(baseline)
    eligible = []
    for cut in CUTS:
        if cut == default:
            continue
        proposed = rows.loc[rows.probability.ge(cut)]
        lower, upper = sorted((cut, default))
        changed = rows.loc[rows.probability.ge(lower) & rows.probability.lt(upper)]
        spaced = validation.disjoint(changed)
        months = changed.block_start.unique()
        if len(spaced) < MIN_CALIBRATION or len(months) < 2:
            continue
        test = target_hit if cut < default else loss_form
        omitted_changes = [changed.loc[changed.block_start.ne(month), "net_pct"] for month in months]
        if not all(test(net) for net in [changed.net_pct, spaced.net_pct, *omitted_changes]):
            continue
        slot = validation.disjoint(proposed)
        if not proposed.empty:
            omitted = [proposed.loc[proposed.block_start.ne(month), "net_pct"] for month in months]
            if not all(target_hit(net) for net in [proposed.net_pct, slot.net_pct, *omitted]):
                continue
        slot_gain = float(slot.net_pct.sum() - base_slot.net_pct.sum())
        if slot_gain <= 0:
            continue
        worst = min(abs(float(net.sum())) for net in omitted_changes)
        audit = {"changed": observed_target(changed.net_pct), "changed_single_slot": observed_target(spaced.net_pct),
                 "changed_months": len(months), "minimum_gain_without_any_changed_month_pct": worst,
                 "gain_single_slot_pct": slot_gain}
        eligible.append((worst, slot_gain, len(spaced), cut, audit))
    if not eligible:
        return default, None
    *_, cut, audit = max(eligible, key=lambda item: item[:4])
    return cut, audit


def by_cell(rows):
    return rows.groupby(["verdict", "market_regime"], sort=False, observed=True)


def weekly_levels(known, paused):
    defaults = {cell: math.inf if cell in paused else TARGET for cell in CELLS}
    changes = {}
    for cell, sample in by_cell(known):
        if cell not in defaults:
            continue
        default = defaults[cell]
        cut, proof = choose_cut(sample, default)
        if proof is not None:
            changes["/".join(cell)] = {"cut": encode_cut(cut), "previous": encode_cut(default), **proof}
            defaults[cell] = cut
    return defaults, changes


def walk(history, test, start, *, decision_timestamp="timestamp"):
    assert history.complete_at.lt(start).all() and test[decision_timestamp].ge(start).all()
    base_cells = evidence(history.loc[history.probability.ge(TARGET)])
    paused = {cell for cell, item in base_cells.items() if item["status"] == "loss"}
    defaults = {cell: math.inf if cell in paused else TARGET for cell in CELLS}
    current = test.copy().reset_index(drop=True)
    current["week"] = current[decision_timestamp].dt.to_period("W-SUN").dt.start_time
    current["default_cut"] = [defaults.get((side, state), TARGET) for side, state in zip(current.verdict, current.market_regime)]
    pool = pd.concat([history, current], ignore_index=True)
    baseline = current.loc[current.probability.ge(current.default_cut)]
    decisions = {name: [] for name in LOOKBACKS}
    selected = {name: [] for name in LOOKBACKS}
    for week, offered in current.groupby("week", sort=True):
        begin = max(week, start)
        known = pool.loc[pool.complete_at.lt(begin)]
        assert known[decision_timestamp].lt(begin).all()
        for name, months in LOOKBACKS.items():
            recent = known if months is None else known.loc[known[decision_timestamp].ge(begin - pd.DateOffset(months=months))]
            levels, changes = weekly_levels(recent, paused)
            cuts = [levels.get((side, state), TARGET) for side, state in zip(offered.verdict, offered.market_regime)]
            selected[name].extend(offered.index[offered.probability.ge(cuts)])
            decisions[name].append({"week_start_kst": begin.isoformat(), "changed_cells": changes,
                                    "last_outcome_kst": recent.complete_at.max().isoformat() if len(recent) else None})
    results = {"state_pause": compare(baseline, baseline)}
    for name, indices in selected.items():
        accepted = current.loc[indices]
        results[name] = compare(baseline, accepted)
        results[name]["added_vs_pause"] = archive.summary(accepted.loc[~accepted.index.isin(baseline.index)])
        results[name]["weekly_decisions"] = decisions[name]
        results[name]["omit_test_month_delta"] = {
            month.isoformat(): float(accepted.loc[accepted.block_start.ne(month), "net_pct"].sum()
                                     - baseline.loc[baseline.block_start.ne(month), "net_pct"].sum())
            for month in current.block_start.unique()
        }
    contexts = ("block_start", "market_regime", "verdict")
    alignment = {key: {"all": score_win_order(current, key, contexts),
                       "by_side_and_state": {"/".join(cell): score_win_order(rows, key, ("block_start",))
                                             for cell, rows in by_cell(current)}}
                 for key in ("edge", "probability")}
    return {"reference_paused_cells": sorted(paused), "policies": results, "rank_alignment": alignment}


def main():
    original = joblib.load(online.BUNDLE)
    atr = joblib.load(online.ATR_BUNDLE)
    with threadpool_limits(limits=4):
        _, ledger, coverage = data.read_ledger(original)
        years = {year: online.score_inputs(relative_features(ledger[year]), atr) for year in (2024, 2025, 2026)}
        annual = {str(year): walk(pd.concat([years[y] for y in years if y < year], ignore_index=True),
                                  years[year], pd.Timestamp(f"{year}-01-01")) for year in (2025, 2026)}
    write_json(OUTPUT, {"stage": "retrospective_walk_forward_research", "score_revision": atr["revision"],
                        "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP, "thresholds": list(map(encode_cut, CUTS)),
                        "target_win_rate": TARGET, "coverage": coverage, "annual": annual})
    for year, result in annual.items():
        for name, policy in result["policies"].items():
            totals, single = policy["all"], policy["one_position"]["all"]
            print(year, name, totals["n"], totals["wins"], round(totals["sum_net_pct"], 2),
                  single["n"], single["wins"], round(single["sum_net_pct"], 2),
                  sum(bool(week["changed_cells"]) for week in policy.get("weekly_decisions", [])), flush=True)


if __name__ == "__main__":
    main()
