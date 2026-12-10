"""Stress-test the frozen 0.5% movement confirmation on the archived admissions."""
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_entry_price_limit as limits
from score_entry_net_policy_audit import observed_target, score_win_order
from simulation_review import write_json


OUTPUT = limits.archive.ROOT / "results/score_entry_binance_candle_confirmation_stability.json"
CUTS = (.30, .35, .40, .45, .50, .55, .60, .65, .70)
FROZEN_CUT = .50
CONTEXT = ("block_start", "market_regime", "verdict")
ONE = limits.execution.DISJOINT


def rule(cut):
    return {"minimum_directional_move_pct": cut, "expiry_minutes": limits.START_MINUTE}


def cut_grid(base, confirmation_field):
    grid = {}
    for cut in CUTS:
        rows = base.loc[base[confirmation_field].ge(cut - 1e-10)]
        active = ONE(rows)
        omit = {
            month.date().isoformat(): observed_target(ONE(rows.loc[rows.block_start.ne(month)]).net_pct)
            for month in sorted(base.block_start.unique())
        }
        grid[f"{cut:.2f}"] = {
            "admissions": len(rows), "one_position": observed_target(active.net_pct),
            "all_month_omissions_meet_target": len(omit) >= 2 and all(
                result["meets_55_and_positive_net_in_this_sample"] for result in omit.values()),
            "omit_each_signal_month": omit,
        }
    return grid


def concentration(active):
    active = active.assign(trading_day=active.signal_at.dt.normalize())
    groups = {}
    for field in ("block_start", "trading_day", "ticker"):
        entries = {}
        for name, group in active.groupby(field, observed=True):
            key = name.date().isoformat() if isinstance(name, pd.Timestamp) else str(name)
            entries[key] = {"omitted": observed_target(group.net_pct),
                            "remaining": observed_target(active.drop(group.index).net_pct)}
        groups[field] = entries
    largest = active.nlargest(1, "net_pct")
    return {"leave_each_group_from_original_slots": groups,
            "without_largest_trade": observed_target(active.drop(largest.index).net_pct),
            "largest_trade": observed_target(largest.net_pct)}


def direction_comparison(active):
    sides = {}
    for side in ("LONG", "SHORT"):
        _, net = limits.archive.entry_returns(pd.Series(side, index=active.index), active.entry_5, active.exit_5)
        sides[f"all_{side.lower()}"] = observed_target(net)
    return {"chosen": observed_target(active.net_pct), **sides,
            "chosen_by_regime_and_direction": {
                state: {side: observed_target(active.loc[active.market_regime.eq(state) & active.verdict.eq(side), "net_pct"])
                        for side in ("LONG", "SHORT")} for state in limits.REGIMES}}


def frozen_details(base):
    at_fill = base.loc[base.entry_adverse_pct.ge(FROZEN_CUT - 1e-10)]
    prefill = base.loc[base.prefill_move_pct.ge(FROZEN_CUT - 1e-10)]
    variants = {"probability_55_only": ONE(base), "at_modeled_fill": ONE(at_fill), "known_one_minute_before_fill": ONE(prefill)}
    common = variants["at_modeled_fill"].index.intersection(variants["known_one_minute_before_fill"].index)
    panels = {}
    for name, active in variants.items():
        halves = active.groupby([active.signal_at.dt.year, active.signal_at.dt.month.le(6)])
        item = {"same_clocks": direction_comparison(active),
                "by_half_year": {f"{year}-{1 if first_half else 7:02d}-01": observed_target(rows.net_pct)
                                 for (year, first_half), rows in halves}}
        if name != "probability_55_only":
            item["concentration"] = concentration(active)
        panels[name] = item
    return {"slots_in_both_confirmations": len(common), "comparisons": panels}


def refit_without_month(earlier, later):
    outcomes = {}
    for month in sorted(earlier.block_start.unique()):
        kept = earlier.loc[earlier.block_start.ne(month)]
        chosen, _ = limits.learn(kept, directional=True)
        outcomes[month.date().isoformat()] = {"choice": chosen, "2026_one_position": (
            observed_target(ONE(limits.run_policy(later, chosen)).net_pct) if chosen else None)}
    return outcomes


def summarize(book):
    earlier = book.loc[book.signal_at.ge(limits.movement.CALIBRATION) & book.all_test_fills_settled_by.lt(limits.END)]
    later = book.loc[book.signal_at.ge(limits.END)]
    selection, _ = limits.learn(earlier, directional=True)
    if selection is None or selection["minimum_directional_move_pct"] != FROZEN_CUT:
        raise ValueError("The archived 2025 0.5% selection did not reproduce")
    panels = {}
    for name, source in (("2025_h2", earlier), ("2026", later)):
        baseline = limits.run_policy(source)
        previous = limits.run_policy(source, rule(FROZEN_CUT))
        matching = baseline.loc[baseline.entry_adverse_pct.ge(FROZEN_CUT - 1e-10)].index
        if not matching.sort_values().equals(previous.index.sort_values()):
            raise ValueError("The frozen-cut admissions did not reproduce exactly")
        closes = baseline.fourth_minute_close
        if not (np.isfinite(closes) & closes.gt(0)).all():
            raise ValueError("A matched one-minute-early reference price is unavailable")
        baseline["prefill_move_pct"] = 100 * limits.long_short_sign(baseline) * (closes / baseline.known_price - 1)
        panels[name] = {"at_modeled_fill_grid": cut_grid(baseline, "entry_adverse_pct"),
                        "known_one_minute_before_fill_grid": cut_grid(baseline, "prefill_move_pct"),
                        "fixed_half_percent": frozen_details(baseline),
                        "ordering_on_same_admissions": {field: score_win_order(baseline, field, CONTEXT) for field in (
                            "probability", "direction_confidence", "movement_probability", "entry_adverse_pct", "prefill_move_pct")}}
    archived = None
    if limits.OUTPUT.is_file():
        previous = json.loads(limits.OUTPUT.read_text(encoding="utf-8"))["results"]["movement_probability_55"]
        past = previous["five_minute_direction_confirmation"]["holdout_for_fixed_rule"]
        archive_net = past["simulated"]["one_position"]
        reproduced = panels["2026"]["at_modeled_fill_grid"]["0.50"]["one_position"]
        archived = int(archive_net["n"]) == reproduced["n"] and archive_net["wins"] == reproduced["wins"] and np.isclose(
            archive_net["sum_net_pct"], reproduced["sum_net_pct"], rtol=0, atol=1e-10)
        if not archived:
            raise ValueError("The frozen 2026 result differs from the previous report")
    return {"archived_2026_result_reproduced": bool(archived) if archived is not None else None,
            "selected_from_2025": selection, "omit_each_2025_selection_month": refit_without_month(earlier, later), "periods": panels}


def main():
    book, source = limits.movement_book()
    report = summarize(book)
    write_json(OUTPUT, {"stage": "retrospective_movement_confirmation_stability", "source": source,
                        "hold_minutes": limits.minute.HOLD_MINUTES, "fee_per_side": limits.archive.FEE,
                        "slippage_per_side": limits.archive.SLIP,
                        "protocol": ("Retain the frozen 55% admission scores, chosen directions, second-minute anchor, fifth-minute "
                                     "open fills, and cost schedule. Compare a threshold read at that modeled open against the "
                                     "same threshold known from the fourth completed minute, one minute before the fill. Replay one "
                                     "shared position slot for each policy. Group concentration removes trades from fixed original "
                                     "slots; the grid month omissions replay those slots. Refit the original threshold grid only on "
                                     "partial 2025 samples. The 2026 results informed the direction-confirmation hypothesis and the "
                                     "threshold neighborhood is a sensitivity check. The archived opening-price proxy assumes availability "
                                     "at the same trade that confirms the condition; the prefill replay separates the two timestamps."), **report})
    for period, values in report["periods"].items():
        for name, values in values["fixed_half_percent"]["comparisons"].items():
            metrics = values["same_clocks"]["chosen"]
            print(period, name, metrics["n"], metrics["wins"], round(metrics["sum_net_pct"], 2), flush=True)


if __name__ == "__main__":
    main()
