"""Test a pre-entry veto against strong same-contract moves on funded Binance signals."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_action_rank as rank
import score_entry_binance_candle_funding_asymmetric_trend as trend
import score_entry_binance_candle_funding_overlap as overlap
import score_entry_binance_candle_funding_protective_exits as archived
import score_entry_binance_candle_funding_severe_risk as risk
import score_entry_binance_candle_prefill_loss_filter as controls
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


PLAN = overlap.plan
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_continuation_veto.json")
DEEP_LOSS = -8.
TRIGGER_GRID = tuple(product((.5, 1., 1.5), (.6, .8, .9), (0., .25)))
LOOKBACK = pd.DateOffset(months=12)


def adverse_alignment(rows):
    opposing = rows.verdict.map({"LONG": -1., "SHORT": 1.})
    if opposing.isna().any():
        raise ValueError("An adverse-trend veto requires a frozen trade direction")
    return rows.assign(relative_against_trade=opposing * rows.hourly_relative_4h,
                       range_position_against_trade=opposing * rows.hourly_range_position_24h,
                       efficiency_against_trade=opposing * rows.hourly_efficiency_24h)


def keep(rows, trigger):
    if trigger is None:
        return rows
    relative, range_position, efficiency = trigger
    opposed = (rows.relative_against_trade.ge(relative) & rows.range_position_against_trade.ge(range_position)
               & rows.efficiency_against_trade.ge(efficiency))
    return rows.loc[~opposed]


def metrics(rows):
    return {**controls.outcome(rows), "losses_at_least_8_pct": int(rows.net_pct.le(DEEP_LOSS).sum())}


def compare(base, selected):
    if not selected.index.isin(base.index).all() or selected.probability.lt(TARGET).any():
        raise ValueError("The veto may only omit previously booked 55% forecasts")
    reference = controls.matched_count(base, selected, "probability") if len(selected) else selected
    omissions = {}
    for month in sorted(base.block_start.unique()):
        selected_month = selected.loc[selected.block_start.ne(month), "net_pct"]
        reference_month = reference.loc[reference.block_start.ne(month), "net_pct"]
        omissions[month.date().isoformat()] = {"same_count_net_delta_pct": float(selected_month.sum() - reference_month.sum()),
                                              "same_count_losses_avoided": int(reference_month.lt(0.).sum() - selected_month.lt(0.).sum()),
                                              "same_count_deep_losses_avoided": int(reference_month.le(DEEP_LOSS).sum() - selected_month.le(DEEP_LOSS).sum())}
    return {"results": metrics(selected), "same_trade_count_control": metrics(reference), "excluded": metrics(base.loc[~base.index.isin(selected.index)]),
            "net_delta_vs_same_count_pct": float(selected.net_pct.sum() - reference.net_pct.sum()),
            "same_count_losses_avoided": int(reference.net_pct.lt(0.).sum() - selected.net_pct.lt(0.).sum()),
            "deep_losses_avoided_vs_same_count": int(reference.net_pct.le(DEEP_LOSS).sum() - selected.net_pct.le(DEEP_LOSS).sum()),
            "omit_each_month": omissions}


def learn(history):
    if len(history) < MIN_CALIBRATION or history.block_start.nunique() < 3:
        return {"eligible_history_slots": len(history), "rule": None}
    choices = []
    for trigger in TRIGGER_GRID:
        picked = keep(history, trigger)
        if not MIN_CALIBRATION <= len(picked) < len(history) or picked.block_start.nunique() < 3 or not target_hit(picked.net_pct):
            continue
        trial = compare(history, picked)
        if trial["deep_losses_avoided_vs_same_count"] <= 0:
            continue
        omissions = trial["omit_each_month"]
        worst = min(v["same_count_net_delta_pct"] for v in omissions.values())
        robust = all(v["same_count_deep_losses_avoided"] >= 0 and target_hit(picked.loc[picked.block_start.ne(pd.Timestamp(month)), "net_pct"])
                     for month, v in omissions.items())
        if worst > 0. and robust:
            choices.append({"trigger": trigger, "min_month_omission_net_delta_pct": worst, "kept_slots": len(picked),
                            "deep_losses_avoided_vs_same_count": trial["deep_losses_avoided_vs_same_count"]})
    return {"eligible_history_slots": len(history), "rule": max(choices, key=lambda x: (x["min_month_omission_net_delta_pct"], x["kept_slots"]), default=None)}


def calibrate(history, offered, boundary):
    known = history.loc[history.complete_at.lt(boundary) & history.signal_at.ge(boundary - LOOKBACK)]
    broad = learn(known)
    sides, picks, notes = {}, [], {}
    for (state, side), rows in offered.groupby(["market_regime", "verdict"]):
        if side not in sides:
            sides[side] = learn(known.loc[known.verdict.eq(side)])
        specific = learn(known.loc[known.market_regime.eq(state) & known.verdict.eq(side)])
        source, rule = PLAN.pooled.choose_evidence(specific, sides[side], broad)
        picks.append(keep(rows, rule["trigger"] if rule else None))
        notes[f"{state}/{side}"] = {"source": source, "rule": rule}
    latest = known.complete_at.max()
    chosen = pd.concat(picks).sort_index() if picks else offered.iloc[:0]
    return chosen, {"boundary_kst": boundary.isoformat(), "latest_known_settlement_kst": latest.isoformat() if pd.notna(latest) else None,
                    "earlier_slots": len(known), "decisions": notes}


def evaluate(history, booked):
    reports = {}
    for year in range(2023, 2027):
        rows = booked.loc[booked.signal_at.dt.year.eq(year)]
        frozen, frozen_proof = calibrate(history, rows, pd.Timestamp(year, 1, 1))
        pieces, receipts = [], []
        for month, eligible in rows.groupby("block_start", sort=True):
            chosen, proof = calibrate(history, eligible, month)
            pieces.append(chosen)
            receipts.append(proof)
        adaptive = pd.concat(pieces).sort_index() if pieces else rows.iloc[:0]
        grid = {"relative_%g_range_%g_efficiency_%g" % trigger: compare(rows, keep(rows, trigger)) for trigger in TRIGGER_GRID}
        reports[str(year)] = {"unfiltered": metrics(rows), "frozen_annual": {"receipt": frozen_proof, "data": compare(rows, frozen)},
                              "adaptive_monthly": {"receipts": receipts, "data": compare(rows, adaptive)}, "diagnostic_grid": grid}
    return reports


def main(proposal_cache, baseline_cache, expanded_cache):
    hashes, books = archived.entry_books(proposal_cache, baseline_cache, expanded_cache)
    reference, original, _, counts = overlap.references(proposal_cache)
    sources = []
    for year, base in sorted(original.items()):
        item = overlap.cached_proposals(expanded_cache, year, reference)
        if item is None:
            raise ValueError(f"Missing frozen proposal quotes for {year}")
        proposals = item["proposals"]
        overlap.verify_proposals(proposals, base, counts[str(year)], year)
        rows = PLAN.blend.direction.action(proposals)
        sources.append(rows.loc[rows.probability.ge(TARGET)])
    source = pd.concat(sources).sort_index()
    if not source.index.is_unique:
        raise ValueError("The 55% candidate ledger must contain one score per clock")
    market = trend.market_returns(int(source.signal_at.dt.year.max()))
    scored = adverse_alignment(risk.contract_history(source, readback=lambda bars, rows: trend.closed_features(bars, rows, market),
                                                    fields=trend.HOUR_FIELDS, ranges=True))
    feature_coverage = scored[list(trend.HOUR_FIELDS)].notna().all(axis=1).groupby(scored.signal_at.dt.year).agg(["sum", "size"])
    groups = {"original": scored.loc[scored[overlap.ORIGINAL]], "restored": scored.loc[~scored[overlap.ORIGINAL]], "expanded": scored}
    results = {}
    for name, entries in books.items():
        source_group = name.split("_", 1)[0]
        fixed = scored.loc[entries.index]
        if not np.allclose(fixed.net_pct, entries.net_pct, atol=1e-12, rtol=0):
            raise ValueError("Trend rules must preserve all originally booked net outcomes")
        results[name] = evaluate(rank.BOOK(groups[source_group]), fixed)
        data = results[name]["2026"]
        print(name, "base", data["unfiltered"]["n"], round(data["unfiltered"]["sum_net_pct"], 2),
              "strong opposing trend", round(data["diagnostic_grid"]["relative_1.5_range_0.8_efficiency_0.25"]["results"]["sum_net_pct"], 2),
              "adaptive", round(data["adaptive_monthly"]["data"]["results"]["sum_net_pct"], 2), flush=True)
    expanded = scored.loc[books["expanded_weekly_regime_evidence"].index]
    existing = expanded.loc[expanded[overlap.ORIGINAL]]
    restored = expanded.loc[~expanded[overlap.ORIGINAL]]
    cohort_only = {}
    for year in range(2023, 2027):
        new = restored.loc[restored.signal_at.dt.year.eq(year)]
        base = expanded.loc[expanded.signal_at.dt.year.eq(year)]
        decision = keep(new, (1.5, .8, .25))
        kept = pd.concat([existing.loc[existing.signal_at.dt.year.eq(year)], decision]).sort_index()
        cohort_only[str(year)] = compare(base, kept)
    write_json(OUTPUT, {"references": hashes, "results": results, "only_restored_weekly_diagnostic": cohort_only,
                        "fully_observed_candidate_features": {str(year): {"complete": int(x["sum"]), "total": int(x["size"])}
                                                               for year, x in feature_coverage.iterrows()},
                        "trigger_grid": TRIGGER_GRID, "win_floor": TARGET, "hold_minutes": PLAN.TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": PLAN.funding.ARCHIVE.FEE, "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "protocol": ("Use the previously frozen one-position entry books and their net four-hour outcomes. Opposing trend "
                                     "measures use the four-hour BTC-relative move in ATR units, position in the prior 24-hour range and "
                                     "signed path efficiency. The same veto is mirrored for long and short. Inputs end with the hour closed at "
                                     "the signal and missing features never trigger rejection. Annual and monthly gates require sufficient "
                                     "earlier settled 55% candidates, positive net results and 55% wins, including when each earlier month is "
                                     "omitted, and fewer deep losses at the same counts. Retrospective fixed cutoffs are diagnostics, with "
                                     "no replacement entries. Equal-count controls keep month, regime and side unchanged.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
