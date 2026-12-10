"""Reconcile the weekly funding selector and validate incremental entries separately."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_rule_selection as election
import score_entry_binance_candle_funding_protective_exits as protection
from score_entry_binance_candle_funding_long_candidates import add_open_clocks
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


DIRECT = election.direct
WIDE_WEEKLY = "wider_weekly"
ORIGINAL = election.overlap.ORIGINAL
BOOK = election.RANK.BOOK
WEEK = pd.Timedelta(days=7)
OUTPUT = election.OUTPUT.with_name("score_entry_binance_candle_funding_incremental_admission.json")


def windows(registered):
    for record in registered["weekly_decisions"]:
        boundary = pd.Timestamp(record["boundary_kst"])
        for context, rule in record["decisions"].items():
            if rule["chosen"] != election.BASE:
                state, side = context.split("/")
                yield boundary, state, side, rule["chosen"], rule["offered"]


def reconstruct(proposals, reference, original, weekly, direct_report, registered):
    switches = list(windows(registered))
    active = {boundary for boundary, _, _, mode, _ in switches if mode != WIDE_WEEKLY}
    is_direct_week = proposals.signal_at.dt.to_period("W-SUN").dt.start_time.isin(active)
    months = set(proposals.loc[is_direct_week, "block_start"])
    print("Replaying direct scores for", len(months), "months with a registered switch", flush=True)
    with threadpool_limits(limits=2):
        scores, receipts = DIRECT.score_months(proposals, months=months)
    previous = [item for item in direct_report["fit_receipts"] if pd.Timestamp(item["month_kst"]) in months]
    if previous != receipts:
        raise ValueError("The exact months involved in a switch must match their published forecasts")
    incumbent, wider_weekly = [], []
    for year, rows in proposals.groupby(proposals.signal_at.dt.year):
        raw = election.RANK.best(DIRECT.prospective_actions(rows, "existing"), "probability")
        above = raw.loc[raw.probability.ge(TARGET)]
        prior = DIRECT.downside.weekly_choices(above.loc[above[ORIGINAL]], weekly[str(year)])
        expected = weekly[str(year)]["policies"]["week_monday"]["one_position"]
        if observed_target(BOOK(prior).net_pct) != expected:
            raise ValueError(f"{year}: the incumbent weekly portfolio changed")
        incumbent.append(prior.assign(rule_family=election.BASE))
        relevant = {start for start, _, _, mode, _ in switches if mode == WIDE_WEEKLY}
        needed = above.signal_at.dt.to_period("W-SUN").dt.start_time.isin(relevant)
        wider_weekly.append(election.RANK.weekly_eligible(original[year], above.loc[needed]))
    base = pd.concat(incumbent)
    alternatives = {WIDE_WEEKLY: pd.concat(wider_weekly)}
    for mode in ("direct_anchored", "direct_anchored_by_regime"):
        offers = election.RANK.best(DIRECT.prospective_actions(scores, mode), "probability")
        alternatives[f"wider_{mode}"] = pd.concat([election.PLAN.ranges.apply(group, reference[str(year)]["frozen_wick"])
                                                   for year, group in offers.groupby(offers.signal_at.dt.year)])
    retained = pd.Series(True, index=base.index)
    chosen = []
    for boundary, state, side, mode, expected in switches:
        family = alternatives[mode]
        selected = family.loc[family.signal_at.ge(boundary) & family.signal_at.lt(boundary + WEEK)
                              & family.market_regime.eq(state) & family.verdict.eq(side)]
        if len(selected) != expected or selected.probability.lt(TARGET).any():
            raise ValueError(f"The published {boundary} {state}/{side} decision could not be reproduced")
        retained &= ~(base.signal_at.ge(boundary) & base.signal_at.lt(boundary + WEEK)
                      & base.market_regime.eq(state) & base.verdict.eq(side))
        chosen.append(selected.assign(rule_family=mode))
    alternatives = pd.concat(chosen, ignore_index=True)
    selected = election.RANK.best(pd.concat([base.loc[retained], alternatives], ignore_index=True), "probability")
    extra = election.RANK.best(alternatives, "probability")
    return base, selected, extra.loc[~extra.index.isin(base.index)]


def partition(base, challenger):
    prior = BOOK(base)
    later = BOOK(challenger)
    common = prior.index.intersection(later.index)
    same = common[prior.loc[common, "ticker"].eq(later.loc[common, "ticker"]) & prior.loc[common, "verdict"].eq(later.loc[common, "verdict"])]
    if not np.allclose(prior.loc[same, "net_pct"], later.loc[same, "net_pct"], rtol=0., atol=1e-12):
        raise ValueError("A retained position cannot change its actual four-hour payoff")
    return prior, later, prior.loc[~prior.index.isin(same)], later.loc[~later.index.isin(same)]


def compare(base, challenger):
    prior, later, removed, added = partition(base, challenger)
    delta = float(later.net_pct.sum() - prior.net_pct.sum())
    if not np.isclose(delta, added.net_pct.sum() - removed.net_pct.sum(), rtol=0., atol=1e-10):
        raise ValueError("Added and displaced positions must reconcile to the portfolio change")
    return {"incumbent": observed_target(prior.net_pct), "result": observed_target(later.net_pct), "net_delta_pct": delta,
            "added_by_calendar": {"original": observed_target(added.loc[added[ORIGINAL], "net_pct"]),
                                  "restored": observed_target(added.loc[~added[ORIGINAL], "net_pct"])},
            "displaced": observed_target(removed.net_pct), "robustness": election.evidence(base, challenger)}


def incremental_evidence(base, candidates):
    _, _, removed, added = partition(base, add_open_clocks(base, candidates))
    delta = float(added.net_pct.sum() - removed.net_pct.sum())
    months = sorted(set(added.block_start.unique()) | set(removed.block_start.unique()))
    checks = {}
    if len(added) >= MIN_CALIBRATION and added.block_start.nunique() >= 3 and target_hit(added.net_pct) and delta > 0.:
        for month in months:
            before = base.loc[base.block_start.ne(month)]
            extras = candidates.loc[candidates.block_start.ne(month)]
            _, _, omit_lost, omit_new = partition(before, add_open_clocks(before, extras))
            checks[month.isoformat()] = {"net_delta_pct": float(omit_new.net_pct.sum() - omit_lost.net_pct.sum()),
                                       "new_positions_meet_target": target_hit(omit_new.net_pct)}
    return {"shadow_additions": observed_target(added.net_pct), "net_delta_pct": delta, "omit_month": checks,
            "qualified": bool(checks and all(item["new_positions_meet_target"] and item["net_delta_pct"] > 0. for item in checks.values()))}


def filter_new(base, extras):
    accepted, receipts = [], []
    periods = extras.signal_at.dt.to_period("W-SUN").dt.start_time
    for boundary, offered in extras.groupby(periods, sort=True):
        start = boundary - election.LOOKBACK
        incumbent = base.loc[base.signal_at.ge(start) & base.complete_at.lt(boundary)]
        past = extras.loc[extras.signal_at.ge(start) & extras.complete_at.lt(boundary)]
        for (state, side, original), part in offered.groupby(["market_regime", "verdict", ORIGINAL]):
            known = past.loc[past.market_regime.eq(state) & past.verdict.eq(side) & past[ORIGINAL].eq(original)]
            proof = incremental_evidence(incumbent, known)
            if proof["qualified"]:
                accepted.append(part)
            latest = pd.concat([incumbent.complete_at, known.complete_at]).max()
            receipts.append({"boundary_kst": boundary.isoformat(), "latest_known_settlement_kst": latest.isoformat() if pd.notna(latest) else None,
                             "market_regime": state, "side": side, "original_calendar": bool(original),
                             "offered_additions": len(part), **proof})
    return (pd.concat(accepted) if accepted else extras.iloc[:0]), receipts


def describe_stops(base, novel, policies):
    paths, coverage = protection.BRACKETS.minute_paths(novel)
    observed = novel.loc[novel.index.isin(paths)]
    if observed.empty:
        raise ValueError("No incremental candidate has a complete four-hour traded path")
    fixed = protection.STOP.apply_exits(observed, paths, {})
    if not np.allclose(fixed.net_pct, observed.net_pct, rtol=0., atol=1e-10):
        raise ValueError("The protective audit must reproduce each original four-hour payoff")
    names = ("stop_2", "stop_3", "stop_5")
    exits = {name: protection.STOP.apply_exits(observed, paths, protection.POLICIES[name]) for name in names}
    reports = {}
    for label, candidate in policies.items():
        if label == "reconstructed_switch":
            continue
        eligible = candidate.loc[candidate.index.isin(observed.index)]
        reports[label] = {}
        for year in sorted(candidate.signal_at.dt.year.unique()):
            before = BOOK(base.loc[base.signal_at.dt.year.eq(year)])
            year_rows = candidate.loc[candidate.signal_at.dt.year.eq(year)]
            original = BOOK(year_rows)
            matched = original.index.intersection(eligible.index)
            months = sorted(set(before.block_start.unique()) | set(original.block_start.unique()))
            results = {}
            for name, replacements in exits.items():
                paid = original.net_pct.copy()
                paid.loc[matched] = replacements.net_pct.loc[matched]
                results[name] = {"portfolio": observed_target(paid),
                                 "net_delta_vs_incumbent_4h_pct": float(paid.sum() - before.net_pct.sum()),
                                 "net_delta_vs_same_entries_4h_pct": float(paid.sum() - original.net_pct.sum()),
                                 "omit_booked_month_delta_pct": {month.isoformat(): float(paid.loc[original.block_start.ne(month)].sum()
                                                                                         - before.loc[before.block_start.ne(month), "net_pct"].sum())
                                                                 for month in months},
                                 "protected_booked_trades": len(matched)}
            reports[label][str(year)] = results
    severe = observed.loc[observed.net_pct.le(-8.)]
    receipts = [{"signal_at_kst": row.signal_at.isoformat(), "ticker": row.ticker, "side": row.verdict,
                 "original_calendar": bool(row.on_original_calendar), "probability_pct": 100 * float(row.probability),
                 "four_hour_net_pct": float(row.net_pct), "stops": {name: {"net_pct": float(result.loc[key, "net_pct"]),
                              "exit_minute": int(result.loc[key, "exit_minute"]), "reason": result.loc[key, "exit_reason"]}
                              for name, result in exits.items()}} for key, row in severe.iterrows()]
    return {"complete_paths": len(observed), "quote_coverage": coverage, "fixed_cost_adjusted_stops": reports,
            "severe_trade_receipts": receipts,
            "protocol": ("Apply the previously published net stops to every available incremental candidate's traded-minute path. "
                         "Keep incumbent exits and all four-hour capital reservations unchanged. The stop comparison is descriptive "
                         "and does not change the fixed four-hour forecast label. Preserve the original four-hour payoff when a "
                         "candidate has no complete minute path.")}


def load_replay(proposal_cache, baseline_cache, expanded_cache):
    snapshot = election.OUTPUT.read_bytes()
    registered = json.loads(snapshot)
    weekly_raw = DIRECT.timing.OUTPUT.read_bytes()
    weekly = json.loads(weekly_raw)
    original = joblib.load(baseline_cache)
    legacy = json.loads(DIRECT.OUTPUT.read_bytes())
    hashes, reference, proposals = DIRECT.verified_archive(proposal_cache, expanded_cache)
    if (registered["references"] != {**hashes, "weekly_sha256": sha256(weekly_raw).hexdigest()}
            or original["source_sha256"] != hashes["funding_sha256"] or legacy["references"] != hashes):
        raise ValueError("The incremental audit requires the same sources as the published selector")
    return sha256(snapshot).hexdigest(), registered, reconstruct(proposals, reference, original["forecasts"], weekly["results"], legacy, registered)


def main(proposal_cache, baseline_cache, expanded_cache):
    source, registered, (base, selected, novel) = load_replay(proposal_cache, baseline_cache, expanded_cache)
    vetted, receipts = filter_new(base, novel)
    policies = {"reconstructed_switch": selected, "always_keep_current_incumbent": add_open_clocks(base, novel),
                "add_original_calendar_only": add_open_clocks(base, novel.loc[novel[ORIGINAL]]),
                "add_restored_calendar_only": add_open_clocks(base, novel.loc[~novel[ORIGINAL]]),
                "add_only_with_own_prior_evidence": add_open_clocks(base, vetted)}
    results = {}
    for year, prior in registered["annual"].items():
        annual_base = base.loc[base.signal_at.dt.year.eq(int(year))]
        reports = {name: compare(annual_base, offers.loc[offers.signal_at.dt.year.eq(int(year))]) for name, offers in policies.items()}
        actual = reports["reconstructed_switch"]
        if actual["incumbent"] != prior["incumbent"]["one_position"] or actual["result"] != prior["selected"]["one_position"]:
            raise ValueError(f"{year}: previously published fills did not reconcile")
        results[year] = reports
        print(year, {name: (row["result"]["n"], row["result"]["wins"], round(row["net_delta_pct"], 2))
                     for name, row in reports.items()}, flush=True)
    stops = describe_stops(base, novel, policies)
    write_json(OUTPUT, {"references": registered["references"], "selector_sha256": source,
                        "win_floor": registered["win_floor"], "entry_delay_minutes": registered["entry_delay_minutes"],
                        "hold_minutes": registered["hold_minutes"], "fee_per_side": registered["fee_per_side"],
                        "slippage_per_side": registered["slippage_per_side"], "novel_before_capacity": len(novel),
                        "novel_with_prior_evidence": len(vetted), "incremental_evidence": receipts, "annual": results,
                        "protective_exit_sensitivity": stops,
                        "protocol": ("Reproduce the published rule switch trades, reconcile added and displaced results, and test "
                                     "preserving each incumbent at its own signal clock. Later incumbent trades may still be displaced "
                                     "by the one-position capacity rule. Within each regime, side and original or restored calendar "
                                     "class, vet additions only on earlier completed, previously elected shadow candidates and the "
                                     "incumbent on the same dates. Require 55% wins and positive net on added fills, improvement over "
                                     "the base after displacement, the existing sample minimum across three months, and month-omission stability.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
