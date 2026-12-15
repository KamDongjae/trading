"""Test time-causal score thresholds for incremental Binance funding entries."""
import argparse
import json
from pathlib import Path

import pandas as pd

import score_entry_binance_candle_funding_hourly_shock as shock
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from simulation_review import write_json


AUDIT = shock.audit
OUTPUT = shock.OUTPUT.with_name("score_entry_binance_candle_funding_score_priority.json")
FLOORS = (TARGET, .575, .60, .625, .65, .70)
QUANTILES = (.50, .75, .90)


def original_score(rows):
    if not rows.origin_side.isin(("LONG", "SHORT")).all():
        raise ValueError("A reinterpreted action must have an identifiable original model direction")
    score = rows.p_native.where(rows.verdict.eq(rows.origin_side), rows.p_reverse)
    if not score.between(0., 1.).all():
        raise ValueError("The original funding probability must be valid for the offered action")
    return rows.assign(raw_score=score)


def fit(history):
    before = AUDIT.BOOK(history)
    profiles = {"eligible_history_slots": len(before), "thresholds": {}, "rule": None}
    if len(before) < MIN_CALIBRATION:
        return profiles
    relative = {f"quantile_{q:g}": max(TARGET, float(before.raw_score.quantile(q))) for q in QUANTILES}
    profiles["thresholds"] = relative
    if before.block_start.nunique() < 3:
        return profiles
    choices = []
    for threshold in sorted(set(FLOORS) | set(relative.values())):
        chosen = history.loc[history.raw_score.ge(threshold)]
        if len(chosen) == len(history):
            continue
        proof = AUDIT.election.evidence(history, chosen)
        if not proof["qualified"]:
            continue
        after = AUDIT.BOOK(chosen)
        if after.net_pct.le(shock.DEEP_LOSS).sum() > before.net_pct.le(shock.DEEP_LOSS).sum():
            continue
        choices.append({"threshold": threshold, "earlier_retained": len(after), "earlier_net_delta_pct": proof["net_delta_pct"],
                        "worst_month_omission_delta_pct": min(v["net_delta_pct"] for v in proof["omit_month"].values())})
    profiles["rule"] = max(choices, key=lambda item: (item["worst_month_omission_delta_pct"], item["earlier_retained"],
                                                     -item["threshold"]), default=None)
    return profiles


def walk(offers, training):
    relative_names = [f"quantile_{q:g}" for q in QUANTILES]
    names = [*relative_names, "validated_threshold_only"]
    policies = {name: [] for name in names}
    receipts = []
    week = offers.signal_at.dt.to_period("W-SUN").dt.start_time
    choose = AUDIT.election.PLAN.pooled.choose_evidence
    for boundary, block in offers.groupby(week, sort=True):
        settled = training.loc[training.complete_at.lt(boundary) & training.signal_at.ge(boundary - AUDIT.election.LOOKBACK)]
        for (original, side), side_offers in block.groupby([AUDIT.ORIGINAL, "verdict"]):
            calendar = settled.loc[settled[AUDIT.ORIGINAL].eq(original)]
            directional = calendar.loc[calendar.verdict.eq(side)]
            wide_profile, side_profile = fit(calendar), fit(directional)
            for state, rows in side_offers.groupby("market_regime"):
                local_profile = fit(directional.loc[directional.market_regime.eq(state)])
                scope, percentile_profile = next(((name, item["thresholds"]) for name, item in (
                    ("regime_direction", local_profile), ("direction", side_profile), ("calendar", wide_profile))
                    if item["thresholds"]), ("insufficient_evidence", {}))
                vetted_scope, rule = choose(local_profile, side_profile, wide_profile)
                thresholds = {**percentile_profile, "validated_threshold_only": rule["threshold"]} if rule is not None else percentile_profile
                for name, threshold in thresholds.items():
                    policies[name].append(rows.loc[rows.raw_score.ge(threshold)])
                latest = calendar.complete_at.max()
                receipts.append({"week_kst": boundary.isoformat(), "last_settled_kst": latest.isoformat() if pd.notna(latest) else None,
                                 "regime": state, "direction": side, "original_calendar": bool(original), "offered": len(rows),
                                 "percentile_scope": scope, "thresholds": thresholds, "validated_scope": vetted_scope, "evidence": rule})
    return {name: pd.concat(parts) if parts else offers.iloc[:0] for name, parts in policies.items()}, receipts


def compare(base, offers, training):
    relative, receipts = walk(offers, training)
    arms = {"published_floor": offers, **{f"published_{p:g}": offers.loc[offers.probability.ge(p)] for p in FLOORS if p > TARGET},
            **{f"original_model_{p:g}": offers.loc[offers.raw_score.ge(p)] for p in FLOORS}, **relative}
    comparisons = {}
    for year, sample in offers.groupby(offers.signal_at.dt.year):
        incumbent = base.loc[base.signal_at.dt.year.eq(year)]
        results = {}
        for name, rows in arms.items():
            selected = rows.loc[rows.signal_at.dt.year.eq(year)]
            result = shock.measures(incumbent, sample, selected)
            filled = AUDIT.BOOK(AUDIT.add_open_clocks(incumbent, selected))
            extras = filled.loc[~filled.index.isin(incumbent.index)]
            results[name] = {**result, "offered_after_score_threshold": len(selected), "executed_extra": observed_target(extras.net_pct)}
        comparisons[str(year)] = {"offers": len(sample), "modes": results,
                                  "winning_score_order": {key: score_win_order(sample, key, ("block_start", "market_regime", "verdict"))
                                                          for key in ("probability", "raw_score")}}
    return {"annual": comparisons, "cut_receipts": receipts}


def main(proposal_cache, baseline_cache, expanded_cache):
    selector, registered, (base, _, novel) = AUDIT.load_replay(proposal_cache, baseline_cache, expanded_cache)
    hashes, books = AUDIT.protection.entry_books(proposal_cache, baseline_cache, expanded_cache)
    if any(hashes[key] != registered["references"][key] for key in ("funding_sha256", "spacing_sha256")):
        raise ValueError("The score study must share the earlier funding evidence")
    if novel.probability.lt(TARGET).any():
        raise ValueError("Every score arm requires the frozen entry probability to reach the floor")
    reference = books["expanded_fixed_55_and_wick"]
    training = reference.assign(raw_score=reference.probability)
    primary = compare(base, original_score(novel), training)
    previous = json.loads(shock.OUTPUT.read_bytes())
    for year, record in primary["annual"].items():
        expected = previous["annual"][year]["no_veto"]["versus_original_weekly"]["result"]
        if record["modes"]["published_floor"]["versus_original_weekly"]["result"] != expected:
            raise ValueError(f"Original incremental portfolio changed in {year}")
    independent = {}
    excluded = novel.index.union(base.index)
    for name in ("expanded_fixed_55_and_wick", "expanded_weekly_regime_evidence"):
        distinct = books[name].loc[~books[name].index.isin(excluded)]
        if not distinct.empty:
            independent[name] = compare(base, distinct.assign(raw_score=distinct.probability), training)
    for name, dataset in {"primary": primary, **independent}.items():
        for year, record in dataset["annual"].items():
            arms = ("published_floor", "published_0.6", "original_model_0.55", "quantile_0.5", "quantile_0.75", "validated_threshold_only")
            print(name, year, {key: (record["modes"][key]["executed_extra"]["n"],
                                     round(record["modes"][key]["versus_original_weekly"]["net_delta_pct"], 2)) for key in arms}, flush=True)
    write_json(OUTPUT, {"references": registered["references"], "selector_sha256": selector, "training_references": hashes,
                        "primary": primary, "distinct_clocks": independent, "fixed_floors": FLOORS, "rank_quantiles": QUANTILES,
                        "original_training_trades": len(training),
                        **{key: registered[key] for key in ("win_floor", "entry_delay_minutes", "hold_minutes", "fee_per_side", "slippage_per_side")},
                        "protocol": ("Test published score floors, original score confirmation, and historical percentile thresholds "
                                     "on the already verified incremental candidates. The original score is the funding probability "
                                     "for the exact offered side, even when a later outcome model selected that side. Weekly "
                                     "thresholds use only earlier settled fixed-wick trades with original probabilities, and keep "
                                     "the original and restored calendars separate. The validated arm admits extras only if "
                                     "prior evidence meets 55%, improves net after month omissions, and does not increase deep "
                                     "losses. Keep the incumbent at its own clock and replay one four-hour position.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
