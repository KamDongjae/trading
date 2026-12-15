"""Compare shock severity thresholds without fitting them on their evaluation returns."""
import argparse
import json
from pathlib import Path

import pandas as pd

import score_entry_binance_candle_funding_hourly_shock as shock
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


AUDIT = shock.audit
OUTPUT = shock.OUTPUT.with_name("score_entry_binance_candle_funding_shock_severity.json")
CUTS = (1., 1.5, 2., 3.)
CELLS = ["block_start", "market_regime", "verdict", AUDIT.ORIGINAL]


def severity(rows):
    return rows.assign(shock_multiple=rows.adverse_1h_pct / rows.adverse_1h_threshold_pct)


def keep(rows, multiple):
    return rows.loc[~rows.shock_multiple.ge(multiple)]


def fit(history):
    known = history.loc[history.shock_multiple.notna()]
    available = AUDIT.BOOK(known)
    count = len(available)
    choices = []
    if count >= MIN_CALIBRATION and available.block_start.nunique() >= 3:
        for cut in CUTS:
            retained = keep(known, cut)
            if len(retained) == len(known):
                continue
            proof = AUDIT.election.evidence(known, retained)
            if not proof["qualified"]:
                continue
            after = AUDIT.BOOK(retained)
            avoided = int(available.net_pct.le(shock.DEEP_LOSS).sum() - after.net_pct.le(shock.DEEP_LOSS).sum())
            if avoided > 0:
                choices.append({"multiple": cut, "prior_eligible": count, "prior_retained": len(after),
                                "prior_deep_losses_avoided": avoided, "prior_net_delta_pct": proof["net_delta_pct"],
                                "worst_month_out_delta_pct": min(item["net_delta_pct"] for item in proof["omit_month"].values())})
    rule = max(choices, key=lambda item: (item["worst_month_out_delta_pct"], item["prior_retained"], item["multiple"]), default=None)
    return {"eligible_history_slots": count, "rule": rule}


def adaptive(offers, training):
    parts, receipts = [], []
    week = offers.signal_at.dt.to_period("W-SUN").dt.start_time
    choose = AUDIT.election.PLAN.pooled.choose_evidence
    for boundary, block in offers.groupby(week, sort=True):
        earlier = training.loc[training.complete_at.lt(boundary) & training.signal_at.ge(boundary - AUDIT.election.LOOKBACK)]
        for (original, side), direction in block.groupby([AUDIT.ORIGINAL, "verdict"]):
            calendar = earlier.loc[earlier[AUDIT.ORIGINAL].eq(original)]
            same_side = calendar.loc[calendar.verdict.eq(side)]
            pooled, directional = fit(calendar), fit(same_side)
            for state, rows in direction.groupby("market_regime"):
                local = fit(same_side.loc[same_side.market_regime.eq(state)])
                scope, rule = choose(local, directional, pooled)
                kept = rows if rule is None else keep(rows, rule["multiple"])
                parts.append(kept)
                last = calendar.complete_at.max()
                receipts.append({"boundary_kst": boundary.isoformat(), "latest_prior_settlement_kst": last.isoformat() if pd.notna(last) else None,
                                 "original_calendar": bool(original), "market_regime": state, "direction": side,
                                 "scope": scope, "history_counts": {"local": local["eligible_history_slots"],
                                                                     "direction": directional["eligible_history_slots"],
                                                                     "calendar": pooled["eligible_history_slots"]},
                                 "rule": rule, "offered": len(rows), "retained": len(kept)})
    return pd.concat(parts), receipts


def matched_trade_count(base, source, retained):
    booked = AUDIT.BOOK(AUDIT.add_open_clocks(base, source))
    extras = booked.loc[~booked.index.isin(base.index)]
    selected = extras.loc[extras.index.isin(retained.index)]
    counts = selected.groupby(CELLS, observed=True).size()
    ranked = extras.sort_values(["probability", "signal_at", "ticker"], ascending=[False, True, True])
    quota = counts.reindex(pd.MultiIndex.from_frame(ranked[CELLS])).fillna(0).to_numpy()
    order = ranked.groupby(CELLS, observed=True, sort=False).cumcount().to_numpy()
    comparison = ranked.loc[order < quota]
    if len(comparison) != len(selected):
        raise ValueError("The retrospective comparator must use the same executed incremental count in every context")
    return {"shock_filtered": observed_target(selected.net_pct), "top_probability_same_count": observed_target(comparison.net_pct),
            "delta_pct": float(selected.net_pct.sum() - comparison.net_pct.sum())}


def evaluate(base, source, training):
    revised, receipts = adaptive(source, training)
    arms = {"unfiltered": source, **{f"veto_{cut:g}": keep(source, cut) for cut in CUTS}, "weekly_with_prior_evidence": revised}
    annual = {}
    for year, block in source.groupby(source.signal_at.dt.year):
        incumbent = base.loc[base.signal_at.dt.year.eq(year)]
        annual[str(year)] = {}
        for name, rows in arms.items():
            subset = rows.loc[rows.signal_at.dt.year.eq(year)]
            result = shock.measures(incumbent, block, subset)
            annual[str(year)][name] = {**result, "candidates_before": len(block), "candidates_after": len(subset),
                                      "fixed_slot_same_count": matched_trade_count(incumbent, block, subset)}
    return {"annual": annual, "weekly_decisions": receipts}


def main(proposal_cache, baseline_cache, expanded_cache):
    source, registered, training_hashes, base, candidates, training, separate, cached = shock.load_featured_books(
        proposal_cache, baseline_cache, expanded_cache)
    if candidates.probability.lt(TARGET).any() or training.probability.lt(TARGET).any():
        raise ValueError("Every candidate must retain the previously verified win-probability floor")
    earlier = json.loads(shock.OUTPUT.read_bytes())
    if earlier["references"] != registered["references"] or earlier["selector_sha256"] != source:
        raise ValueError("The severity study must share the verified shock inputs")
    scoped_training = severity(training)
    primary = evaluate(base, severity(candidates), scoped_training)
    checks = {"unfiltered": "no_veto", "veto_1": "one_hour_price_shock"}
    for year, arms in primary["annual"].items():
        for name, previously in checks.items():
            if arms[name]["versus_original_weekly"]["result"] != earlier["annual"][year][previously]["versus_original_weekly"]["result"]:
                raise ValueError(f"{year} {name}: baseline simulation no longer matches the earlier hourly shock study")
    other = {}
    excluded = candidates.index.union(base.index)
    for name, book in separate.items():
        distinct = book.loc[~book.index.isin(excluded)]
        if not distinct.empty:
            other[name] = evaluate(base, severity(shock.attach(distinct, cached)), scoped_training)
    for name, sample in {"primary": primary, **other}.items():
        for year, arms in sample["annual"].items():
            print(name, year, {arm: (row["candidates_after"], row["versus_original_weekly"]["result"]["wins"],
                                     round(row["versus_original_weekly"]["net_delta_pct"], 2)) for arm, row in arms.items()}, flush=True)
    write_json(OUTPUT, {"references": registered["references"], "selector_sha256": source, "training_references": training_hashes,
                        "shock_multiples": CUTS, "training_trades": len(training), "primary": primary, "distinct_clocks": other,
                        **{key: registered[key] for key in ("win_floor", "entry_delay_minutes", "hold_minutes", "fee_per_side", "slippage_per_side")},
                        "protocol": ("Compare fixed multiples of the same strictly prior hourly adverse 99th percentile on sealed "
                                     "primary and separate candidate clocks. Quote prices and the four-hour horizon are unchanged. "
                                     "The weekly variant fits only earlier settled, fixed-wick history. It uses the existing regime "
                                     "and direction evidence hierarchy within the same original or restored calendar and blocks "
                                     "fallback when a narrower context already has adequate contrary evidence. Require the 55% net "
                                     "win rate, positive profit after omitting any month, a profit improvement, and fewer deep losses "
                                     "in prior evidence. The retrospective equal-count check preserves the original booked time slots "
                                     "and compares a score-only ranking within the same month, regime, side, and calendar. It does not "
                                     "participate in decisions at entry time.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
