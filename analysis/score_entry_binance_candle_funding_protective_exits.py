"""Replay cost-adjusted exits on the unchanged original and restored funding entry books."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_aligned_exits as aligned
import score_entry_binance_candle_funding_action_rank as rank
import score_entry_binance_candle_funding_downside as downside
import score_entry_binance_candle_funding_overlap as overlap
import score_entry_binance_candle_funding_paper_plan as plan
import score_entry_binance_candle_funding_refresh_timing as timing
from score_entry_net_policy_audit import TARGET, observed_target
from simulation_review import write_json


BRACKETS = aligned.brackets
STOP = aligned.net_stop
FIXED = BRACKETS.FIXED
LOCK = "stop_5_close_3_lock_breakeven"
OUTPUT = plan.blend.OUTPUT.with_name("score_entry_binance_candle_funding_protective_exits.json")
STOPS = (2., 3., 5.)
TAKES = (3., 5., 8.)
POLICIES = {FIXED: {}, **{f"stop_{size:g}": {"stop": size} for size in STOPS},
            **{f"take_{size:g}": {"take": size} for size in TAKES},
            **{f"stop_{stop:g}_take_{take:g}": {"stop": stop, "take": take} for stop in STOPS for take in TAKES},
            "atr_stop_x2": {"atr_multiplier": 2.}}


def entry_books(proposal_cache, baseline_cache, expanded_cache):
    hashes, original, forecast, counts = overlap.references(proposal_cache)
    expanded_source = overlap.OUTPUT.read_bytes()
    expanded = json.loads(expanded_source)
    weekly = json.loads(timing.OUTPUT.read_text(encoding="utf-8"))
    baseline = joblib.load(baseline_cache)
    if (expanded["references"] != hashes or baseline["source_sha256"] != hashes["funding_sha256"]
            or weekly["reference_sha256"] != hashes["funding_sha256"]):
        raise ValueError("The entry books must use the same registered funding history")
    hashes["overlap_sha256"] = sha256(expanded_source).hexdigest()
    books = {}
    for year, base in sorted(original.items()):
        stored = overlap.cached_proposals(expanded_cache, year, expanded["references"])
        if stored is None:
            raise ValueError(f"Year {year} is missing its verified expanded forecasts")
        proposals = stored["proposals"]
        overlap.verify_proposals(proposals, base, counts[str(year)], year)
        selected = plan.blend.direction.action(proposals)
        selected = selected.loc[selected.probability.ge(TARGET)]
        prior = selected.loc[selected[overlap.ORIGINAL]]
        wick = forecast[str(year)]["frozen_wick"]
        origin_weekly = downside.weekly_choices(prior, weekly["results"][str(year)])
        wide_weekly = rank.weekly_eligible(baseline["forecasts"][year], selected)
        forecast_books = {"fixed_55_and_wick": (plan.ranges.apply(prior, wick), plan.ranges.apply(selected, wick)),
                          "weekly_regime_evidence": (origin_weekly, wide_weekly)}
        for name, (book, wide) in forecast_books.items():
            original_fills, expanded_fills = rank.BOOK(book), rank.BOOK(wide)
            expected = expanded["results"][str(year)]["mixed"][name]
            for side, fills in (("original", original_fills), ("expanded", expanded_fills)):
                if observed_target(fills.net_pct) != expected[side]["one_position"]:
                    raise ValueError(f"{year} {name}: the held-out entries differ from the published {side} strategy")
                books.setdefault(f"{side}_{name}", []).append(fills)
            books.setdefault(f"restored_{name}", []).append(expanded_fills.loc[~expanded_fills[overlap.ORIGINAL]])
    return hashes, {name: pd.concat(parts).sort_index() for name, parts in books.items()}


def simulate(books):
    combined = pd.concat(books.values())
    duplicate_fields = ["contract", "verdict", "timestamp", "complete_at", "net_pct"]
    if combined.groupby(level=["clock_key", "regime_key"])[duplicate_fields].nunique().gt(1).any(axis=None):
        raise ValueError("Both strategies must keep the same side, instrument, entry and fixed exit on shared clocks")
    entries = combined.loc[~combined.index.duplicated()].sort_index()
    paths, coverage = BRACKETS.minute_paths(entries)
    observed = entries.loc[entries.index.isin(paths)]
    if observed.empty:
        raise ValueError("No entry had the complete traded-minute evidence needed for a protective exit")
    variants = {name: STOP.apply_exits(observed, paths, rules) for name, rules in POLICIES.items()}
    variants[LOCK] = aligned.lock_exits(observed, paths)
    if not np.allclose(variants[FIXED].net_pct, observed.net_pct, atol=1e-10, rtol=0):
        raise ValueError("The minute replay must reproduce every observed four-hour settlement at the same fees")
    for policy in variants.values():
        if not (policy.index.equals(observed.index) and policy.timestamp.equals(observed.timestamp)
                and policy.complete_at.equals(observed.complete_at) and policy.exit_minute.between(1, 240).all()):
            raise ValueError("Protective exits must preserve every entry and its original four-hour position slot")
    return observed, paths, coverage, variants


def outcomes(orders, observed, variants, years):
    matched = orders.loc[orders.index.isin(observed.index)]
    yearly = {}
    for year in years:
        start = pd.Timestamp(year, 1, 1)
        before = matched.loc[matched.complete_at.lt(start)]
        actual = orders.loc[orders.signal_at.dt.year.eq(year)]
        sample = matched.loc[matched.signal_at.dt.year.eq(year)]
        held = variants[FIXED].loc[sample.index]
        frozen = aligned.exit_choice(before, variants)["rule"] or FIXED
        adaptive, receipts = aligned.monthly(matched, sample, variants)
        yearly[str(year)] = {"every_published_four_hour_result": observed_target(actual.net_pct), "complete_minute_paths": len(sample),
                             "fixed_brackets": BRACKETS.comparisons(sample, variants),
                             "frozen_before_year": {"rule": frozen, "earlier_matched_trades": len(before),
                                                    "comparison": BRACKETS.evidence(held, variants[frozen].loc[sample.index])},
                             "learned_monthly": {"comparison": BRACKETS.evidence(held, adaptive), "receipts": receipts}}
    return yearly


def restored_only_overlay(books, variants, years):
    complete = variants[FIXED].index
    source = books["restored_fixed_55_and_wick"].loc[lambda rows: rows.index.isin(complete)]
    target = books["expanded_weekly_regime_evidence"].loc[lambda rows: rows.index.isin(complete)]
    settled = {}
    for year in years:
        test = target.loc[target.signal_at.dt.year.eq(year)]
        new = test.loc[~test[overlap.ORIGINAL]]
        picked, audit = aligned.monthly(source, new, variants)
        unchanged = variants[FIXED].loc[test.index]
        result = pd.concat([unchanged.loc[unchanged[overlap.ORIGINAL]], picked]).loc[test.index]
        settled[str(year)] = {"restored_trades": len(new), "rules_from_earlier_restored_fixed_55_and_wick": audit,
                              "comparison": BRACKETS.evidence(unchanged, result)}
    return settled


def restored_trade_receipts(books, paths, variants):
    tracked = books["restored_weekly_regime_evidence"]
    records = []
    for key, order in tracked.iterrows():
        if key not in paths:
            records.append({"ticker": order.ticker, "signal_at_kst": order.signal_at.isoformat(), "complete_minute_path": False})
            continue
        bars, _ = paths[key]
        side = 1 if order.verdict == "LONG" else -1
        favorable, adverse = (bars[:, 1], bars[:, 2]) if side > 0 else (bars[:, 2], bars[:, 1])
        policies = {name: {"net_pct": float(rows.loc[key, "net_pct"]), "exit_minute": int(rows.loc[key, "exit_minute"]),
                           "reason": rows.loc[key, "exit_reason"]} for name, rows in variants.items()}
        records.append({"ticker": order.ticker, "direction": order.verdict, "regime": order.market_regime,
                        "signal_at_kst": order.signal_at.isoformat(), "complete_minute_path": True,
                        "probability_pct": 100 * order.probability,
                        "maximum_favorable_net_pct": float(STOP.net_at_price(bars[0, 0], favorable, side).max()),
                        "maximum_adverse_net_pct": float(STOP.net_at_price(bars[0, 0], adverse, side).min()), "policies": policies})
    return records


def main(proposal_cache, baseline_cache, expanded_cache):
    hashes, books = entry_books(proposal_cache, baseline_cache, expanded_cache)
    observed, paths, coverage, variants = simulate(books)
    years = sorted(books["expanded_fixed_55_and_wick"].signal_at.dt.year.unique())
    results = {name: outcomes(book, observed, variants, years) for name, book in books.items()}
    overlay = restored_only_overlay(books, variants, years)
    for name, result in results.items():
        recent = result[str(years[-1])]
        print(name, "paths", recent["complete_minute_paths"], "static",
              {key: (v["wins"], round(v["sum_net_pct"], 2)) for key, v in recent["fixed_brackets"].items()},
              "before-year rule", recent["frozen_before_year"]["rule"], flush=True)
    write_json(OUTPUT, {"references": hashes, "results": results, "restored_protective_exit_only": overlay,
                        "restored_weekly_trade_paths": restored_trade_receipts(books, paths, variants),
                        "quote_coverage": coverage, "complete_paths": len(paths), "entry_delay_minutes": plan.TWO.cohort.PRIMARY_DELAY,
                        "hold_minutes": plan.TWO.movement.minute.HOLD_MINUTES, "fee_per_side": STOP.FEE, "slippage_per_side": STOP.SLIP,
                        "exit_policies": {**POLICIES, LOCK: {"initial_stop_net_pct": aligned.LOCK_INITIAL_STOP,
                                                            "lock_after_traded_close_at_net_pct": aligned.LOCK_TRIGGER_NET}},
                        "protocol": ("Keep every booked entry and its four-hour capital reservation. Compare protective exits at net triggers "
                                     "after the same fees and slippage, with stop priority when both barriers are reached in the same minute "
                                     "and an adverse gap filled at the worse traded open. Compare only common complete minute paths, while "
                                     "reporting the full four-hour baseline separately. Treat the fixed grid as descriptive. Choose the yearly "
                                     "frozen and monthly regime-direction exits from earlier completed slots only. The separate restored-only "
                                     "overlay fits on prior restored fixed-cut trades and leaves the original weekly exits at four hours.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
