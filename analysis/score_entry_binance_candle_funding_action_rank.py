"""Compare eligible instruments and sides at the same four-hour funding clocks."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_funding_downside as downside
import score_entry_binance_candle_funding_local_risk as archived
import score_entry_binance_candle_funding_paper_plan as plan
import score_entry_binance_candle_funding_refresh_timing as timing
from score_entry_net_policy_audit import TARGET, observed_target
from simulation_review import write_json


TWO = plan.TWO
KEY = TWO.KEY
BOOK = plan.pair.EXECUTION.DISJOINT
OUTPUT = plan.blend.OUTPUT.with_name("score_entry_binance_candle_funding_action_rank.json")


def funded_actions(proposals):
    actions = []
    for invert in (False, True):
        native = plan.pair.apply_direction(proposals, pd.Series(invert, index=proposals.index))
        native = native.loc[native.probability.ge(TARGET)].copy()
        native["net_pct"] = native.long_return.where(native.verdict.eq("LONG"), native.short_return)
        actions.append(downside.reprice(plan.combined.guards.add_wick(native)))
    offered = pd.concat(actions, ignore_index=True)
    duplicates = [*KEY, "contract", "verdict"]
    return offered.sort_values("probability", ascending=False, kind="stable").drop_duplicates(duplicates)


def best(rows, field):
    order = list(dict.fromkeys([field, "probability", "ticker", "verdict"]))
    ranked = rows.sort_values(order, ascending=[name in ("ticker", "verdict") for name in order], kind="stable")
    return ranked.drop_duplicates(KEY).set_index(KEY, drop=False).rename_axis(["clock_key", "regime_key"]).sort_index()


def weekly_eligible(ledger, actions):
    by_week = actions.signal_at.dt.to_period("W-SUN").dt.start_time
    accepted = []
    for start, rows in actions.groupby(by_week, sort=True):
        history = ledger.loc[ledger.complete_at.lt(start) & ledger.signal_at.ge(start - pd.DateOffset(months=12))]
        chosen, _ = plan.pooled.forecast_month(history, rows)
        accepted.append(chosen)
    return pd.concat(accepted) if accepted else actions.iloc[:0]


def compare(proposals, forecast_ledger, weekly_reference, year):
    future = forecast_ledger.loc[forecast_ledger.signal_at.ge(pd.Timestamp(year, 1, 1))]
    legacy = plan.blend.direction.action(proposals)
    columns = ["ticker", "verdict", "probability", "net_pct"]
    pd.testing.assert_frame_equal(legacy[columns], future[columns], rtol=0., atol=1e-12)
    at_floor = legacy.loc[legacy.probability.ge(TARGET)]
    weekly = downside.weekly_choices(at_floor, weekly_reference)
    expected_fills = weekly_reference["policies"]["week_monday"]["one_position"]
    if plan.pair.policy_summary(weekly)["one_position"] != expected_fills:
        raise ValueError(f"{year}: the published weekly control could not be reproduced")
    base = BOOK(weekly)
    actions = funded_actions(proposals)
    pd.testing.assert_frame_equal(best(actions, "probability")[columns], at_floor[columns], rtol=0., atol=1e-12)
    approved = weekly_eligible(forecast_ledger, actions)
    base_times = pd.MultiIndex.from_frame(approved[KEY])
    same_clock = approved.loc[base_times.isin(base.index)]
    reference_actions = base[[*KEY, "contract", "verdict"]]
    approved_ids = pd.MultiIndex.from_frame(approved[[*KEY, "contract", "verdict"]])
    if not pd.MultiIndex.from_frame(reference_actions).isin(approved_ids).all():
        raise ValueError(f"{year}: an original weekly fill failed its own eligibility rule")
    reports = {}
    policies = {"published_weekly": base, "same_clocks_expected_net": best(same_clock, "expected_net"),
                "same_clocks_loss_adjusted_net": best(same_clock, "loss_adjusted_net"),
                "all_eligible_probability": BOOK(best(approved, "probability")),
                "all_eligible_expected_net": BOOK(best(approved, "expected_net")),
                "all_eligible_loss_adjusted_net": BOOK(best(approved, "loss_adjusted_net"))}
    for name, chosen in policies.items():
        if name.startswith("same_clocks_") and not chosen.index.equals(base.index):
            raise ValueError(f"{year}: the fixed-clock comparison changed its entry times")
        common = chosen.index.intersection(base.index)
        replaced = (chosen.loc[common, "contract"].ne(base.loc[common, "contract"])
                    | chosen.loc[common, "verdict"].ne(base.loc[common, "verdict"]))
        changed = common[replaced]
        reports[name] = {**plan.pair.policy_summary(chosen), "losses_at_least_five_pct": int(chosen.net_pct.le(-5).sum()),
                         "net_delta_vs_published_pct": float(chosen.net_pct.sum()-base.net_pct.sum()),
                         "changed_actions_on_shared_clocks": len(changed),
                         "net_delta_from_changed_actions_pct": float((chosen.loc[changed, "net_pct"]-base.loc[changed, "net_pct"]).sum()),
                         "added_clocks": observed_target(chosen.loc[~chosen.index.isin(base.index), "net_pct"]),
                         "removed_clocks": observed_target(base.loc[~base.index.isin(chosen.index), "net_pct"])}
    return {"forecasts": len(future), "distinct_actions_above_55": len(actions),
            "multiple_actions_above_55_on_one_clock": int(actions.groupby(KEY).size().gt(1).sum()),
            "multiple_weekly_eligible_actions_on_one_clock": int(approved.groupby(KEY).size().gt(1).sum()),
            "policies": reports}


def rebuild(cache, reports):
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    preceding, forecasts = None, {}
    for builder, options, years in sources:
        ticker, clocks = plan.archived_panel(builder, cache, **options)
        for year in years:
            latest = pd.Timestamp(reports[str(year)]["latest_signal_kst"])
            mixed, preceding = archived.full_score_history(ticker, clocks, year, latest, preceding)
            forecasts[year] = mixed.loc[mixed.signal_at.ge(pd.Timestamp(year, 1, 1))]
            print(year, "all recorded funding proposals", len(forecasts[year]), flush=True)
    return forecasts


def main(funding_cache, baseline_cache, action_cache):
    report = plan.blend.OUTPUT.read_bytes()
    source_sha = sha256(report).hexdigest()
    baseline = joblib.load(baseline_cache)
    reference = json.loads(timing.OUTPUT.read_text(encoding="utf-8"))
    if baseline["source_sha256"] != source_sha or reference["reference_sha256"] != source_sha:
        raise ValueError("The funding archive and its weekly policies need identical forecast evidence")
    stored = joblib.load(action_cache) if action_cache.is_file() else None
    proposals = stored["proposals"] if stored and stored["source_sha256"] == source_sha else rebuild(funding_cache, json.loads(report)["results"])
    results = {}
    for year, scored in sorted(proposals.items()):
        result = compare(scored, baseline["forecasts"][year], reference["results"][str(year)], year)
        results[str(year)] = result
        print(year, "multiple approved", result["multiple_weekly_eligible_actions_on_one_clock"],
              {name: (p["one_position"]["n"], p["one_position"]["wins"], round(p["one_position"]["sum_net_pct"], 2))
               for name, p in result["policies"].items()}, flush=True)
    if not stored or stored["source_sha256"] != source_sha:
        action_cache.parent.mkdir(parents=True, exist_ok=True)
        scratch = action_cache.with_name(f".{action_cache.name}.{os.getpid()}.tmp")
        try:
            joblib.dump({"source_sha256": source_sha, "proposals": proposals}, scratch, compress=3)
            scratch.replace(action_cache)
        finally:
            scratch.unlink(missing_ok=True)
    write_json(OUTPUT, {"reference_sha256": source_sha, "minimum_probability": TARGET, "results": results,
                        "fee_per_side": plan.funding.ARCHIVE.FEE, "slippage_per_side": plan.funding.ARCHIVE.SLIP,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Score both directions on both origin instruments with the original funding models. "
                                     "Evaluate only actions above the common probability floor and deduplicate identical executable "
                                     "instrument directions by highest probability. Each offered action must qualify under its own "
                                     "regime and direction weekly rules based only on earlier completed outcomes. Compare payouts at "
                                     "the unchanged weekly entry clocks and after letting any eligible action compete across the "
                                     "calendar. All variants use the same five-minute entry, cost and four-hour position limit.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funding-cache", type=Path, default=plan.funding.CACHE)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--action-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.funding_cache, args.baseline_cache, args.action_cache)
