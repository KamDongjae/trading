"""Replay weekly regime and direction threshold updates on the 2026 archive."""
import argparse

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
import score_entry_binance_hourly_2026 as holdout
import score_entry_binance_hourly_transfer as transfer
from score_entry_binance_hourly_shadow import BUNDLE
from score_entry_net_policy_audit import TARGET, observed_target
from simulation_review import write_json

OUTPUT = archive.ROOT / "results/score_entry_binance_hourly_weekly_cuts.json"
MODES = {"expanding": None, "recent_6_months": 6}
MATCH_CONTEXT = ["decision_week", "market_regime", "verdict"]


def fixed_floor_readback(policies):
    """Summarize a 55% floor without adding any risk or overlap assumptions."""
    fixed = policies["fixed_55"]["all"]
    result = {}
    for mode in MODES:
        # A floor eliminates only additions under the fallback policy and preserves its removals.
        removed = policies[f"{mode}_with_fixed_fallback"]["removed_vs_fixed_55"]
        count, wins = fixed["n"] - removed["n"], fixed["wins"] - removed["wins"]
        net = fixed["sum_net_pct"] - removed["sum_net_pct"]
        result[mode] = {"n": count, "wins": wins, "win_pct": 100 * wins / count if count else None,
                        "sum_net_pct": net, "removed_from_fixed_55": removed}
    return result


def compare(rows, chosen, reference):
    rivals = []
    for key, sample in chosen.groupby(MATCH_CONTEXT):
        week, regime, direction = key
        peers = rows.loc[rows.decision_week.eq(week) & rows.market_regime.eq(regime) & rows.verdict.eq(direction)]
        rivals.append(peers.sort_values(["edge", "timestamp", "ticker"], ascending=[False, True, True]).head(len(sample)))
    edge = pd.concat(rivals) if rivals else rows.iloc[:0]
    assert len(edge) == len(chosen)
    return {**archive.summary(chosen), "old_edge_at_same_week_state_side_count": observed_target(edge.net_pct),
            "nonoverlapping_4h": archive.summary(holdout.disjoint(chosen)),
            "added_vs_fixed_55": observed_target(chosen.loc[~chosen.index.isin(reference.index), "net_pct"]),
            "removed_vs_fixed_55": observed_target(reference.loc[~reference.index.isin(chosen.index), "net_pct"])}


def weekly_policies(history, next_year):
    test = next_year.assign(decision_week=next_year.timestamp.dt.to_period("W-SUN").dt.start_time).reset_index(drop=True)
    pool = pd.concat([history, test], ignore_index=True)
    fixed = test.loc[test.probability.ge(TARGET)]
    policies = {"fixed_55": compare(test, fixed, fixed)}
    audits = {}
    for mode, months in MODES.items():
        cut_by_event = pd.Series(index=test.index, dtype=float)
        decisions = []
        for begin, current in test.groupby("decision_week", sort=True):
            known = pool.loc[pool.complete_at.lt(begin)]
            if months is not None:
                known = known.loc[known.timestamp.ge(begin - pd.DateOffset(months=months))]
            assert known.timestamp.lt(begin).all()
            cuts = holdout.refreshed_cuts(known)
            levels = [cuts[side][state]["cut"] for side, state in zip(current.verdict, current.market_regime)]
            cut_by_event.loc[current.index] = pd.Series(levels, index=current.index, dtype=float)
            decisions.append({"week_start_kst": begin.isoformat(), "scored_candidates": len(current),
                              "known_settled": len(known), "latest_known_kst": known.complete_at.max().isoformat() if len(known) else None,
                              "cuts": cuts})
        audits[mode] = decisions
        policies[f"{mode}_evidence_only"] = compare(test, test.loc[test.probability.ge(cut_by_event)], fixed)
        policies[f"{mode}_with_fixed_fallback"] = compare(test, test.loc[test.probability.ge(cut_by_event.fillna(TARGET))], fixed)
    return {"evaluated_signals": len(test), "policies": policies, "weekly_decisions": audits,
            "floor_55_simulated_all_signals": fixed_floor_readback(policies)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    bundle = joblib.load(BUNDLE)
    coverage = {}
    ledger = {}
    with threadpool_limits(limits=4):
        for year in (2024, 2025, 2026):
            panel = archive.archive_panel(year, forecast_path=holdout.FORECAST_2026 if year == 2026 else None)
            orders, coverage[year] = archive.year_events(year, panel=panel)
            assert bundle["latest_calibration_outcome"] < orders.timestamp.min()
            ledger[year] = transfer.apply_calibration(archive.predict(orders, bundle["models"]), bundle["log_odds_shift"])
            coverage[year]["last_forecast_bar_kst"] = panel[0].ts.max().isoformat()
            print(year, coverage[year]["settled_by_direction"], flush=True)
            del panel
        prior = pd.concat([ledger[2024], ledger[2025]], ignore_index=True)
        results = weekly_policies(prior, ledger[2026])
    write_json(OUTPUT, {
        "stage": "archive_research_only", "archive_score_revision": bundle["revision"], "target_win_rate": TARGET,
        "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP, "coverage": coverage,
        "protocol": "Use the frozen hourly-transfer score and the same archived strict entry edges, fills, and costs as the 2026 evaluation. At each Monday 00:00 KST, fit cuts by state and direction using only outcomes fully settled before that timestamp from 2024 forward or the prior six months. Require at least twelve time-disjoint observations, and 55 percent with positive net both in the full accepted sample and in the single-slot sample. Removing each prior accepted month must also leave 55 percent and positive net. Sparse states may use qualified same-direction evidence except when the local results contradict it. Report evidence-only admission and fallback to the fixed 55 percent cutoff when evidence is unavailable. Freeze the week's settings for its complete test window. No live settings were updated.",
        **results,
    })
    for name, p in results["policies"].items():
        print(name, p["all"], p["nonoverlapping_4h"]["all"], flush=True)


if __name__ == "__main__":
    main()
