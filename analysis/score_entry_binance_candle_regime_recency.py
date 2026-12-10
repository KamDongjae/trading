"""Compare monthly scoring rules with two chronological recency checks."""
import argparse

import numpy as np
import pandas as pd

import score_entry_binance_candle_regime_forward as base
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


OUTPUT = base.OUTPUT.with_name("score_entry_binance_candle_regime_recency.json")
HALF_LIFE_DAYS = 90
RECENT_MONTHS = 2


def weighted_result(rows, month):
    age = (month - rows.settled_at).dt.total_seconds() / 86400
    if age.lt(0).any():
        raise ValueError("A recency rule cannot use outcomes settled after its decision time")
    weights = np.exp2(-age / HALF_LIFE_DAYS)
    return float(np.average(rows.net_pct, weights=weights)), float(np.average(rows.net_pct.gt(0), weights=weights))


def recency_weighted(history, month):
    reference = base.learn_cell(history)
    if reference["rule"] is None:
        return reference
    fields = {base.INCUMBENT: base.CUTS, base.DIRECT: base.CUTS, base.DOWNSIDE: history[base.DOWNSIDE].quantile(base.loss.QUANTILES).unique()}
    viable = []
    for field, cuts in fields.items():
        for cut in cuts:
            criterion = base.trial(history, field, cut)
            if criterion is None:
                continue
            candidates = history.loc[history[field].ge(cut)]
            results = [weighted_result(candidates.loc[candidates.block_start.ne(m)], month) for m in candidates.block_start.unique()]
            worst_net = min(net for net, _ in results)
            worst_win = min(win for _, win in results)
            if worst_net > 0 and worst_win >= base.TARGET:
                viable.append({**criterion, "worst_weighted_omission_mean_pct": worst_net, "worst_weighted_omission_win_pct": 100 * worst_win})
    selected = max(viable, key=lambda item: (item["worst_weighted_omission_mean_pct"], item["calibration"]["n"]), default=None)
    return {**reference, "status": "paper_candidate" if selected else "recent_weighting_failed", "rule": selected}


def recent_validation(history, month):
    boundary = month - pd.DateOffset(months=RECENT_MONTHS)
    training = history.loc[history.settled_at.lt(boundary)]
    out_of_sample = history.loc[history.signal_at.ge(boundary)]
    candidate = base.learn_cell(training)
    selected = candidate["rule"]
    result = {**candidate, "validation_since_kst": boundary.isoformat(), "recent_scored_clocks": len(out_of_sample)}
    if selected is None:
        return result
    trades = out_of_sample.loc[out_of_sample[selected["field"]].ge(selected["cut"])]
    recent = base.loss.outcome(trades)
    enough = len(trades) >= base.MIN_CALIBRATION and trades.block_start.nunique() >= RECENT_MONTHS
    passed = enough and target_hit(trades.net_pct)
    status = "paper_candidate" if passed else "recent_validation_failed" if enough else "collecting_recent_validation"
    return {**result, "status": status, "rule": selected if passed else None, "nominated_rule": selected, "recent_validation": recent}


def track(scored, future, chooser):
    snapshots = []
    for month in sorted(future.block_start.unique()):
        earlier = scored.loc[scored.settled_at.lt(month) & scored.signal_at.ge(month - pd.DateOffset(months=base.LOOKBACK_MONTHS))]
        choices = {f"{state}/{side}": chooser(earlier.loc[earlier.market_regime.eq(state) & earlier.verdict.eq(side)], month)
                   for state, side in base.CELLS}
        snapshots.append({"month_start_kst": month.isoformat(), "registered_at_kst": month.isoformat(),
                          "latest_outcome_kst": earlier.settled_at.max().isoformat() if len(earlier) else None, "criteria": choices})
    _, admitted = base.prospective(future, snapshots)
    return {"outcome": base.loss.report(admitted), "calendar": snapshots,
            "forward_validation_by_regime_and_side": base.validation_evidence(admitted, snapshots)}


def main():
    import score_entry_binance_candle_movement_forward as paper
    import score_entry_binance_candle_score_forward as score

    parent = paper.freeze()
    plan = score.load(parent)
    if plan is None:
        raise ValueError("The fixed-direction score plan must be registered before the recency replay")
    scored, fingerprint, sources = base.historical_scores(parent, plan)
    future = scored.loc[scored.signal_at.ge(base.loss.limits.END)]
    alternatives = {"normal_monthly": lambda rows, _: base.learn_cell(rows),
                    "recency_weighted_profit": recency_weighted, "recent_two_month_validation": recent_validation}
    results = {name: track(scored, future, chooser) for name, chooser in alternatives.items()}
    write_json(OUTPUT, {"stage": "retrospective_monthly_regime_recency_tests", "score_revision": plan["metadata"]["revision"],
                        "clock_book_fingerprint": fingerprint, "quote_coverage": sources, "results": results,
                        "half_life_days": HALF_LIFE_DAYS, "recent_validation_months": RECENT_MONTHS,
                        "protocol": ("Compare the existing monthly criteria with profit maximization weighted by outcome age "
                                     "and a separate chronological validation slice. Weighted candidates must still pass the original "
                                     "checks; optimize the worst weighted average return after leaving out a signal month. The "
                                     "validation method nominates a single rule without any of the last two months' outcomes and "
                                     "accepts it only on at least twelve settled trades across both validation months with at least "
                                     "55 percent wins and positive net. This validation window cannot change the nominated threshold. "
                                     "All scores, order direction, fees and execution times stay fixed. The 2026 replay compares "
                                     "historical methods and is not fresh prospective evidence.")})
    for name, result in results.items():
        metric = result["outcome"]["one_position"]
        print(name, metric["n"], metric["wins"], round(metric["sum_net_pct"], 2), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
