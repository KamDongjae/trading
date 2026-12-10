"""Cross-check aligned Binance win scores and wick guards with a fixed 55% floor."""
import argparse

import pandas as pd

import score_entry_binance_candle_expanded_training as expanded
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_combined_guards.json")
TWO = pair.two
FLOORS = (TARGET, .60, .65)


def add_wick(choices):
    adverse = choices.long_wick_to_atr.where(choices.verdict.eq("LONG"), choices.short_wick_to_atr)
    return choices.assign(adverse_wick_to_atr=adverse)


def wick_rule(history):
    return ranges.rule(pair.EXECUTION.DISJOINT(history), "wick_ceiling", .80, TARGET)


def independently_validate(history, wick):
    base = history.loc[history.probability.ge(TARGET)]
    plans = []
    for name, rows in (("fixed_55", base), ("wick_capped_55", ranges.apply(history, wick))):
        if len(rows) < MIN_CALIBRATION or rows.block_start.nunique() < 3 or not target_hit(rows.net_pct):
            continue
        summary = pair.EXECUTION.report_sample(rows)
        if not summary["holdout_55_profit_and_omissions"]:
            continue
        worst = min(v["one_position"]["sum_net_pct"] for v in summary["omit_signal_month"].values())
        plans.append({"policy": name, "win_floor": TARGET, "wick_rule": wick if name == "wick_capped_55" else None,
                      "calibration_trades": summary["one_position"]["n"], "worst_omission_net_pct": worst})
    return max(plans, key=lambda x: (x["worst_omission_net_pct"], x["calibration_trades"]), default=None)


def monthly_wick_policy(ledger, future):
    picks, audit = [], []
    for month, offered in future.groupby("block_start", sort=True):
        history = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - pd.DateOffset(months=12))]
        supported = {}
        for (state, side), cell in offered.groupby(["market_regime", "verdict"]):
            known = history.loc[history.market_regime.eq(state) & history.verdict.eq(side)]
            if len(known) < MIN_CALIBRATION:
                continue
            plan = independently_validate(known, wick_rule(known))
            if plan is None:
                continue
            supported[f"{state}/{side}"] = plan
            eligible = ranges.apply(cell, plan["wick_rule"]) if plan["wick_rule"] is not None else cell.loc[cell.probability.ge(TARGET)]
            picks.append(eligible)
        audit.append({"month_kst": month.isoformat(), "last_settled_kst": history.complete_at.max().isoformat() if len(history) else None,
                      "rules": supported})
    return (pd.concat(picks) if picks else future.iloc[:0]), audit


def compare(ticker, clocks, year):
    start = pd.Timestamp(year, 1, 1)
    prev_year, july, end = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6), start + pd.DateOffset(years=1)
    results, output = {}, {}
    for model in ("existing", "aligned_strength"):
        history, prior_meta, _ = strength.score_period(ticker, clocks, prev_year, july, start, model)
        future, meta, _ = strength.score_period(ticker, clocks, prev_year, start, end, model)
        prior = add_wick(history.loc[history.complete_at.lt(start)])
        future = add_wick(future)
        output[model] = future
        guard = wick_rule(prior)
        cases = {"fixed_55": future.loc[future.probability.ge(TARGET)], "fixed_55_and_wick": ranges.apply(future, guard)}
        if model == "aligned_strength":
            ledger = pd.concat([prior, future])
            cases["monthly_legacy"], old = expanded.roll_regime_filters(ledger, future)
            cases["monthly_probability_55_plus"], with_floor = expanded.roll_regime_filters(ledger, future, FLOORS)
            cases["monthly_certified_wick_55_plus"], wick_audit = monthly_wick_policy(ledger, future)
        if any(rows.probability.lt(TARGET).any() for name, rows in cases.items() if name != "monthly_legacy"):
            raise ValueError("The tested strategy admitted a forecast below 55%")
        results[model] = {"fit": {"prior_h2": prior_meta, "previous_year": meta}, "frozen_wick_rule": guard,
                          "policies": {name: {**pair.policy_summary(rows), "risk": ranges.outcome(pair.EXECUTION.DISJOINT(rows))}
                                       for name, rows in cases.items()}}
    base = output["existing"]
    aligned = output["aligned_strength"]
    if not base.index.equals(aligned.index):
        raise ValueError("Both models must predict the same quoted opportunity clocks")
    matched = pair.EXECUTION.DISJOINT(aligned)
    matched_guard = results["aligned_strength"]["frozen_wick_rule"]
    return {"latest_signal_kst": base.signal_at.max().isoformat(), "clocks": len(base),
            "slots": len(matched), "models": results,
            "same_count_wick_vs_probability": ranges.same_count(matched, ranges.apply(matched, matched_guard)),
            "adaptive_audit": {"legacy": old, "probability_55_plus": with_floor, "certified_wick_55_plus": wick_audit}}


def main():
    parameters = ((TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
                  (TWO.modern_clocks, {}, (2026,)))
    results, coverage = {}, {}
    for build, options, years in parameters:
        candidates, _ = build(**options)
        quoted, coverage[build.__name__] = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clocks = pair.pair_features(quoted)
        for year in years:
            report = results[str(year)] = compare(ticker, clocks, year)
            print(year, {model: {name: (policy["risk"]["n"], policy["risk"]["wins"], round(policy["risk"]["sum_net_pct"], 2))
                                 for name, policy in info["policies"].items()} for model, info in report["models"].items()}, flush=True)
    write_json(OUTPUT, {"stage": "strength_alignment_wick_ablation_and_55_floor", "results": results, "source_coverage": coverage,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "protocol": ("Compare each frozen prior-year score with and without the adverse wick guard. The yearly guard is "
                                     "the 80th percentile of the selected direction's first-four-minute adverse wick divided by hourly ATR "
                                     "on already settled second-half forecasts. The monthly 55%+ picker can raise the probability floor or "
                                     "require confirmation of opportunity, and the wick picker can choose the fixed 55% policy or add the "
                                     "same percentile wick guard by regime and side. Both use only trailing, settled results. The same-count "
                                     "wick comparison allocates fixed slots and uses retrospective month/regime/side quotas.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
