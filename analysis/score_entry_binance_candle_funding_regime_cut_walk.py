"""Compare weekly and monthly regime-specific cuts on the frozen funding scores."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_funding_paper_plan as plan
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


OUTPUT = plan.blend.OUTPUT.with_name("score_entry_binance_candle_funding_regime_cut_walk.json")
FLOORS = (TARGET, .575, .60, .625, .65)
EXECUTION = plan.pair.EXECUTION
LOOKBACK = pd.DateOffset(months=12)


def threshold_evidence(history):
    eligible = EXECUTION.DISJOINT(history.loc[history.probability.ge(TARGET)])
    support = {"eligible_history_slots": len(eligible), "months_in_history": int(eligible.block_start.nunique())}
    if len(eligible) < MIN_CALIBRATION:
        return {**support, "rule": None}
    wick = plan.combined.guards.wick_rule(history)
    choices = []
    for floor in FLOORS:
        filtered = history.loc[history.probability.ge(floor)]
        if len(filtered) < MIN_CALIBRATION:
            break
        approved = plan.combined.guards.independently_validate(filtered, wick)
        if approved is not None:
            choices.append({**approved, "win_floor": floor})
    rule = max(choices, key=lambda item: (item["worst_omission_net_pct"], item["calibration_trades"], -item["win_floor"]), default=None)
    return {**support, "rule": rule}


def forecast(history, offered):
    portfolio = threshold_evidence(history)
    directions = {side: threshold_evidence(history.loc[history.verdict.eq(side)]) for side in offered.verdict.unique()}
    entries, decisions = [], {}
    for (regime, side), batch in offered.groupby(["market_regime", "verdict"]):
        local = threshold_evidence(history.loc[history.market_regime.eq(regime) & history.verdict.eq(side)])
        scope, rule = plan.pooled.choose_evidence(local, directions[side], portfolio)
        decisions[f"{regime}/{side}"] = {"source": scope, "rule": rule, "local_slots": local["eligible_history_slots"],
                                         "direction_slots": directions[side]["eligible_history_slots"],
                                         "portfolio_slots": portfolio["eligible_history_slots"]}
        if rule is not None:
            eligible = batch.loc[batch.probability.ge(rule["win_floor"])]
            if rule["wick_rule"] is not None:
                eligible = plan.ranges.apply(eligible, rule["wick_rule"])
            entries.append(eligible.assign(adaptive_floor=rule["win_floor"]))
    return (pd.concat(entries) if entries else offered.iloc[:0].assign(adaptive_floor=float("nan"))), decisions


def walk(ledger, future, period, published=None):
    entries, fixed_entries, constrained, records = [], [], [], []
    by_period = future.signal_at.dt.to_period(period).dt.start_time
    for start, offered in future.groupby(by_period, sort=True):
        history = ledger.loc[ledger.complete_at.lt(start) & ledger.signal_at.ge(start - LOOKBACK)]
        revised, decisions = forecast(history, offered)
        entries.append(revised)
        if published is None:
            original, _ = plan.pooled.forecast_month(history, offered)
        else:
            original = published.loc[published.index.isin(offered.index)]
        fixed_entries.append(original)
        floors = {key: row["rule"]["win_floor"] for key, row in decisions.items() if row["rule"] is not None}
        context = original.market_regime + "/" + original.verdict
        required = context.map(floors).fillna(TARGET)
        constrained.append(original.assign(adaptive_floor=required).loc[original.probability.ge(required)])
        records.append({"boundary_kst": start.isoformat(), "known_outcomes": len(history),
                        "latest_settlement_kst": history.complete_at.max().isoformat() if len(history) else None,
                        "decisions": decisions})
    return pd.concat(entries), pd.concat(fixed_entries), pd.concat(constrained), records


def compare(ledger, reference, year):
    start = pd.Timestamp(year, 1, 1)
    future = ledger.loc[ledger.signal_at.ge(start)]
    if len(future) != reference["clocks"] or future.signal_at.max().isoformat() != reference["latest_signal_kst"]:
        raise ValueError(f"{year}: the probability-cut study has a different base forecast clock book")
    published, _ = plan.pooled.pooled_monthly(ledger, future)
    fixed = plan.ranges.apply(future, reference["frozen_wick"])
    for label, rows in (("monthly_regime_evidence", published), ("fixed_55_and_wick", fixed)):
        expected = reference["models"]["monthly_regime_blend"]["policies"][label]["one_position"]
        if plan.pair.policy_summary(rows)["one_position"] != expected:
            raise ValueError(f"{year}: the published {label} baseline did not reproduce")
    new_monthly, _, tighten, monthly_receipts = walk(ledger, future, "M", published=published)
    new_weekly, weekly_base, _, weekly_receipts = walk(ledger, future, "W-SUN")
    policies = {"fixed_55_and_wick": fixed, "published_monthly": published, "monthly_higher_cuts": new_monthly,
                "published_monthly_with_higher_cut": tighten, "weekly_55": weekly_base, "weekly_higher_cuts": new_weekly}
    if any(rows.probability.lt(TARGET).any() for rows in policies.values()):
        raise ValueError("A rolling threshold bypassed the original 55% win floor")
    baseline = EXECUTION.DISJOINT(published)
    output = {}
    for name, rows in policies.items():
        fills = EXECUTION.DISJOINT(rows)
        result = plan.pair.policy_summary(rows)
        output[name] = {**result, "net_delta_vs_published_monthly_pct": float(fills.net_pct.sum() - baseline.net_pct.sum()),
                        "new_fills_vs_published_monthly": observed_target(fills.loc[~fills.index.isin(baseline.index), "net_pct"]),
                        "removed_published_fills": observed_target(baseline.loc[~baseline.index.isin(fills.index), "net_pct"]),
                        "adopted_floors": {str(key): int(count) for key, count in fills.adaptive_floor.value_counts().items()}
                        if "adaptive_floor" in fills else {}}
    return {"clocks": len(future), "latest_signal_kst": future.signal_at.max().isoformat(), "policies": output,
            "monthly_audit": monthly_receipts, "weekly_audit": weekly_receipts}


def main(cache):
    archive = plan.blend.OUTPUT.read_bytes()
    source_sha = sha256(archive).hexdigest()
    reference = json.loads(archive)["results"]
    saved = joblib.load(cache)
    if saved["source_sha256"] != source_sha:
        raise ValueError("Use the forecast cache verified against the published funding blend archive")
    results = {}
    for year, scored in sorted(saved["forecasts"].items()):
        result = compare(scored, reference[str(year)], year)
        results[str(year)] = result
        print(year, {name: (policy["one_position"]["n"], policy["one_position"]["wins"],
                            round(policy["one_position"]["sum_net_pct"], 2), policy["adopted_floors"])
                     for name, policy in result["policies"].items()}, flush=True)
    write_json(OUTPUT, {"reference_sha256": source_sha, "results": results, "allowed_floors": FLOORS,
                        "fee_per_side": plan.funding.ARCHIVE.FEE, "slippage_per_side": plan.funding.ARCHIVE.SLIP,
                        "entry_delay_minutes": plan.TWO.cohort.PRIMARY_DELAY, "hold_minutes": plan.TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Reproduce the published fixed and monthly strategies on the same held-out scores. Fit at "
                                     "each KST month or Monday boundary using only earlier outcomes from the previous 12 months. "
                                     "Reuse the existing minimum samples, leave-one-month-out 55% and profitability tests, wick "
                                     "rule and fallback order. Choose the highest worst omission profit, then sample count, then "
                                     "lowest probability threshold. The tightening arm only applies extra cuts to existing "
                                     "monthly admissions. All policies use a single four-hour position and the same costs.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    main(parser.parse_args().baseline_cache)
