"""Verify direction changes based on both sides' funded win and severe-loss forecasts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

import binance_public_hourly_backfill as backfill
import score_entry_binance_candle_funded_crash_volatility_transfer as crash
import score_entry_binance_candle_funded_frozen_payoff_transfer as transfer
import score_entry_binance_candle_funded_liquidity_loss_score as losses
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, COSTS = losses.AUDIT, losses.COSTS
OUT = losses.OUT.with_stem("score_entry_binance_candle_funded_direction_loss_switch")
CONTEXT = ("cohort", "block_start", "market_regime", "verdict")
GAPS = (.02, .05, .10)
MODE = "regime_residuals"
KEYS = ["signal_at", "contract", "cohort"]
PRIMARY = "prior_model_selected_transfer"


def read_sources():
    sources = {"liquidity_loss": losses.OUT.read_bytes(), "volatility": losses.volatility.OUT.read_bytes(),
               "payoff": transfer.payoff.OUT.read_bytes(), "transfer": transfer.OUT.read_bytes()}
    identities = {name: sha256(blob).hexdigest() for name, blob in sources.items()}
    reports = {name: json.loads(blob) for name, blob in sources.items()}
    risk, scaled, payoff, other = (reports[key] for key in ("liquidity_loss", "volatility", "payoff", "transfer"))
    settings = ("references", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
    compatible = all(all(report[k] == risk[k] for k in settings) for report in reports.values())
    linked = risk["volatility_report_sha256"] == identities["volatility"] and scaled["transfer_receipt_sha256"] == identities["transfer"]
    if not compatible or not linked or other["status"] != "settled":
        raise ValueError("The paired direction comparison requires the same time, costs and settled source archives")
    quote_fields = [*KEYS, "market_regime", "verdict", "net_pct", "long_net", "short_net"]
    fixed = pd.DataFrame(payoff["predictions"])
    payoff_long = fixed.p_long.ge(fixed.p_short)
    fixed = fixed.assign(payoff_side=np.where(payoff_long, "LONG", "SHORT"),
                         payoff_probability=fixed.p_long.where(payoff_long, fixed.p_short),
                         payoff_estimate=fixed.expected_long.where(payoff_long, fixed.expected_short))
    later = pd.DataFrame(other["settled_orders"]).rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    later = later.assign(cohort=PRIMARY, payoff_side=later.verdict, payoff_probability=later.confidence,
                         payoff_estimate=later.expected_payout)
    columns = [*quote_fields, "payoff_side", "payoff_probability", "payoff_estimate"]
    quoted = pd.concat([fixed[columns], later[columns]], ignore_index=True)
    strength = pd.DataFrame(scaled["predictions"][MODE])[[*KEYS, "p_long", "p_short", "net_pct", "verdict"]]
    tails = pd.DataFrame(risk["raw_exact_predictions"])
    rated = quoted.merge(tails, on=KEYS, suffixes=("", "_risk"), validate="one_to_one").merge(
        strength, on=KEYS, suffixes=("", "_volatility"), validate="one_to_one")
    if len(rated) != len(quoted) or len(rated) != len(strength) or len(rated) != len(tails):
        raise ValueError("Every originally priced contract must have both immutable direction forecasts")
    def actual(side):
        return rated.long_net.where(side.eq("LONG"), rated.short_net)

    if not (rated.verdict.equals(rated.verdict_risk) and rated.market_regime.equals(rated.market_regime_risk)
            and np.allclose(rated.net_pct, rated.net_pct_risk, atol=1e-10, rtol=0.)
            and np.allclose(rated.net_pct, actual(rated.verdict), atol=1e-10, rtol=0.)
            and np.allclose(rated.net_pct_volatility, actual(rated.verdict_volatility), atol=1e-10, rtol=0.)):
        raise ValueError("Both directions must reconcile independently with exact paid cashflows")
    for field in ("p_long", "p_short", "liquidity_long", "liquidity_short"):
        if not rated[field].between(0., 1.).all():
            raise ValueError("A paid position is missing a probability forecast")
    signal = pd.to_datetime(rated.signal_at, format="ISO8601")
    entry = signal + pd.Timedelta(minutes=risk["entry_delay_minutes"])
    rated = rated.rename(columns={"verdict": "original_side", "net_pct": "original_net", "probability": "original_score"})
    rated = rated.assign(signal_at=signal, timestamp=entry, complete_at=entry + pd.Timedelta(minutes=risk["hold_minutes"]),
                         block_start=signal.dt.to_period("M").dt.start_time).sort_values("timestamp", ignore_index=True)
    if rated.timestamp.shift(-1).lt(rated.complete_at).any():
        raise ValueError("The two directions share one and only one portfolio slot")
    return rated, {k: risk[k] for k in settings}, identities


def take(rows, direction, column=None):
    p = rows.p_long.where(direction.eq("LONG"), rows.p_short)
    risk = rows.liquidity_long.where(direction.eq("LONG"), rows.liquidity_short)
    raw_risk = rows.liquidity_long.where(rows.original_side.eq("LONG"), rows.liquidity_short)
    net = rows.long_net.where(direction.eq("LONG"), rows.short_net)
    return rows.assign(verdict=direction, chosen_win_probability=p, estimated_tail_risk=risk,
                       probability=p * (1. - risk) if column is None else column,
                       net_pct=net, tail_risk_improvement=raw_risk - risk)


def higher(rows, long, short):
    result = pd.Series(np.where(long.gt(short), "LONG", "SHORT"), index=rows.index)
    return result.where(long.ne(short), rows.original_side)


def portfolio(rows):
    original = take(rows, rows.original_side, rows.original_score)
    win = take(rows, higher(rows, rows.p_long, rows.p_short), rows[["p_long", "p_short"]].max(axis=1))
    lower_risk = take(rows, higher(rows, -rows.liquidity_long, -rows.liquidity_short))
    balanced = take(rows, higher(rows, rows.p_long * (1. - rows.liquidity_long), rows.p_short * (1. - rows.liquidity_short)))
    return {"original": original, "predict_win": win, "minimize_severe_loss": lower_risk, "risk_adjusted_win": balanced}


def matched(trades):
    summary = COSTS.robust(trades)
    control = AUDIT.quality(trades.assign(net_pct=trades.original_net))
    changes = trades.loc[trades.verdict.ne(trades.original_side)]
    delta = trades.net_pct - trades.original_net
    month_delta = delta.groupby(trades.block_start).sum()
    worst_winner = trades.net_pct.idxmax() if trades.net_pct.gt(0.).any() else None
    without_top = AUDIT.quality(trades.drop(worst_winner) if worst_winner is not None else trades)
    return {"actual": summary, "original_same_clocks": control, "side_changes": len(changes), "net_delta_pct": float(delta.sum()),
            "omit_month_delta_pct": {month.isoformat(): float(delta.sum() - amount) for month, amount in month_delta.items()},
            "actual_without_largest_win": without_top,
            "paired_delta_without_largest_improvement_pct": float(delta.sum() - max(0., delta.max())) if len(delta) else 0.,
            "severe_losses_avoided": control["verified"]["losses_at_least_8_pct"] -
            summary["result"]["verified"]["losses_at_least_8_pct"],
            "score_order": score_win_order(trades, "probability", CONTEXT)}


def risk_switch(rows, cutoff):
    changed = rows.verdict.ne(rows.original_side) & rows.tail_risk_improvement.ge(cutoff)
    return rows.loc[changed]


def after_payoff_gate(rows):
    admitted = rows.loc[rows.payoff_probability.ge(transfer.FLOOR) & rows.payoff_estimate.gt(0.)]
    prior = take(admitted, admitted.payoff_side, admitted.payoff_probability)
    adjusted = admitted.assign(original_side=prior.verdict, original_net=prior.net_pct)
    return {"original_payoff_direction": AUDIT.quality(prior), "risk_adjusted_direction": matched(adjusted)}


def best_switch(earlier):
    accepted = []
    for cutoff in GAPS:
        sample = risk_switch(earlier, cutoff)
        if len(sample) < MIN_CALIBRATION:
            break
        test = matched(sample)
        increment = sample.net_pct - sample.original_net
        strongest = (increment.sum() - increment.max()) if len(increment) else 0.
        if (test["actual"]["passed_55_and_profit"] and test["severe_losses_avoided"] >= 0 and strongest > 0
                and min(test["omit_month_delta_pct"].values()) > 0):
            accepted.append({"min_risk_improvement": cutoff, "trades": len(sample),
                             "min_paired_profit_after_omitting_month_pct": min(test["omit_month_delta_pct"].values())})
    return max(accepted, default=None, key=lambda item: (item["min_paired_profit_after_omitting_month_pct"], item["trades"]))


def certified_switches(rows, future, *, frozen=False):
    candidates = rows.loc[rows.cohort.isin(transfer.payoff.direction.TRAIN_COHORTS)]
    selected, notes = [], []
    for month, batch in future.groupby("block_start"):
        before = losses.BOUNDARY if frozen else month
        earlier = AUDIT.recent(candidates, before)
        context = {}
        for (regime, side), offers in batch.groupby(["market_regime", "original_side"]):
            same_side = earlier.loc[earlier.original_side.eq(side)]
            local = same_side.loc[same_side.market_regime.eq(regime)]
            local_support = len(local) >= MIN_CALIBRATION and local.block_start.nunique() >= 3
            sample = local if local_support else same_side
            rule = best_switch(sample)
            if rule is not None:
                selected.append(risk_switch(offers, rule["min_risk_improvement"]))
            context[f"{regime}/{side}"] = {"scope": "regime/original_side" if local_support else "original_side",
                                           "previous": len(sample), "rule": rule}
        last = earlier.complete_at.max()
        notes.append({"month_kst": month.isoformat(), "rule_boundary_kst": before.isoformat(),
                      "latest_prior_exit_kst": last.isoformat() if pd.notna(last) else None, "by_context": context})
    return (pd.concat(selected).sort_values("timestamp") if selected else future.iloc[:0]), notes


def historical_checks(history, known, settings):
    blob = crash.OUT.with_stem(crash.OUT.stem + "_2024").read_bytes()
    receipt = json.loads(blob)
    if receipt["status"] != "settled" or any(receipt[k] != value for k, value in settings.items()):
        raise ValueError("The 2024 replication must use the matching paid volatility sample")
    backfill.build(crash.ROTATION.ARCHIVE.ROOT / "history_binance", history)
    archive_digest = sha256((history / "hourly_2023_manifest.json").read_bytes()).hexdigest()
    if archive_digest != receipt["earlier_hourly_archive"]["manifest_sha256"]:
        raise ValueError("The 2024 tail models must fit the original price history through 2023")
    boundary = pd.Timestamp("2024-01-01")
    start = boundary - pd.DateOffset(years=1)
    hourly, _ = losses.DENSE.closed_features(known, label_from=start, label_before=boundary, history=history,
                                             supplemental=losses.liquidity)
    trained, calibrated = losses.volatility.fold_inputs(hourly, boundary)
    earlier_fit = receipt["earlier_fit"]
    if (len(trained), len(calibrated)) != (earlier_fit["trained"], earlier_fit["calibrated"]):
        raise ValueError("The original pre-2024 volatility archive does not reproduce")
    exact = pd.DataFrame(receipt["settled_orders"]).drop(columns="original_side").rename(
        columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    for key in ("signal_at", "timestamp", "complete_at", "block_start"):
        exact[key] = pd.to_datetime(exact[key], format="ISO8601")
    quoted = exact.long_net.where(exact.verdict.eq("LONG"), exact.short_net)
    if len(exact) != receipt["funding_coverage"]["exact_funding"] or not np.allclose(quoted, exact.net_pct, atol=1e-10, rtol=0.):
        raise ValueError("The 2024 long and short receipts must reproduce the original volatility return")
    fields = ["signal_at", "timestamp", "complete_at", "block_start", "market_regime"]
    features = transfer.score_features(exact, exact[fields].iloc[:0], since=boundary, supplemental=losses.liquidity)
    if len(features) != len(exact):
        raise ValueError("Both research directions must retain every original 2024 paid position")
    risk, fit = losses.forecast(hourly, features, folds=(boundary,))
    rated = risk.rename(columns={"verdict": "original_side", "probability": "original_score", "net_pct": "original_net"})
    modes = portfolio(rated)
    comparisons = {name: {policy: matched(arm.loc[section.index]) for policy, arm in modes.items()}
                   for name, section in rated.groupby("cohort")}
    return {"receipt_sha256": sha256(blob).hexdigest(), "pre_2024_archive_sha256": archive_digest, "risk_training": fit[0],
            "selection": "existing 2024 crash positions admitted by the earlier volatility model at predicted 55% or higher",
            "results": comparisons}


def run(history=None):
    tape, settings, sources = read_sources()
    modes = portfolio(tape)
    balanced = modes["risk_adjusted_win"]
    future = balanced.loc[balanced.signal_at.ge(losses.BOUNDARY)]
    monthly, monthly_audit = certified_switches(balanced, future)
    frozen, frozen_audit = certified_switches(balanced, future, frozen=True)
    calibration = future.cohort.isin(transfer.payoff.direction.TRAIN_COHORTS)
    extra = future.cohort.eq(PRIMARY)
    groups = {"archive_2026": future.loc[calibration], "independent_2026": future.loc[~(calibration | extra)],
              "payoff_selected_transfer_2026": future.loc[extra]}
    reports = {}
    for label, sample in groups.items():
        tested = {name: rows.loc[sample.index] for name, rows in modes.items()}
        reports[label] = {"all_same_clocks": {name: matched(rows) for name, rows in tested.items()},
                          "same_positive_payoff_gate": after_payoff_gate(sample),
                          "original_fixed_55": matched(tested["original"].loc[lambda rows: rows.original_score.ge(TARGET)]),
                          "fixed_55_volatility_forecast": {name: matched(rows.loc[rows.chosen_win_probability.ge(TARGET)])
                                                           for name, rows in tested.items()},
                          "risk_lowering_switches": {str(gap): matched(risk_switch(sample, gap)) for gap in GAPS},
                          "monthly_certified_switches": matched(monthly.loc[monthly.index.isin(sample.index)]),
                          "pre_2026_certified_switches": matched(frozen.loc[frozen.index.isin(sample.index)]),
                          "by_regime": {state: {name: matched(rows.loc[sector.index]) for name, rows in tested.items()}
                                        for state, sector in sample.groupby("market_regime")}}
        print(label, {name: (result["actual"]["result"]["verified"]["n"], result["actual"]["result"]["verified"]["wins"],
                             round(result["actual"]["result"]["verified"]["sum_net_pct"], 2), result["side_changes"])
                      for name, result in reports[label]["all_same_clocks"].items()}, flush=True)
    fields = [*KEYS, "market_regime", "original_side", "verdict", "original_net", "net_pct",
              "p_long", "p_short", "liquidity_long", "liquidity_short", "long_net", "short_net", "probability",
              "payoff_side", "payoff_probability", "payoff_estimate"]
    orders = balanced[fields].assign(signal_at=balanced.signal_at.map(pd.Timestamp.isoformat))
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "source_sha256": sources,
                     "realized_win_floor": TARGET, "severe_loss_pct": losses.LOSS, "predeclared_risk_drop": GAPS,
                     "results": reports, "audit": {"monthly": monthly_audit, "frozen_pre_2026": frozen_audit},
                     "volatility_selected_2024": historical_checks(history, tape, settings) if history is not None else None,
                     "paired_predictions": orders.to_dict("records"),
                     "protocol": ("Compare the original direction, maximum probability of a net win, lowest probability of an "
                                  "eight-percent loss, and maximum win probability discounted by the estimated severe loss risk. "
                                  "Hold both directions on identical non-overlapping USD-M clocks at the original paid costs. "
                                  "Repeat the exact original positive-payoff selection on both 2026 calendars. Report fixed "
                                  "diagnostics and switches certified before the decision period from earlier settlements. "
                                  "Require earlier 55% wins, net profit and improvement over the same-clock original direction without "
                                  "any month or the strongest single improvement. Keep independent clocks out of every threshold decision.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-archive", type=Path)
    run(parser.parse_args().historical_archive)
