"""Recalibrate broad-model direction and net-win scores using only settled earlier months."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_funded_calibration as base
from score_entry_net_policy_audit import MIN_CALIBRATION, STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


OUT = base.OUT.with_stem("score_entry_binance_candle_cross_section_monthly_funded")
ORIGIN = pd.Timestamp("2025-04-01")
HISTORY = pd.DateOffset(months=6)
METHOD = base.METHODS[1]
WINDOWS = {"expanding_monthly": None, "six_month_monthly": HISTORY}


def position_boundary(book, month):
    return book.complete_at + base.STUDY.AUDIT.SETTLEMENT_LAG < month


def adaptive_cut(rows):
    candidates = {}
    for floor in base.CUTS:
        chosen = rows.loc[rows.probability.ge(floor)]
        paid, _, stable = base.cross.stable_paid(chosen, "net_pct")
        if stable:
            remove_best = chosen.drop(chosen.net_pct.idxmax())
            if observed_target(remove_best.net_pct)["meets_55_and_positive_net_in_this_sample"]:
                candidates[floor] = paid["n"]
    return max(candidates, key=candidates.get) if candidates else None


def lock_next_cut(available, block):
    previous = available.loc[position_boundary(available, block)]
    chosen = {}
    for (side, state), rows in previous.groupby(["verdict", "market_regime"], sort=True):
        if len(rows) >= MIN_CALIBRATION:
            floor = adaptive_cut(rows)
            if floor is not None:
                chosen[(side, state)] = floor
    return chosen, previous


def update_scores(history, lookback):
    folds, issued = [], []
    for month in pd.date_range(ORIGIN, history.block_start.max(), freq="MS"):
        upcoming = history.loc[history.block_start.eq(month)].copy()
        if upcoming.empty:
            continue
        prior = history.loc[position_boundary(history, month)]
        if lookback is not None:
            prior = prior.loc[prior.signal_at.ge(month - lookback)]
        if len(prior) < MIN_CALIBRATION or int(prior.direction_hit.sum()) < MIN_CALIBRATION:
            raise ValueError("Every monthly fit needs previously funded direction and cost coverage")
        scored = base.forecast(prior, upcoming, METHOD)
        recorded = pd.concat(issued, ignore_index=True) if issued else scored.iloc[:0]
        rules, past = lock_next_cut(recorded, month)
        cutoff = [rules.get((side, state)) for side, state in zip(scored.verdict, scored.market_regime, strict=True)]
        scored = scored.assign(monthly_cutoff=pd.Series(cutoff, index=scored.index, dtype=float))
        entered = scored.monthly_cutoff.notna() & scored.probability.ge(scored.monthly_cutoff)
        issued.append(scored.assign(admitted_by_prior_rule=entered))
        folds.append({"before_kst": month.isoformat(), "latest_available_outcome_kst": (
                          prior.complete_at.max() + base.STUDY.AUDIT.SETTLEMENT_LAG).isoformat(),
                      "oldest_signal_kst": prior.signal_at.min().isoformat(), "training_contract_clocks": len(prior),
                      "training_price_hits": int(prior.direction_hit.sum()), "earlier_oos_count": len(past),
                      "locked_rules": {f"{side}/{state}": cutoff for (side, state), cutoff in rules.items()},
                      "scored": len(scored), "admitted_by_prior_rule": int(entered.sum())})
    return pd.concat(issued, ignore_index=True), folds


def fixed_forecasts(previous, train, reserve):
    frozen = base.REF.PARSE(pd.DataFrame(previous["independent_forecasts"][METHOD])).sort_values(base.REF.KEYS)
    output = base.forecast(train, reserve, METHOD)
    ordered = output.sort_values(base.REF.KEYS)
    if (not frozen[base.REF.KEYS].reset_index(drop=True).equals(ordered[base.REF.KEYS].reset_index(drop=True))
            or not np.allclose(frozen.probability, ordered.probability, atol=1.e-10, rtol=0.)):
        raise ValueError("Reproduce the earlier fixed fit on every exact later contract before updating")
    return output


def paired_month_omissions(updated, fixed):
    def monthly(rows):
        return rows.assign(loss=rows.net_pct.le(0.)).groupby("block_start").agg(net=("net_pct", "sum"), losses=("loss", "sum"),
                                                                                 positions=("net_pct", "size"))
    trial, incumbent = monthly(updated), monthly(fixed)
    if not trial.positions.equals(incumbent.positions):
        raise ValueError("Retain the same monthly count in both ranking portfolios")
    delta = trial.net - incumbent.net
    avoided = incumbent.losses - trial.losses
    return {month.isoformat(): {"net_delta_pct_points": float(delta.drop(month).sum()),
                               "losses_avoided": int(avoided.drop(month).sum())} for month in delta.index}


def compare(updated, fixed):
    proof = {}
    for side in base.cross.SIDES:
        rows = updated.loc[updated.verdict.eq(side)]
        control = fixed.loc[fixed.verdict.eq(side)]
        proof[side] = {}
        for state in ("all", *STATES):
            scope = rows if state == "all" else rows.loc[rows.market_regime.eq(state)]
            anchor = control if state == "all" else control.loc[control.market_regime.eq(state)]
            reference_count = anchor.loc[anchor.initial_score.ge(TARGET)]
            by_score = base.take_budget(scope, reference_count, "probability")
            by_fixed_fit = base.take_budget(anchor, reference_count, "probability")
            if len(by_score) != len(by_fixed_fit):
                raise ValueError("Keep the same monthly positions per side and market condition")
            validation = base.evaluate(scope, TARGET)
            adaptive = scope.loc[scope.admitted_by_prior_rule]
            proof[side][state] = {"at_55": validation, "original_at_55": base.performance(reference_count),
                "adaptive_only": base.performance(adaptive), "covered_clocks": len(scope),
                "same_monthly_trade_count": {"monthly": base.performance(by_score), "fixed": base.performance(by_fixed_fit),
                    **base.matched_counts(scope, by_score),
                    "delta_vs_fixed_fit_pct_points": float(by_score.net_pct.sum() - by_fixed_fit.net_pct.sum()),
                    "losses_avoided_vs_fixed_fit": int(by_fixed_fit.net_pct.le(0.).sum() - by_score.net_pct.le(0.).sum()),
                    "omit_each_month_vs_fixed_fit": paired_month_omissions(by_score, by_fixed_fit)}}
    return proof


def main():
    earlier, later, quotes, leaders, hashes, settings = base.sources()
    archive = base.OUT.read_bytes()
    previous = json.loads(archive)
    if (previous["status"] != "historical_validation" or hashes != previous["sources"] or previous["training_screen_floor"] != base.FLOOR
            or base.STUDY.proof_hash(previous["independent_forecasts"]) != previous["independent_forecasts_sha256"]):
        raise ValueError("The original calibration, direction forecasts and paid history must be intact")
    history = base.history.check_plan(earlier)
    known = {side: rows.loc[rows.probability.ge(base.FLOOR)] for side, rows in history.items()}
    train, reserve = base.combined_books(earlier, later, quotes, leaders, known, previous)
    fixed = fixed_forecasts(previous, train, reserve)
    all_rows = pd.concat([train, reserve], ignore_index=True).sort_values(base.REF.KEYS)
    if not position_boundary(train, base.REF.START).all() or reserve.signal_at.min() < base.REF.START:
        raise ValueError("The original fit and independent sample must stay on opposite sides of the time boundary")
    checks, forecasts, metrics = {}, {}, {}
    for method, lookback in WINDOWS.items():
        rows, checks[method] = update_scores(all_rows, lookback)
        trial = rows.loc[rows.signal_at.ge(base.REF.START)]
        if len(trial) != len(reserve):
            raise ValueError("Monthly testing must preserve all later nominations")
        metrics[method] = {"forecast_error": base.forecast_error(trial), "by_side_and_regime": compare(trial, fixed),
                           "admitted_by_prior_rules": int(trial.admitted_by_prior_rule.sum())}
        fields = [*base.FIELDS, "monthly_cutoff", "admitted_by_prior_rule"]
        forecasts[method] = base.cross.RECORD(trial, fields)
        print(method, {side: metrics[method]["by_side_and_regime"][side]["all"]["at_55"]["funded"] for side in base.cross.SIDES}, flush=True)
    write_json(OUT, {**settings, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": {**hashes, "funded_calibration_sha256": sha256(archive).hexdigest()},
                     "monthly_updates": checks, "independent": metrics, "forecasts": forecasts,
                     "forecasts_sha256": base.STUDY.proof_hash(forecasts),
                     "scope": "Predict each monthly group before considering outcomes from that group. Use only earlier exact receipts and "
                              "measure expanding and six-month fits against the same fixed pre-2026 forecast. A market-side threshold "
                              "must first reach 55% funded wins and retain positive net after any month or top trade is omitted in "
                              "the earlier chronological forecasts. Keep the score at or above 55. The original monthly trade budget "
                              "is a ranking diagnostic and cannot admit lower scores into a trading policy."})


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
