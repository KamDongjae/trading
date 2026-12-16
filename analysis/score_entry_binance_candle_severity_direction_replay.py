"""Verify direction forecasts that model large and ordinary four-hour moves separately."""

from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_admission_walk as archive
from score_entry_binance_candle_nominee_direction_replay import FIT_BEFORE, attach_prior, paid
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, TARGET, kst_now, observed_target
from simulation_review import write_json


OUT = archive.OUT.with_stem("score_entry_binance_candle_severity_direction_replay")
VOLATILITY_MULTIPLIER = 2.
GROUPS = ["block_start", "market_regime", "verdict"]


def source_rows():
    ledger, _, terms, hashes = archive.sources()
    earlier = archive.nominee.source_book()[0]
    available = earlier.complete_at + archive.STUDY.AUDIT.SETTLEMENT_LAG
    earlier = earlier.loc[earlier.signal_at.ge(FIT_BEFORE) & available.lt(archive.REF.START)]
    rows = label_moves(pd.concat([earlier, ledger], ignore_index=True), terms)
    return rows, terms, hashes


def label_moves(rows, terms):
    rows = attach_prior(rows)
    fee, slip = terms["fee_per_side"], terms["slippage_per_side"]
    # Invert the original long fill, fee and funding calculation to recover the raw price change.
    friction = (1. + slip) / ((1. - slip) * (1. - fee))
    ratio = (1. + fee + (rows.long_net_pct - rows.long_funding_pct) / 100.) * friction
    gross = 100. * (ratio - 1.)
    if (not np.isfinite(ratio).all() or not ratio.gt(0.).all()
            or not np.sign(gross.where(gross.abs().gt(1.e-10), 0.)).eq(rows.price_sign).all()):
        raise ValueError("The reconstructed price changes must reproduce the sealed price directions")
    cutoff = (VOLATILITY_MULTIPLIER * rows.sd24).clip(lower=100. * ((1. + fee) * friction - 1.))
    return rows.assign(large_move=gross.abs().ge(cutoff))


def direction_inputs(rows, _):
    return paid.design(rows, "hourly")


def fit_forecasts(known):
    price, costs = paid.fit(known, "hourly")
    binary = known.loc[known.price_sign.ne(0.)]
    prior = (binary.large_move.sum() + 1.) / (len(binary) + 2.)
    magnitude = paid.BASE.regularized_adjustment(binary.assign(magnitude_prior=prior), binary.large_move,
                                                "magnitude_prior", True, design_matrix=direction_inputs)
    fits, support = {}, {}
    for large in (False, True):
        subset = binary.loc[binary.large_move.eq(large)]
        up, down = int(subset.price_sign.gt(0.).sum()), int(subset.price_sign.lt(0.).sum())
        pooled = min(up, down) < MIN_CALIBRATION
        support["large" if large else "ordinary"] = {"up": up, "down": down, "uses_pooled_direction": pooled}
        fits[large] = price if pooled else paid.BASE.regularized_adjustment(
            subset, subset.price_sign.gt(0.), "original_up_nonflat", True, design_matrix=direction_inputs)
    return {"pooled": price, "costs": costs, "prior": float(prior), "magnitude": magnitude,
            "ordinary": fits[False], "large": fits[True]}, support


def conditional_up(offered, fitted):
    matrix = direction_inputs(offered, True)
    anchor = logit(offered.original_up_nonflat.clip(1.e-4, 1. - 1.e-4))
    large_probability = expit(logit(fitted["prior"]) + matrix @ fitted["magnitude"])
    return ((1. - large_probability) * expit(anchor + matrix @ fitted["ordinary"])
            + large_probability * expit(anchor + matrix @ fitted["large"]))


def forecast_inputs(offered, fitted):
    pooled, costs = fitted["pooled"], fitted["costs"]
    return (offered, (pooled, costs)), (offered.assign(original_up_nonflat=conditional_up(offered, fitted)), (np.zeros_like(pooled), costs))


def compare_forecasts(known, offered):
    fitted, support = fit_forecasts(known)
    fixed, trial = (paid.score(rows, solution, "hourly") for rows, solution in forecast_inputs(offered, fitted))
    return fixed, trial, support


def walk(rows):
    holdout = rows.loc[rows.signal_at.ge(archive.REF.START)]
    availability = rows.complete_at + archive.STUDY.AUDIT.SETTLEMENT_LAG
    fixed, trial, fits = [], [], []
    for (calendar, month), offered in holdout.groupby(["cohort", "block_start"], sort=True):
        known = rows.loc[availability.lt(month) & rows.cohort.ne(calendar)]
        if known.empty or offered.signal_at.min() < month:
            raise ValueError("Freeze every forecast on earlier settled positions from other calendars")
        control, revision, sample = compare_forecasts(known, offered)
        fixed.append(control)
        trial.append(revision)
        fits.append({"held_calendar": calendar, "frozen_at_kst": month.isoformat(), "training_contracts": len(known),
                     "latest_training_settlement_kst": availability.loc[known.index].max().isoformat(), "support": sample})
    return pd.concat(fixed).sort_index(), pd.concat(trial).sort_index(), fits


def directions(rows):
    label = rows.loc[rows.price_sign.ne(0.)]
    p_up = label.prefill_price_up / (1. - label.original_flat)
    return {"subjects": len(rows), "price_hits": int(rows.direction_hit.sum()),
            "large_moves": int(rows.large_move.sum()), "large_moves_wrong": int((rows.large_move & ~rows.direction_hit).sum()),
            "nonflat_brier": float((p_up - label.price_sign.gt(0.)).pow(2).mean()) if len(label) else None,
            "sum_net_pct": float(rows.net_pct.sum())}


def entries(rows, cut=TARGET):
    return (rows.loc[rows.probability.ge(cut)]
            .sort_values(["probability", "signal_at", "contract"], ascending=[False, True, True])
            .drop_duplicates("signal_at"))


def matched_entries(fixed, trial, *, strata, fixed_cut=TARGET, trial_cut=TARGET):
    initial, revised = entries(fixed, fixed_cut), entries(trial, trial_cut)
    quota = pd.concat([initial.groupby(strata).size(), revised.groupby(strata).size()], axis=1).fillna(0).min(axis=1)
    def trim(rows):
        group = rows.groupby(strata, sort=False)
        return rows.loc[group.cumcount().lt(rows.join(quota.rename("quota"), on=strata).quota)]
    return trim(initial), trim(revised)


def outcome(fixed, trial):
    if len(fixed) != len(trial):
        raise ValueError("Costs and executed position counts must be comparable")
    left, right = observed_target(fixed.net_pct), observed_target(trial.net_pct)
    return {"fixed": left, "trial": right, "net_delta_pct_points": right["sum_net_pct"] - left["sum_net_pct"],
            "losses_avoided": right["wins"] - left["wins"]}


def robust_comparison(fixed, trial):
    result = outcome(fixed, trial)
    months = list(trial.block_start.unique())
    omissions = {month.isoformat(): outcome(fixed.loc[fixed.block_start.ne(month)], trial.loc[trial.block_start.ne(month)])
                 for month in months}
    trimmed = observed_target(trial.net_pct.drop(trial.net_pct.idxmax())) if len(trial) else observed_target(trial.net_pct)
    checks = [result, *omissions.values()]
    passes = (len(trial) >= MIN_CALIBRATION and len(months) >= MIN_CONFIRMATION_MONTHS
              and trimmed["meets_55_and_positive_net_in_this_sample"]
              and all(item["net_delta_pct_points"] > 0. and item["losses_avoided"] > 0
                      and item["trial"]["meets_55_and_positive_net_in_this_sample"] for item in checks))
    return {**result, "without_best_trial": trimmed, "omit_each_month": omissions, "passes": bool(passes)}


def admission_frames(fixed, trial):
    offers = trial.assign(fixed_score=fixed.probability.where(fixed.verdict.eq(trial.verdict)), fixed_side=fixed.verdict,
                          fixed_net=fixed.net_pct, trial_net=trial.net_pct, score_valid=trial.probability.ge(0.), fill_at=trial.timestamp)
    leaders = archive.rank.nomination.leaders(offers).sort_values(["signal_at", "contract"])
    return {("all", state, side): archive.cross.RECORD(group, archive.FIELDS)
            for (state, side), group in leaders.groupby(["market_regime", "verdict"])}


def adaptive_replay(fixed, trial):
    contexts = admission_frames(fixed, trial)
    return {calendar: archive.observe({"move_size_direction": contexts}, calendar, cross_calendar=False)
            for calendar in sorted(trial.cohort.unique())}


def main():
    rows, terms, hashes = source_rows()
    with threadpool_limits(limits=2):
        fixed, trial, fits = walk(rows)
    if not fixed[archive.REF.KEYS].equals(trial[archive.REF.KEYS]):
        raise ValueError("Compare prices and costs for each originally nominated contract and clock")
    comparable = dict(zip(("fixed", "trial"), matched_entries(fixed, trial, strata=GROUPS), strict=True))
    contexts = {"all": robust_comparison(**comparable)}
    for state, side in sorted(set(trial[["market_regime", "verdict"]].itertuples(index=False, name=None))):
        selected = {arm: data.loc[data.market_regime.eq(state) & data.verdict.eq(side)] for arm, data in comparable.items()}
        contexts[f"{state}/{side}"] = robust_comparison(**selected)
    month_only = outcome(*matched_entries(fixed, trial, strata=["block_start"]))
    by_calendar = {name: {"fixed": directions(fixed.loc[group.index]), "trial": directions(group)}
                   for name, group in trial.groupby("cohort")}
    evidence = {"fixed": directions(fixed), "trial": directions(trial), "direction_by_calendar": by_calendar,
                "matched_by_month_at_55": month_only, "matched_by_month_regime_side_at_55": contexts,
                "training": fits, "adaptive_replay": adaptive_replay(fixed, trial)}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": {**hashes, "admission_walk_sha256": sha256(archive.OUT.read_bytes()).hexdigest()},
        "evidence": evidence, "evidence_sha256": archive.STUDY.proof_hash(evidence),
        "scope": "Train on already settled, different calendars before each month. Use the same nominees, four-hour price receipts, "
                 "fees, slippage, funding and conditional cost model. Combine separate price-direction models for ordinary and "
                 "large moves, defined by twice the pre-entry volatility or the fee and slippage break-even move, whichever is larger. "
                 "Reserve one position per clock before matching at 55 points. Match counts by month, regime and predicted side. "
                 "Replay six-hour reviews at score cuts from 45 to 60 using only earlier settlements and a later confirmation window."})
    print(evidence["fixed"], evidence["trial"], "matched", contexts["all"]["trial"]["n"],
          "passed", [name for name, item in contexts.items() if item["passes"]], flush=True)


if __name__ == "__main__":
    main()
