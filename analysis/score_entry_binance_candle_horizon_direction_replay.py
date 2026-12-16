"""Test short-horizon direction forecasts on the same funded four-hour Binance entries."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_context_analog_replay as context
import score_entry_binance_candle_funded_entry_timing as timing
import score_entry_binance_candle_prefill_direction_replay as paired
from score_entry_net_policy_audit import STATES, TARGET, kst_now
from simulation_review import write_json


BASE, REF, STUDY, cross = context.BASE, context.REF, context.STUDY, context.cross
OUT = cross.OUT.with_stem("score_entry_binance_candle_horizon_direction_replay")
HOURS = (1, 2)
REGIMES = tuple(state for state in STATES if state != "unknown")
METHODS = {"4h_only": (), "with_1h": (1,), "with_1h_2h": HOURS}
CONFIRMATIONS = ("agree_1h", "agree_1h_2h", "disagree_1h")


def price_sign(values):
    move = values - 1.
    return np.sign(move.where(move.abs().gt(cross.depth.RAW.FLAT_TOLERANCE), 0.))


def historical_panel(book, *, supplemental=cross.measurements, extra_fields=(), intermediate_hours=(), warmup_days=0):
    parent = registration.load()
    _, _, quotes, _, _, _ = BASE.sources()
    _, baseline, old = REF.registered_models()
    _, origin = REF.verified_plan(quotes, old, baseline)
    market = STUDY.PAYOFF.funded.market_history(pd.Timestamp(kst_now()), start=cross.START)
    raw, _ = cross.dense.closed_features(origin.iloc[[-1]], label_from=cross.START - pd.Timedelta(days=warmup_days),
                                         label_before=cross.VALIDATION, supplemental=supplemental,
                                         include_price_ratio=True, intermediate_hours=intermediate_hours)
    training = cross.design(raw.loc[raw.signal_at.ge(cross.START)], market)
    expected = parent["metadata"]["training"]
    if (len(training) != expected["rows_2024"] or not training.complete_at.lt(cross.VALIDATION).all()
            or training.complete_at.max().isoformat() != expected["latest_fit_exit_kst"]):
        raise ValueError("Use the same earlier closed contract windows as the registered four-hour price model")
    clocks = book[REF.CLOCK].drop_duplicates()
    features = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks,
                                         since=cross.VALIDATION - pd.Timedelta(days=warmup_days), supplemental=supplemental)
    ranked = cross.design(features, market)
    offered = book[REF.KEYS].merge(ranked[[*REF.KEYS, "market_regime", *cross.FEATURES, *extra_fields]],
                                   on=REF.KEYS, how="left", validate="one_to_one")
    if (not offered.market_regime.equals(book.market_regime) or offered[list(cross.FEATURES)].isna().any(axis=None)):
        raise ValueError("Each prior nomination needs its contemporaneous universe ranks and market state")
    reconstructed = cross.rate_candidates(parent["raw_models"], offered)
    expected_columns = ["probability", "price_up_probability", "price_down_probability"]
    if not reconstructed.verdict.equals(book.verdict) or not np.allclose(reconstructed[expected_columns], book[expected_columns], atol=1.e-10, rtol=0.):
        raise ValueError("The experiment must preserve the original four-hour candidate features and scores")
    return training, offered, parent["metadata"]["revision"]


def historical_scores(book):
    training, offered, revision = historical_panel(book, intermediate_hours=HOURS)
    one_clock = training.groupby("signal_at").contract.transform("size")
    weights = 1. / one_clock
    X = training[list(cross.FEATURES)].astype("float32")
    Z = offered[list(cross.FEATURES)].astype("float32")
    columns = {}
    with threadpool_limits(limits=2):
        for hour in HOURS:
            target = price_sign(training[f"proxy_price_ratio_{hour}h"])
            if set(target) != {-1, 0, 1}:
                raise ValueError(f"The {hour}-hour training target must have up, down and unchanged prices")
            model = cross.model().fit(X, target, sample_weight=weights / weights.mean())
            down, flat, up = model.predict_proba(Z).T
            columns.update({f"p_{hour}h_down": down, f"p_{hour}h_flat": flat, f"p_{hour}h_up": up})
    receipt = {"latest_2024_training_exit_kst": training.complete_at.max().isoformat(), "train_contract_windows": len(training),
               "train_clocks": training.signal_at.nunique(), "parent_revision": revision,
               "reproduced_original_4h_nominees": len(book), "hours_trained": list(HOURS)}
    return book.assign(**columns), receipt


def exact_shorter_paths(book):
    paths, quote_coverage = timing.quote_paths(book, observed=pd.Timestamp(kst_now()))
    realized = {}
    for index, path in paths.items():
        offsets = [timing.BASE + 60 * hour - 1 for hour in (*HOURS, 4)]
        prices = path[offsets, 1]
        if path[timing.BASE, 2] > 0. and (path[offsets, 2] > 0.).all():
            realized[index] = prices / path[timing.BASE, 0]
    ratios = pd.DataFrame.from_dict(realized, orient="index", columns=[f"price_ratio_{hour}h" for hour in (*HOURS, 4)])
    measured = book.join(ratios, validate="one_to_one")
    known = measured.price_ratio_4h.notna()
    if not price_sign(measured.loc[known, "price_ratio_4h"]).eq(measured.loc[known, "price_sign"]).all():
        raise ValueError("Exact shorter-horizon quotes must reproduce the original four-hour price direction")
    return measured, quote_coverage


def label_verification(rows):
    reports = {}
    for hour in HOURS:
        known = rows.loc[rows[f"price_ratio_{hour}h"].notna()]
        up = known[f"p_{hour}h_up"].ge(known[f"p_{hour}h_down"])
        sign = price_sign(known[f"price_ratio_{hour}h"])
        hits = int(sign.eq(np.where(up, 1., -1.)).sum())
        moves = int(sign.ne(0.).sum())
        reports[f"{hour}h"] = {"verified": len(known), "actual_price_moves": moves, "direction_hits": hits,
                                "accuracy_nonflat_pct": 100. * hits / moves if moves else None}
    return reports


def horizons(rows, method):
    base = paired.design(rows, "hourly")
    supports = []
    for hour in METHODS[method]:
        up, down = rows[f"p_{hour}h_up"], rows[f"p_{hour}h_down"]
        strength = up - down
        supports.extend([strength, *(strength * rows.market_regime.eq(state) for state in REGIMES)])
    return np.column_stack([base, *supports])


def calibrate(book):
    forward = book.loc[book.signal_at.ge(REF.START)]
    priors = book.loc[book.complete_at.add(STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START)]
    move4 = book.price_up_probability + book.price_down_probability
    if not (move4.gt(0.) & move4.le(1. + 1.e-10)).all():
        raise ValueError("The registered four-hour side probabilities must be coherent")
    attached = book.assign(original_up_nonflat=book.price_up_probability.div(move4), original_flat=(1. - move4).clip(0., 1.))
    taped = {}
    with threadpool_limits(limits=2):
        for name in METHODS:
            fit = paired.fit(attached.loc[priors.index], name, feature_design=horizons)
            taped[name] = paired.score(attached.loc[forward.index], fit, name, feature_design=horizons)
    return taped, {"training_paid_positions": len(priors), "latest_training_paid_kst": (
        priors.complete_at.max() + STUDY.AUDIT.SETTLEMENT_LAG).isoformat(), "first_held_signal_kst": forward.signal_at.min().isoformat()}


def candidates(rows, rule):
    if rule == "disagree_1h":
        return rows.loc[~rows.agree_1h]
    if rule == "agree_1h_2h":
        return rows.loc[rows.agree_1h & rows.agree_2h]
    return rows.loc[rows.agree_1h]


def comparison(rows, selected, side):
    control = BASE.take_budget(rows, selected, "initial_score")
    proven = BASE.history.evaluate(selected, side, TARGET)
    omissions = context.nomination.extremes.monthly.paired_month_omissions(selected, control)
    delta = float(selected.net_pct.sum() - control.net_pct.sum())
    avoided = int(control.net_pct.le(0.).sum() - selected.net_pct.le(0.).sum())
    hits = int(selected.direction_hit.sum() - control.direction_hit.sum())
    return {"at_55": proven, "raw_same_counts": BASE.performance(control), "net_delta_pct_points": delta,
            "losses_avoided": avoided, "more_correct_directions": hits, "omit_each_month": omissions,
            "passes": bool(proven["passes"] and delta > 0. and avoided > 0 and hits > 0
                           and all(row["net_delta_pct_points"] > 0. and row["losses_avoided"] > 0 for row in omissions.values()))}


def hard_rules(book):
    panels = {}
    predicted_long = book.verdict.eq("LONG")
    attached = book.assign(**{f"agree_{hour}h": book[f"p_{hour}h_up"].ge(book[f"p_{hour}h_down"]).eq(predicted_long) for hour in HOURS})
    for cohort, rows in attached.groupby("cohort"):
        panels[cohort] = {}
        for side in cross.SIDES:
            canonical = rows.loc[rows.verdict.eq(side)]
            states = panels[cohort][side] = {}
            for state in ("all", *REGIMES):
                scope = canonical if state == "all" else canonical.loc[canonical.market_regime.eq(state)]
                states[state] = {"baseline": BASE.performance(scope),
                                 **{rule: comparison(scope, candidates(scope, rule), side) for rule in CONFIRMATIONS}}
    frozen = {}
    for side, states in panels["exact_2025"].items():
        for state, options in states.items():
            eligible = [rule for rule in CONFIRMATIONS if options[rule]["passes"]]
            if eligible:
                frozen[f"{side}/{state}"] = max(eligible, key=lambda rule: min(
                    row["net_delta_pct_points"] for row in options[rule]["omit_each_month"].values()))
    return panels, frozen


def same_contract_delta(tapes):
    baseline = tapes["4h_only"]
    comparison = {}
    for name in ("with_1h", "with_1h_2h"):
        trial = tapes[name]
        if not trial[REF.KEYS].equals(baseline[REF.KEYS]):
            raise ValueError("Compare each horizon on the same contract and four-hour window")
        adjusted = trial.assign(incumbent_side=baseline.verdict, incumbent_net=baseline.net_pct, incumbent_price_hit=baseline.direction_hit)
        comparison[name] = {key: paired.position_summary(rows) for key, rows in adjusted.groupby("cohort")}
    return comparison


def flip_robustness(tapes):
    baseline = tapes["4h_only"]
    result = {}
    for name in ("with_1h", "with_1h_2h"):
        revised = tapes[name]
        if not revised[REF.KEYS].equals(baseline[REF.KEYS]):
            raise ValueError("Exclude the largest improvement from the same paired settlements")
        changed = revised.loc[revised.verdict.ne(baseline.verdict)].copy()
        delta = changed.net_pct - baseline.loc[changed.index, "net_pct"]
        largest = None
        trimmed = delta
        if not changed.empty:
            best = delta.idxmax()
            largest = {"contract": changed.at[best, "contract"], "signal_at_kst": changed.at[best, "signal_at"].isoformat(),
                       "improvement_pct_points": float(delta.at[best])}
            trimmed = delta.drop(best)
        result[name] = {"changed_direction": len(changed), "net_delta_pct_points": float(delta.sum()),
                        "largest_single_improvement": largest, "net_delta_without_largest_improvement_pct_points": float(trimmed.sum())}
    return result


def main():
    old, settings, hashes = context.archivable_inputs()
    book, fit = historical_scores(old)
    measured, quote_coverage = exact_shorter_paths(book)
    labels = {cohort: label_verification(rows) for cohort, rows in measured.groupby("cohort")}
    print("Causal hour forecasts and exact verification", fit, labels, flush=True)
    policies, locked_rules = hard_rules(book)
    fit_inputs, calibration = calibrate(book)
    cash = {name: {cohort: paired.summarize(rows) for cohort, rows in scored.groupby("cohort")} for name, scored in fit_inputs.items()}
    fields = [*cross.FIELDS, "incumbent_side", "prefill_price_up", "prefill_price_down", "signed_strength"]
    forecasts = {name: cross.RECORD(rows, fields) for name, rows in fit_inputs.items()}
    hour_fields = [*REF.KEYS, "cohort", *[f"p_{hour}h_{key}" for hour in HOURS for key in ("up", "down", "flat")], "price_ratio_1h", "price_ratio_2h"]
    proof = {"shorter_horizon_scores": cross.RECORD(measured, hour_fields), "funded_4h_forecasts": forecasts,
             "training": fit, "calibration": calibration, "rules_selected_from_2025": locked_rules}
    report = {**settings, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
              "one_two_hour_price_validation": labels, "minute_quote_coverage": quote_coverage, "hard_rule_outcomes": policies,
              "model_at_55": cash, "same_contract_gain_vs_4h_only": same_contract_delta(fit_inputs),
              "same_contract_flip_robustness": flip_robustness(fit_inputs),
              "proof": proof, "proof_sha256": STUDY.proof_hash(proof),
              "scope": "Fit the one- and two-hour price-sign forecasts on the same 2024 closed-hour proxies as the registered 4h model. "
                       "Verify both on exact public minute fills after the original five-minute delay. Shorter realized moves do not enter "
                       "later forecasts or change the four-hour exit. Use 2025 funded receipts to learn which score adjustments are useful, "
                       "then compare fixed instruments, costs and outcomes on separately reserved 2026 calendars."}
    write_json(OUT, report)
    print("2025 rule preselection", locked_rules, flush=True)
    for cohort, result in report["same_contract_gain_vs_4h_only"]["with_1h_2h"].items():
        print(cohort, "direction hits added", result["more_correct_directions"], "exact net delta", result["net_delta_pct_points"], flush=True)


if __name__ == "__main__":
    main()
