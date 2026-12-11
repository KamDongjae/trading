"""Calibrate the three funded outcome classes using pre-entry payoff forecasts."""
from functools import partial
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_breakeven_recalibration as replay
import score_entry_binance_candle_funded_btc_direction_holdout as direction_holdout
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


MODEL, STUDY = replay.MODEL, replay.STUDY
TEST = replay.test
OUT = replay.OUT.with_stem("score_entry_binance_candle_funded_payoff_score")
KEYS = TEST.KEYS
SIDES = TEST.top.sides.SIDES
CLASSES = MODEL.btc.ordered
CUT_TRAINING_START = pd.Timestamp("2025-07-01")
CUTS = (.40, .45, .50, .525, .55)


def paired_amounts(tape, p_model, size_models):
    """Reuse both funded size heads on each fixed contract, keeping the original side."""
    data = []
    for _, family in tape.groupby("verdict"):
        sized = family.set_index("timestamp", drop=False).copy()
        for side in SIDES:
            calculated = MODEL.predict(family.assign(verdict=side), p_model, size_models)[MODEL.SIZE_CONTROL]
            for name in ("gain", "loss"):
                sized[f"{side.lower()}_{name}"] = calculated[f"expected_{name}"]
        data.append(sized)
    return pd.concat(data, ignore_index=True)


def design(rows, *, payoff):
    movement, direction = CLASSES.design(rows)
    if not payoff:
        return movement, direction
    size = rows[["long_gain", "long_loss", "short_gain", "short_loss"]].to_numpy(dtype=float)
    if not np.isfinite(size).all() or (size <= 0.).any():
        raise ValueError("Joint scores require two positive and fully pre-entry payoff estimates")
    log_ratios = np.log(size).clip(-3., 3.)
    long_gain, long_loss, short_gain, short_loss = log_ratios.T
    level = (long_gain + short_loss + short_gain + long_loss) / 4.
    asymmetry = (long_gain - long_loss) - (short_gain - short_loss)
    return np.column_stack([movement, level]), np.column_stack([direction, asymmetry])


def train(archive, published):
    probability, amounts, vintage = MODEL.fit(archive, replay.PRIOR_START)
    if (published["fit_clocks"][replay.PRIOR_START.isoformat()] != vintage
            or not vintage["last_settled_fit_kst"] < replay.PRIOR_START.isoformat()):
        raise ValueError("The 2025 candidate features must be forecast by the reproduced pre-2025 model")
    eligible = (archive.cohort.isin(MODEL.ORIGIN.TRAIN) & archive.signal_at.ge(replay.PRIOR_START)
                & (archive.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(replay.TEST_START))
    older = paired_amounts(archive.loc[eligible], probability, amounts)
    modes = {"score_only": partial(design, payoff=False), "score_and_payoff": partial(design, payoff=True)}
    fits = {name: (CLASSES.fit(older, 0., design_fn=fn)[0], fn) for name, fn in modes.items()}
    return fits, older, {"pre_2025_payout_fit": vintage, "scored_2025_positions": len(older),
                         "last_training_exit_kst": older.complete_at.max().isoformat()}


def rate(tape, fit):
    params, design_fn = fit
    adjusted = CLASSES.score(tape, params, "funded_joint_recalibration", design_fn=design_fn)
    if not adjusted[["p_calibrated_long", "p_calibrated_short"]].sum(axis=1).le(1. + 1e-12).all():
        raise ValueError("Calibrated long and short must be mutually exclusive funded-win probabilities")
    return tape.assign(new_long=adjusted.p_calibrated_long, new_short=adjusted.p_calibrated_short)


def book_metrics(rows):
    wins = rows.net_pct.gt(0.)
    at_floor = rows.loc[rows.probability.ge(TARGET)]
    positive = at_floor.loc[at_floor.probability.gt(at_floor.break_even)]
    return {"n_scored": len(rows), "brier": float((rows.probability - wins).pow(2).mean()) if len(rows) else None,
            "win_score_order": score_win_order(rows, "probability", ("block_start", "cohort", "market_regime", "verdict")),
            "at_55": STUDY.AUDIT.quality(at_floor), "at_55_and_above_break_even": STUDY.AUDIT.quality(positive),
            "passes_55_profit_and_omissions": STUDY.frontier.robust_at_cost(positive)}


def assess(tape):
    use_long = tape.verdict.eq("LONG")
    selected = tape.assign(probability=tape.new_long.where(use_long, tape.new_short))
    highest = selected.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True]).drop_duplicates("signal_at")
    return {"best_of_the_observed_contracts": book_metrics(highest),
            "by_regime_side": {f"{state}/{side}": book_metrics(selected.loc[
                selected.market_regime.eq(state) & selected.verdict.eq(side)])
                               for state in STUDY.CALIBRATION.STATES for side in SIDES}}


def with_break_even(inputs, factors):
    keys = list(inputs[["market_regime", "verdict"]].itertuples(index=False, name=None))
    is_long = inputs.verdict.eq("LONG")
    gain = inputs.long_gain.where(is_long, inputs.short_gain) * [factors[f"{state}/{side}/gain"] for state, side in keys]
    loss = inputs.long_loss.where(is_long, inputs.short_loss) * [factors[f"{state}/{side}/loss"] for state, side in keys]
    return inputs.assign(break_even=loss / (gain + loss))


def frozen_cuts(older):
    fit = older.loc[(older.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(CUT_TRAINING_START)]
    validation = older.loc[older.signal_at.ge(CUT_TRAINING_START)]
    features = partial(design, payoff=True)
    with threadpool_limits(limits=1):
        params, _ = CLASSES.fit(fit, 0., design_fn=features)
    rated = rate(validation, (params, features))
    rated["probability"] = rated.new_long.where(rated.verdict.eq("LONG"), rated.new_short)
    choices, support = {}, {}
    for key, rows in rated.groupby(["market_regime", "verdict"]):
        stats = {}
        for cutoff in CUTS:
            taken = rows.loc[rows.probability.ge(cutoff)]
            stats[str(cutoff)] = {"funded": STUDY.AUDIT.quality(taken)["verified"],
                                  "passes_55_profit_and_omissions": STUDY.frontier.robust_at_cost(taken)}
        support["/".join(key)] = {"score_order": STUDY.concordance(rows), "candidate_cutoffs": stats}
        decision = direction_holdout.choose(rows, CUTS)
        if decision is not None:
            choices[key] = decision
    evidence = {"score_fit_positions": len(fit), "last_score_fit_exit_kst": fit.complete_at.max().isoformat(),
                "cut_calibration_positions": len(rated), "last_cut_exit_kst": rated.complete_at.max().isoformat(),
                "cuts_tested": CUTS, "decisions": {"/".join(key): value for key, value in choices.items()},
                "support_by_regime_side": support}
    return (params, features), choices, evidence


def apply_frozen_cuts(tape, fitted, rules):
    rated = rate(tape, fitted)
    keys = rated[["market_regime", "verdict"]].itertuples(index=False, name=None)
    thresholds = pd.Series([rules[key]["cut"] if key in rules else np.nan for key in keys], index=rated.index)
    scored = rated.assign(probability=rated.new_long.where(rated.verdict.eq("LONG"), rated.new_short))
    chosen = scored.loc[scored.probability.ge(thresholds)].sort_values(
        ["signal_at", "probability", "contract"], ascending=[True, False, True]).drop_duplicates("signal_at")
    return {"overall": STUDY.AUDIT.quality(chosen),
            "by_regime_side": {"/".join(key): STUDY.AUDIT.quality(rows) for key, rows in chosen.groupby(["market_regime", "verdict"])},
            "passes_55_profit_and_omissions": STUDY.frontier.robust_at_cost(chosen)}


def run():
    top_bytes, model_bytes = TEST.top.OUT.read_bytes(), MODEL.OUT.read_bytes()
    top_source, published = json.loads(top_bytes), json.loads(model_bytes)
    top, base, frozen = TEST.inputs(top_source, model_bytes)
    archive, costs, refs, _, source = MODEL.inputs()
    if (published["sources"] != refs or published["btc_report_sha256"] != source
            or any(costs[key] != frozen["metadata"][key] for key in TEST.paper.COSTS)):
        raise ValueError("Both evaluations and the vintage fit must use the same registered funded archives")
    with threadpool_limits(limits=1):
        fits, older, provenance = train(archive, published)
    split_fit, rules, threshold_evidence = frozen_cuts(older)
    covered, _ = MODEL.btc.attach(TEST.original_features(top, base))
    latest = paired_amounts(covered, frozen["probability"], frozen["sizes"])
    latest = latest.merge(top[[*KEYS, "net_pct", "long_net_pct", "short_net_pct"]], on=KEYS, validate="one_to_one",
                          suffixes=("_unpriced", ""))
    reserved = STUDY.CALIBRATION.history.intervals(pd.DataFrame(top_source["reserved_clocks"]))[["timestamp", "complete_at"]]
    other = archive.loc[archive.signal_at.ge(replay.TEST_START) & archive.origin.eq(MODEL.ORIGIN.LIQUID)]
    other = TEST.top.balanced.without_overlap(other, reserved)
    other = paired_amounts(other, frozen["probability"], frozen["sizes"])
    scopes = {"all_top_sides": latest, "separate_top_clock_holdout": latest.loc[latest.cohort.eq("outside_recorded_windows")],
              "disjoint_existing_archive": other}
    results = {}
    for name, rows in scopes.items():
        exam = with_break_even(rows, frozen["multipliers"])
        original = exam.assign(new_long=exam.p_calibrated_long, new_short=exam.p_calibrated_short)
        results[name] = {"original": assess(original), **{mode: assess(rate(exam, fit)) for mode, fit in fits.items()}}
        results[name]["thresholds_frozen_before_2026"] = apply_frozen_cuts(exam, split_fit, rules)
    write_json(OUT, {**costs, "observed_at_kst": kst_now().isoformat(), "revision": base["metadata"]["revision"],
                     "payoff_revision": frozen["metadata"]["revision"], "top_sides_sha256": sha256(top_bytes).hexdigest(),
                     "references": refs, "train": provenance, "test_sizes": {name: len(rows) for name, rows in scopes.items()},
                     "coefficients": {mode: fit[0].tolist() for mode, fit in fits.items()}, "results": results,
                     "split_2025_thresholds": threshold_evidence,
                     "protocol": ("Fit joint probabilities of a cost-adjusted long win, short win, or neither with funded 2025 outcomes. "
                                  "The inputs representing both payoff sizes are generated by the pre-2025 model. "
                                  "Test coefficients on disjoint 2026 clocks, preserving the fixed four-hour costs. Compare earlier "
                                  "scores with score-only recalibration and joint recalibration using predicted payoff shape. "
                                  "Separately freeze the score at mid-2025, select lower score cutoffs only on second-half 2025 "
                                  "trades with supported score ordering, robust 55% realized wins and positive net, and retest them in 2026.")})
    for name, group in results.items():
        print(name, {mode: tuple(item["by_regime_side"]["down/SHORT"]["at_55"]["verified"][key]
                                 for key in ("n", "wins", "mean_net_pct")) for mode, item in group.items()
                     if mode != "thresholds_frozen_before_2026"}, flush=True)
    print("Lower-cut decisions", threshold_evidence["decisions"], flush=True)


if __name__ == "__main__":
    run()
