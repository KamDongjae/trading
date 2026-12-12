"""Resolve raw and joint model disagreements on the same funded leader pair."""

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_joint_exclusive_direction as exclusive
import score_entry_binance_candle_funded_joint_reliability as reliability
import score_entry_binance_candle_funded_joint_viability as viability
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


BASE, CHOICE, PRIOR, SCORE, STUDY = exclusive.BASE, exclusive.CHOICE, exclusive.PRIOR, exclusive.SCORE, exclusive.STUDY
SHADOW = exclusive.shadow
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_joint_disagreement")
CONTEXT = ("btc_r4", "btc_r24", "same_contract", *(f"regime_{state}" for state in SCORE.STATES))
CUTS = (0., .75)
METHODS = ("prefer_raw_on_disagreement", "disagreement_win", "disagreement_win_and_value")
PAYOFF_CAP_PCT = 20.


def differing(rows):
    raw = rows.long_probability.ge(rows.short_probability)
    joint = rows[f"{BASE}_long"].ge(rows[f"{BASE}_short"])
    return raw.ne(joint)


def predictors(rows):
    return rows[list(CONTEXT)].assign(
        raw_margin=rows.long_probability - rows.short_probability,
        raw_max=rows[["long_probability", "short_probability"]].max(axis=1),
        tree_margin=rows[f"{BASE}_long"] - rows[f"{BASE}_short"],
        linear_margin=rows.joint_linear_long - rows.joint_linear_short,
        opportunity=exclusive.experiment.opportunity(rows),
        expected_net_gap=rows.long_expected_net - rows.short_expected_net,
        atr_gap=rows.long_atr_pct - rows.short_atr_pct,
        momentum_gap=rows.long_r4 - rows.short_r4,
        liquidity_gap=rows.long_log_quote_volume - rows.short_log_quote_volume,
    )


def fit(known):
    subset = known.loc[differing(known)]
    long_win, short_win = exclusive.label(subset)
    informative = long_win.ne(short_win)
    if long_win.loc[informative].nunique() != 2:
        raise ValueError("The out-of-time scored disagreements need paid wins for each direction")
    raw = predictors(subset).replace([np.inf, -np.inf], np.nan)
    lower, upper = raw.quantile(.01), raw.quantile(.99)
    active = lower.index[upper.gt(lower)]
    middle = raw[active].median()
    x = raw[active].clip(lower[active], upper[active], axis=1).fillna(middle)
    weights = weighted_windows(subset)
    payoff = subset[list(CHOICE.PAYOFFS)].clip(-PAYOFF_CAP_PCT, PAYOFF_CAP_PCT)
    with threadpool_limits(limits=1):
        scale = StandardScaler().fit(x, sample_weight=weights)
        train = scale.transform(x)
        probability = LogisticRegression(C=.08, max_iter=400).fit(train[informative], long_win.loc[informative], sample_weight=weights.loc[informative])
        net = Ridge(alpha=40.).fit(train, payoff.long_net_pct - payoff.short_net_pct, sample_weight=weights)
    return (scale, probability, net, lower[active], upper[active], middle), {
        "disagreements": len(subset), "single_winner": int(informative.sum()), "long_only": int((long_win & ~short_win).sum()),
        "short_only": int((short_win & ~long_win).sum()), "disagreements_by_regime": subset.market_regime.value_counts().to_dict()}


def adjust(rows, model):
    scaler, probability, net, lower, upper, middle = model
    scored = predictors(rows).loc[:, lower.index].replace([np.inf, -np.inf], np.nan).clip(lower, upper, axis=1).fillna(middle)
    with threadpool_limits(limits=1):
        design = scaler.transform(scored)
        p_long = pd.Series(probability.predict_proba(design)[:, 1], index=rows.index)
        long_net_advantage = pd.Series(net.predict(design), index=rows.index)
    split = differing(rows)
    original = reliability.long_share(rows)
    raw_long = rows.long_probability.ge(rows.short_probability)
    proposed_long = p_long.ge(.5)
    raw_share = original.where(~split, original.where(original.ge(.5).eq(raw_long), 1. - original))
    choose_win = original.where(~split, p_long)
    choose_value = original.where(~(split & proposed_long.eq(long_net_advantage.ge(0.))), p_long)
    return exclusive.remap(rows, {METHODS[0]: raw_share, METHODS[1]: choose_win, METHODS[2]: choose_value,
                                  "exclusive": original}).assign(disagreement=split)


def compare(rows, method, floor):
    comparison = exclusive.compare(rows, method, floor)
    chosen = CHOICE.choose(rows, method, TARGET, False)
    anchor = CHOICE.choose(rows, BASE, TARGET, False)
    eligible = anchor.admitted & exclusive.experiment.opportunity(rows).ge(floor)
    changed = eligible & chosen.verdict.ne(anchor.verdict)
    flipped = chosen.loc[changed, "net_pct"] - anchor.loc[changed, "net_pct"]
    anchored = comparison["on_original_same_clocks"]
    stable_gain = bool(anchored["omit_month_net_delta_pct"] and min(anchored["omit_month_net_delta_pct"].values()) > 0.
                       and len(flipped) and float(flipped.sum() - max(0., flipped.max())) > 0.)
    return {**comparison, "disagreements": int(rows.disagreement.sum()), "baseline_eligible_disagreements": int((rows.disagreement & eligible).sum()),
            "changed_below_55": int((changed & chosen.probability.lt(TARGET)).sum()),
            "net_delta_without_largest_direction_improvement_pct": float(flipped.sum() - max(0., flipped.max())) if len(flipped) else 0.,
            "passes_55_net_score_and_same_clock_gain": bool(comparison["passes_with_same_count_improvement"] and stable_gain)}


def evaluate(rows):
    scopes = {"all": rows, **{state: rows.loc[rows.market_regime.eq(state)] for state in SCORE.STATES},
              "disagreement": rows.loc[rows.disagreement]}
    return {state: {method: {f"{floor:.2f}": compare(sample, method, floor) for floor in CUTS} for method in (BASE, *METHODS)}
            for state, sample in scopes.items()}


def run():
    parent = SHADOW.load(joblib.load(SHADOW.universe.PLAN)["metadata"])
    if parent is None:
        raise ValueError("Use the registered raw and joint two-leader comparison")
    meta = parent["metadata"]
    source, earlier, held = viability.study_book(meta)
    prior, walks = reliability.historical_predictions(earlier)
    training_receipt = SCORE.fit_receipt(prior, SCORE.REPLAY.BEFORE_2026)
    model, evidence = fit(prior)
    scores = adjust(CHOICE.forecast(parent["model"], held), model)
    results = {name: evaluate(rows) for name, rows in scores.groupby("calendar")}
    passes = {state: [f"{method}/{cut:.2f}" for method in METHODS for cut in CUTS if all(
        part[state][method][f"{cut:.2f}"]["passes_55_net_score_and_same_clock_gain"] for part in results.values())] for state in SCORE.STATES}
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *SHADOW.universe.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "joint_revision": meta["revision"], "fit": {**training_receipt, **evidence},
                     "out_of_time_2025_forecasts": walks, "heldout_results": results, "passes_both_calendars_by_regime": passes,
                     "protocol": ("Fit only when the raw and joint model preferred opposite directions in 2025 monthly out-of-time scores. "
                                  "For the win model use cases with exactly one funded winner. Use all disagreements for the capped net "
                                  "advantage model. Keep the joint any-win and both-win probabilities, candidate pairs, fees, funding and "
                                  "holding time identical. Compare the baseline and trial on fixed eligible clocks and chronological score-floor "
                                  "admissions in both previously used 2026 calendars.")})
    print("Direction disagreements", evidence, "passing both calendars", passes, flush=True)


if __name__ == "__main__":
    run()
