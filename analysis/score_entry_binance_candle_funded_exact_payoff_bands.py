"""Learn seven payoff bands from exact paid Binance returns and test their entry gates."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_exit_paper as paper
import score_entry_binance_candle_funded_expanded_score_blend as blend
import score_entry_binance_candle_funded_proposal_label_training as source
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


SCORE, STUDY, REPLAY = source.score, source.STUDY, source.REPLAY
OUT = source.OUT.with_stem("score_entry_binance_candle_funded_exact_payoff_bands")
BANDS = STUDY.PAYOFF.OUTCOME_BANDS
METHODS = ("original", "registered_labels", "expanded_three_classes", "seven_bands", "seven_bands_positive_net", "regime_positive_net")
NET = ["long_net", "short_net"]


def band_payoffs(training, labels, weights):
    net = training[NET].clip(-STUDY.PAYOFF.CLIP, STUDY.PAYOFF.CLIP)
    mass = weights.groupby(labels).sum().reindex(BANDS)
    mean = net.mul(weights, axis=0).groupby(labels).sum().reindex(BANDS).div(mass, axis=0)
    prior = MIN_CALIBRATION * mass / mass.sum()
    regimes = {}
    for state in SCORE.STATES:
        inside = training.market_regime.eq(state)
        local = weights.loc[inside].groupby(labels).sum().reindex(BANDS, fill_value=0.)
        realized = net.loc[inside].mul(weights.loc[inside], axis=0).groupby(labels).sum().reindex(BANDS, fill_value=0.)
        regimes[state] = (realized + mean.mul(prior, axis=0)).div(local + prior, axis=0)
    return mean, regimes


def forecasts(base, extra, held, boundary, registered=None):
    enlarged = pd.concat([base, extra], ignore_index=True)
    proof = SCORE.fit_receipt(enlarged, boundary)
    if held.signal_at.lt(boundary).any():
        raise ValueError("Payoff estimates must be fixed before the first evaluation signal")
    labels = pd.Series(STUDY.PAYOFF.payoff_bands(enlarged.long_net, enlarged.short_net), index=enlarged.index)
    weights = weighted_windows(enlarged)
    if set(labels) != set(BANDS):
        raise ValueError("All seven exact paid outcomes must be represented in the earlier data")
    pooled, regimes = band_payoffs(enlarged, labels, weights)
    fit = SCORE.expansion.fit_label_model
    controls = {"registered_labels": registered if registered is not None else fit(base, "funded_label"),
                "expanded_three_classes": fit(enlarged, "funded_label")}
    magnitude = fit(enlarged.assign(paid_band=labels), "paid_band", sample_weight=weights, classes=BANDS)
    if tuple(magnitude.classes_) != BANDS:
        raise ValueError("The band probabilities must remain in signed return order")
    with threadpool_limits(limits=1):
        fields = held[SCORE.expansion.FEATURES]
        outcome = magnitude.predict_proba(fields)
        methods = {"original": held, **{name: SCORE.AUDIT.revised(held, trained.predict_proba(fields)) for name, trained in controls.items()}}
    three = np.column_stack([outcome[:, 3], outcome[:, 4:].sum(axis=1), outcome[:, :3].sum(axis=1)])
    candidate = SCORE.AUDIT.revised(held, three)
    columns = np.where(candidate.verdict.eq("LONG"), 0, 1)
    global_net = (outcome @ pooled.to_numpy())[np.arange(len(candidate)), columns]
    regime_gains = np.stack([regimes[state].to_numpy() for state in held.market_regime])
    local_net = np.einsum("bi,bij->bj", outcome, regime_gains)[np.arange(len(candidate)), columns]
    methods.update({"seven_bands": candidate, "seven_bands_positive_net": candidate.loc[global_net > 0.],
                    "regime_positive_net": candidate.loc[local_net > 0.]})
    return methods, {**proof, "positions_by_band": {str(k): int(v) for k, v in labels.value_counts().sort_index().items()},
                     "pooled_band_mean_net_pct": {str(k): v for k, v in pooled.to_dict("index").items()}}


def evaluate(reference, forecasts_by_method, rules):
    tested = {name: REPLAY.assess(reference, offered, offered.loc[offered.probability.ge(TARGET)])
              for name, offered in forecasts_by_method.items()}
    options, orders = [], []
    for state, rule in rules.items():
        chosen = rule["earlier_model_and_cut"]
        if chosen:
            offered = forecasts_by_method[chosen["model"]]
            offered = offered.loc[offered.market_regime.eq(state)]
            options.append(offered)
            orders.append(offered.loc[offered.probability.ge(chosen["cut"])])
    visible = pd.concat(options) if options else reference.iloc[:0]
    accepted = pd.concat(orders) if orders else reference.iloc[:0]
    tested["earlier_selected"] = REPLAY.assess(reference, visible, accepted)
    return tested


def run():
    settings, hashes, _, original, pool = SCORE.study_data()
    early, calibration, test, timeline = SCORE.chronological_sets(original, pool)
    extra, coverage, refs = source.proposal_labels(pool, settings)
    early_extra = extra.loc[(extra.complete_at + REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(REPLAY.BEFORE_2025)]
    compare_2025, early_fit = forecasts(early, early_extra, calibration, REPLAY.BEFORE_2025)
    rules = REPLAY.choose_rules(compare_2025)
    _, parent, _ = SCORE.expansion.TOP.pairs.inputs(SCORE.expansion.TOP.pairs.paper.PLAN)
    locked = paper.load(parent["metadata"])
    if locked is None or locked["metadata"]["expanded_training_sha256"] != hashes["expanded_training_sha256"]:
        raise ValueError("The registered comparison must retain the frozen exact-label score")
    gap, gap_sha = blend.newly_priced(parent, locked)
    held = pd.concat([test, gap], ignore_index=True).sort_values("timestamp")
    if held.timestamp.shift(-1).lt(held.complete_at).any():
        raise ValueError("All held-out outcomes need separate 4h settlement windows")
    estimates, held_fit = forecasts(pool, extra, held, REPLAY.BEFORE_2026, registered=locked["model"])
    baseline_raw = source.OUT.read_bytes()
    baseline = json.loads(baseline_raw)
    if baseline["status"] != "settled" or any(baseline[key] != settings[key] for key in ("revision", *SCORE.COSTS)):
        raise ValueError("Compare with the published exact three-outcome fit on the same costs")
    results = {}
    for scope, rows in held.groupby("scope"):
        forecasts_by_method = {name: model.loc[model.index.isin(rows.index)] for name, model in estimates.items()}
        fixed = evaluate(rows, forecasts_by_method, rules)
        for method, prior_method in (("registered_labels", "registered_training"), ("expanded_three_classes", "with_proposals")):
            paid = fixed[method]["selected"]["verified"]
            reference = baseline["heldout_results"][scope]["fixed"][prior_method]["selected"]["verified"]
            if not all(np.isclose(paid[key], reference[key], rtol=0., atol=1e-10) for key in ("n", "wins", "sum_net_pct")):
                raise ValueError("The prior three-outcome controls must preserve their paid decisions")
        regimes = {state: evaluate(rows.loc[rows.market_regime.eq(state)],
                                   {name: model.loc[model.market_regime.eq(state)] for name, model in forecasts_by_method.items()}, rules)
                   for state in SCORE.STATES}
        results[scope] = {"fixed": fixed, "by_regime": regimes}
    if set(results) != {"disjoint_archive", "top_sides", "unrecorded_disagreements"}:
        raise ValueError("Use both independently settled full calendars and the separate disagreement set")

    methods = (*METHODS, "earlier_selected")
    passes = [name for name in methods if all(item["fixed"][name]["passes_score_win_and_profit"] for item in results.values())]
    regimes = {state: [name for name in methods if all(item["by_regime"][state][name]["passes_score_win_and_profit"]
                                                      for item in results.values())] for state in SCORE.STATES}
    write_json(OUT, {**settings, "status": "settled", "observed_at_kst": kst_now().isoformat(),
                     "sources": {**hashes, **refs, "new_disagreements_sha256": gap_sha,
                                 "three_outcome_baseline_sha256": sha256(baseline_raw).hexdigest()}, "proposal_coverage": coverage,
                     "fit": {"before_2025": early_fit, "before_2026": held_fit, "calibration": timeline["rule_evidence"]},
                     "prior_rules": rules, "heldout_results": results, "passes_all_samples": passes, "passes_all_samples_by_regime": regimes,
                     "protocol": "Fit multinomial scores from earlier exact paid outcomes. The seven-band version distinguishes three "
                                 "positive sizes per direction using the original zero, three and eight percent boundaries. The common "
                                 "55-point floor retains the likeliest profitable side. Compare the floor alone with requiring positive "
                                 "earlier-fitted expected net payout, pooled or shrunk by market regime. All rules use the same candidate "
                                 "clock, four-hour return, fee, slippage and paid funding."})
    print("Paid bands and repeated passing policies", held_fit["positions_by_band"], passes, regimes, flush=True)


if __name__ == "__main__":
    run()
