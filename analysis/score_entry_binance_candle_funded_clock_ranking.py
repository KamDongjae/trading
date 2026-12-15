"""Fit funded win probabilities with direct comparisons between actions available at one clock."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_admission_recalibration as admission
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


CAL, SCORE, AUDIT = admission.CAL, admission.SCORE, admission.AUDIT
MODE = admission.returns.REGIME_MODE
OUT = admission.OUT.with_stem("score_entry_binance_candle_funded_clock_ranking")
METHODS = {"same_contract_rank": True, "whole_clock_rank": False}


def ranked_pairs(rows, labels, weights, *, same_contract):
    metadata = rows[["signal_at", "contract"]].reset_index(drop=True)
    actions = pd.concat([
        metadata.assign(action=np.arange(len(rows)) * 2 + side, paid=labels == side + 1)
        for side in range(2)
    ], ignore_index=True)
    winners = actions.loc[actions.paid, ["signal_at", "contract", "action"]]
    losers = actions.loc[~actions.paid, ["signal_at", "contract", "action"]]
    key = ["signal_at", "contract"] if same_contract else ["signal_at"]
    pairs = winners.merge(losers, on=key, suffixes=("_win", "_loss"))
    win = pairs.action_win.to_numpy()
    loss = pairs.action_loss.to_numpy()
    count = pairs.groupby("signal_at").action_win.transform("size").to_numpy()
    clock_weight = pd.Series(weights).groupby(metadata.signal_at).sum()
    mass = pairs.signal_at.map(clock_weight).to_numpy() / count
    return win, loss, mass


def objective(parameters, base, design, labels, weights, penalty, pairs):
    beta = parameters.reshape(design.shape[1], 2)
    probability_log = CAL.fitted_logits(base, design, beta)
    won, lost, mass = pairs
    flat = probability_log[:, 1:].ravel()
    difference = flat[lost] - flat[won]
    loss = (-weights @ probability_log[np.arange(len(labels)), labels]
            + mass @ np.logaddexp(0., difference) + .5 * np.sum(penalty * beta ** 2))

    pair_gradient = np.zeros(flat.shape)
    slopes = mass * expit(difference)
    np.add.at(pair_gradient, won, -slopes)
    np.add.at(pair_gradient, lost, slopes)
    pair_gradient = pair_gradient.reshape(-1, 2)
    probabilities = np.exp(probability_log[:, 1:])
    targets = np.column_stack([labels == 1, labels == 2])
    logit_gradient = (weights[:, None] * (probabilities - targets)
                      + pair_gradient - probabilities * pair_gradient.sum(axis=1, keepdims=True))
    return loss, (design.T @ logit_gradient + penalty * beta).ravel()


def fit(known, *, same_contract):
    anchored = admission.anchored(known)
    base = CAL.prior_logits(anchored)
    design = admission.original_context(anchored, MODE)
    labels = np.select([known.long_net_pct.gt(0.), known.short_net_pct.gt(0.)], [1, 2], default=0)
    weights = weighted_windows(known).to_numpy()
    pairs = ranked_pairs(known, labels, weights, same_contract=same_contract)
    penalty = np.r_[2., np.full(design.shape[1] - 1, 12.)][:, None]
    fitted = minimize(objective, np.zeros(design.shape[1] * 2),
                      args=(base, design, labels, weights, penalty, pairs), jac=True, method="L-BFGS-B")
    if not fitted.success:
        raise RuntimeError(f"Funded within-clock ranking did not converge: {fitted.message}")
    return fitted.x.reshape(-1, 2), len(pairs[0])


def forecasts(known, offered):
    result = {"fixed": CAL.actions(admission.apply_recalibration(offered, admission.fit_recalibration(known)))}
    pair_counts = {}
    for method, same_contract in METHODS.items():
        coefficients, pair_counts[method] = fit(known, same_contract=same_contract)
        result[method] = CAL.actions(admission.apply_recalibration(offered, coefficients))
    return result, pair_counts


def prior_forecasts(earlier):
    seed, predictions, chronology = [], [], {}
    for month, offered, upstream in admission.fixed_snapshots(earlier):
        if seed:
            known = AUDIT.recent(pd.concat(seed, ignore_index=True), month)
            if known.signal_at.nunique() >= 3 * MIN_CALIBRATION:
                rated, pairs = forecasts(known, offered)
                predictions.append(rated)
                chronology[month.isoformat()] = {"upstream_fit": upstream,
                                                  "ranking_fit": SCORE.fit_receipt(known, month),
                                                  "winning_losing_pairs": pairs}
        seed.append(offered)
    if not predictions:
        raise ValueError("Within-clock ranking requires earlier out-of-time scores")
    return pd.concat(seed, ignore_index=True), {
        method: pd.concat([fold[method] for fold in predictions], ignore_index=True)
        for method in predictions[0]
    }, chronology


def select_rules(rated):
    rules = {}
    for regime in SCORE.STATES:
        candidates = []
        for method in METHODS:
            for floor in CAL.contract.pair.CUTS:
                result = admission.compare(rated, method, regime, floor)
                if result["passes_55_profit_and_direction_order"]:
                    gain = min(*result["without_each_month_vs_raw"].values(),
                               *result["without_each_month_vs_fixed"].values())
                    candidates.append((gain, result["paid"]["n"], -floor, method))
        if candidates:
            _, _, floor, method = max(candidates)
            rules[regime] = {"method": method, "cut": -floor}
    return rules


def run():
    source, hashes, upstream, earlier, held = admission.archive.priced_books()
    windows = held.drop_duplicates("signal_at").sort_values("timestamp")
    if windows.timestamp.shift(-1).lt(windows.complete_at).any():
        raise ValueError("Both historical validation calendars must retain disjoint four-hour windows")
    with threadpool_limits(limits=1):
        known, prior, chronology = prior_forecasts(earlier)
        receipt = SCORE.fit_receipt(known, SCORE.REPLAY.BEFORE_2026)
        rules = select_rules(prior)
        print("Within-clock ranking fitted on earlier forecasts", receipt, "frozen rules", rules, flush=True)
        result = {}
        for calendar, offered in held.groupby("calendar"):
            forecasts_at_clock, pairs = forecasts(known, admission.snapshot(earlier, offered))
            book = {state: {method: admission.compare(forecasts_at_clock, method, state, TARGET)
                            for method in METHODS} for state in ("all", *SCORE.STATES)}
            for regime, rule in rules.items():
                book[regime]["prior_rule"] = admission.compare(forecasts_at_clock, state=regime, **rule)
            leaders = admission.FOUR.top(forecasts_at_clock["fixed"], ["probability"])
            book["fixed_55"] = admission.FOUR.metric(leaders.loc[leaders.probability.ge(TARGET)])
            result[calendar] = book
            print(calendar, "training pairs", pairs,
                  {method: (book["all"][method]["paid"]["n"], book["all"][method]["paid"]["win_pct"])
                   for method in METHODS}, flush=True)
    passed = [regime for regime in rules if all(book[regime]["prior_rule"]["passes_55_profit_and_direction_order"]
                                                for book in result.values())]
    keys = ("revision", "expanded_revision", *admission.returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation",
                     "observed_at_kst": kst_now().isoformat(), "sources": hashes, "upstream_fit": upstream,
                     "ranking_fit": receipt, "prior_folds": chronology, "rules_from_2025": rules,
                     "winning_losing_training_pairs": pairs, "by_calendar": result,
                     "passes_both_calendars_by_regime": passed})
    print("Within-clock ranking rules passing both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
