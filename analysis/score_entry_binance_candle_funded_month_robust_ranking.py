"""Test ranking adjustments that spread training evidence across market-regime months."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_clock_ranking as clock_rank
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


ADMISSION, CAL, SCORE, AUDIT = clock_rank.admission, clock_rank.CAL, clock_rank.SCORE, clock_rank.AUDIT
MODE = clock_rank.MODE
OUT = clock_rank.OUT.with_stem("score_entry_binance_candle_funded_month_robust_ranking")
METHODS = ("balanced_month_rank", "month_regret_rank")
MONTH_SHRINK = 12.
REGRET_TEMPERATURE = .05


def month_weights(known, weights):
    cells = pd.MultiIndex.from_frame(known[["market_regime", "block_start"]])
    groups, labels = pd.factorize(cells)
    total = np.bincount(groups, weights=weights)
    original = pd.Series(total, index=labels.set_names(cells.names).get_level_values("market_regime"))
    average = original.groupby(level=0).transform("mean")
    blended = original * (1. + (average - original) / (original + MONTH_SHRINK))
    balanced = blended * original.groupby(level=0).transform("sum") / blended.groupby(level=0).transform("sum")
    return groups, total, (balanced / original).to_numpy()


def month_losses(parameters, base, design, labels, weights, groups, count, pairs):
    log_probability = CAL.fitted_logits(base, design, parameters.reshape(design.shape[1], 2))
    paid, unpaid, mass = pairs
    score = log_probability[:, 1:].ravel()
    likelihood = -weights * log_probability[np.arange(len(labels)), labels]
    ranking = mass * np.logaddexp(0., score[unpaid] - score[paid])
    return (np.bincount(groups, weights=likelihood, minlength=count)
            + np.bincount(groups[paid // 2], weights=ranking, minlength=count))


def regret_objective(parameters, base, design, labels, weights, penalty, pairs, groups, total, initial_loss):
    loss = month_losses(parameters, base, design, labels, weights, groups, len(total), pairs)
    # A small cell contributes a smaller loss change, even when its average changes sharply.
    support = total + MONTH_SHRINK
    sample_weight = total / total.sum()
    tilted = np.log(sample_weight) + (loss - initial_loss) / (support * REGRET_TEMPERATURE)
    normalizer = logsumexp(tilted)
    multipliers = .5 + .5 * total.sum() * np.exp(tilted - normalizer) / support
    paid, unpaid, mass = pairs
    _, gradient = clock_rank.objective(parameters, base, design, labels, weights * multipliers[groups],
                                       penalty, (paid, unpaid, mass * multipliers[groups[paid // 2]]))
    robust_loss = total.sum() * REGRET_TEMPERATURE * normalizer
    regularization = .5 * np.sum(penalty * parameters.reshape(-1, 2) ** 2)
    return .5 * (loss.sum() + robust_loss) + regularization, gradient


def fit(known):
    anchored = ADMISSION.anchored(known)
    base, design = CAL.prior_logits(anchored), ADMISSION.original_context(anchored, MODE)
    labels = np.select([known.long_net_pct.gt(0.), known.short_net_pct.gt(0.)], [1, 2], default=0)
    weights = weighted_windows(known).to_numpy()
    pairs = clock_rank.ranked_pairs(known, labels, weights, same_contract=True)
    groups, total, balanced = month_weights(known, weights)
    penalty = np.r_[2., np.full(design.shape[1] - 1, 12.)][:, None]
    initial = np.zeros(design.shape[1] * 2)
    initial_loss = month_losses(initial, base, design, labels, weights, groups, len(total), pairs)
    paid, unpaid, mass = pairs
    fitted = {
        "balanced_month_rank": minimize(
            clock_rank.objective, initial, jac=True, method="L-BFGS-B",
            args=(base, design, labels, weights * balanced[groups], penalty, (paid, unpaid, mass * balanced[groups[paid // 2]]))),
        "month_regret_rank": minimize(
            regret_objective, initial, jac=True, method="L-BFGS-B",
            args=(base, design, labels, weights, penalty, pairs, groups, total, initial_loss)),
    }
    if any(not model.success for model in fitted.values()):
        raise RuntimeError("The month-robust ranking did not converge")
    return {name: model.x.reshape(-1, 2) for name, model in fitted.items()}, len(total)


def forecast(known, offered):
    baseline, _ = clock_rank.fit(known, same_contract=True)
    fitted, cells = fit(known)
    return {name: CAL.actions(ADMISSION.apply_recalibration(offered, coefficients))
            for name, coefficients in {"fixed": baseline, **fitted}.items()}, cells


def prior_forecasts(earlier):
    snapshots, predictions, receipts = [], [], {}
    for month, offered, upstream in ADMISSION.fixed_snapshots(earlier):
        if snapshots:
            known = AUDIT.recent(pd.concat(snapshots, ignore_index=True), month)
            if known.signal_at.nunique() >= 3 * MIN_CALIBRATION:
                rated, cells = forecast(known, offered)
                predictions.append(rated)
                receipts[month.isoformat()] = {"upstream_fit": upstream, "ranking_fit": SCORE.fit_receipt(known, month),
                                                "market_regime_month_cells": cells}
        snapshots.append(offered)
    if not predictions:
        raise ValueError("The month-robust comparison needs earlier, out-of-time training forecasts")
    return (pd.concat(snapshots, ignore_index=True),
            {name: pd.concat([fold[name] for fold in predictions], ignore_index=True) for name in predictions[0]}, receipts)


def choose_rules(prior):
    rules = {}
    for state in SCORE.STATES:
        choices = []
        for method in METHODS:
            for cut in CAL.contract.pair.CUTS:
                evidence = ADMISSION.compare(prior, method, state, cut)
                if evidence["passes_55_profit_and_direction_order"]:
                    worst = min(*evidence["without_each_month_vs_raw"].values(), *evidence["without_each_month_vs_fixed"].values())
                    choices.append((worst, evidence["paid"]["n"], -cut, method))
        if choices:
            _, _, cut, method = max(choices)
            rules[state] = {"method": method, "cut": -cut}
    return rules


def run():
    source, hashes, upstream, earlier, held = ADMISSION.archive.priced_books()
    windows = held.drop_duplicates("signal_at").sort_values("timestamp")
    if windows.timestamp.shift(-1).lt(windows.complete_at).any():
        raise ValueError("Month-robust ranking must preserve disjoint four-hour validation windows")
    with threadpool_limits(limits=1):
        training, prior, receipts = prior_forecasts(earlier)
        fit_receipt = SCORE.fit_receipt(training, SCORE.REPLAY.BEFORE_2026)
        rules = choose_rules(prior)
        print("Earlier-fit month-robust gates", rules, flush=True)
        results = {}
        for calendar, offered in held.groupby("calendar"):
            predictions, cells = forecast(training, ADMISSION.snapshot(earlier, offered))
            book = {state: {method: ADMISSION.compare(predictions, method, state, TARGET) for method in METHODS}
                    for state in ("all", *SCORE.STATES)}
            for state, rule in rules.items():
                book[state]["prior_rule"] = ADMISSION.compare(predictions, state=state, **rule)
            baseline = ADMISSION.FOUR.top(predictions["fixed"], ["probability"])
            book["uniform_rank_at_55"] = ADMISSION.FOUR.metric(baseline.loc[baseline.probability.ge(TARGET)])
            book["market_regime_month_cells_in_fit"] = cells
            results[calendar] = book
            print(calendar, {name: (book["all"][name]["paid"]["n"], book["all"][name]["paid"]["win_pct"])
                             for name in METHODS}, flush=True)
    passed = [state for state in rules if all(book[state]["prior_rule"]["passes_55_profit_and_direction_order"]
                                               for book in results.values())]
    keys = ("revision", "expanded_revision", *ADMISSION.returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": hashes, "upstream_fit": upstream, "ranking_fit": fit_receipt, "prior_folds": receipts,
                     "month_shrink": MONTH_SHRINK, "regret_temperature": REGRET_TEMPERATURE, "rules_from_2025": rules,
                     "by_calendar": results, "passes_both_calendars_by_regime": passed})
    print("Month-robust ranking rules passing both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
