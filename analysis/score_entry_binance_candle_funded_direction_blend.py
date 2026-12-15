"""Blend earlier direction forecasts on the same nominated and funded contracts."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_nomination_calibration as nomination
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import read_json, write_json


MONTH, ADMISSION = nomination.month_rank, nomination.ADMISSION
SCORE, AUDIT, CAL = nomination.SCORE, nomination.AUDIT, nomination.CAL
PARENT = nomination.PARENT
MODELS = ("published", "uniform_rank", "balanced_rank")
METHODS = ("pooled_blend", "regime_blend")
KEYS = ["signal_at", "contract"]
REGIME_SHRINK = 24.
OUT = nomination.OUT.with_stem("score_entry_binance_candle_funded_direction_blend")


def conditional_long(long, short):
    chance = long + short
    return (long / chance.where(chance.gt(0.))).fillna(.5)


def nominated(books):
    selected, reference = nomination.build_book(books[PARENT])
    uniform = books["fixed"].drop_duplicates(KEYS).set_index(KEYS)
    uniform_direction = conditional_long(uniform.calibrated_long, uniform.calibrated_short).rename("uniform_rank")
    result = selected.join(uniform_direction, on=KEYS, validate="one_to_one").assign(
        published=conditional_long(*(selected[field] for field in CAL.HEADS)),
        balanced_rank=conditional_long(selected.calibrated_long, selected.calibrated_short))
    if not result[list(MODELS)].apply(lambda x: x.between(0., 1.)).all(axis=None):
        raise ValueError("Each nominated contract needs all three conditional direction forecasts")
    return result, reference


def blend_weights(sample, center, precision):
    features = sample[list(MODELS)].to_numpy().clip(1.e-6, 1. - 1.e-6)
    label = sample.long_pays.to_numpy(dtype=float)
    weight = weighted_windows(sample).to_numpy()
    # Three simplex weights, with the last one set by the first two.
    anchor = features[:, -1]
    spread = features[:, :-1] - anchor[:, None]

    def objective(free):
        full = np.r_[free, 1. - free.sum()]
        predicted = (anchor + spread @ free).clip(1.e-9, 1. - 1.e-9)
        change = full - center
        loss = -weight @ (label * np.log(predicted) + (1. - label) * np.log1p(-predicted))
        gradient = spread.T @ (weight * ((1. - label) / (1. - predicted) - label / predicted))
        return loss + .5 * precision * (change @ change), gradient + precision * (change[:-1] - change[-1])

    limit = {"type": "ineq", "fun": lambda free: 1. - free.sum(), "jac": lambda free: -np.ones(len(free))}
    fitted = minimize(objective, center[:-1], method="SLSQP", jac=True, bounds=[(0., 1.)] * (len(MODELS) - 1),
                      constraints=[limit], options={"ftol": 1.e-9})
    if not fitted.success:
        raise ValueError(f"Direction weights did not converge: {fitted.message}")
    fitted_weights = np.r_[fitted.x, 1. - fitted.x.sum()].clip(0., 1.)
    return fitted_weights / fitted_weights.sum()


def fit(known):
    decisive = known.loc[known.either_pays]
    if not nomination.readiness(known):
        raise ValueError("Directional blending needs both funded outcomes in the prior selection")
    pooled = blend_weights(decisive, np.array([0., 0., 1.]), 4.)
    by_regime = {state: blend_weights(group, pooled, REGIME_SHRINK) for state, group in decisive.groupby("market_regime")}
    return pooled, {state: by_regime.get(state, pooled) for state in SCORE.STATES}


def apply(weights, offered):
    pooled, regimes = weights
    values = offered[list(MODELS)].to_numpy()
    local = np.array([regimes[state] for state in offered.market_regime])
    directions = (values @ pooled, (values * local).sum(axis=1))
    opportunity = offered.calibrated_long + offered.calibrated_short
    return {name: CAL.actions(offered.assign(calibrated_long=opportunity * long, calibrated_short=opportunity * (1. - long)))
            for name, long in zip(METHODS, directions, strict=True)}


def disagreements(selected, state):
    entered = ADMISSION.scope(selected, state)
    entered = entered.loc[entered.probability.ge(TARGET)]
    heads = entered[list(MODELS)]
    nonzero = heads.ne(.5).all(axis=1)
    unanimous = (heads.gt(.5).all(axis=1) | heads.lt(.5).all(axis=1)) & nonzero
    # The alternate view can change the parent direction only where the head signs disagree.
    return {label: nomination.error_breakdown(entered.loc[mask], TARGET)
            for label, mask in (("unanimous", unanimous), ("mixed_or_tied", ~unanimous))}


def prior_replay(prior):
    selected, original = nominated(prior)
    parts, receipts = [], {}
    for month, offered in selected.groupby("block_start", sort=True):
        known = AUDIT.recent(selected, month)
        if nomination.readiness(known):
            references = {name: rows.loc[rows.block_start.eq(month)] for name, rows in original.items()}
            parts.append({**references, **apply(fit(known), offered)})
            receipts[month.isoformat()] = SCORE.fit_receipt(known, month)
    if not parts:
        raise ValueError("Directional blending requires earlier settled training and forecast months")
    return selected, {name: pd.concat([part[name] for part in parts], ignore_index=True) for name in parts[0]}, receipts


def run():
    source, hashes, upstream, earlier, held = ADMISSION.archive.priced_books()
    windows = held[["calendar", "signal_at", "timestamp", "complete_at"]].drop_duplicates().sort_values("timestamp")
    if windows.timestamp.shift(-1).lt(windows.complete_at).any():
        raise ValueError("The direction validation must preserve disjoint four-hour windows")
    previous = read_json(nomination.OUT)
    if previous["sources"] != hashes:
        raise ValueError("The direction blend needs the same prices as the nomination comparison")
    with threadpool_limits(limits=1):
        training, prior, upstream_folds = MONTH.prior_forecasts(earlier)
        known, replay, folds = prior_replay(prior)
        timing = SCORE.fit_receipt(known, SCORE.REPLAY.BEFORE_2026)
        pooled, regimes = weights = fit(known)
        rules = nomination.choose_rules(replay, METHODS)
        print("Pre-2026 direction blend rules", rules, flush=True)
        uniform, _ = MONTH.clock_rank.fit(training, same_contract=True)
        fitted, _ = MONTH.fit(training)
        validation = {}
        for calendar, group in held.groupby("calendar"):
            offered = ADMISSION.snapshot(earlier, group)
            candidates = {name: CAL.actions(ADMISSION.apply_recalibration(offered, beta))
                          for name, beta in {"fixed": uniform, PARENT: fitted[PARENT]}.items()}
            selected, reference = nominated(candidates)
            book = {**reference, **apply(weights, selected)}
            results = {}
            for state in ("all", *SCORE.STATES):
                row = {name: nomination.compare(book, name, state, TARGET) for name in ("fixed", *METHODS)}
                prior_paid = previous["by_calendar"][calendar][state]["fixed"]["paid"]
                if not all(np.isclose(row["fixed"]["paid"][key], prior_paid[key], rtol=0., atol=1.e-10)
                           for key in ("n", "wins", "sum_net_pct")):
                    raise ValueError("The unmodified directions must match the earlier booked outcomes")
                row["direction_head_agreement"] = disagreements(selected, state)
                if state in rules:
                    row["prior_rule"] = nomination.compare(book, state=state, **rules[state])
                results[state] = row
            validation[calendar] = results
            print(calendar, results["all"]["direction_head_agreement"], flush=True)
    passed = [state for state in rules if all(book[state]["prior_rule"]["passes_55_profit_and_direction_order"]
                                               for book in validation.values())]
    serialized = {state: dict(zip(MODELS, values.tolist(), strict=True)) for state, values in regimes.items()}
    keys = ("revision", "expanded_revision", *ADMISSION.returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": hashes, "archive_fit": upstream, "upstream_folds": upstream_folds, "blend_folds": folds,
                     "blend_fit": timing, "pooled_weights": dict(zip(MODELS, pooled.tolist(), strict=True)), "regime_weights": serialized,
                     "rules_from_2025": rules, "by_calendar": validation, "passes_both_calendars_by_regime": passed})
    print("Direction blend rules passing both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
