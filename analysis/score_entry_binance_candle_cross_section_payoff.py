"""Check whether conditional gains and losses improve a four-hour funded ranking."""

import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_extreme_2026 as extremes
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


BASE, cross, REF, STUDY, monthly = extremes.BASE, extremes.cross, extremes.REF, extremes.STUDY, extremes.monthly
OUT = cross.OUT.with_stem("score_entry_binance_candle_cross_section_payoff")
METHOD = BASE.METHODS[1]
ESTIMATES = ("expected_net_two_outcomes", "expected_net_by_price_direction")
SIZE_FIELDS = ("estimated_gain", "estimated_loss", "estimated_right_direction_loss", "estimated_wrong_direction_loss")


def design(rows):
    scale = (2. * rows.sd24).clip(lower=.5)
    columns = np.column_stack([BASE.design(rows, True), np.log(scale).clip(-3., 3.),
                               2. * rows.original_direction - 1., 2. * rows.initial_score - 1.])
    return columns, scale.to_numpy()


def forecast(known, offered):
    before, scale = design(known)
    after, offered_scale = design(offered)
    # Capping training targets reduces the influence of single outsized receipts. Evaluation uses every actual payout.
    magnitude = (known.net_pct.abs().to_numpy() / scale).clip(.01, 20.)
    winners = known.net_pct.gt(0.).to_numpy()
    direction_hit = known.direction_hit.to_numpy()
    weights = weighted_windows(known).to_numpy()
    subsets = (winners, ~winners, ~winners & direction_hit, ~winners & ~direction_hit)
    if any(not mask.any() for mask in subsets):
        raise ValueError("Each payoff outcome must have earlier settled observations")
    sizes = [GammaRegressor(alpha=.2, max_iter=300, tol=1.e-7).fit(before[mask], magnitude[mask], sample_weight=weights[mask])
             .predict(after) * offered_scale for mask in subsets]
    gain, loss, right_loss, wrong_loss = sizes
    scores = BASE.forecast(known, offered, METHOD)
    win = scores.probability
    direction = scores.direction_probability
    two_outcomes = win * gain - (1. - win) * loss
    three_outcomes = win * gain - (direction - win) * right_loss - (1. - direction) * wrong_loss
    return scores.assign(**dict(zip(SIZE_FIELDS, sizes, strict=True)), **dict(zip(ESTIMATES, (two_outcomes, three_outcomes), strict=True)))


def compare(portfolio, fixed):
    revised, control = BASE.performance(portfolio), BASE.performance(fixed)
    omit = monthly.paired_month_omissions(portfolio, fixed)
    stable = cross.stable_paid(portfolio, "net_pct")[2]
    without_best = portfolio.drop(portfolio.net_pct.idxmax()) if len(portfolio) else portfolio
    funded_without_best = observed_target(without_best.net_pct)
    return {"fixed": control, "payoff": revised, "funded_without_best": funded_without_best,
            "changed_positions": int((~portfolio.index.isin(fixed.index)).sum()),
            "net_delta_pct_points": revised["funded"]["sum_net_pct"] - control["funded"]["sum_net_pct"],
            "losses_avoided": revised["funded"]["wins"] - control["funded"]["wins"], "omit_each_month": omit,
            "passes": bool(stable and len(omit) >= MIN_CONFIRMATION_MONTHS
                           and funded_without_best["meets_55_and_positive_net_in_this_sample"]
                           and all(row["net_delta_pct_points"] > 0. and row["losses_avoided"] > 0 for row in omit.values()))}


def evaluate(rows):
    budget = rows.loc[rows.initial_score.ge(TARGET)]
    fixed = BASE.take_budget(rows, budget, "probability")
    admitted = rows.loc[rows.probability.ge(TARGET)]
    result = {"nominees": len(rows), "fixed_at_55": BASE.performance(admitted), "methods": {}}
    for name in ESTIMATES:
        ranked = BASE.take_budget(rows, budget, name)
        passed = admitted.loc[admitted[name].gt(0.)]
        result["methods"][name] = {
            "same_original_count": compare(ranked, fixed), "positive_payoff_at_55": BASE.performance(passed),
            "positive_payoff_same_count": compare(passed, BASE.take_budget(admitted, passed, "probability")),
            "expected_vs_actual": {"mean_estimate_pct": float(rows[name].mean()), "mean_realized_pct": float(rows.net_pct.mean()),
                "mean_absolute_error_pct": float(rows[name].sub(rows.net_pct).abs().mean())} if len(rows) else {},
        }
    return result


def by_regime(book):
    results = {}
    for side in cross.SIDES:
        rows = book.loc[book.verdict.eq(side)]
        results[side] = {"all": evaluate(rows), **{state: evaluate(rows.loc[rows.market_regime.eq(state)]) for state in STATES}}
    return results


def run(earlier, held, calibration):
    baseline = monthly.fixed_forecasts(calibration, earlier, held.loc[held.cohort.eq(REF.SEPARATE)])
    recent = forecast(earlier, held)
    newer = recent.loc[recent.cohort.eq(REF.SEPARATE)].sort_values(REF.KEYS)
    if not np.allclose(baseline.sort_values(REF.KEYS).probability, newer.probability, atol=1.e-10, rtol=0.):
        raise ValueError("The payoff estimate must preserve the previously calibrated probability score")
    cuts, prior = [], []
    for first, end in zip(BASE.FOLDS[:-1], BASE.FOLDS[1:], strict=True):
        fit = earlier.loc[monthly.position_boundary(earlier, first)]
        test = earlier.loc[earlier.signal_at.ge(first) & monthly.position_boundary(earlier, end)]
        if len(fit) < MIN_CALIBRATION or test.empty:
            raise ValueError("Every calibration fold must precede its scored outcomes")
        prior.append(forecast(fit, test))
        cuts.append({"fit_before_kst": first.isoformat(), "closed_by_kst": end.isoformat(), "fit": len(fit), "scored": len(test)})
    prior_evidence = by_regime(pd.concat(prior, ignore_index=True))
    evidence = {cohort: by_regime(rows) for cohort, rows in recent.groupby("cohort", sort=True)}
    rules = {side: {state: [name for name in ESTIMATES if row["methods"][name]["positive_payoff_same_count"]["passes"]]
                   for state, row in states.items() if state != "all"} for side, states in prior_evidence.items()}
    scores = cross.RECORD(recent.sort_values(REF.KEYS), [*BASE.FIELDS, *SIZE_FIELDS, *ESTIMATES])
    return {"fit_2025_nominees": len(earlier), "chronology": cuts, "prior_out_of_time": prior_evidence, "prior_rules_at_55": rules,
            "independent": evidence, "independent_scores": scores, "scores_sha256": STUDY.proof_hash(scores)}


def main():
    fit, held, calibration, sources, settings = extremes.funded_books()
    result = run(fit, held, calibration)
    for cohort, sides in result["independent"].items():
        for side, states in sides.items():
            counts = {name: (row["same_original_count"]["payoff"]["funded"]["wins"],
                             round(row["same_original_count"]["net_delta_pct_points"], 3))
                      for name, row in states["all"]["methods"].items()}
            print(cohort, side, "matched wins and net deltas", counts, flush=True)
    write_json(OUT, {**settings, **result, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": sources,
                     "scope": "Hold the chosen contract, price direction and win score fixed. Estimate typical gains and losses from "
                     "earlier funded cohorts, separating wrong-direction losses from correct-direction losses that miss their cost hurdle. "
                     "A positive expected payoff gate requires a 55% funded score and prior chronological evidence. Same-count ranking "
                     "is diagnostic. The 2026 cohorts were used for other scoring studies and are held out of these fits."})


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
