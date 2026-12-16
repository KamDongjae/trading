"""Test large-loss forecasts on broad Binance candidates at equal funded trade counts."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_extreme_2026 as extremes
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CONFIRMATION_MONTHS, STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


BASE, cross, REF, STUDY = extremes.BASE, extremes.cross, extremes.REF, extremes.STUDY
OUT = cross.OUT.with_stem("score_entry_binance_candle_cross_section_loss_risk")
LARGE_LOSS = -6.
METHOD = BASE.METHODS[1]
RANKS = {"paid_score": 0., "half_loss_penalty": .5, "full_loss_penalty": 1.}
LIMITS = (.15, .20, .25)
PATHS = ("worst_down_move_4h", "worst_up_move_4h", "off_high_12h", "off_low_12h")


def closed_paths(bars):
    change = 100. * np.log(bars.close).diff(4)
    return pd.DataFrame({"worst_down_move_4h": -change.rolling(20).min().clip(upper=0),
                         "worst_up_move_4h": change.rolling(20).max().clip(lower=0),
                         "off_high_12h": 100. * np.log(bars.close.rolling(12).max() / bars.close),
                         "off_low_12h": 100. * np.log(bars.close / bars.close.rolling(12).min())})


def loss_design(rows):
    long = rows.verdict.eq("LONG")
    excursion = rows.worst_down_move_4h.where(long, rows.worst_up_move_4h)
    from_peak = rows.off_high_12h.where(long, rows.off_low_12h)
    return np.column_stack([BASE.design(rows, True), np.tanh(excursion / 12.), np.tanh(from_peak / 8.),
                            rows.original_direction, rows.initial_score])


def forecast(earlier, offered):
    labels = earlier.net_pct.le(LARGE_LOSS)
    risk_model = LogisticRegression(C=.12, max_iter=500).fit(loss_design(earlier), labels, sample_weight=weighted_windows(earlier))
    scored = BASE.forecast(earlier, offered, METHOD)
    risk = risk_model.predict_proba(loss_design(offered))[:, 1]
    unconditional = float(np.average(labels, weights=weighted_windows(earlier)))
    # Funding can cause a large loss even when the raw direction was correct. Bound the independently fitted
    # tail by the chance of a nonwin so the combined score remains coherent.
    bounded = np.minimum(risk, 1. - scored.probability)
    return scored.assign(tail_risk=bounded, historical_tail_rate=unconditional,
                         **{name: scored.probability - penalty * bounded for name, penalty in RANKS.items()})


def outcome(rows):
    return {**BASE.performance(rows), "large_net_losses": int(rows.net_pct.le(LARGE_LOSS).sum())}


def matched_sample(scope, selected, comparator):
    reference = BASE.take_budget(scope, selected, comparator)
    left, right = outcome(reference), outcome(selected)
    months = sorted(selected.block_start.unique())
    omissions = {}
    for month in months:
        a = reference.loc[reference.block_start.ne(month)]
        b = selected.loc[selected.block_start.ne(month)]
        omissions[month.isoformat()] = {"net_delta_pct_points": float(b.net_pct.sum() - a.net_pct.sum()),
                                         "losses_avoided": int(a.net_pct.le(0.).sum() - b.net_pct.le(0.).sum()),
                                         "large_losses_avoided": int(a.net_pct.le(LARGE_LOSS).sum() - b.net_pct.le(LARGE_LOSS).sum())}
    absolute = cross.stable_paid(selected, "net_pct")[2]
    trimmed = selected.drop(selected.net_pct.idxmax()) if len(selected) else selected
    return {"positions_per_arm": len(selected), "selected": right, "baseline": left,
            "different_positions": int((~selected.index.isin(reference.index)).sum()),
            "net_delta_pct_points": right["funded"]["sum_net_pct"] - left["funded"]["sum_net_pct"],
            "losses_avoided": right["funded"]["wins"] - left["funded"]["wins"],
            "large_losses_avoided": left["large_net_losses"] - right["large_net_losses"], "omit_each_month": omissions,
            "passes": bool(absolute and observed_target(trimmed.net_pct)["meets_55_and_positive_net_in_this_sample"]
                           and len(months) >= MIN_CONFIRMATION_MONTHS and all(
                               row["net_delta_pct_points"] > 0. and row["losses_avoided"] > 0. and row["large_losses_avoided"] >= 0
                               for row in omissions.values()))}


def evaluate(rows):
    reference = rows.loc[rows.initial_score.ge(TARGET)]
    currently_admitted = rows.loc[rows.probability.ge(TARGET)]
    fixed = {method: matched_sample(rows, BASE.take_budget(rows, reference, method), "initial_score") for method in RANKS}
    calibrated_outcome = fixed["paid_score"]["selected"]
    for method, report in fixed.items():
        selected = report["selected"]
        report["vs_calibrated_score"] = {
            "net_delta_pct_points": selected["funded"]["sum_net_pct"] - calibrated_outcome["funded"]["sum_net_pct"],
            "wins_added": selected["funded"]["wins"] - calibrated_outcome["funded"]["wins"],
            "large_losses_avoided": calibrated_outcome["large_net_losses"] - selected["large_net_losses"],
        }
    absolute = {f"{limit:.2f}": matched_sample(rows, currently_admitted.loc[currently_admitted.tail_risk.le(limit)], "paid_score")
                for limit in LIMITS}
    tail_label = rows.net_pct.le(LARGE_LOSS)
    forecast_error = {"trained_base_rate": float(np.square(rows.historical_tail_rate - tail_label).mean()),
                      "estimated_tail_probability": float(np.square(rows.tail_risk - tail_label).mean())} if len(rows) else {}
    return {"available": len(rows), "unfiltered_at_55": outcome(currently_admitted), "tail_forecast_error": forecast_error,
            "original_55_monthly_trade_count": fixed, "risk_veto_with_55_floor": absolute}


def scope_by_regime(book):
    reports = {}
    for side in cross.SIDES:
        direction = book.loc[book.verdict.eq(side)]
        reports[side] = {state: evaluate(direction if state == "all" else direction.loc[direction.market_regime.eq(state)])
                         for state in ("all", *STATES)}
    return reports


def walk(earlier, later):
    outcomes = []
    for first, end in zip(BASE.FOLDS[:-1], BASE.FOLDS[1:], strict=True):
        train = earlier.loc[extremes.monthly.position_boundary(earlier, first)]
        held = earlier.loc[earlier.signal_at.ge(first) & extremes.monthly.position_boundary(earlier, end)]
        outcomes.append(forecast(train, held))
    older = pd.concat(outcomes, ignore_index=True)
    trial = forecast(earlier, later)
    earlier_groups = scope_by_regime(older)
    independent = {cohort: scope_by_regime(rows) for cohort, rows in trial.groupby("cohort", sort=True)}
    candidate_rules = {}
    for side, states in earlier_groups.items():
        for state in STATES:
            rules = [(cut, result) for cut, result in states[state]["risk_veto_with_55_floor"].items() if result["passes"]]
            if rules:
                limit, evidence = max(rules, key=lambda choice: choice[1]["positions_per_arm"])
                held = {cohort: groups[side][state]["risk_veto_with_55_floor"][limit] for cohort, groups in independent.items()
                        if groups[side][state]["available"]}
                candidate_rules[f"{side}/{state}"] = {"max_risk": float(limit), "earlier": evidence, "independent": held}
    fields = [*BASE.FIELDS, "tail_risk", *RANKS]
    scores = cross.RECORD(trial.sort_values(REF.KEYS), fields)
    return {"prior_out_of_time": earlier_groups, "independent": independent, "candidate_rules": candidate_rules,
            "mature_2025": outcome(earlier), "sealed_scores_2026": scores, "scores_sha256": STUDY.proof_hash(scores)}


def main():
    earlier, later, reference, leaders, hashes, settings = BASE.sources()
    calibration_bytes, extreme_bytes = (path.read_bytes() for path in (BASE.OUT, extremes.OUT))
    calibration, tail = map(json.loads, (calibration_bytes, extreme_bytes))
    calibration_sha = sha256(calibration_bytes).hexdigest()
    if (calibration["status"] != "historical_validation" or calibration["sources"] != hashes or tail["status"] != "settled"
            or tail["sources"] != {**hashes, "funded_calibration_sha256": calibration_sha}
            or STUDY.proof_hash({key: tail[key] for key in ("clocks", "plan")}) != tail["seal_sha256"]):
        raise ValueError("Use the exact earlier quotes and the originally sealed, disjoint 2026 regimes")
    pinned = BASE.history.check_plan(earlier)
    books = {side: rows.loc[rows.probability.ge(BASE.FLOOR)] for side, rows in pinned.items()}
    added = REF.PARSE(pd.DataFrame(tail["plan"][extremes.METHODS[0]]))
    fit, held = BASE.combined_books(earlier, later, reference, leaders, books, calibration, additional_later=added,
                                   extra_receipts=tail["new_exact_receipts"], supplemental=closed_paths, extra_fields=PATHS)
    if not extremes.monthly.position_boundary(fit, REF.START).all() or held.signal_at.min() < REF.START:
        raise ValueError("Fit and holdout must use different calendar years and mature exact funding receipts")
    study = walk(fit, held)
    for cohort, scores in study["independent"].items():
        print(cohort, {side: {rank: (item["selected"]["funded"]["n"], item["selected"]["funded"]["wins"],
                                    item["net_delta_pct_points"], item["large_losses_avoided"])
                              for rank, item in states["all"]["original_55_monthly_trade_count"].items()}
                       for side, states in scores.items()}, flush=True)
    write_json(OUT, {**settings, **study, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": {**hashes, "funded_calibration_sha256": calibration_sha, "extreme_2026_sha256": sha256(extreme_bytes).hexdigest()},
                     "large_loss_net_pct": LARGE_LOSS, "scope": "Fit a 4h loss-tail probability only on earlier funded outcomes, using the "
                                "original candidate and prices known before its signal. Compare probability ranking and a loss-tail "
                                "penalty at the same monthly counts. The separate veto path keeps the original calibrated 55% score "
                                "floor. Equal-count diagnostics do not authorize a below-floor entry. Regime holdouts were already used "
                                "to evaluate other scoring approaches, and all 2026 outcomes are excluded from fitting."})


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
