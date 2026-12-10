"""Test market-state-specific score weights on unchanged Binance archive entries."""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
import score_entry_binance_hourly_2026 as holdout
import score_entry_binance_hourly_outcome_size as data
import score_entry_binance_hourly_transfer as transfer
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import STATES, TARGET, observed_target, score_win_order
from score_entry_relative_strength import RELATIVE, relative_features
from simulation_review import write_json

OUTPUT = archive.ROOT / "results/score_entry_binance_hourly_state_slopes.json"
INTERACTION_INPUTS = ("edge", "direction_prior", "atr_pct", "relative_r4", "relative_r24")
KNOWN_STATE_COLUMNS = [f"state_{state}" for state in STATES if state != "unknown"]
FEATURES = [*archive.FIELDS, *RELATIVE]


def fit_relative_additive(training, weight, relative=RELATIVE):
    columns = [*archive.FIELDS, *relative]
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                          StandardScaler(), LogisticRegression(C=.10, max_iter=300))
    model.fit(training[columns], training.net_pct.gt(0), logisticregression__sample_weight=weight)
    return model, columns


def relative_additive(training, weight, relative=RELATIVE):
    model, columns = fit_relative_additive(training, weight, relative)
    return lambda rows: model.predict_proba(rows[columns])[:, 1]


def state_slopes(training, weight):
    shared = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler())
    slopes = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    shared.fit(training[FEATURES])
    slopes.fit(training[list(INTERACTION_INPUTS)])

    def inputs(x):
        contextual = x[KNOWN_STATE_COLUMNS].to_numpy()[:, :, None] * slopes.transform(x[list(INTERACTION_INPUTS)])[:, None, :]
        # Scale after standardization so the state-specific coefficients have stronger L2 shrinkage.
        return np.column_stack((shared.transform(x[FEATURES]), .35 * contextual.reshape(len(x), -1)))

    model = LogisticRegression(C=.10, max_iter=300).fit(inputs(training), training.net_pct.gt(0), sample_weight=weight)
    return lambda rows: model.predict_proba(inputs(rows))[:, 1]


def shallow_tree(training, weight):
    model = HistGradientBoostingClassifier(max_iter=100, learning_rate=.05, max_depth=3, max_leaf_nodes=8,
                                           min_samples_leaf=35, l2_regularization=4., early_stopping=False,
                                           random_state=7)
    model.fit(training[FEATURES], training.net_pct.gt(0), sample_weight=weight)
    return lambda rows: model.predict_proba(rows[FEATURES])[:, 1]


def fit(rows, estimator):
    models = {}
    for side, group in relative_features(rows).groupby("verdict"):
        weight = weighted_windows(group)
        models[side] = estimator(group, weight / weight.mean())
    return models


def score(rows, models):
    result = rows.assign(probability=np.nan)
    for side, group in relative_features(rows).groupby("verdict"):
        result.loc[group.index, "probability"] = models[side](group)
    return result


def same_count(baseline, new_scores):
    control = baseline.loc[baseline.probability.ge(TARGET)]
    candidate = []
    for (month, state, side), group in control.groupby(archive.CONTEXT):
        pool = new_scores.loc[new_scores.block_start.eq(month) & new_scores.market_regime.eq(state) & new_scores.verdict.eq(side)]
        candidate.append(pool.sort_values(["probability", "timestamp", "ticker"], ascending=[False, True, True]).head(len(group)))
    selected = pd.concat(candidate) if candidate else new_scores.iloc[:0]
    assert len(selected) == len(control)
    return {"baseline": archive.summary(control), "candidate": archive.summary(selected)}


def alignment(rows):
    return {side: score_win_order(rows.loc[rows.verdict.eq(side)], "probability", archive.CONTEXT)
            for side in transfer.SIDES}


def existing_entry_priority(baseline, candidate):
    existing = baseline.loc[baseline.probability.ge(TARGET)]
    old = holdout.disjoint(existing)
    new = holdout.disjoint(existing.assign(probability=candidate.probability.reindex(existing.index)))
    assert old.timestamp.tolist() == new.timestamp.tolist()
    return {"changed_choices": len(new.index.difference(old.index)), "existing_priority": observed_target(old.net_pct),
            "candidate_priority": observed_target(new.net_pct)}


def evaluate(models, ledger):
    calibration = score(ledger[2023], models)
    shift = transfer.transfer_calibration(calibration)
    scored = {year: transfer.apply_calibration(score(ledger[year], models), shift) for year in (2024, 2025, 2026)}
    earlier = pd.concat([scored[2024], scored[2025]], ignore_index=True)
    assert earlier.complete_at.lt(pd.Timestamp("2026-01-01")).all()
    settings = holdout.refreshed_cuts(earlier)
    fixed = archive.cuts(transfer.apply_calibration(calibration, shift))
    annual = {}
    for year, orders in scored.items():
        latest = orders.block_start.max()
        annual[year] = {"frozen_2023_calibration": holdout.diagnose(orders, fixed, latest),
                        "same_count_as_existing_cut": same_count(ledger[year], orders),
                        "same_entry_eligibility_one_slot": existing_entry_priority(ledger[year], orders),
                        "score_order_by_side": alignment(orders)}
        if year == 2026:
            annual[year]["refreshed_before_2026"] = holdout.diagnose(orders, settings, latest)
    return {"entry_log_odds_shift_2023": shift, "cuts_2023": fixed, "cuts_2024_2025": settings, "annual": annual}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    bundle = joblib.load(data.BUNDLE)
    with threadpool_limits(limits=4):
        training, ledger, coverage = data.read_ledger(bundle)
        assert training.complete_at.lt(pd.Timestamp("2023-01-01")).all()
        assert ledger[2023].complete_at.lt(pd.Timestamp("2024-01-01")).all()
        methods = (("relative_additive", relative_additive), ("state_slopes", state_slopes), ("shallow_tree", shallow_tree),
                   ("relative_raw_only", lambda rows, weights: relative_additive(rows, weights, RELATIVE[:2])),
                   ("relative_per_atr_only", lambda rows, weights: relative_additive(rows, weights, RELATIVE[2:])))
        models = {name: fit(training, estimator) for name, estimator in methods}
        results = {name: evaluate(fitted, ledger) for name, fitted in models.items()}
    output = {"stage": "archive_research_only", "reference_score_revision": bundle["revision"], "target_win_rate": TARGET,
              "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP, "coverage": coverage,
              "protocol": "Use the same archived strict signals, earlier nonoverlapping ticker-hour training cohort, V3 forecasts, fills, and costs as the frozen score. Fit each direction separately on fully settled 2021-2022 samples with equal total weight per time bucket. Compare additive logistic, regularized state interactions for selected numeric inputs, and a shallow nonlinear scorer. All three use relative movement and relative movement per ATR. Fit the probability adjustment only on 2023 strict signals. Test the fixed 55 percent cut on 2024-2026, and test a further state and direction cut on 2026 using only outcomes settled in 2024-2025. The equal-count rank comparison within a month, state, and direction is retrospective. Nothing was applied to live entry rules.",
              "component_diagnostic": "After comparing the main variants, evaluate the additive model with each relative-feature pair alone. Their 2026 results are follow-up diagnostics. Also compare score priority using one slot, unchanged original eligibility, and exactly the same entry times.",
              "existing_score_by_direction": {year: alignment(ledger[year]) for year in (2024, 2025, 2026)}, "variants": results}
    write_json(OUTPUT, output)
    for variant, records in results.items():
        for year, value in records["annual"].items():
            item = value["frozen_2023_calibration"]["historical_score_check"]["policies"]["fixed_55"]["all"]
            print(variant, year, item["n"], item["wins"], round(item["sum_net_pct"], 2), flush=True)


if __name__ == "__main__":
    main()
