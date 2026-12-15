"""Compare direct three-outcome scores and their regime-specific admission rules."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_entry_price_limit as limits
from score_entry_binance_hourly_2026 import OUTPUT as MARKET_COVERAGE, robust_cut
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


movement = limits.movement
coverage = movement.coverage
minute = limits.minute
execution = limits.execution
OUTPUT = limits.archive.ROOT / "results/score_entry_binance_candle_direct_regime.json"
BASE_FEATURES = list(dict.fromkeys(movement.MOVEMENT_FEATURES + movement.DIRECTION_FEATURES))
PREFILL_FEATURES = ["prefill_move_pct", "prefill_market_pct", "prefill_move_aligned_with_shock_pct"]


def prefill_inputs(rows, frames):
    fourth = rows.signal_at + pd.Timedelta(minutes=limits.START_MINUTE - limits.PREFILL_LEAD_MINUTES - 1)
    second = rows.signal_at + pd.Timedelta(minutes=1)
    days = (fourth - minute.KST).dt.strftime("%Y-%m-%d")
    if not days.equals((second - minute.KST).dt.strftime("%Y-%m-%d")):
        raise ValueError("The hourly signal and prefill bars must share one UTC archive date")
    records = []
    for index, symbol, day, start, end in zip(rows.index, rows.contract, days, second, fourth, strict=True):
        symbol_day = frames[(symbol, day)]
        market_day = frames[(limits.confirmation.MARKET, day)]
        quotes = np.array([symbol_day.at[start, "close"], symbol_day.at[end, "close"],
                           market_day.at[start, "close"], market_day.at[end, "close"]], dtype=float)
        if not (np.isfinite(quotes).all() and (quotes > 0).all()):
            continue
        t2, t4, m2, m4 = quotes
        records.append((index, 100 * (t4 / t2 - 1), 100 * (m4 / m2 - 1)))
    tape = pd.DataFrame.from_records(records, columns=["row", "prefill_move_pct", "prefill_market_pct"]).set_index("row")
    joined = rows.join(tape, how="inner", validate="one_to_one")
    shock = joined.market_regime.map({"surge": 1, "crash": -1}).fillna(0)
    return joined.assign(prefill_move_aligned_with_shock_pct=joined.prefill_move_pct * shock)


def fit_direct(training, columns):
    target = np.select([training.long_net_pct.gt(0), training.short_net_pct.gt(0)], ["LONG", "SHORT"], default="FLAT")
    if len(set(target)) != 3 or (training.long_net_pct.gt(0) & training.short_net_pct.gt(0)).any():
        raise ValueError("The direct model requires mutually exclusive cost-adjusted outcomes of all three types")
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                          StandardScaler(), LogisticRegression(C=.10, max_iter=300))
    weights = weighted_windows(training)
    model.fit(training[columns], target, logisticregression__sample_weight=weights / weights.mean())
    return model


def direct_probabilities(model, validation, columns):
    probabilities = pd.DataFrame(model.predict_proba(validation[columns]), index=validation.index, columns=model.classes_)
    return probabilities[["LONG", "SHORT"]].rename(columns={"LONG": "long_probability", "SHORT": "short_probability"})


def direct(training, validation, columns):
    return direct_probabilities(fit_direct(training, columns), validation, columns)


def choose_direction(rows, probabilities):
    long = probabilities.long_probability.ge(probabilities.short_probability)
    return rows.assign(long_probability=probabilities.long_probability, short_probability=probabilities.short_probability,
                       probability=probabilities.max(axis=1), verdict=long.map({True: "LONG", False: "SHORT"}),
                       net_pct=rows.long_net_pct.where(long, rows.short_net_pct))


def approvals(source):
    return {state: robust_cut(source.loc[source.market_regime.eq(state)]) for state in movement.REGIMES}


def apply_approvals(rows, rules):
    cuts = rows.market_regime.map({state: item["cut"] if item is not None else np.nan for state, item in rules.items()})
    return rows.loc[rows.probability.ge(cuts)]


def walk_forward(scored, future):
    log, picks = [], []
    for month, rows in future.groupby("block_start", sort=True):
        known = scored.loc[scored.complete_at.lt(month) & scored.signal_at.ge(month - pd.DateOffset(months=12))]
        cuts = approvals(known)
        picks.append(apply_approvals(rows, cuts))
        log.append({"month_kst": month.isoformat(), "latest_known_outcome_kst": known.complete_at.max().isoformat() if len(known) else None,
                    "market_rules": cuts})
    return (pd.concat(picks) if picks else future.iloc[:0]), log


def measure(rows):
    def subset(group):
        report = execution.report_sample(group)
        return {name: report[name] for name in ("one_position", "holdout_55_profit_and_omissions", "omit_signal_month", "by_side_and_regime")}

    return {"portfolio": subset(rows), "regimes": {state: subset(rows.loc[rows.market_regime.eq(state)]) for state in movement.REGIMES}}


def scores_by_state(rows):
    entries = {}
    for state in movement.REGIMES:
        group = rows.loc[rows.market_regime.eq(state)]
        sides = {side: score_win_order(group.assign(net_pct=group[f"{side}_net_pct"]), f"{side}_probability", ("block_start",))
                 for side in ("long", "short")}
        entries[state] = {"count": len(group), "maximum_chosen_probability": float(group.probability.max()) if len(group) else None,
                          "same_month_and_direction_order": score_win_order(group, "probability", ("block_start", "verdict")),
                          "long_and_short_order_on_all_clocks": sides}
    return entries


def candidate_funnel(rows, raw_candidates, offers, validation):
    raw = raw_candidates.loc[raw_candidates.timestamp.dt.year.eq(2026) & raw_candidates.verdict.eq("LONG")]
    raw = raw.drop_duplicates(["timestamp", "market_regime"])
    full_hours = json.loads(MARKET_COVERAGE.read_text(encoding="utf-8"))["coverage"]["2026"]["candles_by_regime"] if MARKET_COVERAGE.is_file() else {}
    future = validation.loc[validation.signal_at.ge(limits.END)]
    stages = {"guarded_long_origin_hours": raw, "regime_score_and_slot_hours": offers.loc[offers.timestamp.dt.year.eq(2026)],
              "complete_minute_quotes": rows.loc[rows.signal_at.ge(limits.END)], "paired_model_inputs": future,
              "two_stage_fixed_55": future.loc[future.probability.ge(TARGET)],
              "fixed_55_and_prefill_confirmed": future.loc[future.probability.ge(TARGET) & (
                  limits.long_short_sign(future) * future.prefill_move_pct).ge(.50 - 1e-10)]}
    counts = {name: batch.market_regime.value_counts() for name, batch in stages.items()}
    return {state: {"classified_market_hours": full_hours.get(state), **{name: int(v.get(state, 0)) for name, v in counts.items()}}
            for state in movement.REGIMES}


def compare(scored):
    earlier = scored.loc[scored.complete_at.lt(limits.END)]
    future = scored.loc[scored.signal_at.ge(limits.END)]
    rules = approvals(earlier)
    monthly, choices = walk_forward(scored, future)
    return {"calibration_rules": rules, "calibration_fixed_55": measure(earlier.loc[earlier.probability.ge(TARGET)]),
            "monthly_decisions": choices, "holdout_scores_by_regime": scores_by_state(future),
            "policies": {"fixed_55": measure(future.loc[future.probability.ge(TARGET)]),
                         "frozen_2025_h2_rules": measure(apply_approvals(future, rules)), "monthly_regime_rules": measure(monthly)}}


def matched_direction_comparison(reference, rivals):
    fixed = execution.DISJOINT(reference.loc[reference.probability.ge(TARGET)])
    slots = {"portfolio": fixed.index, **{state: fixed.loc[fixed.market_regime.eq(state)].index for state in movement.REGIMES}}
    return {name: {state: observed_target(pred.loc[indices, "net_pct"]) for state, indices in slots.items()}
            for name, pred in {"two_stage": reference, **rivals}.items()}


def matched_at_new_clocks(reference, rival):
    admitted = rival.loc[rival.probability.ge(TARGET)]
    scopes = {"portfolio": admitted, **{state: admitted.loc[admitted.market_regime.eq(state)] for state in movement.REGIMES}}
    result = {}
    for state, source in scopes.items():
        chosen = execution.DISJOINT(source)
        prior = reference.loc[chosen.index]
        if not prior.timestamp.equals(chosen.timestamp):
            raise ValueError("Side comparisons must use the same entry timestamps")
        difference = chosen.net_pct - prior.net_pct
        months = sorted(chosen.block_start.unique())
        result[state] = {"new_direction": observed_target(chosen.net_pct), "two_stage_direction": observed_target(prior.net_pct),
                         "directions_changed": int(chosen.verdict.ne(prior.verdict).sum()), "net_delta_pct": float(difference.sum()),
                         "net_delta_leaving_each_month_pct": {month.date().isoformat(): float(difference[chosen.block_start.ne(month)].sum())
                                                               for month in months}}
    return result


def main():
    offers, _, revisions, fingerprint = coverage.candidate_book()
    orig, frames, lookup, sources = minute.load_quote_windows(offers, market_contract=limits.confirmation.MARKET)
    complete, price_gaps, feature_gaps = movement.assemble(orig, frames, lookup)
    paired = prefill_inputs(complete, frames)
    original_train = complete.loc[complete.complete_at.lt(movement.CALIBRATION)]
    training = paired.loc[paired.complete_at.lt(movement.CALIBRATION)]
    future = paired.loc[paired.signal_at.ge(movement.CALIBRATION)]
    with threadpool_limits(limits=4):
        reference = movement.score_direction(movement.fit_models(original_train), future)
        predictions = {"direct_same_information": direct(training, future, BASE_FEATURES),
                       "direct_prefill": direct(training, future, BASE_FEATURES + PREFILL_FEATURES)}
    if not len(future) or training.complete_at.max() >= future.signal_at.min():
        raise ValueError("Comparison must only predict signals after training outcomes are complete")
    base = choose_direction(future, reference[["long_probability", "short_probability"]])
    rivals = {name: choose_direction(future, probability) for name, probability in predictions.items()}
    raw = joblib.load(coverage.study.CACHE)["rows"]
    funnel = candidate_funnel(complete, raw, offers, base)
    result = {name: compare(rows) for name, rows in {"two_stage": base, **rivals}.items()}
    holdout = base.loc[base.signal_at.ge(limits.END)]
    holdout_rivals = {name: rows.loc[holdout.index] for name, rows in rivals.items()}
    write_json(OUTPUT, {"stage": "chronological_direct_net_win_and_market_regime_cuts", "source_coverage": sources,
                        "price_gaps": len(price_gaps), "first_two_minute_feature_gaps": len(feature_gaps),
                        "missing_prefill_features": len(complete) - len(paired), "candle_revisions": revisions,
                        "candidate_fingerprint": fingerprint, "2026_funnel": funnel, "models": result,
                        "same_signal_time_side_comparison_2026": matched_direction_comparison(holdout, holdout_rivals),
                        "direction_comparison_on_direct_model_admissions_2026": {name: matched_at_new_clocks(holdout, rows)
                                                                                for name, rows in holdout_rivals.items()},
                        "fee_per_side": limits.archive.FEE, "slippage_per_side": limits.archive.SLIP,
                        "entry_delay_minutes": limits.START_MINUTE, "holding_minutes": minute.HOLD_MINUTES,
                        "sample_sizes": {"training": len(training), "calibration": len(future) - len(holdout), "2026": len(holdout)},
                        "protocol": ("On the same frozen candle-derived opportunity clocks, fit a three-outcome model for long wins, "
                                     "short wins, and costs not covered by either side using only settled first-half 2025 trades. Compare it "
                                     "with the existing two-stage model and with a three-outcome model that also reads the fourth completed "
                                     "minute, one minute before the same five-minute modeled entry. Select cutoffs for each market state with "
                                     "the existing robust cutoff method. Freeze on second-half 2025 or refresh monthly using the trailing 12 "
                                     "months of outcomes that actually settled before the decision. Keep one non-overlapping four-hour position "
                                     "across states in portfolio comparisons. Regime-only views use one state in isolation. Compare predicted "
                                     "directions at both the fixed-55 incumbent clocks and each new model's chosen clocks with quotes and the "
                                     "trade count held equal. 2026 is chronological "
                                     "historical evaluation, and may have informed the choice of research question.")})
    print("2026 admission funnel", funnel, flush=True)
    for name, item in result.items():
        for policy, assessment in item["policies"].items():
            value = assessment["portfolio"]["one_position"]
            print(name, policy, value["n"], value["wins"], round(value["sum_net_pct"], 2), flush=True)


if __name__ == "__main__":
    main()
