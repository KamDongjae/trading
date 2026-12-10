"""Compare native long and short proposals on matched four-hour Binance clocks."""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_long_minute_coverage as cohort
import score_entry_binance_candle_regime_vintage as vintage
import score_entry_binance_candle_minute_movement as movement
from score_entry_binance_hourly_2026 import robust_cut
from score_entry_context import entry_returns
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


OUTPUT = cohort.archive.ROOT / "results/score_entry_binance_candle_two_sided_entries.json"
KEY = ["signal_at", "market_regime"]
SIDES = ("LONG", "SHORT")
ORIGINAL_CALENDAR = "on_original_calendar"
MONOTONIC = ("agreement", "signal_strength", "confirmation_pct")
FEATURES = [*MONOTONIC, "relative_confirmation_pct", "atr_pct", "relative4", "market_strength", "ema_breadth",
            "volume_ratio", "short_origin", *movement.STATE_FEATURES]


def preferred_origins(panel, models, *, threads=4):
    eligible = panel.loc[panel.market_regime.isin(cohort.QUANTILES) & panel.verdict.isin(SIDES)]
    if eligible.empty:
        return eligible
    with threadpool_limits(limits=threads):
        first, second = [cohort.study.score(eligible, item) for item in models]
    scored = cohort.agreement.add_combinations(first, second.probability)
    order = scored.sort_values(["agreement", "ticker", "setup"], ascending=[False, True, True])
    return order.drop_duplicates(["timestamp", "market_regime", "verdict"])


def short_trigger_pairs(later, clock_columns):
    unqualified_long = later.loc[later.verdict.eq("LONG") & ~later.native_tail, clock_columns]
    shorts = later.loc[later.verdict.eq("SHORT") & later.native_tail]
    paired = pd.MultiIndex.from_frame(shorts[clock_columns]).isin(pd.MultiIndex.from_frame(unqualified_long))
    eligible = shorts.loc[paired]
    if eligible.empty:
        return later.iloc[:0]
    independent = pd.concat([cohort.execution.DISJOINT(group) for _, group in
                             eligible.groupby([eligible.timestamp.dt.year, "market_regime"])])
    clocks = pd.MultiIndex.from_frame(independent[clock_columns])
    return later.loc[pd.MultiIndex.from_frame(later[clock_columns]).isin(clocks)]


def opportunities(panel, models, start, *, include_short_only=False, include_overlapping_pairs=False,
                  include_short_trigger_pairs=False, include_single_origins=False):
    if (include_short_trigger_pairs and (include_short_only or include_overlapping_pairs)
            or include_single_origins and (include_short_only or include_overlapping_pairs or include_short_trigger_pairs)):
        raise ValueError("Additional trigger variants require the original paired calendar")
    preferred = preferred_origins(panel, models)
    settled = preferred.loc[preferred.complete_at.lt(start)]
    cut = {(state, side): float(group.agreement.quantile(cohort.QUANTILES[state]))
           for (state, side), group in settled.groupby(["market_regime", "verdict"])}
    if set(cut) != {(state, side) for state in cohort.QUANTILES for side in SIDES}:
        raise ValueError("Both origins need a historical threshold in all five market regimes")
    later = preferred.loc[preferred.timestamp.ge(start)].copy()
    later["side_cut"] = [cut[state, side] for state, side in zip(later.market_regime, later.verdict, strict=True)]
    later = later.assign(native_tail=later.agreement.ge(later.side_cut), probability=later.agreement)
    long_source = later.loc[later.verdict.eq("LONG") & later.native_tail]
    long_book = pd.concat([cohort.execution.DISJOINT(group) for _, group in long_source.groupby([long_source.timestamp.dt.year, "market_regime"])])
    clock_columns = ["timestamp", "market_regime"]
    original = pd.MultiIndex.from_frame(long_book[clock_columns])
    included_long = long_source if include_overlapping_pairs else long_book
    clocks = pd.MultiIndex.from_frame(included_long[clock_columns])
    short_source = later.loc[later.verdict.eq("SHORT")]
    on_long_calendar = pd.MultiIndex.from_frame(short_source[clock_columns]).isin(clocks)
    baseline = pd.concat([included_long, short_source.loc[on_long_calendar]])
    if include_short_only:
        tail = short_source.loc[short_source.native_tail]
        short_book = pd.concat([cohort.execution.DISJOINT(group) for _, group in tail.groupby([tail.timestamp.dt.year, "market_regime"])])
        short_clocks = pd.MultiIndex.from_frame(short_book[clock_columns])
        outside_long_calendar = short_book.loc[~short_clocks.isin(clocks)]
        baseline = pd.concat([baseline.assign(outside_long_calendar=False), outside_long_calendar.assign(outside_long_calendar=True)])
    if include_short_trigger_pairs:
        extra = short_trigger_pairs(later, clock_columns)
        baseline = pd.concat([baseline.assign(**{ORIGINAL_CALENDAR: True}), extra.assign(**{ORIGINAL_CALENDAR: False})])
    elif include_single_origins:
        lone = later.groupby(clock_columns).verdict.transform("size").eq(1)
        lone_keys = pd.MultiIndex.from_frame(later.loc[lone, clock_columns])
        paired = baseline.loc[~pd.MultiIndex.from_frame(baseline[clock_columns]).isin(lone_keys)]
        extra = later.loc[lone & later.native_tail]
        baseline = pd.concat([paired.assign(**{ORIGINAL_CALENDAR: True}), extra.assign(**{ORIGINAL_CALENDAR: False})])
    elif include_overlapping_pairs:
        baseline[ORIGINAL_CALENDAR] = pd.MultiIndex.from_frame(baseline[clock_columns]).isin(original)
    return baseline.sort_values("timestamp"), {f"{state}/{side}": value for (state, side), value in cut.items()}


def load_paths(selected, *, fourth_minute=False, extra_features=None, ranges=False, flow=False):
    rows, frames, lookup, archive = movement.minute.load_quote_windows(selected, market_contract=movement.confirmation.MARKET,
                                                                       ranges=ranges, flow=flow)
    quotes, missing = movement.minute.price_delays(rows, frames, lookup)
    known, early_missing = movement.confirmation.observe(rows, quotes[0], frames)
    observed = rows.loc[known.index].join(known, validate="one_to_one")
    quoted = cohort.reprice(observed, quotes, cohort.PRIMARY_DELAY)
    endpoints = pd.DataFrame.from_dict(quotes[cohort.PRIMARY_DELAY], orient="index", columns=["entry", "exit"]).loc[quoted.index]
    counterfactual = {}
    for side in SIDES:
        _, counterfactual[side.lower() + "_return"] = entry_returns(pd.Series(side, index=quoted.index), endpoints.entry, endpoints.exit)
    native = counterfactual["long_return"].where(quoted.verdict.eq("LONG"), counterfactual["short_return"])
    if not np.allclose(native, quoted.net_pct, rtol=0, atol=1e-10):
        raise ValueError("The native-direction prices must reproduce the original net returns")
    result = quoted.assign(**counterfactual, short_origin=quoted.verdict.eq("SHORT").astype(int))
    if fourth_minute:
        from score_entry_binance_candle_direct_regime import prefill_inputs

        result = prefill_inputs(result, frames)
    if extra_features is not None:
        result = extra_features(result, frames)
    return result, {"archive": archive, "price_failures": len(missing), "early_price_failures": len(early_missing)}


def native_score(training, test):
    if training.complete_at.max() >= test.signal_at.min() or training.verdict.nunique() < 2 or training.net_pct.gt(0).nunique() < 2:
        raise ValueError("Training requires earlier outcomes and both native directions")
    clean = lambda rows: rows[FEATURES].replace([np.inf, -np.inf], np.nan)
    estimator = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=6, min_samples_leaf=20, learning_rate=.05,
                                                 l2_regularization=8., early_stopping=False, random_state=0,
                                                 monotonic_cst={field: 1 for field in MONOTONIC})
    with threadpool_limits(limits=4):
        estimator.fit(clean(training), training.net_pct.gt(0), sample_weight=weighted_windows(training))
        features = clean(test)
        score = estimator.predict_proba(features)[:, 1]
        for field in MONOTONIC:
            stronger = features.assign(**{field: features[field] + .15})
            if (estimator.predict_proba(stronger)[:, 1] < score - 1e-12).any():
                raise ValueError(f"The score fell as {field} increased with other indicators fixed")
    return test.assign(native_probability=score)


def as_direction(rows, side):
    return rows.assign(verdict=side, net_pct=rows[side.lower() + "_return"])


def paired(scored, incumbent):
    def indexed(rows):
        book = rows.set_index(KEY, drop=False).rename_axis(["clock_key", "regime_key"])
        if not book.index.is_unique:
            raise ValueError("Expected just one proposal per direction at each regime clock")
        return book

    l = indexed(scored.loc[scored.verdict.eq("LONG")])
    s = indexed(scored.loc[scored.verdict.eq("SHORT")])
    joint = l.index.intersection(s.index, sort=False)
    l, s = l.loc[joint], s.loc[joint]
    baseline = indexed(incumbent).loc[joint]
    native_l, native_s = [rows.assign(probability=rows.native_probability) for rows in (l, s)]
    prefer_short = native_s.probability.gt(native_l.probability)
    chosen = pd.concat([native_s.loc[prefer_short], native_l.loc[~prefer_short]]).loc[joint]
    return {"incumbent_direction": baseline, "long_origin_as_long": native_l, "long_origin_as_short": as_direction(native_l, "SHORT"),
            "short_origin_as_long": as_direction(native_s, "LONG"), "short_origin_as_short": native_s, "two_sided_top_probability": chosen}


def frozen_thresholds(history):
    return {f"{state}/{side}": robust_cut(history.loc[history.market_regime.eq(state) & history.verdict.eq(side)])
            for state in cohort.QUANTILES for side in SIDES}


def hindsight_capacity(policies, slots):
    native = ["long_origin_as_long", "short_origin_as_short"]
    counterfactual = [*native, "long_origin_as_short", "short_origin_as_long"]
    returns = pd.concat({name: policies[name].loc[slots, "net_pct"] for name in counterfactual}, axis=1)
    ref = policies["incumbent_direction"].loc[slots]
    latest = {"all": returns, **{state: returns.loc[ref.market_regime.eq(state)] for state in cohort.QUANTILES}}
    measures = {}
    for state, batch in latest.items():
        best_native = batch[native].max(axis=1)
        best_overall = batch.max(axis=1)
        measures[state] = {"n": len(batch), "one_or_both_native_sides_profitable": int(best_native.gt(0).sum()),
                           "neither_native_side_profitable": int(best_native.le(0).sum()),
                           "any_direction_on_either_instrument_profitable": int(best_overall.gt(0).sum()),
                           "native_oracle_sum_net_pct": float(best_native.sum())}
    return measures


def measure_match(policies, boundary, require_tails):
    ref = policies["incumbent_direction"]
    if require_tails:
        ref = ref.loc[policies["short_origin_as_short"].native_tail]
    past = ref.loc[ref.complete_at.lt(boundary)]
    future = ref.loc[ref.signal_at.ge(boundary)]
    # Reserve common four-hour slots using the incumbent ranking. Changing the instrument never changes the sample count.
    slots = cohort.execution.DISJOINT(future).index
    report = {}
    for name, rows in policies.items():
        selected = rows.loc[slots]
        summary = movement.archive.summary(selected)
        report[name] = {"same_slots": summary["all"], "by_side_and_regime": summary["by_side_and_state"]}
        if name not in ("long_origin_as_short", "short_origin_as_long"):
            report[name]["score_order"] = score_win_order(selected, "probability", ("block_start", "market_regime", "verdict"))
        if name in ("incumbent_direction", "two_sided_top_probability"):
            prior = rows.loc[past.index]
            validation = rows.loc[future.index]
            cutoff = frozen_thresholds(prior)
            cut_map = {key: value["cut"] if value else np.nan for key, value in cutoff.items()}
            cuts = (validation.market_regime + "/" + validation.verdict).map(cut_map)
            report[name]["causal_fixed_55"] = cohort.execution.report_sample(validation.loc[validation.probability.ge(TARGET)])
            report[name]["frozen_state_direction_cuts"] = cutoff
            report[name]["causal_frozen_h2"] = cohort.execution.report_sample(validation.loc[validation.probability.ge(cuts)])
    return {"calibration_clocks": len(past), "holdout_clocks": len(future), "same_nonoverlapping_slots": len(slots), "arms": report,
            "hindsight_capacity_on_same_slots": hindsight_capacity(policies, slots)}


def experiment(selected, calibration, boundary, incumbent_models=None):
    quoted, sources = load_paths(selected)
    fit = quoted.loc[quoted.complete_at.lt(calibration)]
    test = quoted.loc[quoted.signal_at.ge(calibration)]
    native = native_score(fit, test)
    long_fit = fit.loc[fit.verdict.eq("LONG")]
    long_test = test.loc[test.verdict.eq("LONG")]
    def movement_rows(rows):
        return movement.movement_inputs(rows.assign(long_wins=rows.long_return.gt(0),
                                                    cost_sized_move=rows.long_return.gt(0) | rows.short_return.gt(0)))

    with threadpool_limits(limits=4):
        original = incumbent_models if incumbent_models is not None else movement.fit_models(movement_rows(long_fit))
        ranking = movement.score_direction(original, movement_rows(long_test))
    ranking["net_pct"] = ranking.long_return.where(ranking.verdict.eq("LONG"), ranking.short_return)
    books = paired(native, ranking)
    return {"source": sources, "training_through": fit.complete_at.max().isoformat(),
            "training_by_origin": fit.verdict.value_counts().to_dict(),
            "holdout_origin_clocks": quoted.loc[quoted.signal_at.ge(boundary)].verdict.value_counts().to_dict(),
            "common_clocks": measure_match(books, boundary, False), "common_clocks_both_native_tails": measure_match(books, boundary, True)}


def modern_clocks(*, include_short_only=False, include_overlapping_pairs=False, include_short_trigger_pairs=False,
                  include_single_origins=False):
    current = joblib.load(cohort.study.CACHE)["rows"]
    bundles = [joblib.load(path) for path in (cohort.forward.BUNDLE, cohort.forward.EXTENDED_BUNDLE)]
    return opportunities(current, [r["models"] for r in bundles], cohort.START, include_short_only=include_short_only,
                         include_overlapping_pairs=include_overlapping_pairs, include_short_trigger_pairs=include_short_trigger_pairs,
                         include_single_origins=include_single_origins)


def earlier_clocks(*, include_short_only=False, include_overlapping_pairs=False, include_short_trigger_pairs=False,
                   include_single_origins=False, years=(2023, 2024), use_cached_panel=False):
    prior = vintage.vintage.load_earlier()
    known = prior.loc[prior.complete_at.lt(vintage.START)]
    if use_cached_panel:
        panel = joblib.load(cohort.study.CACHE)["rows"]
        annual = panel.loc[panel.timestamp.dt.year.isin(years)]
        if set(annual.timestamp.dt.year.unique()) != set(years):
            raise ValueError("The cached candidate panel must cover each requested year")
    else:
        annual = pd.concat([cohort.study.year_rows(year) for year in years], ignore_index=True)
    with threadpool_limits(limits=4):
        short, _ = cohort.study.fit_models(known.loc[known.timestamp.ge("2022-01-01")])
        long, _ = cohort.study.fit_models(known)
    return opportunities(pd.concat([known, annual], ignore_index=True), (short, long), vintage.START,
                         include_short_only=include_short_only, include_overlapping_pairs=include_overlapping_pairs,
                         include_short_trigger_pairs=include_short_trigger_pairs, include_single_origins=include_single_origins)


def main():
    import score_entry_binance_candle_movement_forward as paper

    plan = paper.freeze()
    fresh, current_cuts = modern_clocks()
    modern = experiment(fresh, movement.CALIBRATION, movement.HOLDOUT, plan["models"])
    older, old_cuts = earlier_clocks()
    history = experiment(older, vintage.TRAINING_END, vintage.HOLDOUT)
    results = {"2024": {**history, "pre_period_tail_cutoffs": old_cuts}, "2026": {**modern, "pre_period_tail_cutoffs": current_cuts}}
    write_json(OUTPUT, {"stage": "directional_candle_candidates_compared_on_equal_clocks", "results": results,
                        "fee_per_side": movement.archive.FEE, "slippage_per_side": movement.archive.SLIP,
                        "entry_delay_minutes": cohort.PRIMARY_DELAY, "hold_minutes": movement.minute.HOLD_MINUTES,
                        "monotonic_positive_inputs": MONOTONIC,
                        "protocol": ("Keep the original long-origin clocks and price the most highly ranked native short proposal "
                                     "available at each same clock. A second comparison requires both native proposals to satisfy their "
                                     "own older regime-specific tails. Use only complete quotes on both sides. Reserve equal capital slots "
                                     "against the same incumbent timeline. Predict each native direction's cost-adjusted win using only "
                                     "the first half of the prior year, including two completed early minutes. Increasing agreement, "
                                     "signal strength, or early confirmation alone cannot penalize the native score. The adaptive test "
                                     "freezes state/side cutoffs from the previous year's second half. Hindsight capacity uses future "
                                     "net returns only to describe the ceiling and is not an executable candidate.")})
    for year, period in results.items():
        print(year, period["common_clocks"]["same_nonoverlapping_slots"],
              {name: (arm["same_slots"]["wins"], round(arm["same_slots"]["sum_net_pct"], 2))
               for name, arm in period["common_clocks"]["arms"].items()}, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
