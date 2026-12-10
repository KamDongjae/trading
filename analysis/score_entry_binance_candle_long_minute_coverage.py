"""Replay early price-only long entries across all five Binance market regimes."""
import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_agreement as agreement
import score_entry_binance_marginal_coverage as coverage
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


study = agreement.study
forward = agreement.forward
minute = coverage.minute
execution = coverage.execution
archive = study.archive
OUTPUT = archive.ROOT / "results/score_entry_binance_candle_long_minute_coverage.json"
START = study.TRAIN_END
HOLDOUT = study.HOLDOUT_START
PRIMARY_DELAY = 5
QUANTILES = {"up": .90, "down": .90, "range": .90, "surge": .50, "crash": .50}


def candidate_book():
    bundles = [joblib.load(path) for path in (forward.BUNDLE, forward.EXTENDED_BUNDLE)]
    recipe = forward.signal_recipe()
    if any(model["report"]["signal_recipe"] != recipe for model in bundles):
        raise ValueError("The two original candle scores must share the frozen price-only signal definition")
    raw = joblib.load(study.CACHE)["rows"] if study.CACHE.is_file() else study.load_panel()
    long = raw.loc[raw.verdict.eq("LONG") & raw.market_regime.isin(QUANTILES)]
    with threadpool_limits(limits=4):
        original, other = [study.score(long, model["models"]) for model in bundles]
    scores = agreement.add_combinations(original, other.probability)
    high = scores.sort_values(["agreement", "ticker", "setup"], ascending=[False, True, True]).drop_duplicates(["timestamp", "market_regime"])
    earlier = high.loc[high.complete_at.lt(START)]
    levels = {state: float(group.agreement.quantile(QUANTILES[state]))
              for state, group in earlier.groupby("market_regime", observed=True)}
    if levels.keys() != QUANTILES.keys():
        raise ValueError("Every regime must have its historical score reference to generate the minute cohort")
    test = high.loc[high.timestamp.ge(START) & high.agreement.ge(high.market_regime.map(levels))]
    test = test.assign(probability=test.agreement)
    # Set the available regime clocks in arrival order, independently of their later returns.
    parts = [execution.DISJOINT(group) for _, group in test.groupby([test.timestamp.dt.year, "market_regime"], observed=True)]
    offers = pd.concat(parts).sort_values("timestamp")
    return offers, levels, [model["report"]["revision"] for model in bundles], joblib.hash(tuple(offers.index))


def reprice(offers, minute_quotes, delay):
    candidate = offers.loc[offers.index.isin(minute_quotes[0])]
    endpoints = pd.DataFrame([minute_quotes[delay][key] for key in candidate.index], index=candidate.index, columns=["entry", "exit"])
    _, net = archive.entry_returns(candidate.verdict, endpoints.entry, endpoints.exit)
    shifted = pd.Timedelta(minutes=delay)
    return candidate.assign(signal_at=candidate.timestamp, timestamp=candidate.timestamp + shifted,
                            complete_at=candidate.complete_at + shifted, net_pct=net)


def by_regime(rows):
    output = {}
    for state in QUANTILES:
        active = rows.loc[rows.market_regime.eq(state)]
        output[state] = {"signal_clocks": int(active.signal_at.nunique()),
                         **execution.report_sample(active),
                         "wins_sorting": {field: score_win_order(active, field, ("block_start", "setup"))
                                          for field in ("signal_strength", "original", "agreement")}}
    return output


def current_checks(rows, future):
    checks = {}
    history = rows.loc[rows.complete_at.lt(HOLDOUT)]
    for field in ("original", "agreement"):
        rules = coverage.learn_from(history.assign(probability=history[field]))
        frozen = coverage.apply_rules(future.assign(probability=future[field]), rules)
        updated, decisions = coverage.monthly(rows, future, field)
        adjusted, recalibration = coverage.monthly(rows, future, field, probability_calibration=True)
        checks[field] = {"frozen_from_2025": {"rules": {"/".join(key): proof for key, proof in rules.items()},
                                             "all": observed_target(frozen.net_pct), "by_regime": by_regime(frozen)},
                         "monthly_empirical_tail": {"decisions": decisions, "all": observed_target(updated.net_pct), "by_regime": by_regime(updated)},
                         "monthly_calibrated_55": {"decisions": recalibration, "all": observed_target(adjusted.net_pct), "by_regime": by_regime(adjusted)}}
        print(field, {key: (value["all"]["n"], value["all"]["wins"], round(value["all"]["sum_net_pct"], 2))
                      for key, value in checks[field].items()}, flush=True)
    return checks


def execution_controls(offers, quotes):
    result = {}
    for delay in (0, PRIMARY_DELAY, 15, 60):
        shifted = reprice(offers, quotes, delay)
        result[str(delay)] = {str(year): by_regime(sample) for year, sample in shifted.groupby(shifted.signal_at.dt.year)}
    return result


def matched_directions(offers, quotes):
    endpoints = pd.DataFrame([quotes[index] for index in offers.index], index=offers.index, columns=["entry", "exit"])
    gross, long_net = archive.entry_returns(offers.verdict, endpoints.entry, endpoints.exit)
    short_side = pd.Series("SHORT", index=offers.index)
    _, short_net = archive.entry_returns(short_side, endpoints.entry, endpoints.exit)
    paired = offers.assign(gross_long_pct=gross, net_pct=long_net, short_net_pct=short_net)
    annual = {}
    for year, rows in paired.groupby(paired.signal_at.dt.year):
        cases = {}
        for state in QUANTILES:
            side = rows.loc[rows.market_regime.eq(state)]
            long = execution.report_sample(side)
            short = execution.report_sample(side.assign(verdict="SHORT", net_pct=side.short_net_pct))
            clocks = execution.DISJOINT(side)
            cases[state] = {"slots": len(clocks), "raw_long_direction_correct": int(clocks.gross_long_pct.gt(0).sum()),
                            "both_directions_nonpositive_at_fixed_costs": int((clocks.net_pct.le(0) & clocks.short_net_pct.le(0)).sum()),
                            "long": long, "short_same_clocks": short}
        annual[str(year)] = cases
    validated = {}
    for state, sample in annual["2025"].items():
        passing = [side for side in ("long", "short_same_clocks") if sample[side]["holdout_55_profit_and_omissions"]]
        if passing:
            preferred = max(passing, key=lambda side: sample[side]["one_position"]["sum_net_pct"])
            validated[state] = {"direction_selected_in_2025": preferred, "result_2026": annual["2026"][state][preferred]}
    return {"annual": annual, "direction_rules_supported_by_2025": validated}


def main():
    candidates, cutoffs, revisions, fingerprint = candidate_book()
    print("Price-only long clocks before quote matching", candidates.groupby([candidates.timestamp.dt.year, "market_regime"]).size().to_dict(),
          flush=True)
    prices, missing, sources = minute.load_quotes(candidates)
    rows = reprice(candidates, prices, PRIMARY_DELAY)
    future = rows.loc[rows.signal_at.ge(HOLDOUT)]
    matches = pd.Series(missing, dtype=str)
    write_json(OUTPUT, {"stage": "retrospective_price_only_long_extreme_regime_benchmark", "original_revisions": revisions,
                        "candidate_keys_fingerprint": fingerprint, "entry_delay_min": PRIMARY_DELAY, "hold_min": minute.HOLD_MINUTES,
                        "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP, "source_coverage": sources,
                        "pre_2025_quantile_by_regime": QUANTILES, "pre_2025_score_cut_by_regime": cutoffs,
                        "quotes_excluded_by_reason": matches.value_counts().to_dict(),
                        "coverage_by_year_and_regime": {str(year): {key: {"scheduled_offers": len(batch),
                          "matched_offers": int(batch.index.isin(rows.index).sum())} for key, batch in group.groupby("market_regime", observed=True)}
                          for year, group in candidates.groupby(candidates.timestamp.dt.year)},
                        "matched_execution_controls": execution_controls(candidates, prices),
                        "protected_2026_replay": current_checks(rows, future),
                        "same_clock_direction_probe_at_primary_delay": matched_directions(rows, prices[PRIMARY_DELAY]),
                        "protocol": ("Start with the archived price-only LONG candle signals and the lower of the two frozen candle scores. "
                                     "Rank simultaneous offers on known scores and sample regime clocks from pre-2025 score-only quantiles, "
                                     "using a broader tail in surge and crash. Take the earliest non-overlapping clocks within each regime. This "
                                     "is a stratified research tape, so admission rules can only select among those pre-set clocks. Confirm the "
                                     "original hourly net result using minute archives, then keep the same clock and costs for four-hour outcomes "
                                     "at each entry delay. Freeze empirical tail rules on 2025 alone; monthly updates and probability calibration "
                                     "use only strictly earlier settled results. A symmetric direction probe uses the identical long-selected clocks "
                                     "and observed prices, charging each direction its own costs. No live publication or order inference is made.")})


if __name__ == "__main__":
    main()
