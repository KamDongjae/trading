"""Retest the monthly regime selectors on a 2024 clock book trained before 2023."""
import argparse

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_long_minute_coverage as cohort
import score_entry_binance_candle_regime_forward as base
import score_entry_binance_candle_regime_recency as recency
import score_entry_binance_candle_vintages as vintage
from score_entry_net_policy_audit import score_win_order
from simulation_review import write_json


START = pd.Timestamp("2023-01-01")
TRAINING_END = pd.Timestamp("2023-07-01")
HOLDOUT = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2025-01-01")
OUTPUT = base.OUTPUT.with_name("score_entry_binance_candle_regime_vintage_2024.json")


def earlier_clocks():
    older = vintage.load_earlier()
    known = older.loc[older.complete_at.lt(START)]
    historical = pd.concat([cohort.study.year_rows(year) for year in (START.year, HOLDOUT.year)], ignore_index=True)
    candidate = historical.loc[historical.timestamp.ge(START) & historical.timestamp.lt(END)]
    panel = pd.concat([known, candidate], ignore_index=True)
    long = panel.loc[panel.verdict.eq("LONG") & panel.market_regime.isin(cohort.QUANTILES)]
    with threadpool_limits(limits=4):
        short_history, a = cohort.study.fit_models(known.loc[known.timestamp.ge("2022-01-01")])
        full_history, b = cohort.study.fit_models(known)
        short_score, full_score = [cohort.study.score(long, model) for model in (short_history, full_history)]
    combined = cohort.agreement.add_combinations(short_score, full_score.probability)
    top = combined.sort_values(["agreement", "ticker", "setup"], ascending=[False, True, True])
    top = top.drop_duplicates(["timestamp", "market_regime"])
    prior = top.loc[top.complete_at.lt(START)]
    cuts = {name: float(group.agreement.quantile(cohort.QUANTILES[name])) for name, group in prior.groupby("market_regime")}
    if cuts.keys() != cohort.QUANTILES.keys():
        raise ValueError("Every regime needs pre-2023 candle scores for its initial admission rule")
    offers = top.loc[top.timestamp.ge(START) & top.agreement.ge(top.market_regime.map(cuts))].assign(probability=lambda rows: rows.agreement)
    selected = pd.concat([cohort.execution.DISJOINT(rows) for _, rows in offers.groupby([offers.timestamp.dt.year, "market_regime"])]).sort_values("timestamp")
    return selected, {"cutoffs": cuts, "first_candle_model": a, "second_candle_model": b,
                      "selection_fingerprint": joblib.hash(tuple(selected.index))}


def scores(quoted):
    direct = base.loss.direct
    movement = base.loss.movement
    training = quoted.loc[quoted.complete_at.lt(TRAINING_END)]
    evaluate = quoted.loc[quoted.signal_at.ge(TRAINING_END)]
    if set(training.market_regime) != set(base.loss.STATES) or training.complete_at.max() >= evaluate.signal_at.min():
        raise ValueError("The earlier model needs all regimes and strictly earlier settled results")
    with threadpool_limits(limits=4):
        pred = movement.score_direction(movement.fit_models(training), evaluate)
        chosen = direct.choose_direction(evaluate, pred[["long_probability", "short_probability"]])
        direct_probability = direct.direct(training, evaluate, direct.BASE_FEATURES)
        chosen[base.DIRECT] = direct_probability.long_probability.where(chosen.verdict.eq("LONG"), direct_probability.short_probability)
        scored = pd.concat([base.loss.payoff_forecasts(training, chosen.loc[chosen.verdict.eq(side)], side) for side in base.loss.SIDES])
    scored["settled_at"] = scored.complete_at
    scored["score_at"] = scored.timestamp - pd.Timedelta(minutes=base.loss.limits.PREFILL_LEAD_MINUTES)
    return scored, training


def main():
    direct = base.loss.direct
    movement = base.loss.movement
    candidates, selection = earlier_clocks()
    quote_rows, frames, keys, sources = direct.minute.load_quote_windows(candidates, market_contract=base.loss.limits.confirmation.MARKET)
    complete, price_errors, feature_errors = movement.assemble(quote_rows, frames, keys)
    ready = direct.prefill_inputs(complete, frames)
    history, training = scores(ready)
    previous = history.loc[history.settled_at.lt(HOLDOUT)]
    holdout = history.loc[history.signal_at.ge(HOLDOUT)]
    modes = {"normal_monthly": lambda rows, _: base.learn_cell(rows),
             "recency_weighted_profit": recency.recency_weighted, "recent_two_month_validation": recency.recent_validation}
    result = {name: recency.track(history, holdout, chooser) for name, chooser in modes.items()}
    frozen = base.learn(previous)
    snapshot = [{"month_start_kst": month.isoformat(), "registered_at_kst": HOLDOUT.isoformat(), "criteria": frozen}
                for month in sorted(holdout.block_start.unique())]
    _, selected = base.prospective(holdout, snapshot)
    metrics = {"fixed_incumbent_55": base.loss.report(holdout.loc[holdout.probability.ge(base.TARGET)]),
               "fixed_direction_direct_55": base.loss.report(holdout.loc[holdout.direct_probability.ge(base.TARGET)]),
               "frozen_2023_h2_cut": base.loss.report(selected)}
    order = {state: {field: score_win_order(group, field, ("block_start", "verdict")) for field in (base.INCUMBENT, base.DIRECT, base.DOWNSIDE)}
             for state in base.loss.STATES for group in [holdout.loc[holdout.market_regime.eq(state)]]}
    counts = {"training_2023_h1": training, "calibration_2023_h2": previous, "holdout_2024": holdout}
    write_json(OUTPUT, {"stage": "earlier_vintage_2024_holdout_regime_replay", "candle_selection": selection,
                        "quote_coverage": sources, "unmatched_prices": len(price_errors), "missing_first_two_minute_features": len(feature_errors),
                        "missing_prefill_prices": len(complete) - len(ready), "sample_counts": {name: rows.market_regime.value_counts().to_dict() for name, rows in counts.items()},
                        "fee_per_side": base.loss.limits.archive.FEE, "slippage_per_side": base.loss.limits.archive.SLIP,
                        "latest_training_outcome": training.complete_at.max().isoformat(),
                        "latest_initial_calibration_outcome": previous.settled_at.max().isoformat(), "score_order": order,
                        "frozen_2023_h2_criteria": frozen, "2024_fixed": metrics, "2024_monthly": result,
                        "protocol": ("Create the 2023 and 2024 opportunity clocks with candle models and regime cuts fit only on 2021–2022. "
                                     "Train direction, direct win and payoff scores in first-half 2023 only, using four-hour returns net "
                                     "of the same costs and a five-minute modeled entry. Freeze initial thresholds in second-half 2023. "
                                     "For monthly methods, future months may use earlier closed 2024 outcomes but never data from the "
                                     "decision month or later. The 2024 frozen test never updates from 2024 outcomes.")})
    for name, values in {**metrics, **{name: entry["outcome"] for name, entry in result.items()}}.items():
        v = values["one_position"]
        print(name, v["n"], v["wins"], round(v["sum_net_pct"], 2), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
