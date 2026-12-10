"""Test whether the final four-hour score follows the underlying directional signal."""
import argparse

import pandas as pd

import score_entry_binance_candle_expanded_training as expanded
import score_entry_binance_candle_pair_gate as pair
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_strength_alignment.json")
TWO = pair.two
STRENGTH_PROBES = (("signal_strength", .15), ("agreement", .05))
VOLATILITY_INPUTS = [field for field in pair.TICKER_MOVES if field not in dict(STRENGTH_PROBES)]
BASE_CONSTRAINTS = ("confirmation_pct", "signed_four")
ALL_CONSTRAINTS = (*BASE_CONSTRAINTS, *(field for field, _ in STRENGTH_PROBES))
MODELS = {"existing": {}, "isolated_strength": {"move_fields": VOLATILITY_INPUTS},
          "aligned_strength": {"move_fields": VOLATILITY_INPUTS, "monotonic_fields": ALL_CONSTRAINTS}}
COMPARABLE = ("block_start", "market_regime", "verdict")


def score_period(ticker, clock, begins, cutoff, ends, model):
    tape = ticker.loc[ticker.signal_at.ge(begins) & ticker.signal_at.lt(ends)]
    hours = clock.loc[clock.signal_at.ge(begins) & clock.signal_at.lt(ends)]
    scored, _, fit = pair.fit_and_score(tape, hours, cutoff, strength_probes=STRENGTH_PROBES, **MODELS[model])
    if model == "aligned_strength" and any(check["native_decreased"] or check["reverse_increased"]
                                           for check in fit["full_score_strength_probes"].values()):
        raise ValueError("A stronger native signal must never lower its final score or raise the reverse score")
    native_order = score_win_order(scored, "p_native", COMPARABLE)
    return pair.choose_action(scored, reverse=True), {"model_cutoff_kst": cutoff.isoformat(), **fit}, native_order


def compare_year(ticker, clock, year):
    start = pd.Timestamp(year, 1, 1)
    prev_year, july = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6)
    ending = start + pd.DateOffset(years=1)
    reports, outcomes = {}, {}
    for model in MODELS:
        calibration, prior_fit, _ = score_period(ticker, clock, prev_year, july, start, model)
        future, fit, native_order = score_period(ticker, clock, prev_year, start, ending, model)
        settled = calibration.loc[calibration.complete_at.lt(start)]
        rolling, rules = expanded.roll_regime_filters(pd.concat([settled, future]), future)
        outcomes[model] = future
        reports[model] = {"training": {"h2_calibration": prior_fit, "prior_year": fit}, "native_score_order": native_order,
                          "fixed_55": pair.policy_summary(pair.gate(future, TARGET, 0.)),
                          "monthly_regime_direction": pair.policy_summary(rolling), "monthly_decisions": rules}

    base = outcomes["existing"]
    selected_slots = pair.EXECUTION.DISJOINT(base)
    for model, result in outcomes.items():
        if not result.index.equals(base.index):
            raise ValueError("Models must see the same quoted clocks")
        identical = result.loc[selected_slots.index]
        reports[model]["same_slots"] = {**observed_target(identical.net_pct),
                                        "ticker_changes": int(identical.ticker.ne(selected_slots.ticker).sum()),
                                        "direction_changes": int(identical.verdict.ne(selected_slots.verdict).sum()),
                                        "within_context_score_order": score_win_order(identical, "probability", COMPARABLE)}
    return {"holdout_start_kst": start.isoformat(), "latest_signal_kst": base.signal_at.max().isoformat(),
            "matched_clocks": len(base), "matched_nonoverlapping_slots": len(selected_slots), "models": reports}


def main():
    years = ((TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)), (TWO.modern_clocks, {}, (2026,)))
    results, sources = {}, {}
    for build, options, holdouts in years:
        selected, _ = build(**options)
        quoted, sources[str(holdouts[0])] = TWO.load_paths(selected, fourth_minute=True)
        ticker, clock = pair.pair_features(quoted)
        for year in holdouts:
            report = results[str(year)] = compare_year(ticker, clock, year)
            print(year, report["matched_nonoverlapping_slots"],
                  {name: {key: (metric["one_position"]["n"], metric["one_position"]["wins"],
                                round(metric["one_position"]["sum_net_pct"], 2))
                          for key, metric in model.items() if key in ("fixed_55", "monthly_regime_direction")}
                   for name, model in report["models"].items()}, flush=True)
    write_json(OUTPUT, {"stage": "full_cost_adjusted_score_strength_alignment", "results": results, "sources": sources,
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Compare the original four-way choice, movement magnitude with no directional strength inputs, "
                                     "and the same magnitude model with monotonic directional strength and agreement. A perturbation "
                                     "of either strength feature must increase or preserve the final native score and decrease or "
                                     "preserve the opposite score in the aligned model, with all other recorded fields fixed. The "
                                     "previous-year model is frozen for each holdout. Monthly rules use predictions with earlier "
                                     "settlements only, starting with the previous year's second-half predictions scored by a separate "
                                     "first-half fit. Quotes and affordability of each one-position portfolio are shared.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
