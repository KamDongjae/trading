"""Rank funded rotation contracts on the same clock and original side using realized volatility."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_rotation_candidate_pool as candidates
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_dense_training as dense
import score_entry_binance_candle_rotation_payoff_ranking as payoff
import score_entry_binance_candle_rotation_probability as model
import score_entry_binance_candle_rotation_realized_volatility as realized
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


AUDIT = model.AUDIT
OUT = model.OUT.with_stem("score_entry_binance_candle_rotation_volatility_ranking")


def same_side_candidates(scores, reference):
    frame = scores.drop(columns="verdict").merge(reference[["signal_at", "verdict"]], on="signal_at", validate="many_to_one")
    movement = 1. - frame.p_neither
    is_long = frame.verdict.eq("LONG")
    if not frame.known.all() or not movement.gt(0.).all():
        raise ValueError("Each candidate needs a reconciled funded return for both sides and a valid movement probability")
    return frame.assign(predicted_movement=movement, original_probability=frame.p_long.where(is_long, frame.p_short) / movement,
                        can_pay=frame.moved, net_pct=frame.net_pct.where(is_long, frame.short_net_pct))


def relative_to_clock(rows):
    # Capture only how the candidate differs from the other visible candidates at the same clock.
    fields = list(realized.FEATURES)
    values = rows[fields]
    mean = rows.groupby("signal_at")[fields].transform("mean")
    return rows.assign(**(values - mean))


def pair_outcomes(reference, alternative):
    paired = candidates.matched_comparison(alternative, reference)
    baseline, tested = (rows.set_index("signal_at").sort_index() for rows in (reference, alternative))
    switched = baseline.contract.ne(tested.contract)
    paired["changed_only"] = {"before": AUDIT.quality(baseline.loc[switched]), "after": AUDIT.quality(tested.loc[switched])}
    return paired


def validate_book(reference, selected):
    compared = pair_outcomes(reference, selected)
    if compared["matched_funded_count"] != len(reference) or compared["changed_contract"] or abs(compared["net_delta_pct"]) > 1e-10:
        raise ValueError("Keeping the original score and side must reproduce the funded contract selector")


def evaluate(arms, reference):
    baseline = reference.set_index("signal_at", drop=False)
    outcomes, availability = {}, {}
    for year, pool in arms["original"].groupby(arms["original"].signal_at.dt.year):
        clock_count = pool.groupby("signal_at").contract.nunique()
        multi = clock_count.index[clock_count.gt(1)]
        best = pool.sort_values("net_pct", ascending=False).drop_duplicates("signal_at")
        availability[str(year)] = {"clocks": len(clock_count), "clocks_with_competing_contracts": len(multi),
                                   "priced_candidates": len(pool), "original_side_win_ceiling": AUDIT.quality(best),
                                   "original_side_win_ceiling_by_regime": {
                                       state: AUDIT.quality(group) for state, group in best.groupby("market_regime")}}
    for mode, scores in arms.items():
        chosen = model.allocate(scores)
        adaptive, calendar = model.adaptive(chosen)
        annual = {}
        for year, rows in chosen.groupby(chosen.signal_at.dt.year):
            pool = scores.loc[scores.signal_at.dt.year.eq(year)]
            alternatives = pool.loc[pool.groupby("signal_at").contract.transform("size").gt(1)]
            original = baseline.loc[rows.signal_at]
            at_55 = rows.loc[rows.probability.ge(TARGET)]
            annual[str(year)] = {"all_clocks": pair_outcomes(original, rows),
                                 "competing_contract_clocks": pair_outcomes(original.loc[original.signal_at.isin(alternatives.signal_at)],
                                                                            rows.loc[rows.signal_at.isin(alternatives.signal_at)]),
                                 "candidate_movement_brier": float((pool.estimated_movement - pool.can_pay).pow(2).mean()),
                                 "candidate_score_order": score_win_order(alternatives, "probability", ("signal_at", "verdict")),
                                 "fixed_above_55": costs.robust(at_55),
                                 "by_regime_and_direction": {f"{state}/{side}": pair_outcomes(original.loc[part.signal_at], part)
                                     for (state, side), part in rows.groupby(["market_regime", "verdict"])}}
        outcomes[mode] = {"annual": annual, "adaptive_holdout": costs.robust(adaptive), "adaptive_calendar": calendar}
    return outcomes, availability


def main(args):
    snapshot = joblib.load(args.study_panel)
    source = args.volatility_report.read_bytes()
    prior = json.loads(source)
    refs = snapshot["references"]
    settings = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
    if prior["references"] != refs or tuple(prior[key] for key in settings) != (AUDIT.FEE, AUDIT.SLIP, 5, 240):
        raise ValueError("The ranking test must use the original funded volatility-study cohort")
    exact = model.panel(snapshot["books"])
    hourly, _ = payoff.proxy_sample(args, exact, refs)
    scores, _ = dense.train_proxy(hourly, exact)
    reference = model.allocate(model.actions(scores))
    book = realized.attach_volatility(same_side_candidates(scores, reference), args.hourly_history)
    absolute, absolute_fits = realized.forecasts(book)
    relative, relative_fits = realized.forecasts(relative_to_clock(book))
    validate_book(reference, model.allocate(absolute["original"]))
    for year, rows in reference.groupby(reference.signal_at.dt.year):
        expected = prior["results"]["original"]["annual"][str(year)]["all"]["verified"]
        actual = AUDIT.quality(rows)["verified"]
        if (actual["n"], actual["wins"]) != (expected["n"], expected["wins"]) or not np.isclose(
                actual["sum_net_pct"], expected["sum_net_pct"], rtol=0., atol=1e-10):
            raise ValueError(f"The {year} comparator no longer matches the previous fixed contracts")
    arms = {"original": absolute["original"], "level_calibration": absolute["level_calibration"],
            "absolute_volatility": absolute["realized_volatility"], "within_clock_volatility": relative["realized_volatility"]}
    results, availability = evaluate(arms, reference)
    write_json(OUT, {"references": refs, "source_volatility_sha256": sha256(source).hexdigest(),
                     **{key: prior[key] for key in settings}, "available_contracts": availability,
                     "monthly_absolute_fits": absolute_fits, "monthly_within_clock_fits": relative_fits, "results": results,
                     "protocol": ("Keep the reference side and four-hour entry clock fixed. Rerank the previously funded candidate contracts "
                                  "by the probability that historical realized volatility will cover costs times the original conditional "
                                  "side probability. Compare absolute volatility and deviations from each clock's candidate mean. Fit on "
                                  "earlier exact outcomes with one unit of weight per clock. Measure entry cutoffs in time order.")})
    print("Validation clock reranking", {mode: (stats["annual"]["2026"]["all_clocks"]["changed_contract"],
                                                  stats["annual"]["2026"]["all_clocks"]["net_delta_pct"])
                                        for mode, stats in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--hourly-panel", type=Path)
    parser.add_argument("--hourly-history", type=Path, required=True)
    parser.add_argument("--volatility-report", type=Path, default=realized.OUT)
    main(parser.parse_args())
