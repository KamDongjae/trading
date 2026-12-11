"""Calibrate cost-covering movement and conditional direction from exact paired outcomes."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit

import score_entry_binance_candle_funding_break_even as breakeven
import score_entry_binance_candle_funding_broader_calibration as audit
import score_entry_binance_candle_funding_paired_direction as paired
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_probability as logistic
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


OUT = audit.OUTPUT.with_stem("score_entry_binance_candle_funding_move_and_direction")
MODES = ("raw_probability", "direction_only", "move_and_direction")


def forecast_movement(rows, history):
    parts, receipts = [], []
    for month, offers in rows.groupby("block_start", sort=True):
        earlier = audit.recent(history, month).dropna(subset=["net_pct", "opposite_net_pct"])
        training = earlier.assign(moved=earlier.net_pct.gt(0.) | earlier.opposite_net_pct.gt(0.),
                                  movement_prior=earlier.move_probability.clip(.025, .975))
        terms, receipt = logistic.fit(training, "moved", context=False)
        offered = offers.assign(movement_prior=offers.move_probability.clip(.025, .975))
        estimate = expit(logistic.design(offered, "moved", context=False).to_numpy() @ terms)
        if receipt["fit"] == "prior_no_calibration":
            estimate = offers.move_probability
        parts.append(offers.assign(refitted_move=estimate))
        receipts.append({"month_kst": month.isoformat(), **receipt})
    return pd.concat(parts).sort_index(), receipts


def score_arms(rows):
    same_side = rows.original_forecast / rows.move_probability
    with_moves = rows.refitted_move * same_side
    arms = {MODES[0]: rows.assign(p_selected=rows.original_score, p_other=rows.other_score, p_moved=rows.move_probability),
            MODES[1]: rows.assign(p_selected=rows.original_forecast, p_other=rows.opposite_forecast, p_moved=rows.move_probability),
            MODES[2]: rows.assign(p_selected=with_moves, p_other=rows.refitted_move - with_moves, p_moved=rows.refitted_move)}
    for values in arms.values():
        if (not values[["p_selected", "p_other", "p_moved"]].apply(lambda p: p.between(0., 1.).all()).all()
                or not np.allclose(values.p_selected + values.p_other, values.p_moved, rtol=0., atol=1e-12)):
            raise ValueError("Each candidate needs nonnegative, conserved movement and directional probabilities")
    return arms


def choose_side(rows):
    other = rows.p_other.gt(rows.p_selected)
    return rows.assign(calibrated=rows.p_other.where(other, rows.p_selected),
                       probability=rows.other_score.where(other, rows.original_score),
                       verdict=rows.opposite_side.where(other, rows.verdict),
                       net_pct=rows.opposite_net_pct.where(other, rows.net_pct))


def calibration(rows):
    known = rows.dropna(subset=["net_pct", "opposite_net_pct"])
    selected, other = known.net_pct.gt(0.), known.opposite_net_pct.gt(0.)
    either = selected | other
    fit = known.p_selected / known.p_moved
    return {"paired_trades": len(known), "historical_side_brier": float((known.p_selected - selected).pow(2).mean()),
            "move_brier": float((known.p_moved - either).pow(2).mean()),
            "conditional_direction_brier": float((fit.loc[either] - selected.loc[either]).pow(2).mean()) if either.any() else None,
            "score_order": score_win_order(known, "p_selected", ("block_start", "market_regime", "verdict"))}


def evaluate(arms, reference_keys, candidate_keys, raw_reference):
    output = {}
    for name, ratings in arms.items():
        frozen = ratings.loc[reference_keys]
        preferred = choose_side(ratings.loc[candidate_keys])
        chosen, decisions = audit.walk(preferred, holdout=breakeven.FIRST_TEST)
        annual = {}
        for year, cohort in preferred.loc[preferred.signal_at.ge(breakeven.FIRST_TEST)].groupby(preferred.signal_at.dt.year):
            base = raw_reference.loc[raw_reference.signal_at.dt.year.eq(year)]
            from_book = frozen.loc[frozen.signal_at.dt.year.eq(year)]
            matched = choose_side(from_book)
            above = matched.loc[matched.calibrated.ge(TARGET)]
            all_offers = cohort.loc[cohort.calibrated.ge(TARGET)]
            adaptive = chosen.loc[chosen.signal_at.dt.year.eq(year)]
            annual[str(year)] = {"identical_original_actions": calibration(from_book), "original_book_new_55": costs.robust(above),
                                 "all_candidates_new_55": audit.compare(all_offers, "calibrated", base),
                                 "validated_monthly_cut": audit.compare(adaptive, "calibrated", base),
                                 "fixed_55_by_regime_and_side": {f"{state}/{side}": costs.robust(rows)
                                     for (state, side), rows in audit.execute(all_offers, "calibrated").groupby(["market_regime", "verdict"])}}
        output[name] = {"annual": annual, "monthly_threshold_decisions": decisions}
    return output


def main(args):
    source_bytes = paired.OUT.read_bytes()
    previous = json.loads(source_bytes)
    ledger, refs, coverage = audit.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    settings = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
    if refs != previous["references"] or tuple(previous[field] for field in settings) != (audit.FEE, audit.SLIP, 5, 240):
        raise ValueError("The joint score must start from the same exact paired outcome ledger")
    quotes = paired.pair_outcomes(paired.original_quotes(ledger, args.expanded_cache, refs))
    if paired.verify_shared_receipts(quotes) != previous["opposite_returns_with_separate_receipts"]:
        raise ValueError("The independently verified opposite-side receipts changed")
    prior_choices = audit.execute(quotes, "probability")
    ratings, _ = audit.forecast(quotes, "probability")
    reference_book = audit.execute(ratings.loc[ratings.calibrated.ge(TARGET)], "calibrated")
    # Preserve the union's original action index when ranking the broader market and when checking the reference book.
    ref_ids = pd.MultiIndex.from_frame(reference_book[audit.ACTION])
    ref_keys = quotes.index[pd.MultiIndex.from_frame(quotes[audit.ACTION]).isin(ref_ids)]
    if len(ref_keys) != len(reference_book):
        raise ValueError("Each comparison position must map to its exact contract and side")
    unique = quotes.sort_values("probability", ascending=False, kind="stable").drop_duplicates(["signal_at", "contract"])
    initial, direction = paired.forecast(quotes, prior_choices)
    rated, movement = forecast_movement(initial, prior_choices)
    arms = score_arms(rated)
    raw_reference = quotes.loc[quotes.probability.ge(TARGET)]
    results = evaluate(arms, ref_keys, unique.index, raw_reference)
    for year, values in results["direction_only"]["annual"].items():
        actual = values["original_book_new_55"]["result"]["verified"]
        expected = previous["results"]["calibrated_55"]["annual"][year]["only_recalibrated_55"]["result"]["verified"]
        if (actual["n"], actual["wins"]) != (expected["n"], expected["wins"]) or not np.isclose(
                actual["sum_net_pct"], expected["sum_net_pct"], rtol=0., atol=1e-10):
            raise ValueError("The control must reproduce the earlier direction-only outcome on the original book")
    write_json(OUT, {"references": refs, "source_paired_direction_sha256": sha256(source_bytes).hexdigest(),
                     "exact_funding_coverage": coverage, **{field: previous[field] for field in settings},
                     "monthly_direction_fits": direction, "monthly_movement_fits": movement, "results": results,
                     "protocol": ("Fit the chance either side pays costs and the conditional chance LONG wins using earlier settled "
                         "nonoverlapping positions. Preserve probability mass across the two sides and neither outcome. "
                         "Check on the original booked signals and on the broader frozen candidate calendar. Compare fixed 55% "
                         "and monthly validated gates, with exactly the same four-hour costs and funding.")})
    print("2026 broad candidate results", {mode: (result["annual"]["2026"]["all_candidates_new_55"]["booked"],
                                                  result["annual"]["2026"]["all_candidates_new_55"]["verified"]["wins"],
                                                  result["annual"]["2026"]["validated_monthly_cut"]["booked"])
                                            for mode, result in results.items()}, flush=True)


if __name__ == "__main__":
    main(audit.argument_parser(__doc__, include_audit_only=False).parse_args())
