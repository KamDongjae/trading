"""Train ordering of paid wins and losses across separate Binance entry clocks."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_vintage_cost_calibration as vintage
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now, score_win_order
from simulation_review import write_json


ARCHIVE, BASE, REF, REPLAY, STUDY, cross = vintage.ARCHIVE, vintage.BASE, vintage.REF, vintage.REPLAY, vintage.STUDY, vintage.cross
OUT = vintage.OUT.with_stem("score_entry_binance_candle_admission_order_fit")
RAW, PREVIOUS = "registered", "vintage_probability"
POINT, PAIRS = "pointwise_price_capped", "cross_clock_order"
METHODS = (RAW, PREVIOUS, POINT, PAIRS)
ORDER_GROUPS = ["block_start", "market_regime", "verdict"]
FEATURES = ("r1", "r4", "relative4", "relative24", "sd24", "log_turnover", "flow4", "trend_efficiency12")


def load_inputs():
    book, terms, hashes = vintage.inputs()
    blob = vintage.OUT.read_bytes()
    existing = json.loads(blob)
    if (existing["status"] != "historical_validation" or existing["sources"] != hashes
            or any(existing[k] != val for k, val in terms.items())
            or STUDY.proof_hash(existing["evidence"]) != existing["evidence_sha256"]):
        raise ValueError("The cross-clock model requires the verified vintage probability inputs and cost terms")
    previous, timing = vintage.fit_forecasts(book)
    held = previous[vintage.BOTH].loc[lambda rows: rows.signal_at.ge(REF.START)]
    expected = existing["evidence"]["independent_2026"]["all"][vintage.BOTH]
    if timing != existing["evidence"]["fit_chronology"] or vintage.stages(REPLAY.entries(held)) != expected["at_55"]:
        raise ValueError("The comparison must reproduce the earlier-only vintage correction")
    positions = book[[*REF.CLOCK, "contract", "ticker"]]
    candles = STUDY.FRESH.score_features(positions, positions.iloc[:0][REF.CLOCK], since=vintage.refit.EARLIER,
                                          supplemental=cross.measurements)
    fields = candles.set_index(REF.KEYS)[list(FEATURES)]
    valid = pd.MultiIndex.from_frame(book[REF.KEYS])
    if not fields.index.is_unique or not valid.isin(fields.index).all() or not np.isfinite(fields.loc[valid]).all(axis=None):
        raise ValueError("Every candidate must have the same complete hourly inputs available before its original signal")
    enriched = book.drop(columns=list(set(FEATURES).intersection(book.columns))).join(fields, on=REF.KEYS, validate="one_to_one")
    return enriched, previous[vintage.BOTH], terms, {**hashes, vintage.OUT.name: sha256(blob).hexdigest()}


def design(rows):
    context = vintage.design(rows, True)
    sign = np.where(rows.verdict.eq("LONG"), 1., -1.)
    hour_impulse = rows.r1 - rows.r4 / 4.
    relative_impulse = rows.relative4 - rows.relative24 / 6.
    signed = np.column_stack([sign * hours for hours in (rows.r1 / 2., hour_impulse / 2., rows.relative4 / 4.,
                                                         relative_impulse / 4., rows.flow4 * 2., rows.trend_efficiency12)])
    rotation = np.column_stack([rows.sd24 / 2., rows.log_turnover / 2.])
    return np.column_stack([context, np.tanh(signed), np.tanh(rotation)])


def rank_pairs(known):
    groups = known.groupby(ORDER_GROUPS).indices
    outcomes = known.net_pct.gt(0.).to_numpy()
    pieces = []
    for indexes in groups.values():
        wins, losses = indexes[outcomes[indexes]], indexes[~outcomes[indexes]]
        if len(wins) and len(losses):
            left, right = np.repeat(wins, len(losses)), np.tile(losses, len(wins))
            pieces.append((left, right, np.full(len(left), len(indexes) / len(left))))
    if not pieces:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=float)
    return tuple(np.concatenate(items) for items in zip(*pieces, strict=True))


def objective(parameters, inputs, probability_direction, anchor, won, pairs):
    hurdle = expit(anchor + inputs @ parameters)
    score = (probability_direction * hurdle).clip(1.e-10, 1. - 1.e-10)
    probability_loss = -np.where(won, np.log(score), np.log1p(-score)).sum()
    derivative = (1. - hurdle) / (1. - score)
    residual = score - won
    left, right, weight = pairs
    score_odds = logit(score)
    difference = score_odds[right] - score_odds[left]
    movement = weight * expit(difference)
    np.add.at(residual, left, -movement)
    np.add.at(residual, right, movement)
    penalty = 12.
    return (probability_loss + weight @ np.logaddexp(0., difference) + .5 * penalty * parameters @ parameters,
            inputs.T @ (derivative * residual) + penalty * parameters)


def fit(known, *, include_pairs):
    matrix = design(known)
    pairs = rank_pairs(known)
    if not include_pairs:
        pairs = tuple(values[:0] for values in pairs)
    anchor = logit(known.raw_cost_cover.to_numpy().clip(1.e-6, 1. - 1.e-6))
    fitted = minimize(objective, np.zeros(matrix.shape[1]), jac=True, method="L-BFGS-B",
                      args=(matrix, known.raw_price_support.to_numpy(), anchor, known.net_pct.gt(0.).to_numpy(), pairs))
    if not fitted.success:
        raise ValueError(f"The cross-clock probability fit did not converge: {fitted.message}")
    return fitted.x, len(pairs[0])


def predict(rows, beta):
    anchor = logit(rows.raw_cost_cover.clip(1.e-6, 1. - 1.e-6))
    scored = rows.assign(probability=rows.raw_price_support * expit(anchor + design(rows) @ beta))
    side = np.where(scored.signed_strength.ge(0.), "LONG", "SHORT")
    if not (scored.verdict.eq(side) & scored.probability.between(0., scored.raw_price_support)).all():
        raise ValueError("The score must preserve the published direction and stay within its price probability")
    return scored


def walk(book, previous):
    settled = book.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    past = book.loc[settled.lt(REF.START)]
    timetable = [*past.groupby("block_start"), (REF.START, book.loc[book.signal_at.ge(REF.START)])]
    rated, receipts = {method: [] for method in METHODS}, {}
    for cutoff, offered in timetable:
        known = past.loc[settled.loc[past.index].lt(cutoff)]
        check = offered.loc[offered.index.isin(previous.index)]
        if check.empty or min(known.net_pct.gt(0.).sum(), known.net_pct.le(0.).sum()) < MIN_CALIBRATION:
            continue
        if check.signal_at.lt(cutoff).any() or not settled.loc[known.index].lt(cutoff).all():
            raise ValueError("Fitting and context pairs must use only outcomes already settled before this fold")
        fitted, detail = {}, {}
        for method, pair_loss in ((POINT, False), (PAIRS, True)):
            fitted[method], detail[method] = fit(known, include_pairs=pair_loss)
        if detail[PAIRS] < MIN_CALIBRATION:
            raise ValueError("A supported fit needs comparable earlier winning and losing positions")
        receipts[cutoff.isoformat()] = {"positions": len(known), "latest_fit_receipt_kst": settled.loc[known.index].max().isoformat(),
                                      "cross_clock_pairs": detail[PAIRS], "forecast_clocks": len(check)}
        rated[RAW].append(check)
        rated[PREVIOUS].append(check.assign(probability=previous.loc[check.index, "probability"]))
        for method, beta in fitted.items():
            rated[method].append(predict(check, beta))
    return {method: pd.concat(parts).sort_values("signal_at") for method, parts in rated.items()}, receipts


def assess(fixed, trial):
    record = vintage.compare(fixed, trial)
    return {**record, "winner_order_within_month_regime_and_side": score_win_order(trial, "probability", ORDER_GROUPS),
            "winner_order_within_regime_and_side": score_win_order(trial, "probability", ORDER_GROUPS[1:])}


def by_scope(book, models):
    groups = {"all": book, **dict(vintage.refit.scopes(book)),
              **{f"calendar/{cohort}": group for cohort, group in book.groupby("cohort", sort=True)}}
    return {key: {mode: assess(rows, arm.loc[rows.index]) for mode, arm in models.items()} for key, rows in groups.items()}


def run():
    book, previous, terms, hashes = load_inputs()
    with threadpool_limits(limits=2):
        rated, timing = walk(book, previous)
    fixed = rated[RAW]
    earlier = fixed.loc[fixed.signal_at.lt(REF.START)]
    held = fixed.loc[fixed.signal_at.ge(REF.START)]
    calibration = by_scope(earlier, rated)
    proof = by_scope(held, rated)
    directions = {mode: int(arm.verdict.eq(np.where(arm.signed_strength.ge(0.), "LONG", "SHORT")).sum())
                  for mode, arm in rated.items()}
    if (len(held) != int(book.signal_at.ge(REF.START).sum())
            or any(count != len(fixed) for count in directions.values())):
        raise ValueError("All later quotes and all signal directions must remain aligned")
    frames = {mode: REPLAY.admission_frames(fixed, arm.assign(
        cohort=np.where(arm.signal_at.lt(REF.START), "prior_2025", "chronological_2026"))) for mode, arm in rated.items()}
    watched = ARCHIVE.observe(frames, "chronological_2026", cross_calendar=False)
    records = {"fit_chronology": timing, "earlier_out_of_time_positions": len(earlier), "independent_clocks": len(held),
               "aligned_signals": directions, "earlier_2025": calibration, "independent_2026": proof, "six_hour_rules": watched}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
                    "evidence": records, "evidence_sha256": STUDY.proof_hash(records),
                    "scope": ("Keep one original Binance nominee and direction per four-hour clock. Fit a bounded funded "
                    "probability to older exact outcomes using the same recent-vintage and closed-hour inputs. Compare pointwise "
                    "probability loss to the same loss plus comparisons of wins and losses at different clocks in the same "
                    "month, market regime and side. Weight each context by its number of observations, not by its quadratic "
                    "number of pairs. Score the 2026 clocks after freezing the pre-2026 fit. Measure ordering, real fees, slippage "
                    "and funding, equal entry budgets, and six-hour rule candidate and confirmation states.")})
    for mode, row in proof["all"].items():
        match = row["equal_trade_count_at_original_55"]
        print(mode, "winning-ranked-higher", row["winner_order_within_month_regime_and_side"]["winning_score_higher_pct"],
              "same budget", match["trial"]["wins"], "/", match["trial"]["n"],
              "paid wins", round(match["net_delta_pct_points"], 3), "pp relative to raw", flush=True)


if __name__ == "__main__":
    run()
