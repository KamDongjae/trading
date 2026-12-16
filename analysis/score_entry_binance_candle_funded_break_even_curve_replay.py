"""Test whether a conditional price-magnitude curve improves cost-adjusted four-hour scores."""

from functools import partial
from hashlib import sha256

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_carry_gate as carry
import score_entry_binance_candle_severity_direction_replay as severity
import score_entry_binance_candle_two_minute_direction_replay as paired
from score_entry_context import FEE, SLIP, entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now
from simulation_review import write_json


ARCHIVE, REF, STUDY, CROSS = paired.ARCHIVE, paired.REF, paired.STUDY, paired.cross
OUT = severity.OUT.with_stem("score_entry_binance_candle_funded_break_even_curve_replay")
CURVES = ("break_even_without_carry", "break_even_with_prior_carry", "local_break_even_with_prior_carry")
ANALOG_SHRINKAGE = 24.
SIDES = ("LONG", "SHORT")


def price_labels(rows, terms):
    fee, slip = terms["fee_per_side"], terms["slippage_per_side"]
    if (fee, slip) != (FEE, SLIP):
        raise ValueError("Use the same execution model as the recorded four-hour positions")
    ratio = ((1. + fee + (rows.long_net_pct - rows.long_funding_pct) / 100.)
             * (1. + slip) / ((1. - slip) * (1. - fee)))
    if not np.isfinite(ratio).all() or not ratio.gt(0.).all():
        raise ValueError("The exact net payoff must imply a valid positive gross price")
    _, short_before_funding = entry_returns(pd.Series("SHORT", index=rows.index), 1., ratio)
    short_funding = -rows.long_funding_pct * (1. + slip) / (1. - slip)
    if not np.allclose(short_before_funding + short_funding, rows.short_net_pct, rtol=0., atol=1.e-8):
        raise ValueError("The reconstructed gross price and funding must reproduce the independent short quote")
    log_move = 100. * np.log(ratio)
    if not np.sign(log_move.where(log_move.abs().gt(1.e-10), 0.)).eq(rows.price_sign).all():
        raise ValueError("The price curve needs the original four-hour raw price directions")
    return rows.assign(price_magnitude=log_move.abs().div(return_scale(rows)))


def return_scale(rows):
    return (2. * rows.sd24).clip(lower=.25)


def price_threshold(sum_rates, side, fee, slip):
    sign = 1. if side == "LONG" else -1.
    slipped_entry = 1. + sign * slip
    setup = (1. + sign * fee) * slipped_entry + sum_rates
    multiplier = (1. - sign * fee) * (1. - sign * slip)
    if not np.isfinite(setup).all() or not (setup > 0.).all():
        raise ValueError("A break-even boundary must be a positive finite price")
    return sign * 100. * np.log(setup / multiplier)


def analog_inputs(rows):
    return np.column_stack([np.tanh(np.abs(rows.relative4) / return_scale(rows)),
                            np.tanh(rows.log_turnover), np.tanh(rows.sd24 / 2.)])


def survival(known, offered, boundary, side, *, local):
    sign = 1 if side == "LONG" else -1
    same_direction = known.loc[known.price_sign.eq(sign)]
    if len(same_direction) < MIN_CALIBRATION:
        raise ValueError("A break-even curve requires prior observations on both price directions")
    sizes = same_direction.price_magnitude.to_numpy()
    cut = boundary.to_numpy() / return_scale(offered).to_numpy()
    cleared = sizes[None, :] > cut[:, None]
    pooled = (cleared.sum(axis=1) + 1.) / (len(sizes) + 2.)
    if local:
        distance = (analog_inputs(offered)[:, None, :] - analog_inputs(same_direction)[None, :, :]) ** 2
        same_regime = offered.market_regime.to_numpy()[:, None] == same_direction.market_regime.to_numpy()[None, :]
        weights = np.exp(-distance.sum(axis=2) / (2. * .6 ** 2)) * same_regime
        pooled = ((weights * cleared).sum(axis=1) + ANALOG_SHRINKAGE * pooled) / (weights.sum(axis=1) + ANALOG_SHRINKAGE)
    return np.where(cut <= 0., 1., pooled)


def cost_curve_scores(known, offered, fixed, terms, *, methods=CURVES):
    fee, slip = terms["fee_per_side"], terms["slippage_per_side"]
    no_carry = pd.Series(0., index=offered.index)
    carry_rates = offered.sum_median_prior_rate.where(offered.schedule_status.eq("forecast"), 0.)
    if not np.isfinite(carry_rates).all():
        raise ValueError("Projected carry must depend on strictly earlier funded rates")
    scores = {}
    for name in methods:
        rates = no_carry if name == CURVES[0] else carry_rates
        passing = {side: survival(known, offered, price_threshold(rates, side, fee, slip), side, local=name == CURVES[2])
                   for side in SIDES}
        coverage = np.where(fixed.verdict.eq("LONG"), passing["LONG"], passing["SHORT"])
        probability = fixed.prefill_price_up.where(fixed.verdict.eq("LONG"), fixed.prefill_price_down) * coverage
        scores[name] = probability
    return scores


def forecast(known, offered, *, terms):
    fitted, _ = severity.fit_forecasts(known)
    adjusted = offered.assign(original_up_nonflat=severity.conditional_up(offered, fitted))
    model = (np.zeros_like(fitted["pooled"]), fitted["costs"])
    fixed = severity.paid.score(adjusted, model, "hourly")
    scores = cost_curve_scores(known, offered, fixed, terms)
    return {paired.CONTROL: fixed, **{name: fixed.assign(probability=value) for name, value in scores.items()}}


def assess(rows, scores):
    fixed = scores.pop(paired.CONTROL)
    if not fixed.index.isin(rows.index).all():
        raise ValueError("All variants must use the exact original nominees")
    results = {}
    won = fixed.net_pct.gt(0.)
    brier = float((fixed.probability - won).pow(2).mean())
    for name, alternative in scores.items():
        if (not alternative.verdict.equals(fixed.verdict) or not alternative.signed_strength.equals(fixed.signed_strength)
                or not alternative.net_pct.equals(fixed.net_pct)):
            raise ValueError("Only the estimated probability of clearing costs may vary")
        results[name] = {**paired.compare(fixed, alternative),
                         "funded_probability_brier": {"fixed": brier, "trial": float((alternative.probability - won).pow(2).mean())}}
    return fixed, results


def causal_prior_scores(past, predict):
    ready = past.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    forecasts, audit = {}, []
    for month, offered in past.groupby("block_start", sort=True):
        earlier = past.loc[ready.lt(month)]
        if min(earlier.price_sign.gt(0.).sum(), earlier.price_sign.lt(0.).sum()) < MIN_CALIBRATION:
            continue
        offered = offered.assign(cohort="earlier_2025")
        for name, scored in predict(earlier, offered).items():
            forecasts.setdefault(name, []).append(scored)
        audit.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": ready.loc[earlier.index].max().isoformat(),
                      "fit_count": len(earlier), "graded_contracts": len(offered)})
    if not audit:
        raise ValueError("Earlier adaptive scores require separate earlier up and down price observations")
    return {name: pd.concat(parts) for name, parts in forecasts.items()}, audit


def run():
    base, terms, hashes = severity.source_rows()
    expanded, prior = paired.supplement(base, terms)
    estimated, files = carry.funding_estimates(expanded, carry.archive.CACHE)
    labeled = price_labels(estimated, terms)
    original = labeled.loc[~labeled.training_extension]
    before = labeled.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    past = labeled.loc[before.lt(REF.START)]
    later = original.loc[original.signal_at.ge(REF.START)]
    if not original[REF.KEYS].equals(base[REF.KEYS]) or later.empty or not labeled.index.is_unique:
        raise ValueError("The expanded calibration must preserve each earlier and tested contract")
    model = partial(forecast, terms=terms)
    with threadpool_limits(limits=2):
        walked, training = paired.walk(original, predictor=model)
        fixed_2025 = model(past, later)
        earlier_scores, chronology = causal_prior_scores(past, model)
    frames = {name: severity.admission_frames(walked[paired.CONTROL], scored) for name, scored in walked.items() if name != paired.CONTROL}
    combined = {name: pd.concat([earlier_scores[name], scored.assign(cohort="frozen_2026")])
                for name, scored in fixed_2025.items()}
    fixed_frames = {name: severity.admission_frames(combined[paired.CONTROL], scored) for name, scored in combined.items() if name != paired.CONTROL}
    fixed, comparisons = assess(original, walked)
    frozen, confirmation = assess(later, fixed_2025)
    if not fixed[REF.KEYS].equals(frozen[REF.KEYS]):
        raise ValueError("The monthly and frozen replays must reserve the same later trade opportunities")
    coverage = {**files, "by_cohort": {key: {"all": len(rows), "projected_schedule": int(rows.schedule_status.eq("forecast").sum())}
                                     for key, rows in labeled.groupby("cohort")}}
    expanding = {"fit_count": len(past), "frozen_at_kst": REF.START.isoformat(),
                 "latest_prior_settlement_kst": before.loc[past.index].max().isoformat(), "proof": prior, "comparisons": confirmation,
                 "training": chronology, "adaptive_six_hours": ARCHIVE.observe(fixed_frames, "frozen_2026", cross_calendar=False)}
    inputs = labeled.assign(most_recent_rate_kst=labeled.most_recent_rate_kst.map(lambda ts: ts.isoformat() if pd.notna(ts) else None))
    evidence = {"training": training, "coverage": coverage, "comparisons": comparisons, "frozen_2025_validation": expanding,
                "adaptive_six_hours": {key: ARCHIVE.observe(frames, key, cross_calendar=False) for key in sorted(fixed.cohort.unique())},
                "carry_forecasts_sha256": STUDY.proof_hash(CROSS.RECORD(inputs, [*REF.KEYS, "most_recent_rate_kst", "sum_median_prior_rate", "schedule_status"]))}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
              "sources": {**hashes, "move_size_replay_sha256": sha256(severity.OUT.read_bytes()).hexdigest()},
              "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Use only the positive magnitudes of earlier traded moves in a specified direction. Estimate how often "
                       "they clear a price threshold expressed in the current contract's closed-hour volatility. Compare a common "
                       "curve, a curve evaluated at the prior median funding projection, and a regime-weighted curve with the same "
                       "projection. Hold price direction, trade timing and the actual funded payout fixed. Keep one position per clock. "
                       "The fixed 2025 model's six-hour reviews can see only the chronological 2025 predictions and earlier settlements."})
    for name, results in (("monthly", comparisons), ("frozen 2025", confirmation)):
        print(name, [(method, row["at_55_equal_month_regime_side_count"]["all"]["trial"]["n"],
                      row["at_55_equal_month_regime_side_count"]["all"]["trial"]["wins"],
                      round(row["at_55_equal_month_regime_side_count"]["all"]["net_delta_pct_points"], 3))
                     for method, row in results.items()], flush=True)
    print("Earlier fit", expanding["fit_count"], "six-hour entries",
          {k: v["positions"]["paid"]["n"] for k, v in {**evidence["adaptive_six_hours"], "fixed_fit": expanding["adaptive_six_hours"]}.items()}, flush=True)


if __name__ == "__main__":
    run()
