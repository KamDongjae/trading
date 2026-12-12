"""Test positive expected net after calibrating full-universe Binance leaders."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_universe_calibration as calibration
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


SCORE, STUDY = calibration.SCORE, calibration.STUDY
OUT = calibration.OUT.with_stem("score_entry_binance_candle_funded_universe_expected_net")
METHODS = ("score_only", "regime_expected_net", "conditional_expected_net", "positive_after_earlier_month_omissions")
GAMMA_ALPHA = .25


def inputs():
    raw = calibration.OUT.read_bytes()
    previous = json.loads(raw)
    if previous["status"] != "settled":
        raise ValueError("The two calendars need their already verified leader outcomes")
    paths = {"prior_market": calibration.previous_year.OUT, "heldout_market": calibration.universe.OUT}
    source = {name: path.read_bytes() for name, path in paths.items()}
    if any(sha256(blob).hexdigest() != previous["sources"][name + "_sha256"] for name, blob in source.items()):
        raise ValueError("Use the same exact-cost payout sources as the frozen probability calibration")
    earlier, later = (json.loads(blob) for blob in source.values())
    parse = STUDY.CALIBRATION.history.intervals
    receipts = {"older_receipts": parse(pd.DataFrame(earlier["settled_orders"])),
                "held_receipts": parse(pd.DataFrame(later["settled_choices"]["full_universe"]))}
    books, coverage, reused = calibration.paid_books(previous, receipts)
    past, held = books["prior_2025"], books["held_2026"]
    cutoff = SCORE.REPLAY.BEFORE_2026
    timing = SCORE.fit_receipt(past, cutoff)
    if (timing != previous["fit"] or coverage != previous["funding_coverage"] or reused != previous["reused_receipts"]
            or held.signal_at.lt(cutoff).any() or not np.isfinite(pd.concat([past.net_pct, held.net_pct])).all()):
        raise ValueError("The exact entry, four-hour exit and funding must reproduce the independent probability test")
    return previous, sha256(raw).hexdigest(), past, held


def regime_magnitudes(past, held):
    outcomes = []
    for win in (True, False):
        sample = past.loc[past.net_pct.gt(0.).eq(win)].copy()
        weights = weighted_windows(sample)
        amount = sample.net_pct.abs().mul(weights)
        pooled = float(amount.sum() / weights.sum())
        grouped = sample.assign(weight=weights, amount=amount).groupby(["market_regime", "verdict"])[["weight", "amount"]].sum()
        estimate = (grouped.amount + MIN_CALIBRATION * pooled) / (grouped.weight + MIN_CALIBRATION)
        outcomes.append(estimate.reindex(pd.MultiIndex.from_frame(held[["market_regime", "verdict"]])).fillna(pooled).to_numpy())
    return np.column_stack(outcomes)


def conditional_magnitudes(past, held):
    context = past[list(calibration.STATS)].to_numpy()
    means, scales = context.mean(axis=0), context.std(axis=0)
    scales[scales == 0.] = 1.
    designs = [calibration.design(rows, means, scales, contextual=True)[:, 1:] for rows in (past, held)]
    weights = weighted_windows(past).to_numpy()
    gain_or_loss = []
    observed_maxima = []
    with threadpool_limits(limits=1):
        for win in (True, False):
            mask = past.net_pct.gt(0.).eq(win).to_numpy()
            amount = past.net_pct.abs().to_numpy()[mask]
            scale = np.average(amount, weights=weights[mask])
            fit = GammaRegressor(alpha=GAMMA_ALPHA, max_iter=400)
            fit.fit(designs[0][mask], np.maximum(amount / scale, 1e-8), sample_weight=weights[mask])
            gain_or_loss.append(fit.predict(designs[1]) * scale)
            observed_maxima.append(amount.max())
    measures = np.column_stack(gain_or_loss)
    supported = (np.isfinite(measures) & (measures > 0.) & (measures <= observed_maxima)).all(axis=1)
    return np.where(supported[:, None], measures, np.nan)


def expected_net(probability, magnitudes):
    gain, loss = magnitudes.T
    return probability * gain - (1. - probability) * loss


def score_views(source, past, held):
    regime = regime_magnitudes(past, held)
    conditional = conditional_magnitudes(past, held)
    months = past.block_start.unique()
    omissions = [conditional_magnitudes(past.loc[past.block_start.ne(month)], held) for month in months]
    frozen = source["settled_2026_predictions"]
    views = {}
    for name in calibration.METHODS:
        published = STUDY.CALIBRATION.history.intervals(pd.DataFrame(frozen[name])).set_index("signal_at")
        base = held.join(published[["probability", "net_pct"]].add_prefix("frozen_"), on="signal_at", validate="one_to_one")
        if not np.allclose(base.net_pct, base.frozen_net_pct, rtol=0., atol=1e-10):
            raise ValueError("Each payoff veto must use the identical probability vintage and verified outcome")
        probability = base.frozen_probability.to_numpy()
        if not np.isfinite(probability).all():
            raise ValueError("A payoff comparison needs a frozen win probability on every clock")
        minimum = np.min([expected_net(probability, magnitudes) for magnitudes in omissions], axis=0)
        views[name] = base.assign(probability=probability, expected_gain_pct=conditional[:, 0], expected_loss_pct=conditional[:, 1],
                                  regime_expected_net_pct=expected_net(probability, regime), conditional_expected_net_pct=expected_net(probability, conditional),
                                  positive_after_earlier_month_omissions_pct=minimum)
    return views


def compare(offers, selected, *, is_control=False):
    control = calibration.liquidity.original_at_selected_counts(offers, selected)
    measure = SCORE.REPLAY.archive.measure(selected, control)
    proof = SCORE.REPLAY.concordance(selected, SCORE.REPLAY.ORDER_CONTEXT)
    passed = bool(STUDY.frontier.robust_at_cost(selected) and proof["ordering_supported"]
                  and (is_control or measure["passes_55_profit_and_omissions"]))
    excluded = offers.loc[~offers.index.isin(selected.index)].nsmallest(1, "net_pct")
    estimated = selected.conditional_expected_net_pct.dropna()
    return {**measure, "score_order": proof, "passes_score_win_and_profit": passed,
            "mean_expected_net_pct": float(estimated.mean()) if len(estimated) else None,
            "worst_excluded": STUDY.settlement.records(excluded, ["signal_at", "contract", "verdict", "net_pct"])}


def evaluate(rows):
    offered = rows.loc[rows.probability.ge(TARGET)]
    return {"score_only": compare(offered, offered, is_control=True),
            **{method: compare(offered, offered.loc[offered[method + "_pct"].gt(0.)]) for method in METHODS[1:]}}


def run():
    source, digest, past, held = inputs()
    views = score_views(source, past, held)
    results = {}
    for scope, block in held.groupby("scope"):
        results[scope] = {"by_score": {name: evaluate(rated.loc[block.index]) for name, rated in views.items()},
                          "by_regime": {state: {name: evaluate(rated.loc[local.index]) for name, rated in views.items()}
                                        for state, local in block.groupby("market_regime")}}
    passed = {}
    for regime in SCORE.STATES:
        tests = [result["by_regime"][regime] for result in results.values() if regime in result["by_regime"]]
        passed[regime] = [f"{score}/{rule}" for score in views for rule in METHODS[1:] if len(tests) >= 2 and all(
            sample[score][rule]["passes_score_win_and_profit"] for sample in tests)]
    fields = [*calibration.FIELDS, "net_pct", "expected_gain_pct", "expected_loss_pct", *(name + "_pct" for name in METHODS[1:])]
    diagnostics = {"unsupported_conditional_clocks": int(views["raw"].conditional_expected_net_pct.isna().sum()),
                   "unsupported_in_at_least_one_earlier_month_omission": int(views["raw"].positive_after_earlier_month_omissions_pct.isna().sum())}
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *SCORE.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "calibration_sha256": digest, "fit": source["fit"],
                     "gamma_alpha": GAMMA_ALPHA, "earlier_months": past.block_start.nunique(), "test_clocks": len(held), "diagnostics": diagnostics,
                     "heldout_results": results, "passes_all_eligible_samples_by_regime": passed,
                     "forecasts": {name: STUDY.settlement.records(rows, fields) for name, rows in views.items()},
                     "protocol": "Keep the frozen full-universe contract, side, four-hour payout and three win scores. Estimate positive and "
                                 "nonpositive payoff magnitudes separately on funded 2025 leaders. Compare pooled-by-side-and-regime means and "
                                 "regularized conditional Gamma estimates. Estimate expected net with the earlier win probability. Stress the "
                                 "conditional estimates by omitting each 2025 month. Treat forecasts beyond the largest observed magnitude of their "
                                 "earlier outcome as unsupported. Apply each economics filter only to signals scoring at least "
                                 "55 on its fixed win model. Match comparison counts within calendar cohort, month, market regime and direction."})
    print("Expected-net filters passing every eligible sample by regime", passed, flush=True)


if __name__ == "__main__":
    run()
