"""Calibrate a logged-direction score using settled context outcomes."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from score_entry_coverage_shadow import register, registration
from score_entry_net_policy_audit import MIN_CALIBRATION, STATES, TARGET, observed_target
from score_entry_relative_cut_audit import MAX_SETTLEMENT_WINDOW

BITHUMB_CONTEXT_TRIAL = "bithumb_context_calibration"
PRIOR_WINDOWS = MIN_CALIBRATION


def offsets(probability):
    return logit(probability.clip(1e-6, 1 - 1e-6))


def weighted_windows(rows):
    """A busy window supplies at most the weight of one 4h22m observation."""
    window = rows.timestamp.dt.floor(MAX_SETTLEMENT_WINDOW)
    counts = rows.groupby(window).timestamp.transform("size")
    return 1 / counts


def fit_intercept(history, prior):
    if history.empty:
        return prior
    baseline = offsets(history.probability).to_numpy()
    wins = history.logged_net.gt(0).to_numpy()
    weight = weighted_windows(history).to_numpy()
    # A Bernoulli observation provides at most 0.25 curvature in log-odds space.
    prior_precision = .25 * PRIOR_WINDOWS

    def derivative(shift):
        return np.dot(weight, expit(baseline + shift) - wins) + prior_precision * (shift - prior)

    # The likelihood derivative is bounded by the total weight, giving a finite bracket.
    radius = 1 + weight.sum() / prior_precision
    return float(brentq(derivative, prior - radius, prior + radius))


def fit_cells(past):
    venue_shift = fit_intercept(past, 0)
    cuts = {}
    for regime in STATES:
        cuts[regime] = {}
        for side in ("LONG", "SHORT"):
            cell = past.market_regime.eq(regime) & past.verdict.eq(side)
            local = past.loc[cell]
            # Build the prior outside this cell so its own results enter once.
            shift = fit_intercept(local, fit_intercept(past.loc[~cell], 0)) if len(local) else venue_shift
            cuts[regime][side] = {
                "shift": shift, "cut": float(expit(logit(TARGET) - shift)), "earlier_signals": len(local),
                "source": "regime_and_direction" if len(local) else "venue",
                "earlier_window_weight": float(weighted_windows(local).sum()),
                "earlier_results": observed_target(local.logged_net),
            }
    return venue_shift, cuts


def register_bithumb(path, scored, *, block, revision, frozen_at, expires):
    existing = registration(path, BITHUMB_CONTEXT_TRIAL, block)
    if existing is not None:
        status = "already_registered" if existing["score_revision"] == revision else "registered_score_replaced"
        return {"status": status, **existing}
    if scored.empty:
        return {"status": "no_settled_history", "block_start_kst": block.isoformat()}
    evidence = scored.loc[scored.venue.eq("bithumb") & scored.complete_at.lt(block)].copy()
    if evidence.empty:
        return {"status": "no_settled_history", "block_start_kst": block.isoformat()}
    if not evidence.timestamp.lt(block).all():
        raise ValueError("Context calibration must only use earlier signals")
    venue_shift, cuts = fit_cells(evidence.assign(probability=evidence.p_logged))
    plan = {
        "trial_kind": "regime_and_direction_probability_calibration",
        "baseline_cut": TARGET, "calibrated_probability_cut": TARGET, "venue_shift": venue_shift,
        "calibration_signals": len(evidence), "prior_windows": PRIOR_WINDOWS,
        "latest_calibration_outcome_kst": pd.Timestamp(evidence.complete_at.max()).isoformat(), "cuts": cuts,
    }
    saved = register(path, exchange=BITHUMB_CONTEXT_TRIAL, block=block, revision=revision,
                     frozen_at=frozen_at, expires=expires, plan=plan)
    return {"status": "registered" if saved["newly_registered"] else "already_registered", **saved}
