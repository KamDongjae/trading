"""Calibrate the paid long, short and no-win outcomes jointly with prior funded clocks."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

import score_entry_binance_candle_funded_calibrated_transfer as transfer
import score_entry_binance_candle_funded_regime_model_selection as selection
from score_entry_binance_candle_funded_score_order_gate import concordance
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


ORIGIN, CALIBRATION, AUDIT = selection.ORIGIN, selection.CALIBRATION, selection.AUDIT
OUT = transfer.OUT.with_stem("score_entry_binance_candle_funded_joint_score_calibration")
INCUMBENT = selection.INCUMBENT
MODES = ("joint_offsets", "joint_head_interaction")
PRIOR = ("p_calibrated_long", "p_calibrated_short")


def read_tapes():
    ledger, costs, references = ORIGIN.inputs()
    source = ORIGIN.OUT.read_bytes()
    existing = json.loads(source)
    if existing["source_sha256"] != references or any(existing[k] != v for k, v in costs.items()):
        raise ValueError("The historical forecast and the exact funded outcomes must use the same costs and archive")
    frozen = pd.DataFrame(existing["predictions"][INCUMBENT])
    frozen["signal_at"] = pd.to_datetime(frozen.signal_at, format="ISO8601")
    forecasts = ledger.merge(frozen[[*transfer.frontier.KEYS, *PRIOR, "verdict", "net_pct"]],
                             on=transfer.frontier.KEYS, how="left", validate="one_to_one")
    known = forecasts.long_net.where(forecasts.verdict.eq("LONG"), forecasts.short_net)
    if not np.allclose(known, forecasts.net_pct, atol=1e-10, rtol=0.) or forecasts[list(PRIOR)].isna().any(axis=None):
        raise ValueError("All original forecasts must reconcile with their exact long and short payoffs")
    raw = transfer.OUT.read_bytes()
    extension = json.loads(raw)
    paid = extension["settled_orders"]
    sealed_copy = [{field: order[field] for field in transfer.FIELDS} for order in paid]
    if (extension["status"] != "settled" or any(extension[k] != v for k, v in costs.items())
            or extension["prior_model"]["report_sha256"] != sha256(source).hexdigest()
            or sealed_copy != extension["sealed_orders"]
            or transfer.proof_hash(sealed_copy) != extension["sealed_plan_sha256"]):
        raise ValueError("The independent extension must preserve the frozen pre-2026 forecasts and settlement seal")
    fresh = CALIBRATION.history.intervals(pd.DataFrame(extension["settled_orders"]))
    fresh = fresh.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    fresh["cohort"] = "new_quote_" + fresh.cohort
    exact = pd.concat([forecasts, fresh[forecasts.columns.intersection(fresh.columns)]], ignore_index=True).sort_values("timestamp", ignore_index=True)
    if (exact.origin.isna().any() or exact.timestamp.shift(-1).lt(exact.complete_at).any()
            or exact[["long_net", "short_net"]].isna().any(axis=None)
            or not np.allclose(exact.net_pct, exact.long_net.where(exact.verdict.eq("LONG"), exact.short_net), atol=1e-10, rtol=0.)
            or (exact.long_net.gt(0.) & exact.short_net.gt(0.)).any()):
        raise ValueError("The new and original quotes must have distinct clocks and one exact joint payoff label per clock")
    return exact, costs, {"origin_scores_sha256": sha256(source).hexdigest(), "independent_quotes_sha256": sha256(raw).hexdigest()}


def prior_probabilities(rows):
    sides = rows[list(PRIOR)].to_numpy(dtype=float)
    total = sides.sum(axis=1)
    if not np.isfinite(sides).all() or (sides < 0.).any() or (total > 1. + 1e-10).any():
        raise ValueError("Both score heads must belong to one joint probability distribution")
    return np.column_stack([1. - total, sides])


def design(rows, *, interaction):
    priors = prior_probabilities(rows)
    raw_move = 1. - priors[:, 0]
    raw_tilt = np.divide(priors[:, 1], raw_move, out=np.full(len(rows), .5), where=raw_move > 0.)
    move = offsets(raw_move).clip(-4., 4.) / 4.
    tilt = offsets(raw_tilt).clip(-4., 4.) / 4.
    states = np.column_stack([rows.market_regime.eq(state) for state in CALIBRATION.STATES])
    origins = np.column_stack([rows.origin.eq(origin) for origin in ORIGIN.ORIGINS])
    shared = np.column_stack([np.ones(len(rows)), states, origins])
    if not interaction:
        return shared, shared
    movement = np.column_stack([shared, move, np.abs(tilt), move * np.abs(tilt), states * move[:, None]])
    direction = np.column_stack([shared, tilt, move, move * tilt, states * tilt[:, None]])
    return movement, direction


def raw_logits(rows):
    return np.log(prior_probabilities(rows).clip(1e-12, 1.))


def logits(prior, movement, direction, params):
    split = movement.shape[1]
    changed_move = movement @ params[:split]
    changed_direction = direction @ params[split:]
    return prior + np.column_stack([np.zeros(len(prior)), changed_move + changed_direction, changed_move - changed_direction])


def joint_target(rows):
    return np.select([rows.long_net.gt(0.), rows.short_net.gt(0.)], [1, 2], default=0)


def fit_columns(prior, movement, direction):
    base = raw_logits(prior)
    labels = np.eye(3)[joint_target(prior)]
    weights = weighted_windows(prior).to_numpy()
    penalty = np.full(movement.shape[1] + direction.shape[1], 2. * MIN_CALIBRATION)
    penalty[[0, movement.shape[1]]] = .5 * MIN_CALIBRATION
    start = np.zeros(len(penalty))
    if prior.empty:
        return start

    def loss(params):
        values = logits(base, movement, direction, params)
        log_prob = values - logsumexp(values, axis=1, keepdims=True)
        residual = (np.exp(log_prob) - labels) * weights[:, None]
        objective = -weights @ (labels * log_prob).sum(axis=1) + .5 * (penalty @ params ** 2)
        derivative = np.r_[movement.T @ (residual[:, 1] + residual[:, 2]), direction.T @ (residual[:, 1] - residual[:, 2])]
        return objective, derivative + penalty * params

    result = minimize(loss, start, jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(f"Joint score calibration did not converge: {result.message}")
    return result.x


def fit(prior, interaction):
    return fit_columns(prior, *design(prior, interaction=interaction))


def predict_columns(rows, params, movement, direction):
    values = logits(raw_logits(rows), movement, direction, params)
    p = np.exp(values - logsumexp(values, axis=1, keepdims=True))
    long, short = p[:, 1], p[:, 2]
    take_long = long >= short
    return rows.assign(p_calibrated_long=long, p_calibrated_short=short, probability=np.maximum(long, short),
                       verdict=np.where(take_long, "LONG", "SHORT"), net_pct=rows.long_net.where(take_long, rows.short_net))


def predict(rows, params, *, interaction):
    return predict_columns(rows, params, *design(rows, interaction=interaction))


def forecasts(rows, method):
    archive = rows.loc[rows.cohort.isin(ORIGIN.TRAIN)]
    fit_cache, batches, timing = {}, [], []
    interaction = method == "joint_head_interaction"
    for month, offers in rows.groupby("block_start", sort=True):
        cutoff = min(month, ORIGIN.BEFORE_2025) if month < ORIGIN.BEFORE_2026 else ORIGIN.BEFORE_2026
        if cutoff not in fit_cache:
            past = AUDIT.recent(archive, cutoff)
            fit_cache[cutoff] = (fit(past, interaction), past)
        params, past = fit_cache[cutoff]
        batches.append(predict(offers, params, interaction=interaction))
        last = past.complete_at.max()
        timing.append({"month_kst": month.isoformat(), "cutoff_kst": cutoff.isoformat(), "fit_clocks": len(past),
                       "last_training_exit_kst": last.isoformat() if pd.notna(last) else None})
    coefficients = {cutoff.isoformat(): params.tolist() for cutoff, (params, _) in fit_cache.items()}
    return pd.concat(batches).sort_index().assign(method=method), timing, coefficients


def diagnostics(rows):
    if rows.empty:
        return {"joint_brier": None, "direction_correct_given_either_wins": None, "eligible_direction_clocks": 0}
    target = joint_target(rows)
    decisive = target != 0
    picked = np.where(rows.verdict.eq("LONG"), 1, 2)
    return {"joint_brier": float(np.square(prior_probabilities(rows) - np.eye(3)[target]).sum(axis=1).mean()),
            "eligible_direction_clocks": int(decisive.sum()),
            "direction_correct_given_either_wins": float((picked[decisive] == target[decisive]).mean()) if decisive.any() else None}


def fixed_comparison(sample, rows):
    picked = rows.loc[rows.probability.ge(TARGET)]
    out = selection.evaluate(sample, rows, picked)
    return {**out, "forecast_quality": diagnostics(rows),
            "rank_within_market_regime_direction_and_origin": concordance(rows, ("market_regime", "verdict", "origin")),
            "rank_by_regime": {state: concordance(group, ("verdict", "origin")) for state, group in rows.groupby("market_regime")},
            "by_regime": selection.regime_results(sample, rows, picked)}


def run():
    base, costs, sources = read_tapes()
    base = base.assign(probability=base[list(PRIOR)].max(axis=1), method=INCUMBENT)
    sources_base = {INCUMBENT: base}
    audit, parameters = {}, {}
    for method in MODES:
        sources_base[method], audit[method], parameters[method] = forecasts(base, method)
    after_2026 = base.signal_at.ge(ORIGIN.BEFORE_2026)
    cohorts = {"independent_2025": base.cohort.isin(ORIGIN.new_year.NEW.values()),
               "independent_2026": after_2026 & base.cohort.isin(transfer.frontier.INDEPENDENT),
               "separate_2026": after_2026 & base.cohort.eq(CALIBRATION.TRANSFER),
               "independent_quote_extension_2026": base.cohort.str.startswith("new_quote_")}
    prior = {year: selection.select_rules(sources_base, year) for year in (ORIGIN.BEFORE_2025, ORIGIN.BEFORE_2026)}
    results = {}
    for label, take in cohorts.items():
        sample = base.loc[take]
        year = ORIGIN.BEFORE_2025 if label.endswith("2025") else ORIGIN.BEFORE_2026
        receipt = dict.fromkeys(sample.block_start.unique(), prior[year])
        comparisons = {name: fixed_comparison(sample, rows.loc[sample.index]) for name, rows in sources_base.items()}
        known, chosen = selection.apply_rules(sources_base, sample, receipt, "select_model")
        results[label] = {"available_exact_clocks": len(sample), "fixed_55_score": comparisons,
                          "earlier_certified_regime_rule": selection.evaluate(sample, known, chosen)}
        print(label, {name: (v["n"], v["wins"], round(v["sum_net_pct"], 3)) for name, comp in comparisons.items()
                      for v in [comp["selected"]["financial"]["verified"]]}, "certified", len(chosen), flush=True)
    write_json(OUT, {**costs, "observed_at_kst": kst_now().isoformat(), "sources": sources, "exact_clocks": len(base),
                     "score_and_realized_win_floor": TARGET, "fit_chronology": audit, "frozen_coefficients": parameters,
                     "earlier_regime_rules": list(prior.values()),
                     "results": results,
                     "protocol": ("Preserve the frozen three-outcome scores and fit a joint correction using only settled prior clocks. "
                                  "Compare additive movement and direction corrections with interactions between both score heads and "
                                  "market-regime slopes. Freeze before the evaluation calendar. Reuse the original funded long and short "
                                  "outcomes at identical four-hour costs. Test rank order within month, regime and direction and compare "
                                  "scores at the fixed 55-point floor and with rules certified only on earlier forecasts.")})


if __name__ == "__main__":
    run()
