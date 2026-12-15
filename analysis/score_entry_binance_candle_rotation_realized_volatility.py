"""Test whether pre-entry realized volatility identifies cost-covering rotation clocks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_market_transition as transition
import score_entry_binance_candle_leader_rotation_long as rotation
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_dense_training as dense
import score_entry_binance_candle_rotation_direction_switch as direction
import score_entry_binance_candle_rotation_payoff_ranking as payoff
import score_entry_binance_candle_rotation_probability as model
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from simulation_review import write_json


AUDIT = model.AUDIT
OUT = model.OUT.with_stem("score_entry_binance_candle_rotation_realized_volatility")
ROUND_TRIP_LOG_MOVE = np.log((1 + AUDIT.FEE) * (1 + AUDIT.SLIP) / ((1 - AUDIT.FEE) * (1 - AUDIT.SLIP)))
FEATURES = ("prior_volatility_vs_cost", "recent_volatility_expansion")
ARMS = {"level_calibration": (), "realized_volatility": FEATURES}


def volatility(bars, clocks):
    close = rotation.clean_hours(bars).close
    squared = np.log(close).diff().pow(2)
    latest = squared.rolling(4).sum().pow(.5)
    earlier = (4. * squared.shift(4).rolling(24).mean()).pow(.5)
    floor = .01 * ROUND_TRIP_LOG_MOVE
    known = earlier.notna() & latest.notna()
    features = pd.DataFrame({FEATURES[0]: np.log(earlier.clip(lower=floor) / ROUND_TRIP_LOG_MOVE).clip(-4., 4.),
                             FEATURES[1]: np.log(latest.clip(lower=floor) / earlier.clip(lower=floor)).clip(-4., 4.)})
    # Archive indices are candle opens. The candle opened one hour earlier closes at the signal.
    return features.where(known).reindex(clocks - rotation.HOUR).set_axis(clocks)


def attach_volatility(book, hourly_history):
    legacy = rotation.ARCHIVE.ARCHIVES[2023]
    parts = []
    for ticker, rows in book.groupby("ticker"):
        bars = rotation.breakout.reclaim.candles(ticker, legacy / f"{ticker}.pkl", hourly_history / f"binance_{ticker}_1h.csv")
        clocks = pd.DatetimeIndex(rows.signal_at)
        parts.append(volatility(bars, clocks).set_axis(rows.index))
    return book.join(pd.concat(parts), validate="one_to_one")


def movement_fit(history, fields):
    y = history.can_pay.to_numpy(dtype=float)
    x = history[list(fields)].assign(intercept=1.).to_numpy()
    p = logit(history.predicted_movement.clip(.001, .999)).to_numpy()
    weights = history.groupby("signal_at").signal_at.transform("size").rdiv(1.).to_numpy()
    clocks = history.signal_at.nunique()
    positive = float(weights @ y)
    coefficients = np.zeros(x.shape[1])
    receipt = {"training_clocks": clocks, "training_candidates": len(history), "profitable_side_present": int(y.sum()),
               "latest_known_exit_kst": history.complete_at.max().isoformat() if len(history) else None}
    if clocks < 2 * MIN_CALIBRATION or min(positive, clocks - positive) < 4:
        return coefficients, {**receipt, "fit": "prior"}

    def objective(terms):
        z = p + x @ terms
        loss = weights @ (np.logaddexp(0., z) - y * z) + 6. * np.dot(terms, terms)
        gradient = x.T @ (weights * (expit(z) - y)) + 12. * terms
        return float(loss), gradient

    bounds = [(0., None) if name == FEATURES[0] else (None, None) for name in (*fields, "intercept")]
    estimate = minimize(objective, coefficients, jac=True, bounds=bounds, method="L-BFGS-B")
    if not estimate.success or not np.isfinite(estimate.x).all():
        raise ValueError(f"Unable to fit the realized movement probability: {estimate.message}")
    return estimate.x, {**receipt, "fit": "regularized_logistic_offset",
                        "coefficients": dict(zip((*fields, "intercept"), estimate.x.tolist(), strict=True))}


def forecasts(book):
    base = book.assign(estimated_movement=book.predicted_movement)
    outputs, receipts = {mode: [] for mode in ARMS}, []
    with threadpool_limits(limits=1):
        for month, upcoming in base.groupby("block_start", sort=True):
            earlier = AUDIT.recent(base, month).dropna(subset=list(FEATURES))
            fits = {}
            for mode, fields in ARMS.items():
                terms, fits[mode] = movement_fit(earlier, fields)
                x = upcoming[list(fields)].fillna(0.).assign(intercept=1.).to_numpy()
                p = logit(upcoming.predicted_movement.clip(.001, .999)).to_numpy()
                movement = pd.Series(expit(p + x @ terms), index=upcoming.index)
                movement = movement.where(upcoming[list(FEATURES)].notna().all(axis=1), upcoming.predicted_movement)
                outputs[mode].append(upcoming.assign(estimated_movement=movement))
            receipts.append({"month_kst": month.isoformat(), "fits": fits})
    arms = {"original": base, **{mode: pd.concat(parts).sort_index() for mode, parts in outputs.items()}}
    for mode, rows in arms.items():
        score = rows.estimated_movement * rows.original_probability
        if not score.between(0., 1.).all() or not score.le(rows.estimated_movement).all():
            raise ValueError("Net win probability must stay within cost-covering movement probability")
        arms[mode] = rows.assign(probability=score, forecast=score)
    return arms, receipts


def highest_half(rows):
    contexts = ["block_start", "market_regime", "verdict"]
    ordered = rows.sort_values(["probability", "signal_at"], ascending=[False, True], kind="stable")
    by_context = ordered.groupby(contexts)
    return ordered.loc[by_context.cumcount().lt(by_context.signal_at.transform("size") // 2)]


def evaluate(arms):
    base = arms["original"]
    outcome = {}
    keys = ["signal_at", "contract", "verdict", "timestamp", "complete_at", "net_pct"]
    for mode, arm in arms.items():
        if not arm[keys].equals(base[keys]):
            raise ValueError("Volatility calibration must preserve direction, contract, payoff and entry time")
        adaptive, decisions = model.adaptive(arm)
        annual = {}
        for year, rows in arm.groupby(arm.signal_at.dt.year):
            reference = base.loc[rows.index]
            top = highest_half(rows)
            selected = rows.loc[rows.probability.ge(TARGET)]
            annual[str(year)] = {"all": AUDIT.quality(rows), "feature_coverage": int(rows[list(FEATURES)].notna().all(axis=1).sum()),
                                 "movement_brier": float((rows.estimated_movement - rows.can_pay).pow(2).mean()),
                                 "net_win_brier": float((rows.probability - rows.original_win).pow(2).mean()),
                                 "score_order": score_win_order(rows, "probability", ("block_start", "market_regime", "verdict")),
                                 "high_score_half_same_count": transition.same_count(reference, mode,
                                     filter_rule=lambda rows, _: rows.loc[rows.index.isin(top.index)]),
                                 "fixed_above_55": costs.robust(selected),
                                 "fixed_above_55_by_regime_and_direction": {f"{state}/{side}": observed_target(group.net_pct)
                                     for (state, side), group in selected.groupby(["market_regime", "verdict"])}}
        outcome[mode] = {"annual": annual, "adaptive_holdout": costs.robust(adaptive), "threshold_decisions": decisions}
    return outcome


def main(args):
    snapshot = joblib.load(args.study_panel)
    source = args.direction_report.read_bytes()
    prior = json.loads(source)
    refs = snapshot["references"]
    settings = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
    if prior["references"] != refs or tuple(prior[key] for key in settings) != (AUDIT.FEE, AUDIT.SLIP, 5, 240):
        raise ValueError("The study requires the original priced rotation validation cohort")
    exact = model.panel(snapshot["books"])
    hourly, _ = payoff.proxy_sample(args, exact, refs)
    original, _ = dense.train_proxy(hourly, exact)
    selected = direction.frozen_contracts(original)
    book = selected.assign(verdict=selected.original_side, net_pct=selected.original_net_pct)
    for year, rows in book.groupby(book.signal_at.dt.year):
        summary = AUDIT.quality(rows)["verified"]
        expected = prior["annual"][str(year)]["retained"]["all_slots"]["verified"]
        if (summary["n"], summary["wins"]) != (expected["n"], expected["wins"]) or not np.isclose(
                summary["sum_net_pct"], expected["sum_net_pct"], atol=1e-10, rtol=0.):
            raise ValueError(f"The unchanged {year} side choices must reproduce the prior net outcomes")
    book = attach_volatility(book, args.hourly_history)
    arms, fits = forecasts(book)
    outcomes = evaluate(arms)
    feature_bytes = book[["signal_at", "contract", *FEATURES]].to_csv(index=False).encode()
    write_json(OUT, {"references": refs, "source_direction_sha256": sha256(source).hexdigest(),
                     "feature_sha256": sha256(feature_bytes).hexdigest(),
                     **{key: prior[key] for key in settings}, "monthly_fits": fits, "results": outcomes,
                     "protocol": ("Freeze the funded rotation contract and side. Adjust only the predicted probability that either side "
                                  "can cover costs, using an intercept control and completed-hour realized volatility over the latest four "
                                  "hours versus the preceding 24. Fit only on earlier settled exact clocks. Keep the existing conditional "
                                  "direction probability and compare identical costs, matched counts and prior-month entry thresholds.")})
    print("Holdout trades and wins", {name: (arm["adaptive_holdout"]["result"]["verified"]["n"],
                                                arm["adaptive_holdout"]["result"]["verified"]["wins"])
                                     for name, arm in outcomes.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--hourly-panel", type=Path)
    parser.add_argument("--hourly-history", type=Path, required=True)
    parser.add_argument("--direction-report", type=Path, default=direction.OUT)
    main(parser.parse_args())
