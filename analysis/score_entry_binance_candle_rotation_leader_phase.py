"""Measure BTC/ETH late-hour continuation on the fixed funded rotation cohort."""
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

import score_entry_binance_candle_leader_rotation_long as rotation
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_dense_training as dense
import score_entry_binance_candle_rotation_payoff_ranking as payoff
import score_entry_binance_candle_rotation_probability as model
from score_entry_net_policy_audit import MIN_CALIBRATION
from simulation_review import write_json


AUDIT = model.AUDIT
OUT = model.OUT.with_stem("score_entry_binance_candle_rotation_leader_phase")
FEATURES = ("leader_last_hour", "leader_earlier_hours", "leader_disagreement")
MODES = ("continue_only", "turn_only")


def phase(leader_bars, signal_times):
    parts = {}
    for key, bars in leader_bars.items():
        close = rotation.clean_hours(bars).close
        valid = close.rolling(5).count().eq(5)
        moves = 100. * np.log(close / close.shift(1))
        earlier_noise = moves.rolling(24, min_periods=20).std().shift().where(lambda x: x.gt(0.))
        last = (moves / earlier_noise).where(valid).clip(-4., 4.)
        early = (moves.rolling(3).mean().shift() / earlier_noise).where(valid).clip(-4., 4.)
        parts[key] = pd.DataFrame({"last": last, "earlier": early}).reindex(signal_times - rotation.HOUR).set_axis(signal_times)
    prices = pd.concat(parts, axis=1)
    late = prices.xs("last", axis=1, level=1)
    early = prices.xs("earlier", axis=1, level=1)
    known = prices.notna().all(axis=1)
    mean, prior_mean = late.mean(axis=1), early.mean(axis=1)
    state = pd.Series("mixed", index=signal_times)
    state.loc[late.gt(0.).all(axis=1) & known] = "both_rising"
    state.loc[late.lt(0.).all(axis=1) & known] = "both_falling"
    state.loc[~known] = "unknown"
    result = pd.DataFrame({"leader_phase": state, "leader_last_hour": mean, "leader_earlier_hours": prior_mean,
                           "leader_disagreement": late.max(axis=1) - late.min(axis=1)}, index=signal_times)
    result.loc[~known, list(FEATURES)] = 0.
    return result


def load_phases(rows):
    legacy, modern = rotation.ARCHIVE.ARCHIVES[2023], rotation.ARCHIVE.ROOT / "history_binance"
    leader_bars = {name: rotation.breakout.reclaim.candles(name, legacy / f"{name}.pkl", modern / f"binance_{name}_1h.csv")
                   for name in rotation.LEADERS}
    return phase(leader_bars, pd.DatetimeIndex(rows.signal_at.unique()).sort_values())


def direction_offset(rows):
    return logit((rows.p_long / (1. - rows.p_neither)).clip(.001, .999))


def fit_adjustment(earlier, *, increasing):
    eligible = earlier.loc[earlier.moved & earlier.known & earlier.leader_phase.ne("unknown")]
    a = eligible[list(FEATURES)].to_numpy()
    prior = direction_offset(eligible).to_numpy()
    wins = eligible.long_won.to_numpy(dtype=float)
    weights = (1. / eligible.groupby("signal_at").signal_at.transform("size")).to_numpy()
    effective = float(weights.sum())
    receipt = {"settled_hourly_clocks": effective, "direction_examples": len(eligible),
               "latest_exit_kst": eligible.complete_at.max().isoformat() if len(eligible) else None}
    initial = np.zeros(len(FEATURES))
    if effective < MIN_CALIBRATION or min(wins.sum(), len(wins) - wins.sum()) < 4:
        return initial, {**receipt, "fit": "unchanged"}

    def objective(terms):
        log_odds = prior + a @ terms
        loss = np.dot(weights, np.logaddexp(0., log_odds) - wins * log_odds) + 8. * np.dot(terms, terms)
        grad = a.T @ (weights * (expit(log_odds) - wins)) + 16. * terms
        return float(loss), grad

    bounds = [(0. if increasing else None, None), (None, None), (None, None)]
    learned = minimize(objective, initial, jac=True, bounds=bounds, method="L-BFGS-B")
    if not learned.success or not np.isfinite(learned.x).all():
        raise ValueError(f"Unable to fit the late-hour market adjustment: {learned.message}")
    return learned.x, {**receipt, "fit": "anchored_logistic", "coefficients": dict(zip(FEATURES, learned.x.tolist(), strict=True))}


def forecast(rows):
    outputs = {"probability_baseline": rows}
    receipts = {}
    with threadpool_limits(limits=1):
        for name, increasing in (("late_hour_fit", False), ("late_hour_continuation_score", True)):
            predictions, notes = [], []
            for month, current in rows.groupby("block_start", sort=True):
                earlier = AUDIT.recent(rows, month)
                terms, receipt = fit_adjustment(earlier, increasing=increasing)
                direction = pd.Series(expit(direction_offset(current).to_numpy() + current[list(FEATURES)].to_numpy() @ terms),
                                      index=current.index)
                direction = direction.where(current.leader_phase.ne("unknown"), current.p_long / (1. - current.p_neither))
                scores = model.combine(1. - current.p_neither, direction)
                predictions.append(current.drop(columns=list(model.OUTCOMES)).join(scores))
                notes.append({"month_kst": month.isoformat(), **receipt})
            outputs[name] = pd.concat(predictions).sort_index()
            receipts[name] = notes
    return outputs, receipts


def select_direction(rows, arm):
    long = rows.verdict.eq("LONG")
    rising, falling = rows.leader_phase.eq("both_rising"), rows.leader_phase.eq("both_falling")
    chosen = (rising & long) | (falling & ~long) if arm == "continue_only" else (rising & ~long) | (falling & long)
    return rows.loc[chosen]


def guard_outcomes(rows):
    actions = model.actions(rows)
    known = actions.loc[actions.leader_phase.ne("unknown")]
    fixed, adaptive = {}, {}
    for name in MODES:
        accepted = select_direction(known, name)
        picks, receipts = model.adaptive(accepted)
        yearly = {}
        for year, group in known.groupby(known.signal_at.dt.year):
            comparison = model.allocate(group)
            trial = model.allocate(accepted.loc[accepted.signal_at.dt.year.eq(year)])
            control = comparison.loc[comparison.signal_at.isin(trial.signal_at)]
            yearly[str(year)] = {"selected": costs.robust(trial), "same_clock_control": AUDIT.quality(control),
                                 "delta_net_pct": float(trial.net_pct.sum() - control.net_pct.sum())}
        fixed[name] = yearly
        adaptive[name] = {"result": costs.robust(picks), "threshold_decisions": receipts}
    by_phase = {}
    for year, group in known.groupby(known.signal_at.dt.year):
        by_phase[str(year)] = {f"{state}/{side}/{phase_name}": AUDIT.quality(model.allocate(batch))
                              for (state, side, phase_name), batch in group.groupby(["market_regime", "verdict", "leader_phase"])}
    return {"fixed": fixed, "adaptive": adaptive, "fully_closed_phase_by_regime_and_side": by_phase}


def main(args):
    snapshot = joblib.load(args.study_panel)
    source_bytes = args.dense_report.read_bytes()
    source = json.loads(source_bytes)
    refs = snapshot["references"]
    if (refs != source["references"]
            or (source["hold_minutes"], source["entry_delay_minutes"], source["fee_per_side"], source["slippage_per_side"])
            != (240, 5, AUDIT.FEE, AUDIT.SLIP)):
        raise ValueError("The leader phase study requires the same funded four-hour observations")
    cohort = model.panel(snapshot["books"])
    hourly, earlier = payoff.proxy_sample(args, cohort, refs)
    existing, _ = dense.train_proxy(hourly, cohort)
    current = model.reliability(existing.loc[existing.signal_at.dt.year.eq(model.HOLDOUT.year)])
    published = source["results"][dense.PROXY]["annual"][str(model.HOLDOUT.year)]["calibration"]
    if not np.isclose(current["three_class_brier"], published["three_class_brier"], atol=1e-10, rtol=0.):
        raise ValueError("The probability baseline must reproduce the earlier dense-study output")
    tape = existing.join(load_phases(existing), on="signal_at", validate="many_to_one")
    estimates, receipts = forecast(tape)
    outcomes = model.evaluate(estimates, reference_mode="probability_baseline")
    for name, scores in estimates.items():
        for year, groups in scores.groupby(scores.signal_at.dt.year):
            reference = tape.loc[groups.index]
            report = outcomes[name]["annual"][str(year)]
            if not np.allclose(reference.p_neither, groups.p_neither, atol=1e-12, rtol=0.):
                raise ValueError("Leader phase must change direction only, within the same movement probability")
            if name != "probability_baseline":
                report["matched_probability_error"] = dense.paired_calibration(reference, groups)
    guards = guard_outcomes(tape)
    unique = tape.drop_duplicates("signal_at")
    write_json(OUT, {"references": refs, "source_dense_sha256": sha256(source_bytes).hexdigest(), "previous_training": earlier,
                     "hold_minutes": 240, "entry_delay_minutes": 5, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "leader_phase_coverage": {str(year): group.leader_phase.value_counts().to_dict() for year, group in
                                               unique.groupby(unique.signal_at.dt.year)},
                     "monthly_direction_updates": receipts, "forecasts": outcomes, "leader_confirmation": guards,
                     "protocol": ("Split the four-hour BTC and ETH move into its last completed hour and preceding three hours. "
                                  "Forecast only the conditional direction, retaining the same probability that the move covers costs. "
                                  "Fit phase adjustments from older settled funded predictions. Compare following or fading the final "
                                  "hour on the same booked clocks, with original costs and earlier-only regime/side thresholds.")})
    print("Adaptive funded trades", {key: val["adaptive_holdout"]["result"]["verified"] for key, val in outcomes.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--hourly-panel", type=Path)
    parser.add_argument("--dense-report", type=Path, default=dense.OUTPUT)
    main(parser.parse_args())
