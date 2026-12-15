"""Re-evaluate direction on the original funded contract and clock."""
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

import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_dense_training as dense
import score_entry_binance_candle_rotation_payoff_ranking as payoff
import score_entry_binance_candle_rotation_probability as model
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from simulation_review import write_json


AUDIT = model.AUDIT
OUT = model.OUT.with_stem("score_entry_binance_candle_rotation_direction_switch")
MODES = ("retained", "conditional_direction", "payout_weighted_direction")


def frozen_contracts(tape):
    if not tape.known.all():
        raise ValueError("Direction switching requires funded outcomes for both sides of the selected contract")
    selected = model.allocate(model.actions(tape))[["signal_at", "contract", "verdict"]]
    paired = tape.merge(selected.rename(columns={"verdict": "original_side"}), on=["signal_at", "contract"], validate="one_to_one")
    is_long = paired.original_side.eq("LONG")
    liquidity = 1. - paired.p_neither
    original = paired.p_long.where(is_long, paired.p_short) / liquidity
    own_net = paired.net_pct.where(is_long, paired.short_net_pct)
    other_net = paired.short_net_pct.where(is_long, paired.net_pct)
    other_contracts = tape.loc[~pd.MultiIndex.from_frame(tape[["signal_at", "contract"]]).isin(
        pd.MultiIndex.from_frame(selected[["signal_at", "contract"]]))]
    average_peer = (other_contracts.p_long / (1. - other_contracts.p_neither)).groupby(other_contracts.signal_at).mean()
    peer_long = paired.signal_at.map(average_peer)
    peer = peer_long.where(is_long, 1. - peer_long)
    return paired.assign(original_probability=original, can_pay=own_net.gt(0.) | other_net.gt(0.),
                         original_win=own_net.gt(0.), original_net_pct=own_net, other_net_pct=other_net,
                         predicted_movement=liquidity, same_direction_peer=peer.fillna(.5),
                         missing_peer=peer.isna().astype(float))


def design(rows):
    sign = rows.original_side.map({"LONG": 1., "SHORT": -1.})
    matrix = pd.DataFrame({"intercept": 1., "original_prior": logit(rows.original_probability.clip(.001, .999)),
                           "short": sign.lt(0.).astype(float),
                           "peer": rows.same_direction_peer - .5, "missing_peer": rows.missing_peer,
                           "recent_move": sign * (rows.latest_return_pct / rows.prior_atr_pct).clip(-3., 3.),
                           "late_hour_move": sign * rows.last_hour_signed_atr.clip(0., 3.),
                           **{name: rows.market_regime.eq(name).astype(float) for name in model.REGIMES}}, index=rows.index)
    if sign.isna().any() or not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("Every direction decision needs a fixed side and finite pre-entry inputs")
    return matrix


def fit(history, *, payoff_weighted):
    features = design(history)
    x = features.to_numpy()
    y = history.original_win.to_numpy(dtype=float)
    starting = np.zeros(len(features.columns))
    starting[1] = 1.
    receipt = {"eligible_history": len(history), "original_wins": int(y.sum()),
               "last_settlement_kst": history.complete_at.max().isoformat() if len(history) else None}
    if len(history) < MIN_CALIBRATION or min(y.sum(), len(y) - y.sum()) < 4:
        return starting, {**receipt, "fit": "unadjusted"}
    weights = np.ones(len(y))
    if payoff_weighted:
        gap = (history.original_net_pct - history.other_net_pct).abs()
        weights = gap.div(gap.median()).clip(.5, 2.).to_numpy()
    penalty = np.full(len(starting), 10.)
    penalty[0] = 4.

    def loss(coef):
        odds = x @ coef
        diff = coef - starting
        value = np.dot(weights, np.logaddexp(0., odds) - y * odds) + .5 * np.dot(penalty, diff ** 2)
        gradient = x.T @ (weights * (expit(odds) - y)) + penalty * diff
        return float(value), gradient

    bounds = [(None, None), (.05, 3.), *[(None, None)] * (len(starting) - 2)]
    result = minimize(loss, starting, method="L-BFGS-B", jac=True, bounds=bounds)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"Could not calibrate the direction selection: {result.message}")
    return result.x, {**receipt, "fit": "conditional_funded_direction",
                     "coefficients": dict(zip(features.columns, result.x.tolist(), strict=True))}


def forecast(book):
    frames, proof = [], []
    with threadpool_limits(limits=1):
        for month, candidates in book.groupby("block_start", sort=True):
            history = AUDIT.recent(book, month).loc[lambda past: past.can_pay]
            details, predicted = {}, {}
            for mode in MODES[1:]:
                coef, details[mode] = fit(history, payoff_weighted=mode == "payout_weighted_direction")
                predicted[mode] = expit(design(candidates).to_numpy() @ coef)
            frames.append(candidates.assign(**predicted))
            proof.append({"month_kst": month.isoformat(), "fits": details})
    return pd.concat(frames).sort_index(), proof


def apply(rows, original_probability, *, cutoff):
    switch = original_probability.le(1. - cutoff)
    opposite = rows.original_side.map({"LONG": "SHORT", "SHORT": "LONG"})
    score = rows.predicted_movement * original_probability.where(~switch, 1. - original_probability)
    return rows.assign(verdict=rows.original_side.where(~switch, opposite), net_pct=rows.original_net_pct.where(~switch, rows.other_net_pct),
                       probability=score, forecast=score, switched=switch)


def report(book, before, experiment):
    if not book[["signal_at", "contract", "timestamp", "complete_at"]].equals(before[["signal_at", "contract", "timestamp", "complete_at"]]):
        raise ValueError("A direction switch changed the instrument or the four-hour entry window")
    flipped = book.loc[book.switched]
    previous = before.loc[flipped.index]
    delta = book.net_pct - before.net_pct
    return {"all_slots": AUDIT.quality(book), "estimate_order": score_win_order(book, "probability", ("block_start", "market_regime", "verdict")),
            "switches": AUDIT.quality(flipped), "same_switches_original_direction": AUDIT.quality(previous),
            "by_regime": {name: AUDIT.quality(rows) for name, rows in book.groupby("market_regime")},
            "total_net_delta_pct": float(delta.sum()),
            "delta_omit_each_month_pct": {month.isoformat(): float(delta.loc[book.block_start.ne(month)].sum())
                                         for month in sorted(book.block_start.unique())},
            "method": experiment}


def run_checks(book):
    baseline = apply(book, book.original_probability, cutoff=1.01)
    variants = {"retained": baseline, "flip_all_diagnostic": apply(book, book.original_probability, cutoff=0.)}
    for mode in MODES[1:]:
        for limit in (.50, .55, .60):
            variants[f"{mode}_{round(limit*100)}"] = apply(book, book[mode], cutoff=limit)
    years = {}
    for year, cohort in baseline.groupby(baseline.signal_at.dt.year):
        years[str(year)] = {name: report(rows.loc[cohort.index], cohort, name) for name, rows in variants.items()}
    adaptive = {}
    for mode in ("retained", "conditional_direction_55", "payout_weighted_direction_55"):
        positions = variants[mode]
        selected, receipts = model.adaptive(positions)
        fixed = positions.loc[positions.signal_at.ge(model.HOLDOUT) & positions.probability.ge(TARGET)]
        adaptive[mode] = {"adaptive": costs.robust(selected), "fixed_above_55": costs.robust(fixed), "threshold_decisions": receipts}
    return years, adaptive


def main(args):
    snapshot = joblib.load(args.study_panel)
    source_bytes = args.clock_report.read_bytes()
    source = json.loads(source_bytes)
    refs = snapshot["references"]
    if (source["references"] != refs
            or (source["fee_per_side"], source["slippage_per_side"], source["entry_delay_minutes"], source["hold_minutes"])
            != (AUDIT.FEE, AUDIT.SLIP, 5, 240)):
        raise ValueError("The two directions must have the original cost and timing")
    exact = model.panel(snapshot["books"])
    earlier, _ = payoff.proxy_sample(args, exact, refs)
    original, _ = dense.train_proxy(earlier, exact)
    same = frozen_contracts(original)
    held = same.loc[same.signal_at.ge(model.HOLDOUT)]
    previous = source["retrospective_feasibility"][str(model.HOLDOUT.year)]["all"]["outcome_breakdown"]
    if (int(held.original_win.sum()) != previous["selected_win"]
            or int(held.other_net_pct.gt(0.).sum()) != previous["other_side_same_contract"]):
        raise ValueError("The same-contract comparison no longer reproduces the prior direction audit")
    scores, receipts = forecast(same)
    annual, adaptive = run_checks(scores)
    write_json(OUT, {"references": refs, "source_clock_audit_sha256": sha256(source_bytes).hexdigest(),
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "both_directions_break_even_ceiling": {str(year): {
                         "clocks": len(group), "clocks_with_a_profitable_side": int(group.can_pay.sum())}
                         for year, group in same.groupby(same.signal_at.dt.year)},
                     "monthly_direction_fits": receipts, "annual": annual, "threshold_validation": adaptive,
                     "protocol": ("Only switch direction after freezing the original contract and clock. Train on earlier funded "
                                  "positions where a side could pay the same costs. Compare a regularized directional estimate "
                                  "and a version weighted by the size of the earlier paired payoff. Preserve the estimated "
                                  "probability of a move that pays costs. Use fixed switch diagnostics and learn optional "
                                  "regime-and-side entry cutoffs from earlier exact settlements only.")})
    print("2026 conditional switches", {name: (g["switches"]["verified"]["n"], g["all_slots"]["verified"]["wins"])
                                        for name, g in annual["2026"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--hourly-panel", type=Path)
    parser.add_argument("--clock-report", type=Path,
                        default=model.OUT.with_stem("score_entry_binance_candle_rotation_clock_selection"))
    main(parser.parse_args())
