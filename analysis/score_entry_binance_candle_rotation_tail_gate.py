"""Test severe-loss screening on the funded volatility-rated rotation positions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_market_transition as transition
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_dense_training as dense
import score_entry_binance_candle_rotation_payoff_ranking as payoff
import score_entry_binance_candle_rotation_probability as model
import score_entry_binance_candle_rotation_realized_volatility as realized
import score_entry_binance_candle_rotation_volatility_ranking as ranking
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


AUDIT = model.AUDIT
OUT = model.OUT.with_stem("score_entry_binance_candle_rotation_tail_gate")
TAIL = transition.payoff.TAIL
KEYS = ["signal_at", "contract", "verdict"]
GATES = {"positive_expected_net": "expected_net", "positive_net_after_tail_reserve": "net_after_tail_reserve"}


def tail_given_loss(history, offered):
    losses = history.loc[history.net_pct.le(0.)]
    severe = losses.net_pct.le(TAIL)
    weights = losses.groupby("signal_at").signal_at.transform("size").rdiv(1.)
    clocks = losses.signal_at.nunique()
    effective_severe = float(weights.loc[severe].sum())
    info = {"loss_clocks": clocks, "effective_severe_losses": effective_severe,
            "latest_training_exit_kst": losses.complete_at.max().isoformat() if len(losses) else None}
    if clocks < MIN_CALIBRATION:
        return pd.Series(np.nan, index=offered.index), {**info, "fit": "insufficient"}
    if min(effective_severe, clocks - effective_severe) < 4.:
        pooled = (effective_severe + .5) / (clocks + 1.)
        return pd.Series(pooled, index=offered.index), {**info, "fit": "pooled"}
    fit = make_pipeline(StandardScaler(), LogisticRegression(C=.2, max_iter=250))
    fit.fit(payoff.predictors(losses), severe, standardscaler__sample_weight=weights, logisticregression__sample_weight=weights)
    p = fit.predict_proba(payoff.predictors(offered))[:, 1]
    return pd.Series(p, index=offered.index), {**info, "fit": "clock_weighted_logistic"}


def adjust_for_loss(rows, risk):
    p_loss = 1. - rows.probability
    tail = p_loss * risk
    known = tail.notna()
    if not (tail.loc[known].ge(0.) & tail.loc[known].le(p_loss.loc[known])).all():
        raise ValueError("Severe loss probability cannot exceed the probability of a loss")
    expected = payoff.expected(rows.probability, rows.modeled_win_amount, rows.modeled_loss_amount)
    return rows.assign(severe_loss_probability=tail, expected_net=expected, net_after_tail_reserve=expected + TAIL * tail)


def forecast_risk(hourly, selected, payoff_forecasts):
    payoffs = payoff_forecasts.set_index(KEYS)[["modeled_win_amount", "modeled_loss_amount"]]
    priced = selected.join(payoffs, on=KEYS, validate="one_to_one")
    frames, calendar = [], []
    with threadpool_limits(limits=1):
        for month, rows in priced.groupby("block_start", sort=True):
            earlier = AUDIT.recent(hourly, month)
            evidence = {}
            for side, group in rows.groupby("verdict"):
                history = earlier if side == "LONG" else earlier.assign(net_pct=earlier.short_net_pct)
                risk, evidence[side] = tail_given_loss(history, group)
                frames.append(adjust_for_loss(group, risk))
            calendar.append({"month_kst": month.isoformat(), "fits": evidence})
    return pd.concat(frames).sort_index(), calendar


def trades(rows):
    fields = [*KEYS, "market_regime", "probability", "modeled_win_amount", "modeled_loss_amount",
              "severe_loss_probability", *GATES.values(), "net_pct"]
    display = rows[fields].sort_values("signal_at").copy()
    display["signal_at"] = display.signal_at.map(pd.Timestamp.isoformat)
    display = display.astype(object)
    return display.where(display.notna(), None).to_dict("records")


def evaluate(rows, source):
    base_adaptive, _ = model.adaptive(rows)
    before = AUDIT.quality(base_adaptive)["verified"]
    expected = source["results"]["absolute_volatility"]["adaptive_holdout"]["result"]["verified"]
    if (before["n"], before["wins"]) != (expected["n"], expected["wins"]) or not np.isclose(
            before["sum_net_pct"], expected["sum_net_pct"], rtol=0., atol=1e-10):
        raise ValueError("The previous funded adaptive positions must be reproduced before adding loss gates")
    held = rows.loc[rows.signal_at.ge(model.HOLDOUT)]
    annual = {}
    for year, period in rows.groupby(rows.signal_at.dt.year):
        known = period.dropna(subset=["severe_loss_probability"])
        actual_tail = known.net_pct.le(TAIL)
        annual[str(year)] = {"priced_clocks": len(period), "risk_coverage": len(known),
                             "severe_losses": int(actual_tail.sum()), "estimated_severe_losses": float(known.severe_loss_probability.sum()),
                             "tail_brier": float((known.severe_loss_probability - actual_tail).pow(2).mean()) if len(known) else None}
    arms = {"volatility_reference": {"fixed_55": costs.robust(held.loc[held.probability.ge(TARGET)]),
                                    "adaptive": costs.robust(base_adaptive), "adaptive_trades": trades(base_adaptive)}}
    for mode, column in GATES.items():
        eligible = rows.loc[rows[column].gt(0.)]
        fixed = eligible.loc[eligible.signal_at.ge(model.HOLDOUT) & eligible.probability.ge(TARGET)]
        picked, updates = model.adaptive(eligible)
        kept = base_adaptive.loc[base_adaptive[column].gt(0.)]
        arms[mode] = {"previous_adaptive_trades_surviving_gate": costs.robust(kept),
                      "previous_adaptive_trades_rejected": trades(base_adaptive.loc[~base_adaptive.index.isin(kept.index)]),
                      "fixed_55": costs.robust(fixed), "adaptive": costs.robust(picked), "adaptive_trades": trades(picked),
                      "same_count_vs_score": transition.same_count(held, mode,
                          filter_rule=lambda table, _: table.loc[table.signal_at.isin(picked.signal_at)]),
                      "adaptive_calendar": updates}
    return arms, annual


def main(args):
    snapshot = joblib.load(args.study_panel)
    source_bytes = args.ranking_report.read_bytes()
    source = json.loads(source_bytes)
    refs = snapshot["references"]
    settings = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
    if source["references"] != refs or tuple(source[key] for key in settings) != (AUDIT.FEE, AUDIT.SLIP, 5, 240):
        raise ValueError("The tail gate must use the prior funded volatility-ranked trades and costs")
    exact = model.panel(snapshot["books"])
    hourly, _ = payoff.proxy_sample(args, exact, refs)
    original, _ = dense.train_proxy(hourly, exact)
    fixed_side = ranking.same_side_candidates(original, model.allocate(model.actions(original)))
    forecasts, _ = realized.forecasts(realized.attach_volatility(fixed_side, args.hourly_history))
    selected = model.allocate(forecasts["realized_volatility"])
    payoffs, payoff_fits = payoff.forecast(hourly, original)
    rated, tail_fits = forecast_risk(hourly, selected, payoffs)
    results, annual = evaluate(rated, source)
    write_json(OUT, {"references": refs, "source_ranking_sha256": sha256(source_bytes).hexdigest(),
                     **{key: source[key] for key in settings}, "severe_loss_net_pct": TAIL,
                     "monthly_payoff_fits": payoff_fits, "monthly_tail_fits": tail_fits, "annual_tail_calibration": annual,
                     "results": results, "protocol": ("Keep the previously volatility-ranked position and win probability fixed. "
                         "Estimate gain and loss magnitudes and severe loss conditional on a loss from earlier disjoint hourly proxies. "
                         "Screen on positive modeled net or positive modeled net after a severe-loss reserve. Payoffs use the exact "
                         "funded settlements. Check both filtering the previous selections and refitting regime/side entry cuts in time order.")})
    print("Adaptive funded trades", {mode: (arm["adaptive"]["result"]["verified"]["n"],
                                            arm["adaptive"]["result"]["verified"]["wins"],
                                            arm["adaptive"]["result"]["verified"]["sum_net_pct"])
                                     for mode, arm in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--hourly-panel", type=Path)
    parser.add_argument("--hourly-history", type=Path, required=True)
    parser.add_argument("--ranking-report", type=Path, default=ranking.OUT)
    main(parser.parse_args())
