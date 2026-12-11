"""Compare standalone and Bitcoin-conditioned loss tails on exact four-hour positions."""
from hashlib import sha256
import json
from math import ceil

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_btc_direction_holdout as replay
import score_entry_binance_candle_funded_combination_causal as causal
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


MODEL = replay.MODEL
AUDIT, LIQUIDITY = MODEL.AUDIT, MODEL.payoff.liquidity
OUT = replay.OUT.with_stem("score_entry_binance_candle_funded_joint_tail")
HOUR = MODEL.btc.HOUR
WINDOW, MIN_BLOCKS = 84, 72
FIT_END, TEST_START = MODEL.ORIGIN.BEFORE_2025, MODEL.ORIGIN.BEFORE_2026
CAP_QUANTILE, RETENTION = .75, .50
FEATURES = {
    "standalone_tail": ("asset_tail", "asset_vol"),
    "joint_tail": ("asset_tail", "asset_vol", "market_shock_tail", "residual_tail"),
}


def upper_tail_mean(values, fraction):
    count = ceil(len(values) * fraction)
    return float(np.sort(values)[-count:].mean())


def tails(history, side):
    if len(history) < MIN_BLOCKS:
        return None
    asset, btc = history.to_numpy(dtype=float).T
    sign = -1. if side == "LONG" else 1.
    adverse = asset * sign
    market_move = btc * sign
    shock = market_move >= np.quantile(market_move, .75)
    x, y = btc.clip(-10., 10.), asset.clip(-10., 10.)
    x, y = x - x.mean(), y - y.mean()
    var = x @ x
    if var <= 1e-10:
        return None
    beta = np.clip((x @ y) / var, -1., 4.)
    residual = (asset - beta * btc) * sign
    return {"asset_tail": upper_tail_mean(adverse, .10), "asset_vol": float(np.std(asset, ddof=1)),
            "market_shock_tail": upper_tail_mean(adverse[shock], .25),
            "residual_tail": upper_tail_mean(residual, .10)}


def features(rows):
    root = MODEL.btc.residual.ARCHIVE.ROOT / "history_binance"
    symbols = json.loads((root / "_symbols.json").read_text(encoding="utf-8-sig"))
    market = MODEL.btc.returns(root / "binance_BTC_1h.csv")
    output = {}
    for contract, group in rows.groupby("contract"):
        ticker = symbols[contract]["coin"]
        asset = market if ticker == "BTC" else MODEL.btc.returns(root / f"binance_{ticker}_1h.csv")
        blocks = MODEL.btc.conjoined(asset, market).rolling(4, min_periods=4).sum()
        for row in group.itertuples():
            hours = pd.date_range(end=row.signal_at, periods=WINDOW, freq=4 * HOUR)
            result = tails(blocks.reindex(hours).dropna(), row.verdict)
            if result is not None:
                output[row.Index] = result
    return pd.DataFrame.from_dict(output, orient="index", columns=FEATURES["joint_tail"])


def design(rows, name):
    sizes = rows[list(FEATURES[name])].to_numpy().clip(0., 50.)
    states = [rows.market_regime.eq(state) for state in MODEL.JOINT.CALIBRATION.STATES]
    return np.column_stack([rows.probability, rows.verdict.eq("LONG"), *states, np.log1p(sizes)])


def train(history):
    severe = history.net_pct.le(LIQUIDITY.LOSS)
    return {name: make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=400)).fit(design(history, name), severe)
            for name in FEATURES}


def scored(rows, fitted):
    return rows.assign(**{name: estimate.predict_proba(design(rows, name))[:, 1] for name, estimate in fitted.items()})


def compare(selected, control):
    result = LIQUIDITY.contrast(selected, control)
    ordered = {name: score_win_order(rows, "probability", LIQUIDITY.GROUPS)
               for name, rows in (("selected", selected), ("same_count_original", control))}
    return {**result, "win_score_order": ordered,
            "passes_with_minimum_sample": (result["passes_profit_win_floor_and_month_omissions"]
                                           and MODEL.btc.SELECT.frontier.robust_at_cost(selected))}


def policy_sample(rows, risk, cutoffs):
    ceiling = pd.Series([cutoffs[key]["cutoff"] for key in rows[["market_regime", "verdict"]].itertuples(index=False, name=None)],
                        index=rows.index, dtype=float)
    keep = rows.loc[rows[risk].le(ceiling)]
    label = rows.net_pct.le(LIQUIDITY.LOSS)
    tail_order = score_win_order(rows.assign(net_pct=np.where(label, 1., -1.)), risk, LIQUIDITY.GROUPS)
    return {"severe_loss_brier": float((rows[risk] - label).pow(2).mean()) if len(rows) else None,
            "severe_loss_order": tail_order,
            "risk_cutoff": compare(keep, LIQUIDITY.original_at_selected_counts(rows, keep)),
            "half_count_rank": compare(LIQUIDITY.matched_rank(rows.assign(rank=-rows[risk]), "rank", RETENTION),
                                       LIQUIDITY.matched_rank(rows, "probability", RETENTION))}


def evaluate(rows, cutoffs):
    return {"baseline": AUDIT.quality(rows), **{name: policy_sample(rows, name, cutoffs[name]) for name in FEATURES}}


def run():
    archive, costs, refs = MODEL.JOINT.read_tapes()
    source = replay.holdout.OUT.read_bytes()
    holdout = json.loads(source)
    if any(holdout[key] != costs[key] for key in replay.paper.COSTS):
        raise ValueError("All exact settlements must use the original fee, slippage and four-hour timing")
    independent = replay.exact_holdout(holdout)
    original = pd.concat([archive.assign(source="archive"), independent.assign(source="holdout")],
                         ignore_index=True).sort_values("timestamp", ignore_index=True)
    if (original.timestamp.shift(-1).lt(original.complete_at).any()
            or not np.allclose(original.net_pct, original.long_net.where(original.verdict.eq("LONG"), original.short_net),
                               rtol=0., atol=1e-10)):
        raise ValueError("Both cohorts must preserve distinct four-hour positions and exact net returns")
    original["probability"] = original.p_calibrated_long.where(original.verdict.eq("LONG"), original.p_calibrated_short)
    development = original.cohort.isin(MODEL.ORIGIN.TRAIN)
    above_floor = original.probability.ge(TARGET)
    fit_period = development & original.complete_at.lt(FIT_END)
    calibration_period = development & above_floor & original.signal_at.ge(FIT_END) & original.complete_at.lt(TEST_START)
    test_period = above_floor & original.signal_at.ge(TEST_START)
    stage = np.select([fit_period, calibration_period, test_period], ["fit", "calibration", "test"], default="unused")
    tape = original.assign(stage=stage).loc[stage != "unused"]
    tape = tape.join(features(tape), validate="one_to_one")
    ready = tape.dropna(subset=list(FEATURES["joint_tail"]))
    fit = ready.loc[ready.stage.eq("fit")]
    calibration = ready.loc[ready.stage.eq("calibration")]
    with threadpool_limits(limits=1):
        fitted = train(fit)
        prior = scored(calibration, fitted)
        test = scored(ready.loc[ready.stage.eq("test")], fitted)
    cutoffs = {name: causal.prior_context_quantiles(prior, name, CAP_QUANTILE) for name in FEATURES}
    groups = {}
    for scope in ("archive", "holdout"):
        rows = test.loc[test.source.eq(scope)]
        groups[scope] = {"all": evaluate(rows, cutoffs),
                         "by_regime": {state: evaluate(rows.loc[rows.market_regime.eq(state)], cutoffs)
                                       for state in MODEL.JOINT.CALIBRATION.STATES}}
        print(scope, "priced and above 55", len(rows), flush=True)
    summary = {"fit_before_kst": FIT_END.isoformat(), "fit_positions": len(fit), "fit_severe_losses": int(fit.net_pct.le(LIQUIDITY.LOSS).sum()),
               "last_fit_exit_kst": fit.complete_at.max().isoformat(), "calibration_positions": len(prior),
               "last_calibration_exit_kst": prior.complete_at.max().isoformat(),
               "offered_at_55": original.loc[test_period].groupby("source").size().to_dict()}
    write_json(OUT, {**costs, "observed_at_kst": kst_now().isoformat(), "sources": refs, "holdout_sha256": sha256(source).hexdigest(),
                     "lookback_four_hour_blocks": WINDOW, "minimum_blocks": MIN_BLOCKS, "score_floor": TARGET,
                     "large_loss_at_or_below_pct": LIQUIDITY.LOSS, "calibration_risk_quantile": CAP_QUANTILE, "training": summary,
                     "risk_cuts": {name: {"/".join(key): value for key, value in table.items()} for name, table in cutoffs.items()},
                     "results": groups,
                     "protocol": ("Keep the selected side, contract, fifth-minute entry, four-hour exit and exact funding. Fit the risk "
                                  "of an eight-percent loss before 2025 and set the regime-side cutoff on 2025 outcomes. Use 84 "
                                  "nonoverlapping closed four-hour intervals per signal. Compare the standalone asset loss tail with "
                                  "the adverse BTC-conditioned and beta-residual tails at the same counts as the original score. "
                                  "Fixed cutoff admissions can run in chronological order. The equal-count half selection is retrospective.")})


if __name__ == "__main__":
    run()
