"""Estimate both payoff sizes from earlier exact funding and closed side-specific price tails."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_joint_score_calibration as joint
import score_entry_binance_candle_funded_liquidity_loss_score as liquidity
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


ORIGIN, CALIBRATION = joint.ORIGIN, joint.CALIBRATION
FRESH = joint.transfer.FRESH
OUT = joint.OUT.with_stem("score_entry_binance_candle_funded_asymmetric_payoff")
TAIL_WINDOWS = 42
MIN_TAIL_WINDOWS = 18
MODES = ("symmetric_volatility", "side_specific_tails")
RETENTION = (.50, .75)


def tails(bars):
    close = bars.close
    movement = (100. * np.log(close).diff(4)).where(close.rolling(5).count().eq(5))
    by_phase = movement.groupby(movement.index.hour % 4)
    low = by_phase.transform(lambda rows: rows.rolling(TAIL_WINDOWS, min_periods=MIN_TAIL_WINDOWS).quantile(.20))
    high = by_phase.transform(lambda rows: rows.rolling(TAIL_WINDOWS, min_periods=MIN_TAIL_WINDOWS).quantile(.80))
    return pd.DataFrame({"tail_down": (-low).clip(lower=0.), "tail_up": high.clip(lower=0.)}, index=close.index)


def inputs():
    book, costs, fingerprints = joint.read_tapes()
    history = FRESH.ROTATION.ARCHIVE.ROOT / "history_binance"
    catalog = json.loads((history / "_symbols.json").read_text(encoding="utf-8-sig"))
    book["ticker"] = book.contract.map({symbol: meta["coin"] for symbol, meta in catalog.items()})
    fields = ["signal_at", "timestamp", "complete_at", "block_start", "market_regime"]
    observed = FRESH.score_features(book, book[fields].iloc[:0], since=book.signal_at.min().floor("D") - pd.Timedelta(days=7),
                                    supplemental=tails, include_turnover=True)
    if len(observed) != len(book) or observed[["typical", "sd24"]].isna().any(axis=None):
        raise ValueError("Each exact funded window requires the same complete closed-hour feature coverage")
    return observed.assign(probability=observed[list(joint.PRIOR)].max(axis=1)), costs, fingerprints


def directions(rows):
    pieces = []
    for side, adverse, favorable in (("long", "tail_down", "tail_up"), ("short", "tail_up", "tail_down")):
        pieces.append(rows.assign(direction=side.upper(), p_win=rows[f"p_calibrated_{side}"], payout=rows[f"{side}_net"],
                                  adverse=rows[adverse], favorable=rows[favorable], scale=(2. * rows.sd24).clip(lower=.25)))
    return pd.concat(pieces, ignore_index=True)


def design(rows, use_tails):
    states = np.column_stack([rows.market_regime.eq(state) for state in CALIBRATION.STATES])
    routes = np.column_stack([rows.origin.eq(origin) for origin in ORIGIN.ORIGINS])
    common = np.column_stack([rows.direction.eq("LONG"), (rows.p_win - .5) * 2., np.log(rows.scale).clip(-3., 3.), states, routes])
    if not use_tails:
        return common
    adverse = np.log((rows.adverse.fillna(rows.scale) + .25) / (rows.scale + .25)).clip(-3., 3.)
    favorable = np.log((rows.favorable.fillna(rows.scale) + .25) / (rows.scale + .25)).clip(-3., 3.)
    turnover = np.log(rows.typical.clip(lower=1.) / 1_000_000.).clip(-4., 4.) / 4.
    return np.column_stack([common, adverse, favorable, turnover])


def fit(previous, mode, *, design_fn=design):
    if len(previous) < MIN_CALIBRATION or not previous.payout.gt(0.).any() or not previous.payout.le(0.).any():
        return None
    matrix = design_fn(previous, mode == "side_specific_tails")
    magnitude = (previous.payout.abs() / previous.scale).clip(.01, 24.)
    weight = weighted_windows(previous).to_numpy()
    wins = previous.payout.gt(0.).to_numpy()
    return tuple(GammaRegressor(alpha=.10, max_iter=300, tol=1e-7).fit(matrix[mask], magnitude[mask], sample_weight=weight[mask])
                 for mask in (wins, ~wins))


def forecast(tape, mode):
    settled = directions(tape.loc[tape.cohort.isin(ORIGIN.TRAIN)])
    offers = directions(tape)
    offers = offers.loc[offers.direction.eq(offers.verdict)].set_index("timestamp", drop=False).rename_axis("clock_key")
    if not offers.index.is_unique:
        raise ValueError("Each funded signal must have its own holding clock")
    fitted, blocks, chronology = {}, [], []
    with threadpool_limits(limits=1):
        for month, event in offers.groupby("block_start", sort=True):
            boundary = min(month, ORIGIN.BEFORE_2025) if month < ORIGIN.BEFORE_2026 else ORIGIN.BEFORE_2026
            if boundary not in fitted:
                prior = joint.AUDIT.recent(settled, boundary)
                fitted[boundary] = fit(prior, mode), prior
            params, earlier = fitted[boundary]
            gain, loss = np.full(len(event), np.nan), np.full(len(event), np.nan)
            if params is not None:
                features = design(event, mode == "side_specific_tails")
                gain, loss = (model.predict(features) * event.scale.to_numpy() for model in params)
            expected = event.p_win * gain - (1. - event.p_win) * loss
            blocks.append(event.assign(expected_gain=gain, expected_loss=loss, payoff_estimate=expected))
            last = earlier.complete_at.max()
            chronology.append({"month_kst": month.isoformat(), "fit_before_kst": boundary.isoformat(),
                               "prior_distinct_clocks": earlier.signal_at.nunique(),
                               "last_settled_fit_kst": last.isoformat() if pd.notna(last) else None})
    return pd.concat(blocks).sort_index(), chronology


def compare(offers, kept):
    baseline = liquidity.original_at_selected_counts(offers, kept)
    paired = liquidity.contrast(kept, baseline)
    return {**paired, "net_improves_after_each_month_omission": bool(paired["omit_each_month"] and
             min(month["net_delta_pct"] for month in paired["omit_each_month"].values()) > 0.)}


def assess(rows):
    fixed = rows.loc[rows.probability.ge(TARGET)]
    available = fixed.loc[fixed.payoff_estimate.notna()]
    positives = available.loc[available.payoff_estimate.gt(0.)]
    losses = available.loc[available.net_pct.le(0.)]
    return {"baseline_55": joint.AUDIT.quality(fixed), "forecasted_clocks_above_55": len(available),
            "above_55_with_trailing_tail_history": int(fixed[["adverse", "favorable"]].notna().all(axis=1).sum()),
            "loss_size_mae_net_pct": float((losses.expected_loss + losses.net_pct).abs().mean()) if len(losses) else None,
            "positive_estimated_net": compare(fixed, positives),
            "fixed_retention": {str(rate): compare(fixed, liquidity.matched_rank(available, "payoff_estimate", rate))
                                for rate in RETENTION}}


def run():
    rows, costs, references = inputs()
    fitted, chronology, evidence = {}, {}, {}
    for mode in MODES:
        scored, chronology[mode] = forecast(rows, mode)
        yearly = scored.signal_at.ge(ORIGIN.BEFORE_2026)
        scopes = {"independent_2025": scored.cohort.isin(ORIGIN.new_year.NEW.values()),
                  "independent_2026": yearly & scored.cohort.isin(joint.transfer.frontier.INDEPENDENT),
                  "separate_2026": yearly & scored.cohort.eq(CALIBRATION.TRANSFER),
                  "independent_quote_extension_2026": scored.cohort.str.startswith("new_quote_")}
        fitted[mode] = {}
        for scope, mask in scopes.items():
            data = scored.loc[mask]
            result = assess(data)
            fitted[mode][scope] = {"all": result,
                                   "by_regime": {state: assess(data.loc[data.market_regime.eq(state)]) for state in CALIBRATION.STATES}}
            print(mode, scope, {name: (result_row["selected"]["verified"]["n"], result_row["selected"]["verified"]["wins"],
                                      round(result_row["delta_net_pct"], 3)) for name, result_row in
                               {"positive": result["positive_estimated_net"], **result["fixed_retention"]}.items()}, flush=True)
        fields = ["signal_at", "contract", "cohort", "market_regime", "verdict", "probability", "net_pct",
                  "expected_gain", "expected_loss", "payoff_estimate", "adverse", "favorable", "typical"]
        selected = scored.loc[scored.probability.ge(TARGET), fields].copy()
        selected["signal_at"] = selected.signal_at.map(pd.Timestamp.isoformat)
        evidence[mode] = selected.astype(object).where(selected.notna(), None).to_dict("records")
    write_json(OUT, {**costs, "observed_at_kst": kst_now().isoformat(), "exact_scored_clocks": len(rows),
                     "source_results_sha256": references, "score_floor": TARGET, "chronology": chronology, "results": fitted,
                     "predictions_at_or_above_55": evidence, "protocol": (
                         "Fit separate conditional gain and loss sizes from previously settled exact funded outcomes in both directions. "
                         "The common model uses recent closed-hour volatility. The second model also uses the upper and lower historical "
                         "four-hour price tails and recent quote turnover. Insufficient tail history contributes a neutral tail ratio. "
                         "Risk estimates are locked before the test year. Fixed score 55, "
                         "entry direction and original four-hour costs are preserved. Compare admissions at equal cohort, month, regime "
                         "and direction counts. Compare both a positive expected payoff gate and fixed retention diagnostics.")})


if __name__ == "__main__":
    run()
