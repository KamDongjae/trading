"""Try funded rotation entries ranked by the size of their gains and losses."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_leader_rotation_long as rotation
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_dense_training as dense
import score_entry_binance_candle_rotation_probability as model
from score_entry_net_policy_audit import MIN_CALIBRATION, score_win_order
from simulation_review import write_json


AUDIT = model.AUDIT
OUT = model.OUT.with_stem("score_entry_binance_candle_rotation_payoff_ranking")
RANKS = ("probability", "pooled_edge", "modeled_edge", "modeled_edge_loss_buffer")
LOSS_BUFFER = .25
MAGNITUDES = ("win_amount", "loss_amount")


def proxy_sample(args, exact, refs):
    if args.hourly_panel is not None and args.hourly_panel.is_file():
        cached = joblib.load(args.hourly_panel)
        if (cached["references"] == refs
                and cached["exact_panel_sha256"] == sha256(args.study_panel.read_bytes()).hexdigest()
                and cached["proxy_builder_sha256"] == sha256(Path(dense.__file__).read_bytes()).hexdigest()):
            return cached["hourly"], cached["coverage"]
    source, calendar, _, _ = rotation.breakout.calendar_data(args.proposal_cache, args.expanded_cache)
    if source != refs:
        raise ValueError("The payout study must use the original sealed calendar")
    raw, scan = rotation.scan_pool(calendar)
    hourly, coverage = dense.proxy_outcomes(raw, exact)
    return hourly, {**scan, **coverage}


def scale(rows):
    return rows.prior_atr_pct.clip(lower=.5)


def predictors(rows):
    scale_value = scale(rows)
    return pd.DataFrame({"log_atr": np.log(scale_value), "turnover": np.log1p(rows.notional_multiple).clip(upper=3.),
                         "relative_trend": rows.relative_momentum.clip(-2., 2.),
                         "recent_move_atr": (rows.latest_return_pct / scale_value).clip(-4., 4.),
                         "closed_hour_rebound": rows.last_hour_signed_atr.clip(0., 4.),
                         **{name: rows.market_regime.eq(name).astype(float) for name in model.REGIMES}}, index=rows.index)


def estimate(history, offered, field):
    wins = history.net_pct.gt(0.)
    observations = history.loc[wins if field == "win_amount" else ~wins]
    weights = 1. / observations.groupby("signal_at").signal_at.transform("size")
    count = float(weights.sum())
    if count < MIN_CALIBRATION:
        unknown = pd.Series(np.nan, index=offered.index)
        return unknown, unknown, {"effective_clocks": count, "fit": "insufficient"}
    # Use the conditional arithmetic mean. A zero payout is retained through a small numerical floor.
    normalized = (observations.net_pct.abs() / scale(observations)).clip(lower=.001)
    mean = float((normalized * weights).sum() / count)
    states = pd.DataFrame({"weights": weights, "payout": normalized * weights, "market_regime": observations.market_regime})
    amounts = states.groupby("market_regime")[["weights", "payout"]].sum()
    regime_prior = (amounts.payout + MIN_CALIBRATION * mean) / (amounts.weights + MIN_CALIBRATION)
    simple = offered.market_regime.map(regime_prior).fillna(mean) * scale(offered)
    fitted = make_pipeline(StandardScaler(), GammaRegressor(alpha=2., max_iter=250))
    fitted.fit(predictors(observations), normalized, gammaregressor__sample_weight=weights)
    modeled = pd.Series(fitted.predict(predictors(offered)), index=offered.index) * scale(offered)
    if not np.isfinite(modeled.to_numpy()).all() or not modeled.gt(0.).all():
        raise ValueError("A forecast magnitude must be finite and positive")
    return simple, modeled, {"effective_clocks": count, "fit": "clock_weighted_gamma", "known_actions": len(observations),
                              "latest_exit_kst": observations.complete_at.max().isoformat(), "mean_unit_payoff": mean}


def expected(probability, gain, loss, *, loss_buffer=0.):
    return probability * gain - (1. - probability) * loss * (1. + loss_buffer)


def forecast(hourly, exact):
    output, receipts = [], []
    with threadpool_limits(limits=1):
        for month, batch in model.actions(exact).groupby("block_start", sort=True):
            earlier = AUDIT.recent(hourly, month)
            notes = {}
            for side, group in batch.groupby("verdict"):
                known = earlier if side == "LONG" else earlier.assign(net_pct=earlier.short_net_pct)
                prediction, detail = {}, {}
                for field in MAGNITUDES:
                    pooled, fitted, detail[field] = estimate(known, group, field)
                    prediction[f"pooled_{field}"] = pooled
                    prediction[f"modeled_{field}"] = fitted
                scored = group.assign(**prediction)
                p = scored.probability
                scored["pooled_edge"] = expected(p, scored.pooled_win_amount, scored.pooled_loss_amount)
                scored["modeled_edge"] = expected(p, scored.modeled_win_amount, scored.modeled_loss_amount)
                scored["modeled_edge_loss_buffer"] = expected(p, scored.modeled_win_amount, scored.modeled_loss_amount, loss_buffer=LOSS_BUFFER)
                output.append(scored)
                notes[side] = detail
            receipts.append({"month_kst": month.isoformat(), "estimated_amounts": notes})
    return pd.concat(output).sort_index(), receipts


def allocate(rows, rank):
    if rank == "probability":
        return model.allocate(rows)
    # A missing payout estimate uses the probability of the original action for tie-breaking.
    eligible = rows.loc[rows[rank].notna()]
    unranked = rows.loc[~rows.signal_at.isin(eligible.signal_at)]
    pool = pd.concat([eligible.assign(probability=eligible[rank]), unranked])
    return model.allocate(pool).assign(probability=lambda chosen: chosen.forecast)


def same_slots(reference, alternative):
    ref, test = (book.set_index("signal_at").sort_index() for book in (reference, alternative))
    if not (ref.timestamp.equals(test.timestamp) and ref.complete_at.equals(test.complete_at)):
        raise ValueError("Payout ranking must preserve the four-hour comparison slots")
    exact = ref.net_pct.notna() & test.net_pct.notna()
    before, after = ref.loc[exact], test.loc[exact]
    delta = after.net_pct - before.net_pct
    return {"matched_clocks": len(after), "changed_direction": int(before.verdict.ne(after.verdict).sum()),
            "changed_contract": int(before.contract.ne(after.contract).sum()), "net_delta_pct": float(delta.sum()),
            "severe_losses_avoided": int(before.net_pct.le(-8.).sum() - after.net_pct.le(-8.).sum()),
            "omit_each_month_delta_pct": {month.isoformat(): float(delta.loc[before.block_start.ne(month)].sum())
                                          for month in sorted(before.block_start.unique())}}


def readback(scored):
    result = {}
    for year, rows in scored.groupby(scored.signal_at.dt.year):
        base = allocate(rows, "probability")
        diagnostics = {}
        for field in RANKS:
            booked = allocate(rows, field)
            entry = {"fixed_clocks": AUDIT.quality(booked), "paired": same_slots(base, booked)}
            if field != "probability":
                entry["only_positive_expected_net"] = costs.robust(allocate(rows.loc[rows[field].gt(0.)], field))
            diagnostics[field] = entry
        result[str(year)] = {"diagnostics": diagnostics, "same_actions_order": {
            field: score_win_order(rows, field, ("block_start", "market_regime", "verdict")) for field in RANKS}}
    return result


def adaptive_gate(scored):
    evidence = {}
    for field in ("probability", "modeled_edge", "modeled_edge_loss_buffer"):
        eligible = scored if field == "probability" else scored.loc[scored[field].gt(0.)]
        picks, updates = model.adaptive(eligible)
        evidence[field] = {"out_of_time": costs.robust(picks), "receipts": updates}
    return evidence


def main(args):
    snapshot = joblib.load(args.study_panel)
    refs = snapshot["references"]
    publication_bytes = args.dense_report.read_bytes()
    publication = json.loads(publication_bytes)
    if (publication["references"] != refs
            or (publication["fee_per_side"], publication["slippage_per_side"], publication["entry_delay_minutes"], publication["hold_minutes"])
            != (AUDIT.FEE, AUDIT.SLIP, 5, 240)):
        raise ValueError("The payout study and probability study must share the exact funded comparison")
    exact = model.panel(snapshot["books"])
    earlier, coverage = proxy_sample(args, exact, refs)
    estimated, _ = dense.train_proxy(earlier, exact)
    before = model.reliability(estimated.loc[estimated.signal_at.dt.year.eq(2026)])
    source = publication["results"][dense.PROXY]["annual"]["2026"]["calibration"]
    if not np.isclose(before["three_class_brier"], source["three_class_brier"], rtol=0., atol=1e-10):
        raise ValueError("The dense probability comparator changed before the payout evaluation")
    scored, details = forecast(earlier, estimated)
    annual = readback(scored)
    adaptive = adaptive_gate(scored)
    write_json(OUT, {"references": refs, "source_probability_sha256": sha256(publication_bytes).hexdigest(),
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "price_training_coverage": coverage, "loss_buffer": LOSS_BUFFER, "payoff_fits": details,
                     "annual": annual, "adaptive": adaptive,
                     "protocol": ("Estimate separate gain and loss sizes by direction from earlier, cost-adjusted hourly outcomes "
                                  "whose holding windows never intersect the funded comparison slots. Fit one unit of weight per "
                                  "historical clock. Combine each conditional payoff with the unchanged dense win probability. "
                                  "Compare probability and expected-net ranking on the same funded four-hour slots. Separately "
                                  "test positive-edge requirements and thresholds chosen from earlier exact outcomes by market "
                                  "regime and side.")})
    print("2026 adaptive net",
          {field: (view["out_of_time"]["result"]["verified"]["n"], view["out_of_time"]["result"]["verified"]["wins"],
                   round(view["out_of_time"]["result"]["verified"]["sum_net_pct"], 2)) for field, view in adaptive.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--hourly-panel", type=Path)
    parser.add_argument("--dense-report", type=Path, default=dense.OUTPUT)
    main(parser.parse_args())
