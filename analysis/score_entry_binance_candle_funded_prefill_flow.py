"""Test causal USD-M pre-fill aggressor flow on exact joint-direction trades."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

import score_entry_binance_candle_funded_direction_pair_stops as stops
import score_entry_binance_candle_funded_prefill_veto as prefill
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


PRIOR, SCORE, STUDY = stops.PRIOR, stops.SCORE, stops.STUDY
LIQ = stops.choice.rescore.liquidity
OUT = stops.OUT.with_stem("score_entry_binance_candle_funded_prefill_flow")
PRICE = tuple(prefill.FIXED_CUTS)
FLOW = ("signed_relative_taker_flow", "signed_taker_acceleration", "aggression_with_adverse_price", "opposing_aggression_absorbed")
MODELS = {"score_only": (), "price_only": PRICE, "price_and_flow": (*PRICE, *FLOW)}
RETENTION = (.50, .75)


def imbalance(bars):
    total = bars.quote_volume.sum()
    return float(2. * bars.taker_buy_quote.sum() / total - 1.) if total > 0. else 0.


def features(asset, market, minutes, side):
    price = prefill.prefill_features(asset, market, minutes, side)
    if price is None:
        return None
    quotes = [bars.loc[minutes, ["quote_volume", "taker_buy_quote"]] for bars in (asset, market)]
    for frame in quotes:
        if (not np.isfinite(frame).all(axis=None) or not frame.quote_volume.ge(0.).all()
                or not frame.taker_buy_quote.between(0., frame.quote_volume).all() or frame.quote_volume.sum() <= 0.):
            return None
    contract, btc = quotes
    direction = 1. if side == "LONG" else -1.
    strength = direction * imbalance(contract)
    # Scale by the traded four-minute range, then cap the effect of an unrelated BTC jump.
    sample = asset.loc[minutes]
    spread = 100. * (sample.high.max() / sample.low.min() - 1.)
    price_response = float(np.clip(price["signed_relative_pct"] / max(.05, spread), -1., 1.))
    return {**price, "signed_relative_taker_flow": strength - direction * imbalance(btc),
            "signed_taker_acceleration": direction * (imbalance(contract.iloc[2:]) - imbalance(contract.iloc[:2])),
            "aggression_with_adverse_price": max(0., strength) * max(0., -price_response),
            "opposing_aggression_absorbed": max(0., -strength) * max(0., price_response)}


def design(rows, fields):
    return rows[list(fields)].assign(is_long=rows.verdict.eq("LONG").astype(float),
                                     **{f"regime_{state}": rows.market_regime.eq(state).astype(float) for state in SCORE.STATES})


def forecast(past, future):
    weight = weighted_windows(past).to_numpy()
    y = past.net_pct.gt(0.).to_numpy(dtype=float)
    baseline, held = (offsets(rows.probability).to_numpy() for rows in (past, future))
    forecasts = future.copy()
    for model, fields in MODELS.items():
        before, after = design(past, fields), design(future, fields)
        low, high = before.quantile(.02), before.quantile(.98)
        scaler = StandardScaler().fit(before.clip(low, high, axis=1), sample_weight=weight)
        x, next_x = (np.column_stack([np.ones(len(rows)), scaler.transform(rows.clip(low, high, axis=1))])
                     for rows in (before, after))
        penalty = np.r_[2., np.full(x.shape[1] - 1, 12.)]

        def objective(beta):
            log_odds = baseline + x @ beta
            nll = np.dot(weight, np.logaddexp(0., log_odds) - y * log_odds)
            derivative = x.T @ (weight * (expit(log_odds) - y))
            return nll + .5 * np.dot(penalty, beta ** 2), derivative + penalty * beta

        fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(f"The {model} log-odds adjustment did not converge: {fit.message}")
        forecasts[model] = expit(held + next_x @ fit.x)
    return forecasts


def measure(book, chosen, method, baseline="probability"):
    raw = LIQ.original_at_selected_counts(book.assign(probability=book[baseline]), chosen)
    summary = LIQ.contrast(chosen, raw)
    ordered = book.assign(probability=book[method])
    order = SCORE.REPLAY.concordance(ordered, ("market_regime", "verdict"))
    omitted = {month: item["net_delta_pct"] for month, item in summary["omit_each_month"].items()}
    passes = (STUDY.frontier.robust_at_cost(chosen) and order["ordering_supported"]
              and summary["losing_trades_avoided"] > 0 and len(omitted) >= 3 and min(omitted.values()) > 0.)
    return {"paid": summary["selected"]["verified"], "matched_control": summary["same_count_original"]["verified"],
            "net_delta_same_count_pct": summary["delta_net_pct"], "losses_avoided": summary["losing_trades_avoided"],
            "severe_losses_avoided": summary["severe_losses_avoided"], "omitted_month_net_delta_pct": omitted,
            "score_order": order, "passes_55_profit_and_score": bool(passes)}


def learn(earlier):
    walk, fits = [], []
    for month, offered in earlier.groupby("block_start"):
        past = earlier.loc[(earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(month)]
        if len(past) < 3 * MIN_CALIBRATION:
            continue
        fits.append(SCORE.fit_receipt(past, month))
        walk.append(forecast(past, offered))
    if not walk:
        raise ValueError("The prior data needs enough earlier settled trades for monthly calibration")
    prior = pd.concat(walk).sort_values("timestamp")
    rules = {}
    for regime, rows in prior.groupby("market_regime"):
        eligible = []
        for model in MODELS:
            for cut in stops.choice.CUTS:
                chosen = rows.loc[rows[model].ge(cut)]
                if STUDY.frontier.robust_at_cost(chosen):
                    audit = measure(rows, chosen, model)
                    if audit["passes_55_profit_and_score"]:
                        eligible.append((min(audit["omitted_month_net_delta_pct"].values()), len(chosen), -cut, model, audit))
        if eligible:
            _, _, cut, model, audit = max(eligible, key=lambda item: item[:-1])
            rules[regime] = {"method": model, "cut": -cut, "prior_out_of_time": audit}
    return rules, fits


def evaluate(book, rules):
    result = {}
    for regime in ("all", *SCORE.STATES):
        rows = book if regime == "all" else book.loc[book.market_regime.eq(regime)]
        absolute = {model: measure(rows, rows.loc[rows[model].ge(TARGET)], model) for model in MODELS}
        by_flow = {str(fraction): measure(rows, LIQ.matched_rank(rows, "price_and_flow", fraction), "price_and_flow", "price_only")
                   for fraction in RETENTION}
        item = {"verified_signals": len(rows), "original_joint_at_55": STUDY.AUDIT.quality(rows)["verified"],
                "at_55": absolute, "flow_vs_price_at_equal_count": by_flow}
        if regime in rules:
            rule = rules[regime]
            chosen = rows.loc[rows[rule["method"]].ge(rule["cut"])]
            item["earlier_frozen_rule"] = measure(rows, chosen, rule["method"])
        result[regime] = item
    return result


def run():
    raw = stops.OUT.read_bytes()
    source = json.loads(raw)
    directional_raw = PRIOR.OUT.read_bytes()
    directional = json.loads(directional_raw)
    hashes = {"joint_minute_replay_sha256": sha256(raw).hexdigest(), "directional_sha256": sha256(directional_raw).hexdigest()}
    if (source["status"] != "settled" or source["sources"]["directional_sha256"] != hashes["directional_sha256"]
            or STUDY.proof_hash(source["entries"]) != source["seal_sha256"]
            or any(source[key] != directional[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS))):
        raise ValueError("Keep the previously confirmed joint-direction clocks and identical fees and funding")
    full = PRIOR.PARSE(pd.DataFrame(source["entries"])).sort_values("timestamp", ignore_index=True)
    if (source["verified_positions"] != len(full) or not full.signal_at.is_unique or not full.probability.ge(TARGET).all()
            or full.timestamp.shift(-1).lt(full.complete_at).any()):
        raise ValueError("The original 55-point book must settle every non-overlapping position")
    covered, coverage = prefill.acquire(full, readout=features, fields=(*PRICE, *FLOW), flow=True)
    rated = covered.loc[covered.last_feature_close.notna()].copy()
    if rated.empty or not rated.last_feature_close.lt(rated.timestamp).all():
        raise ValueError("All the price and aggressor-flow features must come from closed minutes before the original fill")
    before = SCORE.REPLAY.BEFORE_2026
    earlier = rated.loc[rated.calendar.eq("prior_2025")]
    later = rated.loc[~rated.calendar.eq("prior_2025")]
    if later.signal_at.lt(before).any():
        raise ValueError("Held trades cannot overlap the training period")
    fit = SCORE.fit_receipt(earlier, before)
    rules, prior_fits = learn(earlier)
    holdout = {cal: evaluate(rows, rules) for cal, rows in forecast(earlier, later).groupby("calendar")}
    counts = {cal: {"original": len(rows), "covered": int(rows.last_feature_close.notna().sum())}
              for cal, rows in covered.groupby("calendar")}
    complete = set(holdout) == set(PRIOR.CALENDARS[1:]) and all(
        counts[cal]["original"] == counts[cal]["covered"] for cal in holdout)
    passes = [regime for regime in rules if complete and all(
        calendar[regime]["earlier_frozen_rule"]["passes_55_profit_and_score"] for calendar in holdout.values())]
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS)}, "status": "measured",
                     "observed_at_kst": kst_now().isoformat(), "sources": hashes, "fixed_position_seal": source["seal_sha256"],
                     "prefill_coverage_by_calendar": counts, "quote_coverage": coverage, "fit": fit, "prior_walk": prior_fits,
                     "rules_from_2025": rules, "heldout_results": holdout, "passes_both_calendars_by_regime": passes,
                     "missing": STUDY.settlement.records(covered.loc[covered.last_feature_close.isna()], [*stops.FIELDS, "missing_prefill"]),
                     "protocol": ("Preserve every admitted joint-tree contract, direction, modeled fill, four-hour exit and net funding. "
                                  "Use only the first four completed minutes after the hour. Treat the original score as a fixed log-odds "
                                  "offset so increasing it at the same market and flow inputs cannot lower the updated score. "
                                  "Fit 2025 monthly rules, then compare prices alone against prices plus taker flow on two separate 2026 "
                                  "tapes. Equal-count ranks by month, regime and side are retrospective diagnostics only. "
                                  "Missing input bars are reported and preclude certification.")})
    print("Pre-fill flow coverage", counts, "qualifying regimes", passes, flush=True)


if __name__ == "__main__":
    run()
