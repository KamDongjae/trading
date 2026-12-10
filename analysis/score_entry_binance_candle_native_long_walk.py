"""Fit and independently grade a Binance native-LONG entry score by market regime."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_cashflow as cash
import score_entry_binance_candle_funding_overlap as overlap
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from simulation_review import write_json


OUTPUT = cash.OUTPUT.with_stem("score_entry_binance_candle_native_long_walk")
BOOK = overlap.rank.BOOK
ORIGINAL = overlap.ORIGINAL
FEATURES = ("conditional_long", "agreement", "signal_strength", "move_probability", "atr_pct", "relative_4h_atr",
            "prefill_atr", "prefill_market_pct", "long_wick_to_atr", "range_to_atr", "volume_log",
            "signed_funding_vs_btc_bps", "market_strength", "ema_breadth", *overlap.plan.pair.STATES)
MONOTONE = ("conditional_long", "agreement", "signal_strength")
MIN_FIT = 120
ABSOLUTE_CUTS = (.40, .45, .50, TARGET)
PAST_RANK_QUANTILES = (.60, .70, .80, .90, .95)
TEST_FROM = pd.Timestamp("2025-01-01")
FIT_LOOKBACK = pd.DateOffset(months=24)
CALIBRATION_LOOKBACK = pd.DateOffset(months=6)


def candidate_panel(proposal_cache, expanded_cache):
    references, original, _, counts = overlap.references(proposal_cache)
    pieces = []
    for year, stored in sorted(original.items()):
        cached = overlap.cached_proposals(expanded_cache, year, references)
        if cached is None:
            raise ValueError(f"Missing verified native proposals in {year}")
        candidates = cached["proposals"]
        overlap.verify_proposals(candidates, stored, counts[str(year)], year)
        native = candidates.loc["LONG"].copy()
        if not (native.verdict.eq("LONG").all() and native.atr_pct.gt(0.).all() and native.p_cost_move.gt(0.).all()
                and native.p_native.le(native.p_cost_move).all()):
            raise ValueError(f"The native-LONG candidates in {year} are inconsistent")
        enriched = native.assign(raw_probability=native.p_native, net_pct=native.long_return, probability=native.p_native,
                                 conditional_long=native.p_native / native.p_cost_move, move_probability=native.p_cost_move,
                                 relative_4h_atr=(native.relative4 / native.atr_pct).clip(-5., 5.),
                                 prefill_atr=(native.prefill_move_pct / native.atr_pct).clip(-3., 3.),
                                 volume_log=np.log1p(native.volume_ratio.clip(0., 20.)))
        pieces.append(enriched[["signal_at", "timestamp", "complete_at", "block_start", "ticker", "contract", "verdict",
                                "market_regime", ORIGINAL, "probability", "raw_probability", "net_pct", *FEATURES]])
    rows = pd.concat(pieces).sort_index()
    if not rows.index.is_unique or not rows.signal_at.lt(rows.timestamp).all() or not rows.complete_at.gt(rows.timestamp).all():
        raise ValueError("Native candidates must have unique clocks and a measurable traded path")
    return references, rows


def fit(train):
    values = train[list(FEATURES)]
    wins = train.net_pct.gt(0.)
    opt = {"max_iter": 70, "max_leaf_nodes": 6, "min_samples_leaf": 35, "max_depth": 3,
           "learning_rate": .05, "l2_regularization": 12., "early_stopping": False, "random_state": 11}
    monotone = [int(field in MONOTONE) for field in FEATURES]
    classifier = HistGradientBoostingClassifier(**opt, monotonic_cst=monotone).fit(values, wins)
    payoff = HistGradientBoostingRegressor(**opt, loss="absolute_error").fit(values, train.net_pct)
    return classifier, payoff


def predict(rows, models):
    classifier, payoff = models
    values = rows[list(FEATURES)]
    probability = classifier.predict_proba(values)[:, 1]
    for field in MONOTONE:
        raised = values.assign(**{field: values[field] + .01})
        if (classifier.predict_proba(raised)[:, 1] < probability - 1e-12).any():
            raise ValueError(f"A stronger {field} must preserve the sign of the native-LONG forecast")
    return rows.assign(forecast=probability, median_net=payoff.predict(values))


def apply(rows, rule):
    eligible = rows.forecast.ge(rule["cut"])
    if rule["positive_median"]:
        eligible &= rows.median_net.gt(0.)
    return rows.loc[eligible].assign(probability=lambda subset: subset.forecast)


def choose(calibration, *, include_median_filter=True):
    cuts = sorted(set(ABSOLUTE_CUTS) | set(calibration.forecast.quantile(PAST_RANK_QUANTILES)))
    options, near = [], []
    for cut in cuts:
        for positive_median in ((False, True) if include_median_filter else (False,)):
            rule = {"cut": cut, "positive_median": positive_median}
            offers = apply(calibration, rule)
            fills = BOOK(offers)
            stat = observed_target(fills.net_pct)
            months = sorted(fills.block_start.unique())
            if len(fills) < MIN_CALIBRATION or len(months) < 3:
                continue
            omissions = [observed_target(BOOK(offers.loc[offers.block_start.ne(month)]).net_pct) for month in months]
            worst = min(period["sum_net_pct"] for period in omissions)
            key = (worst, stat["sum_net_pct"], stat["win_pct"], len(fills))
            near.append((key, {**rule, "prior_sample": stat}))
            if stat["meets_55_and_positive_net_in_this_sample"] and all(period["meets_55_and_positive_net_in_this_sample"]
                                                                       for period in omissions):
                options.append((key, {**rule, "prior_sample": stat, "worst_month_out_net_pct": worst}))
    return {"rule": max(options, key=lambda pair: pair[0], default=(None, None))[1],
            "closest": max(near, key=lambda pair: pair[0], default=(None, None))[1], "supported_options": len(near)}


def walk(rows, *, separate_regimes=False):
    forecasts, selected, nearest, receipts = [], [], [], []
    future = rows.loc[rows.signal_at.ge(TEST_FROM)]
    for month, offered in future.groupby("block_start", sort=True):
        boundary = month - CALIBRATION_LOOKBACK
        known = rows.loc[rows.complete_at.lt(boundary) & rows.signal_at.ge(month - FIT_LOOKBACK)]
        calibration = rows.loc[rows.signal_at.ge(boundary) & rows.complete_at.lt(month)]
        if len(known) < MIN_FIT or known.net_pct.gt(0.).nunique() < 2 or calibration.empty:
            raise ValueError(f"Not enough earlier data for the declared {month:%Y-%m} long walk")
        with threadpool_limits(limits=2):
            models = fit(known)
            for state, group in offered.groupby("market_regime"):
                local = known.loc[known.market_regime.eq(state)]
                local_fit = separate_regimes and len(local) >= MIN_FIT and local.net_pct.gt(0.).value_counts().reindex([True, False], fill_value=0).min() >= 20
                training, fit_models = (local, fit(local)) if local_fit else (known, models)
                candidates = predict(group, fit_models)
                validation = calibration.loc[calibration.market_regime.eq(state)]
                past = predict(validation, fit_models) if len(validation) else candidates.iloc[:0]
                forecasts.append(candidates)
                rules = choose(past) if len(BOOK(past)) >= MIN_CALIBRATION else {"rule": None, "closest": None, "supported_options": 0}
                accepted = apply(candidates, rules["rule"]) if rules["rule"] is not None else candidates.iloc[:0]
                diagnostic = apply(candidates, rules["closest"]) if rules["closest"] is not None else candidates.iloc[:0]
                selected.append(accepted)
                nearest.append(diagnostic)
                receipts.append({"month_kst": month.isoformat(), "market_regime": state, "training_scope": "regime" if local_fit else "pooled",
                                 "latest_training_exit_kst": training.complete_at.max().isoformat(),
                                 "latest_calibration_exit_kst": past.complete_at.max().isoformat() if len(past) else None,
                                 "training_candidates": len(training), "regime_calibration_candidates": len(past),
                                 "offered": len(candidates), "selected": len(accepted), "diagnostic_selected": len(diagnostic), **rules})
    return pd.concat(forecasts), pd.concat(selected), pd.concat(nearest), receipts


def outcome(rows):
    filled = BOOK(rows)
    omissions = {month.isoformat(): observed_target(BOOK(rows.loc[rows.block_start.ne(month)]).net_pct)
                 for month in sorted(filled.block_start.unique())}
    result = observed_target(filled.net_pct)
    verified = (len(filled) >= MIN_CALIBRATION and result["meets_55_and_positive_net_in_this_sample"] and len(omissions) >= 3
                and all(part["meets_55_and_positive_net_in_this_sample"] for part in omissions.values()))
    return {"offered": len(rows), "one_position": result, "passes_55_and_profit": bool(verified),
            "omitting_each_traded_month": omissions,
            "by_regime": {state: observed_target(group.net_pct) for state, group in filled.groupby("market_regime")}}


def directions(rows):
    wins = rows.net_pct.gt(0.)
    differences = {}
    if wins.any() and (~wins).any():
        for key in FEATURES:
            good, bad = rows.loc[wins, key].dropna(), rows.loc[~wins, key].dropna()
            if len(good) and len(bad):
                differences[key] = {"median_at_win": float(good.median()), "median_at_nonwin": float(bad.median())}
    return {"all_candidates": observed_target(rows.net_pct), "winner_and_nonwinner_indicators": differences,
            "maximum_forecast_pct": 100 * float(rows.forecast.max()),
            "score_order": {key: score_win_order(rows, key, ("block_start",)) for key in ("raw_probability", "forecast", "median_net")}}


def add_exact_funding(arms, observed):
    all_rows = pd.concat(list(arms.values()))
    distinct = all_rows.loc[~all_rows.index.duplicated()]
    if distinct.empty:
        return {"quoted": 0, "exact": 0, "arms": {}, "excluded": []}
    paths, coverage = cash.archive.BRACKETS.minute_paths(distinct)
    prices = {key: (tape[0, 0], tape[-1, 3]) for key, (tape, _) in paths.items()}
    settled = cash.audit(distinct, prices, observed, archived=True)
    exact = settled.all_in_net_pct.notna() & settled.mark_open_estimates.eq(0)
    settled = settled.loc[exact]
    adjusted = {}
    for name, offers in arms.items():
        matched = offers.loc[offers.index.isin(settled.index)]
        matched = matched.assign(net_pct=settled.all_in_net_pct.reindex(matched.index))
        actual = outcome(matched)
        full = len(matched) == len(offers)
        adjusted[name] = {"price_outcome_on_same_candidates": outcome(offers.loc[offers.index.isin(settled.index)]),
                          "with_actual_funding": actual, "full_coverage": full,
                          "independently_passed_with_funding": bool(full and actual["passes_55_and_profit"])}
    return {"quoted": len(distinct), "exact": len(settled), "quote_coverage": coverage, "arms": adjusted,
            "excluded": [key[0].isoformat() for key in distinct.index.difference(settled.index)]}


def main(proposal_cache, expanded_cache, *, separate_regimes=False):
    references, rows = candidate_panel(proposal_cache, expanded_cache)
    forecasts, selected, diagnostic, receipts = walk(rows, separate_regimes=separate_regimes)
    history = {}
    later_arms = {}
    for year, block in forecasts.groupby(forecasts.signal_at.dt.year):
        arms = {"native_raw_55": block.loc[block.raw_probability.ge(TARGET)],
                "new_long_score_55": block.loc[block.forecast.ge(TARGET)].assign(probability=lambda subset: subset.forecast),
                "past_validated_by_regime": selected.loc[selected.signal_at.dt.year.eq(year)],
                "closest_calibration_rule_diagnostic": diagnostic.loc[diagnostic.signal_at.dt.year.eq(year)]}
        history[str(year)] = {"native_longs": len(block), "by_regime": {state: directions(part)
                              for state, part in block.groupby("market_regime")},
                              "price_costs": {name: outcome(part) for name, part in arms.items()}}
        print(year, {name: (item["one_position"]["n"], item["one_position"]["wins"], round(item["one_position"]["sum_net_pct"], 2))
                     for name, item in history[str(year)]["price_costs"].items()}, flush=True)
        if year == forecasts.signal_at.dt.year.max():
            later_arms = arms
    observed = min(cash.recent.kst_now(), cash.recent.movement.exchange_clock())
    funded = add_exact_funding(later_arms, observed)
    output = OUTPUT.with_stem(f"{OUTPUT.stem}_by_regime") if separate_regimes else OUTPUT
    write_json(output, {"references": references, "candidate_count": len(rows), "holdout_from_kst": TEST_FROM.isoformat(),
                        "separate_regime_training": separate_regimes,
                        "minimum_training_rows": MIN_FIT, "absolute_candidate_score_cuts": ABSOLUTE_CUTS,
                        "past_calibration_rank_quantiles": PAST_RANK_QUANTILES,
                        "hold_minutes": int(cash.recent.COMBINED.HOLD / cash.recent.COMBINED.MINUTE),
                        "entry_delay_minutes": int(cash.recent.COMBINED.ENTRY / cash.recent.COMBINED.MINUTE),
                        "fee_per_side": cash.recent.funding.audit.FEE, "slippage_per_side": cash.recent.funding.audit.SLIP,
                        "long_score_positive_constraints": MONOTONE, "annual": history, "month_evidence": receipts,
                        "last_year_exact_funding": funded,
                        "protocol": ("Use only native longs on the audited paired calendar before the inherited score floor. "
                                     "Fit a long-specific constrained win score and median-net forecast on older price "
                                     "outcomes. The separate-regime variant uses a local model when earlier data support it. "
                                     "Compare absolute score cuts and earlier rank percentiles by regime on a "
                                     "separate six-month calibration, requiring "
                                     "at least 55% positive returns and positive one-position net after removing each traded "
                                     "month. Keep the closest rejected specification diagnostic. Reproduce exact historical "
                                     "quotes and accrued funding for every selected last-year opportunity, with an explicit "
                                     "coverage count. Higher original agreement, conditional long belief and signal strength "
                                     "cannot lower the new directional score while other features remain fixed.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--separate-regimes", action="store_true")
    args = parser.parse_args()
    main(args.proposal_cache, args.expanded_cache, separate_regimes=args.separate_regimes)
