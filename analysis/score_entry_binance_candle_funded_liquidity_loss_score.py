"""Estimate severe four-hour losses from closed-hour directional liquidity and volatility."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_volatility_score as volatility
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, DENSE = volatility.AUDIT, volatility.DENSE
COSTS = volatility.payoff.direction.costs
OUT = volatility.OUT.with_stem("score_entry_binance_candle_funded_liquidity_loss_score")
LOSS = -8.
BOUNDARY = volatility.BOUNDARY
RETENTION = (.50, .75)
RISK_QUANTILE = .80
GROUPS = ("cohort", "block_start", "market_regime", "verdict")
ADD_FIELDS = ("liquidity_drawdown", "turnover_concentration", "short_term_range_ratio")
SIDE_FIELDS = ("adverse_price_move", "adverse_hourly_wick", "adverse_move_per_aggressive_turnover")


def liquidity(bars):
    close = 100. * np.log(bars.close)
    move = close.diff()
    valid = bars.value.gt(0.) & bars.taker_buy_value.between(0., bars.value)
    quote = bars.value.where(valid)
    buy = bars.taker_buy_value.where(valid)
    sell = quote - buy
    median_volume = quote.rolling(72, min_periods=48).median()
    wick_lower = 100. * np.log(bars[["open", "close"]].min(axis=1) / bars.low)
    wick_upper = 100. * np.log(bars.high / bars[["open", "close"]].max(axis=1))
    session_range = 100. * np.log(bars.high / bars.low)
    fields = {"liquidity_drawdown": np.log(median_volume / quote.rolling(8, min_periods=6).median()),
              "turnover_concentration": quote.rolling(24, min_periods=20).max() / quote.rolling(24, min_periods=20).sum(),
              "short_term_range_ratio": session_range.rolling(4, min_periods=3).mean() /
              session_range.rolling(72, min_periods=48).median().replace(0., np.nan)}
    for side, adverse, wick, turnover in (("long", -move, wick_lower, sell), ("short", move, wick_upper, buy)):
        amplitude = adverse.clip(lower=0.).where(turnover.gt(0.))
        four_hour = adverse.rolling(4).sum().clip(lower=0.)
        impact = (amplitude + wick) / np.sqrt(turnover.where(turnover.gt(0.)) / 1_000_000.)
        fields[f"{side}_adverse_price_move"] = four_hour.rolling(24, min_periods=20).max()
        fields[f"{side}_adverse_hourly_wick"] = wick.rolling(24, min_periods=20).quantile(.90)
        fields[f"{side}_adverse_move_per_aggressive_turnover"] = np.log1p(impact.rolling(48, min_periods=32).quantile(.90))
    return pd.DataFrame(fields, index=bars.index).replace([np.inf, -np.inf], np.nan)


def forecast(hourly, test, *, folds=DENSE.FOLDS):
    scores, fits = [], []
    with threadpool_limits(limits=2):
        for first, end in zip(folds, (*folds[1:], pd.Timestamp("2027-01-01")), strict=True):
            prior = hourly.loc[hourly.signal_at.ge(first - pd.DateOffset(years=1)) & hourly.complete_at.lt(first)]
            held = test.loc[test.signal_at.ge(first) & test.signal_at.lt(end)].copy()
            # A single clock contributes the same weight regardless of the number of listed contracts.
            weight = volatility.weights(prior)
            counts = {}
            for side in ("long", "short"):
                label = prior[f"proxy_{side}_net"].le(LOSS)
                if label.nunique() != 2:
                    raise ValueError("Tail scoring needs completed losses and non-losses in every fit")
                counts[side] = int(label.sum())
                extra = (*ADD_FIELDS, *(f"{side}_{feature}" for feature in SIDE_FIELDS))
                for name, columns in (("price", DENSE.FEATURES), ("liquidity", (*DENSE.FEATURES, *extra))):
                    model = HistGradientBoostingClassifier(max_iter=55, max_bins=63, max_leaf_nodes=15, min_samples_leaf=60,
                                                           l2_regularization=3., early_stopping=False, random_state=24)
                    model.fit(prior[list(columns)].astype("float32"), label, sample_weight=weight)
                    held[f"{name}_{side}"] = model.predict_proba(held[list(columns)].astype("float32"))[:, 1]
            fits.append({"test_from_kst": first.isoformat(), "trained": len(prior), "exact_scored": len(held),
                         "latest_training_exit": prior.complete_at.max().isoformat(), "severe_proxy_losses": counts})
            scores.append(held)
            print("Tail models frozen before", first.date(), "on", len(prior), "hourly labels", flush=True)
    return pd.concat(scores).sort_values("timestamp"), fits


def ranking(rows, model):
    p = rows[f"{model}_long"].where(rows.verdict.eq("LONG"), rows[f"{model}_short"])
    return rows.assign(tail_probability=p, rank_score=rows.probability * (1. - p))


def matched_rank(rows, score, fraction):
    ordered = rows.sort_values([score, "timestamp"], ascending=[False, True])
    groups = ordered.groupby(list(GROUPS), sort=False)
    quota = np.ceil(groups[score].transform("size") * fraction)
    return ordered.loc[groups.cumcount().lt(quota)]


def original_at_selected_counts(rows, selected):
    counts = selected.groupby(list(GROUPS)).size().rename("trade_count")
    ordered = rows.sort_values(["probability", "timestamp"], ascending=[False, True]).join(counts, on=list(GROUPS))
    ranks = ordered.groupby(list(GROUPS), sort=False).cumcount()
    baseline = ordered.loc[ranks.lt(ordered.trade_count)]
    if len(baseline) != len(selected):
        raise ValueError("Every risk veto comparison must preserve the resulting context counts")
    return baseline


def contrast(candidate, control):
    base, test = AUDIT.quality(control), AUDIT.quality(candidate)
    delta = test["verified"]["sum_net_pct"] - base["verified"]["sum_net_pct"]
    omissions = {}
    for month in sorted(candidate.block_start.unique()):
        selected = AUDIT.quality(candidate.loc[candidate.block_start.ne(month)])
        original = AUDIT.quality(control.loc[control.block_start.ne(month)])
        omissions[month.isoformat()] = {"net_delta_pct": selected["verified"]["sum_net_pct"] - original["verified"]["sum_net_pct"],
                                       "losing_trades_avoided": original["verified"]["losses"] - selected["verified"]["losses"],
                                       "test": selected}
    raw, checked = base["verified"], test["verified"]
    return {"selected": test, "same_count_original": base, "delta_net_pct": delta,
            "losing_trades_avoided": raw["losses"] - checked["losses"],
            "severe_losses_avoided": raw["losses_at_least_8_pct"] - checked["losses_at_least_8_pct"],
            "omit_each_month": omissions,
            "passes_profit_win_floor_and_month_omissions": (delta > 0 and COSTS.robust(candidate)["passed_55_and_profit"]
                                                          and all(value["net_delta_pct"] >= 0 for value in omissions.values()))}


def contexts(rows):
    report = {}
    comparisons = tuple(GROUPS)
    for model in ("price", "liquidity"):
        ranked = ranking(rows, model)
        severe = ranked.net_pct.le(LOSS)
        tails = ranked.assign(net_pct=np.where(severe, 1., -1.))
        match = {}
        for fraction in RETENTION:
            base = matched_rank(ranked, "probability", fraction)
            selected = matched_rank(ranked, "rank_score", fraction)
            if not base.groupby(list(GROUPS)).size().equals(selected.groupby(list(GROUPS)).size()):
                raise ValueError("Every comparison must retain the same regime and direction count at identical costs")
            match[str(fraction)] = contrast(selected, base)
        report[model] = {"severe_loss_brier": float((ranked.tail_probability - severe).pow(2).mean()),
                         "severe_loss_order": score_win_order(tails, "tail_probability", comparisons),
                         "original_win_order": score_win_order(ranked, "probability", comparisons),
                         "risk_adjusted_win_order": score_win_order(ranked, "rank_score", comparisons),
                         "same_count": match}
    return report


def qualifying_cuts(data, offered):
    selected, audit = {}, {}
    for model in ("price", "liquidity"):
        # The score remains increasing in the original probability for fixed loss risk.
        prepared = ranking(data, model)
        sealed = prepared.assign(probability=prepared.rank_score)
        test = sealed.loc[sealed.index.isin(offered.index)]
        selected[model], audit[model] = volatility.adaptive(sealed, test)
    return selected, audit


def prior_risk_ceiling(data):
    earlier_archive = data.loc[data.cohort.isin(volatility.payoff.direction.TRAIN_COHORTS)]
    selections, notes = [], []
    for month, offers in data.loc[data.signal_at.ge(BOUNDARY)].groupby("block_start"):
        earlier = AUDIT.recent(earlier_archive, month)
        for (regime, side), sample in offers.groupby(["market_regime", "verdict"]):
            side_history = earlier.loc[earlier.verdict.eq(side)]
            local = side_history.loc[side_history.market_regime.eq(regime)]
            use_local = len(local) >= MIN_CALIBRATION
            pool = local if use_local else side_history
            cut = float(pool.tail_probability.quantile(RISK_QUANTILE)) if len(pool) >= MIN_CALIBRATION else None
            chosen = sample if cut is None else sample.loc[sample.tail_probability.le(cut)]
            selections.append(chosen)
            notes.append({"month_kst": month.isoformat(), "market_regime": regime, "side": side, "previous_trades": len(pool),
                          "scope": "regime/side" if use_local else "side", "risk_ceiling": cut,
                          "latest_training_exit": pool.complete_at.max().isoformat() if len(pool) else None,
                          "offered": len(sample), "selected": len(chosen)})
    return (pd.concat(selections).sort_values("timestamp") if selections else data.iloc[:0]), notes


def reuse_forecasts(book, refs, source):
    saved = json.loads(OUT.read_bytes())
    if saved["references"] != refs or saved["volatility_report_sha256"] != sha256(source).hexdigest():
        raise ValueError("Cached predictions must match the same settled trade and model archive")
    cash = ["market_regime", "verdict", "probability", "net_pct"]
    keys = ["signal_at", "contract", "cohort"]
    probabilities = [f"{model}_{side}" for model in ("price", "liquidity") for side in ("long", "short")]
    scored = pd.DataFrame(saved["raw_exact_predictions"])
    scored["signal_at"] = pd.to_datetime(scored.signal_at, format="ISO8601")
    tab = scored.set_index(keys).sort_index()
    expected = book.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(tab[cash], expected[cash], atol=1e-10, rtol=0.)
    if not np.isfinite(tab[probabilities]).all(axis=None) or not (tab[probabilities].ge(0.) & tab[probabilities].le(1.)).all(axis=None):
        raise ValueError("Cached loss estimates must be finite probabilities")
    return book.join(tab[probabilities], on=keys, validate="one_to_one"), saved["model_fits"]


def run(args):
    source = volatility.OUT.read_bytes()
    prior = json.loads(source)
    book, refs, archive_id, transfer_digest = volatility.evaluation_book(args)
    if (refs, archive_id, transfer_digest) != (prior["references"], prior["admission_report_sha256"], prior["transfer_receipt_sha256"]):
        raise ValueError("The tail scores require the same previous trade and funding evidence")
    if args.reuse_scores:
        rated, fits = reuse_forecasts(book, refs, source)
    else:
        hourly, test = DENSE.closed_features(book, supplemental=liquidity)
        for fold in prior["folds"]:
            past, calibration = volatility.fold_inputs(hourly, pd.Timestamp(fold["test_from_kst"]))
            if (len(past), len(calibration)) != (fold["trained"], fold["calibrated"]):
                raise ValueError("Closed-hour volatility and liquidity models must fit the same past calendars")
        rated, fits = forecast(hourly, test)
    if len(rated) != len(book) or rated.net_pct.isna().any():
        raise ValueError("All original and transfer positions need a settled price and a tail score")
    after = rated.loc[rated.signal_at.ge(BOUNDARY)]
    in_calibration = after.cohort.isin(volatility.payoff.direction.TRAIN_COHORTS)
    transfer = after.cohort.eq("prior_model_selected_transfer")
    samples = {"archive_2026": after.loc[in_calibration], "independent_2026": after.loc[~(in_calibration | transfer)],
               "payoff_selected_transfer_2026": after.loc[transfer]}
    approved, cut_audit = qualifying_cuts(rated, after)
    vetoed_book, veto_audit = prior_risk_ceiling(ranking(rated, "liquidity"))
    report = {}
    for label, rows in samples.items():
        allowed = vetoed_book.loc[vetoed_book.index.isin(rows.index)]
        same_count = original_at_selected_counts(rows, allowed)
        omitted = rows.loc[~rows.index.isin(allowed.index)]
        omitted_severe = omitted.loc[omitted.net_pct.le(LOSS)]
        severe_details = omitted_severe[["signal_at", "contract", "market_regime", "verdict", "net_pct"]]
        severe_details = severe_details.assign(signal_at=severe_details.signal_at.map(pd.Timestamp.isoformat))
        report[label] = {"baseline": AUDIT.quality(rows), "same_count_models": contexts(rows),
                         "adaptive_models": {model: COSTS.robust(picked.loc[picked.index.isin(rows.index)])
                                             for model, picked in approved.items()},
                         "prior_risk_ceiling": {**contrast(allowed, same_count), "excluded": AUDIT.quality(omitted),
                                                "excluded_severe_losses": severe_details.to_dict("records")},
                         "by_regime": {state: AUDIT.quality(group) for state, group in rows.groupby("market_regime")}}
        print(label, {mode: {f: (item["selected"]["verified"]["n"], item["selected"]["verified"]["wins"],
                                 round(item["selected"]["verified"]["sum_net_pct"], 3), item["severe_losses_avoided"])
                             for f, item in result["same_count"].items()}
                      for mode, result in report[label]["same_count_models"].items()}, flush=True)
    fields = ["signal_at", "contract", "cohort", "market_regime", "verdict", "probability", "net_pct",
              "price_long", "price_short", "liquidity_long", "liquidity_short"]
    exported = rated[fields].assign(signal_at=rated.signal_at.map(pd.Timestamp.isoformat))
    write_json(OUT, {"references": refs, "volatility_report_sha256": sha256(source).hexdigest(), "observed_at_kst": kst_now().isoformat(),
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "realized_win_floor": TARGET, "severe_loss_pct": LOSS, "model_fits": fits, "results": report,
                     "adaptive_cut_audit": cut_audit, "risk_ceiling_quantile": RISK_QUANTILE, "risk_ceiling_audit": veto_audit,
                     "raw_exact_predictions": exported.to_dict("records"),
                     "protocol": ("Score future four-hour losses at or below -8% using earlier non-overlapping hourly outcomes. "
                                  "Compare existing price, volume and flow inputs with directional wick, jump, quote concentration and aggressive turnover "
                                  "information from completed hours. Multiply the original win score by one minus estimated severe "
                                  "loss probability without changing direction. Compare identical trade counts per cohort, month, "
                                  "regime and side. Monthly admission and the 80th percentile risk ceiling use only already settled "
                                  "archive positions. Exact evaluation "
                                  "keeps the original entry delay, price windows, slippage, fees and funding.")})


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--reuse-scores", action="store_true", help="Rebuild decisions from the matching saved time-ordered forecasts")
    run(parser.parse_args())
