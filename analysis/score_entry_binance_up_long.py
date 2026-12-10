"""Validate a dedicated Binance rising-market long score on chronological cohorts."""
import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
import score_entry_binance_hourly_2026 as holdout
import score_entry_binance_hourly_outcome_size as data
import score_entry_binance_hourly_shadow as online
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from score_entry_relative_strength import relative_features
from simulation_review import write_json


CORE = ("atr_score_logit", "edge", "direction_prior", "atr_pct", "signed_market4", "signed_market24",
        "relative_r4_per_atr", "relative_r24_per_atr")
PATH = ("distance_to_prior_high_atr", "upper_wick_share_4h", "signed_efficiency_24h", "volume_ratio_4h")
METHODS = {"atr_recalibration": (CORE[:1], None), "local_core": (CORE, None),
           "local_path": (CORE + PATH, None), "recent_local_path": (CORE + PATH, 12)}
YEARS = (2023, 2024, 2025, 2026)


def candle_path(bars):
    bars = bars.asfreq("1h")
    active = bars.volume.gt(0) & bars[["open", "high", "low", "close"]].gt(0).all(axis=1)
    close = bars.close.where(active)
    high = bars.high.where(active)
    low = bars.low.where(active)
    volume = bars.volume.where(active)
    prior_high = high.shift().rolling(24).max()
    wick = high - bars[["open", "close"]].max(axis=1).where(active)
    hourly = close.diff()
    return pd.DataFrame({"distance_to_prior_high_atr": 100 * (close / prior_high - 1),
                         "upper_wick_share_4h": wick.rolling(4).sum() / (high - low).rolling(4).sum().replace(0, np.nan),
                         "signed_efficiency_24h": close.diff(24) / hourly.abs().rolling(24).sum().replace(0, np.nan),
                         "volume_ratio_4h": np.log(volume.rolling(4).mean() / volume.shift(4).rolling(24).mean())})


def add_path(rows):
    rows = rows.reset_index(drop=True)
    epoch = rows.ts.dt.year.where(rows.ts.dt.year.le(2023), 2024)
    parts = []
    for (_, ticker), cohort in rows.groupby([epoch, "ticker"], sort=False):
        through_year = int(cohort.ts.dt.year.max())
        bars = archive.history(through_year, ticker, ranges=True)
        if not cohort.ts.isin(bars.index).all():
            raise ValueError(f"Missing signal-hour candles for {ticker} through {through_year}")
        path = candle_path(bars).reindex(cohort.ts)
        path.index = cohort.index
        parts.append(path)
    features = pd.concat(parts).reindex(rows.index)
    features["distance_to_prior_high_atr"] /= rows.atr_pct.clip(lower=.2)
    return pd.concat([rows, features], axis=1)


def rising_rows(year, cohorts):
    forecasts, panel, states = archive.archive_panel(year, forecast_path=holdout.FORECAST_2026 if year == 2026 else None)
    breadth = (states.bull - states.bear) / (states.bull + states.bear).replace(0, np.nan)
    contextual = states[["atr", "median1"]].rename(columns={"atr": "market_atr_pct", "median1": "market_median1"})
    contextual["market_breadth"] = breadth
    contextual["market_breadth_change4"] = breadth - breadth.reindex(breadth.index - pd.Timedelta(hours=4)).to_numpy()
    ordered = forecasts.sort_values(["ticker", "ts"])
    previous = ordered.groupby("ticker", sort=False).ts.shift()
    tradable = ordered.age_d.ge(600) & ordered.atr_pct.lt(3) & ordered.r168.lt(50)
    for name in cohorts:
        probability, expected = (.55, .20) if name == "v3_without_extension_gate" else (.50, 0.)
        on = ordered.p_up.ge(probability) & ordered.exp4.gt(expected)
        stays_on = on.groupby(ordered.ticker, sort=False).shift(fill_value=False)
        first = on & (~stays_on | ordered.ts.sub(previous).ne(pd.Timedelta(hours=1))) & tradable
        keys = ordered.loc[first, ["ts", "ticker"]]
        offers = keys.merge(panel, on=["ts", "ticker"], validate="one_to_one").sort_values(["ts", "ticker"])
        offers = offers.loc[offers.price_matches & offers.market_regime.eq("up")].assign(verdict="LONG")
        gap = offers.groupby("ticker", sort=False).ts.diff()
        settled = archive.with_outcomes(offers.loc[gap.isna() | gap.ge(archive.COOLDOWN)], year).dropna(subset=["net_pct"])
        yield name, settled.join(contextual, on="ts", validate="many_to_one")


def monthly_scores(rows, columns, months, *, earliest_issue):
    scored = rows.assign(probability=np.nan, adaptive=False)
    decisions = []
    for begin, offered in scored.groupby("block_start", sort=True):
        if begin < earliest_issue:
            continue
        known = scored.loc[scored.complete_at.lt(begin)]
        if months is not None:
            known = known.loc[known.timestamp.ge(begin - pd.DateOffset(months=months))]
        if len(known) < MIN_CALIBRATION or known.net_pct.gt(0).nunique() != 2:
            continue
        assert known.timestamp.lt(begin).all()
        weights = weighted_windows(known)
        if weights.sum() < MIN_CALIBRATION:
            continue
        estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                  StandardScaler(), LogisticRegression(C=.10, max_iter=300))
        estimator.fit(known[list(columns)], known.net_pct.gt(0), logisticregression__sample_weight=weights / weights.mean())
        predictions = estimator.predict_proba(offered[list(columns)])[:, 1]
        old_predictions = known.loc[known.probability.notna()]
        setting = holdout.robust_cut(old_predictions) if len(old_predictions) >= MIN_CALIBRATION else None
        scored.loc[offered.index, "probability"] = predictions
        if setting is not None:
            scored.loc[offered.index, "adaptive"] = predictions >= setting["cut"]
        decisions.append({"month_kst": begin.isoformat(), "latest_train_outcome_kst": known.complete_at.max().isoformat(),
                          "training_rows": len(known), "effective_windows": float(weights.sum()),
                          "calibration_rows": len(old_predictions), "adaptive_cut": setting})
    return scored, decisions


def annual_scores(rows):
    admitted = rows.loc[rows.atr_probability.ge(TARGET)]
    ranked = rows.sort_values(["probability", "timestamp", "ticker"], ascending=[False, True, True])
    ranked = ranked.loc[ranked.probability.notna()]
    paired = [ranked.loc[ranked.block_start.eq(month)].head(len(group)) for month, group in admitted.groupby("block_start")]
    picked = pd.concat(paired) if paired else ranked.iloc[:0]
    covered = rows.loc[rows.probability.notna()]
    metrics = {"all_offered": observed_target(rows.net_pct), "cases_with_scores": len(covered),
               "score_order": {col: score_win_order(covered, col, ("block_start",))
                               for col in ("atr_probability", "probability", "edge")},
               "best_possible_win_rate_at_existing_count_pct": 100 * min(len(admitted), int(rows.net_pct.gt(0).sum())) / len(admitted)
               if len(admitted) else None, "same_count_exact": len(admitted) == len(picked)}
    metrics["policies"] = {name: {**archive.summary(group), "one_position": archive.summary(holdout.disjoint(group))}
                           for name, group in {"atr_55": admitted, "same_count": picked,
                                               "fixed_55": ranked.loc[ranked.probability.ge(TARGET)],
                                               "adaptive": ranked.loc[ranked.adaptive]}.items()}
    return metrics


def evaluate(candidates, bundle):
    baseline = online.score_inputs(relative_features(candidates), bundle).rename(columns={"probability": "atr_probability"})
    rows = add_path(baseline.assign(atr_score_logit=offsets(baseline.atr_probability)))
    earliest_issue = bundle["latest_calibration_outcome"].to_period("M").start_time + pd.offsets.MonthBegin()
    result = {}
    for name, (columns, months) in METHODS.items():
        prediction, decisions = monthly_scores(rows, columns, months, earliest_issue=earliest_issue)
        annual = {str(year): annual_scores(group) for year, group in prediction.groupby(prediction.timestamp.dt.year)
                  if year >= 2024}
        result[name] = {"decisions": decisions, "annual": annual}
    coverage = {str(year): {"offered": len(group), **group[list(PATH)].notna().sum().to_dict()}
                for year, group in rows.groupby(rows.ts.dt.year)}
    return {"first_forecast_month_kst": earliest_issue.isoformat(), "path_feature_coverage_by_year": coverage, "methods": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("strict", "expanded"), required=True)
    args = parser.parse_args()
    atr = joblib.load(online.ATR_BUNDLE)
    with threadpool_limits(limits=4):
        if args.cohort == "strict":
            _, ledger, _ = data.read_ledger(joblib.load(online.BUNDLE))
            pools = {"strict": [rows.loc[rows.verdict.eq("LONG") & rows.market_regime.eq("up")] for rows in ledger.values()]}
        else:
            pools = {"v3_without_extension_gate": [], "early_positive_forecast": []}
            for year in YEARS:
                for name, matches in rising_rows(year, pools):
                    pools[name].append(matches)
                    print(year, name, len(matches), flush=True)
        results = {name: evaluate(pd.concat(parts, ignore_index=True), atr) for name, parts in pools.items()}
    report = {"score_revision": atr["revision"], "stage": "retrospective_walk_forward_research", "target_win_rate": TARGET,
              "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP,
              "protocol": "Fit each rising-market long score before the test month using only earlier settled results and capped time-window weights. Begin scoring after the frozen ATR model finished calibration. Fit any adaptive cut on earlier out-of-month forecasts with settled outcomes. Preserve next-hour open and fourth-hour close with the same costs. Equal-count rankings are month-end diagnostics. The expanded cohort keeps the same market classification, age, ATR and weekly-return guards. It considers a fresh bullish forecast before the 24h return and Bollinger gate, with a six-hour repeat check. No live entry changes.",
              "results": results}
    write_json(archive.ROOT / f"results/score_entry_binance_up_long_{args.cohort}.json", report)
    for pool, cohort in results.items():
        for name, method in cohort["methods"].items():
            for year, annual in method["annual"].items():
                policies = annual["policies"]
                print(pool, name, year, annual["all_offered"]["n"], annual["score_order"]["probability"]["winning_score_higher_pct"],
                      [(key, m["all"]["n"], m["all"]["wins"], round(m["all"]["sum_net_pct"], 2)) for key, m in policies.items()], flush=True)


if __name__ == "__main__":
    main()
