"""Test market-conditioned admission of early Binance long forecasts."""
import hashlib
from itertools import product
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
import score_entry_binance_hourly_2026 as holdout
import score_entry_binance_hourly_outcome_size as data
import score_entry_binance_hourly_shadow as online
import score_entry_binance_up_long as trial
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from score_entry_policy_stability_audit import target_hit
from score_entry_relative_strength import relative_features
from simulation_review import write_json


OUTPUT = archive.ROOT / "results/score_entry_binance_up_long_market.json"
CACHE = archive.CACHE / "binance_up_long_early_market_panel.joblib"
MARKET = ("market_atr_pct", "market_median1", "market_breadth", "market_breadth_change4")
FEATURES = trial.CORE + trial.PATH + MARKET
SCORE_COLUMNS = ("linear_core", "market_tree", "market_linear")
RANK_QUANTILES = (.80, .90, .95, .98, .99, .995)
TRAIN_END = pd.Timestamp("2025-01-01")
HOLDOUT_START = pd.Timestamp("2026-01-01")


def panel_fingerprint(revision):
    builders = (Path(__file__), Path(trial.__file__))
    checksums = [hashlib.sha256(path.read_bytes()).hexdigest() for path in builders]
    return joblib.hash((data.ledger_fingerprint(revision), checksums))


def load_panel(bundle):
    key = panel_fingerprint(bundle["revision"])
    if CACHE.is_file():
        saved = joblib.load(CACHE)
        if saved["fingerprint"] == key:
            print("Using unchanged early-long candle and market panel", flush=True)
            return saved["rows"]
    parts = []
    for year in trial.YEARS:
        _, rows = next(trial.rising_rows(year, ("early_positive_forecast",)))
        parts.append(rows)
        print("Archived early-long candidates", year, len(rows), flush=True)
    all_rows = pd.concat(parts, ignore_index=True)
    features = online.score_inputs(relative_features(all_rows), bundle).rename(columns={"probability": "atr_probability"})
    features = trial.add_path(features.assign(atr_score_logit=offsets(features.atr_probability)))
    fields = ["timestamp", "complete_at", "block_start", "ticker", "atr_probability", "net_pct", *FEATURES]
    features = features[fields]
    if panel_fingerprint(bundle["revision"]) == key:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        temp = CACHE.with_name(f"{CACHE.name}.{os.getpid()}.tmp")
        joblib.dump({"fingerprint": key, "rows": features}, temp, compress=3)
        temp.replace(CACHE)
    return features


def fit_scores(rows):
    known = rows.loc[rows.complete_at.lt(TRAIN_END)].copy()
    later = rows.loc[rows.timestamp.ge(TRAIN_END)].copy()
    assert known.timestamp.lt(TRAIN_END).all()
    weights = weighted_windows(known)
    weights /= weights.mean()
    wins = known.net_pct.gt(0)
    for label, columns in (("linear_core", trial.CORE), ("market_linear", FEATURES)):
        logistic = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                 StandardScaler(), LogisticRegression(C=.10, max_iter=300))
        logistic.fit(known[list(columns)], wins, logisticregression__sample_weight=weights)
        later[label] = logistic.predict_proba(later[list(columns)])[:, 1]
    settings = {"max_iter": 125, "learning_rate": .05, "max_depth": 3, "max_leaf_nodes": 8,
                "min_samples_leaf": 96, "l2_regularization": 12., "early_stopping": False, "random_state": 7}
    tree = HistGradientBoostingClassifier(**settings).fit(known[list(FEATURES)], wins, sample_weight=weights)
    payoff = HistGradientBoostingRegressor(**settings).fit(known[list(FEATURES)], known.net_pct.clip(-12, 12), sample_weight=weights)
    later["market_tree"] = tree.predict_proba(later[list(FEATURES)])[:, 1]
    later["payoff"] = payoff.predict(later[list(FEATURES)])
    return later, {"n": len(known), "last_outcome_kst": known.complete_at.max().isoformat(),
                   "first_test_signal_kst": later.timestamp.min().isoformat()}


def environments(rows):
    return {"all": rows.atr_pct.notna(),
            "higher_atr": rows.atr_pct.ge(1.5),
            "broad_rise": rows.market_breadth.ge(.45),
            "widening_breadth": rows.market_breadth_change4.ge(.10),
            "positive_tape": rows.signed_market4.gt(0) & rows.market_median1.gt(0),
            "outperforming_coin": rows.relative_r4_per_atr.ge(.5),
            "pullback_in_positive_tape": rows.signed_market24.gt(0) & rows.relative_r4_per_atr.le(-.5),
            "high_atr_positive_tape": rows.atr_pct.ge(1.5) & rows.signed_market4.gt(0) & rows.market_median1.gt(0)}


def apply(rows, contexts, rule):
    score = rule["score"]
    mask = contexts[rule["context"]] & rows[score].ge(rule["cut"])
    if rule["minimum_payoff"] is not None:
        mask &= rows.payoff.ge(rule["minimum_payoff"])
    return rows.loc[mask].assign(probability=rows.loc[mask, score])


def measure(rows, calendar):
    slot = holdout.disjoint(rows)
    return {"all": observed_target(rows.net_pct), "one_position": observed_target(slot.net_pct),
            "omit_month": {month.isoformat(): observed_target(rows.loc[rows.block_start.ne(month), "net_pct"])
                           for month in calendar},
            "active_months": int(rows.block_start.nunique())}


def learn_rules(calibration):
    contexts = environments(calibration)
    examined = supported = 0
    stable = []
    nearest = []
    for score in SCORE_COLUMNS:
        thresholds = sorted({float(calibration[score].quantile(q)) for q in RANK_QUANTILES} | {TARGET})
        for context, cut, payoff in product(contexts, thresholds, (None, .0, .25)):
            examined += 1
            rule = {"context": context, "score": score, "cut": cut, "minimum_payoff": payoff}
            picked = apply(calibration, contexts, rule)
            if len(picked) < MIN_CALIBRATION or picked.block_start.nunique() < 2:
                continue
            slot = holdout.disjoint(picked)
            if len(slot) < MIN_CALIBRATION:
                continue
            supported += 1
            overall, one = picked.net_pct, slot.net_pct
            rank = (min(float(overall.sum()), float(one.sum())), float(one.gt(0).mean()), len(one))
            nearest.append((rank, rule))
            if not target_hit(overall) or not target_hit(one):
                continue
            omissions = [picked.loc[picked.block_start.ne(month), "net_pct"] for month in picked.block_start.unique()]
            if all(target_hit(values) for values in omissions):
                stable.append(((min(float(values.sum()) for values in omissions), *rank), rule))
    return {"tested": examined, "supported": supported, "qualified": len(stable),
            "qualified_rule": max(stable, key=lambda item: item[0])[1] if stable else None,
            "best_supported_by_net": max(nearest, key=lambda item: item[0])[1] if nearest else None}


def diagnostics(rows, selected):
    contexts = environments(rows)
    calendar = sorted(rows.block_start.unique())
    output = {"policies": {}, "contexts": {name: observed_target(rows.loc[mask, "net_pct"])
                                           for name, mask in contexts.items()},
              "score_order": {key: score_win_order(rows, key, ("block_start",))
                              for key in ("atr_probability", *SCORE_COLUMNS, "payoff")}}
    for key in ("qualified_rule", "best_supported_by_net"):
        rule = selected[key]
        if rule is not None:
            output["policies"][key] = measure(apply(rows, contexts, rule), calendar)
    for score in SCORE_COLUMNS:
        fixed = rows.loc[rows[score].ge(TARGET)].assign(probability=rows.loc[rows[score].ge(TARGET), score])
        output["policies"][score + "_55"] = measure(fixed, calendar)
    return output


def main():
    bundle = joblib.load(online.ATR_BUNDLE)
    with threadpool_limits(limits=4):
        panel = load_panel(bundle)
        forecasts, training = fit_scores(panel)
        calibration = forecasts.loc[forecasts.complete_at.lt(HOLDOUT_START)]
        holdout_rows = forecasts.loc[forecasts.timestamp.ge(HOLDOUT_START)]
        assert calibration.timestamp.lt(HOLDOUT_START).all()
        selection = learn_rules(calibration)
        results = {"2025": diagnostics(calibration, selection), "2026": diagnostics(holdout_rows, selection)}
    write_json(OUTPUT, {"stage": "retrospective_year_holdout", "score_revision": bundle["revision"],
                        "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP, "target_win_rate": TARGET,
                        "training": training, "last_calibration_outcome_kst": calibration.complete_at.max().isoformat(),
                        "first_holdout_signal_kst": holdout_rows.timestamp.min().isoformat(), "selection": selection,
                        "protocol": "Fit models only on outcomes settled in 2023-2024 and fit rule thresholds with 2025 outcomes only. The frozen 2026 test uses the same early-positive entry signals, fill and costs. Compare linear scores and a shallow market-context model, with a separate clipped-payoff forecast as an optional gate. A qualified rule needs 55% and positive net on full and single-position samples, at least twelve nonoverlapping outcomes, and positive net and 55% after omitting any calibration month. The best-supported diagnostic is chosen by the lesser of raw and single-position calibration net. No execution settings were changed.",
                        "results": results})
    print(selection, flush=True)
    for year, row in results.items():
        for name, metrics in row["policies"].items():
            all_, slot = metrics["all"], metrics["one_position"]
            print(year, name, all_["n"], all_["wins"], round(all_["sum_net_pct"], 2),
                  slot["n"], slot["wins"], round(slot["sum_net_pct"], 2), flush=True)


if __name__ == "__main__":
    main()
