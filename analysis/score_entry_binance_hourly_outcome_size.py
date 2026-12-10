"""Compare a frozen win score with earlier-trained gain and loss forecasts."""
import argparse
import hashlib
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
import score_entry_binance_hourly_2026 as holdout
import score_entry_binance_hourly_transfer as transfer
from score_entry_binance_hourly_shadow import BUNDLE
from score_entry_context_calibration import PRIOR_WINDOWS, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json

OUTPUT = archive.ROOT / "results/score_entry_binance_hourly_outcome_size.json"
LEDGER_CACHE = archive.CACHE / "binance_hourly_transfer_scored_ledger.joblib"
RANK_CONTEXT = ["block_start", "market_regime", "verdict"]
RETURN_FIELDS = ("direct_net", "expected_gain", "expected_loss", "hurdle_net", "calibrated_hurdle_net")
GATES = ("direct_net", "hurdle_net", "calibrated_hurdle_net")


def ledger_fingerprint(revision):
    files = [*archive.FORECASTS.values(), holdout.FORECAST_2026]
    for path in archive.ARCHIVES.values():
        files.extend(sorted(path.glob("*.pkl")))
    files.extend(sorted((archive.ROOT / "history_binance").glob("binance_*_1h.csv")))
    metadata = [(str(path), stat.st_size, stat.st_mtime_ns) for path in files for stat in (path.stat(),)]
    source = (Path(__file__), Path(archive.__file__), Path(transfer.__file__),
              archive.ROOT / "analysis/score_entry_context.py", archive.ROOT / "analysis/score_entry_context_calibration.py",
              archive.ROOT / "binance_backtest14.py", archive.ROOT / "binance_backtest3.py")
    recipe = [hashlib.sha256(path.read_bytes()).hexdigest() for path in source]
    return joblib.hash((revision, metadata, recipe))


def read_ledger(bundle):
    identity = ledger_fingerprint(bundle["revision"])
    if LEDGER_CACHE.is_file():
        saved = joblib.load(LEDGER_CACHE)
        if identity == saved["fingerprint"]:
            print("Using unchanged archived feature and outcome ledger", flush=True)
            return saved["training"], saved["scored"], saved["coverage"]
    auxiliary, scored, coverage = [], {}, {}
    for year in (2021, 2022, 2023, 2024, 2025, 2026):
        panel = archive.archive_panel(year, forecast_path=holdout.FORECAST_2026 if year == 2026 else None)
        if year <= 2022:
            sample = transfer.eligible_hours(panel[1], year)
            auxiliary.append(sample[[*archive.FIELDS, "timestamp", "complete_at", "verdict", "net_pct"]])
            print(year, "training observations", len(sample), flush=True)
        else:
            strict, coverage[year] = archive.year_events(year, panel=panel)
            scores = transfer.apply_calibration(archive.predict(strict, bundle["models"]), bundle["log_odds_shift"])
            scored[year] = scores[[*archive.FIELDS, "ts", "timestamp", "complete_at", "block_start", "verdict", "ticker",
                                   "market_regime", "probability", "net_pct", "fill_price", "exit_price"]]
            print(year, "strict entries", len(strict), flush=True)
        del panel
    training = pd.concat(auxiliary, ignore_index=True)
    # Keep the cache only when the input metadata stayed stable throughout the read.
    if ledger_fingerprint(bundle["revision"]) == identity:
        LEDGER_CACHE.parent.mkdir(parents=True, exist_ok=True)
        temp = LEDGER_CACHE.with_name(f"{LEDGER_CACHE.name}.{os.getpid()}.tmp")
        joblib.dump({"fingerprint": identity, "training": training, "scored": scored, "coverage": coverage}, temp, compress=3)
        temp.replace(LEDGER_CACHE)
    return training, scored, coverage


def ridge_fit(rows, target):
    weight = weighted_windows(rows)
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                          StandardScaler(), Ridge(alpha=30))
    return model.fit(rows[list(archive.FIELDS)], target, ridge__sample_weight=weight / weight.mean())


def fit_returns(training):
    result = {}
    for side, rows in training.groupby("verdict"):
        gain = rows.loc[rows.net_pct.gt(0)]
        loss = rows.loc[rows.net_pct.le(0)]
        if min(len(gain), len(loss)) < MIN_CALIBRATION:
            continue
        result[side] = (ridge_fit(rows, rows.net_pct), ridge_fit(gain, gain.net_pct), ridge_fit(loss, -loss.net_pct))
    return result


def return_predictions(orders, models):
    forecasts = orders.assign(**{name: np.nan for name in RETURN_FIELDS})
    for side, group in forecasts.groupby("verdict"):
        if side not in models:
            continue
        features = group[list(archive.FIELDS)]
        direct, gain, loss = (model.predict(features) for model in models[side])
        forecasts.loc[group.index, ["direct_net", "expected_gain", "expected_loss"]] = np.column_stack(
            (direct, np.maximum(gain, 0.), np.maximum(loss, 0.)),
        )
    p = forecasts.probability
    forecasts["hurdle_net"] = p * forecasts.expected_gain - (1 - p) * forecasts.expected_loss
    return forecasts


def calibration_scales(rows):
    adjustments = {}
    for side, trades in rows.groupby("verdict"):
        values = {}
        for field, mask in (("expected_gain", trades.net_pct.gt(0)), ("expected_loss", trades.net_pct.le(0))):
            cohort = trades.loc[mask].dropna(subset=[field])
            weights = weighted_windows(cohort)
            modeled = float(cohort[field].mul(weights).sum())
            realized = float(cohort.net_pct.abs().mul(weights).sum())
            support = float(weights.sum())
            values[field] = 1. + support / (support + PRIOR_WINDOWS) * (realized / modeled - 1.) if modeled > 0 else 1.
        adjustments[side] = values
    return adjustments


def apply_scales(rows, scales):
    gain_scale = rows.verdict.map({side: scale["expected_gain"] for side, scale in scales.items()}).fillna(1.)
    loss_scale = rows.verdict.map({side: scale["expected_loss"] for side, scale in scales.items()}).fillna(1.)
    return rows.assign(calibrated_hurdle_net=rows.probability * rows.expected_gain * gain_scale
                       - (1 - rows.probability) * rows.expected_loss * loss_scale)


def learn_gate(history):
    settings = {}
    eligible = history.loc[history.probability.ge(TARGET)]
    for (side, state), original in eligible.groupby(["verdict", "market_regime"]):
        candidates = []
        for gate in GATES:
            retained = original.loc[original[gate].gt(0)]
            discarded = original.loc[~original.index.isin(retained.index)]
            spaced = holdout.disjoint(retained)
            if len(spaced) < MIN_CALIBRATION or retained.block_start.nunique() < 2 or len(discarded) == 0:
                continue
            if not target_hit(retained.net_pct) or not target_hit(spaced.net_pct):
                continue
            improvements = []
            for month in original.block_start.unique():
                after = retained.loc[retained.block_start.ne(month), "net_pct"]
                before = original.loc[original.block_start.ne(month), "net_pct"]
                if not target_hit(after) or after.sum() <= before.sum():
                    break
                improvements.append(float(after.sum() - before.sum()))
            if len(improvements) == original.block_start.nunique():
                candidates.append((min(improvements), -float(discarded.net_pct.sum()), gate, len(retained)))
        if candidates:
            worst, improvement, gate, count = max(candidates)
            settings.setdefault(side, {})[state] = {"gate": gate, "accepted_in_calibration": count,
                                                     "incremental_net_pct": improvement, "worst_month_omission_pct": worst}
    return settings


def outcomes(rows):
    return {**archive.summary(rows), "one_position": archive.summary(holdout.disjoint(rows)),
            "losses": int(rows.net_pct.lt(0).sum()), "loss_below_3_pct": int(rows.net_pct.lt(-3.).sum()),
            "worst_trade_pct": float(rows.net_pct.min()) if len(rows) else None}


def evaluate(rows, settings):
    fixed = rows.loc[rows.probability.ge(TARGET)]
    chosen = []
    for (side, state), group in fixed.groupby(["verdict", "market_regime"]):
        gate = settings.get(side, {}).get(state, {}).get("gate")
        chosen.append(group if gate is None else group.loc[group[gate].gt(0)])
    selected = pd.concat(chosen) if chosen else fixed.iloc[:0]
    flows = {"fixed_55": fixed, "frozen_gate_by_state_side": selected,
             **{gate: fixed.loc[fixed[gate].gt(0)] for gate in GATES}}
    policies = {name: {**outcomes(chosen), "excluded_vs_fixed": outcomes(fixed.loc[~fixed.index.isin(chosen.index)])}
                for name, chosen in flows.items()}
    # Equalize volume within the archived month, regime and direction, separately from gate performance.
    rankings = {}
    for score in ("probability", *GATES):
        alternative = []
        for (month, state, side), group in fixed.groupby(RANK_CONTEXT):
            candidates = rows.loc[rows.block_start.eq(month) & rows.market_regime.eq(state) & rows.verdict.eq(side)]
            alternative.append(candidates.sort_values([score, "timestamp", "ticker"], ascending=[False, True, True]).head(len(group)))
        ranked = pd.concat(alternative) if alternative else rows.iloc[:0]
        assert len(ranked) == len(fixed)
        rankings[score] = observed_target(ranked.net_pct)
    quality = {field: {"rows": int(rows[field].notna().sum()),
                       "mean_abs_prediction_error_pct": float((rows[field] - rows.net_pct).abs().mean())}
               for field in GATES if rows[field].notna().any()}
    return {"policies": policies, "equal_count_ranking_diagnostic": rankings, "net_forecast_error": quality}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    bundle = joblib.load(BUNDLE)
    with threadpool_limits(limits=4):
        training, ledger, coverage = read_ledger(bundle)
        assert training.complete_at.lt(pd.Timestamp("2023-01-01")).all()
        models = fit_returns(training)
        calibration = return_predictions(ledger[2023], models)
        assert calibration.complete_at.lt(pd.Timestamp("2024-01-01")).all()
        scales = calibration_scales(calibration)
        projected = {year: apply_scales(return_predictions(rows, models), scales) for year, rows in ledger.items() if year >= 2024}
        history = pd.concat([projected[2024], projected[2025]], ignore_index=True)
        assert history.complete_at.lt(pd.Timestamp("2026-01-01")).all()
        settings = learn_gate(history)
    result = {"stage": "archive_research_only", "score_revision": bundle["revision"], "target_win_rate": TARGET,
              "calibration_scales_2023": scales, "coverage": coverage, "learned_gates_2024_2025": settings,
              "protocol": "Keep the frozen probability score, entry events, four-hour hold, fees and slippage. Fit conditional gain and loss models and one direct net model for each direction on settled, non-overlapping ticker hours from 2021-2022. Weight each time bucket equally. Estimate expected net as calibrated win probability times expected gain minus losing probability times expected loss. In a separate variant adjust the two expected magnitudes using shrunk ratios from strict 2023 entry edges. Take no new signal below the fixed 55 percent probability. Compare positive expected value gates and a 2024-2025 regime and side choice that requires stable incremental net after each month omission, plus 55 percent and positive net in non-overlapping trials. Apply all variants to the fixed 2026 archive. Equal-count ranking is a diagnostic within calendar month, regime and side. No live settings changed.",
              "annual": {year: evaluate(rows, settings) for year, rows in projected.items()}}
    write_json(OUTPUT, result)
    print("Frozen gates", settings, flush=True)
    for year, item in result["annual"].items():
        print(year, [(name, p["all"]["n"], p["all"]["wins"], round(p["all"]["sum_net_pct"], 2))
                      for name, p in item["policies"].items()], flush=True)


if __name__ == "__main__":
    main()
