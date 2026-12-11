"""Test whether sustained pre-entry depth improves out-of-time Binance win scores."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from inspect import getsource
import json
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import requests

import score_entry_binance_candle_funded_joint_score_calibration as joint
import score_entry_binance_candle_funded_order_book as archive
from score_entry_binance_candle_funded_score_order_gate import concordance
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


OUT = archive.OUT.with_stem("score_entry_binance_candle_funded_depth_persistence")
CACHE = OUT.parent / ".cache/binance_paid_depth_persistence_windows.json"
BAND = 1.0
MINUTES = 15
MIN_MARKS = 12
MODELS = ("original", "regime_only", "single_snapshot", "persistent_depth")
STATES = joint.CALIBRATION.STATES
BOOK = joint.AUDIT.BOOK
BEFORE_2025, BEFORE_2026 = joint.ORIGIN.BEFORE_2025, joint.ORIGIN.BEFORE_2026
MARKS = ("latest", "median", "persistence", "minute_marks", "first_quote_utc", "last_quote_utc")
ORDER_CONTEXT = ("verdict", "market_regime", "cohort")


def original_scores(rows):
    long = rows.p_calibrated_long.ge(rows.p_calibrated_short)
    return rows.assign(probability=rows.p_calibrated_long.where(long, rows.p_calibrated_short),
                       verdict=np.where(long, "LONG", "SHORT"), net_pct=rows.long_net.where(long, rows.short_net))


def candidates():
    history, settings, references = joint.read_tapes()
    arms, matched_settings, fingerprints = archive.sealed_calendars()
    if any(settings[key] != matched_settings[key] for key in ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")):
        raise ValueError("Historical calibration and both holdouts must use the same paid execution")
    prior = history.loc[history.cohort.isin(joint.ORIGIN.TRAIN) & history.origin.eq(joint.ORIGIN.LIQUID)
                        & (history.complete_at + joint.AUDIT.SETTLEMENT_LAG).lt(BEFORE_2026)]
    arms["disjoint_archive"] = arms["disjoint_archive"].loc[arms["disjoint_archive"].origin.eq(joint.ORIGIN.LIQUID)]
    fields = ["signal_at", "timestamp", "complete_at", "block_start", "market_regime", "cohort", "contract", "ticker", *joint.PRIOR,
              "long_net", "short_net"]
    prior = prior.assign(ticker=prior.contract)
    pools = {"prior": prior, **{scope: rows.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
                                 for scope, rows in arms.items()}}
    selected = {scope: BOOK(original_scores(rows[fields])) for scope, rows in pools.items()}
    offers = pd.concat([rows.assign(scope=scope) for scope, rows in selected.items()], ignore_index=True)
    ordered = offers.sort_values("timestamp")
    if (ordered.timestamp.shift(-1).lt(ordered.complete_at).any()
            or ordered[["long_net", "short_net"]].isna().any(axis=None)
            or (ordered.long_net.gt(0.) & ordered.short_net.gt(0.)).any()
            or not (ordered.signal_at + archive.READ_AT).lt(ordered.timestamp).all()):
        raise ValueError("Calibration and evaluation positions must have disjoint clocks and matching verified outcomes")
    offers["read_at"] = offers.signal_at - pd.Timedelta(hours=9) + archive.READ_AT
    return offers.rename_axis("position"), {**settings, **matched_settings}, {**references, **fingerprints}


def read_windows(contract, day, clocks):
    digest, levels = archive.read_depth_day(contract, day, (BAND,))
    selected = [levels.loc[end - pd.Timedelta(minutes=MINUTES):end] for end in clocks]
    return digest, pd.concat(selected).loc[lambda rows: ~rows.index.duplicated()].sort_index()


def window_features(levels, end):
    if not {-BAND, BAND}.issubset(levels.columns):
        return None
    levels = levels[[-BAND, BAND]].dropna()
    levels = levels.loc[levels.ge(0.).all(axis=1) & np.isfinite(levels).all(axis=1) & levels.sum(axis=1).gt(0.)]
    time_grid = pd.date_range(end=end, periods=MINUTES, freq="min")
    idx = levels.index.get_indexer(time_grid, method="pad", tolerance=archive.MAX_AGE)
    if idx[-1] < 0 or (idx >= 0).sum() < MIN_MARKS:
        return None
    values = levels.iloc[idx[idx >= 0]]
    imbalance = (values[-BAND] - values[BAND]) / values.sum(axis=1)
    return {"latest": float(imbalance.iloc[-1]), "median": float(imbalance.median()),
            "persistence": float(np.sign(imbalance).mean()), "minute_marks": len(values),
            "first_quote_utc": values.index[0].isoformat(), "last_quote_utc": values.index[-1].isoformat()}


def read_depth(offers, references, refresh, *, cache=CACHE):
    clocks = offers[["scope", "signal_at", "contract"]].assign(signal_at=offers.signal_at.map(pd.Timestamp.isoformat))
    recipe = [clocks.to_dict("records"), references, BAND, MINUTES, MIN_MARKS, str(archive.READ_AT), str(archive.MAX_AGE),
              getsource(window_features)]
    revision = sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    if not refresh and cache.is_file():
        saved = json.loads(cache.read_bytes())
        if saved["revision"] == revision:
            print("Reused depth windows", len(saved["windows"]), flush=True)
            return saved
    days = {}
    for row in offers.itertuples():
        for day in {(row.read_at - pd.Timedelta(minutes=MINUTES)).date(), row.read_at.date()}:
            days.setdefault((row.contract, day.isoformat()), []).append(row.read_at)
    print("Reading Binance archive contract-days", len(days), flush=True)
    frames, digests, errors = {}, {}, {}
    with ThreadPoolExecutor(max_workers=10) as workers:
        tasks = {key: workers.submit(read_windows, *key, clocks) for key, clocks in days.items()}
        for (contract, day), task in tasks.items():
            key = f"{contract}/{day}"
            try:
                digests[key], levels = task.result()
                frames.setdefault(contract, []).append(levels)
            except requests.HTTPError as error:
                errors[key] = f"HTTP {error.response.status_code}"
            except (requests.RequestException, OSError, ValueError, KeyError, BadZipFile) as error:
                errors[key] = type(error).__name__
    windows = []
    for contract, positions in offers.groupby("contract"):
        if contract not in frames:
            continue
        levels = pd.concat(frames[contract]).sort_index()
        for position in positions.itertuples():
            features = window_features(levels, position.read_at)
            if features is not None:
                windows.append({"position": position.Index, **features})
    saved = {"revision": revision, "day_sha256": digests, "unavailable_days": errors, "windows": windows}
    write_json(cache, saved)
    return saved


def design(rows, method):
    states = np.column_stack([rows.market_regime.eq(state) for state in STATES])
    common = np.column_stack([np.ones(len(rows)), states])
    if method == "regime_only":
        return common, common
    if method == "single_snapshot":
        return common, np.column_stack([common, rows.latest, states * rows.latest.to_numpy()[:, None]])
    median = rows["median"].to_numpy()
    return common, np.column_stack([common, rows.latest, median, rows.persistence, states * median[:, None]])


def forecast(past, rows):
    if len(past) < MIN_CALIBRATION or np.unique(joint.joint_target(past)).size < 2:
        raise ValueError("The prior-only depth fit needs enough exact independent outcomes")
    forecasts = {"original": rows}
    coefficients = {}
    for method in MODELS[1:]:
        fit = joint.fit_columns(past, *design(past, method))
        forecasts[method] = joint.predict_columns(rows, fit, *design(rows, method))
        coefficients[method] = fit.tolist()
    return forecasts, coefficients


def choose_rules(prior):
    result = {}
    for state in STATES:
        tested = {method: joint.selection.candidate_rule(rows.loc[rows.market_regime.eq(state)]) for method, rows in prior.items()}
        eligible = [(method, info["rule"]) for method, info in tested.items() if info["rule"] is not None]
        best = max(eligible, key=lambda item: (item[1]["worst_month_out_net_pct"], item[1]["n"]), default=None)
        result[state] = {"earlier_model_and_cut": {"model": best[0], **best[1]} if best else None, "tested": tested}
    return result


def assess(original, scored, accepted):
    baseline = joint.selection.same_count(original, accepted)
    proof = archive.measure(accepted, baseline)
    reference = original.loc[scored.index]
    order, prior_order = (concordance(rows, ORDER_CONTEXT) for rows in (scored, reference))
    quality, prior_quality = (joint.diagnostics(rows) for rows in (scored, reference))
    passes = (proof["passes_55_profit_and_omissions"] and order["ordering_supported"]
              and order["score_order_pct"] >= (prior_order["score_order_pct"] or 0.)
              and quality["direction_correct_given_either_wins"] >= prior_quality["direction_correct_given_either_wins"])
    proof.update({"forecast_quality": quality, "original_forecast_quality": prior_quality,
                  "score_order": order, "original_score_order_on_same_clocks": prior_order,
                  "same_clock_original_direction": joint.AUDIT.quality(original.loc[accepted.index]),
                  "direction_changes": int(scored.verdict.ne(reference.verdict).sum()), "passes_score_win_and_profit": passes})
    return proof


def evaluate(rows, scored, rules):
    fixed = {method: assess(rows, rated, rated.loc[rated.probability.ge(TARGET)]) for method, rated in scored.items()}
    by_state, parts = {}, []
    for state in STATES:
        current = rows.loc[rows.market_regime.eq(state)]
        rule = rules[state]["earlier_model_and_cut"]
        if rule:
            rated = scored[rule["model"]].loc[current.index]
            selected = rated.loc[rated.probability.ge(rule["cut"])]
            parts.append((rated, selected))
        else:
            rated = selected = current.iloc[:0]
        methods = {name: values.loc[current.index] for name, values in scored.items()}
        by_state[state] = {"fixed": {name: assess(current, values, values.loc[values.probability.ge(TARGET)])
                                     for name, values in methods.items()}, "earlier_selected": assess(current, rated, selected)}
    offered = pd.concat([rated for rated, _ in parts]) if parts else rows.iloc[:0]
    selected = pd.concat([selected for _, selected in parts]) if parts else rows.iloc[:0]
    return {"fixed": fixed, "earlier_selected": assess(rows, offered, selected), "by_regime": by_state}


def run(refresh=False):
    offers, settings, sources = candidates()
    evidence = read_depth(offers, sources, refresh)
    receipts = pd.DataFrame(evidence["windows"], columns=["position", *MARKS]).set_index("position")
    covered = offers.join(receipts, how="inner", validate="one_to_one")
    prior = covered.loc[covered.scope.eq("prior")]
    fit_2024 = prior.loc[(prior.complete_at + joint.AUDIT.SETTLEMENT_LAG).lt(BEFORE_2025)]
    provable_2025 = prior.loc[prior.signal_at.ge(BEFORE_2025)]
    calibration, coefficients_2024 = forecast(fit_2024, provable_2025)
    rules = choose_rules(calibration)
    offered = covered.loc[~covered.scope.eq("prior")]
    final, coefficients_2025 = forecast(prior, offered)
    results = {scope: evaluate(rows, {name: rated.loc[rows.index] for name, rated in final.items()}, rules)
               for scope, rows in offered.groupby("scope")}
    if set(results) != {"top_sides", "disjoint_archive"}:
        raise ValueError("Both disjoint 2026 evaluation samples need usable depth windows")
    repeated = [name for name in (*MODELS, "earlier_selected") if all(
        (result["earlier_selected"] if name == "earlier_selected" else result["fixed"][name])["passes_score_win_and_profit"]
        for result in results.values())]
    rows = covered[["scope", "contract", "signal_at", *MARKS]].assign(signal_at=covered.signal_at.map(pd.Timestamp.isoformat))
    coverage = offers.groupby(["scope", "market_regime"]).size().rename("offered").to_frame().join(
        covered.groupby(["scope", "market_regime"]).size().rename("covered")).fillna(0).astype(int).reset_index()
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "sources": sources,
                     "feature_revision": evidence["revision"], "archive_day_sha256": evidence["day_sha256"],
                     "unavailable_days": evidence["unavailable_days"], "window_receipts": rows.to_dict("records"),
                     "coverage": coverage.to_dict("records"), "fit": {"before_2025": {"positions": len(fit_2024),
                     "last_exit_kst": fit_2024.complete_at.max().isoformat(), "coefficients": coefficients_2024},
                     "before_2026": {"positions": len(prior), "last_exit_kst": prior.complete_at.max().isoformat(),
                                      "coefficients": coefficients_2025}}, "selection_2025_positions": len(provable_2025),
                     "prior_rules": rules, "results": results, "passes_both_samples": repeated,
                     "protocol": "Use a fixed contract per hour and verify both its long and short funded outcomes. Read archived displayed notional "
                                 "within 1% of midpoint over fifteen minute marks, ending two minutes after the signal. Each mark requires a quote from "
                                 "the preceding thirty seconds. Require the final mark and twelve total. Learn linear adjustments to the original joint "
                                 "log probabilities from settled prior positions. Choose any regime-specific model and cutoff on 2025 forecasts fitted "
                                 "before 2025, then evaluate separate 2026 calendars using models fitted before 2026. Compare costs and counts within "
                                 "cohort, month and regime, and verify the original side on the exact selected clocks."})
    print("Depth coverage", len(covered), len(offers), "prior fit", len(fit_2024), len(prior),
          "regime decisions", {state: entry["earlier_model_and_cut"] for state, entry in rules.items()},
          "passed both samples", repeated, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--refresh-depth", action="store_true", help="Retry archive downloads for the same sealed windows")
    run(cli.parse_args().refresh_depth)
