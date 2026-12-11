"""Test whether top-trader position size and account counts disagree before funded wins."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_depth_persistence as replay
import score_entry_binance_candle_funded_extreme_liquid_calendar as extreme
import score_entry_binance_candle_funding_positioning as positioning
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


OUT = replay.OUT.with_stem("score_entry_binance_candle_funded_top_trader_concentration")
CACHE = OUT.parent / ".cache/binance_top_trader_metrics"
ACCOUNT = "count_toptrader_long_short_ratio"
FIELDS = (positioning.OI, positioning.TOP, ACCOUNT)
MODELS = ("original", "context_only", "positions_only", "positions_and_accounts")
LAGS = positioning.LAGS


def candidates():
    main, settings, sources = replay.candidates()
    raw = extreme.OUT.read_bytes()
    report = json.loads(raw)
    costs = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
    sealed = [{key: row[key] for key in extreme.STUDY.FIELDS} for row in report["settled_orders"]]
    if (report["status"] != "settled" or any(report[field] != settings[field] for field in costs)
            or extreme.STUDY.proof_hash(sealed) != report["sealed_plan_sha256"]):
        raise ValueError("The extra extreme-market positions must preserve the original submitted score and exact funding basis")
    paid = pd.DataFrame(report["settled_orders"]).rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    paid = extreme.STUDY.CALIBRATION.history.intervals(paid)
    added = replay.original_scores(paid).assign(scope="prior")
    rows = pd.concat([main, added[main.columns.intersection(added.columns)]], ignore_index=True)
    ordered = rows.sort_values("timestamp")
    if ordered.timestamp.shift(-1).lt(ordered.complete_at).any() or rows[["long_net", "short_net"]].isna().any(axis=None):
        raise ValueError("All model-fitting and held-out rows need nonoverlapping, fully funded holds")
    return rows, settings, {**sources, "extreme_liquid_calendar_sha256": sha256(raw).hexdigest()}


def quote_stamps(signal, lag):
    return positioning.labels(signal, lag)[[0, -1]]


def read_metrics(rows):
    days = set()
    for row in rows.itertuples():
        for lag in LAGS:
            for stamp in quote_stamps(row.signal_at, lag):
                day = stamp.normalize()
                days.add((row.contract, day))
                if stamp == day:
                    days.add((row.contract, day - pd.Timedelta(days=1)))
    CACHE.mkdir(parents=True, exist_ok=True)
    dates = sorted(days)
    print("Checking positions and accounts in", len(dates), "Binance contract-days", flush=True)

    def load(key):
        return positioning.read_day(CACHE, *key, fields=FIELDS)

    by_contract, fingerprints, errors = {}, {}, {}
    with ThreadPoolExecutor(max_workers=8) as workers:
        for i, ((contract, day), (data, digest, error)) in enumerate(zip(dates, workers.map(load, dates), strict=True), 1):
            key = f"{contract}/{day:%Y-%m-%d}"
            if error is None:
                by_contract.setdefault(contract, []).append(data)
                fingerprints[key] = digest
            else:
                errors[key] = error
            if i % 150 == 0:
                print("Positioning contract-days checked", i, "of", len(dates), flush=True)
    return {contract: positioning.combine_days(tables) for contract, tables in by_contract.items()}, fingerprints, errors


def attach(rows, metrics, lag):
    observations = []
    for row in rows.itertuples():
        tape = metrics.get(row.contract)
        if tape is None:
            continue
        stamps = quote_stamps(row.signal_at, lag)
        window = tape.reindex(stamps)
        if window.isna().any(axis=None):
            continue
        opened, closed = window.iloc[0], window.iloc[1]
        position_size = float(np.log(closed[positioning.TOP]))
        position_change = position_size - float(np.log(opened[positioning.TOP]))
        gap = position_size - float(np.log(closed[ACCOUNT]))
        initial_gap = float(np.log(opened[positioning.TOP]) - np.log(opened[ACCOUNT]))
        observations.append({"row_index": row.Index, "position_size": position_size, "position_change": position_change,
                             "account_gap": gap, "account_gap_change": gap - initial_gap,
                             "open_interest_change": float(np.log(closed[positioning.OI]) - np.log(opened[positioning.OI])),
                             "initial_quote_utc": stamps[0].isoformat(), "latest_quote_utc": stamps[-1].isoformat()})
    columns = ["row_index", "position_size", "position_change", "account_gap", "account_gap_change", "open_interest_change",
               "initial_quote_utc", "latest_quote_utc"]
    return rows.join(pd.DataFrame(observations, columns=columns).set_index("row_index"), how="inner", validate="one_to_one")


def design(rows, method):
    states = np.column_stack([rows.market_regime.eq(state) for state in replay.STATES])
    common = np.column_stack([np.ones(len(rows)), states])
    if method == "context_only":
        return common, common
    movement = np.column_stack([common, (10. * rows.open_interest_change).clip(-3., 3.)])
    size = rows.position_size.clip(-2.5, 2.5).to_numpy()
    direction = np.column_stack([common, size, rows.position_change.clip(-2.5, 2.5), states * size[:, None]])
    if method == "positions_only":
        return movement, direction
    gap = rows.account_gap.clip(-2.5, 2.5).to_numpy()
    return movement, np.column_stack([direction, gap, rows.account_gap_change.clip(-2.5, 2.5), states * gap[:, None]])


def forecast(earlier, later):
    if len(earlier) < MIN_CALIBRATION or np.unique(replay.joint.joint_target(earlier)).size < 2:
        raise ValueError("Earlier positioning observations cannot identify the funded score model")
    scores = {"original": later}
    coefficients = {}
    for method in MODELS[1:]:
        model = replay.joint.fit_columns(earlier, *design(earlier, method))
        scores[method] = replay.joint.predict_columns(later, model, *design(later, method))
        coefficients[method] = model.tolist()
    return scores, {"positions": len(earlier), "last_exit_kst": earlier.complete_at.max().isoformat(), "coefficients": coefficients}


def compare_accounts(positions, accounts):
    chosen = accounts.loc[accounts.probability.ge(TARGET)]
    outcome = replay.assess(positions, accounts, chosen)
    changes = accounts.loc[accounts.verdict.ne(positions.verdict)]
    outcomes = {}
    for label, rows in (("all_changed", changes), ("changed_and_admitted", changes.loc[changes.index.isin(chosen.index)])):
        same_clocks = positions.loc[rows.index]
        outcomes[label] = {"accounts": replay.joint.AUDIT.quality(rows), "positions_only": replay.joint.AUDIT.quality(same_clocks),
                           "net_delta_pct": float(rows.net_pct.sum() - same_clocks.net_pct.sum())}
    return {**outcome, "direction_switches_on_same_clocks": outcomes}


def assess(known, offers):
    past = known.loc[known.scope.eq("prior")]
    first_fit = past.loc[(past.complete_at + replay.joint.AUDIT.SETTLEMENT_LAG).lt(replay.BEFORE_2025)]
    calibration = past.loc[past.signal_at.ge(replay.BEFORE_2025)]
    forecasts_2025, fit_2024 = forecast(first_fit, calibration)
    rules = replay.choose_rules(forecasts_2025)
    held = known.loc[~known.scope.eq("prior")]
    forecasts_2026, fit_2025 = forecast(past, held)
    outcomes = {}
    for scope, rows in held.groupby("scope"):
        scored = {name: projections.loc[rows.index] for name, projections in forecasts_2026.items()}
        outcome = replay.evaluate(rows, scored, rules)
        position = scored["positions_only"]
        accounts = scored["positions_and_accounts"]
        outcome["accounts_vs_positions_only"] = compare_accounts(position, accounts)
        for state, part in accounts.groupby("market_regime"):
            outcome["by_regime"][state]["accounts_vs_positions_only"] = compare_accounts(position.loc[part.index], part)
        outcomes[scope] = outcome
    if set(outcomes) != {"disjoint_archive", "top_sides"}:
        raise ValueError("Both 2026 samples need matching pre-entry positioning receipts")
    coverage = offers.groupby(["scope", "market_regime"]).size().rename("offered").to_frame().join(
        known.groupby(["scope", "market_regime"]).size().rename("covered")).fillna(0).astype(int).reset_index()
    observations = known[["scope", "contract", "signal_at", "position_size", "position_change", "account_gap", "account_gap_change",
                          "open_interest_change", "initial_quote_utc", "latest_quote_utc"]]
    observations = observations.assign(signal_at=observations.signal_at.map(pd.Timestamp.isoformat))
    return {"coverage": coverage.to_dict("records"), "fit": {"before_2025": fit_2024, "before_2026": fit_2025},
            "calibration_2025_positions": len(calibration), "prior_rules": rules, "results": outcomes,
            "observation_receipts": observations.to_dict("records")}


def run():
    offers, settings, sources = candidates()
    metrics, fingerprints, errors = read_metrics(offers)
    results = {str(int(lag.total_seconds() / 60)): assess(attach(offers, metrics, lag), offers) for lag in LAGS}
    subsets = [item for lag in results.values() for item in lag["results"].values()]
    all_scopes = [method for method in MODELS if all(s["fixed"][method]["passes_score_win_and_profit"] for s in subsets)]
    qualified_regimes = {state: [method for method in MODELS
                                if all(s["by_regime"][state]["fixed"][method]["passes_score_win_and_profit"] for s in subsets)]
                         for state in replay.STATES}
    account_incremental = all(s["accounts_vs_positions_only"]["passes_score_win_and_profit"] for s in subsets)
    account_regimes = [state for state in replay.STATES if all(
        s["by_regime"][state].get("accounts_vs_positions_only", {}).get("passes_score_win_and_profit", False) for s in subsets)]
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "sources": sources, "archive_day_sha256": fingerprints,
                     "unavailable_days": errors, "results": results, "passes_all_scopes_and_lags": all_scopes,
                     "passes_both_scopes_and_lags_by_regime": qualified_regimes, "accounts_improve_on_positions_only": account_incremental,
                     "account_improvement_by_regime": account_regimes,
                     "protocol": "Use the ratio of top traders' long/short position size and the ratio of their long/short account counts. "
                                 "The log ratio gap measures size concentration relative to account counts. Compare models with context only, "
                                 "position size and open interest, and the account gap. Use exact archive labels four hours apart and hold back one "
                                 "five-minute interval in addition to the fifteen- and thirty-minute publication delays. Fit 2025 scores before 2025 "
                                 "and use those scores for any regime rules. Refit using prior settled outcomes for the independent 2026 tests. Preserve "
                                 "underlying contract, clock, costs and exact funding. Compare equal counts by cohort, month and regime."})
    print("Positioning rows", {key: len(value["observation_receipts"]) for key, value in results.items()},
          "passed both delays and samples", all_scopes, "by regime", qualified_regimes, flush=True)


if __name__ == "__main__":
    run()
