"""Replay the fixed December funding score beyond the prior hourly archive."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json

import joblib
import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_forward as funding
import score_entry_binance_candle_funding_hourly_shock as shock
import score_entry_binance_candle_hourly_cache as history
import score_entry_binance_candle_movement_forward as movement
from score_entry_binance_candle_funding_direction_forward import probability_components
from score_entry_context import entry_returns
from score_entry_net_policy_audit import TARGET, kst_now, observed_target, score_win_order
from simulation_review import write_json


COMBINED = funding.combined
TWO = COMBINED.TWO
HOUR = history.feed.HOUR
OUTPUT = funding.REPORT.with_name("score_entry_binance_candle_funding_recent_holdout.json")
COHORTS = ("paired_long_tail", "paired_below_long_tail", "single_long_origin", "single_short_origin")
FIELDS = ("agreement", "signal_strength", "atr_pct", "relative4", "market_strength", "ema_breadth", "volume_ratio", *COMBINED.pair.STATES)


def classify(group, thresholds):
    states = group.market_regime.unique()
    if len(states) != 1 or group.verdict.duplicated().any():
        raise ValueError("Every replayed hour must have one contemporaneous market state and at most one candidate per side")
    state = states[0]
    if len(group) == 2:
        long = group.loc[group.verdict.eq("LONG"), "agreement"].iat[0]
        return "paired_long_tail" if long >= thresholds[f"{state}/LONG"] else "paired_below_long_tail"
    side = group.verdict.iat[0]
    return f"single_{side.lower()}_origin" if group.agreement.iat[0] >= thresholds[f"{state}/{side}"] else None


def build_candidates(control, saved, first, observed):
    if saved["adapter_recipe"] != history.feed.build_recipe():
        raise ValueError("The warm-hour data must match the registered point-in-time adapter")
    frames = saved["frames"]
    catalog, onboard, memes = history.feed.metadata()
    last_closed = min(frames["BTC"].index.max(), observed.floor("h") - HOUR)
    last_trade = min(last_closed + HOUR, (observed - COMBINED.ENTRY - COMBINED.HOLD).floor("h"))
    with threadpool_limits(limits=2):
        panel, states = history.feed.test_panel(frames, onboard, memes, first - 2 * history.SCAN_LOOKBACK, last_closed)
        raw = history.feed.candidate_rows(panel, states)
    later = raw.loc[raw.timestamp.ge(first) & raw.timestamp.le(last_trade)]
    bundles = [joblib.load(path) for path in (TWO.cohort.forward.BUNDLE, TWO.cohort.forward.EXTENDED_BUNDLE)]
    metadata = control["metadata"]
    if [bundle["report"]["revision"] for bundle in bundles] != metadata["candle_revisions"]:
        raise ValueError("The recent holdout requires the registered candle models")
    later = later.assign(signal_strength=(later.breakout + later.relative4).where(later.setup.eq("close_breakout"),
                                                                                  later.turn - later.previous_relative))
    top = TWO.preferred_origins(later, [bundle["models"] for bundle in bundles], threads=1)
    symbols = {record["coin"]: contract for contract, record in catalog.items()}
    candidates = []
    for signal, group in top.groupby("timestamp", sort=True):
        scope = classify(group, metadata["source_thresholds"])
        if scope is None:
            continue
        rows = []
        for row in group.itertuples(index=False):
            inputs = {name: float(getattr(row, name)) if pd.notna(getattr(row, name)) else None for name in FIELDS}
            rows.append({**inputs, "ticker": row.ticker, "verdict": row.verdict, "contract": symbols[row.ticker]})
        candidates.append((signal, group.market_regime.iat[0], scope, rows))
    coverage = {"warm_latest_btc_closed_hour_start_kst": last_closed.isoformat(), "last_matured_signal_hour_kst": last_trade.isoformat(),
                "warm_contracts_at_last_closed_hour": sum(last_closed in frame.index for frame in frames.values()),
                "warm_contracts": len(frames), "raw_candidate_hours": later.timestamp.nunique(), "scored_cohort_candidates": len(candidates)}
    return candidates, coverage


def acquire(symbol, signal, observed, periods, *, ranges):
    for retry in range(2):
        try:
            return movement.quotes.fetch_closed(symbol, signal, periods, observed, ranges=ranges)
        except (ValueError, RuntimeError, requests.RequestException):
            if retry:
                raise


def replay(control, plan, candidates, observed, *, include_pair_inputs=False):
    entry_min = int(COMBINED.ENTRY / COMBINED.MINUTE)
    hold_min = int(COMBINED.HOLD / COMBINED.MINUTE)
    tasks = sorted({(signal, contract) for signal, _, _, rows in candidates
                    for contract in {COMBINED.MARKET, *(item["contract"] for item in rows)}})

    def quote(task):
        signal, contract = task
        try:
            tape = acquire(contract, signal, observed, entry_min + hold_min, ranges=True)
            return task, tape, None
        except (ValueError, RuntimeError, requests.RequestException) as error:
            return task, None, str(error)

    frames, errors, output = {}, [], []
    print("Checking", len(tasks), "closed minute quote windows on", len(candidates), "recent candidate clocks", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (signal, contract), tape, failure in pool.map(quote, tasks):
            if failure is None:
                frames[signal, contract] = tape
            else:
                errors.append({"signal_at_kst": signal.isoformat(), "contract": contract, "detail": failure})

    @lru_cache(maxsize=512)
    def funding_event(contract, signal):
        return funding.recent_funding(contract, signal)

    for signal, market, scope, offers in candidates:
        row = {"signal_at": signal.isoformat(), "regime": market, "candidates": json.dumps(offers, allow_nan=False)}
        names = {COMBINED.MARKET, *(item["contract"] for item in offers)}
        if any((signal, name) not in frames for name in names):
            continue
        tapes = {name: frames[signal, name].iloc[:4] for name in names}
        try:
            choice, weight, receipt = funding.paper_action(plan, control, row, tapes, funding_event)
            cost_move, conditional = probability_components(choice)
        except (KeyError, RuntimeError, ValueError) as error:
            errors.append({"signal_at_kst": signal.isoformat(), "detail": str(error)})
            continue
        path = frames[signal, choice.contract].iloc[entry_min:]
        endpoints = path.iloc[[0, -1]][["open", "close", "volume"]].to_numpy()
        if len(path) != hold_min or not (np.isfinite(endpoints).all() and (endpoints > 0.).all()):
            errors.append({"signal_at_kst": signal.isoformat(), "contract": choice.contract, "detail": "Unusable modeled fill or final traded close"})
            continue
        other = "SHORT" if choice.verdict == "LONG" else "LONG"
        _, net = entry_returns(pd.Series([choice.verdict, other]), float(path.open.iat[0]), float(path.close.iat[-1]))
        inputs = pd.DataFrame(receipt["score_inputs"])
        probes = funding.probe_strength(plan, control, inputs, weight)
        violations = sum(item["native_decreased"] + item["reverse_increased"] + item["direction_margin_moved_against_signal"]
                         for item in probes.values())
        eligible = funding.monthly_eligible(plan["metadata"], market, choice.verdict, choice.probability, choice.adverse_wick_to_atr)
        rule = plan["metadata"]["decisions"][f"{market}/{choice.verdict}"]["rule"]
        reason = ("eligible" if eligible else "below_55" if choice.probability < TARGET else
                  "no_december_rule" if rule is None else "outside_december_wick_range")
        output.append({"signal_at": signal, "timestamp": signal + COMBINED.ENTRY, "complete_at": signal + COMBINED.ENTRY + COMBINED.HOLD,
                       "block_start": signal.to_period("M").start_time, "scope": scope, "market_regime": market, "verdict": choice.verdict,
                       "ticker": choice.ticker, "probability": float(choice.probability), "net_pct": float(net.iat[0]),
                       "cost_move_probability": cost_move, "direction_probability": conditional,
                       "opposite_direction_net_pct": float(net.iat[1]), "monthly_eligible": bool(eligible), "monthly_decision": reason,
                       "applied_funding_weight": float(choice.applied_weight), "strength_probe_violations": violations})
        if include_pair_inputs:
            output[-1].update(contract=choice.contract, atr_pct=float(choice.atr_pct),
                              prefill_move_pct=float(choice.signed_four) * (-1 if choice.short_origin else 1))
    return pd.DataFrame(output), errors


def main():
    archived = json.loads(funding.plan_store.blend.OUTPUT.read_bytes())
    last_archived = pd.Timestamp(archived["results"]["2026"]["latest_signal_kst"])
    first = (last_archived + COMBINED.ENTRY + COMBINED.HOLD).ceil("h")
    control = COMBINED.load()
    if control is None:
        raise ValueError("The holdout requires the checksum-verified combined paper model")
    plan = funding.plan_store.load(funding.plan_store.month_path(first, funding.plan_store.PLANS), control)
    if max(pd.Timestamp(plan["metadata"]["latest_rule_outcome_kst"]),
           pd.Timestamp(control["metadata"]["training_latest_outcome_kst"])) >= first:
        raise ValueError("The monthly policy and scoring training must end before this holdout")
    observed = min(kst_now(), movement.exchange_clock())
    saved = joblib.load(history.CACHE)
    candidates, coverage = build_candidates(control, saved, first, observed)
    settled, errors = replay(control, plan, candidates, observed)
    if settled.empty:
        raise ValueError("No recently matured clock had complete verified minute quotes")
    if not settled.signal_at.ge(first).all() or not settled.complete_at.le(observed).all():
        raise ValueError("The extension cannot borrow the prior archive or unsettled outcomes")
    if (settled.net_pct.gt(0.) & settled.opposite_direction_net_pct.gt(0.)).any():
        raise ValueError("One price path cannot profit in both directions under the unchanged round-trip costs")
    confirmed = settled.loc[settled.probability.ge(TARGET)]
    features = shock.attach(confirmed, saved["frames"]) if not confirmed.empty else confirmed
    if not confirmed.empty:
        features = features.assign(shock_multiple=features.adverse_1h_pct / features.adverse_1h_threshold_pct)
        sensitivity = {f"{multiple:g}": observed_target(features.loc[~features.shock_multiple.ge(multiple), "net_pct"])
                       for multiple in (1., 1.5, 2., 3.)}
        alerts = features[["signal_at", "ticker", "adverse_1h_pct", "adverse_1h_threshold_pct", "shock_multiple"]].copy()
        alerts["signal_at"] = alerts.signal_at.map(pd.Timestamp.isoformat)
        alerts = alerts.astype(object)
        shock_proof = {"with_prior_reference": int(features.shock_multiple.notna().sum()), "fixed_vetoes": sensitivity,
                       "by_candidate": alerts.where(alerts.notna(), None).to_dict("records")}
    else:
        shock_proof = {"with_prior_reference": 0, "fixed_vetoes": {}, "by_candidate": []}
    summaries = {}
    for scope in COHORTS:
        rows = settled.loc[settled.scope.eq(scope)]
        cuts = {f"{floor:g}": observed_target(COMBINED.pair.EXECUTION.DISJOINT(rows.loc[rows.probability.ge(floor)]).net_pct)
                for floor in (TARGET, .60, .625)}
        summaries[scope] = {"quoted": len(rows), "probe_accuracy": funding.audit.score_accuracy(rows, "probability"),
                            "score_order": score_win_order(rows, "probability", ("market_regime", "verdict")), "by_floor": cuts,
                            "december_policy": observed_target(COMBINED.pair.EXECUTION.DISJOINT(rows.loc[rows.monthly_eligible]).net_pct)}
    details = settled.copy()
    for column in ("signal_at", "timestamp", "complete_at", "block_start"):
        details[column] = details[column].map(pd.Timestamp.isoformat)
    write_json(OUTPUT, {"status": "archived_holdout_extension", "last_archived_signal_kst": last_archived.isoformat(),
                        "first_after_archive_kst": first.isoformat(), "as_of_kst": observed.isoformat(),
                        "registered_model_revision": control["metadata"]["revision"], "funding_plan_revision": plan["metadata"]["revision"],
                        "model_latest_training_settlement_kst": control["metadata"]["training_latest_outcome_kst"],
                        "rule_latest_training_settlement_kst": plan["metadata"]["latest_rule_outcome_kst"],
                        "coverage": coverage, "quote_errors": errors, "cohorts": summaries, "signals": details.to_dict("records"),
                        "all_55_probes": observed_target(confirmed.net_pct), "all_55_opposite_probes": observed_target(confirmed.opposite_direction_net_pct),
                        "all_55_monthly_decisions": confirmed.monthly_decision.value_counts().to_dict(), "all_55_hourly_shock": shock_proof,
                        "entry_delay_minutes": int(COMBINED.ENTRY / COMBINED.MINUTE), "hold_minutes": int(COMBINED.HOLD / COMBINED.MINUTE),
                        "fee_per_side": funding.audit.FEE, "slippage_per_side": funding.audit.SLIP,
                        "protocol": ("Replay fully settled clocks after the last archived position could exit, with the trained December score "
                                     "and public USD-M minute candles. Prescore four closed candles, use the next five-minute "
                                     "entry and four-hour exit, and use only funding payments known at the signal. Separate genuine "
                                     "single origins and both paired source-tail scopes. Compare each scope's own one-position book. "
                                     "Use the existing warm hourly universe and the December funding policy, without publishing new "
                                     "paper entries or treating historical outcomes as sealed prospectively.")})
    print({scope: (result["quoted"], result["by_floor"]["0.55"]["n"], result["by_floor"]["0.55"]["wins"])
           for scope, result in summaries.items()}, flush=True)


if __name__ == "__main__":
    main()
