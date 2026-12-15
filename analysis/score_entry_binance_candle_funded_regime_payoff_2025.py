"""Price unused 2025 market regimes and check their value for frozen 2026 calibration."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_crash_volatility_transfer as crash
import score_entry_binance_candle_funded_exact_payoff_calibration as calibration
import score_entry_binance_candle_funded_regime_payoff_2024 as old_year
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


AUDIT, DENSE, PAYOFF, FRESH = calibration.AUDIT, calibration.DENSE, calibration.PAYOFF, calibration.fresh
OUT = old_year.OUT.with_stem("score_entry_binance_candle_funded_regime_payoff_2025")
BOUNDARY = pd.Timestamp("2025-01-01")
MODE_NAMES = ("raw", "pooled_frozen", "regime_frozen")
NEW = {FRESH.LEGACY: "new_2025_original", FRESH.WIDE: "new_2025_liquid"}
LIMITS = {FRESH.LEGACY: 18, FRESH.WIDE: 36}


def read_previous():
    known, historic, reports, settings, digests = calibration.exact_sources()
    transfer, _ = calibration.saved_transfer(reports, digests)
    table = calibration.candidates(known, historic, transfer, settings)
    payload = calibration.OUT.read_bytes()
    old = json.loads(payload)
    if old["source_sha256"] != digests:
        raise ValueError("The prior exact calibration results must match the fixed ranked clocks")
    earlier_crash = json.loads(crash.OUT.with_stem(crash.OUT.stem + "_2024").read_bytes())
    if earlier_crash["status"] != "settled" or earlier_crash["references"] != settings["references"]:
        raise ValueError("The previously priced separate crash clocks must be excluded")
    extra = old_year.intervals(pd.DataFrame(earlier_crash["settled_orders"]))
    return table, extra, settings, old, sha256(payload).hexdigest()


def forecasts(prior, offered):
    moved = prior.loc[prior.exact_move]
    venue_move, local_move = calibration.log_odds_fit(prior, "move_probability", "exact_move")
    venue_long, local_long = calibration.log_odds_fit(moved, "long_given_move", "exact_long")
    results = {}
    for model in MODE_NAMES:
        if model == "raw":
            move, direction = offered.move_probability, offered.long_given_move
        else:
            shift_move = pd.Series(venue_move, index=offered.index) if model == "pooled_frozen" else offered.market_regime.map(local_move)
            shift_long = pd.Series(venue_long, index=offered.index) if model == "pooled_frozen" else offered.market_regime.map(local_long)
            move = pd.Series(expit(calibration.offsets(offered.move_probability) + shift_move), index=offered.index)
            direction = pd.Series(expit(calibration.offsets(offered.long_given_move) + shift_long), index=offered.index)
            move = move.where(shift_move.ne(0.), offered.move_probability)
            direction = direction.where(shift_long.ne(0.), offered.long_given_move)
        results[model] = calibration.published_scores(offered, move, direction)
    note = {"positions": len(prior), "moved": len(moved), "last_closed_kst": prior.complete_at.max().isoformat(),
            "pooled_movement": venue_move, "pooled_direction": venue_long, "regime_movement": local_move, "regime_direction": local_long}
    return results, note


def earlier_forecasts(rows, source, model, cutoff):
    old = pd.DataFrame(source["predictions"][model])
    old["signal_at"] = pd.to_datetime(old.signal_at, format="ISO8601")
    actual = rows.loc[rows.signal_at.lt(cutoff)]
    columns = [*calibration.KEYS, "net_pct", "probability", "verdict"]
    merged = actual.merge(old[columns], on=calibration.KEYS, validate="one_to_one")
    if len(merged) != len(actual):
        raise ValueError("Every earlier calibration trade must have a previously published out-of-time forecast")
    return merged


def learned(prior_scores, test_scores, start, eligible_cohorts):
    history = pd.concat([prior_scores, test_scores], ignore_index=True)
    test = history.iloc[len(prior_scores):]
    return calibration.volatility.adaptive(history, test, freeze_at=start, training_cohorts=eligible_cohorts)


def compare(prior_scores, future, start, eligible_cohorts, groups):
    adaptive, notes = learned(prior_scores, future, start, eligible_cohorts)
    reviewed = {}
    for name, mask in groups.items():
        rows = future.loc[mask]
        picks = adaptive.loc[pd.MultiIndex.from_frame(adaptive[calibration.KEYS]).isin(pd.MultiIndex.from_frame(rows[calibration.KEYS]))]
        reviewed[name] = {"all_priced": calibration.outcome(rows),
                          "fixed_55": calibration.outcome(rows.loc[rows.probability.ge(TARGET)]),
                          "earlier_certified": calibration.outcome(picks)}
    return reviewed, notes


def train_2025(joint, prices_2024, rows):
    blocked = pd.concat([joint, prices_2024], ignore_index=True)
    hourly, _ = DENSE.closed_features(blocked, label_from=pd.Timestamp("2024-01-01"), label_before=BOUNDARY)
    if not hourly.complete_at.lt(BOUNDARY).all():
        raise ValueError("The 2025 score fit cannot see a 2025 outcome")
    with threadpool_limits(limits=2):
        model, fit = PAYOFF.fit_bands(hourly)
        raw = PAYOFF.predict_bands(model, rows)
    return raw, {"n": len(hourly), "last_closed_kst": hourly.complete_at.max().isoformat(), **fit}


def stage_2026(old, prior, f2025):
    before = calibration.BOUNDARY
    known = old.loc[old.signal_at.lt(before) & old.cohort.isin(calibration.TRAIN_COHORTS)]
    test = old.loc[old.signal_at.ge(before)]
    prior_all = pd.concat([known, f2025], ignore_index=True)
    baseline, _ = forecasts(AUDIT.recent(known, before), test)
    enlarged, details = forecasts(AUDIT.recent(prior_all, before), test)
    scope = test.cohort.isin(calibration.TRAIN_COHORTS)
    transfer = test.cohort.eq(calibration.TRANSFER)
    groups = {"independent_2026": ~(scope | transfer), "prior_selected_2026": transfer}
    earlier_2025, _ = forecasts(AUDIT.recent(known, BOUNDARY), f2025)
    outcomes, cutoff_trace = {}, {}
    for mode in MODE_NAMES:
        active = enlarged[mode]
        fields = ["p_calibrated_long", "p_calibrated_short", "net_pct"]
        published = pd.DataFrame(prior["predictions"][mode])
        published["signal_at"] = pd.to_datetime(published.signal_at, format="ISO8601")
        expected = published.loc[published.signal_at.ge(before)].set_index(calibration.KEYS).sort_index()
        repeated = baseline[mode].set_index(calibration.KEYS).sort_index()
        if not expected.index.equals(repeated.index) or not np.allclose(expected[fields], repeated[fields], atol=1e-10, rtol=0.):
            raise ValueError("The control must reproduce the published 2026 odds before adding the new settled trades")
        older = earlier_forecasts(old, prior, mode, before)
        older = pd.concat([older, earlier_2025[mode]], ignore_index=True)
        outcomes[mode], cutoff_trace[mode] = compare(older, active, before, (*calibration.TRAIN_COHORTS, *NEW.values()), groups)
        for name, eligible in groups.items():
            comparator = baseline[mode].loc[eligible]
            outcomes[mode][name]["same_frozen_fit_without_new_2025"] = calibration.outcome(comparator.loc[comparator.probability.ge(TARGET)])
    return {"updated_fit": details, "results": outcomes, "earlier_cuts": cutoff_trace}


def run(args):
    existing, prior_crash, settings, preceding, digest = read_previous()
    refs = settings["references"]
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    market = PAYOFF.funded.market_history(observed)
    used = pd.concat([existing, prior_crash], ignore_index=True)
    legacy, wide, readiness = old_year.calendars(args, used, refs, market, observed, year=2025, limits=LIMITS)
    print("Unused 2025 clocks reserved:", {k: v for k, v in readiness.items() if k.startswith("sampled")}, flush=True)
    features = FRESH.score_features(legacy, wide, since=BOUNDARY)
    # All 2024 calibration positions are absent from the 2025 fit's hourly outcome labels.
    rated, fit = train_2025(existing, prior_crash, features)
    locked = old_year.best_in_slot(old_year.rank(rated)).assign(verdict=lambda x: x.chosen_side, probability=lambda x: x.confidence)
    if locked.timestamp.shift(-1).lt(locked.complete_at).any():
        raise ValueError("Every newly quoted clock must hold one non-overlapping position")
    fields = [*FRESH.FIELDS, "cohort", "original_side", "p_long", "p_short", "confidence", "expected_payout"]
    plan = crash.records(locked, fields)
    report = {**settings, "status": "sealed_before_funding", "observed_at_kst": observed.isoformat(), "old_report_sha256": digest,
              "availability": readiness, "training": fit, "sealed_plan_sha256": sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
              "sealed_orders": plan}
    write_json(OUT, report)
    priced, coverage = crash.settle(locked.assign(net_pct=np.nan), observed, args.new_receipts)
    if priced.net_pct.isna().any():
        raise ValueError(f"The new 2025 tape returned only {coverage['exact_funding']} of {len(priced)} funded outcomes")
    full = priced.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    full = full.assign(cohort=full.cohort.map(NEW), signal_at=full.signal_at.map(pd.Timestamp.isoformat))
    subset = full[calibration.FIELDS]
    empty = subset.iloc[:0]
    framed = calibration.candidates(subset, empty, empty, settings)
    if len(framed) != len(locked):
        raise ValueError("The finalized same-clock evidence must reproduce the sealed 2025 count")
    prior = AUDIT.recent(existing.loc[existing.cohort.isin(calibration.PAST)], BOUNDARY)
    updated, note = forecasts(prior, framed)
    result, receipts = {}, {}
    for mode, rows in updated.items():
        earlier = earlier_forecasts(existing, preceding, mode, BOUNDARY)
        groups = {scope: rows.cohort.eq(scope) for scope in NEW.values()}
        result[mode], receipts[mode] = compare(earlier, rows, BOUNDARY, calibration.PAST, groups)
    v2026 = stage_2026(existing, preceding, framed)
    write_json(OUT, {**report, "status": "settled", "funding_coverage": coverage, "pre_2025_calibration": note,
                     "results_2025": result, "pre_2025_cuts": receipts, "recalibration_2026": v2026,
                     "settled_orders": crash.records(priced, [*fields, *crash.CASHFLOW_FIELDS]),
                     "protocol": ("Reserve non-overlapping, unpriced 2025 clocks from both the original and liquid calendars. "
                                  "Freeze the 2024 hourly fit and the 2024 exact outcome correction before fetching prices. "
                                  "Test untouched 2025 probabilities and rescore 2026 using only completed pre-2026 outcomes. "
                                  "The original four-hour fee, slippage and paid funding basis applies to both directions.")})


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--new-receipts", type=Path, required=True)
    run(parser.parse_args())
