"""Price unused 2026 Binance clocks with the previously frozen source and regime scores."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_cost_frontier as frontier
import score_entry_binance_candle_funded_crash_volatility_transfer as settlement
import score_entry_binance_candle_funded_regime_model_selection as selection
from score_entry_binance_candle_funded_score_order_gate import concordance
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


ORIGIN, CALIBRATION, AUDIT = frontier.origin, frontier.calibration, frontier.AUDIT
FRESH, PAYOFF = CALIBRATION.fresh, CALIBRATION.PAYOFF
ROTATION, DENSE = FRESH.ROTATION, FRESH.DENSE
OUT = frontier.OUT.with_stem("score_entry_binance_candle_funded_calibrated_transfer")
WIDE_PER_REGIME = 128
COMPARISONS_PER_CELL = 24
LIQUIDITY_SCORE_BAND = .05
FIELDS = [*FRESH.FIELDS, "cohort", "origin", "original_side", "probability", "p_calibrated_long", "p_calibrated_short", "p_long", "p_short"]


def proof_hash(records):
    return sha256(json.dumps(records, sort_keys=True, allow_nan=False).encode()).hexdigest()


def fixed_calibration(rows, fit):
    move = rows.p_long + rows.p_short
    base = rows.assign(move_probability=move.clip(0., 1.), long_given_move=rows.p_long.div(move.where(move.gt(0.))).fillna(.5))
    keys = list(base[["origin", "market_regime"]].itertuples(index=False, name=None))
    heads = {name: {tuple(key.split("/")): tuple(values[name]) for key, values in fit["contexts"].items()}
             for name in ("movement", "direction")}
    size = ORIGIN.adjusted(base, heads["movement"], "move_probability", keys)
    long = ORIGIN.adjusted(base, heads["direction"], "long_given_move", keys)
    return CALIBRATION.published_scores(base, size, long)


def score_for_side(rows, side):
    long = side == "LONG"
    return rows.assign(verdict=side, probability=rows.p_calibrated_long if long else rows.p_calibrated_short,
                       estimated_severe_loss=rows.p_large_long_loss if long else rows.p_large_short_loss)


def near_score_pool(rated, current):
    same_side = score_for_side(rated, current.verdict)
    close_to_best = same_side.probability.ge(current.probability - LIQUIDITY_SCORE_BAND - 1e-12)
    near = same_side.loc[same_side.probability.ge(TARGET) & close_to_best]
    if not near.contract.eq(current.contract).any():
        raise ValueError("The alternate pool must include the original high-score contract")
    return near


def rank_liquidity(near):
    return near.sort_values(["typical", "probability", "contract"], ascending=[False, False, True]).iloc[0]


def earlier_calibration(tape, costs, references):
    raw = ORIGIN.OUT.read_bytes()
    source = json.loads(raw)
    method = selection.INCUMBENT
    if source["source_sha256"] != references or any(source[key] != value for key, value in costs.items()):
        raise ValueError("The frozen source and regime forecast has changed")
    fit = next(note for note in source["chronology"][method]["fit"] if pd.Timestamp(note["month_kst"]) == ORIGIN.BEFORE_2026)
    if pd.Timestamp(fit["trained_before_kst"]) != ORIGIN.BEFORE_2026 or pd.Timestamp(fit["latest_prior_exit_kst"]) >= ORIGIN.BEFORE_2026:
        raise ValueError("The fixed source calibration must end before 2026")
    prior = fixed_calibration(tape.loc[tape.signal_at.ge(ORIGIN.BEFORE_2026)], fit)
    records = pd.DataFrame(source["predictions"][method])
    records["signal_at"] = pd.to_datetime(records.signal_at, format="ISO8601")
    verified = records.loc[records.signal_at.ge(ORIGIN.BEFORE_2026)].set_index(frontier.KEYS).sort_index()
    replayed = prior.set_index(frontier.KEYS).sort_index()
    columns = ["p_calibrated_long", "p_calibrated_short", "probability", "net_pct"]
    if not replayed.index.equals(verified.index) or not np.allclose(replayed[columns], verified[columns], atol=1e-10, rtol=0.):
        raise ValueError("Calibrated scores must reproduce the previous paid 2026 archive before exploring new clocks")
    return fit, {"report_sha256": sha256(raw).hexdigest(), "reproduced_calibrated_scores": len(replayed)}


def unused_clocks(args, tape, refs, observed):
    blocked, sources = FRESH.prior_windows(args, tape, refs, observed)
    proposals, original = FRESH.archived_calendar(args, refs, ORIGIN.BEFORE_2026.year)
    legacy = DENSE.windows.separate_from(original, blocked)
    close_limit = observed - AUDIT.SETTLEMENT_LAG
    legacy = legacy.loc[legacy.complete_at.lt(close_limit), [*FRESH.FIELDS, "probability"]]
    legacy = legacy.reset_index(drop=True).assign(cohort=FRESH.LEGACY)
    market = PAYOFF.funded.market_history(observed)
    state = market.loc[market.index >= ORIGIN.BEFORE_2026, "market_state"].dropna()
    timeline = state.rename("market_regime").rename_axis("signal_at").reset_index()
    timeline = timeline.assign(timestamp=timeline.signal_at + ROTATION.ENTRY)
    timeline["complete_at"] = timeline.timestamp + ROTATION.HOLD
    timeline = timeline.loc[timeline.complete_at.lt(close_limit)]
    wide_exclusion = FRESH.past_ranges.merge_windows(pd.concat([blocked, proposals], ignore_index=True))
    available = DENSE.windows.separate_from(timeline, wide_exclusion)
    clocks, wide_counts = FRESH.HOLDOUT.sample_clocks(available, wide_exclusion, per_state=WIDE_PER_REGIME,
                                                     salt="binance-calibrated-transfer-2026-v1")
    wide = available.loc[available.signal_at.isin(clocks)].copy()
    wide["block_start"] = wide.signal_at.dt.to_period("M").dt.start_time
    return legacy, wide, {"earlier_exclusions": sources, "original_slots_available": legacy.market_regime.value_counts().to_dict(),
                          "wide_slots_available": wide_counts, "wide_slots_sampled": wide.market_regime.value_counts().to_dict()}


def frozen_payoff_fit(source):
    before = ORIGIN.BEFORE_2026
    historic, archived = DENSE.closed_features(source)
    training = historic.loc[historic.signal_at.ge(before - pd.DateOffset(years=1)) & historic.complete_at.lt(before)]
    raw = PAYOFF.OUT.read_bytes()
    report = json.loads(raw)
    receipt = report["training_folds"][-1]
    if len(training) != receipt["training_rows"] or training.complete_at.max().isoformat() != receipt["last_training_exit_kst"]:
        raise ValueError("The hourly payoff fit must reproduce its pre-2026 training period")
    with threadpool_limits(limits=2):
        fitted, replay = PAYOFF.fit_bands(training)
        scores = PAYOFF.predict_bands(fitted, archived.loc[archived.signal_at.ge(before)])
    previous = pd.DataFrame(report["predictions"])
    previous["signal_at"] = pd.to_datetime(previous.signal_at, format="ISO8601")
    expected = previous.loc[previous.signal_at.ge(before)].set_index(frontier.KEYS).sort_index()
    current = scores.set_index(frontier.KEYS).sort_index()
    cols = ["p_long", "p_short", "expected_long", "expected_short"]
    if not current.index.equals(expected.index) or not np.allclose(current[cols], expected[cols], atol=1e-10, rtol=0.):
        raise ValueError("The hourly payoff score must reproduce the original 2026 forecasts")
    return fitted, {"report_sha256": sha256(raw).hexdigest(), "matched_payoff_scores": len(current), **replay}


def registered_inputs(args):
    exact, settings, hashes = ORIGIN.inputs()
    original, refs, digest, _ = PAYOFF.independent_book(args)
    payoff = json.loads(PAYOFF.OUT.read_bytes())
    if refs != settings["references"] or digest != payoff["admission_report_sha256"]:
        raise ValueError("Both pricing routes must come from the original trading archive")
    fit, calibration_proof = earlier_calibration(exact, settings, hashes)
    return exact, original, settings, fit, calibration_proof


def seal(rated):
    candidates = (rated.sort_values(["probability", "contract"], ascending=[False, True])
                  .drop_duplicates("signal_at").sort_values("timestamp"))
    high = AUDIT.BOOK(candidates.loc[candidates.probability.ge(TARGET)], score="probability")
    lower = DENSE.windows.separate_from(candidates.loc[candidates.probability.lt(TARGET)], high)
    random_order = lower.signal_at.map(lambda stamp: sha256(f"score-comparison:{stamp.isoformat()}".encode()).hexdigest())
    lower = lower.assign(comparison_key=random_order).sort_values("comparison_key")
    lower = lower.groupby(["cohort", "market_regime"], sort=False).head(COMPARISONS_PER_CELL)
    lower = AUDIT.BOOK(lower.sort_values("timestamp"), score="probability")
    chosen = pd.concat([high, lower]).sort_values("timestamp")
    if not chosen.signal_at.is_unique or chosen.timestamp.shift(-1).lt(chosen.complete_at).any():
        raise ValueError("Every new settlement must use its own four-hour window")
    return chosen, {"scored_distinct_clocks": len(candidates), "reserved_at_or_above_55": len(high), "diagnostic_below_55": len(lower)}


def prepare(args):
    exact, original, settings, fit, calibration_proof = registered_inputs(args)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    legacy, wide, availability = unused_clocks(args, exact, settings["references"], observed)
    print("Unused settlement candidates", availability["original_slots_available"], availability["wide_slots_sampled"], flush=True)
    features = FRESH.score_features(legacy, wide)
    fitted, payoff_proof = frozen_payoff_fit(original)
    with threadpool_limits(limits=2):
        forecast = PAYOFF.predict_bands(fitted, features)
    forecast = forecast.assign(origin=forecast.cohort.map({FRESH.LEGACY: ORIGIN.ORIGINAL, FRESH.WIDE: ORIGIN.LIQUID}),
                               original_side=forecast.verdict, long_net=np.nan, short_net=np.nan)
    locked, coverage = seal(fixed_calibration(forecast, fit))
    orders = settlement.records(locked, FIELDS)
    report = {**settings, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "score_floor": TARGET,
              "prior_model": calibration_proof, "prior_payoff_fit": payoff_proof, "availability": availability,
              "coverage": coverage, "sealed_plan_sha256": proof_hash(orders), "sealed_orders": orders,
              "protocol": ("Verify both pre-2026 forecasts on previously published scores. Keep the old proposed contract at unused "
                           "original clocks and use the best calibrated score on separate liquid-universe clocks. Reserve the 55-point "
                           "admissions and a lower-scored diagnostic calendar before loading exact entry, exit or funding receipts. "
                           "Use one distinct four-hour holding window per clock with the original costs.")}
    write_json(OUT, report)
    print("Locked orders before pricing", coverage, flush=True)
    return report


def summarize(rows):
    fixed = rows.loc[rows.probability.ge(TARGET)]
    known = rows.loc[rows.net_pct.notna()]
    performance = AUDIT.quality(fixed)
    return {"above_55": performance, "below_55": AUDIT.quality(rows.loc[rows.probability.lt(TARGET)]),
            "selection_with_full_funding_robust": performance["unverified"] == 0 and frontier.robust_at_cost(fixed),
            "score_order": concordance(known, ("cohort", "market_regime", "verdict")),
            "original_direction_on_approved_clocks": AUDIT.quality(fixed.loc[fixed.original_side.notna()].assign(net_pct=lambda x: x.original_net_pct))}


def finish(report, path):
    plan = report["sealed_orders"]
    if proof_hash(plan) != report["sealed_plan_sha256"]:
        raise ValueError("Refusing to settle orders different from the sealed plan")
    rows = pd.DataFrame(plan, columns=FIELDS)
    rows = CALIBRATION.history.intervals(rows).assign(net_pct=np.nan)
    observed = pd.Timestamp(report["observed_at_kst"])
    paid, coverage = settlement.settle(rows, observed, path)
    records = settlement.records(paid, [*FIELDS, *settlement.CASHFLOW_FIELDS])
    if proof_hash([{key: row[key] for key in FIELDS} for row in records]) != report["sealed_plan_sha256"]:
        raise ValueError("The settled clock, contract, direction and original score must match the seal")
    results = {"combined": summarize(paid), "regimes": {s: summarize(paid.loc[paid.market_regime.eq(s)]) for s in CALIBRATION.STATES},
               "separate_routes": {route: {s: summarize(paid.loc[paid.cohort.eq(route) & paid.market_regime.eq(s)]) for s in CALIBRATION.STATES}
                                   for route in (FRESH.LEGACY, FRESH.WIDE)}}
    state = "settled" if paid.net_pct.notna().all() else "incomplete_funding_or_price"
    write_json(OUT, {**report, "status": state, "funding_coverage": coverage, "results": results, "settled_orders": records})
    print(state, coverage["exact_funding"], "of", len(paid), flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--new-receipts", type=Path, required=True)
    options = parser.parse_args()
    saved = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(options)
    finish(saved, options.new_receipts)
