"""Compare frozen four-hour scores on a separate December 2023 research calendar."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_funded_holdout_inventory as inventory
import score_entry_binance_candle_funded_volatility_score as volatility
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


STUDY, TOP = inventory.STUDY, inventory.TOP
ROTATION, AUDIT, DENSE = STUDY.ROTATION, STUDY.AUDIT, volatility.DENSE
STATES = inventory.archived.STATES
CLOCK = list(TOP.CLOCK)
DATES = tuple(pd.Timestamp(date) for date in ("2023-11-01", "2023-11-24", "2023-11-27", "2023-12-01", "2024-01-01"))
CUTS = (TARGET, .60, .65)
FIELDS = [*CLOCK, "cohort", "contract", "ticker", "original_side", "original_probability", "verdict", "probability",
          "p_long", "p_short", "signed_strength"]
OUT = inventory.RESULTS / "verification/binance_december_2023_four_hour_replay.json"
RECEIPTS = inventory.RESULTS / ".cache/binance_december_2023_four_hour_replay_receipts.json"


def known_windows(now):
    known, references, _ = inventory.occupied(now)
    # These historical reports retain aggregate results, while their original candidate generator still runs.
    calendars = []
    for variant in ("include_overlapping_pairs", "include_short_trigger_pairs", "include_single_origins"):
        offered, _ = historical.candidates_2023(**{variant: True})
        calendars.append(offered.loc[offered.timestamp.dt.year.eq(2023), inventory.WINDOW])
    old = pd.concat(calendars, ignore_index=True).drop_duplicates()
    # Keep the earlier close and the delayed entry variants out of the new calendar.
    old["timestamp"] -= ROTATION.ENTRY
    old["complete_at"] += ROTATION.ENTRY
    blocked = inventory.PRIOR.EXCLUSION.merge_windows(pd.concat([known, old], ignore_index=True))
    return blocked, {"reconstructed_candidate_windows": len(old), "sources": references}


def calendar(market, blocked):
    boundary, end = DATES[-2:]
    clocks = market.market_state.dropna().loc[boundary:end].rename("market_regime").rename_axis("signal_at").reset_index()
    clocks = clocks.assign(timestamp=clocks.signal_at + ROTATION.ENTRY, block_start=boundary)
    clocks["complete_at"] = clocks.timestamp + ROTATION.HOLD
    eligible = clocks.loc[clocks.complete_at.add(AUDIT.SETTLEMENT_LAG).lt(end)]
    outside = TOP.balanced.without_overlap(eligible, blocked)
    reserved = AUDIT.BOOK(outside.assign(probability=0., ticker=""))[CLOCK].sort_values("timestamp")
    counts = {label: frame.market_regime.value_counts().reindex(STATES, fill_value=0).to_dict()
              for label, frame in (("available_market", eligible), ("outside_known_activity", outside), ("reserved", reserved))}
    return reserved, counts


def forecast(training, calibration, offers):
    scored, counts = volatility.fit_and_score(training, calibration, offers)
    baseline = scored["pooled_residuals"]
    picked = baseline.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
    picked = picked.drop_duplicates("signal_at")
    trial = scored["regime_residuals"].loc[picked.index].assign(original_side=picked.verdict, original_probability=picked.probability)
    return trial.sort_values("timestamp"), counts


def prior_cuts(rows):
    cuts = {}
    for state in STATES:
        sample = rows.loc[rows.market_regime.eq(state)]
        choices = []
        for cut in CUTS:
            selected = sample.loc[sample.probability.ge(cut)]
            result = AUDIT.quality(selected)
            if len(selected) >= MIN_CALIBRATION and AUDIT.qualifies(result):
                choices.append((result["verified"]["sum_net_pct"], len(selected), cut))
        cuts[state] = max(choices)[2] if choices else None
    return cuts


def prepare():
    now = pd.Timestamp(kst_now())
    start, residual_start, selection_start, boundary, end = DATES
    blocked, provenance = known_windows(now)
    market = volatility.payoff.funded.market_history(end, start=start)
    held, counts = calendar(market, blocked)
    reserved = STUDY.settlement.records(held, CLOCK)
    excluded = STUDY.settlement.records(blocked, inventory.WINDOW)
    report = {"status": "sealed_before_pricing", "observed_at_kst": now.isoformat(), "coverage": counts,
              "excluded": excluded, "exclusion_sha256": STUDY.proof_hash(excluded), "exclusion_sources": provenance,
              "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
              "hold_minutes": int(ROTATION.HOLD.total_seconds() / 60), "entry_delay_minutes": int(ROTATION.ENTRY.total_seconds() / 60),
              "model_source_sha256": sha256(Path(volatility.__file__).read_bytes()).hexdigest(),
              "test_boundary_kst": boundary.isoformat(), "research_scope": "Chronological historical replay. Prior December 2023 research exists. "
              "The known local action records and reconstructed candidate windows are excluded. This is not prospective evidence."}
    print("December availability after reconstructing earlier calendars:", counts, flush=True)
    if held.empty:
        write_json(OUT, {**report, "status": "no_separate_clocks"})
        return None

    # The BTC rows provide the calendar to the existing training helper. Only November proxy labels are returned.
    hourly, _ = DENSE.closed_features(held.assign(contract="BTCUSDT"), label_from=start, label_before=boundary)
    hourly = volatility.add_context(hourly, market).dropna(subset=["market_state", *volatility.FEATURES])
    paid_at = hourly.complete_at + AUDIT.SETTLEMENT_LAG
    train = hourly.loc[paid_at.lt(residual_start)]
    residual = hourly.loc[hourly.signal_at.ge(residual_start) & paid_at.lt(selection_start)]
    tune = hourly.loc[hourly.signal_at.ge(selection_start) & paid_at.lt(boundary)].assign(
        market_regime=lambda rows: rows.market_state, verdict=None, long_net=lambda rows: rows.proxy_long_net,
        short_net=lambda rows: rows.proxy_short_net)
    offered = STUDY.FRESH.score_features(pd.DataFrame(), held, since=boundary)
    offered = volatility.add_context(offered, market).assign(long_net=np.nan, short_net=np.nan)
    with threadpool_limits(limits=2):
        previous, _ = forecast(train, residual, tune)
        orders, residual_counts = forecast(train, residual, offered)
    cuts = prior_cuts(previous)
    plan = {"reserved_clocks": reserved, "orders": STUDY.settlement.records(orders, FIELDS), "adaptive_proxy_cuts": cuts}
    calibration = {label: {"rows": len(frame), "clocks": frame.signal_at.nunique(),
                           "latest_close_kst": frame.complete_at.max().isoformat()}
                   for label, frame in (("fit", train), ("residual", residual), ("threshold_selection", previous))}
    sealed = {**report, "sealed_plan": plan, "seal_sha256": STUDY.proof_hash(plan),
              "prior_hourly_price_only_training": calibration, "residual_clocks_by_regime": residual_counts,
              "contracts_scored": offered.contract.nunique(), "fixed_cut": TARGET}
    write_json(OUT, sealed)
    print("Sealed orders", len(orders), "prior cut decisions", cuts, flush=True)
    return sealed


def metrics(rows):
    return {"all": AUDIT.quality(rows), "score_order": score_win_order(rows, "probability", ("market_regime", "verdict")),
            "by_regime": {state: AUDIT.quality(rows.loc[rows.market_regime.eq(state)]) for state in STATES}}


def comparison(rows):
    current = rows.dropna(subset=["net_pct", "original_net_pct"])
    change = current.net_pct - current.original_net_pct
    return {"equal_count": len(current), "net_delta_pct_points": float(change.sum()),
            "losses_reduced": int(current.original_net_pct.lt(0).sum() - current.net_pct.lt(0).sum()),
            "different_directions": int(current.verdict.ne(current.original_side).sum())}


def direction_readback(report):
    plan = report["sealed_plan"]
    if STUDY.proof_hash(plan) != report["seal_sha256"]:
        raise ValueError("Use the original direction forecasts for the historical readback")
    settled = report["settled_orders"]
    if [{field: row[field] for field in FIELDS} for row in settled] != plan["orders"]:
        raise ValueError("The funded direction readback must match every sealed action")
    rows = pd.DataFrame(settled, columns=[*FIELDS, *STUDY.settlement.CASHFLOW_FIELDS])
    score_long = rows.verdict.eq("LONG")
    strength_long = rows.signed_strength.ge(0.)
    raw_payoff = rows.long_net_pct.where(score_long, rows.short_net_pct)
    if not np.allclose(rows.net_pct.astype(float), raw_payoff.astype(float), equal_nan=True, rtol=0., atol=1.e-10):
        raise ValueError("The selected and paired receipts disagree on the selected action's cashflow")
    opposed = rows.loc[score_long.ne(strength_long)]
    switched = opposed.assign(verdict=np.where(strength_long.loc[opposed.index], "LONG", "SHORT"),
                              probability=opposed.p_long.where(strength_long, opposed.p_short),
                              net_pct=opposed.long_net_pct.where(strength_long, opposed.short_net_pct),
                              original_side=opposed.verdict, original_net_pct=opposed.net_pct)
    return {"status": "post_settlement_diagnostic", "signed_strength": "unadjusted standardized return estimate",
            "selected_score_with_agreement": metrics(rows.loc[score_long.eq(strength_long)]),
            "selected_score_disagreements": metrics(opposed), "strength_direction_on_identical_disagreements": metrics(switched),
            "same_count_disagreements": comparison(switched),
            "strength_direction_meets_55_on_disagreements": int(switched.probability.ge(TARGET).sum())}


def settle(report):
    plan, excluded = report["sealed_plan"], report["excluded"]
    if STUDY.proof_hash(plan) != report["seal_sha256"] or STUDY.proof_hash(excluded) != report["exclusion_sha256"]:
        raise ValueError("The reservations, forecasts and prior cuts must match the pre-price seal")
    dates = STUDY.CALIBRATION.history.intervals
    rows = dates(pd.DataFrame(plan["orders"], columns=FIELDS)).sort_values("timestamp")
    clocks = dates(pd.DataFrame(plan["reserved_clocks"], columns=CLOCK)).sort_values("timestamp")
    blocked = pd.DataFrame(excluded, columns=inventory.WINDOW).apply(pd.to_datetime, format="ISO8601")
    if (not rows.signal_at.is_unique or not pd.MultiIndex.from_frame(rows[CLOCK]).isin(pd.MultiIndex.from_frame(clocks[CLOCK])).all()
            or clocks.timestamp.shift(-1).lt(clocks.complete_at).any() or len(TOP.balanced.without_overlap(clocks, blocked)) != len(clocks)):
        raise ValueError("Sealed clocks cannot overlap earlier research or another reserved trade")
    paid, coverage = STUDY.settlement.settle(rows.assign(net_pct=np.nan), pd.Timestamp(report["observed_at_kst"]), RECEIPTS)
    original = paid.assign(verdict=paid.original_side, probability=paid.original_probability, net_pct=paid.original_net_pct)
    fixed = paid.probability.ge(TARGET)
    adaptive = paid.probability.ge(paid.market_regime.map(plan["adaptive_proxy_cuts"]).astype(float))
    result = {"pooled_on_all_identical_candidates": metrics(original), "regime_on_all_identical_candidates": metrics(paid),
              "same_count_all": comparison(paid), "regime_fixed_55": metrics(paid.loc[fixed]),
              "pooled_on_regime_fixed_55_clocks": metrics(original.loc[fixed]), "same_count_fixed_55": comparison(paid.loc[fixed]),
              "pooled_own_fixed_55": metrics(original.loc[original.probability.ge(TARGET)]),
              "regime_prior_adaptive": metrics(paid.loc[adaptive]), "same_count_prior_adaptive": comparison(paid.loc[adaptive]),
              "score_side_conflicts": int((paid.verdict.eq("LONG") != paid.signed_strength.ge(0)).sum()),
              "cannot_certify_across_months": True}
    updated = {**report, "status": "funded_historical_replay", "coverage_exact": coverage, "results": result,
               "settled_orders": STUDY.settlement.records(paid, [*FIELDS, *STUDY.settlement.CASHFLOW_FIELDS])}
    updated["direction_readback"] = direction_readback(updated)
    write_json(OUT, updated)
    print("Exact verification", coverage["exact_funding"], "/", len(rows), "fixed 55", result["regime_fixed_55"]["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Stop after saving the pre-price seal")
    args = parser.parse_args()
    existing = json.loads(OUT.read_bytes()) if OUT.is_file() else None
    sealed = existing if existing is not None else prepare()
    if sealed is not None and sealed["status"] == "sealed_before_pricing" and not args.prepare_only:
        settle(sealed)
    elif sealed is not None and sealed["status"] == "funded_historical_replay" and "direction_readback" not in sealed:
        write_json(OUT, {**sealed, "direction_readback": direction_readback(sealed)})
