"""Validate the frozen Binance scores on a separate archive of 2026 extremes."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_2025_label_training as training
import score_entry_binance_candle_funded_unrecorded_direction as archive
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


SCORE, STUDY, REPLAY = training.SCORE, training.STUDY, training.REPLAY
OUT = SCORE.OUT.with_stem("score_entry_binance_candle_funded_2026_extreme_scores")
STATES, WINDOW = archive.prior.STATES, archive.prior.WINDOW
SIDES = {"surge": "LONG", "crash": "SHORT"}


def outside_windows(rows, windows):
    return archive.TOP.balanced.without_overlap(rows, archive.prior.EXCLUSION.merge_windows(windows[WINDOW]))


def recent_validation(settings, sources, revision):
    raw = training.earlier.OUT.read_bytes()
    used = json.loads(raw)
    if (used["status"] != "settled" or used["expanded_revision"] != revision
            or any(used[key] != settings[key] for key in ("revision", *SCORE.COSTS))
            or any(used["sources"][key] != value for key, value in sources.items())):
        raise ValueError("Exclude the exact validation clocks for the same score models and costs")
    cases = {scope: modes[training.earlier.MODE]["sealed_decisions"] for scope, modes in used["by_scope"].items()}
    signals = pd.to_datetime([row["signal_at"] for decisions in cases.values() for row in decisions], format="ISO8601")
    fills = signals + STUDY.ROTATION.ENTRY
    if not signals.is_unique or not (signals >= REPLAY.BEFORE_2026).all():
        raise ValueError("The prior validation must provide distinct 2026 signal clocks")
    return pd.DataFrame({"timestamp": fills, "complete_at": fills + STUDY.ROTATION.HOLD}), sha256(raw).hexdigest()


def available_hours(exact, used, now):
    market = STUDY.PAYOFF.funded.market_history(now).market_state.loc[REPLAY.BEFORE_2026:]
    clocks = market.loc[market.isin(STATES)].rename("market_regime").rename_axis("signal_at").reset_index()
    clocks["timestamp"] = clocks.signal_at + STUDY.ROTATION.ENTRY
    clocks["complete_at"] = clocks.timestamp + STUDY.ROTATION.HOLD
    clocks = clocks.loc[(clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(now)]
    blocked, _ = archive.exclusions(exact, now, output=OUT)
    entirely_new = outside_windows(clocks, pd.concat([blocked, used], ignore_index=True))
    return {name: rows.market_regime.value_counts().reindex(STATES, fill_value=0).to_dict()
            for name, rows in (("eligible_hours", clocks), ("outside_exact_and_recent_validation", outside_windows(clocks, pd.concat([exact, used]))),
                               ("outside_all_recorded_windows", entirely_new))}


def exact_extremes(exact, used, registered, now):
    closed = (exact.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(now)
    candidates = exact.loc[exact.signal_at.ge(REPLAY.BEFORE_2026) & exact.market_regime.isin(STATES) & closed]
    chosen = outside_windows(candidates, used).assign(ticker=lambda rows: rows.contract).sort_values("timestamp")
    if chosen.empty or not chosen.signal_at.is_unique or chosen.timestamp.shift(-1).lt(chosen.complete_at).any():
        raise ValueError("The added funded extremes must have disjoint clocks and four-hour positions")
    features = STUDY.FRESH.score_features(chosen, chosen.iloc[:0], since=REPLAY.BEFORE_2026)
    keys = ["signal_at", "contract", "timestamp", "complete_at", "market_regime", "long_net", "short_net"]
    if not chosen[keys].sort_values("signal_at", ignore_index=True).equals(features[keys].sort_values("signal_at", ignore_index=True)):
        raise ValueError("Every added funded position must preserve the contract, clock, regime and both exact cashflows")
    with threadpool_limits(limits=1):
        original = STUDY.fixed_calibration(STUDY.PAYOFF.predict_bands(registered["payoff"], features), registered["calibration"])
    return original.sort_values("timestamp"), candidates.market_regime.value_counts().reindex(STATES, fill_value=0).to_dict()


def comparison(original, rated):
    chosen = rated.loc[rated.probability.ge(TARGET)]
    result = REPLAY.assess(original, rated, chosen)
    result["passes_absolute_55_profit_and_ordering"] = bool(STUDY.frontier.robust_at_cost(chosen) and result["score_order"]["ordering_supported"])
    return result


def summarize(rows, forecasts):
    directions = {side: STUDY.AUDIT.quality(rows.assign(verdict=side, net_pct=rows[payout]))["verified"]
                  for side, payout in (("LONG", "long_net"), ("SHORT", "short_net"))}
    return {"funded_positions": len(rows), "origins": rows.origin.value_counts().to_dict(),
            "all_clocks_forced_direction": directions,
            "fixed": {name: comparison(rows, rated.loc[rows.index]) for name, rated in forecasts.items()}}


def run():
    settings, sources, _, original, pool = SCORE.study_data()
    early, _, _, timing = SCORE.chronological_sets(original, pool)
    _, registered, _ = SCORE.expansion.TOP.pairs.inputs(SCORE.expansion.TOP.pairs.paper.PLAN)
    locked = training.paper.load(registered["metadata"])
    if locked is None or locked["metadata"]["expanded_training_sha256"] != sources["expanded_training_sha256"]:
        raise ValueError("Use the registered pre-2026 paid-label model")
    revision = locked["metadata"]["revision"]
    used, used_sha = recent_validation(settings, sources, revision)
    exact, costs, references = archive.prior.depth.joint.read_tapes()
    if any(settings[key] != costs[key] for key in SCORE.COSTS if key != "score_floor"):
        raise ValueError("Use the identical funded minute timing and costs on the additional archive")
    now = kst_now()
    held, all_exact = exact_extremes(exact, used, registered, now)
    print("Separate funded extreme positions", held.market_regime.value_counts().to_dict(), flush=True)
    extra, receipt = training.additional_features(settings, sources, timing, early, pool)
    forecasts, fit = training.project(pool, extra, held, REPLAY.BEFORE_2026, locked_model=locked["model"])
    previous_raw = training.OUT.read_bytes()
    previous = json.loads(previous_raw)
    if (previous["expanded_revision"] != revision or previous["fit"]["before_2026"] != fit
            or previous["proposal_coverage"]["sha256"] != receipt["sha256"]):
        raise ValueError("The extra holdout must test all four previously frozen training recipes")

    by_state = {}
    for state in STATES:
        sample = held.loc[held.market_regime.eq(state)]
        halves = {"jan_jun": sample.loc[sample.signal_at.dt.month.le(6)], "jul_dec": sample.loc[sample.signal_at.dt.month.gt(6)]}
        results = summarize(sample, forecasts)
        results["half_years"] = {name: summarize(rows, forecasts) for name, rows in halves.items()}
        results["reference_market_direction"] = SIDES[state]
        results["passes_both_halves"] = [name for name, evidence in results["fixed"].items()
                                         if evidence["passes_score_win_and_profit"] and evidence["passes_absolute_55_profit_and_ordering"]
                                         and all(item["fixed"][name]["selected"]["verified"]["meets_55_and_positive_net_in_this_sample"]
                                                 for item in results["half_years"].values())]
        by_state[state] = results

    fields = ["signal_at", "contract", "market_regime", "origin", "long_net", "short_net", "probability", "verdict", "net_pct"]
    if not all(np.isfinite(rows[["long_net", "short_net", "probability", "net_pct"]]).all(axis=None) for rows in forecasts.values()):
        raise ValueError("All evaluated forecasts need both funded outcomes and one priced directional forecast")
    decisions = {name: STUDY.settlement.records(rows, fields) for name, rows in forecasts.items()}
    write_json(OUT, {**settings, "status": "settled", "observed_at_kst": now.isoformat(), "expanded_revision": revision,
                     "sources": {**sources, **references, "recent_validation_sha256": used_sha, "frozen_label_training_sha256": sha256(previous_raw).hexdigest()},
                     "fit": fit, "funded_archive_before_exclusions": all_exact, "calendar_availability": available_hours(exact, used, now),
                     "by_regime": by_state, "forecasts": decisions,
                     "protocol": "Choose every previously priced 2026 surge or crash position outside the 491 recent score-validation holds. "
                                 "Preserve contracts, archived acquisition sources and exact funded long and short cashflows. Score each with pre-2026 "
                                 "training only. This is an out-of-time transfer to older research records, with original proposals and technical setups. "
                                 "Compare fixed 55-point admissions and check both halves, recording an always-long and always-short reference at all clocks. "
                                 "Count completely unused extreme windows separately."})
    print("Frozen extreme scores passing both halves", {state: item["passes_both_halves"] for state, item in by_state.items()}, flush=True)


if __name__ == "__main__":
    run()
