"""Compare same-contract directions in 2025 extremes with both models fit before 2025."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_factorized_score as source
import score_entry_binance_candle_funded_unrecorded_direction as replay
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


PRIOR, STUDY, TOP = replay.prior, replay.STUDY, replay.TOP
OUT = PRIOR.OUT.with_stem("score_entry_binance_candle_funded_extreme_direction_replay")
KEYS = ["signal_at", "contract"]
HEADS = ["p_calibrated_long", "p_calibrated_short"]
PROPOSALS, LIQUID = "recorded_proposals", "separate_liquid_archive"


def earlier_calendars(exact, costs):
    raw = PRIOR.OUT.read_bytes()
    older = json.loads(raw)
    if older["status"] != "settled" or any(costs[key] != older[key] for key in TOP.pairs.TIMINGS):
        raise ValueError("Use both settled extreme calendars with the original modeled costs")
    if STUDY.proof_hash([{field: row[field] for field in STUDY.FIELDS} for row in older["settled_orders"]]) != older["sealed_plan_sha256"]:
        raise ValueError("The independent extreme archive changed after its quote manifest")
    extra = STUDY.CALIBRATION.history.intervals(pd.DataFrame(older["settled_orders"]))
    extra = extra.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"}).assign(holdout=LIQUID)
    known = exact.loc[exact.origin.eq(STUDY.ORIGIN.ORIGINAL)].assign(holdout=PROPOSALS)
    cols = [*TOP.CLOCK, "contract", "cohort", "origin", "holdout", "verdict", *HEADS, "long_net", "short_net"]
    held = pd.concat([known[cols], extra[cols]], ignore_index=True)
    held = held.loc[held.market_regime.isin(PRIOR.STATES) & held.signal_at.ge(PRIOR.START) & held.complete_at.lt(PRIOR.END)]
    held = held.assign(ticker=held.contract).sort_values("timestamp", ignore_index=True)
    if (not held.signal_at.is_unique or held.timestamp.shift(-1).lt(held.complete_at).any()
            or not np.isfinite(held[[*HEADS, "long_net", "short_net"]]).all(axis=None) or set(held.holdout) != {PROPOSALS, LIQUID}):
        raise ValueError("Retain two distinct 2025 holdouts with exact outcomes in both directions")
    return held, older, sha256(raw).hexdigest()


def refit_parent(held, older):
    cols = [*TOP.CLOCK, "contract", "ticker", "cohort", "verdict", "origin", "holdout"]
    features = STUDY.FRESH.score_features(held[cols], held[cols].iloc[:0], since=PRIOR.START)
    feature_keys = pd.MultiIndex.from_frame(features[KEYS])
    if len(features) != len(held) or not feature_keys.is_unique or not pd.MultiIndex.from_frame(held[KEYS]).isin(feature_keys).all():
        raise ValueError("Every original extreme contract needs its closed-hour features")
    exact, earlier_crash, _, _, _ = PRIOR.PRIOR.read_previous()
    raw, fit = PRIOR.PRIOR.train_2025(exact, earlier_crash, features)
    if fit != older["fit"]["training"] or pd.Timestamp(fit["last_closed_kst"]) >= PRIOR.START:
        raise ValueError("The parent must reproduce the published pre-2025 training fit")
    origin_report = json.loads(STUDY.ORIGIN.OUT.read_bytes())
    calibration = next(entry for entry in origin_report["chronology"][STUDY.selection.INCUMBENT]["fit"]
                       if pd.Timestamp(entry["month_kst"]) == PRIOR.START)
    latest_exit = calibration["latest_prior_exit_kst"]
    if pd.Timestamp(calibration["trained_before_kst"]) != PRIOR.START or pd.Timestamp(latest_exit) >= PRIOR.START:
        raise ValueError("Calibrate the parent using only outcomes closed before 2025")
    out = STUDY.fixed_calibration(raw.assign(long_net=np.nan, short_net=np.nan), calibration)
    control = held.loc[held.holdout.eq(LIQUID)].set_index(KEYS)
    reproduction = out.set_index(KEYS).loc[control.index]
    if not reproduction.verdict.equals(control.verdict) or not np.allclose(reproduction[HEADS], control[HEADS], rtol=0., atol=1e-10):
        raise ValueError("The before-2025 parent must reproduce all independently recorded liquid forecasts")
    return out.drop(columns=["long_net", "short_net", "net_pct"]), {**fit, "latest_calibration_exit_kst": latest_exit,
                                                                   "reproduced_liquid_forecasts": len(control)}


def available_extreme_hours(exact):
    now = kst_now()
    blocked, references = replay.exclusions(exact, now, year=2025, output=OUT)
    regime = STUDY.PAYOFF.funded.market_history(now).market_state.dropna()
    available = regime.loc[regime.index.year == 2025].loc[lambda values: values.isin(PRIOR.STATES)]
    clocks = available.rename("market_regime").rename_axis("signal_at").reset_index()
    clocks["timestamp"] = clocks.signal_at + STUDY.ROTATION.ENTRY
    clocks["complete_at"] = clocks.timestamp + STUDY.ROTATION.HOLD
    fresh = TOP.balanced.without_overlap(clocks, blocked)
    count = {name: rows.market_regime.value_counts().reindex(PRIOR.STATES, fill_value=0).to_dict()
             for name, rows in (("all_hours", clocks), ("outside_recorded_action_windows", fresh))}
    return count, references


def evaluate(rows, observed):
    flipped = rows.loc[rows.verdict.ne(rows.original_side)]
    return {"known_clocks": len(rows), "original_at_55": STUDY.AUDIT.quality(
        rows.loc[rows.original_probability.ge(TARGET)].assign(net_pct=lambda frame: frame.original_net_pct)),
            "all_expanded_55": STUDY.AUDIT.quality(rows.loc[rows.probability.ge(TARGET)]),
            "disagreements": replay.assess(flipped, observed)}


def run():
    exact, costs, references = PRIOR.depth.joint.read_tapes()
    held, older, extreme_sha = earlier_calendars(exact, costs)
    remaining, exclusion_refs = available_extreme_hours(exact)
    parent, parent_fit = refit_parent(held, older)
    settings, label_refs, _, original, pool = source.study_data()
    if any(settings[key] != costs[key] for key in TOP.pairs.TIMINGS):
        raise ValueError("Both vintages must use the same fee, slippage, delay and horizon")
    past, _, _, receipt = source.chronological_sets(original, pool)
    candidates = parent.merge(held[[*KEYS, "long_net", "short_net"]], on=KEYS, validate="one_to_one")
    candidates = candidates.assign(original_side=candidates.verdict, original_probability=candidates.probability,
                                   original_net_pct=candidates.long_net.where(candidates.verdict.eq("LONG"), candidates.short_net))
    fitted = source.expansion.fit_label_model(past, "funded_label")
    with threadpool_limits(limits=1):
        expanded = source.AUDIT.revised(candidates, fitted.predict_proba(candidates[source.expansion.FEATURES]))
    observed = kst_now()
    result = {"all": evaluate(expanded, observed), "by_source": {name: evaluate(rows, observed) for name, rows in expanded.groupby("holdout")}}
    eligible = [state for state in PRIOR.STATES if all(result["by_source"][name]["disagreements"]["changed_direction_by_regime"][state]["passes_forward_validation"]
                                                    for name in (PROPOSALS, LIQUID))]
    archive = STUDY.settlement.records(expanded, [*replay.FIELDS, "holdout", "net_pct", "original_net_pct"])
    write_json(OUT, {**settings, "status": "settled", "observed_at_kst": observed.isoformat(), "cutoff_kst": PRIOR.START.isoformat(),
                     "inputs": {**references, **label_refs, "extreme_liquid_quotes_sha256": extreme_sha}, "exclusions": exclusion_refs,
                     "remaining_extreme_hours": remaining, "fit": {"parent": parent_fit, "expanded": receipt["fit_before_2025"]},
                     "results": result, "passes_both_sources_by_regime": eligible, "settled_positions": archive,
                     "protocol": "Refit both models using outcomes available before 2025. Preserve each archived contract, signal clock "
                                 "and exact long and short settlement with the original costs. Compare direction choices at the fixed "
                                 "55-point floor in the earlier proposal and separate liquid extreme calendars. Use local research "
                                 "records to count available unreserved extreme hours separately."})
    print("Earlier paid surge/crash clocks and passing regimes", len(held), held.market_regime.value_counts().to_dict(), eligible, flush=True)


if __name__ == "__main__":
    run()
