"""Test whether earlier score readings distinguish two same-direction Binance candidates."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_same_side_win_uplift_replay as pairs
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, observed_target
from simulation_review import write_json


BASE, CROSS, REF, STUDY = pairs.BASE, pairs.CROSS, pairs.REF, pairs.STUDY
REVIEW, SEVERITY = pairs.ARCHIVE, pairs.severity
OUTPUT = pairs.OUT.with_stem("score_entry_binance_candle_pair_score_history")
CACHE = OUTPUT.parent / ".cache/binance_pair_score_history.json"
HOURS = (1, 4)
SLOTS = ["signal_at", "verdict"]
METHODS = ("current_score", "prior_score_readings")
ARMS = ("raw_leader", *METHODS)
FORECAST_FIELDS = ["probability", "price_up_probability", "price_down_probability"]
STRENGTH_FIELDS = [f"price_strength_{hour}h_ago" for hour in HOURS]


def forecasts_at_clocks(book, sources):
    try:
        cached = json.loads(CACHE.read_bytes())
        if (cached["sources"] == sources and cached["lag_hours"] == list(HOURS)
                and STUDY.proof_hash(cached["scores"]) == cached["scores_sha256"]):
            scores = pd.DataFrame(cached["scores"])
            return scores.assign(signal_at=pd.to_datetime(scores.signal_at, format="ISO8601"),
                                 reading_at=pd.to_datetime(scores.reading_at, format="ISO8601"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    parent = pairs.rank.registration.load()
    if parent["metadata"]["revision"] != sources["parent_revision"]:
        raise ValueError("Historical score readings must use the original cross-section model")
    clock_fields = ["signal_at", "timestamp", "complete_at", "block_start", "market_regime"]
    market = STUDY.PAYOFF.funded.market_history(kst_now(), start=CROSS.START)
    clocks = book[clock_fields].drop_duplicates()
    clock_times = pd.DatetimeIndex(clocks.signal_at)
    readings = clock_times
    for hours in HOURS:
        readings = readings.union(clock_times - pd.Timedelta(hours=hours))
    signals = readings[readings >= CROSS.VALIDATION].sort_values().to_frame(index=False, name="signal_at")
    signals = signals.assign(timestamp=signals.signal_at + STUDY.ROTATION.ENTRY,
        complete_at=signals.signal_at + STUDY.ROTATION.ENTRY + STUDY.ROTATION.HOLD,
        block_start=signals.signal_at.dt.to_period("M").dt.start_time)
    signals = signals.join(market.market_state.rename("market_regime"), on="signal_at").dropna(subset=["market_regime"])
    features = STUDY.FRESH.score_features(signals.iloc[:0].assign(contract=""), signals, since=signals.signal_at.min(),
                                          supplemental=CROSS.measurements)
    shaped = CROSS.design(features, market)
    with threadpool_limits(limits=2):
        scored = CROSS.rate_candidates(parent["raw_models"], shaped)
    requests = pd.concat([book.assign(reading_at=book.signal_at - pd.Timedelta(hours=hours), lag_hours=hours)
                          for hours in (0, *HOURS)], ignore_index=True)
    ratings = scored.rename(columns={"signal_at": "reading_at"})
    packed = requests[["signal_at", "reading_at", "contract", "lag_hours"]].merge(
        ratings[["reading_at", "contract", "market_regime", *FORECAST_FIELDS]], on=["reading_at", "contract"],
        how="left", validate="many_to_one").sort_values([*REF.KEYS, "lag_hours"])
    dated = packed.assign(reading_at=packed.reading_at.map(pd.Timestamp.isoformat))
    records = CROSS.RECORD(dated, list(dated.columns))
    write_json(CACHE, {"sources": sources, "lag_hours": list(HOURS), "scores": records, "scores_sha256": STUDY.proof_hash(records)})
    return packed


def attach_history(arms, sources):
    book = pd.concat(arms.values(), ignore_index=True).drop_duplicates(REF.KEYS).sort_values(REF.KEYS)
    scores = forecasts_at_clocks(book, sources)
    current = scores.loc[scores.lag_hours.eq(0)].reset_index(drop=True)
    if (not current[[*REF.KEYS, "market_regime"]].equals(book[[*REF.KEYS, "market_regime"]].reset_index(drop=True))
            or not np.allclose(current[FORECAST_FIELDS], book[FORECAST_FIELDS], rtol=0., atol=1.e-10)
            or not scores.reading_at.eq(scores.signal_at - pd.to_timedelta(scores.lag_hours, unit="h")).all()):
        raise ValueError("The score history must reproduce every archived nomination and use only closed prior readings")
    changes = scores.assign(margin=scores.price_up_probability - scores.price_down_probability)
    lagged = changes.pivot(index=REF.KEYS, columns="lag_hours", values="margin")[list(HOURS)].set_axis(STRENGTH_FIELDS, axis=1)
    joined = []
    for arm in arms.values():
        rates = arm.join(lagged, on=REF.KEYS, validate="one_to_one")
        direction = np.where(rates.verdict.eq("LONG"), 1., -1.)
        signed = rates[STRENGTH_FIELDS].mul(direction, axis=0)
        joined.append(rates.assign(**signed))
    leader, rival = joined
    ready = leader[STRENGTH_FIELDS].notna().all(axis=1) & rival[STRENGTH_FIELDS].notna().all(axis=1)
    coverage = {name: {"slots": len(rows), "with_both_histories": int(ready.loc[rows.index].sum())}
                for name, rows in leader.groupby("cohort")}
    return leader.loc[ready], rival.loc[ready], coverage


def design(rows, include_history):
    current = BASE.design(rows, True)
    if not include_history:
        return current
    strength = (rows.price_up_probability - rows.price_down_probability).abs()
    near, distant = (rows[key] for key in STRENGTH_FIELDS)
    return np.column_stack([current, np.tanh((strength - near) / .15), np.tanh((near - distant) / .15)])


def fit(past, method):
    known = past.drop_duplicates([*REF.KEYS, "verdict"])
    correct = known.loc[known.direction_hit]
    include = method == METHODS[1]
    return (BASE.regularized_adjustment(known, known.direction_hit, "original_direction", include, design_matrix=design),
            BASE.regularized_adjustment(correct, correct.net_pct.gt(0.), "original_hurdle", include, design_matrix=design))


def score(rows, fitted, method):
    X = design(rows, method == METHODS[1])
    direction = expit(logit(rows.original_direction.clip(1.e-4, 1. - 1.e-4)) + X @ fitted[0])
    cost = expit(logit(rows.original_hurdle.clip(1.e-4, 1. - 1.e-4)) + X @ fitted[1])
    return rows.assign(direction_probability=direction, probability=(direction * cost).where(direction.ge(.5), 0.))


def rank(leader, rival, models):
    if not leader[SLOTS].equals(rival[SLOTS]):
        raise ValueError("A replacement must share the original clock and direction")
    choices = {ARMS[0]: leader}
    for name, model in models.items():
        first, second = (score(rows, model, name) for rows in (leader, rival))
        pick = second.probability.gt(first.probability) & second.contract.ne(first.contract)
        choices[name] = pd.concat([first.loc[~pick], second.loc[pick]]).sort_index()
    return choices


def walk(leader, rival):
    paid_at = leader.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    earlier = paid_at.lt(REF.START)
    later = leader.signal_at.ge(REF.START)
    settled = []
    scored = []
    for boundary, held in [*leader.loc[earlier].groupby("block_start", sort=True), (REF.START, leader.loc[later])]:
        known = paid_at.lt(boundary)
        if int(known.sum()) < 3 * MIN_CALIBRATION:
            continue
        model = {name: fit(pd.concat([leader.loc[known], rival.loc[known]], ignore_index=True), name) for name in METHODS}
        scored.append(rank(held, rival.loc[held.index], model))
        settled.append({"fit_before_kst": boundary.isoformat(), "last_receipt_kst": paid_at.loc[known].max().isoformat(),
                        "training_slots": int(known.sum()), "scored_slots": len(held)})
    if len(scored) < 2 or settled[-1]["fit_before_kst"] != REF.START.isoformat():
        raise ValueError("Use prior out-of-time score readings and freeze the final fits before 2026")
    return {name: pd.concat([piece[name] for piece in scored]).sort_index() for name in ARMS}, settled


def same_clocks(fixed, trial, anchors):
    left, right = fixed.loc[anchors], trial.loc[anchors]
    result = SEVERITY.robust_comparison(left, right)
    fixed_hits, trial_hits = (int(rows.direction_hit.sum()) for rows in (left, right))
    return {**result, "swaps": int(left.contract.ne(right.contract).sum()),
            "fixed_price_hits": fixed_hits, "trial_price_hits": trial_hits,
            "passes": result["passes"] and trial_hits >= fixed_hits}


def compare(fixed, trial, raw):
    if not fixed[SLOTS].equals(trial[SLOTS]) or not raw[SLOTS].equals(trial[SLOTS]):
        raise ValueError("All models must rank candidates on exactly the same original decision slots")
    matching_first, matching_second = SEVERITY.matched_entries(fixed, trial, strata=SEVERITY.GROUPS)
    comparable = SEVERITY.robust_comparison(matching_first, matching_second)
    signed_hits = {"fixed": int(matching_first.direction_hit.sum()), "trial": int(matching_second.direction_hit.sum())}
    at_floor = SEVERITY.entries(trial)
    return {"available_slots": len(raw), "different_contracts": int(trial.contract.ne(fixed.contract).sum()),
            "all_raw_clocks": same_clocks(fixed, trial, SEVERITY.entries(raw, cut=0.).index),
            "fixed_raw_entry_clocks": same_clocks(fixed, trial, SEVERITY.entries(raw).index),
            "at_55": observed_target(at_floor.net_pct), "price_hits_at_55": int(at_floor.direction_hit.sum()),
            "same_count_at_55": {**comparable, "direction_hits": signed_hits,
                "passes": comparable["passes"] and signed_hits["trial"] >= signed_hits["fixed"]}}


def confirm_current_score(leader, rival, all_pair_slots, terms):
    """Confirm the unchanged 55-point cut away from every paired hold window."""
    book, known_terms, _ = SEVERITY.source_rows()
    if any(value != known_terms[key] for key, value in terms.items()):
        raise ValueError("Additional nominations must use the original trading costs and four-hour price convention")
    candidates = book.loc[book.signal_at.ge(REF.START)].copy()
    windows = all_pair_slots[REF.WINDOW].drop_duplicates().sort_values("timestamp")
    unseen = REF.TOP.balanced.without_overlap(candidates, windows).reset_index(drop=True)
    if unseen.empty or len(unseen) != len(REF.TOP.balanced.without_overlap(unseen, windows)):
        raise ValueError("Confirm on priced windows that never overlap the candidate ranking comparison")
    earlier = (leader.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START)
    with threadpool_limits(limits=2):
        model = fit(pd.concat([leader.loc[earlier], rival.loc[earlier]], ignore_index=True), METHODS[0])
        estimates = score(unseen, model, METHODS[0])
    scopes = {"all": unseen, **{f"{state}/{side}": unseen.loc[unseen.market_regime.eq(state) & unseen.verdict.eq(side)]
                               for state in pairs.rank.REGIMES for side in CROSS.SIDES}}
    results = {}
    for context, original in scopes.items():
        calibrated = estimates.loc[original.index]
        at_55 = SEVERITY.entries(calibrated)
        before, after = SEVERITY.matched_entries(original, calibrated, strata=SEVERITY.GROUPS)
        results[context] = {"available_slots": len(original), "raw_at_55": observed_target(SEVERITY.entries(original).net_pct),
                            "at_55": observed_target(at_55.net_pct), "price_hits_at_55": int(at_55.direction_hit.sum()),
                            "same_count_at_55": SEVERITY.robust_comparison(before, after)}
    return {"unchanged_cut": TARGET, "focus_context": "range/SHORT", "candidate_swapping_tested": False,
            "calendar_counts": unseen.cohort.value_counts().to_dict(), "removed_overlapping_slots": len(candidates) - len(unseen),
            "source_sha256": sha256(REVIEW.OUT.read_bytes()).hexdigest(), "outcomes": results}


def main():
    arms, terms, _, sources = pairs.booked_pairs()
    leader, rival, coverage = attach_history(arms, sources)
    with threadpool_limits(limits=2):
        history, training = walk(leader, rival)
    held = history[ARMS[0]].loc[lambda rows: rows.signal_at.ge(REF.START)]
    scopes = {"all": held, **dict(tuple(held.groupby("cohort")))}
    scopes.update({f"{state}/{side}": held.loc[held.market_regime.eq(state) & held.verdict.eq(side)]
                   for state in pairs.rank.REGIMES for side in CROSS.SIDES})
    comparisons = {context: {method: compare(history[control].loc[tab.index], history[method].loc[tab.index], tab)
                   for control, method in ((ARMS[0], METHODS[0]), (METHODS[0], METHODS[1]))} for context, tab in scopes.items()}
    prior = {name: frame.assign(cohort=frame.cohort.where(frame.signal_at.lt(REF.START), "held_2026"))
             for name, frame in history.items()}
    frames = pairs.adaptive_frames(prior[ARMS[0]], {name: prior[name] for name in METHODS})
    proof = {"coverage": coverage, "training": training, "held_out": comparisons,
             "adaptive_six_hours": REVIEW.observe(frames, "held_2026", cross_calendar=False),
             "extra_clock_confirmation": confirm_current_score(leader, rival, arms[pairs.ARMS[0]], terms)}
    write_json(OUTPUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": sources, "lag_hours": list(HOURS), "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
        "scope": "Compare the already priced pair of same-direction candidates using closed forecasts at the signal and one and four "
                 "hours before it. Preserve the same model vintage, four-hour entry and exit, fees, slippage and funding. Fit separate physical "
                 "direction and conditional cost clearance, then rank with the product. Evaluate the original clocks and the same trade counts "
                 "by month, state and side, and replay six-hour admissions using only settled past data. Confirm the current-only calibration on "
                 "additional nonoverlapping, already priced 2026 nominations without changing their contracts. The range short focus follows "
                 "the pooled pair comparison; the score cut and 2025 fit are unchanged."})
    print("Coverage", coverage, flush=True)
    for name, row in comparisons["all"].items():
        same = row["all_raw_clocks"]
        print(name, {key: same[key] for key in ("swaps", "fixed_price_hits", "trial_price_hits", "net_delta_pct_points", "losses_avoided")},
              "at 55", row["at_55"], flush=True)


if __name__ == "__main__":
    main()
