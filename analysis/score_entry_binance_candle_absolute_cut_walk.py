"""Replay six-hour raw-score cut reviews with separately measured equal-count outcomes."""

from hashlib import sha256
from itertools import product

import numpy as np
import pandas as pd

import score_entry_binance_candle_direction_confidence as confidence
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, TARGET, kst_now, observed_target
from simulation_review import write_json


ARCHIVE, REPLAY, STUDY = confidence.ARCHIVE, confidence.replay, confidence.STUDY
POLICY, REF = ARCHIVE.policy, confidence.REF
OUT = confidence.OUTPUT.with_stem("score_entry_binance_candle_absolute_cut_walk")
CUTS = (.525, TARGET, .575, .60)
MODES = ("await_independent_confirmation", "training_only_observer")
CONTEXTS = tuple(product(confidence.REGIMES, ("LONG", "SHORT")))


def pays(n, wins, net):
    return n > 0 and 100 * wins >= round(100 * TARGET) * n and net > 0.


def absolute_quality(months, net):
    n = len(net)
    if n < MIN_CALIBRATION:
        return None
    groups, keys = np.unique(months, return_inverse=True)
    if len(groups) < MIN_CONFIRMATION_MONTHS:
        return None
    win = net > 0.
    wins, total = int(win.sum()), float(net.sum())
    best = int(net.argmax())
    if not pays(n, wins, total) or not pays(n - 1, wins - int(win[best]), total - net[best]):
        return None
    counts = np.bincount(keys)
    monthly_wins = np.bincount(keys, weights=win)
    monthly_net = np.bincount(keys, weights=net)
    outside = n - counts
    wins_outside, net_outside = wins - monthly_wins, total - monthly_net
    if np.any(100 * wins_outside < round(100 * TARGET) * outside) or np.any(net_outside <= 0.):
        return None
    return {"n": n, "wins": wins, "aggregate_net_pct_points": total,
            "months": len(groups), "worst_mean_when_omitting_a_month": float(np.min(net_outside / outside))}


def choose(scores, months, net):
    choices = []
    for cut in CUTS:
        high = scores >= cut
        if evidence := absolute_quality(months[high], net[high]):
            choices.append({"cut": cut, **evidence})
    return max(choices, key=lambda row: (row["worst_mean_when_omitting_a_month"], row["n"], -row["cut"]), default=None)


def signal_reviews(signals):
    # A signal on a review boundary belongs to the earlier sealed review.
    return (signals - pd.Timedelta(nanoseconds=1)).dt.floor(ARCHIVE.CADENCE)


def replay_context(history, offered, mode):
    history = history.sort_values("signal_at")
    signal = history.signal_at.to_numpy()
    ready_at = history.ready_at.to_numpy()
    score, month, net = (history[key].to_numpy() for key in ("probability", "block_start", "net_pct"))
    groups = offered.groupby(signal_reviews(offered.signal_at)).groups
    first_signal = offered.signal_at.min()
    last_signal = offered.signal_at.max()
    review_times = pd.date_range(REF.START, last_signal, freq=ARCHIVE.CADENCE, inclusive="left")
    low = signal.searchsorted((review_times - POLICY.LOOKBACK).to_numpy(), side="left")
    high = ready_at.searchsorted(review_times.to_numpy(), side="left")
    current, selected_at, confirmed_at, status = None, None, None, "awaiting_training"
    actions, tape = [], []
    training_window = None
    for block, lower, upper in zip(review_times, low, high, strict=True):
        seal = block.to_datetime64()
        before = status
        old_cut = current["cut"] if current else None
        validation = {}
        if current is None or status in POLICY.FAILED_STATES or mode == MODES[1]:
            window = (lower, upper)
            if training_window != window or status in POLICY.FAILED_STATES:
                current = choose(score[lower:upper], month[lower:upper], net[lower:upper])
                training_window = window
            if current:
                if before != "training_only_eligible" or old_cut != current["cut"]:
                    selected_at = seal
                status = "awaiting_confirmation" if mode == MODES[0] else "training_only_eligible"
                confirmed_at = None
            else:
                status, selected_at = "awaiting_training", None
        elif status == "awaiting_confirmation":
            after = signal.searchsorted(selected_at, side="right")
            eligible = score[after:upper] >= current["cut"]
            values, selected_months = net[after:upper][eligible], month[after:upper][eligible]
            if len(values) >= MIN_CALIBRATION and len(np.unique(selected_months)) >= MIN_CONFIRMATION_MONTHS:
                forward = absolute_quality(selected_months, values)
                verified = pd.Series(values, dtype=float)
                months = pd.Series(selected_months, index=verified.index)
                validation["confirmation"] = {"funded": observed_target(verified), "without_best": observed_target(
                    verified.drop(verified.idxmax())), "omit_each_month": {pd.Timestamp(key).isoformat(): observed_target(
                    verified.loc[months.ne(key)]) for key in np.unique(selected_months)}}
                status = "confirmed" if forward else "confirmation_failed"
                if forward:
                    confirmed_at = seal
        elif status == "confirmed":
            after = signal.searchsorted(confirmed_at, side="right")
            recent = net[after:upper][score[after:upper] >= current["cut"]][-MIN_CALIBRATION:]
            if len(recent) == MIN_CALIBRATION and not pays(len(recent), int((recent > 0.).sum()), float(recent.sum())):
                status = "performance_failed"
                validation["recent_performance"] = observed_target(pd.Series(recent, dtype=float))
        cut = current["cut"] if current else None
        if not tape or status != before or cut != old_cut:
            tape.append({"review_at_kst": block.isoformat(), "status": status, "cut": cut,
                         "first_eval_signal_kst": first_signal.isoformat(),
                         "latest_available_receipt_kst": pd.Timestamp(ready_at[upper - 1]).isoformat() if upper else None,
                         "training": current, **validation})
        usable = status in ("confirmed", "training_only_eligible")
        if usable and block in groups:
            selected = offered.loc[groups[block]]
            actions.append(selected.loc[selected.probability.ge(cut)].assign(
                sealed_review_at=block, active_cut=cut,
                selected_at=pd.Timestamp(selected_at), confirmed_at=pd.Timestamp(confirmed_at) if confirmed_at is not None else pd.NaT))
    return pd.concat(actions) if actions else offered.iloc[:0], tape


def outcomes(rows):
    return {"paid": observed_target(rows.net_pct), "actual_price_hits": int(rows.direction_hit.sum()),
            "without_best": observed_target(rows.net_pct.drop(rows.net_pct.idxmax()) if len(rows) else rows.net_pct),
            "months": rows.block_start.nunique()}


def matches(reference, trial):
    strata = REPLAY.GROUPS
    counts = pd.concat([rows.groupby(strata).size() for rows in (reference, trial)], axis=1).fillna(0).min(axis=1)
    budgets = []
    for rows in (reference, trial):
        ordered = rows.sort_values(["signal_at", "contract"])
        budgets.append(ordered.loc[ordered.groupby(strata).cumcount().lt(ordered.join(counts.rename("n"), on=strata).n)])
    return REPLAY.robust_comparison(*budgets)


def run_replays(book, offered, mode, *, exclude=None):
    earlier = book.loc[book.cohort.ne(exclude)] if exclude else book
    actions, events = [], {}
    histories = earlier.groupby(["market_regime", "verdict"])
    evaluation = offered.groupby(["market_regime", "verdict"])
    for (regime, side), tests in evaluation:
        key = (regime, side)
        past = histories.get_group(key) if key in histories.groups else earlier.iloc[:0]
        selected, tape = replay_context(past, tests, mode)
        events[f"{regime}/{side}"] = tape
        actions.append(selected)
    tentative = pd.concat(actions).sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
    selected = tentative.drop_duplicates("signal_at")
    fixed = REPLAY.entries(offered)
    scopes = {"all": (fixed, selected), **{f"regime/{state}": tuple(book.loc[book.market_regime.eq(state)] for book in (fixed, selected))
                                            for state in confidence.REGIMES}}
    metrics = {scope: {"fixed_55": outcomes(control), "adaptive": outcomes(trial), "same_count_by_month_regime_side": matches(control, trial)}
               for scope, (control, trial) in scopes.items()}
    proof_fields = [*REF.KEYS, "cohort", "market_regime", "verdict", "probability", "net_pct", "direction_hit"]
    review_fields = ["sealed_review_at", "selected_at", "confirmed_at"]
    fields = [*proof_fields, "active_cut", *review_fields]
    if len(selected):
        selected = selected.assign(**{name: [stamp.isoformat() if pd.notna(stamp) else None for stamp in selected[name]]
                                      for name in review_fields})
    return {"excluded_feedback_calendar": exclude, "scopes": metrics, "transitions": events,
            "actions": ARCHIVE.cross.RECORD(selected, fields) if len(selected) else []}


def rank_parity(held):
    results = {}
    for state, side in CONTEXTS:
        rows = held.loc[held.market_regime.eq(state) & held.verdict.eq(side)]
        # Same raw score, same direction, and already non-overlapping holding intervals.
        tape = ARCHIVE.cross.RECORD(rows.assign(fill_at=rows.timestamp, fixed_score=rows.probability,
            trial_net=rows.net_pct, fixed_net=rows.net_pct), ["signal_at", "fill_at", "complete_at", "probability", "fixed_score",
                                                           "trial_net", "fixed_net"])
        results[f"{state}/{side}"] = {f"{cut:.3f}": POLICY.matched_trade_outcomes(tape, cut) for cut in POLICY.CUTS}
    return results


def main():
    prior, sources = confidence.training_book()
    held, _, terms, _ = ARCHIVE.sources()
    available = pd.concat([prior.assign(cohort="prior_2025"), held], ignore_index=True)
    windows = available[REF.WINDOW].drop_duplicates().sort_values("timestamp")
    price_long = available.price_up_probability.ge(available.price_down_probability)
    if (available.duplicated(["signal_at", "verdict"]).any() or windows.timestamp.shift(-1).lt(windows.complete_at).any()
            or not available.verdict.eq(np.where(price_long, "LONG", "SHORT")).all()
            or not np.isfinite(available.net_pct).all() or confidence.BASE.FLOOR != min(CUTS)):
        raise ValueError("Replay fixed aligned scores and exact non-overlapping clocks with complete cutoff coverage")
    available = available.assign(ready_at=available.complete_at + STUDY.AUDIT.SETTLEMENT_LAG)
    tests = dict(tuple(held.groupby("cohort")))
    results = {scope: {mode: run_replays(available, sample, mode, exclude=scope if scope != "chronological" else None)
                       for mode in MODES} for scope, sample in {"chronological": held, **tests}.items()}
    proof = {"prior_2025_candidates": len(prior), "independent_2026_candidates": len(held),
             "regime_side_contexts": len(CONTEXTS), "older_receipt_lag_hours": STUDY.AUDIT.SETTLEMENT_LAG / pd.Timedelta(hours=1),
             "rank_matched_same_raw_cutoff": rank_parity(held), "replays": results}
    refs = (ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.extension.OUT)
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": {**sources, **{path.name: sha256(path.read_bytes()).hexdigest() for path in refs}},
        "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
        "cadence_hours": POLICY.REVIEW_HOURS, "candidate_cuts": CUTS,
        "scope": ("Use the same pre-fill price side and funded probability throughout. A 2025 seed supplies exact candidates "
                  "at and above 52.5 points. Review each regime and side every six hours using only earlier settlements. "
                  "Require the target paid win rate and positive cash after dropping the best trade or each training month. "
                  "Compare an earlier-sample-only observer with an observer that waits for a distinct confirmation period. "
                  "Repeat by excluding the evaluated calendar from all feedback. Evaluate equal-count comparisons afterwards, "
                  "using the first qualifying opportunities in each month, regime and side instead of ranking the already-disjoint "
                  "set by a single score that is identical in both arms. The parallel ranked comparison quantifies that tie.")})
    for name, modes in results.items():
        for mode, data in modes.items():
            fixed, trial = (data["scopes"]["all"][key]["paid"] for key in ("fixed_55", "adaptive"))
            selected = sum(row["status"] in ("awaiting_confirmation", "training_only_eligible")
                           for group in data["transitions"].values() for row in group)
            print(name, mode, "rule transitions", selected, "funded", trial["wins"], trial["n"],
                  round(trial["sum_net_pct"], 3), "fixed", fixed["wins"], fixed["n"])


if __name__ == "__main__":
    main()
