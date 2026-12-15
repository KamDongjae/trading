"""Grade the frozen conditional-direction trial against new, audited paper signals."""
from hashlib import sha256
import json
from math import isclose, isfinite

import pandas as pd

import score_entry_binance_candle_funding_calendar_forward as calendar
import score_entry_binance_candle_funding_forward as funding
from score_entry_net_policy_audit import TARGET


PLAN = funding.plan_store.blend.OUTPUT.parents[1] / "strategies" / "binance_funding_direction_paper.json"


def signature(plan):
    fields = {key: value for key, value in plan.items() if key != "trial_revision"}
    return sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).hexdigest()


def probability_components(choice):
    cost_move = float(choice.p_native + choice.p_reverse)
    if not isfinite(cost_move) or not 0. < cost_move <= 1. or not 0. <= choice.probability <= cost_move:
        raise ValueError("The trade-win score must be bounded by the cost-sized movement probability")
    return cost_move, float(choice.probability / cost_move)


def load_trial(control, plans, path):
    if not path.is_file():
        return None
    return validate_trial(json.loads(path.read_bytes()), control, plans)


def validate_trial(trial, control, plans):
    if (trial["trial_revision"] != signature(trial) or trial["raw_win_floor"] != TARGET
            or trial["fee_per_side"] != funding.audit.FEE or trial["slippage_per_side"] != funding.audit.SLIP
            or trial["entry_delay_minutes"] != int(funding.combined.ENTRY / funding.combined.MINUTE)
            or trial["hold_minutes"] != int(funding.combined.HOLD / funding.combined.MINUTE)
            or trial["combined_revision"] != control["metadata"]["revision"] or trial["funding_revision"] not in plans):
        raise ValueError("The conditional-direction trial does not match the verified model and costs")
    current = plans[trial["funding_revision"]]
    if current["metadata"]["month_kst"] != trial["month_kst"]:
        raise ValueError("The registered conditional-direction month does not match the funding model")
    registered, month = (pd.Timestamp(trial[key]) for key in ("registered_at_kst", "month_kst"))
    if not pd.Timestamp(trial["latest_fitting_settlement_kst"]) < month <= registered < month + pd.DateOffset(months=1):
        raise ValueError("The conditional-direction fit or registration falls outside its chronological window")
    return trial


def candidate_window(rows, trial, start):
    month = pd.Timestamp(trial["month_kst"])
    return rows.loc[rows.signal_at.gt(start) & rows.sealed_at.gt(start) & rows.block_start.eq(month)
                    & rows.revision.eq(trial["funding_revision"])]


def replay_probability(row, control, current):
    features = pd.DataFrame(json.loads(row.funding_receipt)["score_inputs"])
    replay = funding.rank_actions(current, control, features, row.requested_weight)
    if (row.contract != replay.contract or row.verdict != replay.verdict
            or not isclose(row.probability, replay.probability, abs_tol=1e-12, rel_tol=0.)):
        raise ValueError("The conditional probability must reproduce the sealed direction and instrument")
    return probability_components(replay)[1]


def qualified(available, trial, control, current):
    accepted, evidence = [], []
    for row in available.itertuples():
        probability = replay_probability(row, control, current)
        rule = trial["decisions"].get(f"{row.market_regime}/{row.verdict}", {}).get("rule")
        qualifies = rule is not None and probability >= rule["cut"]
        if qualifies:
            accepted.append(row.Index)
        evidence.append({"signal_at_kst": row.signal_at.isoformat(), "ticker": row.ticker, "side": row.verdict,
                         "regime": row.market_regime, "trade_win_probability_pct": 100 * row.probability,
                         "conditional_direction_probability_pct": 100 * probability,
                         "direction_floor_pct": None if rule is None else 100 * rule["cut"], "qualifies": qualifies})
    return available.loc[accepted], evidence


def select(book, control, plans, observed, *, path=PLAN):
    trial = load_trial(control, plans, path)
    if trial is None:
        return book, {"status": "not_registered"}
    registered, month = (pd.Timestamp(trial[key]) for key in ("registered_at_kst", "month_kst"))
    rows = funding.regime_review.normalize_book(book, observed)
    window = candidate_window(rows, trial, registered)
    available = window.loc[window.probability.ge(TARGET)]
    accepted, evidence = qualified(available, trial, control, plans[trial["funding_revision"]])
    execute = funding.regime_review.EXECUTION.DISJOINT
    baseline, challenger = execute(available), execute(accepted)
    status = "month_closed" if observed >= month + pd.DateOffset(months=1) else (
        "awaiting_candidates" if available.empty else "collecting_outcomes")
    return book.assign(direction_raw_55=book.id.isin(baseline.id), direction_conditional=book.id.isin(challenger.id)), {
        "status": status, "month_kst": trial["month_kst"],
        "revision": trial["trial_revision"], "registered_at_kst": registered.isoformat(),
        "eligible_clock_candidates": len(available), "baseline_positions": len(baseline), "challenger_positions": len(challenger),
        "baseline_pending_price": int(baseline.settled_at.isna().sum()), "challenger_pending_price": int(challenger.settled_at.isna().sum()),
        "recent": evidence[-funding.audit.RECENT:]}


def calendar_trial(official, paired, control, plans, observed, *, journal, path=PLAN, trial=None, primary_cohort="official", cutoff=None):
    """Book the same direction rule across independently sealed sources after enrollment."""
    trial = load_trial(control, plans, path) if trial is None else validate_trial(trial, control, plans)
    if trial is None:
        return {}, {"status": "not_registered"}
    registered, month = (pd.Timestamp(trial[key]) for key in ("registered_at_kst", "month_kst"))
    if observed < registered:
        return {}, {"status": "not_registered"}
    month_end = month + pd.DateOffset(months=1)
    closing = min(month_end, cutoff) if cutoff is not None else month_end
    closed = "model_superseded" if closing < month_end else "month_closed"
    identity = ("conditional_direction_calendar_v1", trial["trial_revision"], *sorted(calendar.INCLUDED))
    if primary_cohort != "official":
        identity = (*identity, primary_cohort)
    revision = sha256(json.dumps(identity).encode()).hexdigest()
    start = calendar.registered_at(journal, revision, observed, before=closing)
    if start is None:
        return {}, {"status": f"{closed}_without_enrollment", "month_kst": trial["month_kst"]}
    if not registered <= start < closing:
        raise ValueError("The expanded calendar must start within the registered trial window")
    official = funding.regime_review.normalize_book(official, observed).assign(cohort=primary_cohort)
    paired = funding.regime_review.normalize_book(paired, observed).assign(cohort="paired_observation")
    reasons = paired.funding_receipt.map(lambda receipt: json.loads(receipt).get("observation_reason"))
    paired = paired.loc[reasons.isin(calendar.INCLUDED)]
    fresh = candidate_window(pd.concat([official, paired], ignore_index=True), trial, start)
    fresh = fresh.loc[fresh.signal_at.lt(closing) & fresh.sealed_at.lt(closing)] if closing < month_end else fresh
    if fresh.duplicated(["cohort", "signal_at"]).any():
        raise ValueError("Each journal must seal at most one score per calendar clock")
    visible = fresh.drop_duplicates("signal_at").set_index("signal_at", drop=False).sort_index()
    available = visible.loc[visible.probability.ge(TARGET)]
    accepted, evidence = qualified(available, trial, control, plans[trial["funding_revision"]])
    execute = funding.regime_review.EXECUTION.DISJOINT
    baseline = execute(accepted.loc[accepted.cohort.eq(primary_cohort)])
    challenger = execute(accepted)
    groups = {"official_raw_55": execute(available.loc[available.cohort.eq(primary_cohort)]),
              "official_conditional": baseline, "expanded_raw_55": execute(available),
              "expanded_conditional": challenger,
              "added_conditional": challenger.loc[challenger.cohort.eq("paired_observation")],
              "displaced_official": baseline.loc[~baseline.index.isin(challenger.index)]}
    cohorts = dict(zip(available.signal_at.map(pd.Timestamp.isoformat), available.cohort, strict=True))
    for entry in evidence:
        entry["cohort"] = cohorts[entry["signal_at_kst"]]
    funnel = {source: {"sealed_clocks": int(visible.cohort.eq(source).sum()), "above_55": int(available.cohort.eq(source).sum()),
                       "passes_direction_cut": int(accepted.cohort.eq(source).sum())}
              for source in (primary_cohort, "paired_observation") if primary_cohort == "official" or source == primary_cohort}
    status = closed if observed >= closing else "awaiting_candidates" if available.empty else "collecting_outcomes"
    return groups, {"status": status, "revision": revision, "registered_at_kst": start.isoformat(),
                    "month_kst": trial["month_kst"], "direction_trial_revision": trial["trial_revision"],
                    "duplicate_clocks_ignored": len(fresh) - len(visible), "funnel": funnel, "recent": evidence[-funding.audit.RECENT:]}
