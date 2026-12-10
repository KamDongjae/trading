"""Grade the frozen conditional-direction trial against new, audited paper signals."""
from hashlib import sha256
import json
from math import isclose, isfinite

import pandas as pd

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


def select(book, control, plans, observed, *, path=PLAN):
    if not path.is_file():
        return book, {"status": "not_registered"}
    trial = json.loads(path.read_bytes())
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
    if not month <= registered < month + pd.DateOffset(months=1):
        raise ValueError("The conditional-direction registration falls outside the model month")
    rows = funding.regime_review.normalize_book(book, observed)
    available = rows.loc[rows.signal_at.gt(registered) & rows.sealed_at.gt(registered) & rows.block_start.eq(month)
                         & rows.revision.eq(trial["funding_revision"]) & rows.probability.ge(TARGET)]
    accepted, evidence = [], []
    for row in available.itertuples():
        features = pd.DataFrame(json.loads(row.funding_receipt)["score_inputs"])
        replay = funding.rank_actions(current, control, features, row.requested_weight)
        if (row.contract != replay.contract or row.verdict != replay.verdict
                or not isclose(row.probability, replay.probability, abs_tol=1e-12, rel_tol=0.)):
            raise ValueError("The conditional probability must reproduce the sealed direction and instrument")
        _, probability = probability_components(replay)
        rule = trial["decisions"].get(f"{row.market_regime}/{row.verdict}", {}).get("rule")
        qualifies = rule is not None and probability >= rule["cut"]
        if qualifies:
            accepted.append(row.id)
        evidence.append({"signal_at_kst": row.signal_at.isoformat(), "ticker": row.ticker, "side": row.verdict,
                         "regime": row.market_regime, "trade_win_probability_pct": 100 * row.probability,
                         "conditional_direction_probability_pct": 100 * probability,
                         "direction_floor_pct": None if rule is None else 100 * rule["cut"], "qualifies": qualifies})
    execute = funding.regime_review.EXECUTION.DISJOINT
    baseline, challenger = execute(available), execute(available.loc[available.id.isin(accepted)])
    status = "month_closed" if observed >= month + pd.DateOffset(months=1) else (
        "awaiting_candidates" if available.empty else "collecting_outcomes")
    return book.assign(direction_raw_55=book.id.isin(baseline.id), direction_conditional=book.id.isin(challenger.id)), {
        "status": status, "month_kst": trial["month_kst"],
        "revision": trial["trial_revision"], "registered_at_kst": registered.isoformat(),
        "eligible_clock_candidates": len(available), "baseline_positions": len(baseline), "challenger_positions": len(challenger),
        "baseline_pending_price": int(baseline.settled_at.isna().sum()), "challenger_pending_price": int(challenger.settled_at.isna().sum()),
        "recent": evidence[-funding.audit.RECENT:]}
