"""Choose and log paper-only regime cuts from already verified paired cashflows."""

import json

import pandas as pd

from score_entry_binance_candle_expanded_direction_paper import MATCH
import score_entry_binance_candle_funded_cost_frontier as frontier
import score_entry_binance_candle_funded_score_order_gate as ordering
import score_entry_binance_candle_funding_broader_calibration as audit
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET


MODELS = {"original": ("original_direction", "original_probability", "original_net_pct"),
          "expanded": ("verdict", "probability", "net_pct")}
STATES = ordering.holdout.STATES
MIN_CONFIRMATION_MONTHS = 3
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_expanded_policy_receipt (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    verified_at TEXT NOT NULL,
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (revision, signal_at) REFERENCES paper_expanded_direction_pair(revision, signal_at)
);
CREATE TABLE IF NOT EXISTS paper_expanded_adaptive_decision (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    decided_at TEXT NOT NULL CHECK (decided_at >= signal_at),
    complete_at TEXT NOT NULL,
    admitted INTEGER NOT NULL CHECK (admitted IN (0, 1)),
    market_regime TEXT NOT NULL,
    model TEXT CHECK (model IN ('original','expanded')),
    floor REAL CHECK (floor BETWEEN 0 AND 1),
    evidence TEXT NOT NULL,
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (revision, signal_at) REFERENCES paper_expanded_direction_pair(revision, signal_at),
    CHECK ((model IS NULL) = (floor IS NULL)),
    CHECK (admitted=0 OR model IS NOT NULL)
);
"""


def known_outcomes(db, revision, cutoff):
    rows = pd.read_sql_query(f"""SELECT pair.signal_at, candidate.fill_at AS timestamp, candidate.complete_at,
                  candidate.market_regime, candidate.ticker, candidate.verdict, candidate.probability,
                  original.verdict AS original_direction, original.probability AS original_probability,
                  fixed.net_pct, CASE WHEN receipt.verified_at IS NOT NULL THEN pair.original_net_pct END AS original_net_pct,
                  receipt.verified_at
           FROM paper_expanded_direction_pair pair
           JOIN calibrated_paper_signal candidate ON candidate.revision=pair.revision AND candidate.signal_at=pair.signal_at
           JOIN calibrated_paper_signal original ON original.revision=pair.parent_revision AND {MATCH}
                AND original.sealed_at<=pair.paired_at AND candidate.sealed_at<=pair.paired_at
           LEFT JOIN paper_expanded_policy_receipt receipt ON receipt.revision=pair.revision AND receipt.signal_at=pair.signal_at
                    AND receipt.verified_at>=candidate.complete_at AND receipt.verified_at<:cutoff
           LEFT JOIN paper_expanded_exit_outcome fixed ON fixed.revision=receipt.revision AND fixed.signal_at=receipt.signal_at
                    AND fixed.policy='fixed_4h' AND fixed.contract=candidate.contract
           WHERE pair.revision=:revision AND pair.paired_at<candidate.fill_at AND candidate.complete_at<:cutoff
           ORDER BY candidate.fill_at""", db, params={"revision": revision, "cutoff": cutoff.isoformat()})
    for field in ("signal_at", "timestamp", "complete_at", "verified_at"):
        rows[field] = pd.to_datetime(rows[field], format="ISO8601")
    rows = rows.assign(net_pct=pd.to_numeric(rows.net_pct), original_net_pct=pd.to_numeric(rows.original_net_pct),
                       block_start=rows.signal_at.dt.to_period("M").dt.start_time)
    if not rows.net_pct.notna().equals(rows.original_net_pct.notna()):
        raise ValueError("A prior policy needs jointly verified directional cashflows")
    return audit.recent(rows, cutoff)


def ranked_book(offers, model):
    verdict, probability, payout = MODELS[model]
    return offers.assign(verdict=offers[verdict], probability=offers[probability], net_pct=offers[payout])


def better_than_original(orders):
    delta = orders.net_pct - orders.original_net_pct
    return bool(delta.sum() > 0. and all(delta.loc[orders.block_start.ne(month)].sum() > 0. for month in orders.block_start.unique()))


def realized_gate(orders, model):
    return (orders.net_pct.notna().all() and frontier.robust_at_cost(orders)
            and (model == "original" or better_than_original(orders)))


def choose(offers, floor):
    known = offers.loc[offers.net_pct.notna()]
    support = {"matured_paired_clocks": len(offers), "verified_paired_clocks": len(known),
               "latest_verified_at_kst": known.verified_at.max().isoformat() if len(known) else None}
    candidates = []
    cuts = sorted({floor, *(level for level in audit.CUTS if level >= floor)})
    for priority, model in enumerate(MODELS):
        ranked = ranked_book(offers, model)
        ordering_sample = audit.BOOK(ranked).dropna(subset=["net_pct"])
        proof = ordering.concordance(ordering_sample, ("verdict",))
        if not proof["ordering_supported"]:
            continue
        for cutoff in cuts:
            selected = audit.BOOK(ranked.loc[ranked.probability.ge(cutoff)])
            if not realized_gate(selected, model):
                continue
            worst = float(selected.net_pct.sum() - selected.groupby("block_start").net_pct.sum().max())
            rule = {"model": model, "floor": cutoff, "verified_positions": len(selected),
                    "win_pct": float(100. * selected.net_pct.gt(0.).mean()), "worst_month_omission_net_pct": worst,
                    "score_order_pct": proof["score_order_pct"]}
            candidates.append((worst, len(selected), -cutoff, -priority, rule))
    return {**support, "rule": max(candidates)[-1] if candidates else None}


def confirm(offers, rule, selected_at):
    later = offers.loc[offers.signal_at.ge(pd.Timestamp(selected_at))]
    ranked = ranked_book(later, rule["model"])
    held = audit.BOOK(ranked.loc[ranked.probability.ge(rule["floor"])])
    paid = held.dropna(subset=["net_pct"])
    months = paid.block_start.nunique()
    score = ordering.concordance(audit.BOOK(ranked).dropna(subset=["net_pct"]), ("verdict",))
    status = "awaiting_confirmation"
    if len(held) == len(paid) and len(paid) >= MIN_CALIBRATION and months >= MIN_CONFIRMATION_MONTHS:
        status = "confirmed" if realized_gate(paid, rule["model"]) and score["ordering_supported"] else "confirmation_failed"
    return {"status": status, "candidate_selected_at_kst": selected_at, "settled_positions": len(paid), "months": months,
            "latest_verified_at_kst": paid.verified_at.max().isoformat() if len(paid) else None,
            "unverified_positions": len(held) - len(paid), "outcome": audit.quality(paid)["verified"], "score_order": score}


def stage(db, timing, signal, state):
    revision, seal = timing["revision"], signal.isoformat()
    earlier = known_outcomes(db, revision, signal)
    local = earlier.loc[earlier.market_regime.eq(state)]
    saved = db.execute("""SELECT evidence FROM paper_expanded_adaptive_decision WHERE revision=? AND market_regime=?
                          AND signal_at<? ORDER BY signal_at DESC LIMIT 1""", (revision, state, seal)).fetchone()
    previous = json.loads(saved["evidence"]) if saved is not None else {}
    confirmation = previous.get("confirmation")
    if confirmation and confirmation["status"] != "confirmation_failed":
        evidence = previous
        selected_at = confirmation["candidate_selected_at_kst"]
    else:
        evidence = {**choose(local, timing["score_floor"]), "training_before_kst": seal, "market_regime": state}
        selected_at = seal
    if evidence["rule"]:
        evidence["confirmation"] = confirm(local, evidence["rule"], selected_at)
        evidence["validation_before_kst"] = seal
    return evidence


def seal(db, timing, signal, now, exchange_clock):
    key = timing["revision"], signal.isoformat()

    def saved():
        return db.execute("SELECT admitted,evidence FROM paper_expanded_adaptive_decision WHERE revision=? AND signal_at=?", key).fetchone()

    receipt = saved()
    if receipt is not None:
        return {"status": "sealed_before_fill", "admitted": bool(receipt["admitted"]), **json.loads(receipt["evidence"])}
    offer = db.execute(f"""SELECT candidate.fill_at,candidate.complete_at,candidate.market_regime,candidate.probability,
                  original.probability AS original_probability,pair.paired_at
           FROM paper_expanded_direction_pair pair
           JOIN calibrated_paper_signal candidate ON candidate.revision=pair.revision AND candidate.signal_at=pair.signal_at
           JOIN calibrated_paper_signal original ON original.revision=pair.parent_revision AND {MATCH}
           WHERE pair.revision=? AND pair.signal_at=? AND original.sealed_at<=pair.paired_at
                 AND candidate.sealed_at<=pair.paired_at AND pair.paired_at<candidate.fill_at""", key).fetchone()
    if offer is None or not signal <= now() < pd.Timestamp(offer["fill_at"]):
        return {"status": "outside_publication_window"}
    state = offer["market_regime"]
    evidence = stage(db, timing, signal, state)
    rule = evidence["rule"]
    selected = bool(rule and evidence["confirmation"]["status"] == "confirmed" and offer[MODELS[rule["model"]][1]] >= rule["floor"])
    decided = max(now(), exchange_clock(), pd.Timestamp(offer["paired_at"]))
    if decided >= pd.Timestamp(offer["fill_at"]):
        return {"status": "missed_paper_fill"}
    with db:
        db.execute("""INSERT OR IGNORE INTO paper_expanded_adaptive_decision
                      (revision, signal_at, decided_at, complete_at, admitted, market_regime, model, floor, evidence)
                      VALUES (?,?,?,?,? AND NOT EXISTS (SELECT 1 FROM paper_expanded_adaptive_decision prior
                              WHERE prior.revision=? AND prior.admitted=1 AND prior.complete_at>?),?,?,?,?)""",
                   (*key, decided.isoformat(), offer["complete_at"], int(selected), key[0], offer["fill_at"], state,
                    rule["model"] if rule else None, rule["floor"] if rule else None, json.dumps(evidence, allow_nan=False)))
        receipt = saved()
    return {"status": "sealed_before_fill", "admitted": bool(receipt["admitted"]), **json.loads(receipt["evidence"])}


def pair_receipts(db, revision):
    stamps = pd.read_sql_query("""SELECT pair.signal_at,pair.paired_at,receipt.verified_at
                                    FROM paper_expanded_direction_pair pair
                                    LEFT JOIN paper_expanded_policy_receipt receipt ON receipt.revision=pair.revision
                                         AND receipt.signal_at=pair.signal_at
                                    WHERE pair.revision=?""", db, params=(revision,))
    for key in ("signal_at", "paired_at", "verified_at"):
        stamps[key] = pd.to_datetime(stamps[key], format="ISO8601")
    return stamps


def verified_pairs(stamps, fixed, pairs, observed, as_of):
    paired = fixed.loc[fixed.signal_at.isin(pairs.index)].join(pairs, on="signal_at", validate="one_to_one")
    paired = paired.merge(stamps, on="signal_at", validate="one_to_one")
    if len(paired) != len(pairs) or not paired.paired_at.lt(paired.timestamp).all():
        raise ValueError("Prospective outcomes require a matched pair sealed before the modeled fill")
    paired = paired.loc[paired.paired_at.le(as_of)].assign(block_start=lambda rows: rows.signal_at.dt.to_period("M").dt.start_time)
    paid = paired.complete_at.le(observed) & paired.verified_at.ge(paired.complete_at) & paired.verified_at.le(as_of)
    if not paired.loc[paid, ["net_pct", "original_net_pct"]].notna().all(axis=None):
        raise ValueError("A verification receipt needs both funded outcomes")
    return paired.assign(net_pct=paired.net_pct.where(paid), original_net_pct=paired.original_net_pct.where(paid),
                         verified_at=paired.verified_at.where(paid))


def verification_progress(paired, floor, observed, decision):
    due = paired.complete_at.le(observed)
    paid = paired.verified_at.notna()
    by_model = {}
    for model in MODELS:
        ranked = ranked_book(paired, model)
        eligible = audit.BOOK(ranked.loc[ranked.probability.ge(floor)])
        mature = eligible.loc[eligible.complete_at.le(observed)]
        settled = mature.dropna(subset=["net_pct"])
        proof = ordering.concordance(audit.BOOK(ranked).dropna(subset=["net_pct"]), ("verdict",))
        by_model[model] = {"eligible_positions": len(eligible),
                           "awaiting_four_hours": int(eligible.complete_at.gt(observed).sum()),
                           "unverified_positions": len(mature) - len(settled),
                           "settled_months": settled.block_start.nunique(), "paid": audit.quality(settled)["verified"],
                           "score_order": proof, "passes_forward_validation": bool(realized_gate(mature, model) and proof["ordering_supported"])}
    phase = (decision or {}).get("confirmation")
    if phase and phase["status"] != "confirmation_failed":
        phase = confirm(audit.recent(paired.loc[due], observed), decision["rule"], phase["candidate_selected_at_kst"])
    return {"paired_forecasts": len(paired), "awaiting_four_hours": int((~due).sum()), "unverified_pairs": int((due & ~paid).sum()),
            "verified_pairs": int(paid.sum()), "latest_verified_at_kst": paired.verified_at.max().isoformat() if paid.any() else None,
            "fixed_score_floor": floor, "fixed_floor_models": by_model, "candidate_confirmation": phase}


def summarize(db, timing, fixed, pairs, observed, *, as_of=None, receipts=None):
    as_of = observed if as_of is None else as_of
    stamps = pair_receipts(db, timing["revision"]) if receipts is None else receipts
    paired = verified_pairs(stamps, fixed, pairs, observed, as_of)
    decisions = pd.read_sql_query("""SELECT signal_at,decided_at,admitted AS selected,market_regime,model,floor,evidence
                                    FROM paper_expanded_adaptive_decision WHERE revision=? ORDER BY signal_at""",
                                  db, params=(timing["revision"],))
    for key in ("signal_at", "decided_at"):
        decisions[key] = pd.to_datetime(decisions[key], format="ISO8601")
    decisions = decisions.loc[decisions.signal_at.isin(paired.signal_at) & decisions.decided_at.le(as_of)]
    rows = paired.merge(decisions, on=["signal_at", "market_regime"], validate="one_to_one")
    if len(rows) != len(decisions) or not (rows.decided_at.ge(rows.paired_at) & rows.decided_at.lt(rows.timestamp)).all():
        raise ValueError("All regime decisions must precede their paired paper fill")
    booked = rows.loc[rows.selected.eq(1)]
    use_original = booked.model.eq("original")
    booked = booked.assign(verdict=booked.original_direction.where(use_original, booked.verdict),
                           probability=booked.original_probability.where(use_original, booked.probability),
                           net_pct=booked.original_net_pct.where(use_original, booked.net_pct)).sort_values("timestamp")
    if booked.complete_at.shift().gt(booked.timestamp).any():
        raise ValueError("Reserve only one four-hour slot in the adaptive paper ledger")
    if booked.groupby("signal_at").size().gt(1).any() or not booked.probability.ge(booked.floor).all():
        raise ValueError("Every adaptive reservation must satisfy its frozen score cutoff")

    def outcome(sample):
        due = sample.loc[sample.complete_at.le(observed)]
        exact = due.loc[due.net_pct.notna()]
        proof = ordering.concordance(exact, ("market_regime", "verdict", "model"))
        alternate = exact.loc[exact.model.eq("expanded")]
        return {"admitted": len(sample), "awaiting_four_hours": len(sample) - len(due),
                "unverified": len(due) - len(exact), "paid": audit.quality(exact)["verified"], "score_order": proof,
                "original_net_pct_on_same_clocks": float(exact.original_net_pct.sum()),
                "passes_forward_validation": (len(exact) == len(due) and frontier.robust_at_cost(exact) and proof["ordering_supported"]
                                              and (alternate.empty or better_than_original(alternate)))}

    latest = decisions.drop_duplicates("market_regime", keep="last").set_index("market_regime").evidence.map(json.loads).to_dict()
    return {"status": "observing", "decisions_before_fill": len(decisions), "verification_as_of_kst": as_of.isoformat(),
            "minimum_confirmation_positions": MIN_CALIBRATION, "minimum_confirmation_months": MIN_CONFIRMATION_MONTHS,
            "overall": outcome(booked), "by_regime": {state: {
                "last_decision": latest.get(state), **outcome(booked.loc[booked.market_regime.eq(state)]),
                "verification_progress": verification_progress(paired.loc[paired.market_regime.eq(state)], timing["score_floor"], observed, latest.get(state))}
                for state in STATES}}
