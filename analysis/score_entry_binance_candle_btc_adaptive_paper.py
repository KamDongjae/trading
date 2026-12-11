"""Seal a prospective regime-and-direction choice from already funded paper outcomes."""
import json

import pandas as pd

import score_entry_binance_candle_funded_btc_payoff as model
import score_entry_binance_candle_funding_paper_costs as funding
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET


POLICIES = {"original_55": "probability", "btc_55": "btc_probability", "btc_55_and_positive_payoff": "btc_probability"}
FLOORS = model.AUDIT.CUTS
SCHEMA = """
CREATE TABLE IF NOT EXISTS btc_payoff_paper_outcome (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    verified_at TEXT NOT NULL,
    net_pct REAL NOT NULL,
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (revision, signal_at) REFERENCES btc_payoff_paper_forecast(revision, signal_at)
);
CREATE TABLE IF NOT EXISTS btc_payoff_paper_decision (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    decided_at TEXT NOT NULL CHECK (decided_at >= signal_at),
    complete_at TEXT NOT NULL,
    admitted INTEGER NOT NULL CHECK (admitted IN (0, 1)),
    market_regime TEXT NOT NULL,
    verdict TEXT NOT NULL,
    evidence TEXT NOT NULL,
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (revision, signal_at) REFERENCES btc_payoff_paper_forecast(revision, signal_at)
);
"""


def record_outcomes(db, revision, paired, verified_at):
    paid = paired.loc[paired.net_pct.notna() & paired.complete_at.le(verified_at)]
    with db:
        for row in paid.itertuples():
            key = revision, row.signal_at.isoformat()
            db.execute("INSERT OR IGNORE INTO btc_payoff_paper_outcome VALUES (?, ?, ?, ?)",
                       (*key, verified_at.isoformat(), float(row.net_pct)))
            saved = db.execute("SELECT net_pct FROM btc_payoff_paper_outcome WHERE revision=? AND signal_at=?", key).fetchone()
            if abs(saved["net_pct"] - row.net_pct) > 1e-10:
                raise ValueError("A previously verified paper outcome has changed")


def history(db, revision, cutoff):
    offers = pd.read_sql_query("""SELECT f.signal_at, p.fill_at AS timestamp, p.complete_at,
                p.ticker, p.market_regime, p.verdict, p.probability, f.btc_probability, f.expected_net, o.net_pct, o.verified_at
           FROM btc_payoff_paper_forecast f
           JOIN calibrated_paper_signal p ON p.revision=f.baseline_revision AND p.signal_at=f.signal_at
                AND p.contract=f.contract AND p.verdict=f.verdict
           LEFT JOIN btc_payoff_paper_outcome o ON o.revision=f.revision AND o.signal_at=f.signal_at AND o.verified_at<?
           WHERE f.revision=? AND p.complete_at<? AND f.sealed_at<p.fill_at""",
                               db, params=(cutoff.isoformat(), revision, cutoff.isoformat()))
    for field in ("signal_at", "timestamp", "complete_at", "verified_at"):
        offers[field] = pd.to_datetime(offers[field], format="ISO8601")
    offers["net_pct"] = pd.to_numeric(offers.net_pct)
    offers["block_start"] = offers.signal_at.dt.to_period("M").dt.start_time
    offers["cohort"] = "prospective_btc_paper"
    return model.AUDIT.BOOK(model.AUDIT.recent(offers, cutoff))


def eligible(orders, policy, floor):
    accepted = orders[POLICIES[policy]].ge(floor)
    return accepted & orders.expected_net.gt(0.) if policy == "btc_55_and_positive_payoff" else accepted


def choose(pool):
    support = {"available_clocks": len(pool), "funded_clocks": int(pool.net_pct.notna().sum()),
               "last_funding_verification_kst": pool.verified_at.max().isoformat() if pool.verified_at.notna().any() else None}
    rules = []
    for priority, (policy, score) in enumerate(POLICIES.items()):
        if len(pool) < MIN_CALIBRATION or not model.JOINT.concordance(pool.assign(probability=pool[score]))["ordering_supported"]:
            continue
        for floor in FLOORS:
            chosen = pool.loc[eligible(pool, policy, floor)]
            if len(chosen) < MIN_CALIBRATION:
                break
            if chosen.net_pct.isna().any() or not model.btc.SELECT.frontier.robust_at_cost(chosen):
                continue
            comparison = model.payoff.compare(pool, chosen)
            if (policy != "original_55" or floor != TARGET) and (
                    comparison["same_count_original"]["unverified"] or not comparison["net_improves_after_each_month_omission"]):
                continue
            worst = min(item["test"]["verified"]["sum_net_pct"] for item in comparison["omit_each_month"].values())
            evidence = {"policy": policy, "floor": floor, "prior_positions": len(chosen), "worst_held_out_month_net_pct": worst,
                        "historical_comparison_net_delta_pct": comparison["delta_net_pct"],
                        "prior_win_pct": comparison["selected"]["verified"]["win_pct"]}
            rules.append((worst, len(chosen), -floor, -priority, evidence))
    return {**support, "rule": max(rules)[-1] if rules else None}


def publish(db, plan, signal, now, exchange_clock):
    metadata = plan["metadata"]
    key = metadata["revision"], signal.isoformat()
    existing = db.execute("SELECT admitted, evidence FROM btc_payoff_paper_decision WHERE revision=? AND signal_at=?", key).fetchone()
    if existing is not None:
        return {"status": "sealed_before_fill", "admitted": bool(existing["admitted"]), **json.loads(existing["evidence"])}
    offer = pd.read_sql_query("""SELECT p.fill_at, p.complete_at, p.market_regime, p.verdict, p.probability,
            b.btc_probability, b.expected_net, b.sealed_at
        FROM btc_payoff_paper_forecast b JOIN calibrated_paper_signal p ON p.revision=b.baseline_revision
         AND p.signal_at=b.signal_at AND p.contract=b.contract AND p.verdict=b.verdict
        WHERE b.revision=? AND b.signal_at=? AND b.sealed_at<p.fill_at""", db, params=key)
    if offer.empty or not signal <= now() < pd.Timestamp(offer.fill_at.iat[0]):
        return {"status": "outside_publication_window"}
    state, side = offer.market_regime.iat[0], offer.verdict.iat[0]
    previous = history(db, key[0], signal)
    evidence = choose(previous.loc[previous.market_regime.eq(state) & previous.verdict.eq(side)])
    evidence.update(history_before_kst=key[1], market_regime=state, verdict=side)
    rule = evidence["rule"]
    selected = bool(rule and eligible(offer, rule["policy"], rule["floor"]).iat[0])
    decided = max(now(), exchange_clock(), pd.Timestamp(offer.sealed_at.iat[0]))
    if decided >= pd.Timestamp(offer.fill_at.iat[0]):
        return {"status": "missed_paper_fill"}
    with db:
        db.execute("""INSERT OR IGNORE INTO btc_payoff_paper_decision
                    (revision, signal_at, decided_at, complete_at, admitted, market_regime, verdict, evidence)
                    VALUES (?, ?, ?, ?, ? AND NOT EXISTS (SELECT 1 FROM btc_payoff_paper_decision
                    WHERE revision=? AND admitted=1 AND complete_at>?), ?, ?, ?)""",
                   (*key, decided.isoformat(), offer.complete_at.iat[0], int(selected), key[0], offer.fill_at.iat[0],
                    state, side, json.dumps(evidence, allow_nan=False)))
        saved = db.execute("SELECT admitted, evidence FROM btc_payoff_paper_decision WHERE revision=? AND signal_at=?", key).fetchone()
    return {"status": "sealed_before_fill", "admitted": bool(saved["admitted"]), **json.loads(saved["evidence"])}


def summarize(db, plan, paired, observed):
    decisions = pd.read_sql_query("""SELECT signal_at, decided_at, admitted AS adaptive_admitted, market_regime, verdict, evidence
                                    FROM btc_payoff_paper_decision WHERE revision=? ORDER BY signal_at""",
                                 db, params=(plan["metadata"]["revision"],))
    for field in ("signal_at", "decided_at"):
        decisions[field] = pd.to_datetime(decisions[field], format="ISO8601")
    signed = paired.merge(decisions, on=["signal_at", "market_regime", "verdict"], validate="one_to_one")
    if (len(signed) != len(decisions) or not signed.decided_at.lt(signed.timestamp).all()
            or not signed.decided_at.ge(signed.btc_sealed_at).all()):
        raise ValueError("The adaptive decision must match the BTC forecast and precede its fill")
    admitted = signed.loc[signed.adaptive_admitted.eq(1)]
    latest = {f"{row.market_regime}/{row.verdict}": {"decided_at_kst": row.decided_at.isoformat(), **json.loads(row.evidence)}
              for row in decisions.drop_duplicates(["market_regime", "verdict"], keep="last").itertuples()}
    return {"status": "observing", "decisions_before_fill": len(decisions), "admitted": len(admitted), "latest_by_regime_and_side": latest,
            "by_regime": {state: funding.paper_position_sample(admitted.loc[admitted.market_regime.eq(state)], observed, True)
                          for state in model.JOINT.CALIBRATION.STATES}}
