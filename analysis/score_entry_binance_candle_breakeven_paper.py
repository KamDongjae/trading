"""Observe the frozen down-market short break-even rule before the paper fill."""
from hashlib import sha256
import json
import math

import pandas as pd

import score_entry_binance_candle_btc_payoff_paper as payoff
import score_entry_binance_candle_calibrated_sides_paper as sides
import score_entry_binance_candle_funding_paper_costs as funding
from score_entry_net_policy_audit import ROOT, TARGET


EVIDENCE = ROOT / "results/score_entry_binance_candle_funded_top_sides_breakeven.json"
POLICY = "original_55_and_positive_expectancy"
SCHEMA = """
CREATE TABLE IF NOT EXISTS breakeven_short_paper_forecast (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    sealed_at TEXT NOT NULL,
    contract TEXT NOT NULL,
    break_even REAL NOT NULL CHECK (break_even > 0 AND break_even < 1),
    expected_net REAL NOT NULL,
    evidence_sha256 TEXT NOT NULL,
    PRIMARY KEY (revision, signal_at)
);
"""


def registered(plan, path=EVIDENCE):
    if plan is None or not path.is_file():
        return None
    raw = path.read_bytes()
    report = json.loads(raw)
    model = plan["metadata"]
    proof = report["results"]["all"]["down/SHORT"]["policies"][POLICY]
    if (report["revision"] != model["baseline_revision"] or report["magnitude_model"]["revision"] != model["revision"]
            or report["score_floor"] != TARGET or any(report[key] != model[key] for key in payoff.COSTS)
            or not proof["passes_55_profit_and_omissions"]):
        raise ValueError("The paper observer needs the same registered model and funded down-short validation")
    return {"sha256": sha256(raw).hexdigest(),
            "disjoint_archive_passed": report.get("disjoint_historical_archive", {}).get("passes_55_profit_and_omissions")}


def publish(db, plan, evidence, candidate, signal, now, exchange_clock, read_hours):
    model = plan["metadata"]
    key = model["revision"], signal.isoformat()
    parent = db.execute("""SELECT * FROM calibrated_paper_signal WHERE revision=? AND signal_at=? AND sealed_at IS NOT NULL""",
                        (sides.revision(model["baseline_revision"], "SHORT"), key[1])).fetchone()
    if parent is None or parent["market_regime"] != "down" or parent["probability"] < TARGET:
        return {"status": "no_qualifying_down_short"}
    if not pd.Timestamp(model["registered_at_kst"]) < signal:
        return {"status": "outside_publication_window"}
    saved = db.execute("SELECT break_even,expected_net FROM breakeven_short_paper_forecast WHERE revision=? AND signal_at=?", key).fetchone()
    if saved is not None:
        return {"status": "sealed_before_fill", **dict(saved)}
    if (candidate is None or (candidate.contract, candidate.verdict, candidate.market_regime) != (parent["contract"], "SHORT", "down")
            or not math.isclose(candidate.probability, parent["probability"], abs_tol=1e-12, rel_tol=0.)):
        return {"status": "different_parent_forecast"}
    fill = pd.Timestamp(parent["fill_at"])
    if not signal <= now() < fill:
        return {"status": "outside_publication_window"}
    amounts = db.execute("""SELECT expected_gain,expected_loss FROM btc_payoff_paper_forecast
                             WHERE revision=? AND signal_at=? AND contract=? AND verdict='SHORT'""",
                         (*key, parent["contract"])).fetchone()
    if amounts is None:
        amounts = payoff.predict(plan, candidate, signal, read_hours)
    gain, loss = amounts["expected_gain"], amounts["expected_loss"]
    if not all(math.isfinite(value) and value > 0. for value in (gain, loss)):
        raise ValueError("A break-even forecast needs positive finite gain and loss estimates")
    threshold = loss / (gain + loss)
    expected = (parent["probability"] - threshold) * (gain + loss)
    checked = max(pd.Timestamp(parent["sealed_at"]), exchange_clock())
    with db:
        db.execute("BEGIN IMMEDIATE")
        stamp = max(checked, now())
        if stamp >= fill:
            return {"status": "missed_paper_fill"}
        db.execute("INSERT OR IGNORE INTO breakeven_short_paper_forecast VALUES (?,?,?,?,?,?,?)",
                   (*key, stamp.isoformat(), parent["contract"], threshold, expected, evidence))
        saved = db.execute("SELECT break_even,expected_net FROM breakeven_short_paper_forecast WHERE revision=? AND signal_at=?", key).fetchone()
    return {"status": "sealed_before_fill", **dict(saved)}


def summarize(db, plan, short_book, observed, scan):
    revision = plan["metadata"]["revision"]
    saved = pd.read_sql_query("""SELECT signal_at, contract, sealed_at AS break_even_sealed_at, break_even, expected_net
                                FROM breakeven_short_paper_forecast WHERE revision=?""", db, params=(revision,))
    for field in ("signal_at", "break_even_sealed_at"):
        saved[field] = pd.to_datetime(saved[field], format="ISO8601")
    baseline = short_book.loc[short_book.market_regime.eq("down") & short_book.probability.ge(TARGET)]
    paired = baseline.merge(saved, on=["signal_at", "contract"], validate="one_to_one")
    if (len(paired) != len(saved) or not paired.break_even_sealed_at.lt(paired.timestamp).all()
            or not paired.break_even_sealed_at.ge(paired.sealed_at).all()):
        raise ValueError("Saved estimates and outcomes must reference the same pre-entry short forecast")
    expected = paired.probability.gt(paired.break_even)
    picked = payoff.model.AUDIT.BOOK(paired.loc[expected])
    selected = funding.paper_position_sample(picked, observed, True)
    selected["passes_55_and_positive_net_with_funding"] &= sides.study.frontier.robust_at_cost(
        picked.dropna(subset=["net_pct"]))
    return {"status": "observing", "scan": scan, "qualified_parent_clocks": len(baseline),
            "sealed_break_even_clocks": len(paired),
            "original_55": funding.paper_position_sample(payoff.model.AUDIT.BOOK(paired), observed, True),
            "positive_expectancy": selected}
