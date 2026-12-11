"""Replay the production paper cutoff selector on chronologically available settled outcomes."""

from collections import deque
from contextlib import closing
import json
from types import SimpleNamespace
import sqlite3

import numpy as np
import pandas as pd

import score_entry_binance_candle_calibrated_paper as paper
import score_entry_binance_candle_expanded_adaptive_paper as adaptive
import score_entry_binance_candle_expanded_exit_paper as expanded
import score_entry_binance_candle_funded_expanded_score_blend as blend
import score_entry_binance_candle_funded_factorized_score as score
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


OUT = score.OUT.with_stem("score_entry_binance_candle_funded_adaptive_threshold_replay")
SINGLE_STAGE = OUT.with_stem(OUT.stem + "_single_stage")
MINUTE = pd.Timedelta(minutes=1)
COLUMNS = ["signal_at", "timestamp", "complete_at", "market_regime", "contract", "ticker", "long_net", "short_net", *blend.HEADS, *blend.EXACT]


def row_choice(row, fields):
    long, short = (float(getattr(row, key)) for key in fields)
    side = "LONG" if long >= short else "SHORT"
    offer = SimpleNamespace(market_regime=row.market_regime, contract=row.contract, ticker=row.ticker, verdict=side,
                            probability=max(long, short), p_calibrated_long=long, p_calibrated_short=short)
    return offer, row.long_net if side == "LONG" else row.short_net


def publish(db, control, trial, row):
    signal = row.signal_at
    clock = lambda: signal + 2 * MINUTE
    earlier, before = row_choice(row, blend.HEADS)
    changed, after = row_choice(row, blend.EXACT)
    states = [paper.publish(db, cfg, offer, signal, clock, clock) for cfg, offer in ((control, earlier), (trial, changed))]
    if states != ["sealed_before_fill", "sealed_before_fill"] or expanded.direction.seal(db, trial["metadata"], signal, clock, clock) != "paired_before_fill":
        raise ValueError("The replay must register each paired prediction within its original publication window")
    ready = (row.complete_at + paper.funding.READY_LAG).ceil("h") + 5 * MINUTE
    return ready, row, before, after


def release(db, revision, record):
    ready, row, before, after = record
    key = revision, row.signal_at.isoformat()
    with db:
        db.execute("UPDATE paper_expanded_direction_pair SET original_net_pct=? WHERE revision=? AND signal_at=?",
                   (float(before), *key))
        db.execute("INSERT INTO paper_expanded_exit_outcome VALUES (?,?,?,?,?,?,?,?,?)",
                   (*key, row.contract, expanded.exits.FIXED, row.complete_at.isoformat(), "held_4h", float(after), float(after), 0))
        db.execute("INSERT INTO paper_expanded_policy_receipt VALUES (?,?,?)", (*key, ready.isoformat()))


def fixed_outcomes(db, control, trial, held, observed):
    parent = paper.position_book(db, control["metadata"]["revision"]).set_index("signal_at")
    revision = trial["metadata"]["revision"]
    fixed = paper.position_book(db, revision).drop(columns="net_pct")
    saved = pd.read_sql_query("SELECT signal_at,net_pct FROM paper_expanded_exit_outcome WHERE revision=? AND policy=?",
                              db, params=(revision, expanded.exits.FIXED))
    saved["signal_at"] = pd.to_datetime(saved.signal_at, format="ISO8601")
    fixed = fixed.join(saved.set_index("signal_at"), on="signal_at", validate="one_to_one")
    pairs = expanded.direction.paired_signals(db, trial["metadata"])
    decisions = adaptive.summarize(db, trial["metadata"], fixed, pairs, observed)
    book = fixed.loc[fixed.signal_at.isin(held)].join(pairs, on="signal_at", validate="one_to_one")
    if book.net_pct.isna().any() or book.original_net_pct.isna().any():
        raise ValueError("The archived test must settle every paired outcome by its last verification clock")
    control_book = book.loc[book.signal_at.map(parent.admitted).eq(1)].assign(
        net_pct=lambda rows: rows.original_net_pct, probability=lambda rows: rows.original_probability,
        verdict=lambda rows: rows.original_direction)
    trial_book = book.loc[book.admitted.eq(1)]
    baseline = {}
    for name, rows in (("original_55", control_book), ("expanded_55", trial_book)):
        order = adaptive.ordering.concordance(rows, ("market_regime", "verdict"))
        baseline[name] = {"paid": adaptive.audit.quality(rows)["verified"], "score_order": order,
                          "passes_forward_validation": bool(adaptive.frontier.robust_at_cost(rows) and order["ordering_supported"])}
    return {"adaptive": decisions, "fixed_policies": baseline}


def replay(seed, held, settings):
    before = score.REPLAY.BEFORE_2025 - MINUTE
    control = {"metadata": {**settings, "revision": "replay_parent", "registered_at_kst": before.isoformat()}}
    trial = {"metadata": {**settings, "revision": "replay_expanded", "parent_revision": "replay_parent", "registered_at_kst": before.isoformat()}}
    pending, decisions = deque(), []
    seed_count = len(seed)
    timeline = pd.concat([seed, held], ignore_index=True).sort_values("timestamp")
    held_signals = set(held.signal_at)
    if timeline.timestamp.shift(-1).lt(timeline.complete_at).any():
        raise ValueError("A training or test window overlaps a different paper clock")
    if not timeline.timestamp.eq(timeline.signal_at + settings["entry_delay_minutes"] * MINUTE).all():
        raise ValueError("Archived fills must follow the modeled signal delay")
    if not timeline.complete_at.eq(timeline.timestamp + settings["hold_minutes"] * MINUTE).all():
        raise ValueError("Archived positions must retain the fixed horizon")
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.executescript(paper.SCHEMA + expanded.SCHEMA)
        for row in timeline.itertuples():
            while pending and pending[0][0] < row.signal_at:
                release(db, trial["metadata"]["revision"], pending.popleft())
            pending.append(publish(db, control, trial, row))
            if row.signal_at not in held_signals:
                continue
            current = row.signal_at + 2 * MINUTE
            decision = adaptive.seal(db, trial["metadata"], row.signal_at, lambda: current, lambda: current)
            if decision["status"] != "sealed_before_fill":
                raise ValueError("Every adaptive replay decision must be locked before the same-clock fill")
            latest = decision["latest_verified_at_kst"]
            if latest is not None and pd.Timestamp(latest) >= row.signal_at:
                raise ValueError("A replay decision used cashflows that were not yet verified")
            phase = decision.get("confirmation")
            if phase and phase["latest_verified_at_kst"] and pd.Timestamp(phase["latest_verified_at_kst"]) >= row.signal_at:
                raise ValueError("A confirmation used a cashflow not yet verified before the signal")
            decisions.append({"signal_at": row.signal_at.isoformat(), "market_regime": row.market_regime, **decision})
        observed = pending[-1][0]
        while pending:
            release(db, trial["metadata"]["revision"], pending.popleft())
        audited = fixed_outcomes(db, control, trial, held_signals, observed)
    return {"seed_clocks": seed_count, "test_clocks": len(held),
            "first_candidate_rule": next((row for row in decisions if row["rule"]), None),
            "first_qualified_rule": next((row for row in decisions if row.get("confirmation", {}).get("status") == "confirmed"), None),
            "first_admitted": next((row for row in decisions if row["admitted"]), None),
            "sealed_decisions": decisions, **audited}


def replay_inputs():
    settings, hashes, _, original, pool = score.study_data()
    before_2025, calibration, test, timing = score.chronological_sets(original, pool)
    earlier_model = score.expansion.fit_label_model(before_2025, "funded_label")
    seed = blend.with_exact_heads(calibration, earlier_model)[COLUMNS]
    _, parent, _ = score.expansion.TOP.pairs.inputs(score.expansion.TOP.pairs.paper.PLAN)
    locked = expanded.load(parent["metadata"])
    if locked is None or locked["metadata"]["expanded_training_sha256"] != hashes["expanded_training_sha256"]:
        raise ValueError("Replay the production model and its out-of-time 2025 predecessor")
    gap, signature = blend.newly_priced(parent, locked)
    cases = pd.concat([blend.with_exact_heads(test, locked["model"]), gap], ignore_index=True).sort_values("timestamp")
    if cases.timestamp.shift(-1).lt(cases.complete_at).any() or cases.signal_at.lt(score.REPLAY.BEFORE_2026).any():
        raise ValueError("Validate on the same three disjoint 2026 calendars")
    if not np.isfinite(cases[["long_net", "short_net", *blend.HEADS, *blend.EXACT]]).all(axis=None):
        raise ValueError("A replay clock needs both archived directions and exact funded results")
    if set(cases.scope) != {"top_sides", "disjoint_archive", "unrecorded_disagreements"}:
        raise ValueError("The expected complete calendars and disagreement calendar must all be represented")
    return settings, {**hashes, "disagreements_sha256": signature}, timing, locked["metadata"]["revision"], seed, cases


def run():
    settings, sources, timing, expanded_revision, seed, cases = replay_inputs()
    results = {scope: {mode: replay(earlier, held[COLUMNS], settings)
                       for mode, earlier in (("cold_start", seed.iloc[:0]), ("earlier_2025_seed", seed))}
               for scope, held in cases.groupby("scope")}
    passes = {mode: all(item[mode]["adaptive"]["overall"]["passes_forward_validation"] for item in results.values())
              for mode in ("cold_start", "earlier_2025_seed")}
    earlier = {}
    if SINGLE_STAGE.is_file():
        archived = json.loads(SINGLE_STAGE.read_bytes())
        if archived["expanded_revision"] == expanded_revision and archived["sources"] == sources:
            earlier = {scope: {mode: arm["adaptive"]["overall"]["paid"] for mode, arm in versions.items()}
                       for scope, versions in archived["by_scope"].items()}
    write_json(OUT, {**settings, "status": "settled", "observed_at_kst": kst_now().isoformat(), "sources": sources,
                     "expanded_revision": expanded_revision, "fit": timing, "by_scope": results, "passes_all_samples": passes,
                     "single_stage_baseline": earlier,
                     "protocol": "Replay the same SQLite pre-fill threshold selection used in the paper scheduler. Simulate cashflow "
                                 "availability at the first hourly poll after the close and funding lag, with five minutes to verify. "
                                 "Compare an empty start and a start with earlier 2025 paid predictions. Learn from later outcomes only "
                                 "when verified before a new signal. Freeze each selected cut and wait for its separate forward "
                                 "confirmation before booking. Replay in temporary SQLite ledgers."})
    print("Production cutoff replay passing all scopes", passes, flush=True)


if __name__ == "__main__":
    run()
