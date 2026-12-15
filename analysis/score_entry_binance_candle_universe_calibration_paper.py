"""Record independent four-hour paper outcomes for both calibrated candidate menus."""

import argparse
from hashlib import sha256
import json
import sqlite3

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_adaptive_paper as adaptive
import score_entry_binance_candle_calibrated_sides_paper as directional
import score_entry_binance_candle_forward as storage
import score_entry_binance_candle_funded_liquidity_loss_score as liquidity
from score_entry_net_policy_audit import ROOT, kst_now


PLAN = ROOT / "results/.cache/binance_universe_calibration_paper.joblib"
COSTS = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
ARMS = ("fixed", "full")
SIDE_HEADS = {"LONG": "p_calibrated_long", "SHORT": "p_calibrated_short"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_calibrated_universe_pair (
    revision TEXT NOT NULL,
    expanded_revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    decided_at TEXT NOT NULL CHECK (decided_at >= signal_at),
    PRIMARY KEY (revision, signal_at),
    FOREIGN KEY (expanded_revision, signal_at) REFERENCES paper_expanded_direction_pair(revision, signal_at)
);
"""


def identity(meta):
    data = {key: value for key, value in meta.items() if key != "revision"}
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()[:32]


def load(expanded, path=PLAN):
    if not path.is_file():
        return None
    import joblib

    meta = joblib.load(path)["metadata"]
    if (meta["revision"] != identity(meta) or meta["expanded_revision"] != expanded["revision"]
            or any(meta[key] != expanded[key] for key in COSTS) or meta["features"] != expanded["features"]
            or set(meta["curves"]) != set(ARMS)):
        raise ValueError("The paper curves must match the registered exact-label model and costs")
    for arm in ARMS:
        fit = meta["training"][arm]
        coefficients = np.asarray(meta["curves"][arm], dtype=float)
        if (not pd.Timestamp(fit["latest_exit_kst"]) < pd.Timestamp(fit["cutoff_kst"]) < pd.Timestamp(meta["registered_at_kst"])
                or coefficients.shape != (2,) or not np.isfinite(coefficients).all() or coefficients[1] <= 0.):
            raise ValueError("Each paper curve needs a positive slope fitted before validation")
    return meta


def register(path=PLAN, *, now=kst_now):
    import score_entry_binance_candle_expanded_exit_paper as expanded_paper
    import score_entry_binance_candle_funded_extreme_paired_training as paired

    _, parent, _ = paired.TOP.pairs.inputs(paired.TOP.pairs.paper.PLAN)
    expanded = expanded_paper.load(parent["metadata"])
    if expanded is None:
        raise ValueError("Register the exact-label model before its comparison arms")
    timing = expanded["metadata"]
    if path.is_file():
        return load(timing, path)
    full_raw, fixed_raw = paired.CALIBRATION.OUT.read_bytes(), paired.OUT.read_bytes()
    full, fixed = json.loads(full_raw), json.loads(fixed_raw)
    full_hash, fixed_hash = sha256(full_raw).hexdigest(), sha256(fixed_raw).hexdigest()
    if (any(item["status"] != "settled" or item["expanded_revision"] != timing["revision"]
            or any(item[key] != timing[key] for key in COSTS) for item in (full, fixed))
            or fixed["sources"]["calibration_sha256"] != full_hash):
        raise ValueError("Register the same two frozen curves that produced the paid same-clock studies")
    curves = {"fixed": fixed["training"]["fixed_calibration"]["coefficients"], "full": full["calibration_models"]["monotone"]["coefficients"]}
    meta = {**{key: timing[key] for key in COSTS}, "features": timing["features"], "expanded_revision": timing["revision"],
            "registered_at_kst": now().isoformat(), "curves": curves, "training": {"fixed": fixed["training"]["time"], "full": full["fit"]},
            "sources": {"full_calibration_sha256": full_hash, "paired_calibration_sha256": fixed_hash}}
    meta["revision"] = identity(meta)
    storage.save_once(path, {"metadata": meta})
    return load(timing, path)


def revision(meta, arm):
    return f"{meta['revision']}-{arm}"


def adjusted(raw, coefficients):
    offset, slope = coefficients
    return float(expit(offset + slope * logit(np.clip(raw, 1e-6, 1. - 1e-6))))


def top_directions(book):
    leaders = {}
    for side, head in SIDE_HEADS.items():
        rows = book.sort_values(["signal_at", head, "contract"], ascending=[True, False, True]).drop_duplicates("signal_at")
        leaders[side] = rows.assign(verdict=side, probability=rows[head])
    return leaders


def side_revision(meta, side):
    return directional.revision(revision(meta, "full"), side)


def publish(db, meta, model, closed, signal, now, exchange_clock, *, rank_plan=None):
    key = meta["revision"], signal.isoformat()

    def saved():
        return db.execute("SELECT decided_at FROM paper_calibrated_universe_pair WHERE revision=? AND signal_at=?", key).fetchone()

    existing = saved()
    if existing is not None:
        return {"status": "sealed_before_fill", "decided_at_kst": existing["decided_at"]}
    parent = db.execute("""SELECT s.*,p.paired_at FROM calibrated_paper_signal s JOIN paper_expanded_direction_pair p
                            ON p.revision=s.revision AND p.signal_at=s.signal_at
                            WHERE s.revision=? AND s.signal_at=? AND s.sealed_at<=p.paired_at AND p.paired_at<s.fill_at""",
                        (meta["expanded_revision"], key[1])).fetchone()
    if parent is None or not pd.Timestamp(meta["registered_at_kst"]) < signal <= now() < pd.Timestamp(parent["fill_at"]):
        return {"status": "outside_publication_window"}
    if (closed.empty or not closed.signal_at.eq(signal).all() or not closed.market_regime.eq(parent["market_regime"]).all()
            or not closed.contract.is_unique or parent["contract"] not in set(closed.contract)):
        raise ValueError("The full-book comparison needs the same closed candidates as its paired forecast")
    with threadpool_limits(limits=1):
        joint = model.predict_proba(closed[meta["features"]])
    if not np.isfinite(joint).all() or not np.allclose(joint.sum(axis=1), 1., rtol=0., atol=1e-10):
        raise ValueError("The full-book scan returned invalid exact-label probabilities")
    book = closed[["signal_at", "market_regime", "contract", "ticker"]].assign(
        p_calibrated_long=joint[:, 1], p_calibrated_short=joint[:, 2], probability=joint[:, 1:].max(axis=1),
        verdict=np.where(joint[:, 1] >= joint[:, 2], "LONG", "SHORT"))
    leader = book.sort_values(["probability", "contract"], ascending=[False, True]).iloc[0]
    fixed = book.loc[book.contract.eq(parent["contract"])].iloc[0]
    if (not np.allclose((fixed.p_calibrated_long, fixed.p_calibrated_short), (parent["p_long"], parent["p_short"]), rtol=0., atol=1e-10)
            or fixed.verdict != parent["verdict"]):
        raise ValueError("The full-book scan must reproduce both raw incumbent scores")
    side_choices = {side: rows.iloc[0] for side, rows in top_directions(book).items()}
    checked = max(exchange_clock(), pd.Timestamp(parent["paired_at"]))
    rank_scan = None
    with db:
        db.execute("BEGIN IMMEDIATE")
        decided = max(now(), checked)
        if decided >= pd.Timestamp(parent["fill_at"]):
            return {"status": "missed_paper_fill"}
        created = db.execute("INSERT OR IGNORE INTO paper_calibrated_universe_pair VALUES (?,?,?,?)",
                             (key[0], meta["expanded_revision"], key[1], decided.isoformat())).rowcount
        if created:
            for arm, row in (("fixed", fixed), ("full", leader)):
                confidence = adjusted(row.probability, meta["curves"][arm])
                key_arm = revision(meta, arm)
                db.execute("""INSERT INTO calibrated_paper_signal
                           (revision,signal_at,fill_at,complete_at,market_regime,contract,ticker,verdict,probability,p_long,p_short,sealed_at,admitted)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,? AND NOT EXISTS (SELECT 1 FROM calibrated_paper_signal prior
                                  WHERE prior.revision=? AND prior.admitted=1 AND prior.signal_at<? AND prior.complete_at>?))""",
                           (key_arm, key[1], parent["fill_at"], parent["complete_at"], row.market_regime, row.contract, row.ticker,
                            row.verdict, confidence, float(row.p_calibrated_long), float(row.p_calibrated_short), decided.isoformat(), int(confidence >= meta["score_floor"]),
                            key_arm, key[1], parent["fill_at"]))
            db.executemany("""INSERT INTO calibrated_paper_signal
                           (revision,signal_at,fill_at,complete_at,market_regime,contract,ticker,verdict,probability,p_long,p_short,sealed_at,admitted)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,0)""",
                           [(side_revision(meta, side), key[1], parent["fill_at"], parent["complete_at"], row.market_regime,
                             row.contract, row.ticker, side, float(row.probability), float(row.p_calibrated_long),
                             float(row.p_calibrated_short), decided.isoformat()) for side, row in side_choices.items()])
            if rank_plan is not None:
                import score_entry_binance_candle_leader_rank_paper as leader_rank

                db.execute("SAVEPOINT rank_two")
                try:
                    rank_scan = leader_rank.publish(db, rank_plan, book, side_choices, parent, signal, decided, now)
                except (KeyError, TypeError, ValueError, sqlite3.Error) as error:
                    db.execute("ROLLBACK TO rank_two")
                    rank_scan = {"status": "unavailable", "detail": str(error)}
                finally:
                    db.execute("RELEASE rank_two")
        entry = saved()
    return {"status": "sealed_before_fill", "decided_at_kst": entry["decided_at"], "rank_comparison": rank_scan}


def side_summary(books, timing, observed):
    for side, book in books.items():
        if (book.admitted.ne(0).any() or not book.probability.eq(book[f"p_{side.lower()}"]).all()
                or not book.sealed_at.lt(book.timestamp).all()):
            raise ValueError("Record each directional head as an observation before its fill")
    report = directional.summarize(books, timing, observed, {"status": "raw_directional_scores"})
    recent = {}
    for side, rows in books.items():
        if len(rows):
            row = rows.iloc[-1]
            recent[side] = {"signal_at": row.signal_at.isoformat(), "contract": row.contract, "raw_probability": float(row.probability)}
    return {**report, "recent": recent}


def summarize(db, meta, paired_funded, observed):
    raw = pd.read_sql_query("SELECT signal_at,decided_at FROM paper_calibrated_universe_pair WHERE revision=?",
                            db, params=(meta["revision"],))
    for column in raw.columns:
        raw[column] = pd.to_datetime(raw[column], format="ISO8601")
    raw = raw.set_index("signal_at").sort_index()
    arms = {name: frame.set_index("signal_at").sort_index() for name, frame in paired_funded.items()}
    clock_fields = ["timestamp", "complete_at", "market_regime", "sealed_at"]
    if (any(not frame.index.equals(raw.index) for frame in arms.values()) or not arms["fixed"][clock_fields].equals(arms["full"][clock_fields])
            or not (raw.decided_at.eq(arms["full"].sealed_at) & raw.decided_at.lt(arms["full"].timestamp)).all()):
        raise ValueError("Each calibrated comparison must have the same paired pre-fill clock")

    def metrics(fixed, full):
        sample = {}
        verified_pairs = fixed.net_pct.notna() & full.net_pct.notna()
        for name, rows in (("fixed", fixed), ("full", full)):
            picked = rows.loc[rows.admitted.eq(1)]
            if picked.complete_at.shift().gt(picked.timestamp).any() or not picked.probability.ge(meta["score_floor"]).all():
                raise ValueError("Each calibrated arm must follow the fixed floor and a single four-hour slot")
            due = picked.loc[picked.complete_at.le(observed)]
            paid = due.dropna(subset=["net_pct"])
            scores = adaptive.ordering.concordance(adaptive.audit.BOOK(rows).dropna(subset=["net_pct"]), ("market_regime", "verdict"))
            scored = rows.loc[verified_pairs]
            squared_error = (scored.probability - scored.net_pct.gt(0.)).pow(2)
            sample[name] = {"admitted": len(picked), "awaiting_four_hours": len(picked) - len(due), "unverified": len(due) - len(paid),
                            "paid": adaptive.audit.quality(paid)["verified"], "score_order": scores,
                            "same_clock_brier": float(squared_error.mean()) if len(scored) else None}
        full_due = full.loc[full.admitted.eq(1) & full.complete_at.le(observed)]
        control = fixed.loc[full_due.index]
        comparison = liquidity.contrast(full_due, control) if len(full_due) and full_due.net_pct.notna().all() and control.net_pct.notna().all() else None
        passed = bool(comparison and comparison["passes_profit_win_floor_and_month_omissions"] and adaptive.frontier.robust_at_cost(full_due)
                      and sample["full"]["score_order"]["ordering_supported"])
        return {"paired_signals": len(full), "funded_pairs": int((fixed.net_pct.notna() & full.net_pct.notna()).sum()),
                **sample, "same_clock_comparison": comparison, "passes_forward_validation": passed}

    fixed, full = arms["fixed"], arms["full"]
    last = full.index.max()
    recent = None if pd.isna(last) else {"signal_at": last.isoformat(), "decided_at": raw.at[last, "decided_at"].isoformat(),
                                        **{name: {key: rows.at[last, key] for key in ("contract", "verdict", "probability")}
                                           for name, rows in arms.items()}}
    return {"status": "observing", "revision": meta["revision"], "registered_at_kst": meta["registered_at_kst"],
            "decisions_before_fill": len(raw), "recent": recent, "overall": metrics(fixed, full),
            "by_regime": {state: metrics(fixed.loc[fixed.market_regime.eq(state)], full.loc[full.market_regime.eq(state)]) for state in adaptive.STATES}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(register(), allow_nan=False))
