"""Freeze and record comparable Binance paper scores before their shared fill."""
import inspect
import json
import time

import joblib
import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_direct_regime as direct
import score_entry_binance_candle_prefill_loss_filter as loss
import score_entry_binance_marginal_confirmation_shadow as quotes
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order


limits = direct.limits
PLAN = limits.archive.CACHE / "binance_candle_fixed_direction_scores_forward.joblib"
LEAD = pd.Timedelta(minutes=limits.PREFILL_LEAD_MINUTES)
MINUTE = pd.Timedelta(minutes=1)
SCHEMA = """
CREATE TABLE IF NOT EXISTS movement_score_evidence (
    revision TEXT NOT NULL,
    signal_id INTEGER NOT NULL REFERENCES movement_signal(id),
    fill_at TEXT NOT NULL,
    available_at TEXT NOT NULL,
    acknowledged_at TEXT,
    direct_probability REAL NOT NULL,
    downside_adjusted_payoff REAL NOT NULL,
    PRIMARY KEY(revision, signal_id),
    CHECK (direct_probability >= 0 AND direct_probability <= 1),
    CHECK (acknowledged_at >= available_at AND acknowledged_at < fill_at)
);
"""


def recipe():
    methods = (direct.fit_direct, direct.direct_probabilities, direct.prefill_inputs, loss.fit_payoff,
               loss.score_payoff, loss.directional_inputs, evaluate)
    return joblib.hash((LEAD, direct.BASE_FEATURES, loss.FEATURES, [inspect.getsource(method) for method in methods]))


def load(base_plan, path=PLAN):
    if not path.is_file():
        return None
    saved = joblib.load(path)
    if saved["metadata"]["recipe"] != recipe() or saved["metadata"]["base_revision"] != base_plan["metadata"]["revision"]:
        raise ValueError("The frozen scores do not match the registered base and current score recipe")
    return saved


def register(base_plan, path=PLAN):
    saved = load(base_plan, path)
    if saved is not None:
        return saved
    proof = json.loads(loss.OUTPUT.read_text(encoding="utf-8"))
    movement = direct.movement
    offers, _, revisions, fingerprint = direct.coverage.candidate_book()
    if (revisions != proof["candle_revisions"] or fingerprint != proof["candidate_fingerprint"]
            or fingerprint != base_plan["metadata"]["clock_book_fingerprint"]):
        raise ValueError("The archived score and the paper clock book must have the same source")
    raw, frames, lookup, _ = direct.minute.load_quote_windows(offers, market_contract=limits.confirmation.MARKET)
    complete, _, _ = movement.assemble(raw, frames, lookup)
    paired = direct.prefill_inputs(complete, frames)
    training = paired.loc[paired.complete_at.lt(movement.CALIBRATION)]
    holdout = paired.loc[paired.signal_at.ge(limits.END)]
    with threadpool_limits(limits=4):
        classifier = direct.fit_direct(training, direct.BASE_FEATURES)
        payoffs = {side: loss.fit_payoff(training, side) for side in loss.SIDES}
        base = movement.score_direction(base_plan["models"], holdout)
        probabilities = direct.direct_probabilities(classifier, holdout, direct.BASE_FEATURES)
        chosen = direct.choose_direction(holdout, base[["long_probability", "short_probability"]])
        chosen["base_probability"] = chosen.probability
        chosen["reference_probability"] = probabilities.long_probability.where(chosen.verdict.eq("LONG"), probabilities.short_probability)
        scored = pd.concat([loss.score_payoff(payoffs[side], chosen.loc[chosen.verdict.eq(side)], side) for side in loss.SIDES])
    fixed = loss.report(scored.loc[scored.reference_probability.ge(TARGET)])["one_position"]
    comparison = loss.ranking_trial(scored.loc[scored.market_regime.eq("up")])
    if fixed != proof["causal_2026"]["fixed_probability_55_on_unchanged_direction"]["one_position"] or comparison != proof["slot_matched_rank_diagnostic"]["2026"]["up"]:
        raise ValueError("The saved scores must reproduce the historical 55% and rising-market results")
    identity = recipe()
    base_revision = base_plan["metadata"]["revision"]
    metadata = {"revision": joblib.hash((identity, base_revision, classifier, payoffs)), "recipe": identity,
                "base_revision": base_revision, "registered_at_kst": kst_now().isoformat(), "training_records": len(training),
                "training_outcomes_before_kst": movement.CALIBRATION.isoformat(), "archived_fixed_direction_check": fixed,
                "archived_upside_loss_weighted_check": comparison["alternatives"]["downside_adjusted_payoff"]["outcome"]}
    return quotes.save_once(path, {"metadata": metadata, "direct": classifier, "payoffs": payoffs})


def evaluate(plan, row, ticker_close, market_close):
    data = json.loads(row["features"])
    prices = np.array([row["anchor_price"], ticker_close, data["market_anchor_price"], market_close], dtype=float)
    if not (np.isfinite(prices).all() and (prices > 0).all()):
        raise ValueError("A prefill reference price for the score is unusable")
    t2, t4, m2, m4 = prices
    change = 100 * (t4 / t2 - 1)
    shock = {"surge": 1, "crash": -1}.get(row["regime"], 0)
    features = direct.movement.movement_inputs(pd.DataFrame([data])).assign(
        prefill_move_pct=change, prefill_market_pct=100 * (m4 / m2 - 1), prefill_move_aligned_with_shock_pct=change * shock)
    side = row["verdict"]
    with threadpool_limits(limits=1):
        direct_score = direct.direct_probabilities(plan["direct"], features, direct.BASE_FEATURES).iloc[0][f"{side.lower()}_probability"]
        payoff = loss.score_payoff(plan["payoffs"][side], features, side).downside_adjusted_payoff.iat[0]
    if not np.isfinite([direct_score, payoff]).all():
        raise ValueError("The fixed-direction score contains an invalid result")
    return float(direct_score), float(payoff)


def record(db, plan, row, now, fetch, exchange_clock):
    meta = plan["metadata"]
    fill = pd.Timestamp(row["fill_at"])
    ready = fill - LEAD
    if row["published_at"] is None or row["signal_at"] <= meta["registered_at_kst"] or not ready <= now < fill:
        return False
    contract = row["contract"]
    market = limits.confirmation.MARKET
    ticker_close = fetch(contract, ready - MINUTE, 1, now).close.iat[0]
    market_close = ticker_close if contract == market else fetch(market, ready - MINUTE, 1, now).close.iat[0]
    probability, payoff = evaluate(plan, row, ticker_close, market_close)
    db.execute("INSERT OR IGNORE INTO movement_score_evidence VALUES(?,?,?,?,NULL,?,?)",
               (meta["revision"], row["id"], row["fill_at"], ready.isoformat(), probability, payoff))
    db.commit()
    sealed = max(kst_now(), exchange_clock())
    if not ready <= sealed < fill:
        return False
    acknowledged = db.execute("""UPDATE movement_score_evidence SET acknowledged_at=?
                             WHERE revision=? AND signal_id=? AND acknowledged_at IS NULL""",
                             (sealed.isoformat(), meta["revision"], row["id"]))
    db.commit()
    return bool(acknowledged.rowcount)


def poll(db, plan, fetch, exchange_clock):
    meta = plan["metadata"]
    row = db.execute("""SELECT s.* FROM movement_signal s LEFT JOIN movement_score_evidence q
                        ON q.signal_id=s.id AND q.revision=? WHERE s.revision=? AND s.published_at IS NOT NULL
                        AND s.signal_at>? AND s.fill_at>? AND q.acknowledged_at IS NULL
                        ORDER BY s.signal_at DESC LIMIT 1""", (meta["revision"], meta["base_revision"],
                                                              meta["registered_at_kst"], kst_now().isoformat())).fetchone()
    if row is None:
        return {}
    fill = pd.Timestamp(row["fill_at"])
    delay = (fill - LEAD - kst_now()).total_seconds()
    if delay > 0:
        time.sleep(delay + .25)
    for attempt in range(2):
        try:
            return {"recorded": record(db, plan, row, kst_now(), fetch, exchange_clock)}
        except (KeyError, ValueError, RuntimeError, requests.RequestException) as error:
            if attempt or kst_now() + pd.Timedelta(seconds=2) >= fill:
                return {"recorded": False, "error": type(error).__name__, "detail": str(error)}
            time.sleep(2)


def summarize(db, plan, rows, now, status):
    if plan is None:
        return {"status": status}
    meta = plan["metadata"]
    scores = pd.read_sql_query("""SELECT signal_id AS id, direct_probability, downside_adjusted_payoff
                                 FROM movement_score_evidence WHERE revision=? AND acknowledged_at IS NOT NULL""",
                               db, params=(meta["revision"],))
    due = rows.loc[rows.published_at.notna() & rows.signal_at.gt(meta["registered_at_kst"])
                   & pd.to_datetime(rows.fill_at, format="ISO8601").le(now)]
    paired = rows.loc[rows.net_pct.notna()].merge(scores, on="id", validate="one_to_one")
    paired["timestamp"] = pd.to_datetime(paired.fill_at, format="ISO8601")
    paired["complete_at"] = pd.to_datetime(paired.complete_at, format="ISO8601")
    paired["block_start"] = pd.to_datetime(paired.signal_at, format="ISO8601").dt.to_period("M").dt.start_time
    paired["market_regime"] = paired.regime
    order = ["probability", "direct_probability", "downside_adjusted_payoff"]
    fields = ("block_start", "verdict")
    scoped = {state: paired.loc[paired.market_regime.eq(state)] for state in loss.STATES}
    return {"status": status, "plan": meta, "recorded_before_fill": len(scores), "settled_on_common_clocks": len(paired),
            "expired_without_score": int((~due.id.isin(scores.id)).sum()),
            "settled_by_regime": {state: len(sample) for state, sample in scoped.items()},
            "same_direction_incumbent_fixed_55": loss.report(paired.loc[paired.probability.ge(TARGET)]),
            "same_direction_direct_fixed_55": loss.report(paired.loc[paired.direct_probability.ge(TARGET)]),
            "rank_order_on_same_outcomes": {state: {field: score_win_order(sample, field, fields) for field in order}
                                            for state, sample in scoped.items()}}
