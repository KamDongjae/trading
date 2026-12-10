"""Freeze paper criteria by regime and side, then measure subsequent settled trades."""
import inspect
import json

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_prefill_loss_filter as loss
from score_entry_net_policy_audit import CUTS, MIN_CALIBRATION, TARGET, kst_now
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


MIN_MONTHS = 3
LOOKBACK_MONTHS = 12
INCUMBENT = "probability"
DIRECT = "direct_probability"
DOWNSIDE = "downside_adjusted_payoff"
CELLS = [(regime, side) for regime in loss.STATES for side in loss.SIDES]
OUTPUT = loss.limits.archive.ROOT / "results/score_entry_binance_candle_adaptive_regime_replay.json"
SCHEMA = """
CREATE TABLE IF NOT EXISTS movement_score_regime_month (
    revision TEXT NOT NULL,
    month_start TEXT NOT NULL,
    registered_at TEXT NOT NULL,
    rules_json TEXT NOT NULL,
    PRIMARY KEY(revision, month_start),
    CHECK (registered_at >= month_start)
);
"""


def trial(history, field, cut):
    selected = history.loc[history[field].ge(cut)]
    months = selected.block_start.unique()
    if len(selected) < MIN_CALIBRATION or len(months) < MIN_MONTHS or not target_hit(selected.net_pct):
        return None
    reference = loss.matched_count(history, selected, INCUMBENT)
    omissions = []
    for month in months:
        remaining = selected.loc[selected.block_start.ne(month), "net_pct"]
        comparator = reference.loc[reference.block_start.ne(month), "net_pct"]
        gain = float(remaining.sum() - comparator.sum())
        if not target_hit(remaining) or (field != INCUMBENT and (gain <= 0 or remaining.lt(0).sum() > comparator.lt(0).sum())):
            return None
        omissions.append({"win_pct": float(100 * remaining.gt(0).mean()), "sum_net_pct": float(remaining.sum()), "gain_pct": gain})
    return {"field": field, "cut": float(cut), "calibration": loss.outcome(selected),
            "matched_incumbent": loss.outcome(reference), "calibration_months": len(months),
            "worst_omission_net_pct": min(item["sum_net_pct"] for item in omissions),
            "worst_omission_win_pct": min(item["win_pct"] for item in omissions),
            "worst_omission_gain_pct": min(item["gain_pct"] for item in omissions)}


def learn_cell(history):
    state = {"eligible_settled_outcomes": len(history), "observed_months": history.block_start.nunique()}
    if len(history) < MIN_CALIBRATION or state["observed_months"] < MIN_MONTHS:
        return {**state, "status": "collecting_evidence", "rule": None}
    payoff_cuts = history[DOWNSIDE].quantile(loss.QUANTILES).unique()
    grid = {INCUMBENT: CUTS, DIRECT: CUTS, DOWNSIDE: payoff_cuts}
    rules = [candidate for field, cuts in grid.items() for cut in cuts if (candidate := trial(history, field, cut)) is not None]
    chosen = max(rules, key=lambda item: (item["calibration"]["n"], item["worst_omission_net_pct"]), default=None)
    return {**state, "status": "paper_candidate" if chosen else "calibration_failed", "rule": chosen}


def learn(history):
    return {f"{regime}/{side}": learn_cell(history.loc[history.market_regime.eq(regime) & history.verdict.eq(side)])
            for regime, side in CELLS}


def revision(score_revision):
    methods = (trial, learn_cell, learn, loss.matched_count, target_hit)
    rules = (MIN_MONTHS, LOOKBACK_MONTHS, MIN_CALIBRATION, TARGET, CUTS, loss.QUANTILES, CELLS)
    return joblib.hash((score_revision, rules, [inspect.getsource(method) for method in methods]))


def ledger(db, score_meta):
    rows = pd.read_sql_query("""SELECT s.id, s.signal_at, s.fill_at AS timestamp, s.complete_at, s.settled_at,
                                 s.regime AS market_regime, s.verdict, s.ticker, s.net_pct, s.probability,
                                 q.acknowledged_at AS score_at, q.direct_probability, q.downside_adjusted_payoff
                                 FROM movement_score_evidence q JOIN movement_signal s ON s.id=q.signal_id
                                 WHERE q.revision=? AND s.revision=? AND q.acknowledged_at IS NOT NULL""",
                             db, params=(score_meta["revision"], score_meta["base_revision"])).set_index("id")
    for field in ("signal_at", "timestamp", "complete_at", "settled_at", "score_at"):
        rows[field] = pd.to_datetime(rows[field], format="ISO8601")
    rows["block_start"] = rows.signal_at.dt.to_period("M").dt.start_time
    return rows


def monthly_snapshot(db, score_plan, observed):
    meta = score_plan["metadata"]
    key = revision(meta["revision"])
    month = observed.to_period("M").start_time
    exists = db.execute("SELECT 1 FROM movement_score_regime_month WHERE revision=? AND month_start=?",
                        (key, month.isoformat())).fetchone()
    if exists:
        return key
    rows = ledger(db, meta)
    history = rows.loc[rows.settled_at.lt(month) & rows.signal_at.ge(month - pd.DateOffset(months=LOOKBACK_MONTHS))]
    snapshot = {"settled_before_month": len(history), "last_outcome_recorded_at_kst": history.settled_at.max().isoformat() if len(history) else None,
                "criteria": learn(history)}
    registered_at = max(observed, kst_now())
    db.execute("INSERT OR IGNORE INTO movement_score_regime_month VALUES(?,?,?,?)",
               (key, month.isoformat(), registered_at.isoformat(), json.dumps(snapshot)))
    db.commit()
    return key


def prospective(rows, calendar):
    selected = []
    scoped = []
    for plan in calendar:
        month = pd.Timestamp(plan["month_start_kst"])
        registered = pd.Timestamp(plan["registered_at_kst"])
        # A record is prospective only if the rule was already frozen when the scores were acknowledged.
        known = rows.loc[rows.block_start.eq(month) & rows.score_at.gt(registered)]
        scoped.append(known)
        for regime, side in CELLS:
            rule = plan["criteria"][f"{regime}/{side}"]["rule"]
            if rule is not None:
                selected.append(known.loc[known.market_regime.eq(regime) & known.verdict.eq(side) & known[rule["field"]].ge(rule["cut"])])
    empty = rows.iloc[:0]
    return pd.concat(scoped) if scoped else empty, pd.concat(selected) if selected else empty


def validation_evidence(settled, calendar):
    research = {}
    for regime, side in CELLS:
        cell = f"{regime}/{side}"
        subset = settled.loc[settled.market_regime.eq(regime) & settled.verdict.eq(side)]
        evidence = loss.report(subset)
        enough = evidence["one_position"]["n"] >= MIN_CALIBRATION and subset.block_start.nunique() >= 2
        status = "collecting_forward_evidence"
        if enough:
            status = "passed_forward_check" if evidence["stability"] else "failed_forward_check"
        months = {}
        for snapshot in calendar:
            rule = snapshot["criteria"][cell]["rule"]
            if rule is None:
                continue
            month = pd.Timestamp(snapshot["month_start_kst"])
            frame = subset.loc[subset.block_start.eq(month)]
            months[month.strftime("%Y-%m")] = {"calibration_settlements": rule["calibration"],
                                                "subsequent_settlements": loss.outcome(frame)}
        research[cell] = {"status": status, "out_of_sample": evidence["one_position"], "months_with_rules": months}
    return research


def summarize(db, score_plan, policy_revision):
    current = ledger(db, score_plan["metadata"])
    history = db.execute("""SELECT month_start, registered_at, rules_json FROM movement_score_regime_month
                           WHERE revision=? ORDER BY month_start""", (policy_revision,)).fetchall()
    snapshots = [{"month_start_kst": month, "registered_at_kst": registered, **json.loads(info)} for month, registered, info in history]
    covered, admitted = prospective(current, snapshots)
    mature = covered.loc[covered.net_pct.notna()]
    settled = admitted.loc[admitted.net_pct.notna()]
    return {"revision": policy_revision, "latest_month": snapshots[-1] if snapshots else None,
            "snapshots_frozen": len(snapshots), "scored_after_their_monthly_snapshot": len(covered),
            "scored_outside_snapshot_coverage": len(current) - len(covered), "would_admit_paper": len(admitted),
            "pending_selected_four_hour_outcomes": len(admitted) - len(settled),
            "prospective_admissions": loss.report(settled),
            "same_eligible_clocks_fixed_55": loss.report(mature.loc[mature.probability.ge(TARGET)]),
            "same_eligible_clocks_direct_55": loss.report(mature.loc[mature.direct_probability.ge(TARGET)]),
            "forward_validation_by_regime_and_side": validation_evidence(settled, snapshots)}


def historical_scores(base_plan, score_plan, *, require_registered_book=True):
    direct = loss.direct
    limits = loss.limits
    movements = loss.movement
    offers, _, _, fingerprint = direct.coverage.candidate_book()
    if require_registered_book and fingerprint != base_plan["metadata"]["clock_book_fingerprint"]:
        raise ValueError("The adaptive replay must use the registered historical clock book")
    raw, frames, lookup, coverage = direct.minute.load_quote_windows(offers, market_contract=limits.confirmation.MARKET)
    complete, _, _ = movements.assemble(raw, frames, lookup)
    quotes = direct.prefill_inputs(complete, frames)
    later = quotes.loc[quotes.signal_at.ge(movements.CALIBRATION)]
    with threadpool_limits(limits=4):
        original = movements.score_direction(base_plan["models"], later)
        scored = direct.choose_direction(later, original[["long_probability", "short_probability"]])
        probabilities = direct.direct_probabilities(score_plan["direct"], later, direct.BASE_FEATURES)
        scored[DIRECT] = probabilities.long_probability.where(scored.verdict.eq("LONG"), probabilities.short_probability)
        scored = pd.concat([loss.score_payoff(score_plan["payoffs"][side], scored.loc[scored.verdict.eq(side)], side) for side in loss.SIDES])
    scored["score_at"] = scored.timestamp - pd.Timedelta(minutes=limits.PREFILL_LEAD_MINUTES)
    scored["settled_at"] = scored.complete_at
    return scored, fingerprint, coverage


def historical(base_plan, score_plan, *, require_registered_book=True):
    scored, fingerprint, coverage = historical_scores(base_plan, score_plan, require_registered_book=require_registered_book)
    future = scored.loc[scored.signal_at.ge(loss.limits.END)]
    calendar = []
    for month in sorted(future.block_start.unique()):
        settled = scored.loc[scored.settled_at.lt(month) & scored.signal_at.ge(month - pd.DateOffset(months=LOOKBACK_MONTHS))]
        calendar.append({"month_start_kst": month.isoformat(), "registered_at_kst": month.isoformat(),
                         "last_outcome_recorded_at_kst": settled.settled_at.max().isoformat() if len(settled) else None,
                         "criteria": learn(settled)})
    covered, chosen = prospective(future, calendar)
    outcomes = {"monthly_rules": loss.report(chosen), "incumbent_55": loss.report(covered.loc[covered.probability.ge(TARGET)]),
                "fixed_direction_direct_55": loss.report(covered.loc[covered.direct_probability.ge(TARGET)])}
    registered_book = base_plan["metadata"]["clock_book_fingerprint"]
    output = OUTPUT if fingerprint == registered_book else OUTPUT.with_stem(OUTPUT.stem + "_refreshed")
    write_json(output, {"stage": "historical_replay_of_prospective_monthly_regime_criteria", "score_revision": score_plan["metadata"]["revision"],
                        "policy_revision": revision(score_plan["metadata"]["revision"]), "clock_book_fingerprint": fingerprint,
                        "registered_clock_book_fingerprint": registered_book,
                        "quote_coverage": coverage, "calendar": calendar, "results": outcomes,
                        "forward_validation_by_regime_and_side": validation_evidence(chosen, calendar),
                        "protocol": ("Use fixed models trained before July 2025. For each month, determine rules solely from historical "
                                     "outcomes completed before the month began. Reconstruct the one-minute-before-fill scores from closed "
                                     "minute quotes. The replay treats an archival four-hour outcome as available at its close. The live "
                                     "paper run instead uses its actual durable settlement timestamp, and never imports historical outcomes. "
                                     "All policies keep the same directions, fees, five-minute modeled entry and four-hour hold.")})
    for name, result in outcomes.items():
        sample = result["one_position"]
        print(name, sample["n"], sample["wins"], round(sample["sum_net_pct"], 2), flush=True)
