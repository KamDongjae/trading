"""Replay six-hour joint direction reviews without using outcomes before funding verification."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_paper_costs as funding
import score_entry_binance_candle_funded_joint_reliability as archive
import score_entry_binance_candle_joint_direction_policy as policy
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


CHOICE, PRIOR, SCORE = archive.CHOICE, archive.PRIOR, archive.SCORE
SHADOW, AUDIT = archive.SHADOW, policy.AUDIT
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_joint_policy_replay")
FIELDS = [*CHOICE.CLOCK, "long_contract", "short_contract", "long_ticker", "short_ticker", "long_probability",
          "short_probability", *SHADOW.FIELDS, *CHOICE.PAYOFFS]
SEAL_DELAY = pd.Timedelta(minutes=2)
VERIFY_DELAY = pd.Timedelta(minutes=5)


def load_tapes():
    parent = joblib.load(SHADOW.universe.PLAN)["metadata"]
    plan = SHADOW.load(parent)
    if plan is None:
        raise ValueError("Register the joint paired score before replaying its prospective policy")
    meta = plan["metadata"]
    source, early = (path.read_bytes() for path in (PRIOR.OUT, archive.CONTEXT.rare.OUT))
    directional_sha, early_sha = (sha256(raw).hexdigest() for raw in (source, early))
    if (meta["directional_source_sha256"], meta["replay_sha256"]) != (directional_sha, early_sha):
        raise ValueError("The replay needs the funded pair sources of the registered joint score")
    settings, supplement = map(json.loads, (source, early))
    costs = SHADOW.universe.COSTS
    if any(any(tape[key] != meta[key] for key in (*costs, "expanded_revision")) for tape in (settings, supplement)):
        raise ValueError("Both archives must retain the registered trading terms")
    paid = archive.CONTEXT.observations(settings, supplement)
    paired = CHOICE.pair(CHOICE.rescore.inputs(paid))
    prior, test = (paired.loc[paired.calendar.eq(PRIOR.CALENDARS[0])], paired.loc[paired.calendar.isin(PRIOR.CALENDARS[1:])])
    cutoff = SCORE.REPLAY.BEFORE_2026
    if SCORE.fit_receipt(prior, cutoff) != meta["fit"] or set(test.calendar) != set(PRIOR.CALENDARS[1:]) or test.signal_at.lt(cutoff).any():
        raise ValueError("The live fitted score must precede the two unchanged 2026 calendars")
    earlier, fit_receipts = archive.historical_predictions(prior)
    held = CHOICE.forecast(plan["model"], test)
    published = PRIOR.PARSE(pd.DataFrame(supplement["predictions"])).set_index("signal_at").sort_index()
    match = held.set_index("signal_at").loc[published.index]
    if (not match[["long_contract", "short_contract", *CHOICE.PAYOFFS]].equals(published[["long_contract", "short_contract", *CHOICE.PAYOFFS]])
            or not np.allclose(match[list(SHADOW.FIELDS)], published[list(SHADOW.FIELDS)], atol=1e-10, rtol=0.)):
        raise ValueError("Replay the sealed registered direction score on the original paid clocks")
    sources = {"directional_sha256": directional_sha, "supplement_sha256": early_sha, "model_sha256": meta["model_sha256"]}
    return settings, meta, sources, fit_receipts, earlier[FIELDS], held[FIELDS]


def prepared(frame, meta):
    if (not frame.signal_at.is_unique or frame.timestamp.shift(-1).lt(frame.complete_at).any()
            or not frame.timestamp.eq(frame.signal_at + pd.Timedelta(minutes=meta["entry_delay_minutes"])).all()
            or not frame.complete_at.eq(frame.timestamp + pd.Timedelta(minutes=meta["hold_minutes"])).all()
            or not np.isfinite(frame[[*SHADOW.FIELDS, *CHOICE.PAYOFFS]].to_numpy(dtype=float)).all()):
        raise ValueError("Each archived observation needs its preserved non-overlapping clock and paid outcomes")
    ready = (frame.complete_at + funding.READY_LAG).dt.ceil("h") + VERIFY_DELAY
    return frame.assign(decided_at=frame.signal_at + SEAL_DELAY, ready_at=ready)


def seal(db, revision, meta, row):
    key = row.signal_at.isoformat()
    sealed = row.decided_at.isoformat()
    forecast = json.dumps({name: getattr(row, name) for name in SHADOW.FIELDS}, allow_nan=False)
    db.execute("INSERT INTO paper_calibrated_universe_pair VALUES (?,?,?,?)",
               (meta["universe_revision"], meta["expanded_revision"], key, sealed))
    db.execute("INSERT INTO paper_calibrated_joint_direction VALUES (?,?,?,?,?,?,?,?)",
               (revision, meta["universe_revision"], key, row.timestamp.isoformat(), sealed, row.long_contract, row.short_contract, forecast))


def alignment(positions):
    ordering = SCORE.REPLAY.concordance(positions, ("market_regime", "verdict"))
    robust = CHOICE.STUDY.frontier.robust_at_cost(positions)
    return {"score_order": ordering, "passes_55_profit_and_score": bool(robust and ordering["ordering_supported"])}


def summarize(db, revision, tape, held, reviews, observed):
    realized = policy.realized(db, revision, tape, observed, observed)
    admissions = pd.read_sql_query("SELECT signal_at,verdict,probability FROM paper_joint_policy_admission WHERE revision=?", db, params=(revision,))
    admissions["signal_at"] = pd.to_datetime(admissions.signal_at, format="ISO8601")
    booked = held.merge(admissions, on="signal_at", validate="one_to_one")
    booked = booked.assign(net_pct=booked.long_net_pct.where(booked.verdict.eq("LONG"), booked.short_net_pct))
    if len(booked) != realized["paid"]["n"] or not np.isclose(booked.net_pct.sum(), realized["paid"]["sum_net_pct"]):
        raise ValueError("Every replay admission must match a verified quote and funding payment")
    raw = CHOICE.choose(held, "raw", TARGET, False)
    base = AUDIT.quality(AUDIT.execute(raw.loc[raw.admitted], "probability"))["verified"]
    outcomes = {}
    for state in policy.STATES:
        phases = [(stamp, entry["by_regime"][state]) for stamp, entry in reviews]
        outcomes[state] = {"first_candidate_at_kst": next((stamp for stamp, row in phases if row["rule"]), None),
                           "first_confirmed_at_kst": next((stamp for stamp, row in phases if row["status"] == "confirmed"), None),
                           "confirmation_failed_blocks": sum(row["status"] == "confirmation_failed" for _, row in phases),
                           "last_state": phases[-1][1], "paid": realized["by_regime"][state],
                           **alignment(booked.loc[booked.market_regime.eq(state)])}
    return {"review_blocks": len(reviews), "test_clocks": len(held), "seed_clocks": len(tape) - len(held),
            "policy_admissions": realized["admitted"], "unverified_due": realized["unverified_due"],
            "paid": realized["paid"], "raw_55": base, **alignment(booked), "by_regime": outcomes}


def replay(seed, test, meta):
    revision = meta["revision"]
    tape = prepared(pd.concat([seed, test], ignore_index=True).sort_values("signal_at", ignore_index=True), meta)
    held = tape.loc[tape.signal_at.isin(test.signal_at)]
    start = held.signal_at.min().floor("6h") + SEAL_DELAY
    end = (held.ready_at.max() - SEAL_DELAY).ceil("6h") + SEAL_DELAY
    reviews = []
    checked = pd.date_range(start, end, freq="6h")
    receipts = {time: rows for time, rows in tape.groupby("ready_at", sort=True)}
    publication = {row.decided_at: row for row in tape.itertuples(index=False)}
    admission = {row.decided_at: tape.iloc[[index]].assign(**dict.fromkeys(CHOICE.PAYOFFS, np.nan))
                 for index, row in held.iterrows()}
    timeline = sorted(set(checked) | receipts.keys() | publication.keys())
    review_times = set(checked)
    proof = policy.proof
    proofs = {}

    def repeated_proof(offers, rule, *, qualifying_only=False):
        # Forecasts and receipts are immutable within a replay. Repeated review clocks can have identical inputs.
        inputs = offers[["signal_at", "verified_at"]].to_numpy(dtype="datetime64[ns]").tobytes()
        key = (inputs, tuple(rule.items()), qualifying_only)
        if key not in proofs:
            proofs[key] = proof(offers, rule, qualifying_only=qualifying_only)
        return proofs[key]

    with closing(sqlite3.connect(":memory:")) as db, patch.object(policy, "proof", new=repeated_proof):
        db.row_factory = sqlite3.Row
        db.executescript(SHADOW.universe.SCHEMA + SHADOW.SCHEMA + policy.SCHEMA)
        for time in timeline:
            if time in publication:
                seal(db, revision, meta, publication[time])
            if time in receipts:
                policy.record_payouts(db, revision, receipts[time], time)
            if time in admission:
                policy.admit(db, revision, admission[time], lambda: time, time)
            if time in review_times:
                offered = tape.loc[tape.decided_at.le(time)].copy()
                offered.loc[offered.ready_at.gt(time), list(CHOICE.PAYOFFS)] = np.nan
                decision = policy.review(db, revision, SHADOW.ARMS, offered, time)
                reviews.append((time.isoformat(), decision))
        verified = db.execute("SELECT signal_at,verified_at FROM paper_joint_policy_payout WHERE revision=?", (revision,))
        expected = dict(zip(tape.signal_at.map(pd.Timestamp.isoformat), tape.ready_at.map(pd.Timestamp.isoformat), strict=True))
        if dict(verified.fetchall()) != expected:
            raise ValueError("Every replay payout must be recorded at its planned verification time")
        return summarize(db, revision, tape, held, reviews, end)


def run():
    settings, meta, sources, fits, earlier, held = load_tapes()
    print("Replaying the registered joint policy on", len(held), "funded clocks after", len(earlier), "earlier predictions", flush=True)
    results = {}
    for calendar, rows in held.groupby("calendar"):
        results[calendar] = {}
        for name, seed in (("cold_start", earlier.iloc[:0]), ("earlier_2025_seed", earlier)):
            observed = replay(seed, rows, meta)
            results[calendar][name] = observed
            print(calendar, name, observed["policy_admissions"], "paid", observed["paid"]["n"], flush=True)
    keys = ("revision", "expanded_revision", *SHADOW.universe.COSTS)
    admissions = {calendar: {mode: arm["policy_admissions"] for mode, arm in modes.items()} for calendar, modes in results.items()}
    passes = {mode: [state for state in policy.STATES if all(group[mode]["by_regime"][state]["passes_55_profit_and_score"]
                                                            for group in results.values())] for mode in ("cold_start", "earlier_2025_seed")}
    write_json(OUT, {**{key: settings[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "joint_revision": meta["revision"], "sources": sources, "seed_fit_by_month": fits, "by_calendar": results,
                     "policy_admissions_by_calendar": admissions, "passes_both_calendars_by_regime": passes})


if __name__ == "__main__":
    run()
