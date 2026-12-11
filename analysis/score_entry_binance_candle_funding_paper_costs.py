"""Reconcile realized USD-M payments on the verified forward paper journals."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import sqlite3
from zipfile import BadZipFile

import pandas as pd
import requests

import score_entry_binance_candle_funding_calibration_paper as calibration_paper
import score_entry_binance_candle_funding_continuity as continuity
import score_entry_binance_candle_funding_direction_forward as direction
import score_entry_binance_candle_funding_direction_monthly as direction_monthly
import score_entry_binance_candle_funding_exit_forward as weekly_exit
import score_entry_binance_candle_funding_forward as funding
import score_entry_binance_candle_funding_observation as observation
import score_entry_binance_candle_funding_single_forward as single
import score_entry_binance_candle_funding_trailing_paper as trailing_paper
from score_entry_binance_funding_payments import BOUNDARY, FUNDING_API, MAX_PRIOR_AGE, cashflows, fetch_events, parse_events
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, observed_target, score_win_order
from simulation_review import write_json


DB = funding.DB.with_name("score_entry_binance_candle_funding_paper_costs.sqlite")
REPORT = DB.with_suffix(".json")
JOURNALS = {"official": (funding.DB, 2), "paired_observation": (observation.DB, 2), "single_origin": (single.DB, 1),
            "continuity": (continuity.DB, 2)}
READY_LAG = 2 * BOUNDARY
POLL_LIMIT = 12
ERRORS = (KeyError, TypeError, ValueError, requests.RequestException)
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_funding_payment_window (
    contract TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    complete_at TEXT NOT NULL,
    attempted_at TEXT NOT NULL,
    query_through TEXT NOT NULL,
    events TEXT,
    error TEXT,
    PRIMARY KEY (contract, signal_at, complete_at)
);
"""


def verified_books(control, plans, journals, observed, *, continuity_plans=None):
    books, audits = {}, {}
    for label, (path, origin_count) in journals.items():
        journal_plans = continuity_plans if label == "continuity" else plans
        if label == "continuity" and not journal_plans:
            continue
        try:
            with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as journal:
                source = funding.read_book(journal)
                proof = funding.audit_report(source, journal_plans, control, observed, active=None, origin_count=origin_count,
                                             include_opposite_scores=True)
                valid = funding.audit.verified_rows(source, proof["violations"]).loc[lambda rows: rows.sealed_at.notna()]
                valid = valid.assign(opposite_probability=valid.id.map(proof["opposite_scores"]),
                                     calibration_receipt=valid.id.map(proof["calibration_scores"]))
                audits[label] = {"status": proof["status"], "violations": proof["violations"],
                                 "calibration_audit": proof["calibration_audit"]}
                if label == "official":
                    valid, audits[label]["weekly_calendar"] = weekly_selection(journal, valid, control, observed)
                    try:
                        valid, audits[label]["conditional_direction_trial"] = direction.select(valid, control, plans, observed)
                    except (KeyError, OSError, ValueError) as failure:
                        audits[label]["conditional_direction_trial"] = {"status": "unavailable", "detail": str(failure)}
            books[label] = valid.rename(columns={"fill_at": "timestamp"}).assign(
                **{col: pd.to_datetime(valid[col], format="ISO8601") for col in ("signal_at", "complete_at", "settled_at")},
                timestamp=pd.to_datetime(valid.fill_at, format="ISO8601"))
        except (KeyError, OSError, ValueError, sqlite3.Error) as failure:
            audits[label] = {"status": "unavailable", "detail": str(failure)}
    return books, audits


def weekly_selection(db, book, control, observed):
    weekly = funding.weekly_review
    if not weekly.SEED.is_file():
        return book, {"status": "not_registered"}
    try:
        base = control["metadata"]["revision"]
        seed, _ = weekly.load_seed(weekly.SEED, base)
        if pd.Timestamp(seed["configured_at_kst"]) > observed:
            return book, {"status": "not_registered"}
        revision = weekly.calendar_revision(base, seed)
        calendar = weekly.stored_calendar(db, revision)
        live = funding.regime_review.normalize_book(book, observed)
        covered, booked = weekly.portfolio(live, calendar, observed)
        return book.assign(weekly_admitted=book.id.isin(booked.id)), {
            "status": "reconciled", "revision": revision, "covered_clocks": len(covered), "admitted": len(booked),
            "awaiting_price_settlement": int(booked.settled_at.isna().sum())}
    except (KeyError, OSError, ValueError, sqlite3.Error) as failure:
        return book, {"status": "unavailable", "detail": str(failure)}


def weekly_exit_comparison(book, proof, payments, observed, journal):
    selection = proof.get("weekly_calendar", {})
    if proof.get("status") != "passed" or selection.get("status") != "reconciled":
        return {"status": "awaiting_verified_weekly_journal"}
    try:
        with closing(sqlite3.connect(f"{journal.resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as db:
            return weekly_exit.funded_review(db, book, payments, selection["revision"], observed)
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as failure:
        return {"status": "unavailable", "detail": str(failure)}


def payment_windows(db, rows, observed, exchange_clock, fetch, *, cached_only=False):
    windows = {(row.contract, row.signal_at.isoformat(), row.complete_at.isoformat()): row
               for row in rows.itertuples() if pd.notna(row.settled_at)}
    results, pending = {}, []
    for key, row in windows.items():
        cached = db.execute("SELECT attempted_at,query_through,events FROM paper_funding_payment_window "
                            "WHERE contract=? AND signal_at=? AND complete_at=?", key).fetchone()
        start = row.signal_at - MAX_PRIOR_AGE
        if cached is not None and cached["events"] is not None:
            try:
                through = pd.Timestamp(cached["query_through"])
                if not row.complete_at + READY_LAG <= through <= observed:
                    raise ValueError("A cached funding query does not cover the closed position")
                events = parse_events(json.loads(cached["events"]), row.contract, start, through)
                cashflows(row, row.entry_price, events)
                results[key] = (events, None)
                continue
            except ERRORS:
                pass
        pending.append((cached["attempted_at"] if cached is not None else "", key))
        results[key] = (None, "waiting_for_funding_query")
    candidates = [(attempt, key) for attempt, key in pending if windows[key].complete_at + READY_LAG <= observed]
    if cached_only or not candidates:
        return results
    try:
        as_of = min(observed, exchange_clock())
    except ERRORS as failure:
        for _, key in candidates:
            results[key] = (None, str(failure))
        return results

    def download(key):
        row = windows[key]
        through = row.complete_at + READY_LAG
        try:
            raw, events = fetch(row.contract, row.signal_at - MAX_PRIOR_AGE, through)
            cashflows(row, row.entry_price, events)
            return key, through, raw, events, None
        except ERRORS as failure:
            return key, through, None, None, str(failure)

    eligible = [key for _, key in sorted(candidates) if windows[key].complete_at + READY_LAG <= as_of][:POLL_LIMIT]
    with ThreadPoolExecutor(max_workers=3) as pool:
        received = list(pool.map(download, eligible))
    with db:
        for key, through, raw, events, error in received:
            db.execute("""INSERT INTO paper_funding_payment_window VALUES (?,?,?,?,?,?,?)
                        ON CONFLICT(contract,signal_at,complete_at) DO UPDATE SET attempted_at=excluded.attempted_at,
                        query_through=excluded.query_through,events=excluded.events,error=excluded.error
                        WHERE excluded.attempted_at>=paper_funding_payment_window.attempted_at
                          AND (excluded.events IS NOT NULL OR paper_funding_payment_window.events IS NULL)""",
                       (*key, observed.isoformat(), through.isoformat(), json.dumps(raw, allow_nan=False) if raw is not None else None, error))
            results[key] = events, error
    return results


def paper_sample(rows, complete):
    compared = rows.loc[rows.net_pct.notna()]
    base, all_in = (observed_target(compared[name]) for name in ("price_net_pct", "net_pct"))
    omit = {month.isoformat(): observed_target(compared.loc[compared.month.ne(month), "net_pct"])
            for month in sorted(compared.month.unique())}
    passed = (complete and len(compared) == len(rows) and len(compared) >= MIN_CALIBRATION and len(omit) >= 2
              and all(period["meets_55_and_positive_net_in_this_sample"] for period in (all_in, *omit.values())))
    return {"settled_candidates": len(rows), "verified_funding": len(compared), "price_only_on_same_candidates": base,
            "with_funding": all_in, "funding_sum_pct": float(compared.funding_pct.sum()), "omit_each_month": omit,
            "passes_55_and_positive_net_with_funding": bool(passed)}


def paper_position_sample(rows, observed, journal_verified):
    due = rows.complete_at.le(observed)
    priced = rows.settled_at.notna()
    missing_price = int((due & ~priced).sum())
    sample = paper_sample(rows.loc[due & priced], journal_verified and not missing_price)
    return {"sealed_positions": len(rows), "awaiting_four_hour_close": int((~due).sum()),
            "due_without_price_settlement": missing_price,
            "awaiting_funding_verification": sample["settled_candidates"] - sample["verified_funding"], **sample}


def settled_funding(book, payments):
    outcomes = []
    known = book.loc[book.settled_at.notna()]
    for row in known.itertuples():
        key = (row.contract, row.signal_at.isoformat(), row.complete_at.isoformat())
        events, error = payments[key]
        cash = {} if events is None else cashflows(row, row.entry_price, events)
        outcomes.append({"net_pct": cash.get("all_in_net_pct"), "funding_pct": cash.get("funding_pct"),
                         "payments_while_open": cash.get("payments_while_open"), "funding_status": error})
    columns = ("net_pct", "funding_pct", "payments_while_open", "funding_status")
    settled = known.rename(columns={"net_pct": "price_net_pct"}).join(
        pd.DataFrame(outcomes, index=known.index, columns=columns), validate="one_to_one")
    return settled.assign(month=settled.signal_at.dt.to_period("M").dt.to_timestamp())


def score_floor_evidence(book, settled, observed):
    fields = ["regime", "verdict", "probability", "complete_at", "settled_at", "fixed_admitted"]
    evidence = book.loc[:, fields].join(settled["net_pct"], validate="one_to_one")

    def bands(rows):
        reaches_floor = rows.probability.ge(TARGET)
        result = {}
        for name, signals in (("below_55", rows.loc[~reaches_floor]), ("at_or_above_55", rows.loc[reaches_floor])):
            closed = signals.settled_at.notna()
            due = signals.complete_at.le(observed)
            verified = signals.net_pct.dropna()
            result[name] = {"sealed_signals": len(signals), "fixed_admitted": int(signals.fixed_admitted.sum()),
                            "awaiting_four_hour_close": int((~due & ~closed).sum()),
                            "due_without_price_settlement": int((due & ~closed).sum()),
                            "awaiting_funding_verification": int((closed & signals.net_pct.isna()).sum()),
                            "with_funding": observed_target(verified)}
        return result

    return {"all": bands(evidence), "by_regime_and_direction": {
        f"{state}/{side}": bands(rows) for (state, side), rows in evidence.groupby(["regime", "verdict"], observed=True)}}


def paired_direction_evidence(book, settled, payments):
    """Compare sides on verified prices and payments of the same pre-fill contract."""
    pairs = settled.dropna(subset=["net_pct", "opposite_probability"])
    opposite_side = pairs.verdict.map({"LONG": "SHORT", "SHORT": "LONG"})
    _, opposite_price_net = entry_returns(opposite_side, pairs.entry_price, pairs.exit_price)
    opposite = pairs.assign(verdict=opposite_side, net_pct=opposite_price_net)
    opposite_net = []
    for row in opposite.itertuples():
        key = (row.contract, row.signal_at.isoformat(), row.complete_at.isoformat())
        events, _ = payments[key]
        opposite_net.append(cashflows(row, row.entry_price, events)["all_in_net_pct"])
    pairs = pairs.assign(opposite_side=opposite_side, opposite_net_pct=opposite_net)

    def outcomes(rows):
        picked = rows.net_pct.gt(0.)
        other = rows.opposite_net_pct.gt(0.)
        directional = picked.ne(other) & rows.probability.sub(rows.opposite_probability).abs().gt(1e-12)
        informative = int(directional.sum())
        wins = int((directional & picked).sum())
        return {"selected_side": observed_target(rows.net_pct), "opposite_side": observed_target(rows.opposite_net_pct),
                "only_selected_profitable": int((picked & ~other).sum()),
                "only_opposite_profitable": int((other & ~picked).sum()),
                "both_profitable": int((picked & other).sum()), "neither_profitable": int((~picked & ~other).sum()),
                "unequal_scores_and_one_profitable_side": informative, "higher_score_won": wins,
                "higher_score_win_pct_given_one_profitable_side": 100. * wins / informative if informative else None}

    fields = ["signal_at", "contract", "regime", "verdict", "probability", "net_pct",
              "opposite_side", "opposite_probability", "opposite_net_pct"]
    recent = pairs.sort_values("signal_at").loc[:, fields].tail(funding.audit.RECENT)
    recent = recent.assign(signal_at=recent.signal_at.map(pd.Timestamp.isoformat))
    summary = {"replayed_sealed_signals": int(book.opposite_probability.notna().sum()), "funded_pairs": len(pairs),
               "all": outcomes(pairs), "by_regime": {state: outcomes(rows) for state, rows in pairs.groupby("regime")},
               "recent": recent.to_dict("records")}
    if "calibration_receipt" in book:
        summary["calibration_trial"] = calibration_paper.summarize(book, pairs, funding.combined.pair.EXECUTION.DISJOINT)
    return summary


def summarize(book, payments, proof, observed):
    settled = settled_funding(book, payments)
    columns = ("net_pct", "funding_pct", "payments_while_open", "funding_status")
    available = proof["status"] == "passed"
    admission_columns = ("fixed_admitted", "wick_admitted", "monthly_admitted", "weekly_admitted",
                         "direction_raw_55", "direction_conditional")
    reconciled = book.drop(columns="net_pct").join(settled[["net_pct", "price_net_pct", "funding_pct", "month"]], validate="one_to_one")
    admitted = {arm: reconciled.loc[reconciled[arm].eq(1)] for arm in admission_columns if arm in reconciled}
    arms = {"all": reconciled, "above_55": reconciled.loc[reconciled.probability.ge(TARGET)], **admitted}
    fields = ["ticker", "contract", "verdict", "regime", "signal_at", "timestamp", "complete_at", "settled_at",
              "probability", "price_net_pct", *columns]
    detail = settled.sort_values("signal_at").loc[:, fields].tail(funding.audit.RECENT).copy()
    for name in ("signal_at", "timestamp", "complete_at", "settled_at"):
        detail[name] = detail[name].map(pd.Timestamp.isoformat)
    detail = detail.astype(object)
    return {**proof, "waiting_for_price_settlement": len(book) - len(settled),
            "groups": {name: paper_position_sample(group, observed, available) for name, group in arms.items()},
            "by_regime_and_direction": {f"{state}/{side}": paper_position_sample(group, observed, available)
                                        for (state, side), group in arms["above_55"].groupby(["regime", "verdict"])},
            "admitted_by_policy_and_regime": {
                name: {state: paper_position_sample(group.loc[group.regime.eq(state)], observed, available)
                       for state in funding.audit.REGIMES} for name, group in admitted.items()},
            "paired_direction_evidence": paired_direction_evidence(book, settled, payments),
            "score_floor_evidence": score_floor_evidence(book, settled, observed),
            "score_order_after_funding": score_win_order(settled, "probability", ("month", "regime", "verdict")),
            "recent": detail.where(detail.notna(), None).to_dict("records")}


def forward_calendar_evidence(before, after, added, *, complete, displaced):
    delta = float(after.net_pct.sum() - before.net_pct.sum()) if complete and len(after) else None
    omissions = {}
    if delta is not None:
        for week in sorted(set(before.week) | set(after.week)):
            kept_before = before.loc[before.week.ne(week)]
            kept_after = after.loc[after.week.ne(week)]
            kept_added = added.loc[added.week.ne(week)]
            omissions[week.isoformat()] = {
                "net_delta_vs_official_pct": float(kept_after.net_pct.sum() - kept_before.net_pct.sum()),
                "added_only": observed_target(kept_added.net_pct),
                "whole_candidate": observed_target(kept_after.net_pct),
            }
    supported = (len(added) >= MIN_CALIBRATION and added.week.nunique() >= 3 and delta is not None and delta > 0.
                 and not displaced
                 and observed_target(added.net_pct)["meets_55_and_positive_net_in_this_sample"]
                 and observed_target(after.net_pct)["meets_55_and_positive_net_in_this_sample"]
                 and all(item["net_delta_vs_official_pct"] > 0.
                         and item["added_only"]["meets_55_and_positive_net_in_this_sample"]
                         and item["whole_candidate"]["meets_55_and_positive_net_in_this_sample"]
                         for item in omissions.values()))
    return delta, omissions, bool(supported)


def compare_direction_calendar(books, audits, payments, control, plans, observed, journal, *, trial=None, cutoff=None):
    provisional = trial is not None and plans[trial["funding_revision"]]["metadata"].get("role") == continuity.ROLE
    primary = "continuity" if provisional else "official"
    labels = (primary,) if provisional else (primary, "paired_observation")
    if any(audits.get(label, {}).get("status") != "passed" for label in labels):
        return {"status": "awaiting_verified_journals"}
    original = books[primary]
    paired = original.iloc[:0] if provisional else books["paired_observation"]
    groups, trial = direction.calendar_trial(original, paired, control, plans, observed, journal=journal, trial=trial,
                                             primary_cohort=primary, cutoff=cutoff)
    if not groups:
        return trial
    funded, summary = {}, {}
    inspected = ("official_raw_55", "official_conditional") if provisional else tuple(groups)
    for name in inspected:
        booked = groups[name]
        due = booked.loc[booked.complete_at.le(observed)]
        settled = settled_funding(due, payments)
        compared = settled.loc[settled.net_pct.notna()]
        funded[name] = compared.assign(week=compared.signal_at.dt.to_period("W-SUN").dt.start_time)
        summary[name] = {"positions": len(booked), "awaiting_four_hour_close": len(booked) - len(due),
                         "due_without_verified_funding": len(due) - len(compared), **paper_sample(settled, len(due) == len(compared))}
    names = ("official_raw_55", "official_conditional") if provisional else ("official_conditional", "expanded_conditional")
    before, after = (funded[name] for name in names)
    added = after if provisional else funded["added_conditional"]
    complete = not any(summary[name]["due_without_verified_funding"] for name in names)
    delta, omissions, supported = forward_calendar_evidence(before, after, added, complete=complete,
                                                             displaced=len(groups["displaced_official"]))
    if provisional:
        weeks = {week: {"net_delta_vs_raw_55_pct": item["net_delta_vs_official_pct"], "conditional": item["added_only"]}
                 for week, item in omissions.items()}
        return {**trial, "scoring_role": continuity.ROLE,
                "groups": {"continuity_raw_55": summary[names[0]], "continuity_conditional": summary[names[1]]},
                "matured_net_delta_vs_raw_55_pct": delta, "omitting_each_traded_week_from_booked_positions": weeks,
                "passes_continuity_forward_comparison": bool(supported)}
    return {**trial, "groups": summary, "matured_net_delta_vs_official_pct": delta,
            "omitting_each_traded_week_from_booked_positions": omissions, "passes_forward_comparison": bool(supported)}


def direction_calendars(books, audits, payments, control, plans, observed, now, journal):
    seed = direction.load_trial(control, plans, direction.PLAN)
    if seed is None or observed < pd.Timestamp(seed["registered_at_kst"]):
        return {"status": "not_registered"}, None, None
    month = observed.to_period("M").start_time
    if month == pd.Timestamp(seed["month_kst"]):
        current = compare_direction_calendar(books, audits, payments, control, plans, observed, journal, trial=seed)
        archive = {"status": "verified", "research_sha256": seed["research_sha256"]}
        try:
            with closing(sqlite3.connect(journal, timeout=5)) as db:
                direction_monthly.pin_archive(db, seed)
        except (OSError, ValueError, sqlite3.Error) as failure:
            archive = {"status": "unavailable", "detail": str(failure)}
        return {"status": "seed_month", "month_kst": seed["month_kst"], "trial_revision": seed["trial_revision"],
                "historical_archive": archive}, current, None
    active_revision = direction_monthly.active_model(plans, month, observed)
    provisional = active_revision is not None and plans[active_revision]["metadata"].get("role") == continuity.ROLE
    required = ("official", "continuity") if provisional else ("official", "paired_observation")
    if any(audits.get(label, {}).get("status") != "passed" for label in required):
        return {"status": "awaiting_verified_journals", "month_kst": month.isoformat()}, None, None
    with closing(sqlite3.connect(journal, timeout=5)) as db:
        prior = direction_monthly.previous(db, seed, month, control, plans, current_revision=active_revision)
        cutoff = (pd.Timestamp(plans[active_revision]["metadata"]["registered_at_kst"])
                  if active_revision is not None and prior["month_kst"] == month.isoformat() else None)
        previous = compare_direction_calendar(books, audits, payments, control, plans, observed, journal, trial=prior, cutoff=cutoff)
        groups = previous.get("groups", {})
        active = any(group["awaiting_four_hour_close"] for group in groups.values())
        if active:
            return {"status": "awaiting_previous_paper_close", "month_kst": month.isoformat()}, None, previous
        trial, status = direction_monthly.snapshot(db, seed, control, plans, books["official"], observed, now)
    if trial is None:
        return status, None, previous
    revised_at = max(observed, pd.Timestamp(trial["registered_at_kst"]))
    current = compare_direction_calendar(books, audits, payments, control, plans, revised_at, journal, trial=trial)
    return status, current, previous


def refresh(exchange_clock, *, now=kst_now, fetch=fetch_events, journals=JOURNALS, journal=DB, output=REPORT):
    control = funding.combined.load()
    if control is None:
        return {"status": "model_not_registered"}
    plans = funding.load_plans(control)
    if not plans:
        return {"status": "funding_plan_not_registered"}
    observed = now()
    try:
        bridges = continuity.verified_plans(control, plans)
        continuity_audit = {"status": "verified", "verified_plans": len(bridges)}
    except (BadZipFile, KeyError, OSError, TypeError, ValueError) as failure:
        bridges = {}
        continuity_audit = {"status": "unavailable", "detail": str(failure)}
    scores = {**plans, **bridges}
    books, audits = verified_books(control, plans, journals, observed, continuity_plans=bridges)
    payments = {}
    trailing = {"status": "awaiting_verified_journals"}
    if books:
        journal.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(journal, timeout=5)) as db:
            db.row_factory = sqlite3.Row
            db.execute(SCHEMA)
            payments = payment_windows(db, pd.concat(books.values()), observed, exchange_clock, fetch)
            try:
                trailing = trailing_paper.review(db, books, audits, payments, observed)
            except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as failure:
                trailing = {"status": "unavailable", "detail": str(failure)}
    try:
        monthly, expansion, previous = direction_calendars(books, audits, payments, control, scores, observed, now, journal)
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as failure:
        monthly, expansion, previous = {"status": "unavailable", "detail": str(failure)}, None, None
    weekly_take = {"status": "awaiting_verified_weekly_journal"}
    if "official" in books:
        weekly_take = weekly_exit_comparison(books["official"], audits["official"], payments, observed, journals["official"][0])
    audits.update({label: summarize(book, payments, audits[label], observed) for label, book in books.items()})
    official = audits.get("official", {}).get("groups", {}).get("all", {})
    count = sum(book.get("groups", {}).get("all", {}).get("verified_funding", 0) for book in audits.values())
    incomplete = any(book["status"] != "passed" or book["groups"]["all"]["due_without_price_settlement"]
                     or book["groups"]["all"]["awaiting_funding_verification"] for book in audits.values())
    summary = {"status": "partial" if incomplete else "verified" if count else "awaiting_settlement",
               "observed_at_kst": observed.isoformat(), "verified_paper_candidates": count,
               "verified_official_candidates": official.get("verified_funding", 0)}
    write_json(output, {**summary, "funding_source": FUNDING_API, "win_floor": TARGET,
                        "fee_per_side": funding.audit.FEE, "slippage_per_side": funding.audit.SLIP, "journals": audits,
                        "calibration_registration": calibration_paper.readiness(observed, plans),
                        "weekly_take_8_with_funding": weekly_take, "conditional_direction_calendar": expansion or monthly,
                        "short_trailing_with_funding": trailing,
                        "conditional_direction_monthly": monthly, "previous_conditional_direction_calendar": previous,
                        "next_direction_month": direction_monthly.next_model_readiness(scores, observed),
                        "continuity_plan_audit": continuity_audit})
    return summary
