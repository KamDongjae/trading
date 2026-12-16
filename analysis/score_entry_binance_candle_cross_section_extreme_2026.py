"""Price 2026 surge and crash nominees outside the broad model's original test calendar."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_monthly_funded as monthly
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


BASE = monthly.base
REF, STUDY, cross = BASE.REF, BASE.STUDY, BASE.cross
OUT = cross.OUT.with_stem("score_entry_binance_candle_cross_section_extreme_2026")
RECEIPTS = OUT.parent / ".cache/binance_cross_section_extreme_2026_receipts.json"
STATES = ("surge", "crash")
COHORT = "separate_extreme_2026"
METHODS = ("raw_2024", "fixed_exact_2025", "six_month_recalibration")


def funded_books(*, supplemental=None, extra_fields=()):
    """Load the frozen 2025 fit and both separately reserved 2026 books."""
    earlier, later, reference, leaders, hashes, settings = BASE.sources()
    calibration_bytes, extreme_bytes = (path.read_bytes() for path in (BASE.OUT, OUT))
    calibration, tail = map(json.loads, (calibration_bytes, extreme_bytes))
    funded_hashes = {**hashes, "funded_calibration_sha256": sha256(calibration_bytes).hexdigest()}
    if (calibration["status"] != "historical_validation" or calibration["sources"] != hashes or tail["status"] != "settled"
            or tail["sources"] != funded_hashes
            or STUDY.proof_hash({key: tail[key] for key in ("clocks", "plan")}) != tail["seal_sha256"]):
        raise ValueError("Use the exact earlier quotes and the originally sealed 2026 regimes")
    pinned = BASE.history.check_plan(earlier)
    books = {side: rows.loc[rows.probability.ge(BASE.FLOOR)] for side, rows in pinned.items()}
    added = REF.PARSE(pd.DataFrame(tail["plan"][METHODS[0]]))
    fit, held = BASE.combined_books(earlier, later, reference, leaders, books, calibration, additional_later=added,
                                  extra_receipts=tail["new_exact_receipts"], supplemental=supplemental, extra_fields=extra_fields)
    if not monthly.position_boundary(fit, REF.START).all() or held.signal_at.min() < REF.START:
        raise ValueError("Fit and holdout must use different calendar years and mature exact funding receipts")
    sources = {**funded_hashes, "extreme_2026_sha256": sha256(extreme_bytes).hexdigest()}
    return fit, held, calibration, sources, settings


def reserve(states, book, observed):
    limit = observed.normalize()
    extremes = states.loc[REF.START:limit, "market_state"].rename("market_regime").rename_axis("signal_at").reset_index()
    extremes = extremes.loc[extremes.market_regime.isin(STATES)].assign(
        timestamp=lambda rows: rows.signal_at + STUDY.ROTATION.ENTRY,
        block_start=lambda rows: rows.signal_at.dt.to_period("M").dt.start_time)
    extremes = extremes.assign(complete_at=extremes.timestamp + STUDY.ROTATION.HOLD)
    extremes = extremes.loc[(extremes.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(limit)]
    blocked = REF.PARSE(pd.DataFrame(book["plan"]["clocks"]))[REF.WINDOW]
    free = REF.TOP.balanced.without_overlap(extremes, blocked)
    plan = STUDY.AUDIT.BOOK(free.assign(probability=0., ticker="")).assign(cohort=COHORT)
    if plan.empty or plan.timestamp.shift(-1).lt(plan.complete_at).any():
        raise ValueError("Reserve disjoint four-hour positions in extreme markets before selecting contracts")
    counts = {label: {state: int(rows.market_regime.eq(state).sum()) for state in STATES}
              for label, rows in (("all_closed_market_hours", extremes), ("outside_original_cross_section", free), ("reserved_positions", plan))}
    strict = pd.DataFrame(book["plan"]["strict_exclusions"], columns=REF.WINDOW).apply(pd.to_datetime, format="ISO8601")
    untouched = REF.TOP.balanced.without_overlap(plan, strict)
    counts["outside_earlier_recorded_calendars"] = {state: int(untouched.market_regime.eq(state).sum()) for state in STATES}
    return plan[[*REF.CLOCK, "cohort"]], counts, limit


def with_original_score(rows):
    long = rows.verdict.eq("LONG")
    direction = rows.price_up_probability.where(long, rows.price_down_probability)
    return rows.assign(initial_score=rows.probability, original_direction=direction, original_hurdle=rows.probability.div(direction))


def forecasts(fresh, earlier, independent):
    eligible = fresh.loc[fresh.probability.ge(BASE.FLOOR)]
    if eligible.empty:
        return {METHODS[0]: fresh, METHODS[1]: eligible, METHODS[2]: eligible}, []
    static = BASE.forecast(earlier, eligible, monthly.METHOD)
    prior = pd.concat([earlier, independent], ignore_index=True)
    refreshed, audit = [], []
    for month, offered in eligible.groupby("block_start", sort=True):
        train = prior.loc[monthly.position_boundary(prior, month) & prior.signal_at.ge(month - monthly.HISTORY)]
        adjusted = BASE.forecast(train, offered, monthly.METHOD)
        refreshed.append(adjusted)
        audit.append({"month_kst": month.isoformat(), "trained_on": len(train), "extreme_training_rows": int(train.market_regime.isin(STATES).sum()),
                      "last_eligible_receipt_kst": (train.complete_at.max() + STUDY.AUDIT.SETTLEMENT_LAG).isoformat(), "scored": len(offered)})
    return {METHODS[0]: fresh, METHODS[1]: static, METHODS[2]: pd.concat(refreshed, ignore_index=True)}, audit


def prepare(earlier, later, book, leaders, controls, observed):
    states = STUDY.PAYOFF.funded.market_history(observed, start=cross.START)
    clocks, coverage, limit = reserve(states, book, observed)
    print("Reserved extreme market windows", coverage["reserved_positions"], flush=True)
    original, fitted, origin = BASE.history.original_fit(book, later, states)
    check = original.drop_duplicates(["block_start", "market_regime"])
    joined = pd.concat([clocks, check], ignore_index=True)
    features = STUDY.FRESH.score_features(joined.iloc[:0].assign(contract=""), joined[REF.CLOCK], since=REF.START, supplemental=cross.measurements)
    shaped = cross.design(features, states).drop(columns="cohort").merge(joined[["signal_at", "cohort"]], on="signal_at", validate="many_to_one")
    offers = cross.offer(fitted, shaped)
    BASE.history.reproduce(check, offers, later)
    fresh = with_original_score(pd.concat([rows.loc[rows.cohort.eq(COHORT)] for rows in offers.values()], ignore_index=True))
    plans = BASE.history.check_plan(earlier)
    plans = {side: rows.loc[rows.probability.ge(BASE.FLOOR)] for side, rows in plans.items()}
    known, later_known = BASE.combined_books(earlier, later, book, leaders, plans, controls)
    if not monthly.position_boundary(known, REF.START).all():
        raise ValueError("The fixed cost calibration must complete before the later extreme market calendar")
    selected, training = forecasts(fresh, known, later_known)
    fields = [*cross.FIELDS, "initial_score"]
    plan = {key: cross.RECORD(rows.sort_values(["signal_at", "verdict"]), fields) for key, rows in selected.items()}
    evidence = {"clocks": cross.RECORD(clocks, [*REF.CLOCK, "cohort"]), "plan": plan}
    return {**evidence, "seal_sha256": STUDY.proof_hash(evidence), "coverage": coverage, "history_limit_kst": limit.isoformat(),
            "training": {**origin, "reproduced_prior_clocks": len(check), "funded_2025": len(known), "monthly": training}}


def settle(report, reference, prior_receipts):
    evidence = {key: report[key] for key in ("clocks", "plan")}
    if STUDY.proof_hash(evidence) != report["seal_sha256"]:
        raise ValueError("Lock the extreme clocks and scores before using observed prices")
    clocks = REF.PARSE(pd.DataFrame(report["clocks"]))
    old = REF.PARSE(pd.DataFrame(reference["plan"]["clocks"]))
    if (not clocks.signal_at.is_unique or clocks.timestamp.shift(-1).lt(clocks.complete_at).any()
            or len(REF.TOP.balanced.without_overlap(clocks, old[REF.WINDOW])) != len(clocks)
            or not clocks.market_regime.isin(STATES).all() or clocks.signal_at.min() < REF.START
            or not clocks.timestamp.eq(clocks.signal_at + STUDY.ROTATION.ENTRY).all()
            or not clocks.complete_at.eq(clocks.timestamp + STUDY.ROTATION.HOLD).all()):
        raise ValueError("The exact four-hour samples must stay outside the earlier cross-section validation clocks")
    columns = [*cross.FIELDS, "initial_score"]
    books = {name: REF.PARSE(pd.DataFrame(offers, columns=columns)) for name, offers in report["plan"].items()}
    marks = pd.MultiIndex.from_frame(clocks[[*REF.CLOCK, "cohort"]])
    raw = books[METHODS[0]]
    symbols = {item["coin"]: contract for contract, item in json.loads(REF.CATALOG.read_bytes()).items()}
    if (raw.duplicated(["signal_at", "verdict"]).any() or not raw.ticker.map(symbols).eq(raw.contract).all()
            or not pd.MultiIndex.from_frame(raw[[*REF.CLOCK, "cohort"]]).isin(marks).all()
            or not raw.verdict.eq(np.where(raw.price_up_probability.ge(raw.price_down_probability), "LONG", "SHORT")).all()):
        raise ValueError("The candidate and direction must match the original clock and the physical exchange contract")
    valid = raw.loc[raw.initial_score.ge(BASE.FLOOR)].reset_index(drop=True)
    identity = [key for key in columns if key != "probability"]
    for name in METHODS[1:]:
        if not books[name][identity].reset_index(drop=True).equals(valid[identity]):
            raise ValueError("Re-estimation uses the original contract and price direction, only inside its scored support")
    exact, coverage, added = cross.depth.price_plans(report, {"all_named_contracts": raw}, prior_receipts, all_choices=True, cache=RECEIPTS)
    outcomes = {}
    for name, offers in books.items():
        rows = offers.merge(exact, on=REF.KEYS, validate="one_to_one", how="left")
        outcomes[name] = {side: {state: {f"{cut:.3f}": BASE.history.evaluate(rows.loc[rows.verdict.eq(side) & rows.market_regime.eq(state)], side, cut)
                                        for cut in (0., TARGET)} for state in STATES} for side in cross.SIDES}
        print(name, {side: {state: entry["0.550"]["funded"] for state, entry in states.items()}
                     for side, states in outcomes[name].items()}, flush=True)
    return {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "settled", "funding_coverage": coverage,
            "new_exact_receipts": added, "by_method_side_and_regime": outcomes}


def main():
    earlier, later, book, leaders, hashes, settings = BASE.sources()
    source = BASE.OUT.read_bytes()
    controls = json.loads(source)
    if controls["status"] != "historical_validation" or controls["sources"] != hashes:
        raise ValueError("Use the original funded 2025 exact calibration and separate 2026 validation quotes")
    hashes["funded_calibration_sha256"] = sha256(source).hexdigest()
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
    else:
        observed = kst_now()
        plan = prepare(earlier, later, book, leaders, controls, observed)
        report = {**settings, **plan, "sources": hashes, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(),
                  "scope": "2026 four-hour surge/crash windows outside the original cross-section validation. The price model uses only "
                           "2024. The exact cost adjustments use pre-2026 receipts or non-overlapping earlier closed windows. "
                           "The calendar can overlap studies of other models. Score zero reports all nominated trades as diagnosis, "
                           "and does not authorize entries. The selection and scores are sealed before any new price lookup."}
        write_json(OUT, report)
    if report["sources"] != hashes or any(report[key] != value for key, value in settings.items()):
        raise ValueError("The extreme calendar and funding inputs must match the two earlier source reports")
    if report["status"] != "settled":
        receipts = [row for item in (book, leaders, later) for row in item["new_exact_receipts"]]
        write_json(OUT, settle(report, book, receipts))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
