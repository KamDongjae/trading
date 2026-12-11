"""Validate pre-2026 Binance direction disagreements on previously unreserved clocks."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_exit_paper as paper
import score_entry_binance_candle_funded_extreme_liquid_calendar as prior
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


TOP, STUDY = prior.top, prior.STUDY
OUT = prior.OUT.with_stem("score_entry_binance_candle_funded_unrecorded_direction")
RECEIPTS = OUT.parent / ".cache/binance_unrecorded_direction_receipts.json"
STATES = STUDY.CALIBRATION.STATES
COHORT = "unrecorded_2026_direction"
SIGNAL_FIELDS = {"signal_at", "signal_at_kst", "signal_kst", "signal_clock_kst", "latest_signal_hour", "source_clock_kst",
                 "excluded_signal_at_kst", "signal_clocks_kst", "sampled_clocks_kst", "sampled_pairs_kst", "validation_clocks_kst",
                 "reserved_clocks", "reserved_clocks_kst", "unscored_reserved_clocks_kst", "held_median_clock_ids", "added_clocks", "displaced_clocks"}
ENTRY_FIELDS = {"fill_at", "modeled_entry_at_kst"}
ACTION_FIELDS = {"symbol", "ticker", "contract", "verdict", "entry_price", "signal_at"}
FIELDS = [*TOP.CLOCK, "cohort", "contract", "ticker", "original_side", "original_probability", "verdict", "probability",
          "p_calibrated_long", "p_calibrated_short"]


def korean_time(value, year):
    if not isinstance(value, str) or not value.startswith(f"{year}-") or len(value) < 16:
        return None
    stamp = pd.Timestamp(value)
    return stamp.tz_convert("Asia/Seoul").tz_localize(None) if stamp.tzinfo is not None else stamp


def clock_values(value, year):
    if isinstance(value, str):
        if (stamp := korean_time(value, year)) is not None:
            yield stamp
    elif isinstance(value, list):
        for row in value:
            yield from clock_values(row, year)
    elif isinstance(value, dict) and not (value.keys() & (ACTION_FIELDS | ENTRY_FIELDS | {"timestamp", "complete_at"})):
        for row in value.values():
            yield from clock_values(row, year)


def action_windows(value, year=2026):
    if isinstance(value, dict):
        if ACTION_FIELDS.intersection(value) and (start := korean_time(value.get("timestamp"), year)) is not None:
            end = korean_time(value.get("complete_at"), year)
            yield start, end if end is not None and end > start else start + STUDY.ROTATION.HOLD
        for key, data in value.items():
            if key in SIGNAL_FIELDS or key in ENTRY_FIELDS:
                delay = STUDY.ROTATION.ENTRY if key in SIGNAL_FIELDS else pd.Timedelta(0)
                for stamp in clock_values(data, year):
                    yield stamp + delay, stamp + delay + STUDY.ROTATION.HOLD
            yield from action_windows(data, year)
    elif isinstance(value, list):
        for data in value:
            yield from action_windows(data, year)


def exclusions(archive, now, *, year=2026, output=OUT):
    blocked, _, sources = prior.published_windows(archive, now)
    declared, references = set(), {}
    for path in sorted(OUT.parent.glob("score_entry_binance*.json")):
        if path == output:
            continue
        raw = path.read_bytes()
        windows = set(action_windows(json.loads(raw), year))
        if windows:
            declared.update(windows)
            references[path.name] = {"sha256": sha256(raw).hexdigest(), "action_windows": len(windows)}
    if TOP.pairs.paper.DB.is_file():
        with closing(sqlite3.connect(TOP.pairs.paper.DB.as_uri() + "?mode=ro", uri=True)) as db:
            observed = db.execute("SELECT DISTINCT fill_at, complete_at FROM calibrated_paper_signal WHERE sealed_at IS NOT NULL").fetchall()
        declared.update((pd.Timestamp(start), pd.Timestamp(stop)) for start, stop in observed)
        sources["sealed_paper_windows"] = len(observed)
    ledger = pd.DataFrame(sorted(declared), columns=prior.WINDOW)
    ranges = prior.EXCLUSION.merge_windows(pd.concat([blocked, ledger], ignore_index=True))
    return ranges, {**sources, "explicit_report_sources": references, "explicit_and_live_action_windows": len(ledger)}


def calendar(blocked, observed):
    regime = STUDY.PAYOFF.funded.market_history(observed).market_state.dropna().loc[prior.END:]
    rows = regime.rename("market_regime").rename_axis("signal_at").reset_index()
    rows = rows.assign(timestamp=rows.signal_at + STUDY.ROTATION.ENTRY, block_start=rows.signal_at.dt.to_period("M").dt.start_time)
    rows["complete_at"] = rows.timestamp + STUDY.ROTATION.HOLD
    eligible = rows.loc[(rows.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
    remaining = TOP.balanced.without_overlap(eligible, blocked)
    clocks = STUDY.AUDIT.BOOK(remaining.assign(probability=0., ticker=""))[TOP.CLOCK].sort_values("timestamp")
    if clocks.timestamp.shift(-1).lt(clocks.complete_at).any() or len(TOP.balanced.without_overlap(clocks, blocked)) != len(clocks):
        raise ValueError("The test calendar overlaps recorded activity or another four-hour hold")
    counts = {label: rows.market_regime.value_counts().reindex(STATES, fill_value=0).to_dict()
              for label, rows in (("market_clocks", eligible), ("outside_recorded_action_windows", remaining), ("reserved", clocks))}
    return clocks, counts


def forecast(clocks, registered, expanded):
    offers = TOP.score_universe(clocks, registered)
    orders = offers.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True]).drop_duplicates("signal_at")
    orders = orders.assign(original_side=orders.verdict, original_probability=orders.probability, cohort=COHORT)
    with threadpool_limits(limits=1):
        p = expanded["model"].predict_proba(orders[expanded["metadata"]["features"]])
    if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1., rtol=0., atol=1e-10):
        raise ValueError("The locked three-outcome model returned invalid probabilities")
    scored = orders.assign(verdict=np.where(p[:, 1] >= p[:, 2], "LONG", "SHORT"), probability=np.maximum(p[:, 1], p[:, 2]),
                           p_calibrated_long=p[:, 1], p_calibrated_short=p[:, 2])
    return scored


def prepare(registered, expanded, now):
    exact, settings, sources = prior.depth.joint.read_tapes()
    timing = expanded["metadata"]
    if any(settings.get(key, timing[key]) != timing[key] for key in paper.COSTS):
        raise ValueError("The registered paper costs differ from the held archives")
    blocked, references = exclusions(exact, now)
    clocks, availability = calendar(blocked, now)
    scored = forecast(clocks, registered, expanded) if len(clocks) else pd.DataFrame(columns=FIELDS)
    flips = scored.loc[scored.verdict.ne(scored.original_side)]
    records = STUDY.settlement.records(flips, FIELDS)
    excluded = STUDY.settlement.records(blocked, prior.WINDOW)
    plan = {"reserved_clocks": STUDY.settlement.records(clocks, TOP.CLOCK), "disagreed_orders": records}
    result = {**settings, **{key: timing[key] for key in paper.COSTS}, "revision": timing["parent_revision"],
              "expanded_revision": timing["revision"], "status": "sealed_before_pricing", "observed_at_kst": now.isoformat(),
              "training_cutoff_kst": timing["training_cutoff_kst"], "sources": {**sources, **references},
              "excluded_windows": excluded, "excluded_windows_sha256": STUDY.proof_hash(excluded),
              "calendar_availability": availability, "scored_clocks": len(scored), "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
              "protocol": "Use the two frozen pre-2026 models and choose the incumbent contract before consulting minute outcomes. "
                          "Exclude explicit sealed, sampled and recorded action windows across local research reports and the calibrated "
                          "paper journal. Treat descriptive times such as monthly report boundaries as metadata. "
                          "Reserve chronologically disjoint clocks in the remaining calendar. Seal every reversal, including ones below "
                          "55 points, before requesting quotes. Only the already specified 55-point floor is an admission policy. "
                          "This historical replay uses the available local research evidence."}
    write_json(OUT, result)
    print("Reserved clocks, scored contracts, and locked direction disagreements", len(clocks), len(scored), len(flips), flush=True)
    return result


def unaltered_plan(report):
    plan, blocked = report["plan"], report["excluded_windows"]
    if STUDY.proof_hash(plan) != report["seal_sha256"] or STUDY.proof_hash(blocked) != report["excluded_windows_sha256"]:
        raise ValueError("The pre-price forecasts and interval exclusions must remain unchanged")
    convert = STUDY.CALIBRATION.history.intervals
    rows = convert(pd.DataFrame(plan["disagreed_orders"], columns=FIELDS))
    reserved = convert(pd.DataFrame(plan["reserved_clocks"], columns=TOP.CLOCK)).sort_values("timestamp")
    used = pd.DataFrame(blocked, columns=prior.WINDOW).apply(pd.to_datetime, format="ISO8601")
    row_keys = pd.MultiIndex.from_frame(rows[TOP.CLOCK])
    if (not rows.signal_at.is_unique or not row_keys.isin(pd.MultiIndex.from_frame(reserved[TOP.CLOCK])).all()
            or reserved.timestamp.shift(-1).lt(reserved.complete_at).any()
            or len(TOP.balanced.without_overlap(reserved, used)) != len(reserved)
            or rows.verdict.eq(rows.original_side).any()):
        raise ValueError("All replays must preserve the disjoint pre-price direction decisions")
    return rows


def assess(paid, observed):
    book = paid.drop(columns=["original_probability", "original_net_pct"]).assign(
        optimistic_net_pct=paid.net_pct, exit_reason="held_4h", both_barriers=False, ambiguous_funding=0,
        admitted=paid.probability.ge(TARGET).astype(int))
    baseline = paid.assign(original_admitted=paid.original_probability.ge(TARGET).astype(int), original_direction=paid.original_side)
    pairs = baseline.set_index("signal_at")[["original_direction", "original_admitted", "original_probability", "original_net_pct"]]
    result = paper.direction.report(book, pairs, observed)
    result["score_order_on_all_disagreements"] = paper.ordering.concordance(book.dropna(subset=["net_pct"]), ("market_regime", "verdict"))
    return result


def settle(report):
    rows = unaltered_plan(report).assign(net_pct=np.nan)
    observed = pd.Timestamp(report["observed_at_kst"])
    paid, coverage = STUDY.settlement.settle(rows, observed, RECEIPTS)
    if STUDY.settlement.records(paid, FIELDS) != STUDY.settlement.records(rows.sort_values("timestamp"), FIELDS):
        raise ValueError("Settlement may not alter the signal choice, contract or time")
    measured = assess(paid, observed)
    halves = {name: assess(paid.loc[mask], observed) for name, mask in (("jan_jun", paid.signal_at.dt.month.le(6)),
                                                                     ("jul_dec", paid.signal_at.dt.month.gt(6)))}
    qualified = [state for state in STATES if measured["changed_direction_by_regime"][state]["passes_forward_validation"] and all(
        run["changed_direction_by_regime"][state]["expanded_direction"]["verified"]["meets_55_and_positive_net_in_this_sample"]
        and run["changed_direction_by_regime"][state]["net_delta_pct"] > 0.
        for run in halves.values())]
    status = "settled" if coverage["exact_funding"] == len(rows) else "incomplete_pricing"
    result = {**report, "status": status, "funding_coverage": coverage, "all": measured, "half_years": halves,
              "qualified_regimes": qualified if status == "settled" else [],
              "settled_orders": STUDY.settlement.records(paid, [*FIELDS, *STUDY.settlement.CASHFLOW_FIELDS])}
    write_json(OUT, result)
    print("New funded disagreements and qualifying regimes", coverage["exact_funding"], len(rows), qualified, flush=True)


def run():
    _, registered, _ = TOP.pairs.inputs(TOP.pairs.paper.PLAN)
    expanded = paper.load(registered["metadata"])
    if expanded is None:
        raise ValueError("The exact-label paper model must be registered before testing new dates")
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(registered, expanded, kst_now())
    timing = expanded["metadata"]
    if (report["revision"] != timing["parent_revision"] or report["expanded_revision"] != timing["revision"]
            or any(report[key] != timing[key] for key in paper.COSTS)):
        raise ValueError("Retain the original two registered models and every cost on a retry")
    settle(report)


if __name__ == "__main__":
    run()
