"""Inventory separate four-hour validation windows before requesting prices."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import pandas as pd

import score_entry_binance_candle_funded_unrecorded_direction as archived
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


STUDY, TOP, PRIOR = archived.STUDY, archived.TOP, archived.prior
RESULTS = archived.OUT.parent
YEARS = (2024, 2025, 2026)
WINDOW = list(PRIOR.WINDOW)
STATUS = "holdout_inventory_before_pricing"


def research_windows():
    recorded, references = set(), {}
    paths = set(RESULTS.glob("score_entry_binance*.json"))
    paths.update((RESULTS / "independent-validation").glob("*.json"))
    paths.update((RESULTS / "verification").glob("binance*.json"))
    range_summaries = []
    for path in sorted(paths):
        raw = path.read_bytes()
        report = json.loads(raw)
        if isinstance(report, dict):
            legacy_inventory = (path.name.startswith("binance_independent_clock_coverage_")
                                and {"available_by_regime", "sample_nonoverlap", "sample"} <= report.keys())
            if report.get("status") == STATUS or legacy_inventory:
                continue
        windows = {pair for year in (*YEARS, 2023) for pair in archived.action_windows(report, year)}
        if windows:
            recorded.update(windows)
            references[path.relative_to(RESULTS).as_posix()] = {"sha256": sha256(raw).hexdigest(), "windows": len(windows)}
        if isinstance(report, dict) and path.name.startswith("binance-usd-2024"):
            start, stop = (pd.Timestamp(report[field]) for field in ("prediction_start", "prediction_end"))
            range_summaries.append({"source": path.relative_to(RESULTS).as_posix(), "start_kst": start.isoformat(),
                                    "end_kst": stop.isoformat(), "explicit_action_windows": len(windows)})
    return pd.DataFrame(sorted(recorded), columns=WINDOW), references, range_summaries


def occupied(now):
    exact, _, _ = PRIOR.depth.joint.read_tapes()
    used, _, sources = PRIOR.published_windows(exact, now)
    additional, _ = PRIOR.EXCLUSION.previously_used(exact.iloc[:0], now, since=pd.Timestamp("2023-12-31"))
    declared, reports, summaries = research_windows()
    database = TOP.pairs.paper.DB
    paper = []
    if database.is_file():
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
            paper = db.execute("SELECT DISTINCT fill_at, complete_at FROM calibrated_paper_signal WHERE sealed_at IS NOT NULL").fetchall()
    cross_section_db = RESULTS / "score_entry_binance_candle_cross_section_paper.sqlite"
    cross_section = []
    if cross_section_db.is_file():
        with closing(sqlite3.connect(cross_section_db.as_uri() + "?mode=ro", uri=True)) as db:
            cross_section = db.execute("SELECT DISTINCT fill_at, complete_at FROM cross_section_clock").fetchall()
    logged = pd.DataFrame([*paper, *cross_section], columns=WINDOW).apply(pd.to_datetime, format="ISO8601")
    combined = pd.concat([used, additional[WINDOW], declared, logged], ignore_index=True)
    return PRIOR.EXCLUSION.merge_windows(combined), {**sources, "research_reports": reports, "sealed_paper_windows": len(paper),
                                                    "sealed_cross_section_paper_windows": len(cross_section)}, summaries


def summary_ranges(summaries):
    windows = [(pd.Timestamp(record["start_kst"]) + STUDY.ROTATION.ENTRY,
                pd.Timestamp(record["end_kst"]) + STUDY.ROTATION.ENTRY + STUDY.ROTATION.HOLD)
               for record in summaries if not record["explicit_action_windows"]]
    return pd.DataFrame(windows, columns=WINDOW).astype({field: "datetime64[ns]" for field in WINDOW})


def per_year(rows, blocked, summaries, now):
    exclusion = summary_ranges(summaries)
    union = PRIOR.EXCLUSION.merge_windows(pd.concat([blocked, exclusion], ignore_index=True))
    result = {}
    for year in YEARS:
        cutoff = min(now, pd.Timestamp(year + 1, 1, 1))
        sample = rows.loc[rows.signal_at.dt.year.eq(year) & rows.complete_at.add(STUDY.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
        outside_actions = TOP.balanced.without_overlap(sample, blocked)
        separate = TOP.balanced.without_overlap(sample, union)
        disjoint = STUDY.AUDIT.BOOK(separate.assign(probability=0., ticker=""))[TOP.CLOCK].sort_values("timestamp")
        if disjoint.timestamp.shift(-1).lt(disjoint.complete_at).any() or len(disjoint) != len(TOP.balanced.without_overlap(disjoint, union)):
            raise ValueError("Validation clocks must stay outside known evidence and never overlap each other")
        counts = {name: frame.market_regime.value_counts().reindex(archived.STATES, fill_value=0).to_dict()
                  for name, frame in (("closed_market_clocks", sample), ("outside_declared_actions", outside_actions),
                                      ("outside_declared_actions_and_unresolved_summary_ranges", separate), ("disjoint", disjoint))}
        result[str(year)] = {"by_regime": counts, "available_clocks": STUDY.settlement.records(disjoint, TOP.CLOCK)}
    return result


def run():
    now = pd.Timestamp(kst_now())
    blocked, sources, summaries = occupied(now)
    market = STUDY.PAYOFF.funded.market_history(now).market_state.dropna()
    rows = market.loc[market.isin(archived.STATES)].rename("market_regime").rename_axis("signal_at").reset_index()
    rows = rows.assign(timestamp=rows.signal_at + STUDY.ROTATION.ENTRY, block_start=rows.signal_at.dt.to_period("M").dt.start_time)
    rows["complete_at"] = rows.timestamp + STUDY.ROTATION.HOLD
    inventory = per_year(rows, blocked, summaries, now)
    path = RESULTS / "verification" / f"binance_funded_holdout_inventory_{now.date()}.json"
    write_json(path, {"status": STATUS, "observed_at_kst": now.isoformat(), "hold_minutes": 240,
                      "known_summary_ranges": summaries, "known_interval_union_sha256": STUDY.proof_hash(STUDY.settlement.records(blocked, WINDOW)),
                      "sources": sources, "by_year": inventory})
    print({year: {metric: sum(counts.values()) for metric, counts in item["by_regime"].items()}
           for year, item in inventory.items()}, flush=True)
    print(path, flush=True)


if __name__ == "__main__":
    run()
