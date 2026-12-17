"""Replay raw and filtered Binance paper signals on matched recorded decision clocks."""

import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_leader_rotation_long as rotation
import score_entry_binance_candle_funded_regime_transition_direction as regimes
import score_entry_binance_candle_severity_direction_replay as comparison
from score_entry_binance_operational_readback import contract_catalog
from score_entry_binance_candle_candidate_depth_price_replay import RECORD
from score_entry_context import FEE, SLIP, new_entry_signals
from score_entry_net_policy_audit import ROOT, TARGET, kst_now, observed_target
from simulation_review import write_json


OUT = ROOT / "results/score_entry_binance_operational_filter_replay.json"
SOURCE = ROOT / "binance_score_diagnostics_v2_202612.csv"
START = pd.Timestamp("2026-12-06")
SPLIT = pd.Timestamp("2026-12-14")
HOLD, DELAY = pd.Timedelta(hours=4), pd.Timedelta(minutes=5)
RAW, ALIGNED, UNCHANGED, FILTERED, SECOND = "raw_leader", "direction_aligned_leader", "raw_leader_passes_filter", "filtered_leader", "raw_runner_up"
RAW_EDGE, FILTERED_EDGE = "raw_same_side_at_filtered_edge", "filtered_edge_leader"
FIELDS = ["signal_at", "snapshot_at", "timestamp", "complete_at", "block_start", "market_regime", "ticker", "verdict",
          "probability", "price_up", "expected_return", "both_direction_fields_agree", "cohort"]
NUMBERS = ("long_score", "short_score", "p_up", "exp4", "p_up_krw", "exp4_krw", "listing_days")
INPUTS = ("timestamp", "ticker", "verdict", "verdict_before_filter", "long_model_profile", *NUMBERS)
SIDES = ("LONG", "SHORT")
SETTINGS = {"first_day_kst": START.isoformat(), "later_period_kst": SPLIT.isoformat(), "hold_minutes": 240,
            "entry_delay_minutes": 5, "minimum_common_listing_days": 90, "comparison_cut": TARGET}
REF, STUDY = comparison.archive.REF, comparison.archive.STUDY


def load_signals():
    # The running server can append a new snapshot during the audit. Incomplete final batches are excluded.
    frame = pd.read_csv(SOURCE, encoding="utf-8-sig", usecols=INPUTS, dtype=str, on_bad_lines="skip")
    frame["timestamp"] = pd.to_datetime(frame.timestamp, format="ISO8601", errors="coerce")
    frame = frame.dropna(subset=["timestamp", "ticker"])
    counts = frame.groupby("timestamp").ticker.agg(["size", "nunique"])
    complete = counts["nunique"].ge(270) & counts["size"].eq(counts["nunique"])
    frame = frame.loc[frame.timestamp.isin(complete.index[complete]) & frame.timestamp.ge(START)].copy()
    for field in NUMBERS:
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    return frame.sort_values(["timestamp", "ticker"], ignore_index=True)


def attach_timing(rows, selected_snapshots, market, cohort):
    clock = rows.rename(columns={"timestamp": "snapshot_at"}).merge(selected_snapshots, on="snapshot_at", validate="many_to_one")
    state = market.market_state.reindex(pd.DatetimeIndex(clock.snapshot_at.dt.floor("h"))).to_numpy()
    return clock.assign(complete_at=clock.timestamp + HOLD, block_start=clock.timestamp.dt.to_period("M").dt.start_time,
                        market_regime=pd.Series(state, index=clock.index).fillna("unknown"), cohort=cohort)


def rates(offers, verdict_field):
    rows = offers.loc[offers[verdict_field].isin(SIDES) & offers.listing_days.ge(SETTINGS["minimum_common_listing_days"])].copy()
    verdict = rows[verdict_field]
    long = verdict.eq("LONG")
    krw = long & rows.long_model_profile.fillna("").str.lower().str.contains("krw", regex=False)
    p = rows.p_up.where(~krw, rows.p_up_krw)
    exp = rows.exp4.where(~krw, rows.exp4_krw)
    agrees = p.between(0., 1.) & np.isfinite(exp) & p.ne(.5) & exp.ne(0.) & p.gt(.5).eq(long) & exp.gt(0.).eq(long)
    score = rows.long_score.where(long, rows.short_score)
    return rows.assign(verdict=verdict, probability=score / 100., price_up=p, expected_return=exp,
                       both_direction_fields_agree=agrees).loc[score.between(0., 100.)]


def leaders(rows, *, count=1):
    ranked = rows.sort_values(["signal_at", "probability", "ticker"], ascending=[True, False, True])
    return ranked.loc[ranked.groupby("signal_at").cumcount().lt(count)]


def fixed_grid(tape, market, observed):
    clocks = pd.Series(sorted(tape.timestamp.unique()), name="snapshot_at")
    blocks = clocks.dt.floor("4h")
    earlier = (clocks - blocks).le(DELAY - pd.Timedelta(seconds=30))
    usable = pd.DataFrame({"snapshot_at": clocks[earlier], "signal_at": blocks[earlier]}).drop_duplicates("signal_at")
    usable["timestamp"] = usable.signal_at + DELAY
    usable = usable.loc[(usable.timestamp + HOLD + pd.Timedelta(minutes=2)).lt(observed)]
    offers = attach_timing(tape, usable, market, "fixed_grid")
    raw = rates(offers, "verdict_before_filter")
    raw_first = leaders(raw)
    raw_second = leaders(raw, count=2).drop(index=raw_first.index)
    models = {RAW: raw_first, SECOND: raw_second, ALIGNED: leaders(raw.loc[raw.both_direction_fields_agree]),
              UNCHANGED: raw_first.loc[raw_first.verdict.eq(offers.loc[raw_first.index, "verdict"])],
              FILTERED: leaders(rates(offers, "verdict"))}
    return {name: rows[FIELDS] for name, rows in models.items()}, len(usable)


def filtered_edges(tape, market, observed):
    directional = tape.loc[new_entry_signals(tape)].copy()
    # Preserve one preannounced window at a time, chosen by clock without reference to its return.
    clocks = directional[["timestamp"]].drop_duplicates().rename(columns={"timestamp": "snapshot_at"})
    clocks = clocks.assign(signal_at=clocks.snapshot_at, timestamp=(clocks.snapshot_at + DELAY).dt.ceil("min"))
    clock_to_fill = []
    available = pd.Timestamp.min
    for row in clocks.itertuples(index=False):
        complete = row.timestamp + HOLD
        if row.timestamp >= available and complete + pd.Timedelta(minutes=2) < observed:
            clock_to_fill.append(row)
            available = complete
    clock_to_fill = pd.DataFrame(clock_to_fill, columns=clocks.columns).astype({key: "datetime64[ns]" for key in clocks.columns})
    selected = leaders(rates(attach_timing(directional, clock_to_fill, market, "server_edge"), "verdict"))
    raw = rates(attach_timing(tape, clock_to_fill, market, "server_edge"), "verdict_before_filter")
    same_side = raw.merge(selected[["signal_at", "verdict"]], on=["signal_at", "verdict"], validate="many_to_one")
    return {FILTERED_EDGE: selected[FIELDS], RAW_EDGE: leaders(same_side)[FIELDS]}, len(clock_to_fill)


def settle(plans, observed, label):
    combined = pd.concat(plans.values(), ignore_index=True)
    symbols, restored = contract_catalog(combined, "snapshot_at")
    booked = combined.assign(contract=combined.ticker.map(symbols)).dropna(subset=["contract"])
    if booked.empty:
        return {name: rows.assign(contract=rows.ticker.map(symbols), gross_long_pct=np.nan, net_pct=np.nan)
                for name, rows in plans.items()}, {"exact_funding": 0}
    cache = OUT.parent / ".cache" / f"binance_operational_filter_{label}_receipts.json"
    result, coverage = rotation.settle({"selected": booked}, booked.signal_at, observed, cache=cache, symbol_map=symbols)
    paid = result["selected"].drop_duplicates(["signal_at", "ticker", "verdict"])
    fields = ["signal_at", "ticker", "verdict", "contract", "gross_long_pct", "net_pct"]
    quotes = {name: rows.merge(paid[fields], on=["signal_at", "ticker", "verdict"], how="left", validate="one_to_one")
              for name, rows in plans.items()}
    unavailable = paid.loc[paid.net_pct.isna(), ["signal_at", "ticker", "contract", "verdict"]]
    return quotes, {**coverage, "restored_archived_contracts": restored, "unsettled_choices": RECORD(unavailable, list(unavailable.columns))}


def metrics(rows):
    exact = rows.loc[rows.net_pct.notna()].copy()
    paid = exact.net_pct
    hit = exact.gross_long_pct.gt(0.)
    return {"offers": len(rows), "missing_exact": int(rows.net_pct.isna().sum()), "price_hits": int(hit.sum()),
            "price_hits_that_lost": int((hit & paid.le(0.)).sum()), "direction_fields_agree": int(exact.both_direction_fields_agree.sum()),
            "paid": observed_target(paid), "entry_months": int(exact.block_start.nunique()),
            "omit_each_day": {day: observed_target(paid.loc[exact.timestamp.dt.strftime("%Y-%m-%d").ne(day)])
                              for day in sorted(exact.timestamp.dt.strftime("%Y-%m-%d").unique())}}


def summarize(quotes, original):
    results = {}
    registered = quotes[original]
    strata = ["block_start", "market_regime", "verdict"]
    for label, rows in quotes.items():
        exact = rows.loc[rows.net_pct.notna()]
        raw = registered.loc[registered.net_pct.notna()]
        matched = raw.merge(exact, on=["signal_at", "market_regime", "verdict"], suffixes=("_base", "_arm"), validate="one_to_one")
        counts = comparison.matched_entries(raw, exact, strata=strata, fixed_cut=0., trial_cut=0.)
        results[label] = {"all": metrics(rows), "earlier": metrics(rows.loc[rows.signal_at.lt(SPLIT)]),
                          "later": metrics(rows.loc[rows.signal_at.ge(SPLIT)]), "same_trade_count": comparison.robust_comparison(*counts),
                          "identical_clock_and_side": {"n": len(matched), "different_ticker": int(matched.ticker_base.ne(matched.ticker_arm).sum()),
                               "base": observed_target(matched.net_pct_base), "trial": observed_target(matched.net_pct_arm),
                               "net_delta_pct_points": float((matched.net_pct_arm - matched.net_pct_base).sum())},
                          "by_regime_and_side": {f"{state}/{side}": metrics(group) for (state, side), group in rows.groupby(["market_regime", "verdict"])}}
    return results


def capacity(quotes):
    pair = quotes[RAW].merge(quotes[SECOND], on=["signal_at"], suffixes=("_first", "_second"), validate="one_to_one")
    paired = pair.dropna(subset=["net_pct_first", "net_pct_second"])
    equal_allocation = (paired.net_pct_first + paired.net_pct_second) / 2.
    return {"matched_4h_slots": len(paired), "one_pick": observed_target(paired.net_pct_first),
            "second_pick": observed_target(paired.net_pct_second), "two_picks_at_same_total_allocation": observed_target(equal_allocation),
            "equal_allocation_difference_pct_points": float((equal_allocation - paired.net_pct_first).sum())}


def main():
    observed = kst_now()
    if OUT.exists():
        report = json.loads(OUT.read_bytes())
        if report["settings"] != SETTINGS or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]:
            raise ValueError("Preserve the original snapshot clocks and nominations when retrying quotes")
    else:
        tape = load_signals()
        market = regimes.market_history(observed, start=START - pd.Timedelta(days=2))
        grid, grid_clocks = fixed_grid(tape, market, observed)
        edges, edge_clocks = filtered_edges(tape, market, observed)
        plan = {calendar: {name: RECORD(rows.assign(snapshot_at=rows.snapshot_at.map(pd.Timestamp.isoformat)), FIELDS)
                    for name, rows in book.items()} for calendar, book in (("fixed_grid", grid), ("server_edge", edges))}
        report = {"status": "sealed_before_outcomes", "observed_at_kst": pd.Timestamp(observed).isoformat(),
                  "settings": SETTINGS, "fee_per_side": FEE, "slippage_per_side": SLIP,
                  "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
                  "source": SOURCE.name, "available_clocks": {"fixed_grid": grid_clocks, "server_edge": edge_clocks},
                  "snapshot_coverage": {"firstrun_snapshot_at": tape.timestamp.min().isoformat(),
                                        "latest_snapshot_at": tape.timestamp.max().isoformat(), "complete_batches": int(tape.timestamp.nunique())},
                  "scope": "Historical policy replay on archived server verdict batches. Use display-side scores for the common ranking. "
                           "Compare original raw calls, aligning the probability and expected return, the same raw leader only if the filter "
                           "admits it, and the filtered pool's leader. Apply fixed disjoint four-hour slots and a separate disjoint "
                           "filtered-edge calendar with a matched raw contender on the same side. Simulate equal total allocation when "
                           "comparing one and two candidates. Account positions, balance, pre-move scores and order latency are outside this replay."}
        write_json(OUT, report)
    evidence, funding = {}, {}
    for label, choices in report["plan"].items():
        plans = {arm: REF.PARSE(pd.DataFrame(rows, columns=FIELDS)) for arm, rows in choices.items()}
        quotes, funding[label] = settle(plans, observed, label)
        evidence[label] = summarize(quotes, RAW if label == "fixed_grid" else RAW_EDGE)
        for name, row in evidence[label].items():
            paid = row["all"]["paid"]
            print(label, name, row["all"]["offers"], "offers", paid["wins"], "/", paid["n"], round(paid["sum_net_pct"], 3), flush=True)
        if label == "fixed_grid":
            evidence["capacity"] = capacity(quotes)
    write_json(OUT, {**report, "status": "historical_operational_filter_replay", "priced_at_kst": pd.Timestamp(observed).isoformat(),
                     "funding_coverage": funding, "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence)})


if __name__ == "__main__":
    main()
