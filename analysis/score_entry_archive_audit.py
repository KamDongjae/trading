"""Extend observed 4h signal validation into the older collector and verdict journals."""
import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_opportunity_audit as opportunity
import score_entry_signal_model_audit as signal_model
from score_entry_context import five_regimes, new_entry_signals
from score_entry_directional_model_audit import same_count
from score_entry_market_state_audit import score_ledgers
from score_entry_net_policy_audit import (
    BLOCK, EXCHANGES, HORIZON, QUOTE_TOLERANCE, ROOT, TARGET, kst_now, performance, score_win_order,
)
from score_entry_policy_stability_audit import START, choose_scores
from score_entry_signals import match_entry_quotes, read_market
from simulation_review import write_json

OUTPUT = ROOT / "results/score_entry_archive_audit.json"
EARLY = pd.Timestamp("2026-10-11")
JOURNALS = {"bithumb": "signal_outcomes_verdict.csv", "binance": "signal_outcomes_verdict_binance.csv"}
SIGNAL_WINDOW = pd.Timedelta(minutes=15) + HORIZON + QUOTE_TOLERANCE
CONTEXT = ("block_start", "market_regime", "verdict")


def confirmed_journal(venue, market, now):
    fields = ["event_id", "start", "ticker", "direction", "entry_price", "long_score", "short_score", "r4h"]
    recorded = pd.read_csv(ROOT / JOURNALS[venue], usecols=fields).rename(
        columns={"start": "timestamp", "direction": "verdict", "entry_price": "logged_snapshot"},
    )
    recorded.timestamp = pd.to_datetime(recorded.timestamp)
    mature = recorded.loc[recorded.timestamp.le(now - SIGNAL_WINDOW)].drop_duplicates("event_id")
    mature = mature.loc[mature.verdict.isin(("LONG", "SHORT")) & mature.logged_snapshot.gt(0)]
    quotes = market[["timestamp", "ticker", "price", "verdict"]].rename(columns={"verdict": "tape_verdict"})
    quotes = quotes.assign(market_regime=five_regimes(market), canonical=new_entry_signals(market))
    pairs = mature.merge(quotes, on=["timestamp", "ticker"], how="left", validate="many_to_one")
    price_match = np.isclose(pairs.logged_snapshot, pairs.price, rtol=1e-7, atol=1e-12)
    agrees = ~pairs.tape_verdict.isin(("LONG", "SHORT")) | pairs.tape_verdict.eq(pairs.verdict)
    eligible = pairs.loc[price_match & agrees]
    _, outcomes = match_entry_quotes(market, eligible, now)
    outcomes = outcomes.dropna(subset=["net_pct"])
    return pairs.assign(snapshot_confirmed=price_match & agrees), outcomes


def journal_report(pairs, outcomes):
    report = {}
    for label, period in (
        ("before_oct23", lambda t: t.lt(START)), ("since_oct23", lambda t: t.ge(START)),
    ):
        opened = pairs.loc[period(pairs.timestamp)]
        measured = outcomes.loc[period(outcomes.timestamp)].copy()
        measured["block_start"] = EARLY + (measured.timestamp - EARLY).dt.floor(BLOCK)
        exact = measured.loc[measured.canonical.eq(True) & measured.tape_verdict.eq(measured.verdict)]
        extra = measured.drop(index=exact.index)
        report[label] = {
            "mature_journal_entries": len(opened), "confirmed_snapshot": int(opened.snapshot_confirmed.sum()),
            "journal_has_4h": int(opened.r4h.notna().sum()), "same_cost_4h": performance(measured.net_pct),
            "matched_six_hour_definition": performance(exact.net_pct),
            "additional_one_hour_definition": performance(extra.net_pct),
            "native_score_order": score_win_order(measured, "strength", CONTEXT),
        }
    return report


def compare(ledger, settled, now):
    trained, decisions = choose_scores(ledger, now)
    common = ledger.loc[ledger.timestamp.ge(START)]
    cold, _ = choose_scores(common, now) if not common.empty else (common, [])
    early = trained.loc[trained.timestamp.lt(START)]
    after = trained.loc[trained.timestamp.ge(START)]
    control = after.assign(reference=after.probability)
    alignment = {}
    for name, frame in (("early", early), ("later", after)):
        aligned = frame.rename(columns={"logged_net": "net_pct"}).dropna(subset=["incumbent_score", "probability"])
        alignment[name] = {field: score_win_order(aligned, field, CONTEXT) for field in ("incumbent_score", "probability")}
    policies = {}
    for name in ("fixed_reference", "current_adaptive", "stable_adaptive_evidence_only"):
        older = early.loc[early[name]]
        extended = after.loc[after[name]]
        reference = cold.loc[cold[name]] if not cold.empty else cold
        completed = after.loc[after.block_start.add(BLOCK + SIGNAL_WINDOW).le(now)]
        recent = completed.block_start.max() if not completed.empty else None
        recent_result = extended.loc[extended.block_start.eq(recent), "logged_net"]
        policies[name] = {
            "early_out_of_fold": performance(older.logged_net),
            "later_calibration_since_oct23": performance(reference.logged_net),
            "later_with_earlier_calibration": performance(extended.logged_net),
            "same_count_original_score_rank": same_count(control, extended),
            "latest_completed_with_earlier_calibration": performance(recent_result),
            "added_on_common_later_signals": len(extended.index.difference(reference.index)),
            "removed_on_common_later_signals": len(reference.index.difference(extended.index)),
        }
    return {
        "early_logged_and_settled": performance(settled.loc[settled.timestamp.lt(START), "logged_net"]),
        "early_forecast_count": len(early), "common_later_forecast_count": len(after),
        "alignment": alignment, "policies": policies, "decisions": decisions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    diagnostics, direct, movement = {}, [], []
    with threadpool_limits(limits=4):
        for venue in EXCHANGES:
            market = read_market(venue, now)
            direct.append(signal_model.prepare(venue, now, market=market))
            movement.append(opportunity.prepare(venue, now, market=market)[0])
            if venue in JOURNALS:
                diagnostics[venue] = journal_report(*confirmed_journal(venue, market, now))
            print(venue, "settled market-tape entries", len(direct[-1]), "from", direct[-1].timestamp.min(), flush=True)
        scored = score_ledgers(direct, movement, now, start=EARLY)
    reports = {venue: {"journal": diagnostics.get(venue)} for venue in EXCHANGES}
    if not scored.empty:
        for venue, rows in scored.groupby("venue", sort=False):
            position = EXCHANGES.index(venue)
            source = movement[position] if venue == "bithumb" else direct[position]
            reports[venue]["six_hour_signal_replay"] = compare(rows, source, now)
    result = {
        "stage": "research_only", "observed_at_kst": now.isoformat(), "target_win_rate": TARGET,
        "early_start_kst": EARLY.isoformat(), "comparison_start_kst": START.isoformat(),
        "policy_protocol": "Use the same signal, next-quote entry, costs, models and 3-day boundaries as the existing six-hour deduplication study. Start making out-of-fold forecasts on October 11 so pre-October 23 forecasts can be measured and available settled early forecasts can calibrate the later period. The October 23 comparison uses identical later scores and only later calibration.",
        "journal_protocol": "Start from the collector's original one-hour rearm verdict journal. Confirm the timestamp, venue, ticker and displayed snapshot price against original quote tape, and direction when the tape records it. Rematch the next-quote entry and 4-hour outcome at the same costs. Record the six-hour rule overlap and keep the additional one-hour events in a distinct research cohort.",
        "exchanges": reports,
    }
    write_json(OUTPUT, result)
    for venue, report in reports.items():
        replay = report.get("six_hour_signal_replay")
        if replay:
            print(venue, "early outcomes/forecasts", replay["early_logged_and_settled"], replay["early_forecast_count"],
                  "later", replay["policies"]["current_adaptive"], flush=True)
        if report["journal"]:
            print(venue, "early journal", report["journal"]["before_oct23"], flush=True)


if __name__ == "__main__":
    main()
