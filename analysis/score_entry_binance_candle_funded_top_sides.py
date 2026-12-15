"""Seal the top liquid long and short on held Binance clocks before pricing."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_calibrated_sides_paper as sides
import score_entry_binance_candle_funded_btc_direction_holdout as replay
import score_entry_binance_candle_funded_calibrated_pair_selection as pairs
import score_entry_binance_candle_funding_balanced_holdout as balanced
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


STUDY, PRIOR = pairs.study, replay.holdout
OUT = PRIOR.OUT.with_stem("score_entry_binance_candle_funded_top_sides")
RECEIPTS = OUT.parent / ".cache/binance_funded_top_sides_receipts.json"
CLOCK = ["signal_at", "timestamp", "complete_at", "block_start", "market_regime"]
FIELDS = [*CLOCK, "cohort", "original_side", "contract", "ticker", "verdict", "probability",
          "p_calibrated_long", "p_calibrated_short"]
PAID = ["long_net_pct", "short_net_pct", "long_funding_pct", "net_pct"]


def clocks(tallies, funded, observed):
    market = PRIOR.TRANSFER.PAYOFF.funded.market_history(observed).market_state.dropna().loc[PRIOR.CUTOFF:]
    calendar = market.rename("market_regime").rename_axis("signal_at").reset_index()
    calendar["timestamp"] = calendar.signal_at + STUDY.ROTATION.ENTRY
    calendar["complete_at"] = calendar.timestamp + STUDY.ROTATION.HOLD
    calendar["block_start"] = calendar.signal_at.dt.to_period("M").dt.start_time
    calendar = calendar.loc[(calendar.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
    assigned = pd.concat([calendar.loc[calendar.signal_at.isin(pd.to_datetime(stamps, format="ISO8601"))].assign(cohort=name)
                          for name, stamps in tallies.items()], ignore_index=True)
    if len(assigned) != sum(len(stamps) for stamps in tallies.values()):
        raise ValueError("Previously reserved clocks must still have a verified closed market regime")
    blocked = PRIOR.FRESH.past_ranges.merge_windows(pd.concat([assigned, funded], ignore_index=True))
    extreme = calendar.loc[calendar.market_regime.isin(("surge", "crash"))]
    selected, available = PRIOR.FRESH.HOLDOUT.sample_clocks(extreme, blocked, per_state=24, salt="binance-top-liquid-side-extremes-v1")
    extra = extreme.loc[extreme.signal_at.isin(selected)].assign(cohort="additional_extreme_clocks")
    ranked = pd.concat([assigned, extra], ignore_index=True).sort_values("timestamp")
    if ranked.timestamp.shift(-1).lt(ranked.complete_at).any():
        raise ValueError("The direction comparisons need disjoint four-hour clocks across all calendars")
    return ranked, available


def score_universe(calendar, plan):
    inputs = PRIOR.FRESH.score_features(calendar.iloc[:0].assign(contract=""), calendar[CLOCK], include_turnover=True)
    rows = inputs.assign(origin=STUDY.ORIGIN.LIQUID, long_net=np.nan, short_net=np.nan)
    with threadpool_limits(limits=1):
        return STUDY.fixed_calibration(STUDY.PAYOFF.predict_bands(plan["payoff"], rows), plan["calibration"])


def top_scores(calendar, plan):
    scored = score_universe(calendar, plan)
    origins = calendar.set_index("signal_at").cohort
    control = scored.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True]).drop_duplicates("signal_at")
    choices = {side: [] for side in sides.SIDES}
    for stamp, group in scored.groupby("signal_at"):
        meta = group.iloc[0][CLOCK].to_dict()
        for side, offer in sides.best_offers(group).items():
            choices[side].append({**meta, "cohort": origins.at[stamp], "verdict": side, "original_side": side,
                                  "contract": offer["contract"], "ticker": offer["ticker"], "probability": offer["probability"],
                                  "p_calibrated_long": offer["p_long"], "p_calibrated_short": offer["p_short"]})
    arms = {side: STUDY.settlement.records(pd.DataFrame(rows), FIELDS) for side, rows in choices.items()}
    return arms, control


def prepare(source, earlier):
    old_paid = replay.exact_holdout(source)
    funded, _, _ = PRIOR.model.JOINT.read_tapes()
    _, plan, costs = pairs.inputs(pairs.paper.PLAN)
    if (any(source[key] != costs[key] or earlier[key] != costs[key] for key in pairs.TIMINGS)
            or source["baseline_sha256"] != costs["baseline_sha256"]
            or STUDY.ROTATION.ENTRY != pd.Timedelta(minutes=costs["entry_delay_minutes"])
            or STUDY.ROTATION.HOLD != pd.Timedelta(minutes=costs["hold_minutes"])
            or earlier["holdout_pricing"]["exact_funding"] != 2 * len(earlier["sampled_clocks_kst"])):
        raise ValueError("Both calendars must use the original exact funded timing and registered score")
    observed = min(kst_now(), STUDY.AUDIT.CASH.recent.movement.exchange_clock())
    reserved = {"balanced_calendar": earlier["sampled_clocks_kst"], "outside_recorded_windows": source["sampled_clocks_kst"]}
    calendar, available = clocks(reserved, funded, observed)
    seal, control = top_scores(calendar, plan)
    columns = ["contract", "verdict", "market_regime", "p_calibrated_long", "p_calibrated_short"]
    before = old_paid.set_index("signal_at")[columns].sort_index()
    after = control.set_index("signal_at").reindex(before.index)[columns]
    if (not before[columns[:3]].equals(after[columns[:3]])
            or not np.allclose(before[columns[3:]], after[columns[3:]], rtol=0., atol=1e-10)):
        raise ValueError("The highest original score must reproduce all 73 previously sealed controls")
    report = {**costs, "observed_at_kst": observed.isoformat(), "revision": plan["metadata"]["revision"],
              "training_cutoff_kst": plan["metadata"]["training_cutoff_kst"], "score_floor": TARGET,
              "status": "sealed_before_pricing", "additional_available_extreme_times": available,
              "reserved_clocks": STUDY.settlement.records(calendar, [*CLOCK, "cohort"]),
              "sealed_arms": seal, "seal_sha256": STUDY.proof_hash(seal),
              "protocol": ("Use the highest registered score for each side separately among liquid contracts. Sides and contracts "
                           "are selected before requesting new minute outcomes. Reuse exact matching prior receipts. "
                           "The two published calendars reuse historical times. Additional extreme clocks are disjoint from those "
                           "calendars and the exact calibration ledger. They have not been screened against every exploratory study.")}
    print("Sealed clocks by cohort and regime", calendar.groupby(["cohort", "market_regime"]).size().to_dict(), flush=True)
    return report


def comparison(arms):
    long, short = (arms[side] for side in sides.SIDES)
    common = long[["signal_at", "probability", "contract", "net_pct"]].merge(
        short[["signal_at", "probability", "contract", "net_pct"]], on="signal_at", suffixes=("_long", "_short"), validate="one_to_one")
    paid = common.dropna(subset=["net_pct_long", "net_pct_short"])
    shared_floor = paid.loc[paid.probability_long.ge(TARGET) & paid.probability_short.ge(TARGET), "signal_at"]
    data = {}
    for side, rows in arms.items():
        matched = rows.loc[rows.signal_at.isin(paid.signal_at)]
        at_floor = rows.loc[rows.probability.ge(TARGET)]
        data[side] = {"at_55": STUDY.AUDIT.quality(at_floor), "same_funded_clocks": STUDY.AUDIT.quality(matched),
                      "same_funded_clocks_both_at_55": STUDY.AUDIT.quality(matched.loc[matched.signal_at.isin(shared_floor)]),
                      "passes_55_profit_and_omissions": (at_floor.net_pct.notna().all() and STUDY.frontier.robust_at_cost(at_floor)),
                      "score_order": score_win_order(matched, "probability", ("block_start", "market_regime"))}
    return {"funded_pairs": len(paid), "pairs_both_at_55": len(shared_floor),
            "pairs_with_different_contracts": int(paid.contract_long.ne(paid.contract_short).sum()), "results": data}


def chronological_choice(arms):
    earlier = {side: rows.loc[rows.cohort.eq("balanced_calendar")] for side, rows in arms.items()}
    offered = pd.concat([rows.loc[~rows.cohort.eq("balanced_calendar")] for rows in arms.values()], ignore_index=True)
    decisions, selected = {}, []
    for (month, regime), group in offered.groupby(["block_start", "market_regime"]):
        eligible = []
        for side, rows in earlier.items():
            past = STUDY.AUDIT.recent(rows.loc[rows.market_regime.eq(regime)], month)
            qualified = past.loc[past.probability.ge(TARGET)]
            if (past.net_pct.isna().any() or not STUDY.concordance(past)["ordering_supported"]
                    or not STUDY.frontier.robust_at_cost(qualified)):
                continue
            worst = qualified.net_pct.sum() - qualified.groupby("block_start").net_pct.sum().max()
            eligible.append((worst, len(qualified), side, past.complete_at.max().isoformat()))
        if eligible:
            _, count, side, latest_exit = max(eligible)
            decisions.setdefault(month.isoformat(), {})[regime] = {"side": side, "prior_positions": count,
                                                                  "latest_prior_exit_kst": latest_exit}
            selected.append(group.loc[group.verdict.eq(side) & group.probability.ge(TARGET)])
    picked = pd.concat(selected, ignore_index=True) if selected else offered.iloc[:0]
    return {"portfolio": STUDY.AUDIT.quality(picked), "prior_decisions": decisions,
            "passes_55_profit_and_omissions": picked.net_pct.notna().all() and STUDY.frontier.robust_at_cost(picked)}


def settle(report, old):
    seal = report["sealed_arms"]
    if STUDY.proof_hash(seal) != report["seal_sha256"]:
        raise ValueError("The exact same locked candidates must be priced on a retry")
    receipts, proof = pairs.prices(seal, old, RECEIPTS, pd.Timestamp(report["observed_at_kst"]))
    arms = {}
    for side, records in seal.items():
        book = STUDY.CALIBRATION.history.intervals(pd.DataFrame(records, columns=FIELDS))
        book = book.join(receipts, on=["signal_at", "contract"], validate="one_to_one")
        arms[side] = book.assign(net_pct=book[f"{side.lower()}_net_pct"])
    names = ["all", *sorted(set(arms["LONG"].cohort))]
    results = {}
    for name in names:
        trial = arms if name == "all" else {side: rows.loc[rows.cohort.eq(name)] for side, rows in arms.items()}
        results[name] = {"all": comparison(trial), "by_regime": {
            state: comparison({side: rows.loc[rows.market_regime.eq(state)] for side, rows in trial.items()})
            for state in STUDY.CALIBRATION.STATES}}
    return {**report, "status": "settled" if proof["planned_distinct_actions"] == proof["exact_funding"] else "incomplete_funding_or_prices",
            "new_funding_coverage": proof, "results": results, "chronological_regime_side_choice": chronological_choice(arms),
            "settled_arms": {side: STUDY.settlement.records(rows, [*FIELDS, *PAID]) for side, rows in arms.items()}}


def run():
    blobs = {"btc_holdout": PRIOR.OUT.read_bytes(), "balanced_holdout": balanced.OUT.read_bytes()}
    references = {name: sha256(blob).hexdigest() for name, blob in blobs.items()}
    original, earlier = (json.loads(blobs[name]) for name in ("btc_holdout", "balanced_holdout"))
    if OUT.exists():
        report = json.loads(OUT.read_bytes())
        if report["references"] != references:
            raise ValueError("A retry requires the same two historical sample manifests")
    else:
        report = {**prepare(original, earlier), "references": references}
        write_json(OUT, report)
    paid = settle(report, pd.DataFrame(original["settled_orders"]).assign(
        signal_at=lambda rows: pd.to_datetime(rows.signal_at, format="ISO8601")))
    paid["chronological_choice_protocol"] = ("Select each regime's side once a month from earlier balanced-calendar results with supported "
                                             "score ordering, realized 55% wins and positive net after any omitted month or the best trade. "
                                             "Apply that side only to later clocks from the other calendars that reach 55 before entry.")
    write_json(OUT, paid)
    print(paid["status"], paid["new_funding_coverage"], flush=True)


if __name__ == "__main__":
    run()
