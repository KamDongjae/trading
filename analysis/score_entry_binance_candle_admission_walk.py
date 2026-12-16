"""Walk funded four-hour admission rules forward by market regime and direction."""

from bisect import bisect_left
from collections import defaultdict
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_followthrough_extension as extension
import score_entry_binance_candle_raw_direction_policy as policy
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, cross = extension.REF, extension.STUDY, extension.cross
trend, rank, nominee = extension.trend, extension.rank, extension.nominee
OUT = extension.OUT.with_stem("score_entry_binance_candle_admission_walk")
RAW = "raw_nomination"
FIXED = trend.METHODS[0]
CUTS = (.45, .50, .55, .575, .60)
GATES = ("all", "unanimous")
CADENCE = pd.Timedelta(hours=policy.REVIEW_HOURS)
FIELDS = ["signal_at", "fill_at", "complete_at", "probability", "verdict", "price_sign",
          "fixed_score", "fixed_side", "fixed_net", "trial_net", "score_valid", "contract", "cohort"]


def sources():
    original, _, _, terms, hashes = nominee.source_book()
    base, later = (path.read_bytes() for path in (trend.OUT, extension.OUT))
    prior, more = map(json.loads, (base, later))
    reference = {**hashes, "trend_followthrough_sha256": sha256(base).hexdigest()}
    if (prior["sources"] != hashes or more["sources"] != reference or more["status"] != "settled"
            or more["funding_coverage"]["missing_exact"] or STUDY.proof_hash(prior["proof"]) != prior["proof_sha256"]
            or STUDY.proof_hash(more["frozen"]) != more["seal_sha256"]
            or STUDY.proof_hash(more["independent"]) != more["independent_sha256"]
            or any(report[key] != value for report in (prior, more) for key, value in terms.items())):
        raise ValueError("Use the original three sealed forecasts and all their exact funded receipts")
    extended = REF.PARSE(pd.DataFrame(more["frozen"]["plan"]))
    archives, _, _, _ = rank.source_reports()
    exact = cross.depth.leaders.receipt_rows(rank.nomination.receipts.distinct_receipts(*archives, more))
    original = original.loc[original.signal_at.ge(REF.START)]
    if original.signal_at.isin(extended.signal_at).any():
        raise ValueError("The first and second study cannot reuse a market clock")
    ledger = extension.attach(original, extended, exact)
    windows = ledger[["timestamp", "complete_at"]].drop_duplicates().sort_values("timestamp")
    if (windows.timestamp.shift(-1).lt(windows.complete_at).any() or ledger.duplicated(REF.KEYS).any()
            or ledger[["long_net_pct", "short_net_pct", "price_sign"]].isna().any(axis=None)):
        raise ValueError("The policy replay requires distinct four-hour holding windows and both paid directions")
    forecasts = {name: REF.PARSE(pd.DataFrame([*prior["proof"]["forecasts"][name], *more["frozen"]["forecasts"][name]]))
                 for name in trend.METHODS}
    return ledger, forecasts, terms, {**reference, "followthrough_extension_sha256": sha256(later).hexdigest()}


def rate(ledger, forecasts):
    data = ledger.assign(signed_strength=ledger.price_up_probability - ledger.price_down_probability)
    rates = [*REF.KEYS, "verdict", "probability", "signed_strength"]
    frozen = {name: data[REF.KEYS].merge(rows[rates], on=REF.KEYS, how="left", validate="one_to_one") for name, rows in forecasts.items()}
    if any(not rows["verdict"].isin(cross.SIDES).all() or not rows["probability"].between(0., 1.).all() for rows in frozen.values()):
        raise ValueError("Every market window needs all of its original frozen directions and probabilities")
    votes = sum((rows.verdict.eq("LONG").astype(int) for rows in frozen.values()))
    original = frozen[FIXED]
    fixed_long = original.verdict.eq("LONG")
    eligible = {}
    for name, ratings in ((RAW, data[rates]), *frozen.items()):
        long = ratings.verdict.eq("LONG")
        if not long.eq(ratings.signed_strength.ge(0.)).all():
            raise ValueError("Trade direction must agree with the published signal strength")
        arm = data.assign(verdict=ratings.verdict, probability=ratings.probability,
                          trial_net=data.long_net_pct.where(long, data.short_net_pct),
                          fixed_side=original.verdict, fixed_score=original.probability.where(fixed_long.eq(long)),
                          fixed_net=data.long_net_pct.where(fixed_long, data.short_net_pct), fill_at=data.timestamp,
                          unanimous=votes.eq(len(frozen)).where(long, votes.eq(0)))
        eligible[name] = {}
        for gate in GATES:
            allowed = arm.unanimous if gate == "unanimous" else pd.Series(True, index=arm.index)
            offers = arm.assign(score_valid=allowed, probability=arm.probability.where(allowed, -1.))
            leaders = rank.nomination.leaders(offers).sort_values(["signal_at", "contract"])
            for (state, side), rows in leaders.groupby(["market_regime", "verdict"], sort=True):
                eligible[name][gate, state, side] = cross.RECORD(rows, FIELDS)
    return eligible


def month_checks(rows, floor):
    paid = [row for row in rows if row["probability"] >= floor]
    if len(paid) < MIN_CALIBRATION:
        return {}
    months = {}
    for row in paid:
        stats = months.setdefault(row["signal_at"][:7], [0, 0, 0.])
        value = row["trial_net"]
        stats[0] += 1
        stats[1] += int(value > 0.)
        stats[2] += value
    if len(months) < MIN_CONFIRMATION_MONTHS:
        return {}
    n, wins, net = (sum(values) for values in zip(*months.values(), strict=True))
    return {month: {"n": n - count, "wins": wins - w, "net_pct": net - cash,
                    "passes": bool(wins - w >= TARGET * (n - count) and net - cash > 0.)}
            for month, (count, w, cash) in months.items()}


def shortlist(rows, floor):
    months = month_checks(rows, floor)
    if not months or not all(row["passes"] for row in months.values()):
        return None
    return policy.proof(rows, floor)


def confirmation_checks(rows, cut, proof):
    months = month_checks(rows, cut)
    ordering = proof["score_order"]
    matched = proof["matched_trade_count_and_cost"]["omit_each_month"]
    checks = {"win_rate_and_profit": proof["funded"]["meets_55_and_positive_net_in_this_sample"],
              "without_best_trade": proof["funded_without_best_trade"]["meets_55_and_positive_net_in_this_sample"],
              "each_month_omission": bool(months) and all(row["passes"] for row in months.values()),
              "equal_count_each_month_omission": bool(matched) and all(row["net_delta_pct_points"] > 0. and row["losses_avoided"] > 0 for row in matched.values()),
              "price_direction_not_worse": proof["extra_correct_price_directions_on_same_clocks"] >= 0,
              "order_of_winners_and_losses": ordering["win_loss_pairs"] >= MIN_CALIBRATION and ordering["winning_score_higher_pct"] > 50.}
    return {"failed_checks": [name for name, passed in checks.items() if not passed], "omit_each_month": months}


def qualify(training, *, cuts=CUTS):
    candidates = []
    for (method, gate), rows in training.items():
        for cut in cuts:
            proof = shortlist(rows, cut)
            if proof and proof["passes"]:
                margins = proof["matched_trade_count_and_cost"]["omit_each_month"]
                candidates.append((min(row["net_delta_pct_points"] for row in margins.values()), proof["verified_clocks"], -cut,
                                   method, gate, proof))
    best = max(candidates, key=lambda entry: entry[:5], default=None)
    return None if best is None else {"model": best[3], "gate": best[4], "cut": -best[2], "training": best[5]}


def settled_statistics(rows):
    net = pd.Series([row["trial_net"] for row in rows], dtype=float)
    before = pd.Series([row["fixed_net"] for row in rows], dtype=float)
    direction_hits = sum((row["verdict"] == "LONG") == (row["price_sign"] > 0.) for row in rows if row["price_sign"] != 0.)
    return {"paid": observed_target(net), "fixed_same_contract_and_clock": observed_target(before), "price_direction_hits": direction_hits,
            "months": len({row["signal_at"][:7] for row in rows})}


def observe(frames, cohort, *, cross_calendar, cuts=CUTS):
    contexts = sorted({(state, side) for rows in frames.values() for _, state, side in rows})
    proposals, history = [], []
    for state, side in contexts:
        variants = {(model, gate): offers.get((gate, state, side), []) for model, offers in frames.items() for gate in GATES}
        clocks = sorted({row["signal_at"] for rows in variants.values() for row in rows if row["cohort"] == cohort})
        if not clocks:
            continue
        held = {key: {row["signal_at"]: row for row in rows if row["cohort"] == cohort} for key, rows in variants.items()}
        training = {key: [row for row in rows if not cross_calendar or row["cohort"] != cohort] for key, rows in variants.items()}
        ready = {key: [(pd.Timestamp(row["complete_at"]) + policy.READY_LAG).isoformat() for row in rows] for key, rows in training.items()}
        signals = defaultdict(list)
        for clock in clocks:
            signals[pd.Timestamp(clock).floor(CADENCE)].append(clock)
        dates = {key: [row["signal_at"] for row in rows] for key, rows in training.items()}
        blocks = set(signals)
        blocks |= {pd.Timestamp(stamp).floor(CADENCE) + CADENCE for stamps in ready.values() for stamp in stamps}
        review_blocks = sorted(block for block in blocks if REF.START <= block <= pd.Timestamp(clocks[-1]).floor(CADENCE))
        state_of_rule, frozen, signature = "awaiting_training", None, None
        for block in review_blocks:
            now = block.isoformat()
            current = signals.get(block, ())
            if now in current:
                append_signal(proposals, held, state_of_rule, frozen, now)
            boundary = (block - policy.LOOKBACK).isoformat()
            span = tuple((key, bisect_left(dates[key], boundary), bisect_left(ready[key], now)) for key in training)
            if span != signature or state_of_rule in policy.FAILED_STATES:
                signature = span
                prior = {key: training[key][first:last] for key, first, last in span}
                previous = state_of_rule
                if state_of_rule == "awaiting_training" or state_of_rule in policy.FAILED_STATES:
                    choice = qualify(prior, cuts=cuts)
                    if choice:
                        frozen = {**choice, "trained_at_kst": now, "review_at_kst": now}
                        state_of_rule = "awaiting_confirmation"
                    else:
                        frozen, state_of_rule = None, "awaiting_training"
                else:
                    sample = prior[frozen["model"], frozen["gate"]]
                    later = [row for row in sample if row["signal_at"] > frozen["trained_at_kst"]]
                    # Confirmation evaluates the one frozen hypothesis, without trying a different floor on the same sample.
                    if len(later) >= MIN_CALIBRATION:
                        proof = policy.proof(later, frozen["cut"])
                        if proof["enough_evidence"]:
                            checks = confirmation_checks(later, frozen["cut"], proof)
                            state_of_rule = "confirmed" if not checks["failed_checks"] else "confirmation_failed"
                            frozen = {**frozen, "forward": proof, "confirmation_checks": checks, "review_at_kst": now}
                    if confirmation := frozen.get("confirmed_at_kst"):
                        recent = policy.monitor_rule(sample, frozen["cut"], confirmation)
                        if recent["enough_evidence"] and not recent["passes"]:
                            state_of_rule = "performance_failed"
                            frozen = {**frozen, "post_confirmation": recent, "review_at_kst": now}
                    elif state_of_rule == "confirmed":
                        frozen["confirmed_at_kst"] = now
                if state_of_rule != previous or not history or history[-1]["regime"] != state or history[-1]["side"] != side:
                    latest = max((ready[key][last - 1] for key, first, last in span if first < last), default=None)
                    history.append({"regime": state, "side": side, "status": state_of_rule, "review_at_kst": now,
                                    "latest_prior_settlement_kst": latest, "rule": frozen})
            for clock in current:
                if clock > now:
                    append_signal(proposals, held, state_of_rule, frozen, clock)
    offers = sorted(proposals, key=lambda row: (row["signal_at"], -row["probability"], row["contract"]))
    acted = policy.disjoint_entries(offers)
    return {"opportunity_clocks": len({row["signal_at"] for frame in frames.values() for rows in frame.values() for row in rows if row["cohort"] == cohort}),
            "positions": settled_statistics(acted), "actions": acted, "transitions": history}


def append_signal(proposals, held, status, frozen, clock):
    if status != "confirmed":
        return
    row = held[frozen["model"], frozen["gate"]].get(clock)
    if row and row["probability"] >= frozen["cut"]:
        if frozen["review_at_kst"] >= clock:
            raise ValueError("An order must use the previous completed review at an exact boundary")
        proposals.append({**row, "model": frozen["model"], "cut": frozen["cut"], "sealed_review_at_kst": frozen["review_at_kst"]})


def diagnostics(frames):
    output = {}
    for model, variants in frames.items():
        for (gate, state, side), rows in variants.items():
            cells = output.setdefault(model, {}).setdefault(f"{gate}/{state}/{side}", {})
            for cut in CUTS:
                accepted = [row for row in rows if row["probability"] >= cut]
                if accepted:
                    cells[f"{cut:.3f}"] = settled_statistics(accepted)
    return output


def main():
    ledger, scores, terms, hashes = sources()
    frames = rate(ledger, scores)
    print("Replaying", len(ledger), "paid contracts from", ledger.signal_at.nunique(), "distinct clocks", flush=True)
    comparisons = {}
    for label, other in (("prior_other_calendars", True), ("prior_settlements", False)):
        comparisons[label] = {}
        for calendar in sorted(ledger.cohort.unique()):
            value = observe(frames, calendar, cross_calendar=other)
            comparisons[label][calendar] = value
            print(label, calendar, value["positions"]["paid"]["n"], "admissions", flush=True)
    evidence = {"policies": comparisons, "fixed_cut_diagnostics": diagnostics(frames)}
    write_json(OUT, {**terms, "status": "historical_validation", "sources": hashes, "observed_at_kst": kst_now().isoformat(),
        "paid_contracts": len(ledger), "opportunity_clocks": ledger.signal_at.nunique(), "cadence_hours": policy.REVIEW_HOURS,
        "candidate_cuts": list(CUTS), "actual_win_floor": TARGET, "proof": evidence, "proof_sha256": STUDY.proof_hash(evidence),
        "scope": "Compare model score thresholds and agreement across frozen price models in each market regime and direction. "
                 "Every rule needs earlier, funded equal-count evidence and its own later confirmation. At most one position per "
                 "four-hour market window. Approval uses the realized win target even when the chosen model score cutoff is lower."})


if __name__ == "__main__":
    main()
