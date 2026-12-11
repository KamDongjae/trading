"""Observe a frozen funded SHORT exit on newly sealed paper signals."""
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import requests

import score_entry_binance_candle_funding_exit_forward as exit_forward
import score_entry_binance_candle_funding_forward as funding
import score_entry_binance_marginal_confirmation_shadow as quotes
from score_entry_binance_funding_payments import cashflows, exit_funding_bounds, position_payments
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, observed_target
from simulation_review import write_json


PLAN = funding.plan_store.blend.OUTPUT.parents[1] / "strategies" / "binance_funding_short_trailing_paper.json"
POLICY = {"activate": 3., "giveback": 2., "initial_stop": 7.}
COHORTS = ("official", "paired_observation")
SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_short_trailing_exit (
    trial_revision TEXT NOT NULL,
    cohort TEXT NOT NULL,
    signal_id INTEGER NOT NULL,
    exit_bar_close_at TEXT NOT NULL,
    price_net_pct REAL NOT NULL,
    exit_reason TEXT NOT NULL,
    PRIMARY KEY (trial_revision, cohort, signal_id)
);
"""


def signature(config):
    data = {key: value for key, value in config.items() if key != "revision"}
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load(path):
    plan = json.loads(path.read_bytes())
    if (plan["revision"] != signature(plan) or plan["recipe"] != POLICY or plan["raw_win_floor"] != TARGET
            or (plan["fee_per_side"], plan["slippage_per_side"], plan["hold_minutes"], plan["entry_delay_minutes"])
            != (exit_forward.stop.FEE, exit_forward.stop.SLIP, exit_forward.PERIODS, int(funding.combined.ENTRY / funding.combined.MINUTE))
            or set(plan["short_cuts"]) != set(funding.audit.REGIMES)
            or not all(TARGET <= cut <= 1. for cut in plan["short_cuts"].values())
            or pd.Timestamp(plan["latest_calibration_exit_kst"]) >= pd.Timestamp(plan["registered_at_kst"])):
        raise ValueError("The frozen SHORT exit trial did not match its registered timeline, score floor or costs")
    return plan


def register(args, *, path=PLAN, now=kst_now):
    from score_entry_binance_candle_funded_short_trailing import OUT, AUDIT
    import score_entry_binance_candle_funding_causal_tail as tail

    if path.is_file():
        return load(path)
    evidence = OUT.read_bytes()
    historical = json.loads(evidence)
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    if refs != historical["references"] or historical["comparison_recipes"]["stop_7_trail_3_back_2"] != POLICY:
        raise ValueError("The paper policy must match the published funded trailing experiment")
    calibrated, _ = AUDIT.forecast(ledger, "probability")
    reference = AUDIT.execute(calibrated.loc[calibrated.calibrated.ge(TARGET)], "calibrated")
    registered = now()
    boundary = registered.to_period("M").start_time
    known = AUDIT.recent(reference, boundary).loc[lambda rows: rows.verdict.eq("SHORT") & rows.probability.ge(TARGET)
                                                 & rows.net_pct.notna()]
    if not tail.supported(known):
        raise ValueError("There is insufficient earlier funded evidence to freeze a median SHORT score")
    cuts, counts = {}, {}
    for regime in funding.audit.REGIMES:
        local = known.loc[known.market_regime.eq(regime)]
        sample = local if tail.supported(local) else known
        cuts[regime] = max(TARGET, float(sample.probability.median()))
        counts[regime] = len(sample)
    historic = historical["fixed_policy_diagnostics"]["median_entries"]["fixed_5m__stop_7_trail_3_back_2"]
    config = {"registered_at_kst": registered.isoformat(), "historical_sha256": sha256(evidence).hexdigest(),
              "calibration_boundary_kst": boundary.isoformat(), "latest_calibration_exit_kst": known.complete_at.max().isoformat(),
              "short_cuts": cuts, "prior_settled_by_regime": counts, "recipe": POLICY, "raw_win_floor": TARGET,
              "fee_per_side": historical["fee_per_side"], "slippage_per_side": historical["slippage_per_side"],
              "hold_minutes": historical["hold_minutes"], "entry_delay_minutes": historical["entry_delay_minutes"],
              "historical_robustness_passed": historic["passed"]}
    config["revision"] = signature(config)
    write_json(path, config)
    return load(path)


def cohort(books, plan, observed):
    registered = pd.Timestamp(plan["registered_at_kst"])
    frames = [funding.regime_review.normalize_book(books[name], observed)
              .sort_values(["signal_at", "sealed_at", "id"]).assign(cohort=name) for name in COHORTS]
    visible = pd.concat(frames, ignore_index=True)
    visible = visible.loc[visible.signal_at.gt(registered) & visible.sealed_at.gt(registered) & visible.verdict.eq("SHORT")]
    visible = visible.drop_duplicates("signal_at")
    accepted = visible.loc[visible.probability.ge(visible.market_regime.map(plan["short_cuts"]))]
    return funding.regime_review.EXECUTION.DISJOINT(accepted), len(visible)


def review(db, books, audits, payments, observed, *, path=PLAN, fetch=quotes.fetch_closed):
    if not path.is_file():
        return {"status": "not_registered"}
    plan = load(path)
    if pd.Timestamp(plan["registered_at_kst"]) > observed:
        return {"status": "not_yet_registered"}
    if any(audits.get(name, {}).get("status") != "passed" for name in COHORTS):
        return {"status": "awaiting_verified_journals", "revision": plan["revision"]}
    booked, visible = cohort(books, plan, observed)
    due = booked.loc[booked.complete_at.le(observed)]
    db.execute(SCHEMA)
    compared, errors = [], []
    read = "SELECT exit_bar_close_at,price_net_pct,exit_reason FROM paper_short_trailing_exit WHERE trial_revision=? AND cohort=? AND signal_id=?"
    fetched = 0
    for row in due.loc[due.settled_at.notna()].itertuples():
        key = (row.contract, row.signal_at.isoformat(), row.complete_at.isoformat())
        events, _ = payments.get(key, (None, None))
        if events is None:
            continue
        receipt_key = (plan["revision"], row.cohort, int(row.id))
        cached = db.execute(read, receipt_key).fetchone()
        if cached is None:
            if fetched >= 12:
                continue
            fetched += 1
            try:
                bar, _, net, reason = exit_forward.settle(row, fetch, observed, simulator=exit_forward.stop.simulate_trailing,
                                                           policy=plan["recipe"])
            except (KeyError, ValueError, RuntimeError, requests.RequestException) as failure:
                errors.append({"id": int(row.id), "cohort": row.cohort, "detail": str(failure)})
                continue
            with db:
                db.execute("INSERT OR IGNORE INTO paper_short_trailing_exit VALUES(?,?,?,?,?,?)", (*receipt_key, bar, net, reason))
            cached = db.execute(read, receipt_key).fetchone()
        bar, net, reason = cached
        closed = pd.Timestamp(bar)
        if not row.timestamp < closed <= row.complete_at:
            raise ValueError("A trailing exit receipt falls outside the sealed four-hour position")
        fixed = cashflows(row, row.entry_price, events)
        cash = fixed["funding_pct"] if reason == "held_4h" else exit_funding_bounds(position_payments(row, row.entry_price, events), closed)[0]
        compared.append((row.block_start, row.market_regime, fixed["all_in_net_pct"], net + cash))
    settled = pd.DataFrame(compared, columns=["month", "regime", "fixed", "trailing"])
    fixed, trial = (observed_target(settled[field]) for field in ("fixed", "trailing"))
    delta = settled.trailing - settled.fixed
    omissions = {month.isoformat(): {"trailing": observed_target(settled.loc[settled.month.ne(month), "trailing"]),
                                    "net_delta_pct": float(delta.loc[settled.month.ne(month)].sum())}
                 for month in sorted(settled.month.unique())}
    passed = (len(settled) == len(due) and len(settled) >= MIN_CALIBRATION and len(omissions) >= 3
              and trial["meets_55_and_positive_net_in_this_sample"] and delta.sum() > 0.
              and all(item["net_delta_pct"] > 0. and item["trailing"]["meets_55_and_positive_net_in_this_sample"]
                      for item in omissions.values()))
    return {"status": "collecting_outcomes" if len(booked) else "awaiting_candidates", "revision": plan["revision"],
            "registered_at_kst": plan["registered_at_kst"], "short_cuts": plan["short_cuts"], "recipe": plan["recipe"],
            "sealed_short_signals": visible, "booked": len(booked), "awaiting_four_hours": len(booked) - len(due),
            "due_without_verified_pair": len(due) - len(settled), "fixed": fixed, "trailing": trial,
            "by_regime": {regime: {"fixed": observed_target(rows.fixed), "trailing": observed_target(rows.trailing),
                                   "net_delta_pct": float((rows.trailing - rows.fixed).sum())}
                          for regime, rows in settled.groupby("regime", sort=True)},
            "net_delta_pct": float(delta.sum()), "omitting_each_month": omissions, "passes_forward_validation": bool(passed),
            "quote_errors": errors}


if __name__ == "__main__":
    from score_entry_binance_candle_funded_short_trailing import AUDIT

    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    print(json.dumps(register(parser.parse_args()), allow_nan=False))
