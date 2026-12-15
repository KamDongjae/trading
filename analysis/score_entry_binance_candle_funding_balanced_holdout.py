"""Price four-hour Binance clocks outside two existing validation cohorts."""
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

import score_entry_binance_candle_funding_broader_calibration as audit
import score_entry_binance_candle_funding_competing_contracts as competing
import score_entry_binance_candle_funding_paired_direction as paired
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_probability as model
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


OUT = audit.OUTPUT.with_stem("score_entry_binance_candle_funding_balanced_holdout")
HOLDOUT = pd.Timestamp("2026-01-01")
STATES = ("up", "down", "range", "surge", "crash")
CLOCKS_PER_STATE = 24


def without_overlap(rows, used):
    if used.empty:
        return rows
    starts = rows.timestamp.to_numpy()[:, None]
    ends = rows.complete_at.to_numpy()[:, None]
    blocked = (starts < used.complete_at.to_numpy()) & (ends > used.timestamp.to_numpy())
    return rows.loc[~blocked.any(axis=1)]


def sample_clocks(proposals, used, *, per_state=CLOCKS_PER_STATE, salt="binance-2026-regime-validation"):
    fields = ["signal_at", "timestamp", "complete_at", "market_regime"]
    if proposals.groupby("signal_at")[fields[1:]].nunique().gt(1).any(axis=None):
        raise ValueError("Each original clock must have one regime and one modeled four-hour interval")
    clocks = without_overlap(proposals[fields].drop_duplicates("signal_at"), used)
    order = clocks.signal_at.map(lambda t: sha256(f"{salt}:{t.isoformat()}".encode()).hexdigest())
    ranked = clocks.assign(order=order).sort_values("order")
    groups = {state: iter(ranked.loc[ranked.market_regime.eq(state)].itertuples()) for state in STATES}
    selected = []
    intervals = []
    for _ in range(per_state):
        for candidates in groups.values():
            for row in candidates:
                if any(row.timestamp < end and row.complete_at > start for start, end in intervals):
                    continue
                selected.append(row.signal_at)
                intervals.append((row.timestamp, row.complete_at))
                break
    return sorted(selected), {state: int(clocks.market_regime.eq(state).sum()) for state in STATES}


def fit_scores(holdout, archive, *, monthly):
    earlier = archive.assign(move=archive.p_long + archive.p_short)
    move = holdout.p_long + holdout.p_short
    if not (earlier.move.gt(0.).all() and earlier.move.le(1.).all() and move.gt(0.).all() and move.le(1.).all()):
        raise ValueError("Each contract needs a valid prior for cost-sized movement")
    earlier = earlier.assign(
        movement_prior=earlier.move.clip(.025, .975), direction_prior=(earlier.p_long / earlier.move).clip(.025, .975),
        moved=earlier.long_net.gt(0.) | earlier.short_net.gt(0.), long_won=earlier.long_net.gt(0.),
    )
    offers = holdout.assign(
        movement_prior=move.clip(.025, .975), direction_prior=(holdout.p_long / move).clip(.025, .975),
    )
    frames, receipts = [], []
    for month, group in offers.groupby("block_start", sort=True):
        boundary = month if monthly else HOLDOUT
        history = audit.recent(earlier, boundary).dropna(subset=["long_net", "short_net"])
        fitted, evidence = {}, {}
        for head, subset in (("moved", history), ("long_won", history.loc[history.moved])):
            params, evidence[head] = model.fit(subset, head, context=False)
            matrix = model.design(group, head, context=False).to_numpy()
            fitted[head] = pd.Series(expit(matrix @ params), index=group.index)
        revised = model.combine(fitted["moved"], fitted["long_won"])
        frames.append(group.assign(p_long=revised.p_long, p_short=revised.p_short))
        receipts.append({"month_kst": month.isoformat(), "training_boundary_kst": boundary.isoformat(), "fits": evidence})
    return pd.concat(frames).sort_index(), receipts


def evaluate(bank):
    actions = model.actions(bank.assign(net_pct=bank.long_net, short_net_pct=bank.short_net))
    booked = model.allocate(actions)
    filtered = booked.loc[booked.probability.ge(TARGET)]
    matched = actions.dropna(subset=["net_pct"])
    by_context = ["market_regime", "verdict"]
    return {
        "all_signal_clocks": costs.robust(booked),
        "above_55": costs.robust(filtered),
        "score_order_on_verified_actions": score_win_order(matched, "probability", ("block_start", *by_context)),
        "forced_entries_by_regime_and_side": {f"{state}/{side}": costs.robust(rows)
                                              for (state, side), rows in booked.groupby(by_context)},
        "at_least_55_by_regime_and_side": {f"{state}/{side}": costs.robust(rows)
                                          for (state, side), rows in filtered.groupby(by_context)},
    }


def exclusion_windows(ledger, checksums, rotation_panel):
    existing = ledger[["timestamp", "complete_at"]].drop_duplicates()
    overlap_sources = {"broader_funding": len(existing)}
    if rotation_panel is not None:
        rotation = joblib.load(rotation_panel)
        if rotation["references"] != checksums:
            raise ValueError("The rotation exclusions must come from the same underlying archive")
        windows = pd.concat(rotation["books"].values())[["timestamp", "complete_at"]].drop_duplicates()
        overlap_sources["rotation"] = len(windows)
        existing = pd.concat([existing, windows]).drop_duplicates()
    return existing, overlap_sources


def two_contract_tape(rows):
    if rows.empty:
        raise ValueError("No four-hour clock remains after exclusions")
    contracts = rows.groupby("signal_at").contract
    if contracts.nunique().ne(2).any() or contracts.size().ne(2).any():
        raise ValueError("The balanced audit requires two distinct original symbols per sampled clock")
    long = rows.verdict.eq("LONG")
    tape = rows.assign(p_long=rows.p_native.where(long, rows.p_reverse), p_short=rows.p_reverse.where(long, rows.p_native), verdict="LONG")
    return tape.set_index(audit.ACTION, drop=False).rename_axis(["clock_key", "contract_key", "side_key"]).sort_index()


def original_training_bank(ledger, expanded_cache, refs):
    paired_ledger = paired.pair_outcomes(paired.original_quotes(ledger, expanded_cache, refs))
    return competing.original_tape(audit.execute(paired_ledger, "probability"))


def main(args):
    ledger, refs, old_coverage = audit.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    checksums = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    existing, overlap_sources = exclusion_windows(ledger, checksums, args.rotation_panel)
    proposals = paired.OVERLAP.cached_proposals(args.expanded_cache, HOLDOUT.year, checksums)["proposals"]
    clocks, eligible = sample_clocks(proposals, existing)
    tape = two_contract_tape(proposals.loc[proposals.signal_at.isin(clocks)])
    observed = min(kst_now(), audit.CASH.recent.movement.exchange_clock())
    holdout, verified = competing.settle_alternatives(tape, observed, args.holdout_receipts)
    training_bank = original_training_bank(ledger, args.expanded_cache, refs)
    for book in (holdout, training_bank):
        if (book.long_net.gt(0.) & book.short_net.gt(0.)).any():
            raise ValueError("Both sides of the same four-hour contract cannot be profitable after costs")
    fixed, fixed_fits = fit_scores(holdout, training_bank, monthly=False)
    adaptive, monthly_fits = fit_scores(holdout, training_bank, monthly=True)
    outcomes = {"original": evaluate(holdout), "fixed_before_2026": evaluate(fixed), "monthly_archive_only": evaluate(adaptive)}
    dated = holdout.assign(exact=holdout.long_net.notna() & holdout.short_net.notna())
    verified_by_state = {state: {"clocks": group.signal_at.nunique(), "exact_contracts": int(group.exact.sum()),
                                  "both_contracts_verified": int(group.groupby(level="clock_key").exact.all().sum()),
                                  "contracts_with_both_original_scores_below_55": int(group[["p_long", "p_short"]].max(axis=1).lt(TARGET).sum())}
                         for state, group in dated.groupby("market_regime")}
    write_json(OUT, {"references": refs, "fee_per_side": audit.FEE, "slippage_per_side": audit.SLIP, "entry_delay_minutes": 5,
                     "hold_minutes": 240, "existing_sets_excluded": overlap_sources, "prior_funding_coverage": old_coverage,
                     "sampled_clocks_kst": [clock.isoformat() for clock in clocks], "unused_clocks_by_regime": eligible,
                     "verified_by_regime": verified_by_state, "holdout_pricing": verified,
                     "fixed_training": fixed_fits, "monthly_training": monthly_fits, "results": outcomes,
                     "protocol": ("Choose date hashes before reading any payoff, round-robin across all five regimes, and reserve "
                         "nonoverlapping four-hour windows. Exclude every window intersecting the broader funding study or the optional "
                         "rotation panel. Price both original contracts in both directions. Never use the expanded outcomes in training. "
                         "Compare scored entries above 55%, using either training frozen before 2026 or earlier ordinary funded archive results.")})
    print("Independent clocks", len(clocks), "exact contracts", verified["exact_funding"], "of", len(tape), flush=True)


if __name__ == "__main__":
    parser = audit.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path)
    parser.add_argument("--holdout-receipts", type=Path, required=True)
    main(parser.parse_args())
