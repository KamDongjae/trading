"""Verify whether older low-score cash outcomes improve later four-hour entry decisions."""
from pathlib import Path
import json

import pandas as pd

import score_entry_binance_candle_funding_balanced_holdout as holdout
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


AUDIT, MODEL = holdout.audit, holdout.model
OUT = holdout.OUT.with_stem("score_entry_binance_candle_funding_low_score_learning")
TRAIN_YEARS = (2024, 2025)
TRAIN_CLOCKS_PER_YEAR_STATE = 10
TRAIN_SALT = "binance-low-score-learning-v1"
CUTS = (.20, .25, .30, .35, .40, .45, .50, .55)


def training_sample(cache, refs, existing):
    samples, coverage = [], {}
    for year in TRAIN_YEARS:
        proposals = holdout.paired.OVERLAP.cached_proposals(cache, year, refs)["proposals"]
        max_by_clock = proposals.groupby("signal_at")[["p_native", "p_reverse"]].transform("max").max(axis=1)
        low = proposals.loc[max_by_clock.lt(TARGET) & proposals.complete_at.lt(holdout.HOLDOUT)]
        clocks, eligible = holdout.sample_clocks(low, existing, per_state=TRAIN_CLOCKS_PER_YEAR_STATE, salt=TRAIN_SALT)
        sample = low.loc[low.signal_at.isin(clocks)]
        samples.append(sample)
        windows = sample[["timestamp", "complete_at"]].drop_duplicates()
        existing = pd.concat([existing, windows], ignore_index=True)
        coverage[str(year)] = {"eligible_by_regime": eligible,
                               "sampled_by_regime": sample.groupby("market_regime").signal_at.nunique().to_dict(),
                               "sampled_clocks_kst": [clock.isoformat() for clock in clocks]}
    return holdout.two_contract_tape(pd.concat(samples)), coverage


def actions(tape):
    return MODEL.actions(tape.assign(net_pct=tape.long_net, short_net_pct=tape.short_net))


def best_cut(history):
    matches = []
    for cut in CUTS:
        booked = MODEL.allocate(history.loc[history.probability.ge(cut)])
        report = holdout.costs.robust(booked)
        if report["passed_55_and_profit"]:
            stats = report["result"]["verified"]
            matches.append((stats["n"], stats["sum_net_pct"], cut, report))
    if not matches:
        return None
    _, _, cut, report = max(matches, key=lambda candidate: candidate[:3])
    return {"cut": cut, "prior_evidence": report}


def adaptive_cuts(validation, scored_history):
    """Use out-of-fold cut scores and their settled cashflows, excluding the final validation set."""
    history = actions(scored_history)
    available = actions(validation)
    picks, receipts = [], []
    for boundary, offers in available.groupby("block_start", sort=True):
        settled = AUDIT.recent(history, boundary).dropna(subset=["net_pct"])
        decisions = {}
        for (state, side), group in offers.groupby(["market_regime", "verdict"], sort=True):
            past = settled.loc[settled.market_regime.eq(state) & settled.verdict.eq(side)]
            rule = best_cut(past) if not past.empty else None
            chosen = group.loc[group.probability.ge(rule["cut"])] if rule else group.iloc[:0]
            decisions[f"{state}/{side}"] = {"prior_distinct_clocks": past.signal_at.nunique(), "rule": rule,
                                           "offered_passes": len(chosen)}
            picks.append(chosen)
        receipts.append({"month_kst": boundary.isoformat(), "latest_cut_outcome_kst": (
            settled.complete_at.max().isoformat() if not settled.empty else None), "decisions": decisions})
    return MODEL.allocate(pd.concat(picks)), receipts


def compare(hold, regular, expanded, scored_history):
    picks, decisions = adaptive_cuts(expanded, scored_history)
    same_clock = MODEL.allocate(actions(hold.loc[hold.signal_at.isin(picks.signal_at)]))
    if len(picks) != len(same_clock) or set(picks.signal_at) != set(same_clock.signal_at):
        raise ValueError("The matched comparison must preserve the exact set of trade clocks")
    return {
        "ordinary_archive": holdout.evaluate(regular),
        "includes_low_score_archive": holdout.evaluate(expanded),
        "regime_side_empirical_cuts": holdout.costs.robust(picks),
        "original_same_clocks": holdout.costs.robust(same_clock),
        "monthly_cut_receipts": decisions,
    }


def main(args):
    prior_report = json.loads(args.holdout_report.read_bytes())
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    if refs != prior_report["references"]:
        raise ValueError("The validation dates must match the original funded proposal archive")
    checksums = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    existing, exclusions = holdout.exclusion_windows(ledger, checksums, args.rotation_panel)
    proposals = holdout.paired.OVERLAP.cached_proposals(args.expanded_cache, holdout.HOLDOUT.year, checksums)["proposals"]
    clocks, _ = holdout.sample_clocks(proposals, existing)
    if [clock.isoformat() for clock in clocks] != prior_report["sampled_clocks_kst"]:
        raise ValueError("The validation cohort does not reproduce on the original window exclusions")
    tape = holdout.two_contract_tape(proposals.loc[proposals.signal_at.isin(clocks)])
    older, coverage = training_sample(args.expanded_cache, checksums,
                                      pd.concat([existing, tape[["timestamp", "complete_at"]]]).drop_duplicates())
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    older, older_prices = holdout.competing.settle_alternatives(older, observed, args.training_receipts)
    validation, validation_prices = holdout.competing.settle_alternatives(tape, observed, args.holdout_receipts)
    ordinary = holdout.original_training_bank(ledger, args.expanded_cache, refs)
    exact = older.dropna(subset=["long_net", "short_net"])
    both = pd.concat([ordinary, exact], ignore_index=True)
    if (both.long_net.gt(0.) & both.short_net.gt(0.)).any():
        raise ValueError("A funded training contract cannot profit on both sides")
    regular, ordinary_fits = holdout.fit_scores(validation, ordinary, monthly=True)
    expanded, new_fits = holdout.fit_scores(validation, both, monthly=True)
    oof, oof_fits = holdout.fit_scores(exact, both, monthly=True)
    report = compare(validation, regular, expanded, oof)
    write_json(OUT, {"references": refs, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "training_sample": coverage, "training_pricing": older_prices,
                     "validation_clocks_kst": prior_report["sampled_clocks_kst"], "validation_pricing": validation_prices,
                     "earlier_windows_excluded": exclusions, "ordinary_fits": ordinary_fits,
                     "expanded_fits": new_fits, "training_out_of_fold_fits": oof_fits, "candidate_cuts": CUTS,
                     "results": report,
                     "protocol": ("Hash-sample both contracts from earlier clocks where neither contract had a 55% prior. "
                         "Exclude prior cohort windows and the final validation clocks. Add only exactly verified cash outcomes. "
                         "Compare monthly fits; use out-of-fold low-score precedents for cuts by regime and side, with at least "
                         "three prior months and 55% realized wins plus positive funded net after dropping any prior month. "
                         "No final validation payoff enters either the model or the cutoff selection.")})
    print("New training clocks", older.signal_at.nunique(), "exact contracts", len(exact), "of", len(older), flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--holdout-report", type=Path, default=holdout.OUT)
    parser.add_argument("--training-receipts", type=Path, required=True)
    parser.add_argument("--holdout-receipts", type=Path, required=True)
    main(parser.parse_args())
