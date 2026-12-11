"""Test whether two contracts' shared moves improve exact funded four-hour selection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

import score_entry_binance_candle_funding_balanced_holdout as holdout
import score_entry_binance_candle_funding_low_score_learning as low
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


AUDIT, COMPETE = holdout.audit, holdout.competing
OUT = holdout.OUT.with_stem("score_entry_binance_candle_funding_paired_dependence")
STATES = ("up", "down", "surge", "crash")
RETURNS = ("long_net", "short_net")
SIDES = np.array([0., 1., -1.])
INTERACTIONS = np.stack([np.outer(SIDES != 0., SIDES != 0.), np.outer(SIDES, SIDES)], axis=-1).reshape(9, 2)


def pairs(tape):
    rows = tape.sort_values(["signal_at", "contract"]).reset_index(drop=True)
    groups = rows.groupby("signal_at", sort=False)
    if (not groups.size().eq(2).all() or not groups.contract.nunique().eq(2).all()
            or groups[["timestamp", "complete_at", "market_regime"]].nunique().ne(1).any(axis=None)):
        raise ValueError("Each clock requires two different contracts with one shared window and regime")
    return rows


def inputs(book):
    regime = book.market_regime.iloc[::2]
    # State zero is neither side covers costs, one is LONG, two is SHORT.
    probabilities = book[["p_long", "p_short"]].to_numpy()
    margins = np.column_stack([1. - probabilities.sum(axis=1), probabilities])
    if not np.isfinite(margins).all() or (margins < -1e-12).any():
        raise ValueError("Inputs must represent three mutually exclusive outcomes per contract")
    logits = np.log(margins.clip(1e-10)).reshape(-1, 2, 3)
    offset = (logits[:, 0, :, None] + logits[:, 1, None, :]).reshape(-1, 9)
    context = np.column_stack([np.ones(len(regime)), *[regime.eq(state) for state in STATES]])
    terms = (context[:, None, :, None] * INTERACTIONS[None, :, None, :]).reshape(len(regime), 9, -1)
    return offset, terms


def joint(offset, terms, params):
    logits = offset + terms @ params
    return logits - logsumexp(logits, axis=1, keepdims=True)


def outcome(book):
    if (book.long_net.gt(0.) & book.short_net.gt(0.)).any():
        raise ValueError("Both sides of one contract cannot profit after costs")
    labels = np.select([book.long_net.gt(0.), book.short_net.gt(0.)], [1, 2]).reshape(-1, 2)
    known = book[list(RETURNS)].notna().all(axis=1).to_numpy().reshape(-1, 2).all(axis=1)
    return labels[:, 0] * 3 + labels[:, 1], known


def fit(history):
    offset, terms = inputs(history)
    labels, known = outcome(history)
    offset, terms, labels = offset[known], terms[known], labels[known]
    if len(labels) < 24:
        raise ValueError("The joint fit requires at least 24 earlier exact clocks")
    idx = np.arange(len(labels))
    penalty = np.array([6., 6.] + [12.] * (2 * len(STATES)))

    def objective(params):
        logs = joint(offset, terms, params)
        error = np.exp(logs)
        error[idx, labels] -= 1.
        loss = -logs[idx, labels].sum() + .5 * (penalty * params) @ params
        gradient = np.einsum("ij,ijk->k", error, terms) + penalty * params
        return float(loss), gradient

    fitted = minimize(objective, np.zeros(terms.shape[2]), method="L-BFGS-B", jac=True)
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise ValueError(f"The pair dependence fit failed: {fitted.message}")
    names = (f"{state}/{term}" for state in ("global", *STATES) for term in ("both_move", "same_side"))
    return fitted.x, {"earlier_exact_clocks": len(labels), "coefficients": dict(zip(names, fitted.x.tolist(), strict=True))}


def score(book, params):
    logs = joint(*inputs(book), params)
    distribution = np.exp(logs).reshape(-1, 3, 3)
    margins = np.stack([distribution.sum(axis=2), distribution.sum(axis=1)], axis=1).reshape(-1, 3)
    if not np.allclose(margins.sum(axis=1), 1., rtol=0., atol=1e-12):
        raise ValueError("Pair marginals must conserve the three possible outcomes")
    labels, known = outcome(book)
    evidence = {"exact_clocks": int(known.sum()), "joint_log_loss": (
        float(-logs[np.flatnonzero(known), labels[known]].mean()) if known.any() else None)}
    return book.assign(p_long=margins[:, 1], p_short=margins[:, 2]), evidence


def opportunity(book):
    exact = book[list(RETURNS)].notna().all(axis=1)
    known = book.loc[exact.groupby(book.signal_at).transform("all")]
    selected = holdout.model.allocate(low.actions(known))
    selected_return = selected.long_net.where(selected.verdict.eq("SHORT"), selected.short_net)
    best_by_clock = known[list(RETURNS)].max(axis=1).groupby(known.signal_at).max()
    diag = selected.assign(opposite_net=selected_return,
                           best_book_net=selected.signal_at.map(best_by_clock))
    return {state: {"chosen_trade": observed_target(rows.net_pct), "same_contract_opposite_only_wins": int(
                        (rows.net_pct.le(0.) & rows.opposite_net.gt(0.)).sum()),
                    "same_contract_neither_side_wins": int((rows.net_pct.le(0.) & rows.opposite_net.le(0.)).sum()),
                    "both_contracts_neither_side_wins": int(rows.best_book_net.le(0.).sum()),
                    "preferred_long": int(rows.verdict.eq("LONG").sum())}
            for state, rows in diag.groupby("market_regime")}


def conditional_direction(book):
    known = book.dropna(subset=list(RETURNS))
    moved = known.loc[known.long_net.gt(0.) | known.short_net.gt(0.)]
    favors_long = moved.p_long.gt(moved.p_short)
    favors_short = moved.p_short.gt(moved.p_long)
    moved = moved.assign(favors_long=favors_long, correct=(favors_long & moved.long_net.gt(0.))
                         | (favors_short & moved.short_net.gt(0.)))
    return {state: {"contracts_with_winning_side": len(rows), "actual_long_wins": int(rows.long_net.gt(0.).sum()),
                    "score_favored_long": int(rows.favors_long.sum()),
                    "score_ties": int(rows.p_long.eq(rows.p_short).sum()),
                    "correct_side": int(rows.correct.sum())}
            for state, rows in moved.groupby("market_regime")}


def preferred(book):
    return holdout.model.allocate(low.actions(book)).set_index("signal_at", drop=False)


def same_counts(booked, screened):
    sizes = screened.groupby("block_start").size()
    rank = booked.sort_values(["probability", "timestamp", "ticker"], ascending=[False, True, True])
    matched = rank.loc[rank.groupby("block_start").cumcount().lt(rank.block_start.map(sizes).fillna(0))]
    if len(matched) != len(screened):
        raise ValueError("The comparison must match the screened count in each month")
    return {"control": holdout.costs.robust(matched),
            "pair_minus_control_net_pct": float(screened.net_pct.sum() - matched.net_pct.sum())}


def compare(raw, independent, params):
    _, no_interaction = score(independent, np.zeros_like(params))
    paired, dependent = score(independent, params)
    arms = {"raw": raw, "independent_calibration": independent, "pair_calibration": paired}
    chosen = preferred(paired)
    screened = chosen.loc[chosen.probability.ge(TARGET)]
    same_time, by_count = {}, {}
    for name in ("raw", "independent_calibration"):
        booked = preferred(arms[name])
        reference = booked.loc[screened.index]
        changes = reference.contract.ne(screened.contract) | reference.verdict.ne(screened.verdict)
        same_time[name] = {"original_55_passes": int(reference.probability.ge(TARGET).sum()),
                           "actions_changed": int(changes.sum()), "result": AUDIT.quality(reference)}
        by_count[name] = same_counts(booked, screened)
    return {"opportunity_by_regime": opportunity(raw), "independent_joint": no_interaction,
            "dependent_joint": dependent, "conditional_direction": {name: conditional_direction(book) for name, book in arms.items()},
            "on_pair_selected_clocks": same_time, "matched_monthly_entry_counts": by_count,
            **{name: holdout.evaluate(book) for name, book in arms.items()}}


def load_panels(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    checksums = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    previous = json.loads(holdout.OUT.read_bytes())
    existing, _ = holdout.exclusion_windows(ledger, checksums, args.rotation_panel)
    proposals = holdout.paired.OVERLAP.cached_proposals(args.expanded_cache, holdout.HOLDOUT.year, checksums)["proposals"]
    clocks, _ = holdout.sample_clocks(proposals, existing)
    if refs != previous["references"] or [clock.isoformat() for clock in clocks] != previous["sampled_clocks_kst"]:
        raise ValueError("The held-out low-score cohort must reproduce before fitting")
    tape = holdout.two_contract_tape(proposals.loc[proposals.signal_at.isin(clocks)])
    older, _ = low.training_sample(args.expanded_cache, checksums,
                                    pd.concat([existing, tape[["timestamp", "complete_at"]]]).drop_duplicates())
    quotes = holdout.paired.pair_outcomes(holdout.paired.original_quotes(ledger, args.expanded_cache, refs))
    scores, _ = AUDIT.forecast(quotes, "probability")
    reference = AUDIT.execute(scores.loc[scores.calibrated.ge(TARGET)], "calibrated")
    other = COMPETE.alternatives(reference, args.expanded_cache, refs)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    independent, low_pricing = COMPETE.settle_alternatives(tape, observed, args.holdout_receipts)
    development, development_pricing = COMPETE.settle_alternatives(older, observed, args.training_receipts)
    other, higher_pricing = COMPETE.settle_alternatives(other, observed, args.alternate_receipts)
    higher = pd.concat([COMPETE.original_tape(reference), other], ignore_index=True)
    training = pairs(pd.concat([development, AUDIT.recent(higher, holdout.HOLDOUT)], ignore_index=True))
    training = training.loc[(training.complete_at + AUDIT.SETTLEMENT_LAG).lt(holdout.HOLDOUT)]
    validation = {"separate_low_score_calendar": pairs(independent),
                  "previous_calibrated_55_calendar": pairs(higher.loc[higher.signal_at.ge(holdout.HOLDOUT)])}
    pricing = {"development_pricing": development_pricing, "lower_pricing": low_pricing, "higher_alternate_pricing": higher_pricing}
    return training, validation, refs, pricing


def main(args):
    training, validation, refs, pricing = load_panels(args)
    out_of_fold, oof_fits = holdout.fit_scores(training, training, monthly=True)
    params, fit_evidence = fit(pairs(out_of_fold))
    results, receipts = {}, {}
    for name, candidates in validation.items():
        base, receipts[name] = holdout.fit_scores(candidates, training, monthly=False)
        results[name] = compare(candidates, pairs(base), params)
    write_json(OUT, {"references": refs, "training_before_kst": holdout.HOLDOUT.isoformat(),
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     **pricing,
                     "latest_training_exit_kst": training.complete_at.max().isoformat(), "dependent_fit": fit_evidence,
                     "out_of_fold_marginal_fits": oof_fits, "heldout_marginal_fits": receipts, "results": results,
                     "protocol": ("Train on pre-2026 exact paired prices and dollar funding. Fit pair dependence with chronological "
                         "out-of-fold marginal scores. The joint distribution tests both cost-sized moves and directional agreement with "
                         "a common coefficient plus regime adjustments. Hold out all 2026 outcomes from both models. Compare the original "
                         "scores, independent cost-movement/direction calibration and their dependence-adjusted marginals on the same clocks.")})
    print("Independent evaluation books", {name: view["dependent_joint"]["exact_clocks"] for name, view in results.items()}, flush=True)


def argument_parser(description):
    parser = AUDIT.argument_parser(description, include_audit_only=False)
    for name in ("rotation-panel", "holdout-receipts", "training-receipts", "alternate-receipts"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    return parser


if __name__ == "__main__":
    main(argument_parser(__doc__).parse_args())
