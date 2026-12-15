"""Compare causal notional allocations on identical verified funded SHORT trades."""
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_short_payoff_jackknife as payoff
import score_entry_binance_candle_position_sizing as sizing
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


AUDIT = payoff.AUDIT
OUT = payoff.OUT.with_stem("score_entry_binance_candle_funded_short_allocation")
MODES = ("constant", "atr", "conditional_loss", "loss_tail")
TAIL_QUANTILE = .75


def local_weights(history, offered):
    score_gap = (history.probability - offered.probability) / .10
    atr_gap = (history.log_atr - offered.log_atr) / .50
    return np.exp(-.5 * (score_gap ** 2 + atr_gap ** 2)) * np.where(history.market_regime.eq(offered.market_regime), 1., .25)


def allocate(known, offered):
    estimate = offered.assign(**{mode: sizing.BASE for mode in MODES})
    if not sizing.supported(known):
        return estimate
    estimate["atr"] = sizing.scaled(known.atr_pct.median(), offered.atr_pct)
    losses = known.loc[known.net_pct.lt(0.)].copy()
    if len(losses) < 2 * MIN_CALIBRATION:
        return estimate
    tail_floor = -float(losses.net_pct.quantile(1. - TAIL_QUANTILE))
    adverse = losses.loc[losses.net_pct.le(-tail_floor)]
    normalizer = float(-losses.net_pct.mean())
    tail_normalizer = float(-adverse.net_pct.mean())
    for row in estimate.itertuples():
        loss = payoff.average_amount(losses, local_weights(losses, row), wins=False)
        tail = payoff.average_amount(adverse, local_weights(adverse, row), wins=False)
        if np.isfinite(loss) and loss > 0.:
            estimate.loc[row.Index, "conditional_loss"] = sizing.scaled(normalizer, np.float64(loss))
        if np.isfinite(tail) and tail > 0.:
            estimate.loc[row.Index, "loss_tail"] = sizing.scaled(tail_normalizer, np.float64(tail))
    return estimate


def chronological(history, rows, *, frozen):
    pieces, receipts = [], []
    for block, upcoming in rows.groupby("block_start", sort=True):
        boundary = payoff.TEST if frozen else block
        prior = AUDIT.recent(history, boundary).dropna(subset=["net_pct"])
        pieces.append(allocate(prior, upcoming))
        receipts.append({"month_kst": block.isoformat(), "training_boundary_kst": boundary.isoformat(),
                         "known_positions": len(prior), "known_loss_positions": int(prior.net_pct.lt(0.).sum()),
                         "latest_known_exit_kst": prior.complete_at.max().isoformat() if len(prior) else None})
    return pd.concat(pieces).sort_values("timestamp"), receipts


def compare_same_notional(rows, mode):
    outcome = sizing.contribution(rows, mode)
    exposure = outcome["mean_allocation"]
    same_notional = outcome["sum_net_pct"] / exposure if exposure else 0.
    return {**outcome, "pnl_per_equal_total_notional_pct": same_notional}


def evaluate(rows):
    if rows.net_pct.isna().any() or not rows[list(MODES)].apply(lambda values: values.between(sizing.MINIMUM, 1.)).all().all():
        raise ValueError("A sizing comparison needs exact funding and identical bounded allocations to all entry clocks")
    if (rows.timestamp.iloc[1:].to_numpy() < rows.complete_at.iloc[:-1].to_numpy()).any():
        raise ValueError("Position sizes require the same nonoverlapping four-hour exposure")
    result = {}
    for mode in MODES:
        total = compare_same_notional(rows, mode)
        if total["wins"] != int(rows.net_pct.gt(0.).sum()):
            raise ValueError("Every eligible entry must keep its original trade outcome")
        omissions = {block.isoformat(): compare_same_notional(rows.loc[rows.block_start.ne(block)], mode)
                     for block in sorted(rows.block_start.unique())}
        passed = (len(rows) >= MIN_CALIBRATION and len(omissions) >= 3 and all(
            item["meets_55_and_positive_net_in_this_sample"] and item["net_delta_vs_same_notional_pct"] > 0.
            for item in (total, *omissions.values())))
        result[mode] = {"outcome": total, "omitting_each_month": omissions,
                        "by_regime": {state: compare_same_notional(group, mode) for state, group in rows.groupby("market_regime")},
                        "passed_55_and_equal_notional_profit": bool(passed)}
    return result


def main(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    prior_report = json.loads(payoff.OUT.read_bytes())
    if prior_report["references"] != refs:
        raise ValueError("The sizing comparison must retain the reconciled four-hour SHORT calendar")
    raw = ledger.loc[ledger.verdict.eq("SHORT") & ledger.probability.ge(TARGET)]
    history = payoff.before_features(AUDIT.execute(raw, "probability"), args.expanded_cache, refs)
    calibrated, _ = AUDIT.forecast(ledger, "probability")
    chosen = AUDIT.execute(calibrated.loc[calibrated.calibrated.ge(TARGET)], "calibrated")
    original = chosen.loc[chosen.verdict.eq("SHORT") & chosen.probability.ge(TARGET)]
    report = {}
    for year in (2025, 2026):
        fills = payoff.before_features(original.loc[original.signal_at.dt.year.eq(year)], args.expanded_cache, refs)
        if year == 2026:
            expected = prior_report["results"]["known_high_score_calendar"]["signal_clocks_kst"]
            if fills.signal_at.map(pd.Timestamp.isoformat).tolist() != expected:
                raise ValueError("The 2026 sizing trial cannot change which signals are traded")
        revisions = (("monthly", False),) if year == 2025 else (("monthly", False), ("pre_2026", True))
        report[str(year)] = {}
        for policy, freeze in revisions:
            sized, receipts = chronological(history, fills, frozen=freeze)
            report[str(year)][policy] = {"allocations": evaluate(sized), "earlier_evidence": receipts}
    write_json(OUT, {"references": refs, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "minimum_fraction": sizing.MINIMUM, "constant_fraction": sizing.BASE, "maximum_fraction": 1.,
                     "conditional_tail_quantile": TAIL_QUANTILE, "results": report,
                     "protocol": ("Keep every fully funded signal identical and fit only on outcomes known before the month. "
                         "Vary notional inversely with ATR, conditional loss or the worst quarter of past losses. "
                         "Apply the same per-unit fee, modeled slippage and funding. Equalize total exposure in reporting only, "
                         "including an equal-budget control by month and regime. Require wins, profits and improvement to survive month omission.")})
    print("Position allocation comparison on the same exact 2025 and 2026 SHORT calendars", flush=True)


if __name__ == "__main__":
    main(AUDIT.argument_parser(__doc__, include_audit_only=False).parse_args())
