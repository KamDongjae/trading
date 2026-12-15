"""Validate directional open-interest contraction and expansion on matched USD-M trades."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_score_order_gate as ordering
import score_entry_binance_candle_funding_balanced_holdout as holdout
import score_entry_binance_candle_funding_positioning as metrics
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


AUDIT, MODEL, PAIRED = ordering.AUDIT, holdout.model, holdout.paired
OUT = ordering.OUT.with_stem("score_entry_binance_candle_funded_positioning_score")
PRIORS = {"moved": "movement_prior", "long_won": "direction_prior"}
DIRECTION_FIELDS = ("position_during_expansion", "position_during_contraction", "flow_during_expansion", "flow_during_contraction")
MODES = ("frozen_price", "calibrated_price", "oi_and_positioning")


def design(rows, head, context):
    base = MODEL.design(rows, head, context)
    change = (rows.oi_change / 3.).clip(-3., 3.)
    expanding = change.ge(0.)
    if head == "moved":
        return base.assign(oi_expansion=change.clip(lower=0.), oi_contraction=(-change).clip(lower=0.),
                           oi_above_btc=(rows.oi_above_btc.abs() / 3.).clip(upper=3.))
    position = (rows.signed_position_change / .10).clip(-3., 3.)
    flow = (rows.signed_flow / .25).clip(-3., 3.)
    return base.assign(position_during_expansion=position.where(expanding, 0.),
                       position_during_contraction=position.where(~expanding, 0.),
                       flow_during_expansion=flow.where(expanding, 0.), flow_during_contraction=flow.where(~expanding, 0.))


def annotate(tape, inputs, lag):
    network = metrics.features(tape, inputs, lag)
    expected_move = network.p_long + network.p_short
    exact = network.net_pct.notna() & network.short_net_pct.notna()
    if not expected_move.gt(0.).all() or (network.net_pct.gt(0.) & network.short_net_pct.gt(0.)).any():
        raise ValueError("Each contract needs a positive movement prior and at most one funded winning side")
    return network.assign(known=exact, moved=network.net_pct.gt(0.) | network.short_net_pct.gt(0.),
                          long_won=network.net_pct.gt(0.), movement_prior=expected_move,
                          direction_prior=network.p_long / expected_move)


def head_scores(history, rows, head, builder, bounded):
    field = PRIORS[head]
    source = history.loc[history.moved] if head == "long_won" else history
    train = source.assign(**{field: source[field].clip(.001, .999)})
    terms, receipt = MODEL.fit(train, head, False, design_fn=builder, nonnegative_fields=bounded)
    if receipt["fit"] == "prior_no_calibration":
        return rows[field], receipt
    inputs = rows.assign(**{field: rows[field].clip(.001, .999)})
    score = expit(builder(inputs, head, False).to_numpy() @ terms)
    return pd.Series(score, index=rows.index), receipt


def walk(history, future):
    arms = {mode: [] for mode in MODES}
    receipts = []
    with threadpool_limits(limits=1):
        for month, rows in future.groupby("block_start", sort=True):
            past = AUDIT.recent(history, month)
            arms[MODES[0]].append(rows.assign(p_neither=1. - rows.movement_prior))
            records = {}
            for mode, builder, bounded in ((MODES[1], MODEL.design, ()), (MODES[2], design, DIRECTION_FIELDS)):
                movement, move_fit = head_scores(past, rows, "moved", builder, ())
                direction, direction_fit = head_scores(past, rows, "long_won", builder, bounded)
                arms[mode].append(rows.assign(**MODEL.combine(movement, direction)))
                records[mode] = {"movement": move_fit, "direction": direction_fit}
            receipts.append({"month_kst": month.isoformat(), "fits": records})
    return {mode: pd.concat(rows, ignore_index=True) for mode, rows in arms.items()}, receipts


def summary(tape):
    actions = MODEL.actions(tape)
    at_floor = actions.loc[actions.probability.ge(TARGET)]
    selected = MODEL.allocate(at_floor)
    return {"matched_contracts": len(tape), "brier": MODEL.reliability(tape),
            "ordering": score_win_order(actions, "probability", ("block_start", "market_regime", "verdict")),
            "fixed_55": ordering.transfer.reliability(selected),
            "fixed_55_by_regime_and_side": {f"{state}/{side}": ordering.transfer.reliability(rows)
                                            for (state, side), rows in selected.groupby(ordering.CONTEXT)}}


def coverage(tape):
    return {"exact_contracts": int(tape.known.sum()), "with_all_metrics": int((tape.known & tape.metrics_verified).sum()),
            "with_position_contraction": int((tape.known & tape.metrics_verified & tape.oi_change.lt(0.)).sum())}


def consensus(first, second):
    keys = ["signal_at", "contract", "timestamp", "complete_at", "market_regime"]
    evidence = second[keys + ["p_long", "p_short", "net_pct", "short_net_pct"]]
    paired = first.merge(evidence, on=keys, suffixes=("", "_later"), validate="one_to_one")
    if not (np.allclose(paired.net_pct, paired.net_pct_later, rtol=0., atol=1e-12)
            and np.allclose(paired.short_net_pct, paired.short_net_pct_later, rtol=0., atol=1e-12)):
        raise ValueError("Changing information delays may not change the contract's funded outcomes")
    long = np.minimum(paired.p_long, paired.p_long_later)
    short = np.minimum(paired.p_short, paired.p_short_later)
    return paired.assign(p_long=long, p_short=short, p_neither=1. - long - short)


def source_tapes(args):
    ledger, refs, funding = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    pairs = PAIRED.pair_outcomes(PAIRED.original_quotes(ledger, args.expanded_cache, refs))
    separate_receipts = PAIRED.verify_shared_receipts(pairs)
    pairs = pairs.sort_values("probability", ascending=False, kind="stable").drop_duplicates(["signal_at", "contract"])
    original = holdout.competing.original_tape(pairs).assign(verdict="LONG")
    original = original.assign(net_pct=original.long_net, short_net_pct=original.short_net).reset_index(drop=True)
    separate, proof = ordering.quote_holdout(args, ledger, refs)
    separate = separate.loc[separate.verdict.eq("LONG")].reset_index(drop=True)
    inputs, digests, failures = metrics.archived_metrics(pd.concat([original, separate], ignore_index=True), args.metrics_cache)
    evidence = {"references": refs, "funding_coverage": funding, "independent_funding_coverage": proof,
                "opposite_sides_with_separate_receipts": separate_receipts, "metrics_source": metrics.ARCHIVE,
                "metrics_archive_sha256": digests, "metrics_archive_failures": failures}
    return original, separate, inputs, evidence


def main(args):
    original, separate, inputs, evidence = source_tapes(args)
    results = {}
    ordinary_joint, independent_joint = [], []
    for lag in metrics.LAGS:
        baseline = annotate(original, inputs, lag)
        independent = annotate(separate, inputs, lag)
        archive = baseline.loc[baseline.known & baseline.metrics_verified]
        recent = archive.loc[archive.signal_at.ge(ordering.FIRST)]
        later = independent.loc[independent.known & independent.metrics_verified]
        ordinary, receipts = walk(archive, recent)
        alternate, alternate_receipts = walk(archive, later)
        ordinary_joint.append(ordinary[MODES[2]])
        independent_joint.append(alternate[MODES[2]])
        annual = {mode: {str(year): summary(book) for year, book in rows.groupby(rows.signal_at.dt.year)}
                  for mode, rows in ordinary.items()}
        external = {mode: summary(rows) for mode, rows in alternate.items()}
        label = str(int(lag.total_seconds() / 60))
        results[label] = {"archive_coverage_by_year": {str(year): coverage(rows) for year, rows in baseline.groupby(baseline.signal_at.dt.year)},
                          "independent_coverage": coverage(independent), "archive": annual, "independent_2026": external,
                          "monthly_fits": receipts, "independent_monthly_fits": alternate_receipts}
        print(label, "minute lag", {mode: (data["2026"]["fixed_55"]["portfolio"]["n"],
                                            data["2026"]["fixed_55"]["portfolio"]["wins"],
                                            round(data["2026"]["fixed_55"]["portfolio"]["sum_net_pct"], 2),
                                            round(external[mode]["brier"]["three_class_brier"], 4)) for mode, data in annual.items()}, flush=True)
    agreed = consensus(*ordinary_joint)
    agreement = {"archive_by_year": {str(year): summary(rows) for year, rows in agreed.groupby(agreed.signal_at.dt.year)},
                 "independent_2026": summary(consensus(*independent_joint))}
    for year, data in {**agreement["archive_by_year"], "independent_2026": agreement["independent_2026"]}.items():
        portfolio = data["fixed_55"]["portfolio"]
        print("Both lags", year, portfolio["n"], portfolio["wins"], round(portfolio["sum_net_pct"], 2), flush=True)
    write_json(OUT, {**evidence,
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5,
                     "hold_minutes": 240, "win_floor": TARGET, "results": results, "both_delay_sensitivity": agreement,
                     "protocol": ("Compare frozen price, price recalibration, and USD-M open-interest and positioning features on the "
                                  "same fully covered contracts. Leave the archive's extra five minutes plus 15 or 30 minutes before entry "
                                  "signals. Estimate cost-sized movement and conditional directional wins from earlier settled trades only. "
                                  "Allow different direction weights for expansion and contraction, with nonnegative position and signed "
                                  "flow weights and a positive slope on the original evidence. Keep independent clocks out of every fit. "
                                  "Retain no-trade probability, 55% admission, one position at a time, four-hour holds and exact funding. "
                                  "After reviewing the separate delay results, test requiring the same side to reach 55% at both delays.")})


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--metrics-cache", type=Path, required=True)
    parser.add_argument("--holdout-receipts", type=Path, required=True)
    main(parser.parse_args())
