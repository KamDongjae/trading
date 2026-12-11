"""Require earlier score ordering before admitting funded four-hour signals."""
import json
from pathlib import Path

import pandas as pd

import score_entry_binance_candle_funding_balanced_holdout as holdout
import score_entry_binance_candle_funding_wick_transfer as transfer
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT = holdout.audit
OUT = holdout.OUT.with_stem("score_entry_binance_candle_funded_score_order_gate")
FIRST = pd.Timestamp("2025-01-01")
CONTEXT = ["market_regime", "verdict"]


def concordance(book, context=()):
    months = {month.isoformat(): score_win_order(rows, "probability", context) for month, rows in book.groupby("block_start")}
    informative = {key: record for key, record in months.items() if record["win_loss_pairs"]}
    pairs = sum(record["win_loss_pairs"] for record in informative.values())
    twice_correct = {key: round(record["win_loss_pairs"] * record["winning_score_higher_pct"] / 50.)
                     for key, record in informative.items()}
    total = sum(twice_correct.values())
    omit = {key: 50. * (total - twice_correct[key]) / (pairs - record["win_loss_pairs"])
            for key, record in informative.items() if pairs > record["win_loss_pairs"]}
    examples = sum(record["comparable_signals"] for record in informative.values())
    return {"exact_positions": len(book), "comparable_positions": examples, "win_loss_pairs": pairs,
            "score_order_pct": 50. * total / pairs if pairs else None, "score_order_omitting_each_month_pct": omit,
            "ordering_supported": (examples >= MIN_CALIBRATION and len(omit) >= 2 and min(omit.values()) > 50.)}


def history_rules(archive, boundary):
    earlier = AUDIT.recent(archive, boundary).dropna(subset=["net_pct"])
    rules = {}
    for state, side in transfer.CONTEXTS:
        rows = transfer.context_book(earlier, state, side)
        ordered = concordance(AUDIT.execute(rows, "probability"))
        at_floor = transfer.reliability(AUDIT.execute(rows.loc[rows.probability.ge(TARGET)], "probability"))
        rules[state, side] = {**ordered, "earlier_55_positions": at_floor["portfolio"],
                              "earlier_55_robust": at_floor["passes_55_profit_and_omissions"]}
    latest = earlier.complete_at.max()
    return rules, latest.isoformat() if pd.notna(latest) else None


def walk_forward(archive, test):
    checked, decisions = [], []
    for month, offers in test.groupby("block_start", sort=True):
        rules, latest = history_rules(archive, month)
        contexts = [rules[key] for key in offers[CONTEXT].itertuples(index=False, name=None)]
        checked.append(offers.assign(earlier_ordering=[c["ordering_supported"] for c in contexts],
                                    earlier_55_robust=[c["earlier_55_robust"] for c in contexts]))
        decisions.append({"month_kst": month.isoformat(), "latest_earlier_exit_kst": latest,
                          "contexts": {f"{state}/{side}": record for (state, side), record in rules.items()}})
    return pd.concat(checked), decisions


def portfolio(sample):
    booked = AUDIT.execute(sample, "probability")
    exact = booked.dropna(subset=["net_pct"])
    result = transfer.reliability(exact)
    result["passes_55_profit_and_omissions"] &= len(exact) == len(booked)
    verified = AUDIT.quality(booked)["verified"]
    payoff = {key: verified[key] for key in ("mean_win_pct", "mean_loss_pct", "breakeven_win_pct_at_observed_payoffs")}
    return {"booked": len(booked), "unverified": len(booked) - len(exact), "observed_payoff": payoff, **result}


def compare(sample):
    floor = sample.loc[sample.probability.ge(TARGET)]
    eligible = floor.loc[floor.earlier_ordering]
    robust = eligible.loc[eligible.earlier_55_robust]
    context = {}
    for state, side in transfer.CONTEXTS:
        rows = transfer.context_book(sample, state, side)
        book = AUDIT.execute(rows, "probability").dropna(subset=["net_pct"])
        ordered = book.loc[book.earlier_ordering]
        context[f"{state}/{side}"] = {"all_scores": concordance(book), "with_prior_ordering": concordance(ordered),
                                      "at_least_55": portfolio(rows.loc[rows.probability.ge(TARGET)])}
    return {"by_context": context, "portfolios": {name: portfolio(rows) for name, rows in
            (("fixed_55", floor), ("prior_score_ordering", eligible), ("prior_score_ordering_and_profit", robust))}}


def quote_holdout(args, archive, refs):
    saved = json.loads(holdout.OUT.read_bytes())
    if saved["references"] != refs:
        raise ValueError("Holdout outcomes must use the same archive and frozen scores")
    checksums = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    proposals = holdout.paired.OVERLAP.cached_proposals(args.expanded_cache, 2026, checksums)["proposals"]
    clocks = pd.to_datetime(saved["sampled_clocks_kst"])
    selected = proposals.loc[proposals.signal_at.isin(clocks)]
    missing = holdout.without_overlap(selected, archive[["timestamp", "complete_at"]].drop_duplicates())
    if selected.signal_at.nunique() != len(clocks) or len(missing) != len(selected):
        raise ValueError("Independent clocks overlapped archive positions or were missing frozen proposals")
    tape = holdout.two_contract_tape(selected)
    settled, proof = holdout.competing.settle_alternatives(tape, kst_now(), args.holdout_receipts)
    if proof["exact_funding"] != len(tape) or len(tape) != saved["holdout_pricing"]["exact_funding"]:
        raise ValueError("Independent quotes and funding receipts did not reproduce the full holdout")
    actions = holdout.model.actions(settled.assign(net_pct=settled.long_net, short_net_pct=settled.short_net))
    return actions.reset_index(drop=True), proof


def main(args):
    archive, refs, coverage = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    assess = archive.loc[archive.signal_at.ge(FIRST)].reset_index(drop=True)
    held, proof = quote_holdout(args, archive, refs)
    chronological, receipts = walk_forward(archive, assess)
    separate, _ = walk_forward(archive, held)
    annual = {str(year): compare(rows) for year, rows in chronological.groupby(chronological.signal_at.dt.year)}
    results = {"funded_archive_annual": annual, "separate_2026_clocks": compare(separate)}
    write_json(OUT, {"references": refs, "funding_coverage": coverage, "independent_funding_coverage": proof,
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "win_floor": TARGET, "monthly_context_decisions": receipts, "results": results,
                     "protocol": ("For each month, test the order of exact wins and losses in prior non-overlapping positions matched "
                                  "by regime, side and calendar month. Count ties as half credit. Require the existing minimum sample "
                                  "and concordance above chance after removing any informative month. Test admission both with and "
                                  "without earlier 55% profitability evidence. Preserve the same scores, fees, slippage, funding and hold "
                                  "time. Keep separate 2026 clocks out of every fit and permit only one booked position per policy.")})
    for name, part in {**annual, "separate_2026_clocks": results["separate_2026_clocks"]}.items():
        print(name, {key: (arm["portfolio"]["n"], arm["portfolio"]["wins"], round(arm["portfolio"]["sum_net_pct"], 2))
                     for key, arm in part["portfolios"].items()}, flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--holdout-receipts", type=Path, required=True)
    main(parser.parse_args())
