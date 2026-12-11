"""Price a frozen liquidity and payoff ranking on otherwise unused four-hour clocks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_liquidity_payoff_combination as combined
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


PAYOFF, PAIRS = combined.payoff, combined.pairs
TRANSFER, FRESH, AUDIT = PAIRS.study, combined.FRESH, combined.AUDIT
OUT = combined.OUT.with_stem("score_entry_binance_candle_funded_combination_holdout")
WIDE_PER_REGIME = 240
RULE = "symmetric_volatility"
FIELDS = [*PAIRS.FIELDS, "payoff_estimate", "expected_loss"]
PAID_FIELDS = ("long_net_pct", "short_net_pct", "long_funding_pct")
PROTOCOL = ("Exclude all earlier settled clocks and the original proposal calendar, then sample unused liquid-universe "
            "clocks by regime. Forecast with the score and payoff models frozen before 2026. Keep the 55-point floor. "
            "Select the most liquid near-score contract in the original direction and rank by predicted net payoff. "
            "Lock rankings and rank quotas at the same cohort, month, regime and direction counts before loading "
            "one-minute prices and exact funding. Monthly rank quotas are retrospective score comparisons. "
            "Compare the same four-hour holding period and costs.")


def opportunities(tape, settings, args, *, extra_exclusions=None, salt="binance-liquidity-payoff-unused-v1"):
    _, plan, source = PAIRS.inputs(args.paper_plan)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    excluded = tape if extra_exclusions is None else FRESH.past_ranges.merge_windows(pd.concat([tape, extra_exclusions]))
    legacy, wide, coverage = TRANSFER.unused_clocks(args, excluded, settings["references"], observed, per_regime=WIDE_PER_REGIME, salt=salt)
    if wide.empty:
        raise ValueError("No unused calendar clocks remain after the original funding and candidate exclusions")
    if not TRANSFER.DENSE.windows.separate_from(wide, excluded).index.equals(wide.index):
        raise ValueError("The holdout must not reuse any earlier funded holding interval")
    print("Reserved never-priced signal clocks by regime", coverage["wide_slots_sampled"], flush=True)
    features = FRESH.score_features(legacy.iloc[:0], wide, supplemental=PAYOFF.tails, include_turnover=True)
    features = features.assign(origin=TRANSFER.ORIGIN.LIQUID, original_side=None, long_net=np.nan, short_net=np.nan)
    with threadpool_limits(limits=2):
        offers = TRANSFER.fixed_calibration(TRANSFER.PAYOFF.predict_bands(plan["payoff"], features), plan["calibration"])
        highest = offers.sort_values(["probability", "contract"], ascending=[False, True]).drop_duplicates("signal_at")
        highest = highest.loc[highest.probability.ge(TARGET)].sort_values("signal_at")
        highest = highest.assign(estimated_severe_loss=highest.p_large_long_loss.where(highest.verdict.eq("LONG"), highest.p_large_short_loss))
        if highest.empty:
            raise ValueError("No unused liquid contract reached the frozen score floor")
        candidates = highest.set_index("signal_at")
        liquid = [TRANSFER.rank_liquidity(TRANSFER.near_score_pool(rows, candidates.loc[stamp]))
                  for stamp, rows in offers.loc[offers.signal_at.isin(candidates.index)].groupby("signal_at")]
        start = PAYOFF.ORIGIN.BEFORE_2026
        before = AUDIT.recent(PAYOFF.directions(tape.loc[tape.cohort.isin(PAYOFF.ORIGIN.TRAIN)]), start)
        model = PAYOFF.fit(before, RULE)
        if model is None:
            raise ValueError("Frozen gain and loss estimates require prior exact funded labels")
        baseline, challenger = (combined.estimates(rows, model, RULE) for rows in (highest, pd.DataFrame(liquid)))
    output = {**settings, **source, "observed_at_kst": observed.isoformat(), "score_floor": TARGET,
              "candidate_clocks": len(highest), "coverage": coverage, "training_clocks": before.signal_at.nunique(),
              "training_cutoff_kst": start.isoformat(), "latest_training_exit_kst": before.complete_at.max().isoformat(),
              "score_margin": TRANSFER.LIQUIDITY_SCORE_BAND}
    return baseline, challenger, model, output


def rates(tape, settings, args):
    baseline, challenger, _, evidence = opportunities(tape, settings, args)
    arms = {str(cutoff): {name: TRANSFER.settlement.records(PAYOFF.liquidity.matched_rank(rows, score, cutoff), FIELDS)
                         for name, rows, score in (("incumbent", baseline, "probability"), ("combined", challenger, "payoff_estimate"))}
            for cutoff in PAYOFF.RETENTION}
    output = {**evidence, "status": "sealed_before_pricing", "sealed_choices": arms,
              "sealed_choices_sha256": TRANSFER.proof_hash(arms), "protocol": PROTOCOL}
    write_json(OUT, output)
    return output


def compare(arms):
    groups = list(PAYOFF.liquidity.GROUPS)
    incumbent, combined_book = (arms[k] for k in ("incumbent", "combined"))
    if not incumbent.groupby(groups).size().sort_index().equals(combined_book.groupby(groups).size().sort_index()):
        raise ValueError("The comparable arms must retain identical month, regime and direction counts")
    report = PAYOFF.liquidity.contrast(combined_book, incumbent)
    report["score_order"] = {
        "incumbent_probability": score_win_order(incumbent, "probability", groups),
        "combined_probability": score_win_order(combined_book, "probability", groups),
        "combined_expected_payoff": score_win_order(combined_book, "payoff_estimate", groups),
    }
    if combined_book.net_pct.isna().any() or incumbent.net_pct.isna().any():
        report["passes_profit_win_floor_and_month_omissions"] = False
    return report


def settle(report, path, output=OUT):
    arms = report["sealed_choices"]
    if TRANSFER.proof_hash(arms) != report["sealed_choices_sha256"]:
        raise ValueError("The holdout can settle only the sealed decisions")
    keys = ["signal_at", "contract"]
    rows = pd.DataFrame([row for quotas in arms.values() for candidates in quotas.values() for row in candidates], columns=FIELDS)
    request = PAYOFF.CALIBRATION.history.intervals(rows).drop_duplicates(keys).assign(net_pct=np.nan)
    tape, evidence = TRANSFER.settlement.settle(request, pd.Timestamp(report["observed_at_kst"]), path)
    tape = tape.set_index(keys)
    results, verified = {}, {}
    for rate, quotas in arms.items():
        matched = {}
        for name, selected in quotas.items():
            orders = PAYOFF.CALIBRATION.history.intervals(pd.DataFrame(selected, columns=FIELDS)).join(tape[list(PAID_FIELDS)], on=keys,
                                                                                                    validate="one_to_one")
            matched[name] = orders.assign(net_pct=orders.long_net_pct.where(orders.verdict.eq("LONG"), orders.short_net_pct))
        results[rate] = {"full": compare(matched), "regimes": {state: compare({name: orders.loc[orders.market_regime.eq(state)]
                                                                              for name, orders in matched.items()})
                                                                for state in PAYOFF.CALIBRATION.STATES}}
        verified[rate] = {name: TRANSFER.settlement.records(orders, [*FIELDS, *PAID_FIELDS, "net_pct"]) for name, orders in matched.items()}
        core = results[rate]["full"]
        print(rate, core["selected"]["verified"]["n"], core["selected"]["verified"]["wins"], round(core["delta_net_pct"], 3),
              core["losing_trades_avoided"], flush=True)
    status = "settled" if evidence["exact_funding"] == evidence["planned_distinct_actions"] else "incomplete_funding_or_prices"
    write_json(output, {**report, "status": status, "funding_coverage": evidence, "results": results, "settled_choices": verified})


def run(args):
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
    else:
        tape, settings, _ = PAYOFF.inputs()
        report = rates(tape, settings, args)
    settle(report, args.new_receipts)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--paper-plan", type=Path, default=PAIRS.paper.PLAN)
    parser.add_argument("--new-receipts", type=Path, required=True)
    run(parser.parse_args())
