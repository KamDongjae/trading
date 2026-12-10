"""Test monthly break-even probability estimates on the aligned Binance entry score."""
import argparse

import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_probability_readback as readback
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_payoff_cut.json")


def payoff_cuts(history, upcoming):
    previous = pair.EXECUTION.DISJOINT(history.loc[history.probability.ge(TARGET)]).assign(logged_net=lambda x: x.net_pct)
    if len(previous) < MIN_CALIBRATION or previous.net_pct.gt(0).nunique() < 2:
        return {}
    result = {}
    for (state, side), _ in upcoming.groupby(["market_regime", "verdict"]):
        direction = previous.loc[previous.verdict.eq(side)]
        local = direction.loc[direction.market_regime.eq(state)]
        enough = len(direction) >= MIN_CALIBRATION and direction.net_pct.gt(0).nunique() == 2
        parent = direction if enough else previous
        required = readback.payoff_hurdle(parent, local)
        if required is not None:
            result[f"{state}/{side}"] = {"break_even": required, "probability_floor": max(TARGET, required),
                                         "local_history": len(local), "parent_history": len(parent),
                                         "parent": "direction" if enough else "portfolio"}
    return result


def apply_payoff_cuts(scored, cuts):
    condition = scored.market_regime + "/" + scored.verdict
    required = condition.map({key: value["break_even"] for key, value in cuts.items()}).astype(float)
    baseline = scored.probability.ge(TARGET)
    raw = scored.loc[baseline & scored.probability.gt(required)]
    calibrated = scored.loc[baseline & scored.by_context.ge(TARGET) & scored.by_context.gt(required)]
    return raw, calibrated


def monthly(ledger, future):
    raw, calibrated, audits = [], [], []
    for month, offered in future.groupby("block_start", sort=True):
        earlier = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - pd.DateOffset(months=12))]
        cuts = payoff_cuts(earlier, offered)
        audits.append({"month_kst": month.isoformat(), "latest_settlement_kst": earlier.complete_at.max().isoformat() if len(earlier) else None,
                       "forecast_history": len(earlier), "cuts": cuts})
        if not cuts:
            continue
        calibration = readback.fit_month(earlier.assign(settled_at=earlier.complete_at), "probability", month)
        scored = readback.apply(offered, "probability", calibration)
        raw_rows, adjusted_rows = apply_payoff_cuts(scored, cuts)
        raw.append(raw_rows)
        calibrated.append(adjusted_rows)
        audits[-1]["calibration"] = {"slope": calibration["slope"], "pooled_intercept": calibration["pooled_intercept"]}
    return (pd.concat(raw) if raw else future.iloc[:0]), (pd.concat(calibrated) if calibrated else future.iloc[:0]), audits


def compare(ticker, clock, year, preceding):
    h2, future, fitted = pooled.forecasts(ticker, clock, year)
    previous = preceding.loc[preceding.signal_at.lt(h2.signal_at.min())] if preceding is not None else h2.iloc[:0]
    past = pd.concat([previous, h2])
    book = pd.concat([past, future])
    if not book.index.is_unique or past.complete_at.max() >= future.signal_at.min():
        raise ValueError("The payout calibration cannot use overlapping or unsettled historical forecasts")
    raw, adjusted, audit = monthly(book, future)
    wick = guards.wick_rule(h2)
    broad, _ = pooled.pooled_monthly(book, future)
    policies = {"fixed_55": future.loc[future.probability.ge(TARGET)], "fixed_55_and_wick": ranges.apply(future, wick),
                "pooled_monthly": broad, "raw_payoff_cut": raw, "calibrated_payoff_cut": adjusted,
                "calibrated_payoff_cut_and_wick": ranges.apply(adjusted, wick)}
    if any(rows.probability.lt(TARGET).any() for rows in policies.values()):
        raise ValueError("A payout threshold cannot lower the raw probability floor")
    pool = pair.EXECUTION.DISJOINT(future)
    target_pool = pool.loc[pool.probability.ge(TARGET)]
    return {"clocks": len(future), "last_signal_kst": future.signal_at.max().isoformat(), "fits": fitted,
            "monthly_payoff_audit": audit, "policies": {name: {**pair.policy_summary(rows), "risk": ranges.outcome(pair.EXECUTION.DISJOINT(rows))}
                                                       for name, rows in policies.items()},
            "same_count": {name: ranges.same_count(target_pool, target_pool.loc[target_pool.index.isin(policies[name].index)])
                           for name in ("raw_payoff_cut", "calibrated_payoff_cut")}}, future


def main():
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage, preceding = {}, {}, None
    for source, options, years in sources:
        offers, _ = source(**options)
        tape, coverage[source.__name__] = TWO.load_paths(offers, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(tape)
        for year in years:
            out, preceding = compare(ticker, clock, year, preceding)
            results[str(year)] = out
            print(year, {k: (p["risk"]["n"],p["risk"]["wins"],round(p["risk"]["sum_net_pct"],2)) for k,p in out["policies"].items()}, flush=True)
    write_json(OUTPUT, {"stage": "monthly_cost_adjusted_breakeven_win_probability", "results": results, "sources": coverage,
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Keep the existing direction choices and the 55% raw floor. At the start of each month, estimate "
                                     "break-even win probabilities from the average winning and losing payouts on earlier settled 55% "
                                     "signals with one position at a time. Shrink local payouts toward same-direction evidence when "
                                     "there are at least 12 preceding positions on both outcomes collectively, or use portfolio evidence. "
                                     "Compare raw scores and context-recalibrated scores against the same payoff threshold, using only "
                                     "previous settlements. The four-hour prices, costs and underlying clock book are held fixed.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
