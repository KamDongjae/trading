"""Separate fixed price moves from fees, funding and modeled execution costs on paid clocks."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_exact_payoff_calibration as calibration
import score_entry_binance_candle_funded_origin_calibration as origin
import score_entry_binance_candle_funded_payout_magnitudes as gains
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


AUDIT = calibration.AUDIT
OUT = calibration.OUT.with_stem("score_entry_binance_candle_funded_cost_frontier")
KEYS = calibration.KEYS
SLIPPAGE_GRID = (.0, .001, .003, .005, .007)
INDEPENDENT = ("transfer", "balanced_veto_holdout", "unused_original_score_below_55")


def price_components(rows, fee, slip):
    # Recover one unadjusted price ratio and one funding amount from the exact long and short quotes.
    multiplier = (1. + slip) / (1. - slip)
    long_total = (1. + fee) + rows.long_net / 100.
    short_total = (1. - fee) - rows.short_net / 100.
    ratio = (short_total / multiplier - long_total) / ((1. + fee) - (1. - fee) / multiplier)
    carry = 100. * (long_total - (1. - fee) * ratio / multiplier) * (1. + slip)
    if not ratio.gt(0.).all() or not np.isfinite(carry).all():
        raise ValueError("Both exact funded returns must imply a valid traded price and finite funding notional")
    return rows.assign(raw_price_ratio=ratio, funding_before_slipped_entry_pct=carry)


def at_slippage(rows, slip, fee):
    side = rows.verdict.map({"LONG": 1., "SHORT": -1.})
    ratio = rows.raw_price_ratio * (1. - side * slip) / (1. + side * slip)
    paid = side * rows.funding_before_slipped_entry_pct / (1. + side * slip)
    gross = 100. * side * (rows.raw_price_ratio - 1.)
    slippage = gross - 100. * side * (ratio - 1.)
    commission = 100. * fee * (1. + ratio)
    return rows.assign(price_move_pct=gross, paid_funding_pct=paid, execution_cost_pct=slippage, fees_pct=commission,
                       net_pct=gross + paid - slippage - commission)


def verify_funding(prices, slip):
    sources = (origin.new_year.old_year.OUT, origin.new_year.OUT, calibration.fresh.OUT)
    fields = ["signal_at", "contract"]
    matched = 0
    for source in sources:
        earlier = pd.DataFrame(json.loads(source.read_bytes())["settled_orders"])
        earlier["signal_at"] = pd.to_datetime(earlier.signal_at, format="ISO8601")
        quoted = prices.merge(earlier[[*fields, "long_funding_pct"]], on=fields, validate="one_to_one")
        recovered = quoted.funding_before_slipped_entry_pct / (1. + slip)
        if len(quoted) != len(earlier) or not np.allclose(recovered, quoted.long_funding_pct, atol=1e-9, rtol=0.):
            raise ValueError("Reconstructed funding must reconcile with the independently archived raw cashflows")
        matched += len(quoted)
    return matched


def source_tables(settings):
    path = {"calibration": calibration.OUT, "origin": origin.OUT, "payout_magnitudes": gains.OUT}
    raw = {name: p.read_bytes() for name, p in path.items()}
    digests = {name: sha256(content).hexdigest() for name, content in raw.items()}
    data = {name: json.loads(content) for name, content in raw.items()}
    linked = (data["origin"]["source_sha256"]["prior_calibration"] == digests["calibration"]
              and data["payout_magnitudes"]["entry_report_sha256"] == digests["calibration"])
    if not linked or any(doc[field] != value for field, value in settings.items() for doc in data.values()):
        raise ValueError("All frozen entries must use the same rate, hold time and already verified outcome archive")
    raw_rows = {"origin_and_regime": data["origin"]["predictions"]["origin_regime_offset"],
                "origin_regime_and_slope": data["origin"]["predictions"]["origin_regime_slope"],
                "monthly_regime": data["calibration"]["predictions"]["regime_monthly"],
                "monthly_payout_tail": data["payout_magnitudes"]["predictions"]["monthly"]}
    return {name: pd.DataFrame(orders) for name, orders in raw_rows.items()}, digests


def cohorts(rows, settings):
    raw_signals, sources = source_tables(settings)
    available = rows[[*KEYS, "block_start", "complete_at", "long_net", "short_net", "raw_price_ratio", "funding_before_slipped_entry_pct"]]
    result = {}
    for name, frame in raw_signals.items():
        scored = frame.assign(signal_at=pd.to_datetime(frame.signal_at, format="ISO8601"))
        book = scored.merge(available, on=KEYS, validate="one_to_one")
        reproduced = at_slippage(book, settings["slippage_per_side"], settings["fee_per_side"])
        if len(reproduced) != len(frame) or not np.allclose(reproduced.net_pct, book.net_pct, atol=1e-9, rtol=0.):
            raise ValueError("The price and funding reconstruction must reproduce every originally paid return")
        admitted = book.loc[book.probability.ge(TARGET)]
        if name == "monthly_payout_tail":
            admitted = admitted.loc[admitted.separate_severe_loss.gt(0.)]
        future = admitted.loc[admitted.signal_at.ge(calibration.BOUNDARY)]
        result[name] = {"independent_2026": future.loc[future.cohort.isin(INDEPENDENT)],
                        "prior_selected_2026": future.loc[future.cohort.eq(calibration.TRANSFER)]}
        if name in ("origin_and_regime", "origin_regime_and_slope"):
            earlier = admitted.loc[admitted.signal_at.dt.year.eq(2025)]
            for scope in origin.new_year.NEW.values():
                result[name][scope] = earlier.loc[earlier.cohort.eq(scope)]
        if name == "monthly_regime":
            tails, ceilings, risk_digest = calibration.previous_risk(settings)
            sources["previous_liquidity_ceiling"] = risk_digest
            check = future.join(tails, on=KEYS, validate="one_to_one").join(ceilings, on=["block_start", "market_regime", "verdict"],
                                                                          validate="many_to_one")
            risk = check.liquidity_long.where(check.verdict.eq("LONG"), check.liquidity_short)
            if risk.isna().any():
                raise ValueError("Every cost-sensitive position needs its frozen pre-entry loss estimate")
            retained = check.loc[check.risk_ceiling.isna() | risk.le(check.risk_ceiling)]
            result[name]["independent_with_liquidity_ceiling_2026"] = retained.loc[retained.cohort.isin(INDEPENDENT)]
            result[name]["prior_selected_with_liquidity_ceiling_2026"] = retained.loc[retained.cohort.eq(calibration.TRANSFER)]
    return result, sources


def meets_target(payouts):
    return bool(len(payouts) and payouts.gt(0.).mean() >= TARGET and payouts.sum() > 0.)


def robust_at_cost(positions):
    if len(positions) < MIN_CALIBRATION or positions.block_start.nunique() < 3 or not meets_target(positions.net_pct):
        return False
    result = positions.net_pct
    if not meets_target(result.drop(result.idxmax())):
        return False
    return all(meets_target(result.loc[positions.block_start.ne(month)]) for month in positions.block_start.unique())


def highest_cost(rows, fee, baseline, condition):
    low, high = 0., baseline
    if not condition(at_slippage(rows, low, fee)):
        return None
    if condition(at_slippage(rows, high, fee)):
        return high
    for _ in range(46):
        guess = (low + high) / 2.
        if condition(at_slippage(rows, guess, fee)):
            low = guess
        else:
            high = guess
    return low


def sensitivity(rows, settings):
    fee, baseline = settings["fee_per_side"], settings["slippage_per_side"]
    if (200. * rows.raw_price_ratio * (1. - fee) + rows.funding_before_slipped_entry_pct <= 0.).any():
        raise ValueError("A break-even cost search requires a decreasing funded payoff at higher modeled execution costs")
    tested = {}
    for cost in SLIPPAGE_GRID:
        actual = at_slippage(rows, cost, fee)
        stats = AUDIT.quality(actual)["verified"]
        tested[f"{100. * cost:.2f}"] = {**stats, "all_month_omissions_and_largest_win_pass": robust_at_cost(actual)}
    original = at_slippage(rows, baseline, fee)
    highest = highest_cost(rows, fee, baseline, lambda x: meets_target(x.net_pct))
    robust = highest_cost(rows, fee, baseline, robust_at_cost)
    return {"n": len(original), "fixed_actual_cost_components_pct": {column: float(original[column].sum()) for column in (
        "price_move_pct", "paid_funding_pct", "execution_cost_pct", "fees_pct", "net_pct")},
            "gross_price_win_pct": float(100. * original.price_move_pct.gt(0.).mean()) if len(original) else None,
            "projected_by_slippage_per_side_pct": tested,
            "highest_tested_slippage_for_55_and_profit_pct": 100. * highest if highest is not None else None,
            "highest_tested_slippage_with_robustness_pct": 100. * robust if robust is not None else None}


def main():
    rows, settings, prior = origin.inputs()
    fee, slip = settings["fee_per_side"], settings["slippage_per_side"]
    if slip != SLIPPAGE_GRID[-1]:
        raise ValueError("The sensitivity grid must end at the original quoted execution cost")
    prices = price_components(rows, fee, slip)
    for direction, column in (("LONG", "long_net"), ("SHORT", "short_net")):
        result = at_slippage(prices.assign(verdict=direction), slip, fee)
        if not np.allclose(result.net_pct, prices[column], atol=1e-9, rtol=0.):
            raise ValueError("Cost decomposition must preserve both original funded actions")
    funding_checked = verify_funding(prices, slip)
    datasets, sources = cohorts(prices, settings)
    reports = {name: {label: sensitivity(tape, settings) for label, tape in cohort.items()} for name, cohort in datasets.items()}
    for name, result in reports.items():
        print(name, {key: (row["n"], round(row["fixed_actual_cost_components_pct"]["net_pct"], 3),
                            row["highest_tested_slippage_for_55_and_profit_pct"], row["highest_tested_slippage_with_robustness_pct"])
                     for key, row in result.items()}, flush=True)
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "paired_source_sha256": prior, "signal_source_sha256": sources,
                     "verified_paired_clocks": len(rows), "funding_cashflows_independently_reconciled": funding_checked,
                     "win_target": TARGET, "slippage_grid_per_side": SLIPPAGE_GRID,
                     "results": reports, "protocol": ("Freeze every previously selected trade, its side, timestamp, fee and "
                                  "four-hour hold. Reconstruct the common traded-price ratio and the exact funding cashflow. "
                                  "Change only the modeled slippage in sensitivity scenarios, with no alternate fill evidence. "
                                  "Report the highest cost within the tested range that clears the realized win and profit "
                                  "criteria, then separately require support across month omissions and removal of the largest win.")})


if __name__ == "__main__":
    main()
