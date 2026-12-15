"""Test prefill severe-loss estimates on the aligned 55% Binance entry score."""
import argparse

import pandas as pd

import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
import score_entry_binance_candle_tail_risk as tail
from score_entry_net_policy_audit import TARGET
from simulation_review import write_json


pair = tail.pair
TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_aligned_tail.json")
RISK_FIELDS = {"price_risk": "price_risk_5", "wick_risk": "wick_risk_5"}


def forecasts(ticker, clock, beginning, cutoff, end):
    tape = ticker.loc[ticker.signal_at.ge(beginning) & ticker.signal_at.lt(end)]
    hours = clock.loc[clock.signal_at.ge(beginning) & clock.signal_at.lt(end)]
    training = tape.loc[tape.complete_at.lt(cutoff)]
    scores, _, receipt = pair.fit_and_score(tape, hours, cutoff, **strength.MODELS["aligned_strength"])
    choices = guards.add_wick(pair.choose_action(scores, reverse=True))
    for name, use_wicks in (("price", False), ("wick", True)):
        forecast = tail.actions_with_risk(tail.tail_forecasts(training, scores, cutoff, use_wicks=use_wicks))
        if not forecast.index.equals(choices.index) or not forecast.verdict.equals(choices.verdict) or not forecast.ticker.equals(choices.ticker):
            raise ValueError("The severe-loss forecast must keep the chosen instrument and side")
        for threshold in tail.LOSS_LIMITS:
            choices[f"{name}_risk_{threshold}"] = forecast[f"tail_{threshold}"]
    return choices, {**receipt, "forecast_from_kst": cutoff.isoformat()}


def threshold(history, field):
    possible = pair.EXECUTION.DISJOINT(history.loc[history.probability.ge(TARGET)])
    return {"field": field, "maximum": float(possible[field].quantile(.80)) if len(possible) else None,
            "percentile": .80, "calibration_slots": len(possible)}


def screen(rows, cap):
    if cap["maximum"] is None:
        return rows.iloc[:0]
    return rows.loc[rows.probability.ge(TARGET) & rows[cap["field"]].le(cap["maximum"])]


def compare(history, future, preceding):
    wick = guards.wick_rule(history)
    caps = {name: threshold(history, field) for name, field in RISK_FIELDS.items()}
    baseline = future.loc[future.probability.ge(TARGET)]
    with_wick = ranges.apply(future, wick)
    prior = preceding.loc[preceding.signal_at.lt(history.signal_at.min())] if preceding is not None else history.iloc[:0]
    ledger = pd.concat([prior, history, future]).sort_index()
    if not ledger.index.is_unique:
        raise ValueError("A monthly ledger must contain a unique forecast for each clock")
    rolling, audit = pooled.pooled_monthly(ledger, future)
    cases = {"fixed_55": baseline, "fixed_55_and_wick": with_wick,
             **{name: screen(future, cap) for name, cap in caps.items()},
             "wick_and_wick_risk": screen(with_wick, caps["wick_risk"]),
             "pooled_monthly": rolling, "pooled_monthly_and_wick_risk": screen(rolling, caps["wick_risk"])}
    shared = pair.EXECUTION.DISJOINT(future)
    matched = {name: ranges.same_count(shared, screen(shared, cap)) for name, cap in caps.items()}
    return {"clocks": len(future), "matched_slots": len(shared), "last_signal_kst": future.signal_at.max().isoformat(),
            "prior_frozen_caps": caps, "pooled_audit": audit,
            "probability_quality": {name: {str(size): tail.risk_quality(shared.assign(**{f"tail_{size}": shared[f"{name}_{size}"]}), size)
                                           for size in tail.LOSS_LIMITS} for name in RISK_FIELDS},
            "equal_count_on_fixed_slots": matched,
            "policies": {name: {**tail.counts(rows), "risk": ranges.outcome(pair.EXECUTION.DISJOINT(rows))}
                         for name, rows in cases.items()}}


def main():
    sources = ((TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage = {}, {}
    preceding = None
    for load, args, years in sources:
        offers, _ = load(**args)
        quoted, coverage[load.__name__] = TWO.load_paths(offers, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(quoted)
        for year in years:
            start = pd.Timestamp(year, 1, 1)
            jan, july = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6)
            h2, prior_fit = forecasts(ticker, clock, jan, july, start)
            future, fit = forecasts(ticker, clock, jan, start, start + pd.DateOffset(years=1))
            outcome = results[str(year)] = {**compare(h2.loc[h2.complete_at.lt(start)], future, preceding),
                                            "fit_audit": {"earlier_h2": prior_fit, "holdout": fit}}
            preceding = future
            print(year, {mode: (report["risk"]["n"], report["risk"]["wins"], round(report["risk"]["sum_net_pct"], 2),
                                report["risk"]["losses_at_least_5_pct"]) for mode, report in outcome["policies"].items()}, flush=True)
    write_json(OUTPUT, {"stage": "aligned_probability_with_pretrade_tail_loss_risk", "results": results, "sources": coverage,
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Forecast losses of 5% and 8% from settled earlier non-wins, multiplied by estimated non-win probability. "
                                     "Compare price-only risk against risk with the first four closed minutes' range and direction-specific "
                                     "adverse wick. Keep instrument selection, probabilities, four-hour timing and costs fixed. The "
                                     "prefill veto uses the 80th percentile of prospective-looking prior H2 risk scores on eligible single "
                                     "positions, applied only above the unchanged 55% entry floor. The pooled rule likewise uses only "
                                     "earlier settlements. Equal-count analyses use retrospective month/regime/direction quotas.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
