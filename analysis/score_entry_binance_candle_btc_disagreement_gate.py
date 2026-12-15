"""Evaluate BTC trend disagreement as a gate on unchanged Binance entry scores."""
import argparse

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_market_transition as market
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_loss_filter as controls
import score_entry_binance_candle_prefill_range as ranges
from score_entry_net_policy_audit import TARGET
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_btc_disagreement_gate.json")


def candidates_2023(*, include_overlapping_pairs=False, include_short_trigger_pairs=False, include_single_origins=False):
    prior = TWO.vintage.vintage.load_earlier()
    start = pd.Timestamp("2022-01-01")
    known = prior.loc[prior.complete_at.lt(start)]
    recent = known.loc[known.timestamp.ge("2021-12-01")]
    saved = joblib.load(TWO.cohort.study.CACHE)["rows"]
    forward = saved.loc[saved.timestamp.dt.year.eq(2023)]
    with threadpool_limits(limits=4):
        short_model, short_evidence = TWO.cohort.study.fit_models(recent)
        long_model, long_evidence = TWO.cohort.study.fit_models(known)
    candidates, cuts = TWO.opportunities(pd.concat([prior, forward], ignore_index=True), (short_model, long_model), start,
                                        include_overlapping_pairs=include_overlapping_pairs,
                                        include_short_trigger_pairs=include_short_trigger_pairs, include_single_origins=include_single_origins)
    return candidates, {"native_score_training_before_kst": start.isoformat(),
                        "first_native_training_signal_kst": known.timestamp.min().isoformat(),
                        "recent_model_fits": short_evidence, "full_model_fits": long_evidence,
                        "historical_candidate_thresholds": cuts}


def disagreement(rows):
    return rows.loc[rows.btc_transition.eq(1.)]


def context_policy(ledger, future):
    choices, evidence = [], {}
    for value, name in ((0., "same_direction"), (1., "disagreement")):
        current = future.loc[future.btc_transition.eq(value)]
        if current.empty:
            continue
        history = ledger.loc[ledger.btc_transition.eq(value)]
        selected, audit = pooled.pooled_monthly(history, current)
        choices.append(selected)
        evidence[name] = audit
    return (pd.concat(choices) if choices else future.iloc[:0]), evidence


def settled_trades(rows):
    fields = ["signal_at", "timestamp", "complete_at", "ticker", "market_regime", "verdict", "probability", "net_pct", "btc_transition"]
    book = rows[fields].copy()
    for column in ("signal_at", "timestamp", "complete_at"):
        book[column] = book[column].map(pd.Timestamp.isoformat)
    return book.to_dict("records")


def compare(ticker, clock, year, preceding):
    start = pd.Timestamp(year, 1, 1)
    jan, july, end = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6), start + pd.DateOffset(years=1)
    h2, fit_before = market.period(ticker, clock, jan, july, start, market_features=False)
    future, fit = market.period(ticker, clock, jan, start, end, market_features=False)
    past = h2.loc[h2.complete_at.lt(start)]
    earlier = preceding.loc[preceding.signal_at.lt(past.signal_at.min())] if preceding is not None else past.iloc[:0]
    ledger = pd.concat([earlier, past, future])
    if not ledger.index.is_unique or ledger.btc_transition.isna().any():
        raise ValueError("The BTC gate requires unique scored clocks with completed context")
    target = future.loc[future.probability.ge(TARGET)]
    wick = guards.wick_rule(past)
    baseline, monthly_audit = pooled.pooled_monthly(ledger, future)
    split, split_audit = context_policy(ledger, future)
    frames = {"fixed_55": target, "fixed_55_and_wick": ranges.apply(future, wick),
              "disagreement_only": disagreement(target), "disagreement_and_wick": disagreement(ranges.apply(future, wick)),
              "pooled_monthly": baseline, "pooled_monthly_and_disagreement": disagreement(baseline), "monthly_by_btc_context": split}
    book = pair.EXECUTION.DISJOINT(future)
    pool = book.loc[book.probability.ge(TARGET)]
    equal = {"disagreement_only": disagreement(pool), "disagreement_and_wick": disagreement(ranges.apply(pool, wick))}
    matched = {}
    for name, rows in equal.items():
        control = controls.matched_count(pool, rows, "probability")
        matched[name] = {**ranges.same_count(pool, rows), "selected_trades": settled_trades(rows), "matched_control_trades": settled_trades(control)}
    result = {"clocks": len(future), "shared_slots": len(book), "latest_signal_kst": future.signal_at.max().isoformat(),
              "score_fits": {"h2_prior": fit_before, "holdout": fit}, "monthly_audit": monthly_audit,
              "btc_context_audit": split_audit,
              "policies": {name: {**pair.policy_summary(rows), "risk": ranges.outcome(pair.EXECUTION.DISJOINT(rows))}
                           for name, rows in frames.items()}, "same_count": matched}
    return result, future


def main(holdout_2023=False):
    btc, coverage = market.load_btc()
    if holdout_2023:
        sources = ((candidates_2023, {}, (2023,)),)
    else:
        sources = ((TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
                   (TWO.modern_clocks, {}, (2026,)))
    results, quotes, metadata, preceding = {}, {}, {}, None
    for load, args, years in sources:
        selected, metadata[load.__name__] = load(**args)
        rows, quotes[load.__name__] = TWO.load_paths(selected, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = market.attach(*pair.pair_features(rows), btc)
        for year in years:
            result, preceding = compare(ticker, clock, year, preceding)
            results[str(year)] = result
            print(year, {k: (p["risk"]["n"],p["risk"]["wins"],round(p["risk"]["sum_net_pct"],2)) for k,p in result["policies"].items()}, flush=True)
    output = OUTPUT.with_stem(f"{OUTPUT.stem}_2023") if holdout_2023 else OUTPUT
    write_json(output, {"stage": "unchanged_binance_score_with_closed_btc_disagreement_gate", "results": results,
                        "btc_source": coverage, "quote_sources": quotes, "candidate_metadata": metadata,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY,
                        "hold_minutes": TWO.movement.minute.HOLD_MINUTES, "fee_per_side": TWO.movement.archive.FEE,
                        "slippage_per_side": TWO.movement.archive.SLIP,
                        "protocol": ("Keep the same aligned entry scores and model actions. Evaluate whether the last four completed "
                                     "BTC hourly returns have the opposite sign to the previous twenty. Read only completed BTC candles. "
                                     "Compare the fixed and monthly 55% strategies, then calibrate the monthly selector separately "
                                     "within each BTC context using only settled prior forecasts. For equal-count diagnostics, preallocate "
                                     "non-overlapping slots and match month, regime and direction quotas at the 55% floor. Keep screened and "
                                     "matched fills visible for row-level verification.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-2023", action="store_true", help="Score the earlier 2023 holdout with an independently frozen candidate model")
    main(parser.parse_args().holdout_2023)
