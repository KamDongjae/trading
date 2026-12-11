"""Test directional trade-liquidity and open-interest tail risk on funded four-hour entries."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_downside_rank as downside
import score_entry_binance_candle_funded_empirical_range as market
import score_entry_binance_candle_funded_positioning_tail as base
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, FIRST, TRAIN, NATIVE = base.AUDIT, base.FIRST, base.TRAIN, base.NATIVE
OUT = base.OUT.with_stem("score_entry_binance_candle_funded_liquidity_tail")
TRANSFER = "context_replay_2026"
TURNOVER_DAYS = 7
HOURLY_LOOKBACK = 24 * TURNOVER_DAYS
MIN_COMPLETE_HOURS = 24 * 4
LIQUIDITY = ("historical_adverse_impact", "low_aggressive_turnover", "oi_build_with_thin_liquidity")
MODES = {"positioning": base.BUILD_FIELDS, "positioning_and_adverse_liquidity": (*base.BUILD_FIELDS, *LIQUIDITY)}


def attach_extra_holdout(rows, references):
    extra, digest = base.admission.read_transfer(references)
    names = json.loads((base.admission.ROTATION.ARCHIVE.ROOT / "history_binance/_symbols.json").read_text(encoding="utf-8-sig"))
    ticker = extra.contract.map({c: info["coin"] for c, info in names.items()})
    panel = pd.concat([rows, extra.assign(ticker=ticker, cohort=TRANSFER)], ignore_index=True)
    if panel.ticker.isna().any() or panel.signal_at.sort_values().diff().dropna().lt(base.admission.ROTATION.HOLD).any():
        raise ValueError("The separate context-replay holdout must use distinct priced contract windows")
    return panel.sort_values("signal_at").reset_index(drop=True), digest


def liquidity_history(bars, btc_return, offers):
    price_move = 100. * np.log(bars.close).diff() - btc_return.reindex(bars.index)
    quote = bars.value.where(bars.value.gt(0.) & bars.taker_buy_value.between(0., bars.value))
    sides = {}
    for direction, items in offers.groupby("verdict"):
        buying_against = direction == "SHORT"
        adverse_move = (price_move if buying_against else -price_move).clip(lower=0.)
        buy = bars.taker_buy_value.where(quote.notna())
        aggressive = buy if buying_against else quote - buy
        units = (aggressive / 1_000_000.).where(aggressive.gt(0.))
        impact = adverse_move / np.sqrt(units)
        upper = impact.rolling(HOURLY_LOOKBACK, min_periods=MIN_COMPLETE_HOURS).quantile(.90)
        liquidity = units.rolling(24, min_periods=16).median()
        causal = pd.DataFrame({LIQUIDITY[0]: np.log1p(upper), LIQUIDITY[1]: -np.log1p(liquidity)})
        sides[direction] = causal.reindex(pd.DatetimeIndex(items.signal_at - market.HOUR)).set_axis(items.index)
    return pd.concat(sides.values())


def hourly_features(rows):
    folder = base.admission.ROTATION.ARCHIVE.ROOT / "history_binance"
    btc = market.bars(folder / "binance_BTC_1h.csv").close
    btc_return = 100. * np.log(btc).diff()
    book = [liquidity_history(market.bars(folder / f"binance_{ticker}_1h.csv"), btc_return, offers)
            for ticker, offers in rows.groupby("ticker")]
    return pd.concat(book).reindex(rows.index)


def report_model(forecasts, model):
    p = forecasts[f"tail_{model}"]
    ranked = forecasts.assign(tail_probability=p, low_tail_probability=-p, net_score=forecasts.probability - 2. * p)
    observed_late = ranked.loc[ranked.signal_at.ge(FIRST)]
    output, rule_cache = {}, {}
    for name, rows in observed_late.groupby("cohort"):
        severe = rows.net_pct.le(downside.LOSS)
        admitted, decisions = downside.walk(ranked, rows, (TRAIN, NATIVE), rule_cache=rule_cache)
        adjusted = score_win_order(rows, "net_score", tuple(downside.KEYS))
        raw = score_win_order(rows, "probability", tuple(downside.KEYS))
        output[name] = {"matched_positions": len(rows), "measured_deep_losses": int(severe.sum()),
                        "predicted_deep_losses": float(rows.tail_probability.sum()),
                        "tail_brier": float((rows.tail_probability - severe).pow(2).mean()),
                        "raw_score_order": raw, "adjusted_score_order": adjusted,
                        "same_count": downside.frozen_allocation(rows), "monthly_certified_gate": downside.same_count_report(rows, admitted),
                        "gate_decisions": decisions}
    return output


def run(args):
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    rows, references, _, _ = base.source_books(args, observed)
    rows, extra_hash = attach_extra_holdout(rows, references)
    liquidity = hourly_features(rows)
    oi, digests, errors = base.positioning.archived_metrics(rows, args.metrics_cache)
    quotes, coverage = base.quote_window(rows, observed)
    measurements = {}
    matched = rows.index
    for lag in base.positioning.LAGS:
        tape = base.measured(rows, oi, quotes, lag).join(liquidity)
        tape[LIQUIDITY[2]] = tape.relative_oi_build * tape[LIQUIDITY[0]]
        matched = matched.intersection(tape.index[tape.metrics_verified & np.isfinite(tape[list(MODES["positioning_and_adverse_liquidity"])])
                                                .all(axis=1)])
        measurements[str(int(lag.total_seconds() / 60))] = tape
    if matched.empty:
        raise ValueError("No contracts have the same verified prices, positions and liquidity under both information delays")
    results = {}
    for label, tape in measurements.items():
        rated, fits = base.rolling(tape.loc[matched], feature_sets=MODES, evaluation_start=None)
        results[label] = {"earlier_fits": fits, "models": {name: report_model(rated, name) for name in MODES}}
    write_json(OUT, {"references": references, "context_replay_sha256": extra_hash, "observed_at_kst": observed.isoformat(),
                     "offered": rows.cohort.value_counts().to_dict(), "matched_both_delays": rows.loc[matched].cohort.value_counts().to_dict(),
                     "metrics_archive_sha256": digests, "metrics_errors": errors, "minute_quote_coverage": coverage,
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "required_realized_win_rate": TARGET, "lookback_hours": HOURLY_LOOKBACK, "results": results,
                     "protocol": ("Keep contract, side, five-minute entry and four-hour funded payoff fixed. Estimate upper-decile "
                                  "BTC-relative adverse moves per square root of aggressive quote volume on closed hourly bars. "
                                  "Combine with relative open-interest build at both observable delays. Fit only earlier high-score "
                                  "settlements. Check score ordering, same month/regime/side counts, and monthly entry certification "
                                  "on the original and separate transfer calendars.")})
    print("Matched positioning and historical adverse liquidity", len(matched), "of", len(rows), flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--metrics-cache", type=Path, required=True)
    parser.add_argument("--holdout-receipts", type=Path, required=True)
    run(parser.parse_args())
