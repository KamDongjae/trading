"""Quote independently spaced continuations and reversals after compressed USD-M breakouts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_flow_divergence as flow
import score_entry_binance_candle_volume_breakout_long as legacy
from score_entry_context import entry_returns
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, HOLDOUT, ROTATION, BREADTH = flow.AUDIT, flow.HOLDOUT, flow.ROTATION, flow.breadth
OUT = flow.OUT.with_stem("score_entry_binance_candle_funded_compression_breakout")
MIN_DIRECTIONAL_FLOW = .10
MIN_PRIOR_QUOTE = 500_000.
CAP_PER_YEAR_REGIME_SIDE = 10
COST_PCT = 200. * (AUDIT.FEE + AUDIT.SLIP)


def detect(prices, metrics):
    quote = prices.value.where(prices.value.gt(0.) & prices.taker_buy_value.between(0., prices.value))
    upper = prices.high.rolling(24).max().shift()
    lower = prices.low.rolling(24).min().shift()
    tight = prices.high.rolling(6).max().shift() - prices.low.rolling(6).min().shift()
    prior_range = (upper - lower).where(upper.gt(lower))
    compact = tight / prior_range
    typical = quote.rolling(24).median().shift()
    prior_atr = prices.close.shift() * metrics.atr_pct / 100.
    up = prices.open.le(upper) & prices.close.gt(upper)
    down = prices.open.ge(lower) & prices.close.lt(lower)
    sign = up.astype(int) - down.astype(int)
    breakout = (prices.close - upper).where(up, lower - prices.close) / prior_atr
    multiple = quote / typical
    signed_flow = sign * (2. * prices.taker_buy_value / quote - 1.)
    eligible = ((up | down) & compact.le(legacy.MAX_PRIOR_COMPRESSION) & typical.ge(MIN_PRIOR_QUOTE)
                & multiple.ge(legacy.MIN_VOLUME_MULTIPLE) & signed_flow.ge(MIN_DIRECTIONAL_FLOW)
                & metrics.atr_pct.ge(COST_PCT / 2.) & breakout.between(0., 4.))
    strength = breakout + .25 * np.log(multiple) + 2. * signed_flow
    return metrics.loc[eligible].assign(verdict=sign.loc[eligible].map({1: "LONG", -1: "SHORT"}),
                                        strength=strength.loc[eligible], compression=compact.loc[eligible])


def candidates():
    path = ROTATION.ARCHIVE.ROOT / "history_binance"
    symbols = json.loads((path / "_symbols.json").read_text(encoding="utf-8-sig"))
    contracts = {row["coin"]: symbol for symbol, row in symbols.items() if symbol.endswith("USDT")}
    metrics = {ticker: BREADTH.hourly(ticker, path) for ticker in BREADTH.UNIVERSE}
    market_data = pd.concat([rows.assign(price_matches=rows.close.notna() & rows.atr_pct.notna()).rename_axis("ts").reset_index()
                             for rows in metrics.values()], ignore_index=True)
    state = ROTATION.ARCHIVE.market_states(market_data).market_regime
    columns = ["ts_kst", "open", "high", "low", "close", "volume", "value", "taker_buy_value"]
    offered = []
    for ticker, stats in metrics.items():
        prices = pd.read_csv(path / f"binance_{ticker}_1h.csv", usecols=columns, parse_dates=["ts_kst"]).set_index("ts_kst")
        prices = prices.loc[~prices.index.duplicated(keep="last")].reindex(stats.index)
        valid = (prices.volume.gt(0.) & prices.low.gt(0.) & prices.low.le(prices[["open", "close"]].min(axis=1))
                 & prices.high.ge(prices[["open", "close"]].max(axis=1)))
        rows = detect(prices.where(valid), stats).join(state)
        offered.append(rows.assign(ticker=ticker, contract=contracts[ticker], signal_at=rows.index + BREADTH.HOUR))
    ranked = pd.concat(offered, ignore_index=True).loc[lambda rows: rows.market_regime.isin(HOLDOUT.STATES)]
    ranked = ranked.sort_values(["signal_at", "strength", "ticker"], ascending=[True, False, True]).drop_duplicates("signal_at")
    _, forward = entry_returns(ranked.verdict, ranked.proxy_open, ranked.proxy_close)
    _, reverse = entry_returns(ranked.verdict.map(flow.REVERSE), ranked.proxy_open, ranked.proxy_close)
    return ranked.assign(timestamp=ranked.signal_at + ROTATION.ENTRY, complete_at=ranked.signal_at + ROTATION.ENTRY + ROTATION.HOLD,
                         block_start=ranked.signal_at.dt.to_period("M").dt.start_time, proxy_follow=forward, proxy_reverse=reverse,
                         movement_prior=ranked.atr_pct / (ranked.atr_pct + COST_PCT),
                         direction_prior=ranked.strength / (1. + ranked.strength)).reset_index(drop=True)


def forecast(earlier, held):
    prior = earlier.assign(won=earlier.proxy_follow.gt(0.), moved=earlier.proxy_follow.gt(0.) | earlier.proxy_reverse.gt(0.))
    movement, movement_evidence = BREADTH.components.fit_component(prior, "movement_prior", "moved", held)
    direction, direction_evidence = BREADTH.components.fit_component(prior.loc[prior.moved], "direction_prior", "won", held)
    if not (movement_evidence["fitted"] and direction_evidence["fitted"]):
        raise ValueError("Earlier price proxies did not support both frozen scoring components")
    check = held.assign(continuation_given_move=direction).sort_values(["market_regime", "verdict", "strength"])
    if check.groupby(["market_regime", "verdict"]).continuation_given_move.diff().lt(-1e-12).any():
        raise ValueError("Breakout confirmation must preserve the direction of the score")
    return held.assign(p_follow=movement * direction, p_reverse=movement * (1. - direction)), {
        "latest_proxy_exit_kst": prior.complete_at.max().isoformat(), "movement": movement_evidence, "direction": direction_evidence}


def match_clocks(rows, excluded, observed):
    choices, evidence = [], {}
    for year, sides in ((2025, ("LONG", "SHORT")), (2026, ("SHORT", "LONG"))):
        for side in sides:
            offered = rows.loc[rows.signal_at.dt.year.eq(year) & rows.verdict.eq(side) & rows.complete_at.lt(observed)]
            clocks, coverage = HOLDOUT.sample_clocks(offered, excluded, per_state=CAP_PER_YEAR_REGIME_SIDE,
                                                     salt=f"closed-hour-compression-breakout-v1/{side}")
            chosen = offered.loc[offered.signal_at.isin(clocks)]
            choices.append(chosen)
            excluded = pd.concat([excluded, chosen[["timestamp", "complete_at"]]], ignore_index=True)
            evidence[f"{year}/{side}"] = coverage
    return pd.concat(choices).sort_values("signal_at"), evidence


def compare(rows):
    known = rows.dropna(subset=["net_pct", "short_net_pct"])
    heading_long = known.breakout_side.eq("LONG")
    follow = known.net_pct.where(heading_long, known.short_net_pct)
    reverse = known.short_net_pct.where(heading_long, known.net_pct)
    if (follow.gt(0.) & reverse.gt(0.)).any():
        raise ValueError("Opposite sides of the same USD-M contract cannot both pay these costs")
    choose_follow = known.p_follow.ge(known.p_reverse)
    variants = {"continuation": known.assign(net_pct=follow, probability=known.p_follow),
                "reversal": known.assign(net_pct=reverse, probability=known.p_reverse),
                "model_selected_side": known.assign(net_pct=follow.where(choose_follow, reverse),
                                                     probability=known.p_follow.where(choose_follow, known.p_reverse))}
    return {"clocks": len(rows), "exact_both_sides": len(known), "both_sides_lose": int((follow.le(0.) & reverse.le(0.)).sum()),
            "both_sides_lose_before_funding": int((known.long_price_net_pct.le(0.) & known.short_price_net_pct.le(0.)).sum()),
            "median_absolute_gross_move_pct": float(known.gross_long_pct.abs().median()) if len(known) else None,
            "arms": {name: {"all": HOLDOUT.costs.robust(arm), "above_55": HOLDOUT.costs.robust(arm.loc[arm.probability.ge(TARGET)]),
                            "score_order": score_win_order(arm, "probability", ("block_start", "market_regime", "breakout_side"))}
                     for name, arm in variants.items()}}


def main(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    prior, exclusion_sources = flow.exclusions(ledger, refs, args)
    inverse = json.loads(flow.OUT.read_bytes())
    if inverse["references"] != refs:
        raise ValueError("Prior price and turnover clocks came from a different reference archive")
    start = pd.to_datetime(inverse["sampled_clocks_kst"]) + ROTATION.ENTRY
    used = pd.concat([prior, pd.DataFrame({"timestamp": start, "complete_at": start + ROTATION.HOLD})], ignore_index=True)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    offers = candidates()
    sampled, coverage = match_clocks(offers, used, observed)
    before = offers.loc[(offers.complete_at + AUDIT.SETTLEMENT_LAG).lt(flow.BEFORE_TEST)].dropna(subset=["proxy_follow", "proxy_reverse"])
    scored, fits = forecast(before, sampled)
    quoted = scored.rename(columns={"verdict": "breakout_side"}).assign(verdict="LONG")
    quoted = quoted.set_index("signal_at", drop=False).rename_axis("clock_key")
    books, pricing = ROTATION.settle({"breakout": quoted}, scored.signal_at, observed, cache=args.receipts)
    settled = books["breakout"]
    results = {"all": compare(settled), "annual": {str(year): compare(rows) for year, rows in settled.groupby(settled.signal_at.dt.year)},
               "by_regime_and_side": {f"{state}/{side}": compare(rows) for (state, side), rows in
                                      settled.groupby(["market_regime", "breakout_side"])},
               "prior_atr_vs_cost_sensitivity": {str(ratio): compare(settled.loc[settled.atr_pct.ge(ratio * COST_PCT)])
                                                 for ratio in (1., 1.5, 2.)}}
    write_json(OUT, {"references": refs, "universe": BREADTH.UNIVERSE, "prior_windows_excluded": {**exclusion_sources, "flow_divergence": len(start)},
                     "available_by_year_and_side": coverage, "sampled_clocks_kst": scored.signal_at.map(pd.Timestamp.isoformat).tolist(),
                     "pre_2025_fits": fits, "exact_pricing": pricing, "results": results, "win_floor": TARGET,
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "protocol": ("Confirm a close outside the previous 24-hour range after a compressed six-hour range. Require "
                                  "above-normal turnover and signed taker turnover in the breakout direction. Keep clocks outside "
                                  "earlier review calendars, and compare continuation and reversal on the same five-minute entry and "
                                  "four-hour exit. Estimate movement and conditional direction separately from earlier hourly proxies. "
                                  "Higher prior ATR cutoffs are a sensitivity check on the fixed quoted sample.")})
    print("Exact two-sided breakout positions", pricing["exact_funding"], "of", len(settled), flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    main(parser.parse_args())
