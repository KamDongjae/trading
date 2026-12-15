"""Settle both directions when closed-hour taker turnover contradicts price."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_breadth_recovery as breadth
import score_entry_binance_candle_funded_crash_short as crash
import score_entry_binance_candle_funded_surge_onset as surge
from score_entry_context import entry_returns
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, HOLDOUT, ROTATION = breadth.AUDIT, breadth.holdout, breadth.rotation
OUT = breadth.OUT.with_stem("score_entry_binance_candle_funded_flow_divergence")
BEFORE_TEST = pd.Timestamp("2025-01-01")
PER_YEAR_REGIME = 12
REVERSE = {"LONG": "SHORT", "SHORT": "LONG"}


def detect(bars, volume):
    quote = volume.value.where(volume.value.gt(0.) & volume.taker_buy_value.ge(0.) & volume.taker_buy_value.le(volume.value))
    balance = 2. * volume.taker_buy_value.where(quote.notna()) - quote
    flow = balance.rolling(4).sum() / quote.rolling(4).sum()
    direction = np.sign(flow)
    same_count = balance.gt(0.).rolling(4).sum().where(direction.gt(0.), balance.lt(0.).rolling(4).sum())
    move = bars.move1 / bars.atr_pct
    price_side = pd.Series(np.where(move.gt(0.), "LONG", "SHORT"), index=bars.index)
    divergent = (flow.abs().ge(.08) & same_count.ge(3) & direction.mul(balance).gt(0.) & move.mul(direction).le(-.15)
                 & move.abs().le(4.) & quote.rolling(24).median().shift().ge(500_000.))
    strength = flow.abs() * move.abs()
    return bars.loc[divergent].assign(flow_strength=strength.loc[divergent], price_side=price_side.loc[divergent])


def candidates():
    path = ROTATION.ARCHIVE.ROOT / "history_binance"
    mapping = json.loads((path / "_symbols.json").read_text(encoding="utf-8-sig"))
    codes = {record["coin"]: symbol for symbol, record in mapping.items() if symbol.endswith("USDT")}
    features = {name: breadth.hourly(name, path) for name in breadth.UNIVERSE}
    markets = pd.concat([bars.rename_axis("ts").reset_index().assign(price_matches=(bars.close.notna() & bars.atr_pct.notna()).to_numpy())
                         for bars in features.values()], ignore_index=True)
    state = ROTATION.ARCHIVE.market_states(markets).market_regime
    parts = []
    for ticker, bars in features.items():
        volume = pd.read_csv(path / f"binance_{ticker}_1h.csv", usecols=["ts_kst", "value", "taker_buy_value"], parse_dates=["ts_kst"]).set_index("ts_kst")
        volume = volume.loc[~volume.index.duplicated(keep="last")].reindex(bars.index)
        selected = detect(bars, volume).join(state)
        parts.append(selected.assign(ticker=ticker, contract=codes[ticker], signal_at=selected.index + breadth.HOUR))
    rows = pd.concat(parts, ignore_index=True).loc[lambda data: data.market_regime.isin(HOLDOUT.STATES)]
    rows = rows.sort_values(["signal_at", "flow_strength", "ticker"], ascending=[True, False, True]).drop_duplicates("signal_at")
    _, price = entry_returns(rows.price_side, rows.proxy_open, rows.proxy_close)
    _, follow = entry_returns(rows.price_side.map(REVERSE), rows.proxy_open, rows.proxy_close)
    return rows.assign(timestamp=rows.signal_at + ROTATION.ENTRY, complete_at=rows.signal_at + ROTATION.ENTRY + ROTATION.HOLD,
                       block_start=rows.signal_at.dt.to_period("M").dt.start_time, price_proxy=price, flow_proxy=follow,
                       divergence_prior=.5 + .5 * np.tanh(rows.flow_strength * 4.)).reset_index(drop=True)


def fit(earlier, held):
    older = earlier.assign(verdict=earlier.price_side, moved=earlier.price_proxy.gt(0.) | earlier.flow_proxy.gt(0.),
                           price_won=earlier.price_proxy.gt(0.))
    offers = held.assign(verdict=held.price_side)
    p_moved, movement = breadth.components.fit_component(older, "divergence_prior", "moved", offers)
    p_price_if_moved, direction = breadth.components.fit_component(older.loc[older.moved], "divergence_prior", "price_won", offers)
    if not (movement["fitted"] and direction["fitted"]):
        raise ValueError("The older independent price proxy must support both calibration heads")
    return held.assign(p_price=p_moved * p_price_if_moved, p_flow=p_moved * (1. - p_price_if_moved)), {
        "latest_proxy_exit_kst": earlier.complete_at.max().isoformat(), "movement": movement, "conditional_price": direction}


def compare(book):
    known = book.dropna(subset=["net_pct", "short_net_pct"])
    price_up = known.price_side.eq("LONG")
    price_pnl = known.net_pct.where(price_up, known.short_net_pct)
    flow_pnl = known.short_net_pct.where(price_up, known.net_pct)
    if (price_pnl.gt(0.) & flow_pnl.gt(0.)).any():
        raise ValueError("Opposite sides of the same contract cannot both cover the costs")
    variants = {"price_not_flow": known.assign(net_pct=price_pnl, probability=known.p_price),
                "flow_not_price": known.assign(net_pct=flow_pnl, probability=known.p_flow)}
    follow_price = known.p_price.ge(known.p_flow)
    variants["forecast_best_side"] = known.assign(net_pct=price_pnl.where(follow_price, flow_pnl),
                                                 probability=known.p_price.where(follow_price, known.p_flow))
    diff = price_pnl - flow_pnl
    return {"clocks": len(book), "exact": len(known), "neither_side_profitable": int((price_pnl.le(0.) & flow_pnl.le(0.)).sum()),
            "price_direction_minus_flow_pct": float(diff.sum()),
            "price_direction_delta_omitting_month_pct": {month.isoformat(): float(diff.loc[known.block_start.ne(month)].sum())
                                                         for month in sorted(known.block_start.unique())},
            "arms": {name: {"all_clocks": HOLDOUT.costs.robust(arm), "above_55": HOLDOUT.costs.robust(arm.loc[arm.probability.ge(TARGET)]),
                            "score_order": score_win_order(arm, "probability", ("market_regime", "price_side"))}
                     for name, arm in variants.items()}}


def exclusions(ledger, refs, args):
    used, sources = surge.existing_exclusions(ledger, refs, args.rotation_panel)
    hashes = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    old_calendars = []
    for year in surge.YEARS:
        base = HOLDOUT.paired.OVERLAP.cached_proposals(args.expanded_cache, year, hashes)["proposals"]
        old_calendars.append(base[["timestamp", "complete_at"]].drop_duplicates())
    old = pd.concat(old_calendars, ignore_index=True)
    matched_studies = []
    for module in (surge, crash):
        report = json.loads(module.OUT.read_bytes())
        if report["references"] != refs:
            raise ValueError("The earlier rapid-market study uses different source archives")
        starts = pd.to_datetime([clock for pair in report["sampled_pairs_kst"] for clock in pair.values()]) + ROTATION.ENTRY
        matched_studies.append(pd.DataFrame({"timestamp": starts, "complete_at": starts + ROTATION.HOLD}))
    return pd.concat([used, old, *matched_studies], ignore_index=True).drop_duplicates(), {**sources, "old_hourly_calendar": len(old)}


def main(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    excluded, exclusion_counts = exclusions(ledger, refs, args)
    rows = candidates()
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    samples, available = [], {}
    for year in surge.YEARS:
        chapter = rows.loc[rows.signal_at.dt.year.eq(year) & rows.complete_at.lt(observed)]
        dates, available[str(year)] = HOLDOUT.sample_clocks(chapter, excluded, per_state=PER_YEAR_REGIME, salt="usd-m-flow-divergence-v1")
        picks = chapter.loc[chapter.signal_at.isin(dates)]
        samples.append(picks)
        excluded = pd.concat([excluded, picks[["timestamp", "complete_at"]]], ignore_index=True)
    held = pd.concat(samples).sort_values("signal_at")
    earlier = rows.loc[rows.complete_at.lt(BEFORE_TEST)].dropna(subset=["price_proxy", "flow_proxy"])
    rated, receipts = fit(earlier, held)
    quoted = rated.assign(verdict="LONG").set_index("signal_at", drop=False).rename_axis("clock_key")
    books, pricing = ROTATION.settle({"divergence": quoted}, rated.signal_at, observed, cache=args.receipts)
    closed = books["divergence"]
    results = {"all_years": compare(closed), "annual": {str(year): compare(group) for year, group in closed.groupby(closed.signal_at.dt.year)},
               "by_regime": {state: compare(group) for state, group in closed.groupby("market_regime")}}
    write_json(OUT, {"references": refs, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "universe": breadth.UNIVERSE,
                     "previous_windows_excluded": exclusion_counts, "available_by_year": available,
                     "sampled_clocks_kst": rated.signal_at.map(pd.Timestamp.isoformat).tolist(), "pre_2025_scores": receipts,
                     "verified_pricing": pricing, "results": results,
                     "protocol": ("Require sustained signed taker turnover over four closed hours with at least three hours in agreement. "
                         "The last hour must move against that turnover by at least 0.15 ATR. Choose the strongest price-flow disagreement, "
                         "and select nonoverlapping clocks outside the previous calendar before obtaining prices. Compare both directions on "
                         "the same instrument, exact USD-M funding and four-hour position. Freeze direction and movement scores before 2025.")})
    print("Independent taker divergence with exact two-sided pricing", results["all_years"]["exact"], "of", len(rated), flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    main(parser.parse_args())
