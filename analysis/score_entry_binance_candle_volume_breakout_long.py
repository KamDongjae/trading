"""Test volume-confirmed USD-M long breakouts outside the existing top candidate pair."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_components as components
import score_entry_binance_candle_native_long_walk as native
import score_entry_binance_candle_range_reclaim as reclaim
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


OUTPUT = native.OUTPUT.with_stem("score_entry_binance_candle_volume_breakout_long")
BOOK = native.BOOK
HOUR = pd.Timedelta(hours=1)
ENTRY = pd.Timedelta(minutes=5)
HOLD = 4 * HOUR
EARLIER = pd.Timestamp("2025-01-01")
HOLDOUT = pd.Timestamp("2026-01-01")
LOOKBACK = 24
MAX_PRIOR_COMPRESSION = .55
MIN_VOLUME_MULTIPLE = 1.5
CANDIDATE_TYPES = ("volume_breakout", "compressed_volume_breakout")


def calendar_data(proposal_cache, expanded_cache):
    overlap = native.overlap
    hashes, original, _, counts = overlap.references(proposal_cache)
    pairs = []
    for year, base in sorted(original.items()):
        stored = overlap.cached_proposals(expanded_cache, year, hashes)
        if stored is None:
            raise ValueError(f"Missing a verified clock calendar for {year}")
        proposed = stored["proposals"]
        overlap.verify_proposals(proposed, base, counts[str(year)], year)
        pairs.append(proposed)
    verified = pd.concat(pairs)
    calendar = verified[["signal_at", "market_regime"]].drop_duplicates().set_index("signal_at").sort_index()
    if not calendar.index.is_unique:
        raise ValueError("The candidate calendar must identify exactly one market regime per signal")
    natives = verified.loc["LONG"].set_index("signal_at").sort_index()
    original_side = verified.verdict.eq("LONG")
    existing = verified.assign(probability=verified.p_native.where(original_side, verified.p_reverse))
    existing = overlap.rank.best(existing, "probability").set_index("signal_at").sort_index()
    return hashes, calendar, natives, existing


def features(bars, calendar):
    valid = (bars.volume.gt(0.) & bars.low.gt(0.) & bars.low.le(bars[["open", "close"]].min(axis=1))
             & bars.high.ge(bars[["open", "close"]].max(axis=1)))
    clean = bars.where(valid)
    previous = clean.close.shift()
    tr = pd.concat([clean.high - clean.low, (clean.high - previous).abs(), (clean.low - previous).abs()], axis=1).max(axis=1)
    atr = tr.where(valid & previous.notna()).rolling(LOOKBACK).mean().shift()
    upper = clean.high.rolling(LOOKBACK).max().shift()
    lower = clean.low.rolling(LOOKBACK).min().shift()
    tight = clean.high.rolling(6).max().shift() - clean.low.rolling(6).min().shift()
    notional = clean.close * clean.volume
    typical = notional.rolling(LOOKBACK).median().shift()
    multiple = notional / typical.where(typical.gt(0.))
    valid_breakout = (clean.open.le(upper) & clean.close.gt(upper) & atr.gt(0.) & multiple.ge(MIN_VOLUME_MULTIPLE)
                      & typical.ge(reclaim.MIN_MEDIAN_HOURLY_NOTIONAL))
    breakout = (clean.close - upper) / atr
    strength = breakout + .25 * np.log(multiple.where(multiple.gt(0.)))
    compact = tight / (upper - lower).where(upper.gt(lower))
    signals = strength.where(valid_breakout).reindex(calendar.index - HOUR).dropna()
    if signals.empty:
        return pd.DataFrame()
    signal_at = signals.index + HOUR
    hourly_fill = clean.open.reindex(signal_at).to_numpy()
    hourly_close = clean.close.reindex(signal_at + 3 * HOUR).to_numpy()
    continuous = valid.rolling(4).sum().reindex(signal_at + 3 * HOUR).eq(4).to_numpy()
    proxy = native.cash.entry_returns(pd.Series("LONG", index=signal_at), hourly_fill, hourly_close)[1].where(continuous)
    return pd.DataFrame({"signal_at": signal_at, "signal_strength": signals.to_numpy(), "proxy_net_pct": proxy.to_numpy(),
                         "breakout_atr": breakout.reindex(signals.index).to_numpy(), "volume_multiple": multiple.reindex(signals.index).to_numpy(),
                         "prior_compression": compact.reindex(signals.index).to_numpy()})


def scan(calendar):
    archive = reclaim.ARCHIVE
    legacy, modern = archive.ARCHIVES[2023], archive.ROOT / "history_binance"
    symbols = json.loads((modern / "_symbols.json").read_text(encoding="utf-8-sig"))
    contracts = {record["coin"]: name for name, record in symbols.items() if name.endswith("USDT")}

    def score(ticker):
        try:
            parts = reclaim.candles(ticker, legacy / f"{ticker}.pkl", modern / f"binance_{ticker}_1h.csv")
        except OSError as error:
            raise OSError(f"Unable to read the archived hourly prices for {ticker}: {error}") from error
        if parts.empty:
            return pd.DataFrame()
        return features(parts, calendar).assign(ticker=ticker, contract=contracts[ticker])

    groups = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for number, result in enumerate(pool.map(score, sorted(contracts)), start=1):
            if not result.empty:
                groups.append(result)
            if number % 100 == 0:
                print("Closed-hour contracts scanned", number, "of", len(contracts), flush=True)
    screened = pd.concat(groups, ignore_index=True).merge(calendar, left_on="signal_at", right_index=True, validate="many_to_one")
    screened = screened.assign(timestamp=screened.signal_at + ENTRY, complete_at=screened.signal_at + ENTRY + HOLD,
                               block_start=screened.signal_at.dt.to_period("M").dt.to_timestamp(), verdict="LONG",
                               strength_prior=screened.signal_strength / (1 + screened.signal_strength))
    eligible = {"volume_breakout": screened, "compressed_volume_breakout": screened.loc[screened.prior_compression.le(MAX_PRIOR_COMPRESSION)]}
    ranked = {key: rows.sort_values(["signal_at", "signal_strength", "ticker"], ascending=[True, False, True], kind="stable")
              .drop_duplicates("signal_at").set_index("signal_at", drop=False).rename_axis("clock_key") for key, rows in eligible.items()}
    return ranked, {"scanned_contracts": len(contracts), "before_ranking": {key: len(rows) for key, rows in eligible.items()}}


def forecasts(offers):
    trained = offers.loc[offers.complete_at.lt(EARLIER) & offers.proxy_net_pct.notna()].assign(
        won=lambda rows: rows.proxy_net_pct.gt(0.))
    for_scoring = offers.loc[offers.signal_at.ge(EARLIER)].copy()
    probability, fit = components.fit_component(trained, "strength_prior", "won", for_scoring)
    if not fit["fitted"]:
        raise ValueError("The monotone breakout score needs sufficient pre-2025 settled observations")
    scored = for_scoring.assign(probability=probability, forecast=probability, net_pct=for_scoring.proxy_net_pct)
    sorted_scores = scored.sort_values(["market_regime", "signal_strength"])
    if sorted_scores.groupby("market_regime").forecast.diff().lt(-1e-12).any():
        raise ValueError("A stronger breakout lowered the score within its regime")
    return scored, {"latest_proxy_exit_kst": trained.complete_at.max().isoformat(), **fit}


def freeze(scored):
    calibration = scored.loc[scored.complete_at.lt(HOLDOUT) & scored.net_pct.notna()]
    heldout = scored.loc[scored.signal_at.ge(HOLDOUT)]
    if calibration.empty or heldout.empty:
        raise ValueError("A breakout comparison needs the separate 2025 calibration and 2026 holdout")
    arms, notes = {}, {}
    for state, offered in heldout.groupby("market_regime"):
        history = calibration.loc[calibration.market_regime.eq(state)]
        if history.empty:
            continue
        evidence = native.choose(history, include_median_filter=False)
        notes[state] = {"calibration_clocks": len(history), **evidence}
        fixed = offered.loc[offered.forecast.ge(TARGET)].assign(probability=lambda rows: rows.forecast)
        diagnostic = native.apply(offered, evidence["closest"]) if evidence["closest"] else offered.iloc[:0]
        verified = native.apply(offered, evidence["rule"]) if evidence["rule"] else offered.iloc[:0]
        for label, subset in (("fixed_55", fixed), ("validated_on_2025_proxy", verified), ("exploratory_tail", diagnostic)):
            arms.setdefault(label, []).append(subset)
    return {key: pd.concat(parts) for key, parts in arms.items()}, {
        "calibration_last_proxy_exit_kst": calibration.complete_at.max().isoformat(), "by_regime": notes,
        "out_of_time_proxy_score_order": score_win_order(heldout.dropna(subset=["net_pct"]), "forecast", ("block_start", "market_regime"))}


def execute(arms, natives, existing, observed):
    combined = pd.concat(list(arms.values()))
    unique = combined.loc[~combined.index.duplicated()]
    if unique.empty:
        return {"offered": 0, "quoted": 0, "strategies": {}}
    paths, coverage = native.cash.archive.BRACKETS.minute_paths(unique)
    covered = unique.loc[unique.index.isin(paths)]
    prices = {key: (tape[0, 0], tape[-1, 3]) for key, (tape, _) in paths.items()}
    prices_frame = pd.DataFrame.from_dict(prices, orient="index", columns=["entry", "exit"]).reindex(covered.index)
    _, net = native.cash.entry_returns(covered.verdict, prices_frame.entry, prices_frame.exit)
    if net.isna().any():
        raise ValueError("The verified minute prices must align with the original signal clocks")
    print("Complete five-minute entry and four-hour exit paths", len(covered), "of", len(unique), flush=True)
    results = {}
    for name, offers in arms.items():
        matched = offers.loc[offers.index.isin(covered.index)]
        matched = matched.assign(net_pct=net.reindex(matched.index))
        booked = BOOK(matched)
        results[name] = {"offered": len(offers), "minute_quote_coverage": len(matched),
                         "price_costs": native.outcome(matched),
                         "same_clocks_native_long": observed_target(natives.reindex(booked.signal_at).long_return),
                         "same_clocks_original_best_long": observed_target(existing.reindex(booked.signal_at).long_return),
                         "new_instruments_vs_existing": int(booked.ticker.ne(existing.reindex(booked.signal_at).ticker.set_axis(booked.index)).sum())}
        if not booked.empty:
            funded = native.cash.audit(booked, prices, observed, archived=True)
            exact = funded.all_in_net_pct.notna() & funded.mark_open_estimates.eq(0)
            stats = native.outcome(funded.loc[exact].assign(net_pct=lambda rows: rows.all_in_net_pct))
            results[name]["with_actual_funding"] = stats
            results[name]["verified_funded_positions"] = int(exact.sum())
            results[name]["funding_errors"] = native.cash.receipts(funded.loc[~exact])
            results[name]["passed_independent_archive"] = (len(offers) == len(matched) and bool(exact.all())
                                                          and stats["passes_55_and_profit"])
    return {"offered": len(unique), "quoted": len(covered), "quote_coverage": coverage, "strategies": results}


def main(proposal_cache, expanded_cache):
    hashes, calendar, natives, existing = calendar_data(proposal_cache, expanded_cache)
    ranked, counts = scan(calendar)
    report = {}
    for name in CANDIDATE_TYPES:
        scored, fit = forecasts(ranked[name])
        arms, calibration = freeze(scored)
        print(name, "ranked", len(ranked[name]), "held-out arms", {arm: len(rows) for arm, rows in arms.items()}, flush=True)
        now = min(native.cash.recent.kst_now(), native.cash.recent.movement.exchange_clock())
        report[name] = {"ranked_source_clocks": len(ranked[name]), "earlier_proxy_fit": fit,
                        "frozen_2025_calibration": calibration, "exact_2026": execute(arms, natives, existing, now)}
    write_json(OUTPUT, {"references": hashes, **counts, "calendar_clocks": len(calendar), "round_trip_costs": {
        "fee_per_side": reclaim.ARCHIVE.FEE, "slippage_per_side": reclaim.ARCHIVE.SLIP},
                       "entry_delay_minutes": int(ENTRY / pd.Timedelta(minutes=1)), "hold_minutes": int(HOLD / pd.Timedelta(minutes=1)),
                       "resistance_hours": LOOKBACK, "minimum_volume_multiple": MIN_VOLUME_MULTIPLE,
                       "max_prior_six_hour_range_fraction": MAX_PRIOR_COMPRESSION, "results": report,
                       "protocol": ("Use only the last fully closed Binance hourly candle. Confirm the close exceeds the prior 24-hour "
                                    "high with 1.5 times prior typical hourly notional volume. The compressed variant requires "
                                    "the preceding six-hour range to be at most 55% of the previous 24-hour range. Rank every "
                                    "archived contract by increasing ATR-normalized breakout and volume before looking at "
                                    "entry prices. Fit on pre-2025 hourly price proxies and freeze regime rules from separate "
                                    "2025 proxy results. Verify 2026 on traded minutes at five minutes after the signal and "
                                    "the four-hour close, using the original notional costs and actual accrued funding. "
                                    "Compare to the original long candidates on the same booked slots.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    arguments = parser.parse_args()
    main(arguments.proposal_cache, arguments.expanded_cache)
