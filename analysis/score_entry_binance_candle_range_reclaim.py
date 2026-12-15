"""Compare new 12-hour range reentries on the verified Binance clock calendar."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_components as components
import score_entry_binance_candle_funding_downside as downside
import score_entry_binance_candle_funding_long_candidates as overlay
import score_entry_binance_candle_funding_overlap as overlap
import score_entry_binance_candle_long_minute_coverage as coverage
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


ARCHIVE = coverage.archive
OUTPUT = ARCHIVE.ROOT / "results/score_entry_binance_candle_range_reclaim.json"
RANGE_HOURS = 12
ATR_HOURS = 24
LIQUIDITY_HOURS = 24
MIN_MEDIAN_HOURLY_NOTIONAL = 500_000.
COLUMNS = ["open", "high", "low", "close", "volume"]
HOUR = pd.Timedelta(hours=1)


def candles(ticker, legacy, modern):
    parts = []
    if legacy.is_file():
        parts.append(pd.read_pickle(legacy)["frame"][COLUMNS])
    if modern.is_file():
        parts.append(pd.read_csv(modern, usecols=["ts_kst", *COLUMNS], parse_dates=["ts_kst"]).set_index("ts_kst"))
    if not parts:
        return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([]))
    rows = pd.concat(parts)
    return rows.loc[~rows.index.duplicated(keep="last")].sort_index().asfreq("1h")


def range_reentries(bars, calendar):
    valid = (bars.volume.gt(0.) & bars.low.gt(0.) & bars.low.le(bars[["open", "close"]].min(axis=1))
             & bars.high.ge(bars[["open", "close"]].max(axis=1)))
    clean = bars.where(valid)
    prior_close = clean.close.shift()
    true_range = pd.concat([clean.high - clean.low, (clean.high - prior_close).abs(),
                            (clean.low - prior_close).abs()], axis=1).max(axis=1).where(valid & prior_close.notna())
    atr = true_range.rolling(ATR_HOURS).mean().shift()
    support = clean.low.rolling(RANGE_HOURS).min().shift()
    resistance = clean.high.rolling(RANGE_HOURS).max().shift()
    median_notional = (clean.close * clean.volume).rolling(LIQUIDITY_HOURS).median().shift()
    eligible = valid & atr.gt(0.) & clean.open.between(support, resistance) & median_notional.ge(MIN_MEDIAN_HOURLY_NOTIONAL)
    in_range = clean.close.between(support, resistance, inclusive="neither")
    long = clean.low.lt(support)
    short = clean.high.gt(resistance)
    rebound = ((clean.close - support).where(long, resistance - clean.close) / atr).where(eligible & in_range & (long ^ short))
    selected = rebound.reindex(calendar.index - HOUR).dropna()
    outcomes = ARCHIVE.candle_readback(bars, selected.index)[["fill_price", "exit_price"]]
    result = outcomes.assign(verdict=np.where(long.reindex(selected.index), "LONG", "SHORT"), signal_strength=selected)
    result.index = result.index + HOUR
    result = result.join(calendar, how="left", validate="one_to_one").rename_axis("signal_at").reset_index()
    return result


def select_candidates(calendar):
    legacy = ARCHIVE.ARCHIVES[2023]
    modern = ARCHIVE.ROOT / "history_binance"
    mapping = json.loads((modern / "_symbols.json").read_text(encoding="utf-8-sig"))
    known = {rec["coin"] for key, rec in mapping.items() if key.endswith("USDT")}
    def one(ticker):
        bars = candles(ticker, legacy / f"{ticker}.pkl", modern / f"binance_{ticker}_1h.csv")
        return range_reentries(bars, calendar).assign(ticker=ticker) if not bars.empty else None

    groups = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(one, sorted(known)), start=1):
            if result is not None and not result.empty:
                groups.append(result)
            if i % 100 == 0:
                print("Closed-hour contract files checked", i, "of", len(known), flush=True)
    rows = pd.concat(groups, ignore_index=True)
    side_key = ["signal_at", "verdict"]
    best = rows.sort_values([*side_key, "signal_strength", "ticker"], ascending=[True, True, False, True])
    best = best.drop_duplicates(side_key).reset_index(drop=True)
    print("Range reentry candidates", len(best), "selected before checking fills", flush=True)
    return best.assign(timestamp=best.signal_at, complete_at=best.signal_at + HOUR * 4,
                       block_start=best.signal_at.dt.to_period("M").dt.start_time), len(rows)


def walk_forward(quoted):
    curve = quoted.signal_strength / (1 + quoted.signal_strength)
    ledger = quoted.assign(strength_prior=curve, won=quoted.net_pct.gt(0.))
    forecasts, receipts = [], []
    for month, rows in ledger.groupby("block_start", sort=True):
        history = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - components.LOOKBACK)]
        latest = history.complete_at.max()
        fits = {}
        for side, group in rows.groupby("verdict"):
            probability, fit = components.fit_component(history.loc[history.verdict.eq(side)], "strength_prior", "won", group)
            fits[side] = fit
            forecasts.append(group.assign(probability=probability if fit["fitted"] else 0.))
        receipts.append({"month_kst": month.isoformat(), "latest_settlement_kst": latest.isoformat() if pd.notna(latest) else None,
                         "by_side": fits})
    scored = pd.concat(forecasts)
    ordered = scored.sort_values(["block_start", "market_regime", "verdict", "signal_strength"])
    if ordered.groupby(["block_start", "market_regime", "verdict"]).probability.diff().lt(-1e-12).any():
        raise ValueError("A stronger range reentry lowered the score within its market and side")
    return scored, receipts


def verified_calendar(proposal_cache, expanded_cache):
    hashes, original, _, counts = overlap.references(proposal_cache)
    stored = []
    for year, before in sorted(original.items()):
        wider = overlap.cached_proposals(expanded_cache, year, hashes)
        if wider is None:
            raise ValueError(f"Missing verified calendar for {year}")
        overlap.verify_proposals(wider["proposals"], before, counts[str(year)], year)
        stored.append(wider["proposals"])
    baseline = pd.concat(stored)
    calendar = baseline[["signal_at", "market_regime"]].drop_duplicates().set_index("signal_at").sort_index()
    if not calendar.index.is_unique:
        raise ValueError("Each signal hour must have a single point-in-time regime")
    weekly_content = overlay.timing.OUTPUT.read_bytes()
    weekly = json.loads(weekly_content)
    if weekly["reference_sha256"] != hashes["funding_sha256"]:
        raise ValueError("The weekly benchmark must match the verified funding scores")
    benchmark = overlap.plan.blend.direction.action(pd.concat(original.values()))
    return calendar, benchmark, weekly, {**hashes, "weekly_sha256": sha256(weekly_content).hexdigest()}


def evaluate(scored, benchmark, weekly):
    results = {}
    for year, cohort in scored.groupby(scored.signal_at.dt.year):
        current = benchmark.loc[benchmark.signal_at.dt.year.eq(year) & benchmark.probability.ge(TARGET)]
        reference = weekly["results"][str(year)]
        incumbent = downside.weekly_choices(current, reference)
        if coverage.execution.report_sample(incumbent)["one_position"] != reference["policies"]["week_monday"]["one_position"]:
            raise ValueError(f"{year}: the published weekly control changed")
        admitted = cohort.loc[cohort.probability.ge(TARGET)]
        selected = overlap.rank.best(admitted, "probability")
        merged = overlay.add_open_clocks(incumbent, selected)
        raw = coverage.execution.report_sample(selected)
        before = overlap.rank.BOOK(incumbent)
        after = overlap.rank.BOOK(merged)
        months = sorted(set(before.block_start.unique()) | set(after.block_start.unique()))
        omissions = {month.isoformat(): float(after.loc[after.block_start.ne(month), "net_pct"].sum()
                                             - before.loc[before.block_start.ne(month), "net_pct"].sum()) for month in months}
        delta = float(after.net_pct.sum() - before.net_pct.sum())
        results[str(year)] = {"quoted": len(cohort), "eligible_at_55": len(admitted), "standalone": raw,
                              "incumbent": reference["policies"]["week_monday"]["one_position"],
                              "overlay_with_incumbent": coverage.execution.report_sample(merged)["one_position"],
                              "net_delta_pct": delta, "omit_month_net_delta_pct": omissions,
                              "passes_relative_holdout": bool(raw["holdout_55_profit_and_omissions"] and delta > 0.
                                                              and omissions and min(omissions.values()) > 0.),
                              "max_probability_pct_by_regime_and_side": {f"{state}/{side}": 100 * float(rows.probability.max())
                                                                          for (state, side), rows in cohort.groupby(["market_regime", "verdict"])},
                              "winning_score_order": score_win_order(cohort, "probability", ("block_start", "market_regime", "verdict"))}
        print(year, "quotes", len(cohort), "over 55", len(admitted), "booked", raw["one_position"]["n"],
              "net delta", round(delta, 2), flush=True)
    return results


def main(proposal_cache, expanded_cache):
    calendar, benchmark, weekly, hashes = verified_calendar(proposal_cache, expanded_cache)
    offers, before_ranking = select_candidates(calendar)
    quotes, failures, receipt = coverage.minute.load_quotes(offers)
    exact = coverage.reprice(offers, quotes, coverage.PRIMARY_DELAY)
    if exact.empty:
        raise ValueError("No range reentry had a complete tradable minute window")
    scored, calibration = walk_forward(exact)
    results = evaluate(scored, benchmark, weekly)
    write_json(OUTPUT, {"references": hashes,
                        "calendar_hours": len(calendar), "before_ranking": before_ranking, "ranked_before_pricing": len(offers),
                        "quote_coverage": {**receipt, "matched": len(exact), "price_failures": len(failures)},
                        "monthly_calibration": calibration, "annual": results, "range_hours": RANGE_HOURS,
                        "atr_hours": ATR_HOURS, "liquidity_hours": LIQUIDITY_HOURS,
                        "min_median_hourly_notional_usdt": MIN_MEDIAN_HOURLY_NOTIONAL, "win_floor": TARGET,
                        "entry_delay_minutes": coverage.PRIMARY_DELAY, "hold_minutes": coverage.minute.HOLD_MINUTES,
                        "fee_per_side": ARCHIVE.FEE, "slippage_per_side": ARCHIVE.SLIP,
                        "protocol": ("Screen a 12-hour support or resistance reentry using only closed candles, selecting the strongest "
                                     "ATR-normalized return inside the range at each verified hour and side before checking fill "
                                     "prices. Rank from historical USD-M archives and keep earlier-only market regimes. Calibrate a "
                                     "monotone strength score separately for LONG and SHORT, shrinking regime intercepts toward the "
                                     "side-level score, only on prior settled quotes. Compare 55% admissions at the exact five-minute "
                                     "entry and four-hour exit with the original weekly benchmark and a one-position overlay.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.expanded_cache)
