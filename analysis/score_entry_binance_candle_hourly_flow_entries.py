"""Test candidate selection from sustained Binance aggressor flow on completed hours."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_range_reclaim as replay
from score_entry_net_policy_audit import TARGET, observed_target
from simulation_review import write_json


ARCHIVE = replay.ARCHIVE
OUTPUT = ARCHIVE.ROOT / "results/score_entry_binance_candle_hourly_flow_entries.json"
START = pd.Timestamp("2024-01-01")
FLOW_HOURS = 4
AGREEING_HOURS = 3
KEYS = ["signal_at", "verdict"]
MODES = ("flow_strength", "price_strength")
SOURCE_COLUMNS = ["open", "high", "low", "close", "volume", "value", "taker_buy_value"]


def candidate_flow(bars, calendar):
    valid = (bars.close.gt(0.) & bars.open.gt(0.) & bars.volume.gt(0.) & bars.value.gt(0.)
             & bars.taker_buy_value.ge(0.) & bars.taker_buy_value.le(bars.value))
    clean = bars.where(valid)
    signed = 2 * clean.taker_buy_value - clean.value
    turnover = clean.value.rolling(FLOW_HOURS).sum()
    imbalance = signed.rolling(FLOW_HOURS).sum() / turnover
    last_sign = np.sign(signed)
    long_hours = last_sign.eq(1).rolling(FLOW_HOURS).sum()
    short_hours = last_sign.eq(-1).rolling(FLOW_HOURS).sum()
    close = np.log(clean.close)
    price_move = close - close.shift(FLOW_HOURS)
    prior_move = close.diff().abs().rolling(replay.ATR_HOURS).mean().shift(FLOW_HOURS)
    median_notional = clean.value.rolling(replay.LIQUIDITY_HOURS).median().shift(FLOW_HOURS)
    eligible = imbalance.notna() & median_notional.ge(replay.MIN_MEDIAN_HOURLY_NOTIONAL) & prior_move.gt(0.)
    long = last_sign.gt(0) & long_hours.ge(AGREEING_HOURS) & imbalance.gt(0.) & price_move.gt(0.)
    short = last_sign.lt(0) & short_hours.ge(AGREEING_HOURS) & imbalance.lt(0.) & price_move.lt(0.)
    signal = pd.DataFrame({"flow_strength": imbalance.abs(), "price_strength": price_move.abs() / (FLOW_HOURS * prior_move),
                           "verdict": np.where(long, "LONG", "SHORT")}).loc[eligible & (long | short)]
    signal = signal.loc[signal.index.intersection(calendar.index - replay.HOUR)]
    quotes = ARCHIVE.candle_readback(bars, signal.index)[["fill_price", "exit_price"]]
    result = signal.join(quotes, validate="one_to_one")
    result.index = result.index + replay.HOUR
    return result.join(calendar, validate="one_to_one").rename_axis("signal_at").reset_index()


def find_candidates(calendar):
    history = ARCHIVE.ROOT / "history_binance"
    mapping = json.loads((history / "_symbols.json").read_text(encoding="utf-8-sig"))
    tickers = sorted({item["coin"] for key, item in mapping.items() if key.endswith("USDT")})

    def scan(ticker):
        path = history / f"binance_{ticker}_1h.csv"
        if not path.is_file():
            return None
        rows = pd.read_csv(path, usecols=["ts_kst", *SOURCE_COLUMNS], parse_dates=["ts_kst"]).set_index("ts_kst")
        rows = rows.loc[~rows.index.duplicated(keep="last")].sort_index().asfreq("1h")
        return candidate_flow(rows, calendar).assign(ticker=ticker)

    groups = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(scan, tickers), start=1):
            if result is not None and not result.empty:
                groups.append(result)
            if i % 100 == 0:
                print("Hourly signed turnover sources checked", i, "of", len(tickers), flush=True)
    rows = pd.concat(groups, ignore_index=True)
    return rows.assign(timestamp=rows.signal_at, complete_at=rows.signal_at + replay.HOUR * 4,
                       block_start=rows.signal_at.dt.to_period("M").dt.start_time)


def price_candidates(candidates):
    indices = {mode: candidates.sort_values([*KEYS, mode, "ticker"], ascending=[True, True, False, True])
               .drop_duplicates(KEYS).index for mode in MODES}
    unique = candidates.loc[indices["flow_strength"].union(indices["price_strength"])]
    print("Flow and price ranking use", len(unique), "distinct candidates before pricing", flush=True)
    quotes, failures, receipt = replay.coverage.minute.load_quotes(unique)
    exact = replay.coverage.reprice(unique, quotes, replay.coverage.PRIMARY_DELAY)
    books = {mode: exact.loc[exact.index.intersection(index)].set_index(KEYS, drop=False) for mode, index in indices.items()}
    common = books["flow_strength"].index.intersection(books["price_strength"].index)
    if common.empty or any(not book.index.is_unique for book in books.values()):
        raise ValueError("The ranking comparison requires both instruments at unique common hours and sides")
    receipt.update({"distinct_before_pricing": len(unique), "distinct_priced": len(exact), "price_failures": len(failures),
                    "priced_by_ranking": {mode: len(book) for mode, book in books.items()}, "matched_hours_and_sides": len(common)})
    return {mode: book.loc[common].reset_index(drop=True) for mode, book in books.items()}, receipt


def main(proposal_cache, expanded_cache):
    calendar, benchmark, weekly, references = replay.verified_calendar(proposal_cache, expanded_cache)
    calendar = calendar.loc[calendar.index >= START]
    candidates = find_candidates(calendar)
    books, quote_receipt = price_candidates(candidates)
    flow, price = (books[mode] for mode in MODES)
    pd.testing.assert_frame_equal(flow[[*KEYS, "market_regime", "timestamp", "complete_at"]],
                                  price[[*KEYS, "market_regime", "timestamp", "complete_at"]])
    yearly_matched = {}
    for year, same in flow.groupby(flow.signal_at.dt.year):
        control = price.loc[same.index]
        delta = same.net_pct - control.net_pct
        yearly_matched[str(year)] = {"flow": observed_target(same.net_pct), "price": observed_target(control.net_pct),
                                    "different_instruments": int(same.ticker.ne(control.ticker).sum()),
                                    "net_delta_pct": float(delta.sum()),
                                    "omit_month_delta_pct": {month.isoformat(): float(delta.loc[same.block_start.ne(month)].sum())
                                                             for month in sorted(same.block_start.unique())}}
    variants = {}
    for mode, book in books.items():
        print("Ranking", mode, flush=True)
        scored, receipts = replay.walk_forward(book.assign(signal_strength=book[mode]))
        variants[mode] = {"monthly_calibration": receipts, "annual": replay.evaluate(scored, benchmark, weekly)}
    write_json(OUTPUT, {"references": references, "from_kst": START.isoformat(), "calendar_hours": len(calendar),
                        "candidate_events": len(candidates), "flow_hours": FLOW_HOURS, "agreeing_hours": AGREEING_HOURS,
                        "minimum_median_hourly_quote_usdt": replay.MIN_MEDIAN_HOURLY_NOTIONAL, "quote_coverage": quote_receipt,
                        "matched_ungated_by_year": yearly_matched, "rankings": variants, "win_floor": TARGET,
                        "entry_delay_minutes": replay.coverage.PRIMARY_DELAY, "hold_minutes": replay.coverage.minute.HOLD_MINUTES,
                        "fee_per_side": ARCHIVE.FEE, "slippage_per_side": ARCHIVE.SLIP,
                        "protocol": ("Generate new LONG and SHORT candidates when the most recent completed hour and at least three "
                                     "of four hours agree in aggressor side, and net aggressor turnover and the asset price move in "
                                     "that direction. Compare selecting the strongest signed turnover ratio or the strongest "
                                     "volatility-normalized price move from this same pool, keeping exactly the same hours and sides "
                                     "with complete minute prices in both arms. For each ranking fit increasing scores on earlier "
                                     "settled candidates by side with regime intercepts and assess 55% admissions, one-position books, "
                                     "and the original weekly comparator. Hourly taker turnover is available from the modern archive.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.expanded_cache)
