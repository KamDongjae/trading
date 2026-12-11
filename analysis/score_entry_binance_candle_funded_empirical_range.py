"""Test cost-covering movement and direction across all archived USD-M candidate contracts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

import score_entry_binance_candle_funded_compression_breakout as breakout
import score_entry_binance_candle_funded_short_trigger_transfer as short_trigger
import score_entry_binance_candle_rotation_probability as model
from score_entry_context import entry_returns
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, HOLDOUT, ROTATION, BREADTH = breakout.AUDIT, breakout.HOLDOUT, breakout.ROTATION, breakout.BREADTH
OUT = breakout.OUT.with_stem("score_entry_binance_candle_funded_empirical_range")
BEFORE = pd.Timestamp("2025-01-01")
HOUR = BREADTH.HOUR
HISTORY_WINDOWS = 42
MIN_HISTORY = 36
MIN_QUOTE = 500_000.
CAP_PER_STRATUM = 9
TOP_CONTRACTS = 3


def bars(path):
    keys = ["ts_kst", "open", "high", "low", "close", "volume", "value", "taker_buy_value"]
    rows = pd.read_csv(path, usecols=keys, parse_dates=["ts_kst"]).set_index("ts_kst").sort_index()
    rows = rows.loc[~rows.index.duplicated(keep="last")].asfreq("h")
    valid = (rows.volume.gt(0.) & rows.low.gt(0.) & rows.low.le(rows[["open", "close"]].min(axis=1))
             & rows.high.ge(rows[["open", "close"]].max(axis=1)))
    return rows.where(valid)


def cost_covering_windows(rows):
    paid = rows.close.rolling(4).count().eq(4)
    fill = rows.open.shift(3).where(paid)
    _, long = entry_returns(pd.Series("LONG", index=rows.index), fill, rows.close)
    _, short = entry_returns(pd.Series("SHORT", index=rows.index), fill, rows.close)
    won = (long.gt(0.) | short.gt(0.)).astype(float).where(long.notna() & short.notna())
    return paid, won


def directional_context(rows, market_move):
    move = 100. * np.log(rows.close).diff(4).where(rows.close.rolling(5).count().eq(5))
    median_move = move.abs().groupby(move.index.hour % 4).transform(
        lambda phase: phase.shift().rolling(HISTORY_WINDOWS, min_periods=MIN_HISTORY).median())
    quote = rows.value.where(rows.value.gt(0.) & rows.taker_buy_value.between(0., rows.value))
    normal_quote = quote.rolling(24).median().shift()
    turnover_flow = (2. * rows.taker_buy_value.where(quote.notna()) - quote).rolling(4).sum() / quote.rolling(4).sum()
    relative_move = (move - market_move.reindex(rows.index)) / median_move.clip(lower=.5)
    directional_strength = .65 * relative_move.clip(-4., 4.) + 1.5 * turnover_flow
    return directional_strength, normal_quote


def features(rows, market_move, *, windows=None):
    paid, won = cost_covering_windows(rows) if windows is None else windows
    historical = won.groupby(won.index.hour % 4).transform(
        lambda phase: (phase.rolling(HISTORY_WINDOWS, min_periods=MIN_HISTORY).sum() + .5)
        / (phase.rolling(HISTORY_WINDOWS, min_periods=MIN_HISTORY).count() + 1.))
    directional_strength, normal_quote = directional_context(rows, market_move)
    allowed = historical.ge(TARGET) & normal_quote.ge(MIN_QUOTE) & directional_strength.notna()
    forward_contiguous = paid.shift(-4, fill_value=False)
    return pd.DataFrame({"movement_prior": historical, "direction_prior": expit(directional_strength),
                         "directional_strength": directional_strength, "typical_hourly_quote": normal_quote,
                         "proxy_open": rows.open.shift(-1).where(forward_contiguous),
                         "proxy_close": rows.close.shift(-4).where(forward_contiguous)}, index=rows.index).loc[allowed]


def candidates(*, signal_features=features, rank_by=("movement_prior", "typical_hourly_quote"), alternative_rank_by=()):
    path = ROTATION.ARCHIVE.ROOT / "history_binance"
    symbols = json.loads((path / "_symbols.json").read_text(encoding="utf-8-sig"))
    state_bars = [BREADTH.hourly(ticker, path) for ticker in BREADTH.UNIVERSE]
    market = pd.concat([frame.assign(price_matches=frame.close.notna() & frame.atr_pct.notna()).rename_axis("ts").reset_index()
                        for frame in state_bars], ignore_index=True)
    regimes = ROTATION.ARCHIVE.market_states(market).market_regime
    bitcoin = bars(path / "binance_BTC_1h.csv").close
    bitcoin_move = 100. * np.log(bitcoin).diff(4).where(bitcoin.rolling(5).count().eq(5))

    def scan(contract, ticker):
        file = path / f"binance_{ticker}_1h.csv"
        if not file.is_file():
            return None
        scored = signal_features(bars(file), bitcoin_move).join(regimes)
        scored = scored.loc[scored.market_regime.isin(HOLDOUT.STATES)]
        return scored.assign(signal_at=scored.index + HOUR, contract=contract, ticker=ticker)

    def top(frame, fields):
        ordered = frame.sort_values(["signal_at", *fields, "ticker"],
                                    ascending=[True, *([False] * len(fields)), True])
        return ordered.loc[ordered.groupby("signal_at").cumcount().lt(TOP_CONTRACTS)]

    def rank(frame):
        primary = top(frame, rank_by)
        if not alternative_rank_by:
            return primary
        return pd.concat([primary, top(frame, alternative_rank_by)]).drop_duplicates(["signal_at", "contract"])

    pending, ranked, scanned = [], pd.DataFrame(), 0
    for contract, row in sorted(symbols.items()):
        if not contract.endswith("USDT"):
            continue
        offers = scan(contract, row["coin"])
        if offers is None:
            continue
        pending.append(offers)
        scanned += 1
        if len(pending) == 40:
            ranked = rank(pd.concat([ranked, *pending], ignore_index=True))
            pending.clear()
            print("Hourly contracts scanned", scanned, flush=True)
    ranked = rank(pd.concat([ranked, *pending], ignore_index=True)).reset_index(drop=True)
    _, long = entry_returns(pd.Series("LONG", index=ranked.index), ranked.proxy_open, ranked.proxy_close)
    _, short = entry_returns(pd.Series("SHORT", index=ranked.index), ranked.proxy_open, ranked.proxy_close)
    return ranked.assign(timestamp=ranked.signal_at + ROTATION.ENTRY, complete_at=ranked.signal_at + ROTATION.ENTRY + ROTATION.HOLD,
                         block_start=ranked.signal_at.dt.to_period("M").dt.start_time, proxy_long=long, proxy_short=short), scanned


def forecast(rows):
    historical = rows.loc[(rows.complete_at + AUDIT.SETTLEMENT_LAG).lt(BEFORE)].dropna(subset=["proxy_long", "proxy_short"])
    historical = historical.assign(moved=historical.proxy_long.gt(0.) | historical.proxy_short.gt(0.), long_won=historical.proxy_long.gt(0.))
    future = rows.loc[rows.signal_at.ge(BEFORE)]
    earlier = {"moved": historical, "long_won": historical.loc[historical.moved]}
    receipts, estimates = {}, {}
    for head in earlier:
        params, receipts[head] = model.fit(earlier[head], head, context=False)
        estimates[head] = pd.Series(expit(model.design(future, head, False).to_numpy() @ params), index=future.index)
        if receipts[head]["fit"] == "prior_no_calibration":
            raise ValueError("Not enough earlier hourly outcomes to fit movement and direction")
    return future.assign(**model.combine(estimates["moved"], estimates["long_won"])), receipts


def select(rows, used, observed):
    picks, coverage = [], {}
    strongest = rows.assign(probability=rows[["p_long", "p_short"]].max(axis=1))
    strongest = strongest.sort_values(["signal_at", "probability", "ticker"], ascending=[True, False, True]).drop_duplicates("signal_at")
    for year in (2025, 2026):
        annual = strongest.loc[strongest.signal_at.dt.year.eq(year) & strongest.complete_at.lt(observed)]
        for name, pool in (("55_or_above", annual.loc[annual.probability.ge(TARGET)]),
                           ("below_55", annual.loc[annual.probability.lt(TARGET)])):
            times, summary = HOLDOUT.sample_clocks(pool, used, per_state=CAP_PER_STRATUM, salt=f"empirical-range-v1/{name}")
            chosen = pool.loc[pool.signal_at.isin(times)]
            picks.append(chosen.assign(score_stratum=name))
            used = pd.concat([used, chosen[["timestamp", "complete_at"]]], ignore_index=True)
            coverage[f"{year}/{name}"] = summary
    return pd.concat(picks).sort_values("signal_at"), coverage


def report(book):
    if book.empty:
        return {"scheduled": 0, "exact": 0, "both_sides_lose": 0, "model_55": HOLDOUT.costs.robust(book)}
    verified = book.dropna(subset=["net_pct", "short_net_pct"])
    long = book.p_long.ge(book.p_short)
    selected = book.assign(net_pct=book.net_pct.where(long, book.short_net_pct), verdict=np.where(long, "LONG", "SHORT"))
    return {"scheduled": len(book), "exact": len(verified),
            "both_sides_lose": int((verified.net_pct.le(0.) & verified.short_net_pct.le(0.)).sum()),
            "model_all": HOLDOUT.costs.robust(selected), "model_55": HOLDOUT.costs.robust(selected.loc[selected.probability.ge(TARGET)]),
            "score_order": score_win_order(selected, "probability", ("block_start", "market_regime", "verdict")),
            "same_contract_always_long": HOLDOUT.costs.robust(book),
            "same_contract_always_short": HOLDOUT.costs.robust(book.assign(net_pct=book.short_net_pct, verdict="SHORT")),
            "same_selected_longs": HOLDOUT.costs.robust(selected.loc[selected.verdict.eq("LONG")]),
            "same_selected_shorts": HOLDOUT.costs.robust(selected.loc[selected.verdict.eq("SHORT")])}


def prior_windows(args, ledger, refs, *additional_reports):
    used, sources = breakout.flow.exclusions(ledger, refs, args)
    for path in (breakout.flow.OUT, breakout.OUT, *additional_reports):
        report_data = json.loads(path.read_bytes())
        if report_data["references"] != refs:
            raise ValueError("Earlier independently quoted windows do not match the current price and funding archive")
        entries = pd.to_datetime(report_data["sampled_clocks_kst"]) + ROTATION.ENTRY
        used = pd.concat([used, pd.DataFrame({"timestamp": entries, "complete_at": entries + ROTATION.HOLD})], ignore_index=True)
        sources[path.stem.removeprefix("score_entry_binance_candle_")] = len(entries)
    if args.short_trigger_receipts is not None:
        prior_study = json.loads(short_trigger.OUT.read_bytes())
        prior_funding = json.loads(args.short_trigger_receipts.read_bytes())["receipts"]
        if prior_study["references"] != refs or len(prior_funding) != prior_study["settlement"]["exact_funding"]:
            raise ValueError("The short-trigger exclusions must reproduce the exact earlier settlement count")
        entries = pd.to_datetime([entry["signal_at"] for entry in prior_funding]) + ROTATION.ENTRY
        used = pd.concat([used, pd.DataFrame({"timestamp": entries, "complete_at": entries + ROTATION.HOLD})], ignore_index=True)
        sources["short_trigger_transfer"] = len(entries)
    return used.drop_duplicates(), sources


def main(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    used, sources = prior_windows(args, ledger, refs)
    rows, scanned = candidates()
    rated, receipts = forecast(rows)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    selected, coverage = select(rated, used, observed)
    quoted = selected.assign(verdict="LONG").set_index("signal_at", drop=False).rename_axis("clock_key")
    books, exact = ROTATION.settle({"empirical_range": quoted}, selected.signal_at, observed, cache=args.receipts)
    book = books["empirical_range"]
    sections = {"all": report(book), "annual": {str(year): report(rows) for year, rows in book.groupby(book.signal_at.dt.year)},
                "regimes": {state: report(rows) for state, rows in book.groupby("market_regime")},
                "strata": {name: report(rows) for name, rows in book.groupby("score_stratum")}}
    fields = ["signal_at", "contract", "market_regime", "score_stratum", "p_long", "p_short", "net_pct", "short_net_pct"]
    intervals = book[fields].assign(signal_at=book.signal_at.map(pd.Timestamp.isoformat)).astype(object)
    write_json(OUT, {"references": refs, "scanned_contracts": scanned, "prior_windows_excluded": sources,
                     "observed_at_kst": observed.isoformat(), "selection_coverage": coverage,
                     "sampled_clocks_kst": selected.signal_at.map(pd.Timestamp.isoformat).tolist(),
                     "matched_quotes": intervals.where(intervals.notna(), None).to_dict("records"),
                     "pre_2025_fits": receipts, "verified_prices_and_funding": exact, "results": sections,
                     "win_floor": TARGET, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "entry_delay_minutes": 5, "hold_minutes": 240,
                     "protocol": ("Estimate cost-covering movement from the preceding 42 completed nonoverlapping four-hour "
                                  "price windows per clock phase. Require prior quote liquidity and keep the top three contracts "
                                  "by this empirical movement prior. Use BTC-relative movement and signed turnover for direction. "
                                  "Freeze both model heads before 2025, rank possible contracts before verification, and sample "
                                  "above-55 and below-55 forecasts separately without overlapping earlier quoted clocks.")})
    print("Market-wide empirical movement exact positions", exact["exact_funding"], "of", len(book), flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--short-trigger-receipts", type=Path)
    main(parser.parse_args())
