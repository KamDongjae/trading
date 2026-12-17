"""Test USD-M long entries after a contained lag behind Bitcoin and Ether."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_components as components
import score_entry_binance_candle_funding_market_transition as transition
import score_entry_binance_candle_native_long_walk as native
import score_entry_binance_candle_rotation_cost_audit as cost_audit
import score_entry_binance_candle_volume_breakout_long as breakout
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from simulation_review import write_json


ARCHIVE = breakout.reclaim.ARCHIVE
AUDIT = transition.AUDIT
OUTPUT = native.OUTPUT.with_stem("score_entry_binance_candle_leader_rotation_long")
HOUR, ENTRY, HOLD = breakout.HOUR, breakout.ENTRY, breakout.HOLD
FIRST_TEST = pd.Timestamp("2025-01-01")
LEADERS = ("BTC", "ETH")
RANKS = ("rebound_strength", "relative_momentum")
ATR_HOURS = 24
LAG_LIMIT_ATR = 1.5
MIN_EARLIER_OUTPERFORMANCE_ATR = .5


def clean_hours(bars):
    lower = bars[["open", "close"]].min(axis=1)
    upper = bars[["open", "close"]].max(axis=1)
    good = bars.volume.gt(0.) & bars.low.gt(0.) & bars.low.le(lower) & bars.high.ge(upper)
    return bars.where(good)


def returns(close):
    continuous = close.rolling(25).count().eq(25)
    recent = 100. * np.log(close / close.shift(4))
    earlier = 100. * np.log(close.shift(4) / close.shift(24))
    return recent.where(continuous), earlier.where(continuous)


def market_setup(calendar, leader_bars):
    leader_returns = [returns(clean_hours(leader_bars[symbol]).close) for symbol in LEADERS]
    moves = pd.concat([item[0] for item in leader_returns], axis=1)
    histories = pd.concat([item[1] for item in leader_returns], axis=1)
    at = calendar.index - HOUR
    market = pd.DataFrame({"latest_4h": moves.mean(axis=1, skipna=False), "previous_20h": histories.mean(axis=1, skipna=False),
                           "leaders_rising": moves.gt(0.).all(axis=1)}).reindex(at)
    return market.loc[market.leaders_rising.eq(True) & market.previous_20h.notna()]


def setup_features(bars, market):
    real = clean_hours(bars)
    previous = real.close.shift()
    ranges = pd.concat([real.high - real.low, (real.high - previous).abs(), (real.low - previous).abs()], axis=1)
    atr = (100. * ranges.max(axis=1).where(real.close.notna() & previous.notna()).rolling(ATR_HOURS).mean().shift()
           / previous)
    turnover = (real.close * real.volume).rolling(ATR_HOURS).median().shift()
    recent, earlier = returns(real.close)
    current = real.reindex(market.index)
    scale = atr.reindex(market.index).where(atr.reindex(market.index).gt(0.))
    relative = (recent.reindex(market.index) - market.latest_4h) / scale
    leadership = (earlier.reindex(market.index) - market.previous_20h) / scale
    pre_close = previous.reindex(market.index)
    bounce = (100. * np.log(current.close / pre_close) / scale)
    upper_half = current.close.ge((current.high + current.low) / 2)
    eligible = (turnover.reindex(market.index).ge(breakout.reclaim.MIN_MEDIAN_HOURLY_NOTIONAL)
                & earlier.reindex(market.index).gt(0.) & leadership.ge(MIN_EARLIER_OUTPERFORMANCE_ATR)
                & relative.between(-LAG_LIMIT_ATR, 0., inclusive="left") & bounce.gt(0.)
                & upper_half & current.close.gt(current.open))
    t = market.index[eligible]
    if t.empty:
        return pd.DataFrame()
    signal_at = t + HOUR
    whole_window = real.close.rolling(4).count().reindex(t + 4 * HOUR).eq(4).to_numpy()
    _, proxy = native.cash.entry_returns(pd.Series("LONG", index=signal_at),
                                         real.open.reindex(signal_at).to_numpy(),
                                         real.close.reindex(t + 4 * HOUR).to_numpy())
    capacity = cost_audit.prior_capacity(real.close).reindex(t)
    return pd.DataFrame({"signal_at": signal_at, "relative_momentum": relative.loc[t].to_numpy(),
                         "rebound_strength": (bounce.loc[t] + .25 * leadership.loc[t].clip(upper=3.)).to_numpy(),
                         "prior_atr_pct": scale.loc[t].to_numpy(), "latest_return_pct": recent.loc[t].to_numpy(),
                         "last_hour_signed_atr": bounce.loc[t].to_numpy(),
                         "notional_multiple": ((current.close * current.volume) / turnover.reindex(market.index)).loc[t].to_numpy(),
                         "proxy_net_pct": proxy.where(whole_window).to_numpy(),
                         **{field: capacity[field].to_numpy() for field in capacity}})


def scan_pool(calendar):
    legacy, modern = ARCHIVE.ARCHIVES[2023], ARCHIVE.ROOT / "history_binance"
    mapping = json.loads((modern / "_symbols.json").read_text(encoding="utf-8-sig"))
    contracts = {meta["coin"]: symbol for symbol, meta in mapping.items() if symbol.endswith("USDT")}

    def hourly(ticker):
        return breakout.reclaim.candles(ticker, legacy / f"{ticker}.pkl", modern / f"binance_{ticker}_1h.csv")

    market = market_setup(calendar, {symbol: hourly(symbol) for symbol in LEADERS})
    tickers = sorted(set(contracts) - set(LEADERS))

    def each(ticker):
        return setup_features(hourly(ticker), market).assign(ticker=ticker, contract=contracts[ticker])

    parts = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, rows in enumerate(pool.map(each, tickers), 1):
            if not rows.empty:
                parts.append(rows)
            if n % 100 == 0:
                print("Rotation candidates checked on", n, "of", len(tickers), "contracts", flush=True)
    pool_rows = pd.concat(parts, ignore_index=True).merge(calendar, left_on="signal_at", right_index=True, validate="many_to_one")
    pool_rows = pool_rows.assign(timestamp=pool_rows.signal_at + ENTRY, complete_at=pool_rows.signal_at + ENTRY + HOLD,
                                 block_start=pool_rows.signal_at.dt.to_period("M").dt.to_timestamp(), verdict="LONG")
    return pool_rows, {"scanned_contracts": len(tickers), "leader_context_clocks": len(market),
                       "matching_contract_offers": len(pool_rows), "eligible_signal_clocks": pool_rows.signal_at.nunique()}


def rank_pool(pool_rows):
    ranks = {}
    for label in RANKS:
        chosen = pool_rows.sort_values(["signal_at", label, "ticker"], ascending=[True, False, True], kind="stable")
        ranks[label] = chosen.drop_duplicates("signal_at").set_index("signal_at", drop=False).rename_axis("clock_key")
    return ranks


def scan(calendar):
    pool, coverage = scan_pool(calendar)
    return rank_pool(pool), coverage


def historical_scores(rows, rank):
    train = rows.loc[rows.complete_at.lt(FIRST_TEST) & rows.proxy_net_pct.notna()].copy()
    test = rows.loc[rows.signal_at.ge(FIRST_TEST)].copy()
    train["won"] = train.proxy_net_pct.gt(0.)
    # Scale monotonically before the calibration component; this has no fitted time-dependent inputs.
    for frame in (train, test):
        frame["prior"] = .5 + .5 * np.tanh(frame[rank])
    probabilities, fit = components.fit_component(train, "prior", "won", test)
    if not fit["fitted"]:
        raise ValueError(f"The pre-2025 archive could not establish the fixed score for {rank}")
    test = test.assign(probability=probabilities, forecast=probabilities)
    if (test.sort_values(rank).groupby("market_regime").probability.diff() < -1e-12).any():
        raise ValueError("A stronger price signal must not reduce a probability at the same fixed context")
    return test, {"latest_proxy_exit_kst": train.complete_at.max().isoformat(), **fit}


def fixed_clock_sample(scored):
    clocks = scored[RANKS[0]][["signal_at", "timestamp", "complete_at", "market_regime", "probability", "ticker"]]
    if not all(frame.index.equals(clocks.index) for frame in scored.values()):
        raise ValueError("Both ranking methods must start with the identical calendar")
    # Predefine a reproducible time-stratified quote sample before looking at future prices.
    earliest = clocks.sort_index()
    earliest = earliest.loc[~earliest.signal_at.dt.normalize().duplicated()]
    return native.BOOK(earliest).signal_at


def funded_receipts(priced, prices, observed, cache=None):
    fields = list(native.cash.CASH_FIELDS)
    identity = None
    saved = pd.DataFrame(columns=fields, index=priced.iloc[:0].index)
    if cache is not None:
        endpoints = pd.DataFrame.from_dict(prices, orient="index", columns=["entry", "exit"]).reindex(priced.index)
        material = priced[["signal_at", "contract", "verdict", "timestamp", "complete_at", "net_pct"]].join(endpoints)
        identity = sha256(material.to_json(orient="split", date_format="iso", double_precision=15).encode()).hexdigest()
        if cache.is_file():
            registered = json.loads(cache.read_bytes())
            if registered["price_sha256"] == identity:
                saved = pd.DataFrame(registered["receipts"], columns=[*AUDIT.ACTION, *fields])
                saved["signal_at"] = pd.to_datetime(saved.signal_at, format="ISO8601")
                saved = AUDIT.action_index(saved)
                if not saved.index.isin(priced.index).all() or not saved.mark_open_estimates.eq(0).all():
                    raise ValueError("Stored funding receipts must be exact and belong to the verified traded prices")
    needed = priced.loc[~priced.index.isin(saved.index)]
    received = native.cash.audit(needed, prices, observed, archived=True)[fields] if len(needed) else saved.iloc[:0]
    evidence = pd.concat([data for data in (saved, received) if len(data)]).reindex(priced.index) if len(priced) else saved
    if cache is not None and len(received):
        verified = evidence.loc[evidence.mark_open_estimates.eq(0) & evidence.all_in_net_pct.notna(), fields].copy()
        verified = verified.rename_axis(AUDIT.ACTION).reset_index()
        verified["signal_at"] = verified.signal_at.map(pd.Timestamp.isoformat)
        verified = verified.astype(object)
        write_json(cache, {"price_sha256": identity, "receipts": verified.where(verified.notna(), None).to_dict("records")})
    combined = priced.join(evidence, validate="one_to_one")
    known = combined.loc[combined.all_in_net_pct.notna()]
    if not np.allclose(known.net_pct + known.funding_pct, known.all_in_net_pct, rtol=0., atol=1e-10):
        raise ValueError("Funding receipts do not reconcile with the verified entry and exit prices")
    return combined


def settle(scored, clocks, observed, *, cache=None, symbol_map=None):
    frames = [frame.loc[frame.signal_at.isin(clocks)] for frame in scored.values()]
    union = pd.concat(frames).drop_duplicates(["signal_at", "contract", "verdict"])
    union = union.set_index(AUDIT.ACTION, drop=False).rename_axis(["clock_key", "contract_key", "side_key"]).sort_index()
    paths, quotes = native.cash.archive.BRACKETS.minute_paths(union, observed=observed, symbol_map=symbol_map)
    available = union.loc[union.index.isin(paths)]
    prices = {key: (path[0, 0], path[-1, 3]) for key, (path, _) in paths.items()}
    prices_frame = pd.DataFrame.from_dict(prices, orient="index", columns=["entry", "exit"]).reindex(available.index)
    gross, net = native.cash.entry_returns(available.verdict, prices_frame.entry, prices_frame.exit)
    _, short = native.cash.entry_returns(pd.Series("SHORT", index=available.index), prices_frame.entry, prices_frame.exit)
    funded = funded_receipts(available.assign(net_pct=net), prices, observed, cache)
    exact = funded.mark_open_estimates.eq(0) & funded.all_in_net_pct.notna()
    short_funding = -funded.funding_pct * (1. + ARCHIVE.SLIP) / (1. - ARCHIVE.SLIP)
    outcomes = pd.DataFrame({"gross_long_pct": gross, "long_price_net_pct": net, "short_price_net_pct": short,
                             "long_funding_pct": funded.funding_pct, "net_pct": funded.all_in_net_pct,
                             "short_net_pct": short + short_funding}).where(exact, axis=0)
    # Keep all offered clocks and mark unavailable evidence instead of substituting a later candidate.
    books = {}
    for label, frame in zip(scored, frames, strict=True):
        keyed = pd.MultiIndex.from_frame(frame[AUDIT.ACTION])
        books[label] = frame.join(outcomes.reindex(keyed).set_axis(frame.index), validate="one_to_one")
    return books, {"planned_distinct_actions": len(union), "minute_paths": len(available), "exact_funding": int(exact.sum()),
                   "minute_quotes": quotes, "funding_errors": native.cash.receipts(funded.loc[~exact])}


def exact_monthly(rows):
    accepted, audit = [], []
    for month, offers in rows.loc[rows.signal_at.ge(breakout.HOLDOUT)].groupby("block_start", sort=True):
        prior = AUDIT.recent(rows, month).loc[lambda history: history.net_pct.notna()]
        details = {}
        for state, batch in offers.groupby("market_regime"):
            regime = prior.loc[prior.market_regime.eq(state)]
            learned = native.choose(regime, include_median_filter=False) if len(regime) >= MIN_CALIBRATION else {"rule": None}
            rule = learned["rule"]
            picked = native.apply(batch, rule) if rule is not None else batch.iloc[:0]
            details[state] = {"prior_exact_trades": len(regime), "rule": rule, "accepted": len(picked)}
            accepted.append(picked)
        audit.append({"month_kst": month.isoformat(), "latest_prior_exit_kst": prior.complete_at.max().isoformat() if len(prior) else None,
                      "contexts": details})
    return (pd.concat(accepted) if accepted else rows.iloc[:0]), audit


def compare(books):
    clock_sets = [frame.index[frame.net_pct.notna()] for frame in books.values()]
    matched = clock_sets[0].intersection(clock_sets[1])
    years = {}
    for year in sorted(set(next(iter(books.values())).signal_at.dt.year)):
        result = {}
        for label, rows in books.items():
            tested = rows.loc[rows.signal_at.dt.year.eq(year)]
            common = tested.loc[tested.index.isin(matched)]
            above = tested.loc[tested.probability.ge(TARGET)]
            result[label] = {"all_scheduled": AUDIT.quality(tested), "same_exact_clocks": AUDIT.quality(common),
                             "score_above_55": AUDIT.quality(above), "score_order": score_win_order(common, "probability", ("block_start", "market_regime")),
                             "by_regime": {state: AUDIT.quality(group) for state, group in common.groupby("market_regime")}}
        left, right = [books[label].loc[matched].loc[lambda frame: frame.signal_at.dt.year.eq(year)] for label in RANKS]
        delta = left.net_pct - right.net_pct
        result["paired_rank_comparison"] = {"common_clocks": len(delta), "instruments_changed": int(left.contract.ne(right.contract).sum()),
                                            "net_delta_pct": float(delta.sum()),
                                            "omit_each_month_net_delta_pct": {month.isoformat(): float(delta.loc[left.block_start.ne(month)].sum())
                                                                             for month in sorted(left.block_start.unique())}}
        years[str(year)] = result
    for label, rows in books.items():
        selected, receipts = exact_monthly(rows)
        years[str(breakout.HOLDOUT.year)][label]["adaptive_2026"] = {"selected": AUDIT.quality(selected),
                                                                     "monthly_training_receipts": receipts}
    return years


def main(args):
    references, calendar, _, _ = breakout.calendar_data(args.proposal_cache, args.expanded_cache)
    ranked, scan_summary = scan(calendar)
    forecast = {label: historical_scores(frame, label) for label, frame in ranked.items()}
    scored = {label: result[0] for label, result in forecast.items()}
    clocks = fixed_clock_sample(scored)
    print("Sealed quote sample", clocks.dt.year.value_counts().sort_index().to_dict(), flush=True)
    observed = min(native.cash.recent.kst_now(), native.cash.recent.movement.exchange_clock())
    books, verification = settle(scored, clocks, observed, cache=args.funding_receipts)
    annual = compare(books)
    print("Funded long outcomes", {year: {label: result[label]["same_exact_clocks"]["verified"] for label in RANKS}
                                   for year, result in annual.items()}, flush=True)
    write_json(OUTPUT, {"references": references, "scan": scan_summary, "fee_per_side": ARCHIVE.FEE, "slippage_per_side": ARCHIVE.SLIP,
                        "entry_delay_minutes": 5, "hold_minutes": 240, "completed_funding_as_of_kst": observed.isoformat(),
                        "planned_clock_sha256": sha256(clocks.to_json(date_format="iso").encode()).hexdigest(),
                        "frozen_score_fits": {label: result[1] for label, result in forecast.items()}, "verification": verification, "annual": annual,
                        "price_cost_and_funding_audit": cost_audit.review(books),
                        "protocol": ("Require both BTC and ETH to rise over the last four completed hours. Select liquid contracts "
                                     "whose earlier 20-hour advance beat that benchmark, recently lagged within 1.5 ATR, and rebounded "
                                     "on the last closed hour. Compare stronger rebounds with the least recent relative lag on the "
                                     "identical days. Fix one clock per KST day before execution and use the first non-overlapping "
                                     "opportunity. Freeze each directional score on earlier hourly proxies and compare 2025 and 2026 "
                                     "on exact traded-minute closes and separately verified funding. Train 2026 regime thresholds "
                                     "only on previously verified settlements.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--funding-receipts", type=Path)
    main(parser.parse_args())
