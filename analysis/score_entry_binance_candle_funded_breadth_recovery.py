"""Test new LONG clocks after a broad recovery in a rising Binance USD-M market."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_balanced_holdout as holdout
import score_entry_binance_candle_funding_components as components
import score_entry_binance_candle_leader_rotation_long as rotation
from score_entry_context import entry_returns
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT = holdout.audit
OUT = holdout.OUT.with_stem("score_entry_binance_candle_funded_breadth_recovery")
UNIVERSE = "BTC ETH SOL XRP ADA DOGE BNB LINK DOT AVAX LTC BCH ETC UNI ATOM NEAR AAVE FIL TRX XLM SUI ARB OP".split()
ARMS = ("breadth_recovery", "sustained_breadth")
MAX_PAIRS = {"up": 36, "surge": 20}
HOUR = pd.Timedelta(hours=1)


def hourly(ticker, path):
    return hourly_features(rotation.breakout.reclaim.candles(ticker, path / "unused", path / f"binance_{ticker}_1h.csv"))


def hourly_features(bars):
    clean = rotation.clean_hours(bars)
    close = clean.close
    elapsed = close.rolling(25).count().eq(25)
    ema = [close.ewm(span=n, adjust=False, min_periods=n).mean() for n in (20, 60, 120)]
    before = close.shift()
    ranges = pd.concat([clean.high - clean.low, (clean.high - before).abs(), (clean.low - before).abs()], axis=1)
    atr = 100. * ranges.max(axis=1).where(close.notna() & before.notna()).rolling(24).mean().shift() / before
    return pd.DataFrame({"close": close, "bull": close.gt(ema[0]) & ema[0].gt(ema[1]) & ema[1].gt(ema[2]),
                         "bear": close.lt(ema[0]) & ema[0].lt(ema[1]) & ema[1].lt(ema[2]), "atr_pct": atr,
                         "move1": 100. * close.pct_change(fill_method=None), "r4": 100. * close.pct_change(4, fill_method=None),
                         "r24": (100. * close.pct_change(24, fill_method=None)).where(elapsed),
                         "liquidity": (close * clean.volume).rolling(24).median().shift(),
                         "proxy_open": clean.open.shift(-1), "proxy_close": close.shift(-4).where(close.rolling(4).count().shift(-4).eq(4))})


def breadth_gates(context):
    breadth = context.breadth
    trough = breadth.shift().rolling(6).min()
    trend = context.leaders_rising & context.market_regime.isin(MAX_PAIRS) & breadth.ge(.65)
    return {"breadth_recovery": trend & breadth.shift().lt(.65) & trough.le(.45),
            "sustained_breadth": trend & trough.ge(.55)}


def calendar(*, gate_builder=breadth_gates, require_trend=True, side="LONG"):
    sign = {"LONG": 1., "SHORT": -1.}[side]
    path = rotation.ARCHIVE.ROOT / "history_binance"
    symbols = json.loads((path / "_symbols.json").read_text(encoding="utf-8-sig"))
    contracts = {record["coin"]: symbol for symbol, record in symbols.items() if symbol.endswith("USDT")}
    tapes = {ticker: hourly(ticker, path) for ticker in UNIVERSE}
    market_rows = pd.concat([bars.rename_axis("ts").reset_index().assign(price_matches=bars.close.notna().to_numpy() &
                             bars.atr_pct.notna().to_numpy()) for bars in tapes.values()], ignore_index=True)
    market = rotation.ARCHIVE.market_states(market_rows)
    drift = pd.concat([bars.r4 for bars in tapes.values()], axis=1)
    breadth = drift.gt(0.).sum(axis=1) / drift.count(axis=1)
    breadth = breadth.where(drift.count(axis=1).ge(18))
    leaders = pd.concat([tapes[ticker].r24 for ticker in ("BTC", "ETH")], axis=1)
    context = market.join(breadth.rename("breadth")).assign(leaders_rising=leaders.gt(0.).all(axis=1),
                                                            leader_return=leaders.mean(axis=1, skipna=False))
    gates = gate_builder(context)
    offers = []
    for ticker, raw in tapes.items():
        if ticker in ("BTC", "ETH"):
            continue
        frame = raw.join(context[["market_regime", "leader_return", "breadth", "median1", "market_r4"]])
        strength = sign * (.6 * (frame.r24 - frame.leader_return) + .4 * frame.r4) / frame.atr_pct
        eligible = (sign * frame.r4).gt(0.) & frame.atr_pct.gt(0.) & frame.liquidity.ge(500_000.) & strength.gt(0.)
        if require_trend:
            eligible &= frame.bull if side == "LONG" else frame.bear
        for name, gate in gates.items():
            active = frame.loc[eligible & gate.reindex(frame.index, fill_value=False)].copy()
            offers.append(active.assign(arm=name, ticker=ticker, contract=contracts[ticker], signal_at=active.index + HOUR,
                                        strength=strength.reindex(active.index), verdict=side))
    rows = pd.concat(offers, ignore_index=True)
    chosen = rows.sort_values(["signal_at", "strength", "ticker"], ascending=[True, False, True], kind="stable").drop_duplicates("signal_at")
    _, proxy_net = entry_returns(chosen.verdict, chosen.proxy_open, chosen.proxy_close)
    _, proxy_short = entry_returns(pd.Series("SHORT", index=chosen.index), chosen.proxy_open, chosen.proxy_close)
    chosen = chosen.assign(timestamp=chosen.signal_at + rotation.ENTRY, complete_at=chosen.signal_at + rotation.ENTRY + rotation.HOLD,
                           block_start=chosen.signal_at.dt.to_period("M").dt.start_time, proxy_net=proxy_net, proxy_short_net=proxy_short,
                           prior=.5 + .5 * np.tanh(chosen.strength / 4.)).reset_index(drop=True)
    return chosen, {name: int(gate.sum()) for name, gate in gates.items()}


def matched_clocks(rows, excluded, *, arms=ARMS, limits=MAX_PAIRS, salt="long-breadth-v1"):
    ready = holdout.without_overlap(rows, excluded)
    controls = ready.loc[ready.arm.eq(arms[1])]
    recovery = ready.loc[ready.arm.eq(arms[0])].copy()
    recovery["clock_hash"] = recovery.signal_at.map(lambda x: sha256(f"{salt}:{x.isoformat()}".encode()).hexdigest())
    pairs = []
    intervals = []
    for regime, max_count in limits.items():
        count = 0
        for trigger in recovery.loc[recovery.market_regime.eq(regime)].sort_values("clock_hash").itertuples():
            if any(trigger.timestamp < end and trigger.complete_at > start for start, end in intervals):
                continue
            subset = controls.loc[controls.market_regime.eq(regime) & controls.block_start.eq(trigger.block_start)
                                  & (controls.timestamp.ge(trigger.complete_at) | controls.complete_at.le(trigger.timestamp))].copy()
            subset = subset.assign(other_ticker=subset.ticker.ne(trigger.ticker), strength_gap=(subset.strength - trigger.strength).abs())
            for other in subset.sort_values(["other_ticker", "strength_gap", "signal_at"]).itertuples():
                if any(other.timestamp < end and other.complete_at > start for start, end in intervals):
                    continue
                pairs.append((trigger.Index, other.Index))
                intervals.extend([(trigger.timestamp, trigger.complete_at), (other.timestamp, other.complete_at)])
                count += 1
                break
            if count == max_count:
                break
    return pairs, {name: ready.loc[ready.arm.eq(name)].market_regime.value_counts().to_dict() for name in arms}


def audit_pairs(books, pairs, *, arms=ARMS):
    first, second = (books[name].set_index("pair_id", drop=False) for name in arms)
    ids = sorted(first.index[first.net_pct.notna()].intersection(second.index[second.net_pct.notna()]))
    left, right = first.loc[ids], second.loc[ids]
    if not left.block_start.equals(right.block_start) or not left.market_regime.equals(right.market_regime):
        raise ValueError("Each priced pair must retain its matched month and market regime")
    changes = left.net_pct - right.net_pct
    result = {"planned_pairs": len(pairs), "fully_priced_pairs": len(ids),
              "matching_ticker": int(left.ticker.eq(right.ticker).sum()),
              "matched_delta_pct": float(changes.sum()),
              "delta_omitting_each_month_pct": {month.isoformat(): float(changes.loc[left.block_start.ne(month)].sum())
                                               for month in sorted(left.block_start.unique())}}
    for name, rows in zip(arms, (left, right), strict=True):
        result[name] = {"matched_book": holdout.costs.robust(rows),
                        "by_regime": {state: holdout.costs.robust(view) for state, view in rows.groupby("market_regime")},
                        "score_order": score_win_order(rows, "probability", ("market_regime",)),
                        "at_least_55_score": holdout.costs.robust(rows.loc[rows.probability.ge(TARGET)])}
    return result


def main(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    checksums = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    used, source_counts = holdout.exclusion_windows(ledger, checksums, args.rotation_panel)
    prior = json.loads(holdout.OUT.read_bytes())
    if prior["references"] != refs:
        raise ValueError("The earlier held-out clock exclusions must come from the same archive")
    opens = pd.to_datetime(prior["sampled_clocks_kst"]) + rotation.ENTRY
    used = pd.concat([used, pd.DataFrame({"timestamp": opens, "complete_at": opens + rotation.HOLD})])
    rows, gates = calendar()
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    prospective = rows.loc[rows.signal_at.ge(holdout.HOLDOUT) & rows.complete_at.lt(observed)]
    pairs, eligible = matched_clocks(prospective, used)
    if not pairs:
        raise ValueError("There are no nonoverlapping 2026 recovery and sustained trend pairs")
    arms, fits = {}, {}
    for index, name in enumerate(ARMS):
        picked = prospective.loc[[row[index] for row in pairs]].copy()
        earlier = rows.loc[rows.arm.eq(name) & rows.complete_at.lt(holdout.HOLDOUT) & rows.proxy_net.notna()].copy()
        earlier = earlier.assign(won=earlier.proxy_net.gt(0.))
        probability, fit = components.fit_component(earlier, "prior", "won", picked)
        if not fit["fitted"]:
            raise ValueError(f"The pre-2026 hourly archive did not support the {name} score")
        arms[name] = picked.assign(probability=probability, pair_id=np.arange(len(picked))).set_index("signal_at", drop=False).rename_axis("clock_key")
        fits[name] = {"latest_proxy_close_kst": earlier.complete_at.max().isoformat(), **fit}
    clocks = pd.concat(arms.values()).signal_at
    books, pricing = rotation.settle(arms, clocks, observed, cache=args.new_receipts)
    tested = audit_pairs(books, pairs)
    matched_windows = [{name: arms[name].iloc[i].signal_at.isoformat() for name in ARMS} for i in range(len(pairs))]
    write_json(OUT, {"references": refs, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "universe": UNIVERSE, "gate_clock_counts": gates, "previous_windows_excluded": source_counts,
                     "eligible_2026_clocks": eligible, "sampled_pairs_kst": matched_windows,
                     "historical_score_fits": fits, "minute_and_funding_coverage": pricing, "results": tested,
                     "protocol": ("Use only closed hours. Compare breadth crossing above 65% after a six-hour dip below 45% against "
                         "sustained breadth with no six-hour reading below 55%, while BTC and ETH both rise over 24 hours. Choose LONG "
                         "strength from prior price and liquidity, then preselect matched month and regime clocks outside earlier studies. "
                         "Use a pre-2026 hourly proxy to score each arm and verify later fills at plus five minutes and cash funding after four hours.")})
    print("Same-month and regime exact pairs", tested["fully_priced_pairs"], "of", len(pairs), flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--new-receipts", type=Path, required=True)
    main(parser.parse_args())
