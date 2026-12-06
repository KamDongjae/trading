"""Replay logged verdicts and compare current and learned long priority."""
import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from train_binance_collector_weights import ROOT, fit, make_features

sys.path.insert(0, str(ROOT))
from sizing_rule import run as size_order
from return_score import load_model as load_bithumb_net4, predict as predict_bithumb_net4

EXCHANGES = ("binance", "bithumb", "upbit")
FIELDS = set(("timestamp ticker interval price price_usd price_krw chg_30m_pct chg_30m "
              "cvd_1h cvd_diff long_score short_score prepump_score preshort_score "
              "vol_z rsi rsi_delta bb_percent ls_ratio atr_pct oi_change_pct funding "
              "ema20 ema60 regime max_lev liq_risk verdict exp4 listing_days long_net4 short_net4 "
              "recent_pct extension_pct vol_24h_m").split())
FEE, SLIP = .0004, .007
MAINTENANCE = .005


def read_market(exchange, cutoff):
    patterns = {
        "binance": "market_data_log_binance_??????.csv",
        "bithumb": "market_data_log_v3_????????_????????.csv",
        "upbit": "claude_view/upbit_market_log_??????.csv",
    }
    rows = pd.concat([pd.read_csv(path, usecols=lambda c: c in FIELDS, low_memory=False)
                      for path in sorted(ROOT.glob(patterns[exchange]))], ignore_index=True)
    rows.timestamp = pd.to_datetime(rows.timestamp)
    if "interval" in rows:
        rows = rows[rows.interval.eq("1h")]
    if exchange == "upbit":
        rows = rows.rename(columns={"price": "price_krw", "cvd_diff": "cvd_1h", "chg_30m": "chg_30m_pct"})
    for col in ("ls_ratio", "listing_days", "long_net4", "short_net4", "max_lev", "exp4"):
        if col not in rows:
            rows[col] = np.nan
    if exchange == "bithumb":
        paths = sorted(ROOT.glob("bithumb_auto_entry_inputs_??????.csv"))
        if paths:
            fields = ["listing_days", "long_net4", "short_net4"]
            inputs = pd.concat([pd.read_csv(path, usecols=["timestamp", "ticker", *fields],
                                           low_memory=False) for path in paths], ignore_index=True)
            inputs.timestamp = pd.to_datetime(inputs.timestamp)
            inputs = inputs.drop_duplicates(["timestamp", "ticker"], keep="last")
            rows = rows.merge(inputs, on=["timestamp", "ticker"], how="left", suffixes=("", "_logged"))
            for field in fields:
                rows[field] = rows.pop(f"{field}_logged").combine_first(rows[field])
    rows["price"] = rows["price_usd" if exchange == "binance" else "price_krw"]
    return (rows[rows.timestamp.le(cutoff) & rows.price.gt(0)]
            .sort_values(["timestamp", "ticker"]).drop_duplicates(["timestamp", "ticker"], keep="last"))


def train_and_predict(market, start, end, exchange):
    timestamps = market.timestamp.drop_duplicates()
    first = timestamps[~timestamps.dt.floor("h").duplicated()]
    train_rows = market[market.timestamp.isin(first) & market.timestamp.lt(end)].copy()
    prices = market[["timestamp", "ticker", "price"]].rename(columns={"timestamp": "exit", "price": "future"})
    train_rows["target"] = train_rows.timestamp + pd.Timedelta(hours=4)
    train_rows = pd.merge_asof(train_rows, prices, left_on="target", right_on="exit", by="ticker",
                               direction="nearest", tolerance=pd.Timedelta(minutes=7))
    train_rows["r240"] = 100 * (train_rows.future / train_rows.price - 1)
    subset = market[market.timestamp.between(start - pd.Timedelta(hours=6), end, inclusive="left")].copy()
    for frame in (train_rows, subset):
        frame["ema_gap"] = 100 * (frame.price / frame.ema20 - 1)
        frame["trend"] = 100 * (frame.ema20 / frame.ema60 - 1)
    x_train = make_features(train_rows.replace([np.inf, -np.inf], np.nan))
    x_test = make_features(subset.replace([np.inf, -np.inf], np.nan))
    active = subset.verdict.isin(["LONG", "SHORT"])
    previous = subset.verdict.fillna("").groupby(subset.ticker).shift()
    seen = subset.loc[active].groupby(["ticker", "verdict"]).timestamp.diff().reindex(subset.index)
    is_new = active & previous.ne(subset.verdict) & (
        seen.isna() | seen.ge(pd.Timedelta(hours=6))
    )
    events = subset[is_new & subset.timestamp.ge(start)].copy()
    events["prediction"] = np.nan
    events["short_market_percentile"] = np.nan
    events["short_raw_percentile"] = subset.groupby("timestamp").short_score.rank(pct=True).reindex(events.index)
    events["short_exp4_percentile"] = (-subset.exp4).groupby(subset.timestamp).rank(pct=True).reindex(events.index)
    for boundary in pd.date_range(start, end, freq="3D"):
        train = train_rows[train_rows.exit.lt(boundary) & train_rows.r240.notna()]
        batch = events.timestamp.between(boundary, boundary + pd.Timedelta(days=3), inclusive="left")
        if len(train) and batch.any():
            market_batch = subset[subset.timestamp.isin(events.loc[batch, "timestamp"])]
            prediction = pd.Series(fit(x_train, train).predict(x_test.loc[market_batch.index]),
                                   index=market_batch.index)
            percentile = (-prediction).groupby(market_batch.timestamp).rank(pct=True)
            events.loc[batch, "prediction"] = prediction.reindex(events.index[batch])
            events.loc[batch, "short_market_percentile"] = percentile.reindex(events.index[batch])
    events["exchange"] = exchange
    return events


@dataclass
class Position:
    ticker: str
    side: int
    margin: float
    leverage: int
    fill: float
    price: float
    due: pd.Timestamp
    opened: pd.Timestamp
    best: float = 0.0

    @property
    def notional(self):
        return self.margin * self.leverage

    def pnl(self, price):
        return self.side * self.notional * (price / self.fill - 1)


def replay(events, timeline, config, long_fraction, short_fraction, cross, cutoff, short_gate=None,
           weak_short_scale=0., slippage=SLIP):
    leverage = int(config["lev"])
    initial = float(config["start_seed"])
    cash = initial
    positions, blocked = {}, {}
    realized = []
    equity_peak, drawdown = initial, 0.0
    opened = rejected_cash = 0
    entries = []
    liquidated = []
    if short_gate is not None:
        # Missing forecasts preserve the existing verdict; they are counted separately.
        block = events.verdict.eq("SHORT") & events.short_market_percentile.le(short_gate)
        filtered = int(block.sum())
        if weak_short_scale == 0:
            events = events.loc[~block]
    else:
        filtered = 0
    events_by_clock = dict(tuple(events.groupby("fill_time")))

    def equity():
        return cash + sum(p.margin + p.pnl(p.price) for p in positions.values())

    def close(ticker, ts, reason):
        nonlocal cash
        p = positions.pop(ticker)
        if reason == "liquidation":
            price = p.price if cross else p.fill * (1 - p.side * .9 / p.leverage)
            blocked[ticker, p.side] = ts + pd.Timedelta(hours=168)
            liquidated.append({"ticker": ticker, "fill_time": str(p.opened), "closed": str(ts)})
        else:
            price = p.price * (1 - p.side * slippage)
        pnl = p.pnl(price)
        if not cross:
            pnl = max(-p.margin, pnl)
        fee = p.notional * FEE
        settle = p.margin + pnl - fee
        cash = max(0, cash + settle) if cross else cash + max(0, settle)
        realized.append((p.side, ts, reason, (settle if cross else max(0, settle)) - p.margin - fee))

    for ts, marks in timeline:
        if ts > cutoff:
            break
        if not positions and ts not in events_by_clock:
            continue
        priced = set()
        for ticker, price in marks:
            if ticker in positions:
                positions[ticker].price = price
                priced.add(ticker)
        if cross:
            while positions and cash + sum(p.pnl(p.price) for p in positions.values()) <= (
                sum(p.notional for p in positions.values()) * MAINTENANCE
            ):
                worst = min(positions.values(), key=lambda p: p.pnl(p.price))
                close(worst.ticker, ts, "liquidation")
        for ticker in sorted(priced.intersection(positions)):
            p = positions[ticker]
            gain = 100 * p.pnl(p.price) / p.notional
            if not cross and gain * leverage <= -90:
                close(ticker, ts, "liquidation")
                continue
            p.best = max(p.best, gain) if gain > p.best + .1 else p.best
            if p.best >= 15 and gain <= p.best - 3:
                close(ticker, ts, "trail")
            elif ts >= p.due:
                close(ticker, ts, "timer")
        batch = events_by_clock.get(ts)
        if batch is not None:
            ordered = batch.sort_values(["timestamp", "exchange", "priority", "ticker"],
                                        ascending=[True, True, False, True])
            queue = []
            for _, group in ordered.groupby(["timestamp", "exchange"], sort=False):
                slots = group.index.tolist()
                for direction, fraction in (("LONG", long_fraction), ("SHORT", short_fraction)):
                    if fraction is None:
                        continue
                    eligible = group.verdict.eq(direction) & group.prediction.notna()
                    if direction == "LONG":
                        eligible &= group.long_score.ge(50)
                    candidates = group[eligible]
                    take = math.ceil(len(candidates) * fraction)
                    ranked = iter(candidates.sort_values(
                        ["prediction", "ticker"], ascending=[direction == "SHORT", True]
                    ).head(take).index)
                    replace = set(candidates.index)
                    slots = [value for idx in slots
                             if (value := next(ranked, None) if idx in replace else idx) is not None]
                queue.extend(slots)
            for row in batch.loc[queue].itertuples():
                side = 1 if row.verdict == "LONG" else -1
                if row.ticker in positions or ts < blocked.get((row.ticker, side), ts):
                    continue
                strong = side == -1 and row.exp4 <= -1
                amount = size_order(config["rule"], initial, equity(), len(positions), int(side == -1),
                                    int(strong), leverage, cash=cash)
                if strong and config.get("strong_x2"):
                    amount *= 2
                if short_gate is not None and weak_short_scale > 0 and side == -1 and (
                    row.short_market_percentile <= short_gate
                ):
                    amount = round(amount * weak_short_scale, 2)
                fees = amount * leverage * FEE
                if amount < 1 or (not config.get("force") and (
                    cash < amount + fees or (cross and cash - amount - fees <
                        (sum(p.notional for p in positions.values()) + amount * leverage) * MAINTENANCE)
                )):
                    rejected_cash += 1
                    continue
                hours = float(config["hold_h"])
                if row.exchange == "binance" and side == 1 and hours > 0:
                    hours = min(hours, 12)
                due = ts + pd.Timedelta(hours=hours) if hours > 0 else pd.Timestamp.max
                cash -= amount + fees
                positions[row.ticker] = Position(row.ticker, side, amount, leverage,
                    row.fill_price * (1 + side * slippage), row.fill_price, due, ts)
                opened += 1
                entries.append((row.exchange, row.ticker, side, ts))
        value = equity()
        equity_peak = max(equity_peak, value)
        drawdown = max(drawdown, equity_peak - value)
    by_day = {}
    for _, ts, _, pnl in realized:
        key = ts.strftime("%Y-%m-%d")
        by_day[key] = by_day.get(key, 0.) + pnl
    return {"opened": opened, "closed": len(realized), "liquidations": sum(r[2] == "liquidation" for r in realized),
            "trail": sum(r[2] == "trail" for r in realized), "cash_skips": rejected_cash,
            "short_candidates_filtered": filtered,
            "liquidated_entries": liquidated,
            "long_realized": round(sum(r[3] for r in realized if r[0] == 1), 2),
            "short_realized": round(sum(r[3] for r in realized if r[0] == -1), 2),
            "realized_by_exit_day": {key: round(value, 2) for key, value in by_day.items()},
            "realized": round(sum(r[3] for r in realized), 2), "equity": round(equity(), 2),
            "drawdown": round(drawdown, 2), "open_tickers": sorted(positions),
            "long_entries": sum(e[2] == 1 for e in entries),
            "short_entries": sum(e[2] == -1 for e in entries)}, set(entries)


def fill_bithumb_inputs(events):
    model = load_bithumb_net4()
    if not model:
        return
    # The current frozen model was introduced between the sampled Nov 30 and Dec 1 logs.
    live_since = max(pd.Timestamp(model["trained_through"]), pd.Timestamp("2026-12-01"))
    bithumb = events[events.exchange.eq("bithumb") & events.timestamp.ge(live_since)]
    daily = {}
    for ticker in bithumb.ticker.unique():
        path = ROOT / "history" / f"bithumb_{ticker}_1d.csv"
        if path.exists():
            with path.open(encoding="utf-8", newline="") as stream:
                daily[ticker] = pd.to_datetime([r["ts_kst"] for r in csv.DictReader(stream)])
    for idx, row in bithumb.iterrows():
        values = row.to_dict()
        values["chg_30m"] = row.chg_30m_pct
        if pd.isna(row.long_net4) or pd.isna(row.short_net4):
            events.loc[idx, ["long_net4", "short_net4"]] = predict_bithumb_net4(values, model)
        if pd.isna(row.listing_days) and row.ticker in daily:
            events.loc[idx, "listing_days"] = (daily[row.ticker] < row.timestamp.normalize()).sum()


def stress_short_gate(events, timeline, config, cross, cutoff, baseline):
    def compare(sample, settings, slippage=SLIP):
        current, _ = replay(sample, timeline, settings, None, None, cross, cutoff, slippage=slippage)
        gated, _ = replay(sample, timeline, settings, None, None, cross, cutoff,
                         short_gate=.8, slippage=slippage)
        return {"current": current, "top20": gated}

    tests = {
        "higher_slippage_1pct_per_side": compare(events, config, .01),
        "leverage_4x": compare(events, {**config, "lev": 4}),
    }
    excluded = {(r["ticker"], pd.Timestamp(r["fill_time"])) for r in baseline["liquidated_entries"]}
    if excluded:
        keep = [(ticker, time) not in excluded for ticker, time in
                events[["ticker", "fill_time"]].itertuples(index=False, name=None)]
        tests["without_baseline_liquidation_entries"] = compare(events.loc[keep], config)
    for limit in (.70, .75, .85):
        label = f"top_{round(100 * (1 - limit))}"
        stats, _ = replay(events, timeline, config, None, None, cross, cutoff, short_gate=limit)
        tests[label] = {"current": baseline, label: stats}
    scaled, _ = replay(events, timeline, config, None, None, cross, cutoff,
                       short_gate=.8, weak_short_scale=.5)
    tests["half_size_below_top20"] = {"current": baseline, "half_size": scaled}
    for label, column in (("raw_short_score_top20", "short_raw_percentile"),
                          ("existing_exp4_top20", "short_exp4_percentile")):
        alternative = events.assign(short_market_percentile=events[column])
        stats, _ = replay(alternative, timeline, config, None, None, cross, cutoff, short_gate=.8)
        tests[label] = {"current": baseline, label: stats}
    return tests


def evaluate_condition_gates(events, timeline, config, cross, cutoff, rules, baseline):
    accepted = {}
    for side in ("LONG", "SHORT"):
        gate = pd.Series(True, index=events.index)
        for exchange, directions in rules["markets"].items():
            candidates = [rule for rule in directions.get(side.lower(), ()) if not rule.get("example")]
            if not candidates:
                continue
            chosen = candidates[0]["rule"]
            scope = events.exchange.eq(exchange) & events.verdict.eq(side)
            for clause in chosen.split(" && "):
                match = re.fullmatch(r"([a-z0-9_]+) (>=|<|>) (-?\d+(?:\.\d+)?)", clause)
                if match is None:
                    raise ValueError(f"Unsupported condition: {clause}")
                name, operator, value = match.groups()
                name = "chg_30m_pct" if name == "chg_30m" else name
                values = events[name]
                valid = values.notna()
                if name in ("ls_ratio", "oi_change_pct"):
                    valid &= values.ne(0)
                gate &= ~scope | (valid & getattr(values, {">=": "ge", ">": "gt", "<": "lt"}[operator])(float(value)))
        accepted[side] = gate
    output = {}
    for key, gate in (("long", accepted["LONG"]), ("short", accepted["SHORT"]),
                      ("combined", accepted["LONG"] & accepted["SHORT"])):
        stats, _ = replay(events[gate], timeline, config, None, None, cross, cutoff)
        stats["candidates_removed"] = int((~gate).sum())
        stats["realized_delta"] = round(stats["realized"] - baseline["realized"], 2)
        output[key] = stats
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=pd.Timestamp, default=pd.Timestamp("2026-11-27"))
    parser.add_argument("--as-of", type=pd.Timestamp, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "claude_view/auto_entry.json")
    parser.add_argument("--cross", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--condition-rules", type=Path,
                        help="Also test the development-selected rules as additional verdict gates")
    parser.add_argument("--shadow", action="store_true",
                        help="Replay Binance using the scores actually recorded by the Collector")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    rules = json.loads(args.condition_rules.read_text(encoding="utf-8")) if args.condition_rules else None
    if rules and args.start < pd.Timestamp(rules["holdout_entry_from"]):
        parser.error("Condition-gate replay must start in the rule holdout period.")
    if config.get("amt_mode") != "rule":
        parser.error("Replay currently supports the recorded rule sizing mode.")
    forecast = []
    if args.shadow:
        files = sorted(ROOT.glob("binance_short_filter_shadow_??????.csv"))
        if not files:
            parser.error("No live shadow logs are available yet.")
        shadow = pd.concat([pd.read_csv(p, usecols=["timestamp", "ticker", "short_percentile",
                                                   "predicted_4h_relative_pct"]) for p in files])
        shadow.timestamp = pd.to_datetime(shadow.timestamp)
        shadow = shadow[shadow.timestamp.between(args.start, args.as_of)].drop_duplicates(
            ["timestamp", "ticker"], keep="last"
        )
        if shadow.empty:
            parser.error("No live shadow records in the requested time range.")
        args.start = max(args.start, shadow.timestamp.min())
    for exchange in (("binance",) if args.shadow else EXCHANGES):
        market = read_market(exchange, args.as_of)
        forecast.append(train_and_predict(market, args.start, args.as_of, exchange))
        if exchange == "binance":
            quotes = market[["timestamp", "ticker", "price"]].copy()
            regimes = market[["timestamp", "regime"]].drop_duplicates("timestamp")
    events = pd.concat(forecast, ignore_index=True).sort_values("timestamp")
    if args.shadow:
        events = (events.drop(columns=["prediction", "short_market_percentile"])
                  .merge(shadow.rename(columns={"short_percentile": "short_market_percentile",
                                                "predicted_4h_relative_pct": "prediction"}),
                         on=["timestamp", "ticker"], how="left")
                  .sort_values("timestamp"))
    events = pd.merge_asof(events, regimes.rename(columns={"regime": "binance_regime"}), on="timestamp",
                           direction="backward", tolerance=pd.Timedelta(minutes=15))
    fill_bithumb_inputs(events)
    print("Raw verdict transitions:", events.groupby(["exchange", "verdict"]).size().to_dict(), flush=True)
    # Binance final V3 verdict applies a 600-day server guard. Upbit logs list age explicitly.
    # Bithumb logs omit these inputs. Recover them only where local as-of data supports it.
    events["age_ok"] = events.listing_days.ge(90) | events.exchange.eq("binance")
    no_futures = events.liq_risk.fillna("").str.contains("NOFUT", regex=False)
    bear_block = events.verdict.eq("LONG") & config.get("skip_bear_long", True) & (
        events.binance_regime.fillna(events.regime).eq("하락장")
    )
    events = events[~no_futures & ~bear_block & (events.max_lev.isna() | events.max_lev.eq(0) |
                     events.max_lev.ge(config["lev"]))].copy()
    events["priority"] = events.prepump_score.where(events.verdict.eq("LONG"), events.preshort_score).astype(float)
    events["exact_bithumb"] = events.long_net4.where(events.verdict.eq("LONG"), events.short_net4)
    events["proxy_bithumb"] = events.exp4.where(events.verdict.eq("LONG"), -events.exp4)
    marks = quotes.rename(columns={"timestamp": "fill_time", "price": "fill_price"})
    events = pd.merge_asof(events.sort_values("timestamp"), marks, left_on="timestamp", right_on="fill_time",
                           by="ticker", direction="forward", tolerance=pd.Timedelta(minutes=15),
                           allow_exact_matches=False)
    print("No fill within 15m:", events.groupby("exchange").fill_time.apply(lambda x: x.isna().sum()).to_dict())
    events = events.dropna(subset=["fill_time"]).reset_index(drop=True)
    quotes = quotes[quotes.timestamp.ge(args.start) & quotes.ticker.isin(events.ticker)]
    timeline = [(ts, list(rows[["ticker", "price"]].itertuples(index=False, name=None)))
                for ts, rows in quotes.groupby("timestamp", sort=True)]
    results = {}
    for scope in (("reconstructed",) if args.shadow else ("reconstructed", "bithumb_proxy")):
        bithumb = events.exchange.eq("bithumb")
        if scope == "reconstructed":
            selected = events[events.age_ok & (~bithumb | events.exact_bithumb.gt(0))].copy()
            selected.loc[selected.exchange.eq("bithumb"), "priority"] = selected.exact_bithumb
        else:
            proxy = events.exact_bithumb.fillna(events.proxy_bithumb)
            selected = events[(~bithumb & events.age_ok) | (bithumb & proxy.gt(0))].copy()
            selected.loc[selected.exchange.eq("bithumb"), "priority"] = proxy
        longs = selected[selected.verdict.eq("LONG") & selected.long_score.ge(50) & selected.prediction.notna()]
        shorts = selected[selected.verdict.eq("SHORT") & selected.prediction.notna()]
        groups = {"long_50": longs.groupby(["exchange", "timestamp"]).size(),
                  "final_short": shorts.groupby(["exchange", "timestamp"]).size()}
        competition = {key: {"rows": int(sizes.sum()), "batches": len(sizes), "multiple": int(sizes.ge(2).sum()),
                             "can_filter_80": int(sizes.ge(5).sum())}
                       for key, sizes in groups.items()}
        print(scope, "eligible", selected.groupby(["exchange", "verdict"]).size().to_dict(),
              "competing batches", competition, flush=True)
        stats, baseline = replay(selected, timeline, config, None, None, args.cross, args.as_of)
        scenarios = {"current": stats}
        print("current", stats, flush=True)
        for label, sides in (("long", (True, False)), ("short", (False, True)), ("combined", (True, True))):
            for pct in (1, .8, .5):
                fractions = [pct if apply else None for apply in sides]
                variant, entries = replay(selected, timeline, config, *fractions, args.cross, args.as_of)
                variant["entries_removed"] = len(baseline - entries)
                variant["entries_added"] = len(entries - baseline)
                scenario = f"{label}_{int(pct * 100)}"
                scenarios[scenario] = variant
                print(scenario, variant, flush=True)
        for limit in (.5, .8):
            for label, long_fraction in (("short_gate", None), ("long_order_short_gate", 1)):
                variant, entries = replay(selected, timeline, config, long_fraction, None, args.cross,
                                          args.as_of, short_gate=limit)
                variant["entries_removed"] = len(baseline - entries)
                variant["entries_added"] = len(entries - baseline)
                scenario = f"{label}_top_{round(100 * (1 - limit))}"
                scenarios[scenario] = variant
                print(scenario, variant, flush=True)
        competition["final_short"]["no_forecast"] = int(
            selected.loc[selected.verdict.eq("SHORT"), "short_market_percentile"].isna().sum()
        )
        results[scope] = {"competition": competition, "scenarios": scenarios}
        if rules:
            results[scope]["condition_gates"] = evaluate_condition_gates(
                selected, timeline, config, args.cross, args.as_of, rules, stats
            )
            print(scope, "condition gates", results[scope]["condition_gates"], flush=True)
        if args.stress:
            stress = stress_short_gate(selected, timeline, config, args.cross, args.as_of, stats)
            results[scope]["stress"] = stress
            for test, variants in stress.items():
                print(scope, test, {label: (v["realized"], v["drawdown"], v["liquidations"])
                                    for label, v in variants.items()}, flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"start_kst": str(args.start), "as_of_kst": str(args.as_of),
                                          "cross": args.cross, "shadow": args.shadow, "results": results},
                                         ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
