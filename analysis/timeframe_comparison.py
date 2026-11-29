"""Record parallel Binance verdicts and evaluate them without sending orders."""

import argparse
import csv
import math
import sys
import time
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data_archive" / "timeframe_comparison"
INTERVALS = ("1h", "2h", "6h", "12h")
KST = timezone(timedelta(hours=9))
CADENCE = 15 * 60
MARGIN, LEVERAGE, FEE, SLIPPAGE = 30, 3, .0004, .007
FIELDS = ("timestamp", "ticker", "price", "interval", "verdict", "reason", "p_up", "exp4")
STATE = ("_short_stop_track", "_short_stop_block", "_short_stop_prev",
         "_long_track", "_long_block", "_long_prev")


def record_round(srv, tickers, states, writer):
    panels = {}
    for interval in INTERVALS:
        srv.CANDLE_INTERVAL = interval
        for key, value in states[interval].items():
            setattr(srv, key, value)
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = [row for row in pool.map(srv.process_ticker_binance, tickers) if row]
        srv.apply_prob_filter(results, "binance")
        panels[interval] = {row["ticker"]: row for row in results}
    result = srv._binance_get("/fapi/v1/ticker/price", retries=1)
    if not isinstance(result, list):
        raise RuntimeError("Common Binance prices unavailable")
    prices = {item["symbol"]: float(item["price"]) for item in result}
    common = {ticker: prices[srv._binance_symbol(ticker)] for ticker in tickers
              if srv._binance_symbol(ticker) in prices}
    srv.record_price_history(common, exchange="binance")
    now = datetime.now(KST).replace(microsecond=0)
    matched = 0
    for ticker in tickers:
        price = common.get(ticker)
        if not price:
            continue
        matched += all(ticker in panels[interval] for interval in INTERVALS)
        for interval in INTERVALS:
            row = panels[interval].get(ticker)
            writer.writerow(dict(timestamp=now.isoformat(), ticker=ticker, price=price, interval=interval,
                                 verdict=(row.get("verdict") or "-") if row else "MISSING",
                                 reason=row.get("verdict_reason") if row else "scoring unavailable",
                                 p_up=row.get("p_up") if row else None, exp4=row.get("exp4") if row else None))
    return now, matched


def evaluate():
    path = OUT / "observations.csv"
    panels = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["ticker"], datetime.fromisoformat(row["timestamp"])
            panels[key][row["interval"]] = row
    series = defaultdict(list)
    for (ticker, ts), rows in sorted(panels.items()):
        if rows.keys() >= set(INTERVALS):
            series[ticker].append((ts, float(rows["1h"]["price"]), rows))
    lines = ["# 기준봉 비교 · 바이낸스 USDⓈ-M 모의 평가", "",
             f"종목 수 {len(series)} · 공통 가격 스냅샷 {sum(map(len, series.values()))}행(종목×시각)", "",
             "15분 수집. 네 기준봉이 모두 채점된 관측만 신규 진입에 사용. 가격은 한 회차에서 공통 적용.",
             "증거금 $30, 3배, 편도 슬리피지 0.7% 및 수수료 0.04%. 봉 사이 청산과 잔고 한도 미반영.",
             "동일 종목 재진입은 각 기준봉·보유 시간 내 중복 제외. 수익률은 거래당 증거금 대비 순손익.", "",
             "| 보유 | 기준봉 | 신규 판정 | 완료 | 순손익 | 건당 수익률 | 승률 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for hours in (12, 48):
        for interval in INTERVALS:
            pending = 0
            pnls = []
            for points in series.values():
                times = [p[0] for p in points]
                previous = None
                available = times[0]
                for index, (ts, price, rows) in enumerate(points):
                    if any(row["verdict"] == "MISSING" for row in rows.values()):
                        previous = None
                        continue
                    verdict = rows[interval]["verdict"]
                    fresh = previous is not None and previous != verdict
                    if index and (ts - times[index - 1]).total_seconds() > 2 * CADENCE:
                        fresh = False
                    previous = verdict
                    if not fresh or verdict not in ("LONG", "SHORT") or ts < available:
                        continue
                    target = ts + timedelta(hours=hours)
                    available = target
                    pending += 1
                    j = bisect_left(times, target)
                    if j == len(times) or (times[j] - target).total_seconds() > CADENCE:
                        continue
                    side = 1 if verdict == "LONG" else -1
                    fill = price * (1 + side * SLIPPAGE)
                    exit_price = points[j][1] * (1 - side * SLIPPAGE)
                    notional = MARGIN * LEVERAGE
                    pnls.append(max(-MARGIN, side * (exit_price / fill - 1) * notional) - 2 * FEE * notional)
            n = len(pnls)
            metrics = (f"{sum(pnls):+.2f} USD | {100 * sum(pnls) / (n * MARGIN):+.2f}% | "
                       f"{100 * sum(p > 0 for p in pnls) / n:.1f}%") if n else "대기 | — | —"
            lines.append(f"| {hours}h | {interval} | {pending} | {n} | {metrics} |")
    tmp = OUT / "summary.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(OUT / "summary.md")


def collect(days):
    import trading_server as srv

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "observations.csv"
    end = time.monotonic() + days * 86400
    states = {interval: {key: {} for key in STATE} for interval in INTERVALS}
    selected = []
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if stream.tell() == 0:
            writer.writeheader()
        while time.monotonic() < end:
            started = time.monotonic()
            try:
                with Path(srv.MARKET_SNAPSHOT_BINANCE).open(encoding="utf-8", newline="") as snapshot:
                    rows = list(csv.DictReader(snapshot))
                if not rows:
                    raise RuntimeError("Binance server snapshot is empty")
                if not selected:
                    # Freeze the current universe and cap it to limit API traffic.
                    ranked = sorted(rows, key=lambda row: float(row.get("vol_24h_m") or 0), reverse=True)
                    tickers = [row["ticker"] for row in ranked]
                    selected = list(dict.fromkeys([t for t in ("GOAT", "XAI") if t in tickers] + tickers))[:24]
                    srv._binance_refresh_meta()
                    srv._binance_v3["ref"] = set(selected)
                    print("Universe:", ", ".join(selected), flush=True)
                fx = srv.get_usd_krw_rate()
                for row in rows:
                    srv._latest_binance_ticker_info[row["ticker"]] = {
                        "quoteVolume": float(row.get("vol_24h_m") or 0) * 1_000_000 / fx
                    }
                # All four variants use the same contemporaneous market regime.
                srv.current_market_regime_binance = rows[0].get("regime") or "normal"
                now, matched = record_round(srv, selected, states, writer)
                stream.flush()
                evaluate()
                print(f"{now.isoformat()} matched {matched}/{len(selected)} in "
                      f"{time.monotonic() - started:.0f}s", flush=True)
            except Exception as exc:
                print(f"{datetime.now(KST).isoformat()} round failed: {exc}", flush=True)
            remaining = min(started + CADENCE, end) - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=float, default=7)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.evaluate_only:
        evaluate()
    elif math.isfinite(args.days) and args.days > 0:
        collect(args.days)
    else:
        parser.error("--days must be finite and positive")
