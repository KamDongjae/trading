# -*- coding: utf-8 -*-
"""
backfill_gap.py — 수집 공백을 5분봉으로 재계산해 '별도 파일'에 보충한다. 기존 파일은 수정하지 않는다.
  market_data_log_v3_<시작>_<끝>_backfill.csv        빗썸
  market_data_log_binance_<시작>_<끝>_backfill.csv   바이낸스
  signal_outcomes_verdict_backfill.csv / _binance_backfill.csv
  backfill_report.txt   (공백 직전 2시간을 재계산해 실제 기록과 비교한 정확도 포함)
값은 서버의 점수·판정 함수를 그대로 쓰지만 입력이 5분봉 근사라 실시간 원본과 똑같지는 않다.
"""
import os, sys, csv, time, bisect, shutil, traceback
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
import pandas as pd
import trading_server as srv
import data_collector as dc

REAL = time
H9 = timedelta(hours=9)
VALID_H = 2
REPORT = []


def say(m):
    print(m, flush=True)
    REPORT.append(m)
    with open(os.path.join(DIR, "backfill_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT) + "\n")


def p_ts(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def epoch(kst):
    return (kst - H9).replace(tzinfo=timezone.utc).timestamp()


def read_log(binance):
    pre = "market_data_log_binance_" if binance else "market_data_log_v3_"
    names = sorted(n for n in os.listdir(DIR) if n.startswith(pre) and n.endswith(".csv")
                   and "backfill" not in n and "phone" not in n)[-2:]
    rows = []
    since = (datetime.now() - timedelta(hours=60)).strftime("%Y-%m-%d %H:%M:%S")
    for n in names:
        with open(os.path.join(DIR, n), newline="", encoding="utf-8") as f:
            rows += [r for r in csv.DictReader(f) if r["timestamp"] >= since]
    rows.sort(key=lambda r: r["timestamp"])
    return rows


def find_gap(rows):
    ts = sorted({r["timestamp"] for r in rows})
    gaps = [(p_ts(b) - p_ts(a), p_ts(a), p_ts(b)) for a, b in zip(ts, ts[1:])]
    big = max(gaps) if gaps else None
    if not big or big[0] < timedelta(minutes=30):
        return None
    return big[1], big[2]


# ---------- 과거 데이터 받기 ----------
def bn_pages(path, params, start_ms, end_ms, limit):
    out, t = [], start_ms
    while t < end_ms:
        d = srv._binance_get(path, dict(params, startTime=int(t), endTime=int(end_ms), limit=limit))
        if not isinstance(d, list) or not d:
            break
        out += d
        last = d[-1]
        nxt = (int(last[0]) if isinstance(last, list) else int(last.get("timestamp", last.get("fundingTime")))) + 1
        if len(d) < limit or nxt <= t:
            break
        t = nxt
    return out


def kl_df(data):
    if not data:
        return None
    df = pd.DataFrame([[k[0], k[1], k[2], k[3], k[4], k[5], k[7]] for k in data],
                      columns=["t", "open", "high", "low", "close", "volume", "value"])
    df["t"] = pd.to_datetime(df["t"].astype("int64"), unit="ms") + pd.Timedelta(hours=9)
    return df.drop_duplicates("t").set_index("t").astype(float)


def fetch_bn(base, a, b, need_1h):
    sym = srv._binance_symbol(base)
    s, e = epoch(a) * 1000, epoch(b) * 1000
    d = {}
    d["m5"] = kl_df(bn_pages("/fapi/v1/klines", {"symbol": sym, "interval": "5m"}, s - 40 * 3600e3, e, 1000))
    if need_1h:
        d["h1"] = kl_df(bn_pages("/fapi/v1/klines", {"symbol": sym, "interval": "1h"}, e - 800 * 3600e3, e, 1000))
    if d["m5"] is not None:
        REAL.sleep(0.4)
        oi = bn_pages("/futures/data/openInterestHist", {"symbol": sym, "period": "5m"}, s - 2 * 3600e3, e, 500)
        REAL.sleep(0.4)
        ls = bn_pages("/futures/data/globalLongShortAccountRatio", {"symbol": sym, "period": "5m"}, s - 2 * 3600e3, e, 500)
        fr = bn_pages("/fapi/v1/fundingRate", {"symbol": sym}, s - 48 * 3600e3, e, 100)
        REAL.sleep(0.4)
        d["oi"] = [(int(x["timestamp"]) / 1000, float(x["sumOpenInterest"])) for x in oi]
        d["ls"] = [(int(x["timestamp"]) / 1000, float(x["longShortRatio"])) for x in ls]
        d["fr"] = [(int(x["fundingTime"]) / 1000, float(x["fundingRate"]) * 100) for x in fr]
    return d


def upto(series, t):
    return series[:bisect.bisect_right(series, (t, float("inf")))]


# ---------- 시점 재현 ----------
class Clock:
    now = 0.0
    def time(self):
        return Clock.now
    def __getattr__(self, n):
        return getattr(REAL, n)


class State:
    t = None          # KST naive
    ex = "bithumb"
    data = {}         # (ex, ticker) -> {"h1","m5"}
    fut = {}          # base -> binance data


def closed5(ex, tk):
    d = State.data.get((ex, tk))
    if not d or d.get("m5") is None:
        return None
    m = d["m5"]
    return m.iloc[:m.index.searchsorted(State.t - timedelta(minutes=5), side="right")]


def candle(ex, tk):
    d = State.data.get((ex, tk))
    if not d or d.get("h1") is None:
        return None
    hour = State.t.replace(minute=0, second=0, microsecond=0)
    h = d["h1"]
    h = h.iloc[:h.index.searchsorted(hour, side="left")][["open", "high", "low", "close", "volume"]]
    m = closed5(ex, tk)
    if m is not None:
        part = m.iloc[m.index.searchsorted(hour, side="left"):]
        if len(part):
            row = pd.DataFrame([[part.open.iloc[0], part.high.max(), part.low.min(), part.close.iloc[-1], part.volume.sum()]],
                               index=[hour], columns=h.columns)
            h = pd.concat([h, row])
    return h.iloc[-(800 if ex == "bithumb" else 210):] if len(h) else None


def pct(tk, minutes=30, exchange="bithumb"):
    m = closed5(exchange, tk)
    if m is None or len(m) < 2:
        return 0.0
    i = m.index.searchsorted(m.index[-1] - timedelta(minutes=minutes), side="right") - 1
    old = float(m.close.iloc[max(i, 0)])
    return round((float(m.close.iloc[-1]) / old - 1) * 100, 3) if old > 0 else 0.0


def oi_at(base):
    d = State.fut.get(base) or {}
    x = upto(d.get("oi", []), Clock.now)[-13:]
    if len(x) < 2 or x[0][1] <= 0:
        return (0.0, None)
    return (round((x[-1][1] / x[0][1] - 1) * 100, 2), x[-1][1])


def ls_at(base):
    x = upto((State.fut.get(base) or {}).get("ls", []), Clock.now)
    return round(x[-1][1], 3) if x else None


class Funding:
    def get(self, base, default=None):
        d = State.fut.get(base)
        if not d or d.get("m5") is None:
            return default
        m = d["m5"]
        m = m.iloc[:m.index.searchsorted(State.t - timedelta(minutes=5), side="right")]
        fr = upto(d.get("fr", []), Clock.now)
        return {"funding": round(fr[-1][1], 4) if fr else 0.0,
                "mark_price": float(m.close.iloc[-1]) if len(m) else None}


def day_value(ex, tk):
    m = closed5(ex, tk)
    if m is None:
        return 0.0
    m = m[m.index > State.t - timedelta(hours=24, minutes=5)]
    return float(m["value"].sum()) if "value" in m else float((m.close * m.volume).sum())


def install():
    srv.time = Clock()
    srv.fetch_candlestick = lambda tk, payment_currency="KRW", chart_intervals=None, timeout=10, retries=2: candle("bithumb", tk)
    srv.fetch_candlestick_binance = lambda tk, chart_intervals=None, timeout=10, retries=2: candle("binance", tk)
    srv.get_recent_pct_change = pct
    srv.get_oi_change_1h = oi_at
    srv._bn_cached_oi = oi_at
    srv.get_long_short_ratio = ls_at
    srv._bn_cached_lsr = ls_at
    srv.get_all_funding_rates = lambda: Funding()
    srv._get_bithumb_all_cached = lambda *a, **k: {tk: {"acc_trade_value_24H": day_value("bithumb", tk)}
                                                   for ex, tk in State.data if ex == "bithumb"}
    srv._long_hour = lambda: pd.Timestamp(State.t).floor("h")


def score(ex, tickers):
    fn = srv.process_ticker if ex == "bithumb" else srv.process_ticker_binance
    out = []
    for tk in tickers:
        if ex == "binance":
            srv._latest_binance_ticker_info[tk] = {"quoteVolume": day_value("binance", tk)}
        if closed5(ex, tk) is None or not len(closed5(ex, tk)):
            continue
        r = fn(tk)
        if r:
            out.append(r)
    return out


def replay(ex, rows, gap, tickers):
    start, end = gap
    attr = "current_market_regime" if ex == "bithumb" else "current_market_regime_binance"
    real = {}
    for r in rows:
        if start - timedelta(hours=VALID_H) <= p_ts(r["timestamp"]) <= start:
            real.setdefault(r["timestamp"], {})[r["ticker"]] = r
    stamps = sorted(p_ts(s) for s in real)
    t = start + timedelta(minutes=5)
    while t < end - timedelta(minutes=2):
        stamps.append(t)
        t += timedelta(minutes=5)
    first = real[min(real)] if real else {}
    setattr(srv, attr, next((r["regime"] for r in first.values() if r.get("regime")), "normal"))
    deb = {"candidate": None, "since": 0.0}
    out, errs, same, total, rv, hit = [], [], 0, 0, 0, 0
    for i, t in enumerate(stamps):
        State.t, State.ex, Clock.now = t, ex, epoch(t)
        res = score(ex, tickers)
        if len(res) >= 0.8 * len(tickers) or (ex == "binance" and res):
            raw = srv.detect_market_regime(res)
            new = srv.debounce_regime_value(deb, getattr(srv, attr), raw, now=Clock.now)
            if new != getattr(srv, attr):
                setattr(srv, attr, new)
                if ex == "bithumb":
                    res = score(ex, tickers)
        if res:
            srv.apply_prob_filter(res, ex)
        s = t.strftime("%Y-%m-%d %H:%M:%S")
        if s in real:
            for r in res:
                o = real[s].get(r["ticker"])
                if not o:
                    continue
                try:
                    errs.append(abs(float(r["price"]) / float(o["price_krw"]) - 1) * 100)
                except Exception:
                    pass
                total += 1
                a, b = r.get("verdict") or "", o.get("verdict") or ""
                same += a == b
                if b:
                    rv += 1
                    hit += a == b
        if t > start:
            out.append((s, res))
        if i % 12 == 0:
            say(f"  [{ex}] {s} ({i + 1}/{len(stamps)}) {len(res)}개")
    if total:
        errs.sort()
        say(f"[{ex}] 정확도(공백 직전 {VALID_H}h, {total}행): 가격오차 중앙값 {errs[len(errs) // 2]:.3f}% · "
            f"95% {errs[int(len(errs) * .95)]:.3f}% · 판정 일치 {same / total * 100:.1f}% · 실제 판정 {rv}행 중 재현 {hit}행")
    return out


def signals(src, dst, rows, gap, out):
    """공백 시작 전에 열린 신호의 놓친 구간을 되살리고, 재계산분 → 재개 후 실제 기록 순으로 다시 채운다."""
    if not os.path.exists(os.path.join(DIR, src)):
        return
    start, end = gap
    tr = dc.SignalTracker(os.path.join(DIR, src))
    keep = []
    for e in tr.events:
        if p_ts(e["start"]) > start:
            continue
        t0 = p_ts(e["start"])
        miss = [m for m in str(e.get("missed") or "").split("|") if m]
        back = [m for m in miss if t0 + timedelta(hours=int(m[:-1])) > start]
        if back or e.get("status") == "open":
            e["missed"] = "|".join(m for m in miss if m not in back)
            e["status"] = "open"
        keep.append(e)
    tr.events, tr.path = keep, os.path.join(DIR, dst)
    before = len(keep)
    for s, res in out:
        tr.update(p_ts(s), res)
    gap_new = len(tr.events) - before
    after = {}
    for r in rows:
        if p_ts(r["timestamp"]) >= end:
            try:
                after.setdefault(r["timestamp"], []).append(
                    {"ticker": r["ticker"], "price": float(r["price_krw"]), "verdict": r.get("verdict"),
                     "verdict_reason": r.get("verdict_reason"), "regime": r.get("regime")})
            except Exception:
                pass
    for s in sorted(after):
        tr.update(p_ts(s), after[s])
    tr.save()
    say(f"{dst}: 총 {len(tr.events)}건 (공백 중 재계산 신규 {gap_new}건)")


def run(ex):
    binance = ex == "binance"
    rows = read_log(binance)
    gap = find_gap(rows)
    if not gap:
        say(f"[{ex}] 30분 넘는 공백 없음")
        return
    start, end = gap
    say(f"[{ex}] 공백 {start} ~ {end}")
    tickers = sorted({r["ticker"] for r in rows if start - timedelta(minutes=30) <= p_ts(r["timestamp"]) <= start})
    a = start - timedelta(hours=VALID_H)
    srv._binance_refresh_meta()
    real_fetch = srv.fetch_candlestick
    say(f"[{ex}] {len(tickers)}종목 과거 데이터 받는 중…")
    for n, tk in enumerate(tickers):
        try:
            if binance:
                d = fetch_bn(tk, a, end, True)
                State.data[(ex, tk)] = d
                State.fut[tk] = d
            else:
                State.data[(ex, tk)] = {"h1": real_fetch(tk, chart_intervals="1h", retries=3),
                                        "m5": real_fetch(tk, chart_intervals="5m", retries=3)}
                base = tk.replace("KRW-", "").upper()
                State.fut[base] = fetch_bn(base, a, end, False) if base in srv._binance_meta["symbol"] else {}
                REAL.sleep(0.2)
        except Exception as e:
            say(f"  {tk} 받기 실패: {e}")
        if n % 20 == 0:
            say(f"  {n + 1}/{len(tickers)}")
    ok = [t for t in tickers if (State.data.get((ex, t)) or {}).get("h1") is not None
          and (State.data[(ex, t)].get("m5") is not None) and State.data[(ex, t)]["m5"].index[0] <= a]
    say(f"[{ex}] 데이터 확보 {len(ok)}/{len(tickers)}종목" + ("" if len(ok) == len(tickers)
        else " · 실패: " + ",".join(sorted(set(tickers) - set(ok))[:30])))
    if not ok:
        return
    saved = dict(vars(srv))
    install()
    try:
        out = replay(ex, rows, gap, ok)
    finally:
        for k in ("time", "fetch_candlestick", "fetch_candlestick_binance", "get_recent_pct_change", "get_oi_change_1h",
                  "_bn_cached_oi", "get_long_short_ratio", "_bn_cached_lsr", "get_all_funding_rates",
                  "_get_bithumb_all_cached", "_long_hour"):
            setattr(srv, k, saved[k])
    tag = f"{start:%Y%m%d}_{end:%Y%m%d}_backfill.csv"
    name = ("market_data_log_binance_" if binance else "market_data_log_v3_") + tag
    count = 0
    with open(os.path.join(DIR, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(dc.CSV_HEADER + ["source"])
        for s, res in out:
            for r in res:
                w.writerow(dc._row_from_result(s, r) + ["backfill_5m_replay"])
                count += 1
    say(f"{name}: {len(out)}시점 {count}행")
    suf = "_binance" if binance else ""
    signals(f"signal_outcomes_verdict{suf}.csv", f"signal_outcomes_verdict{suf}_backfill.csv", rows, gap, out)


if __name__ == "__main__":
    say(f"보충 시작 {datetime.now():%Y-%m-%d %H:%M:%S}")
    for ex in ("bithumb", "binance"):
        try:
            run(ex)
        except Exception:
            say(f"[{ex}] 실패:\n{traceback.format_exc()}")
    say(f"끝 {datetime.now():%Y-%m-%d %H:%M:%S}")
