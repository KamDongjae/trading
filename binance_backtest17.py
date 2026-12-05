# -*- coding: utf-8 -*-
"""
binance_backtest17.py
---------------------
[2026-12-05 신설, 사용자 요청] 새 숏 과열 점수(sv2) + 급등(스퀴즈) 컷을 V3 숏 판정에 붙였을 때 1년 $ 비교.
기준 S0 = bt16 -0.5(현재 서버, 비용 -4.2%, 327건 +$837이면 검산 통과).
sv2 = 같은 시각 대상(1-300위) 안 순위(%) 평균: RSI, BB%, EMA20 이격, 24h·72h 시장대비 상승률. ATR 상위 10% -15점, 하위 20% -10점 (0~100, 높을수록 과열).
급등 컷 = ATR 순위 상위 10% 또는 72h 시장대비 +20% 초과.
(12/05 결과: V3 숏 판정 327건의 sv2 순위 중앙값 95% — V3가 이미 과열 코인만 잡고 있어 sv2 필터는 거의 안 걸림)
결과: reports/binance_backtest17_YYYYMMDD.md, reports/binance_backtest17_trades.csv
"""
import os, sys, json, time
from datetime import datetime
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import binance_backtest2 as b2  # noqa: E402
import binance_backtest3 as b3  # noqa: E402
import binance_backtest4 as b4  # noqa: E402
import binance_backtest8 as b8  # noqa: E402
import binance_backtest9 as b9  # noqa: E402
import binance_backtest12 as b12  # noqa: E402
import binance_backtest14 as b14  # noqa: E402

log = b2.log
ENTRY_COST, EXIT_PCT = 0.021, 0.7


def add_sv2(P, bf):
    rows = []
    for tk, d in bf.items():
        c = d['close']
        m, sd = c.rolling(20).mean(), c.rolling(20).std()
        e20 = c.ewm(span=20).mean()
        rows.append(pd.DataFrame({'ts': d.index, 'ticker': tk, 'bb': ((c - (m - 2 * sd)) / (4 * sd) * 100).values,
                                  'px_e20': ((c / e20 - 1) * 100).values, 'r72': ((c / c.shift(72) - 1) * 100).values}))
    F = pd.concat(rows)
    P = P.merge(F, on=['ts', 'ticker'], how='left')
    g = P.groupby('ts')
    P['xr24'] = P['r24'] - g['r24'].transform('mean')
    P['xr72'] = P['r72'] - g['r72'].transform('mean')
    Z = pd.concat([g[c].rank(pct=True) for c in ('rsi', 'bb', 'px_e20', 'xr24', 'xr72')], axis=1).mean(axis=1)
    P['atr_rk'] = g['atr_pct'].rank(pct=True)
    P['sv2'] = 100 * (Z - np.where(P['atr_rk'] > 0.9, 0.15, 0) - np.where(P['atr_rk'] < 0.2, 0.10, 0))
    P['sv2_rk'] = P.groupby('ts')['sv2'].rank(pct=True)
    P['squeeze'] = (P['atr_rk'] > 0.9) | (P['xr72'] > 20)
    return P


def run(events_, frames, lev_of=None):
    """bt15.run_side_exit(숏, 정리 0.7%)와 같음 + 이벤트별 레버리지(2배면 청산선 48%, 비용 2/3)."""
    trades, hold_until, liq_until = [], {}, {}
    never = pd.Timestamp('1900-01-01')
    for e in sorted(events_, key=lambda e: (e[0], e[3], e[1])):
        ts, tk, sd, exp4 = e[0], e[1], e[2], e[3]
        if ts < hold_until.get(tk, never) or ts < liq_until.get(tk, never):
            continue
        lev = lev_of(e) if lev_of else 3
        liq_move = 1.0 / lev - 0.02
        cost = (ENTRY_COST + 3 * EXIT_PCT / 100.0) * lev / 3
        d = frames[tk]
        i = d.index.get_loc(ts)
        px = float(d['close'].iloc[i])
        fut = d.iloc[i + 1:i + 1 + b3.HOLD_H]
        if len(fut) < b3.HOLD_H:
            continue
        amt = b3.USD * (b3.STRONG_MULT if exp4 <= b3.STRONG_EXP4 else 1.0)
        mv = fut['high'] / px - 1
        adv = float(mv.max())
        liq = adv >= liq_move
        if liq:
            roi = -0.9
            ex = fut.index[(mv >= liq_move).values][0]
            liq_until[tk] = ex + pd.Timedelta(hours=b3.LIQ_BLOCK_H)
        else:
            roi = lev * -(fut['close'].iloc[-1] / px - 1) - cost
            ex = fut.index[-1]
        hold_until[tk] = ex
        trades.append({'ts': ts, 'exit_ts': ex, 'ticker': tk, 'side': 'short', 'lev': lev, 'amount': amt, 'exp4': round(exp4, 2),
                       'max_adverse_pct': round(adv * 100, 1), 'liq': liq, 'roi': round(roi, 4), 'pnl': round(roi * amt, 2)})
    return pd.DataFrame(trades)


def sv2_events(P, top):
    """sv2 순위가 상위 top(%) 안으로 새로 들어올 때 숏(가드·시장반등 대기는 V3와 같게, exp4 대신 -0.5로 기록=기본 $30)."""
    gd = (P['age_d'] >= b14.AGE_MIN) & (P['atr_pct'] < b14.ATR_MAX) & (P['r168'] < b14.R7_MAX)
    raw = (P['sv2_rk'] >= 1 - top) & ~P['squeeze'] & gd & ~(P['mkt_r4'] >= b3.MKT_R4_BLOCK)
    Q = P.loc[:, ['ts', 'ticker']].assign(raw=raw.values).sort_values(['ticker', 'ts'])
    prev = Q.groupby('ticker')['raw'].shift(1, fill_value=False)
    new = Q[Q['raw'] & ~prev]
    return [(r.ts, r.ticker, 'short', -0.5) for r in new.itertuples(index=False)]


def main():
    t0 = time.time()
    with open(os.path.join(b2.BIN_DIR, '_symbols.json'), encoding='utf-8') as f:
        sym = json.load(f)
    onboard = {m['coin']: pd.Timestamp(int(m['onboard']), unit='ms') + pd.Timedelta(hours=9) for m in sym.values() if m.get('onboard')}
    sub = b3.fetch_subtypes()
    meme_set = {c for c, v in sub.items() if any('meme' in str(x).lower() for x in v)}
    bf = b2.load_dir(b2.BIN_DIR, 'binance_*_1h.csv')
    end = max(d.index[-1] for d in bf.values())
    test_start = (end.normalize() - pd.DateOffset(months=12)).replace(day=1)
    split = test_start + pd.DateOffset(months=6)
    log(f"바이낸스 {len(bf)}종목 · 시험 {test_start:%Y-%m-%d}~{end:%Y-%m-%d}")
    M = b4.daily_metrics(bf)
    P = b14.get_preds(bf, onboard, meme_set, M, test_start, end)
    uni = b8.band_universe(M, onboard, meme_set, *b14.FULL)
    P = P[b3.membership_mask(P['ts'], P['ticker'].values, uni)].reset_index(drop=True)
    P = add_sv2(P, bf)
    log(f"sv2 계산 {len(P):,}행")
    ev = b14.events(P, 'short')
    key = P.set_index(['ts', 'ticker'])[['sv2', 'sv2_rk', 'atr_rk', 'xr72', 'squeeze']]
    info = {(e[0], e[1]): key.loc[(e[0], e[1])] for e in ev}
    def keep(cond):
        return [e for e in ev if cond(info[(e[0], e[1])])]
    tests = [
        ('S0 V3 숏 그대로(현재)', ev, None),
        ('A1 V3 + sv2 상위 50%', keep(lambda r: r.sv2_rk >= 0.5), None),
        ('A2 V3 + sv2 상위 30%', keep(lambda r: r.sv2_rk >= 0.7), None),
        ('A3 V3 + sv2 상위 10%', keep(lambda r: r.sv2_rk >= 0.9), None),
        ('B1 V3 + 급등컷(ATR 상위10%·72h +20%↑ 제외)', keep(lambda r: not r['squeeze']), None),
        ('B2 V3 + 72h +20%↑만 제외', keep(lambda r: not r.xr72 > 20), None),
        ('B3 V3 + 급등컷 대신 그 건은 2배', ev, lambda e: 2 if info[(e[0], e[1])]['squeeze'] else 3),
        ('E1 V3 + ATR 순위 상위 5% 제외', keep(lambda r: r['atr_rk'] <= 0.95), None),
        ('E2 V3 + ATR 순위 상위 5%는 2배', ev, lambda e: 2 if info[(e[0], e[1])]['atr_rk'] > 0.95 else 3),
        ('C1 V3 + sv2 상위 50% + 급등컷', keep(lambda r: r.sv2_rk >= 0.5 and not r['squeeze']), None),
        ('C2 V3 + sv2 상위 30% + 급등컷', keep(lambda r: r.sv2_rk >= 0.7 and not r['squeeze']), None),
        ('D1 sv2 단독 상위 2% 신규진입(+가드·급등컷)', sv2_events(P, 0.02), None),
        ('D2 sv2 단독 상위 1% 신규진입(+가드·급등컷)', sv2_events(P, 0.01), None),
    ]
    runs = []
    for name, evs, lev_of in tests:
        tr = run(evs, bf, lev_of)
        s = b2.stats(tr, split)
        dd = b9.max_dd(tr)
        runs.append((name, len(evs), s, dd, tr))
        log(f"{name}: 판정 {len(evs)} · {s['n']}건 ${s['pnl']:+,.0f} (앞 {s['h1']:+,.0f} / 뒤 {s['h2']:+,.0f}) 건당 {s['roi']:+.1f}% 청산 {s['liq']} 낙폭 ${dd:+,.0f}")
    os.makedirs(b2.REPORT_DIR, exist_ok=True)
    pd.concat([r[4].assign(run=r[0]) for r in runs if not r[4].empty]).to_csv(
        os.path.join(b2.REPORT_DIR, 'binance_backtest17_trades.csv'), index=False, encoding='utf-8-sig')
    L = [f"# 바이낸스 숏 — 새 과열 점수(sv2) + 급등 컷 비교 ({datetime.now():%Y-%m-%d %H:%M})", "",
         f"시험 {test_start:%Y-%m-%d}~{end:%Y-%m-%d} (앞/뒤 나눔 {split:%Y-%m-%d}) · 대상 1-300위 · $30(강한숏 $60)·3배·48h·청산 31.3%(7일 차단) · 비용 -4.2%",
         "sv2 = RSI·BB%·EMA20 이격·24h·72h 시장대비 상승률의 같은 시각 순위 평균(ATR 상위10% -15, 하위20% -10). 급등컷 = ATR 순위 상위 10% 또는 72h 시장대비 +20% 초과", "",
         "| 시험 | 진입 | 월평균 | 승률 | 건당 ROI | 청산 | $손익(1년) | 앞/뒤 6개월 | 최악월 | 마이너스 달 | 최대 낙폭 | 통과 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, nev, s, dd, tr in runs:
        if not s['n']:
            continue
        ok = s['h1'] > 0 and s['h2'] > 0 and s['liqp'] <= 6
        L.append(f"| {name} | {s['n']} | {s['n'] / 12:.0f} | {s['win']:.0f}% | {s['roi']:+.1f}% | {s['liq']} ({s['liqp']:.1f}%) | ${s['pnl']:+,.0f} | "
                 f"${s['h1']:+,.0f} / ${s['h2']:+,.0f} | ${s['worst']:+,.0f} | {s['mneg']}/{s['mon']} | ${dd:+,.0f} | {'✅' if ok else '❌'} |")
    L += ["", "S0가 327건 +$837(bt16 -0.5)이면 검산 통과. 통과 = 앞·뒤 6개월 모두 + 이고 청산 6% 이하.", "", f"소요 {time.time() - t0:.0f}초"]
    out = os.path.join(b2.REPORT_DIR, f"binance_backtest17_{datetime.now():%Y%m%d}.md")
    with open(out, 'w', encoding='utf-8') as f:
        f.write("\n".join(L) + "\n")
    log(f"결과 저장: {out}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
