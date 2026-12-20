# -*- coding: utf-8 -*-
"""
binance_backtest18.py
---------------------
[2026-12-18 신설, 사용자 요청] 바이낸스 V3 숏 '변동성(ATR) 순위 상위 N% 제외'를 현재 라이브 설정에서 다시 확인.
현재 라이브(12/18 12:00 합의): 상장 600일↑ · ATR<3 · 7일<+50% · exp4<-0.5 · p_up<0.50 · 진입식 mkt_r24<=2.302 ·
$30(강한숏 $60)·3배·48h · 비용 -4.2% · -60%에서 물타기 1회 · 순익절 +48% · 수익유지 컷(15%/3%p).
ATR 순위 = 같은 시각 대상(1-300위) 안 atr_pct 순위(%).
"""
import os, sys, json, time
from datetime import datetime
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import binance_backtest2 as b2  # noqa: E402
import binance_backtest3 as b3  # noqa: E402
import binance_backtest4 as b4  # noqa: E402
import binance_backtest8 as b8  # noqa: E402
import binance_backtest9 as b9  # noqa: E402
import binance_backtest14 as b14  # noqa: E402
import binance_backtest15 as b15  # noqa: E402
from strategy_rules import short_tuning  # noqa: E402

log = b2.log
CUT, AGE, ATR_MAX, RULE = -0.5, 600, 3.0, 'mkt_r24 <= 2.302'


def main():
    t0 = time.time()
    pup_max, tp = short_tuning(SCRIPT_DIR)
    with open(os.path.join(b2.BIN_DIR, '_symbols.json'), encoding='utf-8') as f:
        sym = json.load(f)
    onboard = {m['coin']: pd.Timestamp(int(m['onboard']), unit='ms') + pd.Timedelta(hours=9) for m in sym.values() if m.get('onboard')}
    sub = b3.fetch_subtypes()
    meme_set = {c for c, v in sub.items() if any('meme' in str(x).lower() for x in v)}
    bf = b2.load_dir(b2.BIN_DIR, 'binance_*_1h.csv')
    end = max(d.index[-1] for d in bf.values())
    test_start = (end.normalize() - pd.DateOffset(months=12)).replace(day=1)
    split = test_start + pd.DateOffset(months=6)
    log(f"바이낸스 {len(bf)}종목 · 시험 {test_start:%Y-%m-%d}~{end:%Y-%m-%d} · p_up<{pup_max} · 순익절 {tp}%")
    M = b4.daily_metrics(bf)
    P = b14.get_preds(bf, onboard, meme_set, M, test_start, end)
    uni = b8.band_universe(M, onboard, meme_set, *b14.FULL)
    P = P[b3.membership_mask(P['ts'], P['ticker'].values, uni)].reset_index(drop=True)
    P['atr_rk'] = P.groupby('ts')['atr_pct'].rank(pct=True)
    b3.EXP4_MAX = CUT
    ev = b14.events(P, 'short', age_min=AGE, atr_max=ATR_MAX, entry_rule=RULE, p_up_max=pup_max)
    rk = P.set_index(['ts', 'ticker'])['atr_rk']
    erk = {(e[0], e[1]): float(rk.loc[(e[0], e[1])]) for e in ev}
    tests = [('L0 현재 라이브 그대로', ev)]
    for q in (0.97, 0.95, 0.90):
        tests.append((f'L{int(round((1 - q) * 100))} ATR 순위 상위 {int(round((1 - q) * 100))}% 제외', [e for e in ev if erk[(e[0], e[1])] <= q]))
    for a in (2.5, 2.0):
        tests.append((f'A{a:g} ATR {a:g}% 이상 제외(절대값)', [e for e in ev if e[5] < a]))
    runs = []
    for name, evs in tests:
        tr = b15.run_side_exit(evs, bf, 'short', 0.7, take_profit_pct=tp, loss_add=True, trail=(15.0, 3.0))
        s = b2.stats(tr, split)
        dd = b9.max_dd(tr)
        runs.append((name, s, dd, tr))
        log(f"{name}: {s['n']}건 ${s['pnl']:+,.0f} (앞 {s['h1']:+,.0f} / 뒤 {s['h2']:+,.0f}) 건당 {s['roi']:+.1f}% 청산 {s['liq']} 낙폭 ${dd:+,.0f}")
    os.makedirs(b2.REPORT_DIR, exist_ok=True)
    pd.concat([r[3].assign(run=r[0]) for r in runs if not r[3].empty]).to_csv(
        os.path.join(b2.REPORT_DIR, 'binance_backtest18_trades.csv'), index=False, encoding='utf-8-sig')
    L = [f"# 바이낸스 V3 숏 — ATR 순위 상위 제외, 현재 라이브 설정 재확인 ({datetime.now():%Y-%m-%d %H:%M})", "",
         f"시험 {test_start:%Y-%m-%d}~{end:%Y-%m-%d} (앞/뒤 나눔 {split:%Y-%m-%d}) · 상장 {AGE}일↑·ATR<{ATR_MAX:g}·exp4<{CUT}·p_up<{pup_max}·진입식 {RULE} · "
         f"$30(강한숏 $60)·3배·48h·비용 -4.2%·-60% 물타기 1회·순익절 +{tp:g}%·수익유지 15%/3%p", "",
         "| 시험 | 진입 | 승률 | 건당 ROI | 청산 | $손익(1년) | 앞/뒤 6개월 | 최악월 | 마이너스 달 | 최대 낙폭 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s, dd, tr in runs:
        if s['n']:
            L.append(f"| {name} | {s['n']} | {s['win']:.0f}% | {s['roi']:+.1f}% | {s['liq']} ({s['liqp']:.1f}%) | ${s['pnl']:+,.0f} | "
                     f"${s['h1']:+,.0f} / ${s['h2']:+,.0f} | ${s['worst']:+,.0f} | {s['mneg']}/{s['mon']} | ${dd:+,.0f} |")
    L += ["", f"소요 {time.time() - t0:.0f}초"]
    out = os.path.join(b2.REPORT_DIR, f"binance_backtest18_{datetime.now():%Y%m%d}.md")
    with open(out, 'w', encoding='utf-8') as f:
        f.write("\n".join(L) + "\n")
    log(f"결과 저장: {out}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
