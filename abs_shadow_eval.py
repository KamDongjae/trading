# -*- coding: utf-8 -*-
"""abs_shadow_log.csv 를 24시간 뒤 실제 가격과 맞춰서 B 모델이 실시간에서도 맞는지 평가. 결과: reports/abs_shadow_eval.md"""
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(BASE, 'reports', 'abs_shadow_log.csv')
OUT = os.path.join(BASE, 'reports', 'abs_shadow_eval.md')
COST, TOP = 0.15, 10

L = pd.read_csv(LOG, parse_dates=['ts']).drop_duplicates(['ts', 'ticker'])
fut = L[['ts', 'ticker', 'close']].copy()
fut['ts'] -= pd.Timedelta(hours=24)
D = L.merge(fut.rename(columns={'close': 'c24'}), on=['ts', 'ticker'])
D['fh'] = (D.c24 / D.close - 1) * 100
D = D[np.isfinite(D.fh)]
lines = [f"# B 모델 실시간 기록 평가", "", f"기록 {L.ts.min()} ~ {L.ts.max()} ({L.ts.nunique()}시간봉)"]
if D.empty:
    lines.append("\n아직 24시간 지난 기록이 없음.")
else:
    D['conf'] = (D.p_up - .5).abs()
    D['side'] = np.sign(D.p_up - .5)
    top = D[D.conf.groupby(D.ts).rank(ascending=False, method='first') <= TOP].copy()
    top['net'] = top.side * top.fh - COST
    top['week'] = top.ts.dt.to_period('W').astype(str)

    def pct(x):
        return "-" if len(x) == 0 else f"{100 * np.mean(x):.1f}%"

    def row(name, d):
        a, b = d[d.side > 0], d[d.side < 0]
        net = d.side * d.fh - COST
        return (f"| {name} | {d.ts.nunique()} | {len(a)} | {pct(a.fh > 0)} | {len(b)} | {pct(b.fh < 0)} | {net.mean():+.2f}% |")

    head = ["| 구분 | 시간봉 수 | 롱 수 | 롱→실제 + | 숏 수 | 숏→실제 - | 1회 평균(수수료 후) |", "|---|---|---|---|---|---|---|"]
    lines += [f"\n평가 가능 {D.ts.nunique()}시간봉, 수수료 {COST}% 차감, 펀딩·슬리피지 제외", "",
              f"## 매시 가장 확신하는 {TOP}종목", ""] + head + [row("B 전체", top)]
    lines += ["", "참고: 같은 기간 전 종목 24h 평균 수익 " + f"{D.fh.mean():+.2f}%", "", "## 주별", "", "| 주 | 시간봉 | 1회 평균 | 시장 24h 평균 |", "|---|---|---|---|"]
    mk = D.assign(week=D.ts.dt.to_period('W').astype(str)).groupby('week').fh.mean()
    for w, q in top.groupby('week'):
        lines.append(f"| {w} | {q.ts.nunique()} | {q.net.mean():+.2f}% | {mk[w]:+.2f}% |")
open(OUT, 'w', encoding='utf-8').write("\n".join(lines) + "\n")
print("\n".join(lines))
