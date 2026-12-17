# -*- coding: utf-8 -*-
"""24시간 뒤 +/- 를 맞힐 수 있는지 과거 검증 (읽기 전용, 기존 모델·자동진입 안 건드림).
  A 현재 방식 : 시장대비 4분류 → 상승+급등 > 50% 면 롱
  B 직접 학습 : 라벨을 '24h 뒤 +냐 -냐' 로 바꿔 학습
  C 합산      : 시장 평균 24h 예측 + 시장대비 예측 → 부호
최근 120일을 30일씩 4구간, 각 구간 직전 365일로만 학습(24h 간격 둠). 결과: reports/abs_direction_test.md
"""
import os, sys, time
import numpy as np, pandas as pd
import chart_forecast as cf
from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR

FOLDS, FOLD_DAYS, COST, TOP = 4, 30, 0.15, 10
kw = dict(learning_rate=0.05, max_leaf_nodes=31, early_stopping=False, random_state=0)
MF = ['market24', 'market72', 'market_breadth', 'btc24', 'btc72']

def say(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)

say("데이터 읽는 중 (몇 분)")
X = cf.build_dataset(context=True, dense_days=FOLDS * FOLD_DAYS, days=cf.FIT_DAYS + FOLDS * FOLD_DAYS + 2)
F = cf.FEATURES
ts = X['ts']
end = ts.max() + pd.Timedelta(hours=1)
sample = cf._sample_hours(ts.dt.hour, ts.dt.dayofyear)
parts = []
for i in range(FOLDS):
    a = end - pd.Timedelta(days=FOLD_DAYS * (FOLDS - i))
    b = a + pd.Timedelta(days=FOLD_DAYS)
    tr = X.loc[sample & ts.ge(a - pd.Timedelta(days=cf.FIT_DAYS)) & ts.lt(a - pd.Timedelta(hours=cf.H))]
    te = X.loc[ts.ge(a) & ts.lt(b)]
    if len(tr) < 1000 or te.empty:
        say(f"구간 {i+1} 데이터 부족, 건너뜀"); continue
    say(f"구간 {i+1}/{FOLDS}  {a:%m-%d}~{b:%m-%d}  학습 {len(tr):,} / 평가 {len(te):,}")
    F = [c for c in cf.FEATURES if tr[c].nunique() > 1]
    out = te[['ts', 'ticker', 'fh']].copy()
    out['fold'] = f"{a:%m-%d}~{b:%m-%d}"
    m = HC(max_iter=cf.FIT_ITERATIONS, **kw).fit(tr[F], tr['y'])
    out['A'] = m.predict_proba(te[F])[:, 2:].sum(axis=1) - 0.5
    say("  A 끝")
    m = HC(max_iter=cf.FIT_ITERATIONS, **kw).fit(tr[F], tr['fh'] > 0)
    out['B'] = m.predict_proba(te[F])[:, 1] - 0.5
    say("  B 끝")
    rel = HR(max_iter=cf.FIT_ITERATIONS, **kw).fit(tr[F], tr['rel'].clip(-30, 30))
    g = tr.groupby('ts'); mtr = g[MF].first(); my = g['fh'].mean().clip(-20, 20)
    M = [c for c in MF if mtr[c].nunique() > 1]
    mk = HR(max_iter=60, max_depth=3, learning_rate=0.03, min_samples_leaf=100,
            early_stopping=False, random_state=0).fit(mtr[M], my)
    out['C'] = mk.predict(te[M]) + rel.predict(te[F])
    say("  C 끝")
    parts.append(out)
if not parts:
    sys.exit("평가할 구간이 없음")
R = pd.concat(parts, ignore_index=True)

def pct(x):
    return "-" if len(x) == 0 else f"{100 * np.mean(x):.1f}%"

def row(name, d, side):
    L, S = d.fh[side > 0], d.fh[side < 0]
    net = np.sign(side) * d.fh - COST
    return (f"| {name} | {len(L):,} | {pct(L > 0)} | {len(S):,} | {pct(S < 0)} | "
            f"{pct(np.sign(side) * d.fh > 0)} | {net.mean():+.2f}% |")

head = ["| 방식 | 롱 수 | 롱→실제 + | 숏 수 | 숏→실제 - | 전체 적중 | 1회 평균(수수료 후) |", "|---|---|---|---|---|---|---|"]
names = {'A': 'A 현재(시장대비)', 'B': 'B +/- 직접', 'C': 'C 시장+상대'}
L = [f"# 24h +/- 예측 검증", "",
     f"평가 {R.ts.min():%Y-%m-%d} ~ {R.ts.max():%Y-%m-%d}, {len(R):,}행, 수수료 {COST}% 차감, 펀딩·슬리피지 제외",
     "", "## 전부 진입", ""] + head
L.append(row('기준: 무조건 롱', R, pd.Series(1, R.index)))
L.append(row('기준: 무조건 숏', R, pd.Series(-1, R.index)))
for k in 'ABC':
    L.append(row(names[k], R, np.sign(R[k])))
L += ["", f"## 매시 가장 확신하는 {TOP}종목만", ""] + head
for k in 'ABC':
    d = R.loc[R[k].abs().groupby(R.ts).rank(ascending=False, method='first') <= TOP]
    L.append(row(names[k], d, np.sign(d[k])))
L += ["", f"## 구간별 1회 평균 (확신 {TOP}종목, 수수료 후)", "",
      "| 구간 | 시장 평균 24h | A | B | C |", "|---|---|---|---|---|"]
for f, q in R.groupby('fold', sort=False):
    c = []
    for k in 'ABC':
        d = q.loc[q[k].abs().groupby(q.ts).rank(ascending=False, method='first') <= TOP]
        c.append(f"{(np.sign(d[k]) * d.fh - COST).mean():+.2f}%")
    L.append(f"| {f} | {q.fh.mean():+.2f}% | " + " | ".join(c) + " |")
os.makedirs(os.path.join(cf.SCRIPT_DIR, 'reports'), exist_ok=True)
path = os.path.join(cf.SCRIPT_DIR, 'reports', 'abs_direction_test.md')
open(path, 'w', encoding='utf-8').write("\n".join(L) + "\n")
print("\n" + "\n".join(L))
say(f"저장: {path}")
