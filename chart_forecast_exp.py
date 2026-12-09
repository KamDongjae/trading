# -*- coding: utf-8 -*-
"""
chart_forecast_exp.py
---------------------
[2026-12-07 신설, 사용자 요청] chart_forecast 정확도 개선 실험 1~4 (chart_forecast.md '다음 단계').
  1(A) 라벨: 절대 z(기존) vs 시장대비 z
  2(B) 급등·급락 기준: 같은 시각 시장대비 순위 상·하위 10% (분위수)
  3(C) 예측 구간 H = 4 / 12 / 24
  4(D) 피처 그룹: 지표만 / 차트모양만 / 둘 다
데이터셋은 한 번 만들어 캐시(--cache 경로). 학습은 4시간 간격 행만(속도), 홀드아웃은 마지막 60일 전부.
결과: reports/chart_forecast_exp.md (실험마다 한 줄씩 바로 추가)
사용: python chart_forecast_exp.py --cache <pkl 경로>
현재 모델과 62피처 기준 비교: python chart_forecast_exp.py --hourly-compare
"""
import os, sys, time, argparse
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import prob_model as pm  # noqa: E402
import chart_forecast as cf  # noqa: E402

HS = (4, 12, 24)
OUT = os.path.join(SCRIPT_DIR, "reports", "chart_forecast_exp.md")


def build(cache):
    if os.path.exists(cache):
        return pd.read_pickle(cache)
    frames = pm._load_history(pm.BINANCE_HISTORY_DIR, with_value=True)
    keep = pm._binance_keep(frames)
    out = []
    for tk, d in frames.items():
        mk = keep[tk].reindex(d.index).fillna(False).astype(bool).values
        if not mk.any():
            continue
        f = cf.frame_rows(d, tk, label=False, indicators=True)
        for h in HS:
            f[f'fh{h}'] = (d['close'].shift(-h) / d['close'] - 1) * 100
        f = f[mk]
        out.append(f.astype({c: 'float32' for c in f.columns if f[c].dtype == 'float64'}))
    X = pm.add_cross_section(cf.finish(out))
    for h in HS:
        X[f'rel{h}'] = (X[f'fh{h}'] - X.groupby('ts')[f'fh{h}'].transform('mean')).astype('float32')
    X.to_pickle(cache)
    return X


def label(X, h, kind):
    fh, rel, atr = X[f'fh{h}'], X[f'rel{h}'], X['atr_pct'] * np.sqrt(h)
    if kind == 'abs_z':
        z = fh / atr
    elif kind == 'rel_z':
        z = rel / atr
    else:  # rel_q: 같은 시각 시장대비 순위
        r = rel.groupby(X['ts']).rank(pct=True)
        return pd.Series(np.select([r <= 0.1, r <= 0.5, r <= 0.9], [0, 1, 2], 3), index=X.index).where(rel.notna())
    return pd.Series(np.select([z < -1, z < 0, z <= 1], [0, 1, 2], 3), index=X.index).where(z.notna())


def evaluate(P, T, y, h):
    rel, fh = T[f'rel{h}'].values, T[f'fh{h}'].values
    s = P[:, 3] - P[:, 0]
    top, bot = s >= np.quantile(s, 0.95), s <= np.quantile(s, 0.05)
    up = y >= 2
    pup = P[:, 2] + P[:, 3]
    ic = pd.DataFrame({'ts': T['ts'].values, 's': s, 'rel': rel}).groupby('ts').apply(
        lambda g: g['s'].rank().corr(g['rel'].rank()) if len(g) > 10 else np.nan).mean()
    return {
        'acc4': np.mean(P.argmax(1) == y), 'base4': np.bincount(y, minlength=4).max() / len(y),
        'dir': np.mean((pup > 0.5) == up), 'base_dir': max(up.mean(), 1 - up.mean()),
        'top_rel': rel[top].mean(), 'bot_rel': rel[bot].mean(), 'spread': rel[top].mean() - rel[bot].mean(),
        'top_fh': fh[top].mean(), 'bot_fh': fh[bot].mean(), 'ic': ic,
    }


def run(X, name, h, kind, feats):
    t0 = time.time()
    y = label(X, h, kind)
    ok = y.notna()
    cut = X['ts'].max() - pd.Timedelta(days=cf.HOLDOUT_DAYS)
    tr = ok & (X['ts'] < cut - pd.Timedelta(hours=max(HS))) & (X['ts'].dt.hour % 4 == 0)
    te = ok & (X['ts'] >= cut)
    m = pm._new_model()
    m.fit(X.loc[tr, feats], y[tr].astype(int))
    T = X[te]
    r = evaluate(m.predict_proba(T[feats]), T, y[te].astype(int).values, h)
    line = (f"| {name} | {kind} | {h} | {len(feats)} | {r['acc4']:.3f} ({r['base4']:.3f}) | {r['dir']:.3f} ({r['base_dir']:.3f}) "
            f"| {r['top_rel']:+.2f} / {r['bot_rel']:+.2f} | **{r['spread']:+.2f}** | {r['top_fh']:+.2f} / {r['bot_fh']:+.2f} "
            f"| {r['ic']:+.3f} | {time.time() - t0:.0f}s |")
    print(line, flush=True)
    with open(OUT, 'a', encoding='utf-8') as fp:
        fp.write(line + "\n")
    return r


def compare_hourly():
    """같은 시각과 종목에서 기준 모델과 현재 모델을 시간순으로 비교한다."""
    X = cf.build_dataset(context=True, dense_days=150)
    ts = X['ts']
    end = ts.max().floor('D') + pd.Timedelta(days=1)
    sample = cf._sample_hours(ts.dt.hour, ts.dt.dayofyear)
    for start_days, end_days in ((150, 120), (120, 90), (90, 60), (60, 0)):
        start = end - pd.Timedelta(days=start_days)
        stop = end - pd.Timedelta(days=end_days)
        tr = sample & ts.lt(start - cf.H * cf.HOUR)
        test = X.loc[ts.ge(start) & ts.lt(stop)]
        print(f"\n검증 {start:%Y-%m-%d}~{stop:%Y-%m-%d} (종료일 제외)", flush=True)
        base = pm._new_model().fit(X.loc[tr, cf.BASE_FEATURES], X.loc[tr, 'y'])
        cf.report(base, test, "기준", cf.BASE_FEATURES, short_signal_p=0.48)
        recent = tr & ts.ge(start - pd.Timedelta(days=cf.FIT_DAYS))
        model = cf._new_model().fit(X.loc[recent, cf.FEATURES], X.loc[recent, 'y'])
        cf.report(model, test, "현재", cf.FEATURES, balance=True, short_signal_p=cf.SHORT_SIGNAL_P)


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cache')
    mode.add_argument('--hourly-compare', action='store_true')
    a = ap.parse_args()
    if a.hourly_compare:
        compare_hourly()
        return
    t0 = time.time()
    X = build(a.cache)
    print(f"데이터 {len(X):,}행, {time.time() - t0:.0f}s", flush=True)
    with open(OUT, 'w', encoding='utf-8') as fp:
        fp.write(f"# chart_forecast 실험 ({time.strftime('%Y-%m-%d %H:%M')}, 데이터 {len(X):,}행, 홀드아웃 {cf.HOLDOUT_DAYS}일)\n\n"
                 "정확도 괄호 = 기준선. top/bot = 급등-급락 점수 상·하위 5%의 H시간 시장대비 평균수익%. "
                 "spread = top-bot. fh = 절대수익%. IC = 시각별 순위상관 평균.\n\n"
                 "| 실험 | 라벨 | H | 피처수 | 4분류 | 방향 | top/bot rel | spread | top/bot fh | IC | 시간 |\n"
                 "|---|---|---|---|---|---|---|---|---|---|---|\n")
    F = pm.FEATURES + cf.SHAPE_FEATS   # 실험 당시 "전부" (cf.FEATURES 는 이후 차트만으로 바뀜)
    res = {}
    # 1(A)
    res['abs_z'] = run(X, '1 기준', 4, 'abs_z', F)
    res['rel_z'] = run(X, '1 시장대비', 4, 'rel_z', F)
    # 2(B)
    res['rel_q'] = run(X, '2 분위수', 4, 'rel_q', F)
    best = max(res, key=lambda k: res[k]['spread'])
    # 3(C)
    hres = {4: res[best]}
    for h in (12, 24):
        hres[h] = run(X, '3 H', h, best, F)
    bh = max(hres, key=lambda k: hres[k]['spread'] / np.sqrt(k))  # 시간당 효율로 비교
    # 4(D)
    run(X, '4 지표만', bh, best, pm.FEATURES)
    run(X, '4 차트만', bh, best, cf.SHAPE_FEATS)
    with open(OUT, 'a', encoding='utf-8') as fp:
        fp.write(f"\n선택: 라벨 {best}, H {bh} (spread/√H 기준). 총 {time.time() - t0:.0f}s\n")
    print(f"선택: {best}, H={bh}", flush=True)


if __name__ == '__main__':
    main()
