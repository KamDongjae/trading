# -*- coding: utf-8 -*-
"""
chart_forecast.py
-----------------
[2026-12-07 신설, 사용자 요청] 바이낸스 1h봉 차트 모양(수치화) + 현재 지표 → 다음 H시간 방향 4분류 예측.
  클래스: 같은 시각 코인들 중 H시간 '시장대비' 수익 순위  0 급락(하위10%) / 1 하강(~50%) / 2 상승(~90%) / 3 급등(상위10%)
  차트 수치화: 최근 24봉 종가변화, 최근 6봉 몸통·윗꼬리·아랫꼬리·거래량비 (모두 ATR로 나눠 코인 간 비교 가능)
  피처: 차트 모양만. 지표(prob_model)를 섞으면 walk-forward 4구간 중 일부에서 spread 가 뒤집혀 뺌
        (reports/chart_forecast_exp.md, reports/chart_forecast_robust_log.txt, chart_forecast.md 참고)

사용:
  python chart_forecast.py            # history_binance 로 학습 + 마지막 60일 홀드아웃 정확도 → models/chart_forecast.pkl
  python chart_forecast.py --live     # 바이낸스 거래대금 상위 코인 실시간 예측 표
"""
import os, sys, json, pickle, argparse
from types import SimpleNamespace
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import prob_model as pm  # noqa: E402

MODEL_PATH = os.path.join(pm.MODEL_DIR, "chart_forecast.pkl")
LITE_PATH = os.path.join(pm.MODEL_DIR, "chart_forecast_lite.json")   # sklearn 없는 기기(모바일)용, auto_git_push 가 *.json 으로 올림
H = 24                # 예측 구간(시간)
Q = 0.1               # 시장대비 순위 상·하위 이 비율이면 급등/급락
SHAPE_N = 24
HOLDOUT_DAYS = 60
LABELS = ['급락', '하강', '상승', '급등']


def chart_features(d):
    """1h봉 → 차트 모양 수치. 모든 값은 ATR(14) 단위."""
    o, h, l, c, v = (d[k].astype(float) for k in ('open', 'high', 'low', 'close', 'volume'))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().replace(0, np.nan)
    ret, body = c.diff() / atr, (c - o) / atr
    up, lo = (h - np.maximum(o, c)) / atr, (np.minimum(o, c) - l) / atr
    vr = v / v.rolling(24).mean().replace(0, np.nan)
    cols = {f'ret_{k}': ret.shift(k) for k in range(SHAPE_N)}
    for k in range(6):
        cols[f'body_{k}'] = body.shift(k); cols[f'up_{k}'] = up.shift(k)
        cols[f'lo_{k}'] = lo.shift(k); cols[f'vr_{k}'] = vr.shift(k)
    cols['pos_hi'] = (c - h.rolling(SHAPE_N).max()) / atr
    cols['pos_lo'] = (c - l.rolling(SHAPE_N).min()) / atr
    return pd.DataFrame(cols, index=d.index).astype('float32')


SHAPE_FEATS = list(chart_features(pd.DataFrame({k: [1.0] * 30 for k in ('open', 'high', 'low', 'close', 'volume')})).columns)


def flow_features(d, fr=None):
    """[2026-12-07 대책 1] 테이커 매수 비율·체결수·펀딩비. d 에 value(거래대금), trades, taker_buy_value 필요.
    fr = 정산된 펀딩비(%) Series, 인덱스는 정산 시각을 시 단위로 내린 KST (그 시각에 시작하는 봉부터 사용)."""
    v, tb, tr = d['value'], d['taker_buy_value'], d['trades']
    tbr = tb / v.replace(0, np.nan) - 0.5
    o = {f'tb_{k}': tbr.shift(k) for k in range(6)}
    o['tb24'] = tb.rolling(24).sum() / v.rolling(24).sum().replace(0, np.nan) - 0.5
    o['tr_r'] = tr / tr.rolling(24).mean().replace(0, np.nan)
    o = pd.DataFrame(o, index=d.index)
    if fr is not None and len(fr):
        g = pd.DataFrame({'fr_last': fr, 'fr_mean3': fr.rolling(3).mean()})
        o = o.join(g[~g.index.duplicated()].sort_index().reindex(o.index, method='ffill'))
    else:
        o['fr_last'] = o['fr_mean3'] = np.nan
    return o.astype('float32')


# walk-forward 4구간에서 차트만 대비 spread 4/4 개선 (reports/chart_forecast_feat_log.txt). 긴 차트 모양(대책 3)은 spread 가 섞여서 보류
FLOW_FEATS = [f'tb_{k}' for k in range(6)] + ['tb24', 'tr_r', 'fr_last', 'fr_mean3', 'fr_last_xs', 'tb24_xs']
FEATURES = SHAPE_FEATS + FLOW_FEATS


def frame_rows(d, tk, label=True, fr=None):
    f = pm.build_features(d).join(chart_features(d)).join(flow_features(d, fr))
    f['ticker'] = tk
    if label:
        f['fh'] = (d['close'].shift(-H) / d['close'] - 1) * 100
    return f


def finish(out):
    X = pd.concat(out).reset_index()
    X = X.rename(columns={X.columns[0]: 'ts'})
    X = X[~X['_stale']].copy()   # pm.add_cross_section 은 안 씀(FEATURES 에 시장 지표 없음, 메모리 절약)
    for c in ('fr_last', 'tb24'):   # 같은 시각 다른 코인 대비
        X[c + '_xs'] = (X[c] - X.groupby('ts')[c].transform('median')).astype('float32')
    return X


def _load_flow(tk):
    """history_binance 의 1h csv 추가 열(trades, taker_buy_value) + 펀딩비 csv."""
    x = pd.read_csv(os.path.join(pm.BINANCE_HISTORY_DIR, f"binance_{tk}_1h.csv"), usecols=['ts_kst', 'trades', 'taker_buy_value'])
    x = x.assign(ts=pd.to_datetime(x['ts_kst'])).drop_duplicates('ts').set_index('ts')[['trades', 'taker_buy_value']].astype(float)
    fp = os.path.join(pm.BINANCE_HISTORY_DIR, f"binance_{tk}_funding.csv")
    fr = None
    if os.path.exists(fp):
        f = pd.read_csv(fp, usecols=['ts_kst', 'funding_rate']).dropna()
        fr = pd.Series(f['funding_rate'].astype(float).values * 100, index=pd.to_datetime(f['ts_kst']).dt.floor('h'))
    return x, fr


def build_dataset():
    frames = pm._load_history(pm.BINANCE_HISTORY_DIR, with_value=True)
    if not frames:
        raise SystemExit(f"history 없음: {pm.BINANCE_HISTORY_DIR}")
    keep = pm._binance_keep(frames)
    out = []
    for tk, d in list(frames.items()):
        mk = keep[tk].reindex(d.index).fillna(False).astype(bool).values
        if mk.any():
            x, fr = _load_flow(tk)
            f = frame_rows(d.join(x), tk, fr=fr)[mk]
            # 메모리 절약: 쓰는 열만 float32 로 남김 (전체 지표 열을 다 들고 있으면 학습 중 메모리 부족으로 강제 종료됐음)
            out.append(f[[c for c in FEATURES if not c.endswith('_xs')] + ['_stale', 'ticker', 'fh']]
                       .astype({c: 'float32' for c in FEATURES if not c.endswith('_xs')}))
        del frames[tk]
    X = finish(out)
    X = X[X['fh'].notna()].copy()
    X['rel'] = X['fh'] - X.groupby('ts')['fh'].transform('mean')
    r = X.groupby('ts')['rel'].rank(pct=True)
    X['y'] = np.select([r <= Q, r <= 0.5, r <= 1 - Q], [0, 1, 2], 3)
    return X


def report(m, T, name):
    P = m.predict_proba(T[FEATURES])
    pred = P.argmax(1)
    y = T['y'].values
    rel = T['rel'].values
    s = P[:, 3] - P[:, 0]   # 점수 = P급등 - P급락
    top, bot = s >= np.quantile(s, 0.95), s <= np.quantile(s, 0.05)
    ic = pd.DataFrame({'ts': T['ts'].values, 's': s, 'r': rel}).groupby('ts').apply(
        lambda g: g['s'].rank().corr(g['r'].rank()) if len(g) > 10 else np.nan).mean()
    print(f"\n[{name}] n={len(T):,}  4분류 정확도 {np.mean(pred == y):.3f} (최빈값 기준 {np.bincount(y, minlength=4).max() / len(y):.3f})")
    print(f"  점수 상위5% 시장대비 {H}h {rel[top].mean():+.2f}% / 하위5% {rel[bot].mean():+.2f}%"
          f" → spread {rel[top].mean() - rel[bot].mean():+.2f}%, 시각별 순위상관 IC {ic:+.3f}")
    for k in (0, 3):
        sel = P[:, k] >= np.quantile(P[:, k], 0.95)
        print(f"  {LABELS[k]} 상위5% 정밀도 {np.mean(y[sel] == k):.3f} (기본비율 {np.mean(y == k):.3f})")
    print("  P급등 분위수(5/50/95/99%):", np.round(np.quantile(P[:, 3], [.05, .5, .95, .99]), 3),
          " P급락:", np.round(np.quantile(P[:, 0], [.05, .5, .95, .99]), 3))


def train():
    X = build_dataset()
    print("클래스 비율:", {LABELS[k]: round(v, 3) for k, v in X['y'].value_counts(normalize=True).sort_index().items()})
    cut = X['ts'].max() - pd.Timedelta(days=HOLDOUT_DAYS)
    tr = X[X['ts'] < cut - pd.Timedelta(hours=H)]   # 라벨 겹침 제거
    te = X[X['ts'] >= cut]
    m = pm._new_model()
    m.fit(tr[FEATURES], tr['y'])
    report(m, te, f"홀드아웃 {cut:%Y-%m-%d}~")
    m = pm._new_model()
    m.fit(X[FEATURES], X['y'])
    M = {'model': m, 'features': FEATURES, 'H': H, 'q': Q}
    with open(MODEL_PATH, 'wb') as fp:
        pickle.dump(M, fp)
    export_lite(M)
    S = te[FEATURES].head(2000)
    assert np.allclose(_LiteMulti(json.load(open(LITE_PATH, encoding='utf-8'))).predict_proba(S), m.predict_proba(S), atol=1e-6), "lite 모델 불일치"
    print(f"\n저장: {MODEL_PATH} + {LITE_PATH} (학습 {len(X):,}행, lite 일치 확인)")


class _LiteMulti:
    """export_lite JSON → 클래스별 트리 합 + softmax (numpy만 필요)."""
    def __init__(self, d):
        self.ms = [pm._LiteModel({'trees': tr, 'baseline': b}) for tr, b in zip(d['trees'], d['baseline'])]

    def predict_proba(self, X):
        raw = np.column_stack([m._raw(X) for m in self.ms])
        e = np.exp(raw - raw.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


def export_lite(M):
    m = M['model']
    lite = {k: v for k, v in M.items() if k != 'model'}
    lite['baseline'] = [float(b) for b in np.ravel(m._baseline_prediction)]
    lite['trees'] = [pm._trees_of(SimpleNamespace(_predictors=[[it[k]] for it in m._predictors]))
                     for k in range(len(lite['baseline']))]
    with open(LITE_PATH + '.tmp', 'w', encoding='utf-8') as fp:
        json.dump(lite, fp, ensure_ascii=False, separators=(',', ':'))
    os.replace(LITE_PATH + '.tmp', LITE_PATH)


def load_model():
    """PC: pkl(없거나 낡은 lite 는 다시 내보냄). sklearn 없는 기기: lite JSON."""
    try:
        with open(MODEL_PATH, 'rb') as fp:
            M = pickle.load(fp)
        if not os.path.exists(LITE_PATH) or os.path.getmtime(LITE_PATH) < os.path.getmtime(MODEL_PATH):
            export_lite(M)
        return M
    except Exception:
        with open(LITE_PATH, encoding='utf-8') as fp:
            d = json.load(fp)
        return {**{k: v for k, v in d.items() if k not in ('trees', 'baseline')}, 'model': _LiteMulti(d)}


def fetch_live(top=100):
    import requests
    s = requests.Session()
    t24 = s.get("https://fapi.binance.com/fapi/v1/ticker/24hr", timeout=10).json()
    # 코인 무기한만. MRVL·TSLA·XAU 같은 TradFi(주식·원자재, contractType TRADIFI_PERPETUAL)는 거래 안 되니 제외
    info = s.get("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=15).json()['symbols']
    ok = {x['symbol'] for x in info if x['status'] == 'TRADING' and x['contractType'] == 'PERPETUAL'
          and x.get('underlyingType') == 'COIN' and x['quoteAsset'] == 'USDT'}
    syms = sorted((x for x in t24 if x['symbol'] in ok), key=lambda x: -float(x['quoteVolume']))
    syms = [x['symbol'] for x in syms[:top]]
    if 'BTCUSDT' not in syms:
        syms.append('BTCUSDT')
    frames, funding = {}, {}
    for sym in syms:
        k = s.get("https://fapi.binance.com/fapi/v1/klines", params={'symbol': sym, 'interval': '1h', 'limit': 300}, timeout=10).json()
        if not isinstance(k, list) or len(k) < 200:
            continue
        cols = ['open', 'high', 'low', 'close', 'volume', 'value', 'trades', 'taker_buy_value']
        d = pd.DataFrame([r[:6] + [r[7], r[8], r[10]] for r in k[:-1]], columns=['t'] + cols)  # 마지막 미완성 봉 제외
        d.index = pd.to_datetime(d['t'], unit='ms') + pd.Timedelta(hours=9)
        frames[sym[:-4]] = d[cols].astype(float)
        f = s.get("https://fapi.binance.com/fapi/v1/fundingRate", params={'symbol': sym, 'limit': 5}, timeout=10).json()
        if isinstance(f, list) and f:
            funding[sym[:-4]] = pd.Series([float(x['fundingRate']) * 100 for x in f],
                                          index=(pd.to_datetime([x['fundingTime'] for x in f], unit='ms') + pd.Timedelta(hours=9)).floor('h'))
    return frames, funding


def predict_live():
    """(기준봉 시각, H, 상승확률 순 DataFrame[coin, 급락, 하강, 상승, 급등, 상승확률, 예상]). trading_client 예측 탭도 사용."""
    M = load_model()
    frames, funding = fetch_live()
    X = finish([frame_rows(d, tk, label=False, fr=funding.get(tk)).iloc[[-1]] for tk, d in frames.items()])
    P = M['model'].predict_proba(X[M['features']])
    R = pd.DataFrame(P, columns=LABELS)
    R.insert(0, 'coin', X['ticker'].values)
    R['상승확률'] = R['상승'] + R['급등']
    R['예상'] = [LABELS[i] for i in P.argmax(1)]
    return X['ts'].max(), M['H'], R.sort_values('상승확률', ascending=False).reset_index(drop=True)


def live():
    ts, h, R = predict_live()
    print(f"기준봉 {ts:%Y-%m-%d %H:%M} KST, 다음 {h}h 예측")
    with pd.option_context('display.max_rows', 200, 'display.width', 200, 'display.float_format', '{:.2f}'.format):
        print(R.to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--live', action='store_true')
    a = ap.parse_args()
    live() if a.live else train()
