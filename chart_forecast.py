# -*- coding: utf-8 -*-
"""
chart_forecast.py
-----------------
[2026-12-07 신설, 사용자 요청] 바이낸스 1h봉의 다음 H시간 시장대비 수익률 순위 4분류.
  클래스: 같은 시각 코인들 중 H시간 '시장대비' 수익 순위  0 급락(하위10%) / 1 하강(~50%) / 2 상승(~90%) / 3 급등(상위10%)
  차트 수치화: 최근 24봉 종가변화, 최근 6봉 몸통·윗꼬리·아랫꼬리·거래량비 (모두 ATR로 나눠 코인 간 비교 가능)
  피처: 차트 모양, 테이커 매수 비율, 체결수, 펀딩비.

사용:
  python chart_forecast.py            # history_binance 로 학습 + 마지막 60일 홀드아웃 정확도 → models/chart_forecast_v2.pkl
  python chart_forecast.py --live     # 바이낸스 거래대금 상위 코인 실시간 예측 표
"""
import argparse
import json
import logging
import os
import pickle
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import prob_model as pm  # noqa: E402

MODEL_PATH = os.path.join(pm.MODEL_DIR, "chart_forecast_v2.pkl")
LITE_PATH = os.path.join(pm.MODEL_DIR, "chart_forecast_v2_lite.json")
LEGACY_MODEL_PATH = os.path.join(pm.MODEL_DIR, "chart_forecast.pkl")
LEGACY_LITE_PATH = os.path.join(pm.MODEL_DIR, "chart_forecast_lite.json")
H = 24                # 예측 구간(시간)
Q = 0.1               # 시장대비 순위 상·하위 이 비율이면 급등/급락
SHAPE_N = 24
HOLDOUT_DAYS = 60
LABELS = ['급락', '하강', '상승', '급등']
UNIVERSE_SIZE = pm.BINANCE_TRAIN_TOP
MIN_LISTING_HOURS = 168
MIN_CONTIGUOUS_BARS = 48
MIN_COVERAGE = 0.9
TRAIN_STRIDE = 3
FIT_DAYS = 365
FIT_ITERATIONS = 140
SHORT_SIGNAL_P = 0.52   # 개발용 30일 검증 3구간의 P급락 99% 분위수 중앙값을 반올림한 표시 기준
BAR_COLUMNS = ['open', 'high', 'low', 'close', 'volume', 'value', 'trades', 'taker_buy_value']
HOUR = pd.Timedelta(hours=1)
KST_OFFSET = 9 * HOUR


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
    """테이커 비율, 체결수와 기준봉이 끝나기 전에 정산된 펀딩비(%)를 계산."""
    v = d.get('value', d['volume'] * d['close'])
    tb = d.get('taker_buy_value', pd.Series(np.nan, index=d.index))
    tr = d.get('trades', pd.Series(np.nan, index=d.index))
    tbr = tb / v.replace(0, np.nan) - 0.5
    o = {f'tb_{k}': tbr.shift(k) for k in range(6)}
    o['tb24'] = tb.rolling(24).sum() / v.rolling(24).sum().replace(0, np.nan) - 0.5
    o['tr_r'] = tr / tr.rolling(24).mean().replace(0, np.nan)
    return pd.DataFrame(o, index=d.index).join(_settled_funding(d.index, fr)).astype('float32')


def _settled_funding(index, fr):
    if fr is None or fr.empty:
        return pd.DataFrame(np.nan, index=index, columns=['fr_last', 'fr_mean3'])
    fr = fr[~fr.index.duplicated(keep='last')].dropna().sort_index()
    g = pd.DataFrame({'fr_last': fr, 'fr_mean3': fr.rolling(3).mean(),
                      '_fr_first': fr.index.to_series().shift(2)})
    # 24시간 넘게 갱신되지 않은 펀딩값은 결측으로 둔다.
    close = index + HOUR - pd.Timedelta(milliseconds=1)
    max_age = pd.Timedelta(hours=24)
    g = g.reindex(close, method='ffill', tolerance=max_age)
    g['fr_mean3'] = g['fr_mean3'].where(g.pop('_fr_first').ge(close - max_age))
    return g.set_axis(index)


# walk-forward 4구간에서 차트만 대비 spread 4/4 개선 (reports/chart_forecast_feat_log.txt). 긴 차트 모양(대책 3)은 spread 가 섞여서 보류
FLOW_FEATS = [f'tb_{k}' for k in range(6)] + ['tb24', 'tr_r', 'fr_last', 'fr_mean3', 'fr_last_xs', 'tb24_xs']
BASE_FEATURES = SHAPE_FEATS + FLOW_FEATS
VOLATILITY_FEATS = ['realized_vol24', 'realized_vol72', 'range24', 'rv24_rk', 'log_value24', 'value_ratio']
MARKET_FEATS = ['ret6', 'ret24', 'ret72', 'ret168', 'ret6_xs', 'ret24_xs', 'ret72_xs', 'ret168_xs',
                'market24', 'market72', 'market_breadth', 'btc24', 'btc72']
FEATURES = BASE_FEATURES + VOLATILITY_FEATS + MARKET_FEATS


def context_features(d):
    c, h, l, value = (d[k] for k in ('close', 'high', 'low', 'value'))
    r = np.log(c).diff()
    value24 = value.rolling(24).sum()
    return pd.DataFrame({
        'realized_vol24': r.rolling(24).std() * 100,
        'realized_vol72': r.rolling(72).std() * 100,
        'range24': (h.rolling(24).max() - l.rolling(24).min()) / c * 100,
        'log_value24': np.log1p(value24),
        'value_ratio': value24 / (value.rolling(168).sum() / 7).replace(0, np.nan),
        **{f'ret{n}': c.pct_change(n, fill_method=None) * 100 for n in (6, 24, 72, 168)},
    }).astype('float32')


def frame_rows(d, tk, label=True, fr=None, *, context=False, indicators=False):
    f = chart_features(d).join(flow_features(d, fr))
    if context:
        f = f.join(context_features(d))
    if indicators:
        f = f.join(pm.build_features(d))
    else:
        f['_stale'] = d['volume'].rolling(24).sum() == 0
    f['ticker'] = tk
    if label:
        f['fh'] = (d['close'].shift(-H) / d['close'] - 1) * 100
    return f


def finish(out, *, context=False):
    X = pd.concat(out).reset_index()
    X = X.rename(columns={X.columns[0]: 'ts'})
    if X['_stale'].any():
        X = X.loc[~X['_stale']].copy()
    X.drop(columns='_stale', inplace=True)
    g = X.groupby('ts', sort=False)
    relative = ['fr_last', 'tb24']
    if context:
        relative += ['ret6', 'ret24', 'ret72', 'ret168']
        X['rv24_rk'] = g['realized_vol24'].rank(pct=True).astype('float32')
        X['market24'] = g['ret24'].transform('median')
        X['market72'] = g['ret72'].transform('median')
        X['market_breadth'] = X['ret24'].gt(0).groupby(X['ts']).transform('mean').astype('float32')
        btc = X.loc[X['ticker'] == 'BTC'].set_index('ts')
        X['btc24'] = X['ts'].map(btc['ret24'])
        X['btc72'] = X['ts'].map(btc['ret72'])
    for c in relative:
        X[c + '_xs'] = (X[c] - g[c].transform('median')).astype('float32')
    return X


def _hourly_bars(d):
    d = d.loc[~d.index.duplicated(keep='last')].sort_index().asfreq('1h')
    if 'value' not in d:
        d['value'] = d['volume'] * d['close']
    return d.replace([np.inf, -np.inf], np.nan)


def _liquidity(d):
    valid = d[['open', 'high', 'low', 'close']].gt(0).all(axis=1) & d['volume'].ge(0)
    ready = valid.rolling(MIN_CONTIGUOUS_BARS).sum().eq(MIN_CONTIGUOUS_BARS)
    value24 = d['value'].rolling(24).sum()
    old_enough = d.index >= d.index[0] + MIN_LISTING_HOURS * HOUR
    return value24.where(ready & old_enough & value24.gt(0) & d['volume'].rolling(24).sum().gt(0))


def _select_universe(volume, top=UNIVERSE_SIZE):
    keep = volume.rank(axis=1, ascending=False, method='first').le(top)
    if 'BTC' in keep:
        keep['BTC'] = volume['BTC'].notna()
    return keep


def _sample_hours(hours, day_of_year, stride=TRAIN_STRIDE):
    return (hours + day_of_year) % stride == 0


def build_dataset(*, history_dir=None, context=False, dense_days=HOLDOUT_DAYS, stride=TRAIN_STRIDE,
                  days=pm.BINANCE_TRAIN_DAYS, data_end=None):
    history = Path(history_dir or pm.BINANCE_HISTORY_DIR)
    subtype_file = history / '_subtypes.json'
    types = json.loads(subtype_file.read_text(encoding='utf-8')) if subtype_file.exists() else {}
    frames = {}
    for path in sorted(history.glob('binance_*_1h.csv')):
        tk = path.name.removeprefix('binance_').removesuffix('_1h.csv')
        if (types.get(tk) or ['COIN'])[-1] != 'COIN':
            continue
        try:
            d = pd.read_csv(path, usecols=lambda c: c == 'ts_kst' or c in BAR_COLUMNS, parse_dates=['ts_kst'])
            if data_end is not None:
                d = d.loc[d['ts_kst'].le(data_end)]
            if len(d) > MIN_LISTING_HOURS:
                frames[tk] = _hourly_bars(d.set_index('ts_kst').astype(float))
        except (OSError, ValueError) as exc:
            print(f"{tk} 1시간봉 제외 ({exc})", file=sys.stderr, flush=True)
    if not frames:
        raise ValueError(f"학습용 1시간봉 없음: {history}")
    if 'BTC' not in frames:
        raise ValueError("학습용 BTC 1시간봉이 없습니다")
    volume = pd.DataFrame({tk: _liquidity(d) for tk, d in frames.items()})
    ready = volume['BTC'].notna() & volume.count(axis=1).ge(np.ceil(UNIVERSE_SIZE * MIN_COVERAGE))
    last = volume.index[ready].max()
    if pd.isna(last):
        raise ValueError("학습할 종목이 충분한 기준봉이 없습니다")
    # 최근 검증 구간은 매시간을 쓰고, 이전 구간은 날짜마다 다른 시각을 뽑는다.
    eligible = ready & (volume.index >= last - pd.Timedelta(days=days))
    sample = _sample_hours(volume.index.hour, volume.index.dayofyear, stride)
    sample |= volume.index >= last - pd.Timedelta(days=dense_days, hours=H)
    keep = _select_universe(volume.loc[eligible & sample])
    del volume
    start = keep.index.min() - 168 * HOUR
    end = keep.index.max() + H * HOUR
    out = []
    for tk in keep.columns:
        d = frames.pop(tk).loc[start:end]
        mk = keep[tk].reindex(d.index, fill_value=False).to_numpy()
        if mk.any():
            fp = history / f'binance_{tk}_funding.csv'
            fr = None
            if fp.exists():
                try:
                    f = pd.read_csv(fp, usecols=['ts_kst', 'funding_rate'], parse_dates=['ts_kst']).dropna()
                    fr = f.set_index('ts_kst')['funding_rate'].astype(float) * 100
                except (OSError, ValueError) as exc:
                    print(f"{tk} 펀딩비 결측 처리 ({exc})", file=sys.stderr, flush=True)
            out.append(frame_rows(d, tk, fr=fr, context=context).loc[mk])
    X = finish(out, context=context)
    del out
    X['fh'] = X['fh'].astype('float32')
    valid = X['fh'].notna() & np.isfinite(X['fh']) & X['fh'].gt(-100)
    coverage = valid.groupby(X['ts']).transform('mean')
    count = valid.groupby(X['ts']).transform('sum')
    X = X.loc[valid & coverage.ge(MIN_COVERAGE) & count.ge(np.ceil(UNIVERSE_SIZE * MIN_COVERAGE))].copy()
    if X.empty:
        raise ValueError("완료된 24시간 수익률 라벨이 없습니다")
    g = X.groupby('ts', sort=False)['fh']
    X['rel'] = X['fh'] - g.transform('mean')
    r = g.rank(pct=True)
    X['y'] = np.select([r <= Q, r <= 0.5, r <= 1 - Q], [0, 1, 2], 3)
    return X


def _balance_class_priors(P, ts, q=Q):
    """라벨 정의로 알 수 있는 시각별 클래스 비중에 확률 합을 맞춘다."""
    groups, _ = pd.factorize(ts, sort=False)
    size = np.bincount(groups)
    target = np.array([q, 0.5 - q, 0.5 - q, q])
    P = P.copy()
    for _ in range(5):
        mean = np.column_stack([np.bincount(groups, weights=p) / size for p in P.T])
        P *= (target / mean)[groups]
        P /= P.sum(axis=1, keepdims=True)
    return P


def report(m, T, name, features=None, *, balance=False, short_signal_p=None):
    P = m.predict_proba(T[FEATURES if features is None else features])
    if balance:
        P = _balance_class_priors(P, T['ts'])
    pred = P.argmax(1)
    y = T['y'].values
    rel = T['rel'].values
    s = P[:, 3] - P[:, 0]   # 점수 = P급등 - P급락
    top, bot = s >= np.quantile(s, 0.95), s <= np.quantile(s, 0.05)
    ic = pd.DataFrame({'ts': T['ts'].values, 's': s, 'r': rel}).groupby('ts').apply(
        lambda g: g['s'].rank().corr(g['r'].rank()) if len(g) > 10 else np.nan).mean()
    print(f"\n[{name}] n={len(T):,}  4분류 정확도 {np.mean(pred == y):.3f} (최빈값 기준 {np.bincount(y, minlength=4).max() / len(y):.3f})")
    print(f"  시장 상·하위 2분류 정확도 {np.mean((P[:, 2:].sum(axis=1) > .5) == (y >= 2)):.3f},"
          f" 로그손실 {-np.log(P[np.arange(len(y)), y]).mean():.4f}")
    print(f"  점수 상위5% 시장대비 {H}h {rel[top].mean():+.2f}% / 하위5% {rel[bot].mean():+.2f}%"
          f" → spread {rel[top].mean() - rel[bot].mean():+.2f}%, 시각별 순위상관 IC {ic:+.3f}")
    for k in (0, 3):
        sel = P[:, k] >= np.quantile(P[:, k], 0.95)
        print(f"  {LABELS[k]} 상위5% 정밀도 {np.mean(y[sel] == k):.3f} (기본비율 {np.mean(y == k):.3f})")
    if short_signal_p is not None:
        sel = P[:, 0] >= short_signal_p
        precision = f"{np.mean(y[sel] == 0):.3f}" if sel.any() else "—"
        print(f"  급락≥{short_signal_p:g} {sel.sum():,}건, 정밀도 {precision}")
    print("  P급등 분위수(5/50/95/99%):", np.round(np.quantile(P[:, 3], [.05, .5, .95, .99]), 3),
          " P급락:", np.round(np.quantile(P[:, 0], [.05, .5, .95, .99]), 3))


def _new_model():
    return pm._new_model().set_params(max_iter=FIT_ITERATIONS, early_stopping=False)


def train(output_dir=None):
    X = build_dataset(context=True, days=FIT_DAYS + HOLDOUT_DAYS + 1)
    print("클래스 비율:", {LABELS[k]: round(v, 3) for k, v in X['y'].value_counts(normalize=True).sort_index().items()})
    ts = X['ts']
    end = ts.max().floor('D') + pd.Timedelta(days=1)
    cut = end - pd.Timedelta(days=HOLDOUT_DAYS)
    sample = _sample_hours(ts.dt.hour, ts.dt.dayofyear)
    window = pd.Timedelta(days=FIT_DAYS)
    tr = sample & ts.ge(cut - window) & ts.lt(cut - H * HOUR)
    te = X.loc[ts >= cut]
    print(f"검증 학습 {tr.sum():,}행 / 평가 {len(te):,}행", flush=True)
    m = _new_model()
    m.fit(X.loc[tr, FEATURES], X.loc[tr, 'y'])
    report(m, te, f"홀드아웃 {cut:%Y-%m-%d}~", balance=True, short_signal_p=SHORT_SIGNAL_P)
    full = sample & ts.ge(end - window)
    print(f"최종 모델 학습 {full.sum():,}행", flush=True)
    m = _new_model()
    m.fit(X.loc[full, FEATURES], X.loc[full, 'y'])
    M = {'model': m, 'features': FEATURES, 'H': H, 'q': Q, 'trained_through': ts.max().isoformat(),
         'short_signal_p': SHORT_SIGNAL_P, 'balance_class_priors': True}
    sample_rows = te.sample(min(2000, len(te)), random_state=0)[FEATURES]
    model_path, lite_path = _save_model(M, sample_rows, output_dir)
    print(f"\n저장: {model_path} + {lite_path} (학습 {full.sum():,}행, lite 일치 확인)")


def _save_model(M, sample, output_dir=None):
    final_dir = Path(output_dir or pm.MODEL_DIR)
    final_dir.mkdir(parents=True, exist_ok=True)
    model_path, lite_path = final_dir / Path(MODEL_PATH).name, final_dir / Path(LITE_PATH).name
    with tempfile.TemporaryDirectory(dir=final_dir) as tmp:
        pkl, lite = Path(tmp) / model_path.name, Path(tmp) / lite_path.name
        with pkl.open('wb') as fp:
            pickle.dump(M, fp)
        export_lite(M, lite)
        with lite.open(encoding='utf-8') as fp:
            lite_model = _LiteMulti(json.load(fp))
        if not np.allclose(lite_model.predict_proba(sample), M['model'].predict_proba(sample), rtol=0, atol=1e-6):
            raise RuntimeError("lite 모델의 예측 확률이 pkl 모델과 다릅니다")
        lite.replace(lite_path)
        pkl.replace(model_path)
    return model_path, lite_path


class _LiteMulti:
    """export_lite JSON → 클래스별 트리 합 + softmax (numpy만 필요)."""
    def __init__(self, d):
        self.ms = [pm._LiteModel({'trees': tr, 'baseline': b}) for tr, b in zip(d['trees'], d['baseline'])]

    def predict_proba(self, X):
        raw = np.column_stack([m._raw(X) for m in self.ms])
        e = np.exp(raw - raw.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


def export_lite(M, path=None):
    m = M['model']
    lite = {k: v for k, v in M.items() if k != 'model'}
    lite['baseline'] = [float(b) for b in np.ravel(m._baseline_prediction)]
    lite['trees'] = [pm._trees_of(SimpleNamespace(_predictors=[[it[k]] for it in m._predictors]))
                     for k in range(len(lite['baseline']))]
    path = Path(path or LITE_PATH)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as fp:
        tmp = Path(fp.name)
    try:
        with tmp.open('w', encoding='utf-8') as fp:
            json.dump(lite, fp, ensure_ascii=False, separators=(',', ':'))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_model_files(pkl_path, lite_path):
    try:
        with open(pkl_path, 'rb') as fp:
            return pickle.load(fp)
    except Exception:
        with open(lite_path, encoding='utf-8') as fp:
            d = json.load(fp)
        return {**{k: v for k, v in d.items() if k not in ('trees', 'baseline')}, 'model': _LiteMulti(d)}


def load_model():
    """PC는 pkl, sklearn 없는 기기는 해당 버전의 lite JSON을 사용."""
    try:
        return _load_model_files(MODEL_PATH, LITE_PATH)
    except Exception:
        return _load_model_files(LEGACY_MODEL_PATH, LEGACY_LITE_PATH)


def _last_closed_kst(as_of):
    return as_of.tz_convert('UTC').tz_localize(None).floor('h') - HOUR + KST_OFFSET


def fetch_live(top=UNIVERSE_SIZE, *, as_of=None, include_previous=False):
    import requests
    as_of = pd.Timestamp.now(tz='UTC') if as_of is None else as_of.tz_convert('UTC')
    expected = _last_closed_kst(as_of)
    close_ms = int(as_of.floor('h').timestamp() * 1000) - 1
    listing_cut_ms = close_ms - MIN_LISTING_HOURS * 3_600_000
    with requests.Session() as session:
        def get(path, params=None):
            response = session.get(f"https://fapi.binance.com/fapi/v1/{path}", params=params, timeout=5)
            response.raise_for_status()
            return response.json()

        info = get('exchangeInfo')['symbols']
        coins = {s['symbol']: s['baseAsset'] for s in info
                 if s['status'] == 'TRADING' and s['contractType'] == 'PERPETUAL'
                 and s.get('underlyingType') == 'COIN' and s['quoteAsset'] == 'USDT'
                 and (s.get('onboardDate') or 0) <= listing_cut_ms}
        t24 = get('ticker/24hr')
        ranked = sorted((s for s in t24 if s['symbol'] in coins), key=lambda s: -float(s['quoteVolume']))
        # 이동하는 24시간 집계로 후보를 넉넉히 뽑고, 닫힌 24개 봉의 거래대금으로 다시 순위를 정한다.
        syms = [s['symbol'] for s in ranked[:top + max(5, top // 4)]]
        if 'BTCUSDT' in coins and 'BTCUSDT' not in syms:
            syms.append('BTCUSDT')
        frames, volume = {}, {}
        previous_frames, previous_volume = {}, {}
        previous_ts = expected - HOUR
        failures = 0
        for sym in syms:
            tk = coins[sym]
            try:
                data = get('klines', {'symbol': sym, 'interval': '1h', 'limit': 300, 'endTime': close_ms})
                rows = [r[:6] + [r[7], r[8], r[10]] for r in data if int(r[6]) <= close_ms]
                if not rows:
                    continue
                d = pd.DataFrame(rows, columns=['ts'] + BAR_COLUMNS)
                d['ts'] = pd.to_datetime(d['ts'], unit='ms') + KST_OFFSET
                d = _hourly_bars(d.set_index('ts').astype(float))
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
                if getattr(getattr(exc, 'response', None), 'status_code', None) in (418, 429):
                    raise
                failures += 1
                if failures > max(2, top // 10):
                    raise RuntimeError(f"기준봉 조회 실패 {failures}종목") from exc
                continue
            values = _liquidity(d)
            if pd.notna(values.get(expected)):
                frames[tk], volume[tk] = d.loc[:expected], values[expected]
            if include_previous and pd.notna(values.get(previous_ts)):
                previous_frames[tk], previous_volume[tk] = d.loc[:previous_ts], values[previous_ts]
        if len(frames) < np.ceil(top * MIN_COVERAGE) or 'BTC' not in frames:
            raise RuntimeError(f"동일 기준봉 데이터 부족 ({len(frames)}/{top}종목, BTC {'있음' if 'BTC' in frames else '없음'})")
        keep = _select_universe(pd.DataFrame([volume], columns=sorted(volume)), top).iloc[0]
        frames = {tk: frames[tk] for tk in keep.index[keep]}
        if len(previous_frames) >= np.ceil(top * MIN_COVERAGE) and 'BTC' in previous_frames:
            keep = _select_universe(pd.DataFrame([previous_volume], columns=sorted(previous_volume)), top).iloc[0]
            previous_frames = {tk: previous_frames[tk] for tk in keep.index[keep]}
        else:
            previous_frames = {}
        funding = {}
        failures = 0
        for sym in syms:
            tk = coins[sym]
            if tk not in frames and tk not in previous_frames:
                continue
            try:
                f = get('fundingRate', {'symbol': sym, 'limit': 8 if include_previous else 5, 'endTime': close_ms})
                if isinstance(f, list) and f:
                    funding[tk] = pd.Series([float(x['fundingRate']) * 100 for x in f], index=(
                        pd.to_datetime([x['fundingTime'] for x in f], unit='ms') + KST_OFFSET))
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                if getattr(getattr(exc, 'response', None), 'status_code', None) in (418, 429):
                    raise
                failures += 1
                if failures > max(2, top // 10):
                    raise RuntimeError(f"펀딩비 조회 실패 {failures}종목") from exc
        return (frames, funding, previous_frames) if include_previous else (frames, funding)


def predict_live(*, include_entry_signals=False, include_previous=False, as_of=None):
    """(기준봉 시각, H, 시장대비 상위 확률 순 데이터프레임)."""
    M = load_model()
    if include_entry_signals and M.get('balance_class_priors'):
        try:
            M = _load_model_files(LEGACY_MODEL_PATH, LEGACY_LITE_PATH)
        except Exception as exc:
            raise RuntimeError("진입용 예측 모델을 불러오지 못했습니다") from exc
    as_of = pd.Timestamp.now(tz='UTC') if as_of is None else pd.Timestamp(as_of)
    fetched = fetch_live(as_of=as_of, include_previous=include_previous)
    frames, funding = fetched[:2]
    required = set(M['features'])
    shadow = None
    if include_entry_signals:
        try:
            import chart_forecast_entry_shadow as shadow_module
            if shadow_module.ARTIFACT.is_file():
                shadow = shadow_module
        except (ImportError, OSError):
            logging.getLogger(__name__).warning('모의진입 비교 모듈 로딩 실패', exc_info=True)
    context = shadow is not None or bool(required.intersection(VOLATILITY_FEATS + MARKET_FEATS))
    indicators = bool(required.intersection(pm.FEATURES))
    ts, R = _predict_live_frames(M, frames, funding, include_entry_signals, context, indicators, shadow)
    if include_previous and fetched[2]:
        try:
            prev_ts, prior = _predict_live_frames(M, fetched[2], funding, include_entry_signals, context, indicators)
            if prev_ts == ts - HOUR:
                R.attrs['prior_forecast'] = (prev_ts, prior.to_dict('records'))
        except RuntimeError as exc:
            logging.getLogger(__name__).warning('직전 마감봉 예측 보류: %s', exc)
    return ts, M['H'], R


def _predict_live_frames(M, frames, funding, include_entry_signals, context, indicators, shadow=None):
    X = finish([frame_rows(d, tk, label=False, fr=funding.get(tk), context=context,
                           indicators=indicators).iloc[[-1]]
                for tk, d in frames.items()], context=context)
    if indicators:
        X = pm.add_cross_section(X)
    if 'fr_last' in M['features'] and X['fr_last'].notna().mean() < MIN_COVERAGE:
        raise RuntimeError(f"24시간 내 정산된 펀딩비 부족 ({X['fr_last'].count()}/{len(X)}종목)")
    P = M['model'].predict_proba(X[M['features']])
    if not include_entry_signals and M.get('balance_class_priors'):
        P = _balance_class_priors(P, X['ts'], M['q'])
    R = pd.DataFrame(P, columns=LABELS)
    R.insert(0, 'coin', X['ticker'].values)
    R['상승확률'] = R['상승'] + R['급등']
    R['예상'] = [LABELS[i] for i in P.argmax(1)]
    R = R.sort_values('상승확률', ascending=False).reset_index(drop=True)
    if not include_entry_signals and 'short_signal_p' in M:
        R.attrs['short_signal_p'] = M['short_signal_p']
    if include_entry_signals:
        entry_probabilities = dict(zip(X['ticker'], P[:, [0, 3]].tolist()))
        direction_p = np.column_stack((P[:, :2].sum(axis=1), P[:, 2:].sum(axis=1)))
        R.attrs['entry_probabilities'] = entry_probabilities
        R.attrs['entry_direction_probabilities'] = dict(zip(X['ticker'], direction_p.tolist()))
        R.attrs['uses_entry_model'] = True
        if shadow is not None:
            try:
                shadow.record(X, entry_probabilities, pd.Timestamp.now(tz='UTC'))
            except Exception:
                logging.getLogger(__name__).warning('모의진입 비교 기록 실패', exc_info=True)
    return X['ts'].max(), R


def live():
    ts, h, R = predict_live()
    print(f"기준봉 {ts:%Y-%m-%d %H:%M} KST, 다음 {h}h 시장대비 순위 예측")
    with pd.option_context('display.max_rows', 200, 'display.width', 200, 'display.float_format', '{:.2f}'.format):
        print(R.to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--live', action='store_true')
    ap.add_argument('--output-dir', type=Path, help='학습 모델을 저장할 디렉터리 (기본 models)')
    a = ap.parse_args()
    live() if a.live else train(a.output_dir)
