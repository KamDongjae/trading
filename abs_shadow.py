# -*- coding: utf-8 -*-
"""B 모델(24h 뒤 +/- 직접 학습) 주문 없는 실시간 기록기. 기존 클라·서버·자동진입과 완전히 별개.
 - 매시 02분 이후 바이낸스 상위 종목의 P(24h 뒤 +)와 기준봉 종가를 reports/abs_shadow_log.csv 에 추가
 - 모델은 models/abs_direction_b.pkl, 7일 지나면 시작/루프 중에 다시 학습
 - 결과 평가는 abs_shadow_eval.py
실행: run_abs_shadow.bat (창을 닫으면 멈춤)
"""
import csv, os, pickle, sys, time, traceback
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import chart_forecast as cf
from sklearn.ensemble import HistGradientBoostingClassifier as HC

BASE = cf.SCRIPT_DIR
MODEL = os.path.join(BASE, 'models', 'abs_direction_b.pkl')
LOG = os.path.join(BASE, 'reports', 'abs_shadow_log.csv')
RETRAIN_SEC = 7 * 86400
COLS = ['ts', 'ticker', 'p_up', 'close']


def say(s):
    print(f"[{datetime.now():%m-%d %H:%M:%S}] {s}", flush=True)


def train():
    say("학습용 데이터 읽는 중 (몇 분)")
    X = cf.build_dataset(context=True, days=cf.FIT_DAYS + 2)
    ts = X['ts']
    sample = cf._sample_hours(ts.dt.hour, ts.dt.dayofyear)
    tr = X.loc[sample & ts.ge(ts.max() - pd.Timedelta(days=cf.FIT_DAYS))]
    feats = [c for c in cf.FEATURES if tr[c].nunique() > 1]
    say(f"학습 {len(tr):,}행, 기간 ~{ts.max():%Y-%m-%d %H}시")
    m = HC(max_iter=cf.FIT_ITERATIONS, learning_rate=0.05, max_leaf_nodes=31,
           early_stopping=False, random_state=0).fit(tr[feats], tr['fh'] > 0)
    M = {'model': m, 'features': feats, 'trained_at': time.time(), 'data_through': ts.max().isoformat()}
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    tmp = MODEL + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(M, f)
    os.replace(tmp, MODEL)
    say("모델 저장")
    return M


def load_model():
    M = None
    try:
        with open(MODEL, 'rb') as f:
            M = pickle.load(f)
    except Exception:
        pass
    if M is None or time.time() - M['trained_at'] > RETRAIN_SEC:
        try:
            M = train()
        except Exception:
            traceback.print_exc()
            if M is None:
                raise
            say("재학습 실패, 이전 모델 계속 사용")
    return M


def predict(M, frames, funding):
    X = cf.finish([cf.frame_rows(d, tk, label=False, fr=funding.get(tk), context=True).iloc[[-1]]
                   for tk, d in frames.items()], context=True)
    if X['fr_last'].notna().mean() < cf.MIN_COVERAGE:
        raise RuntimeError("정산된 펀딩비 부족")
    p = M['model'].predict_proba(X[M['features']])[:, 1]
    close = {tk: float(d['close'].iloc[-1]) for tk, d in frames.items()}
    return X['ts'].max(), pd.DataFrame({'ts': X['ts'].values, 'ticker': X['ticker'].values,
                                        'p_up': np.round(p, 5), 'close': X['ticker'].map(close).values})


def append(ts, df):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    new = not os.path.exists(LOG)
    with open(LOG, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLS)
        w.writerows(df[COLS].itertuples(index=False, name=None))


def logged():
    try:
        return set(pd.read_csv(LOG, usecols=['ts'])['ts'].astype(str))
    except Exception:
        return set()


def kst():
    return datetime.now(timezone(timedelta(hours=9))).replace(tzinfo=None)


def next_run(now):
    t = now.replace(minute=2, second=0, microsecond=0)
    return t if now < t else t + timedelta(hours=1)


def once(M):
    now = kst()
    if now.minute >= 30:
        say("시각 늦음(30분 이후), 다음 정시까지 건너뜀")
        return
    frames, funding = cf.fetch_live(as_of=pd.Timestamp.now(tz='UTC'))
    ts, df = predict(M, frames, funding)
    if str(pd.Timestamp(ts)) in logged():
        say(f"{ts} 이미 기록됨")
        return
    append(ts, df)
    say(f"기록 {ts:%m-%d %H시봉} {len(df)}종목, P(+) 평균 {df.p_up.mean():.3f}")


def main():
    M = load_model()
    while True:
        try:
            if time.time() - M['trained_at'] > RETRAIN_SEC:
                M = load_model()
            once(M)
        except Exception as e:
            say(f"실패: {e!r}, 5분 뒤 재시도")
            time.sleep(300)
            continue
        wait = (next_run(kst()) - kst()).total_seconds()
        say(f"다음 실행까지 {wait / 60:.0f}분")
        time.sleep(max(30, wait))


if __name__ == '__main__':
    main()
