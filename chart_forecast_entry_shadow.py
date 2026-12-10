"""Record both paper-entry decisions from the same hourly forecast and review them later."""

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import pandas as pd

from prob_model import _LiteModel


ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / 'results' / 'chart_forecast_entry' / 'payoff_candidate_lite.json'
JOURNAL = ROOT / 'results' / 'chart_forecast_entry' / 'shadow.sqlite'


def record(features, probabilities, observed_at, *, artifact=ARTIFACT, journal=JOURNAL):
    """Keep the first successful observation of a given bar and candidate revision."""
    if not probabilities:
        return False
    raw = artifact.read_bytes()
    bundle = json.loads(raw)
    bar = features['ts'].iloc[0]
    if features['ts'].nunique() != 1:
        raise ValueError('Shadow rows span multiple bars')
    observed_at = observed_at.tz_convert('UTC')
    local = observed_at.tz_localize(None) + pd.Timedelta(hours=9)
    if bar != local.floor('h') - pd.Timedelta(hours=1):
        return False
    hold = int(bundle['hold_h'])
    last_label = pd.Timestamp(bundle['trained_through']) + pd.Timedelta(hours=hold + 1)
    if local < last_label:
        return False
    scores = _LiteModel(bundle).predict(features[bundle['features']])
    rows = [[tk, probabilities[tk][0], float(score)]
            for tk, score in zip(features['ticker'], scores) if tk in probabilities]
    if not rows:
        return False

    metadata = {key: bundle[key] for key in ('legacy_p', 'payoff_min', 'hold_h', 'stop_pct', 'replay_cost_pct')}
    journal.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(journal, timeout=2)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS forecast (
            revision TEXT NOT NULL, bar TEXT NOT NULL, observed_at TEXT NOT NULL,
            metadata TEXT NOT NULL, predictions TEXT NOT NULL, PRIMARY KEY (revision, bar)
        )""")
        cursor = db.execute('INSERT OR IGNORE INTO forecast VALUES (?, ?, ?, ?, ?)', (
            hashlib.sha256(raw).hexdigest(), bar.isoformat(), observed_at.isoformat(),
            json.dumps(metadata), json.dumps(rows, ensure_ascii=False, allow_nan=False),
        ))
        return cursor.rowcount == 1


def review(journal=JOURNAL, history=None):
    from chart_forecast_entry_exp import HISTORY, STOP, add_funding, add_outcomes, replay

    if not journal.is_file():
        print('비교용 신규 예측 기록 없음')
        return
    history = HISTORY if history is None else history
    with closing(sqlite3.connect(journal)) as db:
        snapshots = db.execute("""SELECT revision, bar, metadata, predictions FROM forecast
            WHERE revision = (SELECT revision FROM forecast ORDER BY observed_at DESC LIMIT 1)
            ORDER BY bar""").fetchall()
    if not snapshots:
        print('비교용 신규 예측 기록 없음')
        return
    revision, _, settings, _ = snapshots[-1]
    cfg = json.loads(settings)
    hold = int(cfg['hold_h'])
    if cfg['stop_pct'] != STOP:
        raise ValueError('재생 손절 기준과 후보 모델 설정 불일치')
    # The prediction completes after the next candle has opened. Replay the following open.
    delay = pd.Timedelta(hours=1)
    last_bar = pd.read_csv(history / 'binance_BTC_1h.csv', usecols=['ts_kst'], parse_dates=['ts_kst'])['ts_kst'].max()
    eligible = [row for row in snapshots if pd.Timestamp(row[1]) + delay + pd.Timedelta(hours=hold) <= last_bar]
    print(f'모델 {revision[:12]} · 기록 {len(snapshots)}시간 · 결과 확인 가능 {len(eligible)}시간')
    if not eligible:
        return
    x = pd.DataFrame(
        [(pd.Timestamp(ts) + delay, tk, legacy, payoff) for _, ts, _, rows in eligible
         for tk, legacy, payoff in json.loads(rows)], columns=['ts', 'ticker', 'legacy', 'payoff'],
    )
    x = add_outcomes(x.assign(y=float('nan'), fh=float('nan'), rel=float('nan')), history, holds=(hold,),
                     allow_missing_history=True)
    for label, allow in [('기존', None), ('손익 필터', x['payoff'].gt(cfg['payoff_min']))]:
        fills, counts = replay(x, x['legacy'], cfg['legacy_p'], hold=hold, cost=cfg['replay_cost_pct'], allow=allow)
        avg = f"{fills['net'].mean():+.2f}%" if len(fills) else '—'
        stopped = f"{fills['stopped'].mean():.1%}" if len(fills) else '—'
        print(f"{label} · 신규 {counts['new']} · 체결 {len(fills)} · 경로 결측 {counts['unavailable']} · "
              f"평균 {avg} · 손익 합계 {fills['net'].sum():+.2f} · 손절률 {stopped}")
        if len(fills):
            fills = add_funding(fills, history)
            covered = fills['funding'].notna()
            if covered.any():
                stressed = fills.loc[covered, 'net'] + fills.loc[covered, 'funding'] - .20
                print(f"  펀딩과 추가 왕복비용 0.20%p 포함 · {covered.sum()}/{len(fills)}건 · "
                      f"평균 {stressed.mean():+.2f}% · 손익 합계 {stressed.sum():+.2f}")
    print('예측 수집 이후 시작하는 첫 시간봉 시가로 진입을 재생했습니다.')


if __name__ == '__main__':
    review()
