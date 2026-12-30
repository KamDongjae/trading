"""롱/숏 점수(trading_server.calculate_long/short_score) 검증: 로그 CSV를 서버 함수로 재채점해서
점수 구간별 4h 이후 수익률·승률이 단조인지 본다. 사용: python analysis/check_reversion_score.py [csv glob ...]
TS_DIR 환경변수로 다른 위치의 trading_server.py(수정본)를 검증할 수 있다."""
import glob, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.environ.get('TS_DIR', ROOT))
import trading_server as srv
from data_paths import BIG_DATA_DIR  # [2026-12-30] D:\trading_data 도 찾기

pats = sys.argv[1:] or [os.path.join(ROOT, 'market_data_log_binance_20[0-9][0-9]*.csv'),
                        os.path.join(str(BIG_DATA_DIR), 'market_data_log_binance_20[0-9][0-9]*.csv')]
# backfill/phone 파일은 같은 시각 다른 가격이 섞여 미래수익률이 오염되므로 제외
files = [f for p in pats for f in sorted(glob.glob(p)) if 'backfill' not in f and 'phone' not in f]
d = pd.concat([pd.read_csv(f, low_memory=False) for f in files])
px = 'price_usd' if 'binance' in pats[0] else 'price_krw'
d['timestamp'] = pd.to_datetime(d['timestamp'])
d = d.dropna(subset=[px, 'rsi', 'bb_percent', 'atr_pct']).drop_duplicates(['ticker', 'timestamp']).sort_values('timestamp')
parts = []
for _, g in d.groupby('ticker'):
    fut = g[['timestamp', px]].assign(timestamp=g['timestamp'] - pd.Timedelta(hours=4)).rename(columns={px: 'pf'})
    m = pd.merge_asof(g[['timestamp']], fut, on='timestamp', direction='forward', tolerance=pd.Timedelta(minutes=15))
    parts.append(g.assign(f4h=(m['pf'].values / g[px].values - 1) * 100))
d = pd.concat(parts).dropna(subset=['f4h']).reset_index(drop=True)

args = lambda r: (r.rsi, r.bb_percent, 0.0, 0.0, None, 0.0, 0.0, 0.0, 0.0, 0.0, r.rsi_delta, r.atr_pct, r.ema20, r.ema60,
                  None, 0.0, None, getattr(r, px), r.ema120)
d['L'] = [srv.calculate_long_score(*args(r), recent_pct_3d=r.recent_pct) for r in d.itertuples()]
d['S'] = [srv.calculate_short_score(*args(r), recent_pct=r.recent_pct) for r in d.itertuples()]
assert ((d.L > 0) & (d.S > 0)).sum() == 0, '롱·숏 점수가 동시에 0보다 크면 안 됨'

net = d.L - d.S
print(f'rows={len(d)}  IC(net score, 4h raw)={net.corr(d.f4h, method="spearman"):.4f}')
for col, sign in [('L', 1), ('S', -1)]:
    g = d[d[col] > 0].groupby(pd.cut(d[col], [0, 10, 20, 30, 40, 50, 60, 80, 100]), observed=True)['f4h']
    t = pd.DataFrame({'n': g.size(), 'aligned_4h%': g.mean() * sign, 'win': g.apply(lambda s: (s * sign > 0).mean())})
    print(f'\n{"롱" if sign > 0 else "숏"} 점수 구간 → 방향 맞춘 4h 수익률'); print(t.round(3).to_string())
