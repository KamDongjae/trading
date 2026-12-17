# -*- coding: utf-8 -*-
"""[2026-12-17 사용자 요청] 바이낸스 V3 숏 청산 방식 비교: 물타기 / 48% 익절 / 수익유지 컷(15%,3%p) / 동시 보유 한도.
6시간 리뷰와 같은 예측 캐시·진입 조건·시간봉을 읽기만 하고, 결과는 reports/exit_compare.md 에만 쓴다."""
import glob
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, 'reports', 'exit_compare.md')


def latest_review():
    for path in sorted(glob.glob(os.path.join(ROOT, 'results', '20*.json')), key=os.path.getmtime, reverse=True):
        try:
            with open(path, encoding='utf-8') as f:
                d = json.load(f)
        except (OSError, ValueError):
            continue
        runs = [d] if isinstance(d, dict) and 'runs' not in d else [d['runs'][k] for k in sorted(d.get('runs', {}), reverse=True)] if isinstance(d, dict) else []
        for r in runs:
            if isinstance(r, dict) and r.get('engine') == 'binance_backtest16' and r.get('server_profile') and r.get('candidates'):
                return path, r
    raise SystemExit('리뷰 결과 json 없음')


def main():
    import binance_backtest2 as b2
    import binance_backtest3 as b3
    import binance_backtest4 as b4
    import binance_backtest8 as b8
    import binance_backtest9 as b9
    import binance_backtest14 as b14
    import binance_backtest15 as b15
    path, d = latest_review()
    prof, cand = d['server_profile'], d['candidates'][0]
    with open(os.path.join(b2.BIN_DIR, '_symbols.json'), encoding='utf-8') as f:
        sym = json.load(f)
    with open(os.path.join(b2.BIN_DIR, '_subtypes.json'), encoding='utf-8') as f:
        sub = json.load(f)
    onboard = {m['coin']: pd.Timestamp(int(m['onboard']), unit='ms') + pd.Timedelta(hours=9)
               for m in sym.values() if m.get('onboard')}
    meme = {c for c, v in sub.items() if any('meme' in str(x).lower() for x in v)}
    print('시간봉 읽는 중...', flush=True)
    end = pd.Timestamp(d['data_end'])
    bf = b2.load_dir(b2.BIN_DIR, 'binance_*_1h.csv')
    bf = {k: f[f.index <= end] for k, f in bf.items()}
    bf = {k: f for k, f in bf.items() if not f.empty}
    split = pd.Timestamp(d['split'])
    P = pd.read_pickle(os.path.join(ROOT, 'results', '.cache', 'binance_v3_preds_1-300_v2.pkl'))
    uni = b8.band_universe(b4.daily_metrics(bf), onboard, meme, *b14.FULL)
    P = P[b3.membership_mask(P['ts'], P['ticker'].values, uni)]
    b3.EXP4_MAX = cand['cut']
    rule = d.get('entry_rule', 'True')
    ev = b14.events(P, 'short', age_min=prof['min_listing_days'], atr_max=prof['atr_max'],
                    entry_rule=rule if rule != 'True' else None, p_up_max=d['p_up_max'])
    tp = d['take_profit_pct'] or None
    T = (15.0, 3.0)
    variants = [
        ('A 리뷰 현재 (익절만)', dict(take_profit_pct=tp)),
        ('B 물타기만 (실전 지금)', dict(loss_add=True)),
        ('C 물타기+익절 (실전 변경안)', dict(take_profit_pct=tp, loss_add=True)),
        ('D 물타기+익절+트레일링 (모의 지금)', dict(take_profit_pct=tp, loss_add=True, trail=T)),
        ('E 익절+트레일링 (물타기 X)', dict(take_profit_pct=tp, trail=T)),
        ('F 아무것도 없음 (48h만)', dict()),
    ]
    for n in (8, 12, 16):
        variants.append((f'C + 동시 {n}개', dict(take_profit_pct=tp, loss_add=True, max_open=n)))
        variants.append((f'D + 동시 {n}개', dict(take_profit_pct=tp, loss_add=True, trail=T, max_open=n)))
    L = [f'# 청산 방식 비교 ({datetime.now():%Y-%m-%d %H:%M})', '',
         f"기준 리뷰 {os.path.basename(path)} · cut {cand['cut']} · p_up<{d['p_up_max']} · 익절 {tp} · 규칙 {rule} · 신호 {len(ev)} (리뷰 {cand.get('signals')})",
         f"리뷰 원본: {cand['metrics'].get('n'):.0f}건 ${cand['metrics'].get('pnl'):+,.0f} 낙폭 ${cand['max_drawdown_usd']:+,.0f} → A와 같으면 검산 통과",
         '1시간봉 근사(같은 봉 안에서는 불리한 쪽 먼저). 손익은 최초 $30(강한숏 $60) 기준, 물타면 증거금 2배.', '',
         '| 방식 | 건수 | 승률 | 손익 | 앞 6개월 | 뒤 6개월 | 최대 낙폭 | 손익/낙폭 | 청산 | 물탐 | 최악 1건 |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for name, kw in variants:
        kw.setdefault('take_profit_pct', None)
        t = b15.run_side_exit(ev, bf, 'short', 0.7, **kw)
        if t.empty:
            L.append(f'| {name} | 0 |')
            continue
        pnl, dd = t['pnl'].sum(), b9.max_dd(t)
        h1, h2 = t.loc[t.ts < split, 'pnl'].sum(), t.loc[t.ts >= split, 'pnl'].sum()
        added = int(t['loss_added'].sum()) if 'loss_added' in t else 0
        ratio = pnl / abs(dd) if dd else float('nan')
        L.append(f"| {name} | {len(t)} | {(t.pnl > 0).mean() * 100:.0f}% | ${pnl:+,.0f} | ${h1:+,.0f} | ${h2:+,.0f} | ${dd:+,.0f} | {ratio:.1f} | {int(t.liq.sum())} | {added} | ${t.pnl.min():+,.0f} |")
        print(L[-1], flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('저장:', OUT)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, 'w', encoding='utf-8') as f:
            f.write('# 실패\n\n```\n' + traceback.format_exc() + '```\n')
        raise
