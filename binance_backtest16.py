# -*- coding: utf-8 -*-
"""
binance_backtest16.py
---------------------
[2026-11-26 신설, 사용자 요청] 바이낸스 V3 숏 판정 기준(4h 예상수익 exp4 상한)을 -0.5 → -0.4 / -0.3 / -0.2 로 풀었을 때 비교.
bt15 E3(진입 0.7% + 정리 0.7% = 증거금 -4.2%, 327건 +$837)이 기준. 나머지(대상 1-300위·가드 상장 730일↑·ATR<2.5·7일<+50%·
시장 반등 대기·숏 손절 차단·$30(강한숏 exp4≤-1.0 $60)·3배·48h·청산 31.3%(7일 차단))는 bt14/15와 같음. RSI 규칙 없음(V3 탭은 원래 안 씀).
--cuts 로 다른 값 지정 가능(예: --cuts -0.5 -0.35 -0.25).
결과: reports/binance_backtest16_YYYYMMDD.md, reports/binance_backtest16_trades.csv
"""
import os
import sys
import json
import time
import argparse
import csv
from datetime import datetime, timedelta, timezone
from datetime import date
from pathlib import Path

import pandas as pd
from strategy_rules import short_tuning

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import binance_backtest2 as b2  # noqa: E402
import binance_backtest3 as b3  # noqa: E402
import binance_backtest4 as b4  # noqa: E402
import binance_backtest8 as b8  # noqa: E402
import binance_backtest9 as b9  # noqa: E402
import binance_backtest12 as b12  # noqa: E402
import binance_backtest14 as b14  # noqa: E402
import binance_backtest15 as b15  # noqa: E402

log = b2.log
EXIT_PCT = 0.7
CUTS = [-0.5, -0.4, -0.3, -0.2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--months', type=int, default=12)
    ap.add_argument('--cuts', type=float, nargs='+', default=CUTS)
    ap.add_argument('--result-json', type=Path)
    ap.add_argument('--require-prediction-cache', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--min-listing-days', type=int)
    ap.add_argument('--atr-max', type=float)
    ap.add_argument('--server-baseline-cut', type=float)
    ap.add_argument('--entry-rule', default='True')
    ap.add_argument('--p-up-max', type=float)
    ap.add_argument('--daily-tuning', action='store_true')
    ap.add_argument('--tuning-holdout', nargs=2, type=float, metavar=('P_UP_MAX', 'TAKE_PROFIT_PCT'))
    ap.add_argument('--take-profit-pct', type=float,
                    help='Net margin ROI target, 0 disables early take-profit')
    ap.add_argument('--test-end', type=date.fromisoformat,
                    help='Exclusive KST date boundary for a historical validation run')
    a = ap.parse_args()
    if a.test_end and not a.result_json:
        ap.error('--test-end requires --result-json')
    if a.require_prediction_cache and not a.result_json:
        ap.error('--require-prediction-cache requires --result-json')
    if (a.daily_tuning or a.tuning_holdout) and (not a.result_json or len(a.cuts) != 1):
        ap.error('Tuning requires a JSON output and one fixed exp4 cut')
    if a.tuning_holdout and (a.daily_tuning or not a.test_end):
        ap.error('--tuning-holdout requires --test-end and a fixed candidate')
    configured_p_up, configured_tp = short_tuning(Path(__file__).resolve().parent)
    p_up_max = a.p_up_max
    if p_up_max is None:
        p_up_max = configured_p_up if a.result_json else b3.PUP_MAX
    if not 0 < p_up_max <= 1:
        ap.error('--p-up-max must be greater than 0 and at most 1')
    take_profit_pct = a.take_profit_pct
    if take_profit_pct is None:
        take_profit_pct = configured_tp if a.result_json else 0
    if not 0 <= take_profit_pct < float('inf'):
        ap.error('--take-profit-pct must be finite and non-negative')
    t0 = time.time()
    with open(os.path.join(b2.BIN_DIR, '_symbols.json'), encoding='utf-8') as f:
        sym = json.load(f)
    onboard = {m['coin']: pd.Timestamp(int(m['onboard']), unit='ms') + pd.Timedelta(hours=9)
               for m in sym.values() if m.get('onboard')}
    if a.result_json:
        with open(os.path.join(b2.BIN_DIR, '_subtypes.json'), encoding='utf-8') as f:
            sub = json.load(f)
    else:
        sub = b3.fetch_subtypes()
    meme_set = {c for c, v in sub.items() if any('meme' in str(x).lower() for x in v)}
    bf = b2.load_dir(b2.BIN_DIR, 'binance_*_1h.csv')
    if a.test_end:
        boundary = pd.Timestamp(a.test_end)
        bf = {ticker: frame[frame.index < boundary] for ticker, frame in bf.items()}
        bf = {ticker: frame for ticker, frame in bf.items() if not frame.empty}
        if not bf:
            ap.error('No historical candles before --test-end')
    end = max(d.index[-1] for d in bf.values())
    test_start = (end.normalize() - pd.DateOffset(months=a.months)).replace(day=1)
    if a.test_end:
        test_start = boundary - pd.DateOffset(months=a.months)
    split = test_start + pd.DateOffset(months=a.months // 2)
    log(f"바이낸스 {len(bf)}종목 · 시험 {test_start:%Y-%m-%d}~{end:%Y-%m-%d}")
    M = b4.daily_metrics(bf)
    reuse_cache = True
    if a.result_json:
        from simulation_review import write_json

        b14.CACHE_DIR = str(a.result_json.parent / ".cache")
        b14.PRED_PKL = os.path.join(b14.CACHE_DIR, os.path.basename(b14.PRED_PKL))
        window_path = Path(b14.CACHE_DIR) / "prediction-window.json"
        window = [test_start.isoformat(), end.isoformat()]
        reuse_cache = window_path.exists() and json.loads(window_path.read_text(encoding="utf-8")) == window
        if not a.require_prediction_cache:
            window_path.unlink(missing_ok=True)
    P = b14.get_preds(bf, onboard, meme_set, M, test_start, end, reuse_cache=reuse_cache, cache_only=a.require_prediction_cache)
    if a.result_json and not a.require_prediction_cache:
        write_json(window_path, window)
    uni = b8.band_universe(M, onboard, meme_set, *b14.FULL)
    del M
    P = P[b3.membership_mask(P['ts'], P['ticker'].values, uni)]
    del uni
    if a.test_end and P.empty:
        ap.error('No predictions in the historical validation window')
    orig = b3.EXP4_MAX
    if a.daily_tuning or a.tuning_holdout:
        from short_daily_tuning import confirm, evaluate

        b3.EXP4_MAX = a.cuts[0]
        inputs = (P, bf, test_start, end, a.min_listing_days, a.atr_max, a.entry_rule,
                  (p_up_max, take_profit_pct))
        report = (evaluate(*inputs, EXIT_PCT) if a.daily_tuning
                  else confirm(*inputs, a.tuning_holdout, EXIT_PCT))
        b3.EXP4_MAX = orig
        write_json(a.result_json, {"status": "measured", "cut": a.cuts[0],
                                  "entry_rule": a.entry_rule, **report})
        return 0
    # All cuts use the same chronology. Sorting 2.5M rows again for each cut
    # exhausts Windows commit memory during the scheduled review.
    ordered = P.sort_values(['ts', 'ticker'])
    runs = []
    for c in a.cuts:
        b3.EXP4_MAX = c
        ev = b14.events(ordered, 'short', age_min=a.min_listing_days, atr_max=a.atr_max,
                        entry_rule=a.entry_rule if a.entry_rule != 'True' else None,
                        p_up_max=p_up_max, presorted=True)
        tr = b15.run_side_exit(ev, bf, 'short', EXIT_PCT, take_profit_pct=take_profit_pct or None,
                               report_inputs=bool(a.result_json and not runs))
        s = b2.stats(tr, split)
        hs = b12.half_stats(tr, split)
        dd = b9.max_dd(tr)
        runs.append((c, len(ev), s, hs, dd, tr))
        log(f"cut {c:+.2f}: 판정 {len(ev)} · {s['n']}건 ${s['pnl']:+,.0f} (앞 {s['h1']:+,.0f} / 뒤 {s['h2']:+,.0f}) 건당 {s['roi']:+.1f}% 청산 {s['liq']} 낙폭 ${dd:+,.0f}")
    del ordered
    b3.EXP4_MAX = orig
    if a.result_json:
        # [2026-12-07 사용자 요청] 활성 cut(첫 후보)의 5배 기준 손실 30%↑ 케이스 요약 → 토론 자료
        try:
            import loss_cases as lc
            from auto_entry_loss_review import paper_account_records

            account_error = None
            try:
                now_kst = datetime.now(timezone(timedelta(hours=9))).replace(tzinfo=None)
                local_end = end if end.tzinfo is None else end.tz_convert("Asia/Seoul").tz_localize(None)
                account_as_of = min(now_kst, local_end.to_pydatetime()) if a.test_end else now_kst
                account, account_source = paper_account_records(Path(SCRIPT_DIR), account_as_of)
            except (OSError, UnicodeError, csv.Error, ValueError, TypeError, KeyError) as error:
                account, account_source, account_error = None, None, type(error).__name__
            loss_cases = lc.summarize_backtest(runs[0][5], P, split, account_records=account, account_source=account_source) if runs else None
            if account_error and loss_cases is not None:
                loss_cases["account_source_error"] = account_error
        except Exception as error:  # 분석 실패가 시뮬레이션 결과 저장을 막지 않게
            loss_cases = {'error': f'{type(error).__name__}: {error}'[:300]}
        candidates = []
        for cut, signals, stats, half_stats, drawdown, _ in runs:
            metrics = {key: float(value) if pd.notna(value) else None
                       for key, value in stats.items()}
            halves = {half: {key: float(value) if pd.notna(value) else None
                             for key, value in stats.items()}
                      for half, stats in half_stats.items()}
            candidates.append({'cut': cut, 'signals': signals, 'metrics': metrics, 'halves': halves,
                               'max_drawdown_usd': float(drawdown)})
        write_json(a.result_json, {
            'date': a.result_json.stem, 'engine': 'binance_backtest16',
            'data_start': test_start.isoformat(), 'data_end': end.isoformat(),
            'prediction_end': P['ts'].max().isoformat() if not P.empty else None,
            'prediction_start': P['ts'].min().isoformat() if not P.empty else None,
            'server_profile': {'min_listing_days': a.min_listing_days, 'atr_max': a.atr_max,
                               'baseline_cut': a.server_baseline_cut},
            'entry_rule': a.entry_rule,
            'p_up_max': p_up_max,
            'take_profit_pct': take_profit_pct,
            'split': split.isoformat(), 'months': a.months, 'candidates': candidates,
            'loss_cases': loss_cases,
        })
        return 0
    os.makedirs(b2.REPORT_DIR, exist_ok=True)
    pd.concat([r[5].assign(cut=r[0]) for r in runs if not r[5].empty]).to_csv(
        os.path.join(b2.REPORT_DIR, 'binance_backtest16_trades.csv'), index=False, encoding='utf-8-sig')
    L = [f"# 바이낸스 V3 숏 — 판정 기준(exp4 상한) 완화 비교 ({datetime.now():%Y-%m-%d %H:%M})", "",
         f"시험 {test_start:%Y-%m-%d}~{end:%Y-%m-%d} (앞/뒤 나눔 {split:%Y-%m-%d}) · bt14/15와 같은 대상·가드 · $30(강한숏 $60)·3배·48h·청산 31.3%(7일 차단) · 비용 -4.2%(진입+정리 0.7%씩)", "",
         "| exp4 상한 | 진입 | 월평균 | 승률 | 건당 ROI | 청산 | $손익(1년) | 앞/뒤 6개월 | 최악월 | 마이너스 달 | 최대 낙폭 | 통과 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, nev, s, hs, dd, tr in runs:
        if not s['n']:
            continue
        ok = s['h1'] > 0 and s['h2'] > 0 and s['liqp'] <= 6
        L.append(f"| {c:+.2f}{' (현재)' if abs(c - orig) < 1e-9 else ''} | {s['n']} | {s['n'] / a.months:.0f} | {s['win']:.0f}% | {s['roi']:+.1f}% | {s['liq']} ({s['liqp']:.1f}%) | ${s['pnl']:+,.0f} | "
                 f"${s['h1']:+,.0f} / ${s['h2']:+,.0f} | ${s['worst']:+,.0f} | {s['mneg']}/{s['mon']} | ${dd:+,.0f} | {'✅' if ok else '❌'} |")
    L += ["", "통과 = 앞·뒤 6개월 모두 + 이고 청산 6% 이하. 현재(-0.5)가 327건 +$837(bt15 E3)이면 검산 통과.", "", f"소요 {time.time() - t0:.0f}초"]
    out = os.path.join(b2.REPORT_DIR, f"binance_backtest16_{datetime.now():%Y%m%d}.md")
    with open(out, 'w', encoding='utf-8') as f:
        f.write("\n".join(L) + "\n")
    log(f"결과 저장: {out}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
