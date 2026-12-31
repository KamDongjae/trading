# -*- coding: utf-8 -*-
"""
data_collector.py
------------------
trading_server.py와 같은 폴더에 놓고 별도로 돌리는 '데이터 수집 전용' 스크립트.
거래소 계좌/포지션은 전혀 안 건드리고, trading_server.py에 이미 있는 지표/점수 계산
함수(process_ticker)를 그대로 재사용해서 시세+지표+점수를 주기적으로 CSV에 append한다.

trading_server.py를 모듈로 import해서 쓰기 때문에, 서버가 실시간으로 계산하는 값과
100% 동일한 로직으로 로그가 쌓인다 — screener_prepump.py 같은 오프라인 분석 스크립트가
바로 읽을 수 있는 포맷(timestamp, ticker, price_krw, chg_30m_pct, vol_z, cvd_1h, rsi, ls_ratio)
을 기본으로 쓰되, long_score/short_score/prepump_score/preshort_score 등 나머지 지표도
같이 남겨서 나중에 배점 튜닝에 쓸 수 있게 한다.

사용법:
  python data_collector.py
  (Ctrl+C로 중지. trading_server.py를 이미 돌리고 있어도 상관없다 — 서버 상태를
   전혀 안 건드리고 계좌/포지션 파일도 안 만든다. 같은 기기에서 같이 돌려도 되고,
   기존 설계 의도대로 다른 기기에서 이 스크립트만 따로 돌려도 된다.)

파일 분리:
  ROTATE_DAYS(기본 3)일마다 새 CSV로 자동 분리된다. 파일명에 기간이 그대로 찍힌다
  (예: market_data_log_v3_20260703_20260705.csv). 스크립트를 중간에 껐다 켜도
  오늘 날짜가 진행 중이던 구간 안이면 그 파일에 이어서 쓰고, 구간이 지났으면
  새 파일로 넘어간다.

설정:
  COLLECT_INTERVAL_SEC - 몇 초마다 한 번씩 전 종목을 스캔해서 로그를 남길지 (기본 300초=5분)
  ROTATE_DAYS - 며칠마다 파일을 새로 분리할지 (기본 3일)
  CANDLE_INTERVAL_OVERRIDE - None이면 trading_server.py 기본값(1h) 그대로 사용.
                             "1h"/"2h"/"6h"/"12h" 중 하나로 고정하고 싶으면 지정.
"""
import os
import re
import sys
import csv
import hashlib
import json
import math
import time
import threading
from datetime import datetime, date, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import trading_server as srv  # noqa: E402  (trading_server.py를 같은 폴더에 둬야 함)
from data_paths import big_write_path  # noqa: E402  [2026-12-30] 큰 월별 바이낸스 CSV → D:\trading_data

COLLECT_INTERVAL_SEC = 300
CANDLE_INTERVAL_OVERRIDE = None  # 예: "1h" / "2h" / "6h" / "12h"
ROTATE_DAYS = 3  # 이 일수마다 새 CSV 파일로 분리 (파일명에 기간이 그대로 찍힘)

FILE_PATTERN = re.compile(r"^market_data_log_v3_(\d{8})_(\d{8})\.csv$")

CSV_HEADER = [
    "timestamp", "ticker", "price_krw", "price_usd",
    "chg_30m_pct", "vol_z", "cvd_1h", "rsi", "rsi_delta", "bb_percent",
    "ls_ratio", "atr_pct", "oi_change_pct", "funding", "vol_24h_m",
    "ema20", "ema60", "ema120", "box_high", "box_low", "recent_pct",
    "long_score", "short_score", "prepump_score", "preshort_score", "interval",
    # 롱/숏 Score(v3)의 세부 항목별 원점수 — 나중에 "어느 항목이 예측력이 있고
    # 어느 항목이 노이즈인지" 분석할 때 필요해서 같이 로깅한다.
    "ema_l", "ema_s", "pp_l", "pp_s", "cvd_l", "cvd_s",
    "oi_sc", "m30_l", "m30_s", "volz_sc", "liquidity_sc",
    # [2026-10-11 추가] 서버 점수 계산에 실제로 들어가는데 로그에 없던 입력값들.
    # 특히 regime: 예전 수집기는 시장 레짐을 한 번도 갱신하지 않아서(항상 'normal')
    # 로그에 찍힌 long/short 점수가 서버 화면 점수(하락장/횡보장 전용 로직 적용)와 달랐다.
    "regime", "extension_pct", "ema20_slope_pct", "price_cv_24h",
    "chg_5m", "chg_15m", "momentum_blend",
    "rsi_dwell_os_h", "rsi_dwell_ob_h", "bb_dwell_low_h", "bb_dwell_high_h", "hl_flag",
    # [2026-10-11 추가] 권장 최대 레버리지 / 청산위험 플래그(trading_server.calc_liq_risk)
    "max_lev", "liq_risk",
    # [2026-10-11 추가] 단일 판정(trading_server.calc_verdict)
    "verdict", "verdict_reason",
    # [2026-10-13 추가] 24h 상승확률(prob_model.py, trading_server.apply_prob_filter)
    "p_up",
    # [2026-10-15 추가] 4h 시장대비 기대수익%(prob_model 회귀) — 순위 탭 정렬 기준
    "exp4",
]

# 현재 로그 구간 상태 (get_output_path가 채워줌)
_current_period_start = None  # type: date
_current_output_csv = None


def _path_for_period(period_start: date) -> str:
    period_end = period_start + timedelta(days=ROTATE_DAYS - 1)
    return os.path.join(SCRIPT_DIR, f"market_data_log_v3_{period_start:%Y%m%d}_{period_end:%Y%m%d}.csv")


def _find_resumable_period():
    """재시작 시 기존에 쌓다 만 구간이 있으면(오늘 날짜가 그 구간 안이면) 새로 쪼개지 말고 이어붙인다."""
    best_start = None
    for name in os.listdir(SCRIPT_DIR):
        m = FILE_PATTERN.match(name)
        if not m:
            continue
        try:
            start = datetime.strptime(m.group(1), "%Y%m%d").date()
            end = datetime.strptime(m.group(2), "%Y%m%d").date()
        except ValueError:
            continue
        if start <= date.today() <= end:
            if best_start is None or start > best_start:
                best_start = start
    return best_start


def get_output_path() -> str:
    """오늘 날짜 기준으로 현재 몇 번째 3일 구간인지 계산해서, 구간이 바뀌었으면
    새 파일 경로로 갱신한다(헤더도 새로 씀). 재시작해도 기존 진행 중이던 구간이
    있으면 그 파일에 이어서 쓴다."""
    global _current_period_start, _current_output_csv
    today = date.today()
    if _current_period_start is None or today > _current_period_start + timedelta(days=ROTATE_DAYS - 1):
        resumable = _find_resumable_period()
        _current_period_start = resumable if resumable else today
        _current_output_csv = _path_for_period(_current_period_start)
        _ensure_header(_current_output_csv)
        print(f"📂 로그 파일: {_current_output_csv} "
              f"({_current_period_start:%Y-%m-%d} ~ {(_current_period_start + timedelta(days=ROTATE_DAYS-1)):%Y-%m-%d})")
    return _current_output_csv


def _ensure_header(path):
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADER)
        return
    _migrate_header_if_needed(path)


def _migrate_header_if_needed(path):
    """[2026-10-11 추가] 컬럼이 늘어난 뒤 예전 헤더로 시작한 '진행 중' 파일에 이어쓰면
    행마다 칸 수가 달라져서 pandas가 못 읽는다. 기존 헤더가 새 헤더의 앞부분과 같으면
    기존 행 뒤에 빈 칸을 채워 새 헤더로 한 번만 다시 쓴다(데이터 손실 없음, 원본은 .bak로 보관)."""
    try:
        with open(path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            old_header = next(reader, None)
            if old_header == CSV_HEADER:
                return
            if old_header is None or old_header != CSV_HEADER[:len(old_header)]:
                print(f"⚠️ {os.path.basename(path)} 헤더가 예상과 달라 마이그레이션 건너뜀")
                return
            rows = list(reader)
        pad = [""] * (len(CSV_HEADER) - len(old_header))
        backup = path + ".bak"
        if not os.path.exists(backup):
            os.replace(path, backup)
        tmp = path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(CSV_HEADER)
            for r in rows:
                w.writerow(r + pad[: max(0, len(CSV_HEADER) - len(r))])
        os.replace(tmp, path)
        print(f"🔧 {os.path.basename(path)} 헤더를 새 컬럼 포함으로 갱신 ({len(rows)}행, 원본: {os.path.basename(backup)})")
    except Exception as e:
        print(f"⚠️ 헤더 마이그레이션 실패({path}): {e}")


def _row_from_result(ts, r):
    comp = r.get("components", {}) or {}
    return [
        ts, r.get("ticker", ""), r.get("price", ""), r.get("price_usd", ""),
        r.get("chg_30m", ""), r.get("vol_z", ""), r.get("cvd_diff", ""),
        r.get("rsi", ""), r.get("rsi_delta", ""), r.get("bb_percent", ""),
        r.get("ls_ratio", ""), r.get("atr_pct", ""), r.get("oi_change_pct", ""),
        r.get("funding", ""), r.get("vol_24h_m", ""),
        r.get("ema20", ""), r.get("ema60", ""), r.get("ema120", ""),
        r.get("box_high", ""), r.get("box_low", ""), r.get("recent_pct", ""),
        r.get("long_score", ""), r.get("short_score", ""),
        r.get("prepump_score", ""), r.get("preshort_score", ""),
        srv.CANDLE_INTERVAL,
        comp.get("ema_l", ""), comp.get("ema_s", ""),
        comp.get("pp_l", ""), comp.get("pp_s", ""),
        comp.get("cvd_l", ""), comp.get("cvd_s", ""),
        comp.get("oi_sc", ""), comp.get("m30_l", ""), comp.get("m30_s", ""),
        comp.get("volz_sc", ""), comp.get("liquidity_sc", ""),
        r.get("regime", ""), r.get("extension_pct", ""), r.get("ema20_slope_pct", ""),
        r.get("price_cv_24h", ""), r.get("chg_5m", ""), r.get("chg_15m", ""),
        r.get("momentum_blend", ""),
        r.get("rsi_dwell_os_h", ""), r.get("rsi_dwell_ob_h", ""),
        r.get("bb_dwell_low_h", ""), r.get("bb_dwell_high_h", ""), r.get("hl_flag", ""),
        r.get("max_lev", ""), r.get("liq_risk", ""),
        r.get("verdict", ""), r.get("verdict_reason", ""),
        r.get("p_up", "") if r.get("p_up") is not None else "",
        r.get("exp4", "") if r.get("exp4") is not None else "",
    ]


def load_tickers():
    tickers_ref = [[]]
    try:
        price_data = srv.Bithumb.get_current_price("ALL")
        tickers_ref[0] = [k for k in list(price_data.keys()) if k != "date"][: srv.TOP_COIN_COUNT]
        print(f"✅ 티커 {len(tickers_ref[0])}개 로드")
    except Exception as e:
        tickers_ref[0] = ["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA", "TRX", "AVAX", "LINK", "BNB"]
        print(f"⚠️ 티커 로드 실패, 기본 목록 사용: {e}")
    return tickers_ref


_collector_regime_state = {"candidate": None, "since": 0.0}


def _score_all(tickers):
    results = []
    with ThreadPoolExecutor(max_workers=srv.MAX_WORKERS) as pool:
        futures = {pool.submit(srv.process_ticker, t): t for t in tickers}
        for fut in as_completed(futures):
            try:
                r = fut.result()
            except Exception as e:
                print(f"⚠️ {futures[fut]} 처리 실패: {e}")
                continue
            if r:
                results.append(r)
    return results


# ============================================================
# [2026-10-12 추가] 진입 신호(판정 롱/숏) 사후 수익률 기록
# 서버 calc_verdict가 낸 판정(LONG/SHORT)이 새로 켜진 순간을 '진입'으로 보고,
# 1h/2h/4h/6h/12h 뒤 수익률(방향 반영, %)과 12h 동안의 최대 유리/불리 폭을 채워서
# signal_outcomes_verdict.csv에 남긴다.
#   - 같은 티커·같은 방향 판정이 계속 켜져 있는 동안은 한 건으로 본다.
#     꺼졌다가 SIGNAL_REARM_MIN분 안에 다시 켜져도 같은 건(깜빡임 방지).
#   - 각 시점 수익률은 그 시각 이후 첫 수집 가격으로 채운다. 수집기가 꺼져 있어서
#     SIGNAL_LATE_MIN분 넘게 늦으면 비워두고 'missed'로 표시한다.
#   - 수집기를 껐다 켜도 CSV에서 미완료 건을 다시 읽어서 이어서 채운다.
# ============================================================
SIGNAL_LOG_CSV = os.path.join(SCRIPT_DIR, "signal_outcomes_verdict.csv")
SIGNAL_HORIZONS_H = [1, 2, 4, 6, 12]
SIGNAL_REARM_MIN = 60
SIGNAL_LATE_MIN = 15
SIGNAL_COLS = (["event_id", "start", "ticker", "direction", "reason", "entry_price",
                "long_score", "short_score", "prepump_score", "preshort_score",
                "regime", "max_lev", "liq_risk", "last_seen"]
               + [f"r{h}h" for h in SIGNAL_HORIZONS_H]
               + ["mfe_12h", "mae_12h", "status", "missed"])


class SignalTracker:
    def __init__(self, path=SIGNAL_LOG_CSV):
        self.path = path
        self.events = []
        self.load()

    def load(self):
        self.events = []
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    self.events.append(dict(r))
        except Exception as e:
            print(f"⚠️ 신호 기록 읽기 실패: {e}")

    def save(self):
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=SIGNAL_COLS, extrasaction="ignore")
                w.writeheader()
                for e in self.events:
                    w.writerow(e)
            os.replace(tmp, self.path)
        except Exception as e:
            print(f"⚠️ 신호 기록 저장 실패: {e}")

    @staticmethod
    def _dt(s):
        return datetime.strptime(s, "%Y-%m-%d %H:%M:%S")

    def update(self, now, rows):
        """now: datetime, rows: [{'ticker','price','verdict','verdict_reason',...}]"""
        prices = {r["ticker"]: r.get("price") for r in rows if r.get("price")}
        now_s = now.strftime("%Y-%m-%d %H:%M:%S")
        open_by_key = {}
        for e in self.events:
            open_by_key[(e["ticker"], e["direction"])] = e  # 마지막 건이 남음
        new_cnt = 0
        for r in rows:
            v = r.get("verdict")
            if v not in ("LONG", "SHORT") or not r.get("price"):
                continue
            key = (r["ticker"], v)
            last = open_by_key.get(key)
            if last and last.get("last_seen"):
                gap = (now - self._dt(last["last_seen"])).total_seconds() / 60
                if gap <= SIGNAL_REARM_MIN:
                    last["last_seen"] = now_s
                    continue
            e = {c: "" for c in SIGNAL_COLS}
            e.update({
                "event_id": f"{now:%Y%m%d%H%M}_{r['ticker']}_{v}", "start": now_s, "ticker": r["ticker"],
                "direction": v, "reason": r.get("verdict_reason", ""), "entry_price": r["price"],
                "long_score": r.get("long_score", ""), "short_score": r.get("short_score", ""),
                "prepump_score": r.get("prepump_score", ""), "preshort_score": r.get("preshort_score", ""),
                "regime": r.get("regime", ""), "max_lev": r.get("max_lev", ""), "liq_risk": r.get("liq_risk", ""),
                "last_seen": now_s, "status": "open", "mfe_12h": 0.0, "mae_12h": 0.0, "missed": "",
            })
            self.events.append(e)
            open_by_key[key] = e
            new_cnt += 1
        # 미완료 건 채우기
        for e in self.events:
            if e.get("status") != "open":
                continue
            try:
                start = self._dt(e["start"])
                entry = float(e["entry_price"])
                sign = 1 if e["direction"] == "LONG" else -1
            except Exception:
                e["status"] = "error"
                continue
            p = prices.get(e["ticker"])
            elapsed_min = (now - start).total_seconds() / 60
            if p and elapsed_min <= 12 * 60 + SIGNAL_LATE_MIN:
                ret = (float(p) / entry - 1) * 100 * sign
                try:
                    e["mfe_12h"] = round(max(float(e.get("mfe_12h") or 0), ret), 3)
                    e["mae_12h"] = round(min(float(e.get("mae_12h") or 0), ret), 3)
                except Exception:
                    pass
            missed = [m for m in str(e.get("missed") or "").split("|") if m]
            for h in SIGNAL_HORIZONS_H:
                col = f"r{h}h"
                if e.get(col) not in (None, "") or f"{h}h" in missed:
                    continue
                if elapsed_min < h * 60:
                    continue
                if p and elapsed_min - h * 60 <= SIGNAL_LATE_MIN:
                    e[col] = round((float(p) / entry - 1) * 100 * sign, 3)
                else:
                    missed.append(f"{h}h")
            e["missed"] = "|".join(missed)
            if all(e.get(f"r{h}h") not in (None, "") or f"{h}h" in missed for h in SIGNAL_HORIZONS_H):
                e["status"] = "done"
        return new_cnt


_signal_tracker = None


def _track_signals(ts, results):
    global _signal_tracker
    try:
        if _signal_tracker is None:
            _signal_tracker = SignalTracker()
        n = _signal_tracker.update(datetime.strptime(ts, "%Y-%m-%d %H:%M:%S"), results)
        _signal_tracker.save()
        if n:
            print(f"📌 새 진입 신호 {n}건 기록 → {os.path.basename(SIGNAL_LOG_CSV)}")
    except Exception as e:
        print(f"⚠️ 신호 추적 실패: {e}")


def _can_update_regime(ts, exchange, results, total):
    minimum = getattr(srv, "REGIME_MIN_RESULT_RATIO", 0.8)
    if total and len(results) >= minimum * total:
        return True
    print(f"[{ts}] {exchange} 레짐 유지: 채점 {len(results)}/{total}, 최소 {minimum:.0%}")
    return False


def _append_bithumb_auto_entry_inputs(ts, results):
    fields = ("ticker", "listing_days", "long_net4", "short_net4", "max_lev",
              "liq_risk", "regime", "verdict", "verdict_reason")
    month = ts[:7].replace("-", "")
    path = os.path.join(SCRIPT_DIR, f"bithumb_auto_entry_inputs_{month}.csv")
    with open(path, "a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(("timestamp", *fields))
        writer.writerows((ts, *(row.get(field) for field in fields)) for row in results)


def collect_once(tickers):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results = _score_all(tickers)
    # [2026-10-11 추가] 시장 레짐 갱신. 서버는 score_updater가 매 사이클 레짐을 갱신하지만
    # 수집기는 그 루프를 안 돌려서 srv.current_market_regime이 영원히 'normal'이었다.
    # 이번 결과로 레짐을 판정하고, 점수 계산 때 쓴 레짐과 다르면(첫 사이클/레짐 전환 시점)
    # 바뀐 레짐으로 한 번 더 계산해서 서버와 같은 로직의 점수가 로그에 남게 한다.
    try:
        # 첫 조회가 실패하면 10개 기본 목록으로 수집해도 전체 시장 레짐은 갱신하지 않는다.
        if _can_update_regime(ts, "빗썸", results, max(len(tickers), srv.TOP_COIN_COUNT)):
            raw_regime = srv.detect_market_regime(results)
            # [2026-10-12] 서버와 같은 시간 기준 디바운스(REGIME_CONFIRM_SECONDS, 15분) — 5~10분마다
            # 상승장↔횡보장이 뒤집히던 문제 완화. 구버전 서버면 디바운스 없이 그대로 사용.
            deb = getattr(srv, "debounce_regime_value", None)
            new_regime = deb(_collector_regime_state, srv.current_market_regime, raw_regime) if deb else raw_regime
            if new_regime != srv.current_market_regime:
                print(f"🧭 레짐 전환: {srv.current_market_regime} → {new_regime} (점수 재계산)")
                srv.current_market_regime = new_regime
                rescored = _score_all(tickers)
                if rescored:
                    results = rescored
    except Exception as e:
        print(f"⚠️ 레짐 판정 실패: {e}")
    # [2026-10-13] 24h 상승확률 + 판정 확률 필터(서버 score_updater와 동일). 구버전 서버면 건너뜀.
    filtered = False
    try:
        apf = getattr(srv, "apply_prob_filter", None)
        if apf and results:
            apf(results)
            filtered = True
    except Exception as e:
        print(f"⚠️ 상승확률 계산 실패: {e}")
    rows = [_row_from_result(ts, r) for r in results]
    out_path = get_output_path()  # 구간이 바뀌었으면 여기서 자동으로 새 파일로 전환됨
    if rows:
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        if filtered:
            try:
                _append_bithumb_auto_entry_inputs(ts, results)
            except OSError as e:
                print(f"⚠️ 빗썸 자동진입 입력 로그 저장 실패: {e}")
    print(f"[{ts}] {len(rows)}개 티커 로그 저장 (레짐 {srv.current_market_regime}) → {out_path}")
    _track_signals(ts, results)
    return len(rows)


# ============================================================
# [2026-11-23 사용자 요청] 바이낸스 탭 수집 — 서버 process_ticker_binance로 같은 주기에 채점해서
#  - market_data_log_binance_YYYYMM.csv (빗썸 로그와 같은 컬럼, 월별 파일)
#  - signal_outcomes_verdict_binance.csv (판정 진입 건별 1~12h 수익률, 빗썸 것과 같은 형식)
# 서버가 구버전(바이낸스 탭 없음)이면 조용히 건너뜀.
# ============================================================
BINANCE_SIGNAL_LOG_CSV = os.path.join(SCRIPT_DIR, "signal_outcomes_verdict_binance.csv")
BINANCE_SCORE_DIAGNOSTIC_HEADER = [
    "timestamp", "ticker", "long_score", "short_score",
    "model_profile", "model_version", "model_trained_at", "p_up", "exp4",
    "long_model_profile", "long_model_version", "long_model_trained_at",
    "p_up_krw", "exp4_krw", "ema20_gap_atr", "listing_days", "model_atr_pct", "r168",
    "verdict_before_filter", "long_pass", "short_pass", "verdict", "verdict_reason",
    "long_score_rank", "long_exp4_rank", "long_ema_rank", "short_exp4_rank",
    "short_cut_applied", "short_entry_rule", "short_cfg_version",
    "regime_4h_ret", "regime_24h_ret", "reject_reason",
    "ema20_gap_atr_floor_020", "ema20_gap_atr_floor_050",
    "long_ema_rank_floor_020", "long_ema_rank_floor_050",
]


# Separate monthly full-batch sidecar; do not change existing CSV schemas.
_SCORE_STRENGTH_FIELDS = [
    "relative_forecast_4h_pct", "score_scale_pct",
] + [
    f"{side}_{field}" for side in ("long", "short") for field in (
        "raw_points_signed", "strength_uncapped", "score_pre_adjustment",
        "floor_clipped", "ceiling_clipped", "zero_saturated",
        "hundred_saturated", "adjustment_points",
    )
]
_SCORE_STRENGTH_TIE_FIELDS = [
    f"{side}_{field}" for side in ("long", "short") for field in (
        "tie_count", "rank_low", "rank_high", "top3_boundary_tie",
    )
]
BINANCE_SCORE_STRENGTH_HEADER = [
    "timestamp", "ticker", "long_score", "short_score", "verdict",
    "candidate_count", "diag_available",
] + _SCORE_STRENGTH_FIELDS + _SCORE_STRENGTH_TIE_FIELDS


def _append_binance_score_strength_diagnostics(ts, results):
    """Observe final-score tie groups across the whole batch without mutation."""
    def score(row, side):
        try:
            v = float(row.get(f"{side}_score"))
            return v if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None

    groups = {}
    for side in ("long", "short"):
        counts = {}
        for r in results:
            v = score(r, side)
            if v is not None:
                counts[v] = counts.get(v, 0) + 1
        rank = 1
        group = {}
        for v in sorted(counts, reverse=True):
            n = counts[v]
            group[v] = (n, rank, rank + n - 1)
            rank += n
        groups[side] = group

    rows = []
    for r in results:
        diag = r.get("_score_strength_diag")
        available = isinstance(diag, dict) and all(k in diag for k in _SCORE_STRENGTH_FIELDS)
        row = {"timestamp": ts, "ticker": r.get("ticker", ""),
               "long_score": r.get("long_score"), "short_score": r.get("short_score"),
               "verdict": r.get("verdict", ""), "candidate_count": len(results),
               "diag_available": int(available)}
        if available:
            row.update({k: diag[k] for k in _SCORE_STRENGTH_FIELDS})
        for side in ("long", "short"):
            ties = groups[side].get(score(r, side))
            if ties is not None:
                n, lo, hi = ties
                row.update({f"{side}_tie_count": n, f"{side}_rank_low": lo,
                            f"{side}_rank_high": hi,
                            f"{side}_top3_boundary_tie": int(n > 1 and lo <= 3 <= hi)})
        rows.append(row)
    month = ts[:7].replace("-", "")
    path = big_write_path(f"binance_score_strength_diagnostics_v1_{month}.csv")
    # Fail closed if an unrelated file already occupies this new sidecar path.
    if os.path.exists(path) and os.path.getsize(path):
        with open(path, "r", newline="", encoding="utf-8") as f:
            if next(csv.reader(f), None) != BINANCE_SCORE_STRENGTH_HEADER:
                raise ValueError("score strength diagnostic header mismatch")
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BINANCE_SCORE_STRENGTH_HEADER)
        if f.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def _append_binance_score_diagnostics(ts, results, before_filter, diagnostics):
    profile = srv._pm_profile("binance")
    long_profile = "krw" if srv.BINANCE_LONG_MODEL == "krw" else profile
    models = {
        name: (srv.prob_model.load_model(name) or {}) if srv.prob_model is not None else {}
        for name in {profile, long_profile}
    }
    rows = []
    for r in results:
        ticker = r["ticker"]
        original, atr, r168 = before_filter[ticker]
        price, ema, atr_pct = (r.get(k) for k in ("price_usd", "ema20", "atr_pct"))
        gap = gap_020 = gap_050 = None
        if all(v is not None and math.isfinite(v) and v > 0 for v in (price, ema, atr_pct)):
            distance = 100 * (price / ema - 1)
            gap = distance / atr_pct
            gap_020 = distance / max(atr_pct, 0.20)
            gap_050 = distance / max(atr_pct, 0.50)
        verdict = r.get("verdict", "")
        status = f"PASS_{verdict}" if verdict in ("LONG", "SHORT") else diagnostics["rejects"].get(ticker, "NO_CANDIDATE")
        rows.append({
            **{k: r.get(k) for k in ("ticker", "long_score", "short_score", "p_up", "exp4",
                                    "p_up_krw", "exp4_krw", "listing_days", "verdict_reason")},
            "timestamp": ts, "verdict": verdict, "verdict_before_filter": original,
            "long_pass": int(verdict == "LONG"), "short_pass": int(verdict == "SHORT"),
            "model_atr_pct": atr, "r168": r168, "ema20_gap_atr": gap,
            "ema20_gap_atr_floor_020": gap_020, "ema20_gap_atr_floor_050": gap_050,
            "reject_reason": status,
            **{k: diagnostics.get(k) for k in ("short_cut_applied", "short_entry_rule", "short_cfg_version",
                                                "regime_4h_ret", "regime_24h_ret")},
            "model_profile": profile, "model_version": models[profile].get("version"),
            "model_trained_at": models[profile].get("trained_at"),
            "long_model_profile": long_profile, "long_model_version": models[long_profile].get("version"),
            "long_model_trained_at": models[long_profile].get("trained_at"),
        })
    longs = [r for r in rows if (r["long_score"] or 0) >= 50]
    shorts = [r for r in rows if r["short_pass"]]
    long_exp4 = "exp4_krw" if long_profile != profile else "exp4"
    for candidates, field, rank, direction in (
        (longs, "long_score", "long_score_rank", -1),
        (longs, long_exp4, "long_exp4_rank", -1),
        (longs, "ema20_gap_atr", "long_ema_rank", 1),
        (longs, "ema20_gap_atr_floor_020", "long_ema_rank_floor_020", 1),
        (longs, "ema20_gap_atr_floor_050", "long_ema_rank_floor_050", 1),
        (shorts, "exp4", "short_exp4_rank", 1),
    ):
        eligible = [r for r in candidates if r[field] is not None and math.isfinite(r[field])]
        for i, row in enumerate(sorted(eligible, key=lambda r: (direction * r[field], r["ticker"])), 1):
            row[rank] = i
    month = ts[:7].replace("-", "")
    path = big_write_path(f"binance_score_diagnostics_v2_{month}.csv")
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BINANCE_SCORE_DIAGNOSTIC_HEADER)
        if f.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def _append_binance_short_filter_shadow(ts, results):
    model_path = os.path.join(SCRIPT_DIR, "results", "binance_collector_weights.json")
    if not os.path.exists(model_path):
        return
    import pandas as pd
    from collector_score_features import FEATURES, FEATURE_TRANSFORM, make_features

    with open(model_path, "rb") as stream:
        model_data = stream.read()
    model = json.loads(model_data)
    trained = model["training"]["last_realized_exit_kst"]
    if trained >= ts or model["feature_transform"] != FEATURE_TRANSFORM:
        raise ValueError("숏 필터 비교 모델의 학습 종료 시각 또는 변환식 불일치")
    weights = [float(model["weights"][key]) for key in FEATURES]
    intercept = float(model["intercept"])
    if not all(math.isfinite(value) for value in (*weights, intercept)):
        raise ValueError("숏 필터 비교 모델의 가중치 오류")
    direct = ("atr_pct", "vol_z", "rsi", "rsi_delta", "bb_percent", "ls_ratio",
              "oi_change_pct", "funding", "price_usd", "ema20", "ema60")
    frame = pd.DataFrame.from_records(
        ({**{key: row.get(key) for key in direct}, "cvd_1h": row.get("cvd_diff"),
          "chg_30m_pct": row.get("chg_30m")} for row in results)
    ).apply(pd.to_numeric, errors="coerce")
    frame["timestamp"] = ts
    frame["ema_gap"] = 100 * (frame.price_usd / frame.ema20 - 1)
    frame["trend"] = 100 * (frame.ema20 / frame.ema60 - 1)
    estimate = make_features(frame).to_numpy() @ weights + intercept
    percentiles = pd.Series(-estimate).rank(pct=True)
    model_id = hashlib.sha256(model_data).hexdigest()[:12]
    month = ts[:7].replace("-", "")
    path = big_write_path(f"binance_short_filter_shadow_{month}.csv")
    with open(path, "a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(("timestamp", "ticker", "verdict", "model_id", "trained_through",
                             "predicted_4h_relative_pct", "short_percentile",
                             "short_pass_top50", "short_pass_top20"))
        for row, prediction, percentile in zip(results, estimate, percentiles):
            verdict = row.get("verdict", "")
            writer.writerow((ts, row["ticker"], verdict, model_id, trained, round(prediction, 6),
                             round(percentile, 6), int(verdict == "SHORT" and percentile > .5),
                             int(verdict == "SHORT" and percentile > .8)))


BINANCE_MODEL_JOBS = False   # 바이낸스 1시간봉 이어받기 + 바이낸스 전용 모델 재학습(아래 _maybe_background_jobs)
# [2026-11-25 사용자 요청] 바이낸스 V3 모델(서버 BINANCE_PROB_PROFILE='binance_v3'): 1시간봉 이어받기(20시간마다) + V3 재학습(1주마다)
BINANCE_V3_MODEL_JOBS = True
_bn_state = {"tickers_ref": None, "tracker": None, "regime": {"candidate": None, "since": 0.0}}


def _binance_on():
    return bool(getattr(srv, "BINANCE_ENABLED", False)) and hasattr(srv, "process_ticker_binance")


def _binance_start():
    if not _binance_on() or _bn_state["tickers_ref"] is not None:
        return
    ref = [[]]
    try:
        ref[0] = srv.get_binance_tickers()
        print(f"✅ 바이낸스 티커 {len(ref[0])}개 로드")
    except Exception as e:
        print(f"⚠️ 바이낸스 티커 로드 실패: {e}")
    _bn_state["tickers_ref"] = ref
    threading.Thread(target=srv.ticker_updater_binance, args=(ref,), daemon=True).start()
    threading.Thread(target=srv.price_updater_binance, args=(ref,), daemon=True).start()


def collect_binance_once():
    if not _binance_on() or not _bn_state["tickers_ref"] or not _bn_state["tickers_ref"][0]:
        return 0
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tickers = tuple(_bn_state["tickers_ref"][0])
    results = []
    with ThreadPoolExecutor(max_workers=srv.MAX_WORKERS) as pool:
        futs = {pool.submit(srv.process_ticker_binance, t): t for t in tickers}
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except Exception:
                r = None
            if r:
                results.append(r)
    if not results:
        print(f"[{ts}] 바이낸스 0개")
        return 0
    try:
        if _can_update_regime(ts, "바이낸스", results, len(tickers)):
            raw = srv.detect_market_regime(results)
            srv.current_market_regime_binance = srv.debounce_regime_value(
                _bn_state["regime"], srv.current_market_regime_binance, raw)
    except Exception as e:
        print(f"⚠️ 바이낸스 레짐 판정 실패: {e}")
    before_filter = {}
    for r in results:
        features = r.get("_pmf") or {}
        before_filter[r["ticker"]] = (r.get("verdict", ""), features.get("atr_pct"), features.get("r168"))
    try:
        diagnostics = {}
        srv.apply_prob_filter(results, 'binance', diagnostics=diagnostics)
    except Exception as e:
        print(f"⚠️ 바이낸스 상승확률 계산 실패: {e}")
    else:
        try:
            _append_binance_score_diagnostics(ts, results, before_filter, diagnostics)
        except Exception as e:
            print(f"⚠️ 바이낸스 점수 진단 로그 저장 실패: {e}")
        try:
            _append_binance_short_filter_shadow(ts, results)
        except Exception as e:
            print(f"⚠️ 바이낸스 숏 필터 비교 로그 저장 실패: {e}")
    path = big_write_path(f"market_data_log_binance_{datetime.now():%Y%m}.csv")
    new = not os.path.exists(path)
    try:
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(CSV_HEADER)
            w.writerows([_row_from_result(ts, r) for r in results])
    except Exception as e:
        print(f"⚠️ 바이낸스 로그 저장 실패: {e}")
    try:
        if _bn_state["tracker"] is None:
            _bn_state["tracker"] = SignalTracker(BINANCE_SIGNAL_LOG_CSV)
        n = _bn_state["tracker"].update(datetime.strptime(ts, "%Y-%m-%d %H:%M:%S"), results)
        _bn_state["tracker"].save()
        if n:
            print(f"📌 바이낸스 새 진입 신호 {n}건 → {os.path.basename(BINANCE_SIGNAL_LOG_CSV)}")
    except Exception as e:
        print(f"⚠️ 바이낸스 신호 추적 실패: {e}")
    # Independent sidecar after existing market-log and signal-tracker writes.
    try:
        _append_binance_score_strength_diagnostics(ts, results)
    except Exception as e:
        print(f"⚠️ 바이낸스 점수 강도 진단 로그 저장 실패: {e}")
    print(f"[{ts}] 바이낸스 {len(results)}개 저장 (레짐 {srv.current_market_regime_binance})")
    return len(results)


# [2026-10-11 추가] 코드 자동 재적용. 매일 리포트 작업이 trading_server.py/data_collector.py를
# 고치면, 수집기는 다음 사이클 시작 전에 그걸 감지하고 스스로 종료한다 — run_collector.bat의
# 재시작 루프가 30초 뒤 새 코드로 다시 띄운다(bat 없이 직접 돌릴 땐 그냥 종료됨).
_WATCH_FILES = [os.path.join(SCRIPT_DIR, 'trading_server.py'), os.path.abspath(__file__),
                os.path.join(SCRIPT_DIR, 'trading_client.py'),  # 클라만 바뀌어도 재시작→즉시 push
                os.path.join(SCRIPT_DIR, 'prob_model.py')]

def _snapshot_mtimes():
    out = {}
    for pth in _WATCH_FILES:
        try:
            out[pth] = os.path.getmtime(pth)
        except OSError:
            out[pth] = None
    return out

_START_MTIMES = _snapshot_mtimes()

def _code_changed():
    now = _snapshot_mtimes()
    return [os.path.basename(p) for p in now if now[p] != _START_MTIMES.get(p)]


# [2026-10-12 추가] GitHub 자동 push — 수집기가 auto_git_push.bat(같은 폴더)를 직접 실행한다.
# 시작할 때 한 번(= 코드가 바뀌어 재시작될 때마다) + AUTO_PUSH_INTERVAL_MIN 분마다.
# bat은 바뀐 게 없으면 아무것도 안 하고, 결과는 git_push_log.txt에 남는다. 수집은 기다리지 않음.
AUTO_PUSH_BAT = os.path.join(SCRIPT_DIR, "auto_git_push.bat")
AUTO_PUSH_INTERVAL_MIN = 30
_last_push = [0.0]

def _maybe_auto_push(force=False):
    try:
        if os.name != "nt" or not os.path.exists(AUTO_PUSH_BAT):
            return
        now = time.time()
        if not force and now - _last_push[0] < AUTO_PUSH_INTERVAL_MIN * 60:
            return
        _last_push[0] = now
        import subprocess
        subprocess.Popen(["cmd", "/c", AUTO_PUSH_BAT], cwd=SCRIPT_DIR,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        print("⬆️ GitHub 자동 push 실행(결과: git_push_log.txt)")
    except Exception as e:
        print(f"⚠️ 자동 push 실행 실패: {e}")


# [2026-10-13 추가] 과거 캔들(1시간봉 2년/일봉 3년) 자동 다운로드 — history_downloader.py.
# 수집기가 켜질 때 마지막 완료 후 20시간이 지났으면 백그라운드 스레드로 돌린다(수집은 안 기다림).
# 결과는 history/ 폴더, 로그는 history/_download_log.txt 와 이 콘솔(📚)로 나온다.
def _maybe_history_download():
    try:
        import history_downloader as hd
    except Exception as e:
        print(f"⚠️ history_downloader 불러오기 실패: {e}")
        return
    try:
        if not hd.due():
            return
    except Exception:
        pass
    def _job():
        try:
            hd.run()
        except Exception as e:
            print(f"⚠️ 과거 캔들 다운로드 실패: {e}")
    threading.Thread(target=_job, daemon=True).start()


# [2026-10-13 추가] 과거 캔들 다운로드 + 24h 상승확률 모델 재학습을 한 백그라운드 스레드에서 순서대로.
# 시작할 때 + MODEL_CHECK_INTERVAL_MIN 분마다 확인하고, 할 일이 있을 때만 돈다(수집은 기다리지 않음).
#  1) scikit-learn이 없으면 pip로 한 번 설치 시도
#  2) history_downloader.due()면 다운로드(약 35분)
#  3) prob_model.due()(모델 없음/20시간 경과)면 재학습(1분 안팎) → 서버/수집기가 파일 변경을 보고 자동으로 새 모델 사용
MODEL_CHECK_INTERVAL_MIN = 60
_bg_state = {"running": False, "last_check": 0.0, "pip_tried": False}

def _ensure_sklearn():
    try:
        import sklearn  # noqa: F401
        return True
    except Exception:
        pass
    if _bg_state["pip_tried"]:
        return False
    _bg_state["pip_tried"] = True
    print("📦 scikit-learn 설치 시도 중 (상승확률 모델용)...")
    try:
        import subprocess
        kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
        res = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "scikit-learn"],
                             capture_output=True, text=True, timeout=900, **kw)
        print(f"📦 scikit-learn 설치 {'완료' if res.returncode == 0 else '실패: ' + (res.stderr or '')[-300:]}")
        import importlib
        importlib.invalidate_caches()
        import sklearn  # noqa: F401
        return True
    except Exception as e:
        print(f"⚠️ scikit-learn 설치 실패: {e}")
        return False

def _maybe_background_jobs(force=False):
    now = time.time()
    if _bg_state["running"]:
        return
    if not force and now - _bg_state["last_check"] < MODEL_CHECK_INTERVAL_MIN * 60:
        return
    _bg_state["last_check"] = now
    # [2026-10-17] 학습(과거 캔들 다운로드·scikit-learn 설치·재학습)은 PC(윈도우)에서만.
    # Termux 등 다른 기기는 scikit-learn 빌드가 안 되고(매번 설치 시도로 CPU만 씀) 2년치 다운로드도 불필요 —
    # git pull로 받은 models/prob_model_lite.json으로 p_up·exp4 계산만 한다.
    if os.name != "nt":
        try:
            import sklearn  # noqa: F401
        except Exception:
            if not _bg_state.get("lite_notice"):
                _bg_state["lite_notice"] = True
                print("ℹ️ 이 기기는 모델 학습 안 함 — PC가 만든 경량 모델(models/prob_model_lite.json, git pull로 갱신) 사용")
            return
    def _job():
        _bg_state["running"] = True
        try:
            try:
                import history_downloader as hd
                if hd.due():
                    hd.run()
            except Exception as e:
                print(f"⚠️ 과거 캔들 다운로드 실패: {e}")
            try:
                import prob_model as pm
                if pm.due() and _ensure_sklearn():
                    pm.train()
            except Exception as e:
                print(f"⚠️ 상승확률 모델 학습 실패: {e}")
            # [2026-11-23] 바이낸스: 1시간봉 이어받기(20시간마다) → 바이낸스 전용 모델 재학습.
            # 2차 백테스트에서 바이낸스 학습 모델은 청산이 많아(22~28%) 탈락 → 서버는 원화 모델을 씀. 그래서 기본 꺼 둠.
            # 서버 BINANCE_PROB_PROFILE='binance'로 바꿀 때 같이 True로.
            try:
                import prob_model as pm
                _v3 = BINANCE_V3_MODEL_JOBS and getattr(srv, "BINANCE_PROB_PROFILE", "") == "binance_v3" and hasattr(pm, "build_dataset_v3")
                if (BINANCE_MODEL_JOBS or _v3) and _binance_on() and hasattr(pm, "BINANCE_HISTORY_DIR") and os.path.isdir(pm.BINANCE_HISTORY_DIR):
                    st_path = os.path.join(pm.BINANCE_HISTORY_DIR, "_status.json")
                    try:
                        age_h = (time.time() - os.path.getmtime(st_path)) / 3600
                    except OSError:
                        age_h = 999
                    if age_h >= 20:
                        import binance_history_downloader as bhd
                        print("📚 바이낸스 1시간봉 이어받기 시작")
                        bhd.main()
                    if BINANCE_MODEL_JOBS and pm.due('binance') and _ensure_sklearn():
                        print("🧠 바이낸스 모델 학습 시작")
                        pm.train(profile='binance')
                    if _v3 and pm.due('binance_v3') and _ensure_sklearn():
                        print("🧠 바이낸스 V3 모델 후보 학습 시작")
                        pm.train(profile='binance_v3', only_if_due=True)
            except Exception as e:
                print(f"⚠️ 바이낸스 history/모델 작업 실패: {e}")
            # [2026-12-09 사용자 요청] 예측 탭(chart_forecast) 모델도 20시간마다 재학습. 위 바이낸스 1시간봉 이어받기 뒤라 최신 데이터 사용.
            # 메모리를 많이 써서(수 GB) 별도 프로세스로 돌림 → 끝나면 메모리 반환. 결과 models/chart_forecast*.pkl/json, 로그 reports/chart_forecast_train_log.txt
            try:
                # 로그 파일 시각 기준 = 실패해도 20시간 동안 재시도 안 함(메모리 많이 쓰는 학습을 매시간 반복하지 않게)
                cf_path = os.path.join(SCRIPT_DIR, "reports", "chart_forecast_train_log.txt")
                age_h = (time.time() - os.path.getmtime(cf_path)) / 3600 if os.path.exists(cf_path) else 999
                if age_h >= 20 and _ensure_sklearn():
                    import subprocess
                    print("🧠 예측 탭(chart_forecast) 모델 학습 시작")
                    with open(os.path.join(SCRIPT_DIR, "reports", "chart_forecast_train_log.txt"), "w", encoding="utf-8") as lf:
                        res = subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, "chart_forecast.py")], cwd=SCRIPT_DIR,
                                             stdout=lf, stderr=subprocess.STDOUT, timeout=7200,
                                             env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    print(f"🧠 예측 탭 모델 학습 {'완료' if res.returncode == 0 else f'실패(코드 {res.returncode}) — 로그 확인'}")
            except Exception as e:
                print(f"⚠️ 예측 탭 모델 학습 실패: {e}")
        finally:
            _bg_state["running"] = False
    threading.Thread(target=_job, daemon=True).start()


# [2026-10-27 추가] 수집 워치독 — 10/24 19:14 수집기가 에러·종료 기록 없이 멈춰서(행)
# 62시간 동안 로그가 끊겼다. 프로세스가 살아 있으니 run_collector.bat의 재시작 루프도 안 걸렸다.
# 로그 저장에 성공할 때마다 시각을 남기고, 별도 스레드가 WATCHDOG_MIN분 넘게 갱신이 없으면 재시작한다.
#  - run_collector.bat로 실행 중(환경변수 PYRAMIDE_BAT=1)이면 그냥 종료 → bat가 30초 뒤 다시 띄움
#  - 직접 실행 중이면 같은 명령으로 새 프로세스를 띄우고 자기는 종료
WATCHDOG_MIN = 20
_last_ok = [time.time()]


def _watchdog():
    while True:
        time.sleep(60)
        idle = (time.time() - _last_ok[0]) / 60
        if idle < WATCHDOG_MIN:
            continue
        try:
            print(f"🐶 워치독: {idle:.0f}분째 로그 저장 없음 — 수집기 재시작", flush=True)
        except Exception:
            pass
        try:
            if os.environ.get("PYRAMIDE_BAT") != "1":
                import subprocess
                flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
                subprocess.Popen([sys.executable, os.path.abspath(__file__)] + sys.argv[1:],
                                 cwd=SCRIPT_DIR, creationflags=flags)
        except Exception as e:
            try:
                print(f"⚠️ 워치독 새 프로세스 실행 실패: {e}", flush=True)
            except Exception:
                pass
        os._exit(3)


def main():
    if CANDLE_INTERVAL_OVERRIDE:
        srv.CANDLE_INTERVAL = CANDLE_INTERVAL_OVERRIDE
    print("=" * 50)
    print("데이터 수집기 시작 (계좌/포지션 없음 — 시세+지표+점수만 CSV로 로깅)")
    print(f"{ROTATE_DAYS}일마다 파일 자동 분리 | 출력 파일: {get_output_path()}")
    print(f"수집 주기: {COLLECT_INTERVAL_SEC}초 | 기준봉: {srv.CANDLE_INTERVAL}")
    print("중지: Ctrl+C")
    print("=" * 50)

    tickers_ref = load_tickers()

    # 시세 캐시(latest_prices/latest_prices_usd)를 채워주는 백그라운드 스레드.
    # trading_server.py의 것을 그대로 재사용 — process_ticker가 여기 의존한다.
    threading.Thread(target=srv.ticker_updater, args=(tickers_ref,), daemon=True).start()
    threading.Thread(target=srv.price_updater, args=(tickers_ref,), daemon=True).start()

    print("시세 캐시 준비 중... (5초 대기)")
    time.sleep(5)

    try:
        get_funding = getattr(srv, "get_all_funding_rates", None)
        if get_funding:
            get_funding()
    except Exception:
        pass

    # [2026-10-11 변경] 예전엔 '수집 후 300초 쉬기'라서 수집 시간(20초 안팎)만큼 주기가
    # 계속 밀렸다(실측 평균 5.4분 간격). 이제 시작 시각 기준 고정 주기로 돈다 — 수집이
    # 오래 걸려 한 주기를 넘기면 밀린 회차는 건너뛰고 다음 정시 회차부터 다시 맞춘다.
    next_run = time.time()
    _last_ok[0] = time.time()
    threading.Thread(target=_watchdog, daemon=True, name="watchdog").start()
    print(f"🐶 워치독 켜짐: {WATCHDOG_MIN}분 넘게 로그 저장이 없으면 자동 재시작")
    _maybe_auto_push(force=True)
    try:
        _binance_start()  # [2026-11-23] 바이낸스 탭
    except Exception as e:
        print(f"⚠️ 바이낸스 수집 시작 실패: {e}")
    _maybe_background_jobs(force=True)
    while True:
        _maybe_auto_push()
        _maybe_background_jobs()
        changed = _code_changed()
        if changed:
            print(f"🔄 코드 변경 감지({', '.join(changed)}) — 새 코드로 재시작하려고 종료합니다")
            sys.exit(0)
        try:
            tickers = tickers_ref[0]
            if not tickers:
                time.sleep(2)
                continue
            # [2026-11-23] 0개 저장(빗썸 캔들 조회 전부 실패 등)은 성공으로 치지 않는다 —
            # 11/23 01:01부터 5시간 넘게 0개 저장인데 워치독이 안 걸렸던 문제. 이제 0개가
            # WATCHDOG_MIN(20분) 넘게 이어지면 워치독이 종료 → run_collector.bat가 30초 뒤 재실행.
            n_saved = collect_once(tickers)
            if n_saved:
                _last_ok[0] = time.time()
        except Exception as e:
            print(f"⚠️ 수집 실패: {e}")
        try:
            collect_binance_once()  # [2026-11-23] 바이낸스 탭
        except Exception as e:
            print(f"⚠️ 바이낸스 수집 실패: {e}")
        next_run += COLLECT_INTERVAL_SEC
        now = time.time()
        if next_run < now:
            next_run = now + (COLLECT_INTERVAL_SEC - (now - next_run) % COLLECT_INTERVAL_SEC)
        time.sleep(max(0.0, next_run - time.time()))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n데이터 수집기 종료")
