# -*- coding: utf-8 -*-
"""
주문용 클라이언트 (trading_client.py)
- 포지션 개수 많아도 짤리지 않도록 높이 크게 조정
"""
from math import isfinite
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog, colorchooser, filedialog
import os
import csv
import sys
from datetime import datetime, timedelta, timezone
import json
import tempfile
import re
import time
import random
import requests
import threading
import hashlib
from pathlib import Path
from strategy_rules import BINANCE_V3_ROUND_TRIP_COST_PRICE_PCT, short_tuning

CLIENT_SOURCE_ID = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
from collections import deque
try:
    import sizing_rule  # [2026-11-22] 진입 금액 사용자 정의 규칙(C언어 형식 if/else)
except Exception as _e:
    sizing_rule = None
    print(f"⚠️ sizing_rule.py 를 못 불러옴 — 사용자 정의 진입 금액 사용 불가: {_e}")
try:
    import live_tab  # [2026-12-15 사용자 요청] 실전 탭(바이낸스 USDT 선물 조회·주문 + API 키 등록)
except Exception as _e:
    live_tab = None
    print(f"⚠️ live_tab.py 를 못 불러옴 — 실전 탭 사용 불가: {_e}")

# ============================================================
# 저장 경로
# ============================================================
DEFAULT_LEVERAGE = 3
MANUAL_SAME_SIDE_WARNING_COUNT = 3
FALLBACK_MIN_SCORE = 75
FALLBACK_PP_MIN_SCORE = 80
FALLBACK_WATCH_MIN_SCORE = 65
STALE_SEC = 15

try:
    _fallback_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _fallback_dir = os.getcwd()

_ANDROID_PUBLIC_DIR = "/storage/emulated/0/Documents"
_WINDOWS_PAPER_STATE = None
if os.name == "nt":
    from paper_state_paths import windows_paper_root
    _WINDOWS_PAPER_STATE = windows_paper_root()
    _ANDROID_PUBLIC_DIR = _WINDOWS_PAPER_STATE[0]
_BT_GATE_SELF_TEST = __name__ == "__main__" and sys.argv[1:2] == ['--test-bt-gate']
if _BT_GATE_SELF_TEST:  # 로그 재생 시 쓰기 시험이나 명령 폴더 생성 없이 읽기만 한다.
    SCRIPT_DIR = _ANDROID_PUBLIC_DIR if os.path.isdir(_ANDROID_PUBLIC_DIR) else _fallback_dir
else:
    try:
        os.makedirs(_ANDROID_PUBLIC_DIR, exist_ok=True)
        # [2026-12-15] 서버·수집기와 같은 테스트 파일을 동시에 지우다 실패해 다른 폴더로 빠지지 않게(서버와 같은 수정)
        _t = os.path.join(_ANDROID_PUBLIC_DIR, f".write_test_{os.getpid()}")
        for _try in range(5):
            try:
                with open(_t, "w") as _f:
                    _f.write("ok")
                os.remove(_t)
                break
            except OSError:
                if _try == 4:
                    raise
                time.sleep(0.5)
        SCRIPT_DIR = _ANDROID_PUBLIC_DIR
    except Exception:
        if _WINDOWS_PAPER_STATE and _WINDOWS_PAPER_STATE[1]:
            raise
        SCRIPT_DIR = _fallback_dir

MARKET_SNAPSHOT = os.path.join(SCRIPT_DIR, "server_market.csv")
MARKET_SNAPSHOT_UPBIT = os.path.join(SCRIPT_DIR, "server_market_upbit.csv")
MARKET_SNAPSHOT_BINANCE = os.path.join(SCRIPT_DIR, "server_market_binance.csv")  # [2026-11-23] 바이낸스 탭
EXCHANGE_LABELS = {"bithumb": "빗썸", "upbit": "업비트", "binance": "바이낸스"}  # [2026-11-23] 바이낸스 탭
EXCHANGE_SNAPSHOTS = {"bithumb": MARKET_SNAPSHOT, "upbit": MARKET_SNAPSHOT_UPBIT, "binance": MARKET_SNAPSHOT_BINANCE}  # [2026-11-23] 바이낸스 탭
ACCOUNT_SNAPSHOT = os.path.join(SCRIPT_DIR, "server_account.csv")
CMD_DIR = os.path.join(SCRIPT_DIR, "server_cmds")
RESULTS_FILE = os.path.join(SCRIPT_DIR, "server_results.csv")
HISTORY_FILE = os.path.join(SCRIPT_DIR, "trade_history_usd.csv")  # 서버가 실제로 쓰는 파일명과 일치시킴(기존엔 이름이 달라서 청산기록이 항상 비어 보였음)
AUTO_ENTRY_FILE = os.path.join(SCRIPT_DIR, "auto_entry.json")  # [2026-11-21 추가] 자동진입 체크박스 상태(기기별)
AUTO_ENTRY_LOG = os.path.join(SCRIPT_DIR, "auto_entry_log.csv")  # 자동진입 기록
AUTO_RESHADOW_ENABLED = True
AUTO_RESHADOW_H = 72
AUTO_RESHADOW_LOG = 'auto_entry_shadow.csv'
AUTO_BT_GATE_LOG = 'auto_entry_bt_gate.csv'
AUTO_BT_GATE_LOG_ENABLED = True  # 일반 자동진입 직전 바이낸스 숏 참고 기록만 켜고 끈다.
AUTO_BT_GATE_CSV = 'auto_bt_gate_log.csv'
AUTO_ENTRY_USD = 30         # 자동진입 증거금($) 기본값 — 설정 창에서 바꿀 수 있음  [2026-11-22 수동] 200→30 (1년 백테스트 3배·48h·$30 추천값)
AUTO_ENTRY_LEVERAGE = 3     # 자동진입 레버리지 기본값  [2026-11-22 수동] 10→3  [2026-12-05 사용자 요청] 3→5
AUTO_ENTRY_LEVERAGE = 3     # [2026-12-07 사용자 요청] 5→3 (손실 토론: 5배 환산 시 숏 21% -30%↓·보유 중 52% -30% 도달, 롱 일괄 강제청산). 되돌리기: 5 + AUTO_ENTRY_LEV_MAX=0 또는 backups\20261207\trading_client.py
AUTO_ENTRY_LEV_MIGRATE_20261205 = True  # [2026-12-05] 저장된 설정(auto_entry.json)의 lev를 한 번만 5로 바꿈. 이후 설정 창에서 바꾼 값은 유지
AUTO_ENTRY_LEV_MIGRATE_20261207 = True  # [2026-12-07 사용자 요청] 저장된 설정의 lev를 한 번만 3으로 바꿈
AUTO_ENTRY_LEV_MAX = 3      # [2026-12-07 사용자 요청] 자동진입 주문 배율 상한(설정 창 값이 더 커도 이 값으로 제한, 12/6 PROM 4배·USUAL 5배 진입 방지). 0이면 끔
AUTO_ENTRY_HOLD_H = 48      # 자동진입 포지션 자동 정리(시간) 기본값, 0이면 안 함  [2026-11-22 수동] 12→48
AUTO_ENTRY_BINANCE_LONG_HOLD_H = 12   # [2026-12-03 17시 수동, 사용자 요청] 바이낸스 롱 자동진입만 12h 뒤 정리(가상 백테스트 48h -$81.9 → 12h +$47.5). 숏·빗썸은 hold_h 그대로. 0이면 끔(전부 hold_h). 되돌리기: 0 또는 backups\20261203\trading_client.py
# [2026-11-26 수동, 사용자 요청] 수익 유지 컷: 자동진입 포지션이 가격 기준 이익 ACT% 이상 났다가, 최대 이익에서 GIVE%p 되돌리면 48h 전이라도 정리.
#   1년 백테스트(reports/exit_study_20261126.md, V3 숏 327건·비용 -4.2%): 48h 고정 +$837 → 15%후 3%p +$848(월 중앙 +$30→+$54, 앞뒤 모두 +). 끄려면 False
AUTO_TRAIL_ON = True
AUTO_TRAIL_ACT_PCT = 15.0    # 가격 기준 이익(숏은 하락폭) 이 % 이상 나면 추적 시작
AUTO_TRAIL_GIVE_PCT = 3.0    # 최대 이익 지점에서 이 %p 되돌리면 정리
AUTO_ENTRY_AMT_MODE = "usd"   # [2026-11-22 수동, 사용자 요청] 1회 진입 금액 방식: "usd"=고정 $ / "pct"=현금(잔고)의 % / "rule"=사용자 정의(sizing_rule.py)
AUTO_ENTRY_PCT = 3.0          # "pct"일 때 현금의 몇 %. 진입할 때마다 그 시점 현금 기준으로 다시 계산(정리로 현금 110%가 되면 110을 100으로 봄)
AUTO_ENTRY_SKIP_BEAR_LONG = True     # [2026-11-22 수동] 레짐 하락장이면 롱 자동진입 안 함(1년 백테스트 하락장 롱 35건 승률 37%·-$40)
AUTO_ENTRY_STRONG_SHORT_EXP4 = -1.0  # [2026-11-22 수동] 숏이고 4h예상(exp4) ≤ 이 값이면 '강한 숏'
AUTO_ENTRY_STRONG_MULT = 2.0         # 강한 숏 진입 금액 배수(1년 백테스트 +$887→+$1,324)
AUTO_ENTRY_MIN_LISTING_DAYS = 90    # [2026-11-26 19시 수동, 사용자 요청] 180→90(상장 3개월 컷). 되돌리기: 180 또는 backups\20261126\trading_client.py / [2026-11-22 수동, 사용자 요청] 상장 6개월(180일) 미만 코인은 자동진입 안 함(서버 snapshot listing_days 기준, 판정 표시는 서버가 7일 이상만). 0이면 끔
# [2026-11-23 수동, 사용자 요청] 재진입 가드 — 11/23 10:05 재시작 직후 업비트 첫 스냅샷이 비어 있어(서버 "업비트 0개")
# 계속 떠 있던 ELSA·PIEVERSE 숏이 '새 신호'로 잡혀 10:06:40에 동시 재진입(둘 다 전날 강제청산된 코인).
#  1) 판정 기억(_auto_seen)을 파일에 저장해 재시작해도 유지. 같은 코인·같은 방향 판정을 AUTO_RESIGNAL_GAP_H 안에
#     본 적이 있으면 잠깐 꺼졌다 다시 떠도(빈 스냅샷·서버 워밍업) 새 신호로 안 본다. 빈 스냅샷은 무시.
#  2) 강제청산된 코인은 같은 방향 AUTO_LIQ_BLOCK_H 동안 자동진입 안 함. 강제청산 기록은 trade_history_usd.csv에서
#     옮겨 trading 폴더의 liquidations_mock_<기기이름>.json 에 누적 보관(지우지 않음 — '끝난 것만 삭제'로 거래기록을 지워도 남음).
#     이 파일은 auto_git_push.bat(*.json)로 git에 올라가서 상시 가동 PC의 기록을 다른 기기도 받는다.
#     기기마다 파일을 따로 써서 git 충돌이 안 나고, 차단 판단은 모든 기기의 liquidations_mock_*.json 을 합쳐서 한다.
# 되돌리기: AUTO_RESIGNAL_GAP_H=0, AUTO_LIQ_BLOCK_H=0 또는 backups\20261123_reentry_guard\trading_client.py
AUTO_SEEN_FILE = os.path.join(SCRIPT_DIR, "auto_entry_seen.json")   # 기기별(.gitignore)
CF_STATE_FILE = Path(SCRIPT_DIR) / "forecast_entry_state.cfg"  # 기기별 최근 2개 마감봉
import socket as _socket
AUTO_LIQ_DIR = _fallback_dir   # trading 폴더(git)
AUTO_LIQ_FILE = os.path.join(AUTO_LIQ_DIR, "liquidations_mock_%s.json" % re.sub(r'[^A-Za-z0-9_-]', '_', _socket.gethostname() or 'pc'))
AUTO_RESIGNAL_GAP_H = 6
# [2026-11-25 수동, 사용자 요청] '하락장이면 롱 자동진입 안 함'의 레짐 기준을 바이낸스로 통일.
#   11/24 12:00 ETH·12:16 HIVE 바이낸스 롱이 '하락장 롱 제외'로 건너뛰어짐 — 그때 서버 바이낸스 레짐은 상승장, 빗썸만 하락장.
#   원인: 백그라운드 거래소 스냅샷을 읽은 뒤 화면용 레짐(current_regime)을 원래 탭 값으로 되돌린 다음 판단해서 빗썸 레짐을 씀.
#   "binance" = 모든 거래소 자동진입을 바이낸스 스냅샷 레짐으로 판단, "" = 각 거래소 자기 스냅샷 레짐.
#   되돌리기: backups\20261125_short_rsi50_bear_regime\trading_client.py
AUTO_BEAR_REGIME_EX = "binance"
AUTO_LIQ_BLOCK_H = 168  # [2026-11-24 수동, 사용자 요청] 48h→7일(168h). 바이낸스 백테스트(원화 코인): 청산 14→11, $+564→$+613, 최악월 -$69→-$18. 되돌리기: 48 또는 backups\20261124_liq_block_7d\trading_client.py
AUTO_POS_FILE = os.path.join(SCRIPT_DIR, "auto_entry_positions.json")  # 자동진입으로 산 포지션(정리 예정 시각)
AUTO_POS_MISS_SEC = 90  # [2026-11-30] 계좌에서 이 시간(초) 넘게 연속으로 안 보여야 자동진입 목록에서 지움
AUTO_POS_MISS_N = 5     # [2026-11-30] 그리고 이 횟수 이상 연속 확인(2초 주기)
# [2026-11-22 수동, 사용자 요청] Claude 보고용 사본 — 1분마다 trading\\claude_view\\ 에 자동진입 기록 복사 + client_status.json
CLAUDE_VIEW = True
CLAUDE_VIEW_SEC = 60
CLAUDE_VIEW_DIR = os.path.join(_fallback_dir, "claude_view")
PROB_FILTER_FILE = os.path.join(SCRIPT_DIR, "prob_filter.json")  # [2026-10-13 추가] 확률필터 표시 ON/OFF (기기별 설정)
SIGNAL_SINCE_FILE = os.path.join(SCRIPT_DIR, "signal_since.json")  # [2026-10-12 추가] 카드 롱/숏 신호 시작시각 저장
CUSTOM_CONDITIONS_FILE = os.path.join(SCRIPT_DIR, "custom_conditions.json")  # [2026-07-21 추가] 사용자 정의 조건식 저장
FILTER_CONDITIONS_FILE = os.path.join(SCRIPT_DIR, "filter_conditions.json")  # [2026-08-05 추가] 필터(코인 목록 자체를 걸러냄) 저장


def _load_discord_webhook_client():
    """서버/data_collector.py와 동일한 규약 — 같은 폴더의 DISCORD_WEBHOOK.txt를 읽는다.
    커스텀 조건식 알림 전송용(클라이언트가 직접 보냄, 서버를 거치지 않음)."""
    path = os.path.join(SCRIPT_DIR, "DISCORD_WEBHOOK.txt")
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                url = f.read().strip()
            if url:
                return url
    except Exception:
        pass
    return None


DISCORD_WEBHOOK_URL_CLIENT = _load_discord_webhook_client()

# ============================================================
# [2026-07-21 추가] 사용자 정의 조건식(커스텀 알림) — C언어 스타일(&&, ||, !, ==, !=, <, >)
# 조건식을 등록하면 매 폴링마다 전 코인에 대해 평가해서, 맞는 코인은 지정한 색으로
# 카드가 칠해지고(선택 시) 디스코드 알림도 별도로 뜬다. 서버는 전혀 안 건드리고 클라이언트가
# 이미 갖고 있는 지표값(server_market.csv에서 읽은 값)만으로 전부 처리한다.
# ============================================================
CONDITION_INDICATORS = [
    ("ticker", "코인명"),
    ("rsi", "RSI"), ("rsi_delta", "RSI델타"), ("vol_z", "VolZ"), ("bb_percent", "BB%"),
    ("price", "가격(원)"), ("price_usd", "가격(USD)"), ("chg_24h", "24h변동%"),
    ("cvd", "CVD"), ("cvd_diff", "CVD변화"), ("funding", "펀딩"), ("vol_24h_m", "24h거래대금"),
    ("atr_pct", "ATR%"), ("oi_change_pct", "OI변화%"), ("chg_30m", "30분변동%"),
    ("ls_ratio", "L/S비율"), ("ema20", "EMA20"), ("ema60", "EMA60"), ("recent_pct", "최근등락%"),
    ("long_score", "롱점수"), ("short_score", "숏점수"),
    ("prepump_score", "매집점수"), ("preshort_score", "분산점수"),
    ("btc_up", "BTC추세(1h 120EMA 위=1)"),  # [2026-11-24 수동, 사용자 요청] 업비트 KRW-BTC 1시간봉, 5분마다 갱신
]
_CONDITION_ALLOWED_NAMES = {name for name, _ in CONDITION_INDICATORS} | {"and", "or", "not", "True", "False"}
_CONDITION_CHAR_PATTERN = re.compile(r'''^[a-zA-Z0-9_\s\.\+\-\*/()<>=!&|'"]*$''')  # 따옴표 추가(코인명 비교용) — 쉼표는 일부러 제외
                                      # (괄호 안에 쉼표가 남으면 "(조건,)"이 파이썬 튜플이 돼서 내용과
                                      # 무관하게 항상 참으로 평가되는 사고가 실제로 있었음 — 아예 차단)
_CONDITION_TOKEN_PATTERN = re.compile(r'[a-zA-Z_][a-zA-Z0-9_]*')
_QUOTED_STRING_PATTERN = re.compile(r"""(['"])(?:(?!\1).)*\1""")


# [2026-11-24 수동, 사용자 요청] 롱 조건식 색칠 끔 + 관찰용 롱 조건 표시
# 근거(reports\\cond_1y_48h_20261124.md, 1년 1h봉·48h 정리): 롱 v8 절 승률 43.7%/49.8%(무작위 41.1%)라
# 60% 미달 → 초록 계열(롱) 조건식은 카드 배경을 칠하지 않는다. 숏(빨강)·기타 색 조건식은 그대로.
# 조건식 목록·사용여부 체크는 안 바뀌고 색칠만 건너뜀. 다시 켜려면 False.
LONG_COND_COLOR_OFF = True
# 관찰용 롱 조건(진입·자동진입과 무관, 카드에 연파랑 배경 + 👀 뱃지만). 1년 1h봉 48h 정리 143건 60.1%
# (앞6개월 57% / 뒤6개월 67%), 3배 건당 +0.2% — 기준(앞뒤 모두 60%) 미달이라 몇 주 지켜보는 용도.
# funding은 % 단위(-0.01 = -0.01%). 끄려면 OBSERVE_LONG_ON = False
OBSERVE_LONG_ON = True
OBSERVE_LONG_EXPR = "funding < -0.01 && rsi < 35 && btc_up > 0"
OBSERVE_LONG_COLOR = "#a0c4ff"
BINANCE_OBSERVE_LONG = "(rsi < 40 || bb_percent < 30) && rsi_delta > 0 && chg_30m >= 0"
BINANCE_OBSERVE_SHORT = "(rsi >= 60 || recent_pct > 5) && rsi_delta < 0 && chg_30m < 0"
_BTC_TREND = {"up": None, "ts": 0.0, "busy": False, "close": None, "ema120": None}


def _refresh_btc_trend():
    """업비트 KRW-BTC 1시간봉 400개로 EMA120을 계산해 종가가 위면 up=1, 아래면 0."""
    try:
        import pandas as _pd
        url = "https://api.upbit.com/v1/candles/minutes/60"
        rows, to = [], None
        for _ in range(2):
            params = {"market": "KRW-BTC", "count": 200}
            if to:
                params["to"] = to
            data = requests.get(url, params=params, timeout=8).json()
            if not isinstance(data, list) or not data:
                break
            rows += data
            to = data[-1]["candle_date_time_utc"] + "Z"
            time.sleep(0.15)
        if len(rows) >= 150:
            df = _pd.DataFrame(rows).drop_duplicates("candle_date_time_kst").sort_values("candle_date_time_kst")
            close = df["trade_price"].astype(float)
            ema = close.ewm(span=120, adjust=False).mean()
            _BTC_TREND.update(up=1 if close.iloc[-1] > ema.iloc[-1] else 0, close=float(close.iloc[-1]),
                              ema120=float(ema.iloc[-1]), ts=time.time())
    except Exception as e:
        print(f"BTC 추세 갱신 실패: {e}")
    finally:
        _BTC_TREND["busy"] = False


def btc_up_value():
    """BTC 추세(1/0). 5분 지나면 백그라운드에서 다시 받아옴(화면 안 멈춤). 아직 모르면 0."""
    if time.time() - _BTC_TREND["ts"] > 300 and not _BTC_TREND["busy"]:
        _BTC_TREND["busy"] = True
        threading.Thread(target=_refresh_btc_trend, daemon=True).start()
    return _BTC_TREND["up"] or 0


def _is_long_color(color):
    try:
        r = int(color[1:3], 16); g = int(color[3:5], 16); b = int(color[5:7], 16)
        return g > r and g > b
    except Exception:
        return False


def translate_condition_expr(expr):
    """C스타일(&&, ||, !) 연산자를 파이썬 eval이 이해하는 형태(and, or, not)로 바꾼다.
    비교연산자(==, !=, <, >, <=, >=)는 파이썬과 동일해서 그대로 둔다.
    [2026-07-21 추가] 따옴표 안 문자열(코인명 비교용, 예: ticker=='xrp')은 소문자로
    통일한다 — evaluate_condition()에서 ticker 값도 소문자로 넣어줘서 대소문자
    상관없이 비교되게(XRP/Xrp/xrp 다 같이 매칭)."""
    out = expr.replace('&&', ' and ').replace('||', ' or ')
    out = re.sub(r'!(?!=)', ' not ', out)
    out = re.sub(r"'([^']*)'", lambda m: "'" + m.group(1).lower() + "'", out)
    out = re.sub(r'"([^"]*)"', lambda m: '"' + m.group(1).lower() + '"', out)
    return out.strip()  # 맨 앞이 "!"였으면 앞에 공백이 붙어서 compile()이 들여쓰기 에러를 냄 — strip으로 방지


def validate_condition_expr(expr):
    """eval하기 전에 위험하거나 알 수 없는 문자/식별자가 없는지 검사한다.
    허용 문자 화이트리스트 + 식별자는 CONDITION_INDICATORS에 있는 것만 통과.
    따옴표 안 문자열(코인명 등) 내용은 식별자 검사에서 제외한다(예: 'xrp'의 xrp가
    "알 수 없는 지표명"으로 오탐되지 않게).
    반환: (통과여부, 에러메시지)"""
    if not expr or not expr.strip():
        return False, "조건식이 비어있습니다"
    if not _CONDITION_CHAR_PATTERN.match(expr):
        return False, "허용되지 않는 문자가 포함되어 있습니다"
    stripped = _QUOTED_STRING_PATTERN.sub('""', expr)  # 문자열 리터럴 내용은 지표명 검사 대상에서 제외
    for tok in _CONDITION_TOKEN_PATTERN.findall(stripped):
        if tok not in _CONDITION_ALLOWED_NAMES:
            return False, f"알 수 없는 지표명: {tok}"
    try:
        translated = translate_condition_expr(expr)
        compile(translated, "<condition>", "eval")
    except SyntaxError as e:
        return False, f"문법 오류: {e}"
    return True, ""


def evaluate_condition(expr, row):
    """row(티커별 지표 dict)를 넣고 조건식을 평가한다. 값이 없거나(None) 계산 중
    에러가 나면 안전하게 False로 처리한다(알림/색칠 안 됨 — 매칭 안 된 것으로 취급).
    ticker는 소문자로 넣어서 translate_condition_expr가 소문자로 바꿔둔 문자열
    리터럴과 대소문자 무관하게 비교되게 한다."""
    try:
        translated = translate_condition_expr(expr)
        env = {name: row.get(name) for name, _ in CONDITION_INDICATORS}
        env = {k: (v if v is not None else 0) for k, v in env.items()}
        env['ticker'] = str(row.get('ticker', '')).lower()
        env['btc_up'] = btc_up_value()  # [2026-11-24] 종목 행에 없는 시장 변수
        return bool(eval(translated, {"__builtins__": {}}, env))
    except Exception:
        return False


def entry_risk_warnings(row, leverage):
    warnings = []
    risk = str(row.get('liq_risk') or '')
    reason = str(row.get('verdict_reason') or '')
    if 'NOFUT' in risk.split('|') or '선물 없음' in reason:
        warnings.append('바이낸스 선물 미지원')
    limit = row.get('max_lev')
    if not limit:
        warnings.append('권장 배율 확인 불가')
    elif leverage > limit:
        warnings.append(f'주문 {leverage}배 · 권장 상한 {limit}배')
    return warnings


def load_custom_conditions():
    try:
        if os.path.exists(CUSTOM_CONDITIONS_FILE):
            with open(CUSTOM_CONDITIONS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        print(f"커스텀 조건식 로드 실패: {e}")
    return []


def save_custom_conditions(conditions):
    try:
        with open(CUSTOM_CONDITIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(conditions, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"커스텀 조건식 저장 실패: {e}")


def load_filter_conditions():
    """[2026-08-05 추가] 필터 조건식 로드 — 조건식이랑 같은 형식(expr/enabled)이지만
    색상은 없다(칠하는 게 아니라 걸러내는 용도라서)."""
    try:
        if os.path.exists(FILTER_CONDITIONS_FILE):
            with open(FILTER_CONDITIONS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        print(f"필터 조건식 로드 실패: {e}")
    return []


def save_filter_conditions(conditions):
    try:
        with open(FILTER_CONDITIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(conditions, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"필터 조건식 저장 실패: {e}")


if not _BT_GATE_SELF_TEST:
    os.makedirs(CMD_DIR, exist_ok=True)

current_min_score = FALLBACK_MIN_SCORE
pp_current_min_score = FALLBACK_PP_MIN_SCORE
watch_current_min_score = FALLBACK_WATCH_MIN_SCORE
current_interval = "1h"
verdict_supported_flag = [False]  # [2026-10-11 추가] server_market.csv에 verdict 칸이 있으면 True
current_regime = ""  # [2026-10-11 추가] 서버가 server_market.csv 맨 뒤 regime 칸에 써주는 현재 시장 레짐
current_margin_mode = None  # 첫 정상 계좌 스냅샷에서 서버 모드를 확인한다.
ISOLATED_LIQUIDATION_LOSS_RATIO = 0.9  # 서버의 격리 강제청산 기준
LIQUIDATION_WARNING_PCT = 70.0  # 강제청산에 필요한 손실 중 이미 소진된 비율
bank_balance = 0.0
bank_total_deposit = 0.0
bank_total_spent = 0.0
fng_value = None
fng_class = ""
CHART_INTERVALS = ["10m", "30m", "1h", "2h", "6h", "12h"]  # 차트 팝업 전용

def _f(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default

def _net4_text(value):
    return f"{value:+.2f}%" if value is not None and isfinite(value) else "—"


def _isolated_liquidation_price(entry_price, leverage, side):
    move = ISOLATED_LIQUIDATION_LOSS_RATIO / leverage
    return entry_price * (1 - move if side == 'long' else 1 + move)


def _isolated_margin_used_pct(position):
    amount = position['amount']
    pnl = position['pnl']
    if not all(map(isfinite, (amount, pnl))) or amount <= 0:
        return 0.0
    return min(100.0, max(0.0, -pnl / (amount * ISOLATED_LIQUIDATION_LOSS_RATIO) * 100))


def format_price_adaptive(value, unit=""):
    """[2026-07-26 추가] 가격 크기에 맞춰 소수점 자릿수를 자동으로 늘리는 포맷터
    (업비트/빗썸이 실제로 쓰는 호가단위 방식과 같은 취지). 예전엔 1000원 미만이면
    무조건 소수점 2자리(:,.2f)로 고정해서, PEPE처럼 1원도 안 되는 코인이 0.00원으로
    뭉개져 보이는 문제가 있었다."""
    if value is None:
        return f"N/A{unit}"
    v = abs(value)
    if v == 0:
        return f"0{unit}"
    if v >= 1000:
        return f"{value:,.0f}{unit}"
    elif v >= 100:
        return f"{value:,.1f}{unit}"
    elif v >= 1:
        return f"{value:,.2f}{unit}"
    elif v >= 0.01:
        return f"{value:,.4f}{unit}"
    elif v >= 0.0001:
        return f"{value:,.6f}{unit}"
    else:
        return f"{value:,.8f}{unit}"


AUTO_DIAG_SNAPSHOT_FIELDS = (
    'score_time', 'ticker', 'interval', 'regime', 'verdict', 'verdict_raw',
    'verdict_reason', 'p_up', 'exp4', 'long_score', 'short_score',
    'long_net4', 'short_net4', 'listing_days', 'atr_pct', 'max_lev',
    'server_source_id', 'prediction_model', 'long_prediction_model',
    'long_p_up_krw', 'long_exp4_krw', 'short_cut_applied', 'short_cfg_version',
)


_AUTO_LOG_FIELDS = ('time', 'exchange', 'ticker', 'side', 'usd', 'leverage', 'mode', 'status', 'message')
_SHORT_GATE_FIELDS = ('sg_exp4', 'sg_cut', 'sg_p_up', 'sg_p_up_reference_cap', 'sg_reason', 'sg_would_block')
_AUTO_LOG_EXTRA = _SHORT_GATE_FIELDS + ('lev_requested', 'lev_applied')
_AUTO_LOG_SG_FIELDS = _AUTO_LOG_FIELDS[:4] + ('status',) + _AUTO_LOG_EXTRA
_BT_RULE_FIELDS = ('bt_rule_pass', 'bt_rule_fail_reason', 'bt_exp4', 'bt_verdict_source', 'bt_model_ts')
_AUTO_LOG_BT_FIELDS = _AUTO_LOG_FIELDS[:4] + ('status',) + _BT_RULE_FIELDS
_AUTO_LOG_LOCK = threading.Lock()


_BT_GATE_FIELDS = (
    'kst_now', 'exchange', 'ticker', 'side', 'strategy', 'signal_ts', 'model_ver',
    'cut', 'p_up', 'exp4', 'bt_exp4_gap', 'p_up_ok', 'exp4_ok', 'bt_gate_pass',
    'cfg_lev', 'applied_lev', 'order_status',
)
_BT_GATE_LOCK = threading.Lock()
_bt_gate_seen = set()
_bt_gate_path = None


def _write_bt_gate_diag(rec):
    """주문 전송 직후의 참고용 백테스트 조건을 기록한다. 주문 판정에는 쓰지 않는다."""
    global _bt_gate_path, _bt_gate_seen
    try:
        def number(raw):
            value = _f(raw, None)
            return value if not isinstance(raw, bool) and value is not None and isfinite(value) else None

        ex, ticker, side = (str(rec[k]) for k in ('exchange', 'ticker', 'side'))
        row = rec.get('row', rec)
        if '_auto_diag' in row:  # 화면용 변환 전의 서버 원본 (잘못된 숫자를 0으로 보지 않음)
            row = dict(zip(AUTO_DIAG_SNAPSHOT_FIELDS, row['_auto_diag']))
        now = datetime.now(timezone(timedelta(hours=9)))
        signal_ts = str(row.get('signal_ts') or row.get('score_time') or '')
        if re.fullmatch(r'\d\d:\d\d:\d\d', signal_ts):  # 서버 score_time은 날짜가 없다.
            day = now.date()
            if int(signal_ts[:2]) > now.hour + 12:
                day -= timedelta(days=1)
            signal_ts = f'{day} {signal_ts}'
        key = (ex, ticker, side, signal_ts)
        model = row.get('model_ver') or row.get('prediction_model') or ''
        raw_cut = row.get('short_cut_applied', row.get('cut'))
        strategy = row.get('strategy') or ''
        if not strategy and ex == 'binance' and str(model).startswith('binance_v3'):
            strategy = 'binance_v3'

        cut = p_up = exp4 = gap = p_ok = exp_ok = ''
        passed = 'na'
        if ex == 'binance' and side.lower() == 'short' and str(strategy).lower() in (
                'v3', 'v3_short', 'binance_v3', 'binance_v3_short'):
            cut, p_up, exp4 = map(number, (raw_cut, row.get('p_up'), row.get('exp4')))
            p_ok = p_up < 0.5 if p_up is not None else 'undetermined'
            exp_ok = passed = 'undetermined'
            if exp4 is not None and cut is not None:
                gap, exp_ok = exp4 - cut, exp4 < cut
                if p_up is not None:
                    passed = p_ok and exp_ok
            if cut is None:
                cut = 'missing'

        path = os.path.join(SCRIPT_DIR, AUTO_BT_GATE_LOG)
        with _BT_GATE_LOCK:
            exists = os.path.exists(path) and os.path.getsize(path) > 0
            if path != _bt_gate_path:
                _bt_gate_path, _bt_gate_seen = path, set()
                if exists:
                    # 첫 주문 때 큰 로그 전체를 읽지 않도록 끝에서부터 2,000줄만 복원한다.
                    with open(path, 'rb') as f:
                        pos, remaining, chunks = f.seek(0, os.SEEK_END), 2001, []
                        while pos and remaining > 0:
                            size = min(pos, 65536)
                            pos -= size
                            f.seek(pos)
                            chunk = f.read(size)
                            chunks.append(chunk)
                            remaining -= chunk.count(b'\n')
                    tail = b''.join(reversed(chunks)).splitlines()
                    if pos:
                        tail = tail[1:]
                    for fields in csv.reader(line.decode('utf-8', 'replace') for line in tail[-2000:]):
                        if len(fields) == len(_BT_GATE_FIELDS) and fields[0] != 'kst_now' and fields[5]:
                            _bt_gate_seen.add((fields[1], fields[2], fields[3], fields[5]))
            if signal_ts and key in _bt_gate_seen:
                return
            with open(path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if not exists:
                    writer.writerow(_BT_GATE_FIELDS)
                writer.writerow((now.strftime('%Y-%m-%d %H:%M:%S'), ex, ticker, side, strategy, signal_ts,
                                 model, cut, p_up, exp4, gap, p_ok, exp_ok, passed,
                                 rec.get('cfg_lev'), rec.get('applied_lev'), rec.get('order_status')))
            if signal_ts:
                _bt_gate_seen.add(key)
    except Exception as exc:
        try:
            rec['_auto_log'](rec.get('exchange'), rec.get('ticker'), rec.get('side'),
                             'error', f'bt_gate_diag_error: {type(exc).__name__}')
        except Exception:
            print(f'bt_gate_diag_error: {type(exc).__name__}', file=sys.stderr)


_RESHADOW_FIELDS = (
    'ts_kst', 'exchange', 'ticker', 'side', 'verdict_ts', 'order_result',
    'would_block', 'hours_since', 'last_loss_close_ts', 'last_loss_roi',
)
_reshadow_seen = set()
_reshadow_lock = threading.Lock()


def _reshadow_eval(now_ts, last_loss_close_ts, last_loss_roi):
    ts = _f(last_loss_close_ts, None)
    roi = _f(last_loss_roi, None)
    if ts is None or roi is None or not isfinite(ts) or not isfinite(roi):
        return 'unknown', None
    hours = (now_ts - ts) / 3600
    return ('true' if roi < 0 and 0 <= hours < AUTO_RESHADOW_H else 'false'), hours


def _reshadow_last_loss(ex, ticker, liq_rows=(), hist_rows=()):
    latest = (None, None)
    for rows in (liq_rows, hist_rows):
        for row in rows:
            if not isinstance(row, dict) or row.get('exchange') != ex or row.get('ticker') != ticker:
                continue
            if row.get('entry_source') != 'auto' or row.get('type') not in ('청산', '강제청산', '강제청산(크로스)'):
                continue
            if row.get('funding_status') not in (None, '', 'ok'):
                continue
            roi = _f(row.get('pnl_rate_pct'), None)
            if roi is None or not isfinite(roi) or roi >= 0:
                continue
            try:
                ts = datetime.strptime(row.get('exit_time'), '%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone(timedelta(hours=9))).timestamp()
            except (ValueError, TypeError, OverflowError, OSError):
                continue
            if latest[0] is None or ts > latest[0]:
                latest = ts, roi
    return latest


def _reshadow_write(ex, ticker, side, status, row, liq_rows=(), hist_rows=()):
    if not AUTO_RESHADOW_ENABLED:
        return
    now = datetime.now(timezone(timedelta(hours=9)))
    raw = dict(zip(AUTO_DIAG_SNAPSHOT_FIELDS, row.get('_auto_diag', ())))
    verdict_ts = str(row.get('verdict_ts') or row.get('signal_ts') or row.get('model_ts')
                     or row.get('score_time') or raw.get('score_time') or '')
    key = (ex, ticker, verdict_ts)
    with _reshadow_lock:
        if verdict_ts and key in _reshadow_seen:
            return
        ts, roi = _reshadow_last_loss(ex, ticker, liq_rows, hist_rows)
        result, hours = _reshadow_eval(now.timestamp(), ts, roi)
        path = os.path.join(os.path.dirname(AUTO_ENTRY_LOG), AUTO_RESHADOW_LOG)
        _append_auto_log(path, _RESHADOW_FIELDS, (
            now.strftime('%Y-%m-%d %H:%M:%S'), ex, ticker, side, verdict_ts, status, result, hours, ts, roi,
        ))
        if verdict_ts:
            _reshadow_seen.add(key)


_BT_GATE_RECORD_FIELDS = (
    'ts_kst', 'signal_ts', 'exchange', 'ticker', 'side',
    'p_up', 'exp4', 'listing_days', 'short_score', 'model_atr_pct', 'short_cut_applied',
    'ref_p_up_le_0_5', 'ref_exp4_le_-0_3', 'note',
)
_BT_GATE_RECORD_LOCK = threading.Lock()
_bt_gate_record_seen = set()


def _bt_gate_warn(exc):
    try:
        print(f'bt_gate_record_error: {type(exc).__name__}', file=sys.stderr)
    except Exception:
        pass  # 표준 오류 출력이 없어도 주문을 계속한다.


def _bt_gate_record(item, ex, cut_applied):
    """바이낸스 숏 주문 직전의 참고값만 기록한다. 진입 판정에는 사용하지 않는다."""
    try:
        if ex != 'binance' or str(item.get('side') or item.get('verdict')).upper() != 'SHORT':
            return

        def number(raw):
            value = _f(raw, None)
            return value if not isinstance(raw, bool) and value is not None and isfinite(value) else '미확인'

        now = datetime.now(timezone(timedelta(hours=9)))
        ticker = item['ticker']
        signal_ts = str(item.get('signal_ts') or item.get('model_ts') or item.get('score_time') or '미확인')
        if re.fullmatch(r'\d\d:\d\d:\d\d', signal_ts):  # 날짜 없는 서버 판정 시각은 자정 경계를 보정한다.
            day = now.date()
            if int(signal_ts[:2]) > now.hour + 12:
                day -= timedelta(days=1)
            signal_ts = f'{day} {signal_ts}'
        key = (ticker, signal_ts)
        p_up, exp4 = number(item.get('p_up')), number(item.get('exp4'))
        row = (
            now.strftime('%Y-%m-%d %H:%M:%S'), signal_ts, ex, ticker, 'SHORT',
            p_up, exp4, number(item.get('listing_days')), number(item.get('short_score')),
            number(item.get('model_atr_pct')), number(cut_applied),
            '미확인' if p_up == '미확인' else int(p_up <= 0.5),
            '미확인' if exp4 == '미확인' else int(exp4 <= -0.3), 'reference_only',
        )
        path = os.path.join(os.path.dirname(AUTO_ENTRY_LOG), AUTO_BT_GATE_CSV)
        with _BT_GATE_RECORD_LOCK:
            if key in _bt_gate_record_seen:
                return
            exists = os.path.exists(path)
            with open(path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                if not exists:
                    writer.writerow(_BT_GATE_RECORD_FIELDS)
                writer.writerow(row)
            _bt_gate_record_seen.add(key)
    except Exception as exc:
        _bt_gate_warn(exc)


def _short_gate_diag(exchange, side, ind):
    """모의 바이낸스 숏의 참고 진단. 주문 가능 여부를 결정하지 않는다."""
    result = dict.fromkeys(_SHORT_GATE_FIELDS, '')
    try:
        if exchange != 'binance' or side != 'short':
            return result
        result['sg_p_up_reference_cap'] = 0.5
        for key, field in (('exp4', 'sg_exp4'), ('short_cut_applied', 'sg_cut'), ('p_up', 'sg_p_up')):
            raw = (ind or {}).get(key)
            try:
                value = float(raw)
            except Exception:
                continue
            if isfinite(value):
                result[field] = value
        if '' in (result['sg_exp4'], result['sg_cut'], result['sg_p_up']):
            result['sg_reason'] = 'incomplete'
            return result

        reasons = []
        if result['sg_exp4'] >= result['sg_cut']:  # 서버 apply_prob_filter 통과 조건은 e4 < _s_cut
            reasons.append('exp4_at_or_above_cut')
        if result['sg_p_up'] > result['sg_p_up_reference_cap']:
            reasons.append('p_up_above_ref')
        result['sg_reason'] = '|'.join(reasons) or 'ok'
        result['sg_would_block'] = int(bool(reasons))
    except Exception:
        result['sg_reason'] = 'diag_error'
    return result


def _bt_rule_diag(exchange, side, row):
    if exchange != 'binance' or side != 'short':
        return {}
    values = dict(row)
    if '_auto_diag' in row:
        values.update(zip(AUTO_DIAG_SNAPSHOT_FIELDS, row['_auto_diag']))
    if not str(values.get('prediction_model') or '').startswith('binance_v3'):
        return {}
    missing, failed = [], []
    # p_up 0.45는 클라이언트 참고값이다. 서버 cut과 같은 기준인지는 다음 회차에서 확인한다.
    for name, limit in (('p_up', 0.45), ('mkt_r24', 2.302), ('model_atr_pct', 3.0), ('listing_days', 600)):
        raw = values.get(name)
        number = _f(raw, None)
        if isinstance(raw, bool) or number is None or not isfinite(number):
            missing.append('missing:' + name)
        elif (number < limit if name == 'listing_days' else number > limit):
            failed.append(name)
    return {'bt_rule_pass': 'unknown' if missing else '0' if failed else '1',
            'bt_rule_fail_reason': '|'.join(missing + failed),
            'bt_exp4': values.get('exp4', ''),
            'bt_verdict_source': values.get('verdict_source', ''),
            'bt_model_ts': values.get('model_ts', '')}


def _auto_log_version(path):
    """구버전과 공유하는 잠금이 없으므로 기존 로그를 교체하지 않고 헤더만 확인한다."""
    try:
        with open(path, 'rb') as source:
            header = source.readline()
        if not header:
            return 22
        columns = tuple(next(csv.reader([header.decode('utf-8-sig')], strict=True), ()))
        if columns == _AUTO_LOG_FIELDS + _AUTO_LOG_EXTRA + _BT_RULE_FIELDS:
            return 22
        if columns == _AUTO_LOG_FIELDS + _AUTO_LOG_EXTRA:
            return 17
        return 9
    except FileNotFoundError:
        return 22
    except (UnicodeError, csv.Error):
        return 9


def _windows_auto_log_opener(path, flags):
    # Windows의 일반 'a'는 파일 끝 탐색과 쓰기가 분리된다. 커널이 매번 끝에 쓰도록
    # FILE_WRITE_DATA 없이 FILE_APPEND_DATA만 요청한다. 구버전 핸들에는 영향을 주지 않는다.
    import _winapi
    import msvcrt

    FILE_APPEND_DATA, SHARE_READ_WRITE, OPEN_ALWAYS = 0x0004, 0x0003, 4
    handle = _winapi.CreateFile(path, FILE_APPEND_DATA, SHARE_READ_WRITE, 0, OPEN_ALWAYS, 0, 0)
    try:
        return msvcrt.open_osfhandle(handle, flags)
    except Exception:
        _winapi.CloseHandle(handle)
        raise


def _append_auto_log(path, fields, row):
    opener = _windows_auto_log_opener if os.name == 'nt' else None
    with open(path, 'a', newline='', encoding='utf-8', opener=opener) as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            if os.name == 'nt':
                _write_windows_auto_log_header(f, fields)
            else:
                writer.writerow(fields)
        writer.writerow(row)


def _write_windows_auto_log_header(f, fields):
    # 같은 세션에서 새 기록자들이 빈 파일을 동시에 열어도 헤더는 한 번만 쓴다.
    import _winapi

    mutex = _winapi.CreateMutexW(0, False, r'Local\TradingClientAutoLogHeader')
    try:
        result = _winapi.WaitForSingleObject(mutex, 1000)
        if result not in (_winapi.WAIT_OBJECT_0, _winapi.WAIT_ABANDONED_0):
            raise TimeoutError("자동진입 기록 헤더 대기 시간 초과")
        try:
            if os.fstat(f.fileno()).st_size == 0:
                csv.writer(f).writerow(fields)
                f.flush()
        finally:
            _winapi.ReleaseMutex(mutex)
    finally:
        _winapi.CloseHandle(mutex)


def read_market_snapshot(path=None):
    global current_min_score, pp_current_min_score, watch_current_min_score, current_interval, current_regime
    path = path or MARKET_SNAPSHOT
    try:
        with open(path, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            rows = []
            score_time = price_time = ""
            for r in reader:
                rows.append({
                    'ticker': r.get('ticker', ''),
                    'interval': r.get('interval'),
                    'price': _f(r.get('price')),
                    'price_usd': _f(r.get('price_usd')) if r.get('price_usd') not in (None, '',) else None,
                    'chg_24h': _f(r.get('chg_24h'), 0),
                    'long_score': int(_f(r.get('long_score'))),
                    'short_score': int(_f(r.get('short_score'))),
                    # 신설: 출발 전 매집 구간 탐지 점수 (없는 구버전 CSV라도 안전하게 0 처리)
                    'prepump_score': int(_f(r.get('prepump_score'), 0)),
                    'preshort_score': int(_f(r.get('preshort_score'), 0)),
                    'rsi': _f(r.get('rsi')),
                    'rsi_delta': _f(r.get('rsi_delta')),
                    'vol_z': _f(r.get('vol_z')),
                    'bb_percent': _f(r.get('bb_percent')),
                    'cvd': _f(r.get('cvd')),
                    'cvd_diff': _f(r.get('cvd_diff'), 0),
                    'funding': _f(r.get('funding')),
                    'vol_24h_m': int(_f(r.get('vol_24h_m'))),
                    'atr_pct': _f(r.get('atr_pct')),
                    'oi_change_pct': _f(r.get('oi_change_pct')),
                    'chg_30m': _f(r.get('chg_30m')),
                    'ls_ratio': _f(r.get('ls_ratio')) if r.get('ls_ratio') not in (None, '',) else None,
                    'ema20': _f(r.get('ema20')) if r.get('ema20') not in (None, '',) else None,
                    'ema60': _f(r.get('ema60')) if r.get('ema60') not in (None, '',) else None,
                    'recent_pct': _f(r.get('recent_pct')) if r.get('recent_pct') not in (None, '',) else None,
                    # [2026-10-11 추가] 서버 calc_liq_risk 결과(구버전 서버 CSV면 None/빈값)
                    'max_lev': int(_f(r.get('max_lev'))) if r.get('max_lev') not in (None, '',) else None,
                    'liq_risk': r.get('liq_risk', '') or '',
                    'verdict': r.get('verdict', '') or '',
                    'verdict_reason': r.get('verdict_reason', '') or '',
                    # [2026-10-13 추가] 24h 상승확률(서버 prob_model, 없으면 None)
                    'p_up': _f(r.get('p_up')) if r.get('p_up') not in (None, '',) else None,
                    # [2026-10-15 추가] 4h 시장대비 기대수익%(순위 탭 정렬 기준, 구버전 서버면 None)
                    'exp4': _f(r.get('exp4')) if r.get('exp4') not in (None, '',) else None,
                    'signal_ts': r.get('signal_ts') or r.get('model_ts'),
                    'model_atr_pct': r.get('model_atr_pct'),  # 화면용 atr_pct와 구분한다.
                    'rank_p_up': _f(r.get('rank_p_up'), None),
                    'rank_exp4': _f(r.get('rank_exp4'), None),
                    'long_net4': _f(r.get('long_net4'), None),
                    'short_net4': _f(r.get('short_net4'), None),
                    # [2026-11-22 추가] 상장 후 일수(서버 거래소 일봉 개수). 컬럼 없음(구버전 서버)=None, 빈칸(조회 실패)=-1
                    'listing_days': (None if 'listing_days' not in r else (int(_f(r.get('listing_days'))) if r.get('listing_days') not in (None, '') else -1)),
                    # [2026-10-13 추가] 확률필터 적용 전 판정(구버전 서버면 None → 필터 판정 그대로 표시)
                    'verdict_raw': (r.get('verdict_raw') or '') if 'verdict_raw' in r else None,
                    'verdict_reason_raw': r.get('verdict_reason_raw', '') or '',
                    '_auto_diag': tuple(r.get(field, '') for field in AUTO_DIAG_SNAPSHOT_FIELDS),
                })
                cut = r.get('min_cut')
                if cut:
                    current_min_score = int(_f(cut, FALLBACK_MIN_SCORE))
                watch_cut = r.get('watch_cut')
                if watch_cut:
                    watch_current_min_score = int(_f(watch_cut, FALLBACK_WATCH_MIN_SCORE))
                pp_cut = r.get('pp_min_cut')
                if pp_cut:
                    pp_current_min_score = int(_f(pp_cut, FALLBACK_PP_MIN_SCORE))
                iv = r.get('interval')
                if iv:
                    current_interval = iv
                rg = r.get('regime')
                if rg:
                    current_regime = rg
                verdict_supported_flag[0] = 'verdict' in r
                score_time = r.get('score_time', '') or score_time
                price_time = r.get('price_time', '') or price_time
        return rows, score_time, price_time
    except Exception:
        return None

def read_account_snapshot():
    global current_margin_mode, bank_balance, bank_total_deposit, bank_total_spent, fng_value, fng_class
    try:
        balance = 0
        ts = ""
        reported_margin_mode = None
        pos_list = []
        with open(ACCOUNT_SNAPSHOT, 'r', newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            parse_mode = None
            for row in reader:
                if not row: continue
                if row[0] == 'balance':
                    balance = round(_f(row[1]), 2)
                elif row[0] == 'ts':
                    ts = row[1] if len(row) > 1 else ""
                elif row[0] == 'margin_mode':
                    if len(row) > 1 and row[1] in ('cross', 'isolated'):
                        reported_margin_mode = row[1]
                elif row[0] == 'bank_balance':
                    bank_balance = round(_f(row[1]), 2)
                elif row[0] == 'bank_total_deposit':
                    bank_total_deposit = round(_f(row[1]), 2)
                elif row[0] == 'bank_total_spent':
                    bank_total_spent = round(_f(row[1]), 2)
                elif row[0] == 'fng_value':
                    fng_value = int(_f(row[1])) if len(row) > 1 and row[1] != '' else None
                elif row[0] == 'fng_class':
                    fng_class = row[1] if len(row) > 1 else ""
                elif row[0] == 'positions':
                    parse_mode = 'positions'
                    continue
                elif parse_mode == 'positions' and len(row) >= 10:
                    pos_list.append({
                        'ticker': row[0],
                        'entry_price': _f(row[1]),
                        'amount': _f(row[2]),
                        'leverage': int(_f(row[3], 1)),
                        'position_type': row[4],
                        'entry_fee': _f(row[5]),
                        'entry_time': row[6],
                        'current_price': _f(row[7]),
                        'pnl': _f(row[8]),
                        'pnl_rate_pct': _f(row[9]),
                        'entry_score': _f(row[10], 0) if len(row) >= 11 else 0,
                        'price_currency': row[11] if len(row) >= 12 and row[11] else 'usd',
                        'pnl_krw': _f(row[12]) if len(row) >= 13 and row[12] not in ('', None) else None,
                        'entry_source': row[13] if len(row) >= 14 else '',
                    })
        if parse_mode != 'positions' or not ts:
            return None
        current_margin_mode = reported_margin_mode
        return balance, ts, pos_list
    except Exception:
        return None

def send_command(action, ticker='', amount=0, leverage=0, position_type='', exchange='bithumb', entry_price=0, expected_entry_time=''):
    cmd_id = f"{int(time.time()*1000)}_{random.randint(1000, 9999)}"
    fname = f"cmd_{cmd_id}.csv"
    tmp = os.path.join(CMD_DIR, "." + fname)
    final = os.path.join(CMD_DIR, fname)
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        row = [cmd_id, action, ticker, amount, leverage, position_type, exchange, entry_price]
        if expected_entry_time:
            row.append(expected_entry_time)
        csv.writer(f).writerow(row)
    os.replace(tmp, final)
    return cmd_id

def find_result(cmd_id):
    try:
        with open(RESULTS_FILE, 'r', newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if row.get('cmd_id') == cmd_id:
                    return row.get('status', ''), row.get('message', '')
    except Exception:
        pass
    return None

def read_history_csv():
    out = []
    if not os.path.exists(HISTORY_FILE):
        return out
    try:
        with open(HISTORY_FILE, 'r', newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                out.append({
                    'type': row.get('type', ''),
                    'ticker': row.get('ticker', ''),
                    'direction': row.get('direction', ''),
                    'amount': _f(row.get('amount')),
                    'leverage': int(_f(row.get('leverage'))),
                    'entry_price': _f(row.get('entry_price')),
                    'exit_price': _f(row.get('exit_price')),
                    'pnl': _f(row.get('pnl')),
                    'pnl_rate_pct': _f(row.get('pnl_rate_pct')),
                    'entry_time': row.get('entry_time', ''),
                    'exit_time': row.get('exit_time', ''),
                    'entry_source': row.get('entry_source', ''),
                })
    except Exception:
        pass
    return out

# ============================================================
# GUI
# ============================================================
class TradingClient:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("모의투자 주문용 (서버 연동)")
        self.root.update_idletasks()
        w = self.root.winfo_screenwidth()
        h = self.root.winfo_screenheight()
        self.root.geometry(f"{w}x{h}")
        self.root.resizable(True, True)

        self.history_win = None
        self.pinned_tickers = set()
        self.current_exchange = 'bithumb'  # 코인탭 빗썸/업비트 토글 — open/close/차트 명령에도 그대로 씀
        self.custom_conditions = load_custom_conditions()  # [2026-07-21] 사용자 정의 조건식 목록
        self.filter_conditions = load_filter_conditions()  # [2026-08-05] 필터 조건식 목록(통과한 코인만 표시)
        self._custom_alert_cooldown = {}  # (조건id, 티커) -> 마지막 알림 보낸 시각(초)
        self._last_render_data = []
        self._tap_state = {"last_time": 0.0, "last_ticker": None}
        self.DOUBLE_TAP_MS = 450
        self._account = (0, "", [])
        self._market_mtime = 0.0
        self._stale_strike = 0  # [2026-09-27 추가] proot bind 경유 FUSE 지연으로 인한
                                  # 순간적 getmtime() 오탐을 걸러내기 위한 연속 실패 카운터

        # 화면 폭만으로 "모바일"을 판단하면 VNC/X11 세션(해상도는 작아도 DPI는 표준
        # 96dpi)까지 모바일로 오판해서 글자가 깨알만해지는 문제가 있었다. 실제 폰
        # 화면은 DPI가 훨씬 높으니(보통 300dpi+) DPI까지 같이 확인한다.
        try:
            dpi = self.root.winfo_fpixels('1i')
        except Exception:
            dpi = 96.0
        self.is_mobile = (w <= 1280) and (dpi > 150)
        if self.is_mobile:
            FONT_BASE, FONT_BOLD_LABEL, FONT_BTN, FONT_INPUT, FONT_SMALL = 5, 5, 5, 5, 4
            LABEL_PADX, BTN_PADX, BTN_IPADY = 5, 6, 4
            ENTRY_W_TICKER, ENTRY_W_AMOUNT, ENTRY_W_LEV = 7, 7, 4
            BTN_WIDTH, BTN_EXIT_WIDTH = 12, 14
        else:
            FONT_BASE, FONT_BOLD_LABEL, FONT_BTN, FONT_INPUT, FONT_SMALL = 11, 11, 11, 12, 10
            LABEL_PADX, BTN_PADX, BTN_IPADY = 10, 15, 6
            ENTRY_W_TICKER, ENTRY_W_AMOUNT, ENTRY_W_LEV = 10, 10, 6
            BTN_WIDTH, BTN_EXIT_WIDTH = 10, 12
        self.ui_font_base = FONT_BASE
        self.FONT_SMALL = FONT_SMALL

        # 상단 정보
        self.info_outer = info_outer = tk.Frame(self.root, bd=1, relief="groove")
        info_outer.pack(side="top", fill="x", padx=6, pady=(6, 2))

        # 외부 통장 (거래소 밖의 내 진짜 지갑) — 입금은 새 돈이 생기는 것, 출금은 실생활로 빠져나가 사라지는 것
        row0 = tk.Frame(info_outer)
        row0.pack(fill="x", padx=4, pady=(3, 1))
        self.bank_label = tk.Label(row0, text="외부통장: $-", font=("Arial", FONT_BOLD_LABEL, "bold"), fg="#5a3d99")
        self.bank_label.pack(side="left", padx=LABEL_PADX)
        btn_bank_deposit = tk.Label(row0, text="통장입금", bg="#5a3d99", fg="white", font=("Arial", FONT_BTN, "bold"),
                                    relief="raised", bd=1, cursor="hand2", padx=6, pady=1)
        btn_bank_deposit.pack(side="left", padx=4)
        btn_bank_deposit.bind("<ButtonRelease-1>", lambda e: self.bank_deposit())
        btn_bank_withdraw = tk.Label(row0, text="통장출금", bg="#8a6dc9", fg="white", font=("Arial", FONT_BTN, "bold"),
                                     relief="raised", bd=1, cursor="hand2", padx=6, pady=1)
        btn_bank_withdraw.pack(side="left", padx=4)
        btn_bank_withdraw.bind("<ButtonRelease-1>", lambda e: self.bank_withdraw())
        self.fng_label = tk.Label(row0, text="공포탐욕지수: -", font=("Arial", FONT_BOLD_LABEL, "bold"), fg="gray")
        self.fng_label.pack(side="right", padx=LABEL_PADX)

        row1 = tk.Frame(info_outer)
        row1.pack(fill="x", padx=4, pady=(3, 1))
        self.cash_label = tk.Label(row1, text="현금: $-", font=("Arial", FONT_BOLD_LABEL, "bold"), fg="blue")
        self.cash_label.pack(side="left", padx=LABEL_PADX)
        self.invested_label = tk.Label(row1, text="투입: $-", font=("Arial", FONT_BOLD_LABEL, "bold"), fg="darkorange")
        self.invested_label.pack(side="left", padx=LABEL_PADX)
        self.pnl_label = tk.Label(row1, text="수익: $-", font=("Arial", FONT_BOLD_LABEL, "bold"), fg="green")
        self.pnl_label.pack(side="left", padx=LABEL_PADX)
        btn_charge = tk.Label(row1, text="거래소충전", bg="#1a7abf", fg="white", font=("Arial", FONT_BTN, "bold"),
                              relief="raised", bd=1, cursor="hand2", padx=6, pady=1)
        btn_charge.pack(side="left", padx=4)
        btn_charge.bind("<ButtonRelease-1>", lambda e: self.add_funds())
        btn_withdraw = tk.Label(row1, text="거래소출금", bg="#0f5c8a", fg="white", font=("Arial", FONT_BTN, "bold"),
                                relief="raised", bd=1, cursor="hand2", padx=6, pady=1)
        btn_withdraw.pack(side="left", padx=4)
        btn_withdraw.bind("<ButtonRelease-1>", lambda e: self.withdraw_funds())
        btn_help = tk.Label(row1, text="설명", bg="#888888", fg="white", font=("Arial", FONT_BTN, "bold"),
                            relief="raised", bd=1, cursor="hand2", padx=6, pady=1)
        btn_help.pack(side="left", padx=4)
        btn_help.bind("<ButtonRelease-1>", lambda e: self.show_help())
        btn_report = tk.Label(row1, text="리포트", bg="#5a5f66", fg="white", font=("Arial", FONT_BTN, "bold"),
                              relief="raised", bd=1, cursor="hand2", padx=6, pady=1)
        btn_report.pack(side="left", padx=4)
        btn_report.bind("<ButtonRelease-1>", lambda e: self.generate_report())
        btn_report_dir = tk.Label(row1, text="경로수정", bg="#3f4349", fg="white", font=("Arial", FONT_BTN, "bold"),
                                  relief="raised", bd=1, cursor="hand2", padx=6, pady=1)
        btn_report_dir.pack(side="left", padx=4)
        btn_report_dir.bind("<ButtonRelease-1>", lambda e: self.set_report_dir())
        btn_reset = tk.Label(row1, text="리셋", bg="#aa3333", fg="white", font=("Arial", FONT_BTN, "bold"),
                             relief="raised", bd=1, cursor="hand2", padx=6, pady=1)
        btn_reset.pack(side="left", padx=4)
        btn_reset.bind("<ButtonRelease-1>", lambda e: self.reset_balance())
        self.btn_margin_mode = tk.Label(row1, text="마진 모드", bg="#666666", fg="white",
                                         font=("Arial", FONT_BTN, "bold"),
                                         relief="raised", bd=1, cursor="hand2", padx=6, pady=1)
        self.btn_margin_mode.pack(side="left", padx=4)
        self.btn_margin_mode.bind("<ButtonRelease-1>", lambda e: self.toggle_margin_mode())
        self._last_margin_mode_shown = None

        row2 = tk.Frame(info_outer)
        row2.pack(fill="x", padx=4, pady=(1, 3))
        self.total_label = tk.Label(row2, text="총자산: $-", font=("Arial", FONT_BOLD_LABEL, "bold"), fg="black")
        self.total_label.pack(side="left", padx=LABEL_PADX)
        self.liquidation_warning = tk.Label(row2, font=("Arial", FONT_SMALL, "bold"), fg="#aa2222")
        self.liquidation_warning.pack(side="left")
        self.server_label = tk.Label(row2, text="서버: 연결 대기...", font=("Arial", FONT_SMALL), fg="gray")
        self.server_label.pack(side="left", padx=LABEL_PADX)

        # 버튼
        self.btn_frame = btn_frame = tk.Frame(self.root)
        btn_frame.pack(side="bottom", fill="x", padx=4, pady=(2, 8))
        self._order_btns = []  # [2026-12-15] 롱/숏/청산은 실전 탭이면 실전 주문, 빠른입력·기록은 모의 전용이라 숨김
        lbl_font = ("Arial", FONT_BTN, "bold")
        for text, color, cmd in [
            ("롱 진입", "#44aa44", lambda e: self._order_button("long")),
            ("숏 진입", "#dd3333", lambda e: self._order_button("short")),
            ("청산", "#555555", lambda e: self._order_button("close")),
            ("차트", "#3a6ea5", lambda e: self.open_chart_for_entry()),
            ("빠른입력", "#7a4aa0", lambda e: self.open_quick_entry_dialog()),
            ("기록 보기", "#eeeeee", lambda e: self.show_history()),
        ]:
            btn = tk.Label(btn_frame, text=text, bg=color, fg="white" if color != "#eeeeee" else "black",
                           font=lbl_font, width=BTN_WIDTH, relief="raised", bd=1, cursor="hand2")
            btn.pack(side="left", padx=BTN_PADX, ipady=BTN_IPADY)
            btn.bind("<ButtonRelease-1>", cmd)
            self._order_btns.append(btn)
        self._order_btn_pack = {"side": "left", "padx": BTN_PADX, "ipady": BTN_IPADY}
        btn_exit = tk.Label(btn_frame, text="종료", bg="#cc0000", fg="white", font=lbl_font,
                            width=BTN_EXIT_WIDTH, relief="raised", bd=1, cursor="hand2")
        btn_exit.pack(side="right", padx=BTN_PADX, ipady=BTN_IPADY)
        btn_exit.bind("<ButtonRelease-1>", lambda e: self.safe_exit())

        # 입력
        input_frame = tk.Frame(self.root, bd=1, relief="groove")
        input_frame.pack(side="bottom", fill="x", padx=6, pady=(2, 1))
        inp = tk.Frame(input_frame)
        inp.pack(padx=4, pady=4)
        tk.Label(inp, text="티커:", font=("Arial", FONT_INPUT)).grid(row=0, column=0, padx=(0, 2))
        self.ticker_entry = tk.Entry(inp, width=ENTRY_W_TICKER, font=("Arial", FONT_INPUT))
        self.ticker_entry.grid(row=0, column=1, padx=(0, 8))
        tk.Label(inp, text="금액($):", font=("Arial", FONT_INPUT)).grid(row=0, column=2, padx=(0, 2))
        self.amount_entry = tk.Entry(inp, width=ENTRY_W_AMOUNT, font=("Arial", FONT_INPUT))
        self.amount_entry.grid(row=0, column=3, padx=(0, 8))
        tk.Label(inp, text="배율(x):", font=("Arial", FONT_INPUT)).grid(row=0, column=4, padx=(0, 2))
        self.leverage_entry = tk.Entry(inp, width=ENTRY_W_LEV, font=("Arial", FONT_INPUT))
        self.leverage_entry.grid(row=0, column=5, padx=(0, 2))

        # [2026-07-25 추가] 포지션 탭 정렬 바 — 이름순/수익률순. 코인탭 정렬바(sortbar)랑
        # 똑같은 클릭 패턴(같은 버튼 다시 누르면 방향 반전)만 훨씬 단순화한 버전.
        self.pos_sort_mode = None   # None=서버가 준 순서 그대로, 'name'|'pnl'
        self.pos_sort_reverse = False
        self.pos_sort_bar = tk.Frame(self.root)
        pos_filters = tk.Frame(self.pos_sort_bar)
        pos_filters.pack(fill="x")
        pos_sort_buttons = [("기본", None), ("이름순", "name"), ("수익률순", "pnl")]
        self._pos_sort_btn_widgets = {}
        for label, key in pos_sort_buttons:
            b = tk.Label(pos_filters, text=label, font=("Arial", self.FONT_SMALL), bg="#eeeeee",
                         fg="black", relief="raised", bd=1, cursor="hand2", padx=8, pady=2)
            b.pack(side="left", padx=2)
            b.bind("<ButtonRelease-1>", lambda e, k=key: self.set_pos_sort(k))
            self._pos_sort_btn_widgets[key] = b
        self._highlight_pos_sort_buttons()
        # [2026-11-23 수동, 사용자 요청] 포지션 탭 안에서 자동진입 / 사용자 진입 구분 탭
        # 자동 = auto_entry_positions.json(self._auto_pos)에 있는 티커, 나머지는 사용자(수동) 진입
        self.pos_src_mode = 'all'
        tk.Label(pos_filters, text=" | ", font=("Arial", self.FONT_SMALL)).pack(side="left")
        self._pos_src_btn_widgets = {}
        for key in ('all', 'auto', 'manual'):
            b = tk.Label(pos_filters, text=self._pos_src_label(key), font=("Arial", self.FONT_SMALL, "bold"),
                         bg="#eeeeee", fg="black", relief="raised", bd=1, cursor="hand2", padx=8, pady=2)
            b.pack(side="left", padx=2)
            b.bind("<ButtonRelease-1>", lambda e, k=key: self.set_pos_src(k))
            self._pos_src_btn_widgets[key] = b
        self._pos_src_counts = {'all': 0, 'auto': 0, 'manual': 0}
        self._highlight_pos_src_buttons()
        self._position_reset_pending = False
        self._position_reset_buttons = {}
        reset_bar = tk.Frame(self.pos_sort_bar)
        reset_bar.pack(fill="x", pady=(3, 0))
        for key, label in (('manual', '사용자 진입 리셋'), ('auto', '자동 진입 리셋')):
            button = tk.Button(reset_bar, text=label, fg="#aa3333",
                               font=("Arial", self.FONT_SMALL),
                               command=lambda source=key: self._reset_position_source_clicked(source))
            button.pack(side="left", padx=(4, 0))
            self._position_reset_buttons[key] = button

        # 포지션 패널 (코인/포지션 뷰 전환 버튼이 pack 여부를 제어 — 여기선 만들기만 함)
        self.pos_panel = tk.Frame(self.root, bd=1, relief="groove", bg="#16181d")
        self.pos_canvas = tk.Canvas(self.pos_panel, bg="#16181d", highlightthickness=0)
        self.pos_canvas.pack(side="left", fill="both", expand=True)
        self.pos_scrollbar = ttk.Scrollbar(self.pos_panel, orient="vertical", command=self.pos_canvas.yview)
        self.pos_scrollbar.pack(side="right", fill="y")
        self.pos_canvas.configure(yscrollcommand=self.pos_scrollbar.set)
        self.pos_inner = tk.Frame(self.pos_canvas, bg="#16181d")
        self._pos_window = self.pos_canvas.create_window((0, 0), window=self.pos_inner, anchor="nw")
        self.pos_canvas.bind("<Configure>", lambda e: self.pos_canvas.itemconfig(self._pos_window, width=e.width))
        self.pos_inner.bind("<Configure>", lambda e: self.pos_canvas.configure(scrollregion=self.pos_canvas.bbox("all")))
        self._pos_drag = {"y": 0, "view": 0.0}
        self.pos_canvas.bind("<ButtonPress-1>", self._pos_press)
        self.pos_canvas.bind("<B1-Motion>", self._pos_motion)
        self.pos_canvas.bind("<MouseWheel>", lambda e: self.pos_canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        self.pos_cards = {}
        self._score_hist = {}  # ticker -> {'long': deque, 'short': deque} — 포지션 신호등(추세) 판단용
        self._price_hist = {}  # ticker -> deque(price) — Predict Score의 가격 기울기(Slope) 계산용
        self._latest_row_by_ticker = {}
        self._last_pos_order = None
        self._last_pos_reorder_time = 0.0
        self._pos_reorder_interval = 3.0  # 코인 목록과 동일한 이유로 스로틀 (매 폴링마다 재배치하면 깜빡임)
        self._pos_panel_visible = False
        self.view_mode = 'coins'  # 'coins' | 'positions' — 뷰 전환 버튼으로 바뀜

        # 코인 목록 / 포지션 목록 뷰 전환 버튼 — 둘을 아예 별개 화면으로 분리
        view_bar = tk.Frame(self.root)
        view_bar.pack(side="top", fill="x", padx=4, pady=(2, 0))
        self.btn_view_coins = tk.Label(view_bar, text="코인", font=("Arial", self.FONT_SMALL, "bold"),
                                        bg="#1a7abf", fg="white", relief="raised", bd=1, cursor="hand2",
                                        padx=10, pady=3)
        self.btn_view_coins.pack(side="left", padx=(0, 3), fill="x", expand=True)
        self.btn_view_coins.bind("<ButtonRelease-1>", lambda e: self.switch_view('coins'))
        # [2026-10-14 추가] 순위 탭 — 점수 누적식 대신 24h 상승확률(p_up) 순위로 롱/숏 상위 10개
        self.btn_view_rank = tk.Label(view_bar, text="순위", font=("Arial", self.FONT_SMALL, "bold"),
                                      bg="#eeeeee", fg="black", relief="raised", bd=1, cursor="hand2",
                                      padx=10, pady=3)
        self.btn_view_rank.pack(side="left", padx=3, fill="x", expand=True)
        self.btn_view_rank.bind("<ButtonRelease-1>", lambda e: self.switch_view('rank'))
        self.btn_view_positions = tk.Label(view_bar, text="포지션 (0)", font=("Arial", self.FONT_SMALL, "bold"),
                                            bg="#eeeeee", fg="black", relief="raised", bd=1, cursor="hand2",
                                            padx=10, pady=3)
        self.btn_view_positions.pack(side="left", padx=3, fill="x", expand=True)
        self.btn_view_positions.bind("<ButtonRelease-1>", lambda e: self.switch_view('positions'))
        # [2026-11-26 수동, 사용자 요청] 상황 탭 — 거래소 3곳의 실시간 롱/숏 진입 후보와, 필터에 걸렸으면 무엇에 걸렸는지
        self.btn_view_status = tk.Label(view_bar, text="상황", font=("Arial", self.FONT_SMALL, "bold"),
                                        bg="#eeeeee", fg="black", relief="raised", bd=1, cursor="hand2",
                                        padx=10, pady=3)
        self.btn_view_status.pack(side="left", padx=3, fill="x", expand=True)
        self.btn_view_status.bind("<ButtonRelease-1>", lambda e: self.switch_view('status'))
        # [2026-12-07 수동, 사용자 요청] 예측 탭 — chart_forecast.py 1h봉 시장대비 순위 예측 + 예측 자동진입
        self.btn_view_forecast = tk.Label(view_bar, text="예측", font=("Arial", self.FONT_SMALL, "bold"),
                                          bg="#eeeeee", fg="black", relief="raised", bd=1, cursor="hand2",
                                          padx=10, pady=3)
        self.btn_view_forecast.pack(side="left", padx=3, fill="x", expand=True)
        self.btn_view_forecast.bind("<ButtonRelease-1>", lambda e: self.switch_view('forecast'))
        # [2026-12-15 사용자 요청] 실전 탭 — 바이낸스 USDT 선물 실계좌 조회·수동 주문(live_tab.py, 실제 주문)
        self.btn_view_live = tk.Label(view_bar, text="실전", font=("Arial", self.FONT_SMALL, "bold"),
                                      bg="#eeeeee", fg="black", relief="raised", bd=1, cursor="hand2",
                                      padx=10, pady=3)
        self.btn_view_live.pack(side="left", padx=(3, 0), fill="x", expand=True)
        self.btn_view_live.bind("<ButtonRelease-1>", lambda e: self.switch_view('live'))

        # 거래소 토글 — 코인탭 전용(빗썸/업비트). 여기서 고른 거래소가 코인 목록/차트/
        # 롱숏진입 명령에 그대로 쓰인다(self.current_exchange).
        self.exchange_bar = exchange_bar = tk.Frame(self.root)
        exchange_bar.pack(side="top", fill="x", padx=4, pady=(4, 0))
        tk.Label(exchange_bar, text="거래소:", font=("Arial", self.FONT_SMALL, "bold")).pack(side="left", padx=(2, 4))
        self._exchange_btn_widgets = {}
        for ex, label in [("bithumb", "빗썸"), ("upbit", "업비트"), ("binance", "바이낸스")]:  # [2026-11-23] 바이낸스 탭
            b = tk.Label(exchange_bar, text=label, font=("Arial", self.FONT_SMALL, "bold"),
                         relief="raised", bd=1, cursor="hand2", padx=10, pady=3)
            b.pack(side="left", padx=2)
            b.bind("<ButtonRelease-1>", lambda e, ex_=ex: self.set_exchange(ex_))
            self._exchange_btn_widgets[ex] = b
        self._highlight_exchange_buttons()
        tk.Label(exchange_bar, text="  ").pack(side="left")
        tk.Button(exchange_bar, text="조건식", font=("Arial", self.FONT_SMALL, "bold"),
                  bg="#3a7a5a", fg="white", padx=8, pady=2,
                  command=self.open_custom_condition_dialog).pack(side="left", padx=2)
        # [2026-08-05 추가] 필터 버튼 — 조건식이랑 같은 입력방식(지표버튼/직접타이핑/OR묶기)
        # 이지만, 색칠이 아니라 "통과 못 한 코인은 아예 안 보이게" 걸러내는 용도.
        self.btn_filter = tk.Button(exchange_bar, text="필터", font=("Arial", self.FONT_SMALL, "bold"),
                                     bg="#555555", fg="white", padx=8, pady=2,
                                     command=self.open_filter_dialog)
        self.btn_filter.pack(side="left", padx=2)
        self._highlight_filter_button()
        # [2026-10-13 추가] 확률필터 토글 — ON이면 서버의 확률필터 판정, OFF면 필터 전 판정을 표시.
        # 표시만 바뀌고 서버/수집기 판정·로그는 그대로(기기별 설정, prob_filter.json에 저장).
        self.prob_filter_on = self._load_prob_filter()
        self.btn_prob_filter = tk.Button(exchange_bar, font=("Arial", self.FONT_SMALL, "bold"),
                                         fg="white", padx=8, pady=2, command=self._toggle_prob_filter)
        self.btn_prob_filter.pack(side="left", padx=2)
        self._highlight_prob_filter_button()
        # [2026-11-21 추가] 자동진입 — 버튼을 누르면 설정 창(켜기/끄기, 잔고 제한/잔고 무시, 금액·레버리지).
        # 켜져 있으면 판정 롱/숏이 새로 뜰 때마다 바로 진입. 클라이언트가 켜져 있을 때만 동작.
        # 켠 순간 이미 떠 있던 신호는 건너뛰고, 그 뒤 새로 뜨는 신호만 산다.
        self.auto_cfg = self._load_auto_entry()
        self._order_field_defaults = ("", "")
        self._fill_order_defaults()
        self.btn_auto_entry = tk.Button(exchange_bar, font=("Arial", self.FONT_SMALL, "bold"),
                                        fg="white", padx=8, pady=2, command=self.open_auto_entry_dialog)
        self.btn_auto_entry.pack(side="left", padx=(6, 2))
        self._highlight_auto_entry_button()
        self.auto_entry_status = tk.Label(exchange_bar, text="", font=("Arial", self.FONT_SMALL), fg="gray")
        self.auto_entry_status.pack(side="left", padx=2)
        self._auto_pos = self._load_auto_pos()   # 자동진입 포지션 {티커: {t, side, ex, hold_h}}
        self._auto_closing = set()
        self._auto_opening = set()
        self._auto_pending_entries = {}
        self._auto_seen = {}       # (거래소, 티커) -> 직전 판정
        self._auto_primed = set()  # 첫 스냅샷을 이미 본 거래소(켤 때 떠 있던 신호는 안 삼)
        self._auto_last_seen = self._load_auto_seen()  # [2026-11-23] (거래소, 티커, 방향) -> 마지막으로 본 시각(파일 유지)
        self._auto_liq = self._load_auto_liq()          # [2026-11-23] 강제청산 누적 기록

        tf_bar = tk.Frame(self.root)
        tf_bar.pack(side="top", fill="x", padx=4, pady=(2, 0))

        tk.Label(tf_bar, text="검색:", font=("Arial", self.FONT_SMALL, "bold")).pack(side="left", padx=(10, 3))
        self.search_entry = tk.Entry(tf_bar, font=("Arial", self.FONT_SMALL), width=10)
        self.search_entry.pack(side="left", padx=(0, 2))
        self.search_entry.bind("<KeyRelease>", self._on_search_change)
        btn_search_clear = tk.Label(tf_bar, text="✕", font=("Arial", self.FONT_SMALL, "bold"),
                                     bg="#dddddd", fg="black", relief="raised", bd=1, cursor="hand2", padx=5, pady=1)
        btn_search_clear.pack(side="left", padx=2)
        btn_search_clear.bind("<ButtonRelease-1>", self._clear_search)

        # 정렬 버튼
        self.sortbar = sortbar = tk.Frame(self.root)
        sortbar.pack(side="top", fill="x", padx=4, pady=(0, 2))
        sort_btn_font = ("Arial", self.FONT_SMALL)
        sort_buttons = [
            ("기본", None), ("코인", "코인"), ("현재가", "현재가"), ("RSI", "RSI"),
            ("VolZ", "VolZ"), ("BB%", "BB%"), ("CVD", "CVD(1h)"),
            ("롱", "롱Score"), ("숏", "숏Score"), ("매집", "선매집"), ("분산", "선분산"),
            ("Fund", "Funding"), ("Vol24h", "24h Vol(M)"),
            ("ATR", "ATR%(1h)"), ("OI", "OI%(1h)"), ("30m%", "30m%"), ("L/S", "L/S"),
        ]
        self._sort_reverse = {col: False for col in [b[1] for b in sort_buttons if b[1] is not None]}
        self._sort_col = None
        self._sort_btn_widgets = {}
        self._sort_btn_labels = {}
        ncols_per_row = 6 if self.is_mobile else 11
        for i, (label, key) in enumerate(sort_buttons):
            b = tk.Label(sortbar, text=label, font=sort_btn_font, bg="#eeeeee", fg="black",
                         relief="raised", bd=1, cursor="hand2", padx=4, pady=1)
            b.grid(row=i // ncols_per_row, column=i % ncols_per_row, padx=1, pady=1, sticky="ew")
            b.bind("<ButtonRelease-1>", lambda e, k=key: self.set_sort(k))
            self._sort_btn_widgets[key] = b
            self._sort_btn_labels[key] = label
        for c in range(ncols_per_row):
            sortbar.grid_columnconfigure(c, weight=1)

        # 메인 카드
        self.tree_container = tree_container = tk.Frame(self.root)
        tree_container.pack(fill="both", expand=True, padx=4, pady=2)
        self.card_canvas = tk.Canvas(tree_container, highlightthickness=0)
        self.card_canvas.grid(row=0, column=0, sticky="nsew")
        self.card_scrollbar = ttk.Scrollbar(tree_container, orient="vertical", command=self.card_canvas.yview)
        self.card_scrollbar.grid(row=0, column=1, sticky="ns")
        self.card_canvas.configure(yscrollcommand=self.card_scrollbar.set)
        tree_container.grid_rowconfigure(0, weight=1)
        tree_container.grid_columnconfigure(0, weight=1)
        self.card_inner = tk.Frame(self.card_canvas)
        self._card_window = self.card_canvas.create_window((0, 0), window=self.card_inner, anchor="nw")
        self.card_inner.bind("<Configure>", lambda e: self.card_canvas.configure(scrollregion=self.card_canvas.bbox("all")))
        self.card_wraplength = max(w - 40, 100)
        self.card_canvas.bind("<Configure>", self._on_card_canvas_configure)
        self._card_drag_state = {"y": 0, "view_top": 0.0, "dragged": False}
        self.card_canvas.bind("<MouseWheel>", lambda e: self.card_canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"), add="+")
        self.card_widgets = {}
        self._build_rank_panel()
        self._build_status_panel()  # [2026-11-26] 상황 탭
        self._build_forecast_panel()  # [2026-12-07] 예측 탭
        self.live_panel = None  # [2026-12-15] 실전 탭 — 실패해도 모의 자동진입은 계속 돌게 따로 감쌈
        if live_tab is not None:
            try:
                self.live_panel = live_tab.LivePanel(self.root, self.FONT_SMALL, SCRIPT_DIR,
                                                     self.ticker_entry, self.amount_entry, self.leverage_entry)
            except Exception as e:
                print(f"실전 탭 만들기 실패: {e}")
        self._latest_rows = {}  # [2026-10-05 추가] 정보 모달용 — 티커별 최신 row dict 캐시
        # [2026-10-12 추가] 롱/숏 진입 테두리(초록/빨강)가 켜진 시작 시각. 키=(거래소, 티커),
        # 값={'dir','since','seen'}. 신호가 꺼지면 지우고, 다시 켜지면 그 시각부터 다시 센다.
        # 클라이언트를 껐다 켜도 이어지게 파일에 저장(마지막 확인 후 10분 넘게 지난 건 버림).
        self._signal_since = self._load_signal_since()
        self._signal_since_dirty = False
        self._last_table_order = []
        self._last_reorder_time = 0.0
        self._reorder_interval = 3.0  # 순서 재배치는 3초마다만 (매 폴링마다 하면 깜빡임 심함)
        self._force_resort = True
        self.set_sort(None)

        self.poll_files()

    def show_history(self):
        if self.history_win and self.history_win.winfo_exists():
            self.history_win.lift()
            return

        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        win_w = int(screen_w * 0.9)
        win_h = int(screen_h * 0.85)
        win_x = (screen_w - win_w) // 2
        win_y = (screen_h - win_h) // 2

        self.history_win = tk.Toplevel(self.root)
        self.history_win.title("거래 기록 (진행중 + 청산)")
        self.history_win.geometry(f"{win_w}x{win_h}+{win_x}+{win_y}")

        # [2026-11-21] '자동' 열 추가 — 자동진입 버튼으로 산 거래면 ✔ (이 기기의 auto_entry_log.csv 기준)
        cols = ("status", "auto", "type", "ticker", "direction", "amount", "leverage",
                "entry_price", "current_exit_price", "pnl", "pnl_rate_pct", "time")
        display_names = ("상태", "자동", "유형", "티커", "방향", "금액($)", "배율",
                        "진입가", "현재/청산가", "손익($)", "수익률", "시간")
        auto_idx = self._auto_entry_index()

        tree = ttk.Treeview(self.history_win, columns=cols, show="headings", height=28)

        # [2026-08-02 추가] 헤더 클릭하면 그 컬럼 기준 오름/내림차순 정렬(같은 컬럼 다시
        # 누르면 방향 반전). 숫자처럼 보이는 값(콤마/$/%/+ 등 붙은 것 포함)은 숫자로,
        # 아니면 문자열로 비교한다.
        self._history_sort_state = {"col": None, "reverse": False}

        def _sort_key(raw):
            s = str(raw).replace(",", "").replace("$", "").replace("%", "").replace("+", "").strip()
            try:
                return (0, float(s))
            except ValueError:
                return (1, s)

        def _sort_by_column(col):
            state = self._history_sort_state
            reverse = (not state["reverse"]) if state["col"] == col else False
            state["col"], state["reverse"] = col, reverse
            items = [(tree.set(iid, col), iid) for iid in tree.get_children("")]
            items.sort(key=lambda t: _sort_key(t[0]), reverse=reverse)
            for idx, (_, iid) in enumerate(items):
                tree.move(iid, "", idx)
            for c, name in zip(cols, display_names):
                arrow = (" ▼" if reverse else " ▲") if c == col else ""
                tree.heading(c, text=name + arrow, command=lambda cc=c: _sort_by_column(cc))

        for col, name in zip(cols, display_names):
            tree.heading(col, text=name, command=lambda c=col: _sort_by_column(c))
            tree.column(col, width=100, anchor="center")
        
        tree.column("ticker", width=85)
        tree.column("auto", width=50)
        tree.column("amount", width=120)
        tree.column("pnl", width=125)
        tree.column("pnl_rate_pct", width=85)
        tree.column("time", width=160)

        _, _, open_positions = self._account
        for p in open_positions:
            values = (
                "진행중",
                "✔" if self._is_auto_pos(p['ticker'], p) else "",
                "포지션",
                p['ticker'],
                p['position_type'].upper(),
                f"{p['amount']:,.2f}",
                p['leverage'],
                f"{p['entry_price']:,.4f}" if p['entry_price'] < 1 else f"{p['entry_price']:,.2f}",
                f"{p['current_price']:,.4f}" if p['current_price'] < 1 else f"{p['current_price']:,.2f}",
                f"{p['pnl']:+,.2f}",
                f"{p['pnl_rate_pct']:+.2f}%",
                str(p.get('entry_time', ''))[:19]
            )
            tree.insert("", "end", values=values)

        history = read_history_csv()
        for rec in reversed(history):
            values = (
                "추가 진입" if rec['type'] == '자동 물타기' else "청산",
                "✔" if (rec['entry_source'] == 'auto' or (not rec['entry_source'] and self._is_auto_entry(
                    auto_idx, rec['ticker'], rec['direction'], rec.get('entry_time', '')))) else "",
                rec['type'],
                rec['ticker'],
                rec['direction'],
                f"{rec['amount']:,.2f}",
                rec['leverage'],
                f"{rec['entry_price']:,.4f}" if rec['entry_price'] < 1 else f"{rec['entry_price']:,.2f}",
                f"{rec['exit_price']:,.4f}" if rec['exit_price'] < 1 else f"{rec['exit_price']:,.2f}",
                f"{rec['pnl']:+,.2f}",
                f"{rec['pnl_rate_pct']:+.2f}%",
                rec['entry_time'][:19]
            )
            tree.insert("", "end", values=values)

        if not open_positions and not history:
            tree.insert("", "end", values=("아직 기록이 없습니다.",) + ("",) * (len(cols) - 1))

        tree.pack(fill="both", expand=True, padx=10, pady=10)

        scrollbar = ttk.Scrollbar(self.history_win, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")

        btn_bar = tk.Frame(self.history_win)
        btn_bar.pack(pady=10)
        tk.Button(btn_bar, text="닫기", command=self.history_win.destroy,
                  font=("Arial", 11, "bold"), padx=30, pady=8).pack(side="left", padx=6)
        tk.Button(btn_bar, text="청산 기록 초기화", command=self._reset_history_clicked,
                  bg="#cc4444", fg="white", font=("Arial", 11, "bold"), padx=20, pady=8).pack(side="left", padx=6)

    def _auto_entry_index(self):
        """auto_entry_log.csv에서 성공한 자동진입 [(티커, 'long'|'short', epoch)]."""
        out = []
        try:
            with open(AUTO_ENTRY_LOG, 'r', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    if r.get('status') != 'ok' or r.get('mode') == '자동정리':
                        continue
                    try:
                        ts = datetime.strptime(r['time'], '%Y-%m-%d %H:%M:%S').timestamp()
                    except Exception:
                        continue
                    out.append((r.get('ticker', ''), (r.get('side') or '').lower(), ts))
        except FileNotFoundError:
            pass
        except Exception as e:
            print(f"자동진입 기록 읽기 실패: {e}")
        return out

    @staticmethod
    def _is_auto_entry(idx, ticker, side, entry_time):
        """진입 시각이 자동진입 기록 시각과 몇 초~3분 안으로 맞으면 자동진입으로 본다
        (서버 진입 직후 클라이언트가 결과를 받아 기록하므로 기록이 조금 늦다)."""
        if not idx:
            return False
        sd = str(side).lower()
        sd = 'long' if sd in ('long', '롱') else ('short' if sd in ('short', '숏') else sd)
        try:
            et = entry_time.timestamp() if isinstance(entry_time, datetime) else \
                datetime.strptime(str(entry_time)[:19], '%Y-%m-%d %H:%M:%S').timestamp()
        except Exception:
            return False
        return any(t == ticker and s == sd and -30 <= ts - et <= 180 for t, s, ts in idx)

    def _reset_position_source_clicked(self, source):
        if self._position_reset_pending:
            return
        if self._auto_opening or self._auto_closing:
            messagebox.showwarning("부분 리셋", "처리 중인 자동 주문이 끝난 뒤 다시 시도하세요.")
            return
        label = self._position_reset_buttons[source].cget("text")
        self._position_reset_pending = True
        if not messagebox.askyesno(label, "선택한 진입 구분의 보유 포지션과 거래 기록을 삭제합니다.\n"
                                      "열린 포지션의 남은 증거금 원금을 현금으로 반환합니다.\n"
                                      "기존 확정 손익과 이미 낸 수수료는 잔고에 반영된 상태로 유지됩니다.\n\n"
                                      "계속할까요?"):
            self._position_reset_pending = False
            return
        try:
            cmd_id = send_command('reset_position_source', source)
        except OSError as e:
            self._position_reset_pending = False
            messagebox.showerror(label, f"명령 전송 실패: {e}")
            return
        for button in self._position_reset_buttons.values():
            button.configure(state="disabled")
        self._wait_position_reset(cmd_id, source, label, 120)

    def _wait_position_reset(self, cmd_id, source, label, tries):
        result = find_result(cmd_id)
        if result is None and tries > 0:
            self.root.after(500, lambda: self._wait_position_reset(cmd_id, source, label, tries - 1))
            return
        self._position_reset_pending = False
        for button in self._position_reset_buttons.values():
            button.configure(state="normal")
        if result and result[0] == 'ok':
            if source == 'auto' and self._auto_pos:
                self._auto_pos.clear()
                self._save_auto_pos()
            if self.history_win is not None and self.history_win.winfo_exists():
                self.history_win.destroy()
                self.history_win = None
            messagebox.showinfo(label, result[1])
        else:
            messagebox.showwarning(label, result[1] if result else "서버 응답을 받지 못했습니다. 거래 상태를 확인하세요.")

    def _reset_history_clicked(self):
        """'끝난 것만 삭제' — 청산/진입 로그(trade_history_usd.csv)만 지운다.
        보유 중인 포지션은 이 파일과 무관하게 서버 positions에 그대로 남아있어서
        영향받지 않는다(서버 srv_reset_history 참고)."""
        if not messagebox.askyesno("확인", "청산된 거래 기록을 전부 지웁니다.\n(진행중인 포지션은 그대로 유지됩니다)\n계속할까요?"):
            return
        def on_success(msg):
            messagebox.showinfo("완료", msg)
            if self.history_win and self.history_win.winfo_exists():
                self.history_win.destroy()
            self.show_history()
        self._send_and_wait_callback('reset_history', on_success, ticker="", label="청산 기록 초기화")

    def _on_card_canvas_configure(self, event):
        self.card_canvas.itemconfig(self._card_window, width=event.width)
        new_wrap = max(event.width - 16, 100)
        if new_wrap != self.card_wraplength:
            self.card_wraplength = new_wrap
            for card in self.card_widgets.values():
                card._lbl1.config(wraplength=new_wrap)
                card._lbl2.config(wraplength=new_wrap)

    def _pos_press(self, event):
        self._pos_drag["y"] = event.y_root
        self._pos_drag["view"] = self.pos_canvas.yview()[0]
        self._pos_drag["dragged"] = False

    def _pos_motion(self, event):
        dy = event.y_root - self._pos_drag["y"]
        if abs(dy) > 12:  # 터치스크린은 탭할 때도 손가락이 몇 px씩 흔들려서 4px는 너무 예민했음
            self._pos_drag["dragged"] = True
        h = max(self.pos_canvas.winfo_height(), 1)
        ylo, yhi = self.pos_canvas.yview()
        yspan = max(yhi - ylo, 0.0001)
        new_y = self._pos_drag["view"] - (dy / h) * yspan
        self.pos_canvas.yview_moveto(max(0.0, min(1.0, new_y)))

    def _hide_pos_panel(self):
        if self._pos_panel_visible:
            self.pos_panel.pack_forget()
            self._pos_panel_visible = False

    def _show_pos_panel(self):
        if not self._pos_panel_visible:
            self.pos_panel.pack(fill="both", expand=True, padx=6, pady=(2, 1))
            self._pos_panel_visible = True

    def switch_view(self, mode):
        """코인 목록 화면과 포지션 목록 화면을 서로 다른 화면처럼 완전히 분리해서 보여준다."""
        if mode == self.view_mode:
            return
        if mode == 'live' and self.live_panel is None:
            messagebox.showerror("실전 탭", "live_tab.py 를 불러오지 못했어. 클라이언트 콘솔 메시지를 확인해줘.")
            return
        if 'live' in (mode, self.view_mode):
            self._set_live_controls(mode == 'live')
        self.view_mode = mode
        self.rank_panel.pack_forget()
        if hasattr(self, 'status_panel'):
            self.status_panel.pack_forget()  # [2026-11-26] 상황 탭
        if hasattr(self, 'forecast_panel'):
            self.forecast_panel.pack_forget()  # [2026-12-07] 예측 탭
        if self.live_panel is not None:  # [2026-12-15] 실전 탭
            self.live_panel.pack_forget()
            self.live_panel.set_active(mode == 'live')
            if mode == 'live':
                self.live_panel.fill_amount()
        if mode == 'coins':
            self._hide_pos_panel()
            self.pos_sort_bar.pack_forget()
            self.exchange_bar.pack(side="top", fill="x", padx=4, pady=(4, 0))
            self.sortbar.pack(side="top", fill="x", padx=4, pady=(0, 2))
            self.tree_container.pack(fill="both", expand=True, padx=4, pady=2)
        elif mode == 'rank':
            self._hide_pos_panel()
            self.pos_sort_bar.pack_forget()
            self.tree_container.pack_forget()
            self.sortbar.pack_forget()
            self.exchange_bar.pack_forget()
            self.exchange_bar.pack(side="top", fill="x", padx=4, pady=(4, 0))
            self.rank_panel.pack(fill="both", expand=True, padx=4, pady=2)
            self._render_rank_panel(self._last_render_data)
        elif mode == 'status':  # [2026-11-26] 상황 탭 — 거래소 3곳을 한 화면에
            self._hide_pos_panel()
            self.pos_sort_bar.pack_forget()
            self.tree_container.pack_forget()
            self.sortbar.pack_forget()
            self.exchange_bar.pack_forget()
            self.status_panel.pack(fill="both", expand=True, padx=4, pady=2)
            self._render_status_panel(force=True)
        elif mode == 'forecast':  # [2026-12-07] 예측 탭
            self._hide_pos_panel()
            self.pos_sort_bar.pack_forget()
            self.tree_container.pack_forget()
            self.sortbar.pack_forget()
            self.exchange_bar.pack_forget()
            self.forecast_panel.pack(fill="both", expand=True, padx=4, pady=2)
        elif mode == 'live':  # [2026-12-15] 실전 탭
            self._hide_pos_panel()
            self.pos_sort_bar.pack_forget()
            self.tree_container.pack_forget()
            self.sortbar.pack_forget()
            self.exchange_bar.pack_forget()
            self.live_panel.pack(fill="both", expand=True, padx=4, pady=2)
        else:
            self.tree_container.pack_forget()
            self.sortbar.pack_forget()
            self.exchange_bar.pack_forget()
            self.pos_sort_bar.pack(side="top", fill="x", padx=4, pady=(4, 2))
            self._show_pos_panel()
            _, _, pos_list = self._account
            self._render_pos_panel(pos_list)
        self._highlight_view_buttons()

    def _order_button(self, what):
        """아래 롱/숏/청산 버튼 — 실전 탭이면 실전 계좌(확인창 뜸), 나머지 탭은 모의 계좌."""
        if self.view_mode == 'live':
            if what == 'close':
                self.live_panel.request_close()
            else:
                self.live_panel.request_order(what)
        elif what == 'close':
            self.close_position()
        else:
            self.open_position(what)

    def _set_live_controls(self, live):
        """[2026-12-15] 실전 탭: 모의 잔고·모의 전용 버튼을 숨기고 롱/숏/청산 버튼에 '실전'을 붙인다."""
        for b, name in zip(self._order_btns, ("롱 진입", "숏 진입", "청산")):
            self._cfg(b, text="실전 " + name.split()[0] if live else name)
        # 금액·배율 칸은 모의와 실전 값을 따로 기억(실전은 실전 설정으로 계산한 값이 채워짐)
        fields = (self.amount_entry, self.leverage_entry)
        restore = getattr(self, '_other_amounts', ("", ""))
        self._other_amounts = tuple(e.get() for e in fields)
        for e, value in zip(fields, restore):
            e.delete(0, tk.END)
            e.insert(0, value)
        mock_only = self._order_btns[4:]   # 빠른입력, 기록 보기
        if live:
            for w in (self.info_outer, *mock_only):
                w.pack_forget()
        else:
            self.info_outer.pack(side="top", fill="x", padx=6, pady=(6, 2), before=self.btn_frame)
            for b in mock_only:
                b.pack(**self._order_btn_pack)

    def set_pos_sort(self, key):
        """포지션 탭 정렬 버튼 클릭 — 같은 버튼 다시 누르면 오름/내림차순 반전."""
        if key == self.pos_sort_mode:
            self.pos_sort_reverse = not self.pos_sort_reverse
        else:
            self.pos_sort_mode = key
            self.pos_sort_reverse = False
        self._highlight_pos_sort_buttons()
        _, _, pos_list = self._account
        self._render_pos_panel(pos_list)

    def _highlight_pos_sort_buttons(self):
        for key, b in self._pos_sort_btn_widgets.items():
            if key == self.pos_sort_mode:
                # pnl은 기본이 내림차순(수익 좋은 것 먼저)이라 표시 화살표를 이름순과 반대로 맞춘다
                showing_desc = self.pos_sort_reverse if key == 'name' else (not self.pos_sort_reverse)
                arrow = " ▼" if showing_desc else " ▲"
                self._cfg(b, bg="#1a7abf", fg="white", text=self._pos_sort_label(key) + arrow)
            else:
                self._cfg(b, bg="#eeeeee", fg="black", text=self._pos_sort_label(key))

    def _pos_src_label(self, key, n=None):
        name = {"all": "전체", "auto": "자동진입", "manual": "사용자 진입"}[key]
        return name if n is None else f"{name} ({n})"

    def _highlight_pos_src_buttons(self):
        counts = getattr(self, '_pos_src_counts', {})
        for key, b in self._pos_src_btn_widgets.items():
            on = key == self.pos_src_mode
            self._cfg(b, text=self._pos_src_label(key, counts.get(key)),
                      bg="#1a7abf" if on else "#eeeeee", fg="white" if on else "black")

    @staticmethod
    def _entry_epoch(value):
        try:
            return datetime.strptime(value, '%Y-%m-%d %H:%M:%S').timestamp()
        except (TypeError, ValueError, OverflowError, OSError):
            return None

    def _auto_pos_matches(self, pos, info):
        if not info or pos.get('position_type') != info.get('side'):
            return False
        entry_time = pos.get('entry_time')
        snapshot_entry = self._entry_epoch(entry_time)
        if snapshot_entry is None:
            return False
        if info.get('entry_time'):
            return entry_time == info['entry_time']
        # Legacy entries recorded the local acknowledgement, not the server fill time.
        # Older requests waited about eight seconds. Permit truncation to whole seconds.
        try:
            ack = float(info['t'])
            start = float(info['request_t']) if 'request_t' in info else ack - 10
            return int(start) <= snapshot_entry <= int(ack)
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    def _is_auto_pos(self, ticker, pos=None):
        if pos is None:
            pos = next((p for p in self._account[2] if p['ticker'] == ticker), None)
        if pos is not None and pos.get('entry_source') in ('auto', 'manual'):
            return pos['entry_source'] == 'auto'
        return pos is not None and self._auto_pos_matches(pos, self._auto_pos.get(ticker))

    def _is_manual_pos(self, pos):
        return pos.get('entry_source') == 'manual' or (
            not self._auto_pos_read_error and not self._is_auto_pos(pos['ticker'], pos))

    def set_pos_src(self, key):
        """[2026-11-23] 포지션 탭: 전체 / 자동진입 / 사용자 진입."""
        if key == self.pos_src_mode:
            return
        self.pos_src_mode = key
        self._last_pos_order = None  # 탭 바꾸면 바로 다시 배치
        _, _, pos_list = self._account
        self._update_invested_pnl_labels(pos_list)  # [2026-11-25] 선택한 탭 기준 투입·수익
        self._render_pos_panel(pos_list)

    def _update_invested_pnl_labels(self, pos_list):
        """[2026-11-25 수동, 사용자 요청] 위쪽 '투입'·'수익'은 포지션 탭에서 고른 구분(전체/자동진입/사용자 진입)만 합산.
        현금·총자산·외부통장은 계좌 전체 그대로."""
        mode = getattr(self, 'pos_src_mode', 'all')
        if mode == 'auto':
            sel = [p for p in pos_list if self._is_auto_pos(p['ticker'], p)]
            tag = "(자동)"
        elif mode == 'manual':
            sel = [p for p in pos_list if self._is_manual_pos(p)]
            tag = "(사용자)"
        else:
            sel, tag = pos_list, ""
        inv = sum(p['amount'] for p in sel)
        pnl = sum(p['pnl'] for p in sel)
        self.invested_label.config(text=f"투입{tag}: ${inv:,.2f}")
        self.pnl_label.config(text=f"수익{tag}: ${pnl:+,.2f}", fg="red" if pnl < 0 else "green")

    def _pos_sort_label(self, key):
        return {"name": "이름순", "pnl": "수익률순", None: "기본"}.get(key, "기본")

    def _apply_pos_sort(self, pos_list):
        if self.pos_sort_mode == 'name':
            return sorted(pos_list, key=lambda p: p['ticker'], reverse=self.pos_sort_reverse)
        if self.pos_sort_mode == 'pnl':
            return sorted(pos_list, key=lambda p: p['pnl_rate_pct'], reverse=not self.pos_sort_reverse)
        return pos_list

    def _highlight_view_buttons(self):
        for mode, b in (('coins', self.btn_view_coins), ('rank', self.btn_view_rank),
                        ('positions', self.btn_view_positions), ('status', self.btn_view_status),
                        ('live', self.btn_view_live)):
            if self.view_mode == mode:
                self._cfg(b, bg="#1a7abf", fg="white")
            else:
                self._cfg(b, bg="#eeeeee", fg="black")

    # ── [2026-12-07 수동, 사용자 요청] 예측 탭 ─────────────────────────
    # chart_forecast.py(1h봉 → 다음 H시간 시장대비 순위)로 매시 1분 이후 한 번,
    # 바이낸스 거래대금 상위 100 코인을 백그라운드에서 예측. '예측 자동진입' ON이면 급등(롱)/급락(숏) 확률이
    # 예측 표와 바이낸스 모의 자동진입은 같은 진입용 모델과 확률을 사용.
    # 기존 자동진입 ON/OFF와 따로 켜고 끔(auto_entry 설정 파일의 cf_on). 켠 순간 떠 있던 신호는 건너뜀.
    # 2026-12-07 재학습(H24, 시장대비 순위 라벨) 홀드아웃 P 분위수 99% ≈ 급등 0.205 / 급락 0.388 → 각각 상위 약 1%.
    # 수수료 0.15% 넣은 walk-forward 4구간 시뮬(reports/chart_forecast_sim_log.txt): 숏≥0.35는 4구간 모두 플러스,
    # 개별 구간 확률과 방향별 합계를 모두 진입에 사용한다.
    CF_SHORT_P = 0.48      # 진입 신호는 기존 모델(chart_forecast.pkl, predict_live include_entry_signals) 기준. 12-09 재학습 P급락 99% = 0.481
    CF_SINGLE_P = 0.50
    CF_SINGLE_DIRECTION_P = 0.65
    CF_DIRECTION_P = 0.70
    CF_MAX_PER_HOUR = 3
    CF_AUTO_REFRESH_SEC = 15 * 60
    # 두 자동진입에 적용하는 기본 가격 손절률. 설정에서 변경할 수 있다.
    AUTO_PRICE_STOP_PCT = 20

    def _build_forecast_panel(self):
        self.forecast_panel = tk.Frame(self.root)
        top = tk.Frame(self.forecast_panel)
        top.pack(side="top", fill="x")
        self.btn_cf_auto = tk.Button(top, font=("Arial", self.FONT_SMALL, "bold"), fg="white", padx=8, pady=2,
                                     command=self.open_auto_entry_dialog)
        self.btn_cf_auto.pack(side="left", padx=4, pady=2)
        tk.Button(top, text="지금 예측", font=("Arial", self.FONT_SMALL), padx=6, pady=2,
                  command=self._cf_run).pack(side="left", padx=2)
        self._cf_info = tk.Label(top, text="", anchor="w", font=("Arial", self.FONT_SMALL), fg="#555555")
        self._cf_info.pack(side="left", fill="x", expand=True, padx=4)
        body = tk.Frame(self.forecast_panel)
        body.pack(fill="both", expand=True)
        # 기록 보기와 같은 Treeview: 클릭하면 줄 선택, 더블클릭하면 아래 티커 칸에 코인 입력
        self._cf_cols = ('coin', '예상', '급락', '하강', '상승', '급등', '상승확률', '진입 상태')
        self.cf_tree = ttk.Treeview(body, columns=self._cf_cols, show="headings", selectmode="browse")
        for c in self._cf_cols:
            self.cf_tree.heading(c, text={'coin': '코인', '상승확률': '상위 50% 확률'}.get(c, c))
            self.cf_tree.column(c, width=70, anchor="center")
        self.cf_tree.column('coin', width=110, anchor="w")
        self.cf_tree.column('상승확률', width=100)
        self.cf_tree.column('진입 상태', width=225)
        sb = ttk.Scrollbar(body, orient="vertical", command=self.cf_tree.yview)
        self.cf_tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.cf_tree.pack(side="left", fill="both", expand=True)
        self.cf_tree.tag_configure("long", foreground="#2fa84f")
        self.cf_tree.tag_configure("short", foreground="#e04040")
        self.cf_tree.bind("<Double-1>", self._cf_dblclick)
        self._cf_bar = None
        self._cf_state = self._load_cf_state()
        self._cf_latest = None
        self._cf_dispatch_pending = False
        self._cf_decision_bar = None
        self._cf_decisions = {}
        self._cf_last_run_at = None
        self._cf_retry_at = 0.0
        self._cf_busy = False
        self._cf_result = None
        self._highlight_cf_auto()
        self.root.after(5000, self._cf_tick)

    def _cf_dblclick(self, event):
        iid = self.cf_tree.identify_row(event.y)
        if iid:
            self.ticker_entry.delete(0, tk.END)
            self.ticker_entry.insert(0, self.cf_tree.set(iid, 'coin'))

    def _highlight_cf_auto(self):
        on = self.auto_cfg.get('cf_on')
        self._cfg(self.btn_cf_auto, text=f"모의 자동진입 설정 · 예측 {'ON' if on else 'OFF'}",
                  bg="#2fa84f" if on else "#555555")

    def _cf_tick(self):
        try:
            now = self._cf_now_kst()
            bar = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
            tick = time.monotonic()
            if self.auto_cfg.get('cf_on') or self._live_auto('cf'):
                due = self._cf_last_run_at is None or tick - self._cf_last_run_at >= self.CF_AUTO_REFRESH_SEC
            else:
                due = self._cf_bar != bar
            if due and now.minute >= 1 and tick >= self._cf_retry_at:
                self._cf_run()
            elif self._cf_dispatch_pending and self._cf_latest is not None and self._cf_latest[0] == bar:
                self._cf_render_prediction(self._cf_latest, now)
        finally:
            self.root.after(15000, self._cf_tick)

    @staticmethod
    def _cf_now_kst():
        return datetime.now(timezone(timedelta(hours=9))).replace(tzinfo=None)

    def _cf_run(self):
        if self._cf_busy:
            return
        self._cf_busy = True
        self._cf_last_run_at = time.monotonic()
        self._cfg(self._cf_info, text="예측 계산 중…", fg="#555555")
        now = self._cf_now_kst()
        previous = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
        needs_previous = previous.isoformat() not in self._cf_state

        def work():
            try:
                import chart_forecast
                self._cf_result = chart_forecast.predict_live(
                    include_entry_signals=True, include_previous=needs_previous,
                    as_of=now.replace(tzinfo=timezone(timedelta(hours=9))))
            except Exception as e:
                self._cf_result = e
        threading.Thread(target=work, daemon=True).start()
        self.root.after(1000, self._cf_poll)

    def _cf_entry_signals(self, rows):
        signals = {}
        for row in rows:
            coin = row['coin']
            down = row['급락'] + row['하강']
            up = row['상승'] + row['급등']
            single_down = max(row['급락'], row['하강'])
            single_up = max(row['상승'], row['급등'])
            if down > self.CF_DIRECTION_P:
                signals[coin] = ('short', down)
            elif up > self.CF_DIRECTION_P:
                signals[coin] = ('long', up)
            elif single_down >= self.CF_SINGLE_P and single_up >= self.CF_SINGLE_P:
                continue
            elif single_down >= self.CF_SINGLE_P and down >= self.CF_SINGLE_DIRECTION_P:
                signals[coin] = ('short', single_down)
            elif single_up >= self.CF_SINGLE_P and up >= self.CF_SINGLE_DIRECTION_P:
                signals[coin] = ('long', single_up)
            elif row['급락'] >= self.CF_SHORT_P:
                signals[coin] = ('short', row['급락'])
        return signals

    def _cf_poll(self):
        if self._cf_result is None:
            self.root.after(1000, self._cf_poll)
            return
        res, self._cf_result, self._cf_busy = self._cf_result, None, False
        if isinstance(res, Exception):
            response = getattr(res, 'response', None)
            retry_after = response.headers.get('Retry-After', '') if response is not None else ''
            self._cf_retry_at = time.monotonic() + max(120, int(retry_after) if retry_after.isdecimal() else 0)
            self._cfg(self._cf_info, text=f"예측 실패({res}) · 재시도 대기 중", fg="#e04040")
            return
        now = self._cf_now_kst()
        bar = now.replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
        if res[0] != bar:
            self._cf_retry_at = 0
            self._cfg(self._cf_info, text="새 기준봉 예측 대기 중", fg="#555555")
            return
        if not res[2].attrs.get('uses_entry_model'):
            self._cfg(self._cf_info, text="진입용 예측 표를 사용할 수 없음 · 코드 버전 확인", fg="#e04040")
            return
        self._cf_latest = res
        self._cf_render_prediction(res, now)
        self._cf_retry_at = 0

    def _cf_render_prediction(self, result, now):
        ts, h, R = result
        rows = R.to_dict('records')
        entry_sig = self._cf_entry_signals(rows)
        decisions = self._cf_consider_signals(ts, entry_sig, R.attrs.get('prior_forecast'))
        t = self.cf_tree
        t.delete(*t.get_children())
        for r in rows:
            s = entry_sig.get(r['coin'])
            t.insert("", "end", values=[r['coin'], r['예상']] + [f"{r[c]:.4f}" for c in self._cf_cols[2:-1]]
                     + [decisions.get(r['coin'], "")],
                     tags=(s[0],) if s else ())
        n_short = sum(side == 'short' for side, _ in entry_sig.values())
        n_long = len(entry_sig) - n_short
        self._cfg(self._cf_info, fg="#555555",
                  text=f"1시간봉 마감 {ts + timedelta(hours=1):%m-%d %H:%M} KST · 계산 {now:%H:%M} · "
                       f"다음 {h}h 시장대비 · {len(rows)}종목 · 진입 후보 숏 {n_short} / 롱 {n_long}")
        self._cf_bar = ts

    @staticmethod
    def _load_cf_state():
        try:
            data = json.loads(CF_STATE_FILE.read_text(encoding='utf-8'))
            if isinstance(data, dict):
                return {bar: record for bar, record in data.items()
                        if isinstance(record, dict) and isinstance(record.get('signals'), dict)
                        and isinstance(record.get('checked', []), list)}
        except (OSError, ValueError):
            pass
        return {}

    def _save_cf_state(self):
        path = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=CF_STATE_FILE.parent, delete=False) as f:
                path = Path(f.name)
                json.dump(self._cf_state, f, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            path.replace(CF_STATE_FILE)
            return True
        except OSError as exc:
            print(f"예측 진입 상태 저장 실패: {exc}")
            return False
        finally:
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    def _cf_consider_signals(self, ts, entry_sig, prior_forecast=None):
        bar = ts.isoformat()
        if self._cf_decision_bar != bar:
            self._cf_decision_bar = bar
            self._cf_decisions = {}
        prev_ts = ts - timedelta(hours=1)
        prev_bar = prev_ts.isoformat()
        prev = self._cf_state.get(prev_bar)
        if prev is None and prior_forecast is not None and prior_forecast[0] == prev_ts:
            rows = prior_forecast[1]
            prev = {'signals': {ticker: side for ticker, (side, _) in self._cf_entry_signals(rows).items()},
                    'observed': [row['coin'] for row in rows]}
            self._cf_state[prev_bar] = prev
        current = self._cf_state.setdefault(bar, {'signals': {}, 'checked': []})
        current['signals'] = {ticker: side for ticker, (side, _) in entry_sig.items()}
        current.pop('observed', None)
        self._cf_state = {key: self._cf_state[key] for key in (prev_bar, bar) if key in self._cf_state}

        mock = bool(self.auto_cfg.get('cf_on'))
        live = self._live_auto('cf')
        checked = current.setdefault('checked', [])
        pending = {mode for mode, enabled in (('mock', mock), ('live', live)) if enabled and mode not in checked}
        self._cf_dispatch_pending = False
        if not (mock or live) or prev is None:
            self._save_cf_state()
            message = "직전 1시간봉 예측 데이터 대기" if mock or live else "모의·실전 예측 자동진입 OFF"
            return dict.fromkeys(entry_sig, message)
        if not pending:
            return {ticker: self._cf_decisions.get(ticker, "이 봉의 진입 판단 완료") for ticker in entry_sig}

        market_rows, mtime = self._status_rows('binance')
        now = time.time()
        if not market_rows or not mtime or now - mtime > STALE_SEC or any(row.get('interval') != '1h' for row in market_rows):
            self._cf_dispatch_pending = True
            return dict.fromkeys(entry_sig, "바이낸스 주문용 1시간 데이터 대기")
        ready = set(pending)
        if 'mock' in ready:
            stamp = self._entry_epoch(self._account[1]) if self._account else None
            if stamp is None or not -2 <= now - stamp <= 30 or self._position_reset_pending:
                ready.remove('mock')
        self._cf_dispatch_pending = pending != ready
        if not ready:
            return dict.fromkeys(entry_sig, "모의 계좌 최신 데이터 대기")

        if 'plan' not in current:
            observed = set(prev['observed']) if 'observed' in prev else None
            reasons = {}
            new = []
            for ticker, (side, probability) in entry_sig.items():
                last = self._auto_last_seen.get(('forecast:binance', ticker, side.upper()))
                if observed is not None and ticker not in observed:
                    reasons[ticker] = "해당 종목 직전 봉 예측 없음"
                elif prev['signals'].get(ticker) == side:
                    reasons[ticker] = "직전 봉에도 있던 신호"
                elif last is not None and AUTO_RESIGNAL_GAP_H and now - last < AUTO_RESIGNAL_GAP_H * 3600:
                    reasons[ticker] = f"최근 {AUTO_RESIGNAL_GAP_H:g}시간에 같은 신호"
                else:
                    new.append((ticker, side, probability))
            new.sort(key=lambda item: (-item[2], item[0]))
            for ticker, _, _ in new[self.CF_MAX_PER_HOUR:]:
                reasons[ticker] = f"시간당 후보 {self.CF_MAX_PER_HOUR}개 제한"
            current['plan'] = {ticker: side for ticker, side, _ in new[:self.CF_MAX_PER_HOUR]}
            current['reasons'] = reasons
        decisions = dict(current['reasons'])
        signals = [(ticker, side.upper()) for ticker, side in current['plan'].items()
                   if ticker in entry_sig and entry_sig[ticker][0] == side]
        # 요청 전에 기록해 같은 마감봉을 재시작해도 이미 처리한 계좌에 다시 보내지 않는다.
        current['checked'] = sorted(set(checked) | ready)
        if not self._save_cf_state():
            current['checked'] = checked
            self._cf_dispatch_pending = True
            return dict.fromkeys(entry_sig, "예측 진입 상태 저장 재시도 대기")
        if not checked:
            for ticker, (side, _) in entry_sig.items():
                self._record_auto_signal('forecast:binance', ticker, side.upper(), now)
            self._save_auto_seen()
        self._cf_decisions = decisions
        rows_by_t = {row['ticker']: row for row in market_rows}
        if 'live' in ready and signals:
            self._send_live_signals('cf', signals, rows_by_t)
            decisions.update((ticker, "실전 예측 주문 검사 중") for ticker, _ in signals)
        if 'mock' in ready and signals:
            self._submit_auto_signals('binance', signals, rows_by_t, source="예측", decisions=decisions,
                                      is_mock=mock)
        elif 'mock' in pending:
            decisions.update((ticker, "모의 계좌 최신 데이터 대기") for ticker, _ in signals)
        return decisions

    # ── [2026-11-26 수동, 사용자 요청] 상황 탭 ─────────────────────────
    # 빗썸·업비트·바이낸스 스냅샷을 모두 읽어서, 지금 롱/숏 판정이 떠 있는 코인(→ 자동진입 가능 여부)과
    # 후보였는데 필터에 걸린 코인(→ 걸린 필터 이름)을 보여준다. 판정 기준은 자동진입과 같음(확률필터 ON/OFF 설정 반영).
    # 서버 필터: 판정 사유 문구(verdict_reason)에서 읽음 / 클라 필터: 자동진입 검사와 같은 조건을 부작용 없이 다시 확인.
    STATUS_REFRESH_SEC = 2.0

    def _build_status_panel(self):
        self.status_panel = tk.Frame(self.root)
        top = tk.Frame(self.status_panel)
        top.pack(side="top", fill="x")
        self._status_info = tk.Label(top, text="", anchor="w", justify="left",
                                     font=("Arial", self.FONT_SMALL), fg="#555555")
        self._status_info.pack(side="left", fill="x", expand=True, padx=4, pady=(2, 2))
        body = tk.Frame(self.status_panel)
        body.pack(fill="both", expand=True)
        self.status_text = tk.Text(body, wrap="word", font=("Arial", self.FONT_SMALL), cursor="arrow",
                                   relief="flat", padx=6, pady=4)
        sb = ttk.Scrollbar(body, orient="vertical", command=self.status_text.yview)
        self.status_text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.status_text.pack(side="left", fill="both", expand=True)
        fs = self.FONT_SMALL
        t = self.status_text
        t.tag_configure("ex", font=("Arial", fs + 1, "bold"), foreground="#1a5f99", spacing1=8)
        t.tag_configure("sec", font=("Arial", fs, "bold"), foreground="#444444", spacing1=4)
        t.tag_configure("tk", font=("Arial", fs, "bold"))
        t.tag_configure("long", foreground="#2fa84f", font=("Arial", fs, "bold"))
        t.tag_configure("short", foreground="#e04040", font=("Arial", fs, "bold"))
        t.tag_configure("ok", foreground="#1f8a3a", font=("Arial", fs, "bold"))
        t.tag_configure("cli", foreground="#b36b00", font=("Arial", fs, "bold"))
        t.tag_configure("flt", foreground="#8a2be2", font=("Arial", fs, "bold"))
        t.tag_configure("dim", foreground="#888888")
        t.configure(state="disabled")
        t.bind("<ButtonRelease-1>", self._status_click)
        self._status_line_tk = {}
        self._status_cache = {}
        self._status_last = 0.0

    def _status_click(self, event):
        """줄을 누르면 그 코인을 아래 티커 칸에 넣음(순위 탭과 같은 동작)."""
        try:
            line = int(self.status_text.index(f"@{event.x},{event.y}").split('.')[0])
        except Exception:
            return
        t = self._status_line_tk.get(line)
        if t:
            self.ticker_entry.delete(0, tk.END)
            self.ticker_entry.insert(0, t)

    def _status_rows(self, ex):
        """그 거래소 스냅샷 행(파일이 바뀌었을 때만 다시 읽음). read_market_snapshot이 바꾸는 화면용 전역값은 되돌림."""
        global current_min_score, pp_current_min_score, watch_current_min_score, current_interval, current_regime
        path = EXCHANGE_SNAPSHOTS.get(ex)
        try:
            mt = os.path.getmtime(path)
        except Exception:
            return [], None
        c = self._status_cache.get(ex)
        if c and c[0] == mt:
            return c[1], mt
        saved = (current_min_score, pp_current_min_score, watch_current_min_score, current_interval, current_regime)
        try:
            res = read_market_snapshot(path)
        finally:
            (current_min_score, pp_current_min_score, watch_current_min_score, current_interval, current_regime) = saved
        rows = res[0] if res else []
        self._status_cache[ex] = (mt, rows)
        return rows, mt

    @staticmethod
    def _status_filter_label(reason):
        """서버 판정 사유 문구 → 걸린 필터 이름."""
        r = reason or ""
        if "손절차단" in r:
            return "손절차단(판정 후 역행)"
        if "바이낸스 선물 없음" in r:
            return "바이낸스 선물 없음"
        if " 대기(" in r:
            return r.split(" 대기(")[0].strip()
        if r.startswith(("롱후보(", "숏후보(")):  # "롱후보(근거) [모델]확률 0.52 미달 · …" → 괄호 뒤 첫 마디
            depth, k = 0, 3
            for k in range(3, len(r)):
                if r[k] == "(":
                    depth += 1
                elif r[k] == ")":
                    depth -= 1
                    if depth == 0:
                        break
            rest = r[k + 1:].split(" · ")[0].strip()
            if rest:
                return rest
        if "하락장 대기" in r:
            return "하락장 롱 대기"
        if "시장 반등 중" in r:
            i = r.find("시장 반등 중")
            j = r.find(")", i)
            return r[i:j + 1] if j > i else "시장 반등 중"
        if "RSI" in r and "<" in r:
            return "RSI 기준 미달"
        if "확률" in r and "미달" in r:
            return "상승확률 미달"
        if "확률" in r and "높음" in r:
            return "상승확률 높음(숏)"
        if "4h예상" in r and "부족" in r:
            return "4h 예상수익 부족"
        return r[:40]

    @staticmethod
    def _status_side(v, reason):
        if v in ("LONG", "SHORT"):
            return 'long' if v == "LONG" else 'short'
        r = reason or ""
        if "대기(LONG)" in r or "롱후보" in r:
            return 'long'
        if "대기(SHORT)" in r or "숏후보" in r or "숏 손절차단" in r:
            return 'short'
        return None

    def _status_client_check(self, ex, row, ptype, held, regime_cache):
        """판정이 떠 있는 코인 — 자동진입 검사(_auto_entry_check)와 같은 조건을 부작용 없이 확인. (상태, 사유)"""
        t = row['ticker']
        if held.get(t):
            mine = ("자동진입" if self._is_auto_pos(t) else
                    "확인 불가" if self._auto_pos_read_error else "사용자")
            same = held.get(t) == ptype
            return ("held", f"{'같은' if same else '반대'} 방향 보유 중({mine})")
        if not self.auto_cfg.get('on'):
            return ("cli", "모의 자동진입 꺼짐")
        if "NOFUT" in str(row.get('liq_risk', '') or ''):
            return ("cli", "바이낸스 선물 없음")
        try:
            lq = self._liq_block_until(t, ptype)
        except Exception:
            lq = None
        if lq:
            return ("cli", f"강제청산 후 {AUTO_LIQ_BLOCK_H:g}h 차단(~{time.strftime('%m-%d %H:%M', time.localtime(lq))})")
        ld = row.get('listing_days')
        if AUTO_ENTRY_MIN_LISTING_DAYS and (ld is None or ld < AUTO_ENTRY_MIN_LISTING_DAYS):
            return ("cli", f"상장 {ld}일({AUTO_ENTRY_MIN_LISTING_DAYS}일 미만)" if (ld is not None and ld >= 0) else "상장일 확인 안 됨")
        if ptype == 'long' and self.auto_cfg.get('skip_bear_long', AUTO_ENTRY_SKIP_BEAR_LONG):
            k = AUTO_BEAR_REGIME_EX or ex
            if k not in regime_cache:
                regime_cache[k] = self._snapshot_regime(k)
            if (regime_cache[k] or row.get('regime')) == '하락장':
                return ("cli", "하락장 롱 제외")
        seen = getattr(self, '_auto_seen', {}).get((ex, t), "")
        if seen == ("LONG" if ptype == 'long' else "SHORT"):
            return ("ok", "통과 — 이미 떠 있던 신호(새로 뜰 때 진입, 진입 안 했으면 위 조건·재신호 6h 가드 확인)")
        return ("ok", "통과 — 다음 확인 때 자동진입")

    def _render_status_panel(self, force=False):
        if self.view_mode != 'status' or not hasattr(self, 'status_panel'):
            return
        now = time.time()
        if not force and now - self._status_last < self.STATUS_REFRESH_SEC:
            return
        self._status_last = now
        held = {p['ticker']: p.get('position_type', '') for p in (self._account[2] if self._account else [])}
        use_raw = not getattr(self, 'prob_filter_on', True)
        regime_cache = {}
        t = self.status_text
        y0 = t.yview()[0]
        t.configure(state="normal")
        t.delete("1.0", tk.END)
        self._status_line_tk = {}
        tot_pass = tot_flt = 0

        def put(text, *tags):
            t.insert(tk.END, text, tags)

        def line_no():
            return int(t.index("end-1c").split('.')[0])

        for ex in ("bithumb", "upbit", "binance"):
            rows, mt = self._status_rows(ex)
            label = EXCHANGE_LABELS.get(ex, ex)
            rg = self._snapshot_regime(ex) or "-"
            when = time.strftime('%H:%M:%S', time.localtime(mt)) if mt else "-"
            passed, filtered = [], []
            for r in rows:
                if use_raw and r.get('verdict_raw') is not None:
                    v, rs = r.get('verdict_raw') or '', r.get('verdict_reason_raw') or r.get('verdict_reason', '')
                else:
                    v, rs = r.get('verdict', ''), r.get('verdict_reason', '')
                side = self._status_side(v, rs)
                if not side:
                    continue
                if v in ("LONG", "SHORT"):
                    passed.append((r, side, rs))
                else:
                    filtered.append((r, side, rs, self._status_filter_label(rs)))
            tot_pass += len(passed)
            tot_flt += len(filtered)
            put(f"[{label}] ", "ex")
            put(f"레짐 {rg} · 코인 {len(rows)}개 · 스냅샷 {when}\n", "dim")
            put(f"  ● 판정 통과 {len(passed)}\n", "sec")
            if not passed:
                put("     (없음)\n", "dim")
            for r, side, rs in sorted(passed, key=lambda x: (x[1], x[0].get('exp4') or 0)):
                st, why = self._status_client_check(ex, r, side, held, regime_cache)
                ln = line_no()
                self._status_line_tk[ln] = r['ticker']
                put("     ")
                put(f"{r['ticker']}", "tk")
                put(f" {'롱' if side == 'long' else '숏'} ", side)
                e4, p = r.get('exp4'), r.get('p_up')
                vtag = "V3 " if ex == "binance" else ""
                put(f"{vtag}4h {e4:+.2f}% · 확률 {p:.2f}  " if (e4 is not None and p is not None) else "", "dim")
                put(f"→ {why}\n", "ok" if st == 'ok' else ("dim" if st == 'held' else "cli"))
            put(f"  ● 후보인데 필터에 걸림 {len(filtered)}\n", "sec")
            if not filtered:
                put("     (없음)\n", "dim")
            cnt = {}
            for _, side, _, lab in filtered:
                k = (side, "상장 기간 미달" if lab.startswith("상장") else "ATR 높음" if lab.startswith("ATR")
                     else "7일 급등" if lab.startswith("7일") else "시장 반등 중" if lab.startswith("시장 반등")
                     else re.sub(r"\s+", " ", re.sub(r"[-+]?\d+(?:\.\d+)?%?(?!h)", "", lab)).strip())
                cnt[k] = cnt.get(k, 0) + 1
            if filtered:
                summ = " · ".join(f"{'롱' if s_ == 'long' else '숏'} {k_} {n}" for (s_, k_), n in
                                  sorted(cnt.items(), key=lambda kv: -kv[1])[:8])
                put(f"     필터별: {summ}\n", "dim")
            for r, side, rs, lab in sorted(filtered, key=lambda x: (x[1], x[3], x[0]['ticker'])):
                ln = line_no()
                self._status_line_tk[ln] = r['ticker']
                put("     ")
                put(f"{r['ticker']}", "tk")
                put(f" {'롱' if side == 'long' else '숏'} ", side)
                put(f"[{lab}]", "flt")
                e4, p = r.get('exp4'), r.get('p_up')
                vtag = "V3 " if ex == "binance" else ""  # 바이낸스 스냅샷 확률은 V3 모델 값(롱 판정은 원화모델 — 그 값은 [ ] 안 문구)
                put(f"  {vtag}4h {e4:+.2f}% · 확률 {p:.2f}" if (e4 is not None and p is not None) else "", "dim")
                put("\n")
        t.configure(state="disabled")
        t.yview_moveto(y0)
        mode = "확률필터 OFF(필터 전 판정)" if use_raw else "확률필터 ON"
        self._cfg(self._status_info, text=f"판정 통과 {tot_pass} · 필터에 걸린 후보 {tot_flt} · {mode} · "
                                         f"모의 점수 자동진입 {'ON' if self.auto_cfg.get('on') else 'OFF'} · {time.strftime('%H:%M:%S')} · 줄 누르면 티커 입력")
        self._cfg(self.btn_view_status, text=f"상황 ({tot_pass})" if tot_pass else "상황")

    # ── [2026-10-14 추가] 순위 탭 ─────────────────────────────────
    # 점수 누적식(롱/숏/매집/분산 점수)과 별개로, 서버 확률모델(prob_model.py)의 24h 상승확률
    # p_up을 전 종목 순위로 세워서 롱 상위 10(확률 높은 순) / 숏 상위 10(확률 낮은 순)을 보여준다.
    # 2년 워크포워드(reports/longterm_20261013.md): 매일 롱 상위5+숏 하위5 동시 운용 승률 62%,
    # 샤프 4.1, MDD -26%. 롱만 단독으로는 약함(일 +0.24%, 최근 구간 +0.10%).
    RANK_N = 10
    RANK_COLS = ("#", "코인", "기대4h", "24h 상승확률", "24h", "3일", "RSI", "ATR", "권장", "판정")

    def _build_rank_panel(self):
        fs = self.ui_font_base
        # [2026-10-14] 세로 스크롤(스크롤바 + 휠 + 터치 드래그) — 화면이 작으면 20줄이 다 안 들어가서
        self.rank_panel = tk.Frame(self.root)
        self.rank_canvas = tk.Canvas(self.rank_panel, highlightthickness=0)
        self.rank_canvas.pack(side="left", fill="both", expand=True)
        self.rank_scrollbar = ttk.Scrollbar(self.rank_panel, orient="vertical", command=self.rank_canvas.yview)
        self.rank_scrollbar.pack(side="right", fill="y")
        self.rank_canvas.configure(yscrollcommand=self.rank_scrollbar.set)
        inner = tk.Frame(self.rank_canvas)
        self.rank_inner = inner
        self._rank_window = self.rank_canvas.create_window((0, 0), window=inner, anchor="nw")
        self.rank_canvas.bind("<Configure>", lambda e: self.rank_canvas.itemconfig(self._rank_window, width=e.width))
        inner.bind("<Configure>", lambda e: self.rank_canvas.configure(scrollregion=self.rank_canvas.bbox("all")))
        self._rank_drag = {"y": 0, "view": 0.0, "dragged": False}
        self._rank_info = tk.Label(inner, text="", anchor="w", justify="left",
                                   font=("Arial", self.FONT_SMALL), fg="#555555",
                                   wraplength=max(self.card_wraplength, 300))
        self._rank_info.pack(fill="x", padx=4, pady=(2, 2))
        self._rank_rows = {}
        self._rank_tickers = {}
        for side, title, color in (("long", "롱 상위 10", "#2fa84f"),
                                   ("short", "숏 상위 10", "#e04040")):
            box = tk.Frame(inner, highlightbackground=color, highlightcolor=color, highlightthickness=3)
            box.pack(fill="x", padx=2, pady=4)
            tk.Label(box, text=title, font=("Arial", fs, "bold"), fg=color, anchor="w").grid(
                row=0, column=0, columnspan=len(self.RANK_COLS), sticky="w", padx=4, pady=(2, 0))
            for c, h in enumerate(self.RANK_COLS):
                tk.Label(box, text=h, font=("Arial", self.FONT_SMALL, "bold"), fg="#666666").grid(
                    row=1, column=c, sticky="ew", padx=1)
                box.grid_columnconfigure(c, weight=1)
            rows = []
            for i in range(self.RANK_N):
                labs = []
                for c in range(len(self.RANK_COLS)):
                    l = tk.Label(box, text="", font=("Arial", fs, "bold" if c == 1 else "normal"),
                                 anchor="center", cursor="hand2")
                    l.grid(row=i + 2, column=c, sticky="ew", padx=1, pady=1)
                    l.bind("<ButtonRelease-1>", lambda e, s_=side, k=i: self._rank_click(s_, k))
                    labs.append(l)
                rows.append(labs)
            self._rank_rows[side] = rows
            self._rank_tickers[side] = [None] * self.RANK_N
        self._rank_default_bg = self._rank_info.cget("bg")
        self._bind_rank_scroll(self.rank_canvas)

    def _bind_rank_scroll(self, w):
        """순위 탭 안의 모든 위젯에 휠/드래그 스크롤을 건다(라벨이 캔버스를 덮고 있어서 각자 걸어야 함)."""
        w.bind("<ButtonPress-1>", self._rank_press, add="+")
        w.bind("<B1-Motion>", self._rank_motion, add="+")
        w.bind("<MouseWheel>", lambda e: self.rank_canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"), add="+")
        w.bind("<Button-4>", lambda e: self.rank_canvas.yview_scroll(-1, "units"), add="+")
        w.bind("<Button-5>", lambda e: self.rank_canvas.yview_scroll(1, "units"), add="+")
        for ch in w.winfo_children():
            self._bind_rank_scroll(ch)

    def _rank_press(self, event):
        self._rank_drag["y"] = event.y_root
        self._rank_drag["view"] = self.rank_canvas.yview()[0]
        self._rank_drag["dragged"] = False

    def _rank_motion(self, event):
        dy = event.y_root - self._rank_drag["y"]
        if abs(dy) > 8:
            self._rank_drag["dragged"] = True
        if not self._rank_drag["dragged"]:
            return
        h = max(self.rank_canvas.winfo_height(), 1)
        ylo, yhi = self.rank_canvas.yview()
        span = max(yhi - ylo, 0.0001)
        self.rank_canvas.yview_moveto(max(0.0, min(1.0, self._rank_drag["view"] - (dy / h) * span)))

    def _rank_click(self, side, idx):
        if self._rank_drag.get("dragged"):
            return
        t = self._rank_tickers.get(side, [None] * self.RANK_N)[idx]
        if t:
            self.ticker_entry.delete(0, tk.END)
            self.ticker_entry.insert(0, t)

    def _render_rank_panel(self, data_list):
        if self.view_mode != 'rank' or not hasattr(self, 'rank_panel'):
            return
        use_net = self.current_exchange == 'bithumb' and current_interval == '1h'
        ranked = {"long": [], "short": []}
        for row in data_list or []:
            side = row.get('verdict', '').lower()
            value = row.get(f'{side}_net4' if use_net else 'rank_exp4')
            if side in ranked and value is not None and isfinite(value) and (not use_net or value > 0):
                ranked[side].append((value, row))
        for side, rows in ranked.items():
            sign = -1 if use_net or side == 'long' else 1
            ranked[side] = sorted(rows, key=lambda item: (sign * item[0], item[1]['ticker']))[:self.RANK_N]

        ex_label = EXCHANGE_LABELS.get(self.current_exchange, self.current_exchange)
        counts = ' · '.join(
            f"{label} {len(ranked[side])}종" if ranked[side] else f"{label} 대기"
            for side, label in (('long', '롱'), ('short', '숏'))
        )
        basis = "4h 예상 순수익(왕복 비용 0.20% 가정)" if use_net else "4h 시장 대비 예상 등락률"
        self._cfg(self._rank_info, text=f"[{ex_label}] {counts} · 서버 최종 판정 · {basis}")
        for side, lst in ranked.items():
            for i, labs in enumerate(self._rank_rows[side]):
                if i < len(lst):
                    value, r = lst[i]
                    vtxt = "✅롱" if side == 'long' else "✅숏"
                    rp = r.get('recent_pct')
                    p_up = r.get('rank_p_up')
                    p_txt = f"{p_up:.2f}" if p_up is not None and isfinite(p_up) else "-"
                    vals = (str(i + 1), r['ticker'], _net4_text(value), p_txt,
                            f"{r.get('chg_24h', 0):+.1f}%",
                            f"{rp:+.1f}%" if rp is not None else "-", f"{r.get('rsi', 0):.0f}",
                            f"{r.get('atr_pct', 0):.1f}%", f"≤{r['max_lev']}x" if r.get('max_lev') else "-", vtxt)
                    bg = "#dff3e4" if side == "long" else "#f8e0e0"
                    self._rank_tickers[side][i] = r['ticker']
                else:
                    vals = ("",) * len(self.RANK_COLS)
                    bg = self._rank_default_bg
                    self._rank_tickers[side][i] = None
                for c, l in enumerate(labs):
                    self._cfg(l, text=vals[c], bg=bg)

    def set_exchange(self, exchange):
        """코인탭의 빗썸/업비트 토글. 코인 목록/가격/차트/롱숏진입이 전부 이 값을 따라간다."""
        if exchange == self.current_exchange:
            return
        self.current_exchange = exchange
        self._highlight_exchange_buttons()
        self._market_mtime = 0.0  # 다음 poll_files 사이클(늦어도 1초 내)에 무조건 다시 읽게 강제
        self._last_render_data = []

    def _highlight_exchange_buttons(self):
        for ex, w in self._exchange_btn_widgets.items():
            if ex == self.current_exchange:
                self._cfg(w, bg="#1a7abf", fg="white")
            else:
                self._cfg(w, bg="#eeeeee", fg="black")

    def _update_score_history(self, data_list):
        """매 스냅샷마다 티커별 '유효 점수'를 기록해둔다(값이 실제로 바뀔 때만 추가).
        유효 점수 = max(추세추종 점수, 매집/분산 점수) — 롱은 max(long_score, prepump_score),
        숏은 max(short_score, preshort_score). 두 점수 체계는 서로 다른 걸 보는 신호라서
        (숏=이미 하락전환, 분산=아직 안 터진 고점 매물대), 분산 신호 보고 들어갔는데
        Predict Score가 숏 점수만 보고 낮게 나오는 불일치를 막기 위함.
        Predict Score의 기울기(Slope)/가속도(Acceleration) 계산에 이 히스토리를 쓴다.
        동시에 티커별 '가장 최근 행'도 캐시해둬서 Predict Score의 나머지 항목
        (EMA/CVD/OI/VolZ)을 조회할 때 쓴다."""
        self._latest_row_by_ticker = {r['ticker']: r for r in data_list if r.get('ticker')}
        for r in data_list:
            t = r.get('ticker')
            if not t:
                continue
            hist = self._score_hist.setdefault(t, {'long': deque(maxlen=6), 'short': deque(maxlen=6)})
            eff_long = max(r.get('long_score', 0), r.get('prepump_score', 0))
            eff_short = max(r.get('short_score', 0), r.get('preshort_score', 0))
            for val, dq_name in ((eff_long, 'long'), (eff_short, 'short')):
                dq = hist[dq_name]
                if not dq or dq[-1] != val:
                    dq.append(val)
            price = r.get('price_usd') or r.get('price')
            if price:
                pdq = self._price_hist.setdefault(t, deque(maxlen=10))
                if not pdq or pdq[-1] != price:
                    pdq.append(price)

    # ============================================================
    # Predict Score (100점, v2 — 개편안 반영) — 진입 후 "이 방향이 계속 이어질지" 예측용.
    # v1은 '점수'의 기울기를 봤는데, v2는 문서 취지대로 '가격'의 기울기를 직접 본다.
    #   Slope(30) + Acceleration(25) + CVD방향일치(20) + EMA방향일치(15) + Level(10) = 100
    #
    # [원안 대비 구현 메모]
    #   - Slope/Accel: 가격 스냅샷 이력(최대 10개, 값이 바뀔 때만 저장)으로 계산.
    #     문서의 "직전 4회 가격 변화량의 SMA"를 '보유 방향으로 유리한 쪽 부호로 뒤집은
    #     % 변화량'의 평균으로 구현 (숏이면 하락이 양수가 되게 부호 반전).
    #   - EMA 방향일치: 문서는 "5분봉 EMA9"인데 서버가 5분봉을 안 갖고 있어서,
    #     이미 갖고 있는 EMA20(기준봉 단위)과 현재가 비교로 근사했다.
    #   - Level: "진입 당시 원본 스코어"를 그대로 써야 해서, 서버가 진입 시점에
    #     저장해둔 entry_score(포지션에 저장됨)를 넘겨받아 사용한다. 없으면(구버전
    #     포지션 등) 중간값으로 처리.
    # ============================================================
    def _predict_slope(self, ticker, direction):
        """
        직전 가격 변화량들의 평균(SMA)과, 한 칸 앞선 구간의 평균을 비교해서
        '기울기가 유지/완만해짐/누움'을 판단한다. 보유 방향에 유리한 쪽이 양수가
        되도록 부호를 맞춘다(숏이면 하락이 +).
        반환: (current_slope, previous_slope, points)
        """
        pdq = self._price_hist.get(ticker)
        if not pdq or len(pdq) < 3:
            return 0.0, 0.0, 15  # 데이터 부족 — 중간값으로 보수적 처리
        prices = list(pdq)
        pct_diffs = []
        for i in range(1, len(prices)):
            d = (prices[i] - prices[i - 1]) / prices[i - 1] * 100
            pct_diffs.append(d if direction == 'long' else -d)
        cur_win = pct_diffs[-4:]
        prev_win = pct_diffs[-8:-4] if len(pct_diffs) >= 5 else pct_diffs[:-1]
        current_slope = sum(cur_win) / len(cur_win) if cur_win else 0.0
        previous_slope = sum(prev_win) / len(prev_win) if prev_win else current_slope

        if current_slope <= 0:
            pts = 0
        elif previous_slope <= 0:
            pts = 30  # 이전엔 죽어있다가 지금 살아남 — 유지력 양호
        elif current_slope <= previous_slope * 0.7:
            pts = 10  # 직전 대비 30% 이상 완만해짐
        else:
            pts = 30
        return current_slope, previous_slope, pts

    def _predict_accel(self, current_slope, previous_slope):
        """A = Slope_t - Slope_(t-1). A>0이면 가속 중(25점), 그 외 둔화(5점)."""
        a = current_slope - previous_slope
        return a, (25 if a > 0 else 5)

    def _predict_cvd_v2(self, row, direction):
        """CVD 방향일치(최대 20점, 이분법). 방향과 cvd_diff 부호가 맞으면 20, 아니면 0."""
        cvd_diff = row.get('cvd_diff', 0) or 0
        want_positive = (direction == 'long')
        aligned = (cvd_diff > 0) == want_positive
        return 20 if aligned else 0

    def _predict_ema_v2(self, row, direction):
        """
        EMA 방향일치(최대 15점, 이분법). 문서는 5분봉 EMA9 위/아래인데 서버엔 5분봉이
        없어 EMA20(기준봉 단위)과 현재가 비교로 근사했다.
        """
        price = row.get('price_usd') or row.get('price')
        ema20 = row.get('ema20')
        if not price or not ema20:
            return 0
        above = price > ema20
        return 15 if (above if direction == 'long' else not above) else 0

    def _predict_level_v2(self, entry_score):
        """Level(최대 10점). 진입 당시 원본 스코어 85점 이상→10, 70~75점 턱걸이→5, 그 외 0."""
        if entry_score >= 85:
            return 10
        elif 70 <= entry_score <= 75:
            return 5
        return 0

    def predict_score(self, ticker, direction, entry_score=0):
        """
        Predict Score(0~100) + 등급/트렌드/위험도를 한번에 계산해서 돌려준다.
        entry_score는 포지션의 '진입 당시 유효 점수'(서버가 진입 시점에 저장해둔 값).
        반환: dict(score, tier_label, tier_color, trend, risk)
        """
        row = self._latest_row_by_ticker.get(ticker)
        if row is None:
            return {'score': 0, 'tier_label': '데이터 없음', 'tier_color': '#5a5f66',
                    'trend': 'flat', 'risk': 'MID'}

        cur_slope, prev_slope, slope_pts = self._predict_slope(ticker, direction)
        accel, accel_pts = self._predict_accel(cur_slope, prev_slope)
        cvd_pts = self._predict_cvd_v2(row, direction)
        ema_pts = self._predict_ema_v2(row, direction)
        level_pts = self._predict_level_v2(entry_score)

        total = slope_pts + accel_pts + cvd_pts + ema_pts + level_pts
        total = max(0, min(100, total))

        if total >= 90: tier_label, tier_color = "🔥 매우 강함", "#0ecb81"
        elif total >= 80: tier_label, tier_color = "🟢 지속 가능성 높음", "#3ddc84"
        elif total >= 70: tier_label, tier_color = "🟡 일부 경계", "#f0b90b"
        elif total >= 60: tier_label, tier_color = "🟠 힘 약해짐", "#ff9500"
        elif total >= 50: tier_label, tier_color = "🔴 손절 준비", "#f6465a"
        else: tier_label, tier_color = "⚫ 추세 붕괴 위험", "#8b0000"

        trend = 'up' if cur_slope > 0 else ('down' if cur_slope < 0 else 'flat')
        risk_flags = sum([accel <= 0, cvd_pts == 0, total < 60])
        risk = 'HIGH' if risk_flags >= 2 or total < 50 else ('MID' if risk_flags == 1 or total < 75 else 'LOW')

        return {'score': total, 'tier_label': tier_label, 'tier_color': tier_color,
                'trend': trend, 'risk': risk}

    def _show_empty_pos_message(self):
        msg = {"auto": "자동진입 포지션이 없습니다", "manual": "사용자 진입 포지션이 없습니다"}.get(
            getattr(self, 'pos_src_mode', 'all'), "보유 중인 포지션이 없습니다")
        if hasattr(self, '_empty_pos_label') and self._empty_pos_label.winfo_exists():
            self._cfg(self._empty_pos_label, text=msg)
        else:
            self._empty_pos_label = tk.Label(self.pos_inner, text=msg,
                                              font=("Arial", self.ui_font_base), bg="#16181d", fg="#888888")
            self._empty_pos_label.pack(pady=30)

    def _clear_empty_pos_message(self):
        if hasattr(self, '_empty_pos_label') and self._empty_pos_label.winfo_exists():
            self._empty_pos_label.destroy()

    def _render_pos_panel(self, pos_list):
        self._cfg(self.btn_view_positions, text=f"포지션 ({len(pos_list)})")
        n_auto = sum(1 for p in pos_list if self._is_auto_pos(p['ticker'], p))
        self._pos_src_counts = {'all': len(pos_list), 'auto': n_auto,
                                'manual': 0 if self._auto_pos_read_error else len(pos_list) - n_auto}
        self._highlight_pos_src_buttons()
        if self.pos_src_mode == 'auto':
            pos_list = [p for p in pos_list if self._is_auto_pos(p['ticker'], p)]
        elif self.pos_src_mode == 'manual':
            pos_list = [p for p in pos_list if self._is_manual_pos(p)]
        pos_list = self._apply_pos_sort(pos_list)
        if not pos_list:
            for t in list(self.pos_cards.keys()):
                self.pos_cards[t].destroy()
                del self.pos_cards[t]
            self._last_pos_order = None
            if self.view_mode == 'positions':
                self._show_empty_pos_message()
            return
        self._clear_empty_pos_message()

        # 뷰 전환 버튼이 패널 표시 여부를 관리한다 — 코인 화면에서는 포지션이 있어도 안 보여준다.
        if self.view_mode != 'positions':
            return

        fs = self.ui_font_base
        fs_small = max(fs - 1, 4)
        DARK_BG, FG, DIM = "#16181d", "#e8e8e8", "#9aa0a6"
        isolated = current_margin_mode == 'isolated'
        margin_tag = {'isolated': '격리', 'cross': '크로스'}.get(current_margin_mode, '마진 미확인')

        for t in list(self.pos_cards.keys()):
            if t not in [p['ticker'] for p in pos_list]:
                self.pos_cards[t].destroy()
                del self.pos_cards[t]

        for p in pos_list:
            t = p['ticker']
            entry = p['entry_price']
            cur = p['current_price']
            lev = p['leverage']
            amt = p['amount']
            ptype = p['position_type']
            pnl = p['pnl']
            roe = p['pnl_rate_pct']
            is_long = (ptype == 'long')
            liq = _isolated_liquidation_price(entry, lev, ptype) if isolated and lev > 0 else None
            risk = _isolated_margin_used_pct(p) if isolated else 0.0
            size = amt * lev + pnl  # Size = 진입 시 명목가치 + 손익 (손실이면 줄고 이익이면 늘어남)
            pnl_color = "#0ecb81" if pnl >= 0 else "#f6465a"
            warn_liquidation = risk >= LIQUIDATION_WARNING_PCT
            risk_color = "#f6465a" if warn_liquidation else ("#f0b90b" if risk >= 30 else DIM)
            side_color = "#0ecb81" if is_long else "#f6465a"
            side_txt = "L" if is_long else "S"
            direction = "롱" if is_long else "숏"

            card = self.pos_cards.get(t)
            is_new_card = card is None
            if is_new_card:
                card = tk.Frame(self.pos_inner, bg=DARK_BG, bd=1, relief="solid",
                                 highlightbackground="#2b2f36", highlightthickness=1)

                # --- 헤더: 배지 + 티커 + 마진 모드 + 진입 시각 ---
                hdr = tk.Frame(card, bg=DARK_BG, cursor="hand2")
                hdr.pack(fill="x", padx=8, pady=(8, 4))
                card._badge = tk.Label(hdr, font=("Arial", fs, "bold"), width=2, fg="white", cursor="hand2")
                card._badge.pack(side="left")
                card._title = tk.Label(hdr, font=("Arial", fs + 1, "bold"), bg=DARK_BG, fg=FG, cursor="hand2")
                card._title.pack(side="left", padx=(6, 6))

                def _open_chart(e, tk_=t):
                    # 드래그(스크롤)였다면 팝업 안 띄움 — 나머지 카드 영역의 티커채우기와 동일한 규칙
                    if self._pos_drag.get("dragged"):
                        return
                    self.show_chart_popup(tk_)
                # 이름 글자 하나만으로는 클릭 영역이 너무 좁아서 잘 안 눌렸다는 피드백 반영 —
                # 헤더 줄(배지+이름) 전체를 클릭 영역으로 넓힌다.
                for chart_wdg in (hdr, card._badge, card._title):
                    chart_wdg.bind("<ButtonPress-1>", self._pos_press, add="+")
                    chart_wdg.bind("<B1-Motion>", self._pos_motion, add="+")
                    chart_wdg.bind("<ButtonRelease-1>", _open_chart, add="+")
                card._tag_perp = tk.Label(hdr, text="Perp", font=("Arial", fs_small, "bold"),
                                           bg="#2b2f36", fg=DIM, padx=6, pady=1)
                card._tag_perp.pack(side="left", padx=(0, 4))
                card._tag_margin = tk.Label(hdr, font=("Arial", fs_small, "bold"),
                                            bg="#2b2f36", fg=DIM, padx=6, pady=1)
                card._tag_margin.pack(side="left")
                card._tag_src = tk.Label(hdr, font=("Arial", fs_small, "bold"), padx=6, pady=1)  # [2026-11-23] 자동/수동
                card._tag_src.pack(side="left", padx=(4, 0))
                card._trend_light = tk.Label(hdr, font=("Arial", fs_small, "bold"), bg=DARK_BG, fg=DIM)
                card._trend_light.pack(side="left", padx=(5, 0))
                card._entry_time = tk.Label(hdr, font=("Arial", fs_small), bg=DARK_BG, fg=DIM, anchor="e")
                card._entry_time.pack(side="right")
                card._warn = tk.Label(hdr, font=("Arial", fs_small, "bold"), bg=DARK_BG, fg="#f6465a")
                card._warn.pack(side="right", padx=(0, 6))

                tk.Frame(card, bg="#2b2f36", height=1).pack(fill="x", padx=8)

                # --- Unrealized PNL / ROI ---
                pnl_row = tk.Frame(card, bg=DARK_BG)
                pnl_row.pack(fill="x", padx=8, pady=(6, 4))
                pnl_col = tk.Frame(pnl_row, bg=DARK_BG)
                pnl_col.pack(side="left", anchor="w")
                tk.Label(pnl_col, text="Unrealized PNL ($)", font=("Arial", fs_small),
                         bg=DARK_BG, fg=DIM, anchor="w").pack(anchor="w")
                card._pnl = tk.Label(pnl_col, font=("Arial", fs + 4, "bold"), bg=DARK_BG, anchor="w")
                card._pnl.pack(anchor="w")
                roi_col = tk.Frame(pnl_row, bg=DARK_BG)
                roi_col.pack(side="right", anchor="e")
                tk.Label(roi_col, text="ROI", font=("Arial", fs_small),
                         bg=DARK_BG, fg=DIM, anchor="e").pack(anchor="e")
                card._roe = tk.Label(roi_col, font=("Arial", fs + 2, "bold"), bg=DARK_BG, anchor="e")
                card._roe.pack(anchor="e")

                def _cell(parent, col, label_text):
                    anchor = "w" if col == 0 else ("center" if col == 1 else "e")
                    justify = {"w": "left", "e": "right", "center": "center"}[anchor]
                    c = tk.Frame(parent, bg=DARK_BG)
                    c.grid(row=0, column=col, sticky="w" if col == 0 else ("we" if col == 1 else "e"))
                    tk.Label(c, text=label_text, font=("Arial", fs_small), bg=DARK_BG, fg=DIM,
                             anchor=anchor, justify=justify).pack(fill="x")
                    val = tk.Label(c, font=("Arial", fs, "bold"), bg=DARK_BG, fg=FG,
                                    anchor=anchor, justify=justify)
                    val.pack(fill="x")
                    return val

                # --- Size / Margin / Margin Ratio ---
                row2 = tk.Frame(card, bg=DARK_BG)
                row2.pack(fill="x", padx=8, pady=(2, 4))
                for i in range(3):
                    row2.grid_columnconfigure(i, weight=1, uniform="row2")
                card._size_val = _cell(row2, 0, "Size ($)")
                card._margin_val = _cell(row2, 1, "Margin ($)")
                card._mratio_val = _cell(row2, 2, "청산 위험")

                # --- Entry Price / Mark Price / Liq. Price ---
                row3 = tk.Frame(card, bg=DARK_BG)
                row3.pack(fill="x", padx=8, pady=(2, 8))
                for i in range(3):
                    row3.grid_columnconfigure(i, weight=1, uniform="row3")
                card._entry_val = _cell(row3, 0, "Entry Price")
                card._mark_val = _cell(row3, 1, "Mark Price")
                card._liq_val = _cell(row3, 2, "Liq. Price")

                # --- 버튼: Leverage / Close ---
                btn_row = tk.Frame(card, bg=DARK_BG)
                btn_row.pack(fill="x", padx=8, pady=(0, 8))
                for i in range(2):
                    btn_row.grid_columnconfigure(i, weight=1)
                btn_lev = tk.Label(btn_row, text="Leverage", font=("Arial", fs_small, "bold"),
                                    bg="#2b2f36", fg=FG, relief="raised", bd=1, cursor="hand2", pady=3)
                btn_lev.grid(row=0, column=0, sticky="ew", padx=(0, 3))
                btn_close = tk.Label(btn_row, text="Close", font=("Arial", fs_small, "bold"),
                                      bg="#3a3f47", fg=FG, relief="raised", bd=1, cursor="hand2", pady=3)
                btn_close.grid(row=0, column=1, sticky="ew", padx=(3, 0))
                btn_lev.bind("<ButtonRelease-1>", lambda e, tk_=t: self._show_leverage_info(tk_))
                btn_close.bind("<ButtonRelease-1>", lambda e, tk_=t: self.close_ticker(tk_))

                def _fill(e, tk_=t):
                    # 드래그(스크롤)였다면 티커 채우기로 처리하지 않음
                    if self._pos_drag.get("dragged"):
                        return
                    self.ticker_entry.delete(0, tk.END)
                    self.ticker_entry.insert(0, tk_)
                for wdg in (card, hdr, card._badge, card._tag_perp, card._tag_margin,
                            card._trend_light, card._entry_time, pnl_row, pnl_col, card._pnl, roi_col, card._roe, row2, row3):
                    wdg.bind("<ButtonPress-1>", self._pos_press, add="+")
                    wdg.bind("<B1-Motion>", self._pos_motion, add="+")
                    wdg.bind("<ButtonRelease-1>", _fill, add="+")
                self.pos_cards[t] = card
                card.pack(fill="x", padx=4, pady=4)

            self._cfg(card._badge, text=side_txt, bg=side_color)
            self._cfg(card._title, text=t)
            self._cfg(card._tag_margin, text=f"{margin_tag} {lev}x")
            if self._is_auto_pos(t, p):
                self._cfg(card._tag_src, text="자동", bg="#1f3b57", fg="#7fb8ff")
            elif self._auto_pos_read_error:
                self._cfg(card._tag_src, text="확인 불가", bg="#353535", fg="#eeeeee")
            else:
                self._cfg(card._tag_src, text="수동", bg="#3b2f1f", fg="#f0b90b")
            pred = self.predict_score(t, ptype, p.get('entry_score', 0))  # Predict Score(0~100)
            arrow = {"up": "▲", "down": "▼", "flat": "‒"}[pred['trend']]
            self._cfg(card._trend_light, text=f"P{pred['score']}{arrow}", fg=pred['tier_color'])
            warn_txt = "청산 주의" if warn_liquidation else ("PRED⚠" if pred['risk'] == 'HIGH' else "")
            self._cfg(card._warn, text=warn_txt)
            entry_time = str(p.get('entry_time') or '').replace('T', ' ', 1)[:19]
            self._cfg(card._entry_time, text=f"진입 {entry_time}" if entry_time else "")
            # [2026-07-26 추가] 바이낸스 미상장 코인(price_currency=='krw')은 포지션 탭에서
            # 손익을 원화로 보여준다 — 실제 정산(잔고 반영)은 청산 시점 환율로 서버가
            # 달러 환산해서 처리하고, 여기 표시는 어디까지나 "지금 원화로 얼마 벌었는지" 참고용.
            is_krw_pos = p.get('price_currency') == 'krw'
            pnl_krw = p.get('pnl_krw')
            if is_krw_pos and pnl_krw is not None:
                self._cfg(card._pnl, text=f"{format_price_adaptive(pnl_krw, '원')} (${pnl:+,.2f})", fg=pnl_color)
            else:
                self._cfg(card._pnl, text=f"{pnl:+,.2f}", fg=pnl_color)
            self._cfg(card._roe, text=f"{roe:+.2f}%", fg=pnl_color)
            self._cfg(card._size_val, text=f"{size:,.2f}")
            self._cfg(card._margin_val, text=f"{amt:,.2f}")
            risk_text = f"{risk:.1f}%" if isolated else ("계좌 기준" if current_margin_mode == 'cross' else "—")
            self._cfg(card._mratio_val, text=risk_text, fg=risk_color)
            fmt = lambda v: format_price_adaptive(v, "원" if is_krw_pos else "")
            self._cfg(card._entry_val, text=fmt(entry))
            self._cfg(card._mark_val, text=fmt(cur))
            liq_text = fmt(liq) if liq is not None else "—"
            if liq is not None and isfinite(cur) and cur > 0:
                distance_pct = max(0.0, (cur - liq if is_long else liq - cur) / cur * 100)
                liq_text += f" · 약 {distance_pct:.1f}% 남음"
            self._cfg(card._liq_val, text=liq_text, fg=risk_color)

        new_pos_order = [p['ticker'] for p in pos_list]
        now = time.time()
        order_changed = new_pos_order != self._last_pos_order
        due = (now - self._last_pos_reorder_time) >= self._pos_reorder_interval
        if order_changed and (due or not self._last_pos_order):
            prev = None
            for t in new_pos_order:
                w = self.pos_cards[t]
                if prev is None:
                    w.pack_configure(fill="x", padx=4, pady=4)
                else:
                    w.pack_configure(fill="x", padx=4, pady=4, after=prev)
                prev = w
            self._last_pos_order = new_pos_order
            self._last_pos_reorder_time = now

        self.pos_inner.update_idletasks()
        self.pos_canvas.configure(scrollregion=self.pos_canvas.bbox("all"))
        # 이제 포지션 화면이 전체를 차지하므로(코인 화면과 분리됨) 높이를 2개로 제한할
        # 필요가 없다 — pos_canvas 자체가 fill=both/expand=True라 알아서 채워지고,
        # 카드가 더 많으면 기존 드래그/휠 스크롤(_pos_press/_pos_motion)로 넘겨본다.

    def poll_files(self):
        snapshot_path = EXCHANGE_SNAPSHOTS.get(self.current_exchange, MARKET_SNAPSHOT)  # [2026-11-23] 바이낸스 탭
        # [2026-09-27 추가] proot(Ubuntu) --bind 경유로 안드로이드 공용저장소(FUSE)에
        # 접근하면 경로 변환이 한 겹 더 생겨서, 정상 상황에서도 os.path.getmtime()이
        # 순간적으로 실패/지연되는 경우가 관측됐다(직접 Termux에서 돌릴 땐 없던 증상).
        # 한 번 실패했다고 바로 mt=0 취급하지 않고 짧게 한 번 더 시도한다.
        mt = 0
        for _try in range(2):
            try:
                mt = os.path.getmtime(snapshot_path)
                break
            except Exception:
                if _try == 0:
                    time.sleep(0.05)
                    continue
                mt = 0
        if mt and mt != self._market_mtime:
            res = read_market_snapshot(snapshot_path)
            if res:
                rows, score_time, price_time = res
                self._market_mtime = mt
                self._render_table(rows)
        age = time.time() - mt if mt else 1e9
        ex_label = EXCHANGE_LABELS.get(self.current_exchange, self.current_exchange)  # [2026-11-23] 바이낸스 탭
        if age > STALE_SEC:
            # [2026-09-27 추가] 위 재시도에도 불구하고 뜬 일시적 지연(FUSE 홀딱)까지
            # 바로 "연결 끊김"으로 표시하면 몇 초에 한 번씩 깜빡이는 문제가 있었다.
            # 연속 2번(약 2초) 이상 확인돼야 진짜 끊김으로 표시 — 실제 서버 다운은
            # 어차피 계속 STALE 상태라 2초 늦게 뜨는 것 외엔 차이가 없다.
            self._stale_strike += 1
        else:
            self._stale_strike = 0
        if self._stale_strike >= 2:
            self.server_label.config(text=f"서버[{ex_label}]: 연결 끊김 (trading_server.py 실행 확인)", fg="red")
        else:
            regime_str = f" / 레짐 {current_regime}" if current_regime else ""
            self.server_label.config(text=f"서버[{ex_label}]: 정상 (기준봉 {current_interval}{regime_str} / 관심 {watch_current_min_score}·컷 {current_min_score}점 / 매집·분산 컷 {pp_current_min_score}점, {age:.0f}초 전 갱신)", fg="gray")
        # [2026-11-22] 자동진입은 보고 있는 탭과 상관없이 빗썸·업비트 둘 다 체크
        try:
            self._auto_entry_bg_check()
        except Exception as e:
            print(f"자동진입(다른 거래소) 확인 실패: {e}")
        try:
            self._render_status_panel()  # [2026-11-26] 상황 탭 — 보고 있는 거래소 스냅샷이 안 바뀌어도 2초마다 다른 거래소 반영
        except Exception as e:
            print(f"상황 탭 갱신 실패: {e}")
        acc = read_account_snapshot()
        if acc:
            self._account = acc
            if current_margin_mode != self._last_margin_mode_shown:
                self._highlight_margin_mode(current_margin_mode)
            if self._order_defaults_need_account:
                self._fill_order_defaults()
            self._update_account_labels()
            try:
                self._auto_close_check()
            except Exception as e:
                print(f"자동정리 확인 실패: {e}")
        else:
            self._cfg(self.liquidation_warning, text="")
        try:
            self._write_claude_view()
        except Exception as e:
            print(f"claude_view 저장 실패: {e}")
        self.root.after(1000, self.poll_files)

    def _update_account_labels(self):
        balance, ts, pos_list = self._account
        invested = sum(p['amount'] for p in pos_list)
        total_pnl = sum(p['pnl'] for p in pos_list)
        total = balance + invested + total_pnl
        self.cash_label.config(text=f"현금: ${balance:,.2f}")
        self._update_invested_pnl_labels(pos_list)  # [2026-11-25] 투입·수익은 포지션 탭 선택(전체/자동진입/사용자 진입) 기준
        self.total_label.config(text=f"총자산: ${total:,.2f}")
        warning = ""
        snapshot_time = self._entry_epoch(ts)
        if current_margin_mode == 'isolated' and snapshot_time is not None and -2 <= time.time() - snapshot_time <= 30:
            risk, ticker = max(((_isolated_margin_used_pct(p), p['ticker']) for p in pos_list), default=(0.0, ""))
            if risk >= LIQUIDATION_WARNING_PCT:
                warning = f"청산 주의 {ticker} {risk:.0f}%"
        self._cfg(self.liquidation_warning, text=warning)
        # 외부통장 잔액 + (지금까지 실생활로 빠져나간 돈) - (지금까지 넣은 돈) = 진짜 순수익(트레이딩 성과)
        net_profit = (total + bank_balance) + bank_total_spent - bank_total_deposit
        self.bank_label.config(
            text=f"외부통장: ${bank_balance:,.2f}  (순수익 {net_profit:+,.2f})",
            fg="green" if net_profit >= 0 else "red"
        )
        if fng_value is not None:
            fng_colors = {
                "Extreme Fear": "#8b0000", "Fear": "#f6465a", "Neutral": "#888888",
                "Greed": "#3ddc84", "Extreme Greed": "#0ecb81",
            }
            self.fng_label.config(text=f"공포탐욕지수: {fng_value} ({fng_class})",
                                   fg=fng_colors.get(fng_class, "gray"))
        self._render_pos_panel(pos_list)

    def _sort_key_fn(self):
        if self.current_exchange == 'bithumb' and current_interval == '1h':
            def net(row, side):
                value = row.get(f'{side}_net4')
                return value if value is not None and isfinite(value) else float('-inf')

            if self._sort_col is None:
                return lambda row: max(net(row, 'long'), net(row, 'short'))
            if self._sort_col in ('롱Score', '숏Score'):
                side = 'long' if self._sort_col == '롱Score' else 'short'
                return lambda row: net(row, side)
        if self._sort_col is None:
            return lambda x: x.get('long_score', 0) + x.get('short_score', 0)
        key_map = {
            "코인": lambda r: r['ticker'],
            "현재가": lambda r: r.get('price_usd') or 0,
            "RSI": lambda r: r['rsi'],
            "VolZ": lambda r: r['vol_z'],
            "BB%": lambda r: r['bb_percent'],
            "CVD(1h)": lambda r: r.get('cvd', 0),
            "롱Score": lambda r: r['long_score'],
            "숏Score": lambda r: r['short_score'],
            "선매집": lambda r: r.get('prepump_score', 0),
            "선분산": lambda r: r.get('preshort_score', 0),
            "Funding": lambda r: r.get('funding', 0),
            "24h Vol(M)": lambda r: r.get('vol_24h_m', 0),
            "ATR%(1h)": lambda r: r.get('atr_pct', 0),
            "OI%(1h)": lambda r: r.get('oi_change_pct', 0),
            "30m%": lambda r: r.get('chg_30m', 0),
            "L/S": lambda r: r.get('ls_ratio') or 0,
        }
        return key_map.get(self._sort_col, lambda r: 0)

    def _apply_search_filter(self, data_list):
        """검색창에 입력한 문자열로 티커를 필터링. 고정(pin)된 코인은 검색어와
        안 맞아도 항상 목록에 남는다 — 필터 때문에 안 보이면 안 되니까."""
        try:
            text = self.search_entry.get().strip().upper()
        except Exception:
            text = ""
        if not text:
            return data_list
        return [r for r in data_list
                if text in r['ticker'].upper() or r['ticker'] in self.pinned_tickers]

    def _apply_custom_filter(self, data_list):
        """[2026-08-05 추가] "필터" 버튼으로 등록한 필터식 — 하나라도 통과 못 하면
        그 코인 카드 자체를 목록에서 뺀다(조건식처럼 색칠만 하는 게 아니라 아예 숨김).
        여러 필터가 등록돼있으면 OR(하나라도 맞으면 통과). 활성화된 필터가 하나도
        없으면 그냥 전체를 반환(필터링 안 함). 검색창이랑 같은 이유로, 고정(pin)된
        코인은 필터에 안 걸려도 항상 남겨둔다."""
        enabled = [f_ for f_ in self.filter_conditions if f_.get("enabled", True)]
        if not enabled:
            return data_list
        out = []
        for r in data_list:
            if r['ticker'] in self.pinned_tickers:
                out.append(r)
                continue
            if any(evaluate_condition(f_["expr"], r) for f_ in enabled):
                out.append(r)
        return out

    def _on_search_change(self, event=None):
        # 입력할 때마다 마지막으로 받은 데이터로 즉시 다시 그린다 (다음 서버 갱신을 안 기다림)
        if self._last_render_data:
            self._render_table(self._last_render_data)

    def _clear_search(self, event=None):
        self.search_entry.delete(0, tk.END)
        self._on_search_change()

    def _apply_sort(self, data_list):
        pinned = [r for r in data_list if r['ticker'] in self.pinned_tickers]
        non_pinned = [r for r in data_list if r['ticker'] not in self.pinned_tickers]
        cut = current_min_score
        pp_cut = pp_current_min_score
        colored = [r for r in non_pinned if r['long_score'] >= cut or r['short_score'] >= cut
                   or r.get('prepump_score', 0) >= pp_cut or r.get('preshort_score', 0) >= pp_cut]
        if self.current_exchange == 'bithumb' and current_interval == '1h':
            colored = [r for r in non_pinned if r.get('verdict') in ('LONG', 'SHORT')
                       or max(r.get('prepump_score', 0), r.get('preshort_score', 0)) >= pp_cut]
        colored_tickers = {r['ticker'] for r in colored}
        plain = [r for r in non_pinned if r['ticker'] not in colored_tickers]
        keyfn = self._sort_key_fn()
        reverse = True if self._sort_col is None else (not self._sort_reverse[self._sort_col])
        return (sorted(pinned, key=keyfn, reverse=reverse)
                + sorted(colored, key=keyfn, reverse=reverse)
                + sorted(plain, key=keyfn, reverse=reverse))

    def _cfg(self, widget, **kwargs):
        """값이 실제로 바뀐 속성만 config 호출 → 불필요한 재도색(깜빡임) 방지."""
        cache = getattr(widget, '_cfg_cache', None)
        if cache is None:
            cache = {}
            widget._cfg_cache = cache
        changed = {k: v for k, v in kwargs.items() if cache.get(k) != v}
        if changed:
            widget.config(**changed)
            cache.update(changed)

    def _maybe_send_custom_condition_alert(self, cond, ticker, row):
        """조건식 알림 — 같은 조건+티커는 300초 쿨다운(서버 알림 스팸방지 로직과 동일 관례).
        클라이언트가 직접 디스코드로 보낸다(서버 안 거침, DISCORD_WEBHOOK.txt 재사용)."""
        if not DISCORD_WEBHOOK_URL_CLIENT:
            return
        key = (cond["id"], ticker)
        now = time.time()
        last = self._custom_alert_cooldown.get(key, 0)
        if now - last < 300:
            return
        self._custom_alert_cooldown[key] = now

        def _fire():
            try:
                sent_at = time.strftime('%Y-%m-%d %H:%M:%S')
                content = (f"🔔 **커스텀 조건식** [{self.current_exchange}] **{ticker}**\n"
                           f"`{cond['expr']}`\n"
                           f"RSI {row.get('rsi')} BB% {row.get('bb_percent')} VolZ {row.get('vol_z')} "
                           f"롱{row.get('long_score')} 숏{row.get('short_score')}\n🕐 {sent_at}")
                requests.post(DISCORD_WEBHOOK_URL_CLIENT, json={"content": content}, timeout=8)
            except Exception as e:
                print(f"커스텀 조건식 알림 전송 실패: {e}")

        threading.Thread(target=_fire, daemon=True).start()

    def _load_signal_since(self):
        try:
            with open(SIGNAL_SINCE_FILE, 'r', encoding='utf-8') as f:
                raw = json.load(f)
            now = time.time()
            out = {}
            for k, v in raw.items():
                if now - float(v.get('seen', 0)) <= 600:
                    ex, tk = k.split('|', 1)
                    out[(ex, tk)] = v
            return out
        except Exception:
            return {}

    def _save_signal_since(self):
        try:
            data = {f"{k[0]}|{k[1]}": v for k, v in self._signal_since.items()}
            tmp = SIGNAL_SINCE_FILE + ".tmp"
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp, SIGNAL_SINCE_FILE)
        except Exception:
            pass

    def _signal_since_text(self, ticker, border_color):
        """롱/숏 진입 테두리가 켜진 시작 시각을 'mm-dd hh:mm'으로 돌려준다(없으면 '')."""
        key = (self.current_exchange, ticker)
        direction = 'L' if border_color == "#2fa84f" else ('S' if border_color == "#e04040" else None)
        now = time.time()
        cur = self._signal_since.get(key)
        if direction is None:
            if cur is not None:
                del self._signal_since[key]
                self._signal_since_dirty = True
            return ""
        if cur is None or cur.get('dir') != direction:
            cur = {'dir': direction, 'since': now, 'seen': now}
            self._signal_since[key] = cur
            self._signal_since_dirty = True
        else:
            if now - cur.get('seen', now) > 60:
                self._signal_since_dirty = True
            cur['seen'] = now
        return time.strftime("%m-%d %H:%M", time.localtime(cur["since"]))

    def _render_table(self, data_list):
        try:
            self._last_render_data = data_list
            try:
                self._auto_entry_check(data_list)
            except Exception as e:
                print(f"자동진입 확인 실패: {e}")
            try:
                self._render_rank_panel(data_list)
            except Exception as e:
                print(f"순위 탭 갱신 실패: {e}")
            try:
                self._render_status_panel()  # [2026-11-26] 상황 탭(보고 있을 때만, 2초 간격)
            except Exception as e:
                print(f"상황 탭 갱신 실패: {e}")
            self._update_score_history(data_list)
            yview_top = self.card_canvas.yview()[0]
            data_list = self._apply_search_filter(data_list)
            data_list = self._apply_custom_filter(data_list)
            data_list = self._apply_sort(data_list)
            seen = set()
            new_order = []
            for row in data_list:
                ticker = row['ticker']
                seen.add(ticker)
                new_order.append(ticker)
                self._latest_rows[ticker] = row  # [2026-10-05 추가] 정보 모달에서 재사용
                price = row['price']
                price_usd = row.get('price_usd')

                krw_str = (f"${price:,.4f}" if price < 1 else f"${price:,.2f}") if self.current_exchange == 'binance' else format_price_adaptive(price, "원")  # [2026-11-23] 바이낸스 탭
                if price_usd is not None and price_usd > 0:
                    usd_str = f"USD {price_usd:,.4f}" if price_usd < 1 else f"USD {price_usd:,.2f}"
                else:
                    usd_str = "N/A"
                chg24h = row.get('chg_24h', 0)
                chg24h_str = f"{chg24h:+.2f}%"

                cvd_val = row.get('cvd', 0)
                cvd_str = f"{cvd_val:+,.0f}" if abs(cvd_val) >= 100 else f"{cvd_val:+.2f}"
                ls, ss = row['long_score'], row['short_score']
                pp, ps = row.get('prepump_score', 0), row.get('preshort_score', 0)
                cut = current_min_score
                wcut = watch_current_min_score
                pp_cut = pp_current_min_score
                # [2026-08-06 변경] 조건식 색칠(배경)이랑 롱/숏/매집/분산 신호(테두리)를
                # 동시에 표시하도록 분리했다 — 예전엔 점수신호 있으면 배경을 그걸로 덮어써서
                # 조건식 매칭이 안 보였는데, 이제 점수신호는 굵은 색 테두리로, 조건식은
                # 배경색으로 각각 따로 표시되니 둘 다 한눈에 보인다.
                use_net = self.current_exchange == 'bithumb' and current_interval == '1h'
                if use_net:
                    border_color = {'LONG': '#2fa84f', 'SHORT': '#e04040'}.get(row.get('verdict'))
                    if border_color is None and max(pp, ps) >= pp_cut:
                        border_color = '#3a7fd0' if pp >= ps else '#9a4fd0'
                elif ls >= cut and ls >= ss:
                    border_color = "#2fa84f"   # 초록(진하게) — 롱 진입
                elif ss >= cut:
                    border_color = "#e04040"   # 빨강 — 숏 진입
                elif pp >= pp_cut and pp >= ps:
                    border_color = "#3a7fd0"   # 파랑 — 매집(prepump) 대기
                elif ps >= pp_cut:
                    border_color = "#9a4fd0"   # 보라 — 분산(preshort) 대기
                elif ls >= wcut or ss >= wcut:
                    border_color = "#c9a800"   # 진노랑 — 관심
                else:
                    border_color = None
                bg = "white"
                for cond in self.custom_conditions:
                    if not cond.get("enabled", True):
                        continue
                    if LONG_COND_COLOR_OFF and _is_long_color(cond.get("color", "")):
                        continue  # [2026-11-24] 롱 조건식 1년 48h 승률 60% 미달 → 색칠 안 함
                    if evaluate_condition(cond["expr"], row):
                        bg = cond["color"]
                        break
                        # [2026-10-05 추가] 조건식(배경)과 점수/신호(테두리)가 서로 반대방향을 가리키는
                # 충돌 뱃지. 두 그룹으로 나뉨:
                #  1) 롱숏 점수 충돌(검증됨, 325,107행 실측 n=168) — 4~12h엔 조건식(단기
                #     모멘텀)쪽이 맞고(승률65~67%), 24h 넘어가면 점수(장기 평균회귀)쪽이
                #     맞음(승률상승 20.8%/17.9%). 반대조합(빨강배경+초록테두리)은 실측
                #     표본 0건이라 대칭 가정.
                #  2) 매집/분산 충돌 — 분산(보라)+롱조건식(초록)은 n=38 실측 결과 12h/24h
                #     승률(상승) 0.0%로 확정적 반전신호. 반대조합(매집+숏조건식)은 실측
                #     표본 0건(이 조건식 export본 기준으로는 이 조합 자체가 안 나옴)이라
                #     대칭 가정으로만 적용 — "미검증" 명시.
                # bg 색상이 커스텀 조건식 내보내기 관례(롱:#2eaa4a계열 초록, 숏:#d13a3a계열
                # 빨강)를 따른다는 전제로 RGB 우세채널만 보고 롱/숏 조건식 매칭을 판별한다.
                conflict_badge = None
                # [2026-11-24] 관찰용 롱 조건 — 진입 신호 아님(판정·자동진입과 무관), 표시만
                obs_badge = None
                if self.current_exchange == 'binance':
                    observations = []
                    if evaluate_condition(BINANCE_OBSERVE_LONG, row):
                        observations.append("관찰 롱 · 과매도 후 반등")
                    if evaluate_condition(BINANCE_OBSERVE_SHORT, row):
                        observations.append("관찰 숏 · 과열 후 꺾임")
                    if observations:
                        obs_badge = " / ".join(observations)
                        if bg == "white":
                            bg = OBSERVE_LONG_COLOR
                elif OBSERVE_LONG_ON and evaluate_condition(OBSERVE_LONG_EXPR, row):
                    obs_badge = "👀 관찰 롱: 펀딩 음수+과매도+BTC 상승 (1년 48h 60%·검증 중, 진입 신호 아님)"
                    if bg == "white":
                        bg = OBSERVE_LONG_COLOR
                if bg != "white" and bg != OBSERVE_LONG_COLOR:
                    try:
                        r = int(bg[1:3], 16); g = int(bg[3:5], 16); b = int(bg[5:7], 16)
                        cond_dir = 'long' if (g > r and g > b) else ('short' if (r > g and r > b) else None)
                    except Exception:
                        cond_dir = None
                    if cond_dir == 'long' and border_color == "#e04040":
                        conflict_badge = "⚠충돌: 단기(4~12h) 롱 / 24h+ 숏전환 권장"
                    elif cond_dir == 'short' and border_color == "#2fa84f":
                        conflict_badge = "⚠충돌: 단기(4~12h) 숏 / 24h+ 롱전환 권장(미검증·대칭추정)"
                    elif cond_dir == 'long' and border_color == "#9a4fd0":
                        conflict_badge = "⚠충돌: 분산신호+롱조건식 — 검증됨, 12h/24h 거의 전부 하락(n=38)"
                    elif cond_dir == 'short' and border_color == "#3a7fd0":
                        conflict_badge = "⚠충돌: 매집신호+숏조건식(미검증·대칭추정)"
                # [2026-10-11 추가] 3일 등락(recent_pct) 평균회귀 뱃지. 9/26~10/11 수집 데이터를
                # 시간순 반반으로 나눠 검증했을 때 양쪽 다 재현된 구간만 표시한다(24h 시장대비 초과수익):
                #   3일 +15% 이상 → 전반 -7.5% / 후반 -8.5% (단, 5~9개 종목 집중 — 표본 주의)
                #   3일 +10% 이상 → 전반 -3.7% / 후반 -3.1% (상위 급등 6종목 빼도 방향 유지)
                # 반대쪽(3일 -10% 이하 반등)은 상위 종목을 빼면 효과가 사라져서 표시하지 않는다.
                # [같은날 수정] 10/8 이후 홀드아웃에선 독립 에피소드 8건 기준 재현이 안 됐고, 24h 안에
                # +7% 더 오른 경우도 17%라(10배면 청산) '검증' 표현을 빼고 경향+스퀴즈 주의로 낮췄다.
                mr_badge = None
                rp = row.get('recent_pct')
                if rp is not None:
                    if rp >= 15:
                        mr_badge = f"📉 3일 {rp:+.1f}% 과열 — 되돌림 경향(최근 미재현·스퀴즈 주의)"
                    elif rp >= 10:
                        mr_badge = f"📉 3일 {rp:+.1f}% 급등 — 되돌림 경향(최근 미재현)"
                    if mr_badge and border_color == "#2fa84f":
                        mr_badge += " · 롱 추격 주의"
                if mr_badge:
                    conflict_badge = f"{conflict_badge}\n{mr_badge}" if conflict_badge else mr_badge
                # [2026-10-11 추가] 청산위험 뱃지. 9/19~10/11 데이터에서 점수 통과 후 6h 내 청산선까지 간
                # 진입 분석 결과(서버 calc_liq_risk 주석 참고): 숏은 ATR>=2% / EMA20보다 4%+ 위 /
                # 선물 미상장일 때 15x 청산률이 19~40%로 뛰고, 롱 청산은 거의 전부 선물 미상장 코인이었다.
                liq_risk = row.get('liq_risk') or ''
                max_lev = row.get('max_lev')
                liq_badge = None
                if liq_risk:
                    names = {"ATR": f"ATR {row.get('atr_pct', 0):.1f}%", "EMA": "EMA20 4%+ 위", "NOFUT": "선물 미상장"}
                    parts = [names[k] for k in liq_risk.split("|") if k in names]
                    lev_txt = f" · 권장 ≤{max_lev}x" if max_lev else ""
                    if border_color in ("#e04040", "#9a4fd0") and parts:
                        liq_badge = f"🔥숏 청산위험: {', '.join(parts)}{lev_txt}"
                    elif border_color in ("#2fa84f", "#3a7fd0") and "NOFUT" in liq_risk:
                        liq_badge = f"🔥선물 미상장 코인 — 급변동 청산위험{lev_txt}"
                if liq_badge:
                    conflict_badge = f"{conflict_badge}\n{liq_badge}" if conflict_badge else liq_badge
                # [2026-10-11 추가] 단일 판정(서버 calc_verdict). 롱/숏이 동시에 뜨던 문제를 막으려고
                # 진입 테두리(초록/빨강)는 판정이 난 경우에만 쓴다. 점수만 넘고 판정이 안 난 롱/숏
                # 신호는 '관심'(노랑)으로 낮추고, 매집/분산 단독(판정 없음)은 기존 색을 유지하되
                # 진입 근거가 아니라는 뜻으로 '대기' 문구를 붙인다. 서버가 구버전이라 verdict 칸이
                # 없으면(None) 예전 표시를 그대로 쓴다.
                if not use_net and not getattr(self, 'prob_filter_on', True) and row.get('verdict_raw') is not None:
                    row = dict(row, verdict=row['verdict_raw'], verdict_reason=row.get('verdict_reason_raw', ''))
                verdict = row.get('verdict')
                if 'verdict' in row and row.get('verdict') is not None and verdict_supported_flag[0]:
                    if verdict == "LONG":
                        border_color = "#2fa84f"
                        v_badge = f"판정 롱 ({row.get('verdict_reason', '')})"
                    elif verdict == "SHORT":
                        border_color = "#e04040"
                        v_badge = f"판정 숏 ({row.get('verdict_reason', '')})"
                    else:
                        v_badge = None
                        if border_color in ("#2fa84f", "#e04040"):
                            v_badge = (f"⏸ 대기: {row.get('verdict_reason')}" if row.get('verdict_reason')
                                       else "⏸ 대기: 점수는 넘었지만 반대 신호/확인 조건 부족")
                            border_color = "#c9a800"
                        elif border_color in ("#3a7fd0", "#9a4fd0"):
                            v_badge = "⏸ 대기: 매집/분산 단독은 진입 근거 아님(조건식 확인 필요)"
                    # 판정이 롱/숏 충돌을 이미 정리했으니 예전 '단기 롱/숏 충돌' 문구는 뺀다(혼란 방지)
                    if conflict_badge:
                        conflict_badge = "\n".join(x for x in conflict_badge.split("\n") if not x.startswith("⚠충돌: 단기")) or None
                    if v_badge:
                        conflict_badge = f"{v_badge}\n{conflict_badge}" if conflict_badge else v_badge
                if obs_badge:
                    conflict_badge = f"{conflict_badge}\n{obs_badge}" if conflict_badge else obs_badge
                risk_warnings = entry_risk_warnings(row, DEFAULT_LEVERAGE)
                if risk_warnings:
                    warning = f"⚠ 주문 주의 · 기본 {DEFAULT_LEVERAGE}배 기준 · " + " / ".join(risk_warnings)
                    conflict_badge = f"{warning}\n{conflict_badge}" if conflict_badge else warning
                    border_color = "#c9a800"
                    bg = "#fff0c2"
                display_ticker = f"[{ticker}]" if ticker in self.pinned_tickers else ticker
                if self.current_exchange == 'bithumb' and current_interval == '1h':
                    scores = f"예상 순수익 4h 롱 {_net4_text(row.get('long_net4'))} 숏 {_net4_text(row.get('short_net4'))}"
                else:
                    scores = f"후보 점수 롱{ls} 숏{ss}"
                line1 = f"{display_ticker}  {chg24h_str} ({krw_str})  {usd_str}  {scores} 매집{pp} 분산{ps}"
                since_txt = self._signal_since_text(ticker, border_color)
                if since_txt:
                    line1 += f"   {'롱' if border_color == '#2fa84f' else '숏'} {since_txt}~"
                lsr = row.get('ls_ratio')
                ls_str = f"{lsr:.2f}" if lsr is not None else "N/A"
                line2 = (f"RSI {row['rsi']}({row['rsi_delta']:+}) BB {row['bb_percent']:.0f}% "
                         f"VolZ {row.get('vol_z', 0):+.1f} "
                         f"CVD {cvd_str} 30m {row.get('chg_30m', 0):+.2f}% "
                         f"ATR {row.get('atr_pct', 0):.2f}% OI {row.get('oi_change_pct', 0):+.2f}% "
                         f"L/S {ls_str} Fund {row.get('funding', 0):+.3f}% Vol {row.get('vol_24h_m', 0):,}M"
                         + (f" 3일 {row['recent_pct']:+.1f}%" if row.get('recent_pct') is not None else "")
                         + (f" 권장≤{row['max_lev']}x" if row.get('max_lev') else "")
                         + (f" 확률 {row['p_up']:.2f}" if row.get('p_up') is not None else ""))
                card = self.card_widgets.get(ticker)
                is_new = card is None
                if is_new:
                    card = tk.Frame(self.card_inner, bd=1, relief="solid")
                    # [2026-10-05 추가] 카드 측면 "정보" 버튼 — 누르면 차트+코인정보 모달.
                    # 드래그/탭(핀고정) 바인딩은 text_frame 쪽에만 걸고 버튼은 별도로 둬서
                    # 버튼 클릭이 카드 탭(티커입력)이나 더블탭(핀고정)으로 새지 않게 한다.
                    info_btn = tk.Label(card, text="정보", font=("Arial", max(self.ui_font_base - 1, 8), "bold"),
                                         bg="#2b2f36", fg="white", cursor="hand2", relief="raised", bd=1,
                                         padx=6, width=3)
                    info_btn.pack(side="right", fill="y", padx=(2, 4), pady=2)
                    info_btn.bind("<ButtonRelease-1>", lambda e, t=ticker: self.show_chart_popup(t))
                    text_frame = tk.Frame(card)
                    text_frame.pack(side="left", fill="both", expand=True)
                    lbl1 = tk.Label(text_frame, font=("Arial", self.ui_font_base, "bold"), anchor="w",
                                    justify="left", wraplength=self.card_wraplength)
                    lbl2 = tk.Label(text_frame, font=("Arial", max(round((self.ui_font_base - 1) * 1.5), 4)), anchor="w",
                                    justify="left", fg="#444444", wraplength=self.card_wraplength)
                    # [2026-10-05 추가] 조건식↔점수 충돌 뱃지용 3번째 줄. 평소엔 숨김(pack 안 함).
                    lbl3 = tk.Label(text_frame, font=("Arial", self.ui_font_base, "bold"), anchor="w",
                                     justify="left", fg="#b35c00", wraplength=self.card_wraplength)
                    lbl1.pack(fill="x", padx=4, pady=(2, 0))
                    lbl2.pack(fill="x", padx=4, pady=(0, 2))
                    card._text_frame = text_frame
                    card._info_btn = info_btn
                    card._lbl1 = lbl1
                    card._lbl2 = lbl2
                    card._lbl3 = lbl3
                    for wd in (card, text_frame, lbl1, lbl2, lbl3):
                        wd.bind("<ButtonPress-1>", lambda e, t=ticker: self._card_press(e, t), add="+")
                        wd.bind("<B1-Motion>", self._card_motion, add="+")
                        wd.bind("<ButtonRelease-1>", lambda e, t=ticker: self._card_release(e, t), add="+")
                    self.card_widgets[ticker] = card
                # [2026-10-14] 조건식 색이 진하면(빨강 등) 회색/주황 글자가 안 보여서, 배경 밝기에 따라 글자색 전환
                fg1, fg2, fg3 = self._card_text_colors(bg)
                self._cfg(card._lbl1, text=line1, bg=bg, fg=fg1)
                self._cfg(card._lbl2, text=line2, bg=bg, fg=fg2)
                self._cfg(card._text_frame, bg=bg)
                if conflict_badge:
                    self._cfg(card._lbl3, text=conflict_badge, bg=bg, fg=fg3)
                    if not card._lbl3.winfo_ismapped():
                        card._lbl3.pack(fill="x", padx=4, pady=(0, 2), after=card._lbl2)
                else:
                    if card._lbl3.winfo_ismapped():
                        card._lbl3.pack_forget()
                self._cfg(card, bg=bg)
                if border_color:
                    self._cfg(card, highlightbackground=border_color, highlightcolor=border_color,
                              highlightthickness=6, bd=0)
                else:
                    self._cfg(card, highlightthickness=0, bd=1, relief="solid")
                if is_new:
                    card.pack(fill="x", padx=2, pady=1)

            for ticker in list(self.card_widgets.keys()):
                if ticker not in seen:
                    self.card_widgets[ticker].destroy()
                    del self.card_widgets[ticker]

            if self._signal_since_dirty:
                self._save_signal_since()
                self._signal_since_dirty = False

            # 순서 재배치는 실제로 순서가 바뀌었고, 마지막 재배치 후 일정 시간(또는 정렬버튼 클릭)이
            # 지났을 때만 수행한다. pack_forget()으로 전부 뗐다 다시 붙이면 그 순간 리스트가
            # 통째로 사라졌다 다시 그려져서 눈에 띄게 번쩍인다 — 대신 pack_configure(after=...)로
            # 카드를 하나씩 '제자리로 슬쩍 이동'만 시키면 화면이 끊기지 않는다.
            now = time.time()
            order_changed = new_order != self._last_table_order
            due = (now - self._last_reorder_time) >= self._reorder_interval
            if order_changed and (self._force_resort or due or not self._last_table_order):
                prev = None
                for ticker in new_order:
                    w = self.card_widgets[ticker]
                    if prev is None:
                        w.pack_configure(fill="x", padx=2, pady=1)
                    else:
                        w.pack_configure(fill="x", padx=2, pady=1, after=prev)
                    prev = w
                self._last_table_order = new_order
                self._last_reorder_time = now
                self._force_resort = False

            self.card_inner.update_idletasks()
            self.card_canvas.configure(scrollregion=self.card_canvas.bbox("all"))
            self.card_canvas.yview_moveto(yview_top)
        except Exception as e:
            print(f"렌더링 오류: {e}")

    def set_sort(self, col):
        if col is None:
            self._sort_col = None
        else:
            if self._sort_col == col:
                self._sort_reverse[col] = not self._sort_reverse[col]
            self._sort_col = col
        for key, btn in self._sort_btn_widgets.items():
            base_label = self._sort_btn_labels[key]
            if key == self._sort_col:
                arrow = "" if key is None else (" ▲" if self._sort_reverse.get(key, False) else " ▼")
                btn.config(text=base_label + arrow, bg="#4a90d9", fg="white")
            else:
                btn.config(text=base_label, bg="#eeeeee", fg="black")
        self._force_resort = True
        if self._last_render_data:
            self._render_table(self._last_render_data)

    def _card_press(self, event, ticker):
        self._card_drag_state["y"] = event.y_root
        self._card_drag_state["dragged"] = False
        self._card_drag_state["view_top"] = self.card_canvas.yview()[0]

    def _card_motion(self, event):
        dy = event.y_root - self._card_drag_state["y"]
        if abs(dy) > 12:  # 터치스크린은 탭할 때도 손가락이 몇 px씩 흔들려서 4px는 너무 예민했음
            self._card_drag_state["dragged"] = True
        h = max(self.card_canvas.winfo_height(), 1)
        ylo, yhi = self.card_canvas.yview()
        yspan = max(yhi - ylo, 0.0001)
        new_y = self._card_drag_state["view_top"] - (dy / h) * yspan
        self.card_canvas.yview_moveto(max(0.0, min(1.0, new_y)))

    def _card_release(self, event, ticker):
        if self._card_drag_state["dragged"]:
            return
        now = time.time() * 1000
        if self._tap_state["last_ticker"] == ticker and (now - self._tap_state["last_time"]) < self.DOUBLE_TAP_MS:
            self.toggle_pin(ticker)
            self._tap_state["last_time"] = 0
            self._tap_state["last_ticker"] = None
        else:
            self._tap_state["last_time"] = now
            self._tap_state["last_ticker"] = ticker
            self.ticker_entry.delete(0, tk.END)
            self.ticker_entry.insert(0, ticker)

    def toggle_pin(self, ticker):
        if ticker in self.pinned_tickers:
            self.pinned_tickers.discard(ticker)
        else:
            self.pinned_tickers.add(ticker)
        if self._last_render_data:
            self._render_table(self._last_render_data)

    def _send_and_wait(self, action, ticker='', amount=0, leverage=0, position_type='', label='', exchange=None, entry_price=0):
        try:
            cmd_id = send_command(action, ticker, amount, leverage, position_type,
                                   exchange=exchange or self.current_exchange, entry_price=entry_price)
        except Exception as e:
            messagebox.showerror("오류", f"명령 전송 실패: {e}")
            return
        self._wait_result(cmd_id, label or action, tries=16)

    def _wait_result(self, cmd_id, label, tries):
        res = find_result(cmd_id)
        if res:
            status, msg = res
            if status == 'ok':
                messagebox.showinfo(f"{label} 완료", msg)
            else:
                messagebox.showwarning(f"{label} 실패", msg)
            return
        if tries <= 0:
            messagebox.showwarning("응답 없음", "서버 응답이 없습니다.\ntrading_server.py 실행 여부를 확인하세요.")
            return
        self.root.after(500, lambda: self._wait_result(cmd_id, label, tries - 1))

    def _send_and_wait_callback(self, action, on_success, ticker='', amount=0, leverage=0,
                                 position_type='', label='', tries=16, exchange=None, entry_price=0):
        """_send_and_wait과 달리 성공 시 팝업 대신 on_success(msg) 콜백을 호출한다
        (차트 팝업처럼, 응답 메시지 안의 데이터를 더 써먹어야 할 때 씀)."""
        try:
            cmd_id = send_command(action, ticker, amount, leverage, position_type,
                                   exchange=exchange or self.current_exchange, entry_price=entry_price)
        except Exception as e:
            messagebox.showerror("오류", f"명령 전송 실패: {e}")
            return
        self._wait_result_callback(cmd_id, label or action, tries=tries, on_success=on_success)

    def _wait_result_callback(self, cmd_id, label, tries, on_success):
        res = find_result(cmd_id)
        if res:
            status, msg = res
            if status == 'ok':
                on_success(msg)
            else:
                messagebox.showwarning(f"{label} 실패", msg)
            return
        if tries <= 0:
            messagebox.showwarning("응답 없음", "서버 응답이 없습니다.\ntrading_server.py 실행 여부를 확인하세요.")
            return
        self.root.after(500, lambda: self._wait_result_callback(cmd_id, label, tries - 1, on_success))

    def _build_info_text(self, ticker):
        """[2026-10-05 추가] 코인정보 카드의 "정보" 버튼 → 차트 모달 하단에 들어가는
        텍스트 패널. 메인 카드 렌더링 때 캐싱해둔 _latest_rows[ticker]를 섹션별로
        정리해서 보여준다(모달이 뜰 때 서버에 새로 요청하지 않고 마지막 스냅샷 재사용)."""
        row = self._latest_rows.get(ticker)
        if not row:
            return "(최신 데이터 없음 — 코인 목록이 갱신된 후 다시 열어보세요)"
        ls, ss = row.get('long_score', 0), row.get('short_score', 0)
        pp, ps = row.get('prepump_score', 0), row.get('preshort_score', 0)
        price = row.get('price', 0)
        price_usd = row.get('price_usd')
        krw_str = (f"${price:,.4f}" if price < 1 else f"${price:,.2f}") if self.current_exchange == 'binance' else format_price_adaptive(price, "원")  # [2026-11-23] 바이낸스 탭
        usd_str = (f"USD {price_usd:,.4f}" if price_usd < 1 else f"USD {price_usd:,.2f}") if price_usd else "N/A"
        cvd_val = row.get('cvd', 0)
        cvd_str = f"{cvd_val:+,.0f}" if abs(cvd_val) >= 100 else f"{cvd_val:+.2f}"
        lsr = row.get('ls_ratio')
        ls_str = f"{lsr:.2f}" if lsr is not None else "N/A"
        scores = f"[점수]  롱 {ls}   숏 {ss}   매집 {pp}   분산 {ps}"
        if self.current_exchange == 'bithumb' and row.get('interval') == '1h':
            scores = (f"[4h 예상 순수익] 롱 {_net4_text(row.get('long_net4'))}  "
                      f"숏 {_net4_text(row.get('short_net4'))}  매집 {pp}  분산 {ps}")
        lines = [
            f"[가격]  {krw_str}  ({usd_str})   24h {row.get('chg_24h', 0):+.2f}%   30m {row.get('chg_30m', 0):+.2f}%",
            scores,
            f"[가격위치] RSI {row.get('rsi')}({row.get('rsi_delta', 0):+})   BB% {row.get('bb_percent', 0):.0f}%",
            f"[수급]  VolZ {row.get('vol_z', 0):+.1f}   CVD {cvd_str}   OI {row.get('oi_change_pct', 0):+.2f}%   "
            f"L/S {ls_str}   Fund {row.get('funding', 0):+.3f}%",
            f"[변동성] ATR {row.get('atr_pct', 0):.2f}%   거래량 {row.get('vol_24h_m', 0):,}M",
        ]
        return "\n".join(lines)

    def show_chart_popup(self, ticker, interval="1h"):
        """포지션 카드의 티커 이름을 클릭하면 캔들차트 팝업을 띄운다."""
        def on_success(msg):
            path = msg.split(": ", 1)[1].strip() if ": " in msg else None
            if not path or not os.path.exists(path):
                messagebox.showerror("오류", f"차트 파일을 못 찾음: {msg}")
                return
            self._render_chart_window(ticker, path, interval)
        # 캔들 조회는 빗썸 API를 실제로 호출해야 해서(재시도 포함 최대 20초 넘게 걸릴 수 있음)
        # 다른 즉시 처리되는 명령들보다 훨씬 오래 기다려줘야 한다(60회×0.5초 = 30초).
        # position_type 필드를 시간봉 문자열 전달용으로 재사용 (get_candles 전용 관례)
        self._send_and_wait_callback('get_candles', on_success, ticker=ticker, position_type=interval,
                                      label=f"{ticker} {interval} 차트 조회", tries=60)

    def _render_chart_window(self, ticker, csv_path, interval):
        """서버가 내려준 캔들+지표 CSV를 읽어서 Tkinter Canvas로 직접 그린다
        (matplotlib 없이 — 클라이언트를 계속 무의존성으로 유지하려는 목적).
        가격 패널(캔들+EMA20/60/120+볼린저밴드) + RSI 패널 + RSI Delta 패널, 3단 구성.
        상단 버튼으로 시간봉을 바꾸면 서버에 다시 요청해서 같은 창에 새로 그린다."""
        rows = []
        try:
            with open(csv_path, 'r', newline='', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    def gf(key):
                        v = row.get(key, '')
                        try:
                            return float(v)
                        except (TypeError, ValueError):
                            return None
                    o, h, l, c = gf('open'), gf('high'), gf('low'), gf('close')
                    if None in (o, h, l, c):
                        continue
                    rows.append({
                        'open': o, 'high': h, 'low': l, 'close': c,
                        'rsi': gf('RSI'), 'rsi_delta': gf('RSI_Delta'),
                        'ema20': gf('EMA20'), 'ema60': gf('EMA60'), 'ema120': gf('EMA120'),
                        'bb_upper': gf('BB_UPPER'), 'bb_mid': gf('BB_MID'), 'bb_lower': gf('BB_LOWER'),
                        'timestamp': row.get('timestamp', ''),
                        'krw_per_usd': gf('krw_per_usd'),
                    })
        except Exception as e:
            messagebox.showerror("오류", f"차트 파일을 못 읽음: {e}")
            return
        if not rows:
            messagebox.showerror("오류", "차트 데이터가 비어있습니다")
            return

        # 기존에 이 티커로 열려있던 차트 창이 있으면 재사용(시간봉 전환용), 없으면 새로 생성
        win = getattr(self, '_chart_windows', {}).get(ticker)
        if not (win and win.winfo_exists()):
            win = tk.Toplevel(self.root)
            if not hasattr(self, '_chart_windows'):
                self._chart_windows = {}
            self._chart_windows[ticker] = win
            win.geometry("900x640")
            win.configure(bg="#111111")

            top = tk.Frame(win, bg="#111111")
            top.pack(fill="x")
            title_label = tk.Label(top, font=("Arial", 11, "bold"), bg="#111111", fg="white")
            title_label.pack(side="left", padx=8, pady=6)
            win._title_label = title_label

            tf_bar = tk.Frame(top, bg="#111111")
            tf_bar.pack(side="right", padx=8)
            win._tf_buttons = {}
            for iv in CHART_INTERVALS:
                b = tk.Label(tf_bar, text=iv, font=("Arial", 9, "bold"), padx=8, pady=2,
                             cursor="hand2", relief="raised", bd=1)
                b.pack(side="left", padx=2)
                b.bind("<ButtonRelease-1>", lambda e, iv_=iv: self.show_chart_popup(ticker, iv_))
                win._tf_buttons[iv] = b

            price_canvas = tk.Canvas(win, bg="#111111", highlightthickness=0, height=340)
            price_canvas.pack(fill="both", expand=True, padx=4)
            rsi_canvas = tk.Canvas(win, bg="#111111", highlightthickness=0, height=110)
            rsi_canvas.pack(fill="x", padx=4, pady=(4, 0))
            rd_canvas = tk.Canvas(win, bg="#111111", highlightthickness=0, height=90)
            rd_canvas.pack(fill="x", padx=4, pady=(4, 4))
            win._price_canvas, win._rsi_canvas, win._rd_canvas = price_canvas, rsi_canvas, rd_canvas
            # [2026-10-05 추가] 차트 아래 코인정보 텍스트 정리 패널(카드 측면 "정보" 버튼으로 진입).
            info_frame = tk.Frame(win, bg="#1a1d21", bd=1, relief="solid")
            info_frame.pack(fill="x", padx=4, pady=(0, 8))
            info_label = tk.Label(info_frame, font=("Consolas", 10), bg="#1a1d21", fg="#e8e8e8",
                                   justify="left", anchor="w", wraplength=870)
            info_label.pack(fill="x", padx=8, pady=6)
            win._info_label = info_label
        else:
            win.lift()

        win.title(f"{ticker} {interval} 차트")
        win._title_label.config(text=f"{ticker}  {interval}  (최근 {len(rows)}봉)")
        for iv, b in win._tf_buttons.items():
            active = (iv == interval)
            b.config(bg="#1a7abf" if active else "#2b2f36", fg="white" if active else "#9aa0a6")
        win._info_label.config(text=self._build_info_text(ticker))

        def draw_price(_event=None):
            canvas = win._price_canvas
            canvas.delete("all")
            w, h = canvas.winfo_width(), canvas.winfo_height()
            n = len(rows)
            if n == 0 or w < 50 or h < 50:
                return
            pad_l, pad_r, pad_t, pad_b = 8, 85, 8, 18
            plot_w, plot_h = w - pad_l - pad_r, h - pad_t - pad_b
            if plot_w <= 0 or plot_h <= 0:
                return
            candle_w = plot_w / n
            price_vals = [v for r in rows for v in (r['high'], r['low'],
                          r.get('bb_upper') or r['high'], r.get('bb_lower') or r['low'])]
            p_max, p_min = max(price_vals), min(price_vals)
            p_range = (p_max - p_min) or 1

            def y(price):
                return pad_t + (p_max - price) / p_range * plot_h

            # 달러로 소수점 4자리. 눈금 간격이 0.0001보다 좁은 싼 코인만 값이 구분될 만큼 자리수를 늘림
            # 환율은 서버가 차트 CSV에 넣어 줌(바이낸스 캔들은 1). 예전 서버라 없으면 원래 값 그대로 표시
            krw_per_usd = rows[0]['krw_per_usd']
            unit, rate = ("$", krw_per_usd) if krw_per_usd else ("", 1)
            digits = 4
            while digits < 10 and p_range / rate / 4 < 10 ** -digits:
                digits += 1
            for frac in (0, 0.25, 0.5, 0.75, 1.0):
                price = p_max - frac * p_range
                yy = pad_t + frac * plot_h
                canvas.create_line(pad_l, yy, w - pad_r, yy, fill="#2a2a2a")
                canvas.create_text(w - pad_r + 5, yy, text=f"{unit}{price / rate:,.{digits}f}", fill="#cccccc",
                                    font=("Arial", 8), anchor="w")

            # 볼린저밴드 (상단/중단/하단 라인)
            def plot_line(key, color):
                pts = []
                for i, r in enumerate(rows):
                    v = r.get(key)
                    if v is None:
                        continue
                    x_center = pad_l + i * candle_w + candle_w / 2
                    pts.extend([x_center, y(v)])
                if len(pts) >= 4:
                    canvas.create_line(*pts, fill=color, width=1)

            plot_line('bb_upper', "#5a6a7a")
            plot_line('bb_mid', "#5a6a7a")
            plot_line('bb_lower', "#5a6a7a")

            # 캔들스틱
            for i, r in enumerate(rows):
                x_center = pad_l + i * candle_w + candle_w / 2
                up = r['close'] >= r['open']
                color = "#00ff88" if up else "#ff3838"
                canvas.create_line(x_center, y(r['high']), x_center, y(r['low']), fill=color, width=1)
                body_top, body_bot = y(max(r['open'], r['close'])), y(min(r['open'], r['close']))
                bw = max(candle_w * 0.6, 1)
                if abs(body_bot - body_top) < 1:
                    body_bot = body_top + 1
                canvas.create_rectangle(x_center - bw / 2, body_top, x_center + bw / 2, body_bot,
                                         fill=color, outline=color)

            # EMA20/60/120
            plot_line('ema20', "#ffff00")
            plot_line('ema60', "#00ffff")
            plot_line('ema120', "#ff00ff")

            legend_y = pad_t + 4
            for text, color in (("EMA20", "#ffff00"), ("EMA60", "#00ffff"), ("EMA120", "#ff00ff"), ("BB", "#5a6a7a")):
                canvas.create_text(pad_l + 4, legend_y, text=text, fill=color, font=("Arial", 8, "bold"), anchor="nw")
                legend_y += 12

            # x축 날짜 라벨(mm.dd) — 회색 구분선 위에 표시. 캔들 몇 개당 하나씩만 찍어서 안 겹치게.
            axis_y = pad_t + plot_h
            canvas.create_line(pad_l, axis_y, w - pad_r, axis_y, fill="#444444")
            label_every = max(n // 6, 1)
            last_label = None
            for i, r in enumerate(rows):
                if i % label_every != 0:
                    continue
                ts = r.get('timestamp', '')
                if not ts or len(ts) < 10:
                    continue
                mmdd = f"{ts[5:7]}.{ts[8:10]}"  # "YYYY-MM-DD HH:MM:SS" -> "MM.DD"
                if mmdd == last_label:
                    continue
                last_label = mmdd
                x_center = pad_l + i * candle_w + candle_w / 2
                canvas.create_line(x_center, axis_y, x_center, axis_y + 3, fill="#666666")
                canvas.create_text(x_center, axis_y + 5, text=mmdd, fill="#999999",
                                    font=("Arial", 8), anchor="n")

        def draw_rsi(_event=None):
            canvas = win._rsi_canvas
            canvas.delete("all")
            w, h = canvas.winfo_width(), canvas.winfo_height()
            n = len(rows)
            if n == 0 or w < 50 or h < 30:
                return
            pad_l, pad_r, pad_t, pad_b = 8, 85, 6, 6
            plot_w, plot_h = w - pad_l - pad_r, h - pad_t - pad_b
            if plot_w <= 0 or plot_h <= 0:
                return
            candle_w = plot_w / n

            def y(v):
                return pad_t + (100 - v) / 100 * plot_h

            for level, dash in ((30, True), (50, False), (70, True)):
                yy = y(level)
                canvas.create_line(pad_l, yy, w - pad_r, yy, fill="#3a3a3a" if not dash else "#444444")
                canvas.create_text(w - pad_r + 5, yy, text=str(level), fill="#999999",
                                    font=("Arial", 7), anchor="w")
            canvas.create_text(pad_l + 4, pad_t + 2, text="RSI(14)", fill="#ffa500",
                                font=("Arial", 8, "bold"), anchor="nw")

            pts = []
            for i, r in enumerate(rows):
                if r.get('rsi') is None:
                    continue
                x_center = pad_l + i * candle_w + candle_w / 2
                pts.extend([x_center, y(max(0, min(100, r['rsi'])))])
            if len(pts) >= 4:
                canvas.create_line(*pts, fill="#ffa500", width=1.3)

        def draw_rsi_delta(_event=None):
            canvas = win._rd_canvas
            canvas.delete("all")
            w, h = canvas.winfo_width(), canvas.winfo_height()
            n = len(rows)
            if n == 0 or w < 50 or h < 30:
                return
            pad_l, pad_r, pad_t, pad_b = 8, 85, 6, 6
            plot_w, plot_h = w - pad_l - pad_r, h - pad_t - pad_b
            if plot_w <= 0 or plot_h <= 0:
                return
            candle_w = plot_w / n
            deltas = [r['rsi_delta'] for r in rows if r.get('rsi_delta') is not None]
            if not deltas:
                return
            d_max = max(abs(max(deltas)), abs(min(deltas)), 1)

            def y(v):
                return pad_t + (d_max - v) / (2 * d_max) * plot_h

            zero_y = y(0)
            canvas.create_line(pad_l, zero_y, w - pad_r, zero_y, fill="#555555")
            canvas.create_text(w - pad_r + 5, zero_y, text="0", fill="#999999", font=("Arial", 7), anchor="w")
            canvas.create_text(pad_l + 4, pad_t + 2, text="RSI Δ", fill="#00ccff",
                                font=("Arial", 8, "bold"), anchor="nw")

            pts = []
            for i, r in enumerate(rows):
                if r.get('rsi_delta') is None:
                    continue
                x_center = pad_l + i * candle_w + candle_w / 2
                pts.extend([x_center, y(r['rsi_delta'])])
            if len(pts) >= 4:
                canvas.create_line(*pts, fill="#00ccff", width=1.3)

        def draw_all(_event=None):
            draw_price()
            draw_rsi()
            draw_rsi_delta()

        win._price_canvas.bind("<Configure>", draw_all)
        win._rsi_canvas.bind("<Configure>", draw_all)
        win._rd_canvas.bind("<Configure>", draw_all)
        win.after(50, draw_all)

    def generate_report(self):
        self._send_and_wait('generate_report', label="리포트 생성")

    def set_report_dir(self):
        new_dir = simpledialog.askstring(
            "리포트 저장 경로 변경",
            "PDF 리포트를 저장할 폴더 경로를 입력하세요:\n"
            "(기본값은 안드로이드 공용 문서함 — 예: /storage/emulated/0/Documents)"
        )
        if new_dir and new_dir.strip():
            self._send_and_wait('set_report_dir', ticker=new_dir.strip(), label="리포트 경로 변경")

    def add_funds(self):
        amount = simpledialog.askfloat(
            "거래소 충전", f"거래소로 충전할 금액 ($):\n(외부통장 → 거래소로 이체됩니다. 현재 외부통장 ${bank_balance:,.2f})",
            minvalue=0
        )
        if amount and amount > 0:
            self._send_and_wait('charge', amount=amount, label="거래소 충전")

    def withdraw_funds(self):
        cash = self._account[0] if self._account else 0
        amount = simpledialog.askfloat(
            "거래소 출금", f"거래소에서 출금할 금액 ($):\n(포지션/그 손익은 안 건드리고, 여유 현금 ${cash:,.2f}에서만 빠져 외부통장으로 들어갑니다)",
            minvalue=0
        )
        if amount and amount > 0:
            self._send_and_wait('withdraw', amount=amount, label="거래소 출금")

    def bank_deposit(self):
        amount = simpledialog.askfloat("외부통장 입금", "외부통장에 입금할 금액 ($):\n(월급 등 새로 들어오는 돈)", minvalue=0)
        if amount and amount > 0:
            self._send_and_wait('bank_deposit', amount=amount, label="외부통장 입금")

    def bank_withdraw(self):
        amount = simpledialog.askfloat(
            "외부통장 출금", f"외부통장에서 출금할 금액 ($):\n(실생활 지출 등 — 그냥 시스템 밖으로 사라집니다. 현재 외부통장 ${bank_balance:,.2f})",
            minvalue=0
        )
        if amount and amount > 0:
            self._send_and_wait('bank_withdraw', amount=amount, label="외부통장 출금")

    def reset_balance(self):
        if not messagebox.askyesno(
            "잔고 리셋",
            "거래소 잔고와 외부통장(누적 입출금 포함)을 모두 0원으로 리셋하시겠습니까?\n(보유 포지션이 있으면 리셋되지 않습니다)"
        ):
            return
        self._send_and_wait('reset', label="리셋")

    def toggle_margin_mode(self):
        new_mode = 'cross' if current_margin_mode == 'isolated' else 'isolated'
        label = "크로스 마진" if new_mode == 'cross' else "격리 마진"
        if not messagebox.askyesno(
            "마진 모드 전환",
            f"{label} 모드로 전환하시겠습니까?\n"
            + ("크로스: 포지션 손실이 -100%를 넘어도 계좌 잔고가 버티면 청산 안 함"
               if new_mode == 'cross' else
               "격리: 포지션별 배정 증거금의 90% 손실 시 그 포지션만 즉시 강제청산")
        ):
            return
        self._send_and_wait('set_margin_mode', ticker=new_mode, label=f"{label} 전환")

    def _highlight_margin_mode(self, mode):
        if mode == 'cross':
            self._cfg(self.btn_margin_mode, text="크로스", bg="#1a7abf", fg="white")
        elif mode == 'isolated':
            self._cfg(self.btn_margin_mode, text="격리", bg="#996600", fg="white")
        else:
            self._cfg(self.btn_margin_mode, text="마진 모드", bg="#666666", fg="white")
        self._last_margin_mode_shown = mode

    def open_position(self, position_type):
        ticker = self.ticker_entry.get().strip().upper()
        if not ticker:
            messagebox.showwarning("경고", "티커를 입력하세요.")
            return
        try:
            amount_won = round(float(self.amount_entry.get() or 0), 2)  # 달러
            leverage = int(self.leverage_entry.get() or DEFAULT_LEVERAGE)
        except Exception:
            messagebox.showwarning("경고", "금액/배율을 올바르게 입력하세요.")
            return
        if not 0 < amount_won < float('inf') or leverage <= 0:
            messagebox.showwarning("경고", "금액과 배율을 올바르게 입력하세요.")
            return
        direction = "롱" if position_type == "long" else "숏"
        if not self._confirm_manual_entry(ticker, position_type, leverage, amount_won):
            return
        self._send_and_wait('open', ticker=ticker, amount=amount_won, leverage=leverage,
                            position_type=position_type, label=f"{direction} 진입")

    def _confirm_manual_entry(self, ticker, direction, leverage, amount, parent=None):
        row = {}
        if self._market_mtime and time.time() - self._market_mtime <= STALE_SEC:
            row = next((item for item in self._last_render_data if item['ticker'] == ticker), {})
        warnings = entry_risk_warnings(row, leverage)
        if row and row.get('verdict') != direction.upper():
            reason = row.get('verdict_reason') or '해당 방향 진입 판정 없음'
            warnings.append(f"판정 {row.get('verdict') or '대기'} · {reason}")
        account = read_account_snapshot()
        positions = account[2] if account else []
        now = datetime.now()
        recent = 0
        for position in positions:
            if position.get('position_type') != direction:
                continue
            try:
                age = (now - datetime.fromisoformat(position['entry_time'])).total_seconds()
            except (KeyError, ValueError, TypeError):
                continue
            recent += 0 <= age < 60
        if recent >= MANUAL_SAME_SIDE_WARNING_COUNT:
            warnings.append(f"최근 1분에 같은 방향 {recent}건 진입")
        if not warnings:
            return True
        if current_margin_mode == 'isolated':
            move_pct = ISOLATED_LIQUIDATION_LOSS_RATIO / leverage * 100
            adverse_move = '하락' if direction == 'long' else '상승'
            warnings.insert(0, f"격리 {leverage}배 신규 포지션은 진입가 대비 약 {move_pct:g}% {adverse_move} 시 강제청산")
        details = "\n".join(f"• {warning}" for warning in warnings)
        return messagebox.askyesno(
            "수동 진입 위험 확인",
            f"{ticker} · 증거금 ${amount:,.2f} · {leverage}배\n\n{details}\n\n진입을 계속할까요?",
            default=messagebox.NO, parent=parent or self.root,
        )

    def close_position(self):
        ticker = self.ticker_entry.get().strip().upper()
        if not ticker:
            messagebox.showwarning("경고", "티커를 입력하세요.")
            return
        self._send_and_wait('close', ticker=ticker, label="청산")

    def open_filter_dialog(self):
        """[2026-08-05 추가] 필터 관리 창. 조건식 창이랑 입력방식(지표버튼/직접타이핑/
        일괄 OR등록/txt 내보내기·가져오기)은 완전히 같지만, 색칠하는 대신 "하나라도
        통과 못 하면 그 코인 자체를 목록에서 숨긴다"는 점만 다르다. 여러 필터가
        등록되면 OR로 합쳐진다(하나라도 통과하면 표시). 색상 개념이 없어서 조건식 txt
        가져오기/내보내기와 같은 4열 형식을 그대로 쓰되(다른 도구 결과물 재사용 가능),
        색상 칸은 그냥 무시한다."""
        win = tk.Toplevel(self.root)
        win.title("필터")
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        win_w = max(700, int(screen_w * 0.55))
        win_h = int(screen_h * 0.85)
        win_x = (screen_w - win_w) // 2
        win_y = (screen_h - win_h) // 2
        win.geometry(f"{win_w}x{win_h}+{win_x}+{win_y}")
        win.resizable(True, True)

        top = tk.Frame(win)
        top.pack(fill="x", padx=10, pady=(10, 4))

        expr_entry = tk.Entry(top, font=("Consolas", 11))
        expr_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))

        def register():
            expr = expr_entry.get().strip()
            ok, err = validate_condition_expr(expr)
            if not ok:
                messagebox.showwarning("필터 오류", err, parent=win)
                return
            f_ = {"id": f"f{int(time.time()*1000)}", "expr": expr, "enabled": True}
            self.filter_conditions.append(f_)
            save_filter_conditions(self.filter_conditions)
            self._highlight_filter_button()
            expr_entry.delete(0, tk.END)
            refresh_list()

        tk.Button(top, text="등록", command=register, bg="#3a7a5a", fg="white",
                  font=("Arial", 10, "bold"), padx=10).pack(side="left")

        tk.Label(win, text="지표 버튼을 누르면 필터식 입력칸에 삽입됩니다. "
                            "연산자는 직접 타이핑: && || ! == != < > <= >= ( )\n"
                            "코인명 비교는 따옴표로: ticker=='xrp' (대소문자 구분 안 함) — "
                            "필터를 여러 개 등록하면 OR로 합쳐져서, 하나라도 통과하면 표시됩니다.",
                 font=("Arial", 9), fg="#666666", justify="left", wraplength=win_w-30, anchor="w").pack(
            fill="x", padx=10, pady=(0, 6))

        grid = tk.Frame(win)
        grid.pack(fill="x", padx=10)
        cols = 3
        for i, (name, label) in enumerate(CONDITION_INDICATORS):
            r, c = divmod(i, cols)
            b = tk.Button(grid, text=label, font=("Arial", 9), padx=4, pady=2,
                          command=lambda n=name: expr_entry.insert(tk.INSERT, n))
            b.grid(row=r, column=c, sticky="ew", padx=2, pady=2)
        for c in range(cols):
            grid.grid_columnconfigure(c, weight=1)

        tk.Label(win, text="여러 줄 붙여넣기 — 줄바꿈된 조건들을 OR로 묶어 한 번에 등록",
                 font=("Arial", 10, "bold"), fg="#1a4a7a").pack(anchor="w", padx=10, pady=(10, 2))

        bulk_text = tk.Text(win, height=6, font=("Consolas", 9), wrap="none")
        bulk_text.pack(fill="x", padx=10, pady=(4, 4))
        bulk_text.insert("1.0", "rsi < 30 && bb_percent < 20\nrsi > 70 && bb_percent > 80")

        def register_bulk():
            raw = bulk_text.get("1.0", tk.END)
            lines = [ln.strip().rstrip(',').strip() for ln in raw.splitlines() if ln.strip()]
            if not lines:
                messagebox.showwarning("경고", "붙여넣은 필터식이 없습니다.", parent=win)
                return
            bad = []
            for i, ln in enumerate(lines, 1):
                ok, err = validate_condition_expr(ln)
                if not ok:
                    bad.append(f"{i}번째 줄: {err}\n  → {ln}")
            if bad:
                messagebox.showwarning("필터 오류",
                                        f"{len(bad)}개 줄에 문제가 있습니다. 고친 뒤 다시 시도하세요:\n\n" +
                                        "\n\n".join(bad[:5]) +
                                        (f"\n\n...외 {len(bad)-5}개 더" if len(bad) > 5 else ""),
                                        parent=win)
                return
            combined = " || ".join(f"({ln})" for ln in lines)
            ok, err = validate_condition_expr(combined)
            if not ok:
                messagebox.showwarning("필터 오류", f"묶은 결과가 유효하지 않습니다: {err}", parent=win)
                return
            f_ = {"id": f"f{int(time.time()*1000)}", "expr": combined, "enabled": True}
            self.filter_conditions.append(f_)
            save_filter_conditions(self.filter_conditions)
            self._highlight_filter_button()
            messagebox.showinfo("등록 완료", f"{len(lines)}개 필터를 OR로 묶어 한 개로 등록했습니다.", parent=win)
            refresh_list()

        tk.Button(win, text="일괄등록 (OR로 묶기)", command=register_bulk, bg="#7a4aa0", fg="white",
                  font=("Arial", 10, "bold"), padx=10).pack(anchor="w", padx=10, pady=(0, 8))

        def export_filters():
            if not self.filter_conditions:
                messagebox.showinfo("내보내기", "등록된 필터가 없습니다.", parent=win)
                return
            path = filedialog.asksaveasfilename(
                parent=win, defaultextension=".txt",
                initialfile=f"filter_conditions_{time.strftime('%Y%m%d_%H%M%S')}.txt",
                filetypes=[("Text files", "*.txt")])
            if not path:
                return
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write("# 필터 내보내기\n")
                    f.write("# 형식: 색상(무시됨)\\t사용여부(1/0)\\t알림여부(무시됨)\\t필터식\n")
                    for f_ in self.filter_conditions:
                        f.write(f"-\t{1 if f_.get('enabled', True) else 0}\t0\t{f_['expr']}\n")
                messagebox.showinfo("내보내기 완료", f"{len(self.filter_conditions)}개 필터를 저장했습니다.\n{path}", parent=win)
            except Exception as e:
                messagebox.showerror("오류", f"저장 실패: {e}", parent=win)

        def import_filters():
            path = filedialog.askopenfilename(parent=win, filetypes=[("Text files", "*.txt")])
            if not path:
                return
            try:
                with open(path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
            except Exception as e:
                messagebox.showerror("오류", f"파일 읽기 실패: {e}", parent=win)
                return
            added, bad = 0, []
            for i, raw in enumerate(lines, 1):
                line = raw.rstrip("\n")
                if not line.strip() or line.startswith("# "):
                    continue
                parts = line.split("\t")
                if len(parts) != 4:
                    bad.append(f"{i}번째 줄: 형식 오류(탭 4개 구간이 아님)")
                    continue
                _color, enabled_s, _alert_s, expr = parts
                expr = expr.strip()
                ok, err = validate_condition_expr(expr)
                if not ok:
                    bad.append(f"{i}번째 줄: {err}")
                    continue
                self.filter_conditions.append({
                    "id": f"f{int(time.time()*1000)}_{added}", "expr": expr,
                    "enabled": enabled_s.strip() == "1",
                })
                added += 1
            if added:
                save_filter_conditions(self.filter_conditions)
                self._highlight_filter_button()
                refresh_list()
            msg = f"{added}개 필터를 불러왔습니다."
            if bad:
                msg += f"\n\n실패 {len(bad)}개:\n" + "\n".join(bad[:8]) + (f"\n...외 {len(bad)-8}개" if len(bad) > 8 else "")
            messagebox.showinfo("가져오기 완료", msg, parent=win)

        io_row = tk.Frame(win)
        io_row.pack(fill="x", padx=10, pady=(0, 4))
        tk.Button(io_row, text="📤 전체 내보내기(txt)", command=export_filters,
                  font=("Arial", 9), padx=8).pack(side="left", padx=(0, 6))
        tk.Button(io_row, text="📥 가져오기(txt)", command=import_filters,
                  font=("Arial", 9), padx=8).pack(side="left")

        tk.Label(win, text="등록된 필터 (하나라도 통과하면 표시됨 — OR)", font=("Arial", 11, "bold")).pack(
            anchor="w", padx=10, pady=(4, 2))

        list_canvas = tk.Canvas(win, highlightthickness=0)
        list_vsb = ttk.Scrollbar(win, orient="vertical", command=list_canvas.yview)
        list_canvas.configure(yscrollcommand=list_vsb.set)
        list_vsb.pack(side="right", fill="y")
        list_canvas.pack(side="top", fill="both", expand=True, padx=(10, 0), pady=(0, 10))
        list_inner = tk.Frame(list_canvas)
        win_id = list_canvas.create_window((0, 0), window=list_inner, anchor="nw")
        list_inner.bind("<Configure>", lambda e: list_canvas.configure(scrollregion=list_canvas.bbox("all")))
        list_canvas.bind("<Configure>", lambda e: list_canvas.itemconfig(win_id, width=e.width))

        def refresh_list():
            for w in list_inner.winfo_children():
                w.destroy()
            if not self.filter_conditions:
                tk.Label(list_inner, text="등록된 필터가 없습니다 — 필터가 하나도 없으면 전체 코인이 표시됩니다.",
                         fg="#888888", font=("Arial", 10)).pack(pady=10)
                return
            for idx, f_ in enumerate(self.filter_conditions):
                row = tk.Frame(list_inner, bd=1, relief="solid", bg="#f7f7f7")
                row.pack(fill="x", pady=3, padx=2)
                tk.Label(row, text=f"#{idx+1} {f_['expr']}", font=("Consolas", 9),
                         bg="#f7f7f7", anchor="w", wraplength=win_w-140, justify="left").pack(
                    side="left", fill="x", expand=True, padx=6)

                en_var = tk.BooleanVar(value=f_.get("enabled", True))

                def on_toggle_enabled(f2=f_, v=en_var):
                    f2["enabled"] = v.get()
                    save_filter_conditions(self.filter_conditions)
                    self._highlight_filter_button()

                tk.Checkbutton(row, text="사용", variable=en_var, bg="#f7f7f7",
                               command=on_toggle_enabled, font=("Arial", 9)).pack(side="left")

                def on_delete(f2=f_):
                    if not messagebox.askyesno("삭제 확인", f"필터를 삭제할까요?\n{f2['expr']}", parent=win):
                        return
                    self.filter_conditions.remove(f2)
                    save_filter_conditions(self.filter_conditions)
                    self._highlight_filter_button()
                    refresh_list()

                tk.Button(row, text="삭제", command=on_delete, fg="white", bg="#cc4444",
                          font=("Arial", 9), padx=6).pack(side="left", padx=4)

        refresh_list()

    def _card_text_colors(self, bg):
        """카드 배경 밝기에 맞는 (1줄, 2줄, 뱃지줄) 글자색. 어두운 배경이면 흰/연노랑 계열."""
        cache = self.__dict__.setdefault('_fg_cache', {})
        if bg in cache:
            return cache[bg]
        res = ("black", "#444444", "#b35c00")
        try:
            r, g, b = (v / 257 for v in self.root.winfo_rgb(bg))
            lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255
            if lum < 0.6:
                res = ("white", "#f4f4f4", "#ffe680")
        except Exception:
            pass
        cache[bg] = res
        return res

    # ---------- [2026-11-21 추가] 자동진입 ----------
    def _load_auto_entry(self):
        cfg = {'on': False, 'cf_on': False, 'force': False, 'usd': AUTO_ENTRY_USD, 'lev': AUTO_ENTRY_LEVERAGE,
               'amt_mode': AUTO_ENTRY_AMT_MODE, 'pct': AUTO_ENTRY_PCT,
               'rule': (sizing_rule.EXAMPLE if sizing_rule else ''), 'start_seed': 0,
               'hold_h': AUTO_ENTRY_HOLD_H, 'stop_pct': self.AUTO_PRICE_STOP_PCT,
               'skip_bear_long': AUTO_ENTRY_SKIP_BEAR_LONG, 'strong_x2': True}
        try:
            with open(AUTO_ENTRY_FILE, 'r', encoding='utf-8') as f:
                cfg.update(json.load(f))
        except Exception:
            pass
        # [2026-12-05 사용자 요청] 자동진입 레버리지 3→5 (한 번만 적용, 되돌리기: backups\20261205\trading_client.py)
        if AUTO_ENTRY_LEV_MIGRATE_20261205 and not cfg.get('lev_migrated_20261205'):
            cfg['lev'] = AUTO_ENTRY_LEVERAGE
            cfg['lev_migrated_20261205'] = True
            try:
                with open(AUTO_ENTRY_FILE, 'w', encoding='utf-8') as f:
                    json.dump(cfg, f)
            except Exception as e:
                print(f"자동진입 레버리지 변경 저장 실패: {e}")
        # [2026-12-07 사용자 요청] 자동진입 레버리지 5→3 (한 번만 적용)
        if AUTO_ENTRY_LEV_MIGRATE_20261207 and not cfg.get('lev_migrated_20261207'):
            cfg['lev'] = AUTO_ENTRY_LEVERAGE
            cfg['lev_migrated_20261205'] = True
            cfg['lev_migrated_20261207'] = True
            try:
                with open(AUTO_ENTRY_FILE, 'w', encoding='utf-8') as f:
                    json.dump(cfg, f)
            except Exception as e:
                print(f"자동진입 레버리지 변경 저장 실패: {e}")
        return cfg

    def _save_auto_entry(self):
        try:
            with open(AUTO_ENTRY_FILE, 'w', encoding='utf-8') as f:
                json.dump(self.auto_cfg, f)
        except Exception as e:
            print(f"자동진입 설정 저장 실패: {e}")

    def _auto_entry_leverage(self, *, with_requested=False):
        requested = self.auto_cfg.get('lev', AUTO_ENTRY_LEVERAGE)
        lev = int(requested)
        applied = min(lev, AUTO_ENTRY_LEV_MAX) if AUTO_ENTRY_LEV_MAX else lev
        return (requested, applied) if with_requested else applied

    def _auto_entry_amount(self, cash, equity, n_open, lev, *, short=False, strong=False):
        cfg = self.auto_cfg
        mode = cfg.get('amt_mode')
        if mode == 'pct':
            return round(cash * float(cfg.get('pct', AUTO_ENTRY_PCT)) / 100, 2)
        if mode == 'rule':
            start_seed = float(cfg.get('start_seed') or 0) or float(bank_total_deposit or 0) or cash
            return sizing_rule.run(cfg.get('rule', ''), start_seed, equity, n_open,
                                   int(short), int(strong), lev, cash=cash)
        return float(cfg.get('usd', AUTO_ENTRY_USD))

    def _fill_order_defaults(self):
        """Prefill the base amount before a manual order's ticker and side are chosen."""
        if self.view_mode == 'live':   # 지금 칸에 있는 건 실전 값 — 모의 기본값은 탭을 나간 뒤 채움
            return
        lev = self._auto_entry_leverage()
        cash, account_time, positions = self._account
        mode = self.auto_cfg.get('amt_mode')
        dynamic = mode in ('pct', 'rule')
        self._order_defaults_need_account = dynamic and not account_time
        amount_text = ""
        if not self._order_defaults_need_account:
            equity = cash + sum(float(p.get('amount') or 0) + float(p.get('pnl') or 0) for p in positions)
            try:
                amount = self._auto_entry_amount(cash, equity, len(positions), lev)
            except Exception as e:
                print(f"주문 기본 금액 계산 실패: {e}")
                amount = 0
            if isfinite(amount) and (amount >= 1 if dynamic else amount > 0):
                amount_text = f"{amount:.2f}".rstrip('0').rstrip('.')
        defaults = (amount_text, str(lev))
        for field, old, new in zip((self.amount_entry, self.leverage_entry), self._order_field_defaults, defaults):
            if field.get() in ("", old):
                field.delete(0, tk.END)
                field.insert(0, new)
        self._order_field_defaults = defaults

    def _highlight_auto_entry_button(self):
        c = self.auto_cfg
        if c.get('on') or c.get('cf_on'):
            mode = "잔고무시" if c.get('force') else "잔고내"
            hold = f" {c.get('hold_h', 0):g}h정리" if c.get('hold_h') else ""
            extra = (" 숏강2배" if c.get('strong_x2', True) else "") + (" 하락롱X" if c.get('skip_bear_long', True) else "")
            amt_txt = (f"현금{c.get('pct', AUTO_ENTRY_PCT):g}%" if c.get('amt_mode') == 'pct'
                       else "사용자규칙" if c.get('amt_mode') == 'rule' else f"${c['usd']:g}")
            enabled = "+".join(label for key, label in (("on", "점수"), ("cf_on", "예측")) if c.get(key))
            self._cfg(self.btn_auto_entry, text=f"모의 자동진입 {enabled} ON {amt_txt}×{c['lev']} {mode}{hold}{extra}",
                      bg="#c0392b" if c.get('force') else "#2fa84f", fg="white")
        else:
            self._cfg(self.btn_auto_entry, text="모의 자동진입 OFF", bg="#555555", fg="white")

    def open_auto_entry_dialog(self):
        c = self.auto_cfg
        dlg = tk.Toplevel(self.root)
        dlg.title("모의(시뮬) 자동진입 설정")
        dlg.transient(self.root)
        dlg.grab_set()
        fs = self.FONT_SMALL
        body = tk.Frame(dlg, padx=14, pady=12)
        body.pack(fill="both", expand=True)
        on_var = tk.BooleanVar(value=bool(c.get('on')))
        cf_on_var = tk.BooleanVar(value=bool(c.get('cf_on')))
        force_var = tk.StringVar(value="force" if c.get('force') else "limit")
        usd_var = tk.StringVar(value=f"{c.get('usd', AUTO_ENTRY_USD):g}")
        amt_mode_var = tk.StringVar(value=c.get('amt_mode', AUTO_ENTRY_AMT_MODE))
        pct_var = tk.StringVar(value=f"{c.get('pct', AUTO_ENTRY_PCT):g}")
        _seed0 = float(c.get('start_seed') or 0) or float(bank_total_deposit or 0) or \
            float(self._account[0] if getattr(self, '_account', None) else 0) or 1000.0
        seed_var = tk.StringVar(value=f"{_seed0:g}")
        lev_var = tk.StringVar(value=str(c.get('lev', AUTO_ENTRY_LEVERAGE)))
        hold_var = tk.StringVar(value=f"{c.get('hold_h', AUTO_ENTRY_HOLD_H):g}")
        stop_var = tk.StringVar(value=f"{c.get('stop_pct', self.AUTO_PRICE_STOP_PCT):g}")
        bear_var = tk.BooleanVar(value=bool(c.get('skip_bear_long', AUTO_ENTRY_SKIP_BEAR_LONG)))
        strong_var = tk.BooleanVar(value=bool(c.get('strong_x2', True)))

        tk.Label(body, text="모의 계좌 전용 (실전은 실전 탭에서 따로 설정). 두 자동진입은 아래 설정을 함께 사용합니다. 클라이언트가 켜진 동안 새 신호에 진입합니다.",
                 font=("Arial", fs), fg="gray").pack(anchor="w", pady=(0, 8))
        tk.Checkbutton(body, text="모의 · 점수 자동진입", variable=on_var,
                       font=("Arial", fs + 1, "bold")).pack(anchor="w")
        tk.Checkbutton(body, text="모의 · 예측 자동진입", variable=cf_on_var,
                       font=("Arial", fs + 1, "bold")).pack(anchor="w")

        box = tk.LabelFrame(body, text=" 잔고 ", font=("Arial", fs, "bold"), padx=8, pady=6)
        box.pack(fill="x", pady=(10, 6))
        tk.Radiobutton(box, text="잔고 제한 — 충전된 잔고 안에서만 진입 (부족하면 건너뜀)",
                       variable=force_var, value="limit", font=("Arial", fs)).pack(anchor="w")
        tk.Radiobutton(box, text="잔고 무시 — 부족해도 강제 진입 (잔고 마이너스 가능)",
                       variable=force_var, value="force", font=("Arial", fs), fg="#c0392b").pack(anchor="w")

        row = tk.Frame(body)
        row.pack(fill="x", pady=(6, 4))
        tk.Radiobutton(row, text="고정 $", variable=amt_mode_var, value="usd", font=("Arial", fs)).pack(side="left")
        tk.Entry(row, textvariable=usd_var, width=7, font=("Arial", fs)).pack(side="left", padx=(2, 8))
        tk.Radiobutton(row, text="현금의", variable=amt_mode_var, value="pct", font=("Arial", fs)).pack(side="left")
        tk.Entry(row, textvariable=pct_var, width=5, font=("Arial", fs)).pack(side="left", padx=2)
        tk.Label(row, text="%", font=("Arial", fs)).pack(side="left", padx=(0, 12))
        tk.Label(row, text="레버리지", font=("Arial", fs)).pack(side="left")
        tk.Entry(row, textvariable=lev_var, width=4, font=("Arial", fs)).pack(side="left", padx=2)
        tk.Label(row, text="배", font=("Arial", fs)).pack(side="left")
        row2 = tk.Frame(body)
        row2.pack(fill="x", pady=(4, 0))
        tk.Label(row2, text="진입 후", font=("Arial", fs)).pack(side="left")
        tk.Entry(row2, textvariable=hold_var, width=4, font=("Arial", fs)).pack(side="left", padx=2)
        tk.Label(row2, text="시간 지나면 자동 정리 (0 = 안 함, 자동진입 포지션만)",
                 font=("Arial", fs)).pack(side="left")
        row_stop = tk.Frame(body)
        row_stop.pack(fill="x", pady=(4, 0))
        tk.Label(row_stop, text="가격 손절", font=("Arial", fs)).pack(side="left")
        tk.Entry(row_stop, textvariable=stop_var, width=4, font=("Arial", fs)).pack(side="left", padx=2)
        tk.Label(row_stop, text="% 역행 시 정리 (0 = 안 함)", font=("Arial", fs)).pack(side="left")
        tk.Checkbutton(body, text="하락장이면 롱 자동진입 안 함", variable=bear_var,
                       font=("Arial", fs)).pack(anchor="w", pady=(6, 0))
        tk.Checkbutton(body, text=f"강한 숏(4h예상 {AUTO_ENTRY_STRONG_SHORT_EXP4:g}% 이하)은 진입 금액 {AUTO_ENTRY_STRONG_MULT:g}배",
                       variable=strong_var, font=("Arial", fs)).pack(anchor="w")
        tk.Label(body, text="현금의 %: 진입할 때마다 그때 현금(잔고) 기준으로 계산 — 정리 후 현금이 늘면 금액도 같이 늘어남",
                 font=("Arial", fs - 1), fg="gray").pack(anchor="w", pady=(4, 0))
        # [2026-11-22] 사용자 정의(C언어 형식 if/else) — sizing_rule.py
        rule_box = tk.LabelFrame(body, text=" 사용자 정의 진입 금액 (C언어 형식) ", font=("Arial", fs, "bold"), padx=8, pady=6)
        rule_box.pack(fill="x", pady=(8, 4))
        rrow = tk.Frame(rule_box)
        rrow.pack(fill="x")
        tk.Radiobutton(rrow, text="사용자 정의 사용", variable=amt_mode_var, value="rule",
                       font=("Arial", fs, "bold")).pack(side="left")
        tk.Label(rrow, text="   처음 시드(start_seed) $", font=("Arial", fs)).pack(side="left")
        tk.Entry(rrow, textvariable=seed_var, width=8, font=("Arial", fs)).pack(side="left", padx=2)
        rule_txt = tk.Text(rule_box, width=60, height=8, font=("Consolas", fs), undo=True)
        rule_txt.pack(fill="x", pady=(4, 2))
        rule_txt.insert("1.0", c.get('rule') or (sizing_rule.EXAMPLE if sizing_rule else ""))
        tk.Label(rule_box, text="변수: start_seed(처음 시드) current_seed(총자산=현금+증거금+평가손익) cash(현금) open_positions is_short strong_short leverage\n"
                                "결과: position_size = 금액;  (0 이하면 진입 안 함)  함수: int round min max abs  연산: + - * / % == != < <= > >= && || !\n"
                                "강한 숏 2배 체크가 켜져 있으면 규칙 결과에도 2배가 곱해짐(규칙에서 strong_short로 직접 정하려면 체크 해제)",
                 font=("Arial", fs - 1), fg="gray", justify="left").pack(anchor="w")
        chk_lbl = tk.Label(rule_box, text="", font=("Arial", fs - 1), justify="left", anchor="w")

        def check_rule():
            if not sizing_rule:
                self._cfg(chk_lbl, text="sizing_rule.py 가 없어서 검사 불가", fg="#e04040")
                return False
            try:
                sd = float(seed_var.get())
            except Exception:
                sd = 0
            try:
                lv = int(float(lev_var.get()))
            except Exception:
                lv = AUTO_ENTRY_LEVERAGE
            ok, msg, rows = sizing_rule.check(rule_txt.get("1.0", "end"), sd, lv)
            detail = "  ".join(f"{d}: 현재 ${cur:,.0f} → ${ps:g}" for d, cur, ps in rows)
            self._cfg(chk_lbl, text=("✅ " if ok else "❌ ") + msg + (f"\n{detail}" if detail else ""),
                      fg="#1a8f3c" if ok else "#e04040")
            return ok

        tk.Button(rule_box, text="문법 검사", font=("Arial", fs), command=check_rule).pack(anchor="w", pady=(4, 0))
        chk_lbl.pack(fill="x", pady=(2, 0))
        tk.Label(body, text=f"추천: ${AUTO_ENTRY_USD:g} × 3배 · {AUTO_ENTRY_HOLD_H:g}시간 정리 · 위 두 칸 켬 (1년 백테스트 기준)",
                 font=("Arial", fs - 1), fg="gray").pack(anchor="w", pady=(4, 0))

        def save():
            try:
                usd = float(usd_var.get())
                pct = float(pct_var.get() or AUTO_ENTRY_PCT)
                lev = int(float(lev_var.get()))
                hold_h = float(hold_var.get() or 0)
                stop_pct = float(stop_var.get() or 0)
                start_seed = float(seed_var.get() or 0)
                if (not all(map(isfinite, (usd, pct, hold_h, stop_pct, start_seed)))
                        or usd <= 0 or lev <= 0 or hold_h < 0 or not (0 < pct <= 100)
                        or stop_pct < 0 or start_seed < 0):
                    raise ValueError
            except Exception:
                messagebox.showwarning("입력 오류", "증거금·레버리지는 0보다 큰 숫자, 현금 비율은 0 초과 100 이하, 정리 시간과 손절은 0 이상으로 넣어줘.", parent=dlg)
                return
            rule_src = rule_txt.get("1.0", "end").strip()
            if amt_mode_var.get() == "rule" and not check_rule():
                messagebox.showwarning("사용자 정의 오류", "사용자 정의 규칙이 문법 검사를 통과 못 해서 저장 안 했어.\n"
                                       "아래 빨간 글씨를 보고 고친 뒤 다시 저장해줘.", parent=dlg)
                return
            was_on = bool(self.auto_cfg.get('on'))
            was_cf_on = bool(self.auto_cfg.get('cf_on'))
            self.auto_cfg.update({'on': bool(on_var.get()), 'cf_on': bool(cf_on_var.get()),
                             'force': force_var.get() == "force", 'usd': usd, 'lev': lev,
                             'amt_mode': amt_mode_var.get(), 'pct': pct, 'rule': rule_src, 'start_seed': start_seed,
                             'hold_h': hold_h, 'stop_pct': stop_pct,
                             'skip_bear_long': bool(bear_var.get()), 'strong_x2': bool(strong_var.get())})
            self.auto_cfg['lev_migrated_20261205'] = True
            self.auto_cfg['lev_migrated_20261207'] = True  # [2026-12-05] 설정 창에서 저장한 레버리지는 재시작 때 덮어쓰지 않음
            self._save_auto_entry()
            self._fill_order_defaults()
            if self.auto_cfg['on'] and not was_on:
                self._auto_primed = set()   # 켤 때 이미 떠 있던 신호는 사지 않음
                self._cfg(self.auto_entry_status, text="켜짐 — 새 신호부터 진입", fg="#2f7fbf")
            elif not (self.auto_cfg['on'] or self.auto_cfg['cf_on']):
                self._cfg(self.auto_entry_status, text="")
            if self.auto_cfg['cf_on'] != was_cf_on:
                self._cf_dispatch_pending = True
                if self.auto_cfg['cf_on']:
                    self._cfg(self.auto_entry_status, text="예측 켜짐 — 새 신호부터 진입", fg="#2f7fbf")
            self._highlight_auto_entry_button()
            if hasattr(self, 'btn_cf_auto'):
                self._highlight_cf_auto()
            dlg.destroy()

        btns = tk.Frame(body)
        btns.pack(fill="x", pady=(10, 0))
        tk.Button(btns, text="저장", font=("Arial", fs, "bold"), bg="#2f7fbf", fg="white",
                  padx=14, command=save).pack(side="right")
        tk.Button(btns, text="취소", font=("Arial", fs), padx=10,
                  command=dlg.destroy).pack(side="right", padx=6)
        tk.Label(body, text=f"기록: {os.path.basename(AUTO_ENTRY_LOG)}", font=("Arial", fs - 1),
                 fg="gray").pack(anchor="w", pady=(8, 0))

    def _write_claude_view(self):
        """[2026-11-22] Claude 보고용: 자동진입 설정·기록·보유 사본을 trading\\claude_view\\ 에 (1분마다)."""
        if not CLAUDE_VIEW:
            return
        now = time.time()
        if now - getattr(self, '_claude_view_t', 0) < CLAUDE_VIEW_SEC:
            return
        self._claude_view_t = now
        import shutil
        os.makedirs(CLAUDE_VIEW_DIR, exist_ok=True)
        if os.path.normcase(os.path.abspath(SCRIPT_DIR)) != os.path.normcase(os.path.abspath(CLAUDE_VIEW_DIR)):
            for src in (AUTO_ENTRY_LOG, AUTO_POS_FILE, AUTO_ENTRY_FILE):
                if os.path.exists(src):
                    dst = os.path.join(CLAUDE_VIEW_DIR, os.path.basename(src))
                    shutil.copyfile(src, dst + ".tmp")
                    os.replace(dst + ".tmp", dst)
        acc = getattr(self, '_account', None)
        st = {'ts': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'pid': os.getpid(), 'data_dir': SCRIPT_DIR,
              'auto_entry': dict(getattr(self, 'auto_cfg', {}) or {}),
              'auto_status_text': (self.auto_entry_status.cget('text') if hasattr(self, 'auto_entry_status') else ''),
              'balance': acc[0] if acc else None, 'n_positions': len(acc[2]) if acc else None}
        out = os.path.join(CLAUDE_VIEW_DIR, "client_status.json")
        with open(out + ".tmp", 'w', encoding='utf-8') as f:
            json.dump(st, f, ensure_ascii=False, indent=1, default=str)
        os.replace(out + ".tmp", out)

    def _auto_entry_bg_check(self):
        """[2026-11-22] 화면에 안 보이는 거래소의 스냅샷도 읽어서 자동진입 판정.
        read_market_snapshot이 화면용 전역값(컷·기준봉·레짐)을 바꾸므로 읽은 뒤 원래대로 되돌린다."""
        global current_min_score, pp_current_min_score, watch_current_min_score, current_interval, current_regime
        mock_on = self.auto_cfg.get('on')
        if not mock_on and not self._live_auto('score'):
            return
        if not hasattr(self, '_auto_bg_mtime'):
            self._auto_bg_mtime = {}
        for other, path in EXCHANGE_SNAPSHOTS.items():  # [2026-11-23] 바이낸스 탭 — 안 보이는 거래소 전부(빗썸·업비트·바이낸스)
            if other == self.current_exchange or (not mock_on and other != 'binance'):  # 실전은 바이낸스 판정만
                continue
            try:
                mt = os.path.getmtime(path)
            except Exception:
                continue
            if self._auto_bg_mtime.get(other) == mt:
                continue
            saved = (current_min_score, pp_current_min_score, watch_current_min_score, current_interval, current_regime)
            try:
                res = read_market_snapshot(path)
            finally:
                (current_min_score, pp_current_min_score, watch_current_min_score, current_interval, current_regime) = saved
            if not res:
                continue
            self._auto_bg_mtime[other] = mt
            self._auto_entry_check(res[0], ex=other)

    def _snapshot_regime(self, ex):
        """[2026-11-25] 그 거래소 스냅샷 CSV의 regime 칸(서버가 쓰는 거래소별 레짐). 못 읽으면 None."""
        try:
            path = EXCHANGE_SNAPSHOTS.get(ex)
            if not path:
                return None

            rg = None
            with open(path, 'r', newline='', encoding='utf-8') as f:
                for r in csv.DictReader(f):
                    if r.get('regime'):
                        rg = r.get('regime')
            return rg
        except Exception:
            return None

    def _record_auto_signal(self, channel, ticker, verdict, now_ts):
        key = (channel, ticker, verdict)
        last = self._auto_last_seen.get(key)
        self._auto_last_seen[key] = now_ts
        return last is not None and AUTO_RESIGNAL_GAP_H and now_ts - last < AUTO_RESIGNAL_GAP_H * 3600

    def _live_auto(self, source):
        """[2026-12-15] 실전 자동주문이 켜져 있나. source: 'score'(바이낸스 점수 판정) / 'cf'(예측)."""
        panel = getattr(self, 'live_panel', None)
        return panel is not None and panel.auto_on(source)

    def _send_live_signals(self, source, signals, rows_by_t):
        """모의와 같은 신호·필터를 실전 설정으로 다시 걸러 실전 탭(live_tab.py)에 넘긴다."""
        cfg = self.live_panel.cfg
        for t, v in signals:
            ptype = 'long' if v == "LONG" else 'short'
            block = self._auto_signal_block(t, ptype, rows_by_t, cfg['lev'], cfg['skip_bear_long'], 'binance')
            e4 = rows_by_t.get(t, {}).get('exp4')
            strong = ptype == 'short' and e4 is not None and e4 <= AUTO_ENTRY_STRONG_SHORT_EXP4
            self.live_panel.auto_signal(source, t, ptype, block or "", strong)

    def _auto_entry_check(self, data_list, ex=None):
        """Find new regular signals, then submit through the shared order checks."""
        ex = ex or self.current_exchange
        if self._position_reset_pending or not data_list:
            self._write_auto_diagnostics(ex, data_list, {}, 'position_reset' if self._position_reset_pending else 'empty_snapshot')
            return  # [2026-11-23] 빈 스냅샷(서버 재시작 직후 "0개")으로 기준을 잡지 않음
        if any(row.get('interval') != '1h' for row in data_list):
            self._write_auto_diagnostics(ex, data_list, {}, 'wrong_interval')
            return  # 재시작 직후에도 이전 기준봉 스냅샷으로 주문하지 않는다.
        cur = {}
        rows_by_t = {}  # [2026-11-22 수동] 바이낸스 선물 여부(liq_risk NOFUT) 확인용
        for row in data_list:
            rows_by_t[row['ticker']] = row
            v = row.get('verdict')
            if ex == 'bithumb':
                expected = row.get(f'{v.lower()}_net4') if v in ('LONG', 'SHORT') else None
                if expected is None or not isfinite(expected) or expected <= 0:
                    v = ''
            cur[row['ticker']] = v if v in ("LONG", "SHORT") else ""
        primed = ex in self._auto_primed
        self._auto_primed.add(ex)
        new_signals = []
        decisions = {}
        enabled = self.auto_cfg.get('on')
        now_ts = time.time()
        for t, v in cur.items():
            prev = self._auto_seen.get((ex, t), "")
            self._auto_seen[(ex, t)] = v
            if not v:
                verdict = rows_by_t[t].get('verdict')
                reason = 'client_net_return' if ex == 'bithumb' and verdict in ('LONG', 'SHORT') else 'no_signal'
                decisions[t] = (v, reason)
                continue
            recent = self._record_auto_signal(ex, t, v, now_ts)
            if v != prev and primed and not recent:
                new_signals.append((t, v))
            reason = ('first_snapshot' if not primed else 'unchanged_signal' if v == prev
                      else 'recent_signal' if recent else 'new_signal')
            decisions[t] = (v, reason)
        self._write_auto_diagnostics(ex, data_list, decisions, '' if enabled else 'auto_disabled')
        self._save_auto_seen()
        # [2026-12-15] 실전 점수 자동주문: 켠 뒤 첫 스냅샷은 기준만 잡고 건너뜀(이미 떠 있던 신호는 안 삼)
        live = ex == 'binance' and self._live_auto('score')
        live_ready = live and getattr(self, '_live_score_primed', False)
        if ex == 'binance':
            self._live_score_primed = live
        if not new_signals or not (enabled or live_ready):
            return
        if ex == 'bithumb':
            new_signals.sort(key=lambda item: (-rows_by_t[item[0]][f'{item[1].lower()}_net4'], item[0]))
        else:
            new_signals.sort(key=lambda item: (
                -rows_by_t[item[0]].get('prepump_score' if item[1] == 'LONG' else 'preshort_score', 0),
                item[0],
            ))
        if live_ready:
            self._send_live_signals('score', new_signals, rows_by_t)
        if enabled:
            self._submit_auto_signals(ex, new_signals, rows_by_t, source="일반", is_mock=enabled)

    def _auto_signal_block(self, t, ptype, rows_by_t, lev, skip_bear_long, ex):
        """모의·실전 공용 진입 필터. 막히면 사유, 통과면 None."""
        if t not in rows_by_t:
            return "바이낸스 주문용 스냅샷에 종목 없음"
        row = rows_by_t[t]
        # [2026-11-22 수동, 사용자 요청] 바이낸스 선물 없는 코인(NOFUT)은 롱·숏 모두 자동진입 안 함
        if "NOFUT" in str(row.get('liq_risk', '') or ''):
            return "바이낸스 선물 없음"
        # [2026-11-23 수동, 사용자 요청] 강제청산된 코인은 같은 방향 48h 자동진입 안 함
        lq = self._liq_block_until(t, ptype)
        if lq:
            return f"강제청산 후 {AUTO_LIQ_BLOCK_H:g}h 차단(~{time.strftime('%m-%d %H:%M', time.localtime(lq))})"
        # [2026-11-22 수동, 사용자 요청 · 11-26 3개월로] 상장 AUTO_ENTRY_MIN_LISTING_DAYS일 미만 코인은 자동진입 안 함(수동 진입용 판정은 7일 이상이면 표시)
        # [2026-11-24 수동, 사용자 요청] 보수적으로: 상장일 열이 없거나(None, 재시작 직후 구버전 스냅샷 등) 조회 실패(-1)여도 건너뜀
        ld = row.get('listing_days')
        if AUTO_ENTRY_MIN_LISTING_DAYS and (ld is None or ld < AUTO_ENTRY_MIN_LISTING_DAYS):
            return f"상장 {ld}일({AUTO_ENTRY_MIN_LISTING_DAYS // 30}개월 미만)" if (ld is not None and ld >= 0) else "상장일 확인 안 됨"
        max_lev = row.get('max_lev')
        if max_lev and lev > max_lev:
            return f"주문 {lev}배 · 권장 상한 {max_lev}배"
        # [2026-11-22 수동, 사용자 요청] 하락장 롱 제외 / [2026-11-25] 레짐은 바이낸스 스냅샷 기준(AUTO_BEAR_REGIME_EX), 못 읽으면 예전처럼
        if ptype == 'long' and skip_bear_long and \
                (self._snapshot_regime(AUTO_BEAR_REGIME_EX or ex) or row.get('regime') or current_regime) == '하락장':
            return "하락장 롱 제외"
        return None

    def _submit_auto_signals(self, ex, new_signals, rows_by_t, *, source, decisions=None, is_mock=False):
        liq_rows = hist_rows = ()
        if is_mock and AUTO_RESHADOW_ENABLED:
            try:
                liq_rows = tuple(self._load_auto_liq(all_devices=True))
            except Exception:
                liq_rows = ()
            try:
                with open(HISTORY_FILE, encoding='utf-8-sig', newline='') as stream:
                    hist_rows = tuple(csv.DictReader(stream))
            except Exception:
                hist_rows = ()

        def log(ticker, side, status, message, *args):
            diag = {}
            try:
                if ex == 'binance' and side == 'short' and is_mock:
                    ind = rows_by_t.get(ticker, {})
                    if '_auto_diag' in ind:
                        # 원본 값 사용: 변환 실패 시 화면 표시용 기본값 0으로 진단하지 않는다.
                        ind = dict(zip(AUTO_DIAG_SNAPSHOT_FIELDS, ind['_auto_diag']))
                    diag = _short_gate_diag(ex, side, ind)
                    if status == 'submitted' and len(args) >= 2:
                        diag.update(lev_requested=lev_requested, lev_applied=args[1])
            except Exception:
                diag = {'sg_reason': 'diag_error'}
            if is_mock and status in ('submitted', 'fail') and args:
                try:
                    diag.update(_bt_rule_diag(ex, side, rows_by_t.get(ticker, {})))
                except Exception:
                    diag.update(bt_rule_pass='error', bt_rule_fail_reason='')
            self._auto_log(ex, ticker, side, status, message, *args, diag=diag)
            if is_mock and AUTO_RESHADOW_ENABLED:
                try:
                    _reshadow_write(ex, ticker, side, status, rows_by_t.get(ticker, {}), liq_rows, hist_rows)
                except Exception as error:
                    try:
                        self._auto_log(ex, ticker, side, 'warn', f'reshadow: {type(error).__name__}')
                    except Exception:
                        pass
            if decisions is not None:
                decisions[ticker] = "주문 요청됨" if status == "submitted" else message

        if self._position_reset_pending:
            if decisions is not None:
                decisions.update((ticker, "포지션 초기화 대기") for ticker, _ in new_signals)
            return
        c = self.auto_cfg
        usd = float(c.get('usd', AUTO_ENTRY_USD))
        lev_requested, lev = self._auto_entry_leverage(with_requested=True)
        action = 'open_force' if c.get('force') else 'open'

        held = {p['ticker']: p.get('position_type', '') for p in (self._account[2] if self._account else [])}
        # [2026-11-22] 현금의 % 모드: 지금 현금(잔고) 기준. 같은 주기에 여러 개 들어가면 앞에서 쓴 증거금만큼 줄여가며 계산
        pct_mode = c.get('amt_mode') == 'pct'
        pct = float(c.get('pct', AUTO_ENTRY_PCT))
        cash = float(self._account[0]) if self._account else 0.0
        rule_mode = c.get('amt_mode') == 'rule'
        # [2026-11-22 사용자 요청] 사용자 정의의 current_seed = 총자산(현금 + 포지션 증거금 + 평가손익)
        equity = cash + sum(float(p.get('amount') or 0) + float(p.get('pnl') or 0)
                            for p in (self._account[2] if self._account else []))
        for ticker, side, amount in self._auto_pending_entries.values():
            if ticker not in held:
                held[ticker] = side
                cash -= amount
        for ticker, info in self._auto_pos.items():
            if ticker not in held and time.time() - info.get('t', 0) < 15:
                held[ticker] = info['side']
        n_open = len(held)
        stop_pct = float(c.get('stop_pct', self.AUTO_PRICE_STOP_PCT) or 0)
        for t, v in new_signals:
            ptype = 'long' if v == "LONG" else 'short'
            block = self._auto_signal_block(t, ptype, rows_by_t, lev, c.get('skip_bear_long', AUTO_ENTRY_SKIP_BEAR_LONG), ex)
            if block:
                log(t, ptype, "skip", block)
                continue
            row_t = rows_by_t[t]
            if held.get(t) == ptype:
                log(t, ptype, "skip", "같은 방향 포지션 보유 중")
                continue
            if t in held:
                log(t, ptype, "skip", "반대 방향 포지션 보유 중")
                continue
            # [2026-11-22 수동, 사용자 요청] 강한 숏(4h예상 ≤ -1.0%)은 진입 금액 2배
            e4 = row_t.get('exp4')
            try:
                e4 = float(e4) if e4 not in (None, '') else None
            except Exception:
                e4 = None
            strong = ptype == 'short' and e4 is not None and e4 <= AUTO_ENTRY_STRONG_SHORT_EXP4
            if rule_mode and not sizing_rule:
                log(t, ptype, "fail", "sizing_rule.py 없음 — 사용자 정의 계산 불가")
                continue
            try:
                amt = self._auto_entry_amount(cash, equity, n_open, lev, short=ptype == 'short', strong=strong)
            except Exception as e:
                log(t, ptype, "fail", f"진입 금액 계산 오류: {e}")
                continue
            if pct_mode and amt < 1:
                log(t, ptype, "skip", f"현금 ${cash:,.2f}의 {pct:g}% = ${amt:g} (1달러 미만)")
                continue
            if rule_mode and amt < 1:
                log(t, ptype, "skip", f"사용자 정의 결과 ${amt:g} (총자산 ${equity:,.2f})")
                continue
            if strong and c.get('strong_x2', True):
                amt = amt * AUTO_ENTRY_STRONG_MULT
            order_status = 'fail'
            try:
                if AUTO_BT_GATE_LOG_ENABLED and source == '일반' and ex == 'binance' and ptype == 'short':
                    # 화면 표시용 숫자 변환 전의 값과 실제 주문 방향을 사용한다.
                    item = dict(row_t)
                    item.update(zip(AUTO_DIAG_SNAPSHOT_FIELDS, row_t.get('_auto_diag', ())))
                    item.update(ticker=t, side=v)
                    cut = item.get('short_cut_applied')
                    _bt_gate_record(item, ex, cut if cut != '' else None)
            except Exception as exc:
                _bt_gate_warn(exc)
            try:
                cmd_id = send_command(f'auto_{action}', t, amt, lev, ptype, exchange=ex)
                order_status = 'submitted'
                self._auto_opening.add(cmd_id)
                self._auto_pending_entries[cmd_id] = (t, ptype, amt)
                log(t, ptype, 'submitted', f'{source} 명령 ID {cmd_id}', amt, lev, action)
                cash -= amt
                n_open += 1
            except Exception as e:
                log(t, ptype, "fail", f"명령 전송 실패: {e}")
                continue
            finally:
                try:
                    _write_bt_gate_diag(dict(exchange=ex, ticker=t, side=ptype, row=row_t,
                                             cfg_lev=lev_requested, applied_lev=lev, order_status=order_status,
                                             _auto_log=self._auto_log))
                except Exception as e:
                    print(f'bt_gate_diag_error: {type(e).__name__}', file=sys.stderr)
            held[t] = ptype
            tag = f" 강한숏 ${amt:g}" if amt != usd else ""
            self._cfg(self.auto_entry_status, text=f"{t} {ptype.upper()} 진입 요청…{tag}", fg="#c9a800")
            self._auto_wait(cmd_id, ex, t, ptype, tries=16, usd=amt, lev=lev, action=action,
                            hold_h=self._auto_hold_for(ex, ptype), stop=stop_pct, decisions=decisions)

    def _auto_hold_for(self, ex, ptype):
        # [2026-12-03 수동, 사용자 요청] 바이낸스 롱은 AUTO_ENTRY_BINANCE_LONG_HOLD_H(12h)와 설정값 중 짧은 쪽(설정 0=끔이면 그대로)
        h = float(self.auto_cfg.get('hold_h', 0) or 0)
        if ex == 'binance' and ptype == 'long' and AUTO_ENTRY_BINANCE_LONG_HOLD_H > 0:
            if h > 0:   # 0(자동정리 끔)이면 그대로 둠
                h = min(h, AUTO_ENTRY_BINANCE_LONG_HOLD_H)
        return h

    def _auto_wait(self, cmd_id, ex, t, ptype, tries, usd=0, lev=0, action='open', hold_h=None, stop=0,
                   decisions=None):
        res = find_result(cmd_id)
        if res:
            self._auto_opening.discard(cmd_id)
            self._auto_pending_entries.pop(cmd_id, None)
            status, msg = res
            ok = status == 'ok'
            self._auto_log(ex, t, ptype, "ok" if ok else "fail", msg, usd, lev, action)
            if decisions is not None:
                decisions[t] = "진입 완료" if ok else msg
            if ok:
                self._auto_pos[t] = {'t': time.time(), 'side': ptype, 'ex': ex,
                                     'request_t': int(cmd_id.split('_', 1)[0]) / 1000,
                                     'hold_h': self._auto_hold_for(ex, ptype) if hold_h is None else hold_h}
                if stop:
                    self._auto_pos[t]['stop'] = stop
                self._save_auto_pos()
            self._cfg(self.auto_entry_status,
                      text=f"{time.strftime('%H:%M')} {t} {ptype.upper()} {'진입' if ok else '실패'}",
                      fg="#2fa84f" if ok else "#e04040")
            return
        if tries <= 0:
            self._auto_opening.discard(cmd_id)
            self._auto_pending_entries.pop(cmd_id, None)
            self._auto_log(ex, t, ptype, "fail", "서버 응답 없음", usd, lev, action)
            if decisions is not None:
                decisions[t] = "서버 응답 없음"
            self._cfg(self.auto_entry_status, text=f"{t} 응답 없음(서버 확인)", fg="#e04040")
            return
        self.root.after(500, lambda: self._auto_wait(
            cmd_id, ex, t, ptype, tries - 1, usd, lev, action, hold_h, stop, decisions))

    # [2026-11-23] 재진입 가드 — 판정 기억·강제청산 기록 저장/조회
    def _load_auto_seen(self):
        out = {}
        try:
            with open(AUTO_SEEN_FILE, 'r', encoding='utf-8') as f:
                d = json.load(f)
            cut = time.time() - max(AUTO_RESIGNAL_GAP_H, 1) * 3600 * 4
            for k, ts in (d or {}).items():
                parts = k.split('|')
                if len(parts) == 3 and float(ts) >= cut:
                    out[tuple(parts)] = float(ts)
        except Exception:
            pass
        return out

    def _save_auto_seen(self):
        try:
            cut = time.time() - max(AUTO_RESIGNAL_GAP_H, 1) * 3600 * 4
            d = {'|'.join(k): ts for k, ts in self._auto_last_seen.items() if ts >= cut}
            tmp = AUTO_SEEN_FILE + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(d, f)
            os.replace(tmp, AUTO_SEEN_FILE)
        except Exception as e:
            print(f"자동진입 판정 기억 저장 실패: {e}")

    def _load_auto_liq(self, all_devices=False):
        """이 기기 기록(쓰기용) 또는 모든 기기 liquidations_mock_*.json 합친 기록(차단 판단용)."""
        import glob
        files = glob.glob(os.path.join(AUTO_LIQ_DIR, "liquidations_mock_*.json")) if all_devices else [AUTO_LIQ_FILE]
        out = []
        for fp in files:
            try:
                with open(fp, 'r', encoding='utf-8') as f:
                    d = json.load(f)
                if isinstance(d, list):
                    out.extend(d)
            except Exception:
                pass
        return out

    def _sync_auto_liq(self):
        """trade_history_usd.csv의 강제청산 행을 누적 기록으로 옮긴다(이미 있는 건 건너뜀, 기존 기록은 지우지 않음)."""
        try:
            # 파일이 git pull로 바뀌었을 수 있으니 매번 다시 읽어 합친다(기존 기록은 절대 안 지움)
            mine = self._load_auto_liq()
            have = {(r.get('ticker'), r.get('entry_time'), r.get('exit_time')) for r in mine}
            mine += [r for r in self._auto_liq if (r.get('ticker'), r.get('entry_time'), r.get('exit_time')) not in have]
            self._auto_liq = mine
            known = {(r.get('ticker'), r.get('entry_time'), r.get('exit_time')) for r in self._auto_liq}
            added = False
            for h in read_history_csv():
                if '강제' not in (h.get('type') or ''):
                    continue
                key = (h['ticker'], h['entry_time'], h['exit_time'])
                if key in known:
                    continue
                side = 'short' if h.get('direction') in ('숏', 'short', 'SHORT') else 'long'
                self._auto_liq.append({'ticker': h['ticker'], 'side': side, 'entry_time': h['entry_time'],
                                       'exit_time': h['exit_time'], 'pnl': h.get('pnl'), 'type': h.get('type'),
                                       'device': _socket.gethostname()})
                known.add(key)
                added = True
            if added:
                tmp = AUTO_LIQ_FILE + '.tmp'
                with open(tmp, 'w', encoding='utf-8') as f:
                    json.dump(self._auto_liq, f, ensure_ascii=False, indent=1)
                os.replace(tmp, AUTO_LIQ_FILE)
        except Exception as e:
            print(f"강제청산 기록 동기화 실패: {e}")

    def _liq_block_until(self, ticker, side):
        """이 코인·방향이 최근 강제청산돼 아직 차단 중이면 해제 시각(epoch), 아니면 0."""
        if not AUTO_LIQ_BLOCK_H:
            return 0
        self._sync_auto_liq()
        until = 0
        for r in self._load_auto_liq(all_devices=True) + self._auto_liq:
            if r.get('ticker') != ticker or r.get('side') != side:
                continue
            try:
                ts = time.mktime(time.strptime(str(r.get('exit_time'))[:19], '%Y-%m-%d %H:%M:%S'))
            except Exception:
                continue
            until = max(until, ts + AUTO_LIQ_BLOCK_H * 3600)
        return until if until > time.time() else 0

    def _load_auto_pos(self):
        self._auto_pos_read_error = False
        self._auto_pos_dirty = False
        try:
            with open(AUTO_POS_FILE, 'r', encoding='utf-8') as f:
                d = json.load(f)
            if not isinstance(d, dict) or any(not isinstance(info, dict) for info in d.values()):
                raise ValueError('자동진입 파일 형식 오류')
            return d
        except FileNotFoundError:
            return {}
        except Exception as e:
            self._auto_pos_read_error = True
            print(f"자동진입 포지션 읽기 실패: {e}")
            return {}

    def _save_auto_pos(self):
        self._auto_pos_dirty = True
        tmp = None
        try:
            # Preserve a malformed source for recovery before the first replacement.
            if self._auto_pos_read_error and not getattr(self, '_auto_pos_corrupt_saved', False) and os.path.exists(AUTO_POS_FILE):
                import shutil
                bak = f"{AUTO_POS_FILE}.corrupt-{time.time_ns()}.bak"
                shutil.copyfile(AUTO_POS_FILE, bak)
                self._auto_pos_corrupt_saved = True
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                             dir=os.path.dirname(os.path.abspath(AUTO_POS_FILE)),
                                             prefix='.auto_entry_positions.', delete=False) as f:
                tmp = f.name
                json.dump(self._auto_pos, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, AUTO_POS_FILE)
            self._auto_pos_dirty = False
            # Keep 'unknown' badges this session if historical metadata was unreadable.
            return True
        except Exception as e:
            print(f"자동진입 포지션 저장 실패: {e}")
            return False
        finally:
            if tmp and os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass

    def _auto_close_check(self):
        # Keep timers on missing snapshots; only close the matching entry, not a replacement.
        if self._auto_pos_dirty:
            self._save_auto_pos()
        if self._position_reset_pending or not self._auto_pos or not self._account:
            return
        now = time.time()
        snap_time = self._entry_epoch(self._account[1])
        if snap_time is None or not -2 <= now - snap_time <= 30:
            return
        pos_map = {p['ticker']: p for p in self._account[2]}
        changed = False
        take_profit_pct = short_tuning(_fallback_dir)[1]
        for t, info in list(self._auto_pos.items()):
            p = pos_map.get(t)
            if t in self._auto_closing or not p or not self._auto_pos_matches(p, info):
                continue
            if not info.get('entry_time'):
                info['entry_time'] = p['entry_time']
                changed = True
            h = float(info.get('hold_h', 0) or 0)
            price, mark, leverage = p.get('entry_price', 0), p.get('current_price', 0), p.get('leverage', 0)
            exit_hit = False
            if (take_profit_pct > 0 and info.get('ex') == 'binance' and info.get('side') == 'short'
                    and p.get('entry_source') != 'manual'
                    and all(isfinite(value) and value > 0 for value in (price, mark, leverage))):
                net_roi = ((price - mark) / price * 100 - BINANCE_V3_ROUND_TRIP_COST_PRICE_PCT) * leverage
                if net_roi >= take_profit_pct - 1e-9:
                    exit_hit = True
                    info['close_reason'] = f"순익절({net_roi:.1f}%, 목표 {take_profit_pct:g}%)"
            # [2026-11-26 수동, 사용자 요청] 수익 유지 컷 — 최대 이익(best, 가격 %)을 기억했다가 GIVE%p 되돌리면 정리
            if not exit_hit and AUTO_TRAIL_ON:
                p = pos_map.get(t)
                if p and p.get('entry_price', 0) > 0 and p.get('current_price', 0) > 0:
                    ep, cp = p['entry_price'], p['current_price']
                    gain = ((ep - cp) / ep if p.get('position_type') == 'short' else (cp - ep) / ep) * 100
                    best = float(info.get('best', 0) or 0)
                    if gain > best + 0.1:
                        info['best'] = round(gain, 2)
                        if int(gain * 2) != int(best * 2):   # 0.5%p 오를 때마다만 파일 저장
                            changed = True
                        best = gain
                    if best >= AUTO_TRAIL_ACT_PCT and gain <= best - AUTO_TRAIL_GIVE_PCT:
                        exit_hit = True
                        info['close_reason'] = f"수익유지(최대 {best:.1f}% → {gain:.1f}%)"
            # [2026-12-17] 바이낸스 자동 숏은 가격 손절 없음(열려 있는 포지션 포함) — 1년 백테스트 327건: 20% 손절 시 +$837 → +$442
            stop = 0 if info.get('ex') == 'binance' and info.get('side') == 'short' else float(info.get('stop', 0) or 0)
            if not exit_hit and stop > 0 and p and p.get('entry_price', 0) > 0 and p.get('current_price', 0) > 0:
                ep, cp = p['entry_price'], p['current_price']
                gain = ((ep - cp) / ep if p.get('position_type') == 'short' else (cp - ep) / ep) * 100
                if gain <= -stop:
                    exit_hit = True
                    info['close_reason'] = f"손절({gain:.1f}%)"
            if not exit_hit and (h <= 0 or now - info.get('t', now) < h * 3600):
                continue
            try:
                cmd_id = send_command('close_tracked', t, position_type=info['side'],
                                      exchange=info.get('ex', self.current_exchange),
                                      entry_price=price if exit_hit else 0,
                                      expected_entry_time=info['entry_time'])
            except Exception as e:
                self._auto_log(info.get('ex', ''), t, info.get('side', ''), "fail", f"정리 명령 실패: {e}", action='close')
                continue
            self._auto_closing.add(t)
            self._cfg(self.auto_entry_status, text=(f"{t} {info.get('close_reason', '')} — 정리 요청…" if exit_hit else f"{t} {h:g}h 경과 — 정리 요청…"), fg="#c9a800")
            self._auto_close_wait(cmd_id, t, info, tries=16)
        if changed:
            self._save_auto_pos()

    def _auto_close_wait(self, cmd_id, t, info, tries):
        res = find_result(cmd_id)
        if res or tries <= 0:
            status, msg = res if res else ('fail', '서버 응답 없음')
            ok = status == 'ok'
            self._auto_log(info.get('ex', ''), t, info.get('side', ''), "ok" if ok else "fail",
                           (f"{info['close_reason']} 자동정리: {msg}" if info.get('close_reason') else f"{float(info.get('hold_h', 0)):g}h 자동정리: {msg}"), action='close')
            self._cfg(self.auto_entry_status,
                      text=f"{time.strftime('%H:%M')} {t} {'자동정리' if ok else '정리 실패'}",
                      fg="#2f7fbf" if ok else "#e04040")
            self._auto_closing.discard(t)
            if ok and self._auto_pos.get(t) is info:
                self._auto_pos.pop(t, None)
                self._save_auto_pos()
            elif not ok:
                info.pop('close_reason', None)
            return
        self.root.after(500, lambda: self._auto_close_wait(cmd_id, t, info, tries - 1))

    def _write_auto_diagnostics(self, ex, rows, decisions, batch_reason):
        try:
            now = datetime.now()
            timestamp = now.strftime('%Y-%m-%d %H:%M:%S')
            device = re.sub(r'[^A-Za-z0-9_-]', '_', _socket.gethostname() or 'unknown')
            path = os.path.join(SCRIPT_DIR, f'auto_entry_diagnostics_{device}_{now:%Y%m%d}.csv')
            entries = [(row.get('_auto_diag', ('',) * len(AUTO_DIAG_SNAPSHOT_FIELDS)),
                        *decisions.get(row['ticker'], ('', ''))) for row in (rows or ())]
            key = (now.date(), batch_reason, tuple(entries))
            if not hasattr(self, '_auto_diag_last'):
                self._auto_diag_last = {}
            if self._auto_diag_last.get(ex) == key:
                return
            with open(path, 'a', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                if file.tell() == 0:
                    writer.writerow(('time', 'device', 'pid', 'client_source_id', 'exchange',
                                     'batch_reason', *AUTO_DIAG_SNAPSHOT_FIELDS, 'client_signal', 'decision'))
                prefix = (timestamp, device, os.getpid(), CLIENT_SOURCE_ID, ex, batch_reason)
                writer.writerows((*prefix, *snapshot, signal, decision) for snapshot, signal, decision in
                                 (entries or [(('',) * len(AUTO_DIAG_SNAPSHOT_FIELDS), '', '')]))
            self._auto_diag_last[ex] = key
        except Exception as e:
            print(f"자동진입 진단 기록 실패: {e}")

    def _auto_log(self, ex, t, ptype, status, msg, usd=0, lev=0, action='', *, diag=None):
        try:
            path = os.fspath(AUTO_ENTRY_LOG)
            mode = {'open_force': '잔고무시', 'open': '잔고내', 'close': '자동정리'}.get(action, '')
            row = (time.strftime('%Y-%m-%d %H:%M:%S'), ex, t, ptype, usd or '', lev or '', mode, status, msg)
            locked = False
            version = 9
            try:
                try:
                    locked = _AUTO_LOG_LOCK.acquire(timeout=1)
                    # 대기 시간이 지나도 기존 로그의 헤더와 같은 열 수로 기록한다.
                    if locked or os.path.isfile(path):
                        version = _auto_log_version(path)
                except Exception as e:
                    print(f"자동진입 기록 9열로 유지: {e}")
                extra = tuple((diag or {}).get(field, '') for field in _AUTO_LOG_EXTRA)
                bt = tuple((diag or {}).get(key, '') for key in _BT_RULE_FIELDS)
                if version == 22:
                    _append_auto_log(path, _AUTO_LOG_FIELDS + _AUTO_LOG_EXTRA + _BT_RULE_FIELDS, row + extra + bt)
                elif version == 17:
                    _append_auto_log(path, _AUTO_LOG_FIELDS + _AUTO_LOG_EXTRA, row + extra)
                else:
                    _append_auto_log(path, _AUTO_LOG_FIELDS, row)
                    sidecar = os.path.splitext(path)[0] + '.sg.csv'
                    try:
                        _append_auto_log(sidecar, _AUTO_LOG_SG_FIELDS, row[:4] + (status,) + extra)
                    except Exception as e:
                        print(f"자동진입 진단 별도 기록 실패: {e}")
                if version != 22:
                    try:
                        sidecar = os.path.splitext(path)[0] + '.bt.csv'
                        _append_auto_log(sidecar, _AUTO_LOG_BT_FIELDS, row[:4] + (status,) + bt)
                    except Exception as e:
                        print(f"백테스트 진단 별도 기록 실패: {e}")
            finally:
                if locked:
                    _AUTO_LOG_LOCK.release()
        except Exception as e:
            print(f"자동진입 기록 실패: {e}")

    def _load_prob_filter(self):
        try:
            with open(PROB_FILTER_FILE, 'r', encoding='utf-8') as f:
                return bool(json.load(f).get('on', True))
        except Exception:
            return True

    def _toggle_prob_filter(self):
        self.prob_filter_on = not self.prob_filter_on
        try:
            with open(PROB_FILTER_FILE, 'w', encoding='utf-8') as f:
                json.dump({'on': self.prob_filter_on}, f)
        except Exception as e:
            print(f"확률필터 설정 저장 실패: {e}")
        self._highlight_prob_filter_button()
        self._market_mtime = None  # 다음 폴링(1초 안)에 스냅샷 다시 읽어서 새 설정으로 렌더

    def _highlight_prob_filter_button(self):
        if self.prob_filter_on:
            self._cfg(self.btn_prob_filter, text="확률필터 ON", bg="#2f7fbf", fg="white")
        else:
            self._cfg(self.btn_prob_filter, text="확률필터 OFF", bg="#555555", fg="white")

    def _highlight_filter_button(self):
        """필터가 하나라도 활성화돼있으면 버튼을 눈에 띄게 바꿔서, 지금 코인 목록이
        걸러진 상태라는 걸 잊지 않게 한다."""
        active = any(f_.get("enabled", True) for f_ in self.filter_conditions)
        if active:
            n = sum(1 for f_ in self.filter_conditions if f_.get("enabled", True))
            self._cfg(self.btn_filter, text=f"필터 ({n})", bg="#c77d1a", fg="white")
        else:
            self._cfg(self.btn_filter, text="필터", bg="#555555", fg="white")

    def open_custom_condition_dialog(self):
        """[2026-07-21 추가] 사용자 정의 조건식(커스텀 알림) 관리 창. C스타일(&&, ||, !)
        조건식을 등록하면 매 폴링마다 전 코인에 대해 평가해서, 맞는 코인은 지정한 색으로
        카드가 칠해지고(항상) 디스코드 알림도 뜬다(알림여부 체크 시). 서버는 안 건드리고
        클라이언트가 이미 읽고 있는 지표값만으로 전부 처리한다(_render_table에서 평가)."""
        win = tk.Toplevel(self.root)
        win.title("커스텀 조건식")
        # [2026-08-05 수정] 예전엔 480px 고정폭이라 OR로 여러 줄 묶은 긴 조건식이
        # 좁은 칸에 계속 줄바꿈돼서 읽기 힘들었다 — 화면 크기에 비례하게 바꿈
        # (거래기록 창 등 다른 팝업이랑 같은 방식). 최소 700px은 보장.
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        win_w = max(700, int(screen_w * 0.55))
        win_h = int(screen_h * 0.85)
        win_x = (screen_w - win_w) // 2
        win_y = (screen_h - win_h) // 2
        win.geometry(f"{win_w}x{win_h}+{win_x}+{win_y}")
        win.resizable(True, True)

        self._cond_color = "#ffcc00"

        top = tk.Frame(win)
        top.pack(fill="x", padx=10, pady=(10, 4))

        color_btn = tk.Button(top, width=3, bg=self._cond_color)
        def pick_color():
            c = colorchooser.askcolor(color=self._cond_color, parent=win, title="조건 색상 선택")
            if c and c[1]:
                self._cond_color = c[1]
                color_btn.config(bg=self._cond_color)
        color_btn.config(command=pick_color)
        color_btn.pack(side="left", padx=(0, 6))

        expr_entry = tk.Entry(top, font=("Consolas", 11))
        expr_entry.pack(side="left", fill="x", expand=True, padx=(0, 6))

        def register():
            expr = expr_entry.get().strip()
            ok, err = validate_condition_expr(expr)
            if not ok:
                messagebox.showwarning("조건식 오류", err, parent=win)
                return
            cond = {"id": f"c{int(time.time()*1000)}", "expr": expr, "color": self._cond_color,
                     "enabled": True, "alert": False}
            self.custom_conditions.append(cond)
            save_custom_conditions(self.custom_conditions)
            expr_entry.delete(0, tk.END)
            refresh_list()

        tk.Button(top, text="등록", command=register, bg="#3a7a5a", fg="white",
                  font=("Arial", 10, "bold"), padx=10).pack(side="left")

        tk.Label(win, text="지표 버튼을 누르면 조건식 입력칸에 삽입됩니다. "
                            "연산자는 직접 타이핑: && || ! == != < > <= >= ( )\n"
                            "코인명 비교는 따옴표로: ticker=='xrp' (대소문자 구분 안 함)",
                 font=("Arial", 9), fg="#666666", justify="left", wraplength=win_w-30, anchor="w").pack(
            fill="x", padx=10, pady=(0, 6))

        grid = tk.Frame(win)
        grid.pack(fill="x", padx=10)
        cols = 3
        for i, (name, label) in enumerate(CONDITION_INDICATORS):
            r, c = divmod(i, cols)
            b = tk.Button(grid, text=label, font=("Arial", 9), padx=4, pady=2,
                          command=lambda n=name: expr_entry.insert(tk.INSERT, n))
            b.grid(row=r, column=c, sticky="ew", padx=2, pady=2)
        for c in range(cols):
            grid.grid_columnconfigure(c, weight=1)

        # ============================================================
        # [2026-07-23 추가] 일괄 등록 — 조건식 미리 여러 개(예: 조건 마이닝 결과) 갖고
        # 있을 때, 한 줄에 하나씩 붙여넣으면 전부 OR(||)로 묶어서 "조건 하나"로 등록한다.
        # 색상도 하나만 고르면 그 묶음 전체가 같은 색으로 카드에 표시된다.
        # ============================================================
        tk.Label(win, text="여러 줄 붙여넣기 — 줄바꿈된 조건들을 OR로 묶어 한 번에 등록",
                 font=("Arial", 10, "bold"), fg="#1a4a7a").pack(anchor="w", padx=10, pady=(10, 2))

        bulk_top = tk.Frame(win)
        bulk_top.pack(fill="x", padx=10)
        self._bulk_color = "#3a7a5a"
        bulk_color_btn = tk.Button(bulk_top, width=3, bg=self._bulk_color)
        def pick_bulk_color():
            c = colorchooser.askcolor(color=self._bulk_color, parent=win, title="묶음 색상 선택")
            if c and c[1]:
                self._bulk_color = c[1]
                bulk_color_btn.config(bg=self._bulk_color)
        bulk_color_btn.config(command=pick_bulk_color)
        bulk_color_btn.pack(side="left", padx=(0, 6))
        tk.Label(bulk_top, text="이 묶음 전체에 적용할 색상", font=("Arial", 9),
                 fg="#666666").pack(side="left")

        bulk_text = tk.Text(win, height=6, font=("Consolas", 9), wrap="none")
        bulk_text.pack(fill="x", padx=10, pady=(4, 4))
        bulk_text.insert("1.0", "rsi < 30 && bb_percent < 20\nrsi > 70 && bb_percent > 80")

        def register_bulk():
            raw = bulk_text.get("1.0", tk.END)
            # 끝에 쉼표 붙은 줄(리스트/CSV에서 복붙할 때 흔함)은 자동으로 떼어낸다 —
            # 안 떼면 "(조건,)"이 파이썬 튜플이 돼서 내용과 무관하게 항상 참으로 취급돼
            # "모든 코인이 다 걸리는" 버그가 생긴다(실제로 겪은 사례).
            lines = [ln.strip().rstrip(',').strip() for ln in raw.splitlines() if ln.strip()]
            if not lines:
                messagebox.showwarning("경고", "붙여넣은 조건식이 없습니다.", parent=win)
                return
            bad = []
            for i, ln in enumerate(lines, 1):
                ok, err = validate_condition_expr(ln)
                if not ok:
                    bad.append(f"{i}번째 줄: {err}\n  → {ln}")
            if bad:
                messagebox.showwarning("조건식 오류",
                                        f"{len(bad)}개 줄에 문제가 있습니다. 고친 뒤 다시 시도하세요:\n\n" +
                                        "\n\n".join(bad[:5]) +
                                        (f"\n\n...외 {len(bad)-5}개 더" if len(bad) > 5 else ""),
                                        parent=win)
                return
            combined = " || ".join(f"({ln})" for ln in lines)
            ok, err = validate_condition_expr(combined)
            if not ok:
                messagebox.showwarning("조건식 오류", f"묶은 결과가 유효하지 않습니다: {err}", parent=win)
                return
            cond = {"id": f"c{int(time.time()*1000)}", "expr": combined, "color": self._bulk_color,
                     "enabled": True, "alert": False}
            self.custom_conditions.append(cond)
            save_custom_conditions(self.custom_conditions)
            messagebox.showinfo("등록 완료", f"{len(lines)}개 조건을 OR로 묶어 한 개로 등록했습니다.", parent=win)
            refresh_list()

        tk.Button(win, text=f"일괄등록 (OR로 묶기)", command=register_bulk, bg="#7a4aa0", fg="white",
                  font=("Arial", 10, "bold"), padx=10).pack(anchor="w", padx=10, pady=(0, 8))

        # ============================================================
        # [2026-07-23 추가] txt로 전체 내보내기/가져오기 — 조건식+색상+사용여부+알림여부까지
        # 전부 보존해서 한 파일로 백업하거나 다른 기기로 옮길 수 있게 한다.
        # 형식: 한 줄에 조건 하나, 탭으로 구분 — 색상\t사용여부\t알림여부\t조건식
        # ============================================================
        def export_conditions():
            if not self.custom_conditions:
                messagebox.showinfo("내보내기", "등록된 조건식이 없습니다.", parent=win)
                return
            path = filedialog.asksaveasfilename(
                parent=win, defaultextension=".txt",
                initialfile=f"custom_conditions_{time.strftime('%Y%m%d_%H%M%S')}.txt",
                filetypes=[("Text files", "*.txt")])
            if not path:
                return
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write("# 커스텀 조건식 내보내기\n")
                    f.write("# 형식: 색상\\t사용여부(1/0)\\t알림여부(1/0)\\t조건식\n")
                    for cond in self.custom_conditions:
                        f.write(f"{cond['color']}\t{1 if cond.get('enabled', True) else 0}\t"
                                f"{1 if cond.get('alert', False) else 0}\t{cond['expr']}\n")
                messagebox.showinfo("내보내기 완료", f"{len(self.custom_conditions)}개 조건식을 저장했습니다.\n{path}", parent=win)
            except Exception as e:
                messagebox.showerror("오류", f"저장 실패: {e}", parent=win)

        def import_conditions():
            path = filedialog.askopenfilename(parent=win, filetypes=[("Text files", "*.txt")])
            if not path:
                return
            try:
                with open(path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
            except Exception as e:
                messagebox.showerror("오류", f"파일 읽기 실패: {e}", parent=win)
                return
            added, bad = 0, []
            for i, raw in enumerate(lines, 1):
                line = raw.rstrip("\n")
                # [2026-07-29 버그수정] "#"으로 시작하면 주석으로 건너뛰던 로직이 색상 hex코드
                # (예: #2eaa4a)로 시작하는 정상 데이터 줄까지 전부 주석으로 오인해서 매번
                # "0개 불러옴"이 되던 버그가 있었다 — 주석은 "# "(해시+공백)처럼 뒤에 공백이
                # 오는 경우만 걸러내도록 고쳤다(hex코드는 "#" 바로 뒤에 공백 없이 숫자/글자).
                if not line.strip() or line.startswith("# "):
                    continue
                parts = line.split("\t")
                if len(parts) != 4:
                    bad.append(f"{i}번째 줄: 형식 오류(탭 4개 구간이 아님)")
                    continue
                color, enabled_s, alert_s, expr = parts
                expr = expr.strip()
                ok, err = validate_condition_expr(expr)
                if not ok:
                    bad.append(f"{i}번째 줄: {err}")
                    continue
                self.custom_conditions.append({
                    "id": f"c{int(time.time()*1000)}_{added}", "expr": expr, "color": color.strip() or "#ffcc00",
                    "enabled": enabled_s.strip() == "1", "alert": alert_s.strip() == "1",
                })
                added += 1
            if added:
                save_custom_conditions(self.custom_conditions)
                refresh_list()
            msg = f"{added}개 조건식을 불러왔습니다."
            if bad:
                msg += f"\n\n실패 {len(bad)}개:\n" + "\n".join(bad[:8]) + (f"\n...외 {len(bad)-8}개" if len(bad) > 8 else "")
            messagebox.showinfo("가져오기 완료", msg, parent=win)

        io_row = tk.Frame(win)
        io_row.pack(fill="x", padx=10, pady=(0, 4))
        tk.Button(io_row, text="📤 전체 내보내기(txt)", command=export_conditions,
                  font=("Arial", 9), padx=8).pack(side="left", padx=(0, 6))
        tk.Button(io_row, text="📥 가져오기(txt)", command=import_conditions,
                  font=("Arial", 9), padx=8).pack(side="left")

        def delete_all_conditions():
            if not self.custom_conditions:
                return
            if not messagebox.askyesno("전체 삭제", f"등록된 조건식 {len(self.custom_conditions)}개를 전부 삭제할까요?", parent=win):
                return
            self.custom_conditions.clear()
            save_custom_conditions(self.custom_conditions)
            refresh_list()

        tk.Button(io_row, text="🗑 전체 삭제", command=delete_all_conditions, fg="white", bg="#cc4444",
                  font=("Arial", 9), padx=8).pack(side="right")

        tk.Label(win, text="등록된 조건식", font=("Arial", 11, "bold")).pack(
            anchor="w", padx=10, pady=(4, 2))

        list_canvas = tk.Canvas(win, highlightthickness=0)
        list_vsb = ttk.Scrollbar(win, orient="vertical", command=list_canvas.yview)
        list_canvas.configure(yscrollcommand=list_vsb.set)
        list_vsb.pack(side="right", fill="y")
        list_canvas.pack(side="top", fill="both", expand=True, padx=(10, 0), pady=(0, 10))
        list_inner = tk.Frame(list_canvas)
        win_id = list_canvas.create_window((0, 0), window=list_inner, anchor="nw")
        list_inner.bind("<Configure>", lambda e: list_canvas.configure(scrollregion=list_canvas.bbox("all")))
        list_canvas.bind("<Configure>", lambda e: list_canvas.itemconfig(win_id, width=e.width))

        def refresh_list():
            for w in list_inner.winfo_children():
                w.destroy()
            if not self.custom_conditions:
                tk.Label(list_inner, text="등록된 조건식이 없습니다.", fg="#888888",
                         font=("Arial", 10)).pack(pady=10)
                return
            for idx, cond in enumerate(self.custom_conditions):
                row = tk.Frame(list_inner, bd=1, relief="solid", bg="#f7f7f7")
                row.pack(fill="x", pady=3, padx=2)
                swatch = tk.Label(row, text="  ", bg=cond["color"], width=2)
                swatch.pack(side="left", padx=4, pady=4)

                en_var = tk.BooleanVar(value=cond.get("enabled", True))
                al_var = tk.BooleanVar(value=cond.get("alert", False))

                def on_toggle_enabled(c=cond, v=en_var):
                    c["enabled"] = v.get()
                    save_custom_conditions(self.custom_conditions)

                def on_toggle_alert(c=cond, v=al_var):
                    c["alert"] = v.get()
                    save_custom_conditions(self.custom_conditions)

                def on_delete(c=cond):
                    # [2026-10-08] 조건식이 수천 자(OR 17개 등)일 때 확인창이 화면 밖으로 커져서 버튼이
                    # 안 보여 삭제가 안 되던 문제 → 확인창엔 앞부분만 표시. 또 긴 수식 라벨이 옆 버튼을
                    # 화면 밖으로 밀어내던 문제 → 아래에서 버튼을 먼저 오른쪽에 고정(pack 순서).
                    short = c['expr'] if len(c['expr']) <= 150 else c['expr'][:150] + f"... (총 {len(c['expr'])}자)"
                    if not messagebox.askyesno("삭제 확인", f"조건식을 삭제할까요?\n{short}", parent=win):
                        return
                    if c in self.custom_conditions:
                        self.custom_conditions.remove(c)
                    save_custom_conditions(self.custom_conditions)
                    refresh_list()

                # 버튼류를 먼저 오른쪽에 고정 → 수식이 아무리 길어도 삭제 버튼이 밀려나지 않는다
                tk.Button(row, text="삭제", command=on_delete, fg="white", bg="#cc4444",
                          font=("Arial", 9), padx=6).pack(side="right", padx=4)
                tk.Checkbutton(row, text="알림", variable=al_var, bg="#f7f7f7",
                               command=on_toggle_alert, font=("Arial", 9)).pack(side="right")
                tk.Checkbutton(row, text="사용", variable=en_var, bg="#f7f7f7",
                               command=on_toggle_enabled, font=("Arial", 9)).pack(side="right")
                expr_txt = cond['expr'] if len(cond['expr']) <= 400 else cond['expr'][:400] + f"... (총 {len(cond['expr'])}자)"
                tk.Label(row, text=f"#{idx+1} {expr_txt}", font=("Consolas", 9),
                         bg="#f7f7f7", anchor="w", wraplength=max(120, win_w-230), justify="left").pack(
                    side="left", fill="x", expand=True, padx=4)

        refresh_list()

    def open_chart_for_entry(self):
        """티커 입력칸에 있는 코인의 차트를 띄운다 — 포지션 카드 클릭 시 뜨는 것과 동일한 팝업."""
        ticker = self.ticker_entry.get().strip().upper()
        if not ticker:
            messagebox.showwarning("경고", "티커를 입력하세요.")
            return
        self.show_chart_popup(ticker)

    def open_quick_entry_dialog(self):
        """[2026-07-21 추가] 빠른 입력 — 실제 거래소(바이낸스 등)에서 이미 체결한 포지션을
        페이퍼 계좌에 그대로 옮겨 등록한다. 코인/방향/레버리지/진입가/투입금액을 입력하면
        수수료·청산가를 미리 계산해서 보여주고, 등록을 누르면 그 진입가 그대로(라이브
        시세 무관) 서버에 포지션이 생성된다(서버 srv_open_manual 참고)."""
        win = tk.Toplevel(self.root)
        win.title("빠른 입력 — 포지션 직접 등록")
        win.geometry("420x460")

        tk.Label(win, text="실제로 체결된 포지션을 그대로 옮겨 등록합니다\n(진입가를 직접 지정 — 라이브 시세와 무관)",
                 font=("Arial", 10), fg="#555555", justify="left").pack(pady=(10, 6), padx=14, anchor="w")

        form = tk.Frame(win)
        form.pack(fill="x", padx=14, pady=4)

        def add_row(label_text, default=""):
            row = tk.Frame(form)
            row.pack(fill="x", pady=4)
            tk.Label(row, text=label_text, width=9, anchor="w", font=("Arial", 11)).pack(side="left")
            ent = tk.Entry(row, font=("Arial", 12))
            ent.insert(0, default)
            ent.pack(side="left", fill="x", expand=True)
            return ent

        ticker_entry = add_row("코인", self.ticker_entry.get().strip().upper())

        dir_var = tk.StringVar(value="long")
        dir_row = tk.Frame(form)
        dir_row.pack(fill="x", pady=4)
        tk.Label(dir_row, text="방향", width=9, anchor="w", font=("Arial", 11)).pack(side="left")
        tk.Radiobutton(dir_row, text="롱", variable=dir_var, value="long", font=("Arial", 11)).pack(side="left")
        tk.Radiobutton(dir_row, text="숏", variable=dir_var, value="short", font=("Arial", 11)).pack(side="left")

        lev_entry = add_row("레버리지", str(DEFAULT_LEVERAGE))
        entry_price_entry = add_row("진입가")
        amount_entry = add_row("투입금액($)")

        preview_lbl = tk.Label(win, text="값을 입력하면 수수료·청산가 미리보기가 표시됩니다.",
                                font=("Arial", 10), fg="#1a4a7a", justify="left", anchor="w")
        preview_lbl.pack(fill="x", padx=14, pady=(10, 4))

        def update_preview(*_):
            try:
                entry_price = float(entry_price_entry.get())
                amount = float(amount_entry.get())
                lev = int(lev_entry.get() or DEFAULT_LEVERAGE)
                if not all(isfinite(value) and value > 0 for value in (entry_price, amount, lev)):
                    raise ValueError
                fee = amount * lev * 0.0004  # FEE_RATE — 서버 상수와 동일 값
                notional = amount * lev
                if current_margin_mode == 'isolated':
                    liq = _isolated_liquidation_price(entry_price, lev, dir_var.get())
                    liquidation = f"신규 격리 포지션 예상 청산가: ${format_price_adaptive(liq)}"
                elif current_margin_mode == 'cross':
                    liquidation = "크로스 청산은 계좌 전체 자산과 유지증거금 기준"
                else:
                    liquidation = "계좌 스냅샷에서 마진 모드를 확인하는 중"
                preview_lbl.config(text=(f"명목가치: ${notional:,.2f}   예상 수수료: ${fee:,.2f}\n"
                                          f"{liquidation}"))
            except Exception:
                preview_lbl.config(text="값을 정확히 입력하면 미리보기가 표시됩니다.")

        for e in (lev_entry, entry_price_entry, amount_entry):
            e.bind("<KeyRelease>", update_preview)
        dir_var.trace_add("write", lambda *a: update_preview())

        def submit():
            ticker = ticker_entry.get().strip().upper()
            if not ticker:
                messagebox.showwarning("경고", "코인을 입력하세요.", parent=win)
                return
            try:
                entry_price = float(entry_price_entry.get())
                amount = float(amount_entry.get())
                lev = int(lev_entry.get() or DEFAULT_LEVERAGE)
                if not 0 < entry_price < float('inf') or not 0 < amount < float('inf') or lev <= 0:
                    raise ValueError
            except Exception:
                messagebox.showwarning("경고", "레버리지/진입가/투입금액을 정확히 입력하세요.", parent=win)
                return

            def on_success(msg):
                messagebox.showinfo("등록 완료", msg)
                if win.winfo_exists():
                    win.destroy()

            if not self._confirm_manual_entry(ticker, dir_var.get(), lev, amount, parent=win):
                return
            self._send_and_wait_callback('open_manual', on_success, ticker=ticker, amount=amount,
                                          leverage=lev, position_type=dir_var.get(), entry_price=entry_price,
                                          label="빠른입력 등록")

        btn_row = tk.Frame(win)
        btn_row.pack(fill="x", padx=14, pady=14)
        tk.Button(btn_row, text="취소", command=win.destroy, font=("Arial", 11), padx=20, pady=8).pack(side="left", padx=6)
        tk.Button(btn_row, text="등록", command=submit, bg="#7a4aa0", fg="white",
                  font=("Arial", 11, "bold"), padx=20, pady=8).pack(side="left", padx=6)

    def close_ticker(self, ticker):
        if not messagebox.askyesno("청산 확인", f"{ticker} 포지션을 청산하시겠습니까?"):
            return
        self._send_and_wait('close', ticker=ticker, label="청산")

    def _show_leverage_info(self, ticker):
        _, _, pos_list = self._account
        for p in pos_list:
            if p['ticker'] == ticker:
                messagebox.showinfo("Leverage", f"{ticker} 현재 배율: {p['leverage']}x\n(배율 변경은 신규 진입 시 설정하세요.)")
                return

    def show_help(self):
        """각 지표에 대한 설명 팝업 (스크롤 가능)"""
        if getattr(self, 'help_win', None) and self.help_win.winfo_exists():
            self.help_win.lift()
            return
        self.help_win = tk.Toplevel(self.root)
        self.help_win.title("지표 설명")
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.help_win.geometry(f"{sw}x{sh}")
        canvas = tk.Canvas(self.help_win, highlightthickness=0)
        vsb = ttk.Scrollbar(self.help_win, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas)
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width))
        # 마우스 휠 — 윈도우/맥(<MouseWheel>, e.delta)과 리눅스(X11, <Button-4/5>) 둘 다 지원
        canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        canvas.bind("<Button-4>", lambda e: canvas.yview_scroll(-2, "units"))
        canvas.bind("<Button-5>", lambda e: canvas.yview_scroll(2, "units"))
        drag = {"y": 0, "top": 0.0}
        def _press(e):
            drag["y"] = e.y_root
            drag["top"] = canvas.yview()[0]
        def _motion(e):
            dy = e.y_root - drag["y"]
            h = max(canvas.winfo_height(), 1)
            ylo, yhi = canvas.yview()
            yspan = max(yhi - ylo, 0.0001)
            canvas.yview_moveto(max(0.0, min(1.0, drag["top"] - (dy / h) * yspan)))
        wrap = max(sw - 40, 200)
        fs = self.ui_font_base
        helps = [
            ("구조", "이 앱은 주문 전용입니다. 실시간 계산(지표/점수)과 계좌(잔고/포지션/강제청산)는 "
                    "trading_server.py 가 담당하고, 이 앱은 서버가 갱신하는 CSV를 읽어 표시하며 "
                    "주문 명령만 보냅니다. 이 앱을 꺼도 포지션은 서버가 계속 감시합니다. "
                    "서버는 빗썸·업비트·바이낸스 세 거래소를 동시에 수집·채점합니다(아래 '거래소 토글' 참고)."),
            ("거래소 토글 (빗썸/업비트/바이낸스)", "코인탭 상단의 '빗썸 | 업비트 | 바이낸스' 버튼으로 어느 거래소 시세/점수를 볼지 "
                    "고를 수 있습니다. 선택한 거래소가 코인 목록·차트·롱숏 진입·청산 명령에 그대로 적용됩니다. "
                    "단, 포지션/잔고/손익은 거래소와 무관하게 하나로 공유됩니다 — 실제 체결가가 바이낸스 "
                    "USD 마크가격 기준이라(빗썸/업비트 KRW가는 표시·채점용), 어느 탭에서 진입하든 같은 계좌를 씁니다.\n"
                    "· 바이낸스 탭(2026-11-25 개편 V3): 매일 09시 바이낸스 USDT 무기한 선물 전체에서 밈·스테이블·상장 1년 미만·"
                    "30일 내 하루 ±30% 급변·ATR 3% 이상·7일 +50% 이상을 빼고 24h 거래대금 상위 300개를 바이낸스 캔들로 채점합니다(3분마다). "
                    "확률모델은 바이낸스 데이터로 학습한 V3 모델(코인 자체 특성+BTC 흐름)이고, 판정은 상장 2년 이상 · 1h ATR 2.5% 미만 · "
                    "7일 +50% 미만 코인만 냅니다(1년 검증: 숏 327건 승률 78%, 청산 5.5%). 가격은 달러로 표시됩니다. "
                    "자동진입은 켜져 있으면 세 거래소 판정을 모두 봅니다(같은 코인을 이미 들고 있으면 건너뜀). "
                    "· 상황 탭(2026-11-26): 빗썸·업비트·바이낸스의 지금 롱/숏 진입 후보를 한 화면에 보여줍니다. "
                    "'판정 통과'는 판정이 떠 있는 코인과 자동진입 여부(가능 / 보유 중 / 상장 기간·하락장 롱·강제청산 차단 등 클라이언트 조건), "
                    "'후보인데 필터에 걸림'은 서버가 후보로 봤지만 대기시킨 코인과 걸린 필터 이름([ ] 안: 상장 기간·ATR·확률 미달·시장 반등 대기·손절차단 등)입니다. "
                    "2초마다 갱신, 줄을 누르면 아래 티커 칸에 들어갑니다."),
            # [2026-10-17] 판정 v2·확률모델·순위 탭 반영해서 앞부분 갱신(세부 설정값은 reports/SETTINGS.pdf)
            ("판정 (✅ 판정 롱/숏)", "카드에서 실제로 볼 신호는 이것 하나입니다. 2026-10-15부터 판정은 점수 누적식이 아니라 "
                    "확률모델 기준(판정 v2)입니다.\n"
                    "· 롱: 롱 후보(롱점수 또는 매집+롱조건) 중에서 24h 상승확률이 충분하고 4h 예상수익이 플러스로 "
                    "충분할 때만. 하락장이면 대기(단, 시장 전체가 24h 플러스로 반등 중이면 허용).\n"
                    "· 숏: 점수와 상관없이 모델이 4h 예상수익을 충분히 마이너스로 보고 상승확률이 낮을 때. "
                    "시장 전체가 4h 동안 크게 반등 중이면 대기.\n"
                    "· 뱃지에 2년 검증 승률이 같이 표시됩니다(롱 4h 59%, 숏 4h 66%·24h 71%, 수수료 미반영).\n"
                    "· 후보였지만 조건이 모자라면 '⏸ 대기: 롱후보(…) 4h예상 부족 / 하락장 대기 / 시장 반등 중' 처럼 이유가 뜹니다."),
            ("확률 · 4h예상", "카드 2번째 줄 끝 '확률 0.62'는 24시간 뒤 지금보다 오를 확률, 순위 탭의 '기대4h'는 "
                    "앞으로 4시간 동안 40종목 평균보다 얼마나 더 오를지(시장 대비 %) 예측값입니다. "
                    "PC가 2년치 1시간봉으로 하루 한 번 이상 자동 학습하고, 다른 기기는 git pull로 같은 모델을 받습니다. "
                    "지금 시점까지의 지표만 쓰는 예측이라 24h·3일 등락 칸(지난 등락)과는 다릅니다."),
            ("확률필터 ON/OFF 버튼", "ON(기본)이면 서버가 확률모델로 걸러낸 판정을, OFF면 걸러내기 전 원래 판정을 보여줍니다. "
                    "화면 표시만 바뀌고 서버 판정·수집 로그는 그대로입니다. 기기마다 따로 기억됩니다."),
            ("자동진입 설정", "코인탭과 예측탭에서 같은 설정 창을 엽니다. '일반 자동진입'과 '예측 자동진입'을 각각 켤 수 있습니다. "
                    "두 방식은 증거금·레버리지·잔고 모드·진입 제한·자동 정리 설정을 함께 사용합니다. "
                    "'하락장이면 롱 자동진입 안 함'을 켜면 바이낸스 시장 레짐이 하락장일 때 롱을 건너뜁니다. "
                    "'강한 숏 2배'를 켜면 조건을 충족한 숏의 증거금을 늘립니다. 켜는 순간 이미 떠 있던 신호는 건너뛰고, "
                    "같은 코인에 포지션이 있으면 건너뜁니다. 바이낸스 선물에 없는 코인(카드의 '선물 미상장')은 롱·숏 모두 자동진입하지 않습니다. 잔고 제한은 충전된 잔고 안에서만(부족하면 건너뜀), "
                    "잔고 무시는 부족해도 강제로 들어가서 잔고가 마이너스가 될 수 있습니다. 클라이언트가 켜져 있을 때만 "
                    "동작하고, 결과는 버튼 옆과 auto_entry_log.csv에 남습니다. 공통 보유 시간과 가격 손절을 설정할 수 있습니다. "
                    "자동진입으로 산 포지션만 정리하며, 클라이언트가 꺼져 있다가 켜지면 시간이 지난 것부터 바로 정리합니다. "
                    "기기마다 따로 기억됩니다."),
            ("순위 탭", "서버 최종 롱·숏 판정이 있고 4h 시장 대비 예상 등락률이 계산된 코인을 방향별 최대 10개 표시합니다. "
                    "롱은 높은 순, 숏은 낮은 순입니다. 해당 방향에 후보가 없으면 대기로 표시됩니다. "
                    "줄을 누르면 티커가 입력됩니다."),
            ("카드 테두리·뱃지", "🟢 초록 테두리=판정 롱 | 🔴 빨강 테두리=판정 숏 | 🟡 노랑=점수는 넘었지만 판정 대기 | "
                    "🔵 파랑/🟣 보라=매집/분산 점수만 높음(단독으로는 진입 근거 아님). "
                    "첫 줄 오른쪽 '롱 mm-dd hh:mm~'은 그 판정이 처음 켜진 시각. "
                    "'권장≤Nx'는 청산선이 평소 변동폭의 5배 밖에 오도록 계산한 최대 레버리지 — 진입 시 이보다 높으면 확인창이 뜹니다. "
                    "🔥 뱃지=숏 청산위험(변동성 큼·이미 많이 오름) 또는 바이낸스 선물 미상장 코인. "
                    "조건식 색이 진한 카드는 글자가 자동으로 흰색으로 바뀝니다. "
                    "롱(초록) 조건식은 1년 검증에서 승률이 낮아 카드 색칠을 하지 않습니다(목록에는 남아 있음). "
                    "연파랑 배경 + '👀 관찰 롱'은 펀딩 음수·RSI 35 미만·BTC 1시간봉이 120EMA 위일 때 뜨는 관찰용 표시로, "
                    "판정·자동진입과 상관없는 참고용입니다. 조건식 창에서 btc_up(BTC 추세, 위=1)도 쓸 수 있습니다."),
            ("카드 색깔(점수 기준, 참고)", "🟢 초록=롱 신호(long_score≥컷) | 🔴 빨강=숏 신호(short_score≥컷) | "
                        "🔵 파랑=매집(prepump_score≥80) | 🟣 보라=분산(preshort_score≥80) | "
                        "🟡 노랑=관심(65점은 넘었지만 진입 컷 미달, 참고만 할 것) | 흰색=신호 없음. "
                        "롱/숏이 매집/분산보다 우선순위 높음(둘 다 해당하면 롱/숏 색이 뜸). "
                        "판정이 나오면 테두리는 위 '카드 테두리·뱃지' 기준으로 덮어씁니다. "
                        "아래 롱/숏 Score·매집·분산 설명은 판정 '후보'를 고르는 점수에 대한 것입니다."),
            ("현재가 / 24시간 변동률", "바이낸스 선물 최종 체결가(USD) 기준. 괄호 안은 현재 선택된 거래소의 "
                    "원화 실시간 가격이고, 그 앞의 %는 24시간 변동률입니다(빗썸은 자체 24h 변동률 필드, "
                    "업비트는 전일 종가 대비 변동률). 바이낸스 미상장 코인은 N/A로 표시. 두 가격 차이는 김치프리미엄."),
            ("RSI", "상대강도지수(0~100). 30 이하 과매도(롱 유리), 70 이상 과매수(숏 유리). "
                    "괄호 안은 5캔들 전 대비 변화량(RSI△). 표시용이면서, 이제 '가격위치' 세부점수의 "
                    "반전가드에도 실제로 쓰입니다 — RSI가 이미 반대로 꺾이기 시작한 순간이면 그 구간 "
                    "만점을 안 줍니다(아래 '롱/숏 Score'의 RSI 반전가드 참고, 2026-07-19 추가)."),
            ("BB%", "볼린저밴드 폭 대비 가격 위치. 0%=하단 밴드, 100%=상단 밴드. "
                    "마이너스면 하단 밴드 아래로 이탈(극단적 과매도→롱 유리), "
                    "100% 초과면 상단 이탈(극단적 과매수→숏 유리)."),
            ("VolZ", "거래량 Z-스코어. 최근 20캔들 평균 대비 현재 캔들 거래량이 얼마나 튀는지. "
                     "롱/숏 Score 반영(2026-07-19 6단계 세분화): 3.5↑→15 / 2.5↑→13 / 2.0↑→11 / "
                     "1.5↑→8 / 1.2↑→5 / 그 외→3."),
            ("CVD", "누적 볼륨 델타(최근 2시간, OHLCV 추정). +면 매수세 우위, -면 매도세 우위. "
                    "롱/숏 Score에서는(2026-07-19 세분화) 방향 일치 여부뿐 아니라 거래량 대비 "
                    "강도까지 5단계로 채점됩니다(강한 일치 15 ~ 반대방향 0)."),
            ("30m%", "최근 30분간 가격 변동률(표시값은 순수 30분 기준 그대로). 롱/숏 Score의 "
                     "'모멘텀' 세부점수는(2026-07-19부터) 5분 40%+15분 30%+30분 30% 가중평균을 "
                     "쓰기 시작했습니다 — 5분·30분 단일값보다 신호가 덜 튐. 매집/분산 점수는 "
                     "그대로 순수 30분값을 씁니다."),
            ("ATR%", "1시간봉 기준 평균 변동폭(현재가 대비 %). v3에서는 등급 점수가 아니라 "
                     "24h거래대금과 묶어 '최소 유동성 필터'로만 쓰인다(통과 시 5점, 미통과 0점). "
                     "전 코인 평균 ATR%로 진입 컷과 시장 레짐(아래 참고)도 자동 조정됨(추세장 70 / 보통 75 / 횡보장 80)."),
            ("OI%", "미체결약정 1시간 변동률. 숏: ΔOI≥3%→15점, ≥1%→7점, 그 외 0점. "
                    "롱은 미반영(0점 고정) — 실측상 OI 급증이 롱보다 오히려 하락과 상관관계가 있었음."),
            ("L/S", "바이낸스 전체 계정 롱/숏 비율. 표시용이며 현재 어떤 점수 계산에도 반영되지 않습니다 "
                    "(롱/숏 Score, 매집/분산 점수 모두 미사용 — 참고 지표로만 보세요)."),
            ("Fund", "펀딩레이트(%). +면 롱 과열, -면 숏 과열. 표시용이며 어떤 점수에도 미반영."),
            ("롱/숏 Score", f"89점 만점 → /89×100 환산. [2026-07-21] 실측 검증(총 88,343건, 그중 26,496건은 "
                          f"설계에 전혀 안 쓰인 순수 홀드아웃 기간)에서 롱과 숏의 유효 신호가 서로 달라서 "
                          f"이제 두 방향의 배점 구조 자체가 다릅니다.\n"
                          f"롱: EMA 10 + 가격위치(RSI중심) 40 + CVD 8 + VolZ 8 + 모멘텀 8 + 유동성 5 (OI 0 고정 — "
                          f"실측상 롱은 OI 급증이 오히려 하락과 상관관계).\n"
                          f"숏: 가격위치(RSI중심) 55 + EMA 3 + CVD 2 + VolZ 2 + 모멘텀 2 + 유동성 5 (OI 0 고정) — "
                          f"[2026-07-21] EMA·CVD·OI·VolZ·모멘텀이 숏 방향에서 전부 역신호(높을수록 오히려 상승)로 "
                          f"확인돼서 사실상 타이브레이커 수준까지 축소하고 가격위치로 몰았습니다(\"다 떨어진 뒤에 "
                          f"뒤늦게 진입컷 넘는\" 문제의 원인이 이거였음).\n"
                          f"가격위치(양쪽 공통 철학, RSI중심 저가매수/과매수반락형): 과매도(롱)·과매수(숏) + 반전 "
                          f"시작(rsi_delta)일 때 만점. L/S·Funding은 계속 노이즈 유발로 제외.\n"
                          f"추세소진 페널티: 직전 10캔들 동안 이미 크게 움직였으면(롱+10%↑/숏-10%↓ 등) 최대 -25점.\n"
                          f"조합보정(콤보): 롱만 유지(가격위치강세+OI감소/CVD동조/VolZ강세 시 가점) — 숏 콤보는 "
                          f"홀드아웃 재검증에서 재현 안 돼 비활성화.\n"
                          f"과열 상한 캡: 7개 항목 중 5개 이상이 90%+ 만점이면 최종점수 45점 강제 제한.\n"
                          f"레짐/학습 배수: 시장상태별 자동 배수(상승·하락·횡보·고변동성) + 거래소별 실측 자동학습 "
                          f"배수(v8)가 곱해져 최종 반영됩니다.\n"
                          f"진입 컷은 시장 상태에 따라 70(추세장)~80(횡보장) 자동 조정(현재 {current_min_score}점, "
                          f"참고용 관심선 {watch_current_min_score}점). 빗썸/업비트는 컷·레짐·학습배수가 각각 독립 계산됩니다."),
            ("매집(Pre-pump)", "prepump_score v7(2026-10-12), 100점 만점, '조용한 눌림 매집' 탐지 — 12~48시간 상승 기대. "
                    "3일 등락이 낮을수록(최대 20) + 20캔들 박스 하단일수록(15) + 가격이 EMA20 아래 0.5~4%(15) "
                    "+ RSI 40 이하 우대(15) + ATR 1.5~3% 우대(10) + 하루 가격변동계수 적정구간(10). "
                    "3일 +10% 넘게 오른 코인은 감점. 하락장에서는 컷이 사실상 90으로 올라감(×0.89). "
                    f"컷 {pp_current_min_score}점 이상 파랑. 검증(12h/24h 승률): v6 52/55% → v7 71/71%(~10/4), 최근3일 84/85%. "
                    "단독 진입보다 롱 조건식(v5)과 같이 뜰 때 판정 롱."),
            ("분산(Pre-short)", "preshort_score v7(2026-10-12), 100점 만점, '과열 분산' 탐지 — 12~48시간 하락 기대. "
                    "3일 급등(최대 25) + RSI 60/70 이상(18) + 가격이 EMA20 위 2~4%+(18) + BB% 80/100 이상(12) "
                    "+ 박스 상단(8) + ATR 높을수록(9). "
                    f"컷 {pp_current_min_score}점 이상 보라. 검증: 12h/24h 70/68%(~10/4, 81건). "
                    "10배 기준 6시간 내 청산 7~17% — 카드의 권장 레버리지를 꼭 지킬 것."),
            ("Predict Score (P##)", "포지션 카드의 마진 모드·배율 옆 P##▲▼ 표시. 지금 수익(PNL)과는 완전 별개로, "
                        "'보유 방향이 앞으로도 유지될지'만 100점 만점(v2, 차감식)으로 예측한 값이다 — "
                        "가격 기울기(Slope) 30 + 가속도(Acceleration) 25 + CVD 방향일치 20 "
                        "+ EMA 방향일치 15 + Level(진입 당시 원본 점수) 10. "
                        "Slope/Accel은 점수가 아니라 '가격 자체'의 최근 변화 추세를 본다 — "
                        "기울기가 유지/가속되면 고득점, 완만해지거나 CVD가 반대로 틀면 감점. "
                        "화살표는 ▲유리한 방향 유지/▼불리하게 전환/‒횡보. 점수가 낮으면(특히 50 미만) "
                        "지금 수익이 나 있어도 우측에 PRED⚠ 경고가 뜬다 — 이건 오류가 아니라, "
                        "'수익 중일 때일수록 근거가 식어가는 걸 미리 알려주는' 게 원래 목적이다. "
                        "히스토리가 아직 안 쌓인 직후(서버/앱 재시작 직후)엔 중간값으로 보수적 처리된다."),
            ("차트 보기", "포지션 카드 탭, 또는 코인탭 하단 '차트' 버튼(티커 입력칸 값 기준)으로 차트 팝업이 "
                    "뜹니다. 시간봉 버튼: 10분/30분/1시간/2시간/6시간/12시간(2026-07-19, 10분·30분 추가). "
                    "차트의 시간봉 선택은 차트에만 적용됩니다. 점수와 자동진입은 1시간봉을 사용합니다."),
            ("기록 보기", "청산된 거래 내역을 봅니다. '청산 기록 초기화' 버튼(2026-07-19 추가)으로 이 "
                    "기록만 지울 수 있고, 보유 중인 포지션은 전혀 영향받지 않습니다(별도로 관리됨)."),
            ("카드 조작", "탭 1번: 티커 자동 입력. 더블탭: 상단 고정/해제. "
                        "고정 코인은 [코인명]으로 표시되고 항상 맨 위."),
            ("포지션 패널", "화면 하단 검은 패널. 한 번에 최대 2개 표시, 나머지는 위아래 드래그로 스크롤. "
                          "카드 탭 → 티커 자동 입력, Close 버튼 → 즉시 청산, "
                          "격리에서는 증거금 90% 손실 때 강제청산된다. 카드의 청산 위험은 그 기준을 100%로 표시하며, "
                          "70%부터 화면 상단에도 경고가 표시된다. 크로스 청산은 계좌 전체 기준이다. "
                          "정렬 버튼 옆 '전체 / 자동진입 / 사용자 진입'을 고르면 카드와 함께 위쪽 '투입'·'수익' 금액도 "
                          "그 포지션만 합쳐서 보여줌(현금·총자산은 계좌 전체)."),
        ]
        for title, desc in helps:
            t = tk.Label(inner, text=f"■ {title}", font=("Arial", fs, "bold"), anchor="w", fg="#1a5fb4")
            t.pack(fill="x", padx=8, pady=(8, 0))
            d = tk.Label(inner, text=desc, font=("Arial", max(fs - 1, 4)), anchor="w", justify="left",
                         wraplength=wrap, fg="#333333")
            d.pack(fill="x", padx=12, pady=(1, 2))
        btn_close = tk.Label(inner, text="닫기", bg="#cc0000", fg="white", font=("Arial", fs, "bold"),
                             relief="raised", bd=1, cursor="hand2", padx=10, pady=4)
        btn_close.pack(pady=12)
        btn_close.bind("<ButtonRelease-1>", lambda e: self.help_win.destroy())
        for wdg in (canvas, inner):
            wdg.bind("<ButtonPress-1>", _press, add="+")
            wdg.bind("<B1-Motion>", _motion, add="+")
        for child in inner.winfo_children():
            if child is not btn_close:
                child.bind("<ButtonPress-1>", _press, add="+")
                child.bind("<B1-Motion>", _motion, add="+")

    def safe_exit(self):
        msg = ("주문용 앱을 종료합니다.\n"
               "포지션과 잔고는 서버(trading_server.py)가 계속 관리합니다.\n\n"
               "종료하시겠습니까?")
        if messagebox.askyesno("종료", msg):
            self.root.destroy()

    def run(self):
        self.root.mainloop()


if _BT_GATE_SELF_TEST:
    # python trading_client.py --test-bt-gate [기존 auto_entry_log.csv 경로]
    from contextlib import nullcontext, redirect_stderr
    from io import StringIO
    from unittest.mock import Mock, patch

    def _test_bt_gate():
        buf = StringIO()
        sample = dict(ticker='TEST', side='SHORT', signal_ts='2026-01-01 01:00:00',
                      p_up='0.4', exp4='-0.6', listing_days='120', short_score='85', model_atr_pct='1.2')
        with patch.dict(globals(), open=Mock(return_value=nullcontext(buf)), _bt_gate_record_seen=set()), \
                patch.object(os.path, 'exists', side_effect=lambda path: bool(buf.tell())):
            _bt_gate_record(sample, 'binance', '-0.4')
            _bt_gate_record(sample, 'binance', '-0.4')
            _bt_gate_record(dict(sample, ticker='LONG', side='LONG'), 'binance', None)
            _bt_gate_record(dict(sample, ticker='UPBIT'), 'upbit', None)
            rows = list(csv.reader(StringIO(buf.getvalue())))
            assert len(rows) == 2 and tuple(rows[0]) == _BT_GATE_RECORD_FIELDS
            assert rows[1][1:] == [sample['signal_ts'], 'binance', 'TEST', 'SHORT', '0.4', '-0.6',
                                   '120.0', '85.0', '1.2', '-0.4', '1', '1', 'reference_only']
            _bt_gate_record(dict(sample, signal_ts='t2', p_up='0.5', exp4='-0.3'), 'binance', None)
            _bt_gate_record(dict(sample, ticker='ABOVE', p_up='0.51', exp4='-0.29'), 'binance', None)
            _bt_gate_record(dict(ticker='BAD', side='SHORT', p_up='nan', exp4='bad'), 'binance', None)
            rows = list(csv.reader(StringIO(buf.getvalue())))
            assert len(rows) == 5 and rows[2][11:13] == ['1', '1'] and rows[3][11:13] == ['0', '0']
            assert rows[4][5:13] == ['미확인'] * 8
            with patch.dict(globals(), AUTO_BT_GATE_CSV='denied.csv', open=Mock(side_effect=PermissionError)), \
                    redirect_stderr(StringIO()) as warnings:
                assert _bt_gate_record(dict(sample, ticker='DENIED'), 'binance', None) is None
                assert 'PermissionError' in warnings.getvalue()
                assert ('DENIED', sample['signal_ts']) not in _bt_gate_record_seen
        print('PASS (a-e) CSV, numeric values, boundaries, filters, deduplication, write failure')

        # 과거 로그에는 시장 스냅샷이 없으므로 양쪽에 동일한 상장일·보유·레짐 조건을 적용한다.
        path = sys.argv[2] if len(sys.argv) > 2 else AUTO_ENTRY_LOG
        with open(path, newline='', encoding='utf-8-sig') as f:
            samples = [r for r in csv.DictReader(f) if r['exchange'] == 'binance' and (
                (r['status'] == 'submitted' and r['message'].startswith('일반 ')) or
                (r['status'] == 'skip' and r['message'] in ('같은 방향 포지션 보유 중', '하락장 롱 제외')))]

        def replay(enabled):
            orders, skipped, output = Mock(return_value='test'), [], StringIO()
            with patch.dict(globals(), AUTO_BT_GATE_LOG_ENABLED=enabled, _bt_gate_record_seen=set(),
                            send_command=orders, _write_bt_gate_diag=Mock(), open=Mock(return_value=nullcontext(output))), \
                    patch.object(os.path, 'exists', side_effect=lambda path: bool(output.tell())):
                for r in samples:
                    client = TradingClient.__new__(TradingClient)
                    client._position_reset_pending = False
                    client._auto_primed, client._auto_opening = {'binance'}, set()
                    client._auto_seen, client._auto_last_seen = {}, {}
                    client._auto_pending_entries, client._auto_pos = {}, {}
                    client._account = None
                    client.auto_cfg = dict(on=True, usd=r['usd'] or AUTO_ENTRY_USD, lev=5, skip_bear_long=True)
                    client._write_auto_diagnostics = client._save_auto_seen = client._auto_wait = client._cfg = Mock()
                    client.auto_entry_status, client._auto_log = None, Mock()
                    client._liq_block_until = Mock(return_value=None)
                    client._snapshot_regime = Mock(return_value='하락장' if r['message'] == '하락장 롱 제외' else '중립')
                    if r['message'] == '같은 방향 포지션 보유 중':
                        client._auto_pending_entries['test'] = (r['ticker'], r['side'], 0)
                    row = dict(ticker=r['ticker'], verdict=r['side'].upper(), interval='1h',
                               signal_ts=r['time'], listing_days=120, exp4=-0.6)
                    client._auto_entry_check([row], ex='binance')
                    result = client._auto_log.call_args.args
                    assert result[3] == r['status']
                    if result[3] == 'skip':
                        assert result[4] == r['message']
                        skipped.append(result[1:5])
            assert bool(output.getvalue()) == enabled
            return orders.call_args_list, skipped

        off, on = replay(False), replay(True)
        assert off == on and on[0] and on[1]
        assert all(call.args[3] == 3 for call in on[0])
        print(f'PASS (f) ON/OFF replay: {len(on[0])} mock orders, {len(on[1])} skips')

    _test_bt_gate()
    raise SystemExit(0)


if __name__ == "__main__":
    print(f"주문용 클라이언트 시작 | 데이터 폴더: {SCRIPT_DIR}")
    if not os.path.exists(MARKET_SNAPSHOT):
        print("서버 스냅샷이 아직 없습니다. trading_server.py 를 먼저 실행하세요.")
    app = TradingClient()
    app.run()
