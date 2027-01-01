import queue
from paper_accounting import (HOUR_MS, PUBLISH_GRACE_MS, exit_commission, funding_due,
                              merged_entry_price, settle_events)  # [2026-12-17] 비용 정산
import sys
import math
import threading
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pybithumb import Bithumb
from concurrent.futures import ThreadPoolExecutor, as_completed
import queue
import os
import csv
import socket
import dns.resolver
import ssl
import requests
import re
import json
import io
import hashlib
from pathlib import Path
from strategy_rules import LOSS_ADD_ROI_PCT, short_tuning

SERVER_SOURCE_ID = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
import matplotlib
matplotlib.use("Agg")  # 헤드리스(서버/Termux) 환경 — GUI 백엔드 없이 이미지만 렌더링
import matplotlib.pyplot as plt
from collections import deque, defaultdict
try:
    import prob_model  # [2026-10-13] 24h 상승확률 모델 (없거나 실패해도 서버는 그대로 동작)
except Exception as _e:
    prob_model = None
    print(f"⚠️ prob_model 로드 실패 — 상승확률 기능 꺼짐: {_e}")

# ====================== DNS + SSL 우회 ======================
try:
    resolver = dns.resolver.Resolver(configure=False)
    resolver.nameservers = ['8.8.8.8', '8.8.4.4', '1.1.1.1']
    dns.resolver.default_resolver = resolver
    socket.setdefaulttimeout(15)
    print("✅ DNS 우회 설정 완료")
except Exception as e:
    print(f"DNS 우회 설정 실패: {e}")
requests.packages.urllib3.disable_warnings()
ssl._create_default_https_context = ssl._create_unverified_context

# ============================================================
# 설정
# ============================================================
TOP_COIN_COUNT = 40
MIN_SCORE = 50  # [2026-07-26 대폭 하향] 기본 진입 컷("일반장 진입"). 7/14~28 실측(16만행,
                 # 모멘텀 재설계 반영)으로 확인해보니 롱 점수 실측 최댓값이 66점이었다 —
                 # 예전 컷(70~80)으로는 이론상 신호가 "절대" 안 터지는 상태였다. 새 기준:
                 # 40 관심 / 45 추세장 진입 / 50 일반장 진입 / 55 횡보장(보수적 진입).
                 # score>=50 구간 실측 승률 49~54%(n=1,398~1,480, 1h/2h/4h)로 확인됨.
                 # score>=65 구간(n=14뿐)은 71~79%로 더 좋아 보이지만 표본이 너무 적어서
                 # 컷 기준으로 아직 못 씀 — v8 자동학습이 데이터 쌓이면서 계속 다듬을 것.
                 # 시장 상태(평균 ATR%)에 따라 45(추세장)~55(횡보장)로 자동 조정됨
WATCH_MIN_SCORE = 40  # [2026-07-26 하향] "관심" 참고용 하한선(위 재조정과 같은 이유).
# DISCORD_WEBHOOK_URL은 SCRIPT_DIR이 정해진 뒤(안드로이드 공용 저장소 경로 판별 후)
# DISCORD_WEBHOOK.txt에서 읽어온다 — 아래쪽 "SCRIPT_DIR 확정" 블록 바로 다음 참고.
INITIAL_BALANCE = 10000  # USD (달러 기준 계좌)
DEFAULT_LEVERAGE = 10
FEE_RATE = 0.0004
SLIPPAGE_RATE = 0.007  # [2026-07-21 조정] 0.3%→0.7% — 실제 바이낸스 체결과 비교해보니 0.3%는 낮았음
EXIT_SLIPPAGE_RATE = 0.007  # [2026-11-26 수동, 사용자 요청] 정리(청산 버튼·48h 자동정리·부분청산)할 때도 슬리피지 0.7% — 진입과 같게. 강제청산은 적용 안 함. 0이면 예전처럼 정리 슬리피지 없음

# ============================================================
# [2026-07-26 추가] 바이낸스 미상장 코인 거래 지원 — 원/달러 환율(전날 종가 기준, 실시간 아님)
# 계좌 자체는 USD 기준이라, 바이낸스 가격이 없는 코인(KRW로만 거래됨)의 손익을 USD로
# 환산해서 잔고에 반영하려면 환율이 필요하다. 하루에 한 번만 외부 API를 조회하고,
# 실패하면 마지막으로 성공한 값(최초엔 기본값)을 계속 쓴다 — 실시간 시세가 아니라
# "전날 종가" 개념이라 자주 갱신할 필요도 없고, 매매 순간마다 API를 때릴 필요도 없다.
# ============================================================
USD_KRW_RATE_FALLBACK = 1380.0  # API가 한 번도 성공 못 했을 때 쓰는 최후 기본값
_usd_krw_rate = {"value": USD_KRW_RATE_FALLBACK, "date": None}

def get_usd_krw_rate():
    """오늘 날짜 기준으로 아직 안 갱신했으면 외부 API(frankfurter.dev, 무료/키불필요)에서
    USD/KRW 환율을 가져온다. 실패해도 예외 없이 마지막 값을 반환(거래가 이 때문에 막히면
    안 되므로)."""
    today = datetime.now().date().isoformat()
    if _usd_krw_rate["date"] == today:
        return _usd_krw_rate["value"]
    try:
        resp = requests.get("https://api.frankfurter.dev/v1/latest",
                             params={"base": "USD", "symbols": "KRW"}, timeout=8)
        rate = resp.json().get("rates", {}).get("KRW")
        if rate:
            _usd_krw_rate["value"] = float(rate)
            _usd_krw_rate["date"] = today
            print(f"💱 원/달러 환율 갱신: {_usd_krw_rate['value']:.2f}원 ({today} 기준, 전날 종가)")
    except Exception as e:
        print(f"⚠️ 환율 조회 실패, 기존값({_usd_krw_rate['value']:.2f}) 유지: {e}")
    return _usd_krw_rate["value"]

# 크로스 마진 모드: 바이낸스 크로스 마진처럼, 개별 포지션 손실이 그 포지션에 배정한
# 증거금(amount)의 100%를 넘어도(-100% 초과) 계좌 전체 잔고가 버텨주는 한 그 포지션 하나만
# 따로 강제청산하지 않는다. 계좌 총자산(현금+미실현손익 합)이 바닥날 때만 청산한다.
# False로 두면 기존처럼 포지션별 격리마진(90% 손실 시 그 포지션만 강제청산) 방식으로 동작한다.
# [2026-07-21 변경] True(크로스)일 때는 페이퍼계좌 여유잔고가 넉넉하면 포지션 하나가 -50~80%
# 손실이 나도 안 죽어서, 실제 바이낸스 화면의 Liq. Price(포지션별로 진입가 대비 일정 %에서
# 뜨는 값)와 체감 청산거리가 크게 벌어지는 문제가 있었다(실측 비교: 20배 기준 실제 바이낸스
# 갭 5.12%인데 크로스모드 시뮬레이션은 여유잔고 때문에 훨씬 넓게 나옴). 포지션별로 바이낸스
# 화면 속 Liq. Price와 비슷한 거리에서 청산되게 격리마진으로 전환.
# [2026-10-08] 신호 품질 필터(12h 내내 수익권 미도달 케이스 분석 기반)
# [2026-10-11 자동] 0.9/0.7 → 1.2/0.5. 근거(독립사건, 12h 쿨다운, 9/27~10/11 데이터):
#   long>=50 24h 승률 학습 51%→57%(n=119, 초과 +0.42→+0.85%), 홀드아웃(10/8~) 60%→66%(n=38, +1.31→+2.68%),
#   12h 학습 51→56% / 홀드 62→67%, 청산(9%역행) 비율 비악화. 되돌리기: backups\20261011\trading_server.py
LONG_LOW_ATR_THRESHOLD = 1.2   # 이 ATR% 미만 코인의 롱 점수는 감산
LONG_LOW_ATR_FACTOR = 0.5
CROSS_MARGIN_MODE = False
CROSS_MARGIN_MAINTENANCE_RATIO = 0.005  # 유지증거금 비율(0.5%). 열려있는 모든 포지션 명목가치(증거금×레버리지) 합의
                                          # 이 비율만큼을 총자산이 못 채우면 청산 시작. 실거래소 유지증거금율(대략 0.4~1%)을 참고한 값.
                                          # (예전엔 고정 $0이라 총자산이 살짝만 마이너스여도 바로 청산되는 문제가 있었음 — 버퍼를 둬서 완화)
# 안드로이드(Pydroid 등)에서는 os.path.expanduser("~")가 일반 파일탐색기로는
# 안 보이는 앱 전용 내부 저장소를 가리켜서 CSV를 찾기 어렵다. 대신 이 파이썬
# 스크립트 파일이 실제로 위치한 폴더에 저장해서 어디서든 쉽게 찾을 수 있게 한다.
try:
    _fallback_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # 일부 환경(인터랙티브 실행 등)에서는 __file__이 없을 수 있어 현재
    # 작업 디렉터리(cwd)로 안전하게 폴백한다.
    _fallback_dir = os.getcwd()

# Termux 같은 환경의 SCRIPT_DIR(예: /data/data/com.termux/files/home)은
# 경로 계산 자체는 정확하지만, 그 폴더가 앱 전용 샌드박스라 일반
# 파일관리자/갤러리 앱으로는 접근이 안 돼서 "안 보인다"고 느껴진다.
# 그래서 CSV는 안드로이드 공용 저장소(Documents 폴더)에 고정 저장해서
# 어떤 파일관리자로든, PC에 USB로 연결해서든 바로 찾을 수 있게 한다.
# (termux-setup-storage로 저장소 권한을 먼저 허용해야 함)
_ANDROID_PUBLIC_DIR = "/storage/emulated/0/Documents"
_WINDOWS_PAPER_STATE = None
if os.name == "nt":
    from paper_state_paths import windows_paper_root
    _WINDOWS_PAPER_STATE = windows_paper_root()
    _ANDROID_PUBLIC_DIR = _WINDOWS_PAPER_STATE[0]
# [2026-12-15 점검 수정] 테스트 파일 이름을 프로세스마다 다르게 + 5번 재시도.
#   서버와 수집기가 거의 동시에 켜질 때 같은 '.write_test'를 서로 열고 지우다 실패하면
#   대체 경로(trading 폴더)로 빠져 빈 계좌($10,000)로 도는 문제(12/15 17:37 재시작) 방지.
#   되돌리기: backups\20261215\trading_server.py
try:
    os.makedirs(_ANDROID_PUBLIC_DIR, exist_ok=True)
    # 실제로 쓰기 가능한지 테스트 (권한 없으면 예외 발생)
    _test_path = os.path.join(_ANDROID_PUBLIC_DIR, f".write_test_{os.getpid()}")
    for _try in range(5):
        try:
            with open(_test_path, "w") as _f:
                _f.write("ok")
            os.remove(_test_path)
            break
        except OSError:
            if _try == 4:
                raise
            time.sleep(0.5)
    SCRIPT_DIR = _ANDROID_PUBLIC_DIR
    print(f"✅ 데이터 저장 위치: {SCRIPT_DIR} (공용 저장소)")
except Exception:
    if _WINDOWS_PAPER_STATE and _WINDOWS_PAPER_STATE[1]:
        raise
    # 권한이 없거나 안드로이드가 아닌 환경(Windows/Mac/일반 Linux)이면
    # 기존 방식(스크립트 폴더 또는 cwd)으로 그대로 폴백한다.
    SCRIPT_DIR = _fallback_dir
    print(f"⚠️ 공용 저장소 접근 불가, 대체 경로 사용: {SCRIPT_DIR}")

def _load_discord_webhook():
    """안드로이드 공용 문서함(또는 SCRIPT_DIR)의 DISCORD_WEBHOOK.txt에서 웹후크 URL을
    읽어온다(파일 안엔 URL만 한 줄로). 파일이 없거나 비어있으면 빈 문자열 -> 알림 기능 꺼짐."""
    for candidate_dir in (_ANDROID_PUBLIC_DIR, SCRIPT_DIR):
        path = os.path.join(candidate_dir, "DISCORD_WEBHOOK.txt")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    url = f.read().strip()
                if url:
                    print(f"✅ 디스코드 웹후크 로드됨: {path}")
                    return url
            except Exception as e:
                print(f"⚠️ DISCORD_WEBHOOK.txt 읽기 실패({path}): {e}")
    print("⚠️ DISCORD_WEBHOOK.txt를 못 찾음 — 디스코드 알림 기능 꺼짐")
    return ""

DISCORD_WEBHOOK_URL = _load_discord_webhook()
DATA_FILE = os.path.join(SCRIPT_DIR, "simulation_data_usd.csv")
PRICE_INTERVAL = 2
SCORE_INTERVAL = 10
MAX_WORKERS = 8
CHART_INTERVALS = ["10m", "30m", "1h", "2h", "6h", "12h"]  # 포지션/티커 차트 팝업 전용(계산 기준봉과는 별개)
CANDLE_INTERVAL = "1h"   # 점수와 진입 판정에 사용하는 고정 기준봉
                          # (빗썸이 2h를 직접 지원하지 않아 2h는 1h 캔들 2개를 합쳐 재구성한다)
CVD_WINDOW_CANDLES = 2   # CANDLE_INTERVAL 기준 캔들 개수(예: 1h면 최근 2시간, 6h면 최근 12시간)

# ============================================================
# [2026-07-21 추가] 사용자 정의 조건식(커스텀 알림) — 서버 쪽.
# 클라이언트(trading_client.py)의 "조건식" 창이 저장하는 것과 정확히 같은 파일을 읽는다
# (같은 폴더의 custom_conditions.json). 클라이언트는 화면 색칠(하이라이트)만 자기가
# 하고, 실제 디스코드 전송은 여기 서버가 담당한다 — 클라이언트 앱을 꺼도(서버만 켜져
# 있으면) 알림이 계속 오게 하기 위함. 평가 로직(연산자 변환, 안전 검증)은 클라이언트와
# 동일하게 맞췄다 — 둘이 서로 다르게 해석하면 안 되므로.
# ============================================================
CUSTOM_CONDITIONS_FILE = os.path.join(SCRIPT_DIR, "custom_conditions.json")
CONDITION_INDICATORS_SERVER = [
    "ticker", "rsi", "rsi_delta", "vol_z", "bb_percent", "price", "price_usd", "chg_24h",
    "cvd", "cvd_diff", "funding", "vol_24h_m", "atr_pct", "oi_change_pct", "chg_30m",
    "ls_ratio", "ema20", "ema60", "recent_pct",
    "long_score", "short_score", "prepump_score", "preshort_score",
]
_CONDITION_ALLOWED_NAMES_SERVER = set(CONDITION_INDICATORS_SERVER) | {"and", "or", "not", "True", "False"}
_CONDITION_CHAR_PATTERN_SERVER = re.compile(r'''^[a-zA-Z0-9_\s\.\+\-\*/()<>=!&|'"]*$''')  # 쉼표 제외(이유는 클라이언트 쪽 주석 참고 —
                                             # "(조건,)"이 튜플이 돼서 내용과 무관하게 항상 참이 되는 사고 방지)
_CONDITION_TOKEN_PATTERN_SERVER = re.compile(r'[a-zA-Z_][a-zA-Z0-9_]*')
_QUOTED_STRING_PATTERN_SERVER = re.compile(r"""(['"])(?:(?!\1).)*\1""")
_custom_condition_alert_cooldown = {}  # (cond_id, exchange, ticker) -> 마지막 알림 시각(초)

def _translate_condition_expr_server(expr):
    out = expr.replace('&&', ' and ').replace('||', ' or ')
    out = re.sub(r'!(?!=)', ' not ', out)
    out = re.sub(r"'([^']*)'", lambda m: "'" + m.group(1).lower() + "'", out)
    out = re.sub(r'"([^"]*)"', lambda m: '"' + m.group(1).lower() + '"', out)
    return out.strip()

def _validate_condition_expr_server(expr):
    """저장된 파일을 신뢰하지 않고 서버에서도 한 번 더 검증한다(클라이언트가 아닌
    다른 경로로 파일이 수정됐을 가능성 방어)."""
    if not expr or not expr.strip():
        return False
    if not _CONDITION_CHAR_PATTERN_SERVER.match(expr):
        return False
    stripped = _QUOTED_STRING_PATTERN_SERVER.sub('""', expr)
    for tok in _CONDITION_TOKEN_PATTERN_SERVER.findall(stripped):
        if tok not in _CONDITION_ALLOWED_NAMES_SERVER:
            return False
    try:
        compile(_translate_condition_expr_server(expr), "<condition>", "eval")
    except SyntaxError:
        return False
    return True

def _evaluate_condition_server(expr, row):
    try:
        translated = _translate_condition_expr_server(expr)
        env = {name: row.get(name) for name in CONDITION_INDICATORS_SERVER}
        env = {k: (v if v is not None else 0) for k, v in env.items()}
        env['ticker'] = str(row.get('ticker', '')).lower()
        return bool(eval(translated, {"__builtins__": {}}, env))
    except Exception:
        return False

_custom_conditions_cache = {"data": [], "loaded_at": 0.0}

def load_custom_conditions_server():
    """[2026-07-26 캐시 추가] calculate_long/short_score가 티커마다(사이클당 40개+) 이
    함수를 호출하게 됐는데, 매번 디스크에서 JSON을 다시 읽으면 I/O 부담이 크다(특히
    안드로이드 저장소). 10초 이내 재호출이면 캐시된 값을 그대로 반환한다 — 조건식은
    사용자가 등록/수정할 때만 바뀌니 10초 지연은 실사용에 지장 없다."""
    now = time.time()
    if now - _custom_conditions_cache["loaded_at"] < 10:
        return _custom_conditions_cache["data"]
    try:
        if os.path.exists(CUSTOM_CONDITIONS_FILE):
            with open(CUSTOM_CONDITIONS_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            _custom_conditions_cache["data"] = data
            _custom_conditions_cache["loaded_at"] = now
            return data
    except Exception as e:
        print(f"커스텀 조건식 로드 실패: {e}")
    _custom_conditions_cache["loaded_at"] = now  # 실패해도 10초간 재시도 스팸 방지
    return _custom_conditions_cache["data"]


def _condition_match_bonus(row_for_eval):
    """[2026-07-26 추가, 07-26 재조정] 사용자가 등록한 커스텀 조건식(custom_conditions.json,
    trading_client.py "조건식" 창과 같은 파일)에 매칭되는지 여부를 반환한다.
    실측으로 확인해보니 조건식(지표 2~3개 AND) 방식이 순수 가산식 스코어보다 승률이 훨씬
    높았다(예: 숏 조건식 4h 승률 69% vs 가산식 스코어 최고 구간 57%) — 가산식은 강한
    신호가 약한 신호들에 희석되는 반면, AND 조건은 강한 지표 몇 개가 동시에 맞을 때만
    통과되기 때문으로 해석된다.
    [처음엔 flat +20점을 시도했는데] 원점수가 낮은 애나 높은 애나 똑같이 20점을 더하다
    보니, "원래 40점대였는데 조건식 하나 맞아서 60점대로 확 뛴 애"랑 "원래도 60점대에
    가까웠던 애"가 같은 점수 구간에 섞이는 문제가 있었다. 그래서 원점수에 비례하는
    곱셈(×1.5)으로 바꿨다 — 이러면 원점수가 이미 높은 애일수록 보너스도 커져서, 조건식
    으로 검증된 고득점과 단순히 원점수만 우연히 높은 경우가 더 잘 분리된다(백테스트:
    상관계수 -0.059→-0.082로 개선, 70점 이상 구간 실측 승률 69~70%로 확인)."""
    try:
        conditions = load_custom_conditions_server()
        enabled = [c for c in conditions if c.get('enabled', True)]
        for cond in enabled:
            if _evaluate_condition_server(cond.get('expr', ''), row_for_eval):
                return True
    except Exception:
        pass
    return False


def check_custom_condition_alerts(row, exchange):
    """write_market_snapshot()이 CSV에 쓰는 것과 똑같은 row 하나를 받아서, 활성화+알림
    체크된 조건식과 매칭되는지 확인하고 매칭되면(300초 쿨다운 적용) 디스코드로 보낸다."""
    if not DISCORD_WEBHOOK_URL:
        return
    conditions = load_custom_conditions_server()
    if not conditions:
        return
    ticker = row.get('ticker', '')
    now = time.time()
    for cond in conditions:
        if not cond.get('enabled', True) or not cond.get('alert', False):
            continue
        expr = cond.get('expr', '')
        if not _validate_condition_expr_server(expr):
            continue
        if not _evaluate_condition_server(expr, row):
            continue
        key = (cond.get('id'), exchange, ticker)
        if now - _custom_condition_alert_cooldown.get(key, 0) < 300:
            continue
        _custom_condition_alert_cooldown[key] = now
        ex_label = _ex_label(exchange)  # [2026-11-23] 바이낸스 탭
        sent_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        msg = (f"🔔 **커스텀 조건식** [{ex_label}] **{ticker}**\n`{expr}`\n"
               f"RSI {row.get('rsi')} BB% {row.get('bb_percent')} 롱{row.get('long_score')} 숏{row.get('short_score')}\n"
               f"🕐 {sent_at}")
        send_discord_alert(msg)

ATR_PERIOD = 14          # ATR 계산에 쓸 캔들 개수 (CANDLE_INTERVAL 기준. 인터벌이 바뀌어도 캔들 개수는 고정)
MIN_ATR_PCT = 0.0        # ATR%가 이 값 미만이면 "죽어있는 코인"으로 보고 목록에서 제외 (0이면 필터 끔)
OI_CACHE_TTL = 60        # 미체결약정(OI) 히스토리 캐시 유지시간(초). 심볼별 개별 API 호출이라 너무 짧게 두지 않는다.
ENABLE_PREPUMP_SCORE = True    # "출발 전 매집 구간" 탐지용 prepump_score/preshort_score 계산 on/off.
                                # False면 계산을 건너뛰고 스냅샷 컬럼은 0으로 채워진다(꺼도 CSV 포맷은 그대로 유지).
PREPUMP_MIN_SCORE = 80          # 클라이언트가 참고할 기본 컷 (고정값, MIN_SCORE처럼 동적 조정하지 않음)
# (마켓 데이터 CSV 로깅은 별도 기기의 data_collector.py 가 담당 — 이 서버에서는 제거됨)

# ============================================================
# 전역 변수
# ============================================================
class _NullQueue:
    """GUI가 없어 큐 소비자가 없으므로, put을 버려서 메모리 누수를 막는 더미 큐."""
    def put(self, item): pass
    def get_nowait(self): raise queue.Empty
    def empty(self): return True
data_queue = _NullQueue()
price_queue = _NullQueue()
data_queue_upbit = _NullQueue()
price_queue_upbit = _NullQueue()
positions = {}
balance = INITIAL_BALANCE
# 외부 통장(거래소 바깥의 '내 진짜 지갑') — 거래소 잔고(balance)와 완전히 분리된 별도의 돈.
#   외부통장 입금 : 새 돈이 생김(월급 등). 어디서 오는지는 안 따짐.
#   외부통장 출금 : 돈이 통장 밖으로 나가서 그냥 사라짐(실생활 지출 등). 어디로도 안 감.
#   거래소 충전   : 외부통장 → 거래소로 이체 (외부통장 잔액이 있어야 됨)
#   거래소 출금   : 거래소 → 외부통장으로 이체 (전에는 그냥 사라졌지만 이제 외부통장으로 들어옴)
bank_balance = 0.0
bank_total_deposit = 0.0   # 누적 외부통장 입금액 (순수익 계산용)
bank_total_spent = 0.0     # 누적 외부통장 출금액 = 실생활로 빠져나가 사라진 돈 (순수익 계산용)
trade_history = []   # 각 항목: dict {type, ticker, direction, amount, leverage, entry_price, exit_price, pnl, pnl_rate, entry_time, exit_time}
running = True
latest_prices = {}
latest_chg24h = {}  # 빗썸 24시간 변동률(%) 캐시 — price_updater가 벌크조회 김에 같이 채움(업비트는 _latest_upbit_ticker_info에서 바로 계산)
latest_prices_usd = {}   # 바이낸스 선물 체결가(USD). 거래/손익/청산 전부 이 가격 기준(거래소 무관 공유).
latest_prices_upbit = {}  # 업비트 KRW 현재가(코인탭 표시/차트 기준가용, 거래체결가로는 안 씀)
_latest_upbit_ticker_info = {}  # market("KRW-BTC") -> 업비트 ticker API 원본(24h거래대금 등, price_updater_upbit가 갱신)
data_lock = threading.Lock()
score_lock = threading.Lock()
score_cache = {}
score_cache_upbit = {}

# 최근 가격 히스토리 (30분/1시간 등 단기 변동률 계산용). price_updater가 PRICE_INTERVAL(2초)마다
# 채워준다. 약 70분치를 보관해두면 30분/1시간 변동률을 캔들 fetch 없이 바로 구할 수 있다.
PRICE_HISTORY_MAXLEN = int(70 * 60 / PRICE_INTERVAL)
price_history = defaultdict(lambda: deque(maxlen=PRICE_HISTORY_MAXLEN))
price_history_upbit = defaultdict(lambda: deque(maxlen=PRICE_HISTORY_MAXLEN))  # 업비트 전용(빗썸과 같은 티커라도 섞이면 안 됨)
price_history_lock = threading.Lock()

# 펀딩레이트 캐시
_funding_cache = {}
_funding_cache_time = 0
_funding_lock = threading.Lock()

# ============================================================
# 펀딩레이트 - 바이낸스 REST API 직접 호출 (ccxt 불필요)
# ============================================================
BINANCE_FUNDING_URL = "https://fapi.binance.com/fapi/v1/premiumIndex"
BINANCE_TICKER_URL = "https://fapi.binance.com/fapi/v1/ticker/price"  # 선물 최종 체결가(last price)

def get_all_funding_rates():
    """
    바이낸스 선물 premiumIndex를 한 번에 받아 심볼별 {'funding': 펀딩레이트(%), 'mark_price': USD가격}
    딕셔너리로 캐싱한다. 가격은 markPrice가 아니라 ticker/price의 최종 체결가(last price)로
    덮어써서 바이낸스 앱 화면에 표시되는 가격과 동일하게 맞춘다. 캐시는 10초.
    """
    global _funding_cache, _funding_cache_time
    now = time.time()
    with _funding_lock:
        if now - _funding_cache_time < 10 and _funding_cache:
            return _funding_cache
        try:
            resp = requests.get(BINANCE_FUNDING_URL, timeout=10, verify=False)
            resp.raise_for_status()
            items = resp.json()
            cache = {}
            for item in items:
                sym = item.get('symbol', '')
                if sym.endswith('USDT') and 'DOWN' not in sym and 'UP' not in sym:
                    base = sym[:-4]
                    entry = {}
                    fr = item.get('lastFundingRate')
                    if fr is not None:
                        try:
                            entry['funding'] = round(float(fr) * 100, 4)
                        except:
                            entry['funding'] = 0.0
                    else:
                        entry['funding'] = 0.0
                    mp = item.get('markPrice')
                    if mp is not None:
                        try:
                            entry['mark_price'] = float(mp)
                        except:
                            entry['mark_price'] = None
                    else:
                        entry['mark_price'] = None
                    cache[base] = entry
            # 체결가(last price)로 덮어쓰기 — 바이낸스 앱 표시가와 동일하게.
            # markPrice(지수 산출 마크가격)는 화면 체결가와 미세하게 달라서,
            # ticker/price의 최종 체결가를 받아 mark_price 자리에 덮어쓴다.
            try:
                resp2 = requests.get(BINANCE_TICKER_URL, timeout=10, verify=False)
                resp2.raise_for_status()
                for item in resp2.json():
                    sym2 = item.get('symbol', '')
                    if sym2.endswith('USDT'):
                        base2 = sym2[:-4]
                        if base2 in cache:
                            try:
                                cache[base2]['mark_price'] = float(item['price'])
                            except:
                                pass
            except Exception as e:
                print(f"체결가 갱신 실패(markPrice 사용): {e}")
            _funding_cache = cache
            _funding_cache_time = now
            print(f"✅ 펀딩레이트/가격 {len(cache)}개 갱신")
            return cache
        except Exception as e:
            print(f"펀딩레이트 갱신 실패: {e}")
            return _funding_cache

# ============================================================
# 비트코인 공포&탐욕 지수 (Alternative.me, 무료/무인증 API)
# 하루에 한 번만 갱신되는 지표라 캐시를 넉넉히(1시간) 둔다.
# ============================================================
FNG_URL = "https://api.alternative.me/fng/?limit=1"
_fng_cache = {"value": None, "classification": ""}
_fng_cache_time = 0
_fng_lock = threading.Lock()

def get_fear_greed_index():
    global _fng_cache, _fng_cache_time
    now = time.time()
    with _fng_lock:
        if now - _fng_cache_time < 3600 and _fng_cache["value"] is not None:
            return _fng_cache
        try:
            resp = requests.get(FNG_URL, timeout=10, verify=False)
            resp.raise_for_status()
            data = resp.json().get("data", [])
            if data:
                item = data[0]
                _fng_cache = {
                    "value": int(item.get("value", 0)),
                    "classification": item.get("value_classification", ""),
                }
                _fng_cache_time = now
                print(f"✅ 공포탐욕지수 갱신: {_fng_cache['value']} ({_fng_cache['classification']})")
            return _fng_cache
        except Exception as e:
            print(f"공포탐욕지수 갱신 실패: {e}")
            return _fng_cache

# ============================================================
# 디스코드 알림 — 롱/숏 진입컷을 새로 넘은 코인이 생기면 웹후크로 알림.
# 매 사이클 넘는 코인마다 보내면 스팸이라, "컷 아래로 떨어졌다가 다시 넘을 때만"
# 재알림하도록 상태를 기억한다(_discord_alerted에 지금 넘어있는 티커+방향을 계속 담아둠).
# ============================================================
_discord_alerted = {'bithumb': set(), 'upbit': set()}  # {(ticker,'long'|'short'),...} — 지금 컷을 넘어있는 것들(거래소별)
_discord_verdict_alerted = {'bithumb': set(), 'upbit': set()}  # [2026-11-21] 판정 기준 알림용 — 지금 판정이 떠 있는 (티커, 방향)
_discord_last_alert_time = {}  # (exchange, ticker, direction) -> 마지막 알림 보낸 시각
_DISCORD_ALERT_COOLDOWN = 300  # 같은 코인+방향은 이 시간(초) 안에는 재알림 안 함(경계 플래핑 스팸 방지)

def render_candle_chart_png(df, ticker, n=48):
    """
    최근 n개 1시간봉을 간단한 캔들차트 PNG로 렌더링한다(mplfinance 등 추가
    의존성 없이 matplotlib만으로 직접 그린다 — Termux에 이미 있는 라이브러리만 사용).
    """
    d = df.tail(n)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=110)
    width = 0.6
    for i, (_, row) in enumerate(d.iterrows()):
        up = row['close'] >= row['open']
        color = '#e03131' if up else '#1971c2'  # 국내 관례: 상승 빨강 / 하락 파랑
        ax.plot([i, i], [row['low'], row['high']], color=color, linewidth=1)
        lower = min(row['open'], row['close'])
        height = abs(row['close'] - row['open'])
        if height <= 0:
            height = row['high'] * 0.0008  # 시가=종가(도지)일 때도 얇게라도 보이게
        ax.add_patch(plt.Rectangle((i - width / 2, lower), width, height, color=color))
    step = max(1, len(d) // 8)
    ax.set_xticks(range(0, len(d), step))
    ax.set_xticklabels([d.index[i].strftime('%m/%d %H:%M') for i in range(0, len(d), step)],
                        rotation=30, ha='right', fontsize=8)
    ax.set_title(f"{ticker}  1H", fontsize=11)
    ax.set_xlim(-1, len(d))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return buf.read()

def send_discord_alert(message):
    """텍스트만 보내는 기본 버전(차트가 없거나 캔들 조회에 실패했을 때의 폴백).
    디스코드 웹후크 호출은 느리거나(네트워크 지연) 실패할 수 있는데, score_updater의
    메인 루프 안에서 동기(블로킹)로 호출하면 그 사이클 전체가 지연되고, 컷 경계에서
    점수가 왔다갔다하는 코인이 있으면 매 사이클 알림을 재시도하면서 서버 전체가
    느려지는 문제가 있었다(클라이언트 정렬/색칠이 같이 느려지는 걸로 나타남) —
    그래서 백그라운드 스레드에서 쏘고 바로 리턴한다(결과를 기다리지 않음)."""
    if not DISCORD_WEBHOOK_URL:
        return
    def _fire():
        try:
            requests.post(DISCORD_WEBHOOK_URL, json={"content": message}, timeout=8)
        except Exception as e:
            print(f"디스코드 알림 실패: {e}")
    threading.Thread(target=_fire, daemon=True).start()

def send_discord_alert_with_chart(ticker, message, exchange='bithumb'):
    """
    [2026-07-19 추가] 전송시각 + 1시간봉 차트 첨부 버전. 캔들 조회/차트 렌더링/
    웹후크 전송을 전부 백그라운드 스레드 안에서 처리해서 메인 스코어링 루프를
    절대 블로킹하지 않는다(차트 렌더링이 네트워크 호출보다 훨씬 느릴 수 있어서
    send_discord_alert처럼 POST만 스레드로 빼는 걸로는 부족함).
    exchange='upbit'이면 업비트 캔들로 차트를 그린다(빗썸 심볼과 겹쳐도 정확한 소스로).
    """
    if not DISCORD_WEBHOOK_URL:
        return
    def _fire():
        try:
            if exchange == 'upbit':
                df = fetch_candlestick_upbit(ticker, chart_intervals="1h", timeout=8, retries=1)
            elif exchange == 'binance':  # [2026-11-23] 바이낸스 탭
                df = fetch_candlestick_binance(ticker, chart_intervals="1h", timeout=8, retries=1)
            else:
                df = fetch_candlestick(ticker, chart_intervals="1h", timeout=8, retries=1)
            image_bytes = None
            if df is not None and len(df) >= 5:
                try:
                    image_bytes = render_candle_chart_png(df, ticker)
                except Exception as e:
                    print(f"[{ticker}] 차트 렌더링 실패: {e}")
            if image_bytes:
                payload = json.dumps({"content": message})
                files = {"file": (f"{ticker}_1h.png", image_bytes, "image/png")}
                requests.post(DISCORD_WEBHOOK_URL, data={"payload_json": payload}, files=files, timeout=15)
            else:
                requests.post(DISCORD_WEBHOOK_URL, json={"content": message}, timeout=8)
        except Exception as e:
            print(f"디스코드 알림(차트) 실패: {e}")
    threading.Thread(target=_fire, daemon=True).start()

def check_discord_alerts(results, min_score, exchange='bithumb'):
    """score_updater 한 사이클이 끝날 때마다 호출(빗썸/업비트 각각).
    - 학습용 기록: 점수 컷(min_score)을 새로 넘은 코인은 예전처럼 signal_outcomes.csv에 기록(웹후크와 무관).
    - [2026-11-21 변경] 디스코드 알림은 점수 컷이 아니라 '판정'(카드의 ✅ 롱/숏, 확률필터·하락장·반등 대기
      반영 후 최종값)이 새로 뜬 코인에만 보낸다. 거래소별 독립 쿨다운은 그대로."""
    # --- 학습용 점수 컷 기록(기존 동작 유지) ---
    now_over = set()
    for r in results:
        t = r.get('ticker', '')
        if r.get('long_score', 0) >= min_score:
            now_over.add((t, 'long'))
        if r.get('short_score', 0) >= min_score:
            now_over.add((t, 'short'))
    alerted_set = _discord_alerted.setdefault(exchange, set())
    regime = current_market_regime if exchange == 'bithumb' else current_market_regime_upbit
    for t, direction in now_over - alerted_set:
        r = next((x for x in results if x['ticker'] == t), None)
        if r and exchange != 'binance':  # [2026-11-23] 바이낸스 탭 — 점수 가중치 학습 로그(signal_outcomes.csv)는 빗썸/업비트만
            log_signal_open(t, direction, r, regime, exchange=exchange)  # 학습용 로그 — 웹후크 유무와 무관
    alerted_set.clear()
    alerted_set.update(now_over)
    _discord_alerted[exchange] = alerted_set

    # --- 디스코드 알림: 판정 기준 ---
    now_verdict = set()
    for r in results:
        v = r.get('verdict', '')
        if v in ('LONG', 'SHORT'):
            now_verdict.add((r.get('ticker', ''), 'long' if v == 'LONG' else 'short'))
    v_set = _discord_verdict_alerted.setdefault(exchange, set())
    newly = now_verdict - v_set
    v_set.clear()
    v_set.update(now_verdict)
    if not DISCORD_WEBHOOK_URL or not newly:
        return
    now = time.time()
    ex_label = _ex_label(exchange)  # [2026-11-23] 바이낸스 탭
    for t, direction in newly:
        r = next((x for x in results if x['ticker'] == t), None)
        if not r:
            continue
        key = (exchange, t, direction)
        if now - _discord_last_alert_time.get(key, 0) < _DISCORD_ALERT_COOLDOWN:
            continue  # 판정이 경계에서 방금 꺼졌다 켜진 것 — 스팸 방지
        emoji = "🟢" if direction == 'long' else "🔴"
        label = "롱" if direction == 'long' else "숏"
        p_up, e4 = r.get('p_up'), r.get('exp4')
        extra = []
        if isinstance(p_up, (int, float)):
            extra.append(f"확률 {p_up:.2f}")
        if isinstance(e4, (int, float)):
            extra.append(f"4h예상 {e4:+.2f}%")
        if r.get('max_lev'):
            extra.append(f"권장≤{r.get('max_lev')}x")
        sent_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        msg = (f"{emoji} **[{ex_label}] {t}** ✅ 판정 {label}"
               + (f" ({' · '.join(extra)})" if extra else "")
               + f"\n🕐 {sent_at}")
        send_discord_alert_with_chart(t, msg, exchange=exchange)
        _discord_last_alert_time[key] = now

# ============================================================
# 미체결약정(Open Interest) - 바이낸스 선물 OI 히스토리
# ============================================================
# 바이낸스는 전 심볼 OI를 한 번에 주는 엔드포인트가 없어(premiumIndex처럼) 심볼별로
# 개별 호출해야 한다. 매 사이클(SCORE_INTERVAL)마다 호출하면 부하가 크므로,
# 심볼별 캐시(OI_CACHE_TTL)를 둬서 호출 빈도를 제한한다.
BINANCE_OI_HIST_URL = "https://fapi.binance.com/futures/data/openInterestHist"
_oi_cache = {}        # base -> (oi_change_pct, oi_value)
_oi_cache_time = {}   # base -> 마지막 조회 시각
_oi_lock = threading.Lock()

def get_oi_change_1h(base):
    """
    바이낸스 선물 OI 히스토리(5분 간격)에서 약 1시간 전 대비 변동률(%)을 구한다.
    period=5m, limit=13으로 최근 1시간(+여유 1구간)치를 받아 가장 오래된 값과
    가장 최신 값을 비교한다. 반환값은 (oi_change_pct, 최신 OI값).
    """
    global _oi_cache, _oi_cache_time
    now = time.time()
    with _oi_lock:
        cached = _oi_cache.get(base)
        cached_time = _oi_cache_time.get(base, 0)
        if cached is not None and now - cached_time < OI_CACHE_TTL:
            return cached
    try:
        symbol = f"{base}USDT"
        resp = requests.get(
            BINANCE_OI_HIST_URL,
            params={"symbol": symbol, "period": "5m", "limit": 13},
            timeout=8, verify=False
        )
        resp.raise_for_status()
        items = resp.json()
        if not items or len(items) < 2:
            result = (0.0, None)
        else:
            oldest = float(items[0]['sumOpenInterest'])
            newest = float(items[-1]['sumOpenInterest'])
            change_pct = ((newest - oldest) / oldest * 100) if oldest > 0 else 0.0
            result = (round(change_pct, 2), newest)
        with _oi_lock:
            _oi_cache[base] = result
            _oi_cache_time[base] = now
        return result
    except Exception:
        # 실패 시 직전 캐시값이라도 재사용 (없으면 0/None)
        with _oi_lock:
            cached = _oi_cache.get(base)
        return cached if cached is not None else (0.0, None)

# ============================================================
# 롱/숏 계정 비율 - 바이낸스 globalLongShortAccountRatio
# ============================================================
# "현재 화면의 롱 수 / 숏 수 비율"에 대응하는 지표로, 바이낸스가 집계하는
# 심볼별 전체 계정 롱/숏 비율(longAccount/shortAccount)을 사용한다.
# OI와 마찬가지로 심볼별 개별 호출이라 캐시(OI_CACHE_TTL 재사용)로 빈도를 제한한다.
BINANCE_LSR_URL = "https://fapi.binance.com/futures/data/globalLongShortAccountRatio"
_lsr_cache = {}        # base -> longShortRatio(float, longAccount/shortAccount)
_lsr_cache_time = {}
_lsr_lock = threading.Lock()

def get_long_short_ratio(base):
    """
    심볼의 전체 계정 롱/숏 비율(longAccount/shortAccount)을 반환한다.
    실패하거나 데이터가 없으면 None.
    """
    global _lsr_cache, _lsr_cache_time
    now = time.time()
    with _lsr_lock:
        cached = _lsr_cache.get(base)
        cached_time = _lsr_cache_time.get(base, 0)
        if cached is not None and now - cached_time < OI_CACHE_TTL:
            return cached
    try:
        symbol = f"{base}USDT"
        resp = requests.get(
            BINANCE_LSR_URL,
            params={"symbol": symbol, "period": "5m", "limit": 1},
            timeout=8, verify=False
        )
        resp.raise_for_status()
        items = resp.json()
        if not items:
            result = None
        else:
            result = round(float(items[-1]['longShortRatio']), 3)
        with _lsr_lock:
            _lsr_cache[base] = result
            _lsr_cache_time[base] = now
        return result
    except Exception:
        with _lsr_lock:
            cached = _lsr_cache.get(base)
        return cached

# ============================================================
# 단기(30분/1시간) 가격 변동률 - 자체 수집한 가격 히스토리 기반
# ============================================================
def record_price_history(updates, ts=None, exchange='bithumb'):
    """price_updater가 매 폴링마다 호출해서 (시각, 가격)을 ticker별로 누적한다.
    exchange='upbit'이면 별도 저장소(price_history_upbit)를 써서 같은 심볼("BTC")이
    두 거래소에서 겹쳐도 서로 섞이지 않는다."""
    store = price_history_binance if exchange == 'binance' else (price_history_upbit if exchange == 'upbit' else price_history)  # [2026-11-23] 바이낸스 탭
    ts = ts or time.time()
    with price_history_lock:
        for ticker, price in updates.items():
            if price and price > 0:
                store[ticker].append((ts, price))

def get_recent_pct_change(ticker, minutes=30, exchange='bithumb'):
    """
    자체 수집한 price_history에서 약 `minutes`분 전 대비 현재가 변동률(%)을 구한다.
    캔들 fetch 없이 price_updater가 이미 모아둔 데이터를 재사용하므로 API 호출이 추가로 들지 않는다.
    앱을 막 시작해서 히스토리가 부족하면 0.0을 반환한다.
    """
    store = price_history_binance if exchange == 'binance' else (price_history_upbit if exchange == 'upbit' else price_history)  # [2026-11-23] 바이낸스 탭
    with price_history_lock:
        hist = store.get(ticker)
        if not hist or len(hist) < 2:
            return 0.0
        now_ts, now_price = hist[-1]
        target_ts = now_ts - minutes * 60
        old_price = None
        for ts, p in hist:
            if ts <= target_ts:
                old_price = p
            else:
                break
        if old_price is None:
            old_price = hist[0][1]
    if not old_price or old_price <= 0:
        return 0.0
    return round((now_price - old_price) / old_price * 100, 3)

# ============================================================
# CSV
# ============================================================
HISTORY_FILE = os.path.join(SCRIPT_DIR, "trade_history_usd.csv")
HISTORY_FIELDS = ['type', 'ticker', 'direction', 'amount', 'leverage', 'entry_price',
                  'exit_price', 'pnl', 'pnl_rate_pct', 'entry_time', 'exit_time', 'entry_source',
                  # [2026-12-17] 청산 행의 pnl = 순손익(체결손익 - 진입·청산 수수료 + 펀딩). 아래는 분해값. 예전 행은 빈칸
                  'price_pnl', 'entry_commission', 'exit_commission', 'funding_cashflow', 'funding_status']
POSITION_RESET_JOURNAL = DATA_FILE + '.position-reset.json'


def _account_rows(cash, holdings):
    yield ['balance', str(round(cash, 2))]
    yield ['bank_balance', str(round(bank_balance, 2))]
    yield ['bank_total_deposit', str(round(bank_total_deposit, 2))]
    yield ['bank_total_spent', str(round(bank_total_spent, 2))]
    yield ['positions']
    for ticker, pos in holdings.items():
        yield [ticker, pos.get('entry_price', 0), pos.get('amount', 0),
               pos.get('leverage', 5), pos.get('position_type', 'long'), pos.get('entry_fee', 0),
               pos.get('entry_time', datetime.now()).strftime('%Y-%m-%d %H:%M:%S'),
               pos.get('entry_score', 0), pos.get('entry_source', ''),
               pos.get('initial_margin', 0), int(bool(pos.get('loss_added'))),
               pos.get('exchange', 'bithumb'), pos.get('price_currency', 'usd'), pos.get('entry_fx_rate'),
               pos.get('funding_ms', ''), pos.get('funding_cash', 0.0), int(bool(pos.get('funding_incomplete')))]

def save_to_csv():
    if os.path.exists(POSITION_RESET_JOURNAL):
        return
    try:
        with open(DATA_FILE, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerows(_account_rows(balance, positions))
        print(f"✅ 저장 완료: {DATA_FILE}")
    except Exception as e:
        print(f"저장 실패: {e}")

def append_history_csv(record):
    """거래 완료 시 history CSV에 한 줄 추가"""
    try:
        with open(HISTORY_FILE, 'a+', newline='', encoding='utf-8') as f:
            f.seek(0)
            fields = next(csv.reader(f), None)
            if fields is not None and fields != HISTORY_FIELDS:
                old_rows = list(csv.reader(f))
            else:
                f.seek(0, os.SEEK_END)
                writer = csv.writer(f)
                if fields is None:
                    writer.writerow(HISTORY_FIELDS)
                writer.writerow([record.get(key, '') for key in HISTORY_FIELDS])
                return
        _write_reset_file(HISTORY_FILE, [HISTORY_FIELDS, *[row[:len(HISTORY_FIELDS)] +
                          [''] * max(0, len(HISTORY_FIELDS) - len(row)) for row in old_rows],
                          [record.get(key, '') for key in HISTORY_FIELDS]])
    except Exception as e:
        print(f"history CSV 저장 실패: {e}")

def load_history_csv():
    """앱 시작 시 history CSV 로드"""
    global trade_history
    trade_history = []  # [2026-07-25] 혹시 이 함수가 두 번 불려도 누적되지 않게 항상 비우고 시작
    if not os.path.exists(HISTORY_FILE):
        return
    try:
        with open(HISTORY_FILE, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                trade_history.append({
                    'type': row.get('type',''),
                    'ticker': row.get('ticker',''),
                    'direction': row.get('direction',''),
                    'amount': float(row.get('amount', 0)),
                    'leverage': int(row.get('leverage', 0)),
                    'entry_price': float(row.get('entry_price', 0)),
                    'exit_price': float(row.get('exit_price', 0)),
                    'pnl': float(row.get('pnl', 0)),
                    'pnl_rate_pct': float(row.get('pnl_rate_pct', 0)),
                    'entry_time': row.get('entry_time', ''),
                    'exit_time': row.get('exit_time', ''),
                    'entry_source': row.get('entry_source') or (row.get(None) or [''])[0],
                })
        print(f"✅ 거래기록 {len(trade_history)}건 로드")
    except Exception as e:
        print(f"history 로드 실패: {e}")

def load_from_csv():
    global balance, bank_balance, bank_total_deposit, bank_total_spent
    if not os.path.exists(DATA_FILE):
        print("새 시뮬레이션 시작")
        return False
    try:
        positions.clear()
        with open(DATA_FILE, 'r', newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            mode = None
            for row in reader:
                if not row: continue
                if row[0] == 'balance':
                    balance = float(row[1])
                elif row[0] == 'bank_balance':
                    bank_balance = float(row[1])
                elif row[0] == 'bank_total_deposit':
                    bank_total_deposit = float(row[1])
                elif row[0] == 'bank_total_spent':
                    bank_total_spent = float(row[1])
                elif row[0] == 'positions':
                    mode = 'positions'; continue
                if mode == 'positions' and len(row) >= 7:
                    try:
                        entry_time = datetime.strptime(row[6], '%Y-%m-%d %H:%M:%S') if row[6] and row[6].strip() else datetime.now()
                        positions[row[0]] = {
                            "entry_price": float(row[1]),
                            "amount": float(row[2]),
                            "leverage": int(row[3]),
                            "position_type": row[4],
                            "entry_fee": float(row[5]),
                            "entry_time": entry_time,
                            "entry_score": float(row[7]) if len(row) >= 8 and row[7] != '' else 0,
                            "entry_source": row[8] if len(row) >= 9 else '',
                            "initial_margin": float(row[9] or 0) if len(row) >= 14 and row[10] in ('0', '1') else 0,
                            "loss_added": len(row) >= 11 and row[10] == '1',
                            "exchange": row[11] if len(row) >= 12 else 'bithumb',
                            "price_currency": row[12] if len(row) >= 13 else 'usd',
                            "entry_fx_rate": float(row[13]) if len(row) >= 14 and row[13] else None,
                            # [2026-12-17] 펀딩 정산 상태. 예전 포지션은 지금부터 정산(과거 소급 없음)
                            "funding_ms": int(float(row[14])) if len(row) >= 15 and row[14] else _now_ms(),
                            "funding_cash": float(row[15]) if len(row) >= 16 and row[15] else 0.0,
                            "funding_incomplete": len(row) >= 17 and row[16] == '1',
                        }
                        if len(row) < 15:
                            # 예전 코드는 부분청산 때 entry_fee를 안 줄였음 → 남은 명목금액 기준으로 맞춤
                            p_ = positions[row[0]]
                            p_['entry_fee'] = min(p_['entry_fee'], p_['amount'] * p_['leverage'] * FEE_RATE)
                    except: pass
        print(f"✅ 로드 완료 | 포지션 {len(positions)}개")
        return True
    except Exception as e:
        print(f"로드 실패: {e}")
        return False

# ============================================================
# 지표 함수
# ============================================================
def calculate_rsi(data, period=14):
    try:
        delta = data['close'].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))
    except:
        return pd.Series([50.0] * len(data))

def calculate_macd(df):
    try:
        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        signal = (ema12 - ema26).ewm(span=9, adjust=False).mean()
        return (ema12 - ema26) - signal
    except:
        return pd.Series([0.0] * len(df))

def calculate_vol_zscore(df):
    try:
        if len(df) < 20: return 0.0
        vol_ma = df['volume'].rolling(20).mean().iloc[-1]
        vol_std = df['volume'].rolling(20).std().iloc[-1]
        return round((df['volume'].iloc[-1] - vol_ma) / vol_std, 2) if vol_std > 0 else 0.0
    except:
        return 0.0

def calculate_cvd(df, window=CVD_WINDOW_CANDLES):
    """
    OHLCV만으로 추정하는 볼륨 델타(CVD), 거래량(코인 개수) 기준.
    실제 체결 tick 데이터가 없으므로 Chaikin 방식의
    Money Flow Multiplier로 캔들 내 매수/매도 비중을 추정해
    거래량(volume)에 곱한 뒤, 전체 누적이 아니라 최근 `window`개
    캔들(기준 캔들 = CANDLE_INTERVAL)만 합산하는 롤링 방식으로 계산한다.
    MFM = ((close-low) - (high-close)) / (high-low)
    CVD = rolling_sum(MFM * volume, window)
    """
    try:
        high = df['high']
        low = df['low']
        close = df['close']
        volume = df['volume']
        rng = (high - low)
        rng = rng.where(rng != 0, np.nan)
        mfm = ((close - low) - (high - close)) / rng
        mfm = mfm.fillna(0)
        mfv = mfm * volume
        return mfv.rolling(window=window, min_periods=1).sum()
    except:
        return pd.Series([0.0] * len(df))

def calculate_extension_pct(df, periods=10):
    """
    최근 `periods` 캔들 동안 가격이 이미 얼마나 움직였는지(%)를 계산한다.
    이미 많이 오르거나 내린 코인을 "뒤늦게 쫓아가며" 높은 점수를 주는 문제를
    완화하기 위한 보조 지표로, 점수 계산 시 모멘텀 보너스를 깎거나
    과열 페널티를 주는 데 사용한다.
    """
    try:
        if len(df) < periods + 1:
            return 0.0
        base = float(df['close'].iloc[-(periods + 1)])
        now = float(df['close'].iloc[-1])
        if base <= 0:
            return 0.0
        return (now - base) / base * 100
    except:
        return 0.0

def calculate_atr_1h(df, period=ATR_PERIOD):
    """
    1시간 기준 ATR(Average True Range)을 현재가 대비 %로 계산한다.
    기준 캔들(CANDLE_INTERVAL)이 이미 1시간봉이므로 리샘플링 없이 바로 계산한다.
    VolZ가 '거래량'의 폭발을 보여준다면, 이 지표는 '가격' 자체의 움직임 크기를
    보여준다 — 움직임이 너무 죽어있는 코인을 거르는 필터로 쓰기 좋다.
    """
    try:
        h1 = df[['open', 'high', 'low', 'close', 'volume']].dropna()
        if len(h1) < period + 1:
            return 0.0
        prev_close = h1['close'].shift(1)
        tr = pd.concat([
            h1['high'] - h1['low'],
            (h1['high'] - prev_close).abs(),
            (h1['low'] - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr = tr.rolling(period).mean().iloc[-1]
        last_close = float(h1['close'].iloc[-1])
        if last_close <= 0 or pd.isna(atr):
            return 0.0
        return round(float(atr) / last_close * 100, 2)
    except Exception:
        return 0.0

def calculate_bb_percent(df, latest):
    try:
        upper = float(latest.get('BB_UPPER', np.nan))
        lower = float(latest.get('BB_LOWER', np.nan))
        if np.isnan(upper) or np.isnan(lower) or upper == lower:
            return 50.0
        return (float(latest['close']) - lower) / (upper - lower) * 100
    except:
        return 50.0

def check_bullish_rsi_divergence(df, lookback=20):
    """
    가격은 더 낮은 저점(Lower Low)을 만들지만 RSI는 더 높은 저점(Higher Low)을
    만드는 상승 다이버전스를 탐지한다. 직전 5개 캔들만 보는 대신, lookback
    구간을 전반부/후반부로 나눠 각 구간의 저점을 비교함으로써 노이즈에
    덜 취약하게 만든다.
    """
    try:
        if len(df) < lookback: return False
        recent_price = df['close'].iloc[-lookback:].reset_index(drop=True)
        recent_rsi = df['RSI'].iloc[-lookback:].reset_index(drop=True)
        half = lookback // 2
        i1 = recent_price.iloc[:half].idxmin()
        i2 = recent_price.iloc[half:].idxmin()
        if i2 <= i1:
            return False
        price1, price2 = recent_price[i1], recent_price[i2]
        rsi1, rsi2 = recent_rsi[i1], recent_rsi[i2]
        return bool(price2 <= price1 * 1.005 and rsi2 > rsi1 * 1.02)
    except:
        return False

def check_bearish_rsi_divergence(df, lookback=20):
    """
    가격은 더 높은 고점(Higher High)을 만들지만 RSI는 더 낮은 고점(Lower High)을
    만드는 하락 다이버전스를 탐지한다. check_bullish_rsi_divergence와 대칭.
    """
    try:
        if len(df) < lookback: return False
        recent_price = df['close'].iloc[-lookback:].reset_index(drop=True)
        recent_rsi = df['RSI'].iloc[-lookback:].reset_index(drop=True)
        half = lookback // 2
        i1 = recent_price.iloc[:half].idxmax()
        i2 = recent_price.iloc[half:].idxmax()
        if i2 <= i1:
            return False
        price1, price2 = recent_price[i1], recent_price[i2]
        rsi1, rsi2 = recent_rsi[i1], recent_rsi[i2]
        return bool(price2 >= price1 * 0.995 and rsi2 < rsi1 * 0.98)
    except:
        return False

def calculate_oi_synergy(price_chg, oi_change_pct):
    """
    가격 변화(price_chg)와 OI 변동률(oi_change_pct, 1시간 기준)을 조합해
    '진짜 돈이 들어와서 미는지'를 판별한다.
      가격↑ + OI↑ : 신규 롱 유입(진성 상승, 롱 스퀴즈 가능성) → 롱 가점
      가격↑ + OI↓ : 숏 커버링에 의한 단기 반등(지속성 약함) → 숏 가점(반전 기대)
      가격↓ + OI↑ : 신규 숏 유입(진성 하락) → 숏 가점
      가격↓ + OI↓ : 롱 청산/포지션 정리(저점 다지기 가능성) → 롱 가점(반전 기대)
    반환값: (long_bonus, short_bonus), 둘 다 0~10 범위.
    (참고용 보조 지표. 메인 점수 체계의 OI 배점은 score_oi_long/short 가 담당한다.)
    """
    long_bonus = 0.0
    short_bonus = 0.0
    try:
        if price_chg > 0 and oi_change_pct > 0:
            long_bonus = min(10.0, oi_change_pct * 1.5)
        elif price_chg > 0 and oi_change_pct < 0:
            short_bonus = min(10.0, abs(oi_change_pct) * 1.0)
        elif price_chg < 0 and oi_change_pct > 0:
            short_bonus = min(10.0, oi_change_pct * 1.5)
        elif price_chg < 0 and oi_change_pct < 0:
            long_bonus = min(10.0, abs(oi_change_pct) * 1.0)
    except Exception:
        pass
    return round(long_bonus, 1), round(short_bonus, 1)

# ============================================================
# 105점 만점 점수 체계 (추세추종형 개편안 v3, 최종 100점 환산)
#   ① EMA 추세 (EMA20/60/120 삼중 정배열)   20점
#   ② 가격위치 (RSI+BB% 결합조건)            20점
#   ③ CVD 추세                              15점
#   ④ OI 미체결약정                         15점
#   ⑤ VolZ 거래량                           15점
#   ⑥ 30분 모멘텀                           15점
#   ⑦ ATR/거래대금 최소유동성 필터(통과시만)  5점
#   합계 105점 → final = round(raw합 / 105 × 100), 0~100 클램프
#   (L/S 역발상, Funding, RSI Delta는 "추세추종 진입 시 노이즈 유발"로 v3에서 완전 삭제)
#
# [원안 대비 구현 메모 — 문서에 정확한 수치/구간이 없어 임의로 채운 부분]
#   - 가격위치: 문서에 나온 3개 구간(20/10/5) 외의 조합은 0점으로 처리
#   - OI: 0%≤ΔOI<1% 구간이 문서에 없어 0점(하위 구간)으로 편입
#   - VolZ: 1.0≤VolZ<1.2 구간이 문서에 없어 <1.2 전체를 3점 구간으로 편입
#   - 30분 모멘텀: 문서에 없는 중간 구간(과열 직전)은 10점으로 보간
#   - ATR/거래대금 필터: "최소 유동성 하한선" 구체 수치가 없어 ATR≥0.3% & 24h거래대금
#     ≥1천만원을 기준으로 임의 설정 (통과 5점 / 미통과 0점, 등급 없는 필터형)
# ============================================================
TOTAL_SCORE_WEIGHT = 89  # [2026-07-19 재조정] 가격위치(RSI중심) 40 + EMA 10 + CVD 8 + OI 10(숏전용)
                          # + VolZ 8 + 모멘텀 8 + 유동성 5 = 89(숏 기준, 롱은 OI 없어 79가 실질상한)
                           # 롱 점수는 이 중 OI(15점)를 안 받지만, 분모는 그대로 105를 쓴다 —
                           # 분모를 90으로 줄이면 남은 점수들이 상대적으로 부풀어서 진입컷을
                           # 넘는 코인이 오히려 127개->345개로 늘어나는 부작용이 실측으로
                           # 확인됐다(과열 캡의 효과가 재정규화로 상쇄돼버림). 분모를 그대로
                           # 두면 OI를 안 받는 만큼 롱 점수 상한이 자연스럽게 ~86점으로
                           # 낮아지면서 진입컷 비교가 원래 기준과 계속 맞는다.

def score_ema_trend(price, ema20, ema60, ema120, direction, ema20_slope_pct=0.0):
    """
    EMA 삼중(20/60/120) 정배열 점수(최대 20점). [2026-07-19 세분화] 단순 배열만 보면
    "정배열이면 거의 다 만점"이라 초입/막바지 구분이 안 되는 문제가 있어, EMA20 기울기
    (직전 몇 캔들 대비 변화율)를 같이 봐서 5단계로 나눴다.
      롱: 정배열(20>60>120) + 기울기 뚜렷한 양(+0.05%↑) → 20 (강한 초입/지속)
          정배열이나 기울기 미미                        → 16 (이미 평평해지는 중)
          20>60만(60/120 무관)                          → 12 (부분 정배열)
          가격>EMA20뿐(정배열 아님)                      → 6
          그 외(가격<EMA60 등)                           → 0
      숏: 대칭(기울기 음수 방향).
    """
    try:
        if price is None or ema20 is None or ema60 is None or ema120 is None:
            return 0
        if direction == 'long':
            if ema20 > ema60 > ema120:
                return 20 if ema20_slope_pct > 0.05 else 16
            elif ema20 > ema60:
                return 12
            elif price > ema20:
                return 6
            return 0
        else:
            if ema20 < ema60 < ema120:
                return 20 if ema20_slope_pct < -0.05 else 16
            elif ema20 < ema60:
                return 12
            elif price < ema20:
                return 6
            return 0
    except Exception:
        return 0

def score_price_position_long(rsi, bb_percent, rsi_delta=0.0):
    """
    가격위치 점수(최대 40점, [2026-07-19 전면개편] "돌파추격형"→"저가매수형"으로 철학 교체).
    44,051행 실측 검증: RSI 원값 단독 상관계수가 -0.072로 v3 어느 합성점수보다 강했다
    (RSI 높을수록 이후 수익률 낮음 = 평균회귀 우세 장세). 기존엔 RSI 55~70(모멘텀 구간)을
    최고점으로 줬는데 이게 오히려 실측과 반대 방향이었다 — 그래서 과매도+반등시작을
    최고점으로 뒤집었다. 비중도 20→40으로 크게 키움(가장 강력한 단일신호이므로).
      40점: 20≤RSI≤30 & %B≤30 & 이미 반등 시작(rsi_delta>0) — 과매도 바닥+반등 확인
      30점: RSI≤35 & 반등 시작
      20점: RSI≤40
      10점: RSI 40~55 (중립)
       5점: RSI 55~80, 또는 RSI<20
       0점: RSI≥80 (과매수 — 롱 진입으로 최악 구간, 실측으로 확인됨)
    [2026-07-26 RSI 하한 추가] 7/14~8/1 실측(22만행)으로 확인해보니, 이 만점 조건을
    만족하는 케이스 중에서도 RSI가 20 밑으로 내려간 것들은 승률이 22.1%(그 외 38.8%)로
    확 나빠졌다 — "바닥 찍고 반등 시작"이 아니라 "아직 패닉셀이 안 끝난 채 계속 추락 중"
    일 가능성이 높다는 뜻으로 해석해서, RSI<20은 만점 대상에서 빼고 낮은 점수로 내렸다.
    """
    try:
        if rsi < 20:
            return 5
        if rsi <= 30 and bb_percent <= 30 and rsi_delta > 0:
            return 40
        elif rsi <= 35 and rsi_delta > 0:
            return 30
        elif rsi <= 40:
            return 20
        elif rsi <= 55:
            return 10
        elif rsi < 80:
            return 5
        return 0
    except Exception:
        return 0

def score_price_position_long_range(rsi, bb_percent, rsi_delta, recent_pct):
    """[2026-10-07 추가] 가격위치 롱 점수 — 횡보장 전용 대체판.
    score_price_position_short_range(횡보장 전용 숏판)와 같은 방법으로 발견: 횡보장
    표본(116,196건) 실측 결과, 기존 score_price_position_long의 raw_pp가 24h에서
    버킷별로 뒤죽박죽(0:-1.57%, 5:+0.62%, 10:+0.10%, 20:-0.29%, 30:+1.29%, 40:+0.67%) —
    숏 때처럼 완전히 반대방향은 아니지만 과매도 정도만으로는 신호가 거의 없다(평균
    +0.06%, 승률46.8%).

    "이미 충분히 떨어진 뒤(recent_pct<=-5)" 확인조건을 추가하자 pp_l 임계값(5/10/20)에
    거의 무관하게 일관된 개선을 보였고(모두 24h 평균 +1.0%대, 승률59~60%), 반기분할
    검증(9/19~ vs ~10/6) 양쪽 모두 24h 승률 58~61%로 안정적임을 확인:
      pp_l>=10 & recent_pct<=-5 → 전반 n=939 24h평균+0.41%/승률61.0%,
                                   후반 n=1269 24h평균+1.58%/승률58.3%
    48h는 반기별로 부호가 갈라져(전반 -0.36%/26% vs 후반 +2.35%/67%) 불안정함을 확인
    (숏판 설계 때와 같은 과최적화 경계 패턴) — 그래서 24h 기준으로만 검증된 조합을
    강신호로 쓰고, 나머지는 증폭하지 말고 10점 상한으로 눌러서 보수적으로 반영한다.
    """
    try:
        raw_pp = score_price_position_long(rsi, bb_percent, rsi_delta)
        if raw_pp >= 10 and recent_pct is not None and recent_pct <= -5:
            return 40
        return min(raw_pp, 10)
    except Exception:
        return 0

def score_price_position_long_bear(rsi, bb_percent, rsi_delta, ls_ratio, recent_pct, funding):
    """
    [2026-09-26 신설] 하락장(detect_market_regime()=='하락장') 전용 롱 가격위치 점수
    (최대 40점). 위 score_price_position_long()의 "과매도+반등시작" 철학을 하락장
    레짐에만 한정해서 실측했더니 상관계수가 -0.027(부호가 반대!)로 나왔다 — 확정된
    하락추세 안에서는 "과매도"가 바닥 신호가 아니라 그냥 계속 떨어지는 중인 경우가
    많다는 뜻(28만행, pregap 7/23~8/6 + postgap 9/19~9/25 합산 실측, detect_market_regime과
    동일한 EMA삼중배열+ATR% 기준으로 레짐 태깅). REGIME_WEIGHT_MULTIPLIERS로 비중만
    조절하는 기존 방식은 이 부호 반전 자체를 못 고쳤다(하락장 corr -0.027 vs 배수 없이도
    -0.027로 사실상 동일) — 그래서 하락장에서는 아예 다른 조건을 쓴다: 단순 과매도가
    아니라 "이미 충분히 빠진 뒤(recent_pct<-5~-10) 숏스퀴즈/자금유입 확인"을 요구한다.
    하락장 subset(n=84,509) 실측 결과:
      40점: RSI<40 & ls_ratio>1.1 & recent_pct<-10  → n=1,276, 4h 승률 72.5%
      30점: %B<30 & ls_ratio>1.1 & recent_pct<-5    → n=6,489, 4h 승률 60.0%
      20점: RSI<40 & funding>0 & recent_pct<-5       → n=3,950, 4h 승률 61.6%
      10점: RSI<40만(확인신호 없음, 기존 로직 잔재) → 승률 40.2%(기저와 비슷, 무의미)
       0점: 그 외
    이 조건으로 재계산한 결과 하락장 상관계수가 -0.027 → +0.076으로 부호가 바로잡히고,
    버킷별 승률도 40.3%→40.2%→64.2%→56.7%→72.0%로 대체로 단조증가했다(30점 구간이
    20점보다 약간 낮은 건 남아있지만, 최소 부호 반전 문제는 해결됨). 표본 100~200건대
    소규모 콤보가 재현 안 된 전례가 많으니, n이 작은 조합(예: rsi<20 등)은 아직 안 씀 —
    여기 쓴 3개는 전부 n≥1,200 이상만 채택.
    """
    try:
        if rsi < 40 and ls_ratio is not None and ls_ratio > 1.1 and recent_pct is not None and recent_pct < -10:
            return 40
        elif bb_percent < 30 and ls_ratio is not None and ls_ratio > 1.1 and recent_pct is not None and recent_pct < -5:
            return 30
        elif rsi < 40 and funding is not None and funding > 0 and recent_pct is not None and recent_pct < -5:
            return 20
        elif rsi < 40:
            return 10
        return 0
    except Exception:
        return 0

def score_price_position_short(rsi, bb_percent, rsi_delta=0.0):
    """가격위치 숏 점수(최대 40점, 롱과 대칭 — 과매수+반락시작을 최고점으로).
    [2026-07-19 전면개편] 이전엔 RSI 30~45(약한 과매도, "하락 초입") 구간을 최고점으로
    줬는데, 이것도 실측과 반대 방향이었다(short_score 기존 corr +0.067로 부호 자체가
    반대 — "하락 초입으로 본 구간"이 실제로는 상승 신호였음). 명확한 과매수(RSI≥70)
    + 반락 시작을 최고점으로 교체."""
    try:
        if rsi >= 70 and bb_percent >= 70 and rsi_delta < 0:
            return 40
        elif rsi >= 65 and rsi_delta < 0:
            return 30
        elif rsi >= 60:
            return 20
        elif rsi >= 45:
            return 10
        elif rsi > 20:
            return 5
        return 0
    except Exception:
        return 0

def score_price_position_short_range(rsi, bb_percent, rsi_delta, recent_pct):
    """[2026-10-04 추가] 가격위치 숏 점수 — 횡보장 전용 대체판.
    score_price_position_long_bear(하락장 롱 전용 대체판)와 같은 이유로 신설: 횡보장
    표본(114,029건) 실측 결과, 기존 score_price_position_short(과매수+반락 시작을
    최고점)가 24h 기준 corr -0.064로 부호 자체가 반대였다(raw_pp=40 구간 평균 24h
    수익률 +3.42% — 과매수 신호가 강할수록 오히려 더 오름). 그런데 REGIME_WEIGHT_
    MULTIPLIERS['횡보장']['pp']=1.3으로 하필 이 깨진 컴포넌트를 1.3배 증폭시키고
    있었던 게 숏 점수가 횡보장에서 역신호(-0.036)를 내던 핵심 원인.

    "이미 충분히 오른 뒤(recent_pct>=15)" 확인조건을 추가하자 반기분할 검증
    (9/22~9/26 vs 9/26~10/3) 양쪽 모두에서 안정적으로 작동함을 확인:
      raw_pp>=20 & recent_pct>=15 → 전반 n=517 24h평균-2.60%/승률77.9%,
                                     후반 n=837 24h평균-5.94%/승률99.4%
    이 조합 외(중간 단계들, recent_pct 10~15 등)는 반기별로 부호가 뒤집혀
    불안정함을 확인(과최적화 위험, DTW 템플릿 실패 때와 같은 패턴) — 그래서
    검증된 조합 하나만 강신호(40점)로 쓰고, 나머지는 기존처럼 증폭하지 말고
    원점수를 10점 상한으로 눌러서 "확인 안 되면 약하게만 반영"하는 보수적 설계로 함.
    """
    try:
        raw_pp = score_price_position_short(rsi, bb_percent, rsi_delta)
        if raw_pp >= 20 and recent_pct is not None and recent_pct >= 15:
            return 40
        return min(raw_pp, 10)
    except Exception:
        return 0

def cvd_direction(cvd_diff, vol_window_sum):
    """CVD 추세 방향 판정. 최근 거래량 대비 2%를 기준선(eps)으로 +1/0/-1 반환."""
    eps = 0.02 * vol_window_sum if vol_window_sum > 0 else 0.0
    if cvd_diff > eps: return 1
    elif cvd_diff < -eps: return -1
    else: return 0

def score_cvd_trend(cvd_diff, vol_window_sum, direction):
    """
    CVD 추세 점수(최대 15점). [2026-07-19 세분화] cvd_diff를 거래량(vol_window_sum) 대비
    비율로 정규화해서 "방향 일치 여부"만이 아니라 "얼마나 강하게 일치하는지"까지 5단계로
    반영한다(기존 2%는 방향판정 기준선eps로 계속 쓰던 값이라 그대로 경계로 유지).
    """
    if vol_window_sum <= 0:
        return 5  # 판단 불가 — 중립
    want = 1 if direction == 'long' else -1
    aligned_ratio = (cvd_diff / vol_window_sum) * want  # 원하는 방향 기준 정렬된 강도
    if aligned_ratio >= 0.15: return 15
    elif aligned_ratio >= 0.08: return 12
    elif aligned_ratio >= 0.02: return 8
    elif aligned_ratio >= -0.02: return 5
    return 0

def score_oi_v3(oi_change_pct):
    """OI 미체결약정 점수(최대 15점, 롱/숏 공통 — ΔOI 자체의 증가 강도만 본다)."""
    try:
        if oi_change_pct >= 3: return 15
        elif oi_change_pct >= 1: return 7
        return 0
    except Exception:
        return 0

def score_volz_v3(vol_z):
    """VolZ 거래량 점수(최대 15점, 롱/숏 공통). [2026-07-19 세분화] 3단계→6단계로 촘촘하게."""
    try:
        if vol_z >= 3.5: return 15
        elif vol_z >= 2.5: return 13
        elif vol_z >= 2.0: return 11
        elif vol_z >= 1.5: return 8
        elif vol_z >= 1.2: return 5
        return 3
    except Exception:
        return 3

def score_chg30m_long(chg_30m):
    """
    [2026-07-26 전면 재설계] 최근 30분 모멘텀 롱 점수(최대 15점).
    실측 재검증(7/14~28, 16만행)으로 기존 로직이 완전히 거꾸로였다는 게 드러났다 —
    "0.5~2.5%면 안정적 양봉이라 좋다"고 만점을 줬는데, 실제로는 chg_30m이 클수록(이미
    그 방향으로 많이 움직인 뒤일수록) 4시간 후 상승승률이 오히려 계속 떨어졌다:
      -0.5~0.5%(거의 안 움직임): 42.9% (최고)
      0.5~1.0%: 35.0% | 1.0~1.5%: 34.9% | 1.5~2.5%: 31~32% | 2.5~4%: 24.6% | 4%초과: 17.4%(최저)
    "모멘텀이 세다"를 "확인신호"로 오독한 게 원인이었다 — 실제로는 "이미 추격매수하기엔
    늦었다"는 뜻이었다(이 프로젝트에서 몇 번이나 반복된 "다 지나간 뒤에 뒤늦게 진입컷
    넘는" 문제와 같은 종류). 그래서 완전히 뒤집어서, 아직 별로 안 움직인(추격 아닌)
    상태에 만점을 준다.
    """
    ac = abs(chg_30m)
    if ac <= 0.5: return 15
    elif ac <= 1.0: return 8
    return 0

def score_chg30m_short(chg_30m):
    """
    [2026-07-26 전면 재설계] 최근 30분 모멘텀 숏 점수(최대 15점).
    실측 재검증 결과 기존 로직("이미 하락 시작"에 만점)도 거꾸로였다 — chg_30m이 여전히
    양수로 오르는 중일 때(아직 고점 반전 전)가 오히려 4시간 후 하락승률이 더 높았다:
      -0.5~0%: 45.1% | 0~0.5%: 46.6% | 0.5~1%: 48.3% | 1%초과: 49.2%(최고)
      (반대로 -1~-0.5%대는 42.8%로 더 낮음 — "이미 떨어지기 시작"은 오히려 반등 위험)
    같은 원인: "이미 하락 시작"을 확인신호로 오독했는데 실제론 뒤늦은 진입(고점을 이미
    놓친 뒤)이었다. 그래서 뒤집어서, 아직 계속 오르는 중(반전 전, 고점 근처)인 상태에
    만점을 준다.
    """
    if 0.5 <= chg_30m <= 2.0: return 15
    elif -0.5 <= chg_30m < 0.5: return 8
    return 0

def score_liquidity_filter(atr_pct, vol_24h_m):
    """
    ATR/거래대금 '최소 유동성 하한선' 필터(최대 5점, 등급 없이 통과/미통과만).
    죽어있는 코인(변동성·거래대금 둘 다 바닥)을 걸러내는 용도로, 문서 취지대로
    점수제가 아니라 필터형으로 구현했다. 임계값(ATR 0.3%, 24h 거래대금 1천만원)은
    문서에 구체 수치가 없어 임의로 설정 — 데이터 보면서 조정 필요.
    """
    try:
        if atr_pct >= 0.3 and vol_24h_m >= 10:
            return 5
        return 0
    except Exception:
        return 0

def score_combo_adjustment(direction, pp_score, cvd_score, oi_change_pct, volz_score, ema_score_opposite=0):
    """
    [2026-07-19 추가, 2026-07-21 숏 비활성화] 조합(콤보) 보정.

    최초 44,051+7,496행(총 36,843건) 실측 기준으로 롱/숏 둘 다 보너스·페널티를 넣었었는데,
    이후 완전히 새로운 홀드아웃 기간(7/20~7/23, 26,496건 — 설계에 전혀 안 쓰인 데이터)으로
    재검증하니 롱 쪽 조합은 방향이 유지됐지만, 숏 쪽 조합(OI증가 보너스, EMA충돌 페널티)은
    둘 다 재현이 안 됐다 — 원래 표본이 각각 27~60건으로 너무 적어서 노이즈였을 가능성이 높다.
    그래서 숏 방향은 조합 보정 자체를 비활성화(0 고정)하고, 롱 방향만 유지한다. 데이터가
    더 쌓이면 숏 조합도 다시 검증해서 재도입할 수 있다.

    남아있는 롱 보너스(pp단독 대비 실측 승률, 최초 표본 기준):
      pp강세+OI감소(-1%이하): 48.0%→67.1%(n=243) — 반등신호+숏커버(매도압력 완화) 확인
      pp강세+CVD동조: 48.0%→48.9%(n=2940) — 약하지만 일관되게 소폭 개선
      pp강세+VolZ강세: 평균수익 0.08→0.155(n=559) — 승률보다 수익폭 개선

    pp_score/cvd_score/volz_score는 레짐·학습 배수 적용 "전" 원점수를 넣어야 임계값이 맞는다.
    """
    adj = 0
    try:
        if direction == 'short':
            return 0  # 2026-07-21: 홀드아웃 재검증에서 재현 안 돼 비활성화
        strong_pp = pp_score >= 20
        if not strong_pp:
            return 0
        if oi_change_pct is not None and oi_change_pct <= -1:
            adj += 15
        if cvd_score >= 15:
            adj += 5
        if volz_score >= 10:
            adj += 5
        return adj
    except Exception:
        return 0


def _score_combo_adjustment_legacy_short(direction, pp_score, cvd_score, oi_change_pct, volz_score, ema_score_opposite=0):
    """참고용으로 남겨둔 예전 숏 콤보 로직(현재 미사용) — 나중에 재검증할 때 참고."""
    adj = 0
    try:
        oi_up = oi_change_pct is not None and oi_change_pct >= 3
        if oi_up:
            adj += 15
            if cvd_score >= 15:
                adj += 10  # 3중 조합 추가 보너스(예전 표본 기준 88.9% 근거, 재현 안 돼 미사용)
        if ema_score_opposite >= 15:
            adj -= 15
        return adj
    except Exception:
        return 0

def score_extension_penalty(extension_pct, direction):
    """
    [2026-07-19 추가, 강도 상향] 이미 추세가 상당부분 끝난 뒤 뒤늦게 쫓아가며 진입컷을
    넘기는 문제를 막는 페널티. extension_pct(calculate_extension_pct — 직전 10개 캔들
    동안 가격이 이미 얼마나 움직였는지)는 원래 이 목적으로 만들어졌던 지표인데, 실제
    calculate_long/short_score 계산식에는 한 번도 반영이 안 돼있던 걸 발견해서 추가함
    (디스코드 실측: QTUM이 직전 1시간에만 +9% 오른 직후에 롱 진입컷을 넘긴 사례로 확인).
    44,051행 실측에서 recent_pct(유사 지표) 단독 상관계수가 -0.046로, v3 어느 합성점수
    보다 강한 2번째 신호였다(1위는 RSI, 위의 score_price_position_* 참고) — 그래서
    페널티 강도를 대폭 올렸다(-15/-8/-3 → -25/-15/-5). 롱은 이미 많이 오른 경우, 숏은
    이미 많이 내린 경우 감점한다. 레짐/학습 배수와 무관하게 항상 고정폭으로 깎는다.
    [2026-07-26 추가] 롱에 "너무 많이 떨어진 경우"(자유낙하 중일 가능성) 페널티 신설.
    22만행 실측으로 확인해보니, 롱 고득점(50점+) 구간이 나쁜 이유 중 하나가 recent_pct가
    -10% 넘게 떨어진(아직 안 멈춘 급락) 케이스가 새고 있었기 때문이었다 — 승률 27.0%로
    최악. 기존 페널티는 "이미 많이 오른"(추격매수) 경우만 봤지 "이미 많이 떨어진"(아직
    안 멈춘 급락) 경우는 전혀 안 걸렀다 — RSI 하한(20)으로 일부 걸러지지만 완전히
    겹치진 않아서(RSI 25인데 recent_pct -12%인 경우도 있음) 별도로 추가했다. 단,
    -4~-10% 구간은 오히려 실측 승률이 제일 좋아서(48~56%) 건드리지 않는다 — 딱
    -10% 넘는 극단적인 경우만 감점.
    [2026-08-06 검토 후 반려] 숏 60~70점대 미검증 잔여그룹(n=352)에서 recent_pct>10%가
    승률 5.0%(n=20)로 극단적으로 나빠 보여서 대칭 페널티를 추가해봤는데, 전체 60~70점
    구간에 적용해보니 오히려 승률이 49.9%→43.5%로 더 나빠졌다(n=827→492) — n=20짜리
    효과가 실제로는 노이즈였던 것으로 판단, 반영하지 않기로 함(이 프로젝트에서 반복
    경고했던 "표본 20~30건 조합은 재현 안 됨" 패턴을 그대로 밟을 뻔함).
    """
    try:
        e = extension_pct if extension_pct is not None else 0.0
        if direction == 'long':
            if e >= 10: return -25
            elif e >= 6: return -15
            elif e >= 4: return -5
            elif e <= -10: return -20
            return 0
        else:
            if e <= -10: return -25
            elif e <= -6: return -15
            elif e <= -4: return -5
            return 0
    except Exception:
        return 0

def score_overextension_penalty_cap(final_score, ema_pts, pp_pts, cvd_pts, oi_pts, m30_pts, volz_pts, liq_pts,
                                     maxes_override=None):
    """
    과열 상한 캡. v3 롱/숏 세부 7개 항목은 개별로 보면 forward-return과의 상관관계가
    거의 0(실측: -0.08~+0.05)이라 무해해 보이는데, 59시간치 실측 데이터로 확인해보니
    "7개 중 5개 이상이 동시에 거의 만점(90%+)"인 경우에만 60분 후 시장대비 초과수익률이
    뚜렷하게 마이너스(-0.52%)로 뒤집혔다(0~4개 겹칠 땐 오히려 점수가 높을수록 좋아지는
    정상적인 패턴이었음). "모든 지표가 동시에 GO"인 상태 = 이미 다 오른 뒤 반전 직전인
    경우가 많다는 뜻으로 해석한다.
    처음엔 고정 감점(-15)으로 시도했는데, 85점짜리가 71점이 되는 식으로 여전히 진입컷을
    넘는 경우가 많아서 실효성이 없었다(실측으로 확인함) — 그래서 감점이 아니라 진입컷보다
    확실히 낮은 값으로 상한을 씌우는 방식으로 바꿨다.
    maxes_override: [2026-07-21 추가] 숏 점수가 재조정(가격위치 위주, 3/55/2/0/2/2/5)되면서
    항목별 만점 기준이 롱과 달라져서, 호출하는 쪽에서 실제 배점 상한 리스트를 넘겨줄 수 있게 했다.
    안 넘기면 기존 롱 기준(10/40/8/10/8/8/5)을 그대로 쓴다.
    [2026-07-26 문턱 하향] 7/14~28 데이터(16만행)로 다시 확인해보니, 롱 60~70점대(상위
    극소수 구간, n=58~74)가 30분~4시간 전 구간에서 승률 19~46%로 계속 나쁘게 나왔다.
    그 구간을 실측 재현해보니 "4개 핵심요소 중 3개가 동시에 거의 만점"인 경우들이었고,
    "5개 이상 동시만점" 문턱으로는 이 케이스들을 못 걸러내고 있었다(문턱이 너무 높았음).
    그래서 5→4로 낮췄다 — 다만 이 재검증은 ema/cvd 항목까지 정확히 재현하지 못한
    근사 모델 기준이라(원시 CSV에 그 두 항목 원본이 없음), 정확한 최적 문턱값이라기보다
    "5는 너무 높다"는 방향성 확인 수준으로 봐야 한다. v8 자동학습으로 계속 검증 필요.
    """
    default_maxes = [10, 40, 8, 10, 8, 8, 5]
    mx_list = maxes_override or default_maxes
    maxes = list(zip([ema_pts, pp_pts, cvd_pts, oi_pts, m30_pts, volz_pts, liq_pts], mx_list))
    n_maxed = sum(1 for v, mx in maxes if mx > 0 and v >= mx * 0.9)
    if n_maxed >= 4:
        return min(final_score, 45)
    return final_score

def score_recent_reversal_bonus(recent_pct_3d):
    """[2026-10-02 신설, 같은날 배점 축소] PDF 분석(trading_score_system_analysis)이 제안한
    V9 구조 중 '최근 누적 변화' 슬롯을 검증한 결과: 처음엔 모멘텀추종(많이 올랐으면 가산)으로
    설계했더니 24h corr -0.075로 역신호였음. 반전(평균회귀, 많이 떨어졌으면 가산)으로
    재설계하니 9/19~10/2 워크포워드 3개 폴드(시간순 분리)에서 fold2/3는 개선(24h 0.093→0.112,
    0.086→0.234 등)했지만 fold1(초기 구간)은 원배점(15/10/6/3)에서 소폭 하락(0.127→0.122).
    배점을 절반(8/5/3/2)로 낮추니 fold1이 거의 원점수 수준으로 회복(0.126)되면서 fold2/3
    개선분은 대부분 유지됨(0.163~0.200대) — 그래서 절반 배점으로 확정.
    학습가중치/로지스틱모델/등위보정 체계를 안 건드리려고 기존 raw 가산식 안에 넣지 않고
    최종점수에 보너스로만 얹는다(그래서 calibration/logistic 재학습 없이도 안전)."""
    try:
        rp = recent_pct_3d
        if rp <= -10: return 8
        elif rp <= -5: return 5
        elif rp <= -2: return 3
        elif rp <= 0: return 2
        return 0
    except Exception:
        return 0

def score_cv_long_bonus(price_cv_24h):
    """[2026-10-02 신설] 매집/분산(price_cv_24h)에 쓰던 궤적지표를 롱/숏 점수에도 적용.
    9/19~10/2 데이터로 10분위 분석한 결과 fwd_24h/48h가 비단조(역U자) 관계 — 너무 조용하거나
    (죽은 코인) 너무 날뛴(이미 과열) 구간은 나쁘고 중간상단(0.0152~0.025)이 최적(fwd_24h
    +1.5%, fwd_48h +2.0~2.5%, 전체평균 대비 2~3배). prepump의 score_price_cv와 버킷경계가
    거의 동일(같은 지표라 당연) — 다만 여긴 보조 보너스라 배점은 축소."""
    try:
        cv = price_cv_24h
        if cv < 0.00723: return 0
        elif cv < 0.00857: return 3
        elif cv < 0.0113: return 4
        elif cv < 0.0152: return 5
        elif cv < 0.0188: return 10
        elif cv < 0.025: return 8
        return 0
    except Exception:
        return 0

def score_cv_short_bonus(price_cv_24h):
    """[2026-10-02 신설] 같은 지표를 숏 방향으로 — 10분위 분석에서 fwd가 일관되게 음수로
    나온 구간은 '이미 과열된 최상단'(cv>=0.025, fwd_24h -0.79%/fwd_48h -0.41%) 하나뿐이라
    그 구간만 보너스. 나머지 구간은 숏에 유리하다는 근거가 약해 0점."""
    try:
        if price_cv_24h >= 0.025: return 8
        return 0
    except Exception:
        return 0

# [2026-10-11 추가] 3일 급등 후 숏 보너스 on/off — score_runup_short_bonus 주석 참고.
# [2026-10-11 같은날 기본 OFF] 다른 쓰레드 홀드아웃(10/8~10/10) 검증과 합쳐 다시 보니, 독립
# 에피소드 기준(같은 종목 12h 내 재발생은 1건)으로 10/8 이후 recent_pct>=10 첫 발생 8건은
# 24h 평균 -0.47%(숏 기준 손실)/승률 38%로 재현이 안 됐고, 전체 46건 중 17%는 24h 안에 +7% 이상
# 더 올라 10배 레버리지면 청산 구간이었다. 기간 전체 평균은 좋지만(초과수익 +2.4%) 최근에 깨지고
# 스퀴즈 위험이 커서, 표본이 더 쌓여 재검증될 때까지 꺼둔다. 켜려면 True.
USE_RUNUP_SHORT_BONUS = False

def score_runup_short_bonus(recent_pct_3d):
    """[2026-10-11 신설] 최근 3일(recent_pct, 72캔들) 급등 후 평균회귀 숏 보너스.
    9/26~10/11 수집 데이터(14.8만행)를 시간순 반반(~10/4 12시 / 이후)으로 나눠 검증:
      recent_pct>=10 → 24h 시장대비 초과수익(숏 기준) 전반 +3.68% / 후반 +3.11%
      recent_pct>=15 → 전반 +7.51% / 후반 +8.45% (단, 5~9개 종목에 집중 — 표본 주의)
    급등 상위 6종목(BAT/WAXP/ENJ/COS/EL/ICX)을 빼고 다시 봐도 >=10 구간이 전반 +3.49% /
    후반 +1.53%로 방향 유지 — 특정 종목 효과만은 아님. 기존 숏 점수에 이 보너스를 얹으면
    숏점수 >=55 구간 24h 초과수익이 후반 기준 +0.60% → +1.96%로 개선.
    횡보장은 score_price_position_short_range가 이미 recent_pct>=15를 40점으로 반영하므로
    중복 가산을 피하려고 calculate_short_score 쪽에서 횡보장일 땐 적용 안 함.
    반대로 롱 쪽 '3일 급락 후 반등' 보너스(score_recent_reversal_bonus)는 같은 검증에서
    상위 종목을 빼면 효과가 사라져서(+0.12% / -0.43%) 배점을 올리지 않았다."""
    try:
        rp = recent_pct_3d
        if rp >= 15: return 8
        elif rp >= 10: return 5
        return 0
    except Exception:
        return 0

CANDLE_HOURS = {"1h": 1, "2h": 2, "6h": 6, "12h": 12}

def _dwell_hours(bool_series):
    """[2026-10-02 신설] PP(RSI/BB)도 결국 스냅샷 하나라는 지적 반영 — 캔들 시리즈 끝에서부터
    조건이 연속으로 유지된 캔들 개수를 세고 CANDLE_INTERVAL로 환산해 '체류시간(시간)'을 구한다.
    추가 API호출 없이 이미 fetch된 df['RSI']/BB 시리즈만 사용."""
    try:
        count = 0
        for v in reversed(list(bool_series)):
            if v:
                count += 1
            else:
                break
        return count * CANDLE_HOURS.get(CANDLE_INTERVAL, 1)
    except Exception:
        return 0.0

def score_dwell_long_bonus(rsi_dwell_os_h, bb_dwell_low_h):
    """[2026-10-02 신설] RSI 과매도(<40)/BB하단(<30) 체류시간 — 9/19~10/2 데이터 8분위 분석
    결과 RSI과매도는 체류시간 늘어날수록 fwd_24h가 대체로 우상향(1.09%→1.52%), BB하단은
    평소엔 평평하다가 최상위 구간(7h+)에서만 급등(1.99%) — 그래서 RSI는 완만한 계단식,
    BB는 극단구간 한정 보너스로 설계."""
    try:
        s = 0
        if rsi_dwell_os_h >= 6.9: s += 6
        elif rsi_dwell_os_h >= 4.6: s += 4
        elif rsi_dwell_os_h >= 3.0: s += 3
        elif rsi_dwell_os_h >= 1.0: s += 2
        if bb_dwell_low_h >= 7.3: s += 4
        return s
    except Exception:
        return 0

def score_dwell_short_bonus(rsi_dwell_ob_h, bb_dwell_high_h):
    """[2026-10-02 신설] RSI 과매수(>60)/BB상단(>70) 체류시간 — 같은 분석에서 RSI과매수는
    체류시간 2.5~7.6h 구간에서 fwd_24h가 가장 깊게(-1.3%대) 음전, 그 이상(7.6h+)은 살짝
    되돌아와서(-0.41%) 종모양 상단 제한을 둠. BB상단은 2.5h부터 꾸준히 음전(-0.43~-0.49%)
    이라 단순 계단식."""
    try:
        s = 0
        if 2.5 <= rsi_dwell_ob_h < 7.6: s += 6
        elif 4.2 <= rsi_dwell_ob_h: s += 2  # 위 분기와 안 겹치는 7.6h+ 꼬리만 적용
        elif 1.5 <= rsi_dwell_ob_h < 2.5: s += 3
        elif 0.86 <= rsi_dwell_ob_h < 1.5: s += 1
        if bb_dwell_high_h >= 2.5: s += 4
        return s
    except Exception:
        return 0

# [2026-12-06 전면 교체] 롱/숏 점수 = "4h 시장대비 기대수익(%) 예측값"에 비례하는 방향성 강도.
# 기존 가산식(EMA 추세가점·RSI<20 감점·레짐별 대체판·캡·보너스 등)은 재료 지표 자체는 신호가 있는데
# 조합 과정에서 신호가 망가져 있었다(4h IC: 빗썸 롱 +0.01, 바이낸스 롱-숏 +0.06 → "50점+ 역방향" 현상).
# 빗썸 46종목 9/26~12/6, 바이낸스 368종목 11/23~12/6 을 5개 기간으로 나눠 4h 초과수익 IC 부호가
# 전 기간 같은 지표만 남김(전부 평균회귀형). OI/펀딩/롱숏비/VolZ/EMA정배열은 기간마다 부호가 뒤집혀 제외.
# 학습: 빗썸 앞 2/3 기간 릿지회귀. 검증(학습 미사용): 빗썸 뒤 1/3 4h IC 0.194(기존 0.093),
#   바이낸스 전체 0.117(기존 0.060), 예측 구간별 4h 수익률·승률이 양쪽 모두 단조증가.
# 점수 = 예측값/0.4%×100 (50점 = 기대 +0.2%, 각 방향 상위 10~17%). 롱>0이면 숏=0 — 한 방향에만 점수가 붙는다.
# 재학습: 같은 방식으로 계수만 바꾸면 됨(analysis/check_reversion_score.py 로 구간표 확인).
REVERSION_SCORE_SCALE = 0.4  # 이 예측 초과수익(%)이 100점
_REVERSION_TERMS = (  # (지표, 하한, 상한, 학습평균, 계수 %/단위)
    ('rsi', 24.3, 70.6, 47.09, 0.003415),
    ('bb_percent', -15.3, 111.0, 44.23, -0.003159),
    ('rsi_delta', -19.8, 20.9, -0.01, -0.009832),
    ('gap_atr', -3.67, 3.06, -0.32, 0.019547),     # (가격/EMA20-1)% ÷ ATR%
    ('ema60_gap', -7.72, 6.43, -1.01, -0.025759),  # (가격/EMA60-1)%
    ('recent_pct', -15.58, 13.46, -2.19, -0.009067),  # 최근 3일 변화율%
)
_REVERSION_INTERCEPT = -0.060678


def predict_reversion_return(rsi, bb_percent, rsi_delta, price, ema20, ema60, atr_pct, recent_pct):
    """4h 시장대비 기대수익(%) 예측. 계산 불가(None/NaN/0나누기) 지표는 학습평균으로 둬서 영향 0."""
    def ratio_pct(a, b):
        try:
            return (a / b - 1) * 100
        except Exception:
            return None
    gap20 = ratio_pct(price, ema20)
    try:
        gap_atr = gap20 / atr_pct if gap20 is not None and atr_pct and atr_pct > 0 else None
    except Exception:
        gap_atr = None
    x = {'rsi': rsi, 'bb_percent': bb_percent, 'rsi_delta': rsi_delta, 'gap_atr': gap_atr,
         'ema60_gap': ratio_pct(price, ema60), 'recent_pct': recent_pct}
    pred = _REVERSION_INTERCEPT
    for k, lo, hi, mean, c in _REVERSION_TERMS:
        try:
            v = float(x[k])
        except Exception:
            v = mean
        if not math.isfinite(v):
            v = mean
        pred += c * min(max(v, lo), hi)
    return pred


def _reversion_score(pred, sign):
    return int(max(0, min(100, round(sign * pred / REVERSION_SCORE_SCALE * 100))))


def _reversion_strength_diagnostics(rsi, bb_percent, rsi_delta, price, ema20, ema60,
                                    atr_pct, recent_pct, long_score, short_score):
    """Logging only: unrounded 4h RELATIVE forecast and uncapped points.
    These fields are not probabilities, entry thresholds, or replacement scores.
    """
    pred = predict_reversion_return(rsi, bb_percent, rsi_delta, price, ema20, ema60,
                                    atr_pct, recent_pct)
    if not math.isfinite(pred):
        return {}
    diag = {"relative_forecast_4h_pct": pred, "score_scale_pct": REVERSION_SCORE_SCALE}
    for side, sign, final_score in (("long", 1, long_score), ("short", -1, short_score)):
        raw = sign * pred / REVERSION_SCORE_SCALE * 100
        rounded = round(raw)
        pre = _reversion_score(pred, sign)
        diag.update({
            f"{side}_raw_points_signed": raw,
            f"{side}_strength_uncapped": max(0.0, raw),
            f"{side}_score_pre_adjustment": pre,
            f"{side}_floor_clipped": int(rounded < 0),
            f"{side}_ceiling_clipped": int(rounded > 100),
            f"{side}_zero_saturated": int(pre == 0),
            f"{side}_hundred_saturated": int(pre == 100),
            f"{side}_adjustment_points": int(final_score) - pre,
        })
    return diag


def calculate_long_score(rsi, bb_percent, cvd_diff, vol_window_sum, ls_ratio, oi_change_pct, chg_30m,
                          price_chg, extension_pct, vol_z=0.0, rsi_delta=0.0,
                          atr_pct=0.0, ema20=None, ema60=None, oi_notional_usd=None,
                          funding_rate=0.0, trade_value_usd=None,
                          price=None, ema120=None, vol_24h_m=0, regime='normal', exchange='bithumb',
                          ema20_slope_pct=0.0, recent_pct_3d=0.0, price_cv_24h=0.0,
                          rsi_dwell_os_h=0.0, bb_dwell_low_h=0.0):
    """롱 방향성 강도 0~100(위 주석 참고). 시그니처는 호출부 호환용으로 유지 — 안 쓰는 인자 있음."""
    pred = predict_reversion_return(rsi, bb_percent, rsi_delta, price, ema20, ema60, atr_pct, recent_pct_3d)
    return _reversion_score(pred, 1)


def calculate_short_score(rsi, bb_percent, cvd_diff, vol_window_sum, ls_ratio, oi_change_pct, chg_30m,
                           price_chg, extension_pct, vol_z=0.0, rsi_delta=0.0,
                           atr_pct=0.0, ema20=None, ema60=None, oi_notional_usd=None,
                           funding_rate=0.0, trade_value_usd=None,
                           price=None, ema120=None, vol_24h_m=0, regime='normal', exchange='bithumb',
                           ema20_slope_pct=0.0, price_cv_24h=0.0,
                           rsi_dwell_ob_h=0.0, bb_dwell_high_h=0.0, recent_pct=0.0):
    """숏 방향성 강도 0~100 — 롱과 같은 예측값의 음수 쪽."""
    pred = predict_reversion_return(rsi, bb_percent, rsi_delta, price, ema20, ema60, atr_pct, recent_pct)
    return _reversion_score(pred, -1)


# ============================================================
# Pre-Pump / Pre-Short 점수 체계 (100점 만점, 매집형 개편안 v3) — "출발 전 매집 구간" 탐지
#   장기 매집 사이클(며칠~몇 주) 탐지용으로 완전히 새로 설계. 기존 v1/v2는 "롱/숏
#   진입"(추세추종) 로직을 그대로 갖다 써서 EMA 정배열·RSI·30분모멘텀 비중이 과도했고,
#   그 결과 "이미 많이 오른 종목"이 오히려 고득점하는 모순이 있었다는 지적을 반영해
#   OI 지속성·CVD 누적·EMA 압축·박스권 위치 중심으로 재설계했다.
#
#   매집(prepump) 100점 = OI지속증가(25) + CVD누적증가(20) + EMA압축도(15)
#                        + ATR(10) + VolZ(10) + 가격위치(20일박스, 10) + RSI(5) + 최근3일상승패널티(5)
#   분산(preshort) 100점 = OI감소·불일치(25) + CVD지속감소(20) + EMA과이격(15)
#                         + ATR급증(10) + VolZ폭발(10) + 신고가부근(10) + RSI70+(5) + 최근급등(5)
#   ENABLE_PREPUMP_SCORE=False면 process_ticker에서 아예 호출하지 않고 0을 채운다.
#
# [원안 대비 구현 메모 — 서버가 갖고 있는 데이터 한계로 근사한 부분]
#   - OI 지속성은 "1시간 변화율"(oi_change_pct)을 그대로 쓴다. 원안처럼 진짜 며칠짜리
#     누적 OI 추이를 보려면 별도의 장기 OI 히스토리 캐시가 필요한데, 그건 이번 개편
#     범위 밖이라 1h 변화율로 근사했다 — 절대적 지속성이 아니라 "지금 이 순간의 유입
#     강도"로 봐야 함.
#   - 가격위치(20일박스)/최근3일상승률은 fetch_candlestick이 이미 받아온 캔들(df)에서
#     최근 N개를 뽑아 계산한다. N은 "일수"가 아니라 "캔들 개수"로 고정했다(예: 20일
#     박스 → 최근 20캔들, 3일 상승률 → 기준봉이 1h면 최근 72캔들). 기준봉을 바꾸면
#     같이 바뀐다 — 1h가 아니면 원안의 "일" 단위와 정확히 안 맞을 수 있다.
#   - CVD 누적증가의 "가격 횡보+CVD↑ → +3, 가격 하락+CVD↑ → +5" 보너스는 가격 지표로
#     30분 변동률(chg_30m)을 재사용했다.
# ============================================================

def _ema_spread_pct(ema20, ema60, ema120):
    """EMA20/60/120 세 값이 서로 얼마나 벌어져 있는지(%, ema60 기준)."""
    try:
        if not ema20 or not ema60 or not ema120 or ema60 <= 0:
            return None
        return (max(ema20, ema60, ema120) - min(ema20, ema60, ema120)) / ema60 * 100
    except Exception:
        return None

# ============================================================
# [2026-09-29 재개편 v5] 매집(prepump)/분산(preshort) — v4(09-28)에 "궤적 지표"
# price_cv_24h(최근 1일 캔들 종가의 변동계수, std/mean) 추가. 계기: 사용자가
# "10분 간격 스냅샷 1개로 장기 매집을 판정하는 게 말이 되냐"고 지적 — 맞는
# 말이었다. v4까지의 모든 서브지표(OI/CVD/ATR/RSI 등)는 전부 "그 시점 값 1개"였고,
# 진짜로 여러 시점(캔들 수십 개)의 궤적 자체를 보는 지표가 없었다.
#
# 28만행에서 price_cv_24h(최근 24캔들 종가의 std/mean)를 직접 계산해 검증한 결과:
#   - 단순 선형 상관은 음수(-0.13~-0.16, "압축될수록 좋다")였지만, 10분위로
#     쪼개보니 실제로는 비단조(가운데가 좋고 양끝이 나쁜) 관계였다:
#     최하위 10%(사실상 죽은 코인, CV<0.32%) 평균수익률 -0.78% (나쁨)
#     최상위 10%(이미 날뛴 뒤, CV>2.4%) 평균수익률 -1.81% (최악)
#     70~90%ile 구간(CV 1.3~2.4%, "적당히 압축") 평균수익률 +0.95~+1.59% (최고)
#   - 이 비단조 구간을 그대로 버킷화하니 corr +0.207~+0.221(24h/48h)로 기존
#     ATR 단독(+0.20)보다도 강했고, ATR과 상관 0.77로 겹치는 정보지만 완전히
#     같지는 않아 둘을 합치니 더 좋아졌다(+0.224, 단독보다 개선).
#   - v4→v5 전체 검증(28만행): 매집 corr 24h +0.211→+0.252, 48h +0.256→+0.298
#     (48h까지 계속 커짐 — "장기 매집 지표"라는 원래 설계 의도에 더 부합).
#     분산은 24h -0.183→-0.175로 소폭 하락했지만 48h -0.095→-0.125로 개선.
#   서버는 이미 기준봉 캔들(df)을 갖고 있어 별도 API 호출 없이 df['close']의
#   최근 N개(1h봉 기준 24개)로 계산한다 — CANDLE_INTERVAL이 바뀌면 캔들수도
#   비례 조정(기존 candles_per_3d와 동일한 패턴).
# ============================================================

def _ema_spread_pct(ema20, ema60, ema120):
    """EMA20/60/120 세 값이 서로 얼마나 벌어져 있는지(%, ema60 기준)."""
    try:
        if not ema20 or not ema60 or not ema120 or ema60 <= 0:
            return None
        return (max(ema20, ema60, ema120) - min(ema20, ema60, ema120)) / ema60 * 100
    except Exception:
        return None

def score_oi_persistence(oi_change_pct, direction):
    """[2026-09-28 뒤집음] OI 증가할수록 오히려 이후 수익률이 낮았음(실측, 레버리지
    롱 유입→스퀴즈 추정) — 방향을 반대로. 2026-09-29 배점 소폭 축소(price_cv 추가분 확보)."""
    try:
        if direction == 'prepump':
            if oi_change_pct <= -3: return 12
            elif oi_change_pct <= -1: return 9
            elif oi_change_pct <= 1: return 6
            elif oi_change_pct <= 3: return 2
            return 0
        else:
            if oi_change_pct >= 3: return 6
            elif oi_change_pct >= 1: return 4
            elif oi_change_pct >= -1: return 2
            return 0
    except Exception:
        return 0

def score_atr_state(atr_pct, direction):
    """ATR 점수(2026-09-29 배점 소폭 축소, 32→20/22 — price_cv_24h와 0.77 상관으로
    정보가 겹치지만, 둘을 합쳐야 corr이 더 커져서(실측) 완전 제거는 안 하고 축소만)."""
    try:
        if direction == 'prepump':
            if 1.0 <= atr_pct <= 2.0: return 20
            elif 0.5 <= atr_pct < 1.0: return 15
            elif 2.0 < atr_pct <= 3.0: return 9
            elif atr_pct > 3.0: return 0
            return 4
        else:
            if atr_pct >= 4.0: return 22
            elif atr_pct >= 3.0: return 12
            elif atr_pct >= 2.0: return 4
            return 0
    except Exception:
        return 0

def score_price_cv(price_cv_24h, direction):
    """
    [2026-09-29 신설] 최근 24캔들(≈1일) 종가의 변동계수(std/mean) — 스냅샷이
    아니라 "최근 하루 동안 실제로 얼마나 조용히 압축돼왔는지"를 보는 궤적 지표.
    28만행 10분위 분석 결과 비단조(U자 반대) 관계였다: 너무 낮으면(죽은 코인)
    나쁘고, 너무 높으면(이미 날뛴 뒤) 최악, 중간 상단(1.3~2.4%)이 최적.
    매집=이 최적구간을 채점, 분산=반대로 "이미 과열된 최상위 구간"을 채점.
    """
    try:
        cv = price_cv_24h
        if direction == 'prepump':
            if cv < 0.006: return 0
            elif cv < 0.007: return 6
            elif cv < 0.0087: return 15
            elif cv < 0.0106: return 21
            elif cv < 0.0129: return 13
            elif cv < 0.0166: return 19
            elif cv < 0.0241: return 24
            return 0
        else:
            if cv >= 0.0241: return 20
            elif cv >= 0.0166: return 6
            return 0
    except Exception:
        return 0

def _zigzag_hl_flag(closes, threshold=0.02, lookback=100):
    """[2026-09-29 신설] causal(미래참조 없는) ZigZag로 최근 스윙 저점 2개를 확정하고
    higher-low(상승구조) 여부를 1/0으로 반환. 28만행 백테스트에서 상승장 48h +3.43%
    vs +2.91%, 횡보장 48h +1.54% vs +0.39%로 유의미한 차이 확인(하락장/고변동성은
    차이 없어 calculate_prepump_score 쪽에서 레짐 게이팅). threshold=2% 되돌림이
    나와야 스윙포인트가 확정되므로 그 시점까지의 정보만 사용, 미래 데이터 없음."""
    try:
        prices = list(closes[-lookback:]) if len(closes) > lookback else list(closes)
        if len(prices) < 10:
            return 0
        direction_state = None
        last_extreme = prices[0]
        troughs = []
        for p in prices[1:]:
            if last_extreme == 0:
                continue
            change = (p - last_extreme) / last_extreme
            if direction_state is None:
                if change >= threshold:
                    troughs.append(last_extreme)
                    direction_state = 'up'
                    last_extreme = p
                elif change <= -threshold:
                    direction_state = 'down'
                    last_extreme = p
            elif direction_state == 'up':
                if p >= last_extreme:
                    last_extreme = p
                else:
                    retrace = (last_extreme - p) / last_extreme
                    if retrace >= threshold:
                        direction_state = 'down'
                        last_extreme = p
            else:
                if p <= last_extreme:
                    last_extreme = p
                else:
                    retrace = (p - last_extreme) / last_extreme
                    if retrace >= threshold:
                        troughs.append(last_extreme)
                        direction_state = 'up'
                        last_extreme = p
        if len(troughs) >= 2:
            return 1 if troughs[-1] > troughs[-2] else 0
        return 0
    except Exception:
        return 0

def score_structure_hl(hl_flag, regime='normal'):
    """[2026-09-29 신설] 최근 저점이 이전 저점보다 높은 구조(higher-low, 매집형 파형).
    상승장/횡보장에서만 유효(백테스트 근거는 _zigzag_hl_flag 주석), 하락장/고변동성은 0점.
    분산(preshort) 쪽은 대칭 신호(lower-high)가 백테스트에서 방향성 판별력 없음이
    확인돼(오히려 상승장에서 LH=1일 때 수익률이 더 높게 나옴, 변동성 혼입 추정)
    배점하지 않음 — DTW 템플릿 매칭으로 별도 검증 예정."""
    try:
        if regime not in ('상승장', '횡보장'):
            return 0
        return 10 if hl_flag else 0
    except Exception:
        return 0

def score_box_position(current_price, box_high, box_low, direction):
    """가격 위치 점수(매집 8점/분산 8점, 2026-09-29 배점 소폭 축소)."""
    try:
        if box_high is None or box_low is None or box_high <= box_low:
            return 0
        pos_pct = (current_price - box_low) / (box_high - box_low) * 100
        if direction == 'prepump':
            if pos_pct <= 25: return 8
            elif pos_pct <= 50: return 6
            elif pos_pct <= 80: return 3
            return 0
        else:
            if pos_pct >= 80: return 8
            elif pos_pct >= 60: return 4
            return 0
    except Exception:
        return 0

def score_rsi_box(rsi, direction):
    """RSI 점수(매집 16점/분산 18점, 2026-09-29 배점 소폭 축소 — price_cv 추가분 확보)."""
    try:
        if direction == 'prepump':
            if 45 <= rsi <= 60: return 16
            elif 40 <= rsi < 45: return 13
            elif 60 < rsi <= 70: return 8
            elif 30 <= rsi < 40: return 6
            return 0
        else:
            if rsi >= 70: return 18
            elif rsi >= 60: return 11
            return 0
    except Exception:
        return 0

def score_recent_move(recent_pct, direction):
    """최근 움직임 점수(매집 14점/분산 26점, 2026-09-29 배점 소폭 축소, 순위는 유지 —
    분산 쪽은 여전히 ATR 다음으로 강력한 신호라 최대 배점 유지 수준)."""
    try:
        if direction == 'prepump':
            if recent_pct <= 3: return 14
            elif recent_pct <= 7: return 9
            elif recent_pct <= 10: return 6
            elif recent_pct <= 15: return 2
            return 0
        else:
            if recent_pct >= 15: return 26
            elif recent_pct >= 10: return 16
            elif recent_pct >= 5: return 6
            return 0
    except Exception:
        return 0

def score_ema_compression(ema20, ema60, ema120, direction):
    """EMA 압축도(매집 6점만 유지, 분산 0, 2026-09-29 배점 소폭 축소)."""
    if direction != 'prepump':
        return 0
    spread = _ema_spread_pct(ema20, ema60, ema120)
    if spread is None:
        return 0
    aligned_up = ema20 > ema60 > ema120
    aligned_down = ema20 < ema60 < ema120
    if spread <= 0.3: return 6
    elif aligned_up and spread <= 1.0: return 5
    elif aligned_up: return 3
    elif aligned_down: return 2
    return 1

# ============================================================
# [2026-10-12] 매집/분산 v7 — "조용한 눌림 매집" / "과열 분산"으로 재설계
# 9/19~10/12 1시간 표본(2.16만행)에서 v6 구성요소별 순위상관(24h/48h 시장대비 초과수익)을
# 기간 전반(~10/4)/후반으로 나눠 다시 봤더니:
#   - 꾸준히 맞는 것: 3일 등락 낮을수록(+0.15/+0.07), 20캔들 박스 하단일수록(+0.15/+0.08),
#     RSI·BB% 낮을수록, 가격이 EMA20 아래(-0.5~-4%)일수록 좋음 → 매집 = "많이 안 오른, 눌린 자리"
#   - v6에서 반대로 작용하던 것: RSI 45~60 우대(실제론 낮을수록 좋음), EMA 압축 가점(-0.10/0),
#     higher-low 가점(-0.07/0), OI 반전(≈0) → v7에서 제외
#   - 상승장 HL 가점 때문에 레짐 반영 후 매집≥80이 전체 행의 25%로 폭증하던 문제도 같이 해소
#   - 하락장 ×0.5는 신호를 아예 없애서, 하락장에선 컷을 사실상 90으로 올리는 ×0.89로 완화
# 검증(독립 사건 12h 쿨다운, 12h/24h 승률 · 24h 시장대비 초과수익):
#   매집≥80  v6: 전반 52/55% +0.30 | 10/4~10/9 43/36% +0.08 | 최근3일 55/53% +0.04 (행 14.6%)
#            v7: 전반 71/73% +1.27 | 10/4~10/9 44/39% +0.64 | 최근3일 85/82% +0.91 (행 4.3%)
#            (10/4~10/9는 무작위 롱 24h 승률이 32%인 하락 구간 — 절대 승률은 낮아도 시장은 이김)
#   분산≥80  v6: 전반 80/80% (20건) | 최근3일 50/60% (6건) — 정확하지만 거의 안 뜸(행 0.6%)
#            v7: 전반 70/68% +2.32 (81건) | 10/4~10/9 71/57% (7건) | 최근3일 44/75% +8.07 (12건) (행 1.8%)
#            10배 6h 청산 4~13% — calc_liq_risk 권장 레버리지를 반드시 같이 볼 것
# 주의: 구간 선택에 두 기간 패턴을 모두 참고했으므로 낙관 편향 가능. 매일 리포트에서 추적.
# PREPUMP_SCORE_VERSION = 6 으로 바꾸면 v6 그대로 복귀.
# ============================================================
PREPUMP_SCORE_VERSION = 7

def _prepump_v7(current_price, box_high, box_low, ema20, rsi, recent_pct, atr_pct, price_cv_24h, regime):
    s = 0
    rp = recent_pct if recent_pct is not None else 0.0
    s += 20 if rp <= -10 else 18 if rp <= -5 else 12 if rp <= -2 else 8 if rp <= 0 else 4 if rp <= 3 else 0 if rp <= 10 else -10
    if box_high is not None and box_low is not None and box_high > box_low:
        bp = (current_price - box_low) / (box_high - box_low) * 100
        s += 15 if bp <= 10 else 12 if bp <= 25 else 7 if bp <= 50 else 2 if bp <= 80 else 0
    if ema20:
        ed = (current_price / ema20 - 1) * 100
        s += 8 if ed < -4 else 15 if ed <= -0.5 else 6 if ed <= 0.5 else 2 if ed <= 2 else 0
    s += 12 if rsi < 30 else 15 if rsi <= 40 else 12 if rsi <= 45 else 8 if rsi <= 50 else 4 if rsi <= 55 else 0
    a = atr_pct or 0.0
    s += 0 if a < 0.5 else 4 if a < 0.9 else 7 if a < 1.5 else 10 if a <= 3 else 0
    cv = price_cv_24h or 0.0
    s += 0 if cv < 0.006 else 10 if 0.0166 <= cv < 0.0241 else 6 if 0.0129 <= cv < 0.0166 else 3
    score = s * 100 / 78
    if regime == '하락장':
        score *= 80 / 90
    return max(0, min(round(score), 100))

def _preshort_v7(current_price, box_high, box_low, ema20, rsi, recent_pct, atr_pct, bb_percent):
    s = 0
    rp = recent_pct if recent_pct is not None else 0.0
    s += 25 if rp >= 15 else 18 if rp >= 10 else 8 if rp >= 5 else 0 if rp >= -2 else -10
    s += 18 if rsi >= 70 else 12 if rsi >= 60 else 4 if rsi >= 55 else 0
    if ema20:
        ed = (current_price / ema20 - 1) * 100
        s += 18 if ed >= 4 else 12 if ed >= 2 else 5 if ed >= 0.5 else 0
    bb = bb_percent if bb_percent is not None else 50
    s += 12 if bb >= 100 else 9 if bb >= 80 else 4 if bb >= 60 else 0
    if box_high is not None and box_low is not None and box_high > box_low:
        bp = (current_price - box_low) / (box_high - box_low) * 100
        s += 8 if bp >= 80 else 4 if bp >= 60 else 0
    a = atr_pct or 0.0
    s += 9 if a >= 3 else 6 if a >= 2 else 3 if a >= 1.2 else 0
    return max(0, min(round(s * 100 / 81), 100))

def calculate_prepump_score(oi_change_pct, cvd_1h, ema20, ema60, ema120, atr_pct, vol_z,
                             current_price, box_high, box_low, rsi, recent_pct, chg_30m_pct=0.0,
                             regime='normal', price_cv_24h=0.0, hl_flag=0):
    """매집 총점(0~100 cap, 2026-09-29 v6)
    = OI반전(12)+ATR(20)+price_cv궤적(24)+RSI(16)+최근움직임(14)+가격위치(8)+EMA압축(6)
      +구조HL보너스(10, ZigZag higher-low, 상승장/횡보장만).
    CVD/VolZ는 v4에서 이미 노이즈로 확인돼 배점 없음(파라미터는 호출 호환용).
    HL보너스는 기존 배점 재조정 없이 얹고 100점에서 clip(과열 방지겸 재검증 부담 최소화).
    하락장에서는 신호가 무너지는 게 재확인돼(corr≈0) 0.5배 적용."""
    if not ENABLE_PREPUMP_SCORE:
        return 0
    if PREPUMP_SCORE_VERSION >= 7:
        try:
            return _prepump_v7(current_price, box_high, box_low, ema20, rsi, recent_pct, atr_pct, price_cv_24h, regime)
        except Exception:
            return 0
    try:
        score = (score_oi_persistence(oi_change_pct, 'prepump')
                 + score_atr_state(atr_pct, 'prepump')
                 + score_price_cv(price_cv_24h, 'prepump')
                 + score_rsi_box(rsi, 'prepump')
                 + score_recent_move(recent_pct, 'prepump')
                 + score_box_position(current_price, box_high, box_low, 'prepump')
                 + score_ema_compression(ema20, ema60, ema120, 'prepump')
                 + score_structure_hl(hl_flag, regime))
        if regime == '하락장':
            score *= 0.5
        return max(0, min(round(score), 100))
    except Exception:
        return 0

def calculate_preshort_score(oi_change_pct, cvd_1h, ema20, ema60, ema120, atr_pct, vol_z,
                              current_price, box_high, box_low, rsi, recent_pct, chg_30m_pct=0.0,
                              regime='normal', price_cv_24h=0.0, bb_percent=None):
    """분산 총점(0~100, 2026-09-29 v5)
    = OI반전(6)+ATR(22)+price_cv궤적(20)+RSI(18)+최근급등(26)+가격위치(8).
    28만행 검증: 24h corr -0.183→-0.175(소폭 하락), 48h -0.095→-0.125(개선)."""
    if not ENABLE_PREPUMP_SCORE:
        return 0
    if PREPUMP_SCORE_VERSION >= 7:
        try:
            return _preshort_v7(current_price, box_high, box_low, ema20, rsi, recent_pct, atr_pct, bb_percent)
        except Exception:
            return 0
    try:
        score = (score_oi_persistence(oi_change_pct, 'preshort')
                 + score_atr_state(atr_pct, 'preshort')
                 + score_price_cv(price_cv_24h, 'preshort')
                 + score_rsi_box(rsi, 'preshort')
                 + score_recent_move(recent_pct, 'preshort')
                 + score_box_position(current_price, box_high, box_low, 'preshort'))
        return max(0, min(round(score), 100))
    except Exception:
        return 0


# ── 동적 진입 컷오프 ─────────────────────────────────────────
# 점수 컷을 75로 고정하지 않고, 시장 상태(전 코인 평균 ATR%)에 따라 조정한다.
#   횡보장(평균 ATR% 낮음)  → 컷 상향 (신호 남발 방지)
#   추세장(평균 ATR% 높음)  → 컷 하향 (기회 포착)
current_min_score = MIN_SCORE  # score_updater가 매 사이클 갱신, GUI가 읽어서 색칠 기준으로 사용
current_min_score_upbit = MIN_SCORE  # 업비트 파이프라인 전용(빗썸과 독립적으로 시장상태에 따라 갱신)

# ============================================================
# [2026-07-19 추가] 시장 상태별 자동 가중치 조정 (v8 6단계)
#   주의: 아래 배수는 데이터로 최적화한 값이 아니라 "상승장엔 추세추종 지표를,
#   횡보장엔 평균회귀 지표를 더 본다"는 상식적 방향성만 반영한 1차 버전이다.
#   지난 실측(37,608행/32코인/4.5일)에서 v3 세부점수 개별 상관계수가 전부
#   |corr|<0.07로 약해서, 이 레짐 배수가 실제로 승률을 개선하는지는 아직
#   검증되지 않았다 — 로그가 몇 주치 더 쌓이면 detect_market_regime이 매긴
#   레짐별로 실제 forward return을 다시 갈라서 배수 자체를 재조정해야 한다.
#   배수는 항상 1.0 근처(0.7~1.3)로 제한해 레짐 판정이 잘못돼도 점수가
#   과하게 튀지 않게 했다.
# ============================================================
REGIME_WEIGHT_MULTIPLIERS = {
    #             ema   pp    cvd   oi    volz  m30   liq
    '상승장':   {'ema': 1.3, 'pp': 1.0, 'cvd': 1.1, 'oi': 0.9, 'volz': 0.9, 'm30': 1.1, 'liq': 1.0},
    '하락장':   {'ema': 1.1, 'pp': 1.0, 'cvd': 1.3, 'oi': 1.1, 'volz': 0.9, 'm30': 1.0, 'liq': 1.0},
    '횡보장':   {'ema': 0.7, 'pp': 1.3, 'cvd': 0.9, 'oi': 0.8, 'volz': 1.0, 'm30': 0.7, 'liq': 1.2},
    '고변동성': {'ema': 0.9, 'pp': 0.9, 'cvd': 1.0, 'oi': 1.0, 'volz': 1.3, 'm30': 0.8, 'liq': 1.0},
    'normal':   {'ema': 1.0, 'pp': 1.0, 'cvd': 1.0, 'oi': 1.0, 'volz': 1.0, 'm30': 1.0, 'liq': 1.0},
}
current_market_regime = 'normal'  # score_updater가 매 사이클 끝에 갱신, 다음 사이클 점수계산에 반영(1사이클 지연)
current_market_regime_upbit = 'normal'  # 업비트 전용

# [2026-10-02 추가] 레짐 디바운스 — SCORE_INTERVAL(10초)마다 그 순간 스냅샷(전종목 평균
# ATR%/EMA배열비율)만으로 바로바로 레짐이 바뀌던 걸 완화. trading_client.py의 "연결끊김"
# 깜빡임을 _stale_strike로 잡았던 것과 같은 패턴 — 후보 레짐이 REGIME_CONFIRM_CYCLES번
# 연속으로 나와야 실제 전환 확정, 아니면 직전 확정 레짐 유지.
REGIME_CONFIRM_CYCLES = 18  # (구버전 호환용, 현재 미사용 — 아래 REGIME_CONFIRM_SECONDS 사용)
# [2026-10-12 변경] 횟수 기준 → 시간 기준. 10/12 수집 로그에서 레짐이 상승장↔횡보장으로
# 5~10분마다 뒤집히는 게 확인됐다(3분 디바운스로는 부족). 서버(10초 주기)와 수집기(5분 주기)가
# 같은 기준을 쓰도록, 새 후보 레짐이 REGIME_CONFIRM_SECONDS 동안 계속 유지돼야 전환한다.
# 시작 직후('normal')에는 첫 판정을 바로 반영한다.
REGIME_CONFIRM_SECONDS = 900  # 15분
_regime_streak = {'bithumb': {'candidate': None, 'since': 0.0}, 'upbit': {'candidate': None, 'since': 0.0}}

def debounce_regime_value(state, confirmed, candidate, now=None):
    """공용 디바운스: state={'candidate','since'}를 갱신하고 확정 레짐을 돌려준다."""
    now = time.time() if now is None else now
    if confirmed in (None, 'normal'):
        state['candidate'] = None
        return candidate
    if candidate == confirmed:
        state['candidate'] = None
        return confirmed
    if candidate != state.get('candidate'):
        state['candidate'] = candidate
        state['since'] = now
        return confirmed
    if now - state.get('since', now) >= REGIME_CONFIRM_SECONDS:
        state['candidate'] = None
        return candidate
    return confirmed

# [2026-11-27 수동, 사용자 요청] 재시작 직후 레짐 오판 방지.
#   근거: 11/27 00:07 서버 재시작 → 바이낸스 레짐 normal 3분 → '하락장' 00:10~00:38(같은 시각 PC 수집기 상승장)
#   → 클라 '하락장 롱 제외'로 ATOM·REZ·ARB 롱 건너뜀(4h +0.92/+3.92/+3.01%). 원인: 확정 레짐이 normal이면
#   첫 후보를 바로 확정(디바운스 없음) + 재시작 직후 캔들 조회 실패로 일부 코인만 계산된 사이클.
#   ① 마지막 확정 레짐을 regime_state.json에 저장 → 재시작 때 30분 이내 값이면 그대로 이어받음
#   ② 이어받을 값이 없으면 새 후보도 15분(REGIME_CONFIRM_SECONDS) 유지돼야 확정(그동안 normal = 하락장 대기 안 함)
#   ③ 계산된 코인이 대상의 80% 미만인 사이클은 레짐을 안 바꿈
#   끄기: REGIME_RESTART_GUARD = False (예전 동작)
REGIME_RESTART_GUARD = True
REGIME_RESTORE_MAX_AGE_S = 1800   # 저장된 레짐을 이어받는 최대 경과 시간(초)
REGIME_MIN_RESULT_RATIO = 0.8     # 계산 성공 코인 비율이 이보다 낮은 사이클은 레짐 갱신 안 함
REGIME_STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'regime_state.json')
_regime_restore_done = set()
_regime_state_lock = threading.Lock()

def _regime_state_load():
    try:
        with open(REGIME_STATE_FILE, 'r', encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}

def _regime_state_save(exchange, regime):
    if regime in (None, 'normal'):
        return
    try:
        with _regime_state_lock:
            d = _regime_state_load()
            d[exchange] = {'regime': regime, 't': time.time()}
            tmp = REGIME_STATE_FILE + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(d, f, ensure_ascii=False)
            os.replace(tmp, REGIME_STATE_FILE)
    except Exception as e:
        print(f"레짐 저장 실패({exchange}): {e}")

def _debounce_regime(exchange, candidate, n_results=None, n_tickers=None):
    """candidate가 REGIME_CONFIRM_SECONDS 동안 계속 나와야 확정 레짐을 바꾼다."""
    confirmed = {'bithumb': current_market_regime, 'upbit': current_market_regime_upbit,
                 'binance': current_market_regime_binance}.get(exchange, current_market_regime)  # [2026-11-23] 바이낸스 탭
    state = _regime_streak.setdefault(exchange, {'candidate': None, 'since': 0.0})
    if not REGIME_RESTART_GUARD:
        return debounce_regime_value(state, confirmed, candidate)
    now = time.time()
    if exchange not in _regime_restore_done:  # 재시작 후 첫 호출: 저장된 확정 레짐 이어받기
        _regime_restore_done.add(exchange)
        if confirmed in (None, 'normal'):
            st = _regime_state_load().get(exchange) or {}
            try:
                age = now - float(st.get('t', 0))
            except Exception:
                age = 1e18
            if st.get('regime') not in (None, 'normal') and age <= REGIME_RESTORE_MAX_AGE_S:
                confirmed = st['regime']
                print(f"🧭 레짐 이어받음({exchange}): {confirmed} ({age/60:.0f}분 전 저장)")
    if n_tickers and n_results is not None and n_results < REGIME_MIN_RESULT_RATIO * n_tickers:
        return confirmed  # 일부 코인만 계산된 사이클 — 레짐 그대로
    if confirmed in (None, 'normal'):  # 이어받을 값 없음 → 새 후보도 15분 유지돼야 확정
        if candidate in (None, 'normal'):
            state['candidate'] = None
            return 'normal'
        if candidate != state.get('candidate'):
            state['candidate'] = candidate
            state['since'] = now
            return 'normal'
        if now - state.get('since', now) < REGIME_CONFIRM_SECONDS:
            return 'normal'
        state['candidate'] = None
        new = candidate
    else:
        new = debounce_regime_value(state, confirmed, candidate, now)
    _regime_state_save(exchange, new)
    return new

def detect_market_regime(results):
    """
    전체 코인 평균 ATR%(변동성)와 EMA 정배열/역배열 비율(추세 방향)로 시장 상태를
    4가지로 분류한다. compute_dynamic_min_score와 같은 입력(results)을 재사용한다.
    """
    try:
        atrs = [r.get('atr_pct', 0) for r in results if r.get('atr_pct', 0) > 0]
        if not atrs:
            return 'normal'
        avg_atr = sum(atrs) / len(atrs)

        bull = bear = 0
        for r in results:
            price = r.get('price'); e20 = r.get('ema20'); e60 = r.get('ema60'); e120 = r.get('ema120')
            if price is None or e20 is None or e60 is None or e120 is None:
                continue
            if e20 > e60 > e120 and price > e20:
                bull += 1
            elif e20 < e60 < e120 and price < e20:
                bear += 1
        total = bull + bear
        trend_bias = (bull - bear) / total if total > 0 else 0.0  # +1(전부 상승정배열) ~ -1(전부 하락역배열)

        if avg_atr >= 2.0:
            return '고변동성'
        elif trend_bias >= 0.15:
            return '상승장'
        elif trend_bias <= -0.15:
            return '하락장'
        return '횡보장'
    except Exception:
        return 'normal'

def compute_dynamic_min_score(results):
    """결과 리스트의 평균 ATR%로 시장 상태를 추정해 진입 컷을 반환한다.
    [2026-07-26 하향] 40 관심 / 45 추세장 진입 / 50 일반장 진입 / 55 횡보장
    (실측 최댓값 66점 기준 재조정 — score_overextension_penalty_cap 주석 및
    MIN_SCORE 정의부 참고)"""
    try:
        atrs = [r.get('atr_pct', 0) for r in results if r.get('atr_pct', 0) > 0]
        if not atrs:
            return MIN_SCORE
        avg = sum(atrs) / len(atrs)
        if avg >= 1.2:   # 강한 추세/변동장
            return 45
        elif avg <= 0.6:  # 횡보장
            return 55
        else:             # 보통
            return MIN_SCORE
    except Exception:
        return MIN_SCORE


# ============================================================
# [2026-07-19 추가] v8 — 실측 승률 기반 자동 가중치 학습 시스템
#   "점수표를 사람이 정하는 게 아니라 데이터가 정하게" 하는 요청을 반영한 구현.
#   흐름: 진입컷을 넘는 신호 발생 → signal_outcomes.csv에 그 순간 세부점수 스냅샷
#   기록(log_signal_open) → 15분마다 120분 이상 지난 미해결 신호를 1시간봉으로 다시
#   조회해 60분/120분 수익률·MFE·MAE 채움(resolve_signal_outcomes) → 해결된 신호가
#   충분히 쌓이면(SIGNAL_MIN_TOTAL) 컴포넌트별 상관관계로 배수 재계산
#   (analyze_and_update_weights) → learned_weights.json에 저장, calculate_long/
#   short_score가 다음 계산부터 자동 반영.
#
#   과최적화 방지 안전장치 (지난 대화에서 지적한 표본 부족/레짐 편중 문제 때문에 필수):
#     1) 표본 부족(<SIGNAL_MIN_SAMPLES_PER_COMPONENT) 컴포넌트는 배수를 안 건드림(유지)
#     2) 상관관계 부호가 반대로 나온(역신호로 확인된) 컴포넌트는 무조건 최소배수(0.5)로—
#        부호를 자동으로 뒤집어서 "매수신호였던 걸 매도신호로" 재해석하지는 않음
#     3) 한 번 재학습에 배수가 이전 값 대비 ±0.25 이상 못 움직임(급변 방지, 완만한 적응)
#     4) 전체 재학습은 해결된(=60/120분 뒤 결과가 이미 확정된) 신호만 사용 — 워크포워드,
#        미래 데이터 참조 없음
#     5) 재학습마다 weight_retrain_log.csv에 근거(상관계수/표본수/변경폭)를 남겨서
#        나중에 "왜 이 배수로 바뀌었는지" 추적 가능
#   그래도 근본적인 한계는 남는다 — 신호 자체가 드물게 나오는 구조라(진입컷 넘는
#   경우만 기록) SIGNAL_MIN_TOTAL(300건)까지 쌓이는 데도 실제로는 몇 주 걸릴 수 있고,
#   그 기간이 특정 장세에 쏠려 있으면 여전히 그 장세에 과적합된 배수가 나온다.
# ============================================================
SIGNAL_LOG_FILE = os.path.join(SCRIPT_DIR, "signal_outcomes.csv")
LEARNED_WEIGHTS_FILE = os.path.join(SCRIPT_DIR, "learned_weights.json")
SCORE_CALIBRATION_FILE = os.path.join(SCRIPT_DIR, "score_calibration.json")
WEIGHT_RETRAIN_LOG_FILE = os.path.join(SCRIPT_DIR, "weight_retrain_log.csv")
SIGNAL_LOG_COLS = ["signal_id", "opened_ts", "exchange", "ticker", "direction", "entry_price", "score", "regime",
                    "ema", "pp", "cvd", "oi", "volz", "m30", "liq",
                    "resolved", "resolve_ts", "ret_60m", "ret_120m", "mfe_pct", "mae_pct"]

LONG_COMPONENTS = ['ema', 'pp', 'cvd', 'volz', 'm30', 'liq']
SHORT_COMPONENTS = ['ema', 'pp', 'cvd', 'oi', 'volz', 'm30', 'liq']

LOGISTIC_MODEL_FILE = os.path.join(SCRIPT_DIR, "logistic_score_model.json")
# [2026-08-05 재차 비활성화] 서버 하나만 켠 상태에서도 여전히 점수가 몇 개 값으로
# 뭉치는 현상이 재현됨 — "중복 실행" 하나만으로 설명되는 문제가 아니었다는 뜻.
# 실전에서 반복적으로 문제가 재현되는데 원격으로는 정확한 원인을 못 잡고 있어서,
# 검증된 가산식으로 확실하게 되돌린다. 아이소토닉 보정도 같이 끈다(아래).
USE_LOGISTIC_SCORE_MODEL = False  # 여전히 원인 불명확한 문제가 있어 비활성 유지
USE_SCORE_CALIBRATION = False  # [2026-08-06 재차 비활성화] 정적 보정표가 "40~60점대는
                                # 승률이 평평하다"는 실측 자체는 맞게 반영했지만, 그 결과
                                # RSI 21인 코인이랑 RSI 40인 코인이 똑같이 53점으로 나오는
                                # 등 코인 구분력이 너무 떨어졌다 — "정확하지만 뭉뚱그려짐"
                                # 보다 "코인끼리 구분되는 원점수"가 실사용엔 더 낫다고 판단.
USE_CONDITION_MATCH_BONUS = False  # [2026-09-25 비활성화] 48일 공백 이후 새로 쌓인 포스트갭
                                    # 데이터(9/19~9/24, 54,591행, 4h fwd n=32,234)로 재검증한
                                    # 결과, 이 보너스(×1.5)가 60~70점대 비단조성(그 아래 구간보다
                                    # 승률이 낮아지는 문제)의 실제 원인으로 확인됐다:
                                    #   - long_score==62(보너스로 몰린 스파이크, n=733/426표본)
                                    #     승률 39.4% vs 그 외 55~68점대 승률 50.2% — 보너스 맞은
                                    #     쪽이 오히려 더 나쁨.
                                    #   - short_score 68~71(보너스 스파이크, n=432) 승률 44.7% —
                                    #     동전던지기보다도 낮음. 이 보너스를 설계할 때 근거로 쓴
                                    #     "조건식 매칭 시 4h 승률 69%"는 48일 전(레짐 변화 전)
                                    #     데이터 기준이었다.
                                    # 즉 메커니즘(원점수 비례 ×1.5) 자체의 문제가 아니라,
                                    # custom_conditions.json에 등록된 조건식 세트 자체가 새 시장
                                    # 레짐(9/16 Fed 금리인상 이후 고변동성)에서 더 이상 안 맞는데
                                    # 그걸 그대로 증폭시키고 있었던 것 — 같은 기간 daily_condition_
                                    # miner.py로 새로 마이닝한 상위 조건은 기존 세트(ls_ratio/
                                    # bb_percent 위주 롱, rsi>60/70/75 위주 숏)와 내용 자체가 달랐다
                                    # (롱은 RSI 과매도 위주, 숏은 recent_pct 급락 위주로 이동).
                                    # 조건식 세트를 새 데이터로 재검증/교체한 뒤에만 다시 켤 것.

def _fit_logistic_numpy(X, y, epochs=400, lr=0.3, l2=0.02):
    """[2026-07-26 추가] 순수 numpy로 짠 로지스틱 회귀(경사하강법) — sklearn 의존성 추가
    없이 Termux에서도 가볍게 돌아가게 하려고 직접 구현했다.
    배경: 이 프로젝트에서 손으로 짠 가산식 점수(구간별 배점을 사람이 정해서 더하는 방식)가
    "신호강도 ∝ 점수" 원칙을 계속 어기는 문제가 반복됐다(RSI 하한, 30분모멘텀 반전,
    추세소진 페널티, 과열 캡, 조건식 보너스 — 전부 같은 근본원인의 서로 다른 증상이었다).
    가산식은 여러 지표가 동시에 강할 때 생기는 상호작용 효과(예: "다 겹치면 오히려
    과열")를 원천적으로 표현할 수 없다. 로지스틱 회귀로 walk-forward 검증(과거 70%
    학습, 미래 30%로 검증)해보니 이 문제가 거의 사라지는 걸 실측으로 확인했다
    (예측확률 0.7~1.0 구간이 미래 데이터에서도 실제 69.2% 승률로 그대로 나타남, 가산식
    점수는 최상위 구간에서 승률이 오히려 꺾이는 경우가 반복됐었음).
    반환: {"mean":[...], "std":[...], "weights":[...], "bias":float} — None이면 학습 실패.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(X) < 30 or X.shape[1] == 0:
        return None
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    Xs = (X - mean) / std
    n, d = Xs.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(epochs):
        z = Xs @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        grad_w = Xs.T @ (p - y) / n + l2 * w
        grad_b = float(np.mean(p - y))
        w -= lr * grad_w
        b -= lr * grad_b
    return {"mean": mean.tolist(), "std": std.tolist(), "weights": w.tolist(), "bias": b}


def _logistic_predict_score(model, feature_values):
    """학습된 모델(_fit_logistic_numpy 결과)과 원점수 리스트를 받아 0~100 점수를 반환한다."""
    if not model:
        return None
    try:
        x = (np.asarray(feature_values, dtype=float) - np.asarray(model["mean"])) / np.asarray(model["std"])
        z = float(np.dot(x, model["weights"]) + model["bias"])
        p = 1.0 / (1.0 + np.exp(-max(-30, min(30, z))))
        return p * 100
    except Exception:
        return None


def _load_logistic_models():
    """[2026-08-05 안전장치 추가] 로드한 모델이 이미 고장난 상태(입력이 달라도 출력이
    거의 안 바뀌는 상수 모델 — 실제로 롱 점수가 전부 62로 고정되는 사고가 있었음)면
    자동으로 걸러낸다. 모델 자체에 저장된 mean/std를 이용해 "평균-2표준편차"와
    "평균+2표준편차" 두 극단 입력을 넣어보고 출력 차이가 너무 작으면 버린다 —
    v8 재학습을 기다리거나 파일을 수동으로 지울 필요 없이 서버 재시작만으로 복구된다."""
    default = {ex: {'long': None, 'short': None} for ex in EXCHANGES}
    if os.path.exists(LOGISTIC_MODEL_FILE):
        try:
            with open(LOGISTIC_MODEL_FILE, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
            for ex in EXCHANGES:
                for d in ('long', 'short'):
                    m = loaded.get(ex, {}).get(d)
                    if not m:
                        continue
                    try:
                        mean = m["mean"]; std = m["std"]
                        lo = [mean[i] - 2 * std[i] for i in range(len(mean))]
                        hi = [mean[i] + 2 * std[i] for i in range(len(mean))]
                        p_lo = _logistic_predict_score(m, lo)
                        p_hi = _logistic_predict_score(m, hi)
                        if p_lo is None or p_hi is None or abs(p_hi - p_lo) < 10:
                            print(f"⚠️ {ex}/{d} 로지스틱 모델이 사실상 상수 출력(극단값 차이 "
                                  f"{abs((p_hi or 0)-(p_lo or 0)):.1f}점) — 로드 거부, 가산식 사용")
                            continue
                    except Exception:
                        continue
                    default[ex][d] = m
        except Exception as e:
            print(f"로지스틱 모델 로드 실패: {e}")
    return default

EXCHANGES = ['bithumb', 'upbit']  # [2026-07-19 추가] 업비트 병행 — signal_outcomes.csv 한 파일에
                                  # exchange 컬럼으로 구분해서 같이 쌓고, 배수는 거래소별로 따로 학습한다.

SIGNAL_MIN_TOTAL = 300                  # 이 이상 '해결된' 신호가(전체, 두 거래소 합산) 쌓여야 재학습 시작
SIGNAL_MIN_SAMPLES_PER_COMPONENT = 30   # 거래소×방향×컴포넌트별 최소 표본(부족하면 배수 유지)
WEIGHT_MULT_MIN, WEIGHT_MULT_MAX = 0.5, 1.6
WEIGHT_MULT_MAX_STEP = 0.25             # 한 번 재학습에 배수가 움직일 수 있는 최대폭
RESOLVE_INTERVAL_SEC = 900              # 15분마다 미해결 신호 결과 확인 + 재학습 여부 체크
RESOLVE_AFTER_MIN = 120                 # 신호 발생 후 이만큼 지나야 결과 확정 시도

_signal_log_lock = threading.Lock()

def _load_signal_log():
    """resolved 컬럼이 CSV 왕복하면서 문자열("True"/"False")이 되는 문제를 정규화해서 읽는다.
    exchange 컬럼이 없는 구버전 로그(업비트 추가 전에 쌓인 것)는 전부 'bithumb'으로 채운다.
    [2026-07-23 버그수정] resolve_ts 컬럼이 여태 한 번도 안 채워져서 전부 빈칸(NaN)이면
    pandas가 이 컬럼을 float64로 추론해버린다 — 그 상태에서 시각 문자열을 넣으려고 하면
    "Invalid value '...' for dtype 'float64'"로 매번 예외가 나서 resolve_signal_outcomes()가
    단 한 건도 해결 못 시키는 문제가 실제로 있었다(전부 예외로 튕겨나감). object(문자열 가능)
    dtype으로 미리 강제해서 방지한다."""
    df = pd.read_csv(SIGNAL_LOG_FILE)
    if 'resolved' in df.columns:
        df['resolved'] = df['resolved'].astype(str).str.strip().eq('True')
    if 'exchange' not in df.columns:
        df['exchange'] = 'bithumb'
    else:
        df['exchange'] = df['exchange'].fillna('bithumb')
    if 'resolve_ts' in df.columns:
        df['resolve_ts'] = df['resolve_ts'].astype('object')
    return df

def migrate_signal_log_schema():
    """
    [2026-07-19 추가] signal_outcomes.csv의 실제 헤더가 지금 코드의 SIGNAL_LOG_COLS와
    다르면(예: exchange 컬럼이 나중에 추가됐는데 기존 파일 헤더는 옛날 그대로인 경우)
    자동으로 재정렬해서 다시 쓴다.

    이게 왜 필요하냐면: log_signal_open()은 파일이 "존재하기만 하면" 헤더를 다시 안 쓴다
    (file_exists면 writeheader() 생략). 그래서 컬럼 구성이 바뀐 뒤에도 옛날 헤더가 계속
    남아있는 채로 새 스키마의 값이 추가되면, 헤더는 20개인데 값은 21개인 식으로 밀려서
    쌓이는 문제가 실제로 발생했다(exchange 컬럼 없던 신호 2건 + 있는 신호 6건이 섞여있었음).
    서버 시작 시 한 번 호출해서 기존 파일을 항상 지금 스키마로 맞춰둔다.
    """
    if not os.path.exists(SIGNAL_LOG_FILE):
        return
    try:
        with open(SIGNAL_LOG_FILE, newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            rows = list(reader)
        if not rows:
            return
        header = rows[0]
        if header == SIGNAL_LOG_COLS:
            return  # 이미 최신 스키마 — 손댈 필요 없음
        print(f"⚠️ signal_outcomes.csv 스키마가 예전 버전입니다 — 자동 정렬합니다 "
              f"(기존 헤더 {len(header)}컬럼 → 현재 {len(SIGNAL_LOG_COLS)}컬럼)")
        n = len(SIGNAL_LOG_COLS)
        fixed = []
        for row in rows[1:]:
            if len(row) == n:
                fixed.append(row)  # 이미 새 스키마 순서 — 헤더만 예전 것이었을 뿐
            elif len(row) == n - 1:
                # exchange 컬럼이 통째로 없던 구버전 — signal_id/opened_ts 바로 뒤(인덱스 2)에
                # 'bithumb'을 끼워넣는다(그 시절엔 빗썸밖에 없었으므로).
                fixed.append(row[:2] + ['bithumb'] + row[2:])
            else:
                print(f"  스키마 자동 정렬 실패(알 수 없는 컬럼 수 {len(row)}), 원본 유지: {row[:2]}")
                fixed.append(row)
        with _signal_log_lock:
            with open(SIGNAL_LOG_FILE, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(SIGNAL_LOG_COLS)
                w.writerows(fixed)
        print(f"✅ signal_outcomes.csv 스키마 정렬 완료 ({len(fixed)}행)")
    except Exception as e:
        print(f"signal_outcomes.csv 스키마 정렬 실패: {e}")

def log_signal_open(ticker, direction, r, regime, exchange='bithumb'):
    """진입컷을 새로 넘은 신호를 기록한다(결과는 나중에 resolve_signal_outcomes가 채움)."""
    try:
        comp = r.get('components', {}) or {}
        signal_id = f"{exchange}_{ticker}_{direction}_{int(time.time() * 1000)}"
        row = {
            "signal_id": signal_id,
            "opened_ts": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "exchange": exchange,
            "ticker": ticker, "direction": direction,
            "entry_price": r.get('price', 0),
            "score": r.get('long_score' if direction == 'long' else 'short_score', 0),
            "regime": regime,
            "ema": comp.get('ema_l' if direction == 'long' else 'ema_s', 0),
            "pp": comp.get('pp_l' if direction == 'long' else 'pp_s', 0),
            "cvd": comp.get('cvd_l' if direction == 'long' else 'cvd_s', 0),
            "oi": comp.get('oi_sc', 0) if direction == 'short' else 0,
            "volz": comp.get('volz_sc', 0),
            "m30": comp.get('m30_l' if direction == 'long' else 'm30_s', 0),
            "liq": comp.get('liquidity_sc', 0),
            "resolved": False, "resolve_ts": "", "ret_60m": "", "ret_120m": "", "mfe_pct": "", "mae_pct": "",
        }
        with _signal_log_lock:
            file_exists = os.path.exists(SIGNAL_LOG_FILE)
            with open(SIGNAL_LOG_FILE, 'a', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=SIGNAL_LOG_COLS)
                if not file_exists:
                    w.writeheader()
                w.writerow(row)
    except Exception as e:
        print(f"신호 로그 기록 실패: {e}")

def resolve_signal_outcomes():
    """opened_ts로부터 RESOLVE_AFTER_MIN분 이상 지난 미해결 신호에 1시간봉을 다시
    조회해서 60분/120분 후 수익률 + MFE/MAE(방향 기준으로 부호 정리)를 채운다.
    거래소별로 캔들 조회 함수를 다르게 써야 해서 (exchange, ticker) 쌍으로 묶는다.
    [2026-07-23 수정] 원래 (거래소,티커) 쌍을 하나씩 순차적으로 조회했는데, 티커가
    많으면(실측 44개) 최악의 경우 8초×44=350초 넘게 걸릴 수 있고, 그 사이 네트워크가
    일시적으로 안 좋으면 전부 실패해도 예외 없이 조용히 넘어가서 "왜 0건 해결됐는지"
    확인할 방법이 없었다(실제로 이 문제로 오래 헤맴). 그래서 ① 캔들 조회를 병렬로
    바꿔서 전체 소요시간을 줄이고 ② 성공/실패 개수를 매번 로그로 남긴다."""
    if not os.path.exists(SIGNAL_LOG_FILE):
        return 0
    try:
        with _signal_log_lock:
            df = _load_signal_log()
        if df.empty:
            return 0
        df['opened_ts'] = pd.to_datetime(df['opened_ts'])
        now = datetime.now()
        pending_mask = (~df['resolved']) & ((now - df['opened_ts']).dt.total_seconds() >= RESOLVE_AFTER_MIN * 60)
        if not pending_mask.any():
            return 0
        pairs = df.loc[pending_mask, ['exchange', 'ticker']].drop_duplicates()

        def _fetch_one(pair):
            exch, ticker = pair
            fetch_fn = fetch_candlestick_upbit if exch == 'upbit' else fetch_candlestick
            candle = fetch_fn(ticker, chart_intervals="1h", timeout=15, retries=2)
            return (exch, ticker, candle)

        candle_results = {}
        fetch_fail = 0
        fetch_fail_names = []
        with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, max(len(pairs), 1))) as pool:
            futures = [pool.submit(_fetch_one, (r.exchange, r.ticker)) for r in pairs.itertuples(index=False)]
            for fut in as_completed(futures):
                try:
                    exch, ticker, candle = fut.result()
                except Exception:
                    fetch_fail += 1
                    continue
                if candle is None or len(candle) < 3:
                    fetch_fail += 1
                    fetch_fail_names.append(f"{exch}/{ticker}")
                    continue
                candle_results[(exch, ticker)] = candle

        newly_resolved = 0
        skip_price = 0     # entry_price<=0
        skip_window = 0    # window<2 (캔들 시간대가 entry_time이랑 안 겹침)
        skip_noret = 0     # ret60/ret120 둘다 None(아직 그 시점 캔들이 안 나옴)
        skip_exc = 0        # 처리 중 예외 발생
        exc_samples = []
        for (exch, ticker), candle in candle_results.items():
            idxs = df.index[pending_mask & (df['ticker'] == ticker) & (df['exchange'] == exch)]
            for idx in idxs:
                try:
                    row = df.loc[idx]
                    entry_time = row['opened_ts']
                    entry_price = float(row['entry_price'])
                    if entry_price <= 0:
                        skip_price += 1
                        continue
                    window = candle[(candle.index >= entry_time - pd.Timedelta(minutes=30)) &
                                     (candle.index <= entry_time + pd.Timedelta(minutes=150))]
                    if len(window) < 2:
                        skip_window += 1
                        continue
                    t60 = window[window.index >= entry_time + pd.Timedelta(minutes=45)]
                    t120 = window[window.index >= entry_time + pd.Timedelta(minutes=105)]
                    ret60 = (t60.iloc[0]['close'] - entry_price) / entry_price * 100 if len(t60) else None
                    ret120 = (t120.iloc[0]['close'] - entry_price) / entry_price * 100 if len(t120) else None
                    if ret60 is None and ret120 is None:
                        skip_noret += 1
                        continue  # 아직 그 시점 캔들이 안 나옴 — 다음 주기에 재시도
                    post = window[window.index >= entry_time]
                    mfe = (post['high'].max() - entry_price) / entry_price * 100 if len(post) else None
                    mae = (post['low'].min() - entry_price) / entry_price * 100 if len(post) else None
                    if row['direction'] == 'short' and mfe is not None and mae is not None:
                        mfe, mae = -mae, -mfe  # 숏은 가격 하락이 이득 — MFE/MAE 부호를 방향 기준으로 뒤집음
                    df.loc[idx, 'ret_60m'] = ret60
                    df.loc[idx, 'ret_120m'] = ret120
                    df.loc[idx, 'mfe_pct'] = mfe
                    df.loc[idx, 'mae_pct'] = mae
                    df.loc[idx, 'resolved'] = True
                    df.loc[idx, 'resolve_ts'] = now.strftime('%Y-%m-%d %H:%M:%S')
                    newly_resolved += 1
                except Exception as e:
                    skip_exc += 1
                    if len(exc_samples) < 5:
                        exc_samples.append(f"{exch}/{ticker}/idx={idx}: {e!r}")
                    continue
        if newly_resolved:
            with _signal_log_lock:
                df.to_csv(SIGNAL_LOG_FILE, index=False)
        row_skip = skip_price + skip_window + skip_noret + skip_exc
        print(f"[신호해소] 대상쌍 {len(pairs)}개(캔들실패 {fetch_fail}) | 대상행 {pending_mask.sum()}개 "
              f"| 해결 {newly_resolved} / 보류 {row_skip} "
              f"(가격오류 {skip_price} / 시간대안겹침 {skip_window} / 아직결과없음 {skip_noret} / 예외 {skip_exc})")
        if fetch_fail_names:
            print(f"[신호해소] 캔들실패 목록(최대20개): {fetch_fail_names[:20]}")
        if exc_samples:
            print(f"[신호해소] 예외 샘플: {exc_samples}")
        return newly_resolved
    except Exception as e:
        print(f"신호 결과 해소 실패: {e}")
        return 0

def _load_learned_weights():
    default = {ex: {'long': {c: 1.0 for c in LONG_COMPONENTS}, 'short': {c: 1.0 for c in SHORT_COMPONENTS}}
               for ex in EXCHANGES}
    try:
        if os.path.exists(LEARNED_WEIGHTS_FILE):
            with open(LEARNED_WEIGHTS_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if 'long' in data or 'short' in data:
                # 업비트 추가 전(거래소 구분 없던 시절) 파일 — 그 값을 빗썸 값으로 이어받는다
                default['bithumb']['long'].update(data.get('long', {}))
                default['bithumb']['short'].update(data.get('short', {}))
            else:
                for ex in EXCHANGES:
                    if ex in data:
                        default[ex]['long'].update(data[ex].get('long', {}))
                        default[ex]['short'].update(data[ex].get('short', {}))
    except Exception as e:
        print(f"학습 가중치 로드 실패, 기본값(1.0) 사용: {e}")
    return default

def _load_score_calibration():
    """[2026-07-26 추가] 아이소토닉 보정표 로드. {exchange: {'long':[101개], 'short':[101개]}}
    형태 — index가 원점수(0~100), 값이 그 자리에 대응하는 '보정점수'. 파일이 없으면
    항등변환(원점수 그대로)으로 시작한다 — 학습 전에는 지금까지처럼 원점수 그대로 쓰인다.
    [2026-08-05 안전장치 추가] 표본이 너무 적을 때 표가 몇 개 값으로 뭉개지는 사고가
    있었다(실측: 서로 다른 출력값이 3~4개뿐이라 코인마다 점수가 거의 똑같이 보임) —
    선형보간으로 완화했지만(pava_isotonic_calibration), 그래도 혹시 몰라 로드 시점에
    서로 다른 값이 8개 미만이면 너무 거칠다고 보고 항등변환으로 되돌린다."""
    identity = list(range(101))
    default = {ex: {'long': list(identity), 'short': list(identity)} for ex in EXCHANGES}
    if os.path.exists(SCORE_CALIBRATION_FILE):
        try:
            with open(SCORE_CALIBRATION_FILE, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
            for ex in EXCHANGES:
                for d in ('long', 'short'):
                    tbl = loaded.get(ex, {}).get(d)
                    if isinstance(tbl, list) and len(tbl) == 101:
                        if len(set(tbl)) < 8:
                            print(f"⚠️ {ex}/{d} 보정표가 너무 거침(서로 다른 값 {len(set(tbl))}개) — 항등변환으로 대체")
                            continue
                        default[ex][d] = tbl
        except Exception as e:
            print(f"보정표 로드 실패, 항등변환으로 시작: {e}")
    return default


def pava_isotonic_calibration(raw_scores, wins, min_bucket_n=10):
    """
    [2026-07-26 추가] Pool Adjacent Violators Algorithm — "점수가 높을수록 실제 승률도
    반드시 같이 높아지게" 구조적으로 강제하는 보정표를 만든다. 지금까지는 컴포넌트를
    하나씩 손으로 살펴보고 이상한 걸 찾아 고치는 식이었는데(가격위치 반전, 30분모멘텀
    반전 등), 그렇게 개별로 고쳐도 여러 항목이 겹치는 지점에서 또 비단조 구간이 생길 수
    있다(실제로 "여러 항목 동시만점=과열" 현상을 발견했었음). 이 보정은 원인을 찾아
    고치는 게 아니라, 결과 자체가 항상 단조증가하도록 수학적으로 보장하는 마지막 안전장치다.
    raw_scores, wins: 같은 길이의 배열(정수 원점수 0~100, 승리여부 0/1). 정수점수별로
    먼저 집계(평균승률+표본수)한 뒤 PAVA를 적용해서 위반구간을 인접한 것과 병합한다.
    표본이 min_bucket_n 미만인 점수는 집계에서 제외(제외된 점수는 나중에 인접값으로 채움).
    반환: 0~100 전 구간을 채운 101개짜리 리스트(보정점수, 0~100 스케일).
    """
    df = pd.DataFrame({'score': raw_scores, 'win': wins})
    agg = df.groupby('score')['win'].agg(['mean', 'count'])
    agg = agg[agg['count'] >= min_bucket_n]
    if len(agg) < 3:
        return None  # 표본 부족 — 보정 안 함(호출부에서 기존 표 유지)
    scores = agg.index.values.astype(float)
    vals = list(agg['mean'].values.astype(float))
    wts = list(agg['count'].values.astype(float))
    reps = [[s] for s in scores]
    i = 0
    while i < len(vals) - 1:
        if vals[i] > vals[i + 1]:
            merged_val = (vals[i] * wts[i] + vals[i + 1] * wts[i + 1]) / (wts[i] + wts[i + 1])
            merged_wt = wts[i] + wts[i + 1]
            merged_rep = reps[i] + reps[i + 1]
            vals[i:i + 2] = [merged_val]
            wts[i:i + 2] = [merged_wt]
            reps[i:i + 2] = [merged_rep]
            i = max(i - 1, 0)
        else:
            i += 1
    point_calib = {}
    for v, rep in zip(vals, reps):
        for s in rep:
            point_calib[int(s)] = v * 100  # 승률(0~1) -> 점수 스케일(0~100)로 변환
    # [2026-08-05 수정] 관측 안 된(또는 표본부족으로 제외된) 정수점수는 예전엔 "가장
    # 가까운 값으로 평평하게 채우기"를 했는데, 초기 데이터(300건 갓 넘긴 수준)처럼
    # 표본이 넓게 흩어져 있으면 고정점이 몇 개 안 남아서 넓은 구간이 통째로 같은 값
    # 하나로 뭉개지는 문제가 실제로 있었다(실측: 업비트 롱이 겨우 4개 값으로, 숏은 3개
    # 값으로 뭉쳐서 화면상 서로 다른 코인들이 다 같은 점수로 보이는 사고가 있었음).
    # 그래서 평평한 채우기 대신, 남은 고정점들 사이를 선형보간으로 채운다 — 데이터가
    # 적어도 최소한 "매끄럽게 이어지는" 곡선이 나오고, 데이터가 쌓일수록 고정점이
    # 늘어나면서 자연스럽게 더 정교해진다.
    if len(point_calib) < 2:
        # 고정점이 1개 이하면 보간할 게 없음 — 안전하게 항등변환으로 폴백
        return list(range(101))
    anchor_scores = np.array(sorted(point_calib.keys()), dtype=float)
    anchor_vals = np.array([point_calib[int(s)] for s in anchor_scores], dtype=float)
    full_scores = np.arange(101, dtype=float)
    full = np.interp(full_scores, anchor_scores, anchor_vals).tolist()
    return [round(v, 1) for v in full]


score_calibration = _load_score_calibration()  # calculate_long/short_score 마지막 단계에서 참조
learned_component_weights = _load_learned_weights()  # calculate_long/short_score가 매번 참조하는 현재 배수(거래소별)
logistic_score_models = _load_logistic_models()  # [2026-07-26 추가] 있으면 calculate_long/short_score가 이걸 우선 사용

def analyze_and_update_weights():
    """resolved==True인 신호들의 컴포넌트-수익률 상관관계로, 거래소×방향별 배수를 재계산한다.
    반환값: 하나라도 갱신됐으면 새 가중치 dict, 전부 표본 부족이면 None."""
    global learned_component_weights
    if not os.path.exists(SIGNAL_LOG_FILE):
        return None
    try:
        df = _load_signal_log()
        df = df[df['resolved']].dropna(subset=['ret_60m'])
        if len(df) < SIGNAL_MIN_TOTAL:
            print(f"[자동 재학습] 보류: 해결된 신호 {len(df)}건(전체 거래소 합산, 최소 {SIGNAL_MIN_TOTAL}건 필요)")
            return None

        report = {}
        any_update = False
        new_weights = {ex: {'long': dict(learned_component_weights[ex]['long']),
                             'short': dict(learned_component_weights[ex]['short'])} for ex in EXCHANGES}

        for exchange in EXCHANGES:
            edf = df[df['exchange'] == exchange]
            for direction, components in (('long', LONG_COMPONENTS), ('short', SHORT_COMPONENTS)):
                sub = edf[edf['direction'] == direction]
                if len(sub) < SIGNAL_MIN_SAMPLES_PER_COMPONENT:
                    continue
                aligned_corrs = {}
                for c in components:
                    n_valid = sub[c].notna().sum()
                    if n_valid < SIGNAL_MIN_SAMPLES_PER_COMPONENT:
                        aligned_corrs[c] = None
                        continue
                    corr = sub[c].corr(sub['ret_60m'])
                    # 숏은 가격 하락(음의 수익률)이 좋은 신호라 부호를 뒤집어서 "방향 정렬"한다
                    aligned = corr if direction == 'long' else -corr
                    aligned_corrs[c] = 0.0 if pd.isna(aligned) else aligned

                positive = {c: v for c, v in aligned_corrs.items() if v is not None and v > 0}
                total_pos = sum(positive.values()) or 1e-9
                n = len(components)
                for c in components:
                    old = learned_component_weights[exchange][direction].get(c, 1.0)
                    v = aligned_corrs.get(c)
                    if v is None:
                        target = old                              # 표본 부족 — 그대로 유지
                    elif v <= 0:
                        target = WEIGHT_MULT_MIN                   # 역방향 확인됨 — 최소배수로
                    else:
                        share = v / total_pos
                        target = max(WEIGHT_MULT_MIN, min(WEIGHT_MULT_MAX, share * n))
                    step = max(-WEIGHT_MULT_MAX_STEP, min(WEIGHT_MULT_MAX_STEP, target - old))
                    new_val = round(old + step, 3)
                    new_weights[exchange][direction][c] = new_val
                    report[f"{exchange}_{direction}_{c}"] = {"corr": None if v is None else round(v, 4),
                                                              "n": int(sub[c].notna().sum()),
                                                              "old_mult": old, "new_mult": new_val}
                any_update = True

        if not any_update:
            print("[자동 재학습] 보류: 거래소×방향별 최소 표본(각 30건)을 채운 조합이 아직 없음")
            return None

        learned_component_weights = new_weights
        try:
            with open(LEARNED_WEIGHTS_FILE, 'w', encoding='utf-8') as f:
                json.dump(new_weights, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"학습 가중치 저장 실패: {e}")

        # [2026-07-26 추가, 2026-08-05 실시간 재학습 중단] 아이소토닉 보정표는 이제
        # 21만행 백테스트로 미리 계산한 정적 파일(score_calibration.json)을 그대로 쓴다
        # (USE_SCORE_CALIBRATION=True). 실시간 재학습 도중 원인 불명 문제가 반복돼서,
        # RETRAIN_CALIBRATION_LIVE를 False로 꺼서 이 블록 자체가 실행 안 되게 막았다 —
        # 나중에 원인 찾고 다시 켤 수 있게 코드는 남겨둔다.
        RETRAIN_CALIBRATION_LIVE = False
        if RETRAIN_CALIBRATION_LIVE:
            global score_calibration
            calib_updated = False
            for exchange in EXCHANGES:
                edf = df[df['exchange'] == exchange]
                for direction in ('long', 'short'):
                    sub = edf[(edf['direction'] == direction) & edf['score'].notna() & edf['ret_120m'].notna()]
                    if len(sub) < SIGNAL_MIN_TOTAL:
                        continue
                    wins = (sub['ret_120m'] > 0) if direction == 'long' else (sub['ret_120m'] < 0)
                    new_table = pava_isotonic_calibration(sub['score'].round().astype(int).values, wins.astype(int).values)
                    if new_table is not None:
                        score_calibration[exchange][direction] = new_table
                        calib_updated = True
            if calib_updated:
                try:
                    with open(SCORE_CALIBRATION_FILE, 'w', encoding='utf-8') as f:
                        json.dump(score_calibration, f, ensure_ascii=False, indent=2)
                    print("[자동 재학습] 아이소토닉 보정표 갱신 완료")
                except Exception as e:
                    print(f"보정표 저장 실패: {e}")

        # [2026-07-26 추가] 로지스틱 회귀 모델도 같은 주기에 재학습 — _fit_logistic_numpy
        # 주석 참고. 가산식 점수 대신 이 모델이 있으면 우선 사용한다(calculate_long/
        # short_score 마지막 단계). ema/pp/cvd/oi/volz/m30/liq(컴포넌트 원점수)를 입력
        # 특징으로 쓴다 — signal_outcomes.csv에 이미 로깅되고 있어서 별도 데이터 수집
        # 없이 바로 학습 가능하다.
        global logistic_score_models
        logi_updated = False
        for exchange in EXCHANGES:
            edf = df[df['exchange'] == exchange]
            for direction, components in (('long', LONG_COMPONENTS), ('short', SHORT_COMPONENTS)):
                sub = edf[(edf['direction'] == direction) & edf['ret_120m'].notna()]
                sub = sub.dropna(subset=components)
                if len(sub) < SIGNAL_MIN_TOTAL:
                    continue
                X = sub[components].values
                y = ((sub['ret_120m'] > 0) if direction == 'long' else (sub['ret_120m'] < 0)).astype(int).values
                model = _fit_logistic_numpy(X, y)
                if model is not None:
                    model["features"] = components  # 예측 시 같은 순서로 넣어야 하므로 같이 저장
                    # [2026-08-05 추가] 학습 직후 검증 — 학습에 쓴 데이터 자체에 넣어봤을 때
                    # 예측값이 사실상 상수(입력이 달라도 출력이 거의 안 바뀜)로 나오면 그
                    # 모델은 코인 구분력이 0이라 가산식보다 못하다(실제로 롱 점수가 전부
                    # 62로 고정되는 사고가 있었음 — 원인은 특정 안 됐지만, 원인을 몰라도
                    # "쓸모없는 모델을 거르는" 이 검증만으로 재발을 막을 수 있다).
                    train_preds = [_logistic_predict_score(model, list(x)) for x in X[:500]]
                    train_preds = [p for p in train_preds if p is not None]
                    pred_std = float(np.std(train_preds)) if train_preds else 0.0
                    if pred_std < 3.0:
                        print(f"[자동 재학습] {exchange}/{direction} 로지스틱 모델 거부 — "
                              f"예측값 표준편차 {pred_std:.2f}(3.0 미만, 사실상 상수) — 가산식 유지")
                        continue
                    logistic_score_models[exchange][direction] = model
                    logi_updated = True
        if logi_updated:
            try:
                with open(LOGISTIC_MODEL_FILE, 'w', encoding='utf-8') as f:
                    json.dump(logistic_score_models, f, ensure_ascii=False, indent=2)
                print("[자동 재학습] 로지스틱 점수모델 갱신 완료")
            except Exception as e:
                print(f"로지스틱 모델 저장 실패: {e}")

        try:
            file_exists = os.path.exists(WEIGHT_RETRAIN_LOG_FILE)
            with open(WEIGHT_RETRAIN_LOG_FILE, 'a', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                if not file_exists:
                    w.writerow(["ts", "n_resolved", "detail_json"])
                w.writerow([datetime.now().strftime('%Y-%m-%d %H:%M:%S'), len(df),
                            json.dumps(report, ensure_ascii=False)])
        except Exception as e:
            print(f"재학습 로그 기록 실패: {e}")

        print(f"[자동 재학습] 해결신호 {len(df)}건 기준 배수 갱신 완료: {new_weights}")
        return new_weights
    except Exception as e:
        print(f"자동 재학습 실패: {e}")
        return None

def weight_learning_loop():
    """RESOLVE_INTERVAL_SEC(기본 15분)마다 미해결 신호를 해소하고, 새로 해결된 신호가
    50건 이상 늘었으면 재학습한다(=매번 하지 않음, 불필요한 재계산/급변 방지).
    빗썸/업비트 신호가 signal_outcomes.csv 한 파일에 같이 쌓이므로 이 루프도 하나면 된다.
    [2026-07-19 버그수정] 진행상황 로그가 analyze_and_update_weights() 안에만 있었는데,
    그 함수 자체가 '이미 300건 넘었을 때만' 호출되는 구조라 300건 채우기 전에는 아무 로그도
    안 찍히는 문제가 있었다 — 그래서 사용자가 진행상황을 전혀 볼 수 없었다. 이제 매 주기마다
    무조건 진행상황을 찍는다."""
    last_retrain_count = 0
    while running:
        try:
            newly_resolved = resolve_signal_outcomes()
            if not os.path.exists(SIGNAL_LOG_FILE):
                print(f"[자동학습] signal_outcomes.csv 아직 없음 — 진입컷을 넘은 신호가 한 번도 안 났다는 뜻")
            else:
                df = _load_signal_log()
                total_count = len(df)
                resolved_count = int(df['resolved'].sum()) if 'resolved' in df.columns else 0
                pending_count = total_count - resolved_count
                print(f"[자동학습] 전체신호 {total_count}건 (해결 {resolved_count} / 대기 {pending_count}, "
                      f"이번 주기 신규해결 {newly_resolved}) — 재학습 최소기준 {SIGNAL_MIN_TOTAL}건")
                if resolved_count >= SIGNAL_MIN_TOTAL and resolved_count - last_retrain_count >= 50:
                    if analyze_and_update_weights() is not None:
                        last_retrain_count = resolved_count
        except Exception as e:
            print(f"가중치 학습 루프 오류: {e}")
        time.sleep(RESOLVE_INTERVAL_SEC)



# ============================================================
# 단일 코인 처리
# ============================================================
BITHUMB_CANDLESTICK_URL = "https://api.bithumb.com/public/candlestick/{}_{}/{}"
BITHUMB_NATIVE_INTERVALS = {"10m", "30m", "1h", "6h", "12h"}  # 빗썸 캔들스틱 API가 직접 지원하는 간격

def _fetch_candlestick_raw(order_currency, payment_currency="KRW", chart_intervals="1h", timeout=10, retries=2):
    """
    pybithumb.Bithumb.get_candlestick()는 내부 HTTP 타임아웃이 3초로 고정돼있고,
    실패 시 예외를 그냥 삼켜버려서(None 리턴) 원인 파악이 안 된다. 특히
    ThreadPoolExecutor로 여러 코인을 동시에 요청할 때(Termux 등 환경에서)
    TLS 핸드셰이크가 몰리면서 3초를 넘기는 간헐적 타임아웃이 자주 발생한다.
    그래서 같은 빗썸 캔들스틱 엔드포인트를 더 넉넉한 타임아웃(기본 10초)과
    재시도 로직으로 직접 호출하고, pybithumb과 동일한 형식의 DataFrame으로
    파싱해서 돌려준다. (빗썸이 직접 지원하는 간격: 1m/3m/5m/10m/30m/1h/6h/12h/24h)
    """
    url = BITHUMB_CANDLESTICK_URL.format(order_currency, payment_currency, chart_intervals)
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, timeout=timeout, verify=False)
            data = resp.json()
            if data.get('status') == '0000':
                rows = data.get('data')
                df = pd.DataFrame(rows, columns=['time', 'open', 'close', 'high', 'low', 'volume'])
                df = df.set_index('time')
                df = df[['open', 'high', 'low', 'close', 'volume']]
                df.index = pd.to_datetime(df.index, unit='ms', utc=True)
                # Termux 등 일부 환경엔 IANA tzdata가 없어 tz_convert('Asia/Seoul')가
                # 실패할 수 있다. 한국은 서머타임이 없는 고정 UTC+9이므로 이름 기반
                # 변환 대신 직접 9시간을 더해서 tzdata 의존성을 없앤다.
                df.index = df.index + pd.Timedelta(hours=9)
                df.index = df.index.tz_localize(None)
                return df.astype(float)
            return None
        except Exception as e:
            if attempt == retries:
                print(f"[{order_currency}] 캔들 조회 실패(재시도 {retries}회 소진): {e}")
                return None
            time.sleep(0.5)
    return None

def fetch_candlestick(order_currency, payment_currency="KRW", chart_intervals=None, timeout=10, retries=2):
    """
    계산 기준 캔들 간격을 감싸는 래퍼. 빗썸이 직접 지원하지 않는 "2h"는
    1시간봉을 2개씩 묶어(OHLCV 표준 리샘플) 합성한다. chart_intervals를
    안 주면 그 시점의 전역 CANDLE_INTERVAL(클라이언트 버튼으로 전환 가능)을 쓴다.
    """
    interval = chart_intervals or CANDLE_INTERVAL
    if interval in BITHUMB_NATIVE_INTERVALS or interval == "24h":
        return _fetch_candlestick_raw(order_currency, payment_currency, interval, timeout, retries)
    if interval == "2h":
        df = _fetch_candlestick_raw(order_currency, payment_currency, "1h", timeout, retries)
        if df is None or len(df) < 2:
            return df
        try:
            resampled = df.resample("2h").agg({
                "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
            })
            return resampled.dropna(how="any")
        except Exception as e:
            print(f"[{order_currency}] 2h 리샘플 실패, 1h로 폴백: {e}")
            return df
    # 알 수 없는 간격은 안전하게 1h로 폴백
    return _fetch_candlestick_raw(order_currency, payment_currency, "1h", timeout, retries)

# ============================================================
# [2026-07-19 추가] 업비트 공개 API (Quotation API — 키 불필요)
#   빗썸과 별개의 두 번째 데이터소스. 코인탭에서 "업비트" 버튼을 누르면
#   이 함수들로 조회한 데이터를 같은 calculate_long_score 등 채점 함수에
#   그대로 넣어서(로직은 100% 동일) 빗썸 파이프라인과 나란히 돌린다.
#   포지션/잔고/청산은 이미 바이낸스 USD 마크가격 기준이라 거래소와
#   무관하게 그대로 공유된다 — 여기서 건드리는 건 오직 "시세/지표 조회처"뿐.
# ============================================================
UPBIT_MARKET_ALL_URL = "https://api.upbit.com/v1/market/all?isDetails=false"
UPBIT_TICKER_ALL_URL = "https://api.upbit.com/v1/ticker/all"
UPBIT_CANDLE_MINUTE_URL = "https://api.upbit.com/v1/candles/minutes/{unit}"
UPBIT_NATIVE_MINUTE_UNITS = {"10m": 10, "30m": 30, "1h": 60}  # 업비트가 분캔들로 직접 지원하는 것만
_upbit_market_list_cache = {"tickers": [], "ts": 0}

def _fetch_upbit_candles_raw(market, unit, count=200, timeout=10, retries=2):
    """업비트 분캔들(candles/minutes/{unit}) 원시 조회. 빗썸 쪽 _fetch_candlestick_raw와
    동일한 형식(open/high/low/close/volume, KST naive datetime index)으로 맞춰서 반환한다
    — 그래야 RSI/CVD/EMA 등 나머지 계산 코드를 손댈 필요가 없다."""
    url = UPBIT_CANDLE_MINUTE_URL.format(unit=unit)
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params={"market": market, "count": count}, timeout=timeout)
            data = resp.json()
            if not isinstance(data, list) or not data:
                return None
            df = pd.DataFrame(data)
            df = df.rename(columns={
                "opening_price": "open", "high_price": "high", "low_price": "low",
                "trade_price": "close", "candle_acc_trade_volume": "volume",
            })
            df["candle_date_time_kst"] = pd.to_datetime(df["candle_date_time_kst"])
            df = df.set_index("candle_date_time_kst")[["open", "high", "low", "close", "volume"]]
            df = df.sort_index()  # 업비트는 최신순으로 내려줘서 시간순으로 뒤집어야 함
            return df.astype(float)
        except Exception as e:
            if attempt == retries:
                print(f"[업비트:{market}] 캔들 조회 실패(재시도 {retries}회 소진): {e}")
                return None
            time.sleep(0.5)
    return None

def fetch_candlestick_upbit(ticker, chart_intervals=None, timeout=10, retries=2):
    """빗썸의 fetch_candlestick과 대칭되는 업비트 버전. ticker는 순수 심볼("BTC")을
    받아서 내부에서 "KRW-BTC"로 변환한다. 10m/30m/1h는 업비트가 직접 지원, 2h/6h/12h는
    1시간봉을 리샘플해서 합성한다(빗썸의 2h 합성과 동일한 방식)."""
    interval = chart_intervals or CANDLE_INTERVAL
    market = f"KRW-{ticker}" if not ticker.startswith("KRW-") else ticker
    if interval in UPBIT_NATIVE_MINUTE_UNITS:
        return _fetch_upbit_candles_raw(market, UPBIT_NATIVE_MINUTE_UNITS[interval], timeout=timeout, retries=retries)
    if interval in ("2h", "6h", "12h"):
        df = _fetch_upbit_candles_raw(market, 60, count=200, timeout=timeout, retries=retries)
        if df is None or len(df) < 2:
            return df
        try:
            resampled = df.resample(interval).agg({
                "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
            })
            return resampled.dropna(how="any")
        except Exception as e:
            print(f"[업비트:{ticker}] {interval} 리샘플 실패, 1h로 폴백: {e}")
            return df
    return _fetch_upbit_candles_raw(market, 60, timeout=timeout, retries=retries)

def get_upbit_tickers(limit=None):
    """업비트 원화(KRW-) 마켓 전체를 조회해서 24시간 거래대금 상위 순으로 순수 심볼
    리스트("BTC","ETH",...)를 반환한다. 1분 캐시(빗썸 ticker_updater와 같은 갱신주기 감안)."""
    now = time.time()
    if _upbit_market_list_cache["tickers"] and now - _upbit_market_list_cache["ts"] < 55:
        return _upbit_market_list_cache["tickers"]
    try:
        resp = requests.get(UPBIT_MARKET_ALL_URL, timeout=10)
        resp.raise_for_status()
        markets = [m["market"] for m in resp.json() if m.get("market", "").startswith("KRW-")]
        if not markets:
            return _upbit_market_list_cache["tickers"] or []
        snapshot = _fetch_upbit_ticker_snapshot("KRW")
        vol_map = {market: row.get("acc_trade_price_24h", 0) or 0 for market, row in snapshot.items()}
        markets.sort(key=lambda m: vol_map.get(m, 0), reverse=True)
        tickers = [m.replace("KRW-", "") for m in markets]
        if limit:
            tickers = tickers[:limit]
        _upbit_market_list_cache["tickers"] = tickers
        _upbit_market_list_cache["ts"] = now
        return tickers
    except Exception as e:
        print(f"업비트 마켓 목록 조회 실패: {e}")
        return _upbit_market_list_cache["tickers"] or []

def _fetch_upbit_ticker_snapshot(quote_currencies):
    response = requests.get(UPBIT_TICKER_ALL_URL, params={"quote_currencies": quote_currencies}, timeout=10)
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise ValueError(f"현재가 응답 형식 오류 ({type(rows).__name__})")
    return {row["market"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("market"), str)}


def fetch_upbit_ticker_bulk(markets):
    """호가 통화별 시세를 한 번에 받고 요청한 종목만 반환한다."""
    if not markets:
        return {}
    quote_currencies = ",".join(sorted({market.split("-", 1)[0] for market in markets}))
    try:
        snapshot = _fetch_upbit_ticker_snapshot(quote_currencies)
        return {market: snapshot[market] for market in markets if market in snapshot}
    except (requests.RequestException, ValueError) as e:
        print(f"업비트 현재가 일괄조회 실패: {e}")
        return {}


# [2026-10-11 추가] 빗썸 전체시세(ALL) 짧은 캐시. process_ticker가 티커마다
# Bithumb.get_current_price("ALL")을 따로 불러서 한 사이클에 같은 요청이 40번씩 나가고 있었다
# (응답은 전부 같은 전체시세). 몇 초 캐시로 사이클당 1~2번으로 줄여 API 부담과 간헐적
# None 응답(수집기 로그의 'NoneType' 에러) 노출을 줄인다. 실패/None이면 직전 성공값을 쓴다.
_BITHUMB_ALL_TTL = 5.0
_bithumb_all_cache = {"t": 0.0, "data": {}}
_bithumb_all_lock = threading.Lock()

def _get_bithumb_all_cached(ttl=_BITHUMB_ALL_TTL):
    with _bithumb_all_lock:
        now = time.time()
        if _bithumb_all_cache["data"] and now - _bithumb_all_cache["t"] < ttl:
            return _bithumb_all_cache["data"]
        try:
            data = Bithumb.get_current_price("ALL")
            if isinstance(data, dict) and data:
                _bithumb_all_cache["data"] = data
                _bithumb_all_cache["t"] = now
        except Exception:
            pass
        return _bithumb_all_cache["data"] or {}

# [2026-10-11 추가] 청산 위험 지표 — 권장 최대 레버리지(max_lev) + 위험 플래그(liq_risk).
# 9/19~10/11 전체 데이터(5분 스냅샷 23만행)에서 점수 컷 통과 후 6h 안에 청산선(증거금 95% 손실)까지
# 간 진입을 뽑아 분석한 결과(독립 사건 = 같은 티커 1h/12h 쿨다운):
#   - 롱(현행 ATR 감산 후 >=50): 10x 기준 6h 내 청산 사실상 0건. 15x 청산 16건 중 11건이 매집>=80 +
#     바이낸스 선물 미상장 코인(EL/ICX/COS/FCT2 등, L/S비율 없음).
#   - 숏(short>=50 또는 분산>=80): 10x 청산 학습 5.5% / 홀드아웃(10/8~) 17.4%. 위험 요인(구간별 15x 청산률):
#       ATR 2~3% 36.5%, 3~5% 25.3%, 5%+ 40.5% (ATR<1.5%면 0~2.4%)
#       가격이 EMA20보다 4~8% 위 27.0%, 8%+ 38.5% (2% 이내면 0~2.7%)
#       선물 미상장 19.4% vs 상장 6.6%
#   - 6h 최대 역행폭은 대부분 ATR%의 5배 안쪽(롱 99.3%, 숏 95.3%)이라, 청산선(0.95/레버리지)이
#     5×ATR 밖에 있도록 레버리지를 제한하면(최대 10x, 선물 미상장은 절반) 숏 청산이
#     학습 5.5%→2.3%, 홀드아웃 17.4%→4.3%, 롱은 0%로 줄었다(평균 수익은 레버리지가 낮아진 만큼만 감소).
#   - 반대로 위험 숏의 점수를 깎는 방식은 청산은 더 줄지만(15x 6.9%→1.5%) 평균회귀 수익까지 같이
#     잘려 초과수익이 +0.55→+0.04%로 떨어져서 채택 안 함. 신호는 그대로 두고 레버리지로 관리한다.
LIQ_LEV_ATR_MULT = 5          # 청산선을 ATR의 몇 배 밖에 둘지
LIQ_LEV_MAX = 10              # 권장 레버리지 상한
SHORT_RISK_ATR = 2.0          # 숏 위험: ATR% 이상
SHORT_RISK_EMA_DIST = 4.0     # 숏 위험: 가격이 EMA20보다 이 % 이상 위
# [2026-10-17 자동] 숏 위험(ATR≥2% 또는 EMA20 대비 +4% 이상) 종목은 숏점수를 49로 상한 → short≥50 신호에서 제외.
#   근거(독립 사건 12h 쿨다운, 학습 10/3~10/14 / 홀드 10/14~10/17): 24h 승률 76→81%(88→72건) / 83→87%(18→15건),
#   초과 +0.13→+0.59 / +1.50→+1.57, 12h 74→76% / 64→68%, 10배 청산 24h 11.4→1.4% / 5.6→0.0%, 1~48h 전 구간 악화 없음.
#   False로 끄면 예전과 같음. 롱 점수·판정 v2(모델 숏)·레버리지 계산에는 영향 없음.
USE_SHORT_RISK_CAP = True
SHORT_RISK_CAP_SCORE = 49

def apply_short_risk_cap(short_score, liq_risk):
    """liq_risk 플래그에 ATR/EMA가 있으면 숏점수를 SHORT_RISK_CAP_SCORE로 상한."""
    try:
        if USE_SHORT_RISK_CAP and liq_risk and ('ATR' in liq_risk.split('|') or 'EMA' in liq_risk.split('|')):
            return min(short_score, SHORT_RISK_CAP_SCORE)
    except Exception:
        pass
    return short_score

def calc_liq_risk(atr_pct, price, ema20, ls_ratio):
    """권장 최대 레버리지와 위험 플래그 문자열을 돌려준다. 계산 실패 시 (LIQ_LEV_MAX, '')."""
    try:
        import math
        nofut = ls_ratio is None or not math.isfinite(float(ls_ratio))
        if atr_pct and atr_pct > 0:
            lev = int(95.0 / (LIQ_LEV_ATR_MULT * float(atr_pct)))
        else:
            lev = LIQ_LEV_MAX
        if nofut:
            lev = lev // 2
        lev = max(1, min(LIQ_LEV_MAX, lev))
        flags = []
        if atr_pct is not None and atr_pct >= SHORT_RISK_ATR:
            flags.append("ATR")
        if price and ema20 and ema20 > 0 and (price / ema20 - 1) * 100 >= SHORT_RISK_EMA_DIST:
            flags.append("EMA")
        if nofut:
            flags.append("NOFUT")
        return lev, "|".join(flags)
    except Exception:
        return LIQ_LEV_MAX, ""

def process_ticker(ticker):
    try:
        df = fetch_candlestick(ticker, chart_intervals=CANDLE_INTERVAL)
        if df is None or len(df) < 30:
            return None
        df = df.astype(float)
        df['RSI'] = calculate_rsi(df)
        df['BB_MIDDLE'] = df['close'].rolling(20).mean()
        df['BB_STD'] = df['close'].rolling(20).std()
        df['BB_UPPER'] = df['BB_MIDDLE'] + df['BB_STD'] * 2
        df['BB_LOWER'] = df['BB_MIDDLE'] - df['BB_STD'] * 2
        df['CVD'] = calculate_cvd(df)

        latest = df.iloc[-1]
        current_price = float(latest['close'])
        vz = calculate_vol_zscore(df)
        cvd_value = float(df['CVD'].iloc[-1])
        # 최근 거래량(윈도우 합) 대비 CVD 변화폭의 기준선 산정용
        vol_window_sum = float(df['volume'].iloc[-CVD_WINDOW_CANDLES:].sum())
        # CVD 추세: 직전 캔들 대비 CVD 변화량 (기준 캔들 = CANDLE_INTERVAL)
        cvd_diff = cvd_value - float(df['CVD'].iloc[-2]) if len(df) >= 2 else 0.0
        bb_percent = calculate_bb_percent(df, latest)
        extension_pct = calculate_extension_pct(df)
        atr_pct = calculate_atr_1h(df)
        # ATR%가 너무 낮으면(움직임이 죽어있는 코인) 목록에서 제외한다 (MIN_ATR_PCT=0이면 필터 끔)
        if MIN_ATR_PCT > 0 and atr_pct > 0 and atr_pct < MIN_ATR_PCT:
            return None
        # 단기(30분) 가격 변동률: 캔들 fetch 없이 price_updater가 모아둔 자체 히스토리 사용
        chg_30m = get_recent_pct_change(ticker, minutes=30)
        # [2026-07-19 추가] 멀티타임프레임 모멘텀 블렌드(5분40%+15분30%+30분30%) — 30분모멘텀
        # 세부점수(score_chg30m_long/short) 계산에만 쓰고, chg_30m 원본은 매집/분산 점수와
        # 표시용으로 그대로 남겨둔다(그쪽은 순수 30분 기준으로 이미 검증된 값이라 안 건드림).
        chg_5m = get_recent_pct_change(ticker, minutes=5)
        chg_15m = get_recent_pct_change(ticker, minutes=15)
        momentum_blend = chg_5m * 0.4 + chg_15m * 0.3 + chg_30m * 0.3
        # OI 유형 판별용 방향(부호만 사용하므로 단위는 무관)
        price_chg = float(df['close'].iloc[-1]) - float(df['close'].iloc[-5])

        with data_lock:
            latest_prices[ticker] = current_price

        # 바이낸스 캐시에서 펀딩레이트 및 USD 가격(markPrice) 조회 (점수에는 더 이상 사용하지 않고 표시용)
        funding_rate = 0.0
        price_usd = None
        base = ticker.replace("KRW-", "").strip().upper()
        try:
            cache = get_all_funding_rates()
            entry = cache.get(base)
            if entry:
                funding_rate = entry.get('funding', 0.0) or 0.0
                price_usd = entry.get('mark_price')
        except:
            pass

        # 미체결약정(OI) 1시간 변동률 및 롱/숏 계정 비율 조회 (심볼별 개별 호출, 내부 캐시로 빈도 제한)
        oi_change_pct, oi_value = get_oi_change_1h(base)
        ls_ratio = get_long_short_ratio(base)
        # OI 절대 규모(명목가치 USD) = OI 수량 × USD 가격. 규모가 작으면 OI 점수 감액에 사용.
        oi_notional_usd = (oi_value * price_usd) if (oi_value and price_usd) else None

        # EMA 추세 (1시간봉 기준 EMA20/60/120 삼중 정배열) + EMA20 기울기(직전 3캔들 대비 변화율,
        # 2026-07-19 추가 — score_ema_trend의 기울기 세분화에 사용)
        try:
            ema_series = df['close'].ewm(span=20, adjust=False).mean()
            ema20 = float(ema_series.iloc[-1])
            ema60 = float(df['close'].ewm(span=60, adjust=False).mean().iloc[-1])
            ema120 = float(df['close'].ewm(span=120, adjust=False).mean().iloc[-1]) if len(df) >= 30 else None
            if len(ema_series) >= 4 and ema_series.iloc[-4] != 0:
                ema20_slope_pct = (ema20 - float(ema_series.iloc[-4])) / float(ema_series.iloc[-4]) * 100
            else:
                ema20_slope_pct = 0.0
        except Exception:
            ema20 = ema60 = ema120 = None
            ema20_slope_pct = 0.0

        rsi_val = float(latest['RSI'])
        rsi_delta = rsi_val - float(df['RSI'].iloc[-5])

        # 24h 거래대금(원화, 백만원 단위) — 새 점수체계의 '거래대금 보너스'에 쓰이므로
        # 점수 계산 전에 먼저 구해둔다.
        vol_million = 0
        try:
            all_ticker = _get_bithumb_all_cached()
            info = all_ticker.get(ticker)
            if isinstance(info, dict):
                acc = info.get('acc_trade_value_24H') or info.get('acc_trade_price_24h') or 0
                vol_million = round(float(acc) / 1_000_000)
        except:
            pass
        # 위 24h 거래대금은 원화 기준이라, 달러 점수 구간과 비교하려면 환산이 필요하다.
        # 정식 원/달러 환율 API를 새로 붙이는 대신, 이미 갖고 있는 같은 코인의
        # 원화가(price)와 달러가(price_usd) 비율을 원/달러 환율의 근사치로 사용한다.
        trade_value_usd = None
        try:
            if price_usd and price_usd > 0 and current_price > 0:
                fx_rate = current_price / price_usd  # 원/달러 근사
                trade_value_usd = (vol_million * 1_000_000) / fx_rate
        except Exception:
            trade_value_usd = None

        # Pre-Pump/Pre-Short (매집/분산 v3 — 장기 매집 사이클 탐지). cvd_1h는 별도 API가
        # 없어 위에서 이미 구한 cvd_diff(최근 CVD_WINDOW_CANDLES 캔들 변화량)를 근사치로
        # 재사용한다.
        try:
            box_lookback = df.iloc[-20:] if len(df) >= 20 else df
            box_high = float(box_lookback['high'].max())
            box_low = float(box_lookback['low'].min())
        except Exception:
            box_high = box_low = None
        try:
            # "최근 3일" 근사 — 기준봉(CANDLE_INTERVAL)에 따라 캔들 개수를 다르게 잡는다.
            candles_per_3d = {"1h": 72, "2h": 36, "6h": 12, "12h": 6}.get(CANDLE_INTERVAL, 72)
            ref_idx = -min(candles_per_3d, len(df) - 1) if len(df) > 1 else -1
            ref_price = float(df['close'].iloc[ref_idx])
            recent_pct = (current_price - ref_price) / ref_price * 100 if ref_price > 0 else 0.0
        except Exception:
            recent_pct = 0.0
        try:
            # [2026-09-29 추가] "최근 1일" 가격 변동계수(std/mean) — 스냅샷 1개가 아니라
            # 최근 N개 캔들 전체의 궤적(얼마나 조용히 압축돼왔는지)을 보는 지표.
            # 28만행 실측 결과 단일 시점 ATR보다도 강한 신호로 확인돼(corr 0.21~0.22)
            # v5에 추가함 — 근거는 calculate_prepump_score의 score_price_cv 주석 참고.
            candles_per_1d = {"1h": 24, "2h": 12, "6h": 4, "12h": 2}.get(CANDLE_INTERVAL, 24)
            cv_window = df['close'].iloc[-candles_per_1d:] if len(df) >= candles_per_1d else df['close']
            price_cv_24h = float(cv_window.std() / cv_window.mean()) if cv_window.mean() > 0 else 0.0
        except Exception:
            price_cv_24h = 0.0
        try:
            # [2026-09-29 추가] ZigZag 기반 higher-low 구조 플래그 — 근거는
            # score_structure_hl/_zigzag_hl_flag 주석 참고.
            hl_flag = _zigzag_hl_flag(df['close'].values)
        except Exception:
            hl_flag = 0
        try:
            # [2026-10-02 추가] RSI/BB 체류시간(시간 단위) — score_dwell_long/short_bonus 주석 참고.
            # 이미 fetch된 df['RSI']/BB_UPPER/BB_LOWER 시리즈만 쓰고 추가 API호출 없음.
            bb_pct_series = (df['close'] - df['BB_LOWER']) / (df['BB_UPPER'] - df['BB_LOWER']) * 100
            rsi_dwell_os_h = _dwell_hours(df['RSI'] < 40)
            rsi_dwell_ob_h = _dwell_hours(df['RSI'] > 60)
            bb_dwell_low_h = _dwell_hours(bb_pct_series < 30)
            bb_dwell_high_h = _dwell_hours(bb_pct_series > 70)
        except Exception:
            rsi_dwell_os_h = rsi_dwell_ob_h = bb_dwell_low_h = bb_dwell_high_h = 0.0
        # [2026-10-02 수정] long_score/short_score 계산을 여기(recent_pct/price_cv_24h 확정 이후)로
        # 이동 — 원래 위치(이 블록 앞)에선 이번 틱의 recent_pct/price_cv_24h가 아직 안 만들어진
        # 상태라 직전 티커의 값을 그대로 참조하는 버그가 있었음(보너스 2개 추가하면서 발견).
        long_score = calculate_long_score(
            rsi_val, bb_percent, cvd_diff, vol_window_sum, ls_ratio, oi_change_pct, momentum_blend,
            price_chg, extension_pct, vz, rsi_delta, atr_pct, ema20, ema60, oi_notional_usd,
            funding_rate, trade_value_usd, current_price, ema120, vol_million, current_market_regime,
            exchange='bithumb', ema20_slope_pct=ema20_slope_pct, recent_pct_3d=recent_pct,
            price_cv_24h=price_cv_24h, rsi_dwell_os_h=rsi_dwell_os_h, bb_dwell_low_h=bb_dwell_low_h
        )
        short_score = calculate_short_score(
            rsi_val, bb_percent, cvd_diff, vol_window_sum, ls_ratio, oi_change_pct, momentum_blend,
            price_chg, extension_pct, vz, rsi_delta, atr_pct, ema20, ema60, oi_notional_usd,
            funding_rate, trade_value_usd, current_price, ema120, vol_million, current_market_regime,
            exchange='bithumb', ema20_slope_pct=ema20_slope_pct, price_cv_24h=price_cv_24h,
            rsi_dwell_ob_h=rsi_dwell_ob_h, bb_dwell_high_h=bb_dwell_high_h, recent_pct=recent_pct
        )
        prepump_score = calculate_prepump_score(oi_change_pct, cvd_diff, ema20, ema60, ema120,
                                                 atr_pct, vz, current_price, box_high, box_low,
                                                 rsi_val, recent_pct, chg_30m, regime=current_market_regime,
                                                 price_cv_24h=price_cv_24h, hl_flag=hl_flag)
        preshort_score = calculate_preshort_score(oi_change_pct, cvd_diff, ema20, ema60, ema120,
                                                   atr_pct, vz, current_price, box_high, box_low,
                                                   rsi_val, recent_pct, chg_30m, regime=current_market_regime,
                                                   price_cv_24h=price_cv_24h, bb_percent=bb_percent)
        # [2026-10-08] 신호 후 12h 내내 수익권에 못 가는 케이스 분석 결과 반영(전/후반 모두 재현):
        #  - 롱 점수: ATR<0.9% 저변동 코인은 12h 내 수익권 미도달 17% (ATR>=0.9는 3%), 12h 평균 +0.14% vs +1.01%
        #    → 홀드아웃(10/8~10/10)에서도 재현: 통과 12h평균 +1.92%/손실 26% vs 탈락 -1.07%/손실 69% (검증됨)
        #  - 매집 BB%>40 감산은 학습구간에선 맞았으나 홀드아웃에서 반대 방향이라 되돌림(보류).
        #  숏 점수/숏 조건식은 뚜렷한 분리 변수가 없어 건드리지 않음(AUC≈0.5).
        if atr_pct < LONG_LOW_ATR_THRESHOLD:
            long_score = int(long_score * LONG_LOW_ATR_FACTOR)
        max_lev, liq_risk = calc_liq_risk(atr_pct, current_price, ema20, ls_ratio)
        short_score = apply_short_risk_cap(short_score, liq_risk)  # [2026-10-17 자동] 24h 승률 76→81% / 83→87%, 청산 11.4→1.4%
        # 항목별 세부점수 (로그 분석/배점 튜닝용 — 총점과 동일한 함수로 계산, 105점 원점수 기준)
        components = {
            "ema_l": score_ema_trend(current_price, ema20, ema60, ema120, 'long', ema20_slope_pct),
            "ema_s": score_ema_trend(current_price, ema20, ema60, ema120, 'short', ema20_slope_pct),
            "pp_l": score_price_position_long(rsi_val, bb_percent, rsi_delta),
            "pp_s": score_price_position_short(rsi_val, bb_percent, rsi_delta),
            "cvd_l": score_cvd_trend(cvd_diff, vol_window_sum, 'long'),
            "cvd_s": score_cvd_trend(cvd_diff, vol_window_sum, 'short'),
            "oi_sc": score_oi_v3(oi_change_pct),
            "m30_l": score_chg30m_long(chg_30m),
            "m30_s": score_chg30m_short(chg_30m),
            "volz_sc": score_volz_v3(vz),
            "liquidity_sc": score_liquidity_filter(atr_pct, vol_million),
        }

        return {
            "ticker": ticker,
            "price": current_price,
            "price_usd": price_usd,
            "long_score": int(long_score),
            "short_score": int(short_score),
            "prepump_score": int(prepump_score),
            "preshort_score": int(preshort_score),
            "rsi": round(float(latest['RSI']), 1),
            "rsi_delta": round(rsi_delta, 1),
            "vol_z": round(vz, 1),
            "bb_percent": round(bb_percent, 1),
            "cvd": round(cvd_value, 2),
            "cvd_diff": round(cvd_diff, 2),  # prepump/preshort 스코어링에 쓰는 cvd_1h 근사치 (누적값 아니라 변화량)
            "funding": funding_rate,
            "vol_24h_m": vol_million,
            "trade_value_usd": trade_value_usd,
            "atr_pct": atr_pct,
            "oi_change_pct": oi_change_pct,
            "oi_value": oi_value,
            "ls_ratio": ls_ratio,
            "chg_30m": chg_30m,
            "ema20": round(ema20, 8) if ema20 is not None else None,
            "ema60": round(ema60, 8) if ema60 is not None else None,
            "ema120": round(ema120, 8) if ema120 is not None else None,
            "box_high": round(box_high, 8) if box_high is not None else None,
            "box_low": round(box_low, 8) if box_low is not None else None,
            "recent_pct": round(recent_pct, 3),
            "extension_pct": round(extension_pct, 3) if extension_pct is not None else None,
            "components": components,
            "max_lev": max_lev,
            "liq_risk": liq_risk,
            # [2026-10-11 추가] 점수 계산에 실제로 들어가는데 로그에 안 남던 입력값들 —
            # data_collector.py가 같이 기록해서 나중에 서버 점수를 오프라인에서 그대로
            # 재현/검증할 수 있게 한다(표시/주문 로직에는 영향 없음).
            "regime": current_market_regime,
            "ema20_slope_pct": round(ema20_slope_pct, 4),
            "price_cv_24h": round(price_cv_24h, 6),
            "chg_5m": round(chg_5m, 3),
            "chg_15m": round(chg_15m, 3),
            "momentum_blend": round(momentum_blend, 3),
            "rsi_dwell_os_h": rsi_dwell_os_h, "rsi_dwell_ob_h": rsi_dwell_ob_h,
            "bb_dwell_low_h": bb_dwell_low_h, "bb_dwell_high_h": bb_dwell_high_h,
            "hl_flag": hl_flag,
            "_pmf": _pm_ticker_features(df, ticker, 'bithumb'),
            "_long_meta": _long_meta(df, ticker, 'bithumb'),
        }
    except Exception as e:
        print(f"[{ticker}] 데이터 수집 실패: {e}")
        return None


def process_ticker_upbit(ticker):
    """process_ticker의 업비트 버전. 채점 함수(calculate_long_score 등)와 OI/펀딩/LS비율
    (전부 바이낸스 선물 기준이라 거래소 무관)은 완전히 그대로 재사용하고, 캔들/현재가/
    24h거래대금/30분변동률 조회처만 업비트 공개 API로 바꿨다."""
    try:
        df = fetch_candlestick_upbit(ticker, chart_intervals=CANDLE_INTERVAL)
        if df is None or len(df) < 30:
            return None
        df = df.astype(float)
        df['RSI'] = calculate_rsi(df)
        df['BB_MIDDLE'] = df['close'].rolling(20).mean()
        df['BB_STD'] = df['close'].rolling(20).std()
        df['BB_UPPER'] = df['BB_MIDDLE'] + df['BB_STD'] * 2
        df['BB_LOWER'] = df['BB_MIDDLE'] - df['BB_STD'] * 2
        df['CVD'] = calculate_cvd(df)

        latest = df.iloc[-1]
        current_price = float(latest['close'])
        vz = calculate_vol_zscore(df)
        cvd_value = float(df['CVD'].iloc[-1])
        vol_window_sum = float(df['volume'].iloc[-CVD_WINDOW_CANDLES:].sum())
        cvd_diff = cvd_value - float(df['CVD'].iloc[-2]) if len(df) >= 2 else 0.0
        bb_percent = calculate_bb_percent(df, latest)
        extension_pct = calculate_extension_pct(df)
        atr_pct = calculate_atr_1h(df)
        if MIN_ATR_PCT > 0 and atr_pct > 0 and atr_pct < MIN_ATR_PCT:
            return None
        # 단기(30분) 가격 변동률: 업비트 전용 히스토리(price_history_upbit)에서 조회
        chg_30m = get_recent_pct_change(ticker, minutes=30, exchange='upbit')
        chg_5m = get_recent_pct_change(ticker, minutes=5, exchange='upbit')
        chg_15m = get_recent_pct_change(ticker, minutes=15, exchange='upbit')
        momentum_blend = chg_5m * 0.4 + chg_15m * 0.3 + chg_30m * 0.3
        price_chg = float(df['close'].iloc[-1]) - float(df['close'].iloc[-5])

        with data_lock:
            latest_prices_upbit[ticker] = current_price

        # 펀딩레이트/USD가격/OI/LS비율은 전부 바이낸스 선물 기준(심볼만 일치하면 됨) — 거래소 무관, 그대로 재사용
        funding_rate = 0.0
        price_usd = None
        base = ticker.replace("KRW-", "").strip().upper()
        try:
            cache = get_all_funding_rates()
            entry = cache.get(base)
            if entry:
                funding_rate = entry.get('funding', 0.0) or 0.0
                price_usd = entry.get('mark_price')
        except:
            pass

        oi_change_pct, oi_value = get_oi_change_1h(base)
        ls_ratio = get_long_short_ratio(base)
        oi_notional_usd = (oi_value * price_usd) if (oi_value and price_usd) else None

        try:
            ema_series = df['close'].ewm(span=20, adjust=False).mean()
            ema20 = float(ema_series.iloc[-1])
            ema60 = float(df['close'].ewm(span=60, adjust=False).mean().iloc[-1])
            ema120 = float(df['close'].ewm(span=120, adjust=False).mean().iloc[-1]) if len(df) >= 30 else None
            if len(ema_series) >= 4 and ema_series.iloc[-4] != 0:
                ema20_slope_pct = (ema20 - float(ema_series.iloc[-4])) / float(ema_series.iloc[-4]) * 100
            else:
                ema20_slope_pct = 0.0
        except Exception:
            ema20 = ema60 = ema120 = None
            ema20_slope_pct = 0.0

        rsi_val = float(latest['RSI'])
        rsi_delta = rsi_val - float(df['RSI'].iloc[-5])

        # 24h 거래대금(원화, 백만원 단위) — 업비트 ticker 벌크 캐시(_latest_upbit_ticker_info)에서 조회
        vol_million = 0
        try:
            market = f"KRW-{ticker}"
            info = _latest_upbit_ticker_info.get(market)
            if isinstance(info, dict):
                acc = info.get('acc_trade_price_24h', 0) or 0
                vol_million = round(float(acc) / 1_000_000)
        except:
            pass
        trade_value_usd = None
        try:
            if price_usd and price_usd > 0 and current_price > 0:
                fx_rate = current_price / price_usd
                trade_value_usd = (vol_million * 1_000_000) / fx_rate
        except Exception:
            trade_value_usd = None

        try:
            box_lookback = df.iloc[-20:] if len(df) >= 20 else df
            box_high = float(box_lookback['high'].max())
            box_low = float(box_lookback['low'].min())
        except Exception:
            box_high = box_low = None
        try:
            candles_per_3d = {"1h": 72, "2h": 36, "6h": 12, "12h": 6}.get(CANDLE_INTERVAL, 72)
            ref_idx = -min(candles_per_3d, len(df) - 1) if len(df) > 1 else -1
            ref_price = float(df['close'].iloc[ref_idx])
            recent_pct = (current_price - ref_price) / ref_price * 100 if ref_price > 0 else 0.0
        except Exception:
            recent_pct = 0.0
        try:
            candles_per_1d = {"1h": 24, "2h": 12, "6h": 4, "12h": 2}.get(CANDLE_INTERVAL, 24)
            cv_window = df['close'].iloc[-candles_per_1d:] if len(df) >= candles_per_1d else df['close']
            price_cv_24h = float(cv_window.std() / cv_window.mean()) if cv_window.mean() > 0 else 0.0
        except Exception:
            price_cv_24h = 0.0
        try:
            hl_flag = _zigzag_hl_flag(df['close'].values)
        except Exception:
            hl_flag = 0
        try:
            bb_pct_series = (df['close'] - df['BB_LOWER']) / (df['BB_UPPER'] - df['BB_LOWER']) * 100
            rsi_dwell_os_h = _dwell_hours(df['RSI'] < 40)
            rsi_dwell_ob_h = _dwell_hours(df['RSI'] > 60)
            bb_dwell_low_h = _dwell_hours(bb_pct_series < 30)
            bb_dwell_high_h = _dwell_hours(bb_pct_series > 70)
        except Exception:
            rsi_dwell_os_h = rsi_dwell_ob_h = bb_dwell_low_h = bb_dwell_high_h = 0.0
        # [2026-10-02 수정] long_score/short_score 계산을 recent_pct/price_cv_24h 확정 이후로 이동
        # (bithumb 블록과 동일한 이유 — 주석 참고)
        long_score = calculate_long_score(
            rsi_val, bb_percent, cvd_diff, vol_window_sum, ls_ratio, oi_change_pct, momentum_blend,
            price_chg, extension_pct, vz, rsi_delta, atr_pct, ema20, ema60, oi_notional_usd,
            funding_rate, trade_value_usd, current_price, ema120, vol_million, current_market_regime_upbit,
            exchange='upbit', ema20_slope_pct=ema20_slope_pct, recent_pct_3d=recent_pct,
            price_cv_24h=price_cv_24h, rsi_dwell_os_h=rsi_dwell_os_h, bb_dwell_low_h=bb_dwell_low_h
        )
        short_score = calculate_short_score(
            rsi_val, bb_percent, cvd_diff, vol_window_sum, ls_ratio, oi_change_pct, momentum_blend,
            price_chg, extension_pct, vz, rsi_delta, atr_pct, ema20, ema60, oi_notional_usd,
            funding_rate, trade_value_usd, current_price, ema120, vol_million, current_market_regime_upbit,
            exchange='upbit', ema20_slope_pct=ema20_slope_pct, price_cv_24h=price_cv_24h,
            rsi_dwell_ob_h=rsi_dwell_ob_h, bb_dwell_high_h=bb_dwell_high_h, recent_pct=recent_pct
        )
        # 매집/분산(prepump/preshort)은 거래소 학습가중치가 없는 정적 배점이라 그대로 재사용
        prepump_score = calculate_prepump_score(oi_change_pct, cvd_diff, ema20, ema60, ema120,
                                                 atr_pct, vz, current_price, box_high, box_low,
                                                 rsi_val, recent_pct, chg_30m, regime=current_market_regime_upbit,
                                                 price_cv_24h=price_cv_24h, hl_flag=hl_flag)
        preshort_score = calculate_preshort_score(oi_change_pct, cvd_diff, ema20, ema60, ema120,
                                                   atr_pct, vz, current_price, box_high, box_low,
                                                   rsi_val, recent_pct, chg_30m, regime=current_market_regime_upbit,
                                                   price_cv_24h=price_cv_24h, bb_percent=bb_percent)
        # [2026-10-08] 신호 후 12h 내내 수익권에 못 가는 케이스 분석 결과 반영(전/후반 모두 재현):
        #  - 롱 점수: ATR<0.9% 저변동 코인은 12h 내 수익권 미도달 17% (ATR>=0.9는 3%), 12h 평균 +0.14% vs +1.01%
        #    → 홀드아웃(10/8~10/10)에서도 재현: 통과 12h평균 +1.92%/손실 26% vs 탈락 -1.07%/손실 69% (검증됨)
        #  - 매집 BB%>40 감산은 학습구간에선 맞았으나 홀드아웃에서 반대 방향이라 되돌림(보류).
        #  숏 점수/숏 조건식은 뚜렷한 분리 변수가 없어 건드리지 않음(AUC≈0.5).
        if atr_pct < LONG_LOW_ATR_THRESHOLD:
            long_score = int(long_score * LONG_LOW_ATR_FACTOR)
        max_lev, liq_risk = calc_liq_risk(atr_pct, current_price, ema20, ls_ratio)
        short_score = apply_short_risk_cap(short_score, liq_risk)  # [2026-10-17 자동] 24h 승률 76→81% / 83→87%, 청산 11.4→1.4%
        components = {
            "ema_l": score_ema_trend(current_price, ema20, ema60, ema120, 'long', ema20_slope_pct),
            "ema_s": score_ema_trend(current_price, ema20, ema60, ema120, 'short', ema20_slope_pct),
            "pp_l": score_price_position_long(rsi_val, bb_percent, rsi_delta),
            "pp_s": score_price_position_short(rsi_val, bb_percent, rsi_delta),
            "cvd_l": score_cvd_trend(cvd_diff, vol_window_sum, 'long'),
            "cvd_s": score_cvd_trend(cvd_diff, vol_window_sum, 'short'),
            "oi_sc": score_oi_v3(oi_change_pct),
            "m30_l": score_chg30m_long(chg_30m),
            "m30_s": score_chg30m_short(chg_30m),
            "volz_sc": score_volz_v3(vz),
            "liquidity_sc": score_liquidity_filter(atr_pct, vol_million),
        }

        return {
            "ticker": ticker,
            "exchange": "upbit",
            "price": current_price,
            "price_usd": price_usd,
            "long_score": int(long_score),
            "short_score": int(short_score),
            "prepump_score": int(prepump_score),
            "preshort_score": int(preshort_score),
            "rsi": round(float(latest['RSI']), 1),
            "rsi_delta": round(rsi_delta, 1),
            "vol_z": round(vz, 1),
            "bb_percent": round(bb_percent, 1),
            "cvd": round(cvd_value, 2),
            "cvd_diff": round(cvd_diff, 2),
            "funding": funding_rate,
            "vol_24h_m": vol_million,
            "trade_value_usd": trade_value_usd,
            "atr_pct": atr_pct,
            "oi_change_pct": oi_change_pct,
            "oi_value": oi_value,
            "ls_ratio": ls_ratio,
            "chg_30m": chg_30m,
            "ema20": round(ema20, 8) if ema20 is not None else None,
            "ema60": round(ema60, 8) if ema60 is not None else None,
            "ema120": round(ema120, 8) if ema120 is not None else None,
            "box_high": round(box_high, 8) if box_high is not None else None,
            "box_low": round(box_low, 8) if box_low is not None else None,
            "recent_pct": round(recent_pct, 3),
            "extension_pct": round(extension_pct, 3) if extension_pct is not None else None,
            "components": components,
            "max_lev": max_lev,
            "liq_risk": liq_risk,
            "_pmf": _pm_ticker_features(df, ticker, 'upbit'),
            "_long_meta": _long_meta(df, ticker, 'upbit'),
        }
    except Exception as e:
        print(f"[업비트:{ticker}] 데이터 수집 실패: {e}")
        return None


# ============================================================
# 업데이터
# ============================================================

# ============================================================
# [2026-10-11 추가] 단일 판정(verdict) — 롱/숏이 같이 뜨는 문제 해결
# 기존 화면은 롱점수·숏점수·매집·분산·조건식 배경이 따로 떠서, 신호가 표시된 순간의 18%는
# 롱과 숏이 동시에 떠 있었다. 9/19~10/11 데이터(독립 사건, 같은 티커 12h 쿨다운)로 조합별
# 승률을 비교해서 아래 규칙으로 하나만 고른다(동시 판정 0건):
#   롱 = 롱점수>=50(ATR 감산 후) 또는 (매집>=80 & 롱조건 v5), 단 숏 확인신호가 같이 있으면 제외
#   숏 = (숏점수>=50 또는 분산>=80) & 숏조건(v1|v2), 단 롱점수>=50이면 제외
#   그 외 = 판정 없음(대기)
# 결과(3h/12h/24h 승률): 롱 판정 62/61/65% (301건, 최근 3일 67/70/76%, 49건)
#                       숏 판정 64/64/71% (113건, 최근 3일 64/43/67%, 11건 — 표본 적음)
#   비교: 기존 '아무 롱 표시' 49/51/54%, '아무 숏 표시' 47/46/46%
# 근거: 롱은 점수가 핵심(롱조건식 단독 52%), 숏점수 단독은 12h부터 51%로 동전수준이라 숏조건식 확인 필수,
#       매집 단독 42%라 롱조건식(v5) 확인 필수. v5/v2는 같은 기간에서 고른 조건이라 낙관 편향 가능 —
#       매일 리포트에서 판정 승률을 계속 추적한다.
VERDICT_CUT = 50
VERDICT_PP_CUT = 80
VERDICT_LONG_COND = "(rsi < 35) || (recent_pct < -5 && chg_30m < -1) || (bb_percent < 0 && atr_pct > 1 && oi_change_pct < -1)"  # v7(10/17): v5에서 bb<30&rsi_delta>0, rsi<40&rsi_delta>0 제거
VERDICT_SHORT_COND = "(rsi > 75 && oi_change_pct > 1) || (rsi > 75 && ls_ratio > 1.1) || (rsi > 75 && bb_percent > 70) || (rsi > 75 && atr_pct > 0.3) || (rsi > 70 && ls_ratio > 1.5 && recent_pct > 5) || (rsi > 70 && ls_ratio > 1.3 && recent_pct > 5) || (rsi > 70 && atr_pct > 1 && ls_ratio > 1.5) || (rsi > 70 && atr_pct > 1 && ls_ratio > 1.3) || (rsi > 70 && atr_pct > 1 && ls_ratio > 1.1) || (rsi > 70 && atr_pct > 0.5 && funding < 0) || (rsi > 70 && atr_pct > 0.3 && funding < 0) || (recent_pct > 10 && chg_30m > 1) || (bb_percent > 90 && recent_pct > 10) || (rsi > 60 && recent_pct > 10) || (recent_pct > 10 && rsi_delta > 2)"  # v3(10/17): 숏 v1+v2에서 저조 9절 제거
VERDICT_STATS = {"LONG": "3h 62%·12h 61%·24h 65%", "SHORT": "3h 64%·12h 64%·24h 71%"}

import return_score

_bithumb_return_model = return_score.load_model()


def calc_verdict(r, use_return_score=False):
    """process_ticker 결과 dict로 ('LONG'|'SHORT'|'', 근거 문자열)을 돌려준다."""
    try:
        ls = r.get('long_score', 0) or 0
        ss = r.get('short_score', 0) or 0
        pp = r.get('prepump_score', 0) or 0
        ps = r.get('preshort_score', 0) or 0
        lc = _evaluate_condition_server(VERDICT_LONG_COND, r)
        sc = _evaluate_condition_server(VERDICT_SHORT_COND, r)
        l50, s50 = ls >= VERDICT_CUT, ss >= VERDICT_CUT
        ppok, psok = pp >= VERDICT_PP_CUT, ps >= VERDICT_PP_CUT
        if use_return_score:
            long_net, short_net = r.get('long_net4'), r.get('short_net4')
            long_ok = long_net is not None and long_net > 0
            short_ok = short_net is not None and short_net > 0
            if long_ok:
                return 'LONG', f'4h 예상 순수익 {long_net:+.2f}%'
            if short_ok and sc:
                return 'SHORT', f'4h 예상 순수익 {short_net:+.2f}% · 숏조건'
            return '', '4h 예상 순수익 또는 방향 조건 미충족'
        short_confirm = (s50 or psok) and sc
        if (l50 or (ppok and lc)) and not short_confirm:
            why = f"롱점수 {ls}" if l50 else f"매집 {pp}+롱조건"
            return "LONG", why
        if short_confirm and not l50:
            why = (f"숏점수 {ss}" if s50 else f"분산 {ps}") + "+숏조건"
            return "SHORT", why
        return "", ""
    except Exception:
        return "", ""

_process_ticker_raw = process_ticker
_process_ticker_upbit_raw = process_ticker_upbit

def process_ticker(ticker):  # noqa: F811 — 판정 필드를 덧붙이는 래퍼
    r = _process_ticker_raw(ticker)
    if r:
        use_return_score = CANDLE_INTERVAL == '1h'
        if use_return_score:
            r['long_net4'], r['short_net4'] = return_score.predict(r, _bithumb_return_model)
        r['verdict'], r['verdict_reason'] = calc_verdict(r, use_return_score=use_return_score)
    return r

def process_ticker_upbit(ticker):  # noqa: F811
    r = _process_ticker_upbit_raw(ticker)
    if r:
        r['verdict'], r['verdict_reason'] = calc_verdict(r)
    return r

# ============================================================
# [2026-10-13 추가] 24h 상승확률(p_up) 필터 — prob_model.py 참고
# 2년치(34종목 1시간봉) 워크포워드 검증(reports/longterm_20261013.md):
#   판정 LONG 24h 승률 49.6% → (p>=0.55) 54.1%  (A 50.8→55.3 / B 48.2→52.4)
#   판정 SHORT 24h 승률 59.9% → (p<=0.45) 63.6%  (A 59.1→64.4 / B 60.7→62.8)
# 확률은 전 종목을 모은 뒤(시장 맥락 피처 때문에) score_updater/수집기에서 한 번에 계산한다.
# 모델 파일이 없거나 scikit-learn이 없으면 p_up=None이고 판정은 기존 그대로.
# ============================================================
USE_PROB_FILTER = True
# [2026-10-15 추가] 하락장 롱 대기 — 2년 워크포워드(판정 LONG∩p≥0.55, 독립 사건):
#   하락장에서의 롱 판정 24h 승률 52%(A 51/B 52)·평균 +0.23%로 사실상 무작위, 하락장 밖은 56%(60/52)·+1.01%.
#   하락장 롱을 빼면 롱 판정 24h 평균 +0.61→+1.01%(A +0.73→+1.19 / B +0.45→+0.79), 승률 54.0→56.3%.
#   하락장에선 p_up이 높을수록(급락 종목) 오히려 나빠짐(0.70 이상 승률 45%). 숏은 하락장에서 24h 승률 70%.
#   레짐은 서버 디바운스 레짐(r['regime'] 또는 current_market_regime). False로 끄면 예전과 같음.
BEAR_LONG_BLOCK = True
# [2026-10-15 추가] 판정 v2 — 누적 점수식 판정이 2년 검증에서 무작위에 가까워 확률모델 기준으로 개편.
# 2년 워크포워드(독립 사건, 12h 쿨다운, 수수료 미반영):
#   롱 = 기존 롱 판정 ∩ p_up≥0.55 ∩ exp4>0.2
#        4h 승률 52.2→58.5%(A 52.8→58.1 / B 51.2→58.8), 평균 4h +0.18→+0.48%, 하루 8.3→1.6건
#   숏 = exp4<-0.5 ∩ p_up<0.45 (점수·조건식 없이 모델만)
#        4h 61.3→65.9%(A 61.0→61.8 / B 61.6→69.5), 12h 61.5→68.8%, 24h 64.3→70.5%, 평균 4h +0.86→+1.08%, 하루 2.6→2.9건
#        10배 청산(24h 내 9.5% 역행) 20→22%라 권장 레버리지(max_lev) 지킬 것
# exp4가 없으면(구버전 모델) 예전 판정 그대로. False면 예전 판정.
VERDICT_V2 = True
V2_LONG_EXP4_MIN = 0.2
V2_SHORT_EXP4_MAX = -0.5
V2_SHORT_PUP_MAX = 0.45
# [2026-11-25 수동, 사용자 승인] 모델 숏은 RSI ≥ V2_SHORT_RSI_MIN일 때만(미만이면 "숏후보 RSI 낮음 대기").
#   근거(빗썸 5분 로그 14일 11/11~11/25, 독립 사건 12h 쿨다운): 학습 판정 숏 70→63건, 12h 승률 86→89%,
#   24h 84→86%(시장대비 +1.60→+2.08), 10배 청산(12h 9% 역행) 14.3→12.7%. 홀드 3일 7건은 전부 RSI≥50(변화 0).
#   가상 백테스트(바이낸스 코인만, 10일): 10배·12h 38건 +286%·청산 1 → 37건 +386%·청산 0, 3배·48h 17건 +$95.9 그대로.
#   0이면 끔. 되돌리기: 0 또는 backups\20261125_short_rsi50_bear_regime\trading_server.py
# [2026-11-26 수동, 사용자 요청] RSI 필터 삭제: 빗썸 로그 11/11~11/26 숏 후보 36건 중 RSI<50은 4건뿐(11/16 이후 0건), 효과 없음.
#   되돌리기: 50 또는 backups\20261126_rsi_off\trading_server.py
V2_SHORT_RSI_MIN = 0
# [2026-10-16 추가] 시장 반등 보정 — 10/16 시장 +3% 반등 중 모델 숏 6건 중 5건 손실(BAT·MEV 최대 -24~26%).
# 2년 워크포워드(판정 v2, 독립 사건):
#  - 숏: 40종목 평균 4h 등락 ≥ +1%(반등 중)이면 모델 숏 대기 → 4h 승률 65.9→68.2%(A 61.8→65.1 / B 69.5→70.8),
#        12h 68.8→71.5%, 24h 70.5→71.6%, 하루 2.9→2.3건. (ATR·급등 종목 제외는 청산률이 안 줄어서 미적용)
#  - 롱: 하락장이라도 40종목 평균 24h 등락 > 0%(반등)이면 롱 허용 → 그 구간 롱 4h 승률 70%(A 73 / B 65), 24h 61%
#        (2년 중 하루 0.1건 수준이라 표본 적음 n=43)
V2_SHORT_BLOCK_MKT_R4 = 1.0
BEAR_LONG_UNLOCK_MKT_R24 = 0.0
# [2026-10-21 추가] 숏 손절 후 차단 — 10/20 BAT 하루 6번 숏(12h -5~-9%), IOST 숏 스퀴즈(12h -37%) 반복 손실 대응.
# 모델 숏 판정이 새로 뜬 뒤 SHORT_STOP_WATCH_H 시간 안에 진입가 대비 +SHORT_STOP_PCT% 이상 오르면
# 그 코인 숏 판정을 SHORT_STOP_BLOCK_H 시간 동안 막는다(메모리 상태 — 서버/수집기 재시작 시 초기화).
# 1년 워크포워드(25/11~26/10, 숏 판정 시작 시점 기준):
#   12h 승률 62.4→65.0%, 평균 12h +1.06→+1.34%, 12h 내 10% 이상 역행 9.4→6.6%, 하위5% 12h -5.0→-3.5%, 건수 1238→822
#   전반(25/11~26/04) 12h 62.6→66.3% / 후반(26/05~10) 62.3→63.9% / 최근(26/09~10) 59.8→62.4% — 모든 구간 개선
#   (같이 검증한 코인별 12h 쿨다운, 반등차단 24h 기준·4h 0.5% 강화는 효과 없거나 구간별로 엇갈려 미적용)
USE_SHORT_STOP_BLOCK = True
SHORT_STOP_PCT = 3.0
SHORT_STOP_WATCH_H = 24
SHORT_STOP_BLOCK_H = 24
# [2026-11-21 수동(사용자 요청), 11-22 복구 — 11/21 21시 덮어쓰기로 사라졌던 것] 숏 판정은 바이낸스 선물 있는 코인만(liq_risk에 NOFUT이면 숏 대기). 롱 판정은 그대로.
# 근거(10/26~11/21 판정 v2 숏): 바이낸스X 숏은 실제로 숏 칠 곳이 없음. 되돌리기: False 또는 backups\20261122_restore_binance_short\trading_server.py
SHORT_REQUIRE_FUTURES = True

def _short_futures_apply(r):
    """숏 판정인데 바이낸스 선물이 없는 코인(NOFUT)이면 판정을 대기로 내린다."""
    if SHORT_REQUIRE_FUTURES and r.get('verdict') == 'SHORT' and 'NOFUT' in str(r.get('liq_risk') or '').split('|'):
        r['verdict'] = ''
        r['verdict_reason'] = f"숏후보 바이낸스 선물 없음 대기 · {r.get('verdict_reason', '')}"
_short_stop_track = {}   # (거래소, 티커) -> (숏 판정 시작가, 시각)
_short_stop_block = {}   # (거래소, 티커) -> 차단 해제 시각
_short_stop_prev = {}    # (거래소, 티커) -> 직전 사이클 차단 전 숏 판정 여부


def _short_stop_apply(r, exchange='bithumb'):
    """모델 숏 판정 시작가를 기억해 두고, 그 뒤 +SHORT_STOP_PCT% 역행하면 그 코인 숏을 일정 시간 막는다."""
    if not USE_SHORT_STOP_BLOCK:
        return
    t = r.get('ticker')
    px = r.get('_stop_px') or r.get('price') or 0   # [2026-11-26] 바이낸스 V3는 닫힌 1h봉 종가(백테스트와 같게)
    if not t or px <= 0:
        return
    key, now = (exchange, t), time.time()
    tr = _short_stop_track.get(key)
    if tr:
        if now - tr[1] > SHORT_STOP_WATCH_H * 3600:
            _short_stop_track.pop(key, None)
        elif px >= tr[0] * (1 + SHORT_STOP_PCT / 100):
            _short_stop_block[key] = now + SHORT_STOP_BLOCK_H * 3600
            _short_stop_track.pop(key, None)
    raw_short = r.get('verdict') == 'SHORT'
    until = _short_stop_block.get(key, 0)
    if raw_short and now < until:
        r['verdict'] = ''
        r['verdict_reason'] = (f"숏 손절차단(판정 후 +{SHORT_STOP_PCT:g}% 역행) ~"
                               f"{time.strftime('%m-%d %H:%M', time.localtime(until))} · {r.get('verdict_reason', '')}")
    elif raw_short and not _short_stop_prev.get(key):
        _short_stop_track[key] = (px, now)
    _short_stop_prev[key] = raw_short
# [2026-10-30 수동] 0.55→0.50. 1년 워크포워드(롱 후보 근사, 독립): 하루 1.3→1.6건, 12h 승률 61.3→61.0%·시장대비 +0.57→+0.61,
# 24h 60.2→58.1%, 10배 청산 1.8→1.4% / 26/05~10 구간 12h 평균 +0.95→+1.19. 실전(10/15~10/30) 확률 0.50~0.55로 막힌 후보 45건 12h 60%·+0.72 초과
# [2026-11-12 수동(사용자 승인)] 0.50→0.55 복귀. 근거: 10/30 이후 판정 롱 독립 p_up 0.50~0.55 6건 12h 33% -0.34%·24h 33% vs ≥0.55 5건 12h 80% +3.04%·24h 60%,
# 실전 시뮬(10배·슬리피지 -6%·수수료 -1%·12h) 10일 롱 +42% → +82%. 되돌리기: backups\20261112_problong\trading_server.py
PROB_LONG_MIN = 0.55
PROB_SHORT_MAX = 0.45

# 롱 전용 개선: 신규 수치는 백테스트 전 시험 설정이다.
LONG_ENTRY_CONFIRM = os.getenv("LONG_ENTRY_CONFIRM", "1") == "1"
LONG_ENTRY_MAX_R1_PCT = 2.0
LONG_STOP_PCT = 3.0
LONG_STOP_WATCH_H = 24
LONG_STOP_BLOCK_H = 24
USE_LONG_STOP_BLOCK = True
LONG_BTC_R4_MIN = -1.0
LONG_R7_MIN = -50.0
LONG_EMA_DIST_MIN = -1.0
LONG_EMA_DIST_MAX = 2.0
LONG_RSI_MIN = 35.0
LONG_RSI_MAX = 60.0
# [2026-12-06 수동, 사용자 요청] 1→0: 반등추세 확인(EMA20 기울기+·이격 -1~2%·RSI 35~60 상승·BTC 4h·7일·돌파/거래량) 필터가
# 새 평균회귀 롱점수와 정면 충돌(바이낸스 13일 재현 0건). 끄면 확정봉 반등까지: 250건 4h +0.72%/승률65% (원화모델 관문 미반영).
# 되돌리기: "1" 또는 backups\20261206_reversion_score\trading_server.py
LONG_EXTRA_FILTER = os.getenv("LONG_EXTRA_FILTER", "0") == "1"
LONG_AUTO_LEV_CAP = True
_long_meta_cache = {}
_long_track = {}
_long_block = {}
_long_prev = {}
_long_lock = threading.RLock()

def _long_hour():
    return (pd.Timestamp.now(tz="UTC").tz_localize(None) + pd.Timedelta(hours=9)).floor("h")

def _long_meta(df, ticker, exchange):
    end = _long_hour()
    key = (exchange, ticker)
    try:
        hit = _long_meta_cache.get(key)
        if hit and hit["end"] == end:
            return hit
        if CANDLE_INTERVAL != "1h":
            fetch = {"binance": fetch_candlestick_binance, "upbit": fetch_candlestick_upbit}.get(exchange, fetch_candlestick)
            df = fetch(ticker, chart_intervals="1h")
        if df is None:
            return None
        d = df.loc[df.index < end].sort_index()
        if len(d) < 169 or not d.index[-169:].equals(pd.date_range(end=end-pd.Timedelta(hours=1), periods=169, freq="h")):
            return None
        c = d.close.astype(float)
        f = prob_model.ticker_features(d) if prob_model is not None else None
        if not f or not all(math.isfinite(float(f[k])) for k in ("r1","r4","r168","rsi","rsi_delta","d_e20","ema20_slope_pct","atr_pct","vol_z")):
            return None
        m = dict(f, end=end, green=bool(c.iloc[-1] > float(d.open.iloc[-1])), close=float(c.iloc[-1]),
                 breakout=bool(c.iloc[-1] > float(d.high.iloc[-2])))
        _long_meta_cache[key] = m
        return m
    except Exception:
        return None

def _long_reject(r, reason):
    for k in ("verdict", "verdict_raw"):
        if r.get(k) == "LONG":
            r[k] = ""
            rk = "verdict_reason" if k == "verdict" else "verdict_reason_raw"
            r[rk] = "롱 대기: " + reason + " · " + str(r.get(rk) or "")

def _long_model_values(row, exchange):
    suffix = '_krw' if exchange == 'binance' and BINANCE_LONG_MODEL == 'krw' else ''
    return row.get('p_up' + suffix), row.get('exp4' + suffix)


def _long_apply(results, exchange):
    end = _long_hour()
    btc = next((r.get("_long_meta") for r in results if r.get("ticker") == "BTC"), None)
    now = time.time()
    for r in results:
        m = r.get("_long_meta")
        key = (exchange, r.get("ticker"))
        # 실제 현재가로 역행 추적; 기존 포지션을 강제 청산하지 않는다.
        px = r.get("price") or 0
        with _long_lock:
            tr = _long_track.get(key)
            if tr and now-tr[1] >= LONG_STOP_WATCH_H*3600:
                _long_track.pop(key, None)
            elif USE_LONG_STOP_BLOCK and tr and px > 0 and px <= tr[0]*(1-LONG_STOP_PCT/100):
                _long_block[key] = now+LONG_STOP_BLOCK_H*3600
                _long_track.pop(key, None)
            if _long_block.get(key, 0) <= now:
                _long_block.pop(key, None)
            if "LONG" in (r.get("verdict"), r.get("verdict_raw")):
                p, e = _long_model_values(r, exchange)
                why = None
                if p is None or e is None or not math.isfinite(p) or not math.isfinite(e) or p < PROB_LONG_MIN or e <= V2_LONG_EXP4_MIN:
                    why = "선택 모델 확률/기대수익 미달 또는 없음"
                elif LONG_ENTRY_CONFIRM and (not m or m["end"] != end):
                    why = "최신 1h 확정봉 없음"
                elif LONG_ENTRY_CONFIRM and (not m["green"] or not 0 < m["r1"] <= LONG_ENTRY_MAX_R1_PCT or m["r4"] <= 0):
                    why = "확정봉 반등/추격 제한"
                elif USE_LONG_STOP_BLOCK and key in _long_block:
                    why = "3% 역행 후 재진입 차단"
                elif LONG_EXTRA_FILTER and (not m or m["end"] != end):
                    why = "롱 지표 없음"
                elif LONG_EXTRA_FILTER and m["r168"] <= LONG_R7_MIN:
                    why = "7일 과도한 하락"
                elif LONG_EXTRA_FILTER and btc and btc["end"] == end and btc["r4"] < LONG_BTC_R4_MIN:
                    why = "BTC 4h 하락"
                elif LONG_EXTRA_FILTER and exchange == "binance" and (not btc or btc["end"] != end):
                    why = "BTC 확정봉 없음"
                elif LONG_EXTRA_FILTER and not (LONG_EMA_DIST_MIN <= m["d_e20"] <= LONG_EMA_DIST_MAX and m["ema20_slope_pct"] > 0):
                    why = "EMA20 추세/이격 제한"
                elif LONG_EXTRA_FILTER and not (LONG_RSI_MIN <= m["rsi"] <= LONG_RSI_MAX and m["rsi_delta"] > 0):
                    why = "RSI 반등 미확인"
                elif LONG_EXTRA_FILTER and not (m["breakout"] or m["vol_z"] > 0):
                    why = "고점 돌파 또는 거래량 확인 대기"
                if why:
                    _long_reject(r, why)
                elif m:
                    r["long_max_lev"] = max(1, min(LIQ_LEV_MAX, int(90 / (5 * max(m["atr_pct"], 0.01)))))
            # 원본 판정으로 확률/시장 필터를 우회하지 않도록 롱만 동기화.
            if r.get("verdict_raw") == "LONG" and r.get("verdict") != "LONG":
                _long_reject(r, "최종 롱 판정 미통과")
            active = r.get("verdict") == "LONG"
            if USE_LONG_STOP_BLOCK and active and not _long_prev.get(key) and px > 0 and key not in _long_track:
                _long_track[key] = (px, now)
            _long_prev[key] = active
        # Timestamp는 JSON 직렬화 가능하게 변환
        if m:
            r["_long_meta"] = {"end": str(m["end"]), "close": m["close"]}

def _long_force_check(ticker, exchange, leverage):
    book = {"upbit": score_cache_upbit, "binance": score_cache_binance}.get(exchange, score_cache)
    with score_lock:
        r = dict(book.get(ticker) or {})
    m = r.get("_long_meta") or {}
    if r.get("verdict") != "LONG" or m.get("end") != str(_long_hour()):
        return "롱 대기: 최신 확정봉 최종 판정 없음", leverage
    with _long_lock:
        if USE_LONG_STOP_BLOCK and _long_block.get((exchange,ticker),0) > time.time():
            return "롱 대기: 역행 차단 중", leverage
    if LONG_AUTO_LEV_CAP:
        cap = r.get("long_max_lev")
        if not cap:
            return "롱 대기: 레버리지 산정 실패", leverage
        leverage = min(leverage, cap)
    return None, leverage

_pm_feat_cache = {}   # (거래소, 티커) -> (시각, 피처) — 기준봉이 1h가 아닐 때 따로 받은 1h봉 피처 캐시
_PM_FEAT_TTL = 300


def _pm_ticker_features(df, ticker=None, exchange='bithumb'):
    """확률모델 피처. 모델은 1h봉으로 학습돼서 반드시 1h봉으로 계산해야 한다.
    [2026-11-21 수정] 예전엔 기준봉이 1h가 아니면(2h/6h/12h) 그냥 None을 돌려줘서 p_up이 비고,
    그 결과 확률필터·판정 v2가 통째로 꺼진 채 옛 점수 판정이 그대로 나갔다(순위 탭도 빈 화면).
    이제 기준봉이 1h가 아니면 그 티커의 1h봉을 따로 받아서(5분 캐시) 계산한다."""
    if prob_model is None:
        return None
    try:
        if CANDLE_INTERVAL == "1h":
            return prob_model.ticker_features(df)
        if not ticker:
            return None
        key = (exchange, ticker)
        hit = _pm_feat_cache.get(key)
        if hit and time.time() - hit[0] < _PM_FEAT_TTL:
            return hit[1]
        if exchange == 'upbit':
            d1 = fetch_candlestick_upbit(ticker, chart_intervals="1h")
        elif exchange == 'binance':  # [2026-11-23] 바이낸스 탭
            d1 = fetch_candlestick_binance(ticker, chart_intervals="1h")
        else:
            d1 = fetch_candlestick(ticker, chart_intervals="1h")
        if d1 is None or len(d1) < MODEL_MIN_1H_BARS:  # [2026-11-22] 30→168, 아래 가드 참고
            return hit[1] if hit else None
        f = prob_model.ticker_features(d1.astype(float))
        _pm_feat_cache[key] = (time.time(), f)
        return f
    except Exception:
        return None

def _regime_of(exchange):
    """[2026-11-23 사용자 요청] 하락장 롱 대기 등은 그 거래소 자기 레짐으로 판단(빗썸/업비트/바이낸스 각각)."""
    if exchange == 'upbit':
        return current_market_regime_upbit
    if exchange == 'binance':
        return globals().get('current_market_regime_binance', current_market_regime)
    return current_market_regime


def apply_prob_filter(results, exchange='bithumb', diagnostics=None, v3_strategy=None):
    """results 전체에 p_up을 채우고, 확률이 판정 방향과 안 맞으면 판정을 대기로 내린다."""
    skipped = {r['ticker'] for r in results if r.get('_entry_age_blocked')}
    short_p_up_max = (short_tuning(_fallback_dir)[0] if exchange == 'binance'
                      and BINANCE_UNIVERSE == 'v3' else V2_SHORT_PUP_MAX)
    prediction_args = {'eligible_tickers': {r['ticker'] for r in results} - skipped} if skipped else {}
    try:
        if prob_model is not None and len(skipped) < len(results):
            prof = _pm_profile(exchange)  # [2026-11-23] 바이낸스 탭 — 바이낸스 전용 모델
            if prof == 'krw':
                prob_model.predict(results, **prediction_args)
            else:
                prob_model.predict(results, profile=prof, **prediction_args)
            # 원화 모델을 명시적으로 선택한 경우에만 별도 롱 예측을 계산한다.
            if exchange == 'binance' and BINANCE_LONG_MODEL == 'krw' and prof != 'krw':
                _tmp = [{'ticker': r.get('ticker'), '_pmf': r.get('_pmf')} for r in results if r.get('_pmf')]
                if _tmp:
                    prob_model.predict(_tmp, **prediction_args)
                    _km = {d['ticker']: (d.get('p_up'), d.get('exp4'), d.get('prediction_model')) for d in _tmp}
                    for r in results:
                        r['p_up_krw'], r['exp4_krw'], r['long_prediction_model'] = _km.get(r.get('ticker'), (None, None, None))
            elif exchange == 'binance':
                for r in results:
                    r['long_prediction_model'] = r.get('prediction_model')
    except Exception as e:
        print(f"상승확률 계산 실패: {e}")
    # 시장 평균(전 종목 단순평균) 4h/24h 등락 — prob_model 학습 피처(mkt_r24)와 같은 정의
    try:
        _f = [r['_pmf'] for r in results if r.get('_pmf')]
        if exchange == 'binance' and BINANCE_UNIVERSE == 'v3' and _binance_v3.get('ref'):
            # [2026-11-25] 바이낸스 V3: 시장 4h 평균은 REF(필터 후 상위 200) 기준 — 학습·검증과 같은 정의
            _ref = _binance_v3['ref']
            _f = [r['_pmf'] for r in results if r.get('_pmf') and r.get('ticker') in _ref] or _f
        _r4 = [f['r4'] for f in _f if f.get('r4') == f.get('r4') and f.get('r4') is not None]
        _r24 = [f['r24'] for f in _f if f.get('r24') == f.get('r24') and f.get('r24') is not None]
        mkt_r4 = sum(_r4) / len(_r4) if _r4 else None
        mkt_r24 = sum(_r24) / len(_r24) if _r24 else None
    except Exception:
        mkt_r4 = mkt_r24 = None
    rejects = diagnostics["rejects"] if diagnostics is not None else {}
    if diagnostics is not None:
        diagnostics.update(regime_4h_ret=mkt_r4, regime_24h_ret=mkt_r24)
    for r in results:
        ticker = r['ticker']
        r.pop('_pmf', None)
        if v3_strategy is not None:
            r['short_cut_applied'], _, r['short_cfg_version'] = v3_strategy
        if r.pop('_entry_age_blocked', False):
            rejects[ticker] = 'GUARD_LISTING'
            r['verdict'], r['verdict_raw'], r['verdict_reason_raw'] = '', '', ''
            continue
        p = r.get('p_up')
        if p is None:
            rejects[ticker] = 'MISSING_DATA'
            _long_reject(r, '모델 확률 없음')
            _short_futures_apply(r)  # [2026-11-22 복구]
            continue
        v = r.get('verdict', '')
        why = r.get('verdict_reason', '')
        # [2026-10-13] 필터 적용 전 판정도 같이 내보낸다 — 클라이언트 '확률필터' 버튼으로 끄면 이걸 표시
        r['verdict_raw'] = v
        r['verdict_reason_raw'] = f"{why} · 확률 {p:.2f}" if v else ''
        if SHORT_REQUIRE_FUTURES and v == 'SHORT' and 'NOFUT' in str(r.get('liq_risk') or '').split('|'):
            r['verdict_raw'], r['verdict_reason_raw'] = '', ''  # [2026-11-22 복구]
        e4 = r.get('exp4')
        if VERDICT_V2 and e4 is not None:
            _s_cut = v3_strategy[0] if v3_strategy is not None else V2_SHORT_EXP4_MAX
            reg = r.get('regime') or _regime_of(exchange)  # [2026-11-23] 거래소별 자기 레짐(업비트도 빗썸 레짐 말고 업비트 레짐)
            if v == 'LONG':
                _mtag = ''
                if exchange == 'binance' and BINANCE_LONG_MODEL == 'krw' and (r.get('p_up_krw') is None or r.get('exp4_krw') is None):
                    rejects[ticker] = 'MISSING_DATA'
                    _long_reject(r, '원화 모델 예측 실패')
                    continue
                if exchange == 'binance' and BINANCE_LONG_MODEL == 'krw' and r.get('p_up_krw') is not None and r.get('exp4_krw') is not None:
                    p, e4, _mtag = r['p_up_krw'], r['exp4_krw'], '원화모델 '  # [2026-11-26 수동, 사용자 요청]
                if p < PROB_LONG_MIN:
                    rejects[ticker] = 'THRESH_BLOCK'
                    r['verdict'], r['verdict_reason'] = '', f"롱후보({why}) {_mtag}확률 {p:.2f} 미달"
                elif e4 <= V2_LONG_EXP4_MIN:
                    rejects[ticker] = 'THRESH_BLOCK'
                    r['verdict'], r['verdict_reason'] = '', f"롱후보({why}) {_mtag}4h예상 {e4:+.2f}% 부족"
                elif BEAR_LONG_BLOCK and reg == '하락장' and not (mkt_r24 is not None and mkt_r24 > BEAR_LONG_UNLOCK_MKT_R24):
                    rejects[ticker] = 'REGIME_BLOCK'
                    r['verdict'], r['verdict_reason'] = '', f"롱후보({why}) 하락장 대기 · {_mtag}4h예상 {e4:+.2f}%"
                else:
                    r['verdict_reason'] = f"{why} · {_mtag}4h예상 {e4:+.2f}% · 확률 {p:.2f}"
            elif e4 < _s_cut and p < short_p_up_max and mkt_r4 is not None and mkt_r4 >= V2_SHORT_BLOCK_MKT_R4:
                rejects[ticker] = 'REGIME_BLOCK'
                r['verdict'], r['verdict_reason'] = '', f"숏후보 시장 반등 중(4h {mkt_r4:+.1f}%) 대기 · 4h예상 {e4:+.2f}%"
            elif (e4 < _s_cut and p < short_p_up_max and V2_SHORT_RSI_MIN
                  and not (exchange == 'binance' and BINANCE_UNIVERSE == 'v3')
                  and r.get('rsi') is not None and float(r.get('rsi') or 0) < V2_SHORT_RSI_MIN):
                # [2026-11-25 수동, 사용자 승인] RSI 낮은(이미 많이 빠진) 코인 모델 숏 대기
                r['verdict'], r['verdict_reason'] = '', f"숏후보 RSI {float(r.get('rsi') or 0):.0f}<{V2_SHORT_RSI_MIN:g} 대기 · 4h예상 {e4:+.2f}%"
            elif e4 < _s_cut and p < short_p_up_max:
                r['verdict'] = 'SHORT'
                r['verdict_reason'] = f"모델 숏 · 4h예상 {e4:+.2f}% · 확률 {p:.2f}" + (f" ({why})" if v == 'SHORT' else "")
            elif v == 'SHORT':
                r['verdict'], r['verdict_reason'] = '', f"숏후보({why}) 4h예상 {e4:+.2f}% 부족"
            if v != 'LONG' and r.get('verdict') != 'SHORT':
                rejects.setdefault(ticker, 'THRESH_BLOCK')
            was_short = r.get('verdict') == 'SHORT'
            _short_futures_apply(r)  # [2026-11-22 복구] 숏은 바이낸스 선물 있는 코인만
            if was_short and r.get('verdict') != 'SHORT':
                rejects.setdefault(ticker, 'GUARD_FUTURES')
            was_short = r.get('verdict') == 'SHORT'
            _short_stop_apply(r, exchange)
            if was_short and r.get('verdict') != 'SHORT':
                rejects.setdefault(ticker, 'SHORT_STOP_BLOCK')
            continue
        if v == 'LONG':
            reg = r.get('regime') or _regime_of(exchange)  # [2026-11-23] 거래소별 자기 레짐(업비트도 빗썸 레짐 말고 업비트 레짐)
            if USE_PROB_FILTER and p < PROB_LONG_MIN:
                rejects[ticker] = 'THRESH_BLOCK'
                r['verdict'], r['verdict_reason'] = '', f"롱후보({why}) 확률 {p:.2f} 미달"
            elif BEAR_LONG_BLOCK and reg == '하락장':
                rejects[ticker] = 'REGIME_BLOCK'
                r['verdict'], r['verdict_reason'] = '', f"롱후보({why}) 하락장 대기 · 확률 {p:.2f}"
            else:
                r['verdict_reason'] = f"{why} · 확률 {p:.2f}"
        elif v == 'SHORT':
            if USE_PROB_FILTER and p > PROB_SHORT_MAX:
                rejects[ticker] = 'THRESH_BLOCK'
                r['verdict'], r['verdict_reason'] = '', f"숏후보({why}) 확률 {p:.2f} 높음"
            else:
                r['verdict_reason'] = f"{why} · 확률 {p:.2f}"
            _short_futures_apply(r)  # [2026-11-22 복구]
            if r.get('verdict') != 'SHORT':
                rejects.setdefault(ticker, 'GUARD_FUTURES')
    return results


# [2026-11-22 수동(사용자 요청)] 판정 범위 가드 — PIEVERSE 숏 8.5h 강제청산(-90%) 대응.
# 서버는 매분 거래대금 상위 40개를 새로 골라 막 상장한 급등 코인에도 판정(→ 클라 자동진입)을 내고 있었다.
# 사용자 기준(11/22): 판정(수동 진입용)은 상장 7일 이상, 클라 자동진입은 상장 6개월 이상.
#  - LISTING_MIN_DAYS_VERDICT: 거래소 일봉 개수(=상장 후 일수)가 이보다 적으면 롱·숏 판정을 대기로 내린다.
#  - MODEL_MIN_1H_BARS: 1h봉이 이보다 적으면 prob_model이 확률을 안 내고(None), 여기서 판정을 대기로 내린다.
#  - 자동진입 6개월 컷은 클라(trading_client.py AUTO_ENTRY_MIN_LISTING_DAYS)가 snapshot의 listing_days로 판단.
#  - MODEL_KNOWN_ONLY: True면 history/*_1h.csv에 없는(모델 학습 안 한) 코인도 판정 대기. 사용자 기준에 따라 False.
# 되돌리기: LISTING_MIN_DAYS_VERDICT=0·MODEL_MIN_1H_BARS=30, 또는 backups\20261122_model_guard\ 의 원본으로 교체.
MODEL_KNOWN_ONLY = False
MODEL_MIN_1H_BARS = 169  # 상장 7일 미만은 1h봉이 169개가 안 됨(r168 피처가 169봉부터 나옴)
LISTING_MIN_DAYS_VERDICT = 7
LISTING_CACHE_TTL = 12 * 3600     # 상장일수는 12시간마다 다시 조회
LISTING_RETRY_TTL = 600           # 조회 실패 시 10분 뒤 재시도
_model_known_cache = {'ts': 0.0, 'set': set()}
_listing_cache = {}               # (거래소, 티커) -> (조회시각, 일수 또는 None)
UPBIT_CANDLE_DAY_URL = "https://api.upbit.com/v1/candles/days"


def _model_known_tickers():
    """history 폴더의 '<거래소>_<티커>_1h.csv'에서 학습 대상 티커 집합을 만든다(10분 캐시)."""
    now = time.time()
    if _model_known_cache['set'] and now - _model_known_cache['ts'] < 600:
        return _model_known_cache['set']
    try:
        hdir = getattr(prob_model, 'HISTORY_DIR', None) if prob_model is not None else None
        if not hdir:
            hdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'history')
        known = set()
        for fn in os.listdir(hdir):
            if fn.endswith('_1h.csv') and '_' in fn:
                known.add(fn[:-len('_1h.csv')].split('_', 1)[1].upper())
        if known:
            _model_known_cache['set'], _model_known_cache['ts'] = known, now
    except Exception as e:
        print(f"학습 코인 목록 읽기 실패(가드 건너뜀): {e}")
    return _model_known_cache['set']


def _fetch_listing_days(exchange, ticker):
    """거래소 일봉 개수로 상장 후 일수를 센다. 업비트는 최대 200개만 주므로 200이면 '200일 이상'. 실패하면 None."""
    try:
        if exchange == 'binance':  # [2026-11-23] 바이낸스 탭 — exchangeInfo 상장시각 기준
            _binance_refresh_meta()
            return _binance_listing_days(ticker)
        if exchange == 'upbit':
            resp = requests.get(UPBIT_CANDLE_DAY_URL, params={"market": f"KRW-{ticker}", "count": 200}, timeout=5)
            data = resp.json()
            return len(data) if isinstance(data, list) else None
        df = _fetch_candlestick_raw(ticker, "KRW", "24h", timeout=5, retries=1)
        return len(df) if df is not None else None
    except Exception:
        return None


def listing_days(exchange, ticker):
    key, now = (exchange, ticker), time.time()
    hit = _listing_cache.get(key)
    if hit and now - hit[0] < (LISTING_CACHE_TTL if hit[1] is not None else LISTING_RETRY_TTL):
        return hit[1]
    d = _fetch_listing_days(exchange, ticker)
    if d is None and hit and hit[1] is not None:
        d = hit[1]  # 조회 실패면 예전 값 유지
    _listing_cache[key] = (now, d)
    return d


def _model_guard_apply(results, exchange='bithumb', rejects=None):
    known = _model_known_tickers() if MODEL_KNOWN_ONLY else set()
    model_on = any(r.get('p_up') is not None for r in results)
    for r in results:
        t = str(r.get('ticker', '')).upper()
        try:
            r['listing_days'] = listing_days(exchange, t) if t else None
        except Exception:
            r['listing_days'] = None
        v = r.get('verdict', '')
        vr = r.get('verdict_raw', '')
        if v not in ('LONG', 'SHORT') and vr not in ('LONG', 'SHORT'):
            continue
        ld = r.get('listing_days')
        why = None
        try:
            why = _universe_spike_reason(exchange, r)  # [2026-11-23] 안정 유니버스 이상치 대기
        except Exception:
            why = None
        if why:
            code = 'GUARD_UNIVERSE'
        elif LISTING_MIN_DAYS_VERDICT and ld is not None and ld < LISTING_MIN_DAYS_VERDICT:
            why = f"상장 {ld}일({LISTING_MIN_DAYS_VERDICT}일 미만)"
            code = 'GUARD_LISTING'
        elif model_on and r.get('p_up') is None:
            why = f"상장 7일 미만(1h봉 {MODEL_MIN_1H_BARS}개 미만)"
            code = 'MISSING_DATA'
        elif MODEL_KNOWN_ONLY and known and t not in known:
            why = "학습 안 한 코인"
            code = 'GUARD_MODEL_UNIVERSE'
        if why:
            if rejects is not None:
                rejects.setdefault(r['ticker'], code)
            tag = v or vr
            r['verdict'], r['verdict_raw'] = '', ''
            r['verdict_reason'] = f"{why} 대기({tag}) · {r.get('verdict_reason', '')}"
            r['verdict_reason_raw'] = ''


_apply_prob_filter_unguarded = apply_prob_filter


def _binance_v3_guard(results, feats, rejects=None):
    """[2026-11-25 사용자 요청] 바이낸스 V3 판정 가드(검증 조건과 같게): 상장 2년 미만 · 1h ATR ≥ BINANCE_V3_ATR_MAX(3.0) · 7일 ≥ +50% · 확률 없음 → 판정 대기."""
    for r in results:
        v, vr = r.get('verdict', ''), r.get('verdict_raw', '')
        if v not in ('LONG', 'SHORT') and vr not in ('LONG', 'SHORT'):
            continue
        t = r.get('ticker')
        atr, r7 = feats.get(t, (None, None))
        ld = r.get('listing_days')
        why = None
        if not BINANCE_V3_LONG and 'LONG' in (v, vr):
            why = "바이낸스 V3 롱 끔(1년 검증 통과 0)"
            code = 'LONG_DISABLED'
        elif r.get('p_up') is None:
            why = "V3 모델 확률 없음"
            code = 'MISSING_DATA'
        elif ld is None or ld < 0 or ld < BINANCE_V3_MIN_LISTING_D:
            why = f"상장 {ld}일({BINANCE_V3_MIN_LISTING_D}일 미만)" if (ld is not None and ld >= 0) else "상장일 확인 안 됨"
            code = 'GUARD_LISTING'
        elif atr is None or atr != atr or atr >= BINANCE_V3_ATR_MAX:
            why = f"ATR {atr:.2f}%(≥{BINANCE_V3_ATR_MAX:g})" if (atr is not None and atr == atr) else "ATR 계산 안 됨"
            code = 'GUARD_ATR'
        elif r7 is None or r7 != r7 or r7 >= BINANCE_V3_R7_MAX:
            why = f"7일 {r7:+.0f}%(≥+{BINANCE_V3_R7_MAX:g}%)" if (r7 is not None and r7 == r7) else "7일 등락 계산 안 됨"
            code = 'GUARD_7D_RET'
        if why:
            if rejects is not None:
                rejects.setdefault(t, code)
            tag = v or vr
            r['verdict'], r['verdict_raw'] = '', ''
            r['verdict_reason'] = f"{why} 대기({tag}) · {r.get('verdict_reason', '')}"
            r['verdict_reason_raw'] = ''


def _binance_v3_long_filters(results, features, rejects=None):
    """Apply the USD long entry filters using closed hourly model features."""
    market_returns = [f['r4'] for f in features.values()
                      if f.get('r4') is not None and math.isfinite(f['r4'])]
    market_r4 = sum(market_returns) / len(market_returns) if market_returns else None
    for row in results:
        if 'LONG' not in (row.get('verdict'), row.get('verdict_raw')):
            continue
        ticker = row['ticker']
        f = features.get(ticker, {})
        r24, bb, atr = f.get('r24'), f.get('bb_percent'), f.get('atr_pct')
        reason, code = '', ''
        if not all(value is not None and math.isfinite(value) for value in (r24, bb)):
            reason, code = '24h 등락률 또는 볼린저밴드 위치 없음', 'LONG_ENTRY_FEATURE_MISSING'
        elif r24 < 4.0349 or bb < 85.5631:
            reason, code = '24h +4.0349%·볼린저밴드 위치 85.5631% 기준 미달', 'LONG_STRENGTH_FILTER'
        elif (row.get('regime') or _regime_of('binance')) == '횡보장':
            if market_r4 is None or atr is None or not math.isfinite(atr):
                reason, code = '횡보장 필터의 시장 4h 또는 ATR 없음', 'LONG_ENTRY_FEATURE_MISSING'
            elif market_r4 > 1.5 or r24 > 8 or not 0.8 <= atr <= 2.2:
                reason, code = '횡보장 과열·ATR 기준 미충족', 'LONG_SIDEWAYS_FILTER'
        if reason:
            _long_reject(row, reason)
            if rejects is not None:
                rejects.setdefault(ticker, code)


def apply_prob_filter(results, exchange='bithumb', diagnostics=None):  # noqa: F811 — 판정 범위 가드를 덧붙이는 래퍼
    v3 = exchange == 'binance' and BINANCE_UNIVERSE == 'v3'
    strategy = _v3_strategy() if v3 else None
    rejects = {} if diagnostics is not None else None
    if diagnostics is not None:
        diagnostics["rejects"] = rejects
        if strategy is not None:
            diagnostics.update(zip(("short_cut_applied", "short_entry_rule", "short_cfg_version"), strategy))
    feats = {}
    pmf = {}
    if v3:  # _pmf는 아래에서 지워지므로 미리 ATR·7일 등락(모델 피처와 같은 값)을 챙겨 둠
        for r in results:
            f = r.get('_pmf') or {}
            feats[r.get('ticker')] = (f.get('atr_pct'), f.get('r168'))
            pmf[r.get('ticker')] = dict(f)  # [2026-11-30] 합의 진입식용
    out = _apply_prob_filter_unguarded(results, exchange, diagnostics, strategy)
    try:
        _model_guard_apply(results, exchange, rejects)
    except Exception as e:
        print(f"판정 범위 가드 실패: {e}")
    if v3:
        try:
            _binance_v3_guard(results, feats, rejects)
        except Exception as e:
            print(f"바이낸스 V3 판정 가드 실패: {e}")
        try:
            _v3_entry_rule_apply(results, pmf, strategy[1], rejects)
        except Exception as e:
            print(f"합의 진입식 적용 실패: {e}")
    if exchange == 'bithumb' and CANDLE_INTERVAL == '1h':
        for row in results:
            for verdict_key, reason_key in (('verdict', 'verdict_reason'), ('verdict_raw', 'verdict_reason_raw')):
                side = row.get(verdict_key)
                if side in ('LONG', 'SHORT'):
                    expected = row.get(f'{side.lower()}_net4')
                    if expected is None or not expected > 0:
                        row[verdict_key] = ''
                        row[reason_key] = '4h 예상 순수익 기준 대기'
    before_long = {r['ticker'] for r in results if r.get('verdict') == 'LONG'} if diagnostics is not None else set()
    _long_apply(results, exchange)
    if v3 and BINANCE_LONG_MODEL == 'v3':
        _binance_v3_long_filters(results, pmf, rejects)
    if diagnostics is not None:
        for r in results:
            if r['ticker'] in before_long and r.get('verdict') != 'LONG':
                rejects.setdefault(r['ticker'], 'LONG_GUARD')
    return out


def price_updater(tickers_ref):
    global score_cache
    while running:
        try:
            price_data = Bithumb.get_current_price("ALL")
            updates = {}
            chg24h_updates = {}
            for ticker, info in price_data.items():
                if ticker == "date": continue
                try:
                    if isinstance(info, dict):
                        updates[ticker] = float(info.get('closing_price') or info.get('trade_price') or 0)
                        chg24h_updates[ticker] = float(info.get('fluctate_rate_24H', 0) or 0)
                    else:
                        updates[ticker] = float(info)
                except:
                    updates[ticker] = 0.0
            with data_lock:
                latest_prices.update(updates)
                latest_chg24h.update(chg24h_updates)
            # 바이낸스 USD 체결가 갱신 (거래는 전부 USD 기준)
            try:
                cache = get_all_funding_rates()
                usd_updates = {}
                for ticker in updates:
                    base = ticker.replace("KRW-", "").strip().upper()
                    entry = cache.get(base)
                    if entry and entry.get('mark_price'):
                        usd_updates[ticker] = float(entry['mark_price'])
                with data_lock:
                    latest_prices_usd.update(usd_updates)
            except Exception:
                pass
            record_price_history(updates)
            with score_lock:
                if score_cache:
                    merged = [dict(row, price=latest_prices.get(t, row.get('price', 0))) for t, row in score_cache.items()]
                    merged.sort(key=lambda x: x.get('long_score', 0) + x.get('short_score', 0), reverse=True)
                    price_queue.put(merged)
        except Exception as e:
            print(f"가격 업데이트 실패: {e}")
        time.sleep(PRICE_INTERVAL)

def price_updater_upbit(tickers_ref):
    """price_updater의 업비트 버전. latest_prices_usd(바이낸스 마크가격)는 거래소 무관 공유라
    여기서 또 갱신할 필요 없음 — bithumb 쪽 price_updater가 이미 채워준다."""
    while running:
        try:
            tickers = tickers_ref[0]
            if tickers:
                markets = [f"KRW-{t}" for t in tickers]
                bulk = fetch_upbit_ticker_bulk(markets)
                updates = {}
                for market, row in bulk.items():
                    t = market.replace("KRW-", "")
                    try:
                        updates[t] = float(row.get('trade_price', 0) or 0)
                    except Exception:
                        updates[t] = 0.0
                with data_lock:
                    latest_prices_upbit.update(updates)
                    _latest_upbit_ticker_info.update(bulk)
                record_price_history(updates, exchange='upbit')
                with score_lock:
                    if score_cache_upbit:
                        merged = [dict(row, price=latest_prices_upbit.get(t, row.get('price', 0)))
                                  for t, row in score_cache_upbit.items()]
                        merged.sort(key=lambda x: x.get('long_score', 0) + x.get('short_score', 0), reverse=True)
                        price_queue_upbit.put(merged)
        except Exception as e:
            print(f"업비트 가격 업데이트 실패: {e}")
        time.sleep(PRICE_INTERVAL)

def score_updater(tickers_ref, exchange='bithumb'):
    """exchange='bithumb'(기본)이면 기존과 완전히 동일하게 동작. exchange='upbit'이면
    같은 로직을 process_ticker_upbit/score_cache_upbit/current_min_score_upbit 등
    업비트 전용 상태로 돌린다 — 로직 자체(정렬/캐시 갱신/디스코드 체크 순서)는 100% 동일."""
    global score_cache, score_cache_upbit
    proc_fn = {'bithumb': process_ticker, 'upbit': process_ticker_upbit,
               'binance': process_ticker_binance}.get(exchange, process_ticker)  # [2026-11-23] 바이낸스 탭
    # 첫 실행 전 펀딩레이트 미리 로드 (거래소 무관 공유 캐시라 한쪽만 해도 됨, 중복 호출은 내부에서 캐시로 처리)
    try:
        get_all_funding_rates()
    except:
        pass
    while running:
        tickers = tickers_ref[0]
        if not tickers:
            time.sleep(2)
            continue
        results = []
        _cycle_t0 = time.time()
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            futures = {pool.submit(proc_fn, t): t for t in tickers}
            for future in as_completed(futures):
                if not running: break
                res = future.result()
                if res:
                    results.append(res)
        if results:
            apply_prob_filter(results, exchange)
            results.sort(key=lambda x: x['long_score'] + x['short_score'], reverse=True)
            if exchange == 'bithumb':
                global current_min_score, current_market_regime
                current_min_score = compute_dynamic_min_score(results)
                current_market_regime = _debounce_regime('bithumb', detect_market_regime(results), len(results), len(tickers))  # [2026-11-27 수동] 부분 사이클 가드
                with score_lock:
                    score_cache.clear()
                    for r in results:
                        score_cache[r['ticker']] = r
                data_queue.put(results)
                try:
                    check_discord_alerts(results, current_min_score, exchange='bithumb')
                except Exception as e:
                    print(f"디스코드 알림 체크 실패: {e}")
            elif exchange == 'binance':  # [2026-11-23] 바이낸스 탭
                global current_min_score_binance, current_market_regime_binance
                current_min_score_binance = compute_dynamic_min_score(results)
                current_market_regime_binance = _debounce_regime('binance', detect_market_regime(results), len(results), len(tickers))  # [2026-11-27 수동] 부분 사이클 가드
                with score_lock:
                    score_cache_binance.clear()
                    for r in results:
                        score_cache_binance[r['ticker']] = r
                data_queue_binance.put(results)
                try:
                    check_discord_alerts(results, current_min_score_binance, exchange='binance')
                except Exception as e:
                    print(f"디스코드 알림 체크(바이낸스) 실패: {e}")
            else:
                global current_min_score_upbit, current_market_regime_upbit
                current_min_score_upbit = compute_dynamic_min_score(results)
                current_market_regime_upbit = _debounce_regime('upbit', detect_market_regime(results), len(results), len(tickers))  # [2026-11-27 수동] 부분 사이클 가드
                with score_lock:
                    score_cache_upbit.clear()
                    for r in results:
                        score_cache_upbit[r['ticker']] = r
                data_queue_upbit.put(results)
                try:
                    check_discord_alerts(results, current_min_score_upbit, exchange='upbit')
                except Exception as e:
                    print(f"디스코드 알림 체크(업비트) 실패: {e}")
        if exchange == 'binance':  # [2026-11-25] 바이낸스 탭 300코인 — 사이클 시작 간격 최소 BINANCE_SCORE_MIN_CYCLE_SEC
            time.sleep(max(SCORE_INTERVAL, BINANCE_SCORE_MIN_CYCLE_SEC - (time.time() - _cycle_t0)))
        else:
            time.sleep(SCORE_INTERVAL)

# ============================================================
# [2026-11-23 수동, 사용자 요청] 감시 대상 40개 선정 기준 교체(빗썸·업비트) — "안정 유니버스"
# 예전: 업비트 = 24h 거래대금 상위 40(1분마다 새로), 빗썸 = 시세 API 순서대로 앞 40 → 급등·신규·이슈 코인이 계속 들어와
#       숏이 스퀴즈에 물림(ELSA·PIEVERSE 강제청산).
# 백테스트(reports/universe_backtest3_20261123.md, 바이낸스 1h봉 25/11~26/11, 원화 모델, 숏 $30·3배·48h):
#   24h 거래대금 상위 40(매시 갱신): 청산 20.5% · $+130 · 뒤 6개월 -$427 · 최악월 -$749 · 469코인 거쳐감
#   안정 유니버스(아래 규칙)        : 청산  3.6% · $+340 · 앞/뒤 6개월 +$199/+$141 · 최악월 -$144 · 62코인
#   (60위 유지 빼면 청산 6.3%, 중앙값→합계 6.7%, 상장 1년→180일 7.6%, ATR<3% 추가하면 -$188이라 안 붙임)
# 규칙:
#  1) 후보 = 그 거래소 원화 마켓 전체 중 상장 UNIVERSE_MIN_AGE_D(365)일 이상(일봉 개수로 셈, 확인 안 되면 제외)
#     + 업비트 '유의종목'(market_warning=CAUTION)·빗썸 투자유의(조회되면) 제외
#  2) 순위 = 어제까지 30일 '일별 거래대금 중앙값'(하루 급등으로 안 흔들리게)
#  3) 매일 UNIVERSE_REFRESH_HHMM(09:05)에 1번 갱신. 기존 코인은 UNIVERSE_KEEP_RANK(60)위 안이면 유지, 빈자리만 위에서 채움
#  4) 판정 대기(이상치): 24h 거래대금 > 30일 중앙값×UNIVERSE_SPIKE_X(5) 또는 7일 등락 ±UNIVERSE_MOVE7_PCT(40)% 초과
#  - 갱신 결과는 universe_krw.json(데이터 폴더)에 저장 → 재시작해도 유지. 첫 계산 전엔 저장된 목록 → 없으면 학습 코인(history/) 사용
# 되돌리기: UNIVERSE_MODE = "top24h" (예전 방식) 또는 backups\20261123_universe\trading_server.py
# ============================================================
UNIVERSE_MODE = "stable"          # "stable" = 위 규칙 / "top24h" = 예전 방식
UNIVERSE_MIN_AGE_D = 365
UNIVERSE_KEEP_RANK = 60
UNIVERSE_REFRESH_HHMM = (9, 5)
UNIVERSE_SPIKE_X = 5.0
UNIVERSE_MOVE7_PCT = 40.0
# [2026-11-23 수동, 사용자 요청] 빗썸·업비트 감시 목록은 바이낸스 선물(USDT 무기한)에 없는 코인만.
# 바이낸스에 있는 코인은 바이낸스 탭이 맡는다. 바이낸스 목록을 못 받아오면 갱신을 미루고 이전 목록 유지.
# 되돌리기: False
UNIVERSE_EXCLUDE_BINANCE = True
# [2026-11-24 수동, 사용자 요청] 바이낸스 제외 보강 — 바이낸스는 PEPE·SHIB·BONK·XEC 등을 '1000PEPE'처럼 배수 붙여 상장해서
# 이름이 안 맞아 빗썸·업비트 목록에 남았음 → 앞 숫자(1000/1000000/1M) 뗀 이름도 제외. 스테이블코인(USDT·USD1 등)도 원화 목록에서 제외.
# 되돌리기: UNIVERSE_EXCLUDE_STABLE = False / backups\20261124_universe_fix\trading_server.py
UNIVERSE_EXCLUDE_STABLE = True
UNIVERSE_STABLES = {"USDT", "USDC", "USD1", "USDE", "USDS", "FDUSD", "TUSD", "DAI", "PYUSD", "RLUSD", "USDP", "BUSD"}
UNIVERSE_EX_VER = 2   # 저장된 목록이 이 버전보다 낮으면 바로 다시 계산
UNIVERSE_FILE = os.path.join(SCRIPT_DIR, "universe_krw.json")
UPBIT_MARKET_ALL_DETAIL_URL = "https://api.upbit.com/v1/market/all?isDetails=true"
BITHUMB_MARKET_ALL_DETAIL_URL = "https://api.bithumb.com/v1/market/all?isDetails=true"
_universe = {}                    # exchange -> {'date','members','med30','close7','built'}
_universe_lock = threading.Lock()


def _universe_load():
    try:
        with open(UNIVERSE_FILE, 'r', encoding='utf-8') as f:
            d = json.load(f)
        if isinstance(d, dict):
            with _universe_lock:
                _universe.update({k: v for k, v in d.items() if isinstance(v, dict) and v.get('members')})
    except Exception:
        pass


def _universe_save():
    try:
        with _universe_lock:
            d = dict(_universe)
        tmp = UNIVERSE_FILE + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(d, f, ensure_ascii=False)
        os.replace(tmp, UNIVERSE_FILE)
    except Exception as e:
        print(f"유니버스 저장 실패: {e}")


def _universe_stats_upbit(ticker):
    """업비트 일봉 → (상장일수, 어제까지 30일 거래대금 중앙값(원), 7일 전 종가). 실패면 None."""
    try:
        r = requests.get(UPBIT_CANDLE_DAY_URL, params={"market": f"KRW-{ticker}", "count": 200}, timeout=10)
        d = r.json()
        if not isinstance(d, list) or len(d) < 2:
            return None
        age = len(d)
        if age >= 200 and UNIVERSE_MIN_AGE_D > 200:
            time.sleep(0.15)
            r2 = requests.get(UPBIT_CANDLE_DAY_URL, params={"market": f"KRW-{ticker}", "count": 200,
                                                           "to": d[-1]['candle_date_time_utc'] + "Z"}, timeout=10)
            d2 = r2.json()
            if not isinstance(d2, list):
                return None
            age += len(d2)
        done = d[1:31]  # d[0] = 오늘(진행 중) 봉
        vals = [float(x.get('candle_acc_trade_price') or 0) for x in done]
        if len(vals) < 20:
            return None
        close7 = float(d[7]['trade_price']) if len(d) > 7 else None
        return age, float(np.median(vals)), close7
    except Exception:
        return None


BITHUMB_V1_WEEKS_URL = "https://api.bithumb.com/v1/candles/weeks"


def _bithumb_age_weeks(ticker):
    """빗썸 v1 주봉 개수×7 = 대략 상장 일수(최대 1400일). 실패하면 0."""
    try:
        time.sleep(0.1)
        d = requests.get(BITHUMB_V1_WEEKS_URL, params={"market": f"KRW-{ticker}", "count": 200}, timeout=10).json()
        if isinstance(d, list):
            return len(d) * 7
    except Exception:
        pass
    return 0


def _universe_stats_bithumb(ticker):
    """빗썸 24h봉 → (상장일수, 어제까지 30일 거래대금 중앙값(원, 종가×거래량 근사), 7일 전 종가)."""
    try:
        df = _fetch_candlestick_raw(ticker, "KRW", "24h", timeout=10, retries=1)
        if df is None or len(df) < 22:
            return None
        done = df.iloc[:-1]  # 마지막 = 오늘(진행 중) 봉
        v = (done['close'] * done['volume']).iloc[-30:]
        close7 = float(df['close'].iloc[-8]) if len(df) > 8 else None
        age = len(df)
        if age >= 200 and UNIVERSE_MIN_AGE_D > 200:
            # [2026-11-23] 빗썸 public 캔들은 최근 200개까지만 줘서 상장일이 전부 200일로 잡혔음(빗썸 0개 원인)
            # → v1 주봉(최대 200주)으로 상장 기간을 센다. 실패하면 200 그대로(= 1년 컷에서 빠짐)
            age = max(age, _bithumb_age_weeks(ticker))
        return age, float(v.median()), close7
    except Exception:
        return None


def _universe_warned(exchange):
    """유의종목 집합. 조회 실패하면 빈 집합(걸러내지 않음)."""
    url = UPBIT_MARKET_ALL_DETAIL_URL if exchange == 'upbit' else BITHUMB_MARKET_ALL_DETAIL_URL
    try:
        d = requests.get(url, timeout=10).json()
        out = set()
        for m in d if isinstance(d, list) else []:
            mk = str(m.get('market', ''))
            if not mk.startswith('KRW-'):
                continue
            ev = m.get('market_event') or {}
            caution = ev.get('caution') if isinstance(ev.get('caution'), dict) else {}
            if str(m.get('market_warning', 'NONE')).upper() not in ('NONE', '') or ev.get('warning') or any(caution.values()):
                out.add(mk[4:])
        return out
    except Exception:
        return set()


def _universe_binance_set():
    """바이낸스 선물 코인 집합(제외용). 못 받아오면 None."""
    if not UNIVERSE_EXCLUDE_BINANCE:
        return set()
    try:
        _binance_refresh_meta()
    except Exception:
        pass
    ob = _binance_meta.get('onboard') or {}
    if not ob:
        return None
    out = set()
    for c in ob:
        c = str(c).upper()
        out.add(c)
        base = re.sub(r'^(1000000|10000|1000|1M)', '', c)  # 1000PEPE → PEPE, 1MBABYDOGE → BABYDOGE
        if base and base != c:
            out.add(base)
    if UNIVERSE_EXCLUDE_STABLE:
        out |= UNIVERSE_STABLES
    return out


def _universe_all_tickers(exchange):
    if exchange == 'upbit':
        r = requests.get(UPBIT_MARKET_ALL_URL, timeout=10)
        return [m['market'][4:] for m in r.json() if str(m.get('market', '')).startswith('KRW-')]
    data = Bithumb.get_current_price("ALL")
    return [k for k in data.keys() if k != 'date']


def build_stable_universe(exchange):
    """매일 1번. 전체 원화 코인을 훑어 안정 유니버스 40개를 정한다(업비트 약 1~2분, 빗썸 약 1~3분)."""
    t0 = time.time()
    bn = _universe_binance_set()
    if bn is None:
        print(f"[유니버스] {exchange} 바이낸스 선물 목록 조회 실패 — 이전 목록 유지")
        return None
    tickers = [t for t in _universe_all_tickers(exchange) if str(t).upper() not in bn]
    warned = _universe_warned(exchange)
    stats = {}
    fn = _universe_stats_upbit if exchange == 'upbit' else _universe_stats_bithumb
    for t in tickers:
        if not running:
            return None
        s = fn(t)
        if s is None:
            time.sleep(1.0)
            s = fn(t)  # 한 번 재시도(429 등)
        if s:
            stats[t] = s
        time.sleep(0.15)
    if len(stats) < min(TOP_COIN_COUNT, max(1, len(tickers) // 2)):  # 바이낸스 제외로 후보가 40개 안팎일 수 있어 절반 기준
        print(f"[유니버스] {exchange} 조회 부족({len(stats)}/{len(tickers)}) — 이전 목록 유지")
        return None
    elig = {t: s for t, s in stats.items() if s[0] >= UNIVERSE_MIN_AGE_D and t not in warned and s[1] > 0}
    if len(elig) < 10:  # [2026-11-23] 후보가 거의 없으면(조회·필터 이상 의심) 저장하지 않고 이전 목록 유지
        n_age = sum(1 for x in stats.values() if x[0] >= UNIVERSE_MIN_AGE_D)
        n_warn = sum(1 for t in stats if t in warned)
        ages = sorted((x[0] for x in stats.values()), reverse=True)[:5]
        print(f"[유니버스] {exchange} 후보 {len(elig)}개뿐 — 저장 안 함, 이전 목록 유지 "
              f"(조회 {len(stats)}/{len(tickers)}, 상장{UNIVERSE_MIN_AGE_D}일↑ {n_age}, 유의 {n_warn}, 최장 일봉수 {ages})")
        return None
    ranked = sorted(elig, key=lambda t: elig[t][1], reverse=True)
    rank = {t: i + 1 for i, t in enumerate(ranked)}
    with _universe_lock:
        prev = list((_universe.get(exchange) or {}).get('members') or [])
    keep = [t for t in prev if rank.get(t, 10 ** 9) <= UNIVERSE_KEEP_RANK]
    members = list(keep)
    for t in ranked:
        if len(members) >= TOP_COIN_COUNT:
            break
        if t not in members:
            members.append(t)
    members.sort(key=lambda t: rank[t])
    info = {'date': datetime.now().strftime('%Y-%m-%d'), 'built': datetime.now().strftime('%Y-%m-%d %H:%M'),
            'ex_bn': bool(UNIVERSE_EXCLUDE_BINANCE), 'ex_ver': UNIVERSE_EX_VER,
            'members': members, 'med30': {t: elig[t][1] for t in members},
            'close7': {t: elig[t][2] for t in members if elig[t][2]}}
    added = [t for t in members if t not in prev]
    dropped = [t for t in prev if t not in members]
    with _universe_lock:
        _universe[exchange] = info
    _universe_save()
    print(f"[유니버스] {exchange} {len(members)}개 갱신 ({time.time() - t0:.0f}s, 후보 {len(elig)}/{len(tickers)}, 유의 {len(warned)}"
          f"{', 바이낸스 제외 ' + str(len(bn)) if bn else ''}) "
          f"+{','.join(added) or '-'} / -{','.join(dropped) or '-'}")
    return members


def _universe_fallback(exchange):
    """첫 계산 전: 저장된 목록 → 없으면 학습 코인(history/) 중 그 거래소에 있는 것."""
    with _universe_lock:
        u = _universe.get(exchange)
    bn = _universe_binance_set() or set()
    if u and u.get('members'):
        lst = [t for t in u['members'] if str(t).upper() not in bn]
        if lst:
            return lst
    try:
        known = {str(t).upper() for t in _model_known_tickers()}
        allt = set(_universe_all_tickers(exchange))
        lst = [t for t in known if t in allt and t not in bn]
        if lst:
            return lst[:TOP_COIN_COUNT]
    except Exception:
        pass
    return ["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA", "TRX", "AVAX", "LINK", "BNB"]


def _universe_due(exchange):
    with _universe_lock:
        u = _universe.get(exchange) or {}
    now = datetime.now()
    today = now.strftime('%Y-%m-%d')
    if UNIVERSE_EXCLUDE_BINANCE and u.get('members') and not u.get('ex_bn'):
        return True  # [2026-11-23] 바이낸스 제외 적용 전 목록이면 바로 다시 계산
    if UNIVERSE_EXCLUDE_BINANCE and u.get('members') and int(u.get('ex_ver') or 1) < UNIVERSE_EX_VER:
        return True  # [2026-11-24] 1000배수·스테이블 제외 보강 전 목록이면 바로 다시 계산
    if u.get('date') == today:
        return False
    if not u.get('members'):
        return True  # 목록이 아예 없으면 바로
    return (now.hour, now.minute) >= UNIVERSE_REFRESH_HHMM or u.get('date', '') < (now - timedelta(days=1)).strftime('%Y-%m-%d')


def universe_updater(tickers_ref, exchange):
    while running:
        try:
            if _universe_due(exchange):
                m = build_stable_universe(exchange)
                if m:
                    tickers_ref[0] = m
                else:
                    time.sleep(1800)  # [2026-11-23] 실패하면 30분 뒤 다시(매분 전체 재조회 방지)
        except Exception as e:
            print(f"[유니버스] {exchange} 갱신 실패: {e}")
            time.sleep(600)
        time.sleep(60)


def _universe_spike_reason(exchange, r):
    """이상치면 사유 문자열, 아니면 None. 유니버스 정보 없으면 None."""
    if UNIVERSE_MODE != "stable" or exchange not in ('upbit', 'bithumb'):
        return None
    t = str(r.get('ticker', '')).upper()
    with _universe_lock:
        u = _universe.get(exchange) or {}
    med = (u.get('med30') or {}).get(t)
    c7 = (u.get('close7') or {}).get(t)
    try:
        acc = float(r.get('vol_24h_m') or 0) * 1_000_000
        if med and med > 0 and acc > med * UNIVERSE_SPIKE_X:
            return f"이상치(24h 거래대금 30일 중앙값의 {acc / med:.1f}배)"
        px = float(r.get('price') or 0)
        if c7 and c7 > 0 and px > 0 and abs(px / c7 - 1) * 100 > UNIVERSE_MOVE7_PCT:
            return f"이상치(7일 {(px / c7 - 1) * 100:+.0f}%)"
    except Exception:
        return None
    return None


def ticker_updater(tickers_ref):
    while running:
        try:
            price_data = Bithumb.get_current_price("ALL")
            tickers = [k for k in list(price_data.keys()) if k != "date"][:TOP_COIN_COUNT]
            tickers_ref[0] = tickers
        except:
            if not tickers_ref[0]:
                tickers_ref[0] = ["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA", "TRX", "AVAX", "LINK", "BNB"]
        time.sleep(60)

def ticker_updater_upbit(tickers_ref):
    while running:
        try:
            tickers = get_upbit_tickers(limit=TOP_COIN_COUNT)
            if tickers:
                tickers_ref[0] = tickers
        except Exception as e:
            print(f"업비트 티커 목록 갱신 실패: {e}")
            if not tickers_ref[0]:
                tickers_ref[0] = ["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA", "TRX", "AVAX", "LINK", "BNB"]
        time.sleep(60)

# ============================================================
# 서버 <-> 주문용(GUI) CSV 인터페이스
#   server_market.csv        : 빗썸 코인별 최신 지표/점수 스냅샷 (서버가 2초마다 원자적 갱신)
#   server_market_upbit.csv  : 업비트 버전 (동일 포맷)
#   server_account.csv  : 잔고/포지션/실시간 손익 스냅샷 (서버가 1초마다 갱신, 거래소 무관 공유 — 포지션은 바이낸스 USD 기준)
#   server_cmds/        : 주문용이 명령 파일(cmd_*.csv)을 떨어뜨리는 폴더
#   server_results.csv  : 명령 처리 결과 (cmd_id, status, message) 누적
# 계좌(잔고/포지션/강제청산)는 전부 서버가 관리한다. 주문용은 명령만 보낸다.
# ============================================================
MARKET_SNAPSHOT = os.path.join(SCRIPT_DIR, "server_market.csv")
MARKET_SNAPSHOT_UPBIT = os.path.join(SCRIPT_DIR, "server_market_upbit.csv")
MARKET_SNAPSHOT_BINANCE = os.path.join(SCRIPT_DIR, "server_market_binance.csv")  # [2026-11-23] 바이낸스 탭

# ============================================================
# [2026-11-23 사용자 요청] 바이낸스 USDT 무기한 선물 탭 (세 번째 거래소)
#  - 대상 코인(BINANCE_UNIVERSE='krw'): 원화 거래소 코인(history/ 폴더 = 빗썸·업비트 감시 코인) 중 바이낸스 선물 있는 것
#    2차 백테스트(reports/binance_backtest2_20261123.md, 25/11~26/11, 바이낸스 1h봉, $30·3배·48h·숏):
#      원화 거래소 코인 · 원화 학습 모델: 239건 승률 72% 건당 +5.4% 청산 5.9% +$564, 앞/뒤 6개월 +$294/+$269 ← 채택
#      24h 거래대금 상위 40 · 원화 모델: 청산 21.2% -$609 / 바이낸스 학습 모델: 청산 28.4% +$1,571(최악월 -$692)
#      상장 1년↑ 30일 거래대금 상위 40 · 바이낸스 모델: 청산 23.1% +$953 → 청산 6% 기준 못 넘어서 안 씀
#  - 캔들·현재가·24h 거래대금: 바이낸스 선물 공개 API(키 필요 없음). 점수·판정 함수는 빗썸/업비트와 같은 것을 그대로 씀
#  - 확률모델: BINANCE_PROB_PROFILE='krw'(원화 학습 모델 — 위 검증에서 바이낸스 학습 모델은 청산이 많아 탈락).
#    'binance'로 바꾸면 models/prob_model_binance.pkl(python prob_model.py binance 로 학습) 사용
#  - 결과: server_market_binance.csv (빗썸/업비트와 같은 컬럼). 모의 포지션은 원래도 바이낸스 USD가로 체결·정산
#  - 끄려면 BINANCE_ENABLED = False
# ============================================================
BINANCE_ENABLED = True
BINANCE_FAPI = "https://fapi.binance.com"
# [2026-11-25 사용자 요청] 바이낸스 탭 개편(V3) — 'krw'(원화 코인 28개 + 원화 모델) → 'v3'(바이낸스 전체 필터 후 1-300위 + 바이낸스 V3 모델)
#  검증: reports/binance_backtest11~13_20261125.md (25/11~26/11 1년 워크포워드, 숏 $30·3배·48h)
#   V3(코인+BTC 특성, 바이낸스 학습) · 필터 후 1-300위 · 상장 2년↑ · ATR<2.5: 327건 승률 78% +$1,063, 앞/뒤 6개월 +$477/+$586,
#   청산 5.5%(앞 4.7% / 뒤 5.9%), 마이너스 달 0/13, 최대 낙폭 -$114
#   (예전 원화 모델: 원화 코인 28개 $+347 / 필터 후 81-200위 $+2,354 낙폭 -$898 · 최상위 1-80위는 손해)
#  - 대상: 매일 09시 필터(밈·스테이블·배수 제외, 상장 1년↑, 30일 내 하루 ±30% 이력 없음, 1h ATR(24h 평균)<3, 7일<+50%)
#          후 24h 거래대금 상위 BINANCE_TOP_N(300). 시장 4h 평균(숏 반등 대기)은 그중 상위 200(REF) 기준
#  - 판정 가드(바이낸스 탭만): 상장 BINANCE_V3_MIN_LISTING_D(730)일 미만 · 1h ATR ≥ BINANCE_V3_ATR_MAX(2.5) · 7일 ≥ +50% 면 판정 대기
#  - 되돌리기: BINANCE_UNIVERSE = "krw", BINANCE_TOP_N = 40, BINANCE_PROB_PROFILE = "krw" (또는 backups\20261125_v3_binance\)
BINANCE_UNIVERSE = "v3"          # 'v3' = 위 필터 후 상위 N / 'krw' = 원화 거래소 코인 중 바이낸스 선물 있는 것 / '30d'·'24h' = 거래대금 상위
BINANCE_TOP_N = 300               # 'v3'·'30d'·'24h' 일 때 개수
BINANCE_MIN_AGE_D = 0           # 상장 후 최소 일수(판정 7일 컷은 따로 있음)
BINANCE_UNIVERSE_SEC = 600          # 대상 코인 목록 갱신 주기
BINANCE_PROB_PROFILE = "binance_v3"
BINANCE_V3_REF_N = 200            # 시장 4h 평균 기준 묶음(학습 REF와 같은 정의)
BINANCE_V3_AGE_D = 365            # 대상 필터: 상장 1년↑
BINANCE_V3_SHOCK_PCT = 30.0       # 대상 필터: 30일 내 하루 ±30% 이력 제외
BINANCE_V3_UNI_ATR_MAX = 3.0      # 대상 필터: 1h ATR(24h 평균) < 3
BINANCE_V3_UNI_R7_MAX = 50.0      # 대상 필터: 7일 < +50%
BINANCE_V3_MIN_LISTING_D = 600    # 판정 가드: 상장 600일↑ — [2026-11-26 22시 수동, 사용자 요청] 730→600 (1년 백테스트 ATR<3·exp4<-0.3 숏: 600일 1,014건 청산 64(6.3%) +$1,392 앞/뒤 +$602/+$790 / 730일 832건 51(6.1%) +$1,076)
BINANCE_V3_ATR_MAX = 3.0          # 판정 가드: 1h ATR < 3 — [2026-11-26 수동, 사용자 요청] 2.5→3.0 (1년 백테스트 2년↑·ATR<3·exp4<-0.3: 832건 청산 6.1% +$1,076 / 현행 327건 5.5% +$837)
BINANCE_V3_SHORT_EXP4_MAX = -0.3  # [2026-11-26 수동, 사용자 요청] 바이낸스 V3 탭 모델 숏 4h예상 컷(다른 탭은 V2_SHORT_EXP4_MAX -0.5 그대로)
BINANCE_V3_R7_MAX = 50.0          # 판정 가드: 7일 < +50%
# [2026-11-30 17시 수동, 사용자 요청] Claude·GPT 6시간 합의 전략(simulation_review.py → strategies/binance_v3_short.json)을
#   바이낸스 V3 숏 판정에 적용 — 18:00 회차 합의부터. cut = 모델 숏 exp4 상한(위 BINANCE_V3_SHORT_EXP4_MAX는 시뮬 기준값·폴백으로 그대로 둠),
#   entry_rule = 숏 진입식(strategy_rules.py, 'True'면 조건 없음). 파일의 server_profile이 이 서버 가드(상장일·ATR·기준 cut)와 다르거나,
#   회차가 BINANCE_V3_STRATEGY_FROM_RUN 이전이거나, 값이 이상하면 BINANCE_V3_SHORT_EXP4_MAX 사용. 파일이 바뀌면 재시작 없이 다음 채점부터 반영.
#   되돌리기: BINANCE_V3_STRATEGY_ON = False 또는 backups\20261130_v3_strategy\trading_server.py
BINANCE_V3_STRATEGY_ON = True
BINANCE_V3_STRATEGY_FILE = os.path.join(_fallback_dir, "strategies", "binance_v3_short.json")
BINANCE_V3_STRATEGY_FROM_RUN = "2026-11-30T18:00+09:00"
BINANCE_V3_STRATEGY_CUTS = (-0.5, -0.45, -0.4, -0.35, -0.3, -0.2)   # simulation_review.py COMPARISON_CUTS와 같게
_v3_strat_cache = {'mt': None, 'val': None}


def _v3_strategy():
    """[2026-11-30] 바이낸스 V3 숏에 쓸 (cut, 진입식, 출처). 합의 파일이 유효하지 않으면 서버 기본값."""
    base = (BINANCE_V3_SHORT_EXP4_MAX, 'True', '서버 기본')
    if not BINANCE_V3_STRATEGY_ON:
        return base
    try:
        mt = os.path.getmtime(BINANCE_V3_STRATEGY_FILE)
    except OSError:
        return base
    if _v3_strat_cache['mt'] == mt and _v3_strat_cache['val'] is not None:
        return _v3_strat_cache['val']
    val, why = base, None
    try:
        with open(BINANCE_V3_STRATEGY_FILE, 'r', encoding='utf-8') as f:
            st = json.load(f)
        run = str(st.get('source_run') or '')
        prof = st.get('server_profile') or {}
        want = {'min_listing_days': BINANCE_V3_MIN_LISTING_D, 'atr_max': BINANCE_V3_ATR_MAX,
                'baseline_cut': BINANCE_V3_SHORT_EXP4_MAX}
        cut = st.get('cut')
        rule = st.get('entry_rule') or 'True'
        if run < BINANCE_V3_STRATEGY_FROM_RUN:
            why = f"회차 {run or '없음'} < 적용 시작 {BINANCE_V3_STRATEGY_FROM_RUN}"
        elif prof != want:
            why = f"server_profile {prof} ≠ 서버 {want}"
        elif type(cut) not in (int, float) or not any(abs(cut - c) < 1e-9 for c in BINANCE_V3_STRATEGY_CUTS + (BINANCE_V3_SHORT_EXP4_MAX,)):
            why = f"cut {cut!r} 후보 밖"
        else:
            if rule != 'True':
                import strategy_rules
                from pathlib import Path
                rule = strategy_rules.read_rule(Path(_fallback_dir, strategy_rules.RULE_PATH), rule)
            val = (float(cut), rule, f"합의 {run}")
    except Exception as e:
        why = f"읽기 실패: {e}"
    if why:
        print(f"[합의 전략] 미적용({why}) → 서버 기본 cut {BINANCE_V3_SHORT_EXP4_MAX:+.2f}")
    elif val != _v3_strat_cache['val']:
        print(f"[합의 전략] 바이낸스 V3 숏 적용: cut {val[0]:+.2f} · 진입식 {val[1]} ({val[2]})")
    _v3_strat_cache.update(mt=mt, val=val)
    return val


def _v3_entry_rule_apply(results, pmf, rule, rejects=None):
    """[2026-11-30] 합의 진입식(entry_rule)이 'True'가 아니면 바이낸스 V3 숏 판정에 적용 — 백테스트(binance_backtest14 events)와 같은 변수.
    값이 하나라도 없으면 보수적으로 대기."""
    for r in results:
        r['entry_rule_text'] = None
        r['entry_rule_eval'] = None
        r['mkt_r24_used'] = None
    if rule == 'True':
        return
    import strategy_rules
    ref = _binance_v3.get('ref') or set()
    fs = [f for t, f in pmf.items() if f and t in ref] or [f for f in pmf.values() if f]

    def _mean(k):
        v = [f[k] for f in fs if f.get(k) is not None and f.get(k) == f.get(k)]
        return sum(v) / len(v) if v else None
    mkt_r4, mkt_r24 = _mean('r4'), _mean('r24')
    for r in results:
        if 'SHORT' not in (r.get('verdict'), r.get('verdict_raw')):
            continue
        r['entry_rule_text'] = rule
        r['mkt_r24_used'] = mkt_r24 if isinstance(mkt_r24, (int, float)) and mkt_r24 == mkt_r24 else None
        f = pmf.get(r.get('ticker')) or {}
        x = {'rsi': r.get('rsi'), 'atr_pct': f.get('atr_pct'), 'r24': f.get('r24'), 'r168': f.get('r168'),
             'mkt_r4': mkt_r4, 'mkt_r24': mkt_r24, 'p_up': r.get('p_up'), 'exp4': r.get('exp4'),
             'age_d': r.get('listing_days')}
        try:
            x = {k: float(v) for k, v in x.items()}
            if any(v != v for v in x.values()):
                raise ValueError('NaN')
            ok = bool(strategy_rules.evaluate_rule(rule, x))
            r['entry_rule_eval'] = ok
            why = f"합의 진입식 미충족({rule})"
        except Exception:
            ok, why = False, "합의 진입식 값 없음"
        if not ok:
            if rejects is not None:
                rejects.setdefault(r['ticker'], 'SHORT_ENTRY_RULE')
            r['verdict'], r['verdict_raw'] = '', ''
            r['verdict_reason'] = f"{why} 대기(SHORT) · {r.get('verdict_reason', '')}"
            r['verdict_reason_raw'] = ''
# [2026-11-26 사용자 요청] 숏은 백테스트와 같게 — 확률모델 피처를 '닫힌 1h봉'으로(백테스트는 봉 마감값), 숏 손절 차단 기준가도 닫힌 봉 종가,
#   RSI≥50 규칙(V2_SHORT_RSI_MIN)은 바이낸스 V3 탭엔 안 씀(백테스트에 없음 — 1년 V3 숏 판정의 99.5%가 이미 RSI≥50이라 결과 같음)
BINANCE_V3_CLOSED_BAR = True
# [2026-11-26] 바이낸스 V3 롱 판정: 1년 검증(reports/binance_backtest14_20261125.md) 상한 근사에서도 -$68(앞 -$168 / 뒤 +$100) → 끔(판정 대기)
#   True로 바꾸면 다시 냄(가드는 똑같이 적용)
BINANCE_V3_LONG = True  # [2026-11-26 19시 수동, 사용자 요청] 다시 켬(되돌리기: False 또는 backups\20261126\trading_server.py) / [이전 17시] 다시 끔 — 1년 백테스트에서 모델 롱 240조합(컷·보유 4~48h·수익컷·시장/BTC 필터)·캔들 눌림목 롱 40조합 모두 통과 0, 비용 전 가격수익 건당 -0.8~+0.5%
# [2026-11-26 19시 수동, 사용자 요청] 바이낸스 탭 롱 판정에 쓸 모델: 'krw' = 원화 모델(업비트 42종목 2년 학습, holdout IC p_up 0.136·exp4 0.219)
#   'v3' = 바이낸스 V3 모델(IC 0.057/0.056 — exp4가 0 근처로 쪼그라들어 오늘 00~19시 exp4>0.2가 0.02%뿐). 숏은 항상 V3.
#   주의: 원화 모델 바이낸스 롱은 백테스트 안 함. 되돌리기: 'v3' 또는 backups\20261126\trading_server.py_1958
BINANCE_LONG_MODEL = os.getenv('BINANCE_LONG_MODEL', 'v3').lower()
if BINANCE_LONG_MODEL not in ('krw', 'v3'):
    raise ValueError('BINANCE_LONG_MODEL must be krw or v3')
BINANCE_V3_STABLES = {"USDT", "USDC", "FDUSD", "TUSD", "BUSD", "USD1", "USDP", "DAI", "USDE", "RLUSD", "PYUSD", "XUSD", "EUR", "BFUSD"}
BINANCE_SCORE_MIN_CYCLE_SEC = 180  # 바이낸스 탭 채점 주기 최소 간격(300코인 × 캔들 요청 — API 한도 보호)
BINANCE_OI_TTL = 1800             # 바이낸스 탭 OI·롱숏비 캐시(초) — 심볼별 요청이라 300코인이면 한도(5분 1000회) 넘음
BINANCE_UNIVERSE_FILE = os.path.join(SCRIPT_DIR, "universe_binance.json")

data_queue_binance = _NullQueue()
price_queue_binance = _NullQueue()
latest_prices_binance = {}
_latest_binance_ticker_info = {}    # 코인 -> {'quoteVolume','priceChangePercent','lastPrice'}
score_cache_binance = {}
price_history_binance = defaultdict(lambda: deque(maxlen=PRICE_HISTORY_MAXLEN))
current_min_score_binance = MIN_SCORE
current_market_regime_binance = 'normal'
_last_score_time_binance = [""]
_binance_meta = {'ts': 0.0, 'onboard': {}, 'symbol': {}, 'subtype': {}}   # 코인 -> 상장시각(ms) / 심볼 / [2026-11-25] 분류(밈 등)
_binance_v3 = {'day': None, 'list': [], 'ref': set(), 'built': '', 'running': False}   # [2026-11-25] V3 대상 목록
_binance_vol30 = {'ts': 0.0, 'val': {}}
_regime_streak.setdefault('binance', {'candidate': None, 'since': 0.0})
_discord_alerted.setdefault('binance', set())
_discord_verdict_alerted.setdefault('binance', set())


def _ex_label(exchange):
    return {"bithumb": "빗썸", "upbit": "업비트", "binance": "바이낸스"}.get(exchange, exchange)


def _binance_get(path, params=None, timeout=10, retries=2):
    for attempt in range(retries + 1):
        try:
            r = requests.get(BINANCE_FAPI + path, params=params, timeout=timeout)
            if r.status_code in (418, 429):
                time.sleep(int(r.headers.get("Retry-After", "5") or 5))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == retries:
                print(f"[바이낸스] {path} 조회 실패: {e}")
                return None
            time.sleep(0.5)
    return None


def _binance_symbol(ticker):
    t = str(ticker).upper()
    return _binance_meta['symbol'].get(t) or f"{t}USDT"


def _binance_refresh_meta(force=False):
    if not force and _binance_meta['onboard'] and time.time() - _binance_meta['ts'] < 3600:
        return
    info = _binance_get("/fapi/v1/exchangeInfo")
    if not info:
        return
    onboard, symbol, subtype = {}, {}, {}
    for s in info.get("symbols", []):
        if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT" and s.get("status") == "TRADING":
            coin = str(s.get("baseAsset", "")).upper()
            if coin:
                onboard[coin] = int(s.get("onboardDate") or 0)
                symbol[coin] = s.get("symbol")
                subtype[coin] = [str(x) for x in (s.get("underlyingSubType") or [])]
    if onboard:
        _binance_meta.update({'ts': time.time(), 'onboard': onboard, 'symbol': symbol, 'subtype': subtype})


def _binance_listing_days(ticker):
    ob = _binance_meta['onboard'].get(str(ticker).upper())
    if not ob:
        return None
    return int((time.time() * 1000 - ob) / 86400000)


def _fetch_binance_klines(ticker, interval, limit=210, timeout=10, retries=2):
    data = _binance_get("/fapi/v1/klines", {"symbol": _binance_symbol(ticker), "interval": interval, "limit": limit},
                        timeout=timeout, retries=retries)
    if not isinstance(data, list) or not data:
        return None
    try:
        df = pd.DataFrame([k[:6] for k in data], columns=["t", "open", "high", "low", "close", "volume"])
        df["t"] = pd.to_datetime(df["t"].astype('int64'), unit="ms") + pd.Timedelta(hours=9)   # KST naive (빗썸/업비트와 같은 형식)
        return df.set_index("t")[["open", "high", "low", "close", "volume"]].astype(float)
    except Exception as e:
        print(f"[바이낸스:{ticker}] 캔들 변환 실패: {e}")
        return None


def fetch_candlestick_binance(ticker, chart_intervals=None, timeout=10, retries=2):
    """빗썸 fetch_candlestick / 업비트 fetch_candlestick_upbit 와 같은 형식(open/high/low/close/volume, KST index)."""
    interval = chart_intervals or CANDLE_INTERVAL
    if interval == "10m":
        df = _fetch_binance_klines(ticker, "5m", limit=420, timeout=timeout, retries=retries)
        if df is None or len(df) < 2:
            return df
        return df.resample("10min").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                         "volume": "sum"}).dropna(how="any")
    native = {"30m": "30m", "1h": "1h", "2h": "2h", "6h": "6h", "12h": "12h", "4h": "4h", "1d": "1d", "24h": "1d"}
    return _fetch_binance_klines(ticker, native.get(interval, "1h"), timeout=timeout, retries=retries)


def _binance_update_vol30(cands):
    """30일 거래대금(USDT) — 일봉 30개 합. 후보 코인만, 1시간마다."""
    if time.time() - _binance_vol30['ts'] < 3600 and _binance_vol30['val']:
        return
    val = {}
    for c in cands:
        d = _binance_get("/fapi/v1/klines", {"symbol": _binance_symbol(c), "interval": "1d", "limit": 30}, retries=1)
        if isinstance(d, list) and d:
            try:
                val[c] = sum(float(k[7]) for k in d)
            except Exception:
                pass
        time.sleep(0.05)
    if val:
        _binance_vol30.update({'ts': time.time(), 'val': val})


def _krw_universe():
    """원화 거래소 코인: history/ 폴더(빗썸·업비트 감시 코인 1시간봉) → 없으면(태블릿 등) 지금 빗썸·업비트 목록."""
    try:
        known = set(_model_known_tickers())
    except Exception:
        known = set()
    if not known:
        with score_lock:
            known = set(score_cache) | set(score_cache_upbit)
    return {str(t).upper() for t in known}


def _bn_v3_now_day():
    """KST 지금 시각과 '09시 기준 날짜'(09:00~다음날 09:00 → 그날)."""
    now_kst = pd.Timestamp(time.time(), unit='s') + pd.Timedelta(hours=9)
    return now_kst, (now_kst - pd.Timedelta(hours=9)).normalize()


def _bn_v3_is_multiplier(c):
    c = str(c)
    return c[:1].isdigit() and any(c.startswith(p) for p in ("1000000", "10000", "1000", "100", "1M"))


def _bn_v3_coin_stats(coin, day):
    """그날 08시 1h봉(09시 마감)까지로 24h 거래대금(USDT)·ATR(24h 평균)·7일 등락·30일 급변 이력 계산.
    prob_model.v3_ref_members / binance_backtest4.daily_metrics 와 같은 정의. 실패하면 None."""
    d = _binance_get("/fapi/v1/klines", {"symbol": _binance_symbol(coin), "interval": "1h", "limit": 800}, retries=1)
    if not isinstance(d, list) or len(d) < 200:
        return None
    try:
        df = pd.DataFrame([[k[0], k[2], k[3], k[4], k[7]] for k in d], columns=["t", "high", "low", "close", "qv"])
        df["t"] = pd.to_datetime(df["t"].astype('int64'), unit="ms") + pd.Timedelta(hours=9)
        df = df.set_index("t").astype(float)
        df = df[df.index <= day + pd.Timedelta(hours=8)]
        if len(df) < 170:
            return None
        c = df["close"]
        tr = pd.concat([df["high"] - df["low"], (df["high"] - c.shift()).abs(), (df["low"] - c.shift()).abs()], axis=1).max(axis=1)
        atr = float((tr.rolling(14).mean() / c * 100).rolling(24, min_periods=12).mean().iloc[-1])
        v24 = float(df["qv"].rolling(24, min_periods=12).sum().iloc[-1])
        r7 = float((c.iloc[-1] / c.iloc[-169] - 1) * 100)
        dcl = c.resample('1D').last()
        ret = dcl.pct_change().abs() * 100
        win = ret[(ret.index >= day - pd.Timedelta(days=30)) & (ret.index <= day - pd.Timedelta(days=1))]
        shock = bool((win >= BINANCE_V3_SHOCK_PCT).any())
        return {'atr': atr, 'v24': v24, 'r7': r7, 'shock': shock}
    except Exception as e:
        print(f"[바이낸스 V3:{coin}] 대상 계산 실패: {e}")
        return None


def _binance_v3_build():
    """[2026-11-25] 바이낸스 V3 대상 목록(하루 한 번, 09시 기준). 결과는 BINANCE_UNIVERSE_FILE(서버·수집기 공유)."""
    lock = BINANCE_UNIVERSE_FILE + ".lock"
    try:
        _binance_refresh_meta()
        now_kst, day = _bn_v3_now_day()
        meta = _binance_meta
        cands = []
        for coin, ob in (meta.get('onboard') or {}).items():
            if coin in BINANCE_V3_STABLES or _bn_v3_is_multiplier(coin) or not ob:
                continue
            if any('meme' in s.lower() for s in (meta.get('subtype') or {}).get(coin, [])):
                continue
            obk = pd.Timestamp(int(ob), unit='ms') + pd.Timedelta(hours=9)
            if (day - obk).days < BINANCE_V3_AGE_D:
                continue
            cands.append(coin)
        t0 = time.time()
        stats = {}
        for coin in cands:
            if not running:
                return
            s = _bn_v3_coin_stats(coin, day)
            if s:
                stats[coin] = s
            time.sleep(0.15)
        elig = [c for c, s in stats.items() if s['v24'] == s['v24'] and s['v24'] > 0 and s['atr'] == s['atr']
                and s['atr'] < BINANCE_V3_UNI_ATR_MAX and s['r7'] == s['r7'] and s['r7'] < BINANCE_V3_UNI_R7_MAX and not s['shock']]
        elig.sort(key=lambda c: stats[c]['v24'], reverse=True)
        lst = elig[:BINANCE_TOP_N]
        ref = lst[:BINANCE_V3_REF_N]
        if 'BTC' not in lst and 'BTC' in (meta.get('symbol') or {}):
            lst.append('BTC')   # BTC 특성(btc_r24 등)용 — 판정 대상이기도 함
        if len(lst) < min(50, BINANCE_TOP_N // 2):
            print(f"[바이낸스 V3] 대상 {len(lst)}개뿐(후보 {len(cands)} · 계산 {len(stats)}) — 예전 목록 유지")
            return
        built = now_kst.strftime('%Y-%m-%d %H:%M')
        obj = {'day': str(day.date()), 'list': lst, 'ref': ref, 'built': built,
               'n_cands': len(cands), 'n_calc': len(stats), 'n_elig': len(elig)}
        tmp = BINANCE_UNIVERSE_FILE + ".tmp"
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp, BINANCE_UNIVERSE_FILE)
        with data_lock:
            _binance_v3.update({'day': obj['day'], 'list': lst, 'ref': set(ref), 'built': built})
        print(f"[바이낸스 V3] 대상 {len(lst)}개(REF {len(ref)}) — 후보 {len(cands)} · 필터 통과 {len(elig)} · {time.time() - t0:.0f}s")
    except Exception as e:
        print(f"[바이낸스 V3] 대상 목록 만들기 실패: {e}")
    finally:
        _binance_v3['running'] = False
        try:
            os.remove(lock)
        except OSError:
            pass


def _binance_v3_load_file():
    try:
        with open(BINANCE_UNIVERSE_FILE, 'r', encoding='utf-8') as f:
            obj = json.load(f)
        if obj.get('list'):
            with data_lock:
                _binance_v3.update({'day': obj.get('day'), 'list': list(obj['list']), 'ref': set(obj.get('ref') or []),
                                    'built': obj.get('built', '')})
    except Exception:
        pass


def _binance_v3_tickers():
    """오늘(09시 기준) 목록이 있으면 그것, 없으면 백그라운드로 만들기 시작하고 그동안은 예전 목록(없으면 빈 목록)."""
    _now, day = _bn_v3_now_day()
    dkey = str(day.date())
    if _binance_v3['day'] != dkey:
        _binance_v3_load_file()
    if _binance_v3['day'] == dkey:
        return list(_binance_v3['list'])
    lock = BINANCE_UNIVERSE_FILE + ".lock"
    try:
        busy = os.path.exists(lock) and time.time() - os.path.getmtime(lock) < 900   # 다른 프로세스(서버/수집기)가 만드는 중
    except OSError:
        busy = False
    if not _binance_v3['running'] and not busy and time.time() - _binance_v3.get('last_try', 0) > 600:
        _binance_v3['last_try'] = time.time()
        try:
            with open(lock, 'w') as f:
                f.write(str(os.getpid()))
        except OSError:
            pass
        _binance_v3['running'] = True
        threading.Thread(target=_binance_v3_build, daemon=True).start()
        print(f"[바이낸스 V3] {dkey} 대상 목록 만들기 시작(2~4분) — 그동안 예전 목록 {len(_binance_v3['list'])}개")
    return list(_binance_v3['list'])


def get_binance_tickers():
    """대상 코인 목록(BINANCE_UNIVERSE 참고)."""
    _binance_refresh_meta()
    data = _binance_get("/fapi/v1/ticker/24hr")
    if not isinstance(data, list):
        return []
    info = {}
    inv = {s: c for c, s in _binance_meta['symbol'].items()}
    for it in data:
        coin = inv.get(it.get("symbol", ""))
        if coin is None:
            continue
        try:
            info[coin] = {'quoteVolume': float(it.get("quoteVolume") or 0),
                          'priceChangePercent': float(it.get("priceChangePercent") or 0),
                          'lastPrice': float(it.get("lastPrice") or 0)}
        except Exception:
            continue
    with data_lock:
        _latest_binance_ticker_info.update(info)
    if BINANCE_UNIVERSE == 'v3':  # [2026-11-25] 바이낸스 V3 대상(하루 한 번 09시 기준, 백그라운드 계산)
        return [c for c in _binance_v3_tickers() if c in info]
    now_ms = time.time() * 1000
    old = [c for c in info if (now_ms - _binance_meta['onboard'].get(c, now_ms)) / 86400000 >= BINANCE_MIN_AGE_D]
    old.sort(key=lambda c: info[c]['quoteVolume'], reverse=True)
    if BINANCE_UNIVERSE == 'krw':
        krw = _krw_universe()
        return [c for c in old if c in krw]
    if BINANCE_UNIVERSE == '30d':
        cands = old[:max(BINANCE_TOP_N * 3, 100)]
        _binance_update_vol30(cands)
        v30 = _binance_vol30['val']
        old = sorted(cands, key=lambda c: v30.get(c, 0), reverse=True)
    return old[:BINANCE_TOP_N]


def ticker_updater_binance(tickers_ref):
    while running:
        try:
            tickers = get_binance_tickers()
            if tickers:
                tickers_ref[0] = tickers
        except Exception as e:
            print(f"바이낸스 티커 목록 갱신 실패: {e}")
        # [2026-11-25] V3: 오늘 목록을 만드는 중(백그라운드)이면 30초마다 확인해서 끝나는 대로 바꿈
        if BINANCE_UNIVERSE == 'v3' and _binance_v3.get('day') != str(_bn_v3_now_day()[1].date()):
            time.sleep(30)
        else:
            time.sleep(BINANCE_UNIVERSE_SEC)


def price_updater_binance(tickers_ref):
    """현재가(ticker/price, 전 종목 한 번에). 대상 코인 + 바이낸스 탭에서 연 포지션 코인은 latest_prices_usd(모의 체결·손익 기준)도 갱신."""
    while running:
        try:
            data = _binance_get("/fapi/v1/ticker/price", retries=1)
            if isinstance(data, list):
                inv = {s: c for c, s in _binance_meta['symbol'].items()}
                updates = {}
                for it in data:
                    c = inv.get(it.get("symbol"))
                    if c:
                        try:
                            updates[c] = float(it.get("price") or 0)
                        except Exception:
                            pass
                want = set(tickers_ref[0] or [])
                with data_lock:
                    want |= {t for t, p in positions.items() if p.get('exchange') == 'binance'}
                    # [2026-12-09 수정, 사용자 요청] 빗썸·업비트 탭에서 연 usd 포지션도 갱신 — 대상 목록에서 빠지면
                    # 현재가가 진입가/옛 값에 멈춰 손익 0으로 보이고, 청산 때 '가격 없음'으로 원금 환불되던 문제
                    want |= {t for t, p in positions.items() if p.get('price_currency') != 'krw'}
                    latest_prices_binance.update(updates)
                    latest_prices_usd.update({t: updates[t] for t in want if updates.get(t)})
                record_price_history({t: updates[t] for t in want if t in updates}, exchange='binance')
        except Exception as e:
            print(f"바이낸스 가격 업데이트 실패: {e}")
        time.sleep(PRICE_INTERVAL)


def _bn_cached_oi(base):
    """[2026-11-25] 바이낸스 탭 OI: 캐시가 BINANCE_OI_TTL 안이면 그대로(빗썸·업비트 쪽은 OI_CACHE_TTL 그대로)."""
    with _oi_lock:
        hit = _oi_cache.get(base)
        age = time.time() - _oi_cache_time.get(base, 0)
    if hit is not None and age < BINANCE_OI_TTL:
        return hit
    return get_oi_change_1h(base)


def _bn_cached_lsr(base):
    with _lsr_lock:
        hit = _lsr_cache.get(base)
        age = time.time() - _lsr_cache_time.get(base, 0)
    if base in _lsr_cache and age < BINANCE_OI_TTL:
        return hit
    return get_long_short_ratio(base)


def _process_ticker_binance_raw(ticker):
    """process_ticker_upbit의 바이낸스 버전 — 캔들·현재가·거래대금만 바이낸스 선물에서, 점수 함수는 그대로."""
    try:
        df = fetch_candlestick_binance(ticker, chart_intervals=CANDLE_INTERVAL)
        if df is None or len(df) < 30:
            return None
        df = df.astype(float)
        df['RSI'] = calculate_rsi(df)
        df['BB_MIDDLE'] = df['close'].rolling(20).mean()
        df['BB_STD'] = df['close'].rolling(20).std()
        df['BB_UPPER'] = df['BB_MIDDLE'] + df['BB_STD'] * 2
        df['BB_LOWER'] = df['BB_MIDDLE'] - df['BB_STD'] * 2
        df['CVD'] = calculate_cvd(df)
        latest = df.iloc[-1]
        current_price = float(latest['close'])
        vz = calculate_vol_zscore(df)
        cvd_value = float(df['CVD'].iloc[-1])
        vol_window_sum = float(df['volume'].iloc[-CVD_WINDOW_CANDLES:].sum())
        cvd_diff = cvd_value - float(df['CVD'].iloc[-2]) if len(df) >= 2 else 0.0
        bb_percent = calculate_bb_percent(df, latest)
        extension_pct = calculate_extension_pct(df)
        atr_pct = calculate_atr_1h(df)
        if MIN_ATR_PCT > 0 and atr_pct > 0 and atr_pct < MIN_ATR_PCT:
            return None
        chg_30m = get_recent_pct_change(ticker, minutes=30, exchange='binance')
        chg_5m = get_recent_pct_change(ticker, minutes=5, exchange='binance')
        chg_15m = get_recent_pct_change(ticker, minutes=15, exchange='binance')
        momentum_blend = chg_5m * 0.4 + chg_15m * 0.3 + chg_30m * 0.3
        price_chg = float(df['close'].iloc[-1]) - float(df['close'].iloc[-5])
        with data_lock:
            latest_prices_binance[ticker] = current_price
        funding_rate = 0.0
        try:
            entry = get_all_funding_rates().get(ticker.upper())
            if entry:
                funding_rate = entry.get('funding', 0.0) or 0.0
        except Exception:
            pass
        price_usd = current_price
        oi_change_pct, oi_value = _bn_cached_oi(ticker.upper())   # [2026-11-25] 300코인 — 캐시 BINANCE_OI_TTL
        ls_ratio = _bn_cached_lsr(ticker.upper())
        oi_notional_usd = (oi_value * price_usd) if (oi_value and price_usd) else None
        try:
            ema_series = df['close'].ewm(span=20, adjust=False).mean()
            ema20 = float(ema_series.iloc[-1])
            ema60 = float(df['close'].ewm(span=60, adjust=False).mean().iloc[-1])
            ema120 = float(df['close'].ewm(span=120, adjust=False).mean().iloc[-1]) if len(df) >= 30 else None
            if len(ema_series) >= 4 and ema_series.iloc[-4] != 0:
                ema20_slope_pct = (ema20 - float(ema_series.iloc[-4])) / float(ema_series.iloc[-4]) * 100
            else:
                ema20_slope_pct = 0.0
        except Exception:
            ema20 = ema60 = ema120 = None
            ema20_slope_pct = 0.0
        rsi_val = float(latest['RSI'])
        rsi_delta = rsi_val - float(df['RSI'].iloc[-5])
        # 24h 거래대금: USDT → 원화 백만원(빗썸/업비트 점수 함수 단위와 맞춤)
        trade_value_usd = None
        vol_million = 0
        try:
            qv = float((_latest_binance_ticker_info.get(ticker) or {}).get('quoteVolume', 0) or 0)
            trade_value_usd = qv or None
            vol_million = round(qv * get_usd_krw_rate() / 1_000_000)
        except Exception:
            pass
        try:
            box_lookback = df.iloc[-20:] if len(df) >= 20 else df
            box_high = float(box_lookback['high'].max())
            box_low = float(box_lookback['low'].min())
        except Exception:
            box_high = box_low = None
        try:
            candles_per_3d = {"1h": 72, "2h": 36, "6h": 12, "12h": 6}.get(CANDLE_INTERVAL, 72)
            ref_idx = -min(candles_per_3d, len(df) - 1) if len(df) > 1 else -1
            ref_price = float(df['close'].iloc[ref_idx])
            recent_pct = (current_price - ref_price) / ref_price * 100 if ref_price > 0 else 0.0
        except Exception:
            recent_pct = 0.0
        try:
            candles_per_1d = {"1h": 24, "2h": 12, "6h": 4, "12h": 2}.get(CANDLE_INTERVAL, 24)
            cv_window = df['close'].iloc[-candles_per_1d:] if len(df) >= candles_per_1d else df['close']
            price_cv_24h = float(cv_window.std() / cv_window.mean()) if cv_window.mean() > 0 else 0.0
        except Exception:
            price_cv_24h = 0.0
        try:
            hl_flag = _zigzag_hl_flag(df['close'].values)
        except Exception:
            hl_flag = 0
        try:
            bb_pct_series = (df['close'] - df['BB_LOWER']) / (df['BB_UPPER'] - df['BB_LOWER']) * 100
            rsi_dwell_os_h = _dwell_hours(df['RSI'] < 40)
            rsi_dwell_ob_h = _dwell_hours(df['RSI'] > 60)
            bb_dwell_low_h = _dwell_hours(bb_pct_series < 30)
            bb_dwell_high_h = _dwell_hours(bb_pct_series > 70)
        except Exception:
            rsi_dwell_os_h = rsi_dwell_ob_h = bb_dwell_low_h = bb_dwell_high_h = 0.0
        reg = current_market_regime_binance
        # [2026-11-26] V3: 확률모델 피처는 닫힌 1h봉까지만(마지막 봉이 진행 중이면 뺌) — 백테스트(봉 마감값)와 같게
        _closed = BINANCE_UNIVERSE == 'v3' and BINANCE_V3_CLOSED_BAR and CANDLE_INTERVAL == "1h"
        _dfm = df
        if _closed and len(df) > 1:
            _now_kst = pd.Timestamp(time.time(), unit='s') + pd.Timedelta(hours=9)
            if df.index[-1] + pd.Timedelta(hours=1) > _now_kst:
                _dfm = df.iloc[:-1]
        _pmf = _pm_ticker_features(_dfm, ticker, 'binance')
        long_score = calculate_long_score(
            rsi_val, bb_percent, cvd_diff, vol_window_sum, ls_ratio, oi_change_pct, momentum_blend,
            price_chg, extension_pct, vz, rsi_delta, atr_pct, ema20, ema60, oi_notional_usd,
            funding_rate, trade_value_usd, current_price, ema120, vol_million, reg,
            exchange='binance', ema20_slope_pct=ema20_slope_pct, recent_pct_3d=recent_pct,
            price_cv_24h=price_cv_24h, rsi_dwell_os_h=rsi_dwell_os_h, bb_dwell_low_h=bb_dwell_low_h
        )
        short_score = calculate_short_score(
            rsi_val, bb_percent, cvd_diff, vol_window_sum, ls_ratio, oi_change_pct, momentum_blend,
            price_chg, extension_pct, vz, rsi_delta, atr_pct, ema20, ema60, oi_notional_usd,
            funding_rate, trade_value_usd, current_price, ema120, vol_million, reg,
            exchange='binance', ema20_slope_pct=ema20_slope_pct, price_cv_24h=price_cv_24h,
            rsi_dwell_ob_h=rsi_dwell_ob_h, bb_dwell_high_h=bb_dwell_high_h, recent_pct=recent_pct
        )
        prepump_score = calculate_prepump_score(oi_change_pct, cvd_diff, ema20, ema60, ema120,
                                                 atr_pct, vz, current_price, box_high, box_low,
                                                 rsi_val, recent_pct, chg_30m, regime=reg,
                                                 price_cv_24h=price_cv_24h, hl_flag=hl_flag)
        preshort_score = calculate_preshort_score(oi_change_pct, cvd_diff, ema20, ema60, ema120,
                                                   atr_pct, vz, current_price, box_high, box_low,
                                                   rsi_val, recent_pct, chg_30m, regime=reg,
                                                   price_cv_24h=price_cv_24h, bb_percent=bb_percent)
        if atr_pct < LONG_LOW_ATR_THRESHOLD:
            long_score = int(long_score * LONG_LOW_ATR_FACTOR)
        max_lev, liq_risk = calc_liq_risk(atr_pct, current_price, ema20, ls_ratio if ls_ratio is not None else 1.0)
        liq_risk = "|".join(f for f in str(liq_risk or "").split("|") if f and f != "NOFUT")  # 바이낸스 탭은 전부 선물 있음
        short_score = apply_short_risk_cap(short_score, liq_risk)
        # Observation only: never feed into score, verdict, filters or order logic.
        try:
            _score_strength_diag = _reversion_strength_diagnostics(
                rsi_val, bb_percent, rsi_delta, current_price, ema20, ema60,
                atr_pct, recent_pct, long_score, short_score)
        except Exception:
            _score_strength_diag = {}
        components = {
            "ema_l": score_ema_trend(current_price, ema20, ema60, ema120, 'long', ema20_slope_pct),
            "ema_s": score_ema_trend(current_price, ema20, ema60, ema120, 'short', ema20_slope_pct),
            "pp_l": score_price_position_long(rsi_val, bb_percent, rsi_delta),
            "pp_s": score_price_position_short(rsi_val, bb_percent, rsi_delta),
            "cvd_l": score_cvd_trend(cvd_diff, vol_window_sum, 'long'),
            "cvd_s": score_cvd_trend(cvd_diff, vol_window_sum, 'short'),
            "oi_sc": score_oi_v3(oi_change_pct),
            "m30_l": score_chg30m_long(chg_30m),
            "m30_s": score_chg30m_short(chg_30m),
            "volz_sc": score_volz_v3(vz),
            "liquidity_sc": score_liquidity_filter(atr_pct, vol_million),
        }
        return {
            "ticker": ticker, "exchange": "binance", "price": current_price, "price_usd": price_usd,
            "long_score": int(long_score), "short_score": int(short_score),
            "_score_strength_diag": _score_strength_diag,
            "prepump_score": int(prepump_score), "preshort_score": int(preshort_score),
            "rsi": round(float(latest['RSI']), 1), "rsi_delta": round(rsi_delta, 1), "vol_z": round(vz, 1),
            "bb_percent": round(bb_percent, 1), "cvd": round(cvd_value, 2), "cvd_diff": round(cvd_diff, 2),
            "funding": funding_rate, "vol_24h_m": vol_million, "trade_value_usd": trade_value_usd,
            "atr_pct": atr_pct, "oi_change_pct": oi_change_pct, "oi_value": oi_value, "ls_ratio": ls_ratio,
            "chg_30m": chg_30m,
            "ema20": round(ema20, 8) if ema20 is not None else None,
            "ema60": round(ema60, 8) if ema60 is not None else None,
            "ema120": round(ema120, 8) if ema120 is not None else None,
            "box_high": round(box_high, 8) if box_high is not None else None,
            "box_low": round(box_low, 8) if box_low is not None else None,
            "recent_pct": round(recent_pct, 3),
            "extension_pct": round(extension_pct, 3) if extension_pct is not None else None,
            "components": components, "max_lev": max_lev, "liq_risk": liq_risk,
            "regime": reg,
            # Existing score inputs: expose them for data_collector CSV logging.
            "ema20_slope_pct": round(ema20_slope_pct, 4),
            "price_cv_24h": round(price_cv_24h, 6),
            "chg_5m": round(chg_5m, 3),
            "chg_15m": round(chg_15m, 3),
            "momentum_blend": round(momentum_blend, 3),
            "rsi_dwell_os_h": rsi_dwell_os_h, "rsi_dwell_ob_h": rsi_dwell_ob_h,
            "bb_dwell_low_h": bb_dwell_low_h, "bb_dwell_high_h": bb_dwell_high_h,
            "hl_flag": hl_flag,
            "_pmf": _pmf,
            "_long_meta": _long_meta(df, ticker, "binance"),
            "_stop_px": (_pmf or {}).get('p') if _closed else None,
        }
    except Exception as e:
        print(f"[바이낸스:{ticker}] 데이터 수집 실패: {e}")
        return None


def process_ticker_binance(ticker):
    r = _process_ticker_binance_raw(ticker)
    if not r:
        return r
    if BINANCE_UNIVERSE == 'v3':
        days = _binance_listing_days(ticker)
        if days is None or days < BINANCE_V3_MIN_LISTING_D:
            r['_entry_age_blocked'] = True
            r['verdict'] = ''
            r['verdict_reason'] = (f"상장 {days}일({BINANCE_V3_MIN_LISTING_D}일 미만)"
                                   if days is not None and days >= 0 else "상장일 확인 안 됨")
            return r
    r['verdict'], r['verdict_reason'] = calc_verdict(r)
    return r


def _pm_profile(exchange):
    """바이낸스 탭은 바이낸스 전용 모델, 아직 없으면 원화 모델."""
    if exchange != 'binance' or prob_model is None:
        return 'krw'
    if BINANCE_PROB_PROFILE == 'binance_v3':
        return 'binance_v3'   # [2026-11-25] V3 모델이 없으면 원화 모델로 대신하지 않음(확률 None → 바이낸스 탭 판정 대기)
    try:
        if getattr(prob_model, 'load_model', None) and prob_model.load_model(BINANCE_PROB_PROFILE):
            return BINANCE_PROB_PROFILE
    except TypeError:
        return 'krw'
    except Exception:
        pass
    return 'krw'

ACCOUNT_SNAPSHOT = os.path.join(SCRIPT_DIR, "server_account.csv")
CMD_DIR = os.path.join(SCRIPT_DIR, "server_cmds")
RESULTS_FILE = os.path.join(SCRIPT_DIR, "server_results.csv")
REPORT_SAVE_DIR = SCRIPT_DIR  # PDF 리포트 저장 경로. 기본값은 SCRIPT_DIR(안드로이드 공용 문서함).
                               # srv_set_report_dir()로 실행 중에도 바꿀 수 있다.
os.makedirs(CMD_DIR, exist_ok=True)

def _atomic_write_csv(path, rows):
    """쓰다 만 파일을 클라이언트가 읽는 사고를 막기 위해 tmp에 쓰고 교체한다.
    [2026-07-23 버그수정] 안드로이드 공용저장소(scoped storage, FUSE)에서 os.replace()가
    "tmp 파일이 방금 썼는데도 없다"는 식으로 간헐적으로 실패하는 현상이 실측으로 확인됐다
    (설정 초기화 이후 저장 권한/파일시스템 동작이 불안정해진 것으로 추정). 그래서 rename을
    몇 번 재시도하고, 그래도 안 되면 최후 수단으로 tmp 없이 원본 경로에 직접 덮어쓴다
    (원자적 교체 보장은 깨지지만, 클라이언트가 데이터를 아예 못 받는 것보다는 낫다)."""
    tmp = path + ".tmp"
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        for r in rows:
            w.writerow(r)
    for attempt in range(3):
        try:
            os.replace(tmp, path)
            return
        except OSError:
            if attempt < 2:
                time.sleep(0.15)
            continue
    # 재시도 3번 다 실패 — tmp 없이 직접 쓰기로 폴백(atomic은 아니지만 데이터는 갱신됨)
    try:
        with open(path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            for r in rows:
                w.writerow(r)
        try:
            os.remove(tmp)
        except OSError:
            pass
    except Exception as e:
        print(f"직접 저장도 실패({path}): {e}")

MARKET_COLS = ['ticker', 'price', 'price_usd', 'chg_24h', 'long_score', 'short_score',
               'prepump_score', 'preshort_score',
               'rsi', 'rsi_delta', 'vol_z', 'bb_percent', 'cvd', 'cvd_diff', 'funding',
               'vol_24h_m', 'atr_pct', 'oi_change_pct', 'chg_30m', 'ls_ratio',
               'ema20', 'ema60', 'recent_pct',
               'min_cut', 'watch_cut', 'pp_min_cut', 'interval', 'score_time', 'price_time',
               'regime',  # [2026-10-11 추가] 현재 확정된 시장 레짐(클라이언트 상단 표시용, 맨 뒤에 붙여 구버전 클라이언트와 호환)
               'max_lev', 'liq_risk',  # [2026-10-11 추가] 권장 최대 레버리지 / 청산위험 플래그(calc_liq_risk 참고)
               'verdict', 'verdict_reason',  # [2026-10-11 추가] 단일 판정(calc_verdict 참고)
               'p_up',  # [2026-10-13 추가] 24h 상승확률(apply_prob_filter 참고, 없으면 빈칸)
               'verdict_raw', 'verdict_reason_raw',  # [2026-10-13 추가] 확률필터 적용 전 판정(클라 토글용)
               'exp4',  # [2026-10-15 추가] 4h 시장대비 기대수익%(prob_model 회귀, 순위 탭 정렬 기준)
               'listing_days', 'rank_p_up', 'rank_exp4', 'long_net4', 'short_net4',
               'server_source_id', 'prediction_model', 'long_prediction_model',
               'long_p_up_krw', 'long_exp4_krw', 'short_cut_applied', 'short_cfg_version']

_last_score_time = [""]
_last_score_time_upbit = [""]

def write_market_snapshot(exchange='bithumb'):
    """exchange='bithumb'이면 기존과 동일하게 server_market.csv에, 'upbit'이면
    server_market_upbit.csv에 쓴다. 컬럼 포맷은 완전히 동일해서 클라이언트가
    읽는 파서(read_market_snapshot)를 그대로 재사용할 수 있다."""
    if exchange == 'bithumb':
        cache, prices, path, min_score, score_time = score_cache, latest_prices, MARKET_SNAPSHOT, current_min_score, _last_score_time[0]
        regime_now = current_market_regime
    elif exchange == 'binance':  # [2026-11-23] 바이낸스 탭
        cache, prices, path, min_score, score_time = score_cache_binance, latest_prices_binance, MARKET_SNAPSHOT_BINANCE, current_min_score_binance, _last_score_time_binance[0]
        regime_now = current_market_regime_binance
    else:
        cache, prices, path, min_score, score_time = score_cache_upbit, latest_prices_upbit, MARKET_SNAPSHOT_UPBIT, current_min_score_upbit, _last_score_time_upbit[0]
        regime_now = current_market_regime_upbit
    with score_lock:
        snap = {t: dict(r) for t, r in cache.items()}
    if not snap:
        return
    with data_lock:
        prices = dict(prices)
        if exchange == 'bithumb':
            chg24_map = dict(latest_chg24h)
        elif exchange == 'binance':  # [2026-11-23] 바이낸스 탭
            chg24_map = {c: v.get('priceChangePercent', 0) for c, v in _latest_binance_ticker_info.items()}
        else:
            chg24_map = {}
            for market, info in _latest_upbit_ticker_info.items():
                try:
                    chg24_map[market.replace("KRW-", "")] = float(info.get('signed_change_rate', 0) or 0) * 100
                except Exception:
                    pass
    pt = datetime.now().strftime('%H:%M:%S')
    rows = [MARKET_COLS]
    for t, r in snap.items():
        price_val = prices.get(t, r.get('price', 0))
        chg24_val = chg24_map.get(t, 0)
        verdict = r.get('verdict')
        rank_p, rank_exp4 = None, None
        if verdict == 'LONG':
            rank_p, rank_exp4 = _long_model_values(r, exchange)
        elif verdict == 'SHORT':
            rank_p, rank_exp4 = r.get('p_up'), r.get('exp4')
        rows.append([
            t, price_val,
            r.get('price_usd', '') if r.get('price_usd') is not None else '',
            chg24_val,
            r.get('long_score', 0), r.get('short_score', 0),
            r.get('prepump_score', 0), r.get('preshort_score', 0),
            r.get('rsi', 0), r.get('rsi_delta', 0), r.get('vol_z', 0),
            r.get('bb_percent', 0), r.get('cvd', 0), r.get('cvd_diff', 0), r.get('funding', 0),
            r.get('vol_24h_m', 0), r.get('atr_pct', 0), r.get('oi_change_pct', 0),
            r.get('chg_30m', 0),
            r.get('ls_ratio', '') if r.get('ls_ratio') is not None else '',
            r.get('ema20', '') if r.get('ema20') is not None else '',
            r.get('ema60', '') if r.get('ema60') is not None else '',
            r.get('recent_pct', '') if r.get('recent_pct') is not None else '',
            min_score, WATCH_MIN_SCORE, PREPUMP_MIN_SCORE, CANDLE_INTERVAL, score_time, pt,
            regime_now,
            r.get('max_lev', ''), r.get('liq_risk', ''),
            r.get('verdict', ''), r.get('verdict_reason', ''),
            r.get('p_up', '') if r.get('p_up') is not None else '',
            r.get('verdict_raw', r.get('verdict', '')), r.get('verdict_reason_raw', r.get('verdict_reason', '')),
            r.get('exp4', '') if r.get('exp4') is not None else '',
            r.get('listing_days', '') if r.get('listing_days') is not None else '',  # [2026-11-22 추가]
            rank_p, rank_exp4, r.get('long_net4'), r.get('short_net4'),
            SERVER_SOURCE_ID, r.get('prediction_model'), r.get('long_prediction_model'),
            r.get('p_up_krw'), r.get('exp4_krw'), r.get('short_cut_applied'), r.get('short_cfg_version'),
        ])
        # [2026-07-21 추가] 커스텀 조건식 — CSV에 쓰는 것과 동일한 값으로 평가
        try:
            cond_row = {
                "ticker": t, "rsi": r.get('rsi', 0), "rsi_delta": r.get('rsi_delta', 0),
                "vol_z": r.get('vol_z', 0), "bb_percent": r.get('bb_percent', 0),
                "price": price_val, "price_usd": r.get('price_usd', 0), "chg_24h": chg24_val,
                "cvd": r.get('cvd', 0), "cvd_diff": r.get('cvd_diff', 0), "funding": r.get('funding', 0),
                "vol_24h_m": r.get('vol_24h_m', 0), "atr_pct": r.get('atr_pct', 0),
                "oi_change_pct": r.get('oi_change_pct', 0), "chg_30m": r.get('chg_30m', 0),
                "ls_ratio": r.get('ls_ratio', 0), "ema20": r.get('ema20', 0), "ema60": r.get('ema60', 0),
                "recent_pct": r.get('recent_pct', 0),
                "long_score": r.get('long_score', 0), "short_score": r.get('short_score', 0),
                "prepump_score": r.get('prepump_score', 0), "preshort_score": r.get('preshort_score', 0),
            }
            check_custom_condition_alerts(cond_row, exchange)
        except Exception as e:
            print(f"커스텀 조건식 평가 실패({t}): {e}")
    try:
        _atomic_write_csv(path, rows)
    except Exception as e:
        print(f"마켓 스냅샷 저장 실패({exchange}): {e}")

def write_account_snapshot():
    """[2026-07-26 변경] 포지션마다 price_currency(usd/krw)에 맞는 현재가를 가져오고,
    바이낸스 미상장 코인(krw 모드)은 pnl_krw(원화 미실현손익, 포지션 탭 표시용)도 같이
    내려준다. pnl(달러) 자체는 지금까지처럼 _pos_pnl()이 내부적으로 환율 환산해서 계산."""
    with data_lock:
        pos_snap = {t: dict(p) for t, p in positions.items()}
    fng = get_fear_greed_index()
    rows = [['balance', round(balance, 2)],
            ['ts', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            ['margin_mode', 'cross' if CROSS_MARGIN_MODE else 'isolated'],
            ['bank_balance', round(bank_balance, 2)],
            ['bank_total_deposit', round(bank_total_deposit, 2)],
            ['bank_total_spent', round(bank_total_spent, 2)],
            ['fng_value', fng.get('value') if fng.get('value') is not None else ''],
            ['fng_class', fng.get('classification', '')],
            ['positions', 'entry_price', 'amount', 'leverage', 'type',
             'entry_fee', 'entry_time', 'current_price', 'pnl', 'pnl_rate_pct', 'entry_score',
             'price_currency', 'pnl_krw', 'entry_source']]
    for t, pos in pos_snap.items():
        entry = pos.get('entry_price', 0)
        cur = _pos_current_price(t, pos) or entry
        ptype = pos.get('position_type', 'long')
        amt = pos.get('amount', 0); lev = pos.get('leverage', 1)
        if entry <= 0: continue
        is_krw = pos.get('price_currency') == 'krw'
        pnl = _pos_pnl(pos, cur)  # usd/krw 둘 다 여기서 달러로 정리해서 반환
        rate = (cur - entry) / entry if ptype == 'long' else (entry - cur) / entry
        pnl_krw = ''
        if is_krw:
            entry_fx = pos.get('entry_fx_rate') or get_usd_krw_rate()
            pnl_krw = round(rate * amt * lev * entry_fx, 0)
        et = pos.get('entry_time', '')
        et_str = et.strftime('%Y-%m-%d %H:%M:%S') if isinstance(et, datetime) else str(et)
        rows.append([t, entry, amt, lev, ptype, pos.get('entry_fee', 0), et_str,
                     cur, round(pnl, 2), round(rate * lev * 100, 2), pos.get('entry_score', 0),
                     pos.get('price_currency', 'usd'), pnl_krw, pos.get('entry_source', '')])
    try:
        _atomic_write_csv(ACCOUNT_SNAPSHOT, rows)
    except Exception as e:
        print(f"계좌 스냅샷 저장 실패: {e}")

# [2026-11-22 수동, 사용자 요청] Claude 보고용 미러(claude_view/)
#   윈도우에서도 SCRIPT_DIR 이 '/storage/emulated/0/Documents'(= C:\\storage\\emulated\\0\\Documents)로 잡혀서
#   모의 잔고·포지션·거래기록이 trading 폴더 밖에 있었음 → Claude 점검이 못 읽음.
#   원본 위치는 그대로 두고, 1분마다 trading\\claude_view\\ 에 사본 + 상태 요약(server_status.json)을 쓴다(읽기 전용 사본).
#   claude_view/ 는 .gitignore 에 있어 깃허브에 안 올라감. 끄려면 False.
CLAUDE_VIEW = True
CLAUDE_VIEW_SEC = 60
CLAUDE_VIEW_DIR = os.path.join(_fallback_dir, "claude_view")
_CLAUDE_VIEW_FILES = ("server_account.csv", "trade_history_usd.csv", "simulation_data_usd.csv",
                      "signal_outcomes.csv")  # [2026-11-24] 업비트 포함 신호 세부점수 기록(청산 분석용)

# [2026-11-24 사용자 요청] 청산 종목 지표 비교용 기록 (claude_view/ 에만 씀, 원본 데이터·매매 로직 영향 없음)
#   1) entry_snapshots.csv : open 명령이 성공할 때 그 순간 해당 거래소 지표 한 줄
#   2) upbit_market_log_YYYYMM.csv : 업비트 감시 코인 지표를 5분마다 한 줄씩(빗썸 수집 로그와 같은 용도)
_SNAP_FIELDS = ['price', 'price_usd', 'long_score', 'short_score', 'prepump_score', 'preshort_score',
                'rsi', 'rsi_delta', 'vol_z', 'bb_percent', 'cvd', 'cvd_diff', 'funding', 'vol_24h_m',
                'atr_pct', 'oi_change_pct', 'chg_30m', 'ls_ratio', 'ema20', 'ema60', 'recent_pct',
                'max_lev', 'liq_risk', 'verdict', 'verdict_reason', 'p_up', 'exp4', 'listing_days']
UPBIT_VIEW_LOG_SEC = 300
_last_upbit_view_log = [0.0]

def _snap_cache_for(exchange):
    if exchange == 'upbit':
        return score_cache_upbit, current_market_regime_upbit
    if exchange == 'binance':
        return score_cache_binance, globals().get('current_market_regime_binance', '')
    return score_cache, current_market_regime

def _append_view_csv(path, header, rows):
    new_file = not os.path.exists(path)
    with open(path, 'a', newline='', encoding='utf-8-sig' if new_file else 'utf-8') as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(header)
        w.writerows(rows)

def log_entry_snapshot(ticker, ptype, exchange, amount, lev, action, msg):
    if not CLAUDE_VIEW:
        return
    try:
        cache, regime = _snap_cache_for(exchange)
        with score_lock:
            r = dict(cache.get(ticker, {}))
        row = [datetime.now().strftime('%Y-%m-%d %H:%M:%S'), exchange, ticker, ptype, amount, lev, action,
               regime, 'Y' if r else 'N'] + [r.get(k, '') if r.get(k) is not None else '' for k in _SNAP_FIELDS] + [msg]
        os.makedirs(CLAUDE_VIEW_DIR, exist_ok=True)
        _append_view_csv(os.path.join(CLAUDE_VIEW_DIR, "entry_snapshots.csv"),
                         ['time', 'exchange', 'ticker', 'side', 'usd', 'leverage', 'action', 'regime', 'has_data']
                         + _SNAP_FIELDS + ['message'], [row])
    except Exception as e:
        print(f"entry_snapshots 기록 실패: {e}")

def write_upbit_view_log():
    if not CLAUDE_VIEW or time.time() - _last_upbit_view_log[0] < UPBIT_VIEW_LOG_SEC:
        return
    _last_upbit_view_log[0] = time.time()
    try:
        with score_lock:
            snap = {t: dict(r) for t, r in score_cache_upbit.items()}
        if not snap:
            return
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        rows = [[ts, t, current_market_regime_upbit] + [r.get(k, '') if r.get(k) is not None else '' for k in _SNAP_FIELDS]
                for t, r in snap.items()]
        os.makedirs(CLAUDE_VIEW_DIR, exist_ok=True)
        _append_view_csv(os.path.join(CLAUDE_VIEW_DIR, f"upbit_market_log_{datetime.now():%Y%m}.csv"),
                         ['timestamp', 'ticker', 'regime'] + _SNAP_FIELDS, rows)
    except Exception as e:
        print(f"upbit_market_log 기록 실패: {e}")

def _claude_view_copy(src, dst):
    import shutil
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)

def write_claude_view():
    if not CLAUDE_VIEW:
        return
    try:
        os.makedirs(CLAUDE_VIEW_DIR, exist_ok=True)
        if os.path.normcase(os.path.abspath(SCRIPT_DIR)) != os.path.normcase(os.path.abspath(CLAUDE_VIEW_DIR)):
            for name in _CLAUDE_VIEW_FILES:
                src = os.path.join(SCRIPT_DIR, name)
                if os.path.exists(src):
                    _claude_view_copy(src, os.path.join(CLAUDE_VIEW_DIR, name))
        with data_lock:
            pos_list = [{'ticker': t, 'type': p.get('position_type', 'long'), 'amount': p.get('amount', 0),
                         'leverage': p.get('leverage', 1), 'entry_price': p.get('entry_price', 0),
                         'entry_time': (p['entry_time'].strftime('%Y-%m-%d %H:%M:%S')
                                        if isinstance(p.get('entry_time'), datetime) else str(p.get('entry_time', '')))}
                        for t, p in positions.items()]
            bal = balance
        st = {'ts': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'pid': os.getpid(),
              'data_dir': SCRIPT_DIR, 'balance': round(bal, 2), 'n_positions': len(pos_list),
              'positions': pos_list,
              'note': '모의 서버 상태 사본. 실시간 손익은 server_account.csv, 청산 기록은 trade_history_usd.csv'}
        out = os.path.join(CLAUDE_VIEW_DIR, "server_status.json")
        with open(out + ".tmp", 'w', encoding='utf-8') as f:
            json.dump(st, f, ensure_ascii=False, indent=1)
        os.replace(out + ".tmp", out)
    except Exception as e:
        print(f"claude_view 저장 실패: {e}")

def append_result(cmd_id, status, message):
    try:
        exists = os.path.exists(RESULTS_FILE)
        with open(RESULTS_FILE, 'a', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            if not exists:
                w.writerow(['cmd_id', 'status', 'message', 'ts'])
            w.writerow([cmd_id, status, message, datetime.now().strftime('%Y-%m-%d %H:%M:%S')])
    except Exception as e:
        print(f"결과 기록 실패: {e}")

# ── 서버측 계좌 조작 (GUI에 있던 로직 이관) ──────────────────
def srv_charge(amount):
    """거래소 충전 = 외부통장 → 거래소로 이체. 외부통장 잔액이 있어야 한다."""
    global balance, bank_balance
    if amount <= 0:
        return False, "금액이 올바르지 않습니다"
    if amount > bank_balance:
        return False, f"외부통장 잔액이 부족합니다 (현재 외부통장 ${bank_balance:,.2f}, 먼저 외부통장 입금 필요)"
    bank_balance -= amount
    balance += amount
    save_to_csv()
    return True, f"거래소로 ${amount:,.2f} 충전 완료 (거래소 잔고 ${balance:,.2f} / 외부통장 ${bank_balance:,.2f})"

def srv_withdraw(amount):
    """
    거래소 출금 = 거래소 → 외부통장으로 이체. balance는 이미 포지션에 배정된 증거금과
    완전히 분리된 '남는 현금'이라, 포지션이나 그 포지션의 미실현손익은 전혀 건드리지 않는다.
    (전에는 그냥 사라졌지만, 이제는 사라지지 않고 외부통장으로 들어간다.)
    """
    global balance, bank_balance
    if amount <= 0:
        return False, "금액이 올바르지 않습니다"
    if amount > balance:
        return False, f"출금 가능 금액을 초과했습니다 (현재 여유 현금 ${balance:,.2f})"
    balance -= amount
    bank_balance += amount
    save_to_csv()
    return True, f"외부통장으로 ${amount:,.2f} 출금 완료 (거래소 잔고 ${balance:,.2f} / 외부통장 ${bank_balance:,.2f})"

def srv_bank_deposit(amount):
    """외부통장 입금 — 시스템 밖에서 새로 들어오는 돈(월급 등). 출처는 안 따진다."""
    global bank_balance, bank_total_deposit
    if amount <= 0:
        return False, "금액이 올바르지 않습니다"
    bank_balance += amount
    bank_total_deposit += amount
    save_to_csv()
    return True, f"외부통장에 ${amount:,.2f} 입금 완료 (외부통장 잔액 ${bank_balance:,.2f})"

def srv_bank_withdraw(amount):
    """외부통장 출금 — 실생활 지출 등으로 시스템 밖으로 빠져나가는 돈. 그냥 사라진다(어디로도 안 감)."""
    global bank_balance, bank_total_spent
    if amount <= 0:
        return False, "금액이 올바르지 않습니다"
    if amount > bank_balance:
        return False, f"외부통장 잔액을 초과했습니다 (현재 외부통장 ${bank_balance:,.2f})"
    bank_balance -= amount
    bank_total_spent += amount
    save_to_csv()
    return True, f"외부통장에서 ${amount:,.2f} 출금 완료 (외부통장 잔액 ${bank_balance:,.2f})"

def srv_reset_balance():
    """거래소 잔고뿐 아니라 외부통장(잔액+누적입금+누적출금)까지 전부 $0으로 리셋한다.
    거래소만 리셋하고 외부통장 누적입금은 안 지우면, '이미 거래소로 넘긴 돈'이
    허공으로 사라진 것처럼 순수익이 끝없이 마이너스로 튀는 문제가 있었다."""
    global balance, bank_balance, bank_total_deposit, bank_total_spent
    if positions:
        return False, f"보유 포지션이 있어 리셋할 수 없습니다 ({len(positions)}개 청산 후 시도)"
    balance = 0
    bank_balance = 0
    bank_total_deposit = 0
    bank_total_spent = 0
    save_to_csv()
    return True, "거래소 잔고와 외부통장을 모두 $0 으로 리셋했습니다"

def srv_reset_history():
    """청산 기록(trade_history.csv)만 비운다. 보유 중인 포지션/잔고는 절대 안 건드림 —
    positions는 이 함수가 아예 참조하지 않고, HISTORY_FILE(청산+진입로그)만 초기화한다.
    [2026-07-25 수정] 예전엔 open(HISTORY_FILE,'w') 한 번만 하고 끝냈는데, 이 기기의
    안드로이드 공용저장소(scoped storage)에서 파일쓰기가 간헐적으로 조용히 실패하는
    현상이 계좌/마켓 스냅샷 저장에서도 있었던 걸 이미 확인한 적 있다(_atomic_write_csv
    참고) — 초기화했는데 재시작하면 예전 기록이 되살아나 보인다는 신고가 실제로 있어서,
    같은 원인일 가능성이 높다고 보고 동일하게 재시도+검증 로직을 적용한다."""
    global trade_history
    trade_history = []
    header = HISTORY_FIELDS
    last_err = None
    for attempt in range(3):
        try:
            with open(HISTORY_FILE, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(header)
            # 쓰고 나서 바로 다시 읽어서 진짜로 비워졌는지 확인 — 안드로이드 저장소가
            # "쓰기는 성공한 것처럼 보이는데 실제로는 반영 안 됨" 상태를 만들 수 있어서
            # 검증 없이 성공 메시지만 보내면 사용자가 속아넘어갈 수 있다.
            with open(HISTORY_FILE, 'r', newline='', encoding='utf-8') as f:
                lines = f.readlines()
            if len(lines) <= 1:
                return True, "청산/거래 기록을 초기화했습니다 (보유 포지션은 그대로 유지됩니다)"
            last_err = f"쓰기 후 재확인했더니 여전히 {len(lines)-1}건 남아있음(저장소 반영 지연 의심)"
        except Exception as e:
            last_err = str(e)
        if attempt < 2:
            time.sleep(0.2)
    return False, f"기록 초기화 실패(3회 재시도 후에도 확인 안 됨): {last_err}"

def _write_reset_file(path, rows, *, journal=False):
    tmp = path + '.reset.tmp'
    try:
        with open(tmp, 'w', encoding='utf-8', newline='') as f:
            if journal:
                json.dump(rows, f)
            else:
                csv.writer(f).writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _recover_position_reset():
    if not os.path.exists(POSITION_RESET_JOURNAL):
        return False
    with open(POSITION_RESET_JOURNAL, encoding='utf-8') as f:
        account_rows, history_rows = json.load(f)
    _write_reset_file(DATA_FILE, account_rows)
    _write_reset_file(HISTORY_FILE, history_rows)
    os.unlink(POSITION_RESET_JOURNAL)
    return True


def _legacy_auto_sources():
    try:
        with open(os.path.join(SCRIPT_DIR, 'auto_entry_positions.json'), encoding='utf-8') as f:
            active = json.load(f)
        if not isinstance(active, dict) or any(not isinstance(v, dict) for v in active.values()):
            raise ValueError('자동진입 포지션 파일 형식 오류')
    except FileNotFoundError:
        active = {}
    history = {}
    try:
        with open(os.path.join(SCRIPT_DIR, 'auto_entry_log.csv'), encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                if row.get('status') == 'ok' and row.get('mode') != '자동정리':
                    ts = datetime.strptime(row['time'], '%Y-%m-%d %H:%M:%S').timestamp()
                    history.setdefault((row['ticker'], row['side'].lower()), []).append(ts)
    except FileNotFoundError:
        pass
    return active, history


def _legacy_auto_position(pos, tracker):
    if not tracker or pos.get('position_type') != tracker.get('side'):
        return False
    entered = pos['entry_time']
    if tracker.get('entry_time'):
        return entered.strftime('%Y-%m-%d %H:%M:%S') == tracker['entry_time']
    ack = float(tracker['t'])
    return int(float(tracker.get('request_t', ack - 10))) <= int(entered.timestamp()) <= int(ack)


def srv_reset_position_source(source):
    """Remove one position group and refund its remaining margin at cost."""
    global balance
    if source not in ('auto', 'manual'):
        return False, '알 수 없는 진입 구분'
    try:
        active_auto, historic_auto = _legacy_auto_sources()
        sources = {}
        for ticker, pos in positions.items():
            explicit = pos.get('entry_source')
            if explicit in ('auto', 'manual'):
                sources[ticker] = explicit
            else:
                sources[ticker] = 'auto' if _legacy_auto_position(pos, active_auto.get(ticker)) else 'manual'

        def remove_record(row):
            explicit = row.get('entry_source') or (row.get(None) or [''])[0]
            if explicit in ('auto', 'manual'):
                return explicit == source
            ticker = row.get('ticker')
            side = {'롱': 'long', '숏': 'short'}.get(row.get('direction'), row.get('direction'))
            entered = datetime.strptime(row['entry_time'], '%Y-%m-%d %H:%M:%S')
            pos = positions.get(ticker)
            if pos and side == pos['position_type']:
                original = pos['entry_time'].replace(microsecond=0)
                if entered == original or (not row.get('exit_time') and entered >= original):
                    return sources[ticker] == source
            if '(수동)' in row.get('type', ''):
                return source == 'manual'
            stamp = entered.timestamp()
            is_auto = any(-30 <= ack - stamp <= 180 for ack in historic_auto.get((ticker, side), ()))
            return is_auto == (source == 'auto')

        kept_history = [row for row in trade_history if not remove_record(row)]
        disk_history = []
        try:
            with open(HISTORY_FILE, encoding='utf-8', newline='') as f:
                disk_history = list(csv.DictReader(f))
        except FileNotFoundError:
            pass
        kept_disk = [row for row in disk_history if not remove_record(row)]
        kept_positions = {ticker: pos for ticker, pos in positions.items() if sources[ticker] != source}
        removed = len(positions) - len(kept_positions)
        deleted = max(len(trade_history) - len(kept_history), len(disk_history) - len(kept_disk))
        refund = sum(positions[ticker]['amount'] for ticker in sources if sources[ticker] == source)
        if not removed and not deleted:
            return True, '초기화할 포지션이나 거래 기록이 없습니다'
        history_rows = [HISTORY_FIELDS]
        for row in kept_disk:
            history_rows.append([row.get(key, '') if key != 'entry_source'
                                 else row.get(key) or (row.get(None) or [''])[0] for key in HISTORY_FIELDS])
        next_balance = round(balance + refund, 2)
        _write_reset_file(POSITION_RESET_JOURNAL,
                          [list(_account_rows(next_balance, kept_positions)), history_rows], journal=True)
        _recover_position_reset()
    except (OSError, ValueError, TypeError, KeyError) as e:
        if os.path.exists(POSITION_RESET_JOURNAL):
            return False, f'저장 중 오류가 발생했습니다. 서버가 리셋을 복구 중입니다: {e}'
        return False, f'부분 리셋 실패: {e}'
    with data_lock:
        positions.clear()
        positions.update(kept_positions)
        trade_history[:] = kept_history
        balance = next_balance
    return True, f'포지션 {removed}개 및 거래 기록 {deleted}건 삭제 · 증거금 ${refund:,.2f} 현금 잔고로 반환'


def srv_set_interval(interval):
    """이전 클라이언트의 기준봉 요청에도 고정 계산 간격을 유지한다."""
    interval = (interval or "").strip().lower()
    return interval == CANDLE_INTERVAL, f"점수와 자동진입 기준봉은 {CANDLE_INTERVAL}로 고정입니다"

def srv_set_margin_mode(mode):
    """
    마진 모드를 전환한다 (cross/isolated). 클라이언트 버튼이 여기로 명령을 보낸다.
      cross(크로스)   : 포지션 손실이 -100%를 넘어도 계좌 총자산이 버티면 청산 안 함
      isolated(격리)  : 포지션별로 배정 증거금의 90% 손실 시 그 포지션만 즉시 강제청산
    보유 포지션이 있어도 전환은 즉시 되고, 다음 강제청산 감시 사이클(1초)부터 새 방식 적용.
    """
    global CROSS_MARGIN_MODE
    mode = (mode or "").strip().lower()
    if mode not in ("cross", "isolated"):
        return False, f"지원하지 않는 마진 모드: {mode} (허용: cross, isolated)"
    new_val = (mode == "cross")
    if new_val == CROSS_MARGIN_MODE:
        return True, f"이미 {mode} 모드입니다"
    CROSS_MARGIN_MODE = new_val
    label = "크로스 마진" if new_val else "격리 마진"
    return True, f"{label} 모드로 전환했습니다"

# ============================================================
# 지표 리포트 PDF — 현재 score_cache 스냅샷 기준 Long/Short Top10 + 전체 지표 설명.
# fpdf2 필요 (pip install fpdf2). 영문/Helvetica만 사용 — fpdf2 기본 폰트는 한글을
# 지원 안 해서, 한글을 쓰려면 별도 TTF를 add_font로 넣어야 하는데 그러면 서버
# 기기마다 폰트 파일을 챙겨야 하는 번거로움이 생겨서 이번에도 영문으로 유지했다.
# ============================================================

def _report_fmt_price(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "N/A"
    if v == 0:
        return "N/A"
    return f"{v:,.4f}" if abs(v) < 1 else f"{v:,.2f}"

def _report_fmt_num(v, decimals=1, signed=True):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "N/A"
    fmt = f"{{:+,.{decimals}f}}" if signed else f"{{:,.{decimals}f}}"
    return fmt.format(v)

_REPORT_INDICATORS = [
    ("Price(USD)", lambda r: _report_fmt_price(r.get('price_usd'))),
    ("RSI", lambda r: _report_fmt_num(r.get('rsi', 0), 1, False)),
    ("RSI Delta", lambda r: _report_fmt_num(r.get('rsi_delta', 0), 1)),
    ("VolZ", lambda r: _report_fmt_num(r.get('vol_z', 0), 1)),
    ("BB%", lambda r: _report_fmt_num(r.get('bb_percent', 0), 0, False)),
    ("CVD(level)", lambda r: _report_fmt_num(r.get('cvd', 0), 2)),
    ("CVD Diff", lambda r: _report_fmt_num(r.get('cvd_diff', 0), 2)),
    ("ATR%", lambda r: _report_fmt_num(r.get('atr_pct', 0), 2, False)),
    ("OI Delta%", lambda r: _report_fmt_num(r.get('oi_change_pct', 0), 2)),
    ("30m Delta%", lambda r: _report_fmt_num(r.get('chg_30m', 0), 2)),
    ("L/S", lambda r: f"{r['ls_ratio']:.2f}" if r.get('ls_ratio') else "N/A"),
    ("Ext%", lambda r: _report_fmt_num(r.get('extension_pct', 0), 2)),
    ("Funding%", lambda r: _report_fmt_num(r.get('funding', 0), 3)),
    ("24h Volume(M)", lambda r: f"{r.get('vol_24h_m', 0):,.0f}"),
    ("EMA20", lambda r: _report_fmt_price(r.get('ema20'))),
    ("EMA60", lambda r: _report_fmt_price(r.get('ema60'))),
    ("EMA120", lambda r: _report_fmt_price(r.get('ema120'))),
    ("ema_l", lambda r: str(r.get('components', {}).get('ema_l', 0))),
    ("ema_s", lambda r: str(r.get('components', {}).get('ema_s', 0))),
    ("pp_l", lambda r: str(r.get('components', {}).get('pp_l', 0))),
    ("pp_s", lambda r: str(r.get('components', {}).get('pp_s', 0))),
    ("cvd_l", lambda r: str(r.get('components', {}).get('cvd_l', 0))),
    ("cvd_s", lambda r: str(r.get('components', {}).get('cvd_s', 0))),
    ("oi_sc", lambda r: str(r.get('components', {}).get('oi_sc', 0))),
    ("m30_l", lambda r: str(r.get('components', {}).get('m30_l', 0))),
    ("m30_s", lambda r: str(r.get('components', {}).get('m30_s', 0))),
    ("volz_sc", lambda r: str(r.get('components', {}).get('volz_sc', 0))),
    ("liquidity_sc", lambda r: str(r.get('components', {}).get('liquidity_sc', 0))),
]

_REPORT_DESCRIPTIONS = [
    ("Price(USD)", "Binance futures last traded price (USD). N/A if not listed on Binance."),
    ("RSI", "Relative Strength Index (0-100). 70+ overbought, 30- oversold."),
    ("RSI Delta", "RSI change vs. 5 candles ago. A large value means a sharp move just happened."),
    ("VolZ", "Volume Z-score vs. the last 20-candle average. Higher means volume has already spiked."),
    ("BB%", "Price position within Bollinger Bands (0-100%). 0=lower band, 100=upper band."),
    ("CVD(level)", "Cumulative Volume Delta, running total (OHLCV-estimated). + means net buy pressure so far."),
    ("CVD Diff", "CVD change over the last CVD_WINDOW_CANDLES candles. Used as the 'cvd_1h' proxy in scoring."),
    ("ATR%", "Average True Range on the current base candle (% of price). Feeds the liquidity filter."),
    ("OI Delta%", "Open Interest change rate over the last base candle. Used raw (no direction gating) in v3."),
    ("30m Delta%", "Price change over the last 30 minutes, independent of the base candle interval."),
    ("L/S", "Binance-wide account long/short ratio. Display only in Long/Short Score v3 (used in the accumulation/distribution scoring instead)."),
    ("Ext%", "How far price has already moved over the last 10 candles (%). Not used directly in v3 scoring, shown for reference."),
    ("Funding%", "Funding rate (%). Display only - not used in any score as of v3."),
    ("24h Volume(M)", "24h cumulative trading value (millions KRW). Feeds the liquidity filter."),
    ("EMA20/60/120", "Exponential moving averages on the base candle. EMA20>60>120 = uptrend alignment."),
    ("ema_l / ema_s", "Long/Short Score component (max 20): EMA20/60/120 triple-alignment check. "
                       "Full marks = perfect alignment + price above EMA20, partial = pullback zone, 0 = reverse alignment."),
    ("pp_l / pp_s", "Long/Short Score component (max 20): combined RSI+BB% price-position condition."),
    ("cvd_l / cvd_s", "Long/Short Score component (max 15): CVD direction match (full/partial/none)."),
    ("oi_sc", "Long/Short Score component (max 15). Raw OI 1h change-rate tier, direction-agnostic in v3 - "
              "the same value is added to both the long and short totals (no price-direction gating)."),
    ("m30_l / m30_s", "Long/Short Score component (max 15): 30-minute momentum tier (healthy range scores highest, overheated range is penalized)."),
    ("volz_sc", "Long/Short Score component (max 15, shared by long/short): VolZ tier."),
    ("liquidity_sc", "Long/Short Score component (max 5, shared): ATR + 24h volume liquidity pass/fail filter."),
]

def _wrap_text_to_lines(text, max_chars):
    """
    직접 줄바꿈 계산. multi_cell()의 자동 줄바꿈이 일부 fpdf2 버전/환경에서
    글자 몇 개만 그리고 멈추는 버그가 확인돼서, 그 기능 자체를 안 쓰고
    파이썬에서 미리 줄을 나눈 뒤 cell()로 한 줄씩 그린다.
    """
    words = text.split()
    lines = []
    cur = ""
    for w in words:
        candidate = (cur + " " + w).strip()
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]

def _report_draw_table(pdf, rows, title):
    full_w = pdf.w - pdf.l_margin - pdf.r_margin
    pdf.set_font('Helvetica', 'B', 14)
    pdf.cell(full_w, 8, title, ln=1)
    pdf.ln(1)
    if not rows:
        pdf.set_font('Helvetica', '', 10)
        pdf.cell(full_w, 6, "(no data)", ln=1)
        return
    n_cols = len(rows)
    label_w = 32
    col_w = max((full_w - label_w) / n_cols, 18)
    row_h = 5

    pdf.set_font('Helvetica', 'B', 8)
    pdf.set_x(pdf.l_margin)
    pdf.cell(label_w, row_h, "Indicator", border=1)
    for r in rows:
        txt = str(r.get('ticker', ''))[:10]
        pdf.cell(col_w, row_h, txt, border=1, align='C')
    pdf.ln(row_h)

    pdf.set_font('Helvetica', '', 7)
    for label, fn in _REPORT_INDICATORS:
        pdf.set_x(pdf.l_margin)
        pdf.cell(label_w, row_h, label, border=1)
        for r in rows:
            try:
                val = str(fn(r))
            except Exception:
                val = "N/A"
            pdf.cell(col_w, row_h, val[:16], border=1, align='C')
        pdf.ln(row_h)

def srv_generate_report(save_dir=None):
    """
    서버가 들고 있는 현재 스코어 스냅샷으로 지표 리포트(PDF)를 만든다.
    롱/숏 컷으로 Top10씩 뽑던 예전 방식 대신, 바이낸스에 상장된 코인 전부를 티커 이름순으로
    정렬해서 10개씩 나눠 페이지를 채운다(사전 랭킹/필터링 없음 — Grok 등 후속 분석이
    점수에 의해 이미 걸러지지 않은 원본을 보게 하려는 목적).
    save_dir을 안 주면 REPORT_SAVE_DIR(기본: 안드로이드 공용 문서함)에 저장한다.
    각 섹션(표 페이지들/설명)을 개별 try/except로 감싸서, 한 섹션에서 에러가 나도 나머지는
    최대한 정상적으로 만들어 저장한다(전부 날리지 않음).
    """
    try:
        from fpdf import FPDF
    except ImportError:
        return False, "fpdf2가 설치되어 있지 않습니다 (pip install fpdf2)"
    with score_lock:
        snap = {t: dict(r) for t, r in score_cache.items()}
    if not snap:
        return False, "아직 점수 데이터가 없습니다 (서버가 막 켜졌으면 잠시 후 다시 시도)"

    # 바이낸스 상장된 코인만(price_usd 있음), 티커 이름순 정렬
    rows = [r for r in snap.values() if r.get('price_usd')]
    rows.sort(key=lambda r: r.get('ticker', ''))
    if not rows:
        return False, "바이낸스 상장 코인 중 점수 데이터가 없습니다"

    PAGE_SIZE = 10
    pages = [rows[i:i + PAGE_SIZE] for i in range(0, len(rows), PAGE_SIZE)]
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    out_dir = save_dir or REPORT_SAVE_DIR
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception as e:
        return False, f"저장 경로를 만들 수 없습니다: {out_dir} ({e})"

    try:
        pdf = FPDF(orientation='L', unit='mm', format='A3')
        pdf.set_margins(10, 10, 10)
        pdf.set_auto_page_break(True, margin=10)
        warnings = []

        for i, page_rows in enumerate(pages, start=1):
            try:
                pdf.add_page()
                _report_draw_table(pdf, page_rows,
                                    f"Indicator Report - {i}/{len(pages)} ({ts}, alphabetical, Binance-listed only)")
            except Exception as e:
                warnings.append(f"{i}페이지 실패: {e}")
                print(f"⚠️ 리포트 {i}페이지 생성 실패(건너뜀): {e}")

        try:
            full_w = pdf.w - pdf.l_margin - pdf.r_margin
            pdf.add_page()
            pdf.set_font('Helvetica', 'B', 14)
            pdf.cell(full_w, 8, f"Indicator Descriptions ({len(_REPORT_DESCRIPTIONS)} items)", ln=1)
            pdf.ln(2)
            skipped_items = 0
            # 9pt Helvetica 기준 400mm 너비에 대략 165자 정도 들어간다. 여유 있게 140자로 줄바꿈.
            wrap_chars = 140
            for name, desc in _REPORT_DESCRIPTIONS:
                try:
                    pdf.set_x(pdf.l_margin)
                    pdf.set_font('Helvetica', 'B', 10)
                    pdf.cell(full_w, 5, f"- {name}", ln=1)
                    pdf.set_font('Helvetica', '', 9)
                    for line in _wrap_text_to_lines(desc, wrap_chars):
                        pdf.set_x(pdf.l_margin)
                        pdf.cell(full_w, 5, line, ln=1)
                    pdf.ln(1)
                except Exception as e:
                    skipped_items += 1
                    print(f"⚠️ 리포트 설명 항목 '{name}' 건너뜀: {e}")
            if skipped_items:
                warnings.append(f"설명 {skipped_items}/{len(_REPORT_DESCRIPTIONS)}개 항목 건너뜀")
        except Exception as e:
            warnings.append(f"설명 페이지 전체 실패: {e}")
            print(f"⚠️ 리포트 설명 페이지 생성 실패(건너뜀): {e}")

        fname = f"indicator_report_{datetime.now():%Y%m%d_%H%M%S}.pdf"
        path = os.path.join(out_dir, fname)
        pdf.output(path)
        if warnings:
            return True, f"리포트 생성 완료(일부 누락): {path}\n" + " / ".join(warnings)
        return True, f"리포트 생성 완료: {path}"
    except Exception as e:
        return False, f"리포트 생성 실패: {e}"

def srv_set_report_dir(new_dir):
    """PDF 리포트 저장 경로를 바꾼다. 실제로 쓸 수 있는 폴더인지(생성+쓰기 테스트) 확인 후 반영."""
    global REPORT_SAVE_DIR
    new_dir = (new_dir or "").strip()
    if not new_dir:
        return False, "경로가 비어있습니다"
    try:
        os.makedirs(new_dir, exist_ok=True)
        test_path = os.path.join(new_dir, ".write_test")
        with open(test_path, 'w') as f:
            f.write("ok")
        os.remove(test_path)
    except Exception as e:
        return False, f"이 경로에 쓸 수 없습니다: {new_dir} ({e})"
    REPORT_SAVE_DIR = new_dir
    return True, f"리포트 저장 경로를 변경했습니다: {new_dir}"

def srv_get_candles(ticker, interval=None, exchange='bithumb'):
    """
    포지션 카드에서 티커 이름을 클릭하면 뜨는 차트 팝업용 데이터를 만든다.
    클라이언트에 matplotlib 같은 무거운 그래픽 라이브러리를 안 얹으려고(Termux에서
    계속 패키지 설치로 고생했던 걸 감안), 서버가 캔들+지표 원본을 CSV로만 내려주고
    실제 그리기는 클라이언트가 Tkinter Canvas로 직접 한다.
    RSI/RSI Delta/EMA20·60·120/볼린저밴드를 같이 계산해서 넣어준다.
    exchange='upbit'이면 업비트 캔들로 조회한다.
    """
    ticker = (ticker or "").strip().upper()
    if not ticker:
        return False, "티커 없음"
    interval = interval if interval in CHART_INTERVALS else CANDLE_INTERVAL
    try:
        if exchange == 'upbit':
            df = fetch_candlestick_upbit(ticker, chart_intervals=interval)
        elif exchange == 'binance':  # [2026-11-23] 바이낸스 탭
            df = fetch_candlestick_binance(ticker, chart_intervals=interval)
        else:
            df = fetch_candlestick(ticker, chart_intervals=interval)
    except Exception as e:
        return False, f"캔들 조회 실패: {e}"
    if df is None or len(df) == 0:
        return False, f"{ticker} 캔들 데이터를 못 가져왔습니다"
    try:
        df['RSI'] = calculate_rsi(df)
        df['RSI_Delta'] = df['RSI'].diff()
        df['EMA20'] = df['close'].ewm(span=20, adjust=False).mean()
        df['EMA60'] = df['close'].ewm(span=60, adjust=False).mean()
        df['EMA120'] = df['close'].ewm(span=120, adjust=False).mean() if len(df) >= 30 else np.nan
        bb_mid = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        df['BB_UPPER'] = bb_mid + bb_std * 2
        df['BB_MID'] = bb_mid
        df['BB_LOWER'] = bb_mid - bb_std * 2
    except Exception as e:
        return False, f"지표 계산 실패: {e}"
    path = os.path.join(SCRIPT_DIR, f"chart_{ticker}.csv")
    cols = ['open', 'high', 'low', 'close', 'RSI', 'RSI_Delta',
            'EMA20', 'EMA60', 'EMA120', 'BB_UPPER', 'BB_MID', 'BB_LOWER']
    try:
        out_df = df.tail(150)[cols].copy()
        # [2026-12-15 사용자 요청] 차트 금액을 달러로 표시 — 클라이언트가 이 값으로 나눔(바이낸스 캔들은 이미 달러)
        out_df['krw_per_usd'] = 1.0 if exchange == 'binance' else get_usd_krw_rate()
        out_df.index.name = 'timestamp'  # 클라이언트가 x축 날짜 라벨(mm.dd)에 쓸 수 있게 이름 고정
        out_df.to_csv(path)
    except Exception as e:
        return False, f"차트 데이터 저장 실패: {e}"
    return True, f"차트 데이터 준비 완료 ({interval}): {path}"

# ============================================================
# [2026-12-17] 모의 계좌 비용 정산: 실제 펀딩비 + 수수료 포함 순손익 (계산식은 paper_accounting.py)
#   끄려면 PAPER_FUNDING = False (수수료 포함 기록은 그대로)
# ============================================================
PAPER_FUNDING = True
_funding_results = queue.Queue()
_funding_worker = [None]
_funding_next_try = [0.0]


def _now_ms():
    return int(time.time() * 1000)


def _funding_fetch(ticker, start_ms, end_ms, timeout=4):
    """공개 펀딩 이력. 실패하면 None (0원으로 확정하지 않음)."""
    try:
        r = requests.get(BINANCE_FAPI + "/fapi/v1/fundingRate", timeout=timeout,
                         params={"symbol": _binance_symbol(ticker), "startTime": start_ms + 1,
                                 "endTime": end_ms, "limit": 1000})
        if r.status_code in (418, 429):
            _funding_next_try[0] = time.time() + float(r.headers.get("Retry-After") or 120)
            return None
        r.raise_for_status()
        data = r.json()
        return data if isinstance(data, list) and len(data) < 1000 else None
    except Exception as e:
        print(f"[펀딩] {ticker} 조회 실패: {e}")
        return None


def _apply_funding(ticker, pos, events, end_ms):
    """account_loop 스레드에서만 호출. 잔고·포지션 누계·정산 시각을 같이 바꾸고 저장."""
    global balance
    qty = pos['amount'] * pos['leverage'] / pos['entry_price']
    cash, checked, count, estimated = settle_events(
        events, pos['position_type'], qty, pos['funding_ms'], end_ms,
        fallback_mark=_pos_current_price(ticker, pos) or pos['entry_price'])
    pos['funding_ms'] = checked
    if estimated:
        pos['funding_incomplete'] = True
    if count:
        balance = max(0, balance + cash)
        pos['funding_cash'] = pos.get('funding_cash', 0.0) + cash
        save_to_csv()
        print(f"[펀딩] {ticker} {count}건 정산 ${cash:+,.4f}")


def _funding_eligible(pos):
    return (PAPER_FUNDING and pos.get('price_currency', 'usd') == 'usd'
            and pos.get('entry_price', 0) > 0 and pos.get('amount', 0) > 0)


def _settle_funding_now(ticker, pos):
    """추가진입·청산 직전 동기 정산. 정시를 안 넘겼으면 조회하지 않는다."""
    if not _funding_eligible(pos):
        return
    pos.setdefault('funding_ms', _now_ms())
    now = _now_ms()
    if now // HOUR_MS <= pos['funding_ms'] // HOUR_MS:
        return
    events = None
    if time.time() >= _funding_next_try[0]:
        events = _funding_fetch(ticker, pos['funding_ms'], now)
    if events is None:
        pos['funding_incomplete'] = True
        return
    try:
        _apply_funding(ticker, pos, events, now)
    except Exception as e:
        pos['funding_incomplete'] = True
        print(f"[펀딩] {ticker} 정산 실패: {e}")
        return
    if funding_due(pos['funding_ms'], now + PUBLISH_GRACE_MS):
        pos['funding_incomplete'] = True  # 방금 지난 정시분이 아직 공개 전일 수 있음


def check_funding():
    """account_loop에서 매초 호출. HTTP는 작업 스레드, 잔고 변경은 여기서."""
    while True:
        try:
            ticker, start_ms, end_ms, events = _funding_results.get_nowait()
        except queue.Empty:
            break
        pos = positions.get(ticker)
        if events is None or not pos or pos.get('funding_ms') != start_ms or not _funding_eligible(pos):
            continue  # 그 사이 청산·재진입·정산됐으면 버리고 다음에 다시 조회
        try:
            _apply_funding(ticker, pos, events, end_ms)
        except Exception as e:
            print(f"[펀딩] {ticker} 정산 실패: {e}")
    worker = _funding_worker[0]
    if (worker and worker.is_alive()) or time.time() < _funding_next_try[0]:
        return
    now = _now_ms()
    jobs = []
    for ticker, pos in positions.items():
        if not _funding_eligible(pos):
            continue
        pos.setdefault('funding_ms', now)
        if funding_due(pos['funding_ms'], now):
            jobs.append((ticker, pos['funding_ms']))
    if not jobs:
        return
    _funding_next_try[0] = time.time() + 60

    def run():
        for ticker, start_ms in jobs:
            end_ms = _now_ms()
            _funding_results.put((ticker, start_ms, end_ms, _funding_fetch(ticker, start_ms, end_ms, timeout=8)))
            time.sleep(0.4)

    _funding_worker[0] = threading.Thread(target=run, daemon=True)
    _funding_worker[0].start()


def _exit_fee(pos, amount, exit_price):
    """청산 수수료 = 청산 수량 x 청산 체결가 x 요율."""
    fx_ratio = 1.0
    if pos.get('price_currency') == 'krw':
        close_fx = get_usd_krw_rate()
        fx_ratio = (pos.get('entry_fx_rate') or close_fx) / close_fx
    return exit_commission(amount * pos.get('leverage', 1), pos.get('entry_price', 0), exit_price, FEE_RATE, fx_ratio)


def _close_report(pos, fraction, price_pnl, exit_fee):
    """(순손익, 기록용 분해값). 진입 수수료·펀딩은 청산 비율만큼 배분."""
    entry_part = pos.get('entry_fee', 0) * fraction
    funding_part = pos.get('funding_cash', 0.0) * fraction
    status = '' if not _funding_eligible(pos) else ('incomplete' if pos.get('funding_incomplete') else 'ok')
    return price_pnl - exit_fee - entry_part + funding_part, {
        'price_pnl': round(price_pnl, 4), 'entry_commission': round(entry_part, 4),
        'exit_commission': round(exit_fee, 4), 'funding_cashflow': round(funding_part, 4),
        'funding_status': status}


def srv_open(ticker, position_type, amount_won, leverage, exchange='bithumb', force=False, entry_source='manual',
             *, loss_add_mark=None):
    """[2026-07-26 변경] 바이낸스 미상장 코인도 거래 가능하게 확장했다. 바이낸스 USD가
    없으면 그 거래소(빗썸/업비트)의 KRW 시세로 대신 체결한다 — 증거금(amount_won)은
    지금까지와 동일하게 USD로 결제되고, 포지션의 진입가/현재가/미실현손익은 KRW로
    추적되다가(포지션 탭에 원화로 표시), 청산할 때만 그 시점 환율(전날 종가 기준,
    get_usd_krw_rate)로 원화 손익을 달러로 환산해서 계좌 잔고에 반영한다."""
    global balance
    if not ticker: return False, "티커 없음"
    existing = positions.get(ticker)
    if existing and entry_source == 'auto':
        return False, "이미 보유 중인 종목 — 자동진입 건너뜀"
    if existing and existing.get('position_type') != position_type:
        return False, "반대 방향 포지션이 이미 있습니다 (먼저 청산 후 진입하세요)"
    if loss_add_mark is not None and (not existing or existing.get('loss_added')):
        return False, "추가 진입 대상 없음"
    if amount_won <= 0: return False, "금액이 올바르지 않습니다"
    if leverage <= 0: leverage = DEFAULT_LEVERAGE
    if force and position_type == "long":
        why, leverage = _long_force_check(ticker, exchange, leverage)
        if why:
            return False, why
    entry_fee = (amount_won * leverage) * FEE_RATE
    total_cost = amount_won + entry_fee
    # [2026-11-21 추가] force=True(클라 '자동진입' 체크박스의 open_force 명령)면 잔고·유지증거금
    # 확인을 건너뛰고 무조건 진입한다. 잔고는 마이너스까지 내려갈 수 있다(아래 0 클램프도 건너뜀).
    if balance < total_cost and not force:
        return False, f"잔고 부족 (현재 ${balance:,.2f})"
    if CROSS_MARGIN_MODE and not force:
        # 진입 직후 남는 여유현금이 유지증거금(전체 포지션 명목가치×비율)보다 적으면
        # 가격이 1도 안 움직여도(수수료/슬리피지만으로) 바로 청산되는 상황이 생긴다.
        # 그런 무리한 진입은 미리 막는다. (existing_notional엔 지금 물타기하려는 티커의
        # 기존 포지션도 이미 포함돼있고, new_notional은 이번에 '추가'하는 물량만이라 합산하면 정확하다.)
        existing_notional = sum(p.get('amount', 0) * p.get('leverage', 1) for p in positions.values())
        new_notional = amount_won * leverage
        required = (existing_notional + new_notional) * CROSS_MARGIN_MAINTENANCE_RATIO
        free_after = balance - total_cost
        if free_after < required:
            return False, (f"진입 직후 청산 위험 — 여유현금 ${free_after:,.2f}이 유지증거금 ${required:,.2f}보다 적습니다 "
                            f"(명목가치 ${new_notional:,.2f}, 유지증거금 {CROSS_MARGIN_MAINTENANCE_RATIO*100:.1f}%). "
                            f"증거금을 늘리거나 레버리지를 낮추세요.")
    with data_lock:
        current_price_usd = latest_prices_usd.get(ticker, 0)
        current_price_krw = latest_prices_upbit.get(ticker, 0) if exchange == 'upbit' else latest_prices.get(ticker, 0)
    if loss_add_mark is not None:
        current_price = loss_add_mark
        price_currency = existing.get('price_currency', 'usd')
        fx_rate = existing.get('entry_fx_rate')
    elif current_price_usd > 0:
        price_currency = 'usd'
        current_price = current_price_usd
        fx_rate = None
    elif current_price_krw > 0:
        price_currency = 'krw'
        current_price = current_price_krw
        fx_rate = get_usd_krw_rate()
    else:
        return False, "시세 없음 (바이낸스에도, 해당 거래소 KRW 시세에도 가격이 없습니다)"
    if force and position_type == "long":
        # 확정봉 이후 실제 체결 시점의 추가 급등/역행도 검사한다.
        with score_lock:
            row = dict({'upbit': score_cache_upbit, 'binance': score_cache_binance}.get(exchange, score_cache).get(ticker) or {})
        ref = (row.get('_long_meta') or {}).get('close', 0)
        live = row.get('price') or 0
        if exchange == 'binance':
            live = current_price_usd
        elif exchange == 'upbit':
            live = latest_prices_upbit.get(ticker, 0)
        else:
            live = latest_prices.get(ticker, 0)
        if not ref or not live or not -LONG_STOP_PCT < (live/ref-1)*100 <= LONG_ENTRY_MAX_R1_PCT:
            return False, "롱 대기: 확정봉 이후 가격 이탈"
    fill_price = current_price * (1 + SLIPPAGE_RATE) if position_type == "long" else current_price * (1 - SLIPPAGE_RATE)
    if existing:
        _settle_funding_now(ticker, existing)  # 수량이 바뀌기 전 구간의 펀딩을 먼저 확정
    new_balance = balance - total_cost
    if new_balance < 0 and not force: new_balance = 0
    # 진입 당시 '유효 점수'(추세추종/매집형 중 더 높은 쪽) 저장 — Predict Score의
    # Level 항목이 "진입 당시 원본 스코어"를 기준으로 하기 때문에 이 시점에 스냅샷을 남긴다.
    # (물타기/불타기로 추가 진입할 땐 최초 진입 점수를 그대로 유지 — Level은 '처음' 판단 기준이라서)
    snap = {'upbit': score_cache_upbit, 'binance': score_cache_binance}.get(exchange, score_cache).get(ticker, {})  # [2026-11-23] 바이낸스 탭
    if position_type == "long":
        entry_score = max(snap.get('long_score', 0), snap.get('prepump_score', 0))
    else:
        entry_score = max(snap.get('short_score', 0), snap.get('preshort_score', 0))

    price_unit = "원" if price_currency == 'krw' else "$"
    price_fmt = (lambda v: f"{v:,.4f}" if v < 1 else f"{v:,.2f}") if price_currency == 'usd' else \
                (lambda v: f"{v:,.6f}" if v < 1 else f"{v:,.2f}")

    if existing:
        # 바이낸스식 물타기/불타기: 명목가치(증거금×레버리지) 가중평균으로 진입가·레버리지를 재계산.
        # (같은 티커면 price_currency도 항상 같다 — 바이낸스 상장 여부가 물타기 중에 바뀌진 않으므로.)
        old_notional = existing['amount'] * existing['leverage']
        add_notional = amount_won * leverage
        combined_notional = old_notional + add_notional
        combined_amount = existing['amount'] + amount_won
        # 동일 증거금이어도 가격이 달라지면 체결 수량은 달라진다. 평균가 = 총 명목금액 / 총 수량
        weighted_entry = merged_entry_price(old_notional, existing['entry_price'], add_notional, fill_price)
        combined_leverage = max(1, round(combined_notional / combined_amount))
        updated = {
            "entry_price": weighted_entry, "amount": combined_amount, "leverage": combined_leverage,
            "position_type": position_type, "entry_time": existing.get('entry_time', datetime.now()),
            "entry_fee": existing.get('entry_fee', 0) + entry_fee,
            "entry_score": existing.get('entry_score', entry_score),  # 최초 진입 시점 점수 유지
            "exchange": exchange, "price_currency": price_currency,
            "entry_fx_rate": existing.get('entry_fx_rate', fx_rate),
            "entry_source": existing.get('entry_source', ''),
            "initial_margin": existing.get('initial_margin', 0),
            "loss_added": existing.get('loss_added', False) or loss_add_mark is not None,
            "funding_ms": existing.get('funding_ms', _now_ms()),
            "funding_cash": existing.get('funding_cash', 0.0),
            "funding_incomplete": existing.get('funding_incomplete', False),
        }
        if loss_add_mark is not None:
            # 잔고·평균가·1회 사용 여부를 한 파일에 함께 확정한다.
            _write_reset_file(DATA_FILE, _account_rows(new_balance, {**positions, ticker: updated}))
        balance = new_balance
        positions[ticker] = updated
        direction = "롱" if position_type == "long" else "숏"
        record = {'type': '자동 물타기' if loss_add_mark is not None else '추가진입', 'ticker': ticker, 'direction': direction,
                              'amount': amount_won, 'leverage': leverage, 'entry_price': fill_price,
                              'exit_price': 0, 'pnl': 0, 'pnl_rate_pct': 0,
                              'entry_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'exit_time': '',
                              'entry_source': existing.get('entry_source', '')}
        trade_history.append(record)
        if loss_add_mark is not None:
            append_history_csv(record)
        else:
            save_to_csv()
        return True, (f"{ticker} {direction} 추가진입 @ {price_unit}{price_fmt(fill_price)} "
                       f"(평균단가 {price_unit}{price_fmt(weighted_entry)}, 합계 ${combined_amount:,.2f}/{combined_leverage}x)")

    balance = new_balance
    positions[ticker] = {
        "entry_price": fill_price, "amount": amount_won, "leverage": leverage,
        "position_type": position_type, "entry_time": datetime.now(), "entry_fee": entry_fee,
        "entry_score": entry_score, "exchange": exchange, "price_currency": price_currency,
        "entry_fx_rate": fx_rate,
        "entry_source": entry_source,
        "initial_margin": amount_won,
        "funding_ms": _now_ms(), "funding_cash": 0.0,
    }
    direction = "롱" if position_type == "long" else "숏"
    trade_history.append({'type': '진입', 'ticker': ticker, 'direction': direction,
                          'amount': amount_won, 'leverage': leverage, 'entry_price': fill_price,
                          'exit_price': 0, 'pnl': 0, 'pnl_rate_pct': 0,
                          'entry_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'exit_time': '',
                          'entry_source': entry_source})
    save_to_csv()
    note = "" if price_currency == 'usd' else f" (바이낸스 미상장 — {exchange} KRW시세 기준, 환율 {fx_rate:,.1f}원)"
    return True, f"{ticker} {direction} 진입 @ {price_unit}{price_fmt(fill_price)}{note}"

def _calc_liq_price_preview(entry_price, leverage, position_type):
    """
    [2026-07-21 추가] 격리마진 기준(배정 증거금의 90% 소진 시점) 청산가 미리보기.
    _check_isolated_liquidation()의 실제 청산 조건(pnl <= -amt*0.9)을 역산한 것과 동일한
    공식이라 화면에 보여주는 값과 실제 청산 로직이 항상 일치한다.
    CROSS_MARGIN_MODE(기본 켜짐)에서는 실제 청산 시점이 계좌 전체 상황(다른 포지션 손익
    포함)에 따라 달라지므로, 이 값은 "이 포지션 하나만 격리했을 때"의 참고용 근사치다.
    """
    try:
        if entry_price <= 0 or leverage <= 0:
            return 0.0
        LIQ_RATIO = 0.9
        if position_type == 'long':
            return entry_price * (1 - LIQ_RATIO / leverage)
        else:
            return entry_price * (1 + LIQ_RATIO / leverage)
    except Exception:
        return 0.0

def srv_open_manual(ticker, position_type, entry_price, amount_won, leverage, exchange='bithumb'):
    """
    [2026-07-21 추가] "빠른 입력" — 실제 거래소(바이낸스 등)에서 이미 체결한 포지션을
    페이퍼 계좌에 똑같이 옮겨 등록하고 싶을 때 쓴다. srv_open과 로직은 거의 동일하지만
    딱 하나 다르다: 진입가를 그 순간 라이브 시세에서 가져오는 게 아니라 사용자가 입력한
    값을 그대로 쓴다(이미 실제로 체결된 가격이므로 슬리피지도 적용 안 함). 수수료 계산·
    유지증거금 안전장치·물타기 시 가중평균 로직은 srv_open과 완전히 동일하게 적용해서
    회계가 서로 안 어긋나게 한다.
    """
    global balance
    if not ticker: return False, "티커 없음"
    existing = positions.get(ticker)
    if existing and existing.get('position_type') != position_type:
        return False, "반대 방향 포지션이 이미 있습니다 (먼저 청산 후 진입하세요)"
    if amount_won <= 0: return False, "투입금액이 올바르지 않습니다"
    if entry_price <= 0: return False, "진입가가 올바르지 않습니다"
    if leverage <= 0: leverage = DEFAULT_LEVERAGE
    entry_fee = (amount_won * leverage) * FEE_RATE
    total_cost = amount_won + entry_fee
    if balance < total_cost:
        return False, f"잔고 부족 (현재 ${balance:,.2f}, 필요 ${total_cost:,.2f} — 증거금 ${amount_won:,.2f}+수수료 ${entry_fee:,.2f})"
    if CROSS_MARGIN_MODE:
        existing_notional = sum(p.get('amount', 0) * p.get('leverage', 1) for p in positions.values())
        new_notional = amount_won * leverage
        required = (existing_notional + new_notional) * CROSS_MARGIN_MAINTENANCE_RATIO
        free_after = balance - total_cost
        if free_after < required:
            return False, (f"진입 직후 청산 위험 — 여유현금 ${free_after:,.2f}이 유지증거금 ${required:,.2f}보다 적습니다 "
                            f"(명목가치 ${new_notional:,.2f}, 유지증거금 {CROSS_MARGIN_MAINTENANCE_RATIO*100:.1f}%). "
                            f"증거금을 늘리거나 레버리지를 낮추세요.")
    fill_price = entry_price  # 라이브 시세 대신 사용자가 준 실제 체결가 그대로 사용
    if existing:
        _settle_funding_now(ticker, existing)
    balance -= total_cost
    if balance < 0: balance = 0
    snap = {'upbit': score_cache_upbit, 'binance': score_cache_binance}.get(exchange, score_cache).get(ticker, {})  # [2026-11-23] 바이낸스 탭
    if position_type == "long":
        entry_score = max(snap.get('long_score', 0), snap.get('prepump_score', 0))
    else:
        entry_score = max(snap.get('short_score', 0), snap.get('preshort_score', 0))
    direction = "롱" if position_type == "long" else "숏"

    if existing:
        old_notional = existing['amount'] * existing['leverage']
        add_notional = amount_won * leverage
        combined_notional = old_notional + add_notional
        combined_amount = existing['amount'] + amount_won
        weighted_entry = merged_entry_price(old_notional, existing['entry_price'], add_notional, fill_price)
        combined_leverage = max(1, round(combined_notional / combined_amount))
        positions[ticker] = {
            **existing,
            "entry_price": weighted_entry, "amount": combined_amount, "leverage": combined_leverage,
            "position_type": position_type, "entry_time": existing.get('entry_time', datetime.now()),
            "entry_fee": existing.get('entry_fee', 0) + entry_fee,
            "entry_source": existing.get('entry_source', ''),
            "entry_score": existing.get('entry_score', entry_score),
        }
        liq = _calc_liq_price_preview(weighted_entry, combined_leverage, position_type)
        trade_history.append({'type': '추가진입(수동)', 'ticker': ticker, 'direction': direction,
                              'entry_source': existing.get('entry_source', ''),
                              'amount': amount_won, 'leverage': leverage, 'entry_price': fill_price,
                              'exit_price': 0, 'pnl': 0, 'pnl_rate_pct': 0,
                              'entry_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'exit_time': ''})
        save_to_csv()
        pfmt = f"{weighted_entry:,.4f}"
        return True, (f"{ticker} {direction} 추가진입(수동) @ ${fill_price:,.4f} "
                      f"(평균단가 ${pfmt}, 합계 ${combined_amount:,.2f}/{combined_leverage}x, "
                      f"수수료 ${entry_fee:,.2f}, 청산가(격리기준) ${liq:,.4f})")

    positions[ticker] = {
        "entry_price": fill_price, "amount": amount_won, "leverage": leverage,
        "position_type": position_type, "entry_time": datetime.now(), "entry_fee": entry_fee,
        "entry_score": entry_score,
        "initial_margin": amount_won,
        "exchange": exchange,
        "price_currency": 'usd',
        "funding_ms": _now_ms(), "funding_cash": 0.0,
    }
    liq = _calc_liq_price_preview(fill_price, leverage, position_type)
    positions[ticker]['entry_source'] = 'manual'
    trade_history.append({'type': '진입(수동)', 'ticker': ticker, 'direction': direction, 'entry_source': 'manual',
                          'amount': amount_won, 'leverage': leverage, 'entry_price': fill_price,
                          'exit_price': 0, 'pnl': 0, 'pnl_rate_pct': 0,
                          'entry_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'exit_time': ''})
    save_to_csv()
    pfmt = f"{fill_price:,.4f}"
    return True, (f"{ticker} {direction} 진입(수동) @ ${pfmt} "
                  f"(증거금 ${amount_won:,.2f}, 수수료 ${entry_fee:,.2f}, 청산가(격리기준) ${liq:,.4f})")

def srv_close(ticker, expected_entry_time=None, expected_side=None, allow_no_price_drop=True, *, expected_entry_price=0):
    """[2026-07-26 변경] price_currency=='krw'인 포지션(바이낸스 미상장 코인)은 원화 손익을
    청산 시점 환율(get_usd_krw_rate, 전날 종가 기준)로 달러 환산해서 계좌에 반영한다.
    [2026-08-02 추가] 가격 캐시가 순간적으로 비어있는 경우(백그라운드 시세갱신 스레드와의
    타이밍 문제)가 실제로 있어서, 바로 실패 처리하지 않고 0.5초 간격으로 최대 3번
    재시도한다 — 그래도 안 되면 진짜 문제(코인이 리스트에서 빠졌거나 API 문제)로 보고
    실패를 반환한다."""
    global balance
    if ticker not in positions:
        return False, "보유 포지션이 없습니다"
    pos = positions[ticker]
    if expected_entry_time is not None:
        entry_time = pos.get('entry_time')
        if isinstance(entry_time, datetime):
            entry_time = entry_time.strftime('%Y-%m-%d %H:%M:%S')
        if not expected_entry_time or entry_time != expected_entry_time or pos.get('position_type') != expected_side:
            return False, "자동정리 대상의 진입 시각 또는 방향이 다릅니다"
        if expected_entry_price > 0 and not math.isclose(pos['entry_price'], expected_entry_price, rel_tol=1e-9):
            return False, "평균 진입가가 변경됨 — 다음 스냅샷으로 자동정리 재판정"
    price, auto_fixed = _pos_current_price_with_fallback(ticker, pos)
    for _ in range(2):
        if price and price > 0:
            break
        time.sleep(0.5)
        price, auto_fixed2 = _pos_current_price_with_fallback(ticker, pos)
        auto_fixed = auto_fixed or auto_fixed2
    if not price or price <= 0:
        # [2026-11-22 수동, 사용자 요청] 가격을 끝내 못 구하면(코인이 시세 목록에서 빠짐 등) 청산이 영구히 막히므로
        # 포지션을 그냥 지운다 — 증거금은 잔고로 돌려주고(손익 0), 이 포지션의 진입 기록은 지우고, 청산 기록도 안 남김.
        if allow_no_price_drop and DROP_NO_PRICE_ON_CLOSE:
            return _drop_position_no_price(ticker, pos)
        return False, "가격 없음 (잠시 후 다시 시도)"
    # [2026-11-26 수동, 사용자 요청] 정리 슬리피지 — 롱은 더 낮게, 숏은 더 높게 체결된 것으로 계산(진입 SLIPPAGE_RATE와 같은 방식)
    price = price * (1 - EXIT_SLIPPAGE_RATE) if pos['position_type'] == 'long' else price * (1 + EXIT_SLIPPAGE_RATE)
    ptype = pos['position_type']
    is_krw = pos.get('price_currency') == 'krw'
    rate = (price - pos['entry_price']) / pos['entry_price'] if ptype == 'long' else (pos['entry_price'] - price) / pos['entry_price']
    if is_krw:
        entry_fx = pos.get('entry_fx_rate') or get_usd_krw_rate()
        notional_krw = pos['amount'] * pos['leverage'] * entry_fx
        pnl_krw = rate * notional_krw
        close_fx = get_usd_krw_rate()
        raw_pnl = pnl_krw / close_fx
        fx_note = f" [원화손익 {pnl_krw:+,.0f}원 ÷ 환율 {close_fx:,.1f} = 달러 {raw_pnl:+,.2f}]"
    else:
        raw_pnl = rate * pos['amount'] * pos['leverage']
        fx_note = ""
    # 격리마진 모드에서는 포지션 손실이 배정 증거금(amount)을 못 넘도록 -100%에서 바닥을 잡았지만,
    # 크로스 마진 모드에서는 계좌 전체 잔고가 받쳐주므로 -100% 밑으로도 그대로 내려가게 둔다.
    pnl = raw_pnl if CROSS_MARGIN_MODE else max(raw_pnl, -pos['amount'])
    _settle_funding_now(ticker, pos)
    exit_fee = _exit_fee(pos, pos['amount'], price)
    if CROSS_MARGIN_MODE:
        # floor 없이 그대로 반영 — 배정 증거금을 넘는 초과 손실은 계좌 잔고에서 계속 깎인다.
        # 잔고 자체가 마이너스로 표시되는 것만 막는다(최종 안전장치).
        balance += (pos['amount'] + pnl - exit_fee)
        if balance < 0:
            balance = 0
    else:
        balance += max(0, pos['amount'] + pnl - exit_fee)
    direction = "롱" if ptype == "long" else "숏"
    net_pnl, cost_fields = _close_report(pos, 1.0, pnl, exit_fee)
    pnl_rate_pct = round(net_pnl / pos['amount'] * 100, 2) if pos['amount'] > 0 else 0
    record = {'type': '청산', 'ticker': ticker, 'direction': direction,
              'amount': pos['amount'], 'leverage': pos['leverage'],
              'entry_price': pos['entry_price'], 'exit_price': price,
              'pnl': round(net_pnl, 2), 'pnl_rate_pct': pnl_rate_pct, **cost_fields,
              'entry_time': pos['entry_time'].strftime('%Y-%m-%d %H:%M:%S') if isinstance(pos['entry_time'], datetime) else str(pos['entry_time']),
              'exit_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    record['entry_source'] = pos.get('entry_source', '')
    trade_history.append(record)
    append_history_csv(record)
    del positions[ticker]
    save_to_csv()
    fix_note = " [통화표기 자동교정됨 — 진입시 통화 오분류 의심, 손익 재확인 권장]" if auto_fixed else ""
    return True, f"{ticker} {direction} 청산 순손익 ${net_pnl:+,.2f} ({pnl_rate_pct:+.2f}%, 수수료·펀딩 포함){fx_note}{fix_note}"

DROP_NO_PRICE_ON_CLOSE = True   # [2026-11-22 수동, 사용자 요청] 청산 때 가격 없음이면 포지션·진입기록 삭제(증거금은 잔고로 환불). False면 예전처럼 "가격 없음" 실패


def _drop_position_no_price(ticker, pos):
    """[2026-11-22 수동] 가격 없어 청산 못 하는 포지션 삭제. 3초 더 기다려 봐도 가격이 없을 때만.
    증거금(amount)은 잔고(balance)로 그대로 돌려준다(손익·수수료 0). trade_history에서 이 포지션의 진입/추가진입 기록(청산 안 된 것)만 지운다."""
    global balance
    for _ in range(6):
        time.sleep(0.5)
        price, _fx = _pos_current_price_with_fallback(ticker, pos)
        if price and price > 0:
            return False, "가격이 다시 잡힘 — 청산 다시 눌러줘"
    if ticker not in positions:
        return False, "보유 포지션이 없습니다"
    et = pos.get('entry_time')
    et_s = et.strftime('%Y-%m-%d %H:%M:%S') if isinstance(et, datetime) else str(et or '')
    before = len(trade_history)
    trade_history[:] = [r for r in trade_history
                        if not (r.get('ticker') == ticker and not r.get('exit_time')
                                and str(r.get('entry_time', '')) >= et_s[:16])]
    removed = before - len(trade_history)
    amt = pos.get('amount', 0)
    balance += amt   # [2026-11-22 수동, 사용자 요청] 증거금 환불
    del positions[ticker]
    save_to_csv()
    print(f"🗑️ {ticker} 가격 없음 → 포지션 삭제(증거금 ${amt:,.2f} 잔고로 환불, 진입기록 {removed}건 삭제)")
    return True, f"{ticker} 가격 없음 → 포지션 삭제 (증거금 ${amt:,.2f} 환불, 기록 삭제)"


def srv_close_all():
    ok_cnt = 0
    for t in list(positions.keys()):
        ok, _ = srv_close(t)
        if ok: ok_cnt += 1
    return True, f"{ok_cnt}개 포지션 청산 완료"

def srv_close_partial(ticker, fraction):
    """
    포지션의 일부만 청산해서 그만큼의 손익만 현금(balance)으로 확정 반영하고,
    나머지는 계속 띄워둔다. "마진잔고(총자산)에 떠 있는 미실현 이익을 현금으로
    빼고 싶다"는 요청은 실제 거래소에서도 부분청산으로만 가능하다 — 청산 전
    미실현 손익은 실체가 없는 계산값일 뿐이라 그냥 인출할 방법이 없기 때문.
    fraction: 0보다 크고 1 이하 (예: 0.3 = 보유량의 30%만 청산)
    """
    global balance
    if ticker not in positions:
        return False, "보유 포지션이 없습니다"
    try:
        fraction = float(fraction)
    except (TypeError, ValueError):
        return False, "청산 비율이 올바르지 않습니다"
    if not (0 < fraction <= 1):
        return False, "청산 비율은 0~100% 사이여야 합니다"
    if fraction >= 1 - 1e-9:
        return srv_close(ticker)  # 100%는 그냥 전체 청산과 동일 (99.9%는 0.1% 남김)
    pos = positions[ticker]
    price, auto_fixed = _pos_current_price_with_fallback(ticker, pos)
    for _ in range(2):
        if price and price > 0:
            break
        time.sleep(0.5)
        price, auto_fixed2 = _pos_current_price_with_fallback(ticker, pos)
        auto_fixed = auto_fixed or auto_fixed2
    if not price or price <= 0:
        return False, "가격 없음 (잠시 후 다시 시도)"
    # [2026-11-26 수동, 사용자 요청] 정리 슬리피지(부분청산도 같게)
    price = price * (1 - EXIT_SLIPPAGE_RATE) if pos['position_type'] == 'long' else price * (1 + EXIT_SLIPPAGE_RATE)
    ptype = pos['position_type']
    lev = pos['leverage']
    is_krw = pos.get('price_currency') == 'krw'
    realize_amt = pos['amount'] * fraction
    rate = (price - pos['entry_price']) / pos['entry_price'] if ptype == 'long' else (pos['entry_price'] - price) / pos['entry_price']
    if is_krw:
        entry_fx = pos.get('entry_fx_rate') or get_usd_krw_rate()
        notional_krw = realize_amt * lev * entry_fx
        pnl_krw = rate * notional_krw
        raw_pnl = pnl_krw / get_usd_krw_rate()
    else:
        raw_pnl = rate * realize_amt * lev  # pnl은 amount에 선형 비례하므로 realize_amt만큼만 계산
    pnl = raw_pnl if CROSS_MARGIN_MODE else max(raw_pnl, -realize_amt)
    _settle_funding_now(ticker, pos)
    exit_fee = _exit_fee(pos, realize_amt, price)
    settle = realize_amt + pnl - exit_fee
    net_pnl, cost_fields = _close_report(pos, fraction, pnl, exit_fee)
    if CROSS_MARGIN_MODE:
        balance += settle
        if balance < 0:
            balance = 0
    else:
        balance += max(0, settle)
    pos['amount'] -= realize_amt  # 남은 포지션은 같은 entry_price/leverage로 계속 유지
    pos['entry_fee'] = pos.get('entry_fee', 0) * (1 - fraction)
    pos['funding_cash'] = pos.get('funding_cash', 0.0) * (1 - fraction)
    direction = "롱" if ptype == "long" else "숏"
    pnl_rate_pct = round(net_pnl / realize_amt * 100, 2) if realize_amt > 0 else 0
    record = {'type': '부분청산', 'ticker': ticker, 'direction': direction,
              'amount': round(realize_amt, 2), 'leverage': lev,
              'entry_price': pos['entry_price'], 'exit_price': price,
              'pnl': round(net_pnl, 2), 'pnl_rate_pct': pnl_rate_pct, **cost_fields,
              'entry_time': pos['entry_time'].strftime('%Y-%m-%d %H:%M:%S') if isinstance(pos['entry_time'], datetime) else str(pos['entry_time']),
              'exit_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    record['entry_source'] = pos.get('entry_source', '')
    trade_history.append(record)
    append_history_csv(record)
    save_to_csv()
    fix_note = " [통화표기 자동교정됨]" if auto_fixed else ""
    return True, f"{ticker} {direction} {fraction*100:.0f}% 부분청산 순손익 ${net_pnl:+,.2f} → 현금 반영 (잔여 ${pos['amount']:,.2f}){fix_note}"

def _pos_pnl(pos, cur_price):
    """[2026-07-26 변경] price_currency=='krw'인 포지션(바이낸스 미상장 코인)은 cur_price가
    원화 시세로 들어온다는 전제로, 그 포지션의 원화 명목가치(진입 시 환율 기준 고정)에
    대해 손익률을 곱해 원화손익을 구한 뒤, 리스크/청산 판정에 쓸 수 있게 '현재' 환율로
    달러 환산해서 반환한다(실제 계좌 정산은 srv_close에서 청산 시점 환율로 별도 계산 —
    여기 반환값은 어디까지나 강제청산 판정·미실현손익 표시용 추정치)."""
    entry = pos.get('entry_price', 0)
    if entry <= 0 or cur_price <= 0:
        return 0.0
    ptype = pos.get('position_type')
    rate = (cur_price - entry) / entry if ptype == 'long' else (entry - cur_price) / entry
    if pos.get('price_currency') == 'krw':
        entry_fx = pos.get('entry_fx_rate') or get_usd_krw_rate()
        notional_krw = pos.get('amount', 0) * pos.get('leverage', 1) * entry_fx
        pnl_krw = rate * notional_krw
        return pnl_krw / get_usd_krw_rate()
    return rate * pos.get('amount', 0) * pos.get('leverage', 1)


def _pos_current_price(t, pos):
    """포지션의 price_currency에 맞는 '현재가'를 가져온다 — usd면 바이낸스가,
    krw면 해당 거래소(exchange 필드)의 원화 시세."""
    with data_lock:
        if pos.get('price_currency') == 'krw':
            if pos.get('exchange') == 'upbit':
                return latest_prices_upbit.get(t, 0)
            return latest_prices.get(t, 0)
        # [2026-12-09 수정] latest_prices_usd에 없으면 바이낸스 전 종목 시세(latest_prices_binance)로 보충
        return latest_prices_usd.get(t, 0) or latest_prices_binance.get(t, 0)


def _fetch_binance_price_direct(t):
    """[2026-12-09 추가] 캐시에 가격이 없을 때 바이낸스 선물 현재가를 직접 한 번 조회(청산 경로 전용)."""
    try:
        data = _binance_get("/fapi/v1/ticker/price", params={"symbol": _binance_symbol(t)}, timeout=5, retries=1)
        p = float((data or {}).get("price") or 0) if isinstance(data, dict) else 0.0
    except Exception:
        p = 0.0
    if p > 0:
        with data_lock:
            latest_prices_usd[t] = p
            latest_prices_binance[t] = p
    return p


def _pos_current_price_with_fallback(t, pos):
    """[2026-08-02 추가] 진입 시점에 price_currency가 잘못 기록된 경우(예: 실제로는
    바이낸스 미상장인데 그 순간 latest_prices_usd에 값이 있어서 'usd'로 잘못 저장된 사례가
    실제로 있었음) 청산이 영구히 "가격 없음"으로 막히는 문제가 있었다. 선언된 통화로
    조회가 안 되면 반대쪽 통화도 시도해보고, 거기서 값이 나오면 pos 자체의
    price_currency/exchange/entry_fx_rate를 그 자리에서 바로 잡아준다(더 이상 안 막히게).
    entry_price 자체는 그대로 두므로 손익 계산이 정확히 들어맞는다는 보장은 없지만,
    "영구히 청산 불가능"보다는 낫다 — 자동수정됐다는 걸 반환값으로 알려준다."""
    price = _pos_current_price(t, pos)
    if price and price > 0:
        return price, False
    was_krw = pos.get('price_currency') == 'krw'
    if not was_krw:
        # [2026-12-09 추가] usd 포지션은 통화 교정 전에 바이낸스 현재가를 직접 조회해 본다
        price = _fetch_binance_price_direct(t)
        if price > 0:
            return price, False
    with data_lock:
        if was_krw:
            fallback = latest_prices_usd.get(t, 0)
        else:
            fallback = latest_prices_upbit.get(t, 0) or latest_prices.get(t, 0)
            fallback_exchange = 'upbit' if latest_prices_upbit.get(t, 0) else 'bithumb'
    if fallback and fallback > 0:
        pos['price_currency'] = 'usd' if was_krw else 'krw'
        if not was_krw:
            pos['exchange'] = fallback_exchange
            pos['entry_fx_rate'] = pos.get('entry_fx_rate') or get_usd_krw_rate()
        print(f"⚠️ {t} price_currency 자동수정: {'krw' if was_krw else 'usd'} -> {pos['price_currency']} "
              f"(선언된 통화로 시세 조회 실패, 반대쪽에서 값 발견돼 자동 교정함)")
        return fallback, True
    return 0, False

def _liquidate_position(t, pos, cur_price, tag="강제청산", cap_loss_at_margin=False):
    """포지션 하나를 강제청산 처리하고 거래 기록에 남긴다. balance는 호출부에서 반영."""
    ptype = pos.get('position_type')
    amt = pos.get('amount', 0)
    lev = pos.get('leverage', 1)
    entry = pos.get('entry_price', 0)
    pnl = _pos_pnl(pos, cur_price)
    exit_fee = _exit_fee(pos, amt, cur_price)
    pnl_after_fee = pnl - exit_fee
    if cap_loss_at_margin:
        # [2026-10-08] 격리마진은 손실이 배정 증거금(amt)을 넘을 수 없다. 서버 재시작/시세 공백으로
        # 감시가 늦어 가격이 청산선(-90%)을 훌쩍 넘어간 뒤 처리되면 기록상 -425% 같은 값이 남았다
        # (잔고는 아래 max(0, ...)로 이미 보호되고 있었고 거래기록 표시만 왜곡). 기록도 -amt로 제한.
        pnl_after_fee = max(pnl_after_fee, -amt)
    direction = "롱" if ptype == "long" else "숏"
    et = pos.get('entry_time', datetime.now())
    # 기록은 순손익, 반환값(pnl_after_fee)은 호출부의 잔고 반영용 — 진입 수수료·펀딩은 이미 잔고에 들어가 있음
    _, cost_fields = _close_report(pos, 1.0, pnl, exit_fee)
    net_pnl = pnl_after_fee - cost_fields['entry_commission'] + cost_fields['funding_cashflow']
    record = {'type': tag, 'ticker': t, 'direction': direction,
              'amount': amt, 'leverage': lev,
              'entry_price': entry, 'exit_price': cur_price,
              'pnl': round(net_pnl, 2), 'pnl_rate_pct': round(net_pnl / max(amt, 1) * 100, 2), **cost_fields,
              'entry_time': et.strftime('%Y-%m-%d %H:%M:%S') if isinstance(et, datetime) else str(et),
              'exit_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    record['entry_source'] = pos.get('entry_source', '')
    trade_history.append(record)
    append_history_csv(record)
    return pnl_after_fee

def check_loss_adds():
    for ticker, pos in list(positions.items()):
        initial = pos.get('initial_margin', 0)
        if pos.get('loss_added') or not math.isfinite(initial) or initial <= 0 or pos['amount'] <= 0:
            continue
        if balance < initial * (1 + pos['leverage'] * FEE_RATE):
            continue
        mark = _pos_current_price(ticker, pos)
        if not mark or not math.isfinite(mark) or mark <= 0:
            continue
        entry = pos['entry_price']
        if not math.isfinite(entry) or entry <= 0:
            continue
        move = (mark - entry) / entry
        roi = move * pos['leverage'] * (100 if pos['position_type'] == 'long' else -100)
        if roi > LOSS_ADD_ROI_PCT + 1e-9 or (not CROSS_MARGIN_MODE and _pos_pnl(pos, mark) <= -pos['amount'] * 0.9):
            continue
        try:
            ok, message = srv_open(ticker, pos['position_type'], initial, pos['leverage'],
                                   exchange=pos.get('exchange', 'bithumb'), loss_add_mark=mark)
        except OSError as exc:
            print(f"{ticker} 자동 물타기 상태 저장 실패: {exc}")
            continue
        if ok:
            print(f"자동 물타기 1회 ({roi:.2f}%): {message}")


def check_forced_liquidation():
    """포지션 강제청산 감시 (서버가 GUI 없이도 24시간 감시). CROSS_MARGIN_MODE에 따라
    두 가지 방식 중 하나로 동작한다."""
    if CROSS_MARGIN_MODE:
        _check_cross_margin_liquidation()
    else:
        _check_isolated_liquidation()

def _check_cross_margin_liquidation():
    """
    크로스 마진 방식: 바이낸스 크로스 마진처럼, 개별 포지션이 -100%(그 포지션에 배정한
    증거금 전액)를 넘는 손실을 봐도 계좌 총자산(현금+모든 포지션 미실현손익 합)이
    유지증거금(열려있는 포지션 명목가치 합 × CROSS_MARGIN_MAINTENANCE_RATIO)보다 크면
    아무것도 하지 않는다. 총자산이 그 아래로 떨어질 때만, 손실이 가장 큰 포지션부터
    하나씩 청산해서 계좌를 살린다(실제 거래소의 마진콜 캐스케이드 청산과 동일한 방식).
    """
    global balance
    with data_lock:
        snap = {t: dict(p) for t, p in positions.items()}
    if not snap:
        return

    def total_equity(remaining):
        eq = balance
        for t, pos in remaining.items():
            eq += _pos_pnl(pos, _pos_current_price(t, pos) or pos.get('entry_price', 0))
        return eq

    def maintenance_required(remaining):
        notional = sum(pos.get('amount', 0) * pos.get('leverage', 1) for pos in remaining.values())
        return notional * CROSS_MARGIN_MAINTENANCE_RATIO

    remaining = dict(snap)
    if total_equity(remaining) > maintenance_required(remaining):
        return  # 계좌가 버티고 있으면 개별 포지션이 -100% 넘게 물려있어도 그대로 둔다

    while remaining:
        # 손실이 가장 큰(가장 음수인) 포지션을 골라 하나씩 청산
        worst_t, worst_pos, worst_pnl = None, None, None
        for t, pos in remaining.items():
            cur = _pos_current_price(t, pos) or pos.get('entry_price', 0)
            pnl = _pos_pnl(pos, cur)
            if worst_pnl is None or pnl < worst_pnl:
                worst_t, worst_pos, worst_pnl = t, pos, pnl
        if worst_t is None:
            break
        cur = _pos_current_price(worst_t, worst_pos) or worst_pos.get('entry_price', 0)
        entry = worst_pos.get('entry_price', 0)
        lev = worst_pos.get('leverage', 1)
        rate_pct = ((cur - entry) / entry * 100) if entry > 0 else 0
        pnl_after_fee = _liquidate_position(worst_t, worst_pos, cur, tag="강제청산(크로스)")
        amt = worst_pos.get('amount', 0)
        # 크로스 마진은 floor 없이 그대로 반영 — 배정 증거금을 넘는 초과 손실은 나머지 잔고에서 깎인다
        balance += (amt + pnl_after_fee)
        if balance < 0:
            balance = 0
        if worst_t in positions:
            del positions[worst_t]
        del remaining[worst_t]
        save_to_csv()
        print(f"⚠️ 크로스마진 강제청산: {worst_t} ${pnl_after_fee:+,.2f} "
              f"(레버리지 {lev}x, 가격변동 {rate_pct:+.2f}%, 증거금 ${amt:,.2f} → 명목가치 ${amt*lev:,.2f} | "
              f"계좌 총자산 방어, 잔여 총자산 ${total_equity(remaining):,.2f})")
        if total_equity(remaining) > maintenance_required(remaining):
            break

def _check_isolated_liquidation():
    """격리마진(레거시) 방식: 포지션별로 배정 증거금의 90%를 잃으면 그 포지션만 강제청산한다."""
    global balance
    LIQ_RATIO = 0.9
    with data_lock:
        snap = {t: dict(p) for t, p in positions.items()}
    for t, pos in snap.items():
        cur = _pos_current_price(t, pos) or pos.get('entry_price', 0)
        amt = pos.get('amount', 0)
        pnl = _pos_pnl(pos, cur)
        if pnl <= -amt * LIQ_RATIO and t in positions:
            # [2026-10-08] 서버를 껐다 켜거나 시세가 끊겼다 복구되면 첫 감시 때 가격이 이미 청산선을
            # 훌쩍 넘어가 있다(-425% 사례). 실제 거래소는 공백 동안에도 청산선에서 청산하므로,
            # 정산가를 현재가가 아니라 청산가(진입가 ∓ 90%/레버리지)로 고정한다.
            entry = pos.get('entry_price', 0)
            lev = max(pos.get('leverage', 1), 1)
            if entry > 0:
                liq_move = LIQ_RATIO / lev
                liq_price = entry * (1 - liq_move) if pos.get('position_type') == 'long' else entry * (1 + liq_move)
            else:
                liq_price = cur
            pnl_after_fee = _liquidate_position(t, pos, liq_price, tag="강제청산", cap_loss_at_margin=True)
            balance += max(0, amt + pnl_after_fee)
            del positions[t]
            save_to_csv()
            print(f"⚠️ 강제청산({int(LIQ_RATIO*100)}%): {t} ${pnl_after_fee:+,.2f}")

# [2026-11-26 수동, 사용자 요청] Claude 명령 폴더: trading\claude_cmds\ 에 넣은 cmd_*.csv 도 server_cmds 와 똑같이 처리.
#   (원래 명령 폴더 Documents\server_cmds 는 Claude가 접근 못 해서 추가.) 결과는 claude_cmds\results.csv 에도 남긴다.
#   끄려면 CLAUDE_CMDS = False
CLAUDE_CMDS = True
CLAUDE_CMD_DIR = os.path.join(_fallback_dir, "claude_cmds")

def _claude_cmd_result(cmd_id, status, message):
    try:
        p = os.path.join(CLAUDE_CMD_DIR, "results.csv")
        exists = os.path.exists(p)
        with open(p, 'a', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            if not exists:
                w.writerow(['cmd_id', 'status', 'message', 'ts'])
            w.writerow([cmd_id, status, message, datetime.now().strftime('%Y-%m-%d %H:%M:%S')])
    except Exception as e:
        print(f"claude_cmds 결과 기록 실패: {e}")

def process_commands():
    """server_cmds/ 폴더의 명령 파일을 처리하고 삭제한다.
    명령 형식(1행): cmd_id,action,ticker,amount_won,leverage,position_type,exchange,entry_price
    (exchange는 [2026-07-19 추가], entry_price는 [2026-07-21 추가, open_manual 전용] —
    둘 다 없는(구버전) 명령 파일은 각각 'bithumb'/0으로 취급해 하위호환.)"""
    items = []
    try:
        items += [(CMD_DIR, f) for f in sorted(os.listdir(CMD_DIR))]
    except Exception:
        pass
    if CLAUDE_CMDS:  # [2026-11-26] Claude 명령 폴더도 같이
        try:
            os.makedirs(CLAUDE_CMD_DIR, exist_ok=True)
            items += [(CLAUDE_CMD_DIR, f) for f in sorted(os.listdir(CLAUDE_CMD_DIR))]
        except Exception:
            pass
    for cdir, fname in items:
        if not fname.startswith('cmd_') or not fname.endswith('.csv'):
            continue
        path = os.path.join(cdir, fname)
        try:
            with open(path, 'r', newline='', encoding='utf-8') as f:
                row = next(csv.reader(f), None)
            if not row or len(row) < 2:
                os.remove(path); continue
            cmd_id, action = row[0], row[1]
            raw_ticker = row[2].strip() if len(row) > 2 else ''
            ticker = raw_ticker.upper()
            amount = round(float(row[3]), 2) if len(row) > 3 and row[3] else 0
            lev = int(float(row[4])) if len(row) > 4 and row[4] else DEFAULT_LEVERAGE
            ptype = row[5] if len(row) > 5 else 'long'
            exchange = (row[6].strip().lower() if len(row) > 6 and row[6] else 'bithumb')
            if exchange not in ('bithumb', 'upbit', 'binance'):  # [2026-11-23] 바이낸스 탭
                exchange = 'bithumb'
            entry_price = float(row[7]) if len(row) > 7 and row[7] else 0.0
            if action == 'charge':
                ok, msg = srv_charge(amount)
            elif action == 'withdraw':
                ok, msg = srv_withdraw(amount)
            elif action == 'bank_deposit':
                ok, msg = srv_bank_deposit(amount)
            elif action == 'bank_withdraw':
                ok, msg = srv_bank_withdraw(amount)
            elif action in ('open', 'open_force', 'auto_open', 'auto_open_force'):
                ok, msg = srv_open(ticker, ptype, amount, lev, exchange=exchange,
                                   force=action.endswith('_force'),
                                   entry_source='auto' if action.startswith('auto_') else 'manual')
            elif action == 'open_manual':
                ok, msg = srv_open_manual(ticker, ptype, entry_price, amount, lev, exchange=exchange)
            elif action == 'close':
                ok, msg = srv_close(ticker)
            elif action in ('close_tracked', 'close_tracked_keep_history'):
                # Old servers reject this command rather than closing an unrelated position.
                expected_time = row[8] if len(row) > 8 else ''
                ok, msg = srv_close(ticker, expected_entry_time=expected_time, expected_side=ptype,
                                    allow_no_price_drop=(action != 'close_tracked_keep_history'),
                                    expected_entry_price=entry_price)
            elif action == 'close_all':
                ok, msg = srv_close_all()
            elif action == 'reset':
                ok, msg = srv_reset_balance()
            elif action == 'reset_history':
                ok, msg = srv_reset_history()
            elif action == 'reset_position_source':
                ok, msg = srv_reset_position_source(raw_ticker)
            elif action == 'set_interval':
                ok, msg = srv_set_interval(ticker)
            elif action == 'set_margin_mode':
                ok, msg = srv_set_margin_mode(ticker)
            elif action == 'generate_report':
                ok, msg = srv_generate_report()
            elif action == 'set_report_dir':
                ok, msg = srv_set_report_dir(raw_ticker)
            elif action == 'get_candles':
                ok, msg = srv_get_candles(ticker, interval=ptype, exchange=exchange)
            elif action in ('restart', 'shutdown'):  # [2026-11-23 사용자 요청] 원격 재시작/종료
                _exit_request[0] = SERVER_RESTART_EXIT_CODE if action == 'restart' else 0
                ok, msg = True, ("서버 재시작 — 저장 후 종료, run_server.bat가 30초 뒤 다시 켬" if action == 'restart'
                                 else "서버 종료 — 저장 후 종료(다시 안 켬)")
            else:
                ok, msg = False, f"알 수 없는 명령: {action}"
            append_result(cmd_id, 'ok' if ok else 'fail', msg)
            if cdir == CLAUDE_CMD_DIR:
                _claude_cmd_result(cmd_id, 'ok' if ok else 'fail', f"{action} {ticker} {amount}: {msg}")
            print(f"[명령] {action} {ticker} → {'OK' if ok else 'FAIL'}: {msg}")
            if ok and action in ('open', 'open_force', 'open_manual', 'auto_open', 'auto_open_force'):
                log_entry_snapshot(ticker, ptype, exchange, amount, lev, action.removeprefix('auto_'), msg)
        except Exception as e:
            append_result(fname, 'fail', f"처리 오류: {e}")
            if cdir == CLAUDE_CMD_DIR:
                _claude_cmd_result(fname, 'fail', f"처리 오류: {e}")
        finally:
            try: os.remove(path)
            except Exception: pass
        if os.path.exists(POSITION_RESET_JOURNAL):
            break

# [2026-11-23 사용자 요청] 원격 재시작/종료 명령(server_cmds 에 action 'restart' / 'shutdown').
#  restart = 잔고·포지션 저장 후 종료코드 SERVER_RESTART_EXIT_CODE(0이 아님) → run_server.bat가 '비정상 종료'로 보고 30초 뒤 새 코드로 다시 켬
#  shutdown = 저장 후 종료코드 0 → bat도 끝남(다시 켜려면 run_server.bat 실행). bat 없이 직접 켠 서버는 둘 다 그냥 꺼짐
SERVER_RESTART_EXIT_CODE = 75
_exit_request = [None]


def _do_exit_request():
    code = _exit_request[0]
    if code is None:
        return
    try:
        save_to_csv()
        write_account_snapshot()
    except Exception as e:
        print(f"종료 전 저장 실패: {e}")
    try:
        lp = os.path.join(SCRIPT_DIR, "trading_server.lock")
        if os.path.exists(lp):
            os.remove(lp)
    except Exception:
        pass
    print(f"[{datetime.now():%H:%M:%S}] 원격 {'재시작' if code else '종료'} 명령으로 서버 종료(코드 {code})", flush=True)
    os._exit(code)


def account_loop():
    """1초 주기: 명령 처리 → 강제청산 감시 → 계좌 스냅샷 갱신"""
    last_save = time.time()
    last_view = 0
    while running:
        try:
            if _recover_position_reset():
                load_from_csv()
                load_history_csv()
            process_commands()
            if os.path.exists(POSITION_RESET_JOURNAL):
                time.sleep(1)
                continue
            _do_exit_request()
            check_forced_liquidation()
            check_loss_adds()
            check_funding()
            write_account_snapshot()
            if time.time() - last_save >= 60:
                save_to_csv()
                last_save = time.time()
            if time.time() - last_view >= CLAUDE_VIEW_SEC:  # [2026-11-22] Claude 보고용 사본
                last_view = time.time()
                write_claude_view()
                write_upbit_view_log()  # [2026-11-24] 업비트 지표 5분 기록
        except Exception as e:
            print(f"account_loop 오류: {e}")
        time.sleep(1)

def snapshot_loop():
    """PRICE_INTERVAL 주기로 마켓 스냅샷 갱신 (가격은 최신, 지표는 마지막 스코어 사이클 값).
    빗썸/업비트 둘 다 매 주기 갱신 — 데이터가 없는 쪽(아직 첫 사이클 전)은 write_market_snapshot이
    내부에서 조용히 스킵한다."""
    while running:
        try:
            write_market_snapshot('bithumb')
            write_market_snapshot('upbit')
            if BINANCE_ENABLED:  # [2026-11-23] 바이낸스 탭
                write_market_snapshot('binance')
        except Exception as e:
            print(f"snapshot_loop 오류: {e}")
        time.sleep(PRICE_INTERVAL)

# score_updater가 돌 때 스코어 갱신 시각을 남기기 위한 래퍼
_orig_score_updater = score_updater
def score_updater(tickers_ref, exchange='bithumb'):  # noqa: F811
    def _mark():
        if exchange == 'bithumb':
            _last_score_time[0] = datetime.now().strftime('%H:%M:%S')
        elif exchange == 'binance':  # [2026-11-23] 바이낸스 탭
            _last_score_time_binance[0] = datetime.now().strftime('%H:%M:%S')
        else:
            _last_score_time_upbit[0] = datetime.now().strftime('%H:%M:%S')
    # 간단히: 원본을 그대로 돌리되, 스냅샷 시각은 data_queue.put 대신 여기서 주기 갱신
    def marker_loop():
        cache = {'bithumb': score_cache, 'binance': score_cache_binance}.get(exchange, score_cache_upbit)  # [2026-11-23] 바이낸스 탭
        while running:
            with score_lock:
                if cache:
                    _mark()
            time.sleep(SCORE_INTERVAL)
    threading.Thread(target=marker_loop, daemon=True).start()
    _orig_score_updater(tickers_ref, exchange=exchange)

# ============================================================
def _acquire_single_instance_lock():
    """[2026-08-05 추가] 서버 프로세스가 실수로 2개 동시에 뜨는 걸 막는다 — 실제로 그래서
    logistic_score_model.json/score_calibration.json 등 공유 파일을 두 프로세스가 서로
    경쟁하며 쓰다가 롱 점수가 상수로 고정되는 사고가 있었다. 락파일에 PID를 적어두고,
    시작할 때 그 PID가 아직 살아있는 프로세스인지 확인한다(죽은 프로세스가 남긴 락파일은
    무시하고 새로 씀 — 비정상 종료 후 재시작이 막히면 안 되므로)."""
    lock_path = os.path.join(SCRIPT_DIR, "trading_server.lock")
    my_pid = os.getpid()
    if os.path.exists(lock_path):
        try:
            with open(lock_path, 'r') as f:
                old_pid = int(f.read().strip())
            os.kill(old_pid, 0)  # 신호 0 = 실제로 죽이지 않고 살아있는지만 확인
            print(f"❌ 이미 서버가 실행 중입니다 (PID {old_pid}) — 중복 실행 방지를 위해 종료합니다.")
            print(f"   진짜 다른 프로세스가 아니라면 {lock_path} 파일을 지우고 다시 시도하세요.")
            sys.exit(1)
        except ProcessLookupError:
            print(f"⚠️ 이전 락파일(PID {old_pid})은 이미 죽은 프로세스 — 무시하고 새로 시작합니다.")
        except (ValueError, OSError):
            pass  # 락파일이 깨졌거나 읽기 실패 — 그냥 덮어씀
    with open(lock_path, 'w') as f:
        f.write(str(my_pid))
    import atexit
    atexit.register(lambda: os.path.exists(lock_path) and os.remove(lock_path))


if __name__ == "__main__":
    _acquire_single_instance_lock()
    print("=" * 50)
    print("트레이딩 서버 시작 (계산/계좌 엔진 — 마켓 로깅 없음, 수집은 별도 기기)")
    print(f"데이터 폴더: {SCRIPT_DIR}")
    print(f"마켓 스냅샷(빗썸): {MARKET_SNAPSHOT}")
    print(f"마켓 스냅샷(업비트): {MARKET_SNAPSHOT_UPBIT}")
    print(f"명령 폴더: {CMD_DIR}")
    print("중지: Ctrl+C  (포지션은 서버가 계속 감시하므로 GUI는 꺼도 됨)")
    print("=" * 50)

    _recover_position_reset()
    _loaded_paper = load_from_csv()
    if _WINDOWS_PAPER_STATE and _WINDOWS_PAPER_STATE[1] and not _loaded_paper:
        raise SystemExit("Configured paper account could not be loaded; refusing to initialize")
    load_history_csv()
    migrate_signal_log_schema()

    tickers_ref = [[]]
    tickers_ref_upbit = [[]]
    if UNIVERSE_MODE == "stable":  # [2026-11-23] 안정 유니버스
        _universe_load()
        for _ex, _ref in (('bithumb', tickers_ref), ('upbit', tickers_ref_upbit)):
            _ref[0] = _universe_fallback(_ex)
            with _universe_lock:
                _u = _universe.get(_ex) or {}
            print(f"{'빗썸' if _ex == 'bithumb' else '업비트'} 티커 {len(_ref[0])}개 로드(안정 유니버스 "
                  f"{_u.get('built', '첫 계산 전 — 학습 코인으로 시작, 1~3분 뒤 갱신')})")
    else:
        try:
            price_data = Bithumb.get_current_price("ALL")
            tickers_ref[0] = [k for k in list(price_data.keys()) if k != "date"][:TOP_COIN_COUNT]
            print(f"빗썸 티커 {len(tickers_ref[0])}개 로드")
        except:
            tickers_ref[0] = ["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA", "TRX", "AVAX", "LINK", "BNB"]
        try:
            tickers_ref_upbit[0] = get_upbit_tickers(limit=TOP_COIN_COUNT)
            print(f"업비트 티커 {len(tickers_ref_upbit[0])}개 로드")
        except Exception as e:
            print(f"업비트 티커 목록 최초 로드 실패({e}), ticker_updater_upbit가 재시도함")
            tickers_ref_upbit[0] = ["BTC", "ETH", "XRP", "SOL", "DOGE", "ADA", "TRX", "AVAX", "LINK", "BNB"]

    if UNIVERSE_MODE == "stable":
        threading.Thread(target=universe_updater, args=(tickers_ref, 'bithumb'), daemon=True).start()
    else:
        threading.Thread(target=ticker_updater, args=(tickers_ref,), daemon=True).start()
    threading.Thread(target=price_updater, args=(tickers_ref,), daemon=True).start()
    threading.Thread(target=score_updater, args=(tickers_ref,), kwargs={'exchange': 'bithumb'}, daemon=True).start()
    if UNIVERSE_MODE == "stable":
        threading.Thread(target=universe_updater, args=(tickers_ref_upbit, 'upbit'), daemon=True).start()
    else:
        threading.Thread(target=ticker_updater_upbit, args=(tickers_ref_upbit,), daemon=True).start()
    threading.Thread(target=price_updater_upbit, args=(tickers_ref_upbit,), daemon=True).start()
    threading.Thread(target=score_updater, args=(tickers_ref_upbit,), kwargs={'exchange': 'upbit'}, daemon=True).start()
    if BINANCE_ENABLED:  # [2026-11-23] 바이낸스 탭
        tickers_ref_binance = [[]]
        try:
            tickers_ref_binance[0] = get_binance_tickers()
            print(f"바이낸스 티커 {len(tickers_ref_binance[0])}개 로드 (대상 {BINANCE_UNIVERSE}, 확률모델 {BINANCE_PROB_PROFILE})")
        except Exception as e:
            print(f"바이낸스 티커 목록 최초 로드 실패({e}), ticker_updater_binance가 재시도함")
        threading.Thread(target=ticker_updater_binance, args=(tickers_ref_binance,), daemon=True).start()
        threading.Thread(target=price_updater_binance, args=(tickers_ref_binance,), daemon=True).start()
        threading.Thread(target=score_updater, args=(tickers_ref_binance,), kwargs={'exchange': 'binance'}, daemon=True).start()
    threading.Thread(target=weight_learning_loop, daemon=True).start()
    threading.Thread(target=snapshot_loop, daemon=True).start()
    threading.Thread(target=account_loop, daemon=True).start()

    try:
        last_status = 0
        while True:
            time.sleep(5)
            if time.time() - last_status >= 60:
                with score_lock:
                    n = len(score_cache)
                    n_upbit = len(score_cache_upbit)
                    n_bn = len(score_cache_binance)  # [2026-11-23] 바이낸스 탭
                print(f"[{datetime.now().strftime('%H:%M:%S')}] 서버 가동 | 빗썸 {n}개(컷{current_min_score}/{current_market_regime}) | "
                      f"업비트 {n_upbit}개(컷{current_min_score_upbit}/{current_market_regime_upbit}) | "
                      f"바이낸스 {n_bn}개({current_market_regime_binance}) | "
                      f"잔고 ${balance:,.2f} | 포지션 {len(positions)}개")
                last_status = time.time()
    except KeyboardInterrupt:
        running = False
        save_to_csv()
        print("\n서버 종료 (잔고/포지션 저장됨)")
