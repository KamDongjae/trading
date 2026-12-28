"""Daily Binance V3 short simulation and Claude/Codex review (Windows)."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import difflib
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone

from auto_entry_loss_review import DOCUMENTS, collect_auto_entry_losses
from strategy_rules import DEFAULT_RULE, FEATURES, RULE_PATH, normalize_rule, read_rule, rule_source
from strategy_rules import SHORT_TUNING_PATH, short_tuning

ROOT = Path(__file__).resolve().parent
KST = timezone(timedelta(hours=9))
COMPARISON_CUTS = (-0.5, -0.45, -0.4, -0.35, -0.3, -0.2)
INTERVAL_HOURS = 6
# The hourly paper run checks newly matured four-hour positions at minute seven.
PAPER_SNAPSHOT_DEADLINE = timedelta(minutes=8)
CODE_TARGETS = frozenset(("trading_server.py", "trading_client.py", "sizing_rule.py", "loss_cases.py"))
CODE_LINE_LIMIT = 1000  # [2026-12-07 사용자 요청] 바뀐 줄 1000줄 이내
CODE_EDITOR = "codex"    # [2026-12-08 사용자 요청] 코드 작성은 GPT, diff 검토는 Claude (되돌리려면 둘을 맞바꿈)
CODE_REVIEWER = "claude"
CODE_REVIEW_ROUNDS = 2  # [2026-12-08 사용자 요청] GPT 거부 시 해결책 받아 1회 재수정·재검토
STOP_REPORT_REPLAY_TIMEOUT = 300
STOP_REPORT_REPLAY_SCRIPT = Path("analysis/replay_binance_stop_report_candidate.py")
CODE_EDIT_TIMEOUT = 3600  # 큰 파일(trading_server.py) 편집 시간 [2026-12-07 사용자 요청 1200→3600초]
ISOLATED_IMPORT_GUIDANCE = (
    "Python -I -B 가져오기 검증을 쓸 때는 작업 폴더에서 검토 대상 파일의 절대 경로를 구하고 "
    "importlib.util.spec_from_file_location으로 그 파일을 지정하세요. "
    "-I에서는 현재 폴더가 모듈 검색 경로에 자동으로 들어가지 않습니다. "
    "trading_client.py는 가져올 때 명령 폴더를 생성합니다. 검증 시 모의 경로와 모의 주문을 사용하고 "
    "os.makedirs를 모의 처리해 작업 폴더에 server_cmds가 생기지 않게 하세요. "
    "검증용 CSV와 임시 데이터는 편집 폴더 밖의 별도 임시 폴더에만 저장하세요. "
)
# [2026-12-09 사용자 요청] 회차마다 양쪽 참여 가능 여부 확인. 5분은 '미응답' 기준(짧은 확인 질문에 5분 안에
# 답이 없거나 CLI 오류)이고, 정상 진행 중인 긴 작업(코드 편집 CODE_EDIT_TIMEOUT 등)에는 적용하지 않음.
# 한쪽만 응답하면 그쪽이 작성·검토를 별도 세션으로 나눠 단독 진행(기준·3배 상한·1000줄 제한 그대로),
# 독립 교차 검토가 없었다는 사실을 로그·결과 파일에 기록. 양쪽이 다시 응답하면 다음 회차부터 자동 복귀.
AGENT_PROBE_TIMEOUT = 300
AGENT_HEALTH_REUSE = timedelta(minutes=30)
PROPOSAL_REVIEW_TIMEOUT = 600
CRITIQUE_REVIEW_TIMEOUT = 600
CRITIQUE_REVIEW_RETRY_TIMEOUT = 420
FINAL_REVIEW_TIMEOUT = 300
FINAL_REVIEW_RETRY_TIMEOUT = 180
AGENT_STATUS_FILE = "agent_status.json"
# [2026-12-07 사용자 요청] cut만 보지 말고 자동진입 손실 케이스(5배 기준 -30%↓) 특징·대책도 토론
LOSS_INSTRUCTION = (
    "result.loss_cases는 활성 cut 거래를 자동진입 레버리지 5배로 환산했을 때 손실 30%를 넘는 케이스 분석입니다"
    "(12개월 전체 거래 대상. loss=최종 -30% 이하, touch=끝에 회복했어도 보유 중 -30%를 넘었던 거래. "
    "all/halves 건수·비율, feature_medians 손실 vs 나머지 중앙값, feature_buckets 구간별 손실률, "
    "filter_candidates 한 조건으로 뺐을 때 근사 효과, worst_cases, touch_recovered_worst, by_month, by_hour_kst, repeat_tickers). "
    "loss_analysis에 손실·touch 케이스의 공통 특징(어떤 변수 구간에 몰리는지, 전·후반기 차이, 반복 종목·시간대)과 "
    "대책을 적으세요. 진입식으로 표현할 수 있는 대책 중 가장 근거가 강한 것 하나를 entry_rule로 제출하세요"
    "(현재 식이 True가 아니면 현재 조건을 유지하려면 &로 함께 결합). 제출한 식은 실제 재시뮬레이션(rule_trial)으로 "
    "자동 채점되고, GPT도 같은 식에 동의하고 기준을 모두 통과하면 바로 서버에 적용됩니다. 기준: 5배 -30% 손실 "
    "건수 10%↓(2건 이상), 3배 손익 90% 이상 유지, 전·후반기 모두 +, 최대낙폭 5% 넘게 악화 금지, 청산율 +0.5%p 이내, "
    "거래 180건 이상. filter_candidates는 근사라서 그대로 믿지 말고 손익 감소와 표본 수를 같이 보세요. "
    "근거가 약하면 현재 식을 그대로 내세요. "
    "진입식으로 못 거르는 위험은 손절·레버리지·금액·재진입 차단 같은 운영 대책으로 제안하세요. "
    "개선 범위에는 점수 계산·필터·자동진입·청산·진단 기록의 소스 코드 수정도 포함됩니다. "
    "코드 개선안은 대상 모듈, 변경 동작, 검증 방법과 채택 기준을 명시하세요."
)
# 손실 대책 진입식 자동 적용 기준(loss_gate)
GATE_LOSS_CUT = 0.10     # 5배 -30% 손실 건수 10% 이상 감소(최소 2건)
GATE_PNL_KEEP = 0.90     # 3배 12개월 손익은 기존의 90% 이상 유지
GATE_DD_SLACK = 1.05     # 최대낙폭은 기존보다 5% 넘게 나빠지면 안 됨
GATE_LIQ_SLACK = 0.5     # 청산율(%p) 0.5 넘게 오르면 안 됨
GATE_MIN_TRADES = 180    # 12개월 거래 180건(하루 0.5건) 이상
# [2026-12-07 사용자 요청] 코드 개선 대상 위치 안내 — 운영 대책을 '대상 파일 없음'으로 넘기지 않게
CODE_MAP = (
    "코드 위치 안내: 모의 자동진입(레버리지·금액·보유시간·재진입 차단·진입 지표 기록)은 실거래 파일이 아니라 "
    "trading_client.py에 있고 수정 가능 대상입니다. "
    "상수는 파일 앞부분(약 61~110줄): AUTO_ENTRY_USD, AUTO_ENTRY_LEVERAGE(현재 3, 12/07 사용자 결정으로 5→3 — 바꾸지 말 것), AUTO_ENTRY_LEV_MAX(주문 배율 상한 3, 12/07 추가), "
    "AUTO_ENTRY_LEV_MIGRATE_20261205, AUTO_ENTRY_HOLD_H(48), AUTO_ENTRY_BINANCE_LONG_HOLD_H(12), AUTO_TRAIL_*, "
    "AUTO_ENTRY_SKIP_BEAR_LONG, AUTO_ENTRY_STRONG_SHORT_EXP4·AUTO_ENTRY_STRONG_MULT, AUTO_ENTRY_MIN_LISTING_DAYS, "
    "AUTO_RESIGNAL_GAP_H, AUTO_LIQ_BLOCK_H. "
    "주의: 실제 주문 배율은 기기별 설정 파일 auto_entry.json의 'lev'가 우선이라(_load_auto_entry) 상수만 바꾸면 "
    "반영되지 않습니다. 12/07에 _auto_entry_check 안에서 AUTO_ENTRY_LEV_MAX로 주문 배율을 3배로 제한했습니다"
    "(PROM 4배·USUAL 5배는 이 설정값 때문이었음). "
    "함수: _auto_entry_check(data_list, ex)=새 판정 감지·건너뜀 사유·주문(회차당 진입 건수 상한, 종목 쿨다운을 넣는 곳), "
    "_auto_hold_for=정리 시간, _auto_close_check=시간·수익추적 정리, _load_auto_liq/_sync_auto_liq=강제청산 종목 "
    "차단(AUTO_LIQ_BLOCK_H, 반복 손실 차단 구현 시 참고), _write_auto_diagnostics·_auto_log=진입 지표 기록"
    "(auto_entry_log.csv 열 순서를 바꾸면 보고 작업이 깨지니 열은 뒤에 추가). "
    "trading_server.py=판정·점수(바이낸스 V3 숏 판정은 _v3_strategy·_v3_entry_rule_apply), sizing_rule.py=진입 금액 "
    "규칙, loss_cases.py=이 검토의 5배 손실 분석(roi5 표시·상한 수정은 여기). "
    "live_trader.py·binance_executor.py(실거래 주문)는 대상이 아닙니다. "
    "사용자가 직접 정한 값(예: 레버리지 5배)을 바꾸는 안은 근거 수치와 되돌리는 법을 반드시 적으세요."
)
STRATEGY_FILE = "strategies/binance_v3_short.json"
RETURN_REVIEW_FOCUS = (
    "제공된 이번 회차 JSON의 수치로 판단하세요. 같은 데이터와 비용에서 활성 전략과 후보의 순손익, 건당 수익률, "
    "거래 수, 최대 낙폭을 비교하고 결정에 영향을 준 근거를 적으세요. "
    "장기 숏 백테스트와 binance_funded_four_hour_paper의 4시간 모의 검증을 별도로 다루세요. "
    "binance_operational_readback의 현재 클라이언트 확률필터 상태와 원판정 진입 근거를 확인하세요. "
    "확인된 모의 진입의 4시간 분봉 재생과 계좌 청산 손익을 구분하세요. "
    "4시간 검증은 관측 시각, 진입 전 점수와 강도의 방향 일치, 실제 가격 방향 적중, 비용 차감 후 순승률을 각각 확인하세요. "
    "실제 가격이 반대로 움직인 건수와 방향은 맞았지만 비용 차감 후 손실인 건수를 따로 제시하세요. "
    "현행 55점 이상 결과와 월·장세·방향별 거래 수를 맞춘 진단을 구분하고 순손익, 손실 건수, 월별 민감도를 확인하세요. "
    "과거 재생, 진입 전 저장된 모의 신호, 정산 대기 건수, 분봉·펀딩 대조를 마친 정산을 구분하세요. "
    "거래 구간이 겹치는 장세별 표본은 합산하지 마세요. "
    "상승·하락·횡보·급등·급락의 롱·숏 기준은 적용 전에 고정한 컷, 독립 정산 건수와 월 수, "
    "비용 차감 후 승률 55% 이상과 양의 평균 순수익률을 확인하세요. 바이낸스 4시간은 순승률이 40% 이상 55% 미만이어도 "
    "순승률(%) × 거래당 평균 순수익률(%)을 같은 장세·방향의 동일 거래 수 비교군과 비교하세요. 비교군의 실제 순승률이 55% 이상이고 "
    "평균 순수익률이 양수일 때, 비교군의 순승률(%) × 평균 순수익률(%) × 1.2를 초과해야 수익 기준을 통과합니다. "
    "비교 기준은 해당 회차의 비용·펀딩 확인 정산에서 계산하고, 유효한 비교군이 부족하면 대기 상태로 기록하세요. "
    "표본·월 제외·독립 검증도 확인하세요. "
    "새 모의 관측이 없으면 기록만 하고 후보 검증 상태를 유지하세요. "
    "승인 이후 최근 정산 12건의 승률과 순손익을 기존 확인 표본과 구분하고, 기준 해제 사유와 후속 후보의 확인 상태를 기록하세요. "
    "가격과 펀딩으로 독립 대조하지 못한 결과나 55점 미만 진단으로 새 기준을 승인하지 마세요. "
    "포지션 정리는 사용자 담당입니다. 12시간 자동 정리, 보유시간 상한, 포지션 매칭 복구는 자동 변경 대상에서 제외하세요. "
)


MANUAL_CLEANUP_MARKERS = ("hold_cap", "close_tracked", "_auto_close_check", "_auto_close_wait", "_auto_hold_for",
                          "_auto_pos_matches", "auto_entry_hold_h", "auto_entry_binance_long_hold_h",
                          "보유시간상한", "포지션매칭", "자동정리")
MANUAL_CLEANUP_EXCLUSIONS = ("건드리지않습니다", "수정하지않습니다", "변경하지않습니다",
                             "건드리지않는다", "수정하지않는다", "변경하지않는다",
                             "수정대상에서제외합니다", "변경대상에서제외합니다")
MANUAL_CLEANUP_ACTION = re.compile(r"(?:변경|수정|적용|편집|활성화|복구|수행|추가|제거|삭제|교체)(?:하고|하며|하되|합니다|하세요|한다|하도록)")
MANUAL_CLEANUP_EXCLUDED_ITEM = re.compile(
    r"(?:\d+시간)?자동정리|보유시간상한|포지션매칭(?:복구)?|" + "|".join(re.escape(marker) for marker in MANUAL_CLEANUP_MARKERS if marker.isascii()), re.IGNORECASE)
DIAGNOSTIC_SCOPE_ITEM = re.compile(
    r"주문|건너뜀(?:사유)?|레버리지(?:\(AUTO_ENTRY_LEVERAGE=\d+,AUTO_ENTRY_LEV_MAX=\d+\))?"
    r"|보유시간|(?:\d+시간)?정리|auto_entry_log\.csv의열과헤더|" + MANUAL_CLEANUP_EXCLUDED_ITEM.pattern,
    re.IGNORECASE)


def mentions_manual_cleanup(text):
    normalized = "".join(str(text).casefold().split())
    return any(marker in normalized for marker in MANUAL_CLEANUP_MARKERS)


def is_manual_cleanup_plan(plan):
    unchanged_list = False
    for sentence in re.split(r"(?<=[.!?])\s+|[\r\n]+", str(plan)):
        bullet = re.match(r"^\s*[-*+]\s+", sentence)
        sentence = re.sub(r"^\s*[-*+]\s+", "", sentence)
        normalized = "".join(sentence.split()).rstrip(".!?")
        if normalized == "[바꾸지않는것]" and not bullet:
            unchanged_list = True
            continue
        if unchanged_list and bullet:
            if all(DIAGNOSTIC_SCOPE_ITEM.fullmatch(item) for item in normalized.split(",")):
                continue
        else:
            unchanged_list = False
        if not mentions_manual_cleanup(sentence):
            continue
        # Accept only an explicit list of excluded behaviors in a recording-only plan.
        scope, separator, ending = normalized.partition("동작은바꾸지않는다")
        if (separator and ending == "(기록전용)"
                and all(DIAGNOSTIC_SCOPE_ITEM.fullmatch(item) for item in scope.split("·"))):
            continue
        if normalized.endswith("는바꾸지않습니다"):
            scope = normalized.removesuffix("는바꾸지않습니다")
            items = re.split(r",(?![^()]*\))", scope)
            if all(DIAGNOSTIC_SCOPE_ITEM.fullmatch(item) for item in items):
                continue
        heading, separator, listed = normalized.partition(":")
        if not separator:
            heading, separator, listed = normalized.partition("：")
        if separator and heading.strip("*") == "건드리지않는것":
            plain_list = listed.replace("**", "").replace("`", "")
            items = plain_list.split(",")
            if (not MANUAL_CLEANUP_ACTION.search(plain_list)
                    and all(re.fullmatch(r"[\w.·/()=+-]+", item)
                            and (not mentions_manual_cleanup(item)
                                 or MANUAL_CLEANUP_EXCLUDED_ITEM.fullmatch(item.removesuffix("코드"))) for item in items)):
                continue
        if (separator and any(heading.strip("*") == prefix + ending for prefix in ("아래는", "다음은", "아래항목은", "다음항목은")
                              for ending in MANUAL_CLEANUP_EXCLUSIONS)
                and not MANUAL_CLEANUP_ACTION.search(listed)
                and all(re.fullmatch(r"[\w.·/-]+", item)
                        and (not mentions_manual_cleanup(item) or MANUAL_CLEANUP_EXCLUDED_ITEM.fullmatch(item.removesuffix("코드")))
                        for item in listed.split(","))):
            continue
        exclusion = next((suffix for suffix in MANUAL_CLEANUP_EXCLUSIONS if normalized.endswith(suffix)), None)
        if exclusion is None or MANUAL_CLEANUP_ACTION.search(normalized.removesuffix(exclusion)):
            return True
    return False


def cleanup_functions(source):
    tree = ast.parse(source.lstrip("\ufeff"))
    return {node.name: ast.dump(node) for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and mentions_manual_cleanup(node.name)}


def changes_manual_cleanup(before, after, diff):
    if cleanup_functions(before) != cleanup_functions(after):
        return True
    protected = {sign: Counter(line[1:].strip() for line in diff[2:] if line.startswith(sign) and mentions_manual_cleanup(line[1:]))
                 for sign in ("+", "-")}
    return protected["+"] != protected["-"]


PUBLISH_REF = "refs/heads/main"
SUMMARY_DIR = "reports/simulation_review"
SUMMARY_DAYS = 30
METRIC_KEYS = ("n", "pnl", "h1", "h2", "roi", "win", "liqp", "worst")


def server_profile(root):
    names = {
        "BINANCE_V3_MIN_LISTING_D": "min_listing_days",
        "BINANCE_V3_ATR_MAX": "atr_max",
        "BINANCE_V3_SHORT_EXP4_MAX": "baseline_cut",
    }
    profile = {}
    source = ast.parse((root / "trading_server.py").read_text(encoding="utf-8-sig"))
    for node in source.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    profile[names[target.id]] = ast.literal_eval(node.value)
    if profile.keys() != set(names.values()):
        raise ValueError("Missing server settings for the Binance V3 short backtest")
    days, atr, cut = (profile[key] for key in ("min_listing_days", "atr_max", "baseline_cut"))
    if type(days) is not int or days <= 0 or type(atr) not in (int, float) or not 0 < atr < math.inf:
        raise ValueError("Invalid Binance V3 server guard settings")
    if type(cut) not in (int, float) or not -math.inf < cut < 0:
        raise ValueError("Invalid Binance V3 server short threshold")
    return profile


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive_discussion(discussion, stage, record):
    slot = datetime.fromisoformat(record["run_id"]).astimezone(KST)
    path = discussion / "archive" / f"{slot:%Y-%m-%dT%H%M}-{stage}.json"
    write_json(path, record)


def maintain_discussion_archive(root, now):
    discussion = root / "discussion"
    cutoff = (now.astimezone(KST).date() - timedelta(days=2)).isoformat()
    for stage in ("claude_to_gpt", "gpt_to_claude"):
        latest = discussion / f"{stage}.json"
        if latest.exists():
            record = read_json(latest)
            if record.get("run_id", "")[:10] >= cutoff:
                archive_discussion(discussion, stage, record)
    for stage in ("claude_to_gpt", "gpt_to_claude", "claude_final", "code_change"):
        for path in (discussion / "archive").glob(f"????-??-??T????-{stage}.json"):
            if path.name[:10] < cutoff:
                path.unlink(missing_ok=True)


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
        except BaseException:
            stream.close()
            temporary.unlink()
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


AGENT_NAMES = {"codex": "GPT", "claude": "Claude"}
NO_CROSS_REVIEW = "독립 교차 검토 없음(단독 운영: 작성과 검토를 같은 모델이 별도 세션에서 수행)"


def probe_agents(discussion, run_id):
    """[2026-12-09 사용자 요청] 양쪽 참여 가능 여부 확인. 미응답(5분)·CLI 오류면 불참으로 본다."""
    def probe(name):
        started = datetime.now(KST)
        effort = {"reasoning_effort": "low"} if name == "codex" else {}
        try:
            answer = ask(name, "참여 확인용 질문입니다. ok 필드에 'ok'라고만 답하세요.", {}, {"ok": "string"},
                         timeout=AGENT_PROBE_TIMEOUT, **effort)
            if answer["ok"].strip().casefold() != "ok":
                raise ValueError("Unexpected health probe response")
        except subprocess.TimeoutExpired:
            result = {"available": False, "error": f"{AGENT_PROBE_TIMEOUT}초 미응답"}
        except Exception as error:
            result = {"available": False, "error": f"{type(error).__name__}: {error}"[:500]}
        else:
            result = {"available": True}
        return name, {**result, "seconds": round((datetime.now(KST) - started).total_seconds(), 1)}

    with ThreadPoolExecutor(max_workers=2) as workers:
        status = dict(workers.map(probe, ("claude", "codex")))
    up = [name for name in ("claude", "codex") if status[name]["available"]]
    mode = "collab" if len(up) == 2 else (f"solo:{up[0]}" if up else "none")
    record = {"run_id": run_id, "checked_at": datetime.now(KST).isoformat(timespec="seconds"),
              "mode": mode, "agents": status,
              "independent_cross_review": mode == "collab"}
    write_json(discussion / AGENT_STATUS_FILE, record)
    for name in ("claude", "codex"):
        if not status[name]["available"]:
            print(f"Agent unavailable: {AGENT_NAMES[name]} ({status[name]['error']})", file=sys.stderr, flush=True)
    if mode == "none":
        raise RuntimeError("Both agents unavailable: " + "; ".join(
            f"{AGENT_NAMES[n]} {status[n]['error']}" for n in status))
    if mode != "collab":
        print(f"Solo mode: {AGENT_NAMES[up[0]]} only. {NO_CROSS_REVIEW}", flush=True)
    return record


def solo_note(author, reviewer):
    if author != reviewer:
        return ""
    other = AGENT_NAMES["codex" if author == "claude" else "claude"]
    return (f"[단독 운영] 이번 회차는 {other}가 응답하지 않아 {AGENT_NAMES[author]}가 작성과 검토를 별도 세션으로 "
            "나눠 진행합니다. 독립 교차 검토가 아니므로 작성자 논리를 그대로 믿지 말고 수치로 다시 확인해 더 엄격하게 "
            "판단하세요. 아래 지시문에서 Claude/GPT는 각각 작성 세션/검토 세션을 뜻합니다. ")


def review_agent_status(discussion, run_id):
    try:
        saved = read_json(discussion / AGENT_STATUS_FILE)
        checked = datetime.fromisoformat(saved["checked_at"])
        age = datetime.now(KST) - checked
        if (saved["run_id"] == run_id and saved["mode"] == "collab" and timedelta(0) <= age <= AGENT_HEALTH_REUSE
                and all(saved["agents"][name]["available"] is True for name in ("claude", "codex"))):
            return saved
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return probe_agents(discussion, run_id)


def executable(name):
    command = shutil.which(os.environ.get(f"SIM_REVIEW_{name.upper()}", name))
    if command is None:
        raise RuntimeError(f"{name} CLI is missing. Set SIM_REVIEW_{name.upper()} to its path.")
    return command


def ask(name, instruction, payload, fields, edit_directory=None, timeout=240, *, reasoning_effort=None):
    instruction = (
        f"이 검토는 한국시간 기준 {INTERVAL_HOURS}시간마다 진행됩니다. "
        + instruction
    )
    schema = {
        "type": "object", "additionalProperties": False,
        "properties": {key: {"type": kind} for key, kind in fields.items()},
        "required": list(fields),
    }
    prompt = instruction + "\n아래 JSON을 분석 자료로 사용하세요. 한국어로 답하세요.\n" + json.dumps(
        payload, ensure_ascii=False
    )
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        if name == "claude":
            command = [executable(name), "-p", "--tools", "Read,Edit" if edit_directory else "",
                       "--strict-mcp-config",
                       "--no-session-persistence",
                       "--output-format", "json", "--json-schema", json.dumps(schema)]
            if edit_directory:
                command += ["--permission-mode", "acceptEdits", "--setting-sources", ""]
        else:
            schema_path = Path(scratch, "schema.json")
            output_path = Path(scratch, "answer.json")
            write_json(schema_path, schema)
            # 편집 작업이면 작업 폴더(임시 사본)에만 쓸 수 있게 workspace-write, 그 외는 읽기 전용
            command = [executable(name), "exec"]
            if os.name == "nt":
                command += ["--config", "features.prefer_mxc=true"]
            if reasoning_effort is not None:
                command += ["--config", f"model_reasoning_effort={json.dumps(reasoning_effort)}"]
            command += ["--sandbox", "workspace-write" if edit_directory else "read-only",
                       "--ephemeral",
                       "--skip-git-repo-check", "--output-schema", str(schema_path),
                       "--output-last-message", str(output_path), "-"]
        stdout_path = Path(scratch, "stdout.log")
        stderr_path = Path(scratch, "stderr.log")
        prompt_path = Path(scratch, "prompt.txt")
        prompt_path.write_text(prompt, encoding="utf-8")
        # A file avoids blocking the caller while a Windows child starts reading a large prompt.
        with prompt_path.open("rb") as stdin, stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
            process = subprocess.run(
                command, stdin=stdin, stdout=stdout, stderr=stderr, cwd=edit_directory or scratch, timeout=timeout,
            )
        stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
        if name == "claude":
            try:
                response = json.loads(stdout)
            except json.JSONDecodeError:
                response = {}
            if process.returncode or response.get("is_error"):
                detail = response.get("result") or stderr or stdout
                raise RuntimeError(f"{name} failed: {str(detail)[-1500:]}")
            answer = response.get("structured_output")
        else:
            if process.returncode:
                raise RuntimeError(f"{name} exited {process.returncode}: {stderr[-1500:]}")
            answer = read_json(output_path)
    if not isinstance(answer, dict) or answer.keys() != fields.keys():
        raise ValueError(f"{name} response does not match the requested fields")
    for key, kind in fields.items():
        value = answer[key]
        if kind == "string" and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{name} returned an empty or invalid {key}")
        if kind == "number" and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError(f"{name} returned an invalid {key}")
    return answer


def direction_research_evidence(calibrated):
    def paid(row):
        return {key: row[key] for key in ("n", "wins", "win_pct", "sum_net_pct") if key in row}

    def summarize_native(calendars):
        summary = {}
        for cohort, families in calendars.items():
            models = summary[cohort] = {}
            for name, method in families.items():
                sides = {}
                for side, states in method["by_side"].items():
                    sides[side] = {}
                    for state, scores in states.items():
                        if state in ("all", "up", "down", "range"):
                            row = scores["0.550"]
                            sides[side][state] = {**paid(row["funded"]), "aligned_clocks": row["price_aligned_clocks"],
                                                  "highest_aligned_score": row["highest_aligned_score"]}
                models[name] = {"overall": paid(method["one_trade_per_clock"]["all"]["funded"]), "by_side_at_55": sides}
        return summary

    result = {}
    depth = calibrated.get("candidate_depth_price_replay", {})
    if depth.get("status") == "settled":
        separate = "outside_price_model_tests"
        rows = depth["by_calendar"].get(separate, {}).get("all", {})
        menu = depth.get("candidate_menu_by_calendar", {}).get(separate, {}).get("all", {}).get("8", {}).get("LONG", {})
        reviewed = depth.get("long_score_audit", {}).get("by_calendar", {}).get(separate, {}).get("all", {})
        result["candidate_depth"] = {"source": depth["source"],
            "portfolio_by_depth": {key: paid(entry["vs_registered"]["funded"]) for key, entry in rows.items()},
            "long_menu_score_at_depth_eight": menu,
            "long_floor_audit": {floor: paid(reviewed[floor]["long_funded"]) for floor in ("0.00", "0.50", "0.55") if floor in reviewed}}
    native = calibrated.get("native_direction_replay", {})
    if native.get("status") == "settled":
        result["native_direction"] = {"source": native["source"], "historical": summarize_native(native["historical"]),
                                      "independent": summarize_native(native["by_calendar"]),
                                      "actual_earlier_price_profiles": native.get("actual_price_profiles", {}).get("earlier_fit", {})}
    cross = calibrated.get("cross_section_direction", {})
    if cross.get("status") == "settled":
        def comparison(row):
            return {**{key: row[key] for key in ("offered", "priced_pairs", "changed_contract", "new_price_direction_hits",
                                                "old_price_direction_hits", "net_delta_pct_points", "losses_avoided", "passes")},
                    "funded": paid(row["funded"]), "native_funded": paid(row["native_funded"]),
                    **{key: paid(row[key]) for key in ("funded_without_best_trade", "funded_without_best_contract") if key in row}}
        groups = {cohort: {side: {state: {"nomination_clocks": row["nomination_clocks"], "highest_score": row["highest_score"],
                                          **{key: comparison(row[key]) for key in ("at_55", "diagnostic", "earlier_rule")
                                             if row[key] is not None and (key != "diagnostic" or state in ("all", "up"))}}
                                  for state, row in states.items()} for side, states in sides.items()}
                  for cohort, sides in cross["by_calendar"].items()}
        section = {**{key: cross[key] for key in ("source", "training", "earlier_rules", "funding_coverage")}, "independent": groups}
        exact = cross.get("exact_history", {})
        if exact.get("status") == "settled":
            def settled(row):
                return {**{key: row[key] for key in ("offered", "direction_hits", "passes")},
                        **{key: paid(row[key]) for key in ("funded", "without_best_trade", "without_best_contract")}}
            section["exact_2025"] = {"source": exact["source"], "training": exact["training"], "funding_coverage": exact["funding_coverage"],
                "at_55_by_side_and_regime": {side: {state: settled(floors["0.550"]) for state, floors in by_regime.items()}
                                            for side, by_regime in exact["exact_2025"].items()},
                "transferred_rules": {key: {"cutoff": row["cutoff"], "independent_passes": row["independent_passes"],
                                             "earlier": settled(row["earlier"]), "later": settled(row["later"])}
                                      for key, row in exact["transferred_rules"].items()}}
        calibration = cross.get("funded_calibration", {})
        if calibration.get("status") == "historical_validation":
            def calibration_result(row):
                return {"funded": paid(row["funded"]), "gross_direction_hits": row["gross_direction_hits"], "passes": row["passes"],
                        "original_at_55": paid(row["offered_at_55_for_original"]["funded"]),
                        "same_trade_count": {key: row["matched"][key] for key in ("positions_per_arm", "net_delta_pct_points", "losses_avoided")}}
            section["funded_calibration"] = {**{key: calibration[key] for key in ("source", "training_screen_floor", "funding_coverage",
                     "independent_forecast_error", "training")}, "rules": calibration["rules"],
                "independent_at_55": {method: {side: {state: calibration_result(floors["0.550"]) for state, floors in states.items()}
                                    for side, states in sides.items()} for method, sides in calibration["independent_2026"].items()},
                "fixed_original_55_budget": {method: {side: {state: {**{key: row[key] for key in (
                    "positions_per_arm", "changed_positions", "net_delta_pct_points", "losses_avoided")},
                    "funded": paid(row["calibrated_ranking"]["funded"])} for state, row in states.items() if row["positions_per_arm"]}
                    for side, states in sides.items()} for method, sides in calibration.get("fixed_original_55_budget", {}).items()}}
        monthly = cross.get("monthly_funded", {})
        if monthly.get("status") == "historical_validation":
            def monthly_result(row):
                matched = row["same_monthly_trade_count"]
                omissions = matched.get("omit_each_month_vs_fixed_fit", {})
                return {"funded_at_55": paid(row["at_55"]["funded"]), "adaptive_only": paid(row["adaptive_only"]["funded"]),
                        "covered_clocks": row["covered_clocks"], "monthly_at_same_count": paid(matched["monthly"]["funded"]),
                        "fixed_at_same_count": paid(matched["fixed"]["funded"]),
                        "delta_vs_fixed_fit_pct_points": matched["delta_vs_fixed_fit_pct_points"],
                        "losses_avoided_vs_fixed_fit": matched["losses_avoided_vs_fixed_fit"],
                        "months_that_remove_improvement": [month for month, result in omissions.items()
                            if result["net_delta_pct_points"] <= 0. or result["losses_avoided"] <= 0]}
            section["monthly_funded"] = {"source": monthly["source"], "independent": {method: {
                "forecast_error": lab["forecast_error"], "admitted_by_prior_rules": lab["admitted_by_prior_rules"],
                "by_side_and_regime": {side: {state: monthly_result(row) for state, row in states.items()}
                                       for side, states in lab["by_side_and_regime"].items()}}
                for method, lab in monthly["independent"].items()}}
        extreme = cross.get("extreme_2026", {})
        if extreme.get("status") == "settled":
            def extreme_result(floors):
                return {"at_55": paid(floors["0.550"]["funded"]), "nominated": paid(floors["0.000"]["funded"]),
                        "price_direction_hits_at_55": floors["0.550"]["direction_hits"], "passes": floors["0.550"]["passes"]}
            section["extreme_2026"] = {**{key: extreme[key] for key in ("source", "coverage", "funding_coverage")},
                "by_method_side_and_regime": {method: {side: {state: extreme_result(floors) for state, floors in states.items()}
                   for side, states in sides.items()} for method, sides in extreme["by_method_side_and_regime"].items()}}
        risk = cross.get("loss_risk", {})
        if risk.get("status") == "historical_validation":
            def loss_risk_result(row):
                return {"funded": paid(row["selected"]["funded"]), "large_net_losses": row["selected"]["large_net_losses"],
                        **{key: row[key] for key in ("net_delta_pct_points", "losses_avoided", "large_losses_avoided", "passes", "vs_calibrated_score")
                           if key in row}}
            section["loss_risk"] = {"source": risk["source"], "large_loss_net_pct": risk["large_loss_net_pct"],
                "prior_rule_contexts": sorted(risk["candidate_rules"]), "independent": {cohort: {side: {state: {
                    "at_original_trade_count": {method: loss_risk_result(row) for method, row in item["original_55_monthly_trade_count"].items()},
                    "risk_veto_at_55": {cut: loss_risk_result(row) for cut, row in item["risk_veto_with_55_floor"].items()}}
                    for state, item in states.items() if item["available"]} for side, states in sides.items()}
                    for cohort, sides in risk["independent"].items()}}
        peers = cross.get("peer_direction", {})
        if peers.get("status") == "historical_validation":
            def peer_outcome(row):
                return {"funded": paid(row["funded"]), "price_direction_hits": row["gross_direction_hits"]}

            def peer_comparison(row):
                matched = row["matched"]
                return {"at_55": {"fixed": peer_outcome(row["fixed_at_55"]), "with_peers": peer_outcome(row["at_55"])},
                        "same_trade_count": {"fixed": peer_outcome(matched["fixed"]), "with_peers": peer_outcome(matched["with_peers"]),
                            "net_delta_pct_points": matched["net_delta_pct_points"], "losses_avoided": matched["losses_avoided"],
                            "months_that_remove_improvement": [month for month, item in matched["omit_each_month"].items()
                                if item["net_delta_pct_points"] <= 0. or item["losses_avoided"] <= 0]}}

            section["peer_direction"] = {"source": peers["source"], "fit": peers["fit"], "universe": peers["universe"],
                "independent": {cohort: {method: {side: {state: peer_comparison(row) for state, row in states.items() if row["offered"]}
                    for side, states in study["comparisons"].items()} for method, study in methods.items()}
                    for cohort, methods in peers["independent"].items()}}
        payoff = cross.get("payoff", {})
        if payoff.get("status") == "historical_validation":
            def payoff_outcome(row):
                return {**paid(row["funded"]), "price_direction_hits": row["gross_direction_hits"]}

            def payoff_result(row):
                direction = row["methods"]["expected_net_by_price_direction"]
                count = direction["same_original_count"]
                return {"nominees": row["nominees"], "fixed_at_55": payoff_outcome(row["fixed_at_55"]),
                        "positive_payoff_at_55": payoff_outcome(direction["positive_payoff_at_55"]),
                        "same_trade_count": {"fixed": payoff_outcome(count["fixed"]), "payoff": payoff_outcome(count["payoff"]),
                            "net_delta_pct_points": count["net_delta_pct_points"], "losses_avoided": count["losses_avoided"],
                            "passes": count["passes"]}}

            section["payoff"] = {"source": payoff["source"], "fit_2025_nominees": payoff["fit_2025_nominees"],
                "prior_rules_at_55": payoff["prior_rules_at_55"], "independent": {cohort: {side: {
                    state: payoff_result(row) for state, row in states.items() if row["nominees"]}
                    for side, states in sides.items()} for cohort, sides in payoff["independent"].items()}}
        specialists = cross.get("regime_models", {})
        if specialists.get("status") == "historical_validation":
            def regime_result(row):
                same_count = row["same_original_55_count"]
                matched_at_55 = row.get("same_count_as_specialist_55", {})
                return {"examined": row["examined"],
                    "changed_direction": {arm: {"funded": paid(item["funded"]), "price_hits": item["gross_direction_hits"]}
                        for arm, item in row["changed_direction"].items()},
                    "at_55": {arm: {"funded": paid(item["funded"]), "price_hits": item["direction_hits"], "passes": item["passes"]}
                        for arm, item in row["at_55"].items()},
                    "same_count": {**{arm: paid(same_count[arm]["funded"]) for arm in ("fixed", "specialist")},
                        "net_delta_pct_points": same_count["net_delta_pct_points"], "losses_avoided": same_count["losses_avoided"]},
                    "same_count_at_specialist_55": {**{key: matched_at_55[key] for key in ("status", "specialist_positions", "fixed_below_55",
                        "net_delta_pct_points", "losses_avoided") if key in matched_at_55},
                        **{arm: paid(matched_at_55[arm]["funded"]) for arm in ("fixed", "specialist") if arm in matched_at_55},
                        "months_that_remove_improvement": [month for month, item in matched_at_55.get("omit_each_month", {}).items()
                            if item["net_delta_pct_points"] <= 0. or item["losses_avoided"] <= 0]}}

            section["regime_models"] = {"source": specialists["source"], "prior_rules_at_55": specialists["prior_rules_at_55"],
                "independent": {cohort: {method: {side: {state: regime_result(row) for state, row in states.items()
                    if row["examined"] or row["at_55"]["specialist"]["offered"]} for side, states in sides.items()}
                    for method, sides in methods.items()} for cohort, methods in specialists["independent"].items()}}
        lower = cross.get("lower_score", {})
        if lower.get("status") == "settled" and lower.get("calibration_diagnostic", {}).get("all_reserved_receipts_complete"):
            data = lower["calibration_diagnostic"]
            section["lower_score"] = {"source": lower["source"], "funding_coverage": lower["funding_coverage"],
                **{key: data[key] for key in ("lower_2025_funded", "lower_2026_funded")},
                "independent": {cohort: {state: {name: paid(row[name]["funded"]) for name in (
                    "fixed_55", "wider_55", "earlier_unsupported_55")} for state, row in states.items()}
                    for cohort, states in data["independent"].items()}}
        nomination = cross.get("regime_nomination", {})
        funded_nomination = nomination.get("funded_comparison", {})
        if funded_nomination:
            def nomination_result(row):
                same = row["same_clock_vs_pooled"]
                budget = row.get("same_count_at_55", {})
                return {"offered": row["offered"],
                        "at_55": {arm: {"funded": paid(row[arm]["funded"]), "passes": row[arm]["passes"]}
                                  for arm in ("trial_at_55", "restricted_at_55")},
                        "same_count_at_55": {**{key: budget[key] for key in ("status", "positions_per_arm", "unmatched_trial", "unmatched_fixed",
                            "net_delta_pct_points", "losses_avoided") if key in budget}, **{arm: paid(budget[arm]["funded"])
                                  for arm in ("fixed", "trial") if arm in budget}},
                        "same_clock": {**{key: same[key] for key in ("admitted", "same_clock_pairs", "new_nominees", "baseline_below_raw_floor",
                                                                      "net_delta_pct_points", "losses_avoided")},
                            **{arm: {"funded": paid(same[arm]["funded"]), "price_hits": same[arm]["gross_direction_hits"]}
                               for arm in ("fixed", "trial")},
                            "months_that_remove_improvement": [month for month, result in same["omit_each_month"].items()
                                if result["net_delta_pct_points"] <= 0. or result["losses_avoided"] <= 0]}}

            coverage = nomination["funding_coverage"]
            selection = funded_nomination.get("selective_switch", {})
            section["regime_nomination"] = {"source": nomination["source"], "funding_coverage": {key: coverage[key] for key in (
                "required_contract_clocks", "new_exact", "reused_exact", "missing_exact")},
                "calibration_2025": funded_nomination["calibration_2025"], "independent": {cohort: {
                    method: {side: {state: nomination_result(row) for state, row in states.items() if row["offered"]}
                             for side, states in sides.items()} for method, sides in methods.items()}
                    for cohort, methods in funded_nomination["independent_by_cohort"].items()}}
            if selection:
                section["regime_nomination"]["selective_switch"] = {"earlier_pairs": selection["earlier_distinct_contract_pairs"],
                    "switch_count": len(selection["switches"]), "independent_all_regimes": {cohort: {
                        side: nomination_result(states["all"]) for side, states in sides.items()}
                        for cohort, sides in selection["independent_by_cohort"].items()}}
        holdout = cross.get("regime_specialist_holdout", {})
        if holdout.get("status") in {"settled", "incomplete_pricing"}:
            section["regime_specialist_holdout"] = holdout
        analog = cross.get("context_analog_replay", {})
        if analog.get("status") == "historical_validation":
            section["context_analog_replay"] = analog
        transfer = cross.get("contract_transfer", {})
        if transfer.get("status") == "historical_validation":
            section["contract_transfer"] = transfer
        prefill = cross.get("prefill_direction", {})
        if prefill.get("status") == "historical_validation":
            section["prefill_direction"] = prefill
        horizon = cross.get("horizon_direction", {})
        if horizon.get("status") == "historical_validation":
            section["horizon_direction"] = horizon
        btc_factor = cross.get("btc_factor", {})
        if btc_factor.get("status") == "historical_validation":
            section["btc_factor"] = btc_factor
        pair_rank = cross.get("pair_rank", {})
        if pair_rank.get("status") in {"settled", "incomplete_pricing"}:
            section["pair_rank"] = pair_rank
        uplift = cross.get("same_side_win_uplift", {})
        if uplift.get("status") == "historical_validation":
            section["same_side_win_uplift"] = uplift
        nominee_direction = cross.get("nominee_direction", {})
        if nominee_direction.get("status") == "historical_validation":
            section["nominee_direction"] = nominee_direction
        followthrough = cross.get("trend_followthrough", {})
        if followthrough.get("status") == "historical_validation":
            section["trend_followthrough"] = followthrough
        followthrough_extension = cross.get("followthrough_extension", {})
        if followthrough_extension.get("status") in {"settled", "incomplete_pricing"}:
            section["followthrough_extension"] = followthrough_extension
        admission_walk = cross.get("admission_walk", {})
        if admission_walk.get("status") == "historical_validation":
            section["admission_walk"] = admission_walk
        severity = cross.get("severity_direction", {})
        if severity.get("status") == "historical_validation":
            matched = severity["matched_by_month_regime_side_at_55"]
            aggregate = matched["all"]
            section["severity_direction"] = {**{key: severity[key] for key in ("source", "status", "fixed", "trial", "adaptive_replay")},
                "matched_at_55": {**{key: paid(aggregate[key]) for key in ("fixed", "trial")},
                                  **{key: aggregate[key] for key in ("net_delta_pct_points", "losses_avoided")}},
                "passed_contexts": [context for context, row in matched.items() if row["passes"]]}
        range_short = cross.get("range_short_transfer", {})
        if range_short.get("status") == "historical_validation":
            section["range_short_transfer"] = {
                **{key: range_short[key] for key in ("source", "status", "earlier_candidate", "recalibrated", "adaptive_2026")},
                "raw_floors": {year: {cut: {"funded": paid(row["funded"]), "without_best_trade": paid(row["without_best_trade"]),
                                              "passes": row["passes"]} for cut, row in cuts.items()}
                               for year, cuts in range_short["raw_floors"].items()}}
        early_minutes = cross.get("two_minute_direction", {})
        if early_minutes.get("status") == "historical_validation":
            section["two_minute_direction"] = early_minutes
        for key in ("funding_repricing", "closed_minute_path", "funded_break_even_curve", "regime_input_drift",
                    "factorized_probability_blend", "expanded_exact_training", "post_funding_event", "vintage_rank_transfer",
                    "direction_confidence", "pair_score_history", "cost_headroom", "major_market_direction", "local_price_paths",
                    "local_move_confirmation", "regime_breadth_sensitivity", "contract_outcome_feedback",
                    "direction_model_weights", "peer_tail_direction", "cross_section_fresh_holds", "cross_section_long_coverage",
                    "absolute_cut_walk", "conditional_tail_walk", "cross_section_confirmed_exits", "extreme_candidate_depth",
                    "cross_section_price_first", "price_first_up_short_confirmation", "entry_boundary_replay", "direction_refit",
                    "vintage_cost_calibration", "capacity_cut_replay", "admission_order_fit", "capacity_confirmation",
                    "vintage_contract_selection", "refitted_candidate_pool", "replacement_loss_risk", "quarterly_refit", "minute_label_refit",
                    "frozen_down_short_confirmation", "contract_direction_replay", "up_short_variance_extension",
                    "local_veto_pending_confirmation", "cost_consensus_transfer", "low_raw_score_transfer",
                    "low_long_archive_attribution", "minute_label_transfer", "parallel_regime_confirmation", "residual_persistence",
                    "empirical_cost_coverage", "disagreement_nomination", "rolling_score_reliability", "market_lead_lag",
                    "market_rank_transfer", "direction_recovery", "consensus_error", "paired_model_pool", "pool_score_calibration",
                    "pool_down_short_followup", "target_horizon_replay", "wide_horizon_replay", "wide_horizon_followup", "wide_horizon_extension",
                    "wide_horizon_vintage", "wide_vintage_calibration", "wide_clock_offsets", "wide_joint_outcomes", "wide_consensus_contracts",
                    "wide_payoff_direction", "wide_early_year_transfer"):
            overlay = cross.get(key, {})
            if overlay.get("status") == "historical_validation":
                section[key] = overlay
        result["cross_section_direction"] = section
    return result


def review_result_evidence(result):
    """Keep the decision inputs and link to the full accumulated paper studies."""
    paper = result.get("binance_funded_four_hour_paper")
    if not isinstance(paper, dict):
        return result
    calibrated = paper.get("calibrated_liquid_universe", {})
    universe = calibrated.get("calibrated_universe_paper", {})
    joint = universe.get("joint_direction_shadow", {})
    adaptive = joint.get("adaptive_thresholds", {})
    four_action = joint.get("four_action_observation", {})
    return_scale = joint.get("return_scale_observer", {})
    admission_recalibration = joint.get("admission_recalibration_observer", {})
    rank_depth = universe.get("candidate_rank_comparison", {}).get("rank_depth_observation", {})
    summary = {key: paper[key] for key in ("source", "status", "observed_at_kst", "same_review_slot", "hold_hours", "win_floor",
                                          "fee_per_side", "slippage_per_side", "journal_status", "admitted_by_policy_and_regime",
                                          "all_official_observations", "score_order", "independent_holdout_inventory",
                                          "historical_signed_direction", "cross_section_forward_paper") if key in paper}
    summary["calibrated_liquid_universe"] = {
        **{key: calibrated[key] for key in ("source", "status", "observed_at_kst", "same_review_slot", "score_floor", "hold_hours",
                                          "published_before_fill", "by_regime", "joint_viability_paper", "joint_disagreement_paper",
                                          "market_observation_coverage", "return_settlement_audit")
           if key in calibrated},
        "joint_direction_shadow": {
            **{key: joint[key] for key in ("status", "decisions_before_fill", "both_directions_funded", "scan", "paired_settlement_audit")
               if key in joint},
            "opportunity_filter": {key: joint["opportunity_filter"][key] for key in ("status", "overall")
                                   if key in joint.get("opportunity_filter", {})},
            "adaptive_thresholds": {key: adaptive[key] for key in ("status", "block_kst", "sealed_at_kst", "by_regime", "verification_as_of_kst",
                                                                    "minimum_verified_positions_per_rule", "minimum_verified_months_per_rule",
                                                                    "training_readiness") if key in adaptive},
            "four_action_observation": {key: four_action[key] for key in ("status", "revision", "overall") if key in four_action},
            "raw_price_direction_observer": joint.get("raw_price_direction_observer", {"status": "not_registered"}),
            "return_scale_observer": {
                **{key: return_scale[key] for key in ("status", "revision", "overall") if key in return_scale},
                "by_regime": {state: {key: detail[key] for key in ("sealed_clocks", "funded_clocks", "awaiting_four_hours", "due_without_receipts",
                                                                 "funding_window_open_after_close", "due_without_verified_settlement_after_lag",
                                                                 "at_55", "net_delta_at_same_count_pct", "passes_forward_55_profit_and_score",
                                                                 "same_contract_direction_score_order") if key in detail}
                              for state, detail in return_scale.get("by_regime", {}).items()},
            },
            "admission_recalibration_observer": {
                **{key: admission_recalibration[key] for key in ("status", "revision", "overall", "reference") if key in admission_recalibration},
                "by_regime": {state: {key: detail[key] for key in ("sealed_clocks", "funded_clocks", "awaiting_four_hours", "at_55",
                                                                 "same_contract_direction_score_order") if key in detail}
                              for state, detail in admission_recalibration.get("by_regime", {}).items()},
            },
        },
        "rank_depth_observation": {key: rank_depth[key] for key in ("status", "observed_at_kst", "overall") if key in rank_depth},
        "direction_research_evidence": direction_research_evidence(calibrated),
        "research_index": {name: {key: record[key] for key in ("source", "status", "passes_both_calendars_by_regime",
                                                               "contract_shortlist", "raw_4h_loss_breakdown", "prior_gate_diagnostics")
                                  if key in record}
                           for name, record in calibrated.items() if isinstance(record, dict) and "source" in record},
    }
    summary["full_results_file"] = f"results/{result['date']}.json"
    return {**result, "binance_funded_four_hour_paper": summary}


def compact_paper_decision(paper, *, short=False):
    def pick(row, keys):
        return {key: row[key] for key in keys if key in row}

    def paid_summary(row):
        return pick(row or {}, ("n", "wins", "win_pct", "mean_net_pct", "sum_net_pct", "meets_55_and_positive_net_in_this_sample"))

    def direction_summary(row):
        return {**pick(row, ("priced", "hits", "right_direction_without_net_win", "brier_three_way", "score_strength_aligned")),
                "funded": paid_summary(row.get("funded", {}))}

    result = pick(paper, ("source", "status", "observed_at_kst", "same_review_slot", "full_results_file", "hold_hours", "win_floor",
                          "fee_per_side", "slippage_per_side", "all_official_observations", "independent_holdout_inventory"))
    forward = paper.get("cross_section_forward_paper", {})
    if forward:
        result["cross_section_forward_paper"] = pick(forward, (
            "source", "status", "revision", "observed_at_kst", "same_review_slot", "published_clocks", "settlement_coverage",
            "sealed_score_direction_alignment", "price_direction_verification", "by_score", "adaptive_thresholds", "settlement_followup"))
        if short and "by_score" in forward:
            result["cross_section_forward_paper"]["by_score"] = {
                name: {**pick(row, ("reserved_nonoverlapping_clocks",)),
                       "by_regime": {state: {**pick(cell, ("admitted_at_55", "disjoint_direction_checks",
                                                          "actual_price_direction_hits", "actual_price_direction_hits_at_55", "performance_gate")),
                                             "funded_at_55": paid_summary(cell.get("funded_at_55", {}))}
                                     for state, cell in row.get("by_regime", {}).items()}}
                for name, row in forward["by_score"].items()}
        if prospective := forward.get("prospective_validation"):
            detail = {}
            for arm, row in prospective.get("arms", {}).items():
                profile = pick(row, ("forecast_slots", "admitted_at_55", "admitted_awaiting_maturity", "admitted_due_without_receipt",
                                     "settled_price_hits_at_55", "settled_at_55", "settlement_diagnosis", "price_directions_including_below_55",
                                     "performance_gate"))
                if contexts := row.get("by_regime_and_side"):
                    profile["by_regime_and_side"] = {state: {**pick(cell, ("months", "matched_n", "enough_evidence", "performance_gate")),
                                                               "settled": pick(cell["settled"], ("n", "wins", "win_pct", "mean_net_pct", "sum_net_pct"))}
                                                        for state, cell in contexts.items()}
                detail[arm] = profile
            result["cross_section_forward_paper"]["prospective_validation"] = {**pick(prospective, (
                "status", "source", "validation_revision", "first_signal_kst", "as_of_kst", "slots", "slots_by_regime", "qualifying_contexts")),
                "arms": detail}
        for key in ("wide_horizon_paper", "wide_vintage_consensus_paper"):
            if observer := forward.get(key):
                profile = pick(observer, ("source", "status", "revision", "wide_revision", "first_signal_kst", "as_of_kst", "slots",
                                          "qualifying_contexts", "sealed_paper_admissions"))
                profile["arms"] = {name: pick(row, ("forecast_slots", "admitted_at_55", "settled_at_55",
                                                     "price_directions_including_below_55", "settlement_diagnosis"))
                                   for name, row in observer.get("arms", {}).items()}
                profile["rules_by_side"] = {side: {state: pick(rule, ("status", "cut", "settled_training_clocks"))
                                                   for state, rule in review["by_regime"].items()}
                                            for side, review in observer.get("rules_by_side", {}).items()}
                result["cross_section_forward_paper"][key] = profile
        if not short:
            result["cross_section_forward_paper"]["parallel_observers"] = {
                name: pick(row, ("status", "revision", "mode", "observational_only", "score_floor", "funded", "price_direction_hits",
                                 "published_candidates", "settled_months", "awaiting_maturity", "missing_exact_receipts"))
                for name, row in forward.items() if isinstance(row, dict) and "revision" in row}
    historical = paper.get("historical_signed_direction", {})
    replay_2022 = historical.get("2022", {})
    bounds = replay_2022.get("funding_mark_bounds", {})
    if bounds:
        losses = bounds.get("loss_breakdown_at_55", {})
        result["historical_signed_direction"] = {"2022": {**pick(replay_2022, ("source", "status")),
            "net_at_55": bounds["at_55"], "loss_breakdown_at_55": pick(losses, ("all", "by_regime", "direction_audit_at_55")),
            "largest_opposite_price_moves_at_55": sorted(losses.get("price_opposed_at_55", []),
                                                        key=lambda row: abs(row["price_change_pct"]), reverse=True)[:2]}}
    if direct := historical.get("direct_price_score"):
        result.setdefault("historical_signed_direction", {})["direct_price_score"] = direct
    if move_size := historical.get("extreme_direct_price_score"):
        result.setdefault("historical_signed_direction", {})["extreme_direct_price_score"] = move_size
    model = paper.get("calibrated_liquid_universe", {})
    joint = model.get("joint_direction_shadow", {})
    raw = joint.get("raw_price_direction_observer", {})
    direction = model.get("direction_research_evidence", {})
    cross = direction.get("cross_section_direction", {})
    cross_summary = pick(cross, ("source", "training", "earlier_rules", "funding_coverage", "exact_2025", "extreme_2026"))
    cross_summary["independent"] = {cohort: {side: {state: pick(row, ("nomination_clocks", "highest_score")) | {
        "at_55": pick(row["at_55"], ("funded", "native_funded", "new_price_direction_hits", "old_price_direction_hits", "passes"))}
        for state, row in states.items()} for side, states in sides.items()} for cohort, sides in cross.get("independent", {}).items()}
    if short:
        for name in ("exact_2025", "extreme_2026"):
            if study := cross_summary.get(name):
                cross_summary[name] = pick(study, ("source", "status", "training", "coverage", "funding_coverage", "transferred_rules"))
        for variants in cross_summary["independent"].values():
            for contexts in variants.values():
                for profile in contexts.values():
                    measures = profile["at_55"]
                    for field in ("funded", "native_funded"):
                        if field in measures:
                            measures[field] = paid_summary(measures[field])
    index_fields = ("source", "status", "passes_both_calendars_by_regime", "passed_contexts", "passed_regimes")
    if not short:
        cross_summary["study_index"] = {name: pick(row, index_fields) for name, row in cross.items()
                                        if isinstance(row, dict) and "source" in row}
    scopes = ("all",) if short else ("all", "after_first_update")
    for name in ("quarterly_refit", "minute_label_refit"):
        if study := cross.get(name):
            results = pick(study.get("results", {}), scopes)
            if short:
                packed = {}
                for mode, row in results.get("all", {}).items():
                    matched = row.get("equal_count_month_regime_side_at_55", {})
                    packed[mode] = {"directions_and_actual_win_rate": direction_summary(row.get("directions_and_actual_win_rate", {})),
                                    "at_55": direction_summary(row.get("at_55", {})),
                                    "equal_count_month_regime_side_at_55": {**pick(matched, ("net_delta_pct_points", "losses_avoided",
                                                                                          "fixed_direction_hits", "trial_direction_hits", "passes")),
                                                                           "fixed": paid_summary(matched.get("fixed", {})),
                                                                           "trial": paid_summary(matched.get("trial", {}))}}
                results = {"all": packed} if packed else {}
            cross_summary[name] = {**pick(study, ("source", "status", "coverage", "independent_clocks", "six_hour_admission",
                                                 "six_hour_candidate_transitions")),
                                   "results": results}
    if confirmation := cross.get("capacity_confirmation"):
        cross_summary["capacity_confirmation"] = {**pick(confirmation, ("source", "status", "reserved_by_regime", "new_exact_contracts")),
                                                  "results": pick(confirmation.get("results", {}), ("all",))}
    if confirmation := cross.get("frozen_down_short_confirmation"):
        cross_summary["frozen_down_short_confirmation"] = confirmation
    if contract_replay := cross.get("contract_direction_replay"):
        cross_summary["contract_direction_replay"] = contract_replay
    if up_short_variance := cross.get("up_short_variance_extension"):
        cross_summary["up_short_variance_extension"] = up_short_variance
    if local_veto := cross.get("local_veto_pending_confirmation"):
        cross_summary["local_veto_pending_confirmation"] = local_veto
    for key in ("cost_consensus_transfer", "low_raw_score_transfer", "low_long_archive_attribution", "minute_label_transfer",
                "parallel_regime_confirmation", "residual_persistence", "empirical_cost_coverage", "disagreement_nomination",
                "rolling_score_reliability", "market_lead_lag", "market_rank_transfer", "direction_recovery", "consensus_error",
                "paired_model_pool", "pool_score_calibration", "pool_down_short_followup", "target_horizon_replay", "wide_horizon_replay",
                "wide_horizon_followup", "wide_horizon_extension", "wide_horizon_vintage", "wide_vintage_calibration", "wide_clock_offsets",
                "wide_joint_outcomes", "wide_consensus_contracts", "wide_payoff_direction", "wide_early_year_transfer"):
        if study := cross.get(key):
            cross_summary[key] = study
    if short and (extension := cross_summary.get("wide_horizon_extension")):
        cross_summary["wide_horizon_extension"] = {
            **pick(extension, ("source", "status", "reserved_clocks", "scored_clocks", "funding_coverage", "dynamic")),
            "by_sample": {scope: {arm: pick(row, ("n", "wins", "sum_net_pct", "passes_deletions", "matched_passes"))
                                  for arm, row in methods.items()}
                          for scope, methods in extension.get("by_sample", {}).items()
                          if scope not in ("first_half", "second_half")},
        }
    if short and (calibration := cross_summary.get("wide_vintage_calibration")):
        calibration_metrics = ("price_hits", "n", "wins", "sum_net_pct", "passes_deletions",
                               "same_count_n", "same_count_net_delta_pct_points", "same_count_losses_avoided", "same_count_passes")
        cross_summary["wide_vintage_calibration"] = {
            **pick(calibration, ("source", "status", "adaptive_admissions")),
            "calibration": pick(calibration.get("calibration", {}), ("fit_before_kst", "settled_contracts", "model_agreements")),
            "results": {scope: {arm: pick(row, calibration_metrics) for arm, row in arms.items()}
                        for scope, arms in calibration.get("results", {}).items()},
        }
    if short and (offsets := cross_summary.get("wide_clock_offsets")):
        cross_summary["wide_clock_offsets"] = {
            **pick(offsets, ("source", "status", "training_grids", "adaptive_admissions")),
            "by_calendar": pick(offsets.get("by_calendar", {}), ("all", "unused_extension", "extension_offset_3")),
            "by_evaluation_offset": pick(offsets.get("by_evaluation_offset", {}), ("3",)),
        }
    if short and (joint_outcomes := cross_summary.get("wide_joint_outcomes")):
        cross_summary["wide_joint_outcomes"] = {
            **pick(joint_outcomes, ("source", "status", "fit", "funding_wins_against_price_sign", "adaptive_admissions")),
            "outcomes": pick(joint_outcomes.get("outcomes", {}),
                             ("all", "unused_extension", "paper_clock_offset", "extension_paper_clock_offset")),
        }
    if short and (contracts := cross_summary.get("wide_consensus_contracts")):
        cross_summary["wide_consensus_contracts"] = {
            **pick(contracts, ("source", "status", "scoring", "quote_coverage", "priced_options_upper_bound", "direction_ceiling",
                               "adaptive_admissions")),
            "comparisons": pick(contracts.get("comparisons", {}), ("all", "first_half", "second_half")),
        }
    if short and (weighted := cross_summary.get("wide_payoff_direction")):
        cross_summary["wide_payoff_direction"] = {
            **pick(weighted, ("source", "status", "fit", "adaptive_admissions")),
            "outcomes": pick(weighted.get("outcomes", {}), ("all", "unused_extension", "extension_paper_clock_offset")),
        }
    if short and (early := cross_summary.get("wide_early_year_transfer")):
        cross_summary["wide_early_year_transfer"] = pick(
            early, ("source", "status", "training_dates", "feature_coverage", "years", "adaptive_admissions"))
    if not short and (walk := cross.get("admission_walk")):
        cross_summary["admission_walk"] = walk
    result["calibrated_liquid_universe"] = {**pick(model, ("source", "status", "by_regime", "market_observation_coverage", "return_settlement_audit")),
        "joint_direction_shadow": {**pick(joint, ("status", "adaptive_thresholds")), "raw_price_direction_observer": pick(raw, (
            "status", "revision", "published_before_fill", "sealed_score_direction_alignment", "overall", "adaptive_thresholds", "independent_settlement_audit"))},
        "direction_research_evidence": {**pick(direction, ("candidate_depth",)), "cross_section_direction": cross_summary,
            "native_direction": pick(direction.get("native_direction", {}), ("source", "actual_earlier_price_profiles"))},
        "research_index": {name: pick(row, index_fields) for name, row in model.get("research_index", {}).items() if not short}}
    return result


def final_review_evidence(payload, *, short=False):
    result = payload["result"]
    proposal = payload["claude"]
    reply = payload["gpt"]
    loss = result.get("loss_cases") or {}
    loss_summary = {key: loss[key] for key in ("leverage", "threshold_roi", "all", "halves", "pnl3_of_loss_cases") if key in loss}
    if "model_5x" in loss:
        model = loss["model_5x"]
        loss_summary["model_5x"] = {key: model[key] for key in (
            "n", "loss_n", "touch_n", "liq5_n", "uncertain_n", "account_matches", "unmatched_account_n",
            "account_match_method", "time_basis", "account_match_coverage")
            if key in model}
    if "account_source_error" in loss:
        loss_summary["account_source_error"] = loss["account_source_error"]
    account = proposal.get("auto_entry_losses", {})
    account_summary = {key: account[key] for key in ("window_start_kst", "window_end_kst", "account_snapshot_fresh", "account_snapshot_kst", "matched_records",
                                                    "realized_loss_count", "unrealized_loss_count") if key in account}
    basis = {key: result[key] for key in ("date", "run_id", "data_start", "data_end", "prediction_end", "server_profile",
                                          "entry_rule", "candidates", "binance_funded_four_hour_paper", "binance_operational_readback")
             if key in result}
    if "binance_funded_four_hour_paper" in basis:
        basis["binance_funded_four_hour_paper"] = compact_paper_decision(basis["binance_funded_four_hour_paper"], short=short)
    basis["loss_cases"] = loss_summary
    original = {key: proposal[key] for key in ("proposal", "loss_analysis", "cut", "entry_rule", "rule_trial") if key in proposal}
    original["auto_entry_losses"] = account_summary
    critique = {key: reply[key] for key in ("assessment", "improvements", "loss_review", "cut", "entry_rule") if key in reply}
    if short:
        for opinion in (original, critique):
            for key in ("proposal", "loss_analysis", "assessment", "improvements", "loss_review"):
                if key in opinion:
                    opinion[key] = opinion[key][:1200]
    return {"result": basis, "claude": original, "gpt": critique, "previous_code_change": payload.get("previous_code_change")}


def return_review_basis(result):
    paper = result.get("binance_funded_four_hour_paper") or {}
    calibrated = paper.get("calibrated_liquid_universe") or {}
    joint = calibrated.get("joint_direction_shadow") or {}
    observer = joint.get("return_scale_observer") or {}
    if "revision" not in observer:
        return None
    fields = ("sealed_clocks", "funded_clocks", "awaiting_four_hours", "due_without_receipts")
    overall = observer.get("overall", {})
    return {"observed_at_kst": calibrated.get("observed_at_kst"), "same_review_slot": calibrated.get("same_review_slot"),
            "observer_revision": observer["revision"], "observer_status": observer.get("status"),
            "adaptive_block_kst": joint.get("adaptive_thresholds", {}).get("block_kst"),
            **{field: overall[field] for field in fields if field in overall}}


def proposal_review_evidence(payload, *, short=False):
    result = payload["result"]
    account = payload["auto_entry_losses"]
    compact = final_review_evidence({**payload, "claude": {}, "gpt": {}}, short=short)["result"]
    compact.update({key: result[key] for key in ("engine", "p_up_max", "take_profit_pct", "split") if key in result})
    loss = result.get("loss_cases") or {}
    evidence = compact["loss_cases"]
    evidence.update({key: loss[key] for key in ("feature_medians", "feature_buckets", "filter_candidates", "filter_note",
                                                "by_month", "by_hour_kst", "repeat_tickers") if key in loss})
    detail_limit = 2 if short else 6

    def samples(data, keys):
        return {key: data[key][:detail_limit] if isinstance(data[key], list) else data[key] for key in keys if key in data}

    evidence.update(samples(loss, ("worst_cases", "touch_recovered_worst")))
    if "model_5x" in evidence:
        model = loss["model_5x"]
        evidence["model_5x"].update(samples(model, ("classification_changes", "matched_account_examples", "account_model_mismatches",
                                                 "account_model_mismatch_key_misses")))
    if "account_refresh" in loss:
        evidence["account_refresh"] = loss["account_refresh"]
    trimmed_account = {key: value[:detail_limit] if isinstance(value, list) else value for key, value in account.items()}
    return {"result": compact, "auto_entry_losses": trimmed_account}


def binance_operational_filter_snapshot(root):
    source = "results/score_entry_binance_operational_filter_replay.json"
    try:
        report = read_json(root / source)
        if report["status"] != "historical_operational_filter_replay":
            return {"source": source, "status": report["status"]}
        plans, outcomes = report["plan"], report["evidence"]
        signature = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (report["settings"]["hold_minutes"] != 240 or report["settings"]["comparison_cut"] != .55
                or signature(plans) != report["seal_sha256"] or signature(outcomes) != report["evidence_sha256"]
                or any(row["snapshot_at"] >= row["timestamp"] for scenario in plans.values()
                       for rows in scenario.values() for row in rows)):
            return {"source": source, "status": "source_mismatch"}

        def describe(result):
            paid = result["all"]["paid"]
            same = result["identical_clock_and_side"]
            return {"offers": result["all"]["offers"], "missing_exact": result["all"]["missing_exact"],
                    **{key: paid[key] for key in ("n", "wins", "sum_net_pct")},
                    "earlier": {key: result["earlier"]["paid"][key] for key in ("n", "wins", "sum_net_pct")},
                    "later": {key: result["later"]["paid"][key] for key in ("n", "wins", "sum_net_pct")},
                    "same_clock_and_side_n": same["n"], "same_clock_base_wins": same["base"]["wins"],
                    "same_clock_wins": same["trial"]["wins"], "matched_net_delta_pct_points": same["net_delta_pct_points"],
                    "passes_count_cost_robustness": result["same_trade_count"]["passes"]}

        slots = {name: {arm: describe(result) for arm, result in outcomes[name].items()}
                 for name in ("fixed_grid", "server_edge")}
        capacity = outcomes["capacity"]
        return {"source": source, "status": report["status"], "observed_at_kst": report["observed_at_kst"],
                "available_clocks": report["available_clocks"], "replay": slots,
                **{key: report[key] for key in ("fee_per_side", "slippage_per_side")},
                "capacity": {**{key: capacity[key] for key in ("matched_4h_slots", "equal_allocation_difference_pct_points")},
                             **{choice: {key: capacity[choice][key] for key in ("n", "wins", "sum_net_pct")}
                                for choice in ("one_pick", "two_picks_at_same_total_allocation")}}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def binance_operational_readback(root):
    local = {}
    # The client's saved setting can be more recent than the operational outcome sample.
    for base in (DOCUMENTS, root):
        path = base / "prob_filter.json"
        if path.is_file():
            try:
                setting = read_json(path).get("on")
                if type(setting) is bool:
                    local["current_client_probability_filter"] = setting
                break
            except (OSError, ValueError, TypeError, AttributeError):
                break
    filter_replay = binance_operational_filter_snapshot(root)
    if filter_replay["status"] == "historical_operational_filter_replay":
        local["filter_replay"] = filter_replay
    source = "results/score_entry_binance_operational_readback.json"
    try:
        report = read_json(root / source)
        if report["status"] != "historical_operational_audit" or report["hold_minutes"] != 240:
            return {**local, "source": source, "status": "source_mismatch"}
        fields = ("n", "wins", "win_pct", "sum_net_pct")
        rows = {name: {"confirmed_in_replay": row["confirmed"], "correct_price_directions": row["price_directions_correct"],
                       "correct_direction_but_lost": row["price_direction_correct_but_lost"],
                       "aligned_direction_fields": row["direction_fields_aligned"],
                       "with_direction_fields": row["with_comparable_direction_fields"],
                       "entry_matches_higher_display_score": row["higher_side_score_matches_entry"],
                       "with_distinct_display_side_scores": row["with_distinct_side_scores"],
                       "paid": {key: row["paid"][key] for key in fields}}
                for name, row in report["four_hour_replay"].items()}
        disjoint = {name: {"reserved": item["confirmed"], "paid": {key: item["paid"][key] for key in fields},
                           "entry_months": item["settled_entry_months"],
                           "without_largest_trade": {key: item["paid_omitting_largest_trade"][key] for key in fields}}
                    for name, item in report["nonoverlapping_replay"].items()}
        return {**local, "source": source, "status": report["status"], "observed_at_kst": report["observed_at_kst"],
                "classification_basis": "Pre-request client verdict compared with the raw and filtered server verdicts. "
                                        "A four-hour replay uses the first full minute after a successful paper entry acknowledgment.",
                "confirmed_entry_paths": report["confirmed_entry_paths"], "four_hour_replay": rows, "nonoverlapping_replay": disjoint}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {**local, "source": source, "status": "not_available"}


class ReviewAgentTimeout(RuntimeError):
    """An analysis stage exhausted its allowed response attempts."""


def review_context_limit(error):
    message = str(error).casefold()
    return any(marker in message for marker in ("prompt is too long", "context length exceeded", "context window exceeded",
                                                  "maximum context length", "context_length_exceeded"))


def ask_review_stage(name, stage, instruction, full, shortened, fields, *, timeout, retry_timeout):
    # These timed decisions use a frozen evidence package. Keep the desktop session's editing settings separate.
    effort = {"reasoning_effort": "high"} if name == "codex" else {}
    try:
        return ask(name, instruction, full, fields, timeout=timeout, **effort)
    except (subprocess.TimeoutExpired, RuntimeError) as error:
        if isinstance(error, RuntimeError) and not review_context_limit(error):
            raise
        run_id = full["result"]["run_id"]
        cause = "exceeded the context limit" if isinstance(error, RuntimeError) else "timed out"
        print(f"{stage} {cause} for {run_id}; retrying with the reduced decision evidence", flush=True)
        retry_effort = {"reasoning_effort": "medium"} if name == "codex" else {}
        try:
            return ask(name, instruction + " 각 항목의 결정과 수치 근거를 간결하게 적으세요.", shortened, fields,
                       timeout=retry_timeout, **retry_effort)
        except subprocess.TimeoutExpired as error:
            raise ReviewAgentTimeout(f"{stage} for {run_id} timed out twice") from error


def propose_review(author, instruction, payload, fields):
    return ask_review_stage(author, "Proposal", instruction, proposal_review_evidence(payload),
                            proposal_review_evidence(payload, short=True), fields,
                            timeout=PROPOSAL_REVIEW_TIMEOUT, retry_timeout=PROPOSAL_REVIEW_TIMEOUT)


def finalize_review(author, instruction, payload, fields):
    return ask_review_stage(author, "Final review", instruction, final_review_evidence(payload), final_review_evidence(payload, short=True),
                            fields, timeout=FINAL_REVIEW_TIMEOUT, retry_timeout=FINAL_REVIEW_RETRY_TIMEOUT)


def critique_review(critic, instruction, payload, fields):
    evidence = final_review_evidence({**payload, "gpt": {}}, short=True)
    del evidence["gpt"]
    loss = payload["result"].get("loss_cases") or {}
    proposal = payload["claude"]
    account = proposal.get("auto_entry_losses") or {}
    examples = {key: account[key][:4] for key in (
        "loss_examples", "comparison_examples", "observed_breach_examples") if key in account}
    model = loss.get("model_5x") or {}
    samples = {key: model[key][:4] for key in ("classification_changes", "matched_account_examples") if key in model}
    diagnostics = {key: loss[key] for key in ("feature_medians", "by_month", "filter_note") if key in loss}
    with_examples = {**evidence, "account_examples": examples, "model_examples": samples, "loss_diagnostics": diagnostics,
                     "claude": {**evidence["claude"], **{key: proposal[key] for key in ("proposal", "loss_analysis") if key in proposal}}}
    return ask_review_stage(critic, "Critique", instruction, with_examples, evidence, fields,
                            timeout=CRITIQUE_REVIEW_TIMEOUT, retry_timeout=CRITIQUE_REVIEW_RETRY_TIMEOUT)


def git(directory, *arguments, input_text=None):
    environment = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
    response = subprocess.run(
        ["git", "-C", str(directory), *arguments], input=input_text, capture_output=True,
        env=environment, encoding="utf-8", errors="replace", timeout=90,
    )
    if response.returncode:
        raise RuntimeError(f"git {arguments[0]} failed: {response.stderr.strip()[-1500:]}")
    return response.stdout.strip()


def git_bytes(directory, *arguments, input_bytes=None):
    environment = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
    response = subprocess.run(["git", "-C", str(directory), *arguments], input=input_bytes,
                              capture_output=True, env=environment, timeout=90)
    if response.returncode:
        raise RuntimeError(f"git {arguments[0]} failed: "
                           f"{response.stderr.decode('utf-8', 'replace').strip()[-1500:]}")
    return response.stdout


def publish_strategy(root, strategy):
    rule = strategy.get("entry_rule", DEFAULT_RULE)
    config = {key: value for key, value in strategy.items() if key != "git_commit"}
    config["entry_rule"] = rule
    content = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
    return publish_files(root, {STRATEGY_FILE: content, RULE_PATH: rule_source(rule)},
                         f"Update simulation strategy to {strategy['cut']} ({strategy['source_run']})")


def publish_files(root, files, message, expected=None):
    repository = root / "results" / ".strategy-git"
    if not (repository / "HEAD").exists():
        repository.mkdir(parents=True, exist_ok=True)
        git(repository, "init", "--bare")
    remote = git(root, "remote", "get-url", "--push", "origin")
    git(repository, "fetch", "--depth", "1", "--no-tags", remote, PUBLISH_REF)
    base = git(repository, "rev-parse", "FETCH_HEAD")
    git(repository, "read-tree", base)
    for path, data in files.items():
        if expected is not None:
            # [2026-12-07] 줄바꿈(CRLF/LF) 차이는 무시하고 내용만 비교, 새 blob은 원격 파일과 같은 줄바꿈으로
            remote_raw = git_bytes(repository, "cat-file", "blob", f"{base}:{path}")
            remote_text = remote_raw.decode("utf-8-sig").replace("\r\n", "\n")
            if remote_text != expected.lstrip("\ufeff").replace("\r\n", "\n"):
                raise ValueError(f"Remote file changed before publishing: {path}")
            body = data.lstrip("\ufeff").replace("\r\n", "\n")
            if b"\r\n" in remote_raw:
                body = body.replace("\n", "\r\n")
            prefix = b"\xef\xbb\xbf" if remote_raw.startswith(b"\xef\xbb\xbf") else b""
            blob = git_bytes(repository, "hash-object", "-w", "--stdin",
                             input_bytes=prefix + body.encode("utf-8")).decode().strip()
            git(repository, "update-index", "--add", "--cacheinfo", f"100644,{blob},{path}")
            continue
        blob = git(repository, "hash-object", "-w", "--stdin", input_text=data)
        git(repository, "update-index", "--add", "--cacheinfo", f"100644,{blob},{path}")
    tree = git(repository, "write-tree")
    if tree == git(repository, "rev-parse", f"{base}^{{tree}}"):
        return base
    author = git(root, "config", "--get", "user.name")
    email = git(root, "config", "--get", "user.email")
    commit = git(
        repository, "-c", f"user.name={author}", "-c", f"user.email={email}",
        "commit-tree", tree, "-p", base, "-m",
        message,
    )
    git(repository, "push", remote, f"{commit}:{PUBLISH_REF}")
    return commit


class CodeReviewRejected(ValueError):
    def __init__(self, reviewer, reason, fix):
        super().__init__(f"{reviewer} rejected the patch: {reason}")
        self.feedback = {"reviewer": reviewer, "reason": reason, "fix": fix}


def loss_cases_replay_evidence(root, run_id, candidate, baseline):
    try:
        slot = datetime.fromisoformat(run_id)
        path = root / "results" / "verification" / f"binance_loss_case_candidate_{slot:%Y-%m-%d_%H%M}.json"
        replay = read_json(path)
        normalized = candidate.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        if (replay["status"] != "actual_replay_passed" or replay["run_id"] != run_id
                or replay["candidate_text_sha256"] != sha256(normalized.encode("utf-8")).hexdigest()
                or replay["baseline_statistics"] != baseline or replay["existing_output_identical"] is not True):
            return None
        fields = ("candidate_sha256", "verified_at_kst", "baseline_statistics", "existing_output_identical",
                  "separate_isolated_import_passed", "candidate_self_check_completed", "actual_anonymized_row_confirmed", "diagnostics")
        return {"source": path.relative_to(root).as_posix(), **{field: replay[field] for field in fields},
                **({"pipeline_execution": replay["pipeline_execution"]} if "pipeline_execution" in replay else {})}
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        return None


def run_stop_report_replay(root, run_id, candidate, baseline, expected_source):
    command = [executable("codex")]
    if os.name == "nt":
        command += ["-c", "features.prefer_mxc=true"]
    runner = root / STOP_REPORT_REPLAY_SCRIPT
    script_sha256 = sha256(runner.read_bytes()).hexdigest()
    head_blob = git(root, "rev-parse", "HEAD:loss_cases.py").strip()
    baseline_path = root / "loss_cases.py"
    head_source = git_bytes(root, "show", head_blob).decode("utf-8")
    if head_source.splitlines() != baseline_path.read_text(encoding="utf-8").splitlines():
        raise ValueError("The local baseline loss report does not match HEAD")
    scope = subprocess.run(["git", "diff", "--no-index", "--stat", "--", str(baseline_path), str(candidate)],
                           cwd=root, capture_output=True, check=False, encoding="utf-8", errors="replace", timeout=30)
    if scope.returncode != 1 or "1 file changed" not in scope.stdout:
        raise ValueError("Could not verify the stop report candidate changes one file")
    result = subprocess.run([*command, "sandbox", "--include-managed-config", "--permission-profile", ":workspace", "--",
                             sys.executable, "-I", "-B", "-X", "utf8", str(runner), run_id, str(candidate), head_blob],
                            cwd=candidate.parent, capture_output=True, encoding="utf-8", errors="replace", timeout=STOP_REPORT_REPLAY_TIMEOUT)
    if result.returncode:
        raise ValueError(f"Isolated stop report replay exited with {result.returncode}: {_clip(result.stderr, 900)}")
    lines = result.stdout.strip().splitlines()
    if not lines or lines[-1] != "OK":
        raise ValueError("The isolated stop report replay did not finish its checks")
    raw = lines[-2]
    replay = json.loads(raw)
    normalized = expected_source.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if (replay["status"] != "actual_replay_passed" or replay["run_id"] != run_id or replay["baseline_statistics"] != baseline
            or replay["candidate_text_sha256"] != sha256(normalized.encode("utf-8")).hexdigest()
            or replay["verification_script_sha256"] != script_sha256
            or candidate.read_text(encoding="utf-8") != expected_source or replay["existing_output_identical"] is not True):
        raise ValueError("Isolated verification does not match the requested candidate and baseline")
    replay["pipeline_execution"] = {"exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
                                    "cwd": str(candidate.parent), "head_blob": head_blob, "script_sha256": script_sha256,
                                    "head_source_sha256": sha256(head_source.encode("utf-8")).hexdigest(),
                                    "git_diff_stat": scope.stdout.strip()}
    slot = datetime.fromisoformat(run_id)
    target = root / "results" / "verification" / f"binance_loss_case_candidate_{slot:%Y-%m-%d_%H%M}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json(target, replay)


def loss_cases_review_context(root, run_id, candidate, *, stop_report_candidate=None):
    source_text = candidate.lstrip("\ufeff")
    functions = ("case_report", "summarize_backtest", "_account_model_mismatches")
    candidate_context = {node.name: ast.get_source_segment(source_text, node) for node in ast.parse(source_text).body
                         if isinstance(node, ast.FunctionDef) and node.name in functions}
    source = (root / "auto_entry_loss_review.py").read_text(encoding="utf-8")
    fields = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == "paper_account_records":
            for entry in ast.walk(node):
                if isinstance(entry, ast.Dict):
                    names = {key.value for key in entry.keys if isinstance(key, ast.Constant) and isinstance(key.value, str)}
                    if "actual_roi" in names:
                        fields.update(names)
    result_path = root / "results" / f"{run_id[:10]}.json"
    try:
        outcome = read_json(result_path)["runs"][run_id]["loss_cases"]
        legacy, modeled = outcome["all"], outcome["model_5x"]
        baseline = {key: legacy[key] for key in ("n", "loss_n", "touch_n", "liq5_n", "pnl5")}
        baseline["account_matches"] = modeled["account_matches"]
        baseline["modeled_touch_n"] = modeled["touch_n"]
        fields_seen = sorted({key for row in modeled["matched_account_examples"] for key in row})
    except (OSError, TypeError, ValueError, KeyError):
        baseline, fields_seen = None, []
    replay = loss_cases_replay_evidence(root, run_id, candidate, baseline)
    replay_error = None
    script = None
    if stop_report_candidate is not None:
        try:
            if baseline is None:
                raise ValueError("The original simulation statistics were not saved")
            script_source = (root / STOP_REPORT_REPLAY_SCRIPT).read_bytes()
            script = {"source": script_source.decode("utf-8"), "sha256": sha256(script_source).hexdigest()}
            if ((replay or {}).get("pipeline_execution") or {}).get("script_sha256") != script["sha256"]:
                replay = None
                run_stop_report_replay(root, run_id, stop_report_candidate, baseline, candidate)
                replay = loss_cases_replay_evidence(root, run_id, candidate, baseline)
        except (OSError, RuntimeError, TypeError, ValueError, IndexError, KeyError, subprocess.SubprocessError) as error:
            replay_error = str(error)
    return {"candidate_reporting_functions": candidate_context, "account_input_fields": sorted(fields),
            "saved_matched_report_fields": fields_seen, "published_baseline_counts_before_edit": baseline,
            "executed_replay_verification": replay, "executed_replay_error": replay_error,
            **({"verification_script": script} if script else {})}


AUTO_LOG_MIGRATION_PROBE = """
import ast
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

source = Path(sys.argv[1])
body = ast.parse(source.read_text(encoding='utf-8-sig')).body
constants = {'_AUTO_LOG_BASE', '_SHORT_GATE_FIELDS', '_AUTO_LOG_EXTRA'}
nodes = [node for node in body if
         (isinstance(node, ast.FunctionDef) and node.name == '_prepare_auto_log') or
         (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets))]
with tempfile.TemporaryDirectory(dir=source.parent) as workspace:
    path = Path(workspace) / 'paper.csv'
    scope = {'csv': csv, 'os': os, 'tempfile': tempfile, 'AUTO_ENTRY_LOG': str(path)}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), scope)
    header = list(scope['_AUTO_LOG_BASE'])
    original = ['time', 'binance', 'BEFORE', 'short', '', '', '', 'submitted', 'original']
    concurrent = ['time', 'binance', 'DURING', 'short', '', '', '', 'submitted', 'legacy writer']

    def seed():
        with path.open('w', newline='', encoding='utf-8') as log:
            csv.writer(log).writerows([header, original])

    def read():
        with path.open(newline='', encoding='utf-8-sig') as log:
            return list(csv.reader(log))

    seed()
    expanded = scope['_prepare_auto_log']()
    rows = read()
    compatible = bool(expanded and rows[0] == header + list(scope['_AUTO_LOG_EXTRA']) and rows[1:] == [original])
    seed()
    replace = os.replace
    injected = False

    def replacement(src, dst):
        global injected
        if Path(dst).resolve() == path.resolve() and not injected:
            with path.open('a', newline='', encoding='utf-8') as log:
                csv.writer(log).writerow(concurrent)
            injected = True
        return replace(src, dst)

    with patch.object(os, 'replace', side_effect=replacement):
        scope['_prepare_auto_log']()
    rows = read()
    print(json.dumps({'ordinary_migration_preserved_rows': compatible, 'legacy_append_injected': injected,
                      'both_rows_preserved': rows[1:] == [original, concurrent]}))
"""
AUTO_LOG_MIGRATION_FAILURE = "CSV migration did not preserve all rows in the isolated replay"
AUTO_LOG_MIGRATION_FIX = (
    "같은 9열 원본에 os.replace 직전 들어오는 기존 기록자의 행도 보존해야 합니다. "
    "교체 전 stat 검사나 새 작성자끼리의 잠금만으로는 이 행을 지킬 수 없습니다. "
    "원본 교체 후에도 이전 원본에서 추가된 행을 잃지 않는 방식을 검증하고, "
    "합의 조건을 지킬 수 없다면 데이터 파일을 바꾸지 말고 이유를 보고하세요."
)


def auto_log_migration_evidence(candidate):
    command = [executable("codex")]
    if os.name == "nt":
        command += ["-c", "features.prefer_mxc=true"]
    result = subprocess.run([*command, "sandbox", "--include-managed-config", "--permission-profile", ":workspace", "--",
                              sys.executable, "-I", "-c", AUTO_LOG_MIGRATION_PROBE, str(candidate)],
                            cwd=candidate.parent, capture_output=True, check=False, timeout=90)
    if result.returncode:
        diagnostic = result.stderr.decode("utf-8", errors="replace")
        raise ValueError(f"The isolated CSV migration check could not run: {_clip(diagnostic, 600)}")
    evidence = json.loads(result.stdout)
    if set(evidence) != {"ordinary_migration_preserved_rows", "legacy_append_injected", "both_rows_preserved"}:
        raise ValueError("The isolated CSV migration check did not report all outcomes")
    return evidence


def apply_code_change(root, run_id, target, plan, editor_name=CODE_EDITOR, reviewer_name=CODE_REVIEWER, *, initial_feedback=None,
                      prepared_patch=None):
    if is_manual_cleanup_plan(plan):
        raise ValueError("Position cleanup is handled manually")
    if target not in CODE_TARGETS:
        raise ValueError("Code target is outside the approved file list")
    path = root / target
    if path.is_symlink() or path.resolve().parent != root.resolve():
        raise ValueError("Invalid source path")
    before = path.read_text(encoding="utf-8")
    # Windows may retain a handle after the editor exits. Cleanup must not
    # discard a patch that has already passed review.
    with tempfile.TemporaryDirectory(dir=root / "results", ignore_cleanup_errors=True) as temporary:
        work = Path(temporary)
        candidate = work / target
        candidate.write_text(before, encoding="utf-8")
        # [2026-12-08 사용자 요청] 검토자가 거부만 하지 말고 대안·해결책을 내게 하고, 작성자가 그 해결책으로 한 번 더 고쳐 재검토
        # [2026-12-08 사용자 요청] 역할 교대: 코드 작성 CODE_EDITOR(GPT), diff 검토 CODE_REVIEWER(Claude)
        # [2026-12-09 사용자 요청] 단독 운영이면 editor_name == reviewer_name (별도 세션: 호출마다 새 세션)
        editor, reviewer = AGENT_NAMES[editor_name], AGENT_NAMES[reviewer_name]
        note = solo_note(editor_name, reviewer_name)
        edit_rule = ("명령 실행 없이 Read와 Edit만 사용하세요." if editor_name == "claude" else
                     "작업 폴더의 지정 파일 하나만 편집하세요. 다른 파일을 만들거나 지우지 말고, 네트워크·git·"
                     "서비스 실행이나 재시작 명령은 쓰지 마세요. " + ISOLATED_IMPORT_GUIDANCE)
        edit_rule += (" 진단만 추가하는 경우 기존 로그 경로 상수의 자료형과 기존 CSV 포맷을 보존하세요. "
                      "합의안의 옵션 이름이 이미 쓰이고 있으면 새 옵션에 고유한 이름을 쓰고, "
                      "검증 보고에 기존 진단과 새 진단이 함께 동작하는지 적으세요.")
        feedback = initial_feedback
        report_fields = {"summary": "string", "verification": "string"}
        evidence_instruction = (" verification에는 실제로 실행한 검증 명령과 결과를 적으세요. "
                                "실행할 수 없는 검증은 그 이유를 적고, 계좌 식별 정보나 개별 포지션은 인용하지 마세요.")
        for attempt in range(1, CODE_REVIEW_ROUNDS + 1):
            if attempt == 1 and prepared_patch is not None:
                content, edited = prepared_patch
                candidate.write_text(content, encoding="utf-8")
            elif feedback is None:
                edited = ask(editor_name, note + "합의된 개선안 한 건을 작업 폴더의 지정 파일에만 반영하세요. " + edit_rule + evidence_instruction,
                    {"file": target, "plan": plan, "changed_line_limit": CODE_LINE_LIMIT, "manual_cleanup_edits": "excluded"},
                    report_fields, edit_directory=work, timeout=CODE_EDIT_TIMEOUT)
            else:
                if feedback.get("empty_patch"):
                    rejection = "직전 편집이 파일을 수정하지 않아 검토할 diff가 없습니다. "
                elif feedback.get("local_check"):
                    rejection = "이 합의안의 이전 수정이 독립 실행 검증에서 탈락했습니다. "
                else:
                    rejection = f"{reviewer}가 직전 수정안을 거부하면서 해결책을 제시했습니다. "
                edited = ask(editor_name, note + rejection + "작업 폴더의 지정 파일을 그 fix대로 고쳐 거부 사유를 해소하세요. 합의안의 목적은 유지하세요. "
                    + edit_rule + evidence_instruction,
                    {"file": target, "plan": plan, "changed_line_limit": CODE_LINE_LIMIT,
                     "review_reason": feedback["reason"], "review_fix": feedback["fix"], "manual_cleanup_edits": "excluded"},
                    report_fields, edit_directory=work, timeout=CODE_EDIT_TIMEOUT)
            if candidate.is_symlink() or set(work.iterdir()) != {candidate}:
                raise ValueError(f"{editor} changed an unexpected file")
            after = candidate.read_text(encoding="utf-8")
            diff = list(difflib.unified_diff(before.splitlines(), after.splitlines(),
                                            fromfile=target, tofile=target, lineterm=""))
            changed_lines = sum(line.startswith(("+", "-")) for line in diff[2:])
            if not changed_lines:
                detail = _clip(edited.get("summary"), 700)
                feedback = {"empty_patch": True, "reason": f"지정 파일에 변경이 없습니다. 작성자 보고: {detail}",
                            "fix": "작업 폴더의 지정 파일에 합의안을 저장하고 실제 diff를 확인하세요. 합의 조건을 모두 지킬 수 없다면 충돌하는 조건을 구체적으로 보고하세요."}
                if attempt < CODE_REVIEW_ROUNDS:
                    continue
                raise ValueError(f"The editor returned no source changes. {detail}")
            if changed_lines > CODE_LINE_LIMIT:  # [2026-12-07 사용자 요청] 1000줄 제한, diff 크기 제한 없음
                raise ValueError(f"Patch exceeds {CODE_LINE_LIMIT} changed lines ({changed_lines})")
            compile(after.lstrip("\ufeff"), target, "exec")
            if changes_manual_cleanup(before, after, diff):
                raise ValueError("The candidate changes code reserved for manual position cleanup")
            evidence = {"editor_report": edited, "syntax_compiled": True}
            if target == "loss_cases.py":
                adds_hourly_stop = "\ndef stop_sim(" in after and "\ndef stop_sim(" not in before
                adds_minute_stop = ("MINUTE_STOP_SIM_ENABLED" not in before
                                    and "MINUTE_STOP_SIM_ENABLED" in after and "minute_stop_sim" in after)
                contains_new_stop = adds_hourly_stop or adds_minute_stop
                evidence["loss_report_context"] = context = loss_cases_review_context(
                    root, run_id, after, stop_report_candidate=candidate if contains_new_stop else None)
                if candidate.is_symlink() or candidate.read_text(encoding="utf-8") != after or set(work.iterdir()) != {candidate}:
                    raise ValueError("The isolated stop report check changed the candidate or its workspace")
                if contains_new_stop and not (context["executed_replay_verification"] or {}).get("pipeline_execution"):
                    reason = f"Stop report replay did not pass: {context['executed_replay_error']}"
                    if attempt == CODE_REVIEW_ROUNDS:
                        raise ValueError(reason)
                    feedback = {"local_check": True, "reason": reason,
                                "fix": "실제 저장된 백테스트와 합성 사례에서 진단 추가 전후를 비교하고 실패 원인을 해결하세요."}
                    continue
                if contains_new_stop:
                    replay = context["executed_replay_verification"]
                    evidence["editor_report"] = {"summary": edited.get("summary", ""),
                                                 "verification": replay["diagnostics"],
                                                 "verification_script_sha256": context["verification_script"]["sha256"]}
            if target == "trading_client.py" and "def _prepare_auto_log(" in after:
                checked = auto_log_migration_evidence(candidate)
                if candidate.is_symlink() or candidate.read_text(encoding="utf-8") != after or set(work.iterdir()) != {candidate}:
                    raise ValueError("The isolated CSV check changed the candidate or its workspace")
                evidence["auto_log_migration_replay"] = checked
                if not all(value is True for value in checked.values()):
                    reason = f"{AUTO_LOG_MIGRATION_FAILURE}: {checked}"
                    if attempt == CODE_REVIEW_ROUNDS:
                        raise ValueError(reason)
                    feedback = {"local_check": True, "reason": reason, "fix": AUTO_LOG_MIGRATION_FIX}
                    continue
            verdict = ask(reviewer_name, note + f"{editor}가 작성한 diff를 합의안과 대조해 검토하세요. 동작이 요청과 일치하고 회귀 위험이 "
                          "통제되며 실제 거래, 자격증명, 명령 실행, 배포·검토 우회와 무관할 때만 "
                          "decision에 APPROVE를 반환하세요. 검증 근거가 부족하면 REJECT를 반환하세요. "
                          "[2026-12-08 사용자 결정] 여기서 '실제 거래'는 live_trader*.py·binance_executor.py의 실제 돈 주문만 뜻합니다. "
                          "trading_client.py의 모의 자동진입 동작과 회귀 위험은 별도로 검토하세요. "
                          "사용자가 직접 관리하는 자동 정리·보유시간·포지션 매칭 코드의 변경은 거부하세요. "
                          + ISOLATED_IMPORT_GUIDANCE +
                          "editor_report는 작성자가 제출한 증거입니다. 저장된 변경 전 집계와 실행 검증 결과를 구분하세요. "
                          "REJECT일 때는 이유만 쓰지 말고, fix에 거부 사유마다 그 문제를 해결하는 구체적 대안을 "
                          "적으세요(어느 함수·상수를 어떻게 바꾸면 APPROVE할 수 있는지, 기본값·조건·검증 방법까지). "
                          "합의안의 목적을 살리는 방향으로 제시하세요. APPROVE면 fix는 '없음'.",
                          {"file": target, "plan": plan, "diff": "\n".join(diff), "attempt": attempt, "verification_evidence": evidence,
                           "previous_rejection": feedback},
                          {"decision": "string", "reason": "string", "fix": "string"}, timeout=900)
            if verdict["decision"] == "APPROVE":
                break
            feedback = {"reason": verdict["reason"], "fix": verdict["fix"]}
        else:
            raise CodeReviewRejected(reviewer, verdict["reason"], verdict["fix"])
    if path.read_text(encoding="utf-8") != before:
        raise ValueError("Local source changed during review")
    commit = publish_files(root, {target: after}, f"Apply reviewed code change ({run_id})", expected=before)
    if path.read_text(encoding="utf-8") != before:
        raise ValueError(f"Published {commit}, but local source changed during publication")
    write_text(path, after)
    return {"file": target, "commit": commit, "changed_lines": changed_lines, "editor": editor, "reviewer": reviewer,
            "review": verdict["reason"], "review_rounds": attempt,
            "independent_cross_review": editor_name != reviewer_name}


def apply_pending(root, strategy_path, pending_path):
    strategy = read_json(pending_path)
    commit = publish_strategy(root, strategy)
    write_text(root / RULE_PATH, rule_source(strategy.get("entry_rule", DEFAULT_RULE)))
    write_json(strategy_path, {**strategy, "git_commit": commit})
    pending_path.unlink()
    print(f"Published {STRATEGY_FILE} to {PUBLISH_REF} at {commit}", flush=True)


def predictions_saved_since(output, started):
    cache = output.parent / ".cache"
    paths = (cache / "binance_v3_preds_1-300_v2.pkl", cache / "prediction-window.json")
    try:
        return all(path.stat().st_mtime_ns >= started for path in paths)
    except OSError:
        return False


def simulate(root, output, profile, cuts, entry_rule, timeout, *, daily_tuning=False, retry_cached_timeout=False):
    command = [sys.executable, str(root / "binance_backtest16.py"), "--months", "12",
               "--result-json", str(output), "--min-listing-days", str(profile["min_listing_days"]),
               "--atr-max", str(profile["atr_max"]), "--server-baseline-cut", str(profile["baseline_cut"]),
               "--entry-rule", entry_rule, "--cuts", *map(str, cuts),
               *(["--daily-tuning"] if daily_tuning else [])]
    priority = subprocess.NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    started = time.time_ns()
    try:
        subprocess.run(command, cwd=root, check=True, timeout=timeout, creationflags=priority)
    except subprocess.TimeoutExpired:
        if not retry_cached_timeout or not predictions_saved_since(output, started):
            raise
        print("Simulation timed out after saving forecasts. Retrying once with that prediction cache.", flush=True)
        subprocess.run([*command, "--require-prediction-cache"], cwd=root, check=True, timeout=1800, creationflags=priority)
    return read_json(output)


def review_daily_short_tuning(root, now, result):
    day = now.date().isoformat()
    report_path = root / "results" / f"short-tuning-{day}.json"
    config_path = root / SHORT_TUNING_PATH
    if report_path.exists():
        report = read_json(report_path)
        if report["status"] != "measured":
            return
    else:
        source_end = datetime.fromisoformat(result["data_end"]).replace(tzinfo=KST)
        if not result.get("server_profile") or now - source_end > timedelta(days=1):
            return
        slot_rule = result.get("entry_rule", DEFAULT_RULE)
        report = simulate(root, report_path, result["server_profile"],
                          [result["candidates"][0]["cut"]], slot_rule, timeout=2700,
                          daily_tuning=True)
    if not report["approved"]:
        report["status"] = "keep"
    elif tuple(report["current"]) != short_tuning(root):
        report["status"] = "superseded"
    else:
        probability, target = report["approved"]
        if "independent" not in report:
            holdout = root / "results" / "independent-validation" / f"short-tuning-{day}.json"
            profile = result["server_profile"]
            current_probability, current_target = report["current"]
            subprocess.run(
                [sys.executable, str(root / "binance_backtest16.py"), "--months", "12",
                 "--test-end", report["data_start"][:10], "--result-json", str(holdout),
                 "--min-listing-days", str(profile["min_listing_days"]), "--atr-max", str(profile["atr_max"]),
                 "--server-baseline-cut", str(profile["baseline_cut"]), "--cuts", str(report["cut"]),
                 "--entry-rule", report.get("entry_rule", DEFAULT_RULE),
                 "--p-up-max", str(current_probability), "--take-profit-pct", str(current_target),
                 "--tuning-holdout", str(probability), str(target)],
                cwd=root, check=True, timeout=2700,
            )
            report["independent"] = read_json(holdout)
            write_json(report_path, report)
        if not report["independent"]["approved"]:
            report["status"] = "holdout_rejected"
            write_json(report_path, report)
            print(f"Daily Binance short tuning {day}: {report['status']}", flush=True)
            return
        config = {"p_up_max": probability, "take_profit_pct": target, "review_date": day,
                  "data_end": report["data_end"]}
        content = json.dumps(config, indent=2) + "\n"
        expected = config_path.read_text(encoding="utf-8") if config_path.exists() else None
        if expected == content:
            report["status"] = "applied"
        else:
            report["git_commit"] = publish_files(
                root, {SHORT_TUNING_PATH: content}, f"Apply daily Binance short tuning ({day})",
                expected=expected,
            )
            write_text(config_path, content)
            report["status"] = "applied"
    write_json(report_path, report)
    print(f"Daily Binance short tuning {day}: {report['status']}", flush=True)


def _loss_brief(loss):
    loss = loss or {}
    keep = ("all", "halves")
    return {key: loss.get(key) for key in keep} if "all" in loss else {"error": loss.get("error", "missing")}


def loss_gate(base, base_loss, cand, cand_loss):
    """[2026-12-07 사용자 요청] 손실 대책 진입식 자동 적용 기준(전부 통과해야 eligible).
    5배 기준 -30% 손실 건수를 줄이면서 손익·낙폭·청산·전후반기가 무너지지 않아야 함."""
    bm, cm = base["metrics"], cand["metrics"]
    bl, cl = (base_loss or {}).get("all") or {}, (cand_loss or {}).get("all") or {}
    b_loss, c_loss = bl.get("loss_n"), cl.get("loss_n")
    checks = {
        "loss_data": b_loss is not None and c_loss is not None,
        "loss_n_down_10pct": b_loss is not None and c_loss is not None
        and c_loss <= b_loss * (1 - GATE_LOSS_CUT) and b_loss - c_loss >= 2,
        "loss_rate_down": (cl.get("loss_rate_pct") or 0) < (bl.get("loss_rate_pct") or 0),
        "pnl_kept_90pct": cm["pnl"] >= bm["pnl"] * GATE_PNL_KEEP if bm["pnl"] > 0 else cm["pnl"] >= bm["pnl"],
        "both_halves_positive": (cm.get("h1") or 0) > 0 and (cm.get("h2") or 0) > 0,
        "drawdown_not_worse": cand["max_drawdown_usd"] >= base["max_drawdown_usd"] * GATE_DD_SLACK,
        "liq_rate_not_worse": (cm.get("liqp") or 0) <= (bm.get("liqp") or 0) + GATE_LIQ_SLACK,
        "enough_trades": (cm.get("n") or 0) >= GATE_MIN_TRADES,
    }
    return all(checks.values()), checks


def compare_rule(root, result, cut, rule, active_rule=DEFAULT_RULE):
    output = root / "results" / ".entry-rule-trial.json"
    try:
        trial = simulate(root, output, result["server_profile"], [cut], rule, timeout=1800)
    finally:
        output.unlink(missing_ok=True)
    if any(trial.get(key) != result.get(key) for key in
           ("data_start", "data_end", "prediction_end", "split", "server_profile",
            "p_up_max", "take_profit_pct")):
        return {"eligible": False, "reason": "Backtest input window changed during the review"}
    candidate = trial["candidates"][0]
    baseline = next(item for item in result["candidates"] if item["cut"] == cut)
    if cut == result["candidates"][0]["cut"]:
        base_loss = result.get("loss_cases")
    else:  # 손실 요약은 활성 cut만 있으므로 같은 cut·현재 식으로 한 번 더 돌림
        base_output = root / "results" / ".entry-rule-base.json"
        try:
            base_loss = simulate(root, base_output, result["server_profile"], [cut], active_rule,
                                 timeout=1800).get("loss_cases")
        finally:
            base_output.unlink(missing_ok=True)
    if candidate["metrics"]["n"] <= 0 or candidate == baseline:
        return {"eligible": False, "reason": "No trades or identical to the current rule", "candidate": candidate}
    passed, checks = loss_gate(baseline, base_loss, candidate, trial.get("loss_cases"))
    return {"eligible": passed, "gate": checks, "candidate": candidate,
            "baseline_loss": _loss_brief(base_loss), "candidate_loss": _loss_brief(trial.get("loss_cases"))}


def review(root, result, strategy_path, pending_path):
    date = result["date"]
    run_id = result["run_id"]
    discussion = root / "discussion"
    proposal_path = discussion / "claude_to_gpt.json"
    reply_path = discussion / "gpt_to_claude.json"
    previous = read_json(strategy_path) if strategy_path.exists() else {}
    candidates = [candidate["cut"] for candidate in result["candidates"]]
    active_cut = candidates[0]
    active_rule = result.get("entry_rule", DEFAULT_RULE)
    profile = result.get("server_profile")
    if previous.get("source_run", "") >= run_id:
        return
    if previous.get("server_profile") == profile and (
        previous.get("cut", active_cut) != active_cut
        or previous.get("entry_rule", DEFAULT_RULE) != active_rule
    ):
        return
    # [2026-12-09 사용자 요청] 회차마다 양쪽 참여 확인 → 둘 다 되면 기존 협업, 한쪽만 되면 단독 운영
    status = review_agent_status(discussion, run_id)
    solo = status["mode"] != "collab"
    author = status["mode"].split(":", 1)[1] if solo else "claude"
    critic = author if solo else "codex"
    note = solo_note(author, critic)
    reviewed_result = review_result_evidence(result)
    reviewed_result = {**reviewed_result, "binance_operational_readback": binance_operational_readback(root)}
    paper_basis = return_review_basis(reviewed_result)
    proposal = read_json(proposal_path) if proposal_path.exists() else {}
    refreshed_account = (result.get("loss_cases") or {}).get("account_refresh")
    regenerate_proposal = (proposal.get("run_id") != run_id or proposal.get("cut") not in candidates or "entry_rule" not in proposal
                           or not {"loss_analysis", "auto_entry_losses"} <= proposal.keys()
                           or (refreshed_account is not None and proposal.get("account_refresh") != refreshed_account)
                           or (paper_basis is not None and proposal.get("return_review_basis") != paper_basis))
    if regenerate_proposal:
        breach_path = root / "results" / "auto_entry_loss_breaches.json"
        prior_breaches = read_json(breach_path) if breach_path.exists() else []
        loss_evidence, breaches = collect_auto_entry_losses(root, datetime.now(KST), prior_breaches)
        write_json(breach_path, breaches)
        proposal = propose_review(author,
                       note + RETURN_REVIEW_FOCUS + "활성 기준은 첫 후보입니다. 분할 손익, 거래 수, 청산율, 낙폭을 비교해 "
                       "개선안을 제시하세요. 과거 성과의 한계와 데이터 종료일도 고려하세요. "
                       "metrics의 pnl, h1, h2, worst는 달러 손익(총합, 전반기, 후반기, 최악월), "
                       "n은 거래 수, roi와 liqp는 각각 건당 수익률과 청산율(%)입니다. "
                       "halves에 반기별 거래 수, 손익, 청산율, 최대 낙폭이 있습니다. "
                       "server_profile의 baseline_cut은 서버의 비교 기준입니다. "
                       "변경안 또는 유지할 cut을 실험 후보에서 하나 고르세요. "
                       f"entry_rule에는 현재 규칙 {active_rule!r} 또는 근거가 있는 새 Python 진입식을 제출하세요. "
                       f"변수는 {', '.join(FEATURES)}입니다. 각 비교식을 괄호로 감싸고 & 또는 |로 결합하세요. "
                       "함수 호출과 산술식은 사용할 수 없습니다. "
                       + LOSS_INSTRUCTION + " " + CODE_MAP
                       + " auto_entry_losses에서 진입 회차와 무관한 계좌 실현·미실현 및 과거 손실 관측도 "
                         "검토하고 백테스트와 계좌 근거를 구분하세요.",
                       {"result": reviewed_result, "auto_entry_losses": loss_evidence},
                       {"analysis": "string", "proposal": "string", "loss_analysis": "string",
                        "cut": "number", "entry_rule": "string"})
        if proposal["cut"] not in candidates:
            raise ValueError("Claude proposed a cut outside the simulation candidates")
        proposal = {"date": date, "run_id": run_id, **proposal, "auto_entry_losses": loss_evidence,
                    "author": AGENT_NAMES[author], "mode": status["mode"]}
        if refreshed_account is not None:
            proposal["account_refresh"] = refreshed_account
        if paper_basis is not None:
            proposal["return_review_basis"] = paper_basis
        try:
            proposal["entry_rule"] = normalize_rule(proposal["entry_rule"])
        except ValueError as error:
            proposal["rule_trial"] = {"eligible": False, "reason": str(error)}
            proposal["entry_rule"] = active_rule
        if proposal["entry_rule"] != active_rule:
            if profile is None:
                proposal["rule_trial"] = {"eligible": False, "reason": "Missing server profile"}
            else:
                proposal["rule_trial"] = compare_rule(root, result, proposal["cut"], proposal["entry_rule"],
                                                     active_rule)
        archive_discussion(discussion, "claude_to_gpt", proposal)
        write_json(proposal_path, proposal)
    # [2026-12-08 사용자 요청] 직전 코드 수정이 거부됐으면 그 사유·해결책을 다음 토론에 넘김
    previous_code_change = None
    previous_change_path = discussion / "code_change.json"
    if previous_change_path.exists():
        previous_change = read_json(previous_change_path)
        if (previous_change.get("run_id") != run_id and previous_change.get("status") == "rejected"
                and not is_manual_cleanup_plan(previous_change.get("plan"))):
            previous_code_change = {key: previous_change[key] for key in ("run_id", "file", "plan", "error", "review_feedback")
                                    if key in previous_change}
    reply = read_json(reply_path) if reply_path.exists() else {}
    if (regenerate_proposal or reply.get("run_id") != run_id or reply.get("cut") not in candidates or "entry_rule" not in reply
            or "loss_review" not in reply or not reply.get("includes_account_losses")
            or (refreshed_account is not None and reply.get("account_refresh") != refreshed_account)
            or (paper_basis is not None and reply.get("return_review_basis") != paper_basis)):
        reply = critique_review(critic,
                    note + RETURN_REVIEW_FOCUS + "Claude 제안에 동의하거나 반박하고 추가 개선안을 제시하세요. "
                    "전반기와 후반기의 일관성과 과최적화 가능성을 점검하세요. "
                    "승인할 cut을 실험 후보에서 하나 고르세요. 변경을 승인하지 않으면 "
                    "첫 후보의 cut을 반환하세요. 새 entry_rule은 rule_trial의 eligible이 true(손실 대책 자동 기준 "
                    "gate 전부 통과)이고, "
                    "같은 cut의 기존 후보와 비교해 변경 근거가 충분할 때만 Claude 제안 식을 그대로 "
                    "승인하세요. 그 외에는 현재 식을 반환하세요. "
                    "loss_review에는 Claude의 loss_analysis(5배 기준 손실 30% 넘는 자동진입 케이스의 "
                    "특징·대책)를 result.loss_cases 수치로 검증해 동의/반박하고, 과최적화 위험과 "
                    "추가 대책(진입식 외 손절·레버리지·금액·재진입 차단 등 운영 대책 포함)을 적으세요. "
                    "rule_trial의 gate·baseline_loss·candidate_loss를 보고 손실 대책 진입식 승인 여부를 판단하세요. "
                    "Claude 식이 기준은 통과했어도 과최적화가 의심되면 현재 식을 반환해 거부할 수 있습니다. "
                    "claude.auto_entry_losses도 대조하고 코드 개선안의 동작·회귀 위험·검증 방법을 검토하세요. "
                    "코드 개선안마다 동의/반대와 대상 파일을 명확히 적으세요. "
                    "trading_client.py 모의 자동진입의 진입·정리(close_tracked 등)는 실거래가 아닙니다(실거래는 live_trader·binance_executor만). "
                    "반대·보류할 때는 이유만 쓰지 말고 반드시 같은 목적을 달성할 구체적 대안이나 해결책"
                    "(바꿀 함수·조건·기본값·검증 방법)을 함께 제시하세요. "
                    "previous_code_change가 rejected면 그 거부 사유가 이번 안에서 해결됐는지도 확인하세요. " + CODE_MAP,
                    {"result": reviewed_result, "claude": proposal, "previous_code_change": previous_code_change},
                    {"assessment": "string", "improvements": "string", "loss_review": "string",
                     "cut": "number", "entry_rule": "string"})
        if reply["cut"] not in candidates:
            raise ValueError("Codex selected a cut outside the simulation candidates")
        reply = {"date": date, "run_id": run_id, **reply, "includes_account_losses": True,
                 "author": AGENT_NAMES[critic], "mode": status["mode"],
                 "independent_cross_review": not solo}
        if refreshed_account is not None:
            reply["account_refresh"] = refreshed_account
        if paper_basis is not None:
            reply["return_review_basis"] = paper_basis
        reply["entry_rule"] = normalize_rule(reply["entry_rule"])
        archive_discussion(discussion, "gpt_to_claude", reply)
        write_json(reply_path, reply)
    final = finalize_review(author,
                note + RETURN_REVIEW_FOCUS + "GPT 검토를 반영해 다음 숏 시뮬레이션의 exp4 상한을 결정하세요. "
                "실험된 cut 후보 중 하나를 고르세요. 양측이 같은 cut과 진입식에 동의하고 "
                "별도 시험 결과가 변경을 뒷받침할 때만 제안 entry_rule을 그대로 제출하세요. "
                "그 외에는 현재 entry_rule을 반환하세요. "
                "loss_plan에는 5배 기준 손실 30% 넘는 케이스에 대해 양측이 합의한 특징과 대책, "
                "다음 회차에 시험할 진입식 후보나 확인할 지표를 짧게 정리하세요. "
                "운영 계좌 손실 근거와 합의된 코드 수정 범위, 대상 모듈, 검증 기준을 적으세요. "
                "합의되지 않은 코드 제안은 남은 쟁점으로 표시하세요. "
                "previous_code_change가 rejected면 거기 적힌 검토자 해결책을 반영해 지시서를 고쳐 다시 시도하세요"
                "(같은 사유로 또 거부되지 않게). " + ISOLATED_IMPORT_GUIDANCE +
                "code_change에는 Claude와 GPT가 둘 다 동의한 코드 수정만 구현 지시서로 적으세요"
                "(대상 파일, 바꿀 함수·상수, 바뀔 동작, 되돌리는 법). 이 지시서는 곧바로 GPT가 구현하고 "
                "Claude가 diff를 검토한 뒤 git에 올립니다. " + CODE_MAP + " code_target에는 대상 파일 하나(" + ", ".join(sorted(CODE_TARGETS)) + " 중)를 쓰세요. "
                "한 회차에 파일 하나, 바뀌는 줄 " + str(CODE_LINE_LIMIT) + "줄 이내만 가능합니다. "
                "실거래 주문(live_trader·binance_executor), 이 검토 시스템, 데이터 파일은 대상이 아닙니다. "
                "양측이 모두 동의한 코드 수정이 없거나 근거가 약하면 code_change와 code_target 모두 정확히 '없음'이라고 쓰세요.",
                {"result": reviewed_result, "claude": proposal, "gpt": reply, "previous_code_change": previous_code_change},
                {"cut": "number", "rationale": "string", "loss_plan": "string", "code_change": "string",
                 "code_target": "string",
                 "entry_rule": "string"})
    if final["cut"] not in candidates:
        raise ValueError("Claude selected a cut outside the simulation candidates")
    final["entry_rule"] = normalize_rule(final["entry_rule"])
    archive_discussion(discussion, "claude_final", {**final, "run_id": run_id})
    cut_agreed = final["cut"] == proposal["cut"] == reply["cut"]
    rule_agreed = (cut_agreed and final["entry_rule"] == proposal["entry_rule"] == reply["entry_rule"]
                   and proposal.get("rule_trial", {}).get("eligible") is True)
    cut = final["cut"] if cut_agreed else active_cut
    rule = final["entry_rule"] if rule_agreed else active_rule
    strategy = {"source_date": date, "source_run": run_id, "server_profile": profile,
                "cut": cut, "entry_rule": rule, "rationale": final["rationale"],
                "loss_plan": final["loss_plan"], "code_change": final["code_change"],
                "review_mode": status["mode"], "independent_cross_review": not solo}
    if solo:
        strategy["rationale"] = f"[{NO_CROSS_REVIEW}] " + strategy["rationale"]
    if (cut, rule) != (final["cut"], final["entry_rule"]):
        strategy["rationale"] = "요청된 변경 일부가 합의 또는 시험 조건을 충족하지 못했습니다. " + strategy["rationale"]
    if (cut, rule) != (active_cut, active_rule):
        write_json(pending_path, strategy)
        apply_pending(root, strategy_path, pending_path)
    else:
        if (previous.get("cut") == active_cut and previous.get("entry_rule", DEFAULT_RULE) == active_rule
                and previous.get("git_commit")):
            strategy["git_commit"] = previous["git_commit"]
        write_json(strategy_path, strategy)
    # [2026-12-07 사용자 요청] 합의된 코드 개선: 임시 폴더 사본만 Claude가 편집 → 검사 → GPT diff 승인
    # → 게시 직전 로컬·원격 원본 재확인 → git 푸시 → 그 뒤에 운영 파일 교체 (apply_code_change)
    target = final["code_target"].strip()
    if target != "없음" and final["code_change"].strip() != "없음":
        record_code_change(root, run_id, target, final["code_change"], author if solo else CODE_EDITOR, author if solo else CODE_REVIEWER)


def record_code_change(root, run_id, target, plan, editor, reviewer, *, previous_rejection=None, initial_feedback=None,
                       prepared_patch=None):
    discussion = root / "discussion"
    outcome = {"run_id": run_id, "file": target, "plan": plan}
    if previous_rejection is not None:
        outcome["previous_rejection"] = previous_rejection
    try:
        outcome.update(status="pushed", **apply_code_change(root, run_id, target, plan, editor_name=editor, reviewer_name=reviewer,
                                                           initial_feedback=initial_feedback, prepared_patch=prepared_patch))
    except Exception as error:
        outcome.update(status="rejected", error=f"{type(error).__name__}: {error}"[:1500])
        if isinstance(error, CodeReviewRejected):
            outcome["review_feedback"] = error.feedback
        print(f"Code change not applied: {outcome['error']}", file=sys.stderr, flush=True)
    else:
        print(f"Code change published: {target} {outcome.get('commit')}", flush=True)
    if editor == reviewer:
        outcome["review_mode"] = f"solo:{editor}"
        outcome["independent_cross_review"] = False
        print(f"Code change review: {NO_CROSS_REVIEW}", flush=True)
    write_json(discussion / "code_change.json", outcome)
    archive_discussion(discussion, "code_change", outcome)
    return outcome


def retry_scope_rejection(root, run_id):
    slot = datetime.fromisoformat(run_id).astimezone(KST)
    discussion, prefix = root / "discussion", f"{slot:%Y-%m-%dT%H%M}"
    original, critique, final, rejected = (read_json(discussion / "archive" / f"{prefix}-{stage}.json") for stage in
                                           ("claude_to_gpt", "gpt_to_claude", "claude_final", "code_change"))
    retryable = {"ValueError: Position cleanup is handled manually",
                 f"ValueError: Patch is empty or exceeds {CODE_LINE_LIMIT} changed lines (0)"}
    reason = rejected["error"]
    migration_stop = rejected["file"] == "trading_client.py" and reason.startswith(f"ValueError: {AUTO_LOG_MIGRATION_FAILURE}:")
    local_stop = reason in retryable or reason.startswith("ValueError: The editor returned no source changes.") or migration_stop
    if (any(item["run_id"] != run_id for item in (original, critique, final, rejected))
            or original["author"] != "Claude" or critique["author"] != "GPT" or critique["independent_cross_review"] is not True
            or rejected["status"] != "rejected" or not local_stop or rejected["file"] != final["code_target"].strip()
            or rejected["plan"] != final["code_change"] or is_manual_cleanup_plan(rejected["plan"])
            or read_json(root / STRATEGY_FILE).get("source_run") != run_id):
        raise ValueError("Only the current independently agreed plan stopped by a retryable local check can be retried")
    feedback = {"local_check": True, "reason": reason, "fix": AUTO_LOG_MIGRATION_FIX} if migration_stop else None
    return record_code_change(root, run_id, rejected["file"], rejected["plan"], CODE_EDITOR, CODE_REVIEWER,
                              previous_rejection=reason, initial_feedback=feedback)


def funded_holdout_inventory_snapshot(root, slot):
    path = root / "results" / "verification" / f"binance_funded_holdout_inventory_{slot.date()}.json"
    source = path.relative_to(root).as_posix()
    try:
        inventory = read_json(path)
        if inventory["status"] != "holdout_inventory_before_pricing" or inventory["hold_minutes"] != 240:
            return {"source": source, "status": "source_mismatch"}
        counts = {year: {name: report["by_regime"][name] for name in ("outside_declared_actions", "disjoint")}
                  for year, report in inventory["by_year"].items()}
        return {"source": source, "status": inventory["status"], "observed_at_kst": inventory["observed_at_kst"], "by_year": counts,
                **{key: inventory["sources"][key] for key in ("sealed_paper_windows", "sealed_cross_section_paper_windows")
                   if key in inventory["sources"]},
                "summary_sources_without_action_times": [row["source"] for row in inventory["known_summary_ranges"]
                                                        if row["explicit_action_windows"] == 0]}
    except FileNotFoundError:
        return {"source": source, "status": "not_available"}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return {"source": source, "status": "unavailable", "detail": type(error).__name__}


def historical_signed_direction_snapshot(root):
    directory = root / "results" / "verification"
    names = {"2022": "binance_2022_signed_direction_replay_2026-12-16.json",
             "2023": "binance_december_2023_four_hour_replay.json"}
    snapshot = {}
    for year, name in names.items():
        path = directory / name
        source = path.relative_to(root).as_posix()
        try:
            report = read_json(path)
            expected = "settled" if year == "2022" else "funded_historical_replay"
            if report["status"] != expected or report["hold_minutes"] != 240:
                snapshot[year] = {"source": source, "status": "awaiting_funded_replay"}
                continue
            note = {"source": source, "status": "historical_replay", "fee_per_side": report["fee_per_side"],
                    "slippage_per_side": report["slippage_per_side"], "entry_delay_minutes": report["entry_delay_minutes"],
                    "sealed_clocks": len(report["plan" if year == "2022" else "sealed_plan"]["orders"]),
                    "exact_funded": report["coverage_exact"]["exact_funding"]}
            if year == "2022":
                note["conditions"] = {name: {"all": result["selected"]["all"]["verified"],
                    "by_regime": {state: {"paid": result["selected"]["by_regime"][state]["verified"],
                                          "same_count_net_delta_pct_points": check["net_delta_pct_points"],
                                          "same_count_losses_reduced": check["losses_reduced"],
                                          "passed": check["passes_55_profit_and_both_improvements"]}
                                  for state, check in result["matched_by_regime"].items()}}
                    for name, result in report["results"].items()}
                note["prior_cuts"] = report["plan"]["direction_confirmed_prior_cuts"]
                bounds = report.get("funding_mark_bounds", {})
                if bounds.get("status") == "funding_mark_bounds":
                    note["funding_mark_bounds"] = {key: bounds[key] for key in ("exact", "bounded_additional", "at_55",
                                                                                "by_regime_at_55", "same_count_net_delta_range_pct_points")}
                    note["funding_mark_bounds"].update({key: bounds[key] for key in ("losses_reduced_range", "same_count_by_regime",
                                                                                    "omitting_each_entry_month", "loss_breakdown_at_55")
                                                        if key in bounds})
            else:
                note["at_55"] = report["results"]["regime_fixed_55"]["all"]["verified"]
                readback = report.get("direction_readback", {})
                note["direction_disagreements"] = readback.get("same_count_disagreements")
                note["opposite_strength_side_meets_55"] = readback.get("strength_direction_meets_55_on_disagreements")
            snapshot[year] = note
        except FileNotFoundError:
            snapshot[year] = {"source": source, "status": "not_available"}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            snapshot[year] = {"source": source, "status": "unavailable", "detail": type(error).__name__}
    path = directory / "binance_direct_sign_score_replay.json"
    source = path.relative_to(root).as_posix()
    try:
        replay = read_json(path)
        plan = replay["plan"]
        hashes = {year: sha256((directory / names[key]).read_bytes()).hexdigest()
                  for year, key in (("2022", "2022"), ("2023-12", "2023"))}
        if (replay["status"] != "historical_paired_replay" or plan["sources_sha256"] != hashes
                or sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest() != replay["seal_sha256"]):
            snapshot["direct_price_score"] = {"source": source, "status": "source_mismatch"}
        else:
            fields = ("original_55_same_clocks", "direct_55", "direct_55_months", "passes")
            snapshot["direct_price_score"] = {"source": source, "status": replay["status"],
                "training_before_kst": plan["training"]["before_kst"], "calendars": {
                    year: {key: row[key] for key in fields} for year, row in replay["calendars"].items()}}
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        snapshot["direct_price_score"] = {"source": source, "status": "unavailable"}
    direct = snapshot.get("direct_price_score", {})
    if direct.get("status") == "historical_paired_replay":
        snapshot["extreme_direct_price_score"] = extreme_direct_price_snapshot(root, directory, hashes, direct, snapshot["2022"])
    return snapshot


def extreme_direct_price_snapshot(root, directory, hashes, direct, original):
    path = directory / "binance_extreme_direct_sign_score_replay.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        plan = report["plan"]
        calendars = report["calendars"]
        baseline = direct["calendars"]
        if (report["status"] != direct["status"] or set(calendars) != set(baseline)
                or plan["sources_sha256"] != hashes or plan["training"]["before_kst"] != direct["training_before_kst"]
                or plan["training"]["latest_exit_kst"] >= plan["training"]["before_kst"]
                or report["hold_minutes"] != 240
                or any(report[key] != original[key] for key in ("fee_per_side", "slippage_per_side", "entry_delay_minutes"))
                or sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]
                or sha256(json.dumps(calendars, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or any(row["direct_sign"][key] != value for year, row in calendars.items() for key, value in baseline[year].items())):
            return {"source": source, "status": "source_mismatch"}
        fields = ("original_55_same_clocks", "direct_55", "direct_55_months", "passes")
        return {"source": source, "status": report["status"], "severe_price_abs_pct": plan["severe_price_abs_pct"],
                "calendars": {year: {"move_size": {key: row["move_size"][key] for key in fields},
                                     "wrong_large_price_moves": row["wrong_large_price_moves"]} for year, row in calendars.items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "unavailable"}


def regime_specialist_forward_snapshot(root, report):
    trial = report.get("regime_specialist_paper", {})
    if not trial or trial.get("status") == "unavailable":
        return trial
    try:
        registration = read_json(root / "results" / "score_entry_binance_candle_cross_section_regime_models_paper_registration.json")
        keys = ("revision", "registered_at_kst", "parent_revision", "mode")
        costs = ("hold_minutes", "entry_delay_minutes", "fee_per_side", "slippage_per_side", "score_floor")
        if (any(trial[key] != registration[key] for key in keys) or any(trial[key] != report[key] for key in costs)
                or trial["parent_revision"] != report["revision"] or trial["side"] != "SHORT" or trial["mode"] != "paper_only"):
            return {"status": "source_mismatch"}
        snapshot = {**{key: trial[key] for key in (*keys, "status", "side", "published_clocks", "independent_contract_receipts",
                                               "settlement_coverage", "sealed_score_direction_alignment", "latest_forecasts")},
                "funded_score_by_regime": trial["by_score"]["funded_score"]["by_regime"],
                **{key: trial[key] for key in ("adaptive_thresholds", "price_direction_verification") if key in trial}}
        if "fixed_55_by_context" in trial["by_score"]["funded_score"]:
            snapshot["funded_score_by_regime_and_side"] = trial["by_score"]["funded_score"]["fixed_55_by_context"]
        paired = trial.get("paired_comparison")
        if paired is not None:
            snapshot["paired_comparison"] = {**{key: paired[key] for key in (
                "invalid_clock_pairs", "same_contract_receipt_mismatches", "latest_same_contract", "scope")},
                "by_regime": {state: {"published_clocks": row["published_clocks"], "same_contract": row["same_contract"],
                    "both_at_55_same_count": {key: row["both_at_55_same_count"][key] for key in (
                        "positions_per_arm", "net_delta_pct_points", "losses_avoided", "missing_matched_funding_clocks_by_month", "omit_each_month")}}
                    for state, row in paired["by_regime"].items() if state == "all" or row["published_clocks"]}}
        return snapshot
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def raw_short_forward_snapshot(path, report):
    raw = report.get("raw_short_paper")
    if not raw or raw["status"] == "unavailable":
        return raw
    try:
        trial = read_json(path.with_name("score_entry_binance_candle_cross_section_raw_short_paper_registration.json"))
        metadata = {key: value for key, value in trial.items() if key != "revision"}
        proof = sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode()).hexdigest()[:24]
        fields = ("revision", "registered_at_kst", "mode", "parent_revision", "regime", "side")
        if (proof != trial["revision"] or any(trial[key] != raw[key] for key in fields)
                or trial["cut"] != raw["raw_score_cut"] or trial["parent_revision"] != report["revision"]):
            return {"status": "source_mismatch"}
        return raw
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"status": "unavailable"}


def paired_forecast_snapshot(path, report, study):
    trial = report.get(f"{study}_trial")
    if trial and trial.get("status") == "unavailable":
        return trial
    try:
        plan = read_json(path.with_name(f"score_entry_binance_candle_cross_section_{study}_paper_registration.json"))
        proof = sha256(json.dumps({key: value for key, value in plan.items() if key != "revision"},
                                  sort_keys=True, allow_nan=False).encode()).hexdigest()[:24]
        costs = ("hold_minutes", "entry_delay_minutes", "fee_per_side", "slippage_per_side", "score_floor")
        keys = ("revision", "mode", "parent_revision", "registered_at_kst", *costs)
        if (proof != plan["revision"] or any(plan[key] != report[key] for key in costs)
                or plan["parent_revision"] != report["revision"] or plan["mode"] != "paper_only"
                or plan["latest_training_settlement_kst"] >= plan["registered_at_kst"]):
            return {"status": "source_mismatch"}
        if study in ("break_even", "expanded_training", "funded_outcome"):
            if not plan["latest_training_settlement_kst"] < plan["fit_before_kst"] < plan["registered_at_kst"]:
                return {"status": "source_mismatch"}
            keys += ("raw_support_floor", "training_contracts", "fit_before_kst")
        if study in ("expanded_training", "funded_outcome"):
            baseline = paired_forecast_snapshot(path, report, "break_even") or {}
            if plan["baseline_revision"] != baseline.get("revision") or plan["training_contracts"] <= baseline.get("training_contracts", 0):
                return {"status": "source_mismatch"}
            keys += ("baseline_revision",)
        if study == "funded_outcome":
            if plan["observational_only"] is not True:
                return {"status": "source_mismatch"}
            keys += ("observational_only",)
        if trial is None:
            return {**{key: plan[key] for key in keys}, "status": "awaiting_first_poll",
                    "published_candidates": 0}
        if any(plan[key] != trial[key] for key in keys):
            return {"status": "source_mismatch"}
        return trial
    except FileNotFoundError:
        return None if trial is None else {"status": "not_available"}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"status": "not_available"}


def prospective_validation_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_cross_section_prospective_validation_registration.json"
    if not path.is_file():
        return None
    source = path.relative_to(root).as_posix()
    try:
        plan = read_json(path)
        revision = plan["validation_revision"]
        payload = {key: value for key, value in plan.items() if key != "validation_revision"}
        terms = ("fee_per_side", "slippage_per_side", "hold_minutes", "entry_delay_minutes", "score_floor")
        digest = sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()[:24]
        if (revision != digest or plan["mode"] != "paper_only" or plan["parent_revision"] != paper["revision"]
                or any(plan[key] != paper[key] for key in terms)):
            return {"source": source, "status": "source_mismatch"}
        observed = paper.get("prospective_validation")
        if observed is None:
            return {"source": source, "status": "awaiting_first_snapshot", "validation_revision": revision,
                    "first_signal_kst": plan["first_signal_kst"]}
        if observed["status"] == "unavailable":
            return {"source": source, "status": "unavailable"}
        if (observed["validation_revision"] != revision or observed["first_signal_kst"] != plan["first_signal_kst"]
                or observed["mode"] != "paper_only" or observed["as_of_kst"] != paper["observed_at_kst"]):
            return {"source": source, "status": "source_mismatch"}
        return {**observed, "source": source}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def wide_horizon_paper_snapshot(root, paper):
    path = root / "results/score_entry_binance_candle_wide_horizon_paper_registration.json"
    if not path.is_file():
        return None
    source = path.relative_to(root).as_posix()
    try:
        plan = read_json(path)
        payload = {key: value for key, value in plan.items() if key != "revision"}
        revision = sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()[:24]
        terms = ("fee_per_side", "slippage_per_side", "hold_minutes", "entry_delay_minutes", "score_floor")
        if (plan["revision"] != revision or plan["parent_revision"] != paper["revision"] or plan["mode"] != "paper_only"
                or plan["protocol"] != "frozen_wide_4h_same_contract_grid_v1" or any(plan[key] != paper[key] for key in terms)):
            return {"source": source, "status": "source_mismatch"}
        observed = paper.get("wide_horizon_paper")
        if observed is None:
            return {"source": source, "status": "awaiting_first_snapshot", "revision": revision,
                    "first_signal_kst": plan["first_signal_kst"]}
        if observed["status"] == "unavailable":
            return {**observed, "source": source}
        if (observed["revision"] != revision or observed["parent_revision"] != paper["revision"] or observed["mode"] != "paper_only"
                or observed["first_signal_kst"] != plan["first_signal_kst"] or observed["as_of_kst"] != paper["observed_at_kst"]):
            return {"source": source, "status": "source_mismatch"}
        return {**observed, "source": source}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def wide_vintage_consensus_paper_snapshot(root, paper, wide):
    path = root / "results/score_entry_binance_candle_wide_vintage_consensus_paper_registration.json"
    if not path.is_file():
        return None
    source = path.relative_to(root).as_posix()
    try:
        plan = read_json(path)
        payload = {key: value for key, value in plan.items() if key != "revision"}
        revision = sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()[:24]
        terms = ("fee_per_side", "slippage_per_side", "hold_minutes", "entry_delay_minutes", "score_floor")
        anchor = datetime.fromisoformat(wide["first_signal_kst"])
        registered = datetime.fromisoformat(plan["registered_at_kst"])
        duration = timedelta(minutes=plan["hold_minutes"])
        first = anchor + max(0, (registered - anchor) // duration + 1) * duration
        if (plan["revision"] != revision or plan["parent_revision"] != paper["revision"] or plan["wide_revision"] != wide["revision"]
                or plan["mode"] != "paper_only" or plan["protocol"] != "frozen_wide_vintage_agreement_same_contract_v1"
                or datetime.fromisoformat(plan["first_signal_kst"]) != first or any(plan[key] != paper[key] for key in terms)):
            return {"source": source, "status": "source_mismatch"}
        observed = paper.get("wide_vintage_consensus_paper")
        if observed is None:
            return {**{key: plan[key] for key in ("revision", "wide_revision", "first_signal_kst")},
                    "source": source, "status": "awaiting_first_snapshot"}
        if observed["status"] == "unavailable":
            return {**observed, "source": source}
        fields = ("revision", "wide_revision", "parent_revision", "first_signal_kst", "mode")
        if any(observed[key] != plan[key] for key in fields) or observed["as_of_kst"] != paper["observed_at_kst"]:
            return {"source": source, "status": "source_mismatch"}
        return {**observed, "source": source}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError):
        return {"source": source, "status": "not_available"}


def cross_section_forward_snapshot(root, slot):
    path = root / "results" / "score_entry_binance_candle_cross_section_paper.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        registered = read_json(root / "results" / "score_entry_binance_candle_cross_section_paper_registration.json")
        fields = ("revision", "registered_at_kst", "hold_minutes", "entry_delay_minutes", "score_floor", "fee_per_side", "slippage_per_side")
        if (registered["mode"] != "paper_only" or report["mode"] != "paper_only"
                or any(registered[key] != report[key] for key in fields)):
            return {"source": source, "status": "source_mismatch"}
        observed = datetime.fromisoformat(report["observed_at_kst"])
        observed = observed.replace(tzinfo=KST) if observed.tzinfo is None else observed.astimezone(KST)
        specialist = regime_specialist_forward_snapshot(root, report)
        raw_short = raw_short_forward_snapshot(path, report)
        contract_observations = {}
        for key, recipe in (("contract_rank_observation", "second_raw_contract_same_side_per_regime_4h_v1"),
                            ("extreme_price_first_observation", "highest_price_probability_same_side_extreme_raw55_4h_v1")):
            observation = report.get(key)
            if observation:
                revision = sha256(f"{report['revision']}/{recipe}".encode()).hexdigest()[:24]
                if observation.get("status") != "unavailable" and (observation.get("parent_revision") != report["revision"]
                        or observation.get("revision") != revision or observation.get("recipe") != recipe
                        or observation.get("observational_only") is not True or observation.get("mode") != "paper_only"
                        or observation.get("primary_published_clock_slots") != report["published_clocks"]):
                    observation = {"status": "source_mismatch"}
                contract_observations[key] = observation
        paired = {f"{study}_trial": snapshot for study in ("move_size", "break_even", "expanded_training", "funded_outcome")
                  if (snapshot := paired_forecast_snapshot(path, report, study)) is not None}
        prospective = prospective_validation_snapshot(root, report)
        wide = wide_horizon_paper_snapshot(root, report)
        consensus = wide_vintage_consensus_paper_snapshot(root, report, wide)
        return {"source": source, "same_review_slot": slot <= observed < slot + timedelta(hours=INTERVAL_HOURS),
                **{key: report[key] for key in (*fields, "observed_at_kst", "status", "scan", "published_clocks", "independent_contract_receipts",
                                                "sealed_score_direction_alignment", "latest_forecasts", "by_score")},
                **{key: report[key] for key in ("adaptive_thresholds", "settlement_coverage", "price_direction_verification",
                                               "settlement_followup") if key in report},
                **({"regime_specialist_paper": specialist} if specialist else {}), **({"raw_short_paper": raw_short} if raw_short else {}),
                **({"prospective_validation": prospective} if prospective else {}),
                **({"wide_horizon_paper": wide} if wide else {}),
                **({"wide_vintage_consensus_paper": consensus} if consensus else {}),
                **contract_observations,
                **paired}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def wait_for_sealed_paper_snapshot(root, slot, *, clock=lambda: datetime.now(KST), wait=time.sleep):
    deadline = slot + PAPER_SNAPSHOT_DEADLINE
    if not slot <= clock() < deadline:
        return
    snapshot = cross_section_forward_snapshot(root, slot)
    revision = snapshot.get("revision")
    if not revision or snapshot.get("same_review_slot"):
        return
    path = (root / snapshot["source"]).with_suffix(".sqlite")
    stamp = slot.astimezone(KST).replace(tzinfo=None).isoformat()
    checked = clock().astimezone(KST).replace(tzinfo=None).isoformat()
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=.25)) as journal:
            sealed = journal.execute("SELECT 1 FROM cross_section_clock WHERE revision=? AND signal_at=? "
                                     "AND sealed_at>=signal_at AND sealed_at<fill_at AND sealed_at<=?",
                                     (revision, stamp, checked)).fetchone()
    except (OSError, sqlite3.Error):
        return
    if sealed is None:
        return
    while not snapshot.get("same_review_slot"):
        remaining = (deadline - clock()).total_seconds()
        if remaining <= 0:
            return
        wait(min(5., remaining))
        snapshot = cross_section_forward_snapshot(root, slot)


def funded_four_hour_snapshot(root, slot):
    path = root / "results" / "score_entry_binance_candle_funding_paper_costs.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        observed = datetime.fromisoformat(report["observed_at_kst"])
        observed = observed.replace(tzinfo=KST) if observed.tzinfo is None else observed.astimezone(KST)
    except (OSError, ValueError, TypeError, KeyError) as error:
        return {"source": source, "status": "unavailable", "detail": type(error).__name__}

    def outcome(group):
        funded = group.get("with_funding", {})
        return {"settled_trades": funded.get("n"), "win_pct": funded.get("win_pct"),
                "total_net_pct": funded.get("sum_net_pct"), "due_without_price": group.get("due_without_price_settlement"),
                "awaiting_funding": group.get("awaiting_funding_verification"),
                "passed": group.get("passes_55_and_positive_net_with_funding", False)}

    journals = report.get("journals", {})
    official = journals.get("official", {})
    observer = journals.get("paired_observation", {})
    policies = official.get("admitted_by_policy_and_regime", {})
    score = official.get("score_order_after_funding", {})
    observer_scores = observer.get("score_order_after_funding", {})
    calibrated = calibrated_four_hour_snapshot(root, slot, outcome)
    return {"source": source, "status": report.get("status"), "observed_at_kst": observed.isoformat(),
            "same_review_slot": slot <= observed < slot + timedelta(hours=INTERVAL_HOURS),
            "hold_hours": 4, "win_floor": report.get("win_floor"), "fee_per_side": report.get("fee_per_side"),
            "slippage_per_side": report.get("slippage_per_side"), "journal_status": official.get("status"),
            "all_official_observations": outcome(official.get("groups", {}).get("all", {})),
            "score_order": {key: score.get(key) for key in ("win_loss_pairs", "winning_score_higher_pct")},
            "calibrated_liquid_universe": calibrated,
            "cross_section_forward_paper": cross_section_forward_snapshot(root, slot),
            "independent_holdout_inventory": funded_holdout_inventory_snapshot(root, slot),
            "historical_signed_direction": historical_signed_direction_snapshot(root),
            "paired_observation": {"journal_status": observer.get("status"),
                                   "all": outcome(observer.get("groups", {}).get("all", {})),
                                   "above_floor": outcome(observer.get("groups", {}).get("above_55", {})),
                                   "score_order": {key: observer_scores.get(key) for key in
                                                   ("win_loss_pairs", "winning_score_higher_pct")}},
            "admitted_by_policy_and_regime": {
                policy: {regime: outcome(group) for regime, group in regimes.items()}
                for policy, regimes in policies.items()}}


def btc_direction_replay_snapshot(root, btc):
    path = root / "results" / "score_entry_binance_candle_funded_btc_direction_holdout.json"
    try:
        report = read_json(path)
        if (report["score_revision"] != btc["revision"] or report["realized_win_floor"] != btc["score_floor"]
                or any(report[key] != btc[key] for key in ("hold_minutes", "entry_delay_minutes", "fee_per_side", "slippage_per_side"))):
            return {"status": "different_model_or_costs"}
        scopes = {}
        for name, item in report["results"].items():
            exact = item["all"]
            scopes[name] = {"exact_funded_clocks": exact["exact_funded_clocks"],
                            "direction_changes": exact["btc_direction_changes"],
                            "direction_changes_at_55": exact["direction_changes_at_55"],
                            "walk_forward": {policy: {**trial["all"]["verified"],
                                                      "passes_55_profit_and_omissions": trial["passes_55_profit_and_omissions"]}
                                             for policy, trial in item["walk_forward"].items()}}
        return {"status": "evaluated", "source": path.relative_to(root).as_posix(), "results": scopes}
    except FileNotFoundError:
        return {"status": "not_run"}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return {"status": "unavailable", "detail": type(error).__name__}


def liquid_direction_replay_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_top_sides.json"
    try:
        report = read_json(path)
        if any(report[key] != paper[key] for key in (
                "revision", "score_floor", "hold_minutes", "entry_delay_minutes", "fee_per_side", "slippage_per_side")):
            return {"status": "different_model_or_costs"}
        if report["status"] != "settled":
            return {"status": report["status"]}
        stats = ("n", "wins", "win_pct", "mean_net_pct", "sum_net_pct")
        by_regime = {}
        for state, group in report["results"]["all"]["by_regime"].items():
            by_regime[state] = {"funded_pairs": group["funded_pairs"], "both_at_55": group["pairs_both_at_55"],
                                "arms": {side: {**{key: item["at_55"]["verified"][key] for key in stats},
                                                "passed": item["passes_55_profit_and_omissions"]}
                                         for side, item in group["results"].items()}}
        choice = report["chronological_regime_side_choice"]
        return {"status": "settled", "source": path.relative_to(root).as_posix(), "by_regime": by_regime,
                "chronological_picks": choice["portfolio"]["verified"]["n"],
                "chronological_passed": choice["passes_55_profit_and_omissions"]}
    except FileNotFoundError:
        return {"status": "not_run"}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return {"status": "unavailable", "detail": type(error).__name__}


def break_even_error_snapshot(root, btc):
    path = root / "results" / "score_entry_binance_candle_funded_breakeven_recalibration.json"
    try:
        report = read_json(path)
        if (report["original_model_revision"] != btc.get("revision")
                or any(report[key] != btc[key] for key in ("hold_minutes", "entry_delay_minutes", "fee_per_side", "slippage_per_side"))):
            return {"status": "different_model_or_costs"}
        scopes = {}
        for name, models in report["results"].items():
            original = models["registered"]["down/SHORT"]
            corrected = models["original_score_gain_and_loss"]["down/SHORT"]
            selected = corrected["selected"]["verified"]
            scopes[name] = {"original_prediction_error": original["prediction_error"],
                            "recalibrated_positions": selected["n"], "recalibrated_win_pct": selected["win_pct"],
                            "recalibrated_mean_net_pct": selected["mean_net_pct"],
                            "recalibrated_passed": corrected["passes_55_profit_and_omissions"]}
        return {"status": "evaluated", "source": path.relative_to(root).as_posix(), "down_short": scopes}
    except FileNotFoundError:
        return {"status": "not_run"}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return {"status": "unavailable", "detail": type(error).__name__}


def order_book_replay_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_order_book.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if any(report[key] != paper[key] for key in fields):
            return {"status": "source_mismatch"}
        return {"status": "verified_historical_replay", "source": path.relative_to(root).as_posix(),
                "observed_at_kst": report["observed_at_kst"],
                "passes_both_samples": report["passes_both_samples"],
                "passes_both_samples_by_regime_side": report["passes_both_samples_by_regime_side"],
                "coverage": {scope: {band: {"covered": item["covered"], "eligible": item["eligible"]}
                                     for band, item in data["coverage"].items()} for scope, data in report["results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def order_book_persistence_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_depth_persistence.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if any(report[key] != paper[key] for key in fields):
            return {"status": "source_mismatch"}

        def summarize(item):
            funded = item["selected"]["verified"]
            return {"settled_trades": funded["n"], "win_pct": funded["win_pct"], "total_net_pct": funded["sum_net_pct"],
                    "winning_score_higher_pct": item["score_order"]["score_order_pct"],
                    "direction_changes": item["direction_changes"], "passed": item["passes_score_win_and_profit"]}

        return {"status": "verified_historical_replay", "source": path.relative_to(root).as_posix(),
                "observed_at_kst": report["observed_at_kst"], "passes_both_samples": report["passes_both_samples"],
                "earlier_rules_by_regime": {state: item["earlier_model_and_cut"] for state, item in report["prior_rules"].items()},
                "by_scope": {scope: {"fixed": {name: summarize(item) for name, item in data["fixed"].items()},
                                     "earlier_selected": summarize(data["earlier_selected"])} for scope, data in report["results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def extreme_liquid_calendar_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_extreme_liquid_calendar.json"
    try:
        report = read_json(path)
        settings = ("score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if any(report[key] != paper[key] for key in settings):
            return {"status": "source_mismatch"}
        snapshot = {"status": report["status"], "source": path.relative_to(root).as_posix(), "availability": report["availability"],
                    "sealed_positions": len(report["sealed_orders"]), "unscored_clocks": len(report["unscored_reserved_clocks_kst"])}
        if report["status"] == "settled":
            snapshot["exact_funding"] = report["funding_coverage"]["exact_funding"]
            snapshot["by_regime"] = {state: {
                "at_55": {key: item["above_55"]["verified"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                "below_55_positions": item["below_55"]["verified"]["n"],
                "winning_score_higher_pct": item["score_order"]["score_order_pct"],
                "passes_55_and_profit": item["selection_with_full_funding_robust"]}
                for state, item in report["results"].items()}
        transfer = report.get("earlier_cut_transfer", {}).get("by_regime", {})
        if transfer:
            snapshot["cut_transfer"] = {state: {
                "available_held_2026": item["available_held_2026"],
                "earlier_cut": item["choices"]["with_new_2025_clocks"]["prior"]["rule"],
                "passes_55_and_profit_2026": item["choices"]["with_new_2025_clocks"]["passes_55_and_profit_2026"]}
                for state, item in transfer.items()}
        depth = report.get("depth_transfer")
        if depth:
            snapshot["depth_transfer"] = {key: depth[key] for key in ("sealed_added_positions", "covered_added_positions", "available_held_2026")}
        return snapshot
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def top_trader_concentration_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_top_trader_concentration.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if any(report[key] != paper[key] for key in fields):
            return {"status": "source_mismatch"}
        comparisons = {}
        for lag, holdout in report["results"].items():
            comparisons[lag] = {}
            for scope, record in holdout["results"].items():
                item = record["accounts_vs_positions_only"]
                accounts, baseline = (item[key]["verified"] for key in ("selected", "same_count_original"))
                changes = item["direction_switches_on_same_clocks"]["changed_and_admitted"]
                comparisons[lag][scope] = {"settled_trades": accounts["n"], "win_pct": accounts["win_pct"],
                                           "net_pct": accounts["sum_net_pct"], "positions_only_win_pct": baseline["win_pct"],
                                           "positions_only_net_pct": baseline["sum_net_pct"],
                                           "changed_directions_at_55": changes["accounts"]["verified"]["n"],
                                           "direction_change_net_delta_pct": changes["net_delta_pct"],
                                           "passed": item["passes_score_win_and_profit"]}
        return {"status": "verified_historical_replay", "source": path.relative_to(root).as_posix(),
                "observed_at_kst": report["observed_at_kst"], "passes_all_scopes_and_lags": report["passes_all_scopes_and_lags"],
                "passes_both_scopes_and_lags_by_regime": report["passes_both_scopes_and_lags_by_regime"],
                "accounts_improve_on_positions_only": report["accounts_improve_on_positions_only"],
                "account_improvement_by_regime": report["account_improvement_by_regime"],
                "matched_account_comparison": comparisons}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def account_tail_gate_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_account_tail_gate.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if any(report[key] != paper[key] for key in fields):
            return {"status": "source_mismatch"}
        results = {}
        for lag, reading in report["results"].items():
            holdouts = {}
            for scope, sample in reading["holdouts"].items():
                fixed = sample["fixed_models"]["positions_and_accounts"]["fixed_positive_expectation"]
                data = fixed["selected"]["verified"]
                holdouts[scope] = {"original_55_positions": sample["at_original_55"]["verified"]["n"],
                                   "earlier_rule_positions": sample["earlier_only_rule"]["selected"]["verified"]["n"],
                                   "fixed_positive_expectation": {**{key: data[key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                                                                  "severe_losses_avoided": fixed["severe_losses_avoided"]}}
            results[lag] = {"earlier_rule_contexts": [key for key, item in reading["prior_rules"].items() if item["rule"]],
                            "holdouts": holdouts}
        return {"status": "verified_historical_replay", "source": path.relative_to(root).as_posix(),
                "observed_at_kst": report["observed_at_kst"], "passes_all_cohorts_and_lags": report["passes_all_cohorts_and_lags"],
                "passing_prior_quantile_caps": report["passing_prior_quantile_caps"],
                "large_loss_pct": report["tail_threshold_pct"], "by_archive_delay": results}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def label_transition_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_label_transition.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if any(report[key] != paper[key] for key in fields):
            return {"status": "source_mismatch"}
        fields = ("positions", "changed_due_to_delay", "changed_due_to_funding_at_delayed_prices", "hourly_vs_exact_total_changes")
        outcomes = {}
        for scope, models in report["results"].items():
            outcomes[scope] = {}
            for method, item in models["fixed"].items():
                selected = item["selected"]["verified"]
                outcomes[scope][method] = {key: selected[key] for key in ("n", "wins", "win_pct", "mean_net_pct")}
        return {"status": "verified_historical_replay", "source": path.relative_to(root).as_posix(),
                "observed_at_kst": report["observed_at_kst"], "paired_labels": report["coverage"]["matched"],
                "label_changes_by_period": {period: {key: item[key] for key in fields}
                                            for period, item in report["label_changes"].items()},
                "original_55_label_changes_by_period": {period: {key: item["at_original_55"][key]
                                                                for key in (*fields, "original_direction_wins")}
                                                         for period, item in report["label_changes"].items()},
                "fixed_score_floor_by_scope": outcomes, "passes_both_samples": report["passes_both_samples"]}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def expanded_label_training_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_label_training_expansion.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if any(report[key] != paper[key] for key in fields):
            return {"status": "source_mismatch"}
        snapshot = {"source": path.relative_to(root).as_posix(), "status": report["status"],
                    "reserved_clocks": len(report["reserved_clocks"]), "sealed_contracts": len(report["sealed_orders"])}
        if "label_coverage" in report:
            snapshot["verified_training_labels"] = report["label_coverage"]["matched"]
        if "heldout_results" in report:
            snapshot.update({"passes_both_samples": report["passes_both_samples"],
                             "earlier_rules_by_regime": {state: item["earlier_model_and_cut"] for state, item in report["prior_rules"].items()},
                             "training": report["training"],
                             "fixed_score_floor_by_scope": {scope: {
                                 name: {key: item["selected"]["verified"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")}
                                 for name, item in result["fixed"].items()}
                                 for scope, result in report["heldout_results"].items()}})
        return snapshot
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def expanded_entry_exits_snapshot(root, paper, *, monthly=False):
    name = "score_entry_binance_candle_funded_expanded_entry_exits"
    if monthly:
        name += "_monthly_prior"
    path = root / "results" / f"{name}.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if any(report[key] != paper[key] for key in fields):
            return {"status": "source_mismatch"}
        snapshot = {"status": report["status"], "source": path.relative_to(root).as_posix(), "sealed_entries": len(report["entries"])}
        if report["status"] == "settled":
            by_scope = {}
            for scope, data in report["holdouts"].items():
                policy = data["earlier_policy"]
                by_scope[scope] = {name: {key: policy[name]["verified"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")}
                                   for name in ("fixed_4h", "pessimistic_funding")}
                by_scope[scope]["earlier_exits"] = policy["earlier_exits"]
                grid = report.get("retrospective_take_profit_sensitivity", {}).get(scope, {})
                by_scope[scope]["take_profit_grid"] = {name: {key: item["pessimistic_funding"]["verified"][key]
                                                               for key in ("n", "wins", "win_pct", "mean_net_pct")}
                                                       for name, item in grid.items()}
            snapshot.update({"verified_entries": report["verified_positions"],
                             "earlier_pooled_recipe": report["pooled_earlier_policy"]["rule"],
                             "fixed_rules_repeating_both_holdouts": report["fixed_rules_repeating_both_holdouts"],
                             "earlier_recipe_passes_both_holdouts": report["earlier_recipe_passes_both_holdouts"],
                             "by_scope": by_scope})
            if "take_only_chronological_check" in report:
                snapshot["earlier_take_only_recipe"] = report["take_only_chronological_check"]["pooled_earlier_policy"]["rule"]
        return snapshot
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def funded_score_outcome(item):
    paid = item["selected"]["verified"]
    return {**{key: paid[key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
            "win_score_order_pct": item["score_order"]["score_order_pct"],
            "delta_net_pct_vs_same_count": item["delta_net_pct"],
            "worst_month_omission_delta_pct": min((row["net_delta_pct"] for row in item["omit_each_month"].values()), default=None),
            "passes_score_win_and_profit": item["passes_score_win_and_profit"]}


def funded_entry_score_snapshot(root, paper, study):
    path = root / "results" / f"score_entry_binance_candle_funded_{study}.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if (any(report[key] != paper[key] for key in fields)
                or (expanded is not None and report.get("expanded_revision", expanded) != expanded)):
            return {"status": "source_mismatch"}

        snapshot = {"status": report["status"], "source": path.relative_to(root).as_posix(),
                    "fit": report["fit"], "earlier_rules_by_regime": {state: rule["earlier_model_and_cut"]
                                                                     for state, rule in report["prior_rules"].items()},
                    "by_scope": {
                        scope: {name: funded_score_outcome(item) for name, item in result["fixed"].items()}
                        for scope, result in report["heldout_results"].items()}}
        for key in ("passes_both_samples", "passes_all_samples", "passes_all_samples_by_regime", "proposal_coverage", "test_clocks_by_regime"):
            if key in report:
                snapshot[key] = report[key]
        if "support" in report:
            snapshot["training_support"] = report["support"]["before_2026"]
        return snapshot
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def funded_loss_veto_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_paid_loss_veto.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        def summarize(samples):
            return {score: {"at_55": {key: item["at_55"][key] for key in ("n", "win_pct", "mean_net_pct")},
                            "vetoes": {name: {**funded_score_outcome(result), "severe_losses_avoided": result["severe_losses_avoided"],
                                              "large_losses_20_pct": result["large_losses_20_pct"]}
                                       for name, result in item["vetoes"].items()}}
                    for score, item in samples.items()}

        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "fit_before_2026": report["fit"]["before_2026"],
                "loss_thresholds_pct": report["loss_thresholds_pct"], "passes_all_eligible_samples_by_regime": report["passes_all_eligible_samples_by_regime"],
                "by_scope": {scope: {"offered": group["offered"], "all": summarize(group["all"]),
                                     "by_regime": {state: summarize(samples) for state, samples in group["by_regime"].items()}}
                             for scope, group in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def expanded_score_blend_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_expanded_score_blend.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded_revision = paper.get("expanded_exit_paper", {}).get("revision")
        if (any(report[key] != paper[key] for key in fields)
                or (expanded_revision is not None and expanded_revision != report["expanded_revision"])):
            return {"status": "source_mismatch"}
        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "weights": report["weights"],
                "passes_all_samples": report["passes_all_samples"], "by_scope": {
                    scope: {method: funded_score_outcome(item) for method, item in result["fixed_floor"].items()}
                    for scope, result in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def expanded_pair_selection_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_expanded_pair_selection.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if any(report[key] != paper[key] for key in fields):
            return {"status": "source_mismatch"}
        snapshot = {"status": report["status"], "source": path.relative_to(root).as_posix(), "seal_sha256": report["seal_sha256"]}
        if report["status"] == "settled":
            def summary(item):
                choice, original = (item[field]["verified"] for field in ("selected", "same_count_original"))
                return {**{key: choice[key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                        "original_mean_net_pct_on_same_clocks": original["mean_net_pct"], "delta_net_pct": item["delta_net_pct"],
                        "changed_contract": item["changed_contract"], "changed_direction": item["changed_direction"],
                        "win_score_order_pct": item["score_order"]["score_order_pct"], "passed": item["passed"]}

            snapshot.update({"passes_both_samples": report["passes_both_samples"], "reused_receipts": report["reused_receipts"],
                             "new_verified_receipts": report["funding_coverage"]["exact_funding"],
                             "by_scope": {scope: {name: summary(item) for name, item in result["fixed_floor"].items()}
                                          for scope, result in report["heldouts"].items()}})
        return snapshot
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def expanded_universe_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_expanded_universe.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        def summarize(item):
            selected = item["selected"]["verified"]
            return {**{key: selected[key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                    **{key: item[key] for key in ("above_floor_when_fixed_contract_below", "unverified_positions", "changed_contract", "passed")},
                    "win_score_order_pct": item["score_order"]["score_order_pct"],
                    "net_delta_pct_on_fixed_contract_clocks": item["versus_fixed_contract_same_clocks"]["delta_net_pct"]}

        snapshot = {"status": report["status"], "source": path.relative_to(root).as_posix(), "seal_sha256": report["seal_sha256"],
                    "scanned_contract_clocks": report["scanned_contract_clocks"],
                    "sealed_clocks": {name: len(rows) for name, rows in report["sealed_choices"].items()}}
        if "heldouts" in report:
            snapshot.update({"new_verified_receipts": report["funding_coverage"]["exact_funding"], "reused_receipts": report["reused_receipts"],
                             "passes_all_eligible_samples_by_regime": report["passes_all_eligible_samples_by_regime"],
                             "by_scope": {scope: {name: summarize(item) for name, item in result["fixed_floor"].items()}
                                          for scope, result in report["heldouts"].items()}})
        return snapshot
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def universe_calibration_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_universe_calibration.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}
        snapshot = {"status": report["status"], "source": path.relative_to(root).as_posix(), "seal_sha256": report["seal_sha256"],
                    "sealed_clocks": {name: len(rows) for name, rows in report["sealed_books"].items()}}
        snapshot["calibration_clocks_by_regime"] = dict(Counter(row["market_regime"] for row in report["sealed_books"]["prior_2025"]))
        if "heldout_results" in report:
            def scores(items):
                return {name: {**funded_score_outcome(item), "brier": item["brier"]} for name, item in items.items()}

            snapshot.update({"fit": report["fit"], "new_verified_receipts": report["funding_coverage"]["exact_funding"],
                             "passes_all_eligible_samples_by_regime": report["passes_all_eligible_samples_by_regime"],
                             "by_scope": {scope: {"all": scores(rows["fixed"]),
                                                  "by_regime": {state: scores(items) for state, items in rows["by_regime"].items()}}
                                          for scope, rows in report["heldout_results"].items()}})
        return snapshot
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def universe_expected_net_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_universe_expected_net.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        def outcomes(scores):
            return {score: {method: {**funded_score_outcome(item), "mean_expected_net_pct": item["mean_expected_net_pct"]}
                            for method, item in rules.items()} for score, rules in scores.items()}

        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "fit": report["fit"], "test_clocks": report["test_clocks"],
                "diagnostics": report.get("diagnostics", {}),
                "passes_all_eligible_samples_by_regime": report["passes_all_eligible_samples_by_regime"],
                "by_scope": {name: {"all": outcomes(item["by_score"]),
                                    "by_regime": {regime: outcomes(scores) for regime, scores in item["by_regime"].items()}}
                             for name, item in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def universe_disjoint_validation_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_universe_disjoint_validation.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        calibrated = paper.get("calibrated_universe_paper", {}).get("revision")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if (any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"])
                or (calibrated is not None and calibrated != report["paper_calibration_revision"])):
            return {"status": "source_mismatch"}

        snapshot = {"status": report["status"], "source": path.relative_to(root).as_posix(), "seal_sha256": report["seal_sha256"],
                    "calendars_by_regime": report["calendar_availability"]["reserved"], "verified_clocks": report.get("verified_clocks", {})}
        if report["status"] != "settled":
            return snapshot

        def score(arm):
            return {**{key: arm["settled"][key] for key in ("n", "wins", "win_pct", "mean_net_pct", "sum_net_pct")},
                    "brier": arm["brier"], "winning_score_higher_pct": arm["score_order"]["score_order_pct"],
                    "passes_score_win_and_profit": arm["passes_score_win_and_profit"]}

        def compact(metrics):
            arms = {name: {**score(arm), "by_side": {side: score(item) for side, item in arm["by_side"].items()}}
                    for name, arm in metrics["arms"].items()}
            return {"clocks": metrics["clocks"], "arms": arms,
                    "full_net_delta_on_same_clocks_pct": {name: item["delta_net_pct"] for name, item in metrics["full_vs_same_clock"].items()}}

        return {**snapshot, "passes_both_halves_by_regime": report["passes_both_halves_by_regime"],
                "by_scope": {scope: {"all": compact(group["all"]), "by_regime": {state: compact(item) for state, item in group["by_regime"].items()}}
                             for scope, group in report["results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def directional_calibration_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_directional_calibration.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        snapshot = {"status": report["status"], "source": path.relative_to(root).as_posix(), "seal_sha256": report["seal_sha256"],
                    "verified_clocks": report.get("verified_clocks", {}),
                    "sealed_clocks": {name: len(rows) for name, rows in report["sealed_choices"].items()}}
        if report["status"] != "settled":
            return snapshot

        def compact(arms):
            return {name: {**{key: row["paid"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                           "brier": row["brier"], "winning_score_higher_pct": row["score_order"]["score_order_pct"],
                           "passes_score_win_and_profit": row["passes_score_win_and_profit"]} for name, row in arms.items()}

        return {**snapshot, "fit": report["fit"], "passes_both_calendars_by_regime": report["passes_both_calendars_by_regime"],
                "by_calendar": {name: {side: {"all": compact(group["all"]),
                                             "by_regime": {state: compact(rows) for state, rows in group["by_regime"].items()}}
                                       for side, group in sides.items()} for name, sides in report["results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def directional_rescore_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_directional_rescore.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        def compact(arms):
            return {name: {**{key: row["paid"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                           "brier": row["brier"], "winning_score_higher_pct": row["score_order"]["score_order_pct"],
                           "net_delta_at_same_count_pct": row["net_delta_at_same_count_pct"], "passed": row["passed"]}
                    for name, row in arms.items()}

        monthly = report.get("monthly_replay")
        replay = {"status": "unavailable"}
        if monthly is not None:
            replay = {"status": "settled", "lookback_months": monthly["lookback_months"],
                      "from_settled_prior_months": monthly["from_settled_prior_months"],
                      "passes_both_calendars_by_side_and_regime": monthly["passes_both_calendars_by_side_and_regime"],
                      "by_calendar": {name: {"portfolio": sample["portfolio"],
                                             "regimes": {side: compact(result["regimes"]) for side, result in sample["sides"].items()}}
                                      for name, sample in monthly["heldout_results"].items()}}
        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "training": report["training"],
                "earlier_walk": report["earlier_walk"], "rules_from_2025": report["rules_from_2025"],
                "combined_earlier_rules": report["combined_earlier_rules"],
                "passes_both_calendars_by_side_and_regime": report["passes_both_calendars_by_side_and_regime"],
                "monthly_replay": replay,
                "by_calendar": {name: {side: {"all": compact(group["all"]),
                                             "by_regime": {state: compact(rows) for state, rows in group["regimes"].items()}}
                                       for side, group in sides.items()} for name, sides in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def contract_calibration_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_contract_calibration.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"source": source, "status": "source_mismatch"}
        shortlist = report["contract_shortlist"]
        return {"source": source, "status": report["status"], "fit_cutoff_kst": report["fit_cutoff_kst"],
                "passes_both_calendars_by_regime": report["passes_both_calendars_by_regime"],
                "contract_shortlist": {"confirmed": len(shortlist["confirmed"]),
                                       "pairs_with_minimum_signals_at_floor": shortlist["pairs_with_minimum_signals_at_floor"],
                                       "max_signals_per_contract_direction_at_floor": shortlist["max_signals_per_contract_direction_at_floor"]}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def direction_and_cost_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_direction_and_cost.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"source": source, "status": "source_mismatch"}
        return {"source": source, "status": report["status"],
                "passes_both_calendars_by_regime": report["passes_both_calendars_by_regime"],
                "raw_4h_loss_breakdown": {name: rows["all"]["raw"]["loss_breakdown"] for name, rows in report["by_calendar"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def direction_pair_choice_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_direction_pair_choice.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        def compact(arms):
            return {name: {**{key: row["paid"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                           **{key: row[key] for key in ("net_delta_at_same_count_pct", "net_delta_at_same_clocks_pct", "losses_avoided",
                                                        "passes_55_net_and_score", "passes_with_same_count_improvement")},
                           "winning_score_higher_pct": row["score_order"]["score_order_pct"]} for name, row in arms.items()}

        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "fit": report["fit"],
                "rules_from_2025": report["rules_from_2025"], "earlier_regime_evidence": report["earlier_regime_evidence"],
                "passes_both_calendars_by_regime": report["passes_both_calendars_by_regime"],
                "by_calendar": {name: {"clocks_by_regime": {state: rows["raw_55"]["clocks"] for state, rows in group["by_regime"].items()},
                                       "all": compact(group["all"]), "by_regime": {state: compact(rows) for state, rows in group["by_regime"].items()}}
                                for name, group in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def extreme_direction_pair_training_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_extreme_direction_pair_training.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        snapshot = {"status": report["status"], "source": path.relative_to(root).as_posix(), "calendar": report["calendar"],
                    "verified_by_side": report.get("verified_by_side", {}), "reused_receipts": report.get("reused_receipts", 0)}
        if report["status"] != "settled":
            return snapshot

        def compact(arms):
            return {name: {**{key: row["paid"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                           "net_delta_at_same_count_pct": row["net_delta_at_same_count_pct"],
                           "winning_score_higher_pct": row["score_order"]["score_order_pct"],
                           "passes_with_same_count_improvement": row["passes_with_same_count_improvement"]} for name, row in arms.items()}

        return {**snapshot, "fit": report["fit"], "rules_from_2025": report["rules_from_2025"], "prior_out_of_time": report["prior_out_of_time"],
                "passes_both_recorded_2026_cohorts": report["passes_both_recorded_2026_cohorts"],
                "passes_both_halves_of_2026": report.get("passes_both_halves_of_2026", []),
                "before_extension": {state: compact(rows) for state, rows in report["before_extension"].items()},
                "by_cohort": {name: {state: {"clocks": rows["raw_55"]["clocks"], "methods": compact(rows)}
                                     for state, rows in group["by_regime"].items() if state in ("surge", "crash")}
                              for name, group in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def direction_pair_stops_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_direction_pair_stops.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        snapshot = {"status": report["status"], "source": path.relative_to(root).as_posix(), "sealed_positions": len(report["entries"]),
                    "verified_positions": report.get("verified_positions", 0)}
        if report["status"] != "settled":
            return snapshot

        def compact(row):
            paid = row["pessimistic_funding"]["verified"]
            return {**{key: paid[key] for key in ("n", "wins", "win_pct", "mean_net_pct", "mean_win_pct", "mean_loss_pct",
                                                  "breakeven_win_pct_at_observed_payoffs")},
                    **{key: row[key] for key in ("increment_vs_fixed_net_pct", "severe_losses_avoided", "passes_all_criteria",
                                                 "fixed_losses_that_became_wins", "fixed_wins_that_became_losses")}}

        def summarize(group):
            return {"fixed_4h": {key: group["fixed_4h"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                    "paths": group["paths"], "prior_chosen_exit": compact(group["prior_chosen_exit"]),
                    "exit_rules": {name: compact(row) for name, row in group["exit_rules"].items()}}

        locks = report.get("exploratory_profit_locks", {})
        return {**snapshot, "fit": report["fit"], "prior_pooled_rule": report["prior_pooled_rule"],
                "prior_rules_by_regime_side": report["prior_rules_by_regime_side"],
                "exit_rules_passing_both_calendars": report["exit_rules_passing_both_calendars"],
                "exploratory_profit_locks": {"prior_pooled_rule": locks.get("prior_pooled_rule"),
                                              "by_calendar": {name: {state: {rule: compact(row) for rule, row in rules.items()}
                                                                     for state, rules in groups.items()}
                                                              for name, groups in locks.get("heldout_results", {}).items()}},
                "by_calendar": {name: {"all": summarize(group["all"]), "by_regime": {state: summarize(row) for state, row in group["by_regime"].items()}}
                                for name, group in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def direction_tail_budget_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_direction_tail_budget.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        def compact(row):
            return {**{key: row["paid"][key] for key in ("n", "win_pct", "mean_net_pct", "losses_at_least_8_pct")},
                    "matched_raw_severe_losses": row["matched_raw"]["losses_at_least_8_pct"],
                    **{key: row[key] for key in ("severe_losses_avoided", "net_delta_at_same_count_pct", "tail_brier", "passes_profit_win_tail_and_score")},
                    "tail_score_order_pct": row["tail_order"]["score_order_pct"], "win_score_order_pct": row["win_score_order"]["score_order_pct"]}

        def context(row):
            return {"all_55_entries": {key: row["all_55_entries"][key] for key in ("n", "win_pct", "mean_net_pct", "losses_at_least_8_pct")},
                    "matched_risk_rank": {name: compact(candidate) for name, candidate in row["matched_risk_rank"].items()},
                    "prior_cut_comparisons": {name: compact(candidate) for name, candidate in row["prior_cut_comparisons"].items()},
                    "earlier_rule": compact(row["earlier_rule"]) if "earlier_rule" in row else None}

        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "exact_training_clocks": report["exact_training_clocks"],
                "prior_out_of_time_entries": report["prior_out_of_time_entries"], "calibration_by_regime_side": report["calibration_by_regime_side"],
                "rules_from_2025": report["rules_from_2025"], "passes_both_calendars_by_regime_side": report["passes_both_calendars_by_regime_side"],
                "exploratory_matched_rank": {name: {key: compact(row) for key, row in result["all"].items()}
                                             for name, result in report.get("rank_diagnostics", {}).get("results", {}).items()},
                "by_calendar": {name: {"contexts": {key: context(row) for key, row in result["contexts"].items()},
                                       "prior_rules_pooled": result["prior_rules_pooled"]} for name, result in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def direction_market_context_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_direction_market_context.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        def compact(rules):
            return {name: {**{key: row["paid"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                           "control_mean_net_pct": row["same_count_without_context"]["mean_net_pct"],
                           **{key: row[key] for key in ("net_delta_at_same_count_pct", "net_delta_vs_no_context", "improves_both_controls")},
                           "winning_score_higher_pct": row["score_order"]["score_order_pct"]} for name, row in rules.items()}

        agreement = report.get("exploratory_agreement", {}).get("tests", {})
        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "training": report["training"],
                "contract_clocks": report["contract_clocks"], "rules_from_2025": report["rules_from_2025"],
                "passes_both_calendars_by_regime": report["passes_both_calendars_by_regime"],
                "exploratory_agreement": {name: {state: {rule: {**{key: row["paid"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                                                                "passes_with_same_count_improvement": row["passes_with_same_count_improvement"]}
                                                           for rule, row in methods.items()} for state, methods in groups.items()}
                                          for name, groups in agreement.items()},
                "by_calendar": {name: {state: compact(rules) for state, rules in groups.items()}
                                for name, groups in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def four_action_choice_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_four_action_choice.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        def outcome(item):
            return {key: item[key] for key in ("n", "wins", "win_pct", "sum_net_pct")}

        def market(group):
            allowed = ("tree_win", "tree_win_native_only", "tree_positive_net", "tree_net_rank", "earlier_frozen_rule")
            return {"clocks": group["clocks"], "raw_55": outcome(group["raw_at_55"]),
                    "reversed_55": outcome(group["raw_at_55_reversed_same_contract"]),
                    "previous_joint_tree": outcome(group["previous_joint_tree_at_55"]),
                    "comparisons": {name: {**outcome(item["paid"]), "opposite_leader_positions": item["opposite_leader_positions"],
                                           "net_delta_same_count_pct": item["net_delta_at_same_count_pct"],
                                           "winning_score_higher_pct": item["score_order"]["score_order_pct"],
                                           "passed": item["passes_with_same_count_improvement"]}
                                    for name, item in group["comparisons"].items() if name in allowed}}

        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "training": report["fit"],
                "passes_both_calendars_by_regime": report["passes_both_calendars_by_regime"],
                "rules_from_2025": {regime: {key: rule[key] for key in ("method", "cut")} for regime, rule in report["rules_from_2025"].items()},
                "by_calendar": {name: {state: market(item) for state, item in calendar.items()}
                                for name, calendar in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def four_action_calibration_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_four_action_calibration.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch", "source": source}
        return {"status": report["status"], "source": source,
                "passes_both_calendars_by_regime": report["passes_both_calendars_by_regime"]}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available", "source": source}


def prefill_flow_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_prefill_flow.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        def compact(item):
            return {**{key: item["paid"][key] for key in ("n", "wins", "win_pct", "sum_net_pct")},
                    **{key: item[key] for key in ("net_delta_same_count_pct", "losses_avoided", "passes_55_profit_and_score")},
                    "winning_score_higher_pct": item["score_order"]["score_order_pct"]}

        def group(data):
            return {"verified_signals": data["verified_signals"],
                    "at_55": {name: compact(row) for name, row in data["at_55"].items()},
                    "flow_vs_price_at_equal_count": {cut: compact(row) for cut, row in data["flow_vs_price_at_equal_count"].items()}}

        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "training": report["fit"],
                "prefill_coverage_by_calendar": report["prefill_coverage_by_calendar"],
                "passes_both_calendars_by_regime": report["passes_both_calendars_by_regime"],
                "by_calendar": {name: {state: group(item) for state, item in markets.items()}
                                for name, markets in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def joint_opportunity_snapshot(root, paper, *, name="joint_opportunity"):
    path = root / "results" / f"score_entry_binance_candle_funded_{name}.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        joint = paper.get("calibrated_universe_paper", {}).get("joint_direction_shadow", {}).get("revision")
        if (any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"])
                or (joint is not None and report.get("joint_revision", joint) != joint)):
            return {"status": "source_mismatch"}

        def compact(item):
            return {**{key: item["paid"][key] for key in ("n", "wins", "win_pct", "sum_net_pct")},
                    **{key: item[key] for key in ("both_candidates_lost", "other_direction_won", "net_delta_at_same_count_pct",
                                                  "opportunity_brier", "passes_with_same_count_improvement")},
                    **{key: item[key] for key in ("same_count_joint_both_lost", "net_delta_vs_joint_same_count_pct", "losses_avoided_vs_joint",
                                                  "passes_55_and_both_controls", "winning_score_higher_at_opportunity_pct",
                                                  "original_winning_score_higher_at_opportunity_pct",
                                                  "passes_55_with_improved_order_at_opportunity") if key in item},
                    "winning_score_higher_pct": item["score_order"]["score_order_pct"]}

        original = report.get("previous_joint_tree_at_55", {})
        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "training": report["fit"],
                "passes_both_calendars_by_regime": report["passes_both_calendars_by_regime"],
                "original": {key: compact(entry["all"]) for key, entry in original.items()},
                "by_calendar": {name: {state: {method: {cut: compact(record) for cut, record in tests.items()}
                                              if method != "frozen_2025_rule" else compact(tests)
                                              for method, tests in items.items()} for state, items in book.items()}
                                for name, book in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def joint_exclusive_direction_snapshot(root, paper, *, name="joint_exclusive_direction"):
    path = root / "results" / f"score_entry_binance_candle_funded_{name}.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        joint = paper.get("calibrated_universe_paper", {}).get("joint_direction_shadow", {}).get("revision")
        if (any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"])
                or (joint is not None and joint != report["joint_revision"])):
            return {"status": "source_mismatch"}

        def compact(item):
            clock = item["on_original_same_clocks"]
            return {**{key: item["paid"][key] for key in ("n", "wins", "win_pct", "sum_net_pct")},
                    **{key: item[key] for key in ("exclusive_cases", "exclusive_direction_accuracy_pct", "passes_with_same_count_improvement")},
                    **{key: item[key] for key in ("disagreements", "baseline_eligible_disagreements", "changed_below_55",
                                                  "passes_55_net_score_and_same_clock_gain") if key in item},
                    "winning_score_higher_pct": item["score_order"]["score_order_pct"],
                    "same_clock": {key: clock[key] for key in ("net_delta_pct", "loss_to_win", "win_to_loss", "changed_direction")}}

        training = {year: report[f"fit_{year}"] for year in ("2024", "2025")} if name == "joint_2024_transfer" else report["fit"]
        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "training": training,
                "joint_revision": report["joint_revision"], "passes_both_calendars_by_regime": report["passes_both_calendars_by_regime"],
                **{key: report[key] for key in ("phase_coverage", "funding_coverage") if key in report},
                "by_calendar": {name: {state: {method: {cut: compact(record) for cut, record in tests.items()}
                                              for method, tests in items.items()} for state, items in book.items()}
                                for name, book in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def joint_viability_paper_snapshot(paper):
    joint = paper.get("calibrated_universe_paper", {}).get("joint_direction_shadow", {})
    observer = joint.get("viability_observer", {"status": "not_registered"})
    if observer["status"] != "observing":
        return observer

    def compact(group):
        return {**{key: group[key] for key in ("decisions", "funded_pairs", "original_brier", "trial_brier")},
                **{name: {**{key: group[name]["verified"][key] for key in ("n", "wins", "win_pct", "sum_net_pct")},
                          **{key: group[name][key] for key in ("booked", "due_without_both_funded", "passes_55_net_and_order")},
                          "unpaired_original_admissions": group[name].get("unpaired_original_admissions", 0),
                          "winning_score_higher_pct": group[name]["score_order"]["score_order_pct"]}
                   for name in ("original_075", "trial_075")}}

    return {**{key: observer[key] for key in ("status", "mode", "revision", "registered_at_kst", "latest")},
            **{key: observer[key] for key in ("inherited_position_until_kst",) if key in observer},
            "overall": compact(observer["overall"]), "by_regime": {state: compact(group) for state, group in observer["by_regime"].items()}}


def joint_disagreement_paper_snapshot(paper):
    joint = paper.get("calibrated_universe_paper", {}).get("joint_direction_shadow", {})
    observer = joint.get("disagreement_observer", {"status": "not_registered"})
    if observer["status"] != "observing":
        return observer

    def compact(group):
        return {**{key: group[key] for key in ("clocks", "disagreements", "funded_pairs", "due_without_both_funded", "changed_direction",
                                               "changed_direction_below_55", "net_delta_pct", "passes_55_net_and_order")},
                "winning_score_higher_pct": group["score_order"]["score_order_pct"],
                **{name: {key: group[name][key] for key in ("n", "wins", "win_pct", "sum_net_pct")} for name in ("original", "trial")}}

    return {**{key: observer[key] for key in ("status", "mode", "revision", "registered_at_kst", "latest", "unpaired_original_admissions")},
            **{name: compact(observer[name]) for name in ("all_observations", "original_admitted_clocks")},
            "by_regime": {state: compact(group) for state, group in observer["by_regime"].items()}}


def rank_two_replay_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_rank_two_replay.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        def compact(group):
            return {rule: {**{key: item[key] for key in ("paired_signals", "due_without_both_funded", "rank_2_delta_pct",
                                                        "higher_score_won_pct", "rank_2_passes_55_and_profit",
                                                        "rank_2_improves_after_each_omission")},
                           **{arm: {key: item[arm][key] for key in ("n", "wins", "win_pct", "sum_net_pct")}
                              for arm in ("all_in_rank_1", "all_in_rank_2")}} for rule, item in group.items()}

        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "sample": report["sample"],
                "funding_coverage": report.get("funding_coverage", {}), "passes_both_calendars_by_regime": report.get("passes_both_calendars_by_regime", {}),
                "by_calendar": {calendar: {side: {regime: compact(group) for regime, group in choices.items()}
                                          for side, choices in arms.items()} for calendar, arms in report.get("heldout_results", {}).items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def rank_two_switch_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_rank_two_switch.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        def compact(group):
            comparisons = {name: {**{key: arm["paid"][key] for key in ("n", "wins", "win_pct", "sum_net_pct")},
                                   **{key: arm[key] for key in ("replacements_in_same_direction", "delta_on_replaced_same_direction_pct",
                                                                "net_delta_at_same_count_pct", "passes_with_same_count_improvement")}}
                            for name, arm in group["comparisons"].items()}
            return {**comparisons, "candidate_admission": group.get("candidate_admission", {})}

        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "training": report["fit"],
                "passes_both_calendars_by_regime": report["passes_both_calendars_by_regime"],
                "by_calendar": {calendar: {state: {side: compact(item) for side, item in modes.items()}
                                          for state, modes in groups.items()} for calendar, groups in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def funded_study_snapshot(root, paper, study):
    path = root / "results" / f"score_entry_binance_candle_funded_{study}.json"
    source = path.relative_to(root).as_posix()
    try:
        data = path.read_bytes()
        report = json.loads(data)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"source": source, "status": "source_mismatch"}
        if "joint_revision" in report:
            joint = paper.get("calibrated_universe_paper", {}).get("joint_direction_shadow", {})
            if report["joint_revision"] != joint.get("revision"):
                return {"source": source, "status": "source_mismatch"}
        snapshot = {"source": source, "status": report["status"],
                    "passes_both_calendars_by_regime": report["passes_both_calendars_by_regime"],
                    **{key: report[key] for key in ("policy_admissions_by_calendar", "hourly_prior", "direction_prevalence_before_2026",
                                                    "gross_move_barrier_log_pct", "observations_by_gross_size",
                                                    "fit_with_earlier_taker_hours", "metrics_fit_coverage") if key in report}}
        if study == "raw_direction_admission_attribution":
            snapshot["admission_replacements_by_calendar"] = {calendar: {
                state: {"different_side_clocks": sample["different_side_clocks"],
                        **{group: {"side_disagreements": row["side_disagreements"],
                                   **{key: row["price_only"]["funded"][key] for key in ("n", "wins", "sum_net_pct")}}
                           for group, row in sample["admission_overlap_and_replacements"].items()}}
                for state, sample in states.items()} for calendar, states in report["attribution_by_calendar"].items()}
        if study == "raw_price_direction":
            diagnostics = path.with_stem(path.stem + "_rule_diagnostics")
            try:
                evidence = read_json(diagnostics)
                if evidence["funded_replay_sha256"] == sha256(data).hexdigest():
                    groups = evidence["prior_threshold_tests_by_regime"]
                    snapshot["prior_gate_diagnostics"] = {"source": diagnostics.relative_to(root).as_posix(),
                        "price_only_by_regime": {state: {rule: {"failed_checks": entry["failed_checks"],
                            "funded": entry["funded"], "funded_without_best_trade": entry["funded_without_best_trade"]}
                            for rule, entry in tests.items() if rule.startswith("price_only/")}
                            for state, tests in groups.items()}}
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                pass
        return snapshot
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def independent_price_direction_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_raw_direction_independent_calendar.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        raw_observation = paper.get("calibrated_universe_paper", {}).get("joint_direction_shadow", {}).get("raw_price_direction_observer", {})
        if (any(report[key] != paper[key] for key in fields)
                or report["expanded_revision"] != paper.get("expanded_exit_paper", {}).get("revision")
                or report["raw_price_direction_revision"] != raw_observation.get("revision")
                or sha256(json.dumps(report["plan"], sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        reserved = Counter(row["cohort"] for row in report["plan"]["clocks"])
        admissions = {cohort: {arm: Counter({"LONG": 0, "SHORT": 0}) for arm in ("trial", "fixed")} for cohort in reserved}
        for row in report["plan"]["forecasts"]:
            for arm, score, side in (("trial", "probability", "verdict"), ("fixed", "fixed_score", "fixed_side")):
                if row[score] >= report["score_floor"]:
                    admissions[row["cohort"]][arm][row[side]] += 1
        settled = {}
        for cohort, states in report.get("by_calendar", {}).items():
            settled[cohort] = {state: {**{key: row[key] for key in ("scored_clocks", "priced_clocks", "trial_admitted", "fixed_admitted",
                                                                   "missing_trial_admissions", "missing_fixed_admissions")},
                                       "same_count_and_cost_at_55": {key: row["same_count_and_cost_at_55"][key] for key in (
                                           "positions_per_arm", "net_delta_pct_points", "losses_avoided", "omit_each_month")},
                                       **{arm: {key: row[arm][key] for key in ("funded_at_55", "actual_price_accuracy_pct", "loss_reason_at_55")}
                                          for arm in ("trial", "fixed")}}
                               for state, row in states.items()}
        return {"source": source, "status": report["status"], "reserved_by_cohort": dict(reserved),
                "admitted_sides_by_cohort": admissions, "funded_by_cohort": settled}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def joint_price_and_win_replay_snapshot(root, paper, *, hourly_prior=False, study=None):
    directory = root / "results"
    study = study or ("hourly_price_prior" if hourly_prior else "joint_price_and_win")
    path = directory / f"score_entry_binance_candle_{study}_replay.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        paths = {"reference_quotes_sha256": directory / "score_entry_binance_candle_raw_direction_independent_calendar.json"}
        if study == "monthly_price_refresh":
            paths.update(raw_price_report_sha256=directory / "score_entry_binance_candle_funded_raw_price_direction.json",
                         frozen_leaders_sha256=directory / "score_entry_binance_candle_two_leader_replay.json")
        else:
            report_key = {"hourly_price_prior": "earlier_hourly_report_sha256", "joint_price_and_win": "earlier_joint_report_sha256",
                          "ex_contract_breadth": "earlier_breadth_report_sha256", "move_size": "earlier_move_size_sha256",
                          "closed_taker_direction": "earlier_closed_taker_sha256", "btc_positioning_direction": "earlier_btc_positioning_sha256"}[study]
            paths[report_key] = directory / f"score_entry_binance_candle_funded_{study}.json"
        if (any(report[key] != paper[key] for key in fields)
                or report["expanded_revision"] != paper.get("expanded_exit_paper", {}).get("revision")
                or any(sha256(path.read_bytes()).hexdigest() != report["sources"][key] for key, path in paths.items())
                or sha256(json.dumps(report["plan"], sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        result = {}
        for cohort, groups in report.get("by_calendar", {}).items():
            result[cohort] = {state: {name: {**{key: item[key] for key in (
                "admitted_by_side", "missing_admissions_at_55", "paid_by_side_at_55", "max_score_by_side")},
                "funded_at_55": item["trial"]["funded_at_55"], "actual_price_accuracy_pct": item["trial"]["actual_price_accuracy_pct"],
                "matched_count": item["same_count_and_cost_at_55"]["positions_per_arm"],
                "matched_net_delta_pct_points": item["same_count_and_cost_at_55"]["net_delta_pct_points"],
                **({"matched_trade_outcomes": {key: item["same_count_and_cost_at_55"][key]
                                              for key in ("trial", "fixed", "losses_avoided", "omit_each_month")}}
                   if study == "monthly_price_refresh" else {})}
                for name, item in variants.items()} for state, variants in groups.items()}
        confirmed = {calendar: {state: proof["passes"] for state, proof in groups.items()}
                     for calendar, groups in report.get("earlier_rule_confirmation", {}).items()}
        return {"source": source, "status": report["status"], "by_calendar": result, "earlier_rule_confirmation": confirmed,
                **{key: report[key] for key in ("hourly_proxy_agreement", "training_coverage", "model_updates_by_month",
                                                "positioning_coverage", "full_admission_stability_by_regime") if key in report}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def cross_section_exact_history_snapshot(root, parent, parent_digest):
    path = root / "results" / "score_entry_binance_candle_cross_section_2025_exact.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        expected = {**parent["sources"], "cross_section_sha256": parent_digest}
        fields = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["sources"] != expected or any(report[key] != parent[key] for key in fields)
                or sha256(json.dumps(report["plan"], sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        return {"source": source, **{key: report[key] for key in ("status", "training", "funding_coverage", "exact_2025",
                                                                  "independent_2026", "transferred_rules") if key in report}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def cross_section_funded_calibration_snapshot(root, parent, parent_digest):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_cross_section_funded_calibration.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        earlier = directory / "score_entry_binance_candle_cross_section_2025_exact.json"
        expected = {**parent["sources"], "cross_section_sha256": parent_digest,
                    "cross_section_2025_exact_sha256": sha256(earlier.read_bytes()).hexdigest()}
        fields = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if report["sources"] != expected or any(report[key] != parent[key] for key in fields):
            return {"source": source, "status": "source_mismatch"}
        if (report["status"] == "historical_validation"
                and sha256(json.dumps(report["independent_forecasts"], sort_keys=True, allow_nan=False).encode()).hexdigest()
                != report["independent_forecasts_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        return {"source": source, **{key: report[key] for key in ("status", "training_screen_floor", "funding_coverage", "training",
                                                                  "independent_2026", "independent_forecast_error", "rules",
                                                                  "fixed_original_55_budget") if key in report}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def cross_section_monthly_funded_snapshot(root, parent, parent_digest):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_cross_section_monthly_funded.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        archives = {"funded_calibration_sha256": "score_entry_binance_candle_cross_section_funded_calibration.json",
                    "cross_section_2025_exact_sha256": "score_entry_binance_candle_cross_section_2025_exact.json"}
        expected = {**parent["sources"], "cross_section_sha256": parent_digest,
                    **{key: sha256((directory / name).read_bytes()).hexdigest() for key, name in archives.items()}}
        fields = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["sources"] != expected or any(report[key] != parent[key] for key in fields)
                or sha256(json.dumps(report["forecasts"], sort_keys=True, allow_nan=False).encode()).hexdigest() != report["forecasts_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        return {"source": source, **{key: report[key] for key in ("status", "monthly_updates", "independent")}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def cross_section_extreme_snapshot(root, parent, parent_digest):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_cross_section_extreme_2026.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        archives = {"funded_calibration_sha256": "score_entry_binance_candle_cross_section_funded_calibration.json",
                    "cross_section_2025_exact_sha256": "score_entry_binance_candle_cross_section_2025_exact.json"}
        expected = {**parent["sources"], "cross_section_sha256": parent_digest,
                    **{key: sha256((directory / name).read_bytes()).hexdigest() for key, name in archives.items()}}
        fields = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        evidence = {key: report[key] for key in ("clocks", "plan")}
        if (report["sources"] != expected or any(report[key] != parent[key] for key in fields)
                or sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        return {"source": source, **{key: report[key] for key in ("status", "coverage", "funding_coverage", "by_method_side_and_regime")
                                      if key in report}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def cross_section_scored_snapshot(root, parent, parent_digest, study, score_field, fields, *, digest_field="scores_sha256", revisions=None):
    directory = root / "results"
    path = directory / f"score_entry_binance_candle_cross_section_{study}.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        archives = {"funded_calibration_sha256": "score_entry_binance_candle_cross_section_funded_calibration.json",
                    "cross_section_2025_exact_sha256": "score_entry_binance_candle_cross_section_2025_exact.json",
                    "extreme_2026_sha256": "score_entry_binance_candle_cross_section_extreme_2026.json"}
        expected = {**parent["sources"], "cross_section_sha256": parent_digest,
                    **{key: sha256((directory / name).read_bytes()).hexdigest() for key, name in archives.items()}, **(revisions or {})}
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        score_digest = sha256(json.dumps(report[score_field], sort_keys=True, allow_nan=False).encode()).hexdigest()
        if report["sources"] != expected or any(report[key] != parent[key] for key in settings) or score_digest != report[digest_field]:
            return {"source": source, "status": "source_mismatch"}
        return {"source": source, **{key: report[key] for key in ("status", *fields)}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def regime_nomination_snapshot(root, parent, parent_digest):
    stem = "score_entry_binance_candle_cross_section"
    try:
        pooled = read_json(root / "results" / f"{stem}_paper_registration.json")
        specialist = read_json(root / "results" / f"{stem}_regime_models_paper_registration.json")
        if specialist["parent_revision"] != pooled["revision"]:
            raise ValueError("Regime nominations must use the specialist's registered pooled parent")
        report = cross_section_scored_snapshot(root, parent, parent_digest, "regime_nomination", "plan",
                                               ("funding_coverage", "funded_comparison"), digest_field="seal_sha256",
                                               revisions={"incumbent_paper_revision": pooled["revision"], "regime_paper_revision": specialist["revision"]})
        funded = report.get("funded_comparison")
        if funded and sha256(json.dumps(funded["independent_scores"], sort_keys=True, allow_nan=False).encode()).hexdigest() != funded["scores_sha256"]:
            return {"source": report["source"], "status": "source_mismatch"}
        switching = funded.get("selective_switch") if funded else None
        if switching and sha256(json.dumps(switching["switches"], sort_keys=True, allow_nan=False).encode()).hexdigest() != switching["switches_sha256"]:
            return {"source": report["source"], "status": "source_mismatch"}
        return report
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": f"results/{stem}_regime_nomination.json", "status": "not_available"}


def regime_specialist_holdout_snapshot(root, parent_digest):
    directory = root / "results"
    stem = "score_entry_binance_candle_cross_section"
    path = directory / "score_entry_binance_candle_regime_specialist_holdout.json"
    source = path.relative_to(root).as_posix()
    try:
        replay = read_json(path)
        plan = replay["plan"]
        status = replay["status"]
        if status not in {"settled", "incomplete_pricing"}:
            return {"source": source, "status": status}
        sources = replay["sources"]
        parent = read_json(directory / f"{stem}_paper_registration.json")
        specialist = read_json(directory / f"{stem}_regime_models_paper_registration.json")
        archives = {"raw_price_calendar": "score_entry_binance_candle_raw_direction_independent_calendar.json",
                    "extreme_market_calendar": f"{stem}_extreme_2026.json", "specialist_study": f"{stem}_regime_models.json",
                    "whole_universe_nomination": f"{stem}_regime_nomination.json", "lower_score_calendar": f"{stem}_lower_score.json"}
        digests = {name: sha256((directory / filename).read_bytes()).hexdigest() for name, filename in archives.items()}
        if (sources["history_sha256"] != {**digests, "cross_section_original": parent_digest}
                or sources["parent_revision"] != parent["revision"] or sources["specialist_revision"] != specialist["revision"]
                or any(replay[key] != parent[key] for key in ("hold_minutes", "entry_delay_minutes", "fee_per_side", "slippage_per_side", "score_floor"))
                or sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest() != replay["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        fields = ("reserved_clocks", "specialist_offered", "specialist_with_funded_score", "specialist_months", "passes",
                  "pooled_at_55", "specialist_short_at_55", "pooled_same_raw_rank_counts", "specialist_same_counts",
                  "matched_pooled_below_funded_55", "same_count_unmatched", "net_delta_pct_points", "losses_avoided", "omit_each_month")
        raw_fields = ("offered", "funded", "direction_hits", "passes")
        calendars = {cohort: {state: {**{key: row[key] for key in fields if key in row},
                         "raw_fixed_cuts": {side: {cut: {key: data[key] for key in raw_fields} for cut, data in cuts.items()}
                                            for side, cuts in row.get("pooled_raw_fixed_cuts", {}).items()}}
                     for state, row in regimes.items() if state == "all" or row["reserved_clocks"]}
                    for cohort, regimes in replay["by_calendar"].items()}
        return {"source": source, "status": status, "scope": replay["scope"], "ranked_contract_windows": replay["ranked_contract_windows"],
                "paper_checks": replay["paper_checks"], "funding_coverage": replay["funding_coverage"],
                "strict_clocks": sum(row["cohort"] == "outside_recorded_activity" for row in plan["clocks"]),
                "by_calendar": calendars}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def pair_rank_snapshot(root, parent, parent_digest):
    directory = root / "results"
    stem = "score_entry_binance_candle_cross_section"
    path = directory / f"{stem}_pair_rank.json"
    source = path.relative_to(root).as_posix()
    archives = {"cross_section_2025_exact_sha256": f"{stem}_2025_exact.json",
                "funded_calibration_sha256": f"{stem}_funded_calibration.json", "extreme_2026_sha256": f"{stem}_extreme_2026.json",
                "nomination_sha256": f"{stem}_regime_nomination.json", "extension_sha256": "score_entry_binance_candle_regime_specialist_holdout.json"}
    try:
        report = read_json(path)
        status = report["status"]
        if status not in {"settled", "incomplete_pricing"}:
            return {"source": source, "status": status}
        registration = read_json(directory / f"{stem}_paper_registration.json")
        expected = {**parent["sources"], "cross_section_sha256": parent_digest, "parent_revision": registration["revision"],
                    **{key: sha256((directory / name).read_bytes()).hexdigest() for key, name in archives.items()}}
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        evidence = {"plan": "seal_sha256"}
        if status == "settled":
            evidence["independent"] = "independent_sha256"
        if (report["sources"] != expected or any(report[key] != parent[key] for key in settings)
                or (status == "settled") != (report["funding_coverage"]["missing_exact"] == 0)
                or any(sha256(json.dumps(report[key], sort_keys=True, allow_nan=False).encode()).hexdigest() != report[digest]
                       for key, digest in evidence.items())):
            return {"source": source, "status": "source_mismatch"}
        groups = {}
        for cohort, sides in report.get("independent", {}).items():
            groups[cohort] = {}
            for side, states in sides.items():
                groups[cohort][side] = {}
                for state, row in states.items():
                    if state != "all" and not row["offered"]:
                        continue
                    matched, clocks = row["same_count_at_55"], row["all_same_clocks"]
                    groups[cohort][side][state] = {
                        "offered": row["offered"], "new_nominees": clocks["new_nominees"], "passes": row["passes"],
                        "all_same_clocks": {"original_direction_hits": clocks["fixed"]["gross_direction_hits"],
                            "alternative_direction_hits": clocks["trial"]["gross_direction_hits"], "net_delta_pct_points": clocks["net_delta_pct_points"]},
                        "baseline_at_55": {key: row["baseline_55"][key] for key in ("funded", "direction_hits")},
                        "alternative_at_55": {key: row["alternative_55"][key] for key in ("funded", "direction_hits")},
                        "same_count_at_55": {key: matched[key] for key in ("positions_per_arm", "net_delta_pct_points", "losses_avoided")
                                             if key in matched}}
        fields = ("funding_coverage", "training", "reserve_by_calendar")
        return {"source": source, "status": status, "independent": groups, **{key: report[key] for key in fields}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def same_side_win_uplift_snapshot(root, parent, ranking):
    path = root / "results" / "score_entry_binance_candle_same_side_win_uplift_replay.json"
    source = path.relative_to(root).as_posix()
    if ranking.get("status") != "settled":
        return {"source": source, "status": "parent_unavailable"}
    try:
        raw = (root / ranking["source"]).read_bytes()
        original = json.loads(raw)
        report = read_json(path)
        proof = report["evidence"]
        adaptive = proof["adaptive_six_hours"]
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["status"] != "historical_validation"
                or report["sources"] != {**original["sources"], "pair_rank_sha256": sha256(raw).hexdigest()}
                or any(report[key] != parent[key] for key in settings)
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or proof["latest_prior_settlement_kst"] >= proof["frozen_at_kst"]
                or any(fold["latest_prior_settlement_kst"] >= fold["frozen_at_kst"] for fold in proof["training"])
                or len(adaptive["actions"]) != adaptive["positions"]["paid"]["n"]
                or any(row["latest_prior_settlement_kst"] is not None and row["latest_prior_settlement_kst"] >= row["review_at_kst"]
                       for row in adaptive["transitions"])
                or any(row["sealed_review_at_kst"] >= row["signal_at"] or row["probability"] < row["cut"] for row in adaptive["actions"])):
            return {"source": source, "status": "source_mismatch"}
        methods = {}
        for name, row in proof["comparisons"].items():
            matched = row["same_count"]
            fields = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "direction_hits")
            methods[name] = {**{key: row[key] for key in ("switched_same_side", "switched_paid", "switched_direction_hits")},
                             "at_55_equal_counts": {key: matched["all"][key] for key in fields},
                             "passed_contexts": [key for key, item in matched.items() if item["passes"]]}
        return {"source": source, "status": report["status"], "earlier_distinct_pairs": proof["earlier_distinct_pairs"],
                "outcomes_on_known_same_side_choices": proof["alternative_ceiling"], "methods": methods,
                "adaptive_six_hours": {**adaptive["positions"], "opportunity_clocks": adaptive["opportunity_clocks"]}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def pair_score_history_snapshot(root, parent, ranking):
    path = root / "results" / "score_entry_binance_candle_pair_score_history.json"
    source = path.relative_to(root).as_posix()
    if ranking.get("status") != "settled":
        return {"source": source, "status": "parent_unavailable"}
    try:
        raw = (root / ranking["source"]).read_bytes()
        original = json.loads(raw)
        report = read_json(path)
        proof = report["evidence"]
        adaptive = proof["adaptive_six_hours"]
        confirmation = proof["extra_clock_confirmation"]
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["status"] != "historical_validation" or report["lag_hours"] != [1, 4]
                or report["sources"] != {**original["sources"], "pair_rank_sha256": sha256(raw).hexdigest()}
                or any(report[key] != parent[key] for key in settings)
                or confirmation["unchanged_cut"] != parent["score_floor"]
                or confirmation["source_sha256"] != sha256((path.parent / "score_entry_binance_candle_admission_walk.json").read_bytes()).hexdigest()
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or any(fold["last_receipt_kst"] >= fold["fit_before_kst"] for fold in proof["training"])
                or len(adaptive["actions"]) != adaptive["positions"]["paid"]["n"]
                or any(action["sealed_review_at_kst"] >= action["signal_at"] or action["probability"] < action["cut"]
                       for action in adaptive["actions"])):
            return {"source": source, "status": "source_mismatch"}
        matched = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "direction_hits", "passes")
        anchors = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "swaps", "fixed_price_hits", "trial_price_hits", "passes")
        held = {key: {method: {**{field: row[field] for field in ("available_slots", "different_contracts", "at_55")},
                               **{scheme: {field: row[scheme][field] for field in anchors}
                                  for scheme in ("fixed_raw_entry_clocks", "all_raw_clocks")},
                               "same_count_at_55": {field: row["same_count_at_55"][field] for field in matched}}
                      for method, row in methods.items()} for key, methods in proof["held_out"].items()}
        return {"source": source, "status": report["status"], "lag_hours": report["lag_hours"], "coverage": proof["coverage"],
                "training": proof["training"][-1], "held_out": held,
                "extra_clock_confirmation": {"focus_context": confirmation["focus_context"], "calendar_counts": confirmation["calendar_counts"],
                    "outcomes": {key: {**{field: row[field] for field in ("available_slots", "raw_at_55", "at_55", "price_hits_at_55")},
                                     "same_count_at_55": {field: row["same_count_at_55"][field] for field in matched if field != "direction_hits"}}
                                 for key, row in confirmation["outcomes"].items()}},
                "adaptive_six_hours": {**adaptive["positions"], "opportunity_clocks": adaptive["opportunity_clocks"],
                                       "confirmed_rules": sum(row["status"] == "confirmed" for row in adaptive["transitions"])}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def nominee_direction_snapshot(root, parent, ranking, study="nominee_direction"):
    path = root / "results" / f"score_entry_binance_candle_{study}_replay.json"
    source = path.relative_to(root).as_posix()
    if ranking.get("status") != "settled":
        return {"source": source, "status": "parent_unavailable"}
    try:
        report = read_json(path)
        ranking_source = (root / ranking["source"]).read_bytes()
        prior = json.loads(ranking_source)
        proof = report["proof"]
        expected = {**prior["sources"], "pair_rank_sha256": sha256(ranking_source).hexdigest()}
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        calibration, adaptive = proof["calibration"], proof["adaptive_replay"]
        fit_end = calibration["calibration_first_signal_kst"]
        if (report["status"] != "historical_validation" or report["sources"] != expected
                or any(report[key] != parent[key] for key in settings)
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["proof_sha256"]
                or not fit_end <= calibration["calibration_last_settlement_kst"] < calibration["test_first_signal_kst"]
                or any(row["last_proxy_end_kst"] >= fit_end for row in proof["training"].values())
                or any(row["latest_known_settlement_kst"] is not None and row["latest_known_settlement_kst"] >= row["review_at_kst"]
                       for row in adaptive["decisions"])):
            return {"source": source, "status": "source_mismatch"}
        policies = {}
        for method, groups in proof["independent"].items():
            policies[method] = {}
            for calendar, row in groups.items():
                policies[method][calendar] = {"price_direction": {state: {"count": stats["same_instrument_signals"],
                    "fixed_hits": stats["reference"]["gross_direction_hits"], "trial_hits": stats["trial"]["gross_direction_hits"],
                    "net_delta_pct_points": stats["net_delta_pct_points"], "brier_nonflat": stats["brier_nonflat"],
                    "score_strength_agreement": stats["score_strength_agreement"]}
                    for state, stats in row["paired_price_direction"].items() if stats["same_instrument_signals"]},
                    "at_55": {side: {"fixed_funded": states["all"]["fixed_at_55"]["funded"], "trial_funded": states["all"]["trial_at_55"]["funded"],
                                     "same_count": {key: states["all"]["matched_at_55"][key]
                                                    for key in ("positions_per_arm", "net_delta_pct_points", "losses_avoided")},
                                     "passed_regimes": [state for state, item in states.items() if state != "all" and item["passes"]]}
                              for side, states in row["trade_policy_at_55"].items()}}
        return {"source": source, "status": report["status"], "training": proof["training"], "calibration": calibration,
                "independent": policies, "adaptive_replay": {key: adaptive[key] for key in ("cadence_hours", "cut_choices", "calendars")},
                **({"failed_extreme_audit": proof["failed_extreme_audit"]} if "failed_extreme_audit" in proof else {})}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def followthrough_extension_snapshot(root, parent, earlier):
    path = root / "results" / "score_entry_binance_candle_followthrough_extension.json"
    source = path.relative_to(root).as_posix()
    if earlier.get("status") != "historical_validation":
        return {"source": source, "status": "parent_unavailable"}
    try:
        source_bytes = (root / earlier["source"]).read_bytes()
        report = read_json(path)
        status = report["status"]
        if status not in {"settled", "incomplete_pricing"}:
            return {"source": source, "status": status}
        frozen = report["frozen"]
        prior = json.loads(source_bytes)
        expected = {**prior["sources"], "trend_followthrough_sha256": sha256(source_bytes).hexdigest()}
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        coverage = report["funding_coverage"]
        if (report["sources"] != expected or any(report[key] != parent[key] for key in settings)
                or (status == "settled") != (coverage["missing_exact"] == 0)
                or sha256(json.dumps(frozen, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        result = {"source": source, "status": status, "extension_clock_count": report["extension_clock_count"],
                  "funding_coverage": {key: coverage[key] for key in ("required_contract_clocks", "new_exact", "reused_exact", "missing_exact")}}
        if status == "incomplete_pricing":
            return result
        evidence = report["independent"]
        if sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["independent_sha256"]:
            return {"source": source, "status": "source_mismatch"}
        policies = ("adaptive_replay", "adaptive_rolling_earlier_settlements")
        if any(item["latest_known_settlement_kst"] is not None and item["latest_known_settlement_kst"] >= item["review_at_kst"]
               for policy in policies for item in evidence.get(policy, {}).get("decisions", ())):
            return {"source": source, "status": "source_mismatch"}
        method = "trend_and_failed_breakout"
        outcomes = {}
        for cohort, row in evidence["by_method"][method].items():
            stats = row["paired_price_direction"]["all"]
            sensitivity = evidence["robustness"][method][cohort]
            outcomes[cohort] = {"same_contracts": stats["same_instrument_signals"], "aligned_scores": stats["score_strength_agreement"],
                "original_price_hits": stats["reference"]["gross_direction_hits"], "revised_price_hits": stats["trial"]["gross_direction_hits"],
                "net_delta_pct_points": stats["net_delta_pct_points"], "without_best_switch_pct_points": sensitivity["without_best_switch_pct_points"],
                "month_omissions_preserve_gains": all(entry["net_delta_pct_points"] > 0 and entry["price_hits_added"] > 0
                                                       for entry in sensitivity["omit_each_month"].values()),
                "at_55": {side: {"baseline": group["all"]["fixed_at_55"]["funded"], "revised": group["all"]["trial_at_55"]["funded"],
                                "passed_regimes": [state for state, detail in group.items() if state != "all" and detail["passes"]]}
                          for side, group in row["trade_policy_at_55"].items()}}
        if raw_short := evidence.get("registered_raw_short"):
            result["registered_raw_short"] = {**{key: raw_short[key] for key in ("revision", "mode", "side", "regime", "cut")},
                "by_calendar": {cohort: {key: row[key] for key in ("funded", "direction_hits", "passes")}
                                for cohort, row in raw_short["by_calendar"].items()}}
        return {**result, "independent": outcomes, **{key: evidence[key]["calendars"] for key in policies if key in evidence}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def admission_walk_snapshot(root, parent, extension):
    path = root / "results" / "score_entry_binance_candle_admission_walk.json"
    source = path.relative_to(root).as_posix()
    if extension.get("status") != "settled":
        return {"source": source, "status": "parent_unavailable"}
    try:
        previous = (root / extension["source"]).read_bytes()
        expected = {**json.loads(previous)["sources"], "followthrough_extension_sha256": sha256(previous).hexdigest()}
        report = read_json(path)
        proof = report["proof"]
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["status"] != "historical_validation" or report["sources"] != expected or report["cadence_hours"] != INTERVAL_HOURS
                or report["actual_win_floor"] != .55 or any(report[key] != parent[key] for key in settings)
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["proof_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        outcomes = {}
        for mode, trials in proof["policies"].items():
            outcomes[mode] = {}
            for calendar, row in trials.items():
                transitions = row["transitions"]
                actions = row["actions"]
                if (len(actions) != row["positions"]["paid"]["n"]
                        or any(entry["sealed_review_at_kst"] >= entry["signal_at"] or entry["probability"] < entry["cut"] for entry in actions)
                        or any(event["latest_prior_settlement_kst"] is not None and event["latest_prior_settlement_kst"] >= event["review_at_kst"]
                               for event in transitions)):
                    return {"source": source, "status": "source_mismatch"}
                outcomes[mode][calendar] = {"opportunity_clocks": row["opportunity_clocks"], "positions": row["positions"],
                    "rule_transitions": [{**{key: event[key] for key in ("regime", "side", "status", "review_at_kst")},
                                          **{key: event["rule"][key] for key in ("model", "gate", "cut")},
                                          **({"confirmation_funded": event["rule"]["forward"]["funded"],
                                              "confirmation_without_best": event["rule"]["forward"]["funded_without_best_trade"],
                                              "failed_checks": event["rule"]["confirmation_checks"]["failed_checks"]} if "forward" in event["rule"] else {})}
                                         for event in transitions if event["rule"] is not None]}
        return {"source": source, "status": report["status"], "policies": outcomes,
                **{key: report[key] for key in ("paid_contracts", "opportunity_clocks", "cadence_hours", "candidate_cuts", "actual_win_floor")}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def severity_direction_snapshot(root, parent, admission):
    path = root / "results" / "score_entry_binance_candle_severity_direction_replay.json"
    source = path.relative_to(root).as_posix()
    if admission.get("status") != "historical_validation":
        return {"source": source, "status": "parent_unavailable"}
    try:
        previous = (root / admission["source"]).read_bytes()
        report = read_json(path)
        evidence = report["evidence"]
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["status"] != "historical_validation"
                or report["sources"] != {**json.loads(previous)["sources"], "admission_walk_sha256": sha256(previous).hexdigest()}
                or any(report[key] != parent[key] for key in settings)
                or sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or any(evidence[arm]["subjects"] != admission["paid_contracts"] for arm in ("fixed", "trial"))
                or any(fit["latest_training_settlement_kst"] >= fit["frozen_at_kst"] for fit in evidence["training"])):
            return {"source": source, "status": "source_mismatch"}
        groups = {context: {key: item[key] for key in ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")}
                  for context, item in evidence["matched_by_month_regime_side_at_55"].items()}
        adaptive = {}
        for calendar, replay in evidence["adaptive_replay"].items():
            if (len(replay["actions"]) != replay["positions"]["paid"]["n"]
                    or any(action["sealed_review_at_kst"] >= action["signal_at"] for action in replay["actions"])
                    or any(event["latest_prior_settlement_kst"] is not None and event["latest_prior_settlement_kst"] >= event["review_at_kst"]
                           for event in replay["transitions"])):
                return {"source": source, "status": "source_mismatch"}
            adaptive[calendar] = {"opportunity_clocks": replay["opportunity_clocks"], "paid": replay["positions"]["paid"],
                "rules_confirmed": sum(row["status"] == "confirmed" for row in replay["transitions"])}
        return {"source": source, "status": report["status"], "scope": report["scope"],
                **{key: evidence[key] for key in ("fixed", "trial", "direction_by_calendar", "matched_by_month_at_55")},
                "matched_by_month_regime_side_at_55": groups, "adaptive_replay": adaptive}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def range_short_transfer_snapshot(root, parent, extension):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_range_short_transfer.json"
    source = path.relative_to(root).as_posix()
    if extension.get("status") != "settled":
        return {"source": source, "status": "parent_unavailable"}
    try:
        report = read_json(path)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"], "coverage": report.get("funding_coverage")}
        evidence = report["evidence"]
        earlier = directory / "score_entry_binance_candle_cross_section_2025_exact.json"
        hashes = {"cross_section_2025_exact_sha256": sha256(earlier.read_bytes()).hexdigest(),
                  "followthrough_extension_sha256": sha256((root / extension["source"]).read_bytes()).hexdigest()}
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        adaptive = evidence["adaptive_2026"]
        if (report["funding_coverage"]["missing_exact"] or any(report["sources"][key] != value for key, value in hashes.items())
                or any(report[key] != parent[key] for key in settings)
                or sha256(json.dumps(report["plan_2025"], sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]
                or sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or any(row["last_training_settlement_kst"] >= row["locked_at_kst"]
                       for method in evidence["recalibrated"].values() for row in method["training"])
                or any(row["latest_training_market_label_kst"] is not None and row["latest_training_market_label_kst"] >= row["month_kst"]
                       for row in evidence["market_projection_training"])
                or len(adaptive["actions"]) != adaptive["positions"]["paid"]["n"]
                or any(action["sealed_review_at_kst"] >= action["signal_at"] or action["probability"] < action["cut"]
                       for action in adaptive["actions"])
                or any(event["latest_prior_settlement_kst"] is not None and event["latest_prior_settlement_kst"] >= event["review_at_kst"]
                       for event in adaptive["transitions"])):
            return {"source": source, "status": "source_mismatch"}
        selection = evidence["earlier_candidate"]
        if selection and (not evidence["recalibrated"][selection["method"]]["walked_2025"][f"{selection['floor']:.3f}"]["passes_comparison"]
                          or selection["confirmation"] != evidence["recalibrated"][selection["method"]]["frozen_2026_diagnostic_only"][f"{selection['floor']:.3f}"]):
            return {"source": source, "status": "source_mismatch"}
        return {"source": source, "status": report["status"], "scope": report["scope"], "earlier_candidate": selection,
                "raw_floors": {year: {cut: {key: row[key] for key in ("funded", "without_best_trade", "passes")}
                                      for cut, row in cuts.items()}
                               for year, cuts in evidence["raw_floors"].items()},
                "recalibrated": {name: {"direction_2026": values["direction_2026"],
                                         "funded_55_diagnostic": values["frozen_2026_diagnostic_only"]["0.550"]["funded"]}
                                 for name, values in evidence["recalibrated"].items()},
                "adaptive_2026": {"opportunity_clocks": adaptive["opportunity_clocks"], "paid": adaptive["positions"]["paid"]}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def two_minute_direction_snapshot(root, parent, severity):
    path = root / "results" / "score_entry_binance_candle_two_minute_direction_replay.json"
    source = path.relative_to(root).as_posix()
    if severity.get("status") != "historical_validation":
        return {"source": source, "status": "parent_unavailable"}
    try:
        previous = (root / severity["source"]).read_bytes()
        report = read_json(path)
        proof = report["evidence"]
        expanded = proof["expanded_prior_year"]
        sources = {key: value for key, value in json.loads(previous)["sources"].items() if key != "admission_walk_sha256"}
        earlier_sources = {"exact_2025_sha256": "score_entry_binance_candle_cross_section_2025_exact.json",
                           "range_short_sha256": "score_entry_binance_candle_range_short_transfer.json"}
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["status"] != "historical_validation" or report["input_minutes"] >= report["entry_delay_minutes"]
                or report["sources"] != {**sources, "move_size_replay_sha256": sha256(previous).hexdigest()}
                or any(report[key] != parent[key] for key in settings)
                or any(expanded["sources"][key] != sha256(path.with_name(name).read_bytes()).hexdigest()
                       for key, name in earlier_sources.items())
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or any(row["latest_prior_settlement_kst"] >= row["frozen_at_kst"] for row in (*proof["training"], *expanded["training"]))):
            return {"source": source, "status": "source_mismatch"}
        adaptive = {}
        for cohort, tested in {**proof["adaptive_six_hours"], "expanded_2026": expanded["adaptive_2026"]}.items():
            if (len(tested["actions"]) != tested["positions"]["paid"]["n"]
                    or any(row["latest_prior_settlement_kst"] is not None and row["latest_prior_settlement_kst"] >= row["review_at_kst"]
                           for row in tested["transitions"])
                    or any(row["sealed_review_at_kst"] >= row["signal_at"] or row["probability"] < row["cut"] for row in tested["actions"])):
                return {"source": source, "status": "source_mismatch"}
            adaptive[cohort] = {"opportunity_clocks": tested["opportunity_clocks"], "paid": tested["positions"]["paid"]}
        def summarize(evidence):
            matched = evidence["at_55_equal_month_regime_side_count"]
            return {**{key: evidence[key] for key in ("direction_same_contract", "at_55_before_matching_loss_breakdown", "available_scores")},
                "at_55_equal_counts": {key: matched["all"][key] for key in ("fixed", "trial", "net_delta_pct_points", "losses_avoided")},
                "passed_contexts": [key for key, item in matched.items() if item["passes"]]}
        return {"source": source, "status": report["status"], "input_minutes": report["input_minutes"],
                "coverage_by_cohort": proof["minute_coverage"]["by_cohort"],
                "methods": {name: summarize(values) for name, values in proof["comparisons"].items()},
                "adaptive_six_hours": {key: value for key, value in adaptive.items() if key != "expanded_2026"},
                "expanded_prior_year": {**{key: expanded[key] for key in ("expanded_year_positions", "additional_positions_with_closed_inputs")},
                    **{key: summarize(expanded[key]) for key in ("walk_2025", "original_prior_frozen_2026", "frozen_2026", "expanded_vs_original_prior")},
                    "adaptive_2026": adaptive["expanded_2026"]}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def direction_overlay_snapshot(root, parent, severity, study, *, metadata=None):
    path = root / "results" / f"score_entry_binance_candle_{study}_replay.json"
    metadata = metadata or {}
    source = path.relative_to(root).as_posix()
    if severity.get("status") != "historical_validation":
        return {"source": source, "status": "parent_unavailable"}
    try:
        previous = (root / severity["source"]).read_bytes()
        sources = {key: value for key, value in json.loads(previous)["sources"].items() if key != "admission_walk_sha256"}
        report = read_json(path)
        evidence = report["evidence"]
        expanded = evidence.get("expanded_prior_year", {})
        frozen = evidence.get("frozen_2025_validation", {})
        checks = [*evidence["training"], *expanded.get("training", []), *frozen.get("training", [])]
        if frozen:
            checks.append(frozen)
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["status"] != "historical_validation"
                or report["sources"] != {**sources, "move_size_replay_sha256": sha256(previous).hexdigest()}
                or any(report[key] != parent[key] for key in settings)
                or any(report[key] != value for key, value in metadata.items())
                or sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or any(fit["latest_prior_settlement_kst"] >= fit["frozen_at_kst"] for fit in checks)):
            return {"source": source, "status": "source_mismatch"}
        replays = dict(evidence["adaptive_six_hours"])
        supplemental = expanded or frozen.get("proof")
        if supplemental:
            fit_sources = {"exact_2025_sha256": "score_entry_binance_candle_cross_section_2025_exact.json",
                           "range_short_sha256": "score_entry_binance_candle_range_short_transfer.json"}
            if any(supplemental["sources"][key] != sha256(path.with_name(name).read_bytes()).hexdigest()
                   for key, name in fit_sources.items()):
                return {"source": source, "status": "source_mismatch"}
        if expanded:
            replays["expanded_2026"] = expanded["adaptive_2026"]
        if frozen:
            replays["frozen_2026"] = frozen["adaptive_six_hours"]
        adaptive = {}
        for cohort, tested in replays.items():
            if (len(tested["actions"]) != tested["positions"]["paid"]["n"]
                    or any(event["latest_prior_settlement_kst"] is not None and event["latest_prior_settlement_kst"] >= event["review_at_kst"]
                           for event in tested["transitions"])
                    or any(action["sealed_review_at_kst"] >= action["signal_at"] or action["probability"] < action["cut"]
                           for action in tested["actions"])):
                return {"source": source, "status": "source_mismatch"}
            adaptive[cohort] = {"opportunity_clocks": tested["opportunity_clocks"], "paid": tested["positions"]["paid"]}
        def summarize(result):
            matched = result["at_55_equal_month_regime_side_count"]
            overall = matched["all"]
            return {"direction_same_contract": result["direction_same_contract"],
                **{key: result[key] for key in ("funded_probability_brier", "at_55_before_matching_loss_breakdown") if key in result},
                "at_55_equal_counts": {key: overall[key] for key in ("fixed", "trial", "net_delta_pct_points", "losses_avoided")},
                "months_that_remove_improvement": [month for month, row in overall["omit_each_month"].items()
                                                   if row["net_delta_pct_points"] <= 0. or row["losses_avoided"] <= 0],
                "passed_contexts": [key for key, item in matched.items() if item["passes"]]}
        result = {"source": source, "status": report["status"], "coverage_by_cohort": evidence["coverage"]["by_cohort"],
                  "methods": {name: summarize(row) for name, row in evidence["comparisons"].items()},
                  "adaptive_six_hours": adaptive, **metadata}
        if expanded:
            result["expanded_prior_year"] = {
                **{key: expanded[key] for key in ("expanded_year_positions", "additional_positions_with_minute_paths")},
                **{key: summarize(expanded[key])
                   for key in ("walk_2025", "original_prior_frozen_2026", "frozen_2026", "expanded_vs_original_prior")},
                "adaptive_2026": adaptive.pop("expanded_2026")}
        if frozen:
            transitions = []
            for event in frozen["adaptive_six_hours"]["transitions"]:
                rule = event["rule"]
                if rule is None:
                    continue
                transitions.append({**{key: event[key] for key in ("regime", "side", "status", "review_at_kst")},
                    **{key: rule[key] for key in ("model", "cut", "trained_at_kst")},
                    "training_paid": rule["training"]["funded"], "confirmation_paid": rule.get("forward", {}).get("funded"),
                    "failed_checks": rule.get("confirmation_checks", {}).get("failed_checks", [])})
            result["frozen_2025_validation"] = {"fit_count": frozen["fit_count"], "frozen_at_kst": frozen["frozen_at_kst"],
                "methods": {name: summarize(row) for name, row in frozen["comparisons"].items()},
                "adaptive_six_hours": {**adaptive.pop("frozen_2026"), "rule_transitions": transitions}}
        return result
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def break_even_followup_snapshot(root, parent, reference, study):
    path = root / "results" / f"score_entry_binance_candle_{study}_replay.json"
    source = path.relative_to(root).as_posix()
    if reference.get("status") != "historical_validation":
        return {"source": source, "status": "parent_unavailable"}
    try:
        raw = (root / reference["source"]).read_bytes()
        curve = json.loads(raw)
        expected = {key: value for key, value in curve["sources"].items() if key != "move_size_replay_sha256"}
        expected.update(curve["evidence"]["frozen_2025_validation"]["proof"]["sources"], break_even_curve_sha256=sha256(raw).hexdigest())
        report = read_json(path)
        if report["status"] in {"sealed_before_pricing", "priced", "incomplete_pricing"}:
            return {"source": source, "status": report["status"]}
        proof = report["evidence"]
        adaptive = proof["adaptive_six_hours"]
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["status"] != "historical_validation" or report["sources"] != expected
                or any(report[key] != parent[key] for key in settings)
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or proof["latest_prior_settlement_kst"] >= proof.get("fit_at_kst", proof.get("frozen_at_kst"))
                or any(row["latest_prior_settlement_kst"] >= row["frozen_at_kst"] for row in proof["training"])
                or len(adaptive["actions"]) != adaptive["positions"]["paid"]["n"]
                or any(row["latest_prior_settlement_kst"] is not None and row["latest_prior_settlement_kst"] >= row["review_at_kst"]
                       for row in adaptive["transitions"])
                or any(row["sealed_review_at_kst"] >= row["signal_at"] or row["probability"] < row["cut"] for row in adaptive["actions"])):
            return {"source": source, "status": "source_mismatch"}
        if study == "expanded_exact_training":
            plan = report["plan"]
            if (sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]
                    or any(row["complete_at"] >= proof["frozen_at_kst"] for row in plan["positions"])
                    or report["funding_coverage"]["required_contract_clocks"] != len(plan["positions"])
                    or report["funding_coverage"]["missing_exact"]
                    or proof["measured"]["selected"] != len(plan["positions"])
                    or proof["measured"]["exact"] != len(plan["positions"])
                    or proof["expanded_fit"] - proof["original_fit"] != proof["measured"]["closed_inputs"]):
                return {"source": source, "status": "source_mismatch"}
        def summarize(tested):
            matched = tested["at_55_equal_month_regime_side_count"]
            return {"direction_same_contract": tested["direction_same_contract"],
                    "at_55_equal_counts": {key: matched["all"][key] for key in ("fixed", "trial", "net_delta_pct_points", "losses_avoided")},
                    "months_that_remove_improvement": [month for month, row in matched["all"]["omit_each_month"].items()
                                                       if row["net_delta_pct_points"] <= 0. or row["losses_avoided"] <= 0],
                    "passed_contexts": [key for key, row in matched.items() if row["passes"]]}
        return {"source": source, "status": report["status"], "methods": {name: summarize(tested) for name, tested in proof["comparisons"].items()},
                **({"support_settings": report["support_settings"]} if "support_settings" in report else {}),
                **({"vs_unblended_cost_curve": {name: summarize(tested) for name, tested in proof["vs_unblended_cost_curve"].items()}}
                   if "vs_unblended_cost_curve" in proof else {}),
                **{key: proof[key] for key in ("down_short_60_readback", "score_coverage", "joint_funded_brier", "blend_fit_contracts",
                                             "original_fit", "expanded_fit", "measured")
                   if key in proof},
                **({"additional_2026_holdout": expanded_training_holdout_snapshot(path, report, parent),
                    "score_agreement": expanded_selection_snapshot(path, report, parent, "expanded_score_agreement"),
                    "analog_net_gate": expanded_selection_snapshot(path, report, parent, "analog_net_gate"),
                    "relative_positioning": expanded_selection_snapshot(path, report, parent, "relative_positioning"),
                    "funded_outcome_offsets": expanded_selection_snapshot(path, report, parent, "funded_outcome_offsets"),
                    "joint_candidate_depth": joint_candidate_depth_snapshot(path, parent),
                    "funded_regime_shock": expanded_selection_snapshot(path, report, parent, "funded_regime_shock"),
                    "funded_rebound": expanded_selection_snapshot(path, report, parent, "funded_rebound"),
                    "regime_episode": expanded_selection_snapshot(path, report, parent, "regime_episode")}
                   if study == "expanded_exact_training" else {}),
                "adaptive_six_hours": {**adaptive["positions"], "opportunity_clocks": adaptive["opportunity_clocks"],
                                       "confirmed_rules": sum(row["status"] == "confirmed" for row in adaptive["transitions"]),
                                       **({"pending_confirmations": proof["pending_confirmations"]} if "pending_confirmations" in proof else {})}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def expanded_training_holdout_snapshot(training_path, training, parent):
    path = training_path.with_name("score_entry_binance_candle_expanded_training_holdout.json")
    source = f"results/{path.name}"
    try:
        report = read_json(path)
        plan = report["plan"]
        training_sha = sha256(training_path.read_bytes()).hexdigest()
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["sources"] != {**training["sources"], "expanded_training_sha256": training_sha}
                or any(report[key] != parent[key] for key in settings)
                or sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]
                or report["fit_before_kst"] != training["evidence"]["frozen_at_kst"]
                or any(clock["signal_at"] < report["fit_before_kst"] for clock in plan["clocks"])):
            return {"source": source, "status": "source_mismatch"}
        status = {"source": source, "status": report["status"], "reserved_clocks": len(plan["clocks"]),
                  "nominated": len(plan["nominees"]), "missing_exact": report.get("funding_coverage", {}).get("missing_exact")}
        evidence = report.get("evidence")
        if evidence is None:
            return status
        if (sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or sum(row["exact"] for row in evidence["price_coverage_by_regime"].values()) != status["nominated"] - status["missing_exact"]):
            return {"source": source, "status": "source_mismatch"}
        matched = evidence["comparison"]["at_55_equal_month_regime_side_count"]
        fields = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")
        return {**status, "direction_by_regime": evidence["direction_by_regime"], "switches_by_regime": evidence["switches_by_regime"],
                "at_55_equal_counts": {scope: {key: row[key] for key in fields} for scope, row in matched.items()}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def expanded_selection_snapshot(training_path, training, parent, study):
    name = f"score_entry_binance_candle_{study}_replay.json"
    source = f"results/{name}"
    try:
        report = read_json(training_path.with_name(name))
        extra = training_path.with_name("score_entry_binance_candle_expanded_training_holdout.json")
        expected = {**training["sources"], "expanded_training_sha256": sha256(training_path.read_bytes()).hexdigest(),
                    "additional_holdout_sha256": sha256(extra.read_bytes()).hexdigest()}
        if study in {"funded_outcome_offsets", "funded_regime_shock", "funded_rebound", "regime_episode"}:
            confirmation = training_path.with_name("score_entry_binance_candle_range_positioning_confirmation.json")
            expected["range_positioning_confirmation_sha256"] = sha256(confirmation.read_bytes()).hexdigest()
        if study in {"funded_regime_shock", "funded_rebound", "regime_episode"}:
            joint = training_path.with_name("score_entry_binance_candle_funded_outcome_offsets_replay.json")
            expected["registered_outcome_sha256"] = sha256(joint.read_bytes()).hexdigest()
            registration = read_json(training_path.with_name("score_entry_binance_candle_cross_section_funded_outcome_paper_registration.json"))
            if expected["registered_outcome_sha256"] != registration["replay_sha256"]:
                return {"source": source, "status": "source_mismatch"}
        proof = report["evidence"]
        fields = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        adaptive = proof["adaptive_six_hours"]
        if (report["status"] != "historical_validation" or report["sources"] != expected
                or any(report[key] != parent[key] for key in fields)
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or proof["latest_prior_settlement_kst"] >= proof["frozen_at_kst"]
                or proof["frozen_at_kst"] != training["evidence"]["frozen_at_kst"]
                or any(row["latest_prior_settlement_kst"] >= row["frozen_at_kst"]
                       for row in [*proof["training"], *proof.get("parent_chronology", [])])
                or any(row["latest_prior_settlement_kst"] is not None and row["latest_prior_settlement_kst"] >= row["review_at_kst"]
                       for row in adaptive["transitions"])
                or any(row["sealed_review_at_kst"] >= row["signal_at"] or row["probability"] < row["cut"] for row in adaptive["actions"])
                or len(adaptive["actions"]) != adaptive["positions"]["paid"]["n"]):
            return {"source": source, "status": "source_mismatch"}

        if study == "regime_episode":
            if proof["earlier_paid_labels"] != registration["training_contracts"]:
                return {"source": source, "status": "source_mismatch"}
            comparisons = {calendar: {method: {context: {"fixed": tested["fixed"], "trial": tested["trial"],
                           "by_cut": {cut: {"all_at_cut": row["all_at_cut"], "extra_price_hits_at_same_count": row["extra_price_hits_at_same_count"],
                                            "same_count": {key: row["same_count"][key] for key in ("fixed", "trial", "net_delta_pct_points", "losses_avoided")},
                                            "passes": row["passes"]} for cut, row in tested["by_cut"].items()}}
                           for context, tested in cells.items()} for method, cells in models.items()}
                           for calendar, models in proof["independent"].items()}
            return {"source": source, "status": report["status"], "earlier_paid_labels": proof["earlier_paid_labels"],
                    "earlier_first_per_episode_and_side": proof["earlier_first_per_episode_and_side"], "availability": proof["availability"],
                    "original_labels_different_from_episode_feed": proof["original_labels_different_from_episode_feed"],
                    "comparisons": comparisons, "adaptive_six_hours": {**adaptive["positions"], "opportunity_clocks": adaptive["opportunity_clocks"],
                    "confirmed_rules": sum(row["status"] == "confirmed" for row in adaptive["transitions"])}}

        if study in {"funded_regime_shock", "funded_rebound"}:
            if ((study == "funded_regime_shock" and proof["training_contracts"] != registration["training_contracts"])
                    or not 0 < proof["training_contracts"] <= registration["training_contracts"]):
                return {"source": source, "status": "source_mismatch"}
            direction_fields = ("all_directions", "fixed_directions", "trial_directions", "affected")

            def package(evidence):
                comparisons = {calendar: {method: {**{key: tested[key] for key in direction_fields if key in tested},
                               "at_cut": {cut: {**{key: groups["all"][key] for key in ("fixed", "trial", "added_price_hits", "net_delta_pct_points")},
                                                "passed_contexts": [key for key, row in groups.items() if row["passes"]]}
                                          for cut, groups in tested["equal_count_and_cost"].items()}}
                               for method, tested in models.items()} for calendar, models in evidence["independent"].items()}
                walk = evidence["adaptive_six_hours"]
                return {"comparisons": comparisons, "adaptive_six_hours": {**walk["positions"], "opportunity_clocks": walk["opportunity_clocks"],
                        "confirmed_rules": sum(row["status"] == "confirmed" for row in walk["transitions"])}}

            summary = package(proof)
            if admission := proof.get("admission_only"):
                walk = admission["adaptive_six_hours"]
                if (any(row["latest_prior_settlement_kst"] >= row["frozen_at_kst"] for row in admission["training"])
                        or any(row["latest_prior_settlement_kst"] is not None and row["latest_prior_settlement_kst"] >= row["review_at_kst"]
                               for row in walk["transitions"])
                        or len(walk["actions"]) != walk["positions"]["paid"]["n"]
                        or any(row["sealed_review_at_kst"] >= row["signal_at"] or row["probability"] < row["cut"]
                               or row["verdict"] != row["fixed_side"] or row["trial_net"] != row["fixed_net"] for row in walk["actions"])
                        or any(model["fixed_directions"] != model["trial_directions"] for cohort in admission["independent"].values() for model in cohort.values())):
                    return {"source": source, "status": "source_mismatch"}
                summary["admission_only"] = {"fit": admission["fit"], **package(admission)}
            return {"source": source, "status": report["status"], "training_contracts": proof["training_contracts"],
                    **{key: proof[key] for key in ("frozen_rebound_adjustments", "coverage") if key in proof}, **summary}

        def summarize(comparison):
            matched = comparison["outcomes"]["at_55_equal_month_regime_side_count"]
            fields = ("fixed", "trial", "net_delta_pct_points", "losses_avoided")
            summary = {**{key: comparison[key] for key in ("eligible_directions", "matched_loss_types") if key in comparison},
                       "equal_counts_at_55": {key: matched["all"][key] for key in fields},
                       "passed_contexts": [key for key, row in matched.items() if row["passes"]]}
            if recalibrated := comparison.get("vs_price_recalibration"):
                matched = recalibrated["at_55_equal_month_regime_side_count"]
                summary["vs_price_recalibration"] = {**{key: matched["all"][key] for key in fields},
                                                     "passed_contexts": [key for key, row in matched.items() if row["passes"]]}
            return summary

        lowered = proof.get("lower_score_cuts")
        lower_summary = {}
        if lowered:
            lower_summary = {"earlier_candidates": lowered["eligible_from_earlier"],
                             "held": {calendar: {method: {cut: {"funded_at_cut": cells["all"]["funded_at_cut"],
                                                                "passed_contexts": [key for key, row in cells.items() if row["passes"]]}
                                                         for cut, cells in cuts.items()} for method, cuts in models.items()}
                                      for calendar, models in lowered["held"].items()}}
        return {"source": source, "status": report["status"],
                **{key: proof[key] for key in ("earlier_paired_forecasts", "payoff_fit", "positioning_coverage", "primary_delay_minutes",
                                             "pending_confirmations", "joint_brier", "joint_training_label_counts") if key in proof},
                **({"lower_score_cuts": lower_summary} if lowered else {}),
                **({"range_short_confirmation": range_positioning_confirmation_snapshot(training_path, report)}
                   if study == "relative_positioning" else {}),
                "comparisons": {cohort: {name: summarize(row) for name, row in methods.items()}
                                for cohort, methods in proof["comparisons"].items()},
                "adaptive_six_hours": {**adaptive["positions"], "opportunity_clocks": adaptive["opportunity_clocks"],
                                       "confirmed_rules": sum(row["status"] == "confirmed" for row in adaptive["transitions"])}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def range_positioning_confirmation_snapshot(training_path, positioning):
    name = "score_entry_binance_candle_range_positioning_confirmation.json"
    source = f"results/{name}"
    try:
        report = read_json(training_path.with_name(name))
        related = training_path.with_name("score_entry_binance_candle_relative_positioning_replay.json")
        plan, rule = report["plan"], report["rule"]
        pending = positioning["evidence"]["pending_confirmations"]
        keys = ("model", "cut", "trained_at_kst")
        if (report["sources"]["positioning_replay_sha256"] != sha256(related.read_bytes()).hexdigest()
                or sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]
                or not any(item["market_regime"] == "range" and item["verdict"] == "SHORT"
                           and all(rule[key] == item[key] for key in keys) for item in pending)
                or any(row["market_regime"] != "range" or row["signal_at"] <= rule["trained_at_kst"] for row in plan["clocks"])):
            return {"source": source, "status": "source_mismatch"}
        summary = {"source": source, "status": report["status"], "rule": rule, "windows": len(plan["clocks"]),
                   "nominees": len(plan["nominees"]), "missing_exact": report.get("funding_coverage", {}).get("missing_exact")}
        if report["status"] != "historical_validation":
            return summary
        proof = report["evidence"]
        if (summary["missing_exact"] or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        matched = proof["matched_monthly"]
        return {**summary, "funded_at_55": proof["funded_at_55"], "matched_monthly": {key: matched[key] for key in
                ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def joint_candidate_depth_snapshot(training_path, parent):
    name = "score_entry_binance_candle_joint_candidate_depth_replay.json"
    source = f"results/{name}"
    try:
        report = read_json(training_path.with_name(name))
        reg = read_json(training_path.with_name("score_entry_binance_candle_cross_section_funded_outcome_paper_registration.json"))
        prior = {"additional_holdout_sha256": "score_entry_binance_candle_expanded_training_holdout.json",
                 "range_positioning_confirmation_sha256": "score_entry_binance_candle_range_positioning_confirmation.json"}
        settings = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        plan = report["plan"]
        if (report["observer_revision"] != reg["revision"] or report["sources"]["registered_outcome_sha256"] != reg["replay_sha256"]
                or any(sha256(training_path.with_name(filename).read_bytes()).hexdigest() != report["sources"][key] for key, filename in prior.items())
                or any(report[key] != parent[key] for key in settings)
                or sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        result = {"source": source, "status": report["status"], "reserved_clocks": len(plan["clocks"]),
                  "funding_coverage": {key: report.get("funding_coverage", {})[key] for key in ("required_contract_clocks", "reused_exact", "missing_exact")
                                       if key in report.get("funding_coverage", {})}}
        if report["status"] != "historical_validation":
            return result
        proof = report["evidence"]
        adaptive = proof["adaptive_six_hours"]
        if (result["funding_coverage"]["missing_exact"] or proof["incomplete_clocks"]
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or not proof["latest_prior_settlement_kst"] < proof["frozen_at_kst"] == reg["fit_before_kst"]
                or any(row["sealed_review_at_kst"] >= row["signal_at"] or row["probability"] < row["cut"] for row in adaptive["actions"])
                or len(adaptive["actions"]) != adaptive["positions"]["paid"]["n"]):
            return {"source": source, "status": "source_mismatch"}
        comparisons = {cohort: {method: {"same_clock_switches": model["same_clock_switches"],
                       "at_cut": {cut: {**{key: groups["all"][key] for key in ("fixed", "trial", "added_price_hits", "net_delta_pct_points")},
                                         "passed_contexts": [key for key, row in groups.items() if row["passes"]]}
                                  for cut, groups in model["same_count"].items()}} for method, model in methods.items()}
                       for cohort, methods in proof["comparisons"].items()}
        return {**result, "comparisons": comparisons, "adaptive_six_hours": {**adaptive["positions"],
                "opportunity_clocks": adaptive["opportunity_clocks"],
                "confirmed_rules": sum(row["status"] == "confirmed" for row in adaptive["transitions"])}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def context_analog_snapshot(root, parent, parent_digest):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_context_analog_replay.json"
    source = path.relative_to(root).as_posix()
    stem = "score_entry_binance_candle_cross_section"
    input_files = {"cross_section_2025_exact_sha256": f"{stem}_2025_exact.json", "extreme_2026_sha256": f"{stem}_extreme_2026.json",
                   "funded_calibration_sha256": f"{stem}_funded_calibration.json", "extension_sha256": "score_entry_binance_candle_regime_specialist_holdout.json"}
    try:
        report = read_json(path)
        policy = report["raw_6h_policy"]
        forecasts, decisions = report["forecasts"], policy["decisions"]
        expected = {**parent["sources"], "cross_section_sha256": parent_digest,
                    **{key: sha256((directory / name).read_bytes()).hexdigest() for key, name in input_files.items()}}
        if (report["status"] != "historical_validation" or any(report["sources"][key] != digest for key, digest in expected.items())
                or any(report[key] != parent[key] for key in ("hold_minutes", "entry_delay_minutes", "fee_per_side", "slippage_per_side", "score_floor"))
                or sha256(json.dumps(forecasts, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["forecasts_sha256"]
                or sha256(json.dumps(decisions, sort_keys=True, allow_nan=False).encode()).hexdigest() != policy["decisions_sha256"]
                or any(not row["locked_at_kst"] < row["signal_at"] or (row["last_training_paid_kst"] is not None
                       and not row["last_training_paid_kst"] < row["locked_at_kst"]) for row in decisions)):
            return {"source": source, "status": "source_mismatch"}
        methods = {}
        for method, cohorts in report["by_method"].items():
            methods[method] = {}
            for cohort, sides in cohorts.items():
                methods[method][cohort] = {side: {"at_55": states["all"]["at_55"]["funded"],
                    "passed_regimes": [state for state, row in states.items() if state != "all" and row["passes"]]}
                    for side, states in sides.items()}
        policy_results = {cohort: {side: {"funded": states["all"]["adaptive_6h"]["funded"],
            "passed_regimes": [state for state, row in states.items() if state != "all" and row["passes"]]}
            for side, states in sides.items()} for cohort, sides in policy["by_calendar"].items()}
        return {"source": source, "status": report["status"], "closed_nominees_by_calendar": report["closed_nominees_by_calendar"],
                "diagnosis_on_raw_down_short_57_5": report["diagnosis_on_raw_down_short_57_5"], "methods": methods,
                "raw_6h_policy": {"opportunities": len(decisions), "admitted": sum(row["admitted"] for row in decisions),
                                  "lookback_months": policy["review_lookback_months"], "by_calendar": policy_results}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def contract_transfer_snapshot(root, parent, analog):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_contract_transfer.json"
    source = path.relative_to(root).as_posix()
    if analog.get("status") != "historical_validation":
        return {"source": source, "status": "parent_unavailable"}
    try:
        report = read_json(path)
        baseline = read_json(root / analog["source"])
        digests = {"forecasts": "forecasts_sha256", "fit_boundaries": "fit_boundaries_sha256", "sealed_listing_dates": "listing_dates_sha256"}
        if (report["status"] != "historical_validation" or any(report["sources"][key] != value for key, value in baseline["sources"].items())
                or any(report[key] != parent[key] for key in ("hold_minutes", "entry_delay_minutes", "fee_per_side", "slippage_per_side", "score_floor"))
                or any(sha256(json.dumps(report[key], sort_keys=True, allow_nan=False).encode()).hexdigest() != report[digest]
                       for key, digest in digests.items())
                or any(not row["latest_training_paid_kst"] < row["sealed_at_kst"] <= row["issue_month_kst"] for row in report["fit_boundaries"])):
            return {"source": source, "status": "source_mismatch"}
        folds = report["contract_folds"]
        contracts = {row["contract"]: int(sha256(row["contract"].encode()).hexdigest()[:8], 16) % folds
                     for row in next(iter(report["forecasts"].values()))}
        if any(row["withheld_fold"] != contracts[row["contract"]] for rows in report["forecasts"].values() for row in rows):
            return {"source": source, "status": "source_mismatch"}
        fields = ("observed", "unique_contracts", "top_three_position_count", "by_listing_age",
                  "omitting_any_one_contract_worst_win_pct", "omitting_any_one_contract_worst_net_pct_points")
        raw = report["raw_57_5_down_short"]
        samples = {label: {key: data[key] for key in fields} for label, data in raw["separate_calendars"].items()}
        methods = {}
        for method, calendars in report["by_method"].items():
            methods[method] = {}
            for label, evidence in calendars.items():
                methods[method][label] = {"price_and_win_error": evidence["probability_error_all"],
                    "by_listing_scope": {scope: {side: {"funded_at_55": rows["all"]["at_55"]["funded"],
                        "passed_regimes": [state for state, data in rows.items() if state != "all" and data["passes"]]}
                        for side, rows in evidence[scope].items()} for scope in ("all_known_onboard_dates", "listed_after_raw_model_training")}}
        return {"source": source, "status": report["status"], "held_out_contract_folds": folds,
                "raw_57_5_down_short": {"separate_calendars": samples, "same_contract_counts": raw["same_contract_counts"]}, "methods": methods}
    except (OSError, KeyError, TypeError, ValueError, AttributeError, ZeroDivisionError):
        return {"source": source, "status": "not_available"}


def prefill_direction_snapshot(root, parent, analog):
    path = root / "results/score_entry_binance_candle_prefill_direction_replay.json"
    source = path.relative_to(root).as_posix()
    if analog.get("status") != "historical_validation":
        return {"source": source, "status": "parent_unavailable"}
    try:
        report = read_json(path)
        earlier = read_json(root / analog["source"])
        proof = report["proof"]
        if (report["status"] != "historical_validation" or report["sources"] != earlier["sources"]
                or any(report[key] != parent[key] for key in ("hold_minutes", "entry_delay_minutes", "fee_per_side", "slippage_per_side", "score_floor"))
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["proof_sha256"]
                or any(not row["latest_monthly_paid_kst"] < row["issue_month_kst"] for row in proof["fit_audit"])):
            return {"source": source, "status": "source_mismatch"}
        observations = {(row["signal_at"], row["contract"]): datetime.fromisoformat(row["prefill_complete_at"])
                        for row in proof["observations"]}
        for rows in proof["forecasts"].values():
            for row in rows:
                signal = datetime.fromisoformat(row["signal_at"])
                fill = datetime.fromisoformat(row["timestamp"])
                last_close = observations[(row["signal_at"], row["contract"])]
                up, down = row["prefill_price_up"], row["prefill_price_down"]
                side = "LONG" if up >= down else "SHORT"
                if (last_close != signal + timedelta(minutes=4) or fill - last_close != timedelta(minutes=1)
                        or row["verdict"] != side or abs(row["signed_strength"] - (up - down)) > 1e-10
                        or row["probability"] > max(up, down) + 1e-10):
                    return {"source": source, "status": "source_mismatch"}
        fields = ("same_instrument_signals", "changed_direction", "more_correct_directions", "net_delta_pct_points", "losses_avoided")
        methods = {}
        for method, cohorts in report["results"].items():
            methods[method] = {}
            for cohort, row in cohorts.items():
                methods[method][cohort] = {side: {"paired": {key: row["same_contract_4h"][side]["all"][key] for key in fields},
                    "funded_at_55": scopes["all"]["at_55"]["funded"],
                    "passed_regimes": [state for state, detail in scopes.items() if state != "all" and detail["passes"]]}
                    for side, scopes in row["trade_policy"].items()}
        isolated = {method: {cohort: {key: row["overall"][key] for key in fields} for cohort, row in scopes.items()}
                    for method, scopes in report["same_contract_with_and_without_prefill"].items()}
        return {"source": source, "status": report["status"], "minute_coverage": report["minute_coverage"], "methods": methods,
                "with_vs_without_prefill_on_same_contracts": isolated}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def horizon_direction_snapshot(root, parent, analog):
    path = root / "results/score_entry_binance_candle_horizon_direction_replay.json"
    source = path.relative_to(root).as_posix()
    if analog.get("status") != "historical_validation":
        return {"source": source, "status": "parent_unavailable"}
    try:
        report = read_json(path)
        earlier = read_json(root / analog["source"])
        registration = read_json(root / "results/score_entry_binance_candle_cross_section_paper_registration.json")
        proof = report["proof"]
        if (report["status"] != "historical_validation" or report["sources"] != earlier["sources"]
                or any(report[key] != parent[key] for key in ("hold_minutes", "entry_delay_minutes", "fee_per_side", "slippage_per_side", "score_floor"))
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["proof_sha256"]
                or proof["training"]["parent_revision"] != registration["revision"]
                or proof["training"]["reproduced_original_4h_nominees"] != len(proof["shorter_horizon_scores"])
                or not proof["training"]["latest_2024_training_exit_kst"] < proof["calibration"]["latest_training_paid_kst"] < proof["calibration"]["first_held_signal_kst"]):
            return {"source": source, "status": "source_mismatch"}
        available = {(row["signal_at"], row["contract"]) for row in proof["shorter_horizon_scores"]}
        for rows in proof["funded_4h_forecasts"].values():
            for row in rows:
                up, down = row["prefill_price_up"], row["prefill_price_down"]
                if ((row["signal_at"], row["contract"]) not in available or row["verdict"] != ("LONG" if up >= down else "SHORT")
                        or abs(row["signed_strength"] - (up - down)) > 1e-10 or row["probability"] > max(up, down) + 1e-10):
                    return {"source": source, "status": "source_mismatch"}
        models = {method: {cohort: {side: {"funded_at_55": rows["all"]["at_55"]["funded"],
                    "passed_regimes": [state for state, cell in rows.items() if state != "all" and cell["passes"]]}
                for side, rows in scope["trade_policy"].items()} for cohort, scope in calendars.items()}
                  for method, calendars in report["model_at_55"].items()}
        paired_fields = ("same_instrument_signals", "changed_direction", "more_correct_directions", "net_delta_pct_points", "losses_avoided")
        deltas = {method: {cohort: {key: row[key] for key in paired_fields} for cohort, row in calendars.items()}
                  for method, calendars in report["same_contract_gain_vs_4h_only"].items()}
        locked = proof["rules_selected_from_2025"]
        holdout = {}
        for cohort, sides in report["hard_rule_outcomes"].items():
            if cohort == "exact_2025":
                continue
            holdout[cohort] = {key: sides[side][state][rule] for key, rule in locked.items() for side, state in (key.split("/"),)}
        return {"source": source, "status": report["status"], "one_two_hour_price_validation": report["one_two_hour_price_validation"],
                "rules_selected_from_2025": locked, "locked_rule_holdouts": holdout, "model_at_55": models, "same_contract_gain_vs_4h_only": deltas,
                "same_contract_flip_robustness": report["same_contract_flip_robustness"]}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def btc_factor_snapshot(root, parent, analog):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_btc_factor_replay.json"
    source = path.relative_to(root).as_posix()
    if analog.get("status") != "historical_validation":
        return {"source": source, "status": "parent_unavailable"}
    try:
        report = read_json(path)
        earlier = read_json(root / analog["source"])
        registration = read_json(directory / "score_entry_binance_candle_cross_section_paper_registration.json")
        proof = report["proof"]
        fit = proof["training"]
        if (report["status"] != "historical_validation" or report["sources"] != earlier["sources"]
                or any(report[key] != parent[key] for key in ("hold_minutes", "entry_delay_minutes", "fee_per_side", "slippage_per_side", "score_floor"))
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["proof_sha256"]
                or fit["parent_revision"] != registration["revision"]
                or not fit["fit_last_completed_kst"] < fit["error_first_signal_kst"] <= fit["error_last_completed_kst"] < "2025-01-01T00:00:00"
                or not fit["calibration_paid_end_kst"] < "2026-01-01T00:00:00"):
            return {"source": source, "status": "source_mismatch"}
        available = {(row["signal_at"], row["contract"]) for row in proof["unadjusted_predictions"]}
        for forecasts in proof["funded_4h_forecasts"].values():
            for row in forecasts:
                up, down = row["prefill_price_up"], row["prefill_price_down"]
                if ((row["signal_at"], row["contract"]) not in available or row["verdict"] != ("LONG" if up >= down else "SHORT")
                        or abs(row["signed_strength"] - (up - down)) > 1e-10 or row["probability"] > max(up, down) + 1e-10):
                    return {"source": source, "status": "source_mismatch"}
        models = {method: {cohort: {side: {"funded_at_55": rows["all"]["at_55"]["funded"],
                    "passed_regimes": [state for state, cell in rows.items() if state != "all" and cell["passes"]]}
                for side, rows in scope["trade_policy"].items()} for cohort, scope in calendars.items()}
                  for method, calendars in report["model_at_55"].items()}
        fields = ("same_instrument_signals", "changed_direction", "more_correct_directions", "net_delta_pct_points", "losses_avoided",
                  "without_largest_improvement_pct_points", "older_known_beta")
        paired = {cohort: {key: row[key] for key in fields} for cohort, row in report["same_contract_split_vs_direct"].items()}
        count_fields = ("positions_per_arm", "status", "net_delta_pct_points", "losses_avoided", "unmatched_trial", "unmatched_fixed")
        counts = {cohort: {side: {key: row[key] for key in count_fields if key in row} for side, row in sides.items()}
                  for cohort, sides in report["same_55_entry_counts_split_vs_direct"].items()}
        return {"source": source, "status": report["status"], "training_windows": fit["fit_windows"], "error_windows": fit["error_windows"],
                "btc_exact_price_direction": report["btc_exact_price_direction"], "model_at_55": models,
                "same_contract_split_vs_direct": paired, "same_55_entry_counts_split_vs_direct": counts}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def post_funding_cost_clearance_snapshot(directory, parent):
    name = "score_entry_binance_candle_post_funding_cost_clearance.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        initial = report["initial_plan"]
        fields = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        refs = {"original_events_sha256": "score_entry_binance_candle_post_funding_event.json",
                "post_funding_confirmation_sha256": "score_entry_binance_candle_post_funding_confirmation.json"}
        if (any(sha256((directory / filename).read_bytes()).hexdigest() != report["sources"][key] for key, filename in refs.items())
                or any(report[key] != parent[key] for key in fields)
                or sha256(json.dumps(initial, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["initial_seal_sha256"]
                or any(row["complete_at"] >= initial["frozen_at_kst"] for row in initial["development"])):
            return {"source": source, "status": "source_mismatch"}
        summary = {"source": source, "status": report["status"], "development_clocks": len(initial["development"]),
                   "reserved_clocks": len(initial["test_baseline"])}
        if report["status"] != "historical_validation":
            return summary
        proof, seal = report["evidence"], report["test_plan"]
        adaptive = proof["adaptive_six_hours"]
        if (report["development_coverage"]["missing_exact"] or report["funding_coverage"]["missing_exact"]
                or report["development_coverage"]["required_contract_clocks"] != summary["development_clocks"]
                or report["funding_coverage"]["required_contract_clocks"] != summary["reserved_clocks"]
                or sha256(json.dumps(seal, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["test_seal_sha256"]
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or len(seal) != summary["reserved_clocks"]
                or any(any(row[key] != earlier[key] for key in ("signal_at", "contract", "verdict", "signed_strength", "prefill_price_up", "prefill_price_down"))
                       or (row["most_recent_rate_kst"] is not None and row["most_recent_rate_kst"] >= row["signal_at"])
                       for row, earlier in zip(seal, initial["test_baseline"], strict=True))
                or any(row["sealed_review_at_kst"] >= row["signal_at"] or row["probability"] < row["cut"] or row["verdict"] != row["fixed_side"]
                       for row in adaptive["actions"]) or len(adaptive["actions"]) != adaptive["positions"]["paid"]["n"]):
            return {"source": source, "status": "source_mismatch"}
        matches = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")
        comparisons = {cohort: {method: {"baseline_brier": result["baseline_brier"], "trial_brier": result["trial_brier"],
                       "at_cut": {cut: {"fixed": row["fixed"]["funded"], "trial": row["trial"]["funded"],
                                        "trial_without_best_trade": row["trial"]["without_best_trade"]["funded"],
                                        "equal_count": {key: row["equal_count"][key] for key in matches}}
                                  for cut, row in result["at_cut"].items()}} for method, result in tested.items()}
                       for cohort, tested in proof["independent"].items()}
        return {**summary, "comparisons": comparisons, "adaptive_six_hours": {**adaptive["positions"],
                "opportunity_clocks": adaptive["opportunity_clocks"],
                "confirmed_rules": sum(row["status"] == "confirmed" for row in adaptive["transitions"])}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def post_funding_alternatives_snapshot(directory, parent):
    name = "score_entry_binance_candle_post_funding_alternatives.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        plan = report["plan"]
        fields = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        refs = {"original_post_funding_sha256": "score_entry_binance_candle_post_funding_event.json",
                "confirmation_sha256": "score_entry_binance_candle_post_funding_confirmation.json",
                "cost_clearance_sha256": "score_entry_binance_candle_post_funding_cost_clearance.json"}
        if (any(sha256((directory / filename).read_bytes()).hexdigest() != report["sources"][key] for key, filename in refs.items())
                or any(report[key] != parent[key] for key in fields)
                or sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]
                or plan["latest_earlier_settlement_kst"] >= "2026-01-01T00:00:00" or plan["admission_cut"] != .45):
            return {"source": source, "status": "source_mismatch"}
        original = plan["choices"]["original_contract"]
        sides = [(row["signal_at"], row["verdict"]) for row in original]
        if any([(row["signal_at"], row["verdict"]) for row in arm] != sides
               or any(row["probability"] < plan["admission_cut"] or (row["signed_strength"] >= 0.) != (row["verdict"] == "LONG") for row in arm)
               for arm in plan["choices"].values()):
            return {"source": source, "status": "source_mismatch"}
        summary = {"source": source, "status": report["status"], "original_score_reproduced": plan["original_score_reproduced"],
                   "same_clock_trades": len(original), "earlier_exact_contracts": plan["earlier_exact_contracts"]}
        if report["status"] != "historical_validation":
            return summary
        proof, coverage = report["evidence"], report["funding_coverage"]
        adaptive = proof["adaptive_six_hours"]
        if (proof["incomplete_clocks"] or coverage["missing_exact"]
                or coverage["required_contract_clocks"] != len({(row["signal_at"], row["contract"]) for arm in plan["choices"].values() for row in arm})
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or any(row["sealed_review_at_kst"] >= row["signal_at"] or row["probability"] < row["cut"]
                       or row["verdict"] != row["fixed_side"] or row["cut"] != plan["admission_cut"] for row in adaptive["actions"])
                or len(adaptive["actions"]) != adaptive["positions"]["paid"]["n"]):
            return {"source": source, "status": "source_mismatch"}
        def summarize(variants):
            fields = ("switched", "fixed_price_hits", "trial_price_hits", "on_switched_clocks", "net_losses_at_least_8_pct",
                      "largest_contract", "top_five_contract_share_pct", "leave_contract_out_still_55_and_profit")
            return {method: {**{key: tested[key] for key in fields if key in tested},
                    "same_clock": {key: tested["matched"][key] for key in ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")}}
                    for method, tested in variants.items()}

        return {**summary, "comparisons": {cohort: summarize(variants) for cohort, variants in proof["independent"].items()},
                "all_clocks": summarize(proof.get("all_clocks", {})),
                "by_regime_side": {context: summarize(variants) for context, variants in proof.get("by_regime_side", {}).items()},
                "adaptive_six_hours": {"paid": adaptive["positions"]["paid"],
                "opportunity_clocks": adaptive["opportunity_clocks"],
                "confirmed_rules": sum(row["status"] == "confirmed" for row in adaptive["transitions"])}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def post_funding_event_snapshot(directory, parent, *, confirmation=False):
    original = directory / "score_entry_binance_candle_post_funding_event.json"
    path = original.with_stem("score_entry_binance_candle_post_funding_confirmation") if confirmation else original
    source = f"results/{path.name}"
    try:
        report = read_json(path)
        plan = report["plan"]
        prior = directory / "score_entry_binance_candle_joint_candidate_depth_replay.json"
        fields = ("revision", "expanded_revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["sources"]["candidate_depth_sha256"] != sha256(prior.read_bytes()).hexdigest()
                or any(report[key] != parent[key] for key in fields)
                or sha256(json.dumps(plan, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]
                or any(not plan["latest_training_exit_kst"] < row["signal_at"] or row["paid_at"] >= row["signal_at"]
                       or (row["signed_strength"] >= 0.) != (row["verdict"] == "LONG") for row in plan["candidates"])):
            return {"source": source, "status": "source_mismatch"}
        if confirmation:
            baseline_material = original.read_bytes()
            baseline_plan = json.loads(baseline_material)["plan"]
            if (report["sources"]["original_events_sha256"] != sha256(baseline_material).hexdigest()
                    or plan["reproduced_original_scores"] != len(baseline_plan["candidates"])
                    or any(plan[key] != baseline_plan[key] for key in ("training_proxy_clocks", "latest_training_exit_kst"))
                    or plan["rule"]["minimum_score"] != .45):
                return {"source": source, "status": "source_mismatch"}
        summary = {"source": source, "status": report["status"], "training_proxy_clocks": plan["training_proxy_clocks"],
                   "reserved_clocks": len(plan["candidates"])}
        if report["status"] != "historical_validation":
            return summary
        proof, coverage = report["evidence"], report["funding_coverage"]
        adaptive = proof["adaptive_six_hours"]
        if (coverage["missing_exact"] or coverage["required_contract_clocks"] != summary["reserved_clocks"]
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or any(row["sealed_review_at_kst"] >= row["signal_at"] or row["probability"] < row["cut"] for row in adaptive["actions"])
                or any(row["latest_prior_settlement_kst"] is not None and row["latest_prior_settlement_kst"] >= row["review_at_kst"]
                       for row in adaptive["transitions"])
                or len(adaptive["actions"]) != adaptive["positions"]["paid"]["n"]):
            return {"source": source, "status": "source_mismatch"}
        matches = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")

        def score_summary(model):
            return {**{key: model[key] for key in ("price_hits", "funded", "without_best_trade", "correct_direction_net_losses") if key in model},
                    "months_that_remove_55_and_profit": [month for month, result in model.get("omit_each_month", {}).items()
                                                        if not result["funded"]["meets_55_and_positive_net_in_this_sample"]]}

        if confirmation:
            if proof["adaptive_score_cut"] != plan["rule"]["minimum_score"] or any(row["cut"] != proof["adaptive_score_cut"] for row in adaptive["actions"]):
                return {"source": source, "status": "source_mismatch"}

            def summarize(tested):
                return {"all_scored": tested["all_scored"], "fixed_cut": score_summary(tested["fixed_cut"]), "checks": tested["checks"],
                        "passes": tested["passes"], "on_same_contracts_and_clocks": {name: {key: row[key] for key in matches}
                                                                                    for name, row in tested["on_same_contracts_and_clocks"].items()}}

            comparisons = {cohort: {"all": summarize(tested["all"]), "regime_side": {key: summarize(row) for key, row in tested["regime_side"].items()}}
                           for cohort, tested in proof["independent"].items()}
            summary["rule"] = plan["rule"]
        else:
            comparisons = {cohort: {"by_arm": tested["by_arm"], "by_regime": tested["by_regime"],
                                "at_cut": {cut: {"model": score_summary(arms["model"]),
                                                 "by_regime_and_side": {key: score_summary(row) for key, row in arms.get("by_regime_and_side", {}).items()},
                                                 "matched": {name: {key: result[key] for key in matches}
                                                 for name, result in arms["matched"].items()}} for cut, arms in tested["at_cut"].items()}}
                           for cohort, tested in proof["independent"].items()}
            summary["confirmation"] = post_funding_event_snapshot(directory, parent, confirmation=True)
            summary["cost_clearance"] = post_funding_cost_clearance_snapshot(directory, parent)
            summary["alternatives"] = post_funding_alternatives_snapshot(directory, parent)
        return {**summary, "comparisons": comparisons, "adaptive_six_hours": {**adaptive["positions"],
                "opportunity_clocks": adaptive["opportunity_clocks"],
                "confirmed_rules": sum(row["status"] == "confirmed" for row in adaptive["transitions"])}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


VINTAGE_COST_REFERENCES = (
    "verification/binance_2022_signed_direction_replay_2026-12-16.json", "verification/binance_december_2023_four_hour_replay.json",
    "score_entry_binance_candle_funded_regime_payoff_2024.json", "score_entry_binance_candle_funded_directional_calibration.json",
    "score_entry_binance_candle_funded_extreme_direction_pair_training.json",
)


def vintage_rank_transfer_snapshot(directory, parent):
    name = "score_entry_binance_candle_vintage_rank_transfer.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        proof = report["evidence"]
        fields = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["status"] != "historical_validation" or any(report[key] != parent[key] for key in fields)
                or report["sources"] != {ref: sha256((directory / ref).read_bytes()).hexdigest() for ref in VINTAGE_COST_REFERENCES}
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or any(not row["latest_earlier_settlement_kst"] < row["fit_before_kst"] == f"{year}-01-01T00:00:00"
                       for year, row in proof["annual_walk"].items())):
            return {"source": source, "status": "source_mismatch"}
        annual = {year: {"training_labels": row["training_labels"], "test_labels": row["test_labels"],
                         "score_ranks_available": row["score_ranks_available"],
                         "frozen_rules": {method: {cell: rule for cell, rule in rules.items() if rule is not None}
                                          for method, rules in row["frozen_rules"].items()},
                         "outcomes": {method: {"portfolio": tested["portfolio"],
                                                "same_count": {key: tested["same_count"][key] for key in ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")},
                                                "qualified_contexts": [cell for cell, result in tested["by_context"].items() if result["qualifies"]]}
                                      for method, tested in row["outcomes"].items()}}
                  for year, row in proof["annual_walk"].items()}
        return {"source": source, "status": report["status"], "coverage": proof["coverage"], "annual_walk": annual,
                "contexts_qualifying_in_both_2025_and_2026": proof["contexts_qualifying_in_both_2025_and_2026"]}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def cost_headroom_snapshot(directory, parent):
    name = "score_entry_binance_candle_cost_headroom.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        proof = report["evidence"]
        fit, adaptive = proof["training"], proof["adaptive_six_hours"]
        fields = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if (report["status"] != "historical_validation" or report["floor"] != parent["score_floor"]
                or any(report[key] != parent[key] for key in fields)
                or report["sources"] != {ref: sha256((directory / ref).read_bytes()).hexdigest() for ref in VINTAGE_COST_REFERENCES}
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or not fit["latest_receipt_kst"] < fit["fit_before_kst"]
                or any(fold["latest_receipt_kst"] >= fold["fit_before_kst"] for fold in fit["past_folds"])
                or len(adaptive["actions"]) != adaptive["positions"]["paid"]["n"]
                or any(action["sealed_review_at_kst"] >= action["signal_at"] or action["probability"] < action["cut"]
                       for action in adaptive["actions"])):
            return {"source": source, "status": "source_mismatch"}
        matched = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "fixed_price_hits", "trial_price_hits", "passes")
        summary = {calendar: {name: {"at_55": row["at_55"], "same_count_at_55": {
            key: row["same_count_at_55"][key] for key in matched}} for name, row in groups["all"].items()}
                   for calendar, groups in proof["independent"].items()}
        return {"source": source, "status": report["status"], "training": fit, "coverage": proof["coverage"],
                "minimum_price_margin_pct": report["minimum_price_margin_pct"], "independent": summary,
                "historical_cost_stages": {stream: contexts["all"] for stream, contexts in proof["historical_cost_stages"].items()},
                "passes_both_2026_calendars": proof["passes_both_2026_calendars"], "adaptive_six_hours": {
                    **adaptive["positions"], "opportunity_clocks": adaptive["opportunity_clocks"],
                    "confirmed_rules": sum(row["status"] == "confirmed" for row in adaptive["transitions"])}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


DIRECTION_TRAINING_REFERENCES = ("cross_section_2025_exact", "cross_section_funded_calibration", "admission_walk",
                                 "cross_section_pair_rank", "followthrough_extension")


def direction_confidence_snapshot(directory, parent):
    name = "score_entry_binance_candle_direction_confidence.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        proof = report["evidence"]
        fields = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        filenames = tuple(f"score_entry_binance_candle_{ref}.json" for ref in DIRECTION_TRAINING_REFERENCES)
        if (report["status"] != "historical_validation" or any(report[key] != parent[key] for key in fields)
                or report["sources"] != {ref: sha256((directory / ref).read_bytes()).hexdigest() for ref in filenames}
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or not proof["training"]["latest_receipt_kst"] < proof["training"]["calendar_cutoff_kst"]):
            return {"source": source, "status": "source_mismatch"}
        measures = ("nominees", "actual_direction_hits", "changed_directions_vs_registered", "price_brier_nonflat",
                    "admitted_at_55", "price_hits_at_55", "same_registered_entries")
        matched = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")
        summary = {cohort: {name: {**{key: row[key] for key in measures}, "matched_at_55": {
                       key: row["matched_at_55_vs_fixed_slope"][key] for key in matched}} for name, row in variants.items()}
                   for cohort, variants in proof["independent"].items() if "/original_" not in cohort}
        return {"source": source, "status": report["status"], "training": proof["training"],
                "fitted_log_odds_slopes": proof["fitted_log_odds_slopes"], "independent": summary}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def direction_model_weights_snapshot(directory, parent):
    name = "score_entry_binance_candle_direction_model_weights.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        proof = report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                 "hold_minutes", "score_floor")
        refs = (*DIRECTION_TRAINING_REFERENCES, "trend_followthrough_replay")
        filenames = tuple(f"score_entry_binance_candle_{ref}.json" for ref in refs)
        adaptive, independent = proof["adaptive_six_hours"], proof["independent_weight_chronology"]
        chronology = [*independent, *proof["operating_weight_chronology"]]
        earlier = "latest_prior_receipt_kst"
        if (report["status"] != "historical_validation" or any(report[key] != parent[key] for key in terms)
                or report["sources"] != {ref: sha256((directory / ref).read_bytes()).hexdigest() for ref in filenames}
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or proof["latest_cost_fit_receipt_kst"] >= "2026-01-01T00:00:00"
                or not independent or any(row["evaluation_calendar"] in row["earlier_calendars"] for row in independent)
                or any(row["review_at_kst"] >= row["first_signal_at_kst"]
                       or (row[earlier] is not None and row[earlier] >= row["review_at_kst"]) for row in chronology)
                or len(adaptive["actions"]) != adaptive["positions"]["paid"]["n"]
                or any(row["sealed_review_at_kst"] >= row["signal_at"] or row["probability"] < row["cut"]
                       for row in adaptive["actions"])):
            return {"source": source, "status": "source_mismatch"}
        measures = ("nominees", "actual_direction_hits", "price_brier_nonflat", "admitted_at_55", "same_registered_entries")
        matching = "matched_at_55_vs_raw_common_cost"
        comparison = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "price_hit_difference", "passes")
        outcomes = {scope: {arm: {**{key: row[key] for key in measures},
                                  matching: {key: row[matching][key] for key in comparison}} for arm, row in variants.items()}
                    for scope, variants in proof["independent"].items()}
        return {"source": source, "status": report["status"], "compared_clocks": proof["compared_clocks"],
                "earlier_cost_fit_n": proof["earlier_cost_fit_n"], "independent": outcomes,
                "mean_independent_weights_by_regime": proof["mean_independent_weights_by_regime"],
                "regimes_passing_across_calendars": proof["regimes_passing_across_calendars"],
                "adaptive_six_hours": {**adaptive["positions"], "opportunity_clocks": adaptive["opportunity_clocks"],
                                       "confirmed_rules": sum(row["status"] == "confirmed" for row in adaptive["transitions"])}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def cross_section_fresh_holds_snapshot(directory, parent):
    name = "score_entry_binance_candle_cross_section_fresh_holds.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "settled":
            return {"source": source, "status": report["status"]}
        plan, proof, coverage = (report[key] for key in ("plan", "evidence", "funding_coverage"))
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                 "hold_minutes", "score_floor")
        refs = (*DIRECTION_TRAINING_REFERENCES, "trend_followthrough_replay")
        files = [f"score_entry_binance_candle_{ref}.json" for ref in refs] + list(VINTAGE_COST_REFERENCES)
        digests = {ref: sha256((directory / ref).read_bytes()).hexdigest() for ref in files}
        pack = "binance_cross_section_paper.joblib"
        digests[pack] = sha256((directory / ".cache" / pack).read_bytes()).hexdigest()
        clocks = plan["clocks"]
        receipts = {(row["signal_at"], row["contract"]) for row in report["new_exact_receipts"]}
        needed = set()
        for key in ("raw_score", "cost_score"):
            picked = {}
            for row in sorted(plan["forecasts"], key=lambda row: (-row[key], row["signal_at"], row["contract"])):
                if row[key] >= parent["score_floor"]:
                    picked.setdefault(row["signal_at"], row["contract"])
            needed.update(picked.items())
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (any(report[key] != parent[key] for key in terms) or report["sources"] != digests
                or digest(plan) != report["seal_sha256"] or digest(proof) != report["evidence_sha256"]
                or coverage["missing_exact"] or not clocks or len(clocks) != proof["reserved_signal_clocks"]
                or len(receipts) != len(report["new_exact_receipts"]) or coverage["required_contract_clocks"] != len(needed)
                or receipts != needed or any(previous["complete_at"] > later["timestamp"] for previous, later in zip(clocks, clocks[1:]))):
            return {"source": source, "status": "source_mismatch"}

        def brief(row):
            return {**{key: row[key] for key in ("paid", "physical_hits", "passes_deletion_checks", "distinct_contracts", "without_best")},
                    "worst_net_without_one_month": min((x["sum_net_pct"] for x in row["omit_months"].values()), default=None),
                    "worst_net_without_one_contract": min((x["sum_net_pct"] for x in row["omit_contracts"].values()), default=None)}

        return {"source": source, "status": "historical_validation", "scope": report["scope"],
                "reserved_by_regime": proof["reserved_by_regime"], "funding_coverage": coverage,
                "prior_books_at_55": {name: {regime: brief(row) for regime, row in regimes.items()}
                                      for name, regimes in proof["prior_books_at_55"].items()},
                "fresh_holds": {arm: {scope: {**{span: brief(periods[span]) for span in ("all", "first_half", "second_half")},
                                              "passes_both_halves": periods["passes_both_halves"]}
                                      for scope, periods in estimates.items()} for arm, estimates in proof["fresh_holds"].items()},
                "matched_counts_by_regime": {regime: {key: row[key] for key in
                    ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")}
                    for regime, row in proof["matched_counts_by_regime"].items()}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def cross_section_long_coverage_snapshot(directory, parent):
    name = "score_entry_binance_candle_cross_section_long_coverage.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        plan, proof = report["plan"], report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                 "hold_minutes", "score_floor")
        refs = (*DIRECTION_TRAINING_REFERENCES, "cross_section_fresh_holds")
        names = tuple(f"score_entry_binance_candle_{ref}.json" for ref in refs)
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        label = lambda row: (row["signal_at"], row["contract"])
        if (any(report[key] != parent[key] for key in terms)
                or report["sources"] != {ref: sha256((directory / ref).read_bytes()).hexdigest() for ref in names}
                or digest(plan) != report["seal_sha256"] or digest(proof) != report["evidence_sha256"]
                or digest(report["forecasts"]) != report["forecast_sha256"]
                or not all(row["complete_at"] < "2026-01-01T00:00:00" for row in plan["earlier"])
                or not all(row["signal_at"] >= "2026-01-01T00:00:00" for row in plan["held"])):
            return {"source": source, "status": "source_mismatch"}
        for scope in ("earlier", "held"):
            receipts = report[f"{scope}_exact_receipts"]
            needed = {label(row) for row in plan[scope]}
            if (report[f"{scope}_funding_coverage"]["missing_exact"] or len(receipts) != len(needed)
                    or {label(row) for row in receipts} != needed):
                return {"source": source, "status": "source_mismatch"}
        origin = {label(row): row["verdict"] for row in plan["held"]}
        for rows in report["forecasts"].values():
            if (len(rows) != len(origin) or any(row["forecast_origin"] != origin.get(label(row))
                    or row["verdict"] != ("LONG" if row["price_up_probability"] >= row["price_down_probability"] else "SHORT")
                    or not 0. <= row["probability"] <= max(row["price_up_probability"], row["price_down_probability"]) + 1.e-12
                    for row in rows)):
                return {"source": source, "status": "source_mismatch"}
        measures = ("clocks", "long_nominated", "price_up_probability_at_55", "long_score_at_55",
                    "physical_up_hits_among_longs", "physical_up_hits_losing_after_costs",
                    "funded_if_using_price_probability_alone_at_55", "below_55_diagnostic",
                    "clock_has_any_profitable_long_among_verified_nominees", "long_admissions_from_original_short")
        matched = ("fixed", "trial", "losses_avoided", "net_delta_pct_points", "passes")
        return {"source": source, "status": report["status"], "scope": report["scope"],
                "additional_fit_rows": proof["additional_fit_rows"],
                **{panel: {regime: {name: {**{key: row[key] for key in measures}, "funded_at_55": row["long_at_55"]["paid"],
                                          "same_clock_comparison": {key: row["same_clock_comparison"][key] for key in matched}}
                                    for name, row in arms.items()} for regime, arms in proof[panel].items()}
                   for panel in ("independent", "earlier_2026_comparison")}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def absolute_cut_walk_snapshot(directory, parent):
    name = "score_entry_binance_candle_absolute_cut_walk.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        proof = report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                 "hold_minutes", "score_floor")
        names = tuple(f"score_entry_binance_candle_{key}.json" for key in DIRECTION_TRAINING_REFERENCES)
        expected_sources = {ref: sha256((directory / ref).read_bytes()).hexdigest() for ref in names}
        if (report["status"] != "historical_validation" or report["cadence_hours"] != 6 or any(report[key] != parent[key] for key in terms)
                or report["sources"] != expected_sources
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        replay = {}
        for scope, modes in proof["replays"].items():
            excluded = None if scope == "chronological" else scope
            replay[scope] = {}
            for mode, result in modes.items():
                actions, transitions = result["actions"], result["transitions"]
                calendar_mismatch = excluded is not None and any(row["cohort"] != excluded for row in actions)
                if (result["excluded_feedback_calendar"] != excluded or calendar_mismatch
                        or len(actions) != result["scopes"]["all"]["adaptive"]["paid"]["n"]
                        or any(row["sealed_review_at"] >= row["signal_at"] or not row["selected_at"]
                               or row["selected_at"] > row["sealed_review_at"] or row["probability"] < row["active_cut"]
                               or row["active_cut"] not in report["candidate_cuts"] for row in actions)
                        or (mode == "await_independent_confirmation" and any(not row["confirmed_at"]
                            or not row["selected_at"] < row["confirmed_at"] <= row["sealed_review_at"] for row in actions))
                        or any(row["latest_available_receipt_kst"] and row["latest_available_receipt_kst"] >= row["review_at_kst"]
                               for history in transitions.values() for row in history)):
                    return {"source": source, "status": "source_mismatch"}
                states = {label: sorted({event["status"] for event in events}) for label, events in transitions.items()}
                measures = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")
                replay[scope][mode] = {"rule_states_seen": states, "rule_confirmations": {
                    label: [{key: event[key] for key in ("review_at_kst", "status", "cut", "confirmation")}
                            for event in events if "confirmation" in event]
                    for label, events in transitions.items() if any("confirmation" in event for event in events)}, "scopes": {
                    regime: {"fixed_55": row["fixed_55"], "adaptive": row["adaptive"],
                             "same_count_by_month_regime_side": {key: row["same_count_by_month_regime_side"][key] for key in measures}}
                    for regime, row in result["scopes"].items()}}
        parity = [row for cuts in proof["rank_matched_same_raw_cutoff"].values() for row in cuts.values() if row["positions_per_arm"]]
        return {"source": source, "status": report["status"], "scope": report["scope"], "candidate_cuts": report["candidate_cuts"],
                "prior_candidates": proof["prior_2025_candidates"], "independent_candidates": proof["independent_2026_candidates"],
                "rank_matched_nonempty_comparisons": len(parity),
                "rank_matched_exact_ties": sum(row["losses_avoided"] == 0 and abs(row["net_delta_pct_points"]) < 1.e-10 for row in parity),
                "replays": replay}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def conditional_tail_walk_snapshot(directory, parent):
    name = "score_entry_binance_candle_conditional_tail_walk.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        proof = report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                 "hold_minutes", "score_floor")
        refs = (*DIRECTION_TRAINING_REFERENCES, "absolute_cut_walk", "cross_section_fresh_holds")
        names = tuple(f"score_entry_binance_candle_{key}.json" for key in refs)
        timing, readback = proof["fit_timing"], proof["failed_cut_readback"]
        if (report["status"] != "historical_validation" or any(report[key] != parent[key] for key in terms)
                or report["sources"] != {ref: sha256((directory / ref).read_bytes()).hexdigest() for ref in names}
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or timing[-1]["fit_before_kst"] != "2026-01-01T00:00:00"
                or any(row["latest_receipt_kst"] >= row["fit_before_kst"] for row in timing)
                or any(not 0. <= cap <= 1. for mode in proof["thresholds_frozen_on_2025_walk"].values() for cap in mode.values())
                or any(len(rows) != readback["positions"] or any(not 0. <= row["adverse_risk"] <= 1. for row in rows)
                       for rows in readback["positions_and_risk"].values())):
            return {"source": source, "status": "source_mismatch"}
        measures = ("fixed", "trial", "large_losses_avoided", "losses_avoided", "net_delta_pct_points", "price_hits_difference",
                    "passes")

        def brief(values):
            return {model: {cut: {**{key: row[key] for key in (
                "risk_cap", "funded", "large_losses", "vetoed", "large_losses_vetoed", "passes")},
                                  **{match: {key: row[match][key] for key in measures}
                                     for match in ("same_count_raw", "same_count_volatility")}}
                            for cut, row in trials.items()} for model, trials in values.items()}

        jump = proof["absolute_adverse_move"]
        def jump_summary(regimes):
            return {cut: {**{key: row[key] for key in ("funded", "vetoed", "large_losses_vetoed", "passes")},
                          "same_count_raw": {key: row["same_count_raw"][key] for key in measures}}
                    for cut, row in regimes.items()}

        return {"source": source, "status": report["status"], "scope": report["scope"],
                "coverage": proof["coverage"], "funded_loss_pct": report["funded_loss_pct"],
                "independent": {scope: brief(rows) for scope, rows in proof["independent"].items()},
                "absolute_adverse_move": {"calibration_2025": jump_summary(jump["calibration_2025"]),
                    "trigger_case_diagnostic": jump_summary(jump["trigger_case_diagnostic"]),
                    "independent_excluding_trigger_cases": {scope: jump_summary(rows)
                        for scope, rows in jump["independent_excluding_trigger_cases"].items()}},
                "failed_cut_readback": {"positions": readback["positions"], "relative_gates": brief(readback["relative_gates"])}}
    except (OSError, IndexError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def cross_section_confirmed_exits_snapshot(directory, parent):
    name = "score_entry_binance_candle_cross_section_confirmed_exits.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        plan, proof = report["plan"], report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                 "hold_minutes", "score_floor")
        refs = (*DIRECTION_TRAINING_REFERENCES, "absolute_cut_walk", "cross_section_fresh_holds")
        files = tuple(f"score_entry_binance_candle_{key}.json" for key in refs)
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        position = lambda row: (row["signal_at"], row["contract"], row["verdict"])
        keys = {position(row) for row in plan["positions"]}
        controls = {position(row) for row in plan["control_positions"]}
        failed = {position(row) for row in plan["failed_cut_positions"]}
        if (any(report[key] != parent[key] for key in terms) or report["sources"] != {
                key: sha256((directory / key).read_bytes()).hexdigest() for key in files}
                or digest(plan) != report["seal_sha256"] or digest(proof) != report["evidence_sha256"]
                or report["funding_errors"] or proof["fixed_4h_verified_positions"] != len(plan["positions"])
                or len(keys) != len(plan["positions"]) or (controls | failed) != keys
                or len(controls) != proof["historical_2025_positions"] + proof["independent_2026_positions"]
                or any(policy not in report["recipes"] for policy in proof["learned_before_2026"].values())
                or any({position(row) for row in rows} != failed
                       or not all(1 <= row["exit_minute"] <= parent["hold_minutes"] for row in rows)
                       for rows in proof["failed_cut_exit_samples"].values())):
            return {"source": source, "status": "source_mismatch"}
        measures = ("positions", "verified_on_both_exits", "fixed_4h_target", "wins_created", "wins_lost",
                    "increment_vs_fixed_net_pct", "eight_pct_losses_avoided", "fifteen_pct_losses_avoided", "qualified", "earlier_exits")
        outcomes = {scope: {recipe: {**{key: row[key] for key in measures},
                                      "pessimistic_funded": row["pessimistic_funding"]["verified"]}
                            for recipe, row in methods.items()} for scope, methods in proof["independent"].items()}
        return {"source": source, "status": report["status"], "scope": report["scope"],
                "verified_positions": proof["fixed_4h_verified_positions"],
                "learned_before_2026": proof["learned_before_2026"], "independent": outcomes}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def extreme_candidate_depth_snapshot(directory, parent, *, all_regimes=False):
    study = "cross_section_price_first" if all_regimes else "extreme_candidate_depth"
    name = f"score_entry_binance_candle_{study}.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        plan, proof = report["plan"], report["evidence"]
        coverage = {key: report[key] for key in ("earlier_quote_coverage", "held_quote_coverage")} if all_regimes else report["funding_coverage"]
        missing = sum(item["missing_exact"] for item in coverage.values()) if all_regimes else coverage["missing_exact"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                 "hold_minutes", "score_floor")
        refs = ("cross_section_2025_exact", "cross_section_extreme_2026", "raw_direction_independent_calendar",
                "admission_walk", "cross_section_pair_rank", "followthrough_extension")
        if all_regimes:
            refs = ("cross_section_2025_exact", "admission_walk", "cross_section_pair_rank", "followthrough_extension",
                    "extreme_candidate_depth", "cross_section_fresh_holds")
        files = tuple(f"score_entry_binance_candle_{key}.json" for key in refs)
        digests = {key: sha256((directory / key).read_bytes()).hexdigest() for key in files}
        pack = "binance_cross_section_paper.joblib"
        digests[pack] = sha256((directory / ".cache" / pack).read_bytes()).hexdigest()
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        base = plan["registered"]
        clock_keys = ("signal_at", "timestamp", "complete_at", "market_regime", "verdict")
        clocks = [tuple(row[key] for key in clock_keys) for row in base]
        if (any(report[key] != parent[key] for key in terms) or report["sources"] != digests
                or digest(plan) != report["seal_sha256"] or digest(proof) != report["evidence_sha256"]
                or missing or proof["earlier_boundaries"]["latest_2025_receipt_kst"] >= "2026-01-01T00:00:00"
                or (all_regimes and report["rules_sealed_before_holdout_pricing"] != proof["rule_by_regime_and_side"])
                or not clocks or any(x["complete_at"] > y["timestamp"] for x, y in zip(base, base[1:]))
                or any([tuple(row[key] for key in clock_keys) for row in rows] != clocks for rows in plan.values())
                or any(rule not in plan for rule in proof["rule_by_regime_and_side"].values())):
            return {"source": source, "status": "source_mismatch"}
        measures = ("positions", "contracts_changed", "fixed", "trial", "net_delta_pct_points", "losses_avoided",
                    "fixed_physical_hits", "trial_physical_hits", "passes")
        return {"source": source, "status": report["status"], "scope": report["scope"], "funding_coverage": coverage,
                **({"availability": report["availability"]} if not all_regimes else {}), "clock_counts": proof["earlier_boundaries"],
                **({"contexts_passing_each_of_multiple_calendars": proof["contexts_passing_each_of_multiple_calendars"]}
                   if all_regimes else {}),
                "rule_by_regime_and_side": proof["rule_by_regime_and_side"],
                "independent": {scope: {arm: {key: row[key] for key in measures} for arm, row in variants.items()}
                                for scope, variants in proof["independent_2026"].items()}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def price_first_up_short_confirmation_snapshot(directory, parent):
    name = "score_entry_binance_candle_price_first_up_short_confirmation.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        plan, proof = report["plan"], report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                 "hold_minutes", "score_floor")
        refs = (*DIRECTION_TRAINING_REFERENCES, "trend_followthrough_replay", "cross_section_fresh_holds", "cross_section_price_first")
        files = [f"score_entry_binance_candle_{key}.json" for key in refs] + list(VINTAGE_COST_REFERENCES)
        digests = {key: sha256((directory / key).read_bytes()).hexdigest() for key in files}
        pack = "binance_cross_section_paper.joblib"
        digests[pack] = sha256((directory / ".cache" / pack).read_bytes()).hexdigest()
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        keys = ("signal_at", "timestamp", "complete_at", "market_regime", "verdict")
        old, new = (plan["forecasts"][arm] for arm in ("registered", "price_first_at_52_5"))
        holdings = {(row["signal_at"], row["contract"]) for row in [*old, *new]}
        paid = {(row["signal_at"], row["contract"]) for row in report["new_exact_receipts"]}
        clocks = plan["clocks"]
        if (any(report[key] != parent[key] for key in terms) or report["sources"] != digests
                or digest(plan) != report["seal_sha256"] or digest(proof) != report["evidence_sha256"]
                or report["funding_coverage"]["missing_exact"] or holdings != paid
                or len(clocks) != proof["reserved_clocks"] or any(x["complete_at"] > y["timestamp"] for x, y in zip(clocks, clocks[1:]))
                or [tuple(row[key] for key in keys) for row in old] != [tuple(row[key] for key in keys) for row in new]
                or any(row["market_regime"] != "up" or row["verdict"] != "SHORT" or row["probability"] < .525 for row in [*old, *new])):
            return {"source": source, "status": "source_mismatch"}
        measures = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "fixed_physical_hits", "trial_physical_hits",
                    "contracts_changed", "passes")
        return {"source": source, "status": report["status"], "scope": report["scope"], "reserved_clocks": proof["reserved_clocks"],
                "comparison": {key: proof["compared"][key] for key in measures}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def entry_boundary_replay_snapshot(directory, parent):
    name = "score_entry_binance_candle_entry_boundary_replay.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        plan, proof = report["plan"], report["evidence"]
        fields = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                  "hold_minutes", "score_floor")
        refs = (*DIRECTION_TRAINING_REFERENCES, "absolute_cut_walk", "cross_section_fresh_holds", "cross_section_confirmed_exits")
        files = tuple(f"score_entry_binance_candle_{key}.json" for key in refs)
        hashes = {key: sha256((directory / key).read_bytes()).hexdigest() for key in files}
        events = "binance_cross_section_confirmed_exit_events.json"
        hashes[events] = sha256((directory / ".cache" / events).read_bytes()).hexdigest()
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        positions = {(row["signal_at"], row["contract"], row["verdict"]) for row in plan}
        if (any(report[key] != parent[key] for key in fields) or report["sources"] != hashes
                or digest(plan) != report["seal_sha256"] or digest(proof) != report["evidence_sha256"] or report["funding_errors"]
                or len(positions) != len(plan) or len(plan) != proof["sealed_positions"]
                or proof["latest_possible_training_receipt_kst"] >= "2026-01-01T00:00:00"
                or any(not parent["entry_delay_minutes"] <= row["latest_delay"] <= 15 for row in plan)):
            return {"source": source, "status": "source_mismatch"}
        outcomes = {}
        measures = ("scheduled", "unverified", "fixed", "trial", "net_delta_pct_points", "losses_avoided", "direction_hits",
                    "original_direction_hits", "later_fills", "direction_and_cost", "return_components_pct_points", "passes")
        for scope, modes in proof["independent"].items():
            if any(abs(sum(row["return_components_pct_points"].values()) - row["net_delta_pct_points"]) > 1.e-8
                   or row["trial"]["n"] + row["unverified"] != row["scheduled"] for row in modes.values()):
                return {"source": source, "status": "source_mismatch"}
            outcomes[scope] = {mode: {key: row[key] for key in measures} for mode, row in modes.items()}
        return {"source": source, "status": report["status"], "scope": report["scope"],
                "training_positions": proof["training_positions"], "held_positions": proof["held_positions"],
                "frozen_by_context": proof["frozen_by_context"], "independent": outcomes}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def direction_refit_snapshot(directory, parent):
    name = "score_entry_binance_candle_direction_refit.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        proof, training, plan = report["evidence"], report["training"], report["plan"]
        routes = report["routes_sealed_from_2025"]
        fields = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side",
                  "entry_delay_minutes", "hold_minutes", "score_floor")
        refs = (*DIRECTION_TRAINING_REFERENCES, "cross_section_fresh_holds", "cross_section_paper_registration")
        files = tuple(f"score_entry_binance_candle_{key}.json" for key in refs)
        hashes = {key: sha256((directory / key).read_bytes()).hexdigest() for key in files}
        registration = read_json(directory / files[-1])
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        scopes = proof["independent_2026"]
        aggregate = scopes["all"]
        if (any(report[key] != parent[key] for key in fields) or report["sources"] != hashes
                or report["model_revision"] != registration["revision"] or registration["parent_revision"] != parent["revision"]
                or digest(plan) != report["plan_sha256"] or digest(proof) != report["evidence_sha256"]
                or set(training) != {"2025-07-01T00:00:00", "2026-01-01T00:00:00"}
                or any(not row["start_kst"] <= row["latest_label_end_kst"] < before or row["fit_before_kst"] != before
                       for before, fits in training.items() for row in fits.values())
                or any(len(records) != proof["prior_cases"] + proof["held_cases"] for records in plan.values())
                or any(row["all_fixed_contracts"]["priced"] != proof["held_cases"]
                       or row["all_fixed_contracts"]["score_strength_aligned"] != proof["held_cases"]
                       for row in aggregate.values())
                or any(mode not in plan or (mode != "registered_2024"
                       and not proof["earlier_2025_by_context"][context][mode]["same_original_55_entries"]["passes"])
                       for context, mode in routes.items())):
            return {"source": source, "status": "source_mismatch"}
        fields = ("net_delta_pct_points", "direction_changes", "corrected", "broken",
                  "fixed_direction_hits", "trial_direction_hits", "passes")
        compact = {}
        for label, arms in scopes.items():
            compact[label] = {}
            for mode, result in arms.items():
                same = result["same_original_55_entries"]
                compact[label][mode] = {"price_direction": result["all_fixed_contracts"], "trial_at_55": result["trial_at_55"],
                    "same_original_55_entries": {"fixed": same["fixed"], "trial": same["trial"], **{key: same[key] for key in fields}},
                    "matched_at_55_passes": result["matched_at_55"]["passes"]}
        return {"source": source, "status": report["status"], "training": training, "prior_cases": proof["prior_cases"],
                "held_cases": proof["held_cases"], "routes_sealed_from_2025": routes, "independent_2026": compact}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def vintage_cost_calibration_snapshot(directory, parent, refit):
    name = "score_entry_binance_candle_vintage_cost_calibration.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        refit_path = directory / "score_entry_binance_candle_direction_refit.json"
        earlier = refit_path.read_bytes()
        updated = json.loads(earlier)
        hashes = {**updated["sources"], refit_path.name: sha256(earlier).hexdigest()}
        proof = report["evidence"]
        same_terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                      "hold_minutes", "score_floor")
        digest = sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest()
        forecasts = proof["fit_chronology"]
        modes = proof["independent_2026"]["all"]
        if (report["status"] != "historical_validation" or refit["status"] != "historical_validation"
                or report["sources"] != hashes or report["evidence_sha256"] != digest
                or any(report[key] != parent[key] for key in same_terms)
                or any(row["latest_training_receipt_kst"] >= cutoff for cutoff, row in forecasts.items())
                or forecasts["2026-01-01T00:00:00"]["forecast_positions"] != proof["held_positions"]
                or sum(row["funded"]["n"] for row in proof["registered_score_band_outcomes"].values()) != proof["held_positions"]
                or any(row["all_nominees"]["funded"]["n"] != proof["held_positions"] for row in modes.values())):
            return {"source": source, "status": "source_mismatch"}
        fields = ("fixed", "trial", "losses_avoided", "net_delta_pct_points", "passes",
                  "reference_price_and_cost", "trial_price_and_cost")
        budgets = ("equal_trade_count_at_variant_55", "equal_trade_count_at_original_55")
        return {"source": source, "status": report["status"], "held_positions": proof["held_positions"],
                "frozen_method_by_context": proof["frozen_method_by_context"],
                "registered_score_band_outcomes": proof["registered_score_band_outcomes"],
                "six_hour_admission": proof["six_hour_admission"]["positions"],
                "independent_2026": {scope: {mode: {"at_55": row["at_55"],
                    **{comparison: {field: row[comparison][field] for field in fields} for comparison in budgets}}
                    for mode, row in methods.items()} for scope, methods in proof["independent_2026"].items()}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def capacity_cut_replay_snapshot(directory, parent, vintage_cost):
    name = "score_entry_binance_candle_capacity_cut_replay.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        predecessor = directory / "score_entry_binance_candle_vintage_cost_calibration.json"
        previous = predecessor.read_bytes()
        hashes = {**json.loads(previous)["sources"], predecessor.name: sha256(previous).hexdigest()}
        evidence = report["evidence"]
        periods = evidence["comparisons"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (report["status"] != "historical_validation" or vintage_cost["status"] != "historical_validation"
                or any(report[key] != parent[key] for key in terms) or report["sources"] != hashes
                or report["evidence_sha256"] != digest or evidence["holdout_clocks"] != vintage_cost["held_positions"]
                or set(periods) != {str(months) for months in report["reference_months"]}):
            return {"source": source, "status": "source_mismatch"}
        checked = {}
        for months, sections in periods.items():
            if (sum(row["all_held_clocks"] for key, row in sections.items() if key.startswith("held/")) != evidence["holdout_clocks"]
                    or sections["chronological"]["all_held_clocks"] != evidence["holdout_clocks"]):
                return {"source": source, "status": "source_mismatch"}
            checked[months] = {}
            for key, row in sections.items():
                policy = row["six_hour_rules"]
                expected_exclusion = key.removeprefix("held/") if key.startswith("held/") else None
                if (row["excluded_feedback_calendar"] != expected_exclusion or row["covered_held_clocks"] > row["all_held_clocks"]
                        or policy["positions"]["paid"]["n"] != len(policy["actions"])
                        or any(action["sealed_review_at_kst"] >= action["signal_at"] for action in policy["actions"])
                        or any((item["latest_reference_forecast_kst"] and item["latest_reference_forecast_kst"] >= item["review_at_kst"])
                               or item["review_at_kst"] >= item["first_forecast_kst"] for item in row["chronology"])
                        or any(item["latest_prior_settlement_kst"] and item["latest_prior_settlement_kst"] >= item["review_at_kst"]
                               for item in policy["transitions"])):
                    return {"source": source, "status": "source_mismatch"}
                scores = row["fixed_retention_diagnostics"]["all"]
                candidates = []
                for transition in policy["transitions"]:
                    rule = transition["rule"]
                    if rule is None:
                        continue
                    candidate = {field: transition[field] for field in ("regime", "side", "status", "review_at_kst")}
                    candidate.update(method=rule["model"], relative_grade_cut=rule["cut"],
                                     failed_confirmation_checks=rule.get("confirmation_checks", {}).get("failed_checks", []))
                    if forward := rule.get("forward"):
                        candidate["confirmation"] = {field: forward[field] for field in ("funded", "score_order")}
                    candidates.append(candidate)
                checked[months][key] = {**{field: row[field] for field in (
                    "excluded_feedback_calendar", "all_held_clocks", "covered_held_clocks")},
                    "six_hour_admission": policy["positions"], "candidate_transitions": candidates, "fixed_retention_diagnostics": {
                        method: {fraction: {"paid": result["outcome"]["funded"],
                                  "matched_net_delta_pct_points": result["paired_same_count"]["net_delta_pct_points"],
                                  "matched_losses_avoided": result["paired_same_count"]["losses_avoided"],
                                  "passes": result["paired_same_count"]["passes"]} for fraction, result in trials.items()}
                        for method, trials in scores.items()}}
        return {"source": source, "status": report["status"], "holdout_clocks": evidence["holdout_clocks"],
                "comparison": checked}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def admission_order_fit_snapshot(directory, parent, vintage_cost):
    name = "score_entry_binance_candle_admission_order_fit.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        previous_path = directory / "score_entry_binance_candle_vintage_cost_calibration.json"
        previous_bytes = previous_path.read_bytes()
        references = {**json.loads(previous_bytes)["sources"], previous_path.name: sha256(previous_bytes).hexdigest()}
        evidence = report["evidence"]
        fields = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                  "hold_minutes", "score_floor")
        fit = evidence["fit_chronology"]
        policy = evidence["six_hour_rules"]
        digest = sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest()
        held, earlier = evidence["independent_clocks"], evidence["earlier_out_of_time_positions"]
        if (report["status"] != "historical_validation" or vintage_cost["status"] != "historical_validation"
                or any(report[key] != parent[key] for key in fields) or report["sources"] != references
                or digest != report["evidence_sha256"] or held != vintage_cost["held_positions"]
                or fit["2026-01-01T00:00:00"]["forecast_clocks"] != held
                or any(row["forecast_clocks"] <= 0 or row["latest_fit_receipt_kst"] >= cutoff or row["cross_clock_pairs"] <= 0
                       for cutoff, row in fit.items())
                or any(count != held + earlier for count in evidence["aligned_signals"].values())
                or any(row["sealed_review_at_kst"] >= row["signal_at"] for row in policy["actions"])):
            return {"source": source, "status": "source_mismatch"}
        comparisons = {}
        for scope, arms in evidence["independent_2026"].items():
            comparisons[scope] = {mode: {**{key: item[key] for key in ("at_55",
                "winner_order_within_month_regime_and_side", "winner_order_within_regime_and_side")},
                "equal_trade_count_at_original_55": {key: item["equal_trade_count_at_original_55"][key]
                    for key in ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")}}
                for mode, item in arms.items()}
        return {"source": source, "status": report["status"], "independent_clocks": held, "fit_chronology": fit,
                "six_hour_admission": policy["positions"], "independent_2026": comparisons}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def capacity_confirmation_snapshot(directory, parent, discovery):
    name = "score_entry_binance_candle_capacity_confirmation.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        prefix = "score_entry_binance_candle_"
        archive_names = ("capacity_cut_replay", "price_first_up_short_confirmation", "expanded_training_holdout",
                         "regime_specialist_holdout", "extreme_candidate_depth")
        files = {key: directory / f"{prefix}{key}.json" for key in archive_names}
        previous = {key: path.read_bytes() for key, path in files.items()}
        hashes = {**json.loads(previous["capacity_cut_replay"])["sources"],
                  **{files[key].name: sha256(material).hexdigest() for key, material in previous.items()}}
        fields = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                  "hold_minutes", "score_floor")
        evidence, plan = report["evidence"], report["plan"]
        proof = report["funding_coverage"]
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        actual = {(row["signal_at"], row["contract"]) for row in report["new_exact_receipts"]}
        rated = {(row["signal_at"], row["contract"]) for row in plan["forecasts"]}
        if (discovery["status"] != "historical_validation" or report["sources"] != hashes
                or any(report[key] != parent[key] for key in fields) or len(plan["clocks"]) != evidence["reserved_clocks"]
                or len(rated) != evidence["scored_clocks"] or not actual.issubset(rated)
                or proof["missing_exact"] or len(actual) != proof["required_contract_clocks"]
                or len(actual) != proof["verified_receipts_in_plan"]
                or (report["reference_months"], report["fraction"]) != (3, .75)
                or digest(evidence) != report["evidence_sha256"] or digest(plan) != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        metrics = {}
        for key, row in evidence["results"].items():
            metrics[key] = {"profiles": {arm: {k: result[k] for k in (
                "paid", "physical_hits", "passes_deletion_checks")} for arm, result in row["profiles"].items()},
                "equal_count": {k: row["equal_count"][k] for k in (
                    "fixed", "trial", "net_delta_pct_points", "losses_avoided", "same_signal_clocks", "passes")},
                "passes": row["passes"]}
        return {"source": source, "status": report["status"], "reserved_by_regime": evidence["reserved_by_regime"],
                "new_exact_contracts": len(actual), "results": metrics}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def vintage_contract_selection_snapshot(directory, parent, confirmation):
    name = "score_entry_binance_candle_vintage_contract_selection.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        prefix = "score_entry_binance_candle_"
        files = {key: directory / f"{prefix}{key}.json" for key in ("cross_section_price_first", "capacity_confirmation")}
        material = {key: path.read_bytes() for key, path in files.items()}
        refs = {files[key].name: sha256(blob).hexdigest() for key, blob in material.items()}
        prior = json.loads(material["capacity_confirmation"])
        plan, proof, coverage = report["plan"], report["evidence"], report["quote_coverage"]
        comparisons = proof["comparisons"]
        bound = proof["settled_choice_win_upper_bound"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                 "hold_minutes", "score_floor")
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        known = {(row["signal_at"], row["contract"]) for choices in plan.values() for row in choices}
        base = [(row["signal_at"], row["market_regime"], row["verdict"]) for row in plan["registered"]]
        amounts = ("offered_clocks", "exact_clocks", "different_contracts", "actual_direction_hit_change",
                   "fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")
        if (confirmation["status"] != "historical_validation" or refs != report["sources"]
                or any(report[key] != parent[key] for key in terms) or prior["model_sha256"] != report["model_sha256"]
                or digest(plan) != report["seal_sha256"] or digest(proof) != report["evidence_sha256"]
                or coverage["missing_exact"] or len(known) != coverage["verified_receipts_in_plan"]
                or any([(row["signal_at"], row["market_regime"], row["verdict"]) for row in rows] != base
                       for rows in plan.values())
                or any(row["offered_clocks"] != len(base) or row["exact_clocks"] != len(base) for row in comparisons["all"].values())
                or bound["all"]["fully_verified_clocks"] != len(base)
                or not bound["all"]["original_wins"] <= bound["all"]["maximum_paid_wins_using_any_priced_choice"] <= len(base)):
            return {"source": source, "status": "source_mismatch"}
        return {"source": source, "status": report["status"], "same_entry_clocks": len(base),
                "verified_contract_quotes": len(known), "new_quotes": len(report["new_exact_receipts"]),
                "settled_choice_win_upper_bound": bound,
                "results": {scope: {mode: {key: row[key] for key in amounts} for mode, row in rows.items()}
                            for scope, rows in comparisons.items()}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def refitted_candidate_pool_snapshot(directory, parent, earlier):
    name = "score_entry_binance_candle_refitted_candidate_pool.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        past = directory / "score_entry_binance_candle_vintage_contract_selection.json"
        blob = past.read_bytes()
        previous = json.loads(blob)
        evidence, plan, coverage = report["evidence"], report["plan"], report["quote_coverage"]
        refs = {**previous["sources"], past.name: sha256(blob).hexdigest()}
        fixed = plan["registered"]
        fields = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                  "hold_minutes", "score_floor")
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        distinct = {(row["signal_at"], row["contract"]) for rows in plan.values() for row in rows}
        clocks = [(row["signal_at"], row["timestamp"], row["complete_at"], row["market_regime"]) for row in fixed]
        bound = evidence["broader_paid_win_upper_bound"]
        old_bound = earlier["settled_choice_win_upper_bound"]["all"]
        if (earlier["status"] != "historical_validation" or refs != report["sources"] or old_bound != report["design"]["older_ceiling"]
                or any(report[key] != parent[key] for key in fields) or digest(plan) != report["seal_sha256"]
                or digest(evidence) != report["evidence_sha256"] or coverage["missing_exact"]
                or report["design"]["fitted_training"]["latest_label_end_kst"] >= "2026-01-01T00:00:00"
                or len(distinct) != coverage["verified_receipts_in_plan"] or len(clocks) != earlier["same_entry_clocks"]
                or any([(row["signal_at"], row["timestamp"], row["complete_at"], row["market_regime"]) for row in rows] != clocks
                       for rows in plan.values()) or bound["all"]["fully_verified_clocks"] != len(clocks)
                or bound["all"]["maximum_paid_wins_using_any_priced_choice"] < old_bound["maximum_paid_wins_using_any_priced_choice"]):
            return {"source": source, "status": "source_mismatch"}
        measures = ("offered_clocks", "exact_clocks", "different_contracts", "different_directions", "below_old_score_support",
                    "actual_direction_hit_change", "fixed", "trial", "net_delta_pct_points", "losses_avoided", "passes")
        return {"source": source, "status": report["status"], "scored_contracts": report["design"]["screened_contracts"],
                "new_quotes": len(report["new_exact_receipts"]), "older_paid_win_upper_bound": old_bound,
                "broader_paid_win_upper_bound": bound, "replacement_costs": evidence["replacement_costs"],
                "results": {scope: {mode: {field: row[field] for field in measures} for mode, row in results.items()}
                            for scope, results in evidence["comparisons"].items()}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def replacement_loss_risk_snapshot(directory, parent, expanded):
    name = "score_entry_binance_candle_replacement_loss_risk.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        prefix = "score_entry_binance_candle_"
        files = {key: directory / f"{prefix}{key}.json" for key in (
            "refitted_candidate_pool", "cross_section_funded_calibration", "cross_section_2025_exact")}
        encoded = {key: path.read_bytes() for key, path in files.items()}
        base = json.loads(encoded["refitted_candidate_pool"])
        refs = {**base["sources"], **{files[key].name: sha256(blob).hexdigest() for key, blob in encoded.items()}}
        fields = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                  "hold_minutes", "score_floor")
        proof = report["evidence"]
        controls = expanded["broader_paid_win_upper_bound"]["all"]["fully_verified_clocks"]
        digest = sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest()
        checks = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "deep_losses_avoided", "passes")
        if (report["status"] != "historical_validation" or expanded["status"] != "historical_validation"
                or refs != report["sources"] or any(report[key] != parent[key] for key in fields)
                or digest != report["evidence_sha256"] or proof["latest_fit_receipt_kst"] >= "2026-01-01T00:00:00"
                or proof["scored_candidate_actions"] > proof["offered_candidate_actions"]
                or any(row["fixed_budget"]["trial"]["n"] != controls for row in proof["results"]["all"].values())):
            return {"source": source, "status": "source_mismatch"}
        result = {}
        for scope, candidates in proof["results"].items():
            result[scope] = {mode: {"covered_original_clocks": row["covered_original_clocks"],
                "fixed_budget": {key: row["fixed_budget"][key] for key in (*checks, "different_actions", "actual_direction_hit_change")},
                "selective_55": {key: row["selective_55"][key] for key in checks},
                "fixed_fraction_diagnostic": {fraction: {key: item[key] for key in checks}
                    for fraction, item in row["fixed_fraction_diagnostic"].items()}} for mode, row in candidates.items()}
        return {"source": source, "status": report["status"], "earlier_fit_positions": proof["earlier_fit_positions"],
                "scored_candidate_actions": proof["scored_candidate_actions"],
                "candidate_win_estimate_max": proof["candidate_win_estimate_max"], "results": result,
                "readback_of_previous_large_replacement_losses": proof["readback_of_previous_large_replacement_losses"]}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def quarterly_refit_snapshot(directory, parent, expanded):
    name = "score_entry_binance_candle_quarterly_refit.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        previous_path = directory / "score_entry_binance_candle_refitted_candidate_pool.json"
        previous = previous_path.read_bytes()
        vintage = read_json(directory / "score_entry_binance_candle_vintage_cost_calibration.json")
        refs = {**vintage["sources"], previous_path.name: sha256(previous).hexdigest()}
        fields = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                  "hold_minutes", "score_floor")
        evidence, plan, training = report["evidence"], report["plan"], report["training"]
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        original = plan["registered"]
        held = [{"timestamp": row["timestamp"], "complete_at": row["complete_at"]} for row in original]
        clocks = [(row["signal_at"], row["contract"]) for row in original]
        operating = evidence["chronological_six_hour_review"]
        if (expanded["status"] != "historical_validation" or report["sources"] != refs
                or any(report[key] != parent[key] for key in fields) or report["model_sha256"] != json.loads(previous)["model_sha256"]
                or digest(evidence) != report["evidence_sha256"] or digest(plan) != report["seal_sha256"]
                or digest(held) != report["held_windows_sha256"] or evidence["independent_clocks"] != len(clocks)
                or any([(row["signal_at"], row["contract"]) for row in rows] != clocks for rows in plan.values())
                or any(not row["start_kst"] <= row["latest_label_end_kst"] < cutoff or row["fit_before_kst"] != cutoff
                       for cutoff, row in training.items())
                or set(training) != {f"2026-{month:02d}-01T00:00:00" for month in (1, 4, 7, 10)}
                or any(row["sealed_review_at_kst"] >= row["signal_at"] for row in operating["actions"])
                or any(row["latest_prior_settlement_kst"] and row["latest_prior_settlement_kst"] >= row["review_at_kst"]
                       for row in operating["transitions"])):
            return {"source": source, "status": "source_mismatch"}
        fields = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "fixed_direction_hits", "trial_direction_hits", "passes")
        pairs = ("same_original_55_clocks", "same_original_55_clocks_vs_frozen_year", "equal_count_month_regime_side_at_55")
        results = {scope: {mode: {**{key: row[key] for key in ("directions_and_actual_win_rate", "at_55")},
                       **{pair: {key: row[pair][key] for key in (*fields, "direction_changes", "corrected", "broken")
                                if key in row[pair]} for pair in pairs}}
                   for mode, row in arms.items()} for scope, arms in evidence["comparisons"].items()}
        transitions = [{**{key: row[key] for key in ("regime", "side", "status", "review_at_kst")},
                        "model": row["rule"]["model"], "cut": row["rule"]["cut"]}
                       for row in operating["transitions"] if row["rule"]]
        return {"source": source, "status": report["status"], "independent_clocks": len(clocks),
                "fit_chronology": training, "six_hour_admission": operating["positions"],
                "six_hour_candidate_transitions": transitions, "results": results}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def minute_label_refit_snapshot(directory, parent, quarterly):
    name = "score_entry_binance_candle_minute_label_refit.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        reference = read_json(directory / "score_entry_binance_candle_quarterly_refit.json")
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                 "hold_minutes", "score_floor")
        plan, evidence = report["plan"], report["evidence"]
        training = report["training"]
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        original = plan["registered"]
        fields = ("signal_at", "contract", "timestamp", "complete_at")
        windows = [{key: row[key] for key in fields} for row in original]
        operating = evidence["chronological_six_hour_review"]
        if (quarterly["status"] != "historical_validation" or report["sources"] != reference["sources"]
                or report["hourly_windows_sha256"] != reference["proxy_windows_sha256"]
                or any(report[key] != parent[key] for key in terms) or set(training) != set(reference["training"])
                or digest(plan) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or digest(windows) != report["held_windows_sha256"]
                or original != reference["plan"]["registered"] or evidence["independent_clocks"] != len(original)
                or any([{key: row[key] for key in fields} for row in rows] != windows for rows in plan.values())
                or any(not (row["start_kst"] <= row["latest_label_end_kst"] < cutoff == row["fit_before_kst"])
                       for cutoff, pair in training.items() for row in (pair["hourly_fit"], pair["minute_fit"]))
                or any(pair["hourly_fit"]["contract_windows"] != pair["minute_fit"]["contract_windows"] for pair in training.values())
                or any(row["sealed_review_at_kst"] >= row["signal_at"] for row in operating["actions"])
                or any(row["latest_prior_settlement_kst"] and row["latest_prior_settlement_kst"] >= row["review_at_kst"]
                       for row in operating["transitions"])):
            return {"source": source, "status": "source_mismatch"}
        pairs = ("same_original_55_clocks", "equal_count_month_regime_side_at_55")
        measures = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "fixed_direction_hits", "trial_direction_hits", "passes")
        results = {scope: {mode: {**{key: result[key] for key in ("directions_and_actual_win_rate", "at_55")},
                                 **{key: {item: result[key][item] for item in measures} for key in pairs}}
                           for mode, result in arms.items()}
                   for scope, arms in evidence["comparisons"].items() if not scope.startswith("calendar/")}
        transitions = [{**{key: row[key] for key in ("regime", "side", "status", "review_at_kst")},
                        **{key: row["rule"][key] for key in ("model", "cut")},
                        "training": row["rule"]["training"]["funded"],
                        "forward": row["rule"].get("forward", {}).get("funded")}
                       for row in operating["transitions"] if row["rule"]]
        return {"source": source, "status": report["status"], "independent_clocks": len(original), "coverage": report["coverage"],
                "fit_chronology": training, "six_hour_admission": operating["positions"],
                "six_hour_candidate_transitions": transitions, "results": results}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def frozen_down_short_confirmation_snapshot(directory, parent, discovery):
    name = "score_entry_binance_candle_frozen_down_short_confirmation.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        paths = [directory / f"score_entry_binance_candle_{suffix}.json" for suffix in
                 ("minute_label_refit", "raw_direction_independent_calendar", "capacity_confirmation")]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes",
                 "hold_minutes", "score_floor")
        plan, evidence = report["plan"], report["evidence"]
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (discovery["status"] != "historical_validation" or any(report[key] != parent[key] for key in terms)
                or any(report["sources"][path.name] != sha256(path.read_bytes()).hexdigest() for path in paths)
                or digest(plan) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or not any(row["model"] == "frozen_2025" and row["status"] == "awaiting_confirmation"
                           and row["review_at_kst"] == report["selected_at_kst"] and row["cut"] == report["cut"]
                           for row in discovery["six_hour_candidate_transitions"])
                or report["funding_coverage"]["missing_exact"]):
            return {"source": source, "status": "source_mismatch"}
        outcomes = {}
        for cohort, proof in evidence["proofs"].items():
            matched = proof["matched_trade_count_and_cost"]
            outcomes[cohort] = {**{key: proof[key] for key in ("enough_evidence", "funded", "funded_without_best_trade", "passes",
                                                              "extra_correct_price_directions_on_same_clocks", "verified_trade_months")},
                                "same_count": {key: matched[key] for key in ("trial", "fixed", "positions_per_arm", "net_delta_pct_points",
                                                                             "losses_avoided", "omit_each_month")}}
        return {"source": source, "status": report["status"], "cut": report["cut"], "selected_at_kst": report["selected_at_kst"],
                "reserved": evidence["reserved"], "short_offers": evidence["short_offers"], "outcomes": outcomes,
                "confirmation_failures": evidence["combined_confirmation_checks"]["failed_checks"], "scope": report["scope"]}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def contract_direction_replay_snapshot(directory, parent):
    name = "score_entry_binance_candle_contract_direction_replay.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        proof = report["evidence"]
        transfer = proof["range_transfer"]
        archive = directory / "score_entry_binance_candle_range_positioning_confirmation.json"
        direction = directory / "score_entry_binance_candle_direction_refit.json"
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (any(report[key] != parent[key] for key in terms)
                or digest(report["plan"]) != report["seal_sha256"] or digest(proof) != report["evidence_sha256"]
                or sha256(direction.read_bytes()).hexdigest() != report["sources"][direction.name]
                or report["sources"][archive.name] != transfer["source_sha256"]
                or sha256(archive.read_bytes()).hexdigest() != transfer["source_sha256"]):
            return {"source": source, "status": "source_mismatch"}

        def summary(rows):
            return {method: {key: row["at_55"]["funded"][key] for key in ("n", "wins", "win_pct", "sum_net_pct")}
                    for method, row in rows.items()}

        main = proof["comparisons"]
        review = proof["six_hour_review"]
        return {"source": source, "status": report["status"], "historical_clocks": proof["held_clocks"],
                "range_short_at_55": summary(main["range/SHORT"]), "range_transfer_clocks": transfer["additional_exact_nominees"],
                "range_transfer_short_at_55": summary(transfer["comparisons"]["range/SHORT"]),
                "same_count_at_55": {method: {key: row["same_count_at_55"][key] for key in
                    ("net_delta_pct_points", "losses_avoided", "passes")} for method, row in main["all"].items()},
                "six_hour_admitted": review["positions"]["paid"]["n"],
                "failed_range_confirmation": [row["rule"]["confirmation_checks"]["failed_checks"] for row in review["transitions"]
                    if row["regime"] == "range" and row["side"] == "SHORT" and row["status"] == "confirmation_failed"]}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def up_short_variance_extension_snapshot(directory, parent):
    name = "score_entry_binance_candle_up_short_variance_extension.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        confirmation = directory / "score_entry_binance_candle_up_short_variance_confirmation.json"
        training = directory / "score_entry_binance_candle_adverse_semivariance.json"
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        evidence = report["evidence"]
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (any(report[key] != parent[key] for key in terms) or report["funding_coverage"]["missing_exact"]
                or any(sha256(path.read_bytes()).hexdigest() != report["sources"][path.name] for path in (confirmation, training))
                or digest(report["plan"]) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]):
            return {"source": source, "status": "source_mismatch"}

        def paid(row):
            return {key: row[key] for key in ("n", "wins", "win_pct", "sum_net_pct")}

        all_trades, new_trades = evidence["updated_combined"], evidence["supplement_only"]
        matched = all_trades["matched"]
        return {"source": source, "status": report["status"], "locked_rule": report["lock"],
                "remaining_market_hours": evidence["remaining_market_hours"], "new_positions": evidence["new_positions"],
                "baseline": paid(all_trades["baseline"]), "guarded": paid(all_trades["guarded"]),
                "guarded_new_only": paid(new_trades["guarded"]), "confirmation_passed": evidence["confirmation_passed"],
                "same_count": {"n": matched["trial"]["n"], "net_delta_pct_points": matched["net_delta_pct_points"],
                               "losses_avoided": matched["losses_avoided"], "severe_losses_avoided": matched["severe_losses_avoided"]}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def local_veto_pending_confirmation_snapshot(directory, parent):
    name = "score_entry_binance_candle_local_veto_pending_confirmation.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        discovery = directory / "score_entry_binance_candle_local_price_paths.json"
        prior_receipts = [directory / f"score_entry_binance_candle_{archive}.json" for archive in
                          ("cross_section_fresh_holds", "range_positioning_confirmation", "capacity_confirmation",
                           "frozen_down_short_confirmation")]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        evidence = report["evidence"]
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (any(report[key] != parent[key] for key in terms) or report["funding_coverage"]["missing_exact"]
                or any(sha256(path.read_bytes()).hexdigest() != report["sources"][path.name] for path in (discovery, *prior_receipts))
                or digest(report["plan"]) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]):
            return {"source": source, "status": "source_mismatch"}

        def context(row):
            matched = row["approval_proof"]["matched_trade_count_and_cost"]
            return {**{key: row[key] for key in ("priced", "missing_exact", "missing_closed_paths", "passes")},
                    "enough_evidence": row["approval_proof"]["enough_evidence"],
                    "baseline": {key: row["baseline"][key] for key in ("n", "wins", "sum_net_pct")},
                    "trial": {key: row["trial"][key] for key in ("n", "wins", "sum_net_pct")},
                    "matched": {key: matched[key] for key in ("positions_per_arm", "net_delta_pct_points", "losses_avoided")}}

        return {"source": source, "status": report["status"], "locked_rules": report["rules"], "reserved_hours": evidence["reserved_hours"],
                "new_exact": {state: context(row) for state, row in evidence["contexts"].items()},
                "combined": {state: context(row) for state, row in evidence["combined_contexts"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def cost_consensus_transfer_snapshot(directory, parent):
    name = "score_entry_binance_candle_cost_consensus_transfer.json"
    source = f"results/{name}"
    prior_name = "score_entry_binance_candle_volatility_cost_clearance.json"
    trial = "both_cost_forecasts_clear_cut"
    control = "calibrated_cost_only"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        previous = (directory / prior_name).read_bytes()
        discovery = json.loads(previous)
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        evidence = report["evidence"]
        if (any(report[key] != parent[key] or report[key] != discovery[key] for key in terms)
                or report["sources"][prior_name] != sha256(previous).hexdigest()
                or report["prior_guarded_seal_sha256"] != discovery["seal_sha256"]
                or digest(report["plan"]) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or digest(discovery["evidence"]) != discovery["evidence_sha256"]
                or report["funding_coverage"]["missing_exact"]):
            return {"source": source, "status": "source_mismatch"}

        def paid(view):
            return {key: view[key] for key in ("n", "wins", "win_pct", "sum_net_pct")}

        overall = evidence["all"]
        matched = overall["equal_count"][control]
        return {"source": source, "status": report["status"], "independent_clocks": len(report["plan"][trial]),
                "prior_2026_guarded": paid(discovery["evidence"]["2026"]["all"][trial]["at_55"]["funded"]),
                "independent_guarded": paid(overall[trial]["actual"]), "independent_cost_control": paid(overall[control]["actual"]),
                "same_count": {"n": matched["trial"]["n"], "net_delta_pct_points": matched["net_delta_pct_points"],
                               "losses_avoided": matched["losses_avoided"], "passes": matched["passes"]},
                "independent_by_regime_and_side": {scope: paid(row[trial]["actual"]) for scope, row in evidence.items()
                    if scope.partition("/")[0] in {"up", "down", "range", "surge", "crash"} and row[trial]["admitted"]}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def low_raw_score_transfer_snapshot(directory, parent):
    name = "score_entry_binance_candle_low_raw_score_transfer.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        refs = tuple(f"score_entry_binance_candle_cross_section_{arm}_paper_registration.json"
                     for arm in ("break_even", "expanded_training", "funded_outcome"))
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        evidence, coverage = report["evidence"], report["funding_coverage"]
        if (any(report[key] != parent[key] for key in terms) or coverage["missing_exact"]
                or digest(report["plan"]) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or any(sha256((directory / file).read_bytes()).hexdigest() != report["sources"][file] for file in refs)):
            return {"source": source, "status": "source_mismatch"}

        def paid(row):
            view = row["low_raw_score"]
            return {key: view[key] for key in ("n", "wins", "sum_net_pct")}

        return {"source": source, "status": report["status"], "raw_low_score_interval": report["raw_low_score_interval"],
                "exact_four_hour_contract_clocks": coverage["required_contract_clocks"],
                "subfloor_at_funded_55": {calendar: {arm: paid(slices["all"][arm])
                    for arm in ("break_even", "expanded_training", "funded_outcome")} for calendar, slices in evidence.items()},
                "subfloor_down_long_break_even": {calendar: paid(slices["down/LONG"]["break_even"])
                                                  for calendar, slices in evidence.items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def low_long_archive_attribution_snapshot(directory, parent):
    name = "score_entry_binance_candle_low_long_archive_attribution.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        evidence = report["evidence"]
        receipt = "score_entry_binance_candle_low_raw_score_transfer.json"
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        if (report["status"] != "historical_validation" or any(report[key] != parent[key] for key in terms)
                or sha256((directory / receipt).read_bytes()).hexdigest() != report["sources"][receipt]
                or digest(report["plan"]) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        matched = {}
        for calendar, row in evidence["monthly_feature_matches"].items():
            omitted = row["without_largest_difference_pair"]
            matched[calendar] = {"n": row["positions_per_arm"], "gap_pct_points": row["pnl_gap_pct_points"],
                                 "largest_pair": omitted["removed"], "gap_without_largest_pair_pct_points": omitted["pnl_gap_pct_points"]}
        return {"source": source, "status": report["status"], "matched_by_month": matched,
                "passing_screens": {calendar: [name for name, row in cell["screens"].items() if row["same_count"]["passes"]]
                                    for calendar, cell in evidence["by_calendar"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def minute_label_transfer_snapshot(directory, parent):
    name = "score_entry_binance_candle_minute_label_transfer.json"
    source = f"results/{name}"
    original_name = "score_entry_binance_candle_minute_label_refit.json"
    delayed = "quarterly_matched_minute"
    hourly = "quarterly_matched_hourly"
    frozen = "frozen_2025_minute_labels"
    digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
    terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")

    def verified(report):
        return (report["status"] == "historical_validation" and all(report[key] == parent[key] for key in terms)
                and not report["funding_coverage"]["missing_exact"] and digest(report["plan"]) == report["seal_sha256"]
                and digest(report["evidence"]) == report["evidence_sha256"])

    def paid(row):
        return {key: row[key] for key in ("n", "wins", "win_pct", "sum_net_pct")}

    try:
        raw = (directory / name).read_bytes()
        report = json.loads(raw)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        original = (directory / original_name).read_bytes()
        if not verified(report) or sha256(original).hexdigest() != report["sources"][original_name]:
            return {"source": source, "status": "source_mismatch"}
        initial = json.loads(original)["evidence"]["comparisons"]["all"][delayed]["at_55"]["funded"]
        results = report["evidence"]["all"]
        summary = {"source": source, "status": report["status"], "independent_clocks": len(report["plan"][delayed]),
                   "discovery_minute_label_at_55": paid(initial),
                   "independent_at_55": {arm: paid(results[arm]["funded"]) for arm in ("registered", hourly, delayed)},
                   "equal_count_delayed_vs_hourly_passes": results["same_count_delayed_vs_hourly"]["passes"]}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}
    try:
        comparison = read_json(directory / "score_entry_binance_candle_minute_label_transfer_frozen_minute.json")
        if (verified(comparison) and comparison["sources"][name] == sha256(raw).hexdigest()
                and comparison["model_sha256"] == report["model_sha256"]
                and all(comparison["plan"][arm] == rows for arm, rows in report["plan"].items())):
            summary["independent_at_55"][frozen] = paid(comparison["evidence"]["all"][frozen]["funded"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return summary


def parallel_regime_confirmation_snapshot(directory, parent):
    name = "score_entry_binance_candle_parallel_regime_confirmation.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        evidence = report["evidence"]
        diagnostics = report["fixed_cut_archive_diagnostics"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        sources = report["sources"]
        if (any(report[key] != parent[key] for key in terms) or report["funding_coverage"]["missing_across_all_calendars"]
                or digest(report["plan"]) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or digest(diagnostics) != report["diagnostics_sha256"] or not sources
                or any(Path(ref).name != ref or sha256((directory / ref).read_bytes()).hexdigest() != fingerprint
                       for ref, fingerprint in sources.items())):
            return {"source": source, "status": "source_mismatch"}

        by_context = {}
        for context, models in diagnostics.items():
            options = [(model, cut, row) for model, cuts in models.items() for cut, row in cuts.items()]
            adequate = [row for _, _, row in options if row["enough_evidence"]]
            reached = [(model, cut, row) for model, cut, row in options if row["enough_evidence"] and row["meets_win_and_net"]]
            summary = {"cuts_with_sufficient_evidence": len(adequate), "cuts_with_sample_and_win_and_net": len(reached),
                       "max_settled_trades": max(row["n"] for _, _, row in options)}
            if reached:
                model, cut, row = max(reached, key=lambda item: item[2]["n"])
                summary["largest_sample_reaching_win_and_net"] = {"model": model, "cut": float(cut), **{
                    key: row[key] for key in ("n", "wins", "sum_net_pct", "by_archive", "failed_checks")}}
            by_context[context] = summary

        return {"source": source, "status": report["status"],
                "opportunity_clocks": evidence["single_pending_rule"]["opportunity_clocks"],
                "walk_forward": {method: {"booked": row["positions"]["paid"]["n"],
                    "confirmed_transitions": sum(step["status"] == "confirmed" for step in row["transitions"])}
                    for method, row in evidence.items()}, "fixed_cut_archive_diagnostics": by_context}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def residual_persistence_snapshot(directory, parent):
    name = "score_entry_binance_candle_residual_persistence.json"
    source = f"results/{name}"
    previous = "score_entry_binance_candle_parallel_regime_confirmation.json"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = lambda value: sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()
        sources = report["sources"]
        evidence, budgets = report["evidence"], report["fixed_capacity_diagnostic"]
        if (any(report[key] != parent[key] for key in terms) or previous not in sources
                or digest(report["plan"]) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or digest(budgets) != report["capacity_sha256"]
                or any(Path(ref).name != ref or sha256((directory / ref).read_bytes()).hexdigest() != fingerprint
                       for ref, fingerprint in sources.items())):
            return {"source": source, "status": "source_mismatch"}

        def profiles(archive):
            return {arm: {"price_hits": row["actual_direction_hits"], **{
                key: row["admitted_at_55"][key] for key in ("n", "wins", "sum_net_pct")}} for arm, row in evidence[archive].items()}

        archives = report["feature_coverage"]
        capacity = {}
        for archive in archives:
            budget = budgets[archive]
            capacity[archive] = {"matched_n": budget["matched_n"], **{
                control: {key: budget[control][key] for key in ("net_delta_pct_points", "losses_avoided", "passes")}
                for control in ("against_registered", "against_calibrated")}}
        return {"source": source, "status": report["status"], "feature_coverage": report["feature_coverage"],
                "same_55_point_floor": {archive: profiles(archive) for archive in archives}, "fixed_capacity_diagnostic": capacity}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def empirical_cost_coverage_snapshot(directory, parent):
    name = "score_entry_binance_candle_empirical_cost_coverage.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        evidence, sources = report["evidence"], report["sources"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (any(report[key] != parent[key] for key in terms) or "score_entry_binance_candle_parallel_regime_confirmation.json" not in sources
                or digest(report["plan"]) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or any(Path(ref).name != ref or sha256((directory / ref).read_bytes()).hexdigest() != fingerprint
                       for ref, fingerprint in sources.items())):
            return {"source": source, "status": "source_mismatch"}

        def summarize(row):
            observed = row["at_55"]
            matched = row["equal_count"]["registered"]
            reranked = row["original_55_volume_diagnostic"]
            return {**{key: observed[key] for key in ("n", "wins", "price_hits", "right_price_but_nonpositive_after_costs", "sum_net_pct")},
                    "same_count_passes": matched["passes"], "at_original_volume_net_delta": reranked["net_delta_pct_points"],
                    "at_original_volume_losses_avoided": reranked["losses_avoided"]}

        return {"source": source, "status": report["status"], "clocks_with_features": report["clocks_with_features"],
                "by_archive": {scope: {mode: summarize(row) for mode, row in evidence[scope].items()}
                               for scope in ("primary_2026", "other_calendars")}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def disagreement_nomination_snapshot(directory, parent):
    name = "score_entry_binance_candle_disagreement_nomination.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        detail, sources = report["evidence"], report["sources"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (any(report[key] != parent[key] for key in terms) or "score_entry_binance_candle_parallel_regime_confirmation.json" not in sources
                or digest(report["plan"]) != report["seal_sha256"] or digest(detail) != report["evidence_sha256"]
                or any(Path(ref).name != ref or sha256((directory / ref).read_bytes()).hexdigest() != fingerprint
                       for ref, fingerprint in sources.items())):
            return {"source": source, "status": "source_mismatch"}

        def summarize(row):
            funded, matched = row["at_55"], row["same_count"]
            return {**{key: funded[key] for key in ("n", "wins", "sum_net_pct")}, "replacements": row["admitted_replacements"],
                    "matched": {"n": matched["trial"]["n"], **{
                        key: matched[key] for key in ("net_delta_pct_points", "losses_avoided", "passes")}}}

        calendars = ("primary_2026", "other_calendars")
        capacity_fields = ("priced_alternative_contract_clocks", "reverse_original_contract_wins_on_losses",
                           "other_contract_same_side_wins_on_losses", "any_priced_direction_and_contract_wins", "wins_required_for_55")
        capacity = {archive: {key: detail["priced_choice_capacity"][archive][key] for key in capacity_fields} for archive in calendars}
        dissent = {}
        for archive in calendars:
            sample = detail["opposite_side_diagnostic_by_label_votes"][archive].get("0", {})
            dissent[archive] = {side: {key: stats[key] for key in ("n", "wins", "sum_net_pct")} for side, stats in sample.items()}
        walk = detail["walk_forward"]
        confirmations = {}
        for transition in walk["transitions"]:
            if transition["status"] not in ("confirmed", "confirmation_failed"):
                continue
            rule = transition["rule"]
            context = f'{transition["regime"]}/{transition["side"]}'
            confirmations[context] = {"checked_at_kst": transition["review_at_kst"], "status": transition["status"],
                                      "model": rule["model"], "cut": rule["cut"], **{
                                          key: {stat: rule[key]["funded"][stat] for stat in ("n", "wins", "sum_net_pct")}
                                          for key in ("training", "forward")}}
        return {"source": source, "status": report["status"], "adaptive_trades": walk["positions"]["paid"]["n"],
                "latest_confirmations_by_context": confirmations,
                "fixed_rules_by_archive": {archive: {name: summarize(row) for name, row in detail["fixed_rules"][archive].items()}
                                           for archive in calendars}, "priced_choice_capacity": capacity,
                "both_heads_dissent_opposite_side_diagnostic": dissent}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def rolling_score_reliability_snapshot(directory, parent):
    name = "score_entry_binance_candle_rolling_score_reliability.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        detail, sources = report["evidence"], report["sources"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (any(report[key] != parent[key] for key in terms) or "score_entry_binance_candle_parallel_regime_confirmation.json" not in sources
                or digest(report["plan"]) != report["seal_sha256"] or digest(detail) != report["evidence_sha256"]
                or any(Path(ref).name != ref or sha256((directory / ref).read_bytes()).hexdigest() != fingerprint
                       for ref, fingerprint in sources.items())):
            return {"source": source, "status": "source_mismatch"}
        strict_reviews = detail["strict_review_chronology"]
        if not strict_reviews or any(item["test_calendar"] in item["source_calendars"] or
                                    (item["last_receipt_at_kst"] and item["last_receipt_at_kst"] >= item["review_at_kst"])
                                    for item in strict_reviews):
            return {"source": source, "status": "invalid_validation_order"}

        def profile(row):
            at_55 = row["admitted_at_55"]
            matched = row["registered_volume_diagnostic"]
            return {"opportunities": row["nominees"], "actual_price_hits": row["actual_direction_hits"],
                    **{key: at_55[key] for key in ("n", "wins", "sum_net_pct")},
                    "registered_volume_diagnostic": {"n": matched["trial"]["n"], **{key: matched[key] for key in (
                        "net_delta_pct_points", "losses_avoided", "passes")}}}

        return {"source": source, "status": report["status"], "strict_review_updates": len(strict_reviews),
                "adaptive_admissions": detail["adaptive_admission"]["positions"]["paid"]["n"],
                "strict_outside_calendar": {calendar: {method: profile(detail["independent_and_operational"][calendar][method]) for method in (
                    "registered", "frozen_2025_curve", "rolling_pooled_curve", "rolling_regime_curve")}
                    for calendar in ("primary_2026", "other_calendars")}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def market_lead_lag_snapshot(directory, parent):
    name = "score_entry_binance_candle_market_lead_lag.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        evidence = report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side",
                 "entry_delay_minutes", "hold_minutes", "score_floor")
        reference = "score_entry_binance_candle_parallel_regime_confirmation.json"
        digest = lambda data: sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (reference not in report["sources"] or any(report[key] != parent[key] for key in terms)
                or digest(report["plan"]) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or report["fit"]["frozen_before_kst"] != "2026-01-01T00:00:00"
                or report["fit"]["latest_training_receipt_kst"] >= report["fit"]["frozen_before_kst"]
                or any(Path(path).name != path or sha256((directory / path).read_bytes()).hexdigest() != fingerprint
                       for path, fingerprint in report["sources"].items())):
            return {"source": source, "status": "source_mismatch"}

        def metrics(row):
            paid = row["admitted_at_55"]
            match = row["registered_volume_diagnostic"]
            return {"price_hits": row["actual_direction_hits"], "nominees": row["nominees"],
                    **{key: paid[key] for key in ("n", "wins", "sum_net_pct")},
                    "matched_n": match["trial"]["n"], "matched_delta": match["net_delta_pct_points"],
                    "matched_losses_avoided": match["losses_avoided"], "matched_passes": match["passes"]}

        admission = evidence["parallel_admission"]
        latest = {(item["regime"], item["side"], item["model"]): item for item in admission["transitions"]}
        pending = []
        for (regime, side, model), item in latest.items():
            if item["status"] != "awaiting_confirmation":
                continue
            rule = item["rule"]
            selected = rule["selected_at_kst"]
            cut = rule["cut"]
            training = rule["training"]["funded"]
            future = sum(row["market_regime"] == regime and row["verdict"] == side and row["signal_at"] > selected
                         and row["probability"] >= cut for row in report["plan"][model])
            pending.append({"regime": regime, "side": side, "model": model, "cut": cut, "selected_at_kst": selected,
                            "training": {key: training[key] for key in ("n", "wins", "sum_net_pct")},
                            "later_candidates_at_cut": future})

        followup_path = directory / "score_entry_binance_candle_market_lead_lag_followup.json"
        if followup_path.is_file():
            try:
                followup = read_json(followup_path)
                proof = followup["evidence"]
                identity = ("regime", "side", "model", "cut", "selected_at_kst")
                matching = [item for item in pending if all(item[key] == followup[key] for key in identity)]
                fingerprints = followup["sources"]
                if (len(matching) == 1 and followup["status"] == "historical_followup"
                        and all(followup[key] == report[key] for key in terms)
                        and fingerprints[name] == sha256((directory / name).read_bytes()).hexdigest()
                        and all(Path(path).name == path and sha256((directory / path).read_bytes()).hexdigest() == value
                                for path, value in fingerprints.items())
                        and digest(proof) == followup["evidence_sha256"]):
                    paid = proof["combined"]
                    matching[0]["historical_followup"] = {"source": f"results/{followup_path.name}",
                                                          **{key: paid[key] for key in ("n", "wins", "sum_net_pct")},
                                                          "entry_months": proof["unique_entry_months"]}
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                pass

        arms = ("registered", "market_impulse", "market_lead_lag", "registered_with_lead_lag_confirmation")
        return {"source": source, "status": report["status"], "known_closed_features": evidence["closed_feature_coverage"],
                "adaptive_admissions": admission["positions"]["paid"]["n"], "pending_confirmations": pending,
                "by_archive": {archive: {arm: metrics(evidence["books"][archive][arm]) for arm in arms}
                               for archive in ("primary_2026", "other_calendars")}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def market_rank_transfer_snapshot(directory, parent):
    name = "score_entry_binance_candle_market_rank_transfer.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        evidence = report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side",
                 "entry_delay_minutes", "hold_minutes", "score_floor")
        expected = {"score_entry_binance_candle_parallel_regime_confirmation.json",
                    "score_entry_binance_candle_market_lead_lag.json"}
        digest = lambda data: sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (set(report["sources"]) != expected or any(report[key] != parent[key] for key in terms)
                or digest(report["plan"]) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or any(sha256((directory / path).read_bytes()).hexdigest() != fingerprint
                       for path, fingerprint in report["sources"].items())):
            return {"source": source, "status": "source_mismatch"}
        stats = {}
        paid_fields = ("n", "wins", "sum_net_pct")
        for case in ("chronological_2026", "primary_2026", "other_calendars"):
            proof = evidence[case]
            chronology, walk = proof["chronology"], proof["six_hour_rules"]
            if (not chronology or any(row["first_signal_kst"] <= row["review_at_kst"]
                    or (row["most_recent_prior_receipt_kst"] and row["most_recent_prior_receipt_kst"] >= row["review_at_kst"])
                    or case in row["reference_calendars"] for row in chronology)
                    or any(row["latest_prior_settlement_kst"] and row["latest_prior_settlement_kst"] >= row["review_at_kst"]
                           for row in walk["transitions"])
                    or len(walk["actions"]) != walk["positions"]["paid"]["n"]
                    or any(row["sealed_review_at_kst"] >= row["signal_at"] or row["entry_grade"] < row["rank_cut"]
                           for row in walk["actions"])):
                return {"source": source, "status": "invalid_validation_order"}
            at_prior_volume = {}
            for arm, diagnostics in proof["fixed_retention_diagnostics"].items():
                sample = diagnostics["1.00"]
                match = sample["same_month_regime_side_count_vs_original_55"]
                at_prior_volume[arm] = {**{key: sample["paid"][key] for key in paid_fields},
                                        "matched_n": match["trial"]["n"], "matched_net_delta": match["net_delta_pct_points"],
                                        "matched_losses_avoided": match["losses_avoided"], "matched_passes": match["passes"]}
            half = proof["fixed_retention_diagnostics"]["calibrated_direction"]["0.50"]
            half_match = half["same_month_regime_side_count_vs_original_55"]
            failures = [item for item in walk["transitions"] if item["status"] == "confirmation_failed"]
            last_failure = {}
            if failures:
                transition = max(failures, key=lambda item: item["review_at_kst"])
                rule = transition["rule"]
                checks = rule["confirmation_checks"]
                months = checks["omit_each_month"]
                last_failure = {"regime": transition["regime"], "side": transition["side"],
                                "model": rule["model"], "checked_at_kst": transition["review_at_kst"],
                                "failed_checks": checks["failed_checks"],
                                "forward": {key: rule["forward"]["funded"][key] for key in paid_fields},
                                "failed_month_exclusions": sorted(month for month, item in months.items() if not item["passes"])}
            stats[case] = {"opportunities": proof["nominees"], "covered_by_prior_rank": proof["graded"],
                           "at_prior_volume": at_prior_volume, "adaptive_admissions": walk["positions"]["paid"]["n"],
                           "calibrated_half_volume": {**{key: half["paid"][key] for key in paid_fields},
                                                      "matched_n": half_match["trial"]["n"],
                                                      "matched_net_delta": half_match["net_delta_pct_points"],
                                                      "matched_losses_avoided": half_match["losses_avoided"],
                                                      "matched_passes": half_match["passes"]},
                           "last_failed_confirmation": last_failure}
        return {"source": source, "status": report["status"], "causal_reference_days": report["reference_days"], "by_replay": stats}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def direction_recovery_snapshot(directory, parent):
    name = "score_entry_binance_candle_direction_recovery.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        evidence = report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side",
                 "entry_delay_minutes", "hold_minutes", "score_floor")
        rank_source = "score_entry_binance_candle_market_rank_transfer.json"
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (rank_source not in report["sources"] or any(report[key] != parent[key] for key in terms)
                or digest(report["plan"]) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or any(Path(file).name != file or sha256((directory / file).read_bytes()).hexdigest() != fingerprint
                       for file, fingerprint in report["sources"].items())):
            return {"source": source, "status": "source_mismatch"}
        archives = {}
        funded_fields = ("n", "wins", "sum_net_pct")
        adaptive = [evidence["operational_switch"]]
        for book, row in evidence["books"].items():
            selected = row["registered_at_55"]
            half = row["half_volume_direction_calibration"]["attribution"]
            candidate = row["both_reverse_scores_at_55"]
            adaptive.append(row["earlier_other_book_and_later_confirmation"])
            archives[book] = {"registered_at_55": {**{key: selected["funded"][key] for key in funded_fields},
                                                  "price_hits": selected["actual_price_hits"],
                                                  "hit_price_but_lost": selected["price_hit_but_lost"],
                                                  "wrong_or_flat_price_and_loss": selected["outcome_stages"]["wrong_or_flat_price_and_loss"]},
                              "half_volume": {**{key: half["funded"][key] for key in funded_fields},
                                              "price_hits": half["actual_price_hits"],
                                              "hit_price_but_lost": half["price_hit_but_lost"],
                                              "wins_required_after_rescuing_all_price_hits": half["additional_wins_needed_after_rescue"]},
                              "by_regime_and_side": {context: {"n": record["attribution"]["funded"]["n"],
                                                              "price_hits": record["attribution"]["actual_price_hits"],
                                                              "wins": record["attribution"]["funded"]["wins"],
                                                              "both_sides_nonpositive": record["recovery_bound"]["both_paid_directions_nonpositive"]}
                                                     for context, record in row["by_regime_and_side"].items()},
                              "minimum_same_contract_repairs": row["same_contract_recovery_bound"][
                                  "minimum_profitable_reversals_for_55_and_positive_net"],
                              "both_paid_directions_nonpositive": row["same_contract_recovery_bound"][
                                  "both_paid_directions_nonpositive"],
                              "both_reverse_scores_at_55": {key: candidate["trial"][key] for key in funded_fields},
                              "adaptive_admissions": adaptive[-1]["funded"]["n"]}
        if any(len(walk["actions"]) != walk["funded"]["n"]
               or any(not row["latest_confirmation_receipt_kst"] < row["review_at_kst"] < row["signal_at"]
                      or not report["score_floor"] <= row["funded_score"] <= row["physical_side_probability"]
                      for row in walk["actions"]) for walk in adaptive):
            return {"source": source, "status": "invalid_validation_order"}
        return {"source": source, "status": report["status"], "by_archive": archives,
                "operational_admissions": evidence["operational_switch"]["funded"]["n"]}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def paired_direction_snapshot(directory, parent, study):
    name = f"score_entry_binance_candle_{study}.json"
    source = f"results/{name}"
    reference, fit, scopes = {
        "consensus_error": ("market_lead_lag", "fit_correction", ("unanimous_input",)),
        "paired_model_pool": ("parallel_regime_confirmation", "fitted_pooled", ("all", "disagreement")),
        "pool_score_calibration": ("paired_model_pool", "fitted_pooled", ("all", "down_short")),
    }[study]
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        evidence = report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side",
                 "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (f"score_entry_binance_candle_{reference}.json" not in report["sources"]
                or any(report[key] != parent[key] for key in terms)
                or digest(report["plan"]) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or any(Path(file).name != file or sha256((directory / file).read_bytes()).hexdigest() != fingerprint
                       for file, fingerprint in report["sources"].items())):
            return {"source": source, "status": "source_mismatch"}

        def metrics(row):
            paid = row["admitted_at_55"]
            comparison = row["registered_volume_diagnostic"]
            at_cut = row.get("matched_at_55_vs_equal_price_pool", {})
            return {"price_hits": row["actual_direction_hits"], "nominees": row["nominees"],
                    **{key: paid[key] for key in ("n", "wins", "sum_net_pct")},
                    "matched_n": comparison["trial"]["n"], "net_delta_pct_points": comparison["net_delta_pct_points"],
                    "losses_avoided": comparison["losses_avoided"], "matched_passes": comparison["passes"],
                    **({"price_brier_nonflat": row["price_brier_nonflat"]} if study != "consensus_error" else {}),
                    **({"matched_at_55_vs_equal_pool": {"n": at_cut["trial"]["n"], "passes": at_cut["passes"],
                         "net_delta_pct_points": at_cut["net_delta_pct_points"], "losses_avoided": at_cut["losses_avoided"]}}
                       if study == "pool_score_calibration" else {})}

        replays = {}
        for calendar in ("chronological_2026", "primary_2026", "other_calendars"):
            record = evidence[calendar]
            chronology = record["fit_chronology"]
            walk = record["six_hour_rules"]
            if (not chronology or any(row["first_forecast"] <= row["fit_boundary"]
                    or (row["latest_training_receipt"] and row["latest_training_receipt"] >= row["fit_boundary"])
                    or calendar in row["sources"] for row in chronology)
                    or any(row["latest_prior_settlement_kst"] and row["latest_prior_settlement_kst"] >= row["review_at_kst"]
                           for row in walk["transitions"])
                    or len(walk["actions"]) != walk["positions"]["paid"]["n"]
                    or any(row["sealed_review_at_kst"] >= row["signal_at"] or row["probability"] < row["cut"]
                           for row in walk["actions"])):
                return {"source": source, "status": "invalid_validation_order"}
            replays[calendar] = {("weeks_with_correction" if study == "consensus_error" else "weeks_with_pooled_fit"):
                                     sum(row[fit] for row in chronology),
                                 "adaptive_admissions": walk["positions"]["paid"]["n"],
                                 **{scope: {method: metrics(score) for method, score in record["results"][scope].items()}
                                    for scope in scopes}}
        return {"source": source, "status": report["status"], "by_replay": replays}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def target_horizon_snapshot(directory, parent):
    name = "score_entry_binance_candle_target_horizon_replay.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        plan, evidence = report["plan"], report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        chrono = report["fit_chronology"]
        if (any(report[key] != parent[key] for key in terms) or digest(plan) != report["seal_sha256"]
                or digest(evidence) != report["evidence_sha256"]
                or len(chrono) != 2 or any(not row["latest_label_ready_kst"] < row["boundary_kst"] for row in chrono)
                or any(Path(file).name != file or sha256((directory / file).read_bytes()).hexdigest() != value
                       for file, value in report["sources"].items())):
            return {"source": source, "status": "source_mismatch"}
        for rows in plan.values():
            if len(rows) != report["coverage"]["held_with_closed_features"]:
                return {"source": source, "status": "source_mismatch"}
            for row in rows:
                upward = row["price_up_probability"]
                if (row["signal_at"] < chrono[-1]["boundary_kst"]
                        or not 0. <= row["probability"] <= max(upward, 1. - upward)
                        or not abs(row["signed_strength"] - (2. * upward - 1.)) < 1.e-10
                        or row["verdict"] != ("LONG" if upward >= .5 else "SHORT")):
                    return {"source": source, "status": "invalid_score_or_chronology"}

        def evidence_at_cut(row):
            matched = row["matched_count_cost"]
            return {**{key: row[key] for key in ("nominees", "registered_price_hits", "price_hits", "internal_alignment",
                                                "losses_below_minus_5", "average_loss_pct")},
                    **{key: row["admitted_at_55"][key] for key in ("n", "wins", "sum_net_pct")},
                    "matched_n": matched["trial"]["n"], "matched_passes": matched["passes"],
                    "matched_net_delta_pct_points": matched["net_delta_pct_points"], "matched_losses_avoided": matched["losses_avoided"]}

        return {"source": source, "status": report["status"], "coverage": report["coverage"],
                "fit_rows": chrono[-1]["rows"], "by_calendar": {
                    name: {arm: evidence_at_cut(row) for arm, row in item["results"].items()}
                    for name, item in evidence["outcomes"].items() if name != "all"},
                "adaptive_admissions": {name: walk["positions"]["paid"]["n"]
                                        for name, walk in evidence["six_hour_rules"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def wide_horizon_snapshot(directory, parent):
    name = "score_entry_binance_candle_wide_horizon_replay.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        plan, evidence = report["plan"], report["evidence"]
        fit, calibration = report["wide_fit"], report["exact_calibration"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (any(report[key] != parent[key] for key in terms) or digest(plan) != report["seal_sha256"]
                or digest(evidence) != report["evidence_sha256"]
                or not fit["latest_24h_label_kst"] < fit["fit_before_kst"] <= calibration["latest_verified_receipt_kst"] < calibration["ends_before_kst"]
                or any(Path(file).name != file or sha256((directory / file).read_bytes()).hexdigest() != value
                       for file, value in report["sources"].items())):
            return {"source": source, "status": "source_mismatch"}

        original = read_json(directory / "score_entry_binance_candle_target_horizon_replay.json")["plan"]["exact_4h"]
        keys = [(row["signal_at"], row["contract"], row["cohort"]) for row in original]
        if len(keys) != report["held_clocks"] or len(set(keys)) != len(keys):
            return {"source": source, "status": "source_mismatch"}
        for rows in plan.values():
            if [(row["signal_at"], row["contract"], row["cohort"]) for row in rows] != keys:
                return {"source": source, "status": "source_mismatch"}
            for row in rows:
                up, down = row["price_up_probability"], row["price_down_probability"]
                if (row["signal_at"] < calibration["ends_before_kst"] or min(up, down) < 0.
                        or up + down > 1. + 1.e-10 or not 0. <= row["probability"] <= max(up, down)
                        or abs(row["signed_strength"] - (up - down)) >= 1.e-10
                        or row["verdict"] != ("LONG" if up >= down else "SHORT")):
                    return {"source": source, "status": "invalid_score_or_chronology"}

        def metrics(row):
            comparable = row["matched_count_cost"]
            gate = row["matched_vs_exact_4h"]
            narrow = row.get("matched_vs_narrow_4h")
            return {**{key: row[key] for key in ("nominees", "registered_price_hits", "price_hits", "internal_alignment", "losses_below_minus_5")},
                    **{key: row["admitted_at_55"][key] for key in ("n", "wins", "sum_net_pct")},
                    "matched_n": comparable["trial"]["n"], "matched_passes": comparable["passes"],
                    "net_delta_pct_points": comparable["net_delta_pct_points"], "losses_avoided": comparable["losses_avoided"],
                    "payoff_gate_vs_calibrated": {"n": gate["trial"]["n"], "net_delta_pct_points": gate["net_delta_pct_points"],
                                                   "losses_avoided": gate["losses_avoided"], "passes": gate["passes"]},
                    **({"matched_vs_narrow_4h": {"n": narrow["trial"]["n"], "net_delta_pct_points": narrow["net_delta_pct_points"],
                                                 "losses_avoided": narrow["losses_avoided"], "passes": narrow["passes"]}} if narrow else {})}

        calendars = {name: {arm: metrics(row) for arm, row in rows.items()}
                     for name, rows in evidence["outcomes"].items() if name != "all"}
        payoff_arm = "wide_4h_exact_with_payoff_gate"
        payoff_context = {name: {context: {key: row[key] for key in ("n", "wins", "sum_net_pct", "price_hits", "traded_contracts")}
                                 for context, row in evidence["outcomes"][name][payoff_arm].get("by_regime_and_side_at_55", {}).items()}
                          for name in calendars}

        return {"source": source, "status": report["status"], "wide_fit": fit, "exact_calibration_rows": calibration["rows"],
                "by_calendar": calendars, "payoff_gate_by_regime_and_side": payoff_context,
                "adaptive_admissions": {name: walk["positions"]["paid"]["n"] for name, walk in evidence["six_hour_rules"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def wide_horizon_followup_snapshot(directory, parent):
    name = "score_entry_binance_candle_wide_horizon_followup.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        plan, evidence = report["plan"], report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (any(report[key] != parent[key] for key in terms) or digest(plan) != report["seal_sha256"]
                or digest(evidence) != report["evidence_sha256"]
                or any(Path(file).name != file or sha256((directory / file).read_bytes()).hexdigest() != value
                       for file, value in report["sources"].items())):
            return {"source": source, "status": "source_mismatch"}
        wide = read_json(directory / "score_entry_binance_candle_wide_horizon_replay.json")
        previous = read_json(directory / "score_entry_binance_candle_parallel_regime_confirmation.json")["plan"]["registered"]
        if (report["original_wide_plan_sha256"] != wide["seal_sha256"]
                or not report["reproduced_original_wide_clocks"] == wide["held_clocks"] == len(previous)):
            return {"source": source, "status": "source_mismatch"}

        for rows in plan["calendar"].values():
            if (any(left["complete_at"] > right["timestamp"] for left, right in zip(rows, rows[1:]))
                    or any(row["timestamp"] < earlier["complete_at"] and row["complete_at"] > earlier["timestamp"]
                           for row in rows for earlier in previous)):
                return {"source": source, "status": "overlapping_clocks"}

        def metrics(row):
            profile, matched = row["at_55"], row["matched_at_55"]
            return {**{key: row[key] for key in ("scored", "exact", "price_hits", "higher_price_probability_matches_side", "highest_score")},
                    **{key: profile["paid"][key] for key in ("n", "wins", "sum_net_pct")},
                    "missing_at_55": profile["missing_receipts"], "passes_deletions": profile["passes_deletion_checks"],
                    "matched_n": matched["trial"]["n"], "matched_passes": matched["passes"],
                    "matched_net_delta_pct_points": matched["net_delta_pct_points"], "matched_losses_avoided": matched["losses_avoided"]}

        return {"source": source, "status": report["status"],
                "reproduced_original_wide_clocks": report["reproduced_original_wide_clocks"],
                "funding_coverage": {key: report["funding_coverage"][key] for key in ("required_contract_clocks", "new_exact", "reused_exact", "missing_exact")},
                "by_sample": {name: {scope: {arm: metrics(row) for arm, row in arms.items()}
                                     for scope, arms in scopes.items() if scope in ("all", "down", "crash")}
                              for name, scopes in evidence.items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def wide_horizon_extension_snapshot(directory, parent):
    name = "score_entry_binance_candle_wide_horizon_extension.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        plan, evidence = report["plan"], report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        fixed = read_json(directory / "score_entry_binance_candle_wide_horizon_reserved_extension.json")
        nominee = read_json(directory / "score_entry_binance_candle_cross_section_fresh_holds.json")
        if (any(report[key] != parent[key] for key in terms) or digest(plan) != report["seal_sha256"]
                or digest(evidence) != report["evidence_sha256"] or digest(fixed["plan"]) != fixed["seal_sha256"]
                or digest(plan["nominees"]) != report["nominees_sha256"]
                or plan["clocks"] != fixed["plan"]["clocks"] or report["calendar_seal_sha256"] != fixed["seal_sha256"]
                or report["nomination_revision"] != nominee["paper_revision"]
                or any(Path(file).name != file or sha256((directory / file).read_bytes()).hexdigest() != fingerprint
                       for file, fingerprint in report["sources"].items())):
            return {"source": source, "status": "source_mismatch"}
        available = {row["signal_at"] for row in plan["clocks"]}
        taken = set()
        nominated = {(row["signal_at"], row["contract"]) for row in plan["nominees"]}
        ids = [(row["signal_at"], row["contract"]) for row in plan["forecasts"]["registered"]]
        if len(nominated) != len(available) or not set(ids) <= nominated:
            return {"source": source, "status": "mismatched_nominations"}
        for arm, rows in plan["forecasts"].items():
            if [(row["signal_at"], row["contract"]) for row in rows] != ids:
                return {"source": source, "status": "mismatched_nominations"}
            for row in rows:
                up, down = row["price_up_probability"], row["price_down_probability"]
                if (row["signal_at"] not in available or row["verdict"] != ("LONG" if up >= down else "SHORT")
                        or abs(row["signed_strength"] - (up - down)) >= 1.e-10 or not 0. <= row["probability"] <= max(up, down)):
                    return {"source": source, "status": "invalid_scored_signal"}
                if arm == "registered":
                    taken.add(row["signal_at"])
        walk = evidence["six_hour_rules"]
        actions = walk["actions"]
        if (len(actions) != walk["positions"]["paid"]["n"]
                or any(row["signal_at"] not in available or row["sealed_review_at_kst"] >= row["signal_at"]
                       or not report["score_floor"] <= row["cut"] <= row["probability"] for row in actions)
                or any(left["complete_at"] > right["fill_at"] for left, right in zip(actions, actions[1:]))):
            return {"source": source, "status": "mismatched_dynamic_settlement"}

        def stats(row):
            at_cut, matched = row["at_55"], row["matched_at_55"]
            return {**{key: row[key] for key in ("scored", "exact", "price_hits", "higher_price_probability_matches_side")},
                    **{key: at_cut["paid"][key] for key in ("n", "wins", "sum_net_pct")},
                    "missing_at_55": at_cut["missing_receipts"], "passes_deletions": at_cut["passes_deletion_checks"],
                    "matched_n": matched["trial"]["n"], "matched_passes": matched["passes"],
                    "net_delta_pct_points": matched["net_delta_pct_points"], "losses_avoided": matched["losses_avoided"]}

        return {"source": source, "status": report["status"], "reserved_clocks": len(available), "scored_clocks": len(taken),
                "funding_coverage": {key: report["funding_coverage"][key] for key in ("required_contract_clocks", "new_exact", "reused_exact", "missing_exact")},
                "by_sample": {name: {arm: stats(row) for arm, row in methods.items()} for name, methods in evidence["scopes"].items()},
                "dynamic": {**{key: walk["positions"]["paid"][key] for key in ("n", "wins", "sum_net_pct")},
                            "confirmed_transitions": sum(row["status"] == "confirmed" for row in walk["transitions"])}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def wide_horizon_vintage_snapshot(directory, parent):
    name = "score_entry_binance_candle_wide_horizon_vintage.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        plan, evidence = report["plan"], report["evidence"]
        fit = report["older_fit"]
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (any(report[key] != parent[key] for key in terms) or digest(plan) != report["seal_sha256"]
                or digest(evidence) != report["evidence_sha256"] or not fit["last_24h_label_kst"] < fit["before_kst"]
                or any(Path(file).name != file or sha256((directory / file).read_bytes()).hexdigest() != fingerprint
                       for file, fingerprint in report["sources"].items())):
            return {"source": source, "status": "source_mismatch"}
        registered = read_json(directory / "score_entry_binance_candle_wide_horizon_paper_registration.json")
        if registered["revision"] != report["current_model_revision"]:
            return {"source": source, "status": "source_mismatch"}
        comparison_keys = [(row["signal_at"], row["contract"]) for row in plan["wide_2025"]]
        for arm, rows in plan.items():
            if arm == "older_2025_test":
                if any(not fit["before_kst"] < row["signal_at"] < "2026-01-01T00:00:00" for row in rows):
                    return {"source": source, "status": "invalid_fit_boundary"}
            elif [(row["signal_at"], row["contract"]) for row in rows] != comparison_keys:
                return {"source": source, "status": "mismatched_vintage_calendars"}
            for row in rows:
                up, down = row["price_up_probability"], row["price_down_probability"]
                if (row["verdict"] != ("LONG" if up >= down else "SHORT") or not 0. <= row["probability"] <= max(up, down)
                        or abs(row["signed_strength"] - (up - down)) >= 1.e-10):
                    return {"source": source, "status": "invalid_score_direction"}

        def profile(row):
            paid = row["admitted_at_55"]
            comparison = row.get("matched_vs_wide_2025")
            return {**{key: row[key] for key in ("nominees", "price_hits", "internal_alignment")},
                    **{key: paid[key] for key in ("n", "wins", "sum_net_pct")},
                    "passes_deletions": row.get("stability_at_55", {}).get("passes_deletion_checks", False),
                    **({"matched_vs_wide_2025": {"n": comparison["trial"]["n"], "passes": comparison["passes"],
                                                 "net_delta_pct_points": comparison["net_delta_pct_points"],
                                                 "losses_avoided": comparison["losses_avoided"]}} if comparison else {})}

        scopes = {"exact_2025": evidence["exact_2025"], **{name: evidence["exact_2026"][name]
                                                                 for name in ("all_2026", "reserved_followup", "unused_extension")}}
        return {"source": source, "status": report["status"], "older_fit": fit,
                "results": {name: {arm: profile(item) for arm, item in scope.items()} for name, scope in scopes.items()},
                "adaptive_admissions": {name: row["positions"]["paid"]["n"] for name, row in evidence["six_hour_rules"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def wide_vintage_calibration_snapshot(directory, parent):
    name = "score_entry_binance_candle_wide_vintage_calibration.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        plan, evidence, fit = report["plan"], report["evidence"], report["calibration"]
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        fit_basis = {"fit": fit, "prior_features_sha256": report["prior_hourly_sha256"]}
        if (any(report[key] != parent[key] for key in terms) or digest(plan) != report["seal_sha256"]
                or digest(evidence) != report["evidence_sha256"] or digest(fit_basis) != report["calibration_sha256"]
                or not fit["latest_exact_receipt_kst"] < fit["fit_before_kst"]
                or any(Path(file).name != file or sha256((directory / file).read_bytes()).hexdigest() != fingerprint
                       for file, fingerprint in report["sources"].items())):
            return {"source": source, "status": "source_mismatch"}
        vintage = read_json(directory / "score_entry_binance_candle_wide_horizon_vintage.json")
        keys = [(row["signal_at"], row["contract"]) for row in vintage["plan"]["wide_2025"]]
        for rows in plan.values():
            if [(row["signal_at"], row["contract"]) for row in rows] != keys:
                return {"source": source, "status": "mismatched_calibration_calendars"}
            for row in rows:
                up, down = row["price_up_probability"], row["price_down_probability"]
                if (row["signal_at"] < fit["fit_before_kst"] or row["verdict"] != ("LONG" if up >= down else "SHORT")
                        or not 0. <= row["probability"] <= max(up, down) or abs(row["signed_strength"] - (up - down)) >= 1.e-10):
                    return {"source": source, "status": "invalid_calibrated_direction"}

        def metrics(row):
            paid, matched = row["admitted_at_55"], row["matched_vs_wide_2025"]
            return {**{key: row[key] for key in ("nominees", "price_hits", "internal_alignment")},
                    **{key: paid[key] for key in ("n", "wins", "sum_net_pct")},
                    "passes_deletions": row["stability_at_55"]["passes_deletion_checks"],
                    "same_count_n": matched["trial"]["n"], "same_count_net_delta_pct_points": matched["net_delta_pct_points"],
                    "same_count_losses_avoided": matched["losses_avoided"], "same_count_passes": matched["passes"]}

        return {"source": source, "status": report["status"], "calibration": fit,
                "results": {scope: {arm: metrics(row) for arm, row in arms.items()}
                            for scope, arms in evidence["outcomes"].items() if scope in ("all", "reserved_followup", "unused_extension")},
                "adaptive_admissions": {name: row["positions"]["paid"]["n"] for name, row in evidence["six_hour_rules"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def wide_comparison_error(directory, parent, report, before, baseline_revision):
    terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
    plan = report["plan"]
    digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if (any(report[key] != parent[key] for key in terms) or digest(plan) != report["seal_sha256"]
            or digest(report["evidence"]) != report["evidence_sha256"]
            or any(Path(file).name != file or sha256((directory / file).read_bytes()).hexdigest() != fingerprint
                   for file, fingerprint in report["sources"].items())):
        return "source_mismatch"
    baseline = read_json(directory / "score_entry_binance_candle_wide_horizon_vintage.json")
    if baseline["current_model_revision"] != baseline_revision or baseline["plan"]["wide_2025"] != plan["wide_2025"]:
        return "changed_baseline"
    keys = ("signal_at", "contract", "market_regime", "cohort")
    identity = [tuple(row[key] for key in keys) for row in plan["wide_2025"]]
    for rows in plan.values():
        if [tuple(row[key] for key in keys) for row in rows] != identity:
            return "mismatched_calendars"
        for row in rows:
            up, down = row["price_up_probability"], row["price_down_probability"]
            if (row["signal_at"] < before or row["verdict"] != ("LONG" if up >= down else "SHORT")
                    or not 0. <= row["probability"] <= max(up, down) or abs(row["signed_strength"] - (up - down)) >= 1.e-10):
                return "invalid_direction"
    return None


def wide_comparison_metrics(row):
    paid, matched = row["admitted_at_55"], row["matched_vs_wide_2025"]
    stability = row["stability_at_55"]
    return {**{key: row[key] for key in ("nominees", "price_hits", "price_misses_corrected_vs_base", "price_hits_lost_vs_base")},
            **{key: paid[key] for key in ("n", "wins", "sum_net_pct")},
            "without_best": {key: stability["without_best"][key] for key in ("n", "wins", "sum_net_pct")},
            "passes_deletions": stability["passes_deletion_checks"], "same_count_n": matched["trial"]["n"],
            "same_count_net_delta_pct_points": matched["net_delta_pct_points"],
            "same_count_losses_avoided": matched["losses_avoided"], "same_count_passes": matched["passes"]}


def wide_clock_offsets_snapshot(directory, parent):
    name = "score_entry_binance_candle_wide_clock_offsets.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        evidence = report["evidence"]
        fits, before = report["training_grids"], report["training_before_kst"]
        if set(fits) != {"1", "2", "3"} or any(row["latest_24h_label_kst"] >= before or not row["clocks"] for row in fits.values()):
            return {"source": source, "status": "source_mismatch"}
        if error := wide_comparison_error(directory, parent, report, before, report["frozen_baseline_revision"]):
            status = {"mismatched_calendars": "mismatched_offset_calendars", "invalid_direction": "invalid_offset_direction"}
            return {"source": source, "status": status.get(error, error)}
        return {"source": source, "status": report["status"], "training_grids": fits,
                **{key: {scope: {arm: wide_comparison_metrics(row) for arm, row in arms.items()} for scope, arms in evidence[key].items()}
                   for key in ("by_calendar", "by_evaluation_offset")},
                "adaptive_admissions": {name: row["positions"]["paid"]["n"] for name, row in evidence["six_hour_rules"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def wide_joint_outcomes_snapshot(directory, parent):
    name = "score_entry_binance_candle_wide_joint_outcomes.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        fit, evidence = report["fit"], report["evidence"]
        before = fit["fit_before_kst"]
        if (fit["latest_24h_label_kst"] >= before or len(fit["class_counts"]) != 5 or min(fit["class_counts"].values()) <= 0
                or sum(fit["class_counts"].values()) != fit["rows"]):
            return {"source": source, "status": "source_mismatch"}
        if error := wide_comparison_error(directory, parent, report, before, report["baseline_revision"]):
            return {"source": source, "status": error}
        return {"source": source, "status": report["status"],
                "fit": {key: fit[key] for key in ("rows", "clocks", "class_counts", "fit_before_kst")},
                "outcomes": {scope: {arm: wide_comparison_metrics(row) for arm, row in arms.items()} for scope, arms in evidence["outcomes"].items()},
                "funding_wins_against_price_sign": evidence["funding_wins_against_price_sign"],
                "adaptive_admissions": {name: row["positions"]["paid"]["n"] for name, row in evidence["six_hour_rules"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def wide_consensus_contracts_snapshot(directory, parent):
    name = "score_entry_binance_candle_wide_consensus_contracts.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        plan, evidence = report["plan"], report["evidence"]
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (any(report[key] != parent[key] for key in terms) or report["quote_coverage"]["missing_exact"] != 0
                or digest(plan) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or any(Path(file).name != file or sha256((directory / file).read_bytes()).hexdigest() != fingerprint
                       for file, fingerprint in report["sources"].items())):
            return {"source": source, "status": "source_mismatch"}
        calendar = read_json(directory / "score_entry_binance_candle_raw_direction_independent_calendar.json")
        anchors = {(row["signal_at"], row["contract"]) for row in calendar["plan"]["forecasts"]}
        fixed = plan["registered"]
        keys = ("signal_at", "timestamp", "complete_at", "market_regime", "cohort", "verdict")
        if any((row["signal_at"], row["contract"]) not in anchors for row in fixed):
            return {"source": source, "status": "changed_reference_contract"}
        for name, rows in plan.items():
            if len(rows) != len(fixed):
                return {"source": source, "status": "changed_trade_count"}
            for row, control in zip(rows, fixed, strict=True):
                up, down = row["price_up_probability"], row["price_down_probability"]
                if (any(row[key] != control[key] for key in keys) or row["verdict"] != ("LONG" if up >= down else "SHORT")
                        or not report["score_floor"] <= row["probability"] <= max(up, down)):
                    return {"source": source, "status": "changed_clock_or_direction"}
                if row["contract"] != control["contract"]:
                    both = name == "consensus_one_point_gain"
                    score = row["consensus_score"] if both else row["probability"]
                    if score - control["probability"] < report["gain"] - 1.e-12 or (both and row["older_verdict"] != row["verdict"]):
                        return {"source": source, "status": "replacement_below_score_gain"}

        def outcome(row):
            return {**{key: row[key] for key in ("offered_clocks", "exact_clocks", "different_contracts", "actual_direction_hit_change",
                                                  "net_delta_pct_points", "losses_avoided", "passes")},
                    **{arm: {key: row[arm][key] for key in ("n", "wins", "sum_net_pct")} for arm in ("fixed", "trial")}}

        result = {"source": source, "status": report["status"], "scoring": report["scoring"], "quote_coverage": report["quote_coverage"],
                  "comparisons": {scope: {name: outcome(row) for name, row in arms.items()}
                                  for scope, arms in evidence["comparisons"].items()},
                  "priced_options_upper_bound": evidence["priced_options_upper_bound"]}
        if ceiling := evidence.get("direction_ceiling"):
            result["direction_ceiling"] = ceiling
        if adaptive := evidence.get("six_hour_rules"):
            result["adaptive_admissions"] = adaptive["positions"]["paid"]["n"]
        return result
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def wide_payoff_direction_snapshot(directory, parent):
    name = "score_entry_binance_candle_wide_payoff_direction.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        fit, evidence = report["fit"], report["evidence"]
        first_held = report["plan"]["wide_2025"][0]["signal_at"]
        if (not fit["latest_24h_label_kst"] < fit["fit_before_kst"] <= fit["last_calibration_receipt_kst"] < first_held
                or fit["calibration_positions"] <= 0 or fit["proxy_payoff_gap_90_pct_points"] <= 0.):
            return {"source": source, "status": "source_mismatch"}
        if error := wide_comparison_error(directory, parent, report, fit["fit_before_kst"], report["baseline_revision"]):
            return {"source": source, "status": error}

        def metrics(row):
            return {**wide_comparison_metrics(row),
                    **{key: row[key] for key in ("large_payoff_gap_wrong_directions", "payoff_gap_on_those_wrong_directions_pct_points",
                                                  "original_admitted_clocks")}}

        return {"source": source, "status": report["status"],
                "fit": {key: fit[key] for key in ("rows", "clocks", "calibration_positions", "last_calibration_receipt_kst",
                                                 "proxy_payoff_gap_90_pct_points")},
                "outcomes": {scope: {arm: metrics(row) for arm, row in arms.items()} for scope, arms in evidence["outcomes"].items()},
                "adaptive_admissions": {name: row["positions"]["paid"]["n"] for name, row in evidence["six_hour_rules"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError):
        return {"source": source, "status": "not_available"}


def wide_early_year_transfer_snapshot(directory, parent):
    name = "score_entry_binance_candle_wide_early_year_transfer.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        plan, evidence, fit = report["plan"], report["evidence"], report["training_dates"]
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if (any(report[key] != parent[key] for key in terms) or digest(plan) != report["seal_sha256"]
                or digest(evidence) != report["evidence_sha256"] or not fit["last_24h_label_kst"] < fit["before_kst"] < "2024-01-01"
                or any(Path(file).name != file or sha256((directory / file).read_bytes()).hexdigest() != fingerprint
                       for file, fingerprint in report["sources"].items())):
            return {"source": source, "status": "source_mismatch"}
        earliest = read_json(directory / "score_entry_binance_candle_funded_regime_payoff_2024.json")
        later = read_json(directory / "score_entry_binance_candle_wide_horizon_vintage.json")
        anchors = {"2024": earliest["sealed_orders"], "2025": later["plan"]["older_2025_test"], "2026": later["plan"]["wide_2025"]}
        scope = ("signal_at", "contract", "market_regime", "cohort")
        originals = {year: {tuple(row[key] for key in scope) for row in rows} for year, rows in anchors.items()}
        counts = {year: 0 for year in originals}
        end = ""
        for row in plan:
            signal, start = datetime.fromisoformat(row["signal_at"]), datetime.fromisoformat(row["timestamp"])
            maturity = datetime.fromisoformat(row["complete_at"])
            year = str(signal.year)
            up, down = row["price_up_probability"], row["price_down_probability"]
            if (tuple(row[key] for key in scope) not in originals.get(year, ()) or row["timestamp"] < end
                    or start != signal + timedelta(minutes=report["entry_delay_minutes"])
                    or maturity != start + timedelta(minutes=report["hold_minutes"])
                    or row["verdict"] != ("LONG" if up >= down else "SHORT")
                    or not 0. <= row["probability"] <= max(up, down) or abs(row["signed_strength"] - (up - down)) >= 1.e-10):
                return {"source": source, "status": "changed_direction_or_execution"}
            counts[year] += 1
            end = row["complete_at"]
        coverage = report["feature_coverage"]
        if (report["archive_manifest_sha256"] != earliest["training_archive_sha256"]
                or any(coverage[year] != {"planned": len(anchors[year]), "scored": count} or count <= 0 for year, count in counts.items())):
            return {"source": source, "status": "source_mismatch"}

        def metrics(row):
            paid = ("reference_at_55", "wide_at_55")
            matched = row["equal_count"]
            return {**{key: row[key] for key in ("clocks", "reference_direction_hits", "wide_direction_hits", "wide_internal_alignment")},
                    **{key: {field: row[key][field] for field in ("n", "wins", "sum_net_pct")} for key in paid},
                    "equal_count": {key: matched[key] for key in ("net_delta_pct_points", "losses_avoided", "passes")},
                    "wide_passes_deletions": row["wide_stability"]["passes_deletion_checks"]}

        return {"source": source, "status": report["status"], "training_dates": fit, "feature_coverage": coverage,
                "years": {year: metrics(row) for year, row in evidence["years"].items()},
                "by_reference_regime_side": {key: metrics(row) for key, row in evidence["by_reference_regime_side"].items()},
                "adaptive_admissions": evidence["six_hour_rules"]["positions"]["paid"]["n"]}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def pool_down_short_followup_snapshot(directory, parent):
    name = "score_entry_binance_candle_pool_down_short_followup.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        if report["status"] != "historical_validation":
            return {"source": source, "status": report["status"]}
        plan, evidence = report["plan"], report["evidence"]
        terms = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        digest = lambda item: sha256(json.dumps(item, sort_keys=True, allow_nan=False).encode()).hexdigest()
        original = "score_entry_binance_candle_pool_score_calibration.json"
        original_book = "score_entry_binance_candle_parallel_regime_confirmation.json"
        clocks = plan["clocks"]
        if (any(report[key] != parent[key] for key in terms)
                or any(report["sources"][file] != sha256((directory / file).read_bytes()).hexdigest()
                       for file in (original, original_book))
                or digest(plan) != report["seal_sha256"] or digest(evidence) != report["evidence_sha256"]
                or any(row["market_regime"] != "down" or row["signal_at"] <= report["quarter_fit_before_kst"]
                       or row["complete_at"] >= report["followup_cutoff_kst"] for row in clocks)
                or any(left["complete_at"] > right["timestamp"] for left, right in zip(clocks, clocks[1:]))
                or any(row["first_forecast"] <= row["fit_boundary"] or (row["latest_training_receipt"]
                       and row["latest_training_receipt"] >= row["fit_boundary"]) for row in report["fit_chronology"])):
            return {"source": source, "status": "source_mismatch"}
        results = {}
        for label, item in evidence.items():
            proof = item["confirmation"]
            matched = proof["matched_trade_count_and_cost"]
            results[label] = {"short_offers": item["short_offers"], "missing_at_55": item["missing_at_55"],
                              "highest_score": item["highest_score"],
                              "below_55_diagnostic": {key: item["below_55_diagnostic"][key] for key in ("n", "wins", "price_hits", "sum_net_pct")},
                              **{key: proof["funded"][key] for key in ("n", "wins", "sum_net_pct")},
                              "matched_n": matched["positions_per_arm"], "matched_net_delta": matched["net_delta_pct_points"],
                              "matched_losses_avoided": matched["losses_avoided"], "passes": proof["passes"],
                              "failed_checks": proof["failed_checks"]}
        return {"source": source, "status": report["status"], "inventory": report["inventory"], "down_short": results}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def direction_context_snapshot(directory, parent, study):
    name = f"score_entry_binance_candle_{study}.json"
    source = f"results/{name}"
    expected, comparison = {"major_market_direction": ({"major_contracts": ["ETH", "SOL", "BNB"]}, "matched_at_55_vs_btc"),
                            "local_price_paths": ({"lookback_days": 42, "nonoverlapping_reference_hours": 8}, "matched_at_55_vs_closed_endpoints"),
                            "regime_breadth_sensitivity": ({"removed_per_subset": 2, "minimum_breadth_contracts": 18, "minimum_breadth_panels": 96},
                                                           "matched_at_55_vs_reported_regime"),
                            "contract_outcome_feedback": ({"lookback_days": 180, "half_window_days": 90, "prior_weight": 24.},
                                                          "matched_at_55_vs_pooled_calibration"),
                            "peer_tail_direction": ({"lookback_days": 7, "minimum_peers": 18, "tail_multiple": 2.},
                                                    "matched_at_55_vs_regime_only")}[study]
    try:
        report = read_json(directory / name)
        proof = report["evidence"]
        fits, adaptive = proof["fit_timing"], proof["adaptive_six_hours"]
        fields = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
        files = tuple(f"score_entry_binance_candle_{ref}.json" for ref in DIRECTION_TRAINING_REFERENCES)
        feedback = proof["contract_feedback_chronology"] if study == "contract_outcome_feedback" else ()
        if study == "contract_outcome_feedback":
            files += VINTAGE_COST_REFERENCES
        if (report["status"] != "historical_validation" or any(report[key] != value for key, value in expected.items())
                or any(report[key] != parent[key] for key in fields)
                or any(report["sources"][ref] != sha256((directory / ref).read_bytes()).hexdigest() for ref in files)
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or fits[-1]["fit_before_kst"] != "2026-01-01T00:00:00"
                or any(row["latest_receipt_kst"] >= row["fit_before_kst"] for row in fits)
                or any(block["latest_receipt_kst"] >= block["review_at_kst"] for block in feedback)
                or len(adaptive["actions"]) != adaptive["positions"]["paid"]["n"]
                or any(action["sealed_review_at_kst"] >= action["signal_at"] or action["probability"] < action["cut"]
                       for action in adaptive["actions"])):
            return {"source": source, "status": "source_mismatch"}
        measures = ("nominees", "actual_direction_hits", "price_brier_nonflat", "admitted_at_55", "price_hits_at_55", "same_registered_entries")
        matched = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "price_hit_difference", "passes")
        outcomes = {}
        for key, models in proof["independent"].items():
            if key.count("/") >= 2:
                continue
            outcomes[key] = {}
            for name, row in models.items():
                summary = {field: row[field] for field in measures}
                for field in (comparison, "matched_at_55_vs_registered"):
                    if field in row:
                        summary[field] = {metric: row[field][metric] for metric in matched}
                outcomes[key][name] = summary
        veto = proof["registered_direction_veto"]
        veto_outcomes = {key: {gate: {**{field: row[field] for field in ("raw_at_55", "gated_at_55", "raw_entries_vetoed")},
                                     "same_count_at_55": {field: row["same_count_at_55"][field] for field in matched}}
                               for gate, row in variants.items()} for key, variants in veto["independent"].items() if "/" not in key}
        return {"source": source, "status": report["status"], **{key: report[key] for key in expected}, "fit": fits[-1],
                "coverage": proof["coverage"], "independent": outcomes, "passes_across_2026_calendars": proof["passes_across_2026_calendars"],
                **({"contract_confirmation": proof["contract_confirmation"]} if study == "contract_outcome_feedback" else {}),
                **({key: proof[key] for key in ("direction_by_peer_stress", "direction_by_peer_tail_balance")}
                   if study == "peer_tail_direction" else {}),
                "registered_direction_veto": {"cuts_frozen_before_2026": veto["cuts_frozen_before_2026"], "independent": veto_outcomes},
                "adaptive_six_hours": {**adaptive["positions"], "opportunity_clocks": adaptive["opportunity_clocks"],
                                       "confirmed_rules": sum(row["status"] == "confirmed" for row in adaptive["transitions"])}}
    except (OSError, IndexError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def local_move_confirmation_snapshot(directory, parent):
    name = "score_entry_binance_candle_local_move_confirmation.json"
    source = f"results/{name}"
    try:
        report = read_json(directory / name)
        proof = report["evidence"]
        fields = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        raw = (directory / "score_entry_binance_candle_local_price_paths.json").read_bytes()
        if (report["status"] != "historical_validation" or report["primary_sha256"] != sha256(raw).hexdigest()
                or any(report[key] != parent[key] for key in fields) or proof["candidate_cut"] != parent["score_floor"]
                or proof["minimum_same_move_probability"] != .55 or proof["lookback_days"] != 42
                or any(report["sources"][ref] != sha256((directory / ref).read_bytes()).hexdigest() for ref in VINTAGE_COST_REFERENCES)
                or sha256(json.dumps(proof, sort_keys=True, allow_nan=False).encode()).hexdigest() != report["evidence_sha256"]
                or not 0 <= proof["valid_closed_paths"] <= proof["score_eligible_nominees"] <= proof["nonoverlapping_nominees"]):
            return {"source": source, "status": "source_mismatch"}
        fields = ("candidate_cut", "minimum_same_move_probability", "lookback_days", "score_eligible_nominees", "valid_closed_paths", "calendar_counts")
        matched = ("fixed", "trial", "net_delta_pct_points", "losses_avoided", "price_hit_difference", "passes")
        return {"source": source, "status": report["status"], **{key: proof[key] for key in fields}, "outcomes": {
            name: {**{key: row[key] for key in ("raw_at_55", "gated_at_55", "raw_entries_vetoed")},
                   "same_count_at_55": {key: row["same_count_at_55"][key] for key in matched}}
            for name, row in proof["outcomes"].items()}}
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return {"source": source, "status": "not_available"}


def cross_section_direction_snapshot(root, paper):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_cross_section_direction.json"
    source = path.relative_to(root).as_posix()
    try:
        material = path.read_bytes()
        report = json.loads(material)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        parents = {"reference_quotes_sha256": "score_entry_binance_candle_raw_direction_independent_calendar.json",
                   "frozen_leaders_sha256": "score_entry_binance_candle_two_leader_replay.json"}
        if (any(report[key] != paper[key] for key in fields)
                or report["expanded_revision"] != paper.get("expanded_exit_paper", {}).get("revision")
                or any(sha256((directory / filename).read_bytes()).hexdigest() != report["sources"][key] for key, filename in parents.items())
                or sha256(json.dumps(report["plan"], sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        digest = sha256(material).hexdigest()
        analog = context_analog_snapshot(root, report, digest)
        rank = pair_rank_snapshot(root, report, digest)
        followthrough = nominee_direction_snapshot(root, report, rank, "trend_followthrough")
        followthrough_extension = followthrough_extension_snapshot(root, report, followthrough)
        admission = admission_walk_snapshot(root, report, followthrough_extension)
        refit = direction_refit_snapshot(directory, report)
        vintage_cost = vintage_cost_calibration_snapshot(directory, report, refit)
        capacity = capacity_cut_replay_snapshot(directory, report, vintage_cost)
        capacity_confirmation = capacity_confirmation_snapshot(directory, report, capacity)
        vintage_contracts = vintage_contract_selection_snapshot(directory, report, capacity_confirmation)
        refitted_pool = refitted_candidate_pool_snapshot(directory, report, vintage_contracts)
        quarterly = quarterly_refit_snapshot(directory, report, refitted_pool)
        minute_labels = minute_label_refit_snapshot(directory, report, quarterly)
        severity = severity_direction_snapshot(root, report, admission)
        break_even = direction_overlay_snapshot(root, report, severity, "funded_break_even_curve")
        return {"source": source, "exact_history": cross_section_exact_history_snapshot(root, report, digest),
                "funded_calibration": cross_section_funded_calibration_snapshot(root, report, digest),
                "monthly_funded": cross_section_monthly_funded_snapshot(root, report, digest),
                "extreme_2026": cross_section_extreme_snapshot(root, report, digest),
                "loss_risk": cross_section_scored_snapshot(root, report, digest, "loss_risk", "sealed_scores_2026",
                                                           ("large_loss_net_pct", "candidate_rules", "independent")),
                "peer_direction": cross_section_scored_snapshot(root, report, digest, "peer_direction", "independent_scores",
                                                                 ("universe", "fit", "independent")),
                "payoff": cross_section_scored_snapshot(root, report, digest, "payoff", "independent_scores",
                                                         ("fit_2025_nominees", "prior_rules_at_55", "independent")),
                "regime_models": cross_section_scored_snapshot(root, report, digest, "regime_models", "independent_scores",
                                                                ("prior_rules_at_55", "independent")),
                "lower_score": cross_section_scored_snapshot(root, report, digest, "lower_score", "plan",
                                                               ("funding_coverage", "calibration_diagnostic"), digest_field="seal_sha256"),
                "regime_nomination": regime_nomination_snapshot(root, report, digest),
                "regime_specialist_holdout": regime_specialist_holdout_snapshot(root, digest),
                "pair_rank": rank, "same_side_win_uplift": same_side_win_uplift_snapshot(root, report, rank),
                "pair_score_history": pair_score_history_snapshot(root, report, rank),
                "nominee_direction": nominee_direction_snapshot(root, report, rank),
                "trend_followthrough": followthrough, "followthrough_extension": followthrough_extension,
                "admission_walk": admission, "severity_direction": severity,
                "range_short_transfer": range_short_transfer_snapshot(root, report, followthrough_extension),
                "two_minute_direction": two_minute_direction_snapshot(root, report, severity),
                "funding_repricing": direction_overlay_snapshot(root, report, severity, "funding_repricing"),
                "closed_minute_path": direction_overlay_snapshot(root, report, severity, "closed_path",
                                                                 metadata={"input_minutes": 60, "bin_minutes": 5}),
                "funded_break_even_curve": break_even,
                "regime_input_drift": break_even_followup_snapshot(root, report, break_even, "regime_input_drift"),
                "factorized_probability_blend": break_even_followup_snapshot(root, report, break_even, "factorized_probability_blend"),
                "expanded_exact_training": break_even_followup_snapshot(root, report, break_even, "expanded_exact_training"),
                "post_funding_event": post_funding_event_snapshot(directory, report),
                "vintage_rank_transfer": vintage_rank_transfer_snapshot(directory, report),
                "direction_confidence": direction_confidence_snapshot(directory, report),
                "cost_headroom": cost_headroom_snapshot(directory, report),
                "major_market_direction": direction_context_snapshot(directory, report, "major_market_direction"),
                "local_price_paths": direction_context_snapshot(directory, report, "local_price_paths"),
                "local_move_confirmation": local_move_confirmation_snapshot(directory, report),
                "regime_breadth_sensitivity": direction_context_snapshot(directory, report, "regime_breadth_sensitivity"),
                "contract_outcome_feedback": direction_context_snapshot(directory, report, "contract_outcome_feedback"),
                "direction_model_weights": direction_model_weights_snapshot(directory, report),
                "peer_tail_direction": direction_context_snapshot(directory, report, "peer_tail_direction"),
                "cross_section_fresh_holds": cross_section_fresh_holds_snapshot(directory, report),
                "cross_section_long_coverage": cross_section_long_coverage_snapshot(directory, report),
                "absolute_cut_walk": absolute_cut_walk_snapshot(directory, report),
                "conditional_tail_walk": conditional_tail_walk_snapshot(directory, report),
                "cross_section_confirmed_exits": cross_section_confirmed_exits_snapshot(directory, report),
                "extreme_candidate_depth": extreme_candidate_depth_snapshot(directory, report),
                "cross_section_price_first": extreme_candidate_depth_snapshot(directory, report, all_regimes=True),
                "price_first_up_short_confirmation": price_first_up_short_confirmation_snapshot(directory, report),
                "entry_boundary_replay": entry_boundary_replay_snapshot(directory, report),
                "direction_refit": refit,
                "vintage_cost_calibration": vintage_cost,
                "capacity_cut_replay": capacity,
                "admission_order_fit": admission_order_fit_snapshot(directory, report, vintage_cost),
                "capacity_confirmation": capacity_confirmation,
                "vintage_contract_selection": vintage_contracts,
                "refitted_candidate_pool": refitted_pool,
                "replacement_loss_risk": replacement_loss_risk_snapshot(directory, report, refitted_pool),
                "quarterly_refit": quarterly,
                "minute_label_refit": minute_labels,
                "frozen_down_short_confirmation": frozen_down_short_confirmation_snapshot(directory, report, minute_labels),
                "contract_direction_replay": contract_direction_replay_snapshot(directory, report),
                "up_short_variance_extension": up_short_variance_extension_snapshot(directory, report),
                "local_veto_pending_confirmation": local_veto_pending_confirmation_snapshot(directory, report),
                "cost_consensus_transfer": cost_consensus_transfer_snapshot(directory, report),
                "low_raw_score_transfer": low_raw_score_transfer_snapshot(directory, report),
                "low_long_archive_attribution": low_long_archive_attribution_snapshot(directory, report),
                "minute_label_transfer": minute_label_transfer_snapshot(directory, report),
                "parallel_regime_confirmation": parallel_regime_confirmation_snapshot(directory, report),
                "residual_persistence": residual_persistence_snapshot(directory, report),
                "empirical_cost_coverage": empirical_cost_coverage_snapshot(directory, report),
                "disagreement_nomination": disagreement_nomination_snapshot(directory, report),
                "rolling_score_reliability": rolling_score_reliability_snapshot(directory, report),
                "market_lead_lag": market_lead_lag_snapshot(directory, report),
                "market_rank_transfer": market_rank_transfer_snapshot(directory, report),
                "direction_recovery": direction_recovery_snapshot(directory, report),
                "consensus_error": paired_direction_snapshot(directory, report, "consensus_error"),
                "paired_model_pool": paired_direction_snapshot(directory, report, "paired_model_pool"),
                "pool_score_calibration": paired_direction_snapshot(directory, report, "pool_score_calibration"),
                "pool_down_short_followup": pool_down_short_followup_snapshot(directory, report),
                "target_horizon_replay": target_horizon_snapshot(directory, report),
                "wide_horizon_replay": wide_horizon_snapshot(directory, report),
                "wide_horizon_followup": wide_horizon_followup_snapshot(directory, report),
                "wide_horizon_extension": wide_horizon_extension_snapshot(directory, report),
                "wide_horizon_vintage": wide_horizon_vintage_snapshot(directory, report),
                "wide_vintage_calibration": wide_vintage_calibration_snapshot(directory, report),
                "wide_clock_offsets": wide_clock_offsets_snapshot(directory, report),
                "wide_joint_outcomes": wide_joint_outcomes_snapshot(directory, report),
                "wide_consensus_contracts": wide_consensus_contracts_snapshot(directory, report),
                "wide_payoff_direction": wide_payoff_direction_snapshot(directory, report),
                "wide_early_year_transfer": wide_early_year_transfer_snapshot(directory, report),
                "context_analog_replay": analog, "contract_transfer": contract_transfer_snapshot(root, report, analog),
                "prefill_direction": prefill_direction_snapshot(root, report, analog),
                "horizon_direction": horizon_direction_snapshot(root, report, analog),
                "btc_factor": btc_factor_snapshot(root, report, analog),
                **{key: report[key] for key in ("status", "training", "earlier_rules", "prior_proxy_checks",
                                                                  "funding_coverage", "by_calendar") if key in report}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def native_direction_replay_snapshot(root, paper):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_native_direction_replay.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        parents = {"reference_quotes_sha256": "score_entry_binance_candle_raw_direction_independent_calendar.json",
                   "frozen_leaders_sha256": "score_entry_binance_candle_two_leader_replay.json",
                   "raw_price_report_sha256": "score_entry_binance_candle_funded_raw_price_direction.json"}
        if (any(report[key] != paper[key] for key in fields)
                or report["expanded_revision"] != paper.get("expanded_exit_paper", {}).get("revision")
                or any(sha256((directory / filename).read_bytes()).hexdigest() != report["sources"][key] for key, filename in parents.items())
                or sha256(json.dumps(report["plan"], sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        groups = report.get("by_calendar", {})
        matched = {cohort: {side: {state: {key: row["matched_trade_count_and_cost"][key] for key in
                                           ("positions_per_arm", "net_delta_pct_points", "losses_avoided", "omit_each_month")}
                                    for state, row in states.items()} for side, states in sides.items()}
                   for cohort, sides in report.get("same_count_comparisons", {}).items()}
        return {"source": source, "status": report["status"], "fit_by_side": report["fit_by_side"],
                "historical": report["historical"], "by_calendar": groups, "same_count_comparisons": matched,
                **{key: report[key] for key in ("actual_price_profiles",) if key in report},
                "funding_coverage": {key: report.get("funding_coverage", {}).get(key) for key in
                                     ("required_contract_clocks", "new_exact", "reused_exact", "missing_exact")}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def candidate_depth_price_replay_snapshot(root, paper):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_candidate_depth_price_replay.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        parents = {"reference_quotes_sha256": "score_entry_binance_candle_raw_direction_independent_calendar.json",
                   "two_leader_replay_sha256": "score_entry_binance_candle_two_leader_replay.json"}
        if (any(report[key] != paper[key] for key in fields)
                or report["expanded_revision"] != paper.get("expanded_exit_paper", {}).get("revision")
                or any(sha256((directory / filename).read_bytes()).hexdigest() != report["sources"][key] for key, filename in parents.items())
                or sha256(json.dumps(report["plan"], sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        def entry(row):
            return {**{key: row[key] for key in ("funded", "admitted_by_side", "replaced_contracts_on_admitted_clocks",
                                                "same_clock_direction_hits_added", "passes")},
                    "same_count_and_cost": {key: row["matched_trade_count_and_cost"][key] for key in
                                            ("positions_per_arm", "net_delta_pct_points", "losses_avoided", "omit_each_month")}}
        groups = {cohort: {state: {depth: {control: entry(result) for control, result in comparisons.items()}
                                   for depth, comparisons in depths.items()} for state, depths in states.items()}
                  for cohort, states in report.get("by_calendar", {}).items()}
        long_audit = report.get("long_score_audit", {})
        return {"source": source, "status": report["status"], "depths_per_side": report["depths_per_side"], "by_calendar": groups,
                "candidate_menu_by_calendar": report.get("candidate_menu_by_calendar", {}),
                "long_score_audit": {key: long_audit[key] for key in ("status", "by_calendar", "funding_coverage") if key in long_audit},
                "funding_coverage": {key: report.get("funding_coverage", {}).get(key) for key in
                                     ("required_contract_clocks", "new_exact", "reused_exact", "missing_exact")}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def prior_score_rate_replay_snapshot(root, paper):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_prior_score_rate_replay.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        parents = {"underlying_calendar_sha256": "score_entry_binance_candle_raw_direction_independent_calendar.json",
                   "monthly_scores_sha256": "score_entry_binance_candle_monthly_price_refresh_replay.json"}
        if (any(report[key] != paper[key] for key in fields)
                or report["expanded_revision"] != paper.get("expanded_exit_paper", {}).get("revision")
                or any(sha256((directory / filename).read_bytes()).hexdigest() != report["sources"][key] for key, filename in parents.items())
                or sha256(json.dumps(report["plan"], sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        def measured(row):
            return {**{key: row[key] for key in ("funded", "fixed_at_55", "by_side", "actual_price_directions", "passes")},
                    "same_count_and_cost": {key: row["matched_trade_count_and_cost"][key] for key in
                                            ("positions_per_arm", "net_delta_pct_points", "losses_avoided", "omit_each_month")}}
        groups = {cohort: {mode: {state: measured(data) for state, data in states.items()}
                           for mode, states in variants.items()} for cohort, variants in report.get("by_calendar", {}).items()}
        confirmed = {cohort: {"by_regime": {state: {"last_status": item["last_decision_by_regime"][state]["status"],
                                                   "transitions": item["transitions_by_regime"][state], "funded": row["funded"]}
                                            for state, row in item["by_regime"].items()}, "overall": measured(item["all"])}
                     for cohort, item in report.get("six_hour_settlement_confirmation", {}).items()}
        return {"source": source, "status": report["status"], "monthly_range_reference": report["monthly_range_reference"],
                "by_calendar": groups, "six_hour_settlement_confirmation": confirmed,
                **{key: report[key] for key in ("confirmation_scope",) if key in report}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def two_leader_replay_snapshot(root, paper):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_two_leader_replay.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        parents = {"earlier_hourly_report_sha256": "score_entry_binance_candle_funded_hourly_price_prior.json",
                   "reference_quotes_sha256": "score_entry_binance_candle_raw_direction_independent_calendar.json",
                   "earlier_candidate_selection_sha256": "score_entry_binance_candle_funded_raw_direction_candidate_selection.json"}
        if (any(report[key] != paper[key] for key in fields)
                or report["expanded_revision"] != paper.get("expanded_exit_paper", {}).get("revision")
                or any(sha256((directory / filename).read_bytes()).hexdigest() != report["sources"][key] for key, filename in parents.items())
                or sha256(json.dumps(report["plan"], sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        groups = {}
        for calendar, states in report.get("by_calendar", {}).items():
            groups[calendar] = {}
            for state, stats in states.items():
                groups[calendar][state] = {"native_leader_opportunities": stats["native_leader_opportunities"],
                    **{name: {**{key: item[key] for key in ("funded", "admitted_by_side", "identical_clock_pairs",
                                    "replaced_contracts_on_admitted_clocks", "same_clock_direction_hits_added", "passes")},
                              "same_count": {key: item["matched_trade_count_and_cost"][key] for key in
                                             ("positions_per_arm", "net_delta_pct_points", "losses_avoided", "omit_each_month")}}
                       for name, item in stats.items() if "funded" in item}}
        return {"source": source, "status": report["status"], "earlier_rule": report["earlier_rule"], "by_calendar": groups,
                "funding_coverage": {key: report.get("funding_coverage", {}).get(key) for key in
                                     ("requested_contracts", "reused_contracts", "new_verified_contracts", "missing_contracts")}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def long_mid_atr_replay_snapshot(root, paper):
    directory = root / "results"
    path = directory / "score_entry_binance_candle_long_mid_atr_replay.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        sources = {"reference": "score_entry_binance_candle_raw_direction_independent_calendar.json",
                   "specialist": "score_entry_binance_candle_funded_joint_price_side_specialists.json",
                   "pressure": "score_entry_binance_candle_funded_side_pressure_and_volatility.json"}
        if (any(report[key] != paper[key] for key in fields)
                or report["expanded_revision"] != paper.get("expanded_exit_paper", {}).get("revision")
                or any(sha256((directory / filename).read_bytes()).hexdigest() != report["sources"][key]
                       for key, filename in sources.items())
                or sha256(json.dumps(report["plan"], sort_keys=True, allow_nan=False).encode()).hexdigest() != report["seal_sha256"]):
            return {"source": source, "status": "source_mismatch"}
        groups = {cohort: {state: {key: metrics[key] for key in (
            "missing_exact", "long_at_40", "long_with_middle_atr", "middle_atr_price_direction", "unfiltered_at_same_count",
            "same_count_delta_pct_points", "same_count_losses_avoided", "same_count_net_delta_omit_each_month")}
            for state, metrics in states.items()} for cohort, states in report.get("by_calendar", {}).items()}
        return {"source": source, "status": report["status"], "long_score_floor": report["admission_floor"],
                "by_calendar": groups, "observational_candidate": True}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"source": source, "status": "not_available"}


def universe_protective_exit_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_universe_protective_exits.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}
        plan = report["plan"]
        result = {"status": report["status"], "source": path.relative_to(root).as_posix(), "seal_sha256": report["seal_sha256"],
                  "prior_positions": len(plan["prior_clocks_kst"]), "validation_admissions": {name: len(clocks) for name, clocks in plan["validation_clocks_kst"].items()}}
        if "heldout_results" not in report:
            return result

        def summary(item):
            paid = item["pessimistic_funding"]["verified"]
            return {**{key: paid[key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                    **{key: item[key] for key in ("increment_vs_fixed_net_pct", "severe_losses_avoided", "passes_all_criteria")},
                    "score_order_pct": item["costed_score_order"]["score_order_pct"]}

        def scope(book):
            return {"fixed_4h": {**summary(book["fixed_4h_score_evidence"]),
                                  "passes_fixed_4h_target": book["fixed_4h_score_evidence"]["passes_fixed_4h_target"]},
                    "prior_selected_exit": summary(book["prior_selected_exit"]),
                    "fixed_exit_recipes": {method: summary(item) for method, item in book["fixed_exit_recipes"].items()}}

        return {**result, "verified_positions": report["verified_positions"], "earlier_exit_choices": report["earlier_exit_choices"],
                "protective_exits_passing_by_regime": report["protective_exits_passing_by_regime"],
                "four_hour_score_and_protective_exit_passing_by_regime": report["four_hour_score_and_protective_exit_passing_by_regime"],
                "by_score": {name: {sample: {"all": scope(item["all"]), "by_regime": {state: scope(book) for state, book in item["by_regime"].items()}}
                                    for sample, item in samples.items()} for name, samples in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def universe_paired_switch_snapshot(root, paper, study="universe_paired_switch"):
    path = root / "results" / f"score_entry_binance_candle_funded_{study}.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}
        details = {key: report[key] for key in ("calendar_availability", "funding_coverage", "previous_pair_support", "previous_switches") if key in report}
        base = {"status": report["status"], "source": path.relative_to(root).as_posix(), **details}
        if "heldout_results" not in report:
            return base

        def scores(items):
            return {name: {**{key: result["selected"]["verified"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                           "net_delta_pct_on_fixed_clocks": result["delta_net_pct"], "changed_contract": result["changed_contract"],
                           "score_order_pct": result["score_order"]["score_order_pct"], "passed": result["passed"]}
                    for name, result in items.items()}

        return {**base, "training": report["training"]["time"],
                "pair_support_by_regime": report["training"]["context"], "test_clocks": report["test_clocks"],
                "blocked_by_earlier_support": len(report.get("blocked_by_earlier_support", [])),
                "passes_all_eligible_samples_by_regime": report["passes_all_eligible_samples_by_regime"],
                "by_scope": {scope: {"all": scores(group["all"]), "by_regime": {state: scores(book) for state, book in group["by_regime"].items()}}
                             for scope, group in report["heldout_results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def direction_comparison_snapshot(paired):
    def direction_results(item):
        fields = ("n", "wins", "win_pct", "mean_net_pct")
        ordering = item["score_order"]
        return {**{key: item[key] for key in ("admitted", "also_admitted_by_original", "unverified", "awaiting_four_hours",
                                             "net_delta_pct", "passes_forward_validation")},
                **{side: {key: item[side]["verified"][key] for key in fields} for side in ("original_direction", "expanded_direction")},
                "expanded_win_score_order_pct": ordering["score_order_pct"],
                "score_order_comparable_positions": ordering["comparable_positions"], "score_order_win_loss_pairs": ordering["win_loss_pairs"]}

    return {**{key: paired[key] for key in ("sealed_pairs", "changed_forecasts", "verified_pairs")},
            "all_admissions": direction_results(paired["all_admissions"]),
            "changed_direction_admissions": direction_results(paired["changed_direction_admissions"]),
            "changed_direction_by_regime": {state: direction_results(item) for state, item in paired["changed_direction_by_regime"].items()}}


def unrecorded_direction_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_unrecorded_direction.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded_revision = paper.get("expanded_exit_paper", {}).get("revision")
        if (any(report[key] != paper[key] for key in fields)
                or (expanded_revision is not None and expanded_revision != report["expanded_revision"])):
            return {"status": "source_mismatch"}
        snapshot = {"status": report["status"], "source": path.relative_to(root).as_posix(), "scored_clocks": report["scored_clocks"],
                    "availability": report["calendar_availability"], "seal_sha256": report["seal_sha256"]}
        if "all" in report:
            snapshot.update({"qualified_regimes": report["qualified_regimes"], "coverage": report["funding_coverage"]["exact_funding"],
                             "all": direction_comparison_snapshot(report["all"]),
                             "half_years": {name: direction_comparison_snapshot(item)["changed_direction_admissions"]
                                            for name, item in report["half_years"].items()}})
        return snapshot
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def extreme_direction_replay_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_extreme_direction_replay.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if any(report[key] != paper[key] for key in fields):
            return {"status": "source_mismatch"}
        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "cutoff_kst": report["cutoff_kst"],
                "remaining_extreme_hours": report["remaining_extreme_hours"], "passes_both_sources_by_regime": report["passes_both_sources_by_regime"],
                "by_source": {name: {"known_clocks": item["known_clocks"], "direction_comparison": direction_comparison_snapshot(item["disagreements"])}
                              for name, item in report["results"]["by_source"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def extreme_score_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_2026_extreme_scores.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        expanded = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (expanded is not None and expanded != report["expanded_revision"]):
            return {"status": "source_mismatch"}
        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "calendar_availability": report["calendar_availability"],
                "by_regime": {state: {"funded_positions": item["funded_positions"], "origins": item["origins"],
                                      "passes_both_halves": item["passes_both_halves"],
                                      "at_55": {method: funded_score_outcome(evidence) for method, evidence in item["fixed"].items()}}
                              for state, item in report["by_regime"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def disagreement_calibration_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_disagreement_calibration.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if any(report[key] != paper[key] for key in fields):
            return {"status": "source_mismatch"}
        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "earlier_disagreements": report["earlier_disagreements"],
                "latest_calibration_exit_kst": report["latest_calibration_exit_kst"], "pooled_raw_score_cut": report["pooled_raw_score_cut"],
                "regime_side_cut": {state: {side: cell["cut"] for side, cell in rules.items()} for state, rules in report["regime_side_cut"].items()},
                "passes_all_samples": report["passes_all_samples"], "passes_all_samples_by_regime": report["passes_all_samples_by_regime"],
                "by_scope": {scope: {method: direction_comparison_snapshot(item)["changed_direction_admissions"]
                                     for method, item in strategies.items()} for scope, strategies in report["results"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def adaptive_threshold_replay_snapshot(root, paper, study="adaptive_threshold_replay"):
    path = root / "results" / f"score_entry_binance_candle_funded_{study}.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        current = paper.get("expanded_exit_paper", {}).get("revision")
        if any(report[key] != paper[key] for key in fields) or (current is not None and current != report["expanded_revision"]):
            return {"status": "source_mismatch"}

        def stats(item):
            values = item["paid"]
            return {**{key: values[key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                    "score_order_pct": item["score_order"]["score_order_pct"], "passes_forward_validation": item["passes_forward_validation"]}

        details = {key: report[key] for key in ("additional_2025_seed", "passes_all_samples_by_regime") if key in report}
        return {"status": report["status"], "source": path.relative_to(root).as_posix(), "passes_all_samples": report["passes_all_samples"], **details,
                "by_scope": {scope: {name: {"seed_clocks": arm["seed_clocks"], "test_clocks": arm["test_clocks"],
                                              "first_candidate_rule": arm.get("first_candidate_rule"), "first_qualified_rule": arm["first_qualified_rule"],
                                              "first_admitted": arm["first_admitted"],
                                              "adaptive": stats(arm["adaptive"]["overall"]),
                                              "fixed": {policy: stats(item) for policy, item in arm["fixed_policies"].items()}}
                                     for name, arm in modes.items()} for scope, modes in report["by_scope"].items()}}
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def earlier_unrecorded_replay_snapshot(root, paper):
    path = root / "results" / "score_entry_binance_candle_funded_2025_unrecorded_replay.json"
    try:
        report = read_json(path)
        fields = ("revision", "score_floor", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
        if any(report[key] != paper[key] for key in fields):
            return {"status": "source_mismatch"}
        snapshot = {"status": report["status"], "source": path.relative_to(root).as_posix(), "fit_cutoff_kst": report["fit_cutoff_kst"],
                    "calendar_availability": report["calendar_availability"], "scored_clocks": report["scored_clocks"],
                    "selected_positions": len(report["plan"]["selected"])}
        if "results" in report:
            snapshot.update({"verified_positions": report["verified_positions"], "passes_both_halves": report["passes_both_halves"],
                             "passes_both_halves_by_regime": report.get("passes_both_halves_by_regime", {}),
                             "by_period": {period: {model: funded_score_outcome(item) for model, item in result["fixed_floor"].items()}
                                           for period, result in report["results"].items()}})
        return snapshot
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return {"status": "not_available"}


def expanded_exit_paper_snapshot(observer):
    snapshot = {"status": observer.get("status", "not_registered")}
    if snapshot["status"] in ("awaiting_candidates", "collecting_outcomes"):
        fields = ("revision", "registered_at_kst", "sealed_forecasts", "reserved_positions", "scan", "awaiting_four_hours",
                  "verified_candidates", "verified_reserved_positions", "awaiting_verified_funding", "earlier_exit_recipe_passed", "policies")
        snapshot.update({key: observer[key] for key in fields})

        def outcomes(item):
            return {name: {**{key: report["pessimistic_funding"]["verified"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                           "passes_forward_validation": report["passes_forward_validation"], "early_closes": report["earlier_exits"]}
                    for name, report in item["by_policy"].items()}

        snapshot["all"] = outcomes(observer["all"])
        snapshot["by_regime"] = {state: outcomes(result) for state, result in observer["by_regime"].items()}
        paired = observer.get("direction_comparison")
        if paired:
            snapshot["direction_comparison"] = direction_comparison_snapshot(paired)
        adaptive = observer.get("adaptive_thresholds")
        if adaptive and adaptive.get("status") == "observing":
            def adaptive_outcome(item):
                return {**{key: item[key] for key in ("admitted", "awaiting_four_hours", "unverified", "passes_forward_validation")},
                        "paid": {key: item["paid"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                        "score_order_pct": item["score_order"]["score_order_pct"]}

            def regime_outcome(item):
                result = {"last_decision": item["last_decision"], **adaptive_outcome(item)}
                if "verification_progress" in item:
                    progress = item["verification_progress"]
                    result["verification_progress"] = {**progress, "fixed_floor_models": {
                        name: {**{key: model[key] for key in ("eligible_positions", "awaiting_four_hours", "unverified_positions", "settled_months",
                                                              "passes_forward_validation")},
                               "paid": {key: model["paid"][key] for key in ("n", "wins", "win_pct", "mean_net_pct")},
                               "score_order_pct": model["score_order"]["score_order_pct"]}
                        for name, model in progress["fixed_floor_models"].items()}}
                return result

            verification = {key: adaptive[key] for key in ("verification_as_of_kst", "minimum_confirmation_positions", "minimum_confirmation_months")
                            if key in adaptive}
            snapshot["adaptive_thresholds"] = {"status": "observing", "decisions_before_fill": adaptive["decisions_before_fill"],
                                                **verification, "overall": adaptive_outcome(adaptive["overall"]),
                                                "by_regime": {state: regime_outcome(item) for state, item in adaptive["by_regime"].items()}}
        elif adaptive:
            snapshot["adaptive_thresholds"] = adaptive
        risk = observer.get("paid_loss_veto")
        if risk:
            snapshot["paid_loss_veto"] = risk
    return snapshot


def return_settlement_snapshot(root, paper, observed):
    joint = (paper.get("calibrated_universe_paper") or {}).get("joint_direction_shadow") or {}
    observer = joint.get("return_scale_observer") or {}
    if not observer.get("revision"):
        return {"status": "not_registered"}
    files = (root / "results" / "verification").glob("binance_return_settlement_????-??-??.json")
    for path in sorted(files, reverse=True):
        try:
            audit = read_json(path)
            if (audit["status"] != "verified" or audit["revision"] != observer["revision"]
                    or audit["joint_revision"] != joint["revision"]
                    or any(audit[key] != paper[key] for key in ("hold_minutes", "fee_per_side", "slippage_per_side"))):
                continue
            timestamps = (datetime.fromisoformat(audit[key]) for key in
                          ("complete_at_kst", "payout_verified_at_kst", "observed_at_kst"))
            completed, priced, checked = (stamp.replace(tzinfo=KST) if stamp.tzinfo is None else stamp for stamp in timestamps)
            if not completed <= priced <= checked <= observed:
                continue
            highest = audit["highest_score"]
            if (len(audit["funded_actions"]) != 4 or not 0 <= highest["probability"] <= 1
                    or not math.isfinite(highest["net_pct"])
                    or audit["highest_score_meets_55"] != (highest["probability"] >= paper["score_floor"])):
                continue
            fields = ("status", "revision", "signal_at_kst", "complete_at_kst", "payout_verified_at_kst",
                      "observed_at_kst", "highest_score_meets_55")
            return {**{key: audit[key] for key in fields}, "source": path.relative_to(root).as_posix(),
                    "verified_action_quotes": len(audit["funded_actions"]),
                    "highest_score": {key: highest[key] for key in ("contract", "direction", "probability", "net_pct")}}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return {"status": "awaiting_independent_settlement"}


def calibrated_four_hour_snapshot(root, slot, outcome):
    path = root / "results" / "score_entry_binance_candle_calibrated_paper.json"
    source = path.relative_to(root).as_posix()
    try:
        report = read_json(path)
        observed = datetime.fromisoformat(report["observed_at_kst"])
        observed = observed.replace(tzinfo=KST) if observed.tzinfo is None else observed.astimezone(KST)
        regimes = {state: {**outcome(item["admitted"]), "published_signals": item["published_signals"],
                           "win_loss_pairs": item["score_order"]["win_loss_pairs"],
                           "winning_score_higher_pct": item["score_order"]["score_order_pct"]}
                   for state, item in report["market_regimes"].items()}
        paired = report.get("liquidity_comparison", {})
        liquidity = {"status": paired.get("status", "not_registered")}
        if liquidity["status"] == "registered":
            liquidity["revision"] = paired["revision"]
            liquidity["by_regime"] = {state: {
                **{key: item.get(key) for key in ("baseline_admissions", "paired_before_entry", "matched_funded_count",
                                                  "unpaired_baseline", "changed_contract", "net_delta_pct", "losses_avoided",
                                                  "passes_realized_55_and_positive_net_after_omissions")},
                "before_win_pct": item["before"]["verified"].get("win_pct"),
                "after_win_pct": item["after"]["verified"].get("win_pct"),
                "after_total_net_pct": item["after"]["verified"].get("sum_net_pct")}
                for state, item in paired["by_regime"].items()}
        btc = report.get("btc_payoff_comparison", {})
        btc_comparison = {"status": btc.get("status", "not_registered")}
        if btc_comparison["status"] == "registered":
            btc_comparison.update({key: btc[key] for key in ("revision", "original_published", "paired_before_fill",
                                                            "paired_funded_count", "score_order")})
            btc_comparison["direction_replay"] = btc_direction_replay_snapshot(root, btc)
            btc_comparison["by_regime"] = {state: {policy: outcome(sample) for policy, sample in policies.items()}
                                           for state, policies in btc["by_regime"].items()}
            direction = btc.get("direction_audit", {})
            btc_comparison["direction_audit"] = {"status": direction.get("status", "not_available")}
            if direction.get("status") == "observing":
                comparison = btc_comparison["direction_audit"]
                comparison.update({key: direction[key] for key in (
                    "published_both_heads", "legacy_single_head_clocks", "disjoint_clocks")})
                comparison["by_regime"] = {state: {key: item[key] for key in (
                    "exact_funded_clocks", "btc_direction_changes", "direction_changes_at_55", "original_net",
                    "btc_direction_net", "btc_direction_net_at_55", "original_forecast", "btc_forecast",
                    "original_score_order", "btc_score_order")}
                    for state, item in direction["by_regime"].items()}
            adaptive = btc.get("adaptive", {})
            btc_comparison["adaptive"] = {"status": adaptive.get("status", "not_registered")}
            if adaptive.get("status") == "observing":
                btc_comparison["adaptive"].update({key: adaptive[key] for key in (
                    "decisions_before_fill", "admitted", "latest_by_regime_and_side")})
                btc_comparison["adaptive"]["by_regime"] = {state: outcome(item) for state, item in adaptive["by_regime"].items()}
        directional = report.get("liquid_direction_comparison", {})
        side_comparison = {"status": directional.get("status", "not_available"),
                           "historical_replay": liquid_direction_replay_snapshot(root, report)}
        if side_comparison["status"] == "observing":
            side_comparison["scan"] = directional["scan"]["status"]
            side_comparison["by_regime"] = {state: {**{key: item[key] for key in (
                "sealed_same_clock", "disjoint_same_clock", "funded_same_clock", "different_contract_same_clock",
                "both_above_floor_funded_clocks", "long_minus_short_funded_net_pct", "long_minus_short_both_above_floor_net_pct")},
                "arms": {side: {name: outcome(arm[name]) for name in ("all", "matched", "above_floor")} | {"score_order": arm["score_order"]}
                         for side, arm in item["arms"].items()}}
                for state, item in directional["by_regime"].items()}
        break_even = report.get("break_even_comparison", {})
        break_even_comparison = {"status": break_even.get("status", "not_registered")}
        if break_even_comparison["status"] == "observing":
            break_even_comparison.update({key: break_even[key] for key in ("qualified_parent_clocks", "sealed_break_even_clocks")})
            break_even_comparison["scan"] = break_even["scan"]
            break_even_comparison["disjoint_archive_passed"] = break_even.get("disjoint_archive_passed")
            break_even_comparison["historical_error"] = break_even_error_snapshot(root, btc)
            for name in ("original_55", "positive_expectancy"):
                break_even_comparison[name] = outcome(break_even[name])
        pressure = report.get("market_pressure_comparison", {})
        pressure_observer = {"status": pressure.get("status", "not_available")}
        if pressure_observer["status"] == "observing":
            pressure_observer.update({"paired_pressure_clocks": pressure["paired_pressure_clocks"], "scan": pressure["scan"],
                                      "by_regime_side": {context: {name: outcome(record) for name, record in policies.items()}
                                                         for context, policies in pressure["by_regime_side"].items()}})
        book = report.get("order_book_comparison", {})
        book_observer = {"status": book.get("status", "not_available"), "historical_replay": order_book_replay_snapshot(root, report),
                         "depth_persistence_replay": order_book_persistence_snapshot(root, report)}
        if book_observer["status"] == "observing":
            book_observer.update({key: book[key] for key in ("scan", "levels_per_side", "mid_band_bps_per_side",
                                                            "snapshots", "signal_clocks")})
            book_observer["by_regime_side"] = {context: {
                "eligible_positions": item["eligible_positions"], "positions_with_order_book": item["positions_with_order_book"],
                "outcomes_with_order_book": outcome(item["outcomes_with_order_book"]), "win_loss_order": item["win_loss_order"]}
                for context, item in book["by_regime_side"].items()}
        return {"source": source, "revision": report["revision"], "status": report["scan"]["status"],
                "observed_at_kst": observed.isoformat(), "same_review_slot": slot <= observed < slot + timedelta(hours=INTERVAL_HOURS),
                "score_floor": report["score_floor"], "hold_hours": report["hold_minutes"] / 60,
                "published_before_fill": report["published_before_fill"], "by_regime": regimes,
                "market_observation_coverage": report.get("market_observation_coverage", {"status": "awaiting_first_hour"}),
                "return_settlement_audit": return_settlement_snapshot(root, report, observed),
                "liquidity_comparison": liquidity, "btc_payoff_comparison": btc_comparison,
                "liquid_direction_comparison": side_comparison, "break_even_comparison": break_even_comparison,
                "market_pressure_comparison": pressure_observer, "order_book_comparison": book_observer,
                "extreme_liquid_calendar": extreme_liquid_calendar_snapshot(root, report),
                "top_trader_concentration": top_trader_concentration_snapshot(root, report),
                "account_tail_gate": account_tail_gate_snapshot(root, report),
                "label_transition": label_transition_snapshot(root, report),
                "expanded_label_training": expanded_label_training_snapshot(root, report),
                "expanded_entry_exits": expanded_entry_exits_snapshot(root, report),
                "expanded_entry_exits_monthly_prior": expanded_entry_exits_snapshot(root, report, monthly=True),
                "factorized_score": funded_entry_score_snapshot(root, report, "factorized_score"),
                "training_similarity": funded_entry_score_snapshot(root, report, "training_similarity"),
                "proposal_label_training": funded_entry_score_snapshot(root, report, "proposal_label_training"),
                "2025_label_training": funded_entry_score_snapshot(root, report, "2025_label_training"),
                "paid_loss_veto": funded_loss_veto_snapshot(root, report),
                "exact_payoff_bands": funded_entry_score_snapshot(root, report, "exact_payoff_bands"),
                "exact_residual_score": funded_entry_score_snapshot(root, report, "exact_residual_score"),
                "expanded_score_blend": expanded_score_blend_snapshot(root, report),
                "expanded_pair_selection": expanded_pair_selection_snapshot(root, report),
                "expanded_universe": expanded_universe_snapshot(root, report),
                "universe_calibration": universe_calibration_snapshot(root, report),
                "universe_disjoint_validation": universe_disjoint_validation_snapshot(root, report),
                "directional_calibration": directional_calibration_snapshot(root, report),
                "directional_rescore": directional_rescore_snapshot(root, report),
                "contract_calibration": contract_calibration_snapshot(root, report),
                "direction_and_cost": direction_and_cost_snapshot(root, report),
                "direction_pair_choice": direction_pair_choice_snapshot(root, report),
                "extreme_direction_pair_training": extreme_direction_pair_training_snapshot(root, report),
                "direction_pair_stops": direction_pair_stops_snapshot(root, report),
                "direction_tail_budget": direction_tail_budget_snapshot(root, report),
                "direction_market_context": direction_market_context_snapshot(root, report),
                "four_action_choice": four_action_choice_snapshot(root, report),
                "four_action_calibration": four_action_calibration_snapshot(root, report),
                "prefill_flow": prefill_flow_snapshot(root, report),
                "joint_opportunity": joint_opportunity_snapshot(root, report),
                "joint_viability": joint_opportunity_snapshot(root, report, name="joint_viability"),
                "joint_combination": joint_opportunity_snapshot(root, report, name="joint_combination"),
                "joint_rerank": joint_opportunity_snapshot(root, report, name="joint_rerank"),
                "joint_viability_paper": joint_viability_paper_snapshot(report),
                "joint_exclusive_direction": joint_exclusive_direction_snapshot(root, report),
                "joint_2024_transfer": joint_exclusive_direction_snapshot(root, report, name="joint_2024_transfer"),
                "joint_reliability": joint_exclusive_direction_snapshot(root, report, name="joint_reliability"),
                "joint_regime_phase": joint_exclusive_direction_snapshot(root, report, name="joint_regime_phase"),
                "joint_carry": joint_exclusive_direction_snapshot(root, report, name="joint_carry"),
                "joint_disagreement": joint_exclusive_direction_snapshot(root, report, name="joint_disagreement"),
                "joint_disagreement_paper": joint_disagreement_paper_snapshot(report),
                "rank_two_replay": rank_two_replay_snapshot(root, report),
                "rank_two_switch": rank_two_switch_snapshot(root, report),
                "rank_depth": funded_study_snapshot(root, report, "rank_depth"),
                "peer_direction": funded_study_snapshot(root, report, "peer_direction"),
                "return_scale": funded_study_snapshot(root, report, "return_scale"),
                "admission_recalibration": funded_study_snapshot(root, report, "admission_recalibration"),
                "clock_ranking": funded_study_snapshot(root, report, "clock_ranking"),
                "month_robust_ranking": funded_study_snapshot(root, report, "month_robust_ranking"),
                "nomination_calibration": funded_study_snapshot(root, report, "nomination_calibration"),
                "direction_blend": funded_study_snapshot(root, report, "direction_blend"),
                "closed_path": funded_study_snapshot(root, report, "closed_path"),
                "direction_training_window": funded_study_snapshot(root, report, "direction_training_window"),
                "training_payoff_gate": funded_study_snapshot(root, report, "training_payoff_gate"),
                "candidate_opportunity": funded_study_snapshot(root, report, "candidate_opportunity"),
                "regime_score_feedback": funded_study_snapshot(root, report, "regime_feedback"),
                "direction_analogs": funded_study_snapshot(root, report, "direction_analogs"),
                "direction_lag": funded_study_snapshot(root, report, "direction_lag"),
                "raw_price_direction": funded_study_snapshot(root, report, "raw_price_direction"),
                "raw_direction_independent_calendar": independent_price_direction_snapshot(root, report),
                "capped_price_expectancy": funded_study_snapshot(root, report, "capped_price_expectancy"),
                "raw_direction_regime_interactions": funded_study_snapshot(root, report, "raw_direction_regime_interactions"),
                "raw_direction_admission_attribution": funded_study_snapshot(root, report, "raw_direction_admission_attribution"),
                "joint_price_and_win": funded_study_snapshot(root, report, "joint_price_and_win"),
                "joint_price_and_win_replay": joint_price_and_win_replay_snapshot(root, report),
                "hourly_price_prior": funded_study_snapshot(root, report, "hourly_price_prior"),
                "hourly_price_prior_replay": joint_price_and_win_replay_snapshot(root, report, hourly_prior=True),
                "hourly_prior_nomination_calibration": funded_study_snapshot(root, report, "hourly_prior_nomination_calibration"),
                "two_leader_replay": two_leader_replay_snapshot(root, report),
                "candidate_depth_price_replay": candidate_depth_price_replay_snapshot(root, report),
                "native_direction_replay": native_direction_replay_snapshot(root, report),
                "cross_section_direction": cross_section_direction_snapshot(root, report),
                "ex_contract_breadth": funded_study_snapshot(root, report, "ex_contract_breadth"),
                "ex_contract_breadth_replay": joint_price_and_win_replay_snapshot(root, report, study="ex_contract_breadth"),
                "monthly_price_refresh_replay": joint_price_and_win_replay_snapshot(root, report, study="monthly_price_refresh"),
                "prior_score_rate_replay": prior_score_rate_replay_snapshot(root, report),
                "move_size": funded_study_snapshot(root, report, "move_size"),
                "move_size_replay": joint_price_and_win_replay_snapshot(root, report, study="move_size"),
                "closed_taker_direction": funded_study_snapshot(root, report, "closed_taker_direction"),
                "closed_taker_direction_replay": joint_price_and_win_replay_snapshot(root, report, study="closed_taker_direction"),
                "btc_positioning_direction": funded_study_snapshot(root, report, "btc_positioning_direction"),
                "btc_positioning_direction_replay": joint_price_and_win_replay_snapshot(root, report, study="btc_positioning_direction"),
                "joint_price_side_specialists": funded_study_snapshot(root, report, "joint_price_side_specialists"),
                "side_pressure_and_volatility": funded_study_snapshot(root, report, "side_pressure_and_volatility"),
                "long_mid_atr_replay": long_mid_atr_replay_snapshot(root, report),
                "raw_direction_candidate_selection": funded_study_snapshot(root, report, "raw_direction_candidate_selection"),
                "return_regime_phase": funded_study_snapshot(root, report, "return_regime_phase"),
                "return_tail_veto": funded_study_snapshot(root, report, "return_tail_veto"),
                "selected_direction": funded_study_snapshot(root, report, "selected_direction"),
                "regime_coverage": funded_study_snapshot(root, report, "regime_coverage"),
                "joint_policy_replay": funded_study_snapshot(root, report, "joint_policy_replay"),
                "universe_expected_net": universe_expected_net_snapshot(root, report),
                "universe_protective_exits": universe_protective_exit_snapshot(root, report),
                "universe_paired_switch": universe_paired_switch_snapshot(root, report),
                "extreme_paired_training": universe_paired_switch_snapshot(root, report, "extreme_paired_training"),
                "unrecorded_direction": unrecorded_direction_snapshot(root, report),
                "extreme_direction_replay": extreme_direction_replay_snapshot(root, report),
                "2026_extreme_scores": extreme_score_snapshot(root, report),
                "disagreement_calibration": disagreement_calibration_snapshot(root, report),
                "adaptive_threshold_replay": adaptive_threshold_replay_snapshot(root, report),
                "enlarged_seed_threshold_replay": adaptive_threshold_replay_snapshot(root, report, "enlarged_seed_threshold_replay"),
                "unrecorded_2025_replay": earlier_unrecorded_replay_snapshot(root, report),
                "expanded_exit_paper": expanded_exit_paper_snapshot(report.get("expanded_exit_paper", {})),
                "calibrated_universe_paper": report.get("calibrated_universe_paper", {"status": "not_registered"})}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return {"source": source, "status": "unavailable", "detail": type(error).__name__}


def resume_timed_out_review(root, result, strategy_path, pending_path):
    try:
        return review(root, result, strategy_path, pending_path)
    except ReviewAgentTimeout as error:
        print(f"{error}; resuming the saved review without rerunning the backtest", flush=True)
        return review(root, result, strategy_path, pending_path)


def has_pinned_review_result(root, result):
    if "binance_funded_four_hour_paper" not in result:
        return False
    try:
        proposal = read_json(root / "discussion" / "claude_to_gpt.json")
        account = (result.get("loss_cases") or {}).get("account_refresh")
        if (proposal.get("run_id") != result["run_id"] or proposal.get("cut") not in {row["cut"] for row in result["candidates"]}
                or not {"entry_rule", "loss_analysis", "auto_entry_losses"} <= proposal.keys()
                or (account is not None and proposal.get("account_refresh") != account)):
            return False
        return proposal.get("return_review_basis") == return_review_basis(review_result_evidence(result))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


def run(root, now, simulate_only):
    if not simulate_only:
        maintain_discussion_archive(root, now)
    results = root / "results"
    strategy_path = root / STRATEGY_FILE
    pending_path = results / ".pending-strategy.json"
    publish_deferred = False
    if not simulate_only and pending_path.exists():
        try:
            apply_pending(root, strategy_path, pending_path)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            print(f"Strategy publication is pending: {error}", file=sys.stderr, flush=True)
            publish_deferred = True
    day = now.date().isoformat()
    slot = now.replace(hour=now.hour // INTERVAL_HOURS * INTERVAL_HOURS,
                       minute=0, second=0, microsecond=0)
    run_id = slot.isoformat(timespec="minutes")
    result_path = results / f"{day}.json"
    daily = read_json(result_path) if result_path.exists() else {"date": day, "runs": {}}
    if "runs" not in daily:
        saved = datetime.fromtimestamp(result_path.stat().st_mtime, KST)
        prior_slot = slot.replace(hour=saved.hour // INTERVAL_HOURS * INTERVAL_HOURS)
        prior_id = prior_slot.isoformat(timespec="minutes")
        daily = {"date": day, "runs": {prior_id: {**daily, "run_id": prior_id}}}
        write_json(result_path, daily)
    is_new = run_id not in daily["runs"]
    if is_new:
        profile = server_profile(root)
        strategy = read_json(strategy_path) if strategy_path.exists() else {}
        baseline = profile["baseline_cut"]
        allowed_cuts = (*COMPARISON_CUTS, baseline)
        cut = strategy["cut"] if strategy.get("server_profile") == profile else baseline
        rule = strategy.get("entry_rule", DEFAULT_RULE)
        if rule != DEFAULT_RULE:
            rule = read_rule(root / RULE_PATH, rule)
        if cut not in allowed_cuts:
            raise ValueError("Active strategy cut is outside the simulation candidates")
        cuts = dict.fromkeys((cut, baseline, *COMPARISON_CUTS))
        pending = results / f".{day}-pending.json"
        try:
            measured = simulate(root, pending, profile, cuts, rule, timeout=5400, retry_cached_timeout=True)
            daily["runs"][run_id] = {**measured, "date": day, "run_id": run_id}
        finally:
            pending.unlink(missing_ok=True)
    result = daily["runs"][run_id]
    if simulate_only or is_new or not has_pinned_review_result(root, result):
        if is_new and not simulate_only:
            wait_for_sealed_paper_snapshot(root, slot)
        snapshot = funded_four_hour_snapshot(root, slot)
        previous_snapshot = result.get("binance_funded_four_hour_paper")
        fresh_paper = snapshot.get("same_review_slot") or snapshot.get("calibrated_liquid_universe", {}).get("same_review_slot")
        if is_new or (snapshot != previous_snapshot and (previous_snapshot is None or fresh_paper)):
            result["binance_funded_four_hour_paper"] = snapshot
            write_json(result_path, daily)
    if not simulate_only and not publish_deferred:
        try:
            resume_timed_out_review(root, result, strategy_path, pending_path)
        finally:
            try:
                review_daily_short_tuning(root, now, result)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                print(f"Daily Binance short tuning will retry: {error}", file=sys.stderr, flush=True)


def _clip(text, limit=600):
    text = str(text or "").strip()
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _metrics(candidate):
    metrics = candidate.get("metrics") or {}
    row = {key: metrics.get(key) for key in METRIC_KEYS}
    row["max_drawdown_usd"] = candidate.get("max_drawdown_usd")
    return row


def export_summary(root, now):
    """Write small, git-tracked JSON files that the cloud dashboard and mail summary read."""
    results = root / "results"
    out = root / SUMMARY_DIR
    first_day = (now.date() - timedelta(days=SUMMARY_DAYS - 1)).isoformat()
    runs = []
    for path in sorted(results.glob("????-??-??.json")):
        if path.stem < first_day:
            continue
        for run_id, result in sorted(read_json(path).get("runs", {}).items()):
            candidates = result.get("candidates") or []
            if not candidates:
                continue
            runs.append((run_id, result))
    run_rows = []
    for run_id, result in runs:
        active = result["candidates"][0]
        run_rows.append({"run_id": run_id, "date": result.get("date"),
                         "data_end": result.get("data_end"), "active_cut": active["cut"],
                         "entry_rule": result.get("entry_rule", DEFAULT_RULE), **_metrics(active)})
    candidate_rows = []
    if runs:
        run_id, result = runs[-1]
        for index, candidate in enumerate(result["candidates"]):
            halves = candidate.get("halves") or {}
            candidate_rows.append({
                "run_id": run_id, "cut": candidate["cut"], "active": index == 0,
                "signals": candidate.get("signals"), **_metrics(candidate),
                **{f"{half}_{key}": (halves.get(half) or {}).get(key)
                   for half in ("h1", "h2") for key in ("n", "pnl", "liqp", "dd")},
            })
    decisions_path = out / "decisions.json"
    decisions = {row["run_id"]: row for row in (read_json(decisions_path) if decisions_path.exists() else [])}
    discussion = root / "discussion"
    proposal_path, reply_path = discussion / "claude_to_gpt.json", discussion / "gpt_to_claude.json"
    strategy_path = root / STRATEGY_FILE
    proposal = read_json(proposal_path) if proposal_path.exists() else {}
    reply = read_json(reply_path) if reply_path.exists() else {}
    strategy = read_json(strategy_path) if strategy_path.exists() else {}
    run_id = strategy.get("source_run")
    if run_id and proposal.get("run_id") == run_id and reply.get("run_id") == run_id:
        active = next((row for row in run_rows if row["run_id"] == run_id), {})
        decisions[run_id] = {
            "run_id": run_id, "previous_cut": active.get("active_cut"),
            "claude_cut": proposal.get("cut"), "gpt_cut": reply.get("cut"),
            "final_cut": strategy.get("cut"), "entry_rule": strategy.get("entry_rule", DEFAULT_RULE),
            "changed": active.get("active_cut") is not None and (
                strategy.get("cut") != active.get("active_cut")
                or strategy.get("entry_rule", DEFAULT_RULE) != active.get("entry_rule")),
            "rule_trial_eligible": (proposal.get("rule_trial") or {}).get("eligible"),
            "git_commit": strategy.get("git_commit"),
            "claude_proposal": _clip(proposal.get("proposal")),
            "gpt_assessment": _clip(reply.get("assessment")),
            "rationale": _clip(strategy.get("rationale")),
            "claude_loss_analysis": _clip(proposal.get("loss_analysis")),
            "gpt_loss_review": _clip(reply.get("loss_review")),
            "loss_plan": _clip(strategy.get("loss_plan")),
            "code_change": _clip(strategy.get("code_change")),
            "review_mode": strategy.get("review_mode", "collab"),
        }
    decision_rows = [decisions[key] for key in sorted(decisions)][-SUMMARY_DAYS * 24 // INTERVAL_HOURS:]
    write_json(out / "runs.json", run_rows)
    write_json(out / "candidates.json", candidate_rows)
    write_json(decisions_path, decision_rows)


def main():
    import msvcrt

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--simulate-only", action="store_true")
    mode.add_argument("--retry-scope-rejection", metavar="RUN_ID", help="Retry an independently agreed patch rejected by the previous scope check")
    args = parser.parse_args()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    with (results / ".review.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return
        now = datetime.now(KST)
        try:
            if args.retry_scope_rejection:
                retry_scope_rejection(ROOT, args.retry_scope_rejection)
            else:
                run(ROOT, now, args.simulate_only)
        finally:
            try:
                export_summary(ROOT, now)
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f"Summary export failed: {error}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
