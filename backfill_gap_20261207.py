# -*- coding: utf-8 -*-
"""
backfill_gap_20261207.py — 12/07 수집 공백 2곳을 backfill_gap.py 방식 그대로(서버 점수·판정 함수 재사용, 5분봉 재생) 보충.
  공백 A: 12/06 23:57 ~ 12/07 00:51 (재시작)   공백 B: 12/07 04:4x ~ 06:12 (PC 절전 추정)
  빗썸 탭 = 빗썸 5분·1시간 캔들 + 바이낸스 선물 OI·롱숏비·펀딩, 바이낸스 탭 = 바이낸스 선물 5분·1시간 캔들·OI·롱숏비·펀딩
기존 로그·signal_outcomes·이전 backfill 파일은 건드리지 않고 새 이름으로만 쓴다:
  market_data_log_v3_<시작>_<끝>_backfill.csv / market_data_log_binance_<시작>_<끝>_backfill.csv
  signal_outcomes_verdict[_binance]_backfill_<공백>.csv / backfill_report_20261207.txt
"""
import os, sys
from datetime import datetime
DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
import backfill_gap as bg

REPORT_PATH = os.path.join(DIR, "backfill_report_20261207.txt")
def say(m):
    print(m, flush=True)
    bg.REPORT.append(m)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(bg.REPORT) + "\n")
bg.say = say

P = bg.p_ts
GAPS = {
    "bithumb": [("A", P("2026-12-06 23:57:15"), P("2026-12-07 00:51:48")),
                ("B", P("2026-12-07 04:47:37"), P("2026-12-07 06:12:24"))],
    "binance": [("A", P("2026-12-06 23:57:46"), P("2026-12-07 00:53:19")),
                ("B", P("2026-12-07 04:43:03"), P("2026-12-07 06:13:40"))],
}
_orig_signals = bg.signals

if __name__ == "__main__":
    say(f"보충 시작 {datetime.now():%Y-%m-%d %H:%M:%S} (12/07 공백 2곳)")
    for ex in ("bithumb", "binance"):
        for tag, a, b in GAPS[ex]:
            bg.find_gap = lambda rows, a=a, b=b: (a, b)
            bg.signals = lambda src, dst, *r, tag=tag: _orig_signals(
                src, dst.replace("_backfill.csv", f"_backfill_20261207{tag}.csv"), *r)
            try:
                bg.run(ex)
            except Exception:
                import traceback
                say(f"[{ex}] 공백 {tag} 실패:\n{traceback.format_exc()}")
    say(f"끝 {datetime.now():%Y-%m-%d %H:%M:%S}")
