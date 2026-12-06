# Pyramide trading

빗썸/업비트 시세 + 바이낸스 선물 신호 → 모의/실전 자동매매. Windows, Python, 실거래 돌아가는 폴더.

## 핵심 파일
- `trading_server.py` (~7300줄): 시세·지표·점수 계산(`process_ticker`), 판정, 알림. 다른 스크립트가 모듈로 import함.
- `trading_client.py` (~4700줄): 주문용 GUI 클라이언트, 모의 자동진입.
- `data_collector.py`: 서버 함수 재사용해 시세+점수를 CSV로 쌓음, `signal_outcomes_verdict*.csv` 작성.
- `live_trader.py` / `live_trader_gui.py` / `binance_executor.py`: 판정 신호 → 바이낸스 USDT-M 선물 **실주문**.
- `prob_model.py`: 24h 상승확률 모델 학습/예측 (`models/`).
- `strategy_rules.py` + `strategies/binance_v3_short_entry.py`: 숏 진입 규칙(자체 해석기, eval 없음).
- `sizing_rule.py`: 1회 진입 금액 규칙(모의·실전 공용).
- `simulation_review.py`: 일일 V3 숏 시뮬레이션 리뷰.
- `binance_backtest*.py`: 백테스트 실험 (`run_binance_backtest*.bat`이 실행, 결과는 `reports/`).

## 큰 파일 읽는 법
- 서버/클라이언트 전체를 읽지 말 것. `grep -n "def 함수명"`으로 위치 찾고 필요한 줄 범위만 읽기.
- CSV는 통째로 읽지 말고 `head`나 pandas로 필요한 열·행만.

## 읽지 말 것 (데이터/잡음)
`history/`, `history_binance/`, `backups/`, `data_archive/`, `tmp/`, `__pycache__/`, `.codex-attachments/`, `*.log`, `git_push_log.txt`.

## 주의 (실거래)
- `restart_if_changed.ps1`(예약 작업)이 `data_collector.py`, `trading_server.py`, `trading_client.py` 해시 변경을 감지하면 `restart_all.ps1`로 **서비스를 자동 재시작**함. 이 세 파일은 저장 즉시 라이브에 반영된다고 보고, 문법 확인(`python -m py_compile 파일`) 후 저장.
- `live_trader*.py`, `binance_executor.py`는 실제 돈으로 주문함. 수정 전 사용자 확인.
- `auto_git_push.bat`이 주기적으로 자동 commit+push함. 커밋 이력은 `auto: update ...`라 의미 없음.
- 테스트 없음. 로직 수정 시 해당 백테스트나 replay 스크립트로 검증.

## 실행
- 전체 재시작: `restart_all.bat` / 서버만: `restart_server_now.bat`
- 개별: `run_server.bat`, `run_client.bat`, `run_collector.bat`
- 백테스트: `python binance_backtestN.py --months 12 > reports\binance_backtestN_log.txt`
- 콘솔 인코딩: `PYTHONIOENCODING=utf-8`
