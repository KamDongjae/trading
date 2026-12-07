# chart_forecast — 작업 인수인계 (2026-12-07)

새 세션에서 이어서 할 때 이 파일부터 읽을 것.

## 목표 (사용자 요청 원문 요지)
- 차트 이미지 → 수치 데이터로 바꾼 것 + 현재 쓰는 지표로 학습.
- 바이낸스 **1h봉** 기준으로 코인의 미래 방향(급등 / 상승 / 하강 / 급락)을 예측.
- **실시간**으로 코인들의 방향성을 예측해서 보여줌.
- 진행 방식: 지금 가진 데이터(`history_binance/`)로 먼저 학습 → 예측 정확도를 반복해서 올림.

## 현재 상태
- `chart_forecast.py` 작성 완료 (새 파일, 기존 파일은 수정 없음).
  - 이 파일은 `restart_if_changed.ps1` 감시 대상이 아니라서 저장해도 라이브 서비스에 영향 없음.
  - 실주문 코드(`live_trader*`, `binance_executor.py`)와 연결 안 됨. 예측만 출력.
- 첫 학습을 백그라운드로 실행함: `python chart_forecast.py > reports\chart_forecast_train_log.txt`
  - **결과 미확인.** 다음 세션에서 `reports/chart_forecast_train_log.txt`를 먼저 확인할 것.
  - 로그 끝에 `저장: ...models\chart_forecast.pkl` 이 있으면 학습 성공.
  - 끝까지 안 갔거나 Traceback 이면 에러 원인부터 수정할 것. 의심 지점: 메모리 사용량, `pm._binance_keep` 반환 모양.

## 구조 (chart_forecast.py)
| 부분 | 내용 |
|---|---|
| 데이터 | `pm._load_history(pm.BINANCE_HISTORY_DIR, with_value=True)` → `history_binance/binance_{코인}_1h.csv` (약 400일, USDT 무기한 전체) |
| 학습 행 선택 | `pm._binance_keep`: 매시 24h 거래대금 상위 100(상장 7일 이상) + BTC, 짝수 시각만 |
| 지표 피처 | `pm.FEATURES` = `build_features`(rsi, bb_percent, ema 괴리, atr_pct, vol_z, r1~r168, dwell 등) + `add_cross_section`(시장평균, breadth, btc_r*, 순위 rk_*) |
| 차트 모양 피처 (`chart_features`) | 모두 ATR(14) 단위. `ret_0..23`(최근 24봉 종가변화), `body_/up_/lo_/vr_ 0..5`(최근 6봉 몸통·윗꼬리·아랫꼬리·거래량비), `pos_hi`, `pos_lo`(24봉 고점·저점 대비 위치) |
| 라벨 | `z = H시간 수익률% / (atr_pct × √H)`. 0 급락(z<-1), 1 하강(-1≤z<0), 2 상승(0≤z≤1), 3 급등(z>1) |
| 모델 | `pm._new_model()` = sklearn `HistGradientBoostingClassifier` (lightgbm 미설치, sklearn 1.9.1) |
| 검증 | 마지막 `HOLDOUT_DAYS=60`일 홀드아웃. 학습셋은 컷 H시간 전까지만 사용(라벨 겹침 제거) |
| 평가 지표 (`report`) | 4분류 정확도 vs 최빈값 기준, 방향 정확도(상승확률>0.5) vs 다수방향, 확신 상위10% 방향 정확도, 급등·급락 확률 상위5% 정밀도 + 평균 수익 |
| 저장 | 전체 데이터로 재학습 → `models/chart_forecast.pkl` (`model`, `features`, `H`, `surge_z`) |
| 실시간 (`--live`) | fapi `ticker/24hr` 거래대금 상위 100 + BTC → `klines 1h limit=300`(마지막 미완성봉 제외) → 같은 피처 → 4클래스 확률, 상승확률 순으로 정렬 출력 |

상수: `H=4`, `SURGE_Z=1.0`, `SHAPE_N=24`, `HOLDOUT_DAYS=60`.

## 실행
```
set PYTHONIOENCODING=utf-8
python chart_forecast.py > reports\chart_forecast_train_log.txt   # 학습 + 홀드아웃 리포트
python chart_forecast.py --live                                   # 실시간 예측 표
```
학습은 10분 넘게 걸림. Claude Code에서 돌릴 때는 백그라운드로 실행할 것.

## 다음 단계 (정확도 올리기)
1. 첫 홀드아웃 결과 확인. 모든 지표를 기준선(최빈값, 다수방향, 기본비율)과 비교할 것. 기준선을 못 이기면 의미 없음.
2. 바꿔볼 것. 하나씩 바꾸고 같은 홀드아웃에서 비교:
   - 예측 구간 `H`: 1 / 4 / 12 / 24.
   - `SURGE_Z`: 클래스 비율을 보고 급등·급락이 각각 약 10~15%가 되게 조정.
   - 피처 그룹 제거 실험(지표만 / 차트모양만 / 둘 다)으로 차트 수치화가 실제로 기여하는지 확인.
   - 펀딩비 피처: `history_binance/binance_{코인}_funding.csv` 사용 (아직 안 씀).
   - taker_buy_value(CVD 비슷한 값): 1h csv에 있지만 `_load_history`가 안 읽음.
   - 시장 대비 라벨: 코인 수익률에서 같은 시각 평균을 뺀 값. `prob_model`의 x4/x24 방식과 같음.
3. 홀드아웃 1개만 보면 과적합 위험이 있음. 여유가 되면 월별 walk-forward로 바꿀 것. `binance_backtest2.walk_forward` 참고.
4. 실시간 운영: 서버(`trading_server.py`)에 붙일지는 사용자 확인 후에 결정. 그 파일은 저장하는 즉시 라이브에 반영됨.

## trading_client 예측 탭 (2026-12-07 추가)
- 탭 순서는 코인 / 순위 / 포지션 / 상황 / **예측**. 버튼은 `btn_view_forecast`, 화면 전환 값은 `switch_view('forecast')`.
- 코드 위치는 `trading_client.py`의 `# ── [2026-12-07 수동, 사용자 요청] 예측 탭` 블록. 메서드는 `_build_forecast_panel`, `_cf_tick`, `_cf_run`, `_cf_poll`, `_cf_auto_enter`.
- 매시 1분이 지나면 한 번 실행됨(`_cf_tick`가 60초마다 확인). 백그라운드 스레드에서 `chart_forecast.predict_live()`를 호출함. "지금 예측" 버튼으로 수동 실행도 가능.
- 표에는 코인별 예상 클래스, 4개 클래스 확률, 상승확률이 나옴. 급등≥`CF_ENTRY_P` 이면 초록, 급락≥`CF_ENTRY_P` 이면 빨강.
- **예측 자동진입 ON/OFF**:
  - 기존 자동진입 버튼과 별개로 동작함. 상태는 `auto_cfg['cf_on']`에 저장됨(기존 자동진입 설정 파일).
  - 진입 조건: 직전 예측에 없던 급등(롱)/급락(숏) 신호. 확률 높은 순으로 시간당 최대 `CF_MAX_PER_HOUR=3`개.
  - 켠 직후와 클라이언트 재시작 직후 첫 예측은 기준만 잡고 진입하지 않음.
  - 주문은 `send_command('auto_open', ..., exchange='binance')`로 서버의 **모의 잔고 `srv_open`**에 들어감. 실주문인 `live_trader`는 `signal_outcomes` CSV를 읽기 때문에 이 주문과 연결 안 됨.
  - 금액과 배율은 기존 자동진입 설정값 `usd`와 `lev`를 씀. 배율은 `AUTO_ENTRY_LEV_MAX`가 상한.
  - 보유 중인 코인과 강제청산 차단(`_liq_block_until`)된 코인은 건너뜀.
  - 보유시간은 모델의 `H`(4h)로 `_auto_pos`에 기록되고, 기존 자동정리 로직이 그 시간이 지나면 정리함. 이걸 위해 `_auto_wait`에 `hold_h` 인자를 추가함.
- `CF_ENTRY_P = 0.5`는 임시값(코드에 `shortcut:` 주석 있음). 홀드아웃의 급등/급락 정밀도를 보고 조정할 것.
- 모델 파일(`models/chart_forecast.pkl`)이 없으면 탭에 "예측 실패: ..."만 표시되고, 다른 기능에는 영향 없음.
- 수정 전 백업: `backups/20261207/trading_client_before_forecast_tab.py`.
- 확인 못 한 것: 실제 GUI 화면(폰 레이아웃 포함). 서버가 거래대금 상위 100 중 자기 유니버스 밖 코인 가격을 갖고 있는지(없으면 `srv_open` 진입이 실패하고 로그만 남음).

## 주의
- `history_binance/` 폴더는 Claude Code 도구로 직접 열람이 막혀 있음(권한). python 스크립트로만 읽힘.
- 예측 결과를 실주문에 연결하려면 반드시 사용자 확인을 먼저 받을 것.
