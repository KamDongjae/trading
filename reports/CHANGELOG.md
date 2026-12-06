# Pyramide 자동 적용 변경 기록 (최신이 위)

## 2026-12-07 (자동, 06:00 KST) — 변경 없음

- 자동 적용 기준 통과 후보 0. 판정 숏 + RSI≥60: 학습 12h 73→74%·초과 +2.36→+2.14(19건 <30) / 홀드 2건 → 보류. 숏−롱>20 대기: 학습 12h 73→76%·초과 +2.64(29건 <30)·홀드 7건 초과 악화 → 보류(12/06 점수 교체로 뜻도 바뀜). 바이낸스 하락장 숏 대기: 빼면 가상 -$11.5→-$54.7 → 보류
- p_up 포화 해소: 12/06 16:52 재학습 뒤 빗썸 p_up 평균 0.95→0.47~0.67, 판정 재개(빗썸 CHR·BSV, 바이낸스 PROM·BSV·GMX). PROM 바이낸스 숏 12h -5.63·MAE -9.57(예외)
- 실제 모의 계좌: 총자산 $886.42(-11.36%, 전날 -$9.21). 12/07 00시대 수동 진입 6건·오래된 롱 5개 금액 추가로 현금 $119. 청산까지 전부 15% 이상
- 기록 없는 변경 발견(미수정): 12/06 롱/숏 점수 평균회귀식으로 전면 교체·LONG_EXTRA_FILTER 1→0(코드 주석 '수동, 사용자 요청', 백업 backups\20261206_reversion_score), 12/07 00:51부터 수집 간격 10분, 클라 레버리지 5→3배(lev_migrated_20261207)
- 수집 04:47 뒤 멈춤(PC 절전/꺼짐 추정)
- 리포트: reports\report_20261207.md

## 2026-12-06 (자동, 06:00 KST) — 변경 없음

- 자동 적용 기준 통과 후보 0. 판정 숏 + RSI≥60: 학습 12h 77→79%·초과 +2.59→+2.58(24건 <30) / 홀드 3건 → 보류. 숏−롱>20 대기: 학습 12h 77→75% 악화 → 보류. 바이낸스 하락장 숏 대기: 빼면 가상 -$20.0→-$53.9 → 보류
- **p_up 포화**: 폭락(48h -16%) 중 빗썸 p_up 평균 0.35→0.95, 바이낸스 0.5→0.93 → 모델 숏 p_up<0.45 조건 불가로 빗썸 판정 33h·바이낸스 66h 0건. 재시작 뒤 빗썸 12h 상승 비율 9.8%. p_up 조건만 빼면 빗썸 모델 숏 23건 12h 100% +4.64(11) — 2년 검증 장치·학습 표본 0이라 보류(사용자 확인 권장)
- 실제 모의 계좌: 총자산 $895.63(-10.44%, 전날 -$2.82). 새 정리 0. 수동 롱 PENDLE 강제청산까지 -6.2%
- 기록 없는 변경 발견(미수정): 12/05 17:07~21:50 trading_server.py·trading_client.py·data_collector.py 변경 + restart_all 5번, 클라 자동진입 레버리지 3→5배(lev_migrated_20261205)
- 리포트: reports\report_20261206.md

## 2026-12-05 (수동, 20시 KST, 사용자 요청) — 바이낸스 점수-방향 분석 + 새 숏 과열 점수(sv2)·급등컷 1년 백테스트 (코드 변경 없음)

- 분석: reports/score_direction_study_20261205.md — 수집기 바이낸스 로그(11/23~12/05)에서 long_score 50점↑ 24h 승률 26~27%(10~30점 39~41%)로 방향 역전(과매도·고변동 코인), short_score는 방향은 맞지만 평균은 급등 스퀴즈로 뒤집힘. 1년 1h봉에서 ATR·RSI·BB·EMA20 이격·24h/72h 상승률 모두 이후 시장대비 수익과 음의 관계(15/15개월)
- **binance_backtest17.py**(신규) + run_binance_backtest17.bat: V3 숏(bt16 -0.5, 327건 +$837 검산 통과)에 sv2 필터·급등컷·2배 축소·sv2 단독 비교. Claude 작업 공간에서 11/26 history_binance로 실행
  - 결과(reports/binance_backtest17_20261205.md): V3 숏 판정의 sv2 순위 중앙값 95%라 sv2 필터 효과 없음. sv2 단독 월 300~500건·건당 -2.9%로 탈락. 급등컷은 청산·낙폭만 줄고 $는 모두 S0 미만 — ATR 순위 상위 5% 제외(E1) 231건 +$676·청산 7·낙폭 -$75·마이너스 달 0 / 72h +20%↑ 제외(B2) 297건 +$777·청산 13
  - 적용 없음(사용자 판단 대기)

## 2026-12-05 (자동, 10:00 KST — 06시 회차 PC 꺼짐으로 지연) — 변경 없음

- 자동 적용 기준 통과 후보 0. 판정 숏 + RSI≥60: 학습 12h 71→77%·초과 +2.64→+2.75(22건 <30) / 홀드 5건 → 보류. 숏−롱>20 대기: 학습 12h 71→68% 악화 → 보류. 바이낸스 하락장 숏 대기: 오늘은 빼면 가상 -$15.9→-$31.5로 반대 → 보류
- **12/04 23:12 ~ 12/05 09:20 서비스 10h 정지**(restart_all 09:20 "실행 중인 것 없음", PC 절전/꺼짐 추정). 그동안 40종목 24h -14.4%
- 실제 모의 계좌: 총자산 $898.45(-10.15%, 전날 -$81.53). 확정 44건 -$1.42, **강제청산 4건 새로(BR·EIGEN·XMR·RVN 롱, 48h 넘긴 수동 보유, 각 -$27.04)**. 남은 수동 롱 5개(PENDLE·PYTH·AR·QNT·ENS) -60~-67%, 10~13% 더 빠지면 강제청산
- 바이낸스 탭: 판정 48h째 0건(exp4 숏 컷 -0.3 미달·ATR 대기). ATR 대기 숏 후보는 4h 44% -3.31 → 막은 게 맞음
- 리포트: reports\report_20261205.md

## 2026-12-04 (자동, 06:00 KST) — 변경 없음

- 자동 적용 기준 통과 후보 0. 판정 숏 + RSI≥60: 학습 12h 74→76%·24h 79→71%·4h 68→60% / 홀드 3건 → 보류. 숏−롱>20 대기: 12h +2%p·24h 초과 악화 → 보류
- 실제 모의 계좌: 총자산 $979.98(-2.00%, 전날 -$25.61). 확정 36건 +$47.78(24h 6건 전부 이익), 보유 14개 -$63.98 — 48h 넘긴 수동 보유 10개 -$89.51, BR 롱 -68%(강제청산 근접)
- 바이낸스 탭: 최근 24h 숏 3건 12h 100% +9.82. 하락장 숏 12h 56% +0.42(16) vs 그 밖 94% +3.71(17) — 격차 줄어듦, 보류. 레짐 전환 24h 4번(어제 17번)
- 기록 없는 변경 발견(미수정): 12/03 17:20 trading_client.py(수익유지 자동정리·금액 규칙 $50) → 17:37 restart_all(서버 PID 22120)
- 리포트: reports\report_20261204.md

## 2026-12-03 (자동, 06:00 KST) — 변경 없음

- 자동 적용 기준 통과 후보 0. 판정 숏 + RSI≥60: 학습 12h 76→80%·초과 +2.31→+2.48(24h 78→76%) / 홀드 3건(<10) → 보류. 숏−롱>20 대기: 개선 없음·홀드 악화 → 보류
- 실제 모의 계좌: 총자산 $1,005.59(+0.56%, 전날 +$5.40), 확정 30건 +$3.90(강제청산 2, 새 건 없음), 보유 15개 +$4.99(48h 넘긴 수동 보유 11개 -$24.33)
- 바이낸스 탭: 하락장 숏 12h 46% -1.93(13) vs 그 밖 94% +3.55(16) — 격차 줄어드는 중(ACE·ANIME 하락장 숏 승). V3 숏 진입 조건은 합의 entry_rule 영역과 겹쳐 상수로 안 덮음(합의 회차 검토 후보). 바이낸스 레짐 24h 17번 전환(빗썸 1번) — 디바운스 연장 제안만. 롱 판정 11/28 이후 0(원화모델 확률 미달)
- 리포트: reports\report_20261203.md

## 2026-12-02 (자동, 06:00 KST) — 변경 없음

- 자동 적용 기준 통과 후보 0. 판정 숏 + RSI≥60: 학습 12h 84→82%·초과 +2.69→+2.33(악화) / 홀드 2건 → 보류. 숏−롱>20 대기: 홀드 악화(+0.60→-0.58) → 보류
- 실제 모의 계좌: 총자산 $1,000.19(+0.02%, 전날 +$59.81), 확정 27건 +$3.16(강제청산 2, 새 건 없음), 보유 16개 +$0.11(48h 넘긴 수동 보유 11개 -$18.29). 12/01 14:01 롱 5개 수동 정리 +$15.83
- 바이낸스 탭: 하락장 숏 12h 42% -2.73(12) vs 그 밖 94% +3.55(16), 가상 자동진입 -$93.0(하락장 숏 빼면 -$56.0) — 제안만(바이낸스 설정은 사용자 결정). 바이낸스 레짐 12/01 07:27부터 상승장, 롱 판정 0(원화모델 확률 미달)
- 빗썸 순수익 모델(11/30 23:58, 문서 없음) 뒤 빗썸 판정 30h 동안 1건(ANKR 숏 12h +1.96)
- 리포트: reports\report_20261202.md

## 2026-12-01 (자동, 06:00 KST) — 변경 없음

- 자동 적용 기준 통과 후보 0. 판정 숏 + RSI≥60: 학습 12h 79→81%·초과 +2.46→+2.29(악화) / 홀드 1건 → 보류. 숏−롱>20 대기: 학습 +2%p·24h 초과 악화 → 보류
- 실제 모의 계좌: 총자산 $940.38(-5.96%), 확정 21건 -$12.55(강제청산 2: ELF 수동 10배 -$45.20, SWARMS 숏 3배 자동 -$27.04), 보유 20개 -$44.31(48h 넘긴 수동 보유 16개 -$59.7)
- 바이낸스 탭: 롱 12h 88% +2.83 → 24h 33% -0.56 → 48h 29% -1.28. 바이낸스 탭 신호 자동진입 가상 백테스트 46건 -$101.5(롱 48h -$81.5, 12h 정리였다면 +$46.9). 하락장 숏 12h 33% -3.99(9건) — 제안만(바이낸스 설정은 사용자 결정)
- **이상 발견(미수정)**: 11/30 23:58 return_score.py·return_score_bithumb.json 추가 + calc_verdict가 빗썸 1h봉에서 '4h 예상 순수익' 기준 후보로 바뀜(커밋 1534749, CHANGELOG·SETTINGS·backups 기록 없음)
- 리포트: reports\report_20261201.md

## 2026-11-30 (수동, 17시 KST, 사용자 요청) — Claude·GPT 합의 전략을 서버에 반영(18:00 회차부터)

- 요청: "너희들이 합의한걸로 서버 반영해 6시때 부터"
- **trading_server.py**: 새 설정 `BINANCE_V3_STRATEGY_ON`=True, `BINANCE_V3_STRATEGY_FILE`=strategies\binance_v3_short.json, `BINANCE_V3_STRATEGY_FROM_RUN`="2026-11-30T18:00+09:00", `BINANCE_V3_STRATEGY_CUTS`. 새 함수 `_v3_strategy()`(파일 mtime 바뀌면 다시 읽음 — 재시작 불필요), `_v3_entry_rule_apply()`.
  - 바이낸스 V3 모델 숏의 exp4 상한 = 합의 `cut`(`_apply_prob_filter_unguarded`의 `_s_cut`). `BINANCE_V3_SHORT_EXP4_MAX`(-0.3)는 시뮬레이션 기준값(simulation_review.py가 읽음)·폴백으로 그대로.
  - 합의 `entry_rule`이 'True'가 아니면 바이낸스 V3 숏 판정에 추가 조건(rsi·atr_pct·r24·r168·mkt_r4·mkt_r24·p_up·exp4·age_d — binance_backtest14와 같은 변수, strategy_rules.evaluate_rule). strategies\binance_v3_short_entry.py가 JSON과 다르면(read_rule) 미적용. 값이 없으면 대기.
  - 적용 조건: source_run ≥ 18:00 회차, server_profile(상장 600일·ATR 3.0·기준 cut -0.3)이 서버와 같음, cut이 후보 안. 아니면 서버 기본 cut. 로그 "[합의 전략] …"
  - 수집기도 trading_server를 import하므로 수집기 바이낸스 판정 기록(→ live_trader)도 같은 합의 기준을 따름.
- 12:00 회차 합의: cut -0.3·진입식 True → 지금 서버와 같음(변화 없음)
- 테스트: py_compile, 함수 스텁 — 파일 없음/12:00 회차 → 기본 -0.3, 18:00 회차 -0.4 → -0.4, ATR 2.5 프로필 → 기본, cut -0.33 → 기본, 진입식 (rsi > 60) & (atr_pct < 2.5) → RSI 70 통과·50 대기·RSI 없음 대기
- 반영: server_cmds restart 명령(17:5x). 수집기는 restart_if_changed가 코드 변경 감지로 재시작
- 되돌리기: `BINANCE_V3_STRATEGY_ON = False` 또는 backups\20261130_v3_strategy\trading_server.py

## 2026-11-30 (수동, 06시 KST, 사용자 요청) — 자동진입 목록 통째 삭제 버그 방지

- 증상: 11/28 01:42~05:35 사이 클라 auto_entry_positions.json에서 자동진입 22개가 지워져 '수동'으로 보이고 48h 자동정리 안 됨(11/26 ZIL도 같은 증상). 11/29 GPT 수정(수동 진입 경고·기본 레버리지 3배 등)에는 이 부분 없었음
- 원인: `_auto_close_check`가 계좌 파일에 종목이 한 번만 안 보여도 목록에서 삭제 — 서버가 server_account.csv를 쓰는 도중 읽으면 포지션 0개로 읽혀 전부 삭제
- **trading_client.py** `_auto_close_check`: 계좌에서 `AUTO_POS_MISS_SEC`=90초 넘게·`AUTO_POS_MISS_N`=5번 연속 안 보일 때만 삭제. 테스트: py_compile, 빈 계좌 1회 읽기 → 목록 유지, 실제 정리된 종목 → 90초 뒤 삭제
- 이미 '수동'이 된 22개는 사용자 요청으로 그대로 둠(수동 정리 예정). 클라 재시작(restart_if_changed 매시 37분) 후 적용
- 되돌리기: backups\20261130_auto_pos_guard\trading_client.py

## 2026-11-30 (자동, 06:00 KST) — 변경 없음

- 자동 적용 기준 통과 후보 0. 판정 숏 + RSI≥60: 학습 12h 79→82%·초과 +2.40→+2.54 / 홀드 100→100%·초과 +3.68→+2.40(6건 <10) → 보류. 숏−롱>20 대기·롱 후보 컷 60은 개선 없음
- 실제 모의 계좌: 총자산 $965.56(-3.44%), 확정 11건 -$1.41(ELF 수동 10배 강제청산 -$45.20 포함), 보유 25개 -$30.98
- **이상 발견(미수정)**: ① 보유 21개가 48h 넘게 자동정리 안 됨 — 클라 auto_entry_positions.json에 ACE·GOAT·LDO만 남음(자동진입 로직이라 손 안 댐) ② GitHub push 11/29 18:31부터 실패(rebase-merge 진행 중), 마지막 성공 3d6a8df ③ trading_server.py 11/28~29 변경(롱 진입 확인·LONG_EXTRA_FILTER 등, CANDLE_INTERVAL="1h")이 CHANGELOG·SETTINGS·backups에 기록 없음 ④ server_log.txt 11/28 07:47 이후 안 써짐 ⑤ 빗썸·업비트 자동진입 기록 11/27 23:52·11/28 08:15 이후 없음
- 리포트: reports\report_20261130.md

## 2026-11-27 (수동, 08시 KST, 사용자 요청) — 서버 재시작 직후 레짐 오판 방지

- 계기: 11/27 00:07 서버 재시작(restart_all) → 바이낸스 레짐 normal 3분 → **'하락장' 00:10~00:38**(같은 시각 PC 수집기 상승장) → 클라 '하락장 롱 제외'로 ATOM·REZ·ARB 롱 건너뜀(4h +0.92/+3.92/+3.01%). 빗썸·업비트도 재시작마다 1~3분 normal 뒤 첫 후보가 바로 확정됨
- 원인: `debounce_regime_value`는 확정 레짐이 normal이면 첫 후보를 디바운스 없이 바로 확정 + 재시작 직후엔 캔들 조회 실패로 일부 코인만 계산된 사이클이 나옴
- **trading_server.py** `_debounce_regime`(+ 호출 3곳에 계산 코인 수 전달), 새 설정 `REGIME_RESTART_GUARD`=True · `REGIME_RESTORE_MAX_AGE_S`=1800 · `REGIME_MIN_RESULT_RATIO`=0.8:
  ① 확정 레짐을 trading\regime_state.json에 저장, 재시작 때 30분 안 값이면 이어받음 ② 이어받을 값이 없으면 새 레짐도 15분 유지돼야 확정(그동안 normal — 하락장 대기·하락장 롱 제외 안 걸림) ③ 계산된 코인이 대상의 80% 미만인 사이클은 레짐 안 바꿈
- 수집기는 `debounce_regime_value`를 직접 써서 영향 없음(그 함수는 그대로)
- 테스트: py_compile, 스텁 import로 새 시작 → 15분 전엔 normal·뒤엔 확정, 저장 파일 1분 전 상승장 → 하락장 후보가 와도 상승장 유지, 1시간 지난 파일 → 무시, 100/300 부분 사이클 → 레짐 유지, 가드 끔 → 예전 동작. apply_prob_filter·calc_verdict·process_ticker 예외 없음
- SETTINGS.md·SETTINGS.pdf 갱신. 서버 원격 restart 명령으로 반영(이번 재시작은 저장 파일이 없어 15분 워밍업)
- 되돌리기: `REGIME_RESTART_GUARD = False` 또는 backups\20261127_regime_restart\trading_server.py

## 2026-11-27 (자동, 06:00 KST) — 변경 없음

- 자동 적용 기준 통과 후보 0. 판정 숏 + RSI≥60은 학습 12h 91→94%·홀드 43→57%로 방향은 맞지만 홀드 12h 결과 7건(<10)·24h 학습 초과 악화라 보류. 숏−롱>20 대기는 학습 개선 없음
- 실제 모의 계좌(11/26 13시 리셋 후): 총자산 $1,006.98(+0.7%), 보유 10개 전부 바이낸스(롱 9·숏 1) +$7.34, 확정 0건
- 바이낸스 탭: V3 전환 후 24시간 판정 0 → 11/27 00:03 원화모델 롱 13건 동시(4h 100% +1.68, 시장 +1.15). 예외: SEI 숏 MAE -6.3%, 서버 재시작 직후 바이낸스 레짐 28분 '하락장'(수집기 상승장)으로 ATOM·REZ·ARB 롱 자동진입 건너뜀 — 제안만
- 문서 불일치 발견(미수정): SETTINGS.md `BINANCE_V3_LONG`=False 표기 ↔ 코드 True+`BINANCE_LONG_MODEL`='krw', `SHORT_REQUIRE_FUTURES` '빠짐' 경고 ↔ 코드 True
- 리포트: reports\report_20261127.md

## 2026-11-26 (수동, 22시 KST, 사용자 요청) — 클라이언트 '상황' 탭

- **trading_client.py**: 포지션 탭 옆 '상황' 탭. 빗썸·업비트·바이낸스 스냅샷을 읽어 ① 판정 통과 코인과 자동진입 여부(자동진입 검사와 같은 조건을 부작용 없이 확인 — 보유 중·자동진입 꺼짐·선물 없음·강제청산 차단·상장 기간·하락장 롱 제외), ② 후보인데 서버 필터에 걸린 코인과 걸린 필터 이름(판정 사유 문구에서 읽음)·필터별 개수를 표시. 2초마다 갱신, 줄 누르면 티커 칸 입력. 설명 창 문구 추가
- 판정·자동진입 로직은 안 바꿈(표시만). 다른 거래소 스냅샷을 읽을 때 화면용 전역값(컷·기준봉·레짐)은 되돌림(자동진입 백그라운드 확인과 같은 방식)
- 테스트: tkinter 스텁으로 실제 스냅샷 3개(11/26 22:21)를 넣어 렌더 결과 확인 — 바이낸스 후보 11(원화모델 확률 미달 4·ATR 3·상장 기간 3·4h예상 부족 1), 업비트 판정 1(BEAM 롱 → 바이낸스 선물 없음)
- 되돌리기: backups\20261126_status_tab\trading_client.py

## 2026-11-26 (수동, 22시 KST, 사용자 요청) — 바이낸스 V3 상장 가드 730→600일

- 계기: 16:20~21:40 바이낸스 탭 숏 컷 통과 5종목(MOVE 716일·ME 715일·BABY 599일·SOMI 458일·SSV) 전부 가드에 막혀 판정 0
- **trading_server.py** `BINANCE_V3_MIN_LISTING_D` 730→600 (롱·숏 공통 가드, ATR<3·7일<+50%는 그대로). 19시 다른 세션 변경(`BINANCE_V3_LONG`=True, `BINANCE_LONG_MODEL`='krw')은 그대로 유지
- 근거(바이낸스 1년 25/11~26/11, 필터 후 1-300위, V3 숏 ATR<3·exp4<-0.3, $30·3배·48h·비용 4.2%·청산 -90%·7일 차단): 730일 832건 청산 51(6.1%) +$1,076(앞/뒤 +$548/+$528) / **600일 1,014건 64(6.3%) +$1,392(+$602/+$790, 최악월 -$14, 낙폭 -$302)** / 540일 1,128건 76(6.7%) +$1,178. 청산 -100%·펀딩비 미반영(청산 -100%면 600일 약 +$1,190)
- 참고: 오늘 막힌 MOVE·ME·BABY는 ATR 3.3~7%라 600일로도 대기
- 테스트: py_compile, 스텁 import로 599일 → '상장 599일(600일 미만) 대기', 650일 → SHORT 확인
- 되돌리기: `BINANCE_V3_MIN_LISTING_D = 730` 또는 backups\20261126_v3_age600\trading_server.py

## 2026-11-26 (수동, 17시 KST, 사용자 요청) — 바이낸스 V3 롱 판정 다시 끔

- **trading_server.py** `BINANCE_V3_LONG` True→False: 바이낸스 탭 롱 판정 → "바이낸스 V3 롱 끔(1년 검증 통과 0) 대기". 수집기 바이낸스 판정 기록에도 롱이 안 남으니 live_trader(실전)·클라 자동진입 바이낸스 롱도 멈춤. 빗썸·업비트 롱 판정은 그대로
- 근거(바이낸스 1년 25/11~26/11, 필터 후 1-300위, 가드 상장 730일·ATR<3·7일<+50%, $30·3배·비용 4.2%·31.3% 청산, Claude 작업 공간):
  - 모델 롱: 상승확률 0.55/0.60/0.65 × 4h예상 +0.1~+0.4 × 보유 4/8/12/24/48h·수익컷(5%/2%p, 3%/1.5%p) × 필터(없음/시장 24h>0/BTC>EMA120) 240조합 → 통과 0. 대표 0.55·+0.1·48h 388건 -$307(앞 -$518/뒤 +$211), 비용 전 가격수익 건당 -0.5~+0.5%, 상승확률 높일수록 더 나쁨 (reports/binance_long_grid_20261126.csv)
  - 캔들 눌림목 롱(매집 v7 공식 1시간봉 재현, ≥70/80/90, +롱조건식/p_up/exp4/시장/BTC) × 보유 12~72h·수익컷 40조합 → 전부 앞뒤 6개월 모두 -, 비용 전 건당 -0.8~+0.3% (reports/binance_pullback_long_20261126.csv)
- 테스트: py_compile, 스텁 import로 바이낸스 롱 → 대기, 바이낸스 숏·빗썸 롱 정상 확인
- 되돌리기: `BINANCE_V3_LONG = True` 또는 backups\20261126_v3_long_off\trading_server.py

## 2026-11-26 (수동, 16시 KST, 사용자 요청) — 바이낸스 V3 숏 넓힘: ATR 가드 3.0 · exp4 컷 -0.3

- 계기: V3 전환(00:10) 후 15시간 판정 0건 — V3 exp4 폭이 원화 모델의 1/4(99%가 -0.24~+0.04)이라 -0.5 컷을 거의 못 넘고, 넘은 코인(SSV·BLUR·BIGTIME 등)은 ATR≥2.5·상장 730일 미만 가드에 막힘
- **trading_server.py**: `BINANCE_V3_ATR_MAX` 2.5→3.0, 새 `BINANCE_V3_SHORT_EXP4_MAX`=-0.3 — `_apply_prob_filter_unguarded`의 모델 숏 컷을 바이낸스 V3 탭만 이 값으로(빗썸·업비트는 `V2_SHORT_EXP4_MAX` -0.5 그대로). 상장 730일·7일 +50% 가드, 강한 숏(≤-1.0) 2배 기준은 그대로
- 근거(1년 백테스트 25/11~26/11, binance_backtest14 events/run_side, 필터 후 1-300위, $30·3배·48h·비용 4.2%·역행 31.3% 청산·7일 차단, Claude 작업 공간에서 history_binance 그대로):
  - 이전(730일·ATR<2.5·-0.5): 327건(하루 0.84) 청산 18(5.5%) 승률 76% 건당 +6.5% +$837(앞/뒤 +$411/+$426) 낙폭 -$122
  - 새(730일·ATR<3·-0.3): 832건(하루 2.14) 청산 51(6.1%) 승률 67% 건당 +3.0% +$1,076(앞/뒤 +$548/+$528) 최악월 -$112 낙폭 -$263
  - 참고: 365일·ATR<2.0 329건 청산 5.8% +$391 / 365일·ATR<2.5 649건 8.9% +$484 / 730일·ATR<2.0 178건 3.4% +$407
- 영향: 수집기 바이낸스 판정 기록(signal_outcomes_verdict_binance.csv)도 새 기준 → 이걸 따르는 live_trader.py(실전)도 새 기준으로 진입. 청산율 6.1%는 백테스트 통과 기준(6%) 살짝 초과
- 테스트: py_compile 통과, 스텁 import로 바이낸스 exp4 -0.35·ATR 2.8 → SHORT, ATR 3.2 → 'ATR 3.20%(≥3) 대기', 빗썸 -0.35 → 판정 없음(-0.5 유지) 확인
- 반영: 서버 claude_cmds 원격 재시작, 수집기는 코드 변경 감지로 자동 재시작. SETTINGS.md·SETTINGS.pdf 갱신
- 되돌리기: `BINANCE_V3_ATR_MAX = 2.5`, `BINANCE_V3_SHORT_EXP4_MAX = -0.5` 또는 backups\20261126_v3_atr3_exp4\trading_server.py

## 2026-11-26 (수동, 14시 KST, 사용자 요청) — 모델 숏 RSI 필터 삭제 + V3 숏 기준 완화 백테스트

- **trading_server.py** `V2_SHORT_RSI_MIN` 50 → 0(끔). 근거: 빗썸 5분 로그 11/11~11/26 모델 숏 후보(독립 12h) 36건 중 RSI<50은 4건뿐, 11/16 이후 0건 — 기준 없음 36건 48h 승률 78%·+$133 vs RSI≥50 32건 81%·+$118(3배 청산 0). RSI 델타는 후보 35/36이 델타+라 필터로 못 씀. 바이낸스 V3 탭은 원래 미적용. 되돌리기: `V2_SHORT_RSI_MIN = 50` 또는 backups\20261126_rsi_off\trading_server.py
- **binance_backtest16.py**(신규) + run_binance_backtest16.bat: V3 숏 exp4 상한 -0.5/-0.45/-0.4/-0.35/-0.3/-0.2 비교(비용 -4.2%, 나머지 bt15 E3과 같음, -0.5가 327건 +$837이면 검산 통과 — 통과). Claude 작업 공간에서 같은 코드·history_binance로 실행(학습 573,411행 일치)
  - 결과(reports/binance_backtest16_20261126.md): -0.5 327건 +$837·청산 18·낙폭 -$122 / -0.45 382건 +$786·21·-$137 / -0.4 461건 +$787·27·-$205 / -0.3 664건 +$768·36·-$232 / -0.2 1,038건 +$650·48·-$328. 풀수록 건수는 늘지만 건당 ROI·총손익·낙폭 모두 악화 → 서버 기준 -0.5 유지(코드 변경 없음)

## 2026-11-26 (수동, 12~13시 KST, 사용자 요청) — Claude 명령 폴더 · 수익 유지 컷 · 모의 계좌 리셋

- **trading_server.py** `CLAUDE_CMDS = True`, `CLAUDE_CMD_DIR = trading\claude_cmds`: `process_commands`가 Documents\server_cmds 와 함께 trading\claude_cmds 의 cmd_*.csv 도 처리, 결과를 claude_cmds\results.csv 에도 기록. 되돌리기: `CLAUDE_CMDS = False` 또는 backups\20261126_claude_cmds\trading_server.py
- **trading_client.py** 수익 유지 컷 `AUTO_TRAIL_ON/ACT_PCT/GIVE_PCT` = True/15/3: `_auto_close_check`에서 자동진입 포지션의 최대 이익(가격 %)을 auto_entry_positions.json 'best'에 기억, 15% 이상 났다가 3%p 되돌리면 정리(로그 '수익유지(최대 x% → y%) 자동정리'). 설명 창 문구 추가. 근거: reports/exit_study_20261126.md(V3 숏 327건, 비용 -4.2%: 48h 고정 +$837 → +$848, 월 중앙 +$30→+$54, 앞뒤 모두 +; 손절 컷은 +10~25% 모두 악화라 미적용). 되돌리기: `AUTO_TRAIL_ON = False` 또는 backups\20261126_trail_cut\trading_client.py
- 13:07 스케줄러 자동 재시작(서버·클라)으로 둘 다 적용
- **모의 계좌 리셋 13:11~13:13**(claude_cmds 명령): close_all(ZIL·WAXP 정리) → reset → reset_history → bank_deposit $1,000 → charge $1,000. 결과 잔고 $1,000·포지션 0·시드 $1,000. 이전 런(11/22~11/26) 최종: 총자산 $944.1(-5.6%), 정리 20건(승 10)·강제청산 4건·실현 -$49.4
- 같이 한 분석(코드 변경 없음): reports/filter_study_20261126.md(가드 걸린 후보 — 상장 730일 미만 청산 15.7%, ATR≥2.5 16.7% → 가드 유지), pump_fade_20261126.md(7일 급등 후 꺾이면 숏 — 청산 8~40%, 탈락), random10_12h_20261126.md(랜덤 10개 12h 50번 전부 손실, 현재 규칙 승률 63% vs 랜덤 28%)
- 발견: 09:07 클라 재시작 뒤 auto_entry_positions.json 이 비어 ZIL(11/24 진입) 48h 자동정리가 안 됨 — 원인 확인 필요

## 2026-11-26 (수동, 09시 KST, 사용자 요청) — 정리(청산) 슬리피지 0.7% 반영

- 배경: 백테스트·시뮬·모의 서버가 진입 슬리피지 0.7%만 빼고 48h 정리 때 비용은 안 뺐음(서버는 정리 수수료 0.04%만). 사용자: "진입 0.7 수정 필요한 건 다 고쳐, 정리 0.7도 포함"
- **trading_server.py** 새 상수 `EXIT_SLIPPAGE_RATE = 0.007`, `srv_close`·`srv_close_partial`에서 정리 가격을 롱은 ×(1-0.007), 숏은 ×(1+0.007)로 계산(기록 exit_price도 이 체결가). 강제청산(`_liquidate_position`)은 그대로. 서버 재시작 후 정리분부터 적용
- **binance_backtest.py / binance_backtest2.py / binance_backtest3.py** `COST` 0.021 → 0.042(진입 0.7% + 정리 0.7%, 3배 증거금). bt4~14는 b3.COST를 써서 같이 바뀜(bt12는 배수 비례 4.2%×배수/3). 보고서 문구 '비용 -2.1%' → '-4.2%'
- **binance_backtest15.py**(신규) + run_binance_backtest15.bat: bt14 S0(V3 숏 327건 +$1,063)에 정리 비용 0 / 0.05 / 0.35 / 0.7% 추가 비교(진입 2.1%는 고정, E0이 +$1,063이면 검산 통과)
- 일일 리포트 시뮬 기준도 변경(예약 작업 프롬프트): 자동진입 시뮬 ROI = 48h수익률×3 − 4.2(예전 −2.1, 비교 한 줄 유지), 10배·12h 시뮬 정리 −7% 추가
- 되돌리기: `EXIT_SLIPPAGE_RATE = 0`, `COST = 0.021`, 또는 backups\20261126_exit_slippage\ 의 원본

## 2026-11-26 (자동, 06:00 KST) — 변경 없음

- 자동 적용 기준 통과 후보 0. 판정 숏 후보(RSI≥60·숏−롱>20·RSI≥55·분산≥40·ATR<2)는 홀드 독립 5~7건(<10)이라 보류. 숏−롱>20은 처음으로 홀드 청산 건(WAXP 11/25 12:22)을 걸렀지만 학습 소폭 악화
- 바이낸스 탭: V3 전환(11/26 00:10) 후 판정 0건 — V3 exp4 폭이 원화 모델의 1/4(컷 그대로). V3 전 숏 11건 12h 55%, ZIL 4연속 손실·WAXP 급등(MAE -11.4%). 숏 손절차단이 수집기 재시작으로 풀린 사례(WAXP 15:18) — 제안만
- 실제 모의 계좌 총자산 $941.18(시드 대비 -5.9%), 확정 20건 -$49.40(강제청산 4건 그대로), 보유 2개 -$7.75
- 리포트: reports\report_20261126.md

## 2026-11-26 (수동, 01시 KST, 사용자 요청) — 바이낸스 V3 롱 끔 해제

- **trading_server.py** `BINANCE_V3_LONG` False → True: 바이낸스 탭 롱 판정 다시 냄(가드 상장 730일↑·ATR<2.5·7일<+50%는 그대로). 1년 검증 상한 근사는 67건 -$68(앞 -$168 / 뒤 +$100)이었음 — 시뮬 단계라 실제 사례를 보며 판단
- 되돌리기: `BINANCE_V3_LONG = False` 또는 backups\20261126_v3_long_on\trading_server.py

## 2026-11-26 (수동, 01시 KST, 사용자 요청) — 바이낸스 V3 숏을 백테스트와 같게 + 롱 검증

- 검증(reports/binance_backtest14_20261125.md, 25/11~26/11, 필터 후 1-300위, V3, 상장 730일↑·ATR<2.5·7일<+50%, $30·3배·48h):
  - 숏 기준 327건 +$1,063(앞/뒤 +$477/+$586, 청산 5.5%). RSI≥50 추가 · 클라 재신호 6h 가드 · 가드를 매 시각 적용 — 셋 다 결과 같음(V3 숏 원판정의 99.5%가 RSI≥50)
  - 롱(p_up≥0.55·exp4>+0.2, 점수 롱 후보 조건은 과거 데이터로 재현 못 해 뺀 상한 근사): 가드 있음 67건 -$68(앞 -$168/뒤 +$100), 하락장 대기 근사 같음, 가드 없음 188건 -$118 → 탈락
  - 노트북 화면을 다른 창이 가려 bat 실행이 안 돼서 이 백테스트는 Claude 작업 공간에서 같은 코드·같은 history_binance(11/26 00:07 이어받은 것)로 돌림. 학습 행 수가 노트북 bt13과 같음(573,411 등) 확인
- **trading_server.py**: `BINANCE_V3_CLOSED_BAR`=True — 바이낸스 V3 확률모델 피처를 닫힌 1h봉까지만(진행 중인 봉 제외), 숏 손절 차단 기준가도 닫힌 봉 종가(`_stop_px`). 바이낸스 V3 탭은 `V2_SHORT_RSI_MIN` 규칙 제외. `BINANCE_V3_LONG`=False — 바이낸스 V3 롱 판정 대기
- 테스트: 스텁 import로 롱 끔 대기·숏 유지, 가짜 1h봉으로 피처·손절 기준가가 직전 마감봉 종가인 것 확인
- 되돌리기: `BINANCE_V3_CLOSED_BAR = False`, `BINANCE_V3_LONG = True` 또는 backups\20261126_v3_parity\trading_server.py

## 2026-11-26 (수동, 00시 KST, 사용자 요청) — 바이낸스 탭 개편 V3 (대상 필터 후 300개 + 바이낸스 학습 모델)

- 근거: reports/binance_backtest11~13_20261125.md (25/11~26/11 1년 워크포워드, 숏 $30·3배·48h·강한숏 $60·청산 코인 7일 차단)
  - 원화 모델은 시장·순위 특성이 '대상 코인 묶음' 기준이라 대상을 바꾸면 같은 코인 예측이 달라짐(bt9 vs bt10 같은 조합 +$1,508 vs +$1,252) → 고정 기준 묶음(REF=필터 후 상위 200)으로 계산하고, 시장·순위 특성은 뺀 V3(코인+BTC 특성)가 가장 안정
  - V3 · 필터 후 1-300위 · 상장 2년↑ · ATR<2.5: 327건 승률 78% +$1,063, 앞/뒤 6개월 +$477/+$586, 청산 5.5%(앞 4.7%/뒤 5.9%), 마이너스 달 0/13, 최대 낙폭 -$114 (원화 모델 81-200위 +$2,354·낙폭 -$898). 처음 보는 코인 교차 시험도 앞뒤 +. 상장 180일↑이면 청산 9.8%로 탈락
- **prob_model.py**: `profile='binance_v3'` 추가 — `build_dataset_v3`(REF 코인 4시간마다, x4 = REF 평균 대비), `v3_ref_members`(백테스트와 같은 REF 정의, 합성 데이터로 일치 확인), `V3_FEATURES`, 재학습 1주(`V3_RETRAIN_HOURS`), `python prob_model.py binance_v3`
- **trading_server.py**: `BINANCE_UNIVERSE`='v3'(매일 09시 필터 후 24h 거래대금 상위 `BINANCE_TOP_N`=300, `universe_binance.json` 서버·수집기 공유, 백그라운드 계산), `BINANCE_PROB_PROFILE`='binance_v3'(모델 없으면 원화 모델로 대신하지 않음), 시장 4h 평균은 REF 기준, 판정 가드 `_binance_v3_guard`(상장 730일↑·1h ATR<2.5·7일<+50%, 롱·숏), 채점 최소 간격 180초, OI·롱숏비 캐시 30분(바이낸스 탭만)
- **data_collector.py**: `BINANCE_V3_MODEL_JOBS`=True — 20시간마다 바이낸스 1시간봉 이어받기 + V3 1주마다 재학습
- **trading_client.py**: 설명 창 바이낸스 탭 문구만 갱신(자동진입 로직 변경 없음 — 가드는 서버 판정에서)
- 영향: 수집기의 바이낸스 판정 기록(signal_outcomes_verdict_binance.csv)도 새 대상·모델·가드 기준 → 이 파일을 따라가는 live_trader.py(실전)도 새 기준으로 진입하게 됨(live_trader 코드는 변경 없음)
- 검증에 없던 것: `V2_SHORT_RSI_MIN`(RSI≥50) 규칙은 서버에 그대로 적용됨, 롱 판정은 V3로 검증 안 함(가드만 같이 적용)
- 되돌리기: 서버 `BINANCE_UNIVERSE = "krw"`, `BINANCE_TOP_N = 40`, `BINANCE_PROB_PROFILE = "krw"`, 수집기 `BINANCE_V3_MODEL_JOBS = False` 또는 backups\20261125_v3_binance\

## 2026-11-25 (수동, 15시 KST, 사용자 요청) — 포지션 탭 구분에 따라 투입·수익 금액 표시

- **trading_client.py** `_update_invested_pnl_labels` 추가: 위쪽 '투입'·'수익'이 포지션 탭에서 고른 구분만 합산 — 전체 = 모든 포지션, 자동진입 = "투입(자동)/수익(자동)", 사용자 진입 = "투입(사용자)/수익(사용자)". 탭 누르면 바로 바뀜. 현금·총자산·외부통장은 계좌 전체 그대로
- 설명 창 '포지션 패널' 항목에 한 줄 추가
- 테스트: py_compile 통과, 스텁 import로 전체 $120/+20.30 · 자동 $30/+2.59 · 사용자 $90/+17.71 확인(GUI 실행 테스트는 못 함)
- 클라 재시작해야 적용. 되돌리기: backups\20261125_pos_src_sum\trading_client.py

## 2026-11-25 (수동, 15시 KST, 사용자 요청) — 모델 숏 RSI≥50 + 자동진입 하락장 롱 레짐을 바이낸스로 통일

- **trading_server.py** `apply_prob_filter`(판정 v2 모델 숏): `V2_SHORT_RSI_MIN = 50` — RSI 50 미만이면 모델 숏 대신 "숏후보 RSI xx<50 대기". 빗썸·업비트·바이낸스 탭·PC 수집기 판정 공통
  - 근거(빗썸 5분 로그 14일 11/11~11/25, 독립 12h 쿨다운): 학습 판정 숏 70→63건, 12h 86→89%, 24h 84→86%(시장대비 +1.60→+2.08), 10배 청산 14.3→12.7%. 홀드 7건은 전부 RSI≥50이라 변화 0(자동 적용 기준의 홀드 개선 조건은 미충족 → 사용자 승인으로 적용)
  - 가상 백테스트(바이낸스 코인만, 10일): 10배·12h 38건 +286%·청산 1 → 37건 +386%·청산 0 / 3배·48h 17건 +$95.9 그대로
- **trading_client.py** 자동진입 '하락장이면 롱 자동진입 안 함': `AUTO_BEAR_REGIME_EX = "binance"` — 빗썸·업비트·바이낸스 판정 모두 바이낸스 스냅샷(server_market_binance.csv) 레짐으로 판단(`_snapshot_regime`). 못 읽으면 예전처럼 화면 레짐
  - 계기: 11/24 12:00 ETH·12:16 HIVE 바이낸스 롱이 '하락장 롱 제외'로 건너뛰어짐(그때 서버 바이낸스 레짐 상승장, 빗썸 하락장). 원인 = 안 보이는 거래소 스냅샷을 읽은 뒤 화면용 `current_regime`을 원래 탭 값으로 되돌리고 나서 판단 → 빗썸 레짐 사용
  - 설명 창 자동진입 문구에 '바이낸스 레짐 기준' 추가. live_trader.py는 원래 바이낸스 판정 파일의 레짐을 씀(변경 없음)
- 테스트: py_compile 통과. 서버 스텁 import로 RSI 40 → 대기·RSI 62 → SHORT·RSI 없음 → SHORT(예전대로), calc_verdict 정상. 클라 스텁 import로 `_snapshot_regime`(상승장 읽힘·없는 거래소 None) 확인
- SETTINGS.md·SETTINGS.pdf 갱신. 서버는 원격 restart 명령, 클라는 restart_if_changed(매시간) 또는 수동 재시작으로 반영
- 되돌리기: `V2_SHORT_RSI_MIN = 0`, `AUTO_BEAR_REGIME_EX = ""`(각 거래소 자기 레짐 — 버그 수정은 유지) 또는 backups\20261125_short_rsi50_bear_regime\

## 2026-11-25 (자동, 06:00 KST) — 변경 없음

- 자동 적용 기준 통과 후보 0. 판정 숏 후보(RSI≥50·RSI≥60·분산≥40·ATR<2·숏−롱>20)는 홀드 독립 5~7건(<10)이라 보류. 가장 유망: 판정 숏+RSI≥50(학습 12h 86→89%, 청산 14.3→12.7%, 10배 가상 +286→+386%, 홀드는 전부 RSI≥50이라 판단 불가)
- 바이낸스 탭 판정 숏 6·롱 1(11/24 10:10~), 숏 12h 3/3 승. 예외: 클라 자동진입이 바이낸스 롱 ETH·HIVE를 '하락장 롱 제외'로 건너뜀(서버 바이낸스 레짐은 상승장, 빗썸만 하락장) — 자동진입 로직은 자동 수정 범위 밖이라 사용자 확인 요청
- 실제 모의 계좌 총자산 $949.58(시드 대비 -5.0%), 확정 14건 -$112.94(강제청산 4건 그대로), 보유 7개 +$63.88
- 리포트: reports\report_20261125.md

## 2026-11-24 (수동, 20시 KST, 사용자 요청) — 강제청산 코인 재진입 차단 48h → 7일

- 이유: 모의 강제청산 4건 중 ELSA가 두 번(11/22·11/23) 털리는 등 같은 코인 반복 청산
- **trading_client.py**: `AUTO_LIQ_BLOCK_H` 48 → 168 / **live_trader.py**: `LIQ_BLOCK_H` 48 → 168 (차단 기준은 그대로 강제청산 시각부터, 같은 방향만)
- 근거(binance_backtest2_trades.csv 재집계, D 원화 거래소 코인·원화 모델, 25/11~26/11, 숏 $30·3배·48h): 현행 239건 청산 14(5.9%) $+564 최악월 -$69 → 7일 233건 청산 11(4.7%) $+613(앞/뒤 +$336/+$277) 최악월 -$18. 30일 $+600, 영구 $+447, 상장 1년↑ $+502, ATR<2.5% $+483(청산 3·건수 153), 2배 레버리지 $+284(청산 7). 기존 거래 목록에서 빼는 근사라 빈자리 신규 진입은 미반영
- 반영: 클라는 restart_if_changed(매시간)가 코드 변경 감지해 서버·클라 재시작. live_trader는 재시작해야 적용
- 되돌리기: 두 값을 48로, 또는 backups\20261124_liq_block_7d\

## 2026-11-24 (수동, 17시 KST, 사용자 요청) — 업비트 지표 기록을 claude_view에 추가(청산 종목 지표 비교용)

- 이유: 강제청산 4건(PIEVERSE·ELSA×2·PROM)이 전부 업비트 판정이라 진입 순간 지표를 비교하려 했는데, 업비트 코인 지표는 원본 폴더 스냅샷(현재값)뿐이고 과거 기록이 trading 폴더에 없음
- **trading_server.py** (매매·판정 로직 변경 없음, claude_view/ 쓰기만 추가):
  - `log_entry_snapshot` — open/open_force/open_manual 성공 시 그 순간 해당 거래소 지표 한 줄을 `claude_view/entry_snapshots.csv`에 추가(RSI·ATR·BB·펀딩·OI·거래대금·recent_pct·max_lev·liq_risk·판정·p_up·exp4·listing_days 등)
  - `write_upbit_view_log` — 업비트 감시 코인 지표를 5분마다 `claude_view/upbit_market_log_YYYYMM.csv`에 추가
  - `_CLAUDE_VIEW_FILES`에 `signal_outcomes.csv` 추가(빗썸·업비트 신호 세부점수 과거 기록)
- 테스트: py_compile 통과, 함수 단독 실행으로 두 CSV 생성·헤더·값 확인
- 되돌리기: backups\20261124_claude_view_upbit\trading_server.py 또는 `CLAUDE_VIEW = False`

## 2026-11-24 (수동, 11시 KST, 사용자 요청) — 빗썸·업비트 목록 바이낸스 제외 보강(1000배수 코인·스테이블)

- 확인: 아침 리포트의 'SKY·LSK·IOST 자동진입' 건은 코드 오류가 아님 — 바이낸스 제외 코드가 서버에 반영된 건 11/24 02:09 재시작(02:12~02:13 목록 재계산) 이후. 그 전(22:29·01:01·01:04)엔 옛 목록으로 돌던 서버. 재계산 이후엔 빗썸·업비트 쪽 바이낸스 코인 진입 없음
- 대신 재계산된 목록에서 남은 구멍 2개 발견: ① 바이낸스가 `1000PEPE`·`1000SHIB`·`1000BONK`·`1000XEC`처럼 배수 붙여 상장한 코인은 이름이 안 맞아 빗썸·업비트 목록에 남음(PEPE·SHIB·BONK·XEC) ② 스테이블코인 USDT·USD1이 목록에 들어감
- **trading_server.py**: `_universe_binance_set` — 바이낸스 코인명에서 앞 숫자(1000000/10000/1000/1M) 뗀 이름도 제외 집합에 추가, `UNIVERSE_EXCLUDE_STABLE`=True면 `UNIVERSE_STABLES`도 제외. 저장 목록에 `ex_ver` 기록, `UNIVERSE_EX_VER`(2)보다 낮으면 `_universe_due`가 바로 재계산
- 테스트: py_compile 통과, 스텁 import(네트워크 막음)로 import·`_universe_binance_set`(1000PEPE→PEPE, 1INCH 그대로, 스테이블 포함, 조회 실패 시 None=이전 목록 유지)·`_universe_due`(옛 목록 True / 새 목록 False) 확인
- 서버는 원격 restart 명령으로 재시작 → 1~3분 뒤 `[유니버스] … 갱신` 줄에서 PEPE·SHIB·BONK·XEC·USDT·USD1 빠졌는지 확인. 빈자리는 다음 순위 코인으로 채워짐
- 되돌리기: backups\20261124_universe_fix\trading_server.py 또는 `UNIVERSE_EXCLUDE_STABLE = False`(1000배수 제외는 되돌리기 파일로)

## 2026-11-24 (수동, 사용자 요청) — 조건식 1년 재검증: 롱 색칠 끔 + 관찰 롱 표시 + 숏 v5

- 근거: reports\cond_1y_48h_20261124.md (업비트·빗썸 1h봉 2025-11-21~2026-11-21, 42종목, 48h 정리, 같은 종목 48h 쿨다운). 무작위 롱 41.1% / 숏 55.1%
- **숏 조건식 v5** `short_conditions_import_v5.txt`: v4에서 `rsi > 75 && vol_z < -0.5`(59.0%, 뒤 6개월 48%) 제거. 남은 검증 6절 60.8~67.9%, 전체 64.2%(1,074건). OI·롱숏비율 7절은 1년치 없어 그대로 둠. 클라에서 가져오기 필요
- **롱**: v8 절 43.7%/49.8%(OI 절은 5분 로그 24%) → 전부 버림. 차트 강의식 패턴 15개×시장 필터 5개 탐색도 앞뒤 6개월 모두 60% 넘는 조합 0
- **trading_client.py**: `LONG_COND_COLOR_OFF = True` — 초록 계열 조건식은 카드 색칠 안 함(목록 유지). `OBSERVE_LONG_ON/EXPR/COLOR` — `funding < -0.01 && rsi < 35 && btc_up > 0`이면 연파랑 배경 + "👀 관찰 롱" 뱃지(판정·자동진입 무관, 1년 143건 60.1%·앞 57%/뒤 67%). 조건식 변수 `btc_up`(업비트 KRW-BTC 1h 종가 > EMA120, 5분마다 백그라운드 갱신). 설명 창 '카드 테두리·뱃지' 문구 갱신
- 서버 판정 조건식(VERDICT_LONG/SHORT_COND)·자동진입 로직 안 건드림
- 테스트: py_compile 통과, 스텁 import로 btc_up 계산(가짜 상승 캔들 → 1)·관찰 조건 매칭(펀딩 -0.02·RSI 30 → 참, 펀딩 +0.005 → 거짓)·롱 색 판별 확인
- **클라이언트 재시작 필요**. 되돌리기: backups\20261124_long_cond\trading_client.py 또는 `LONG_COND_COLOR_OFF = False`, `OBSERVE_LONG_ON = False`

## 2026-11-24 (자동, 06:00 KST) — 변경 없음

- 자동 적용 기준 통과 후보 0. 판정 숏 계열 후보(RSI≥60·숏−롱>20·분산≥40 등)는 홀드 독립 표본 4~8건(<10)이라 보류
- 바이낸스 탭 판정 0건(11/23 19:30~11/24 05:54): 원화 모델 exp4가 바이낸스 캔들에서 -0.87~+0.59 → V2 숏 컷(-0.5) 거의 안 걸림. 바이낸스 설정은 사용자 결정이라 변경 안 함, 보류 목록에 기록
- 실제 모의 계좌 총자산 $908.29(시드 대비 -9.2%), 강제청산 누적 4건(업비트) -$135.19
- 수집 11/23 07:30 복구 확인(00:55~07:30 공백)
- 리포트: reports\report_20261124.md

## 2026-11-23 (수동, 23시 KST, 사용자 요청) — 빗썸 안정 유니버스 0개 버그 수정

- 증상: 태블릿에서 빗썸 목록 계산 결과 0개(universe_krw.json bithumb members 0, 22:14) → 학습 코인 중 바이낸스 없는 12개로만 감시
- 원인: 빗썸 public 캔들(24h)이 최근 200개까지만 줘서 상장일수가 전부 200일 → 365일 컷에서 전부 탈락(바이낸스 제외 전부터 있던 문제). 유의종목 판정은 정상(market_warning NONE)
- **trading_server.py**: `_universe_stats_bithumb` 상장일수를 빗썸 v1 주봉(`/v1/candles/weeks`, 최대 200주)×7로 보충. 후보 10개 미만이면 저장 안 하고 이전 목록 유지 + 진단 출력(조회/상장일↑/유의/최장 일봉수). 갱신 실패 시 30분 뒤 재시도(매분 전체 재조회 방지)
- 0개로 저장된 빗썸 항목은 로드 때 무시돼 재시작 직후 다시 계산
- 테스트: py_compile 통과. v1 주봉 응답은 태블릿에서 확인 필요(실패하면 예전처럼 빗썸 후보 부족 → 이전 목록 유지)

## 2026-11-23 (수동, 21시 KST, 사용자 요청) — 포지션 탭 안에 자동진입 / 사용자 진입 구분 탭

- **trading_client.py** 포지션 화면 정렬 버튼 옆에 '전체 / 자동진입 / 사용자 진입' 탭(개수 표시). 자동 = auto_entry_positions.json에 있는 티커, 나머지는 사용자 진입. 카드 헤더에 '자동'(파랑)/'수동'(노랑) 태그
- 자동진입 포지션에 수동으로 물타기하면 계속 '자동'으로 보임(티커 단위 구분)
- 테스트: py_compile 통과(GUI 실행 테스트는 못 함). 클라 재시작해야 적용. 되돌리기: backups\20261123_pos_src_tabs\trading_client.py

## 2026-11-23 (수동, 21시 KST, 사용자 요청) — 빗썸·업비트 감시 목록은 바이낸스 선물에 없는 코인만

- 배경: 바이낸스 선물에 있는 코인은 바이낸스 탭이 맡으니 빗썸·업비트 목록에서는 빼기로 함(사용자 결정)
- **trading_server.py** 안정 유니버스: `UNIVERSE_EXCLUDE_BINANCE=True` — 후보에서 바이낸스 USDT 무기한 선물 코인 제외(`_universe_binance_set`, exchangeInfo). 바이낸스 목록 조회 실패면 갱신 미루고 이전 목록 유지. 저장된 universe_krw.json이 제외 적용 전 목록(ex_bn 없음)이면 재시작 직후 바로 다시 계산(1~3분), 그 사이에도 바이낸스 코인은 걸러서 시작. 조회 부족 기준을 min(40, 후보 절반)으로
- 영향: 빗썸·업비트 목록 코인은 전부 NOFUT → 숏 판정 대기(SHORT_REQUIRE_FUTURES), 클라 자동진입은 '바이낸스 선물 없음'으로 건너뜀. 자동진입·live_trader는 사실상 바이낸스 탭만. 바이낸스 탭 대상(history/ 코인 ∩ 바이낸스 선물)은 그대로
- 바이낸스에 없는 코인으로 만든 유니버스는 백테스트 안 됨(universe_backtest3는 바이낸스 1h봉 기준)
- 테스트: 가짜 데이터로 제외·폴백·재계산 조건 확인, py_compile 통과
- 서버 재시작해야 적용. 되돌리기: `UNIVERSE_EXCLUDE_BINANCE = False` 또는 backups\20261123_krw_no_binance\trading_server.py

## 2026-11-23 (수동, 20시 KST, 사용자 요청) — 하락장 롱 대기·자동진입 하락장 롱 제외를 거래소별 자기 레짐으로

- 배경: 사용자 결정(시뮬 단계라 실제 돈 아님) — 빗썸·업비트·바이낸스 셋 다 '자기 거래소 레짐'으로 롱을 막고/풀고, 예외 케이스를 잡아 개선
- **trading_server.py** `apply_prob_filter`: 결과에 regime이 없으면 `_regime_of(exchange)`(빗썸/업비트/바이낸스 각자 레짐). 전엔 업비트 롱 판정이 빗썸 레짐(하락장)으로 막히고 있었음. 빗썸·바이낸스는 원래 자기 레짐
- 클라 자동진입은 원래 스냅샷 행의 그 거래소 레짐을 봐서 변경 없음
- 바이낸스 탭 롱은 백테스트 미검증(롱 판정 점수에 OI·CVD 등이 필요해 과거 캔들로 재현 불가) — 일일 리포트에서 실측 추적
- 테스트: 빗썸 하락장·업비트 고변동성·바이낸스 횡보장에서 같은 롱 후보 → 빗썸만 대기. py_compile 통과
- 서버는 원격 restart 명령으로 재시작. 되돌리기: backups\20261123_regime_per_exchange\trading_server.py

## 2026-11-23 (수동, 19:4x KST, 사용자 요청) — 서버 원격 재시작/종료 명령

- **trading_server.py**: `server_cmds`에 action `restart`/`shutdown` 처리. restart = 잔고·포지션 저장·잠금 파일 삭제 후 종료코드 75 → run_server.bat가 '비정상 종료'로 보고 30초 뒤 새 코드로 다시 켬. shutdown = 저장 후 코드 0(bat도 끝). 터미널 창을 원격으로 못 닫아서 넣음
- 테스트: restart 명령 → 결과 ok 기록 후 종료코드 75 확인. py_compile 통과
- 이번 한 번은 지금 떠 있는 옛 서버가 이 명령을 몰라서 작업 관리자로 서버 python만 종료(bat가 30초 뒤 새 코드로 다시 켬)

## 2026-11-23 (수동, 19~20시 KST, 사용자 요청) — 바이낸스 탭 추가 (바이낸스 데이터 검증 → 적용)

- **1단계 검증**
  - `binance_history_backfill.py`(신규): history_binance/ 1시간봉을 과거 쪽으로 1100일까지 보충(522종목 +435만 줄, 실패 0). 데이터 2023-11-19~
  - `binance_backtest2.py`(신규, `run_binance_longtest.bat`): 모델 2개(원화 학습 / 바이낸스 학습, 월별 워크포워드) × 대상 코인 4개 × ATR<3% 필터. 결과 reports/binance_backtest2_20261123.md
  - 통과 기준(앞/뒤 6개월 둘 다 +, 청산 ≤6%) 통과 최고: **원화 거래소 코인 · 원화 모델 239건 승률 72% 건당 +5.4% 청산 5.9% +$564(+$294/+$269)**
  - 바이낸스 학습 모델은 수익은 컸지만 청산 22~28%로 전부 탈락(24h 상위 40 +$1,571·청산 28.4%·최악월 -$692). 24h 거래대금 상위 40 + 원화 모델은 -$609(청산 21.2%)
- **2단계 적용**
  - **trading_server.py**: 바이낸스 파이프라인(`BINANCE_ENABLED`) — 대상 `BINANCE_UNIVERSE='krw'`(history/ 코인 중 바이낸스 선물 있는 것, 지금 28개 안팎), 바이낸스 선물 1h 캔들·현재가·24h 거래대금(공개 API)로 빗썸/업비트와 같은 점수·판정·확률필터, `server_market_binance.csv`. 확률모델은 `BINANCE_PROB_PROFILE='krw'`. 대상 코인·바이낸스 탭 포지션 코인은 latest_prices_usd도 바이낸스가로 갱신. 주문 명령 exchange='binance' 허용, 차트·디스코드(라벨 '바이낸스')·상장일수(onboardDate) 지원. 점수 가중치 학습 로그(signal_outcomes.csv)엔 안 넣음
  - **trading_client.py**: 거래소 토글 '빗썸 | 업비트 | 바이낸스', 바이낸스 탭 가격 $ 표시, 자동진입 백그라운드 체크가 안 보이는 거래소 전부(3개), 설명 창 문구
  - **data_collector.py**: 매 주기 바이낸스 탭도 채점 → `market_data_log_binance_YYYYMM.csv`, `signal_outcomes_verdict_binance.csv`. `BINANCE_MODEL_JOBS=False`(True면 바이낸스 1h봉 이어받기 + 바이낸스 모델 재학습)
  - **prob_model.py**: `profile='binance'` 경로(history_binance → models/prob_model_binance.pkl/_lite.json, 매시 24h 거래대금 상위 100만 학습). 원화 모델 동작은 그대로. `python prob_model.py binance`
  - **live_trader.py**: `SIGNAL_SOURCES=("binance",)` — 바이낸스 탭 판정(signal_outcomes_verdict_binance.csv)을 따라 주문(event_id 앞에 bn_). 예전처럼 빗썸 판정은 ("krw",), 둘 다는 ("krw","binance")
- 스모크 테스트(바이낸스 API 가짜 응답): 대상 코인 선정·1h/10m 캔들·채점·확률필터(원화/바이낸스 모델)·스냅샷·score_updater 루프·srv_open(binance)·수집기 바이낸스 기록 통과. py_compile 통과
- SETTINGS.md/PDF 갱신(1-1 바이낸스 탭). **서버·클라이언트 재시작 필요**(수집기는 자동). 되돌리기: backups\20261123_binance_tab\ 또는 `BINANCE_ENABLED = False`

## 2026-11-23 (자동, 06:00 KST) — 변경 없음 · ⚠ 01:01부터 수집 0개 저장

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 표면 기준 통과 1건(판정 SHORT +분산≥40: 학습 12h 83→89%·홀드 93→100%)은 14일 창 이전(10/15~11/09)에서 개선 없음, 숏만 10배 시뮬 +372→+308%, 자동진입 3배·48h +$103→+$43이라 보류. 사용자 추적: 숏 +RSI≥60 홀드 8건·24h 92→83%·자동진입 $103→$43, 숏−롱점수>20 대기 근거 없음(+249→+170%)
- **⚠ 수집 멈춤**: 11/23 01:01부터 매 사이클 '0개 티커 로그 저장'(빗썸 캔들 API 응답 이상 추정 — 과거 캔들 갱신에서 빗썸 종목 `string indices must be integers` 오류, 업비트 정상). 워치독은 로그 줄이 찍혀서 미발동. 수동 확인 필요
- **수집(00:56까지)**: 24h 287회·공백 0·매회 40종목. 재시작 12(전부 코드 변경 감지)·워치독 0. 모델 11/23 02:33 재학습(p_up IC 0.131, exp4 IC 0.213)
- **시뮬(바이낸스 코인만)**: 10배·12h 10일 33건 +249%(청산 1), 자동진입 3배·48h 10일 정리 15건 +$102.9($1,102.9, 청산 0)

## 2026-11-22 (수동, 12:5x KST, 사용자 요청) — 사용자 정의 current_seed = 총자산

- 배경: current_seed가 '현금'(포지션 증거금 제외)이라 포지션이 열려 있으면 거의 항상 start_seed보다 작아서, 예시 규칙이 사실상 $30 고정으로 동작
- **sizing_rule.py**: current_seed = 총자산(현금 + 보유 포지션 증거금 + 평가손익), 새 변수 `cash` = 현금
- **trading_client.py**: 서버 잔고 + 포지션(amount + pnl) 합. 같은 주기 여러 건이면 cash만 줄고 총자산은 그대로
- **live_trader.py**: 실거래 = 바이낸스 지갑 잔고 + 모든 포지션 미실현 손익, 모의 = 가상 현금 + 봇 포지션 증거금 + 추정 손익
- '현금의 %' 모드는 그대로 현금 기준
- 테스트: 현금 729.68 + 포지션 증거금 270 + 평가 +120 = 1,119.68 → 예시 규칙 $33(강한 숏 $66). py_compile 통과
- **클라이언트 재시작 필요**. 되돌리기: backups\20261122_equity_seed

## 2026-11-22 (수동, 12:3x KST, 사용자 요청) — 1회 진입 금액 '사용자 정의'(C언어 형식 if/else) 모의·실전

- 진입 금액 방식 3개: **고정 $ / 현금의 % / 사용자 정의**
- 새 파일 **sizing_rule.py**: eval 안 쓰는 자체 해석기. 변수 start_seed(처음 시드)·current_seed(지금 현금)·open_positions·is_short·strong_short·leverage, 결과 position_size. if / else if / else, `= ;`, + - * / %, == != < <= > >=, && || !, int round min max abs, // /* */ 주석. 등록 전 `check()` — 문법·철자(모르는 변수)·읽기 전용 변수 대입·position_size 누락·예시 4개(시드 그대로/+20%/-20%/-60%) 실제 계산(0으로 나눔, 현재 시드보다 큰 금액, 전부 0) 검사
- **trading_client.py**: 자동진입 설정 창에 '사용자 정의' 칸(처음 시드 $ + 규칙 입력 + 문법 검사 버튼). 검사 통과 못 하면 저장 안 됨. auto_entry.json `amt_mode="rule"`, `rule`, `start_seed`(기본 = 서버 bank_total_deposit). 실행 중 규칙 오류면 auto_entry_log에 fail 기록하고 그 신호는 건너뜀, 결과 $1 미만이면 skip
- **live_trader.py / live_trader_gui.py**: GUI '사용자 정의' + '규칙 편집·검사' 창(통과해야 live_sizing_rule.txt 저장), 콘솔은 시작 때 `r`. start_seed는 입력값 → 없으면 처음 실행 때 현금을 live_state.json에 기록해 계속 씀
- 강한 숏 2배 체크가 켜져 있으면 규칙 결과에도 2배(규칙에서 strong_short로 직접 정하려면 체크 해제)
- 테스트: 예시 규칙 start 1000 → current 1100 = $33, 900 = $30. 클라 로직 스텁 테스트 숏 2건 $33 / 강한 숏 $32×2=$64(앞 건만큼 현금 차감). live 모의 1000→$30, 1044.91→$31(강한 숏 ×2 $62). 오류 검사 11종 확인. py_compile 통과
- **클라이언트·live_trader 재시작 필요**(서버는 안 바뀜). 되돌리기: backups\20261122_sizing_rule

## 2026-11-22 (수동, 12시 KST, 사용자 요청) — Claude 보고용 사본(claude_view) + 1회 진입 금액 '현금의 %' (모의·실전)

- 배경: 윈도우에서도 서버·클라 SCRIPT_DIR 이 `/storage/emulated/0/Documents`(= `C:\storage\emulated\0\Documents`)로 잡혀서 모의 잔고·포지션·자동진입 기록이 trading 폴더 밖에 있었음 → Claude 점검에서 못 읽음
- **trading_server.py**: `write_claude_view()` — 1분마다 `trading\claude_view\`에 server_account.csv·trade_history_usd.csv·simulation_data_usd.csv 사본 + `server_status.json`(잔고·포지션). 원본 위치는 그대로. `CLAUDE_VIEW = False`면 끔
- **trading_client.py**: 1분마다 auto_entry_log.csv·auto_entry_positions.json·auto_entry.json 사본 + `client_status.json`. 자동진입 설정 창에 **1회 진입: 고정 $ / 현금의 %** 선택(`amt_mode`, `pct`, 기본 `AUTO_ENTRY_AMT_MODE="usd"`, `AUTO_ENTRY_PCT=3`). % 모드는 진입할 때마다 그 시점 현금(서버 balance) 기준 — 정리로 현금이 늘면 금액도 늘어남. 같은 주기 여러 건이면 앞 건 증거금만큼 빼고 계산. 강한 숏 2배는 그 위에 곱함
- **live_trader.py / live_trader_gui.py**: 같은 방식. `Trader(margin_pct=…)` — 실거래는 바이낸스 사용 가능 USDT, 모의(--dry)는 가상 현금(`DRY_SEED_USDT=1000`, live_state.json `dry_cash`, 진입 때 빼고 정리 때 증거금+손익 더함)의 %. 콘솔은 시작 때 `p` 입력하면 % 모드, GUI는 '고정 / 현금의 %' 라디오. 1분마다 `claude_view\live_status.json`(설정·잔고·보유·증거금 손익%)·live_trades.csv 사본·live_log_tail.txt(마지막 300줄). API 키는 안 씀
- `.gitignore`에 `claude_view/` 추가(잔고 정보 깃허브에 안 올라감)
- 스모크 테스트: live_trader 모의 10% → 현금 1000에서 100 진입, +29.7 정리 후 1029.7의 10% = 102.97(강한 숏 ×2 = 205.94). py_compile 통과
- **서버·클라이언트·live_trader 재시작 필요**. 되돌리기: backups\20261122_claude_view_pct

## 2026-11-22 (수동, 09:5x KST, 사용자 요청) — 자동진입: 보고 있는 탭과 상관없이 빗썸·업비트 둘 다

- 배경: `_auto_entry_check`가 화면에 띄운 거래소 스냅샷만 봐서, 노트북이 빗썸 탭에 있는 동안 업비트 판정(KERNEL·BREV 롱, VVV·ENSO 숏 등)은 한 번도 체크 안 됨
- **trading_client.py**: `_auto_entry_bg_check()` 추가 — poll_files마다 안 보이는 거래소 CSV가 바뀌었으면 읽어서 `_auto_entry_check(rows, ex=다른거래소)`. read_market_snapshot이 바꾸는 화면용 전역값(컷·기준봉·레짐)은 읽은 뒤 되돌림. `_auto_entry_check`에 `ex` 인자 추가(없으면 기존처럼 현재 탭)
- 포지션 화면을 보고 있어도 poll_files는 계속 돌아서 자동진입 동작함(기존과 같음)
- 처음 읽을 때 떠 있던 판정은 기준값으로만 기록(새로 뜬 것부터 진입). py_compile 통과
- **클라이언트 재시작 필요**. 되돌리기: backups\20261122_auto_bothex\trading_client.py

## 2026-11-22 (수동, 09시 KST, 사용자 요청) — 서버 숏 판정 바이낸스 선물 코인만 복구(SHORT_REQUIRE_FUTURES)

- 배경: 11/21 21시 덮어쓰기로 사라져서 11/21 20:37부터 NOFUT 숏 판정(SNT·AMO 등)이 다시 나오고 있었음(클라 자동진입은 NOFUT 건너뛰기가 복구돼서 진입은 안 됨)
- **trading_server.py**: `SHORT_REQUIRE_FUTURES = True` + `_short_futures_apply()` 다시 넣음 — v2 경로·구 경로·p_up 없음 경로·verdict_raw 모두. 06~07시 수동 변경(가격 없음 삭제·환불, 1h 피처)은 그대로 유지
- 스모크 테스트: NOFUT 숏 → '숏후보 바이낸스 선물 없음 대기', 바이낸스 숏·롱은 그대로, 플래그 끄면 숏 복귀. py_compile 통과
- **서버 재시작 필요**(수집기는 자동 재시작). 되돌리기: backups\20261122_restore_binance_short\trading_server.py

## 2026-11-22 (수동, 07시 KST, 사용자 요청) — 가격 없음 삭제 때 증거금 환불

- **trading_server.py** `_drop_position_no_price`: 포지션 삭제 시 증거금(amount)을 잔고(balance)로 그대로 돌려줌(손익·수수료 0). 진입 기록 삭제·청산 기록 없음은 그대로
- 스모크 테스트: 잔고 $100 + 가격 없는 $30 포지션 → 삭제 후 잔고 $130, 포지션·진입기록 없음
- **서버 재시작 필요**. 되돌리기: backups\20261122_drop_noprice\trading_server_refund_before.py(환불 없는 버전) / trading_server.py(기능 넣기 전)

## 2026-11-22 (수동, 07시 KST, 사용자 요청) — 가격 없어 청산 안 되는 포지션은 돈·기록째 삭제

- **trading_server.py** `srv_close`: 가격을 못 구하면(기존 재시도 후 +3초 더) `_drop_position_no_price()` — 포지션 삭제, 증거금 환불 없음, trade_history에서 그 포지션의 청산 안 된 진입/추가진입 기록 삭제, 청산 기록 안 남김. 성공으로 응답해서 클라 자동 정리 목록에서도 빠짐. 플래그 `DROP_NO_PRICE_ON_CLOSE = True`(False면 예전 동작). 부분청산은 그대로(가격 없으면 실패)
- 스모크 테스트: 가격 없는 가짜 포지션 → 삭제·잔고 그대로·진입기록만 삭제(다른 기록 유지), 가격 있는 포지션은 정상 청산. py_compile 통과
- 이미 trade_history_usd.csv에 쓰인 예전 부분청산 줄은 건드리지 않음
- SETTINGS.md/PDF 갱신. **서버 재시작 필요**(서버 기기에서 git pull 후). 되돌리기: backups\20261122_drop_noprice\trading_server.py 또는 `DROP_NO_PRICE_ON_CLOSE = False`

## 2026-11-22 (수동, 06시 KST, 사용자 요청) — 클라 자동진입 복구: 바이낸스 코인만 + 기본값 $30·3배·48h + 하락장 롱 제외 + 강한 숏 2배

- 배경: 11/21 21:16 덮어쓰기로 trading_client.py가 11/21 새벽 버전으로 돌아가 자동진입 기본값이 $200·10배·12h, 아래 규칙들이 빠져 있었음
- **trading_client.py**
  - `_auto_entry_check`: 카드 행 liq_risk에 NOFUT이면 롱·숏 모두 건너뜀(기록 "바이낸스 선물 없음") / 롱이고 레짐 하락장이면 건너뜀(`AUTO_ENTRY_SKIP_BEAR_LONG`, 설정 창 체크 `skip_bear_long` 기본 켬, 기록 "하락장 롱 제외") / 숏이고 exp4 ≤ -1.0%면 진입 금액 ×2(`AUTO_ENTRY_STRONG_SHORT_EXP4`·`AUTO_ENTRY_STRONG_MULT`, 체크 `strong_x2` 기본 켬, 기록 금액에 반영)
  - 기본값 `AUTO_ENTRY_USD` 200→30, `AUTO_ENTRY_LEVERAGE` 10→3, `AUTO_ENTRY_HOLD_H` 12→48. 설정 창에 체크박스 2개·추천 문구, 버튼 표시에 '숏강2배·하락롱X', 설명 창 문구 갱신
  - 이미 저장된 auto_entry.json이 있는 기기는 그 값(usd·lev·hold_h)이 우선 — 설정 창에서 직접 바꿔야 함
- 스모크 테스트(가짜 판정): SNT(NOFUT) 건너뜀, ETH 롱(하락장) 건너뜀, CHR 숏(4h예상 -1.11%) $60, A 숏(-0.94%) $30. 두 체크 끄면 CHR $30·ETH 롱 진입. py_compile 통과
- 아직 미복구: 서버 `SHORT_REQUIRE_FUTURES`(NOFUT 숏 판정 대기)
- SETTINGS.md/PDF 갱신. **클라 재시작 필요**. 되돌리기: backups\20261122_autoentry_restore\trading_client.py(바이낸스만 넣은 상태) / backups\20261122_binance_auto\trading_client.py(손대기 전)

## 2026-11-22 (자동, 06:00 KST) — 변경 없음 · ⚠ 11/21 수동 변경 소실 발견

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 14개 중 기준 통과 0건 — 롱후보 +ATR≥1.2는 학습 12h 49→56%·홀드 54→66%로 이틀째 양쪽 개선이지만 학습 12h 10배 청산 1.3→2.7%. 사용자 추적 후보: 숏 +RSI≥60은 학습 12h 82→90%지만 홀드 24h 83→78%·자동진입 시뮬 $118→$49, 숏−롱점수>20 대기는 시뮬 +180→+101%(최근 2주 근거 없음)
- **⚠ 코드 되돌림**: 11/21 20:3x~21:16 `trading_server.py`·`trading_client.py`가 11/21 새벽 사본 기준으로 덮어써짐. 서버 `SHORT_REQUIRE_FUTURES`/`_short_futures_apply` 없음(20:32 이후 '바이낸스 선물 없음 대기' 0행, NOFUT 숏 판정 SNT·AMO 부활), 클라 자동진입 기본값 $200·10배·12h로 돌아가고 바이낸스 없는 코인 건너뜀·하락장 롱 제외·강한 숏 2배 코드 없음. 1h 피처 수정·'자동' 열만 남음. 마지막 정상본 추정: git `b0fd9d6`(11/21 16:51). 자동 작업 범위 밖(클라 자동진입 로직)이라 손대지 않음 — 수동 복구 필요
- **수집**: 최근 24h 287회·5분 초과 공백 0·매회 40종목. 재시작 6(전부 코드 변경 감지)·워치독 0. 일시 '가격 업데이트 실패(NoneType)' 4회. 모델 11/22 05:44 재학습(p_up IC 0.127, exp4 IC 0.211, 42티커)
- **시장**: 40종목 24h -4.4% → 15시 -5.3% → 05:53 +2.3%. 레짐 하락장 100%. 판정 롱 0(롱후보 p≥0.55&4h>0.2 117행 하락장 대기, 홀드 하락장 대기 롱 12h 95%(19))
- **시뮬(바이낸스 코인만)**: 10배·12h 10일 36건 +180%(청산 1), 자동진입 3배·48h 10일 정리 14건 +$97.3($1,097)

## 2026-11-21 (수동, 20시 KST) — 기준봉 1h 아닐 때 확률모델 꺼지던 버그 수정 + 기록 보기 '자동' 열

- **버그**: `_pm_ticker_features`가 CANDLE_INTERVAL이 1h가 아니면(2h/6h/12h) None을 돌려줘서 p_up·exp4가 비었다. 그 결과 apply_prob_filter가 판정을 거르지 못하고 옛 점수 판정이 그대로 나갔다(판정 v2·확률필터·하락장/반등 대기·숏 손절차단 전부 무효, 순위 탭 빈 화면, 자동진입도 걸러지지 않은 판정으로 진입). 11/21 업비트 2h 기준봉에서 확인
- **수정**: trading_server.py `_pm_ticker_features(df, ticker, exchange)` — 기준봉이 1h가 아니면 그 티커의 1h봉을 따로 받아(5분 캐시 `_pm_feat_cache`) 피처 계산. process_ticker/_upbit 호출부에 티커·거래소 전달
- **trading_client.py**: 기록 보기 창에 '자동' 열(자동진입으로 산 거래 ✔ — 이 기기 auto_entry_log.csv의 성공 기록과 티커·방향·진입시각(-30초~+3분) 매칭). `from datetime import datetime` import 추가
- 서버·클라 재시작 필요. 백업: backups\20261121_autoentry\trading_server_before_1hfeat.py

## 2026-11-21 (수동, 14시 KST, 사용자 요청) — 강한 숏 진입 금액 2배(자동진입·live_trader 기본 켜짐)

- **trading_client.py**: 자동진입에서 숏이고 exp4(4h예상) ≤ -1.0%면 진입 금액 ×2 (`AUTO_ENTRY_STRONG_SHORT_EXP4`, `AUTO_ENTRY_STRONG_MULT`, 설정 창 체크박스 `strong_x2` 기본 켜짐), 설명 창 문구
- **live_trader.py**: 판정 사유의 '4h예상 x%'를 읽어 ≤ -1.0%면 진입 금액 ×2 (`STRONG_SHORT_EXP4`, `STRONG_MULT`), 시작할 때 '강한 숏 2배?' 질문(Enter=예), 상태·로그 표시
- **근거(1년 백테스트 25/11/21~26/11/21, 3배·48h·$30·같은 코인 건너뜀·하락장 롱 제외)**: 숏 4h예상 구간별 건당 ROI — ≤-1.0%: 앞 6개월 +11.8%(66건, 승률 79%)·뒤 +11.7%(53건, 72%) / -0.7~-1.0: +5.8%·-3.5% / -0.5~-0.7: +1.5%·+5.4%. 강한 숏만 2배 → +$887 → +$1,324(앞 +752/뒤 +572), 투입 대비 5.9→7.2%, 최대 동시 증거금 $570, 낙폭 -$119→-$205, 최악월 -$20→-$65. 같이 본 다른 아이디어(BTC 헤지 +$297, ATR 레버리지 +$815, 순위 바스켓 +$124, 72h +$923, RSI≥60 +$895)는 미적용
- 클라 재시작 필요. 되돌리기: backups\20261121_strong_short (또는 설정 창 체크 해제 / live_trader 시작 시 n)

## 2026-11-21 (수동, 11시 KST, 사용자 요청) — 자동진입 하락장 롱 제외 + 추천 기본값($30·3배·48h)

- **trading_client.py**: `AUTO_ENTRY_SKIP_BEAR_LONG = True`(설정 창 체크박스, 레짐 하락장이면 롱 자동진입 건너뜀·기록 "하락장 롱 제외"), 기본값 `AUTO_ENTRY_USD` 200→30, `AUTO_ENTRY_LEVERAGE` 5→3, `AUTO_ENTRY_HOLD_H` 24→48, 설정 창에 추천 문구, 설명 창 갱신. 이미 저장된 auto_entry.json이 있으면 그 값 우선
- **근거(1년 백테스트 25/11/21~26/11/21, 바이낸스 28종목, 같은 코인 건너뜀, $1,000·$30씩, 1h봉 꼬리 청산)**: 보유 12/24/36/48h 숏 3배 +$147/+297/+368/+446, 롱 3배 -$10/+49/+71/+121. 48h·$30: 3배 +$833(청산 16, 최악월 -$26) / 5배 +$1,087(청산 44, 9월 -$91). 하락장 롱 35건 승률 37%·-$40 → 제외 시 3배 +$887·5배 +$1,175. 5배는 -12% 손절 넣으면 +$1,064·청산 44→32(미적용, 서버 손절 필요)
- 클라 재시작 필요. 되돌리기: backups\20261121_autoentry_defaults

## 2026-11-21 (수동, 10시 KST, 사용자 요청) — 자동진입 기본값 5배·24h 정리 + 일일 리포트 24h 시뮬 추가

- **trading_client.py**: `AUTO_ENTRY_LEVERAGE` 10→5, `AUTO_ENTRY_HOLD_H` 12→24, 설명 창 기본값 문구. 이미 저장된 `auto_entry.json`이 있는 기기는 그 값이 우선 — 설정 창에서 직접 바꿔야 함
- **근거(1년 백테스트 25/11/21~26/11/21, 월별 워크포워드 p_up·exp4로 판정 v2 재현, 바이낸스 선물 28종목, $1,000·$20씩·같은 코인 건너뜀, 1h봉 고가/저가로 청산)**: 숏 12h 3x +$152 / 5x +$179 / 10x +$73(청산 74) → 24h 3x +$302 / 5x +$410(낙폭 -$190, 청산 37) / 10x +$365(청산 98, 뒤 6개월 -$72). 롱 24h 3~5x +$49~67(12h는 마이너스). 최근 5주 5분 실측 숏 5x 12h -$4 → 24h +$51. 진입 후 롱=숏 점수 같아지면 정리는 오히려 악화(5x 24h -$75)
- 한계: 업비트 1h 가격, 롱 후보 근사, 현재 상장 종목만(생존 편향)
- 일일 리포트 작업 지시문에 '24h 보유·5배' 시뮬 표 추가. 클라 재시작 필요. 되돌리기: backups\20261121_autoentry_24h5x

## 2026-11-21 (수동, 09시 KST, 사용자 요청) — 숏 판정 바이낸스 선물 코인만 + 자동진입 바이낸스 코인만

- **trading_server.py**: `SHORT_REQUIRE_FUTURES = True` + `_short_futures_apply()` — 숏 판정이 났는데 liq_risk에 NOFUT(바이낸스 선물 없음)이면 판정 대기, 사유 "숏후보 바이낸스 선물 없음 대기". apply_prob_filter의 v2 경로·구 경로·p_up 없음 경로 모두 적용, 확률필터 OFF용 verdict_raw도 같이 비움. 롱 판정은 그대로(바이낸스 없는 코인도 롱 신호 유지)
- **trading_client.py**: `_auto_entry_check` — 바이낸스 선물 없는 코인은 롱·숏 모두 자동진입 건너뜀(기록 "바이낸스 선물 없음"). 설명 창의 판정·자동진입 항목 문구 갱신
- **근거(10/26~11/21 판정 v2 신호, $1,000 시드·건당 $20·12h 정리)**: 전체 10배 +33.9%·5배 +26.1%였지만 수익 대부분이 바이낸스 선물 없는 코인(MEV·ELF·TFUEL·COS·FCT2·EL·WAVES·ORBS 등, 숏 12h 86%(111))에서 나옴 — 실제로 숏 칠 곳이 없음. 바이낸스O만: 숏 12h 73%(100) +1.41%, 롱 12h 25%(20); 10배 -12.5% / 5배 ±0%(같은 코인 건너뜀 +2.7%)
- 이후 signal_outcomes_verdict.csv·일일 시뮬의 숏 신호도 바이낸스 코인만 쌓임(롱은 계속 전 코인)
- SETTINGS.md/PDF 갱신. **서버·클라 재시작 필요**. 되돌리기: `SHORT_REQUIRE_FUTURES = False` 또는 backups\20261121_binance_short

## 2026-11-21 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 12개 중 기준 통과 0건 — 롱후보 +ATR≥1.2는 학습 12h 49→58%·홀드 51→57%(24h 40→51 / 45→64)로 양쪽 개선이지만 학습 12h 10배 청산 1.3→2.6% 악화, 판정 숏 +매집<60은 시뮬 10일 +598→+832%·청산 9→6(11일 연속)이지만 승률 학습 83→84%·홀드 100→100%
- **수집**: 최근 24h 288회·누락 0·매회 40종목. 재시작 3(전부 코드 변경 감지 — 04시 수동 자동진입 작업, 공백 0)·워치독 0. 일시 '가격 업데이트 실패(NoneType)' 2회. 모델 11/20 12:09 재학습(p_up IC 0.133, exp4 IC 0.213)
- **시장**: 40종목 24h -1.3% → 03시 -4.1% → 05:50 -4.6%. 레짐 하락장 100%. p_up 평균 0.314(최고 CRO 0.546, 0.55 직전)
- **실측**: 판정 롱 0건(나흘째, 전부 확률 미달). 판정 숏 24h 11건, 1h 73%(11) +1.59·4h 91%(11) +2.37·12h 100%(7), 청산선 0. 홀드 독립 숏 12h 100%(17)
- **실전 시뮬(10배·-6%·-1%·12h)**: 12h 종료 최근24h 숏 10건 생존 100%·순합계 +252%(건당 10만원 +25.2만), 청산 0. 10일 99건 생존 91%·건당 +6.0%·순합계 +598%(+59.8만), 청산 9(전부 숏) — 숏 +837% / 롱 12건 -239%
- **확률 필터**: 홀드 p_up 거의 전부 ≤0.35라 구간 비교 불가(IC 0.07), exp4 홀드 IC 0.20·>0.5 구간 +0.71 정방향. 유지
- **순위 탭(24h)**: exp4 숏 바스켓 4h 80% +0.94·12h 100% +1.74, 롱 바스켓 4h 40% -0.50(시장 급락, 초과 +0.25). 롱 1위 ZRX 9/24 → 유지
- **보류**: 롱후보 +ATR≥1.2(2년 검증 권장), 판정 숏 +매집<60, +RSI≥50
- 리포트: reports\report_20261121.md

## 2026-11-21 (수동, 04시 KST) — 클라이언트 자동진입

- **trading_client.py**: 상단 '자동진입' 버튼 → 설정 창(신호 뜨면 자동 구매 on/off, 잔고 제한/잔고 무시, 증거금·레버리지 기본 $200×10, 진입 후 N시간 자동 정리 기본 12h·0=안 함 — 자동진입 포지션만, `auto_entry_positions.json`). 판정 롱/숏이 새로 뜬 코인만 진입(켤 때 떠 있던 신호·같은 코인 보유 중이면 건너뜀). 클라 켜져 있을 때만. 설정 `auto_entry.json`, 기록 `auto_entry_log.csv`. 도움말에 항목 추가
- **trading_server.py**: `srv_open(..., force=False)` 인자 + 명령 `open_force` — force면 잔고·유지증거금 확인 생략, 잔고 0 클램프 생략(마이너스 허용). 기존 `open`은 그대로
- 서버·클라 재시작 필요. 백업: backups\20261121_autoentry

## 2026-11-20 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 12개 중 기준 통과 0건 — 판정 숏 +매집<60은 시뮬 10일 +615→+834%·청산 9→6(10일 연속 개선)이지만 학습 12h 83→84%·홀드 87→87%, +RSI≥50은 시뮬 +900%·청산 9→5지만 학습 24h 청산 19.7→20.3% 악화·홀드 변화 없음
- **수집**: 최근 24h 288회·누락 0·매회 40종목. 재시작 0·워치독 0. 일시 '가격 업데이트 실패(NoneType)' 3회(다음 갱신 정상). 모델 11/19 15:14 재학습(p_up IC 0.138 반등, exp4 IC 0.219)
- **시장**: 40종목 24h -0.5% → 03시 -1.3% → 05:50 -1.1%. 레짐 하락장 100%. p_up 평균 0.255(≥0.50 0%, 최고 0.46)
- **실측**: 판정 롱 0건(사흘째, 전부 확률 미달). 판정 숏 24h 9건, 1h 100%(9) +2.11·4h 89%(9) +1.60·12h 100%(6), 청산선 0. 홀드 독립 숏 12h 87%(15)
- **실전 시뮬(10배·-6%·-1%·12h)**: 12h 종료 최근24h 숏 13건 생존 100%·순합계 +201%(건당 10만원 +20.1만), 청산 0. 10일 100건 생존 91%·건당 +6.2%·순합계 +615%(+61.5만), 청산 9(전부 숏) — 숏 +905% / 롱 15건 -290%
- **확률 필터**: 홀드 p_up 구간 단조 회복(>0.65 역전 해소), exp4 >0.5 구간 +0.45로 역전 해소. 유지
- **순위 탭(24h)**: exp4 숏 바스켓 4h 80% +0.82·12h 92% +1.46(p_up 순위 60% +0.47보다 우위), 롱 바스켓 4h 50% -0.04(약함) → 유지
- **보류**: 판정 숏 +매집<60(2년 검증 권장), +RSI≥50
- 리포트: reports\report_20261120.md

## 2026-11-19 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 12개 중 기준 통과 0건 — 판정 숏 +매집<60은 시뮬 10일 +185→+377%·청산 12→9(9일 연속 개선)이지만 학습 12h 84→86%·홀드 80→80%, 신규 +p_up<0.30은 학습 12h 84→89%·홀드 24h 78→86%지만 학습 12h 청산 13.0→17.1% 악화·시뮬 +185→+46%, +RSI≥50은 시뮬 +453%지만 승률 +2%p
- **수집**: 최근 24h 288회·누락 0·매회 40종목. 재시작 0·워치독 0·에러 0. 모델 11/18 18:09 재학습(p_up IC 0.126 — 하락 추세, exp4 IC 0.212)
- **시장**: 40종목 24h -0.1% → 09시 +1.3% → 05:50 -0.4%. 레짐 하락장 100%. p_up 평균 0.266(≥0.50 0%, 최고 0.47)
- **실측**: 판정 롱 0건(이틀째, 전부 확률 미달). 판정 숏 24h 8건, 1h 86%(7) +3.37·4h 100%(4) +4.92, 청산선 0. 홀드 독립 숏 12h 80%(10)
- **실전 시뮬(10배·-6%·-1%·12h)**: 12h 종료 최근24h 숏 4건 생존 100%·순합계 +114%(건당 10만원 +11.4만), 청산 0. 10일 98건 생존 88%·건당 +1.9%·순합계 +185%(+18.5만), 청산 12(전부 숏) — 숏 +493% / 롱 15건 -308%
- **확률 필터**: 홀드 행 단위 p_up IC 0.10(>0.65 구간 39% 역전 이틀째), exp4 IC 0.21(>0.5 구간 -1.72 역전). 유지
- **순위 탭(24h)**: exp4 롱 바스켓 4h 70% +0.26, 숏 4h 70% +0.47·12h 75% +0.81. 숏은 exp4 우위, 롱은 p_up과 비슷 → 유지
- **보류**: 판정 숏 +매집<60(2년 검증 권장), +p_up<0.30, +RSI≥50
- 리포트: reports\report_20261119.md

## 2026-11-18 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 12개 중 기준 통과 0건 — 판정 숏 +매집<60은 시뮬 10일 +132→+351%·청산 12→9(8일 연속 개선)이지만 학습 12h 80→81%·홀드 88→88%, +RSI≥50은 시뮬 +417%지만 승률 +1%p·홀드 청산 악화, +max_lev≥4는 홀드 타 호라이즌 -12%p, 하락장 롱 해제컷 0→1은 학습 n 4
- **수집**: 최근 24h 288회·누락 0·매회 40종목. 재시작 0·워치독 0·TypeError/NoneType 0. 모델 11/17 21:29 재학습(p_up IC 0.132, exp4 IC 0.212)
- **시장**: 40종목 24h -1.0% → 17~20시 +0.8% → 05:50 -0.3%. 레짐 하락장 100%. p_up 평균 0.392(오후부터 0.3대)
- **실측**: 판정 롱 0건. 판정 숏 24h 13건, 12h 80%(10) +4.30, ORBS 16:52 MAE -9.2%(경계). 홀드 독립 숏 12h 88%(16)
- **실전 시뮬(10배·-6%·-1%·12h)**: 12h 종료 최근24h 숏 11건 생존 100%·순합계 +392%(건당 10만원 +39.2만), 청산 0. 10일 97건 생존 88%·건당 +1.4%·순합계 +132%(+13.2만), 청산 12(전부 숏) — 숏 +422% / 롱 15건 -290%
- **확률 필터**: 홀드 행 단위 p_up IC 0.09(>0.65 구간 역전), exp4 IC 0.25(>0.5 구간 -2.31 역전, ZIL 위주). 롱후보 12h p_up≥0.55 72%(25) vs <0.45 65%(26). 유지
- **순위 탭(24h)**: exp4 롱 바스켓 4h 75% +0.12, 숏 4h 65% +0.22·12h 67% +1.31. exp4가 p_up보다 우위 → 유지
- **보류**: 판정 숏 +매집<60(2년 검증 권장), +RSI≥50, 하락장 롱 해제 규칙 재검증(대기 12h 73%(105) vs 해제 40%(10))
- 리포트: reports\report_20261118.md

## 2026-11-17 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 12개 중 기준 통과 0건 — 판정 숏 +매집<60은 시뮬 10일 -53→+151%·청산 12→9(7일 연속 개선)이지만 학습 12h 80→81%·홀드 청산 13.3→14.3%, 하락장 롱 해제컷 0→1은 학습 n 4, 하락장 롱 금지는 신호 0에 가까워져 제외
- **수집**: 최근 24h 288회·누락 0·매회 40종목. 재시작 0·워치독 0, TypeError 8·NoneType 6. 모델 11/17 00:44 재학습(p_up IC 0.134, exp4 IC 0.211). **ZIL 11/16 15:00 유니버스 제외 → XPR 신규(1h 캔들 약 20개)**
- **시장**: 40종목 24h +0.8% → 최고 +3.0% → 05:50 -0.8%. 레짐 하락장 100%. p_up 평균 0.520
- **실측**: 하락장 롱 해제 구간(09:40~15:50) 판정 LONG 9건 12h 33% -0.47. 판정 숏 24h 3건, TFUEL 10배 청산(MAE -13.2, 권장 4배면 생존). 홀드 독립 숏 12h 100%(14)
- **실전 시뮬(10배·-6%·-1%·12h)**: 12h 종료 최근24h 18건 순합계 -170%(건당 10만원 -17만, 롱 -106·숏 -64), 청산 1. 10일 94건 생존 87%·건당 -0.6%·순합계 -53%(-5.3만), 청산 12(전부 숏) — 숏 +237% / 롱 15건 -290%. 권장 레버리지면 +226%·청산 5
- **확률 필터**: 홀드 행 단위 p_up IC 0.07, exp4 IC 0.21(홀드 exp4>0.5 구간 -1.19 역전, ZIL·BAT 위주). 롱후보 12h p_up≥0.55 40%(10) vs <0.45 29%(85). 유지
- **순위 탭(24h)**: exp4 롱 바스켓 4h 50% -0.28, 숏 4h 80% +0.84. p_up 기준이 오늘은 우위(롱 4h 65%·숏 4h 90%), 홀드는 숏 exp4 우위 → exp4 유지
- **보류**: 하락장 롱 해제 규칙 재검증(대기된 롱후보 12h 71%(112) vs 해제 후 50~56% — 2년 워크포워드 필요), 판정 숏 +매집<60, +max_lev≥4(→권장 레버리지 준수가 대안)
- 리포트: reports\report_20261117.md

## 2026-11-16 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 12개 중 기준 통과 0건 — 판정 숏 +매집<60은 시뮬 10일 +134→+338%·청산 11→8(6일 연속 개선)이지만 학습 12h 80→80%·홀드 청산 6.2→7.7%, +max_lev≥4는 학습만 개선(80→86%)·홀드 94→93%, 매집≥80&v7 +ATR≥1.2는 청산 악화
- **수집**: 최근 24h 288회·누락 0·매회 40종목. 재시작 0·워치독 0·TypeError/NoneType 0. 모델 11/15 07:49·11/16 03:59 재학습(p_up IC 0.133, exp4 IC 0.208 — p_up IC 3회 연속 소폭 하락)
- **시장**: 40종목 24h 11/15 10:45 -8.1% 저점 → 11/16 05:50 +0.8%(V자 반등). 레짐 하락장 92%·고변동성 8%. p_up 평균 0.293(새벽 0.44로 회복)
- **실측**: 판정 숏 24h 9건, 1h 88%(8) +1.26 / 4h 86%(7) +1.73 / 12h 100%(2), 10배 청산선 0. 홀드 독립 숏 12h 93%(15) +4.13. 판정 롱 24h 0건
- **실전 시뮬(10배·-6%·-1%·12h)**: 최근 24h 진입 9건 중 확정 2건 순합계 +9%(건당 10만원 +0.9만), 7건 진행 중. 10일 88건 생존 88%·건당 +1.5%·순합계 +134%(+13.4만), 청산 11(전부 숏) — 창 이동으로 11/05~06 수익분 빠짐. 권장 레버리지로 잡았으면 +108%·청산 5
- **확률 필터**: 홀드 행 단위 p_up IC 0.04(무차별), exp4 IC 0.19. 독립 롱후보 12h p_up≥0.55 79%(24) vs <0.45 31%(93) 정방향. 2년 근거라 유지
- **PROB_LONG_MIN 0.55 복귀 사후**: 걸러진 0.50~0.55 롱후보 독립 12h 35%(46) -0.69·24h 30% → 유지
- **순위 탭(24h)**: exp4 롱 바스켓 4h 75% +0.86(반등장), 숏 바스켓 1h 83% / 4h 75% +0.86. 롱 1위 ZIL 9/24. exp4 유지
- **보류**: 판정 숏 +매집<60(2년 검증 권장), +max_lev≥4(→권장 레버리지 준수가 대안), 하락장 해제 순간 롱(시장 24h 플러스 전환 — 오늘 발생 시 추적)
- 리포트: reports\report_20261116.md

## 2026-11-15 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 14개 중 기준 통과 0건 — 판정 숏 +max_lev≥4는 홀드 12h 79→89%·청산 감소지만 학습 12h +2%p로 주 호라이즌 미달·시뮬 +647→+331%, 판정 숏 +매집<60은 시뮬 +647→+851%·청산 11→8(5일 연속 개선)이지만 승률 +1~2%p·홀드 청산 12.5→14.3%, 매집≥80&v7 +ATR≥1.2는 홀드 12h 40→29%
- **수집**: 최근 24h 287회·누락 0·매회 40종목. 재시작 0·워치독 0, TypeError 1·NoneType 1. 모델 11/14 11:39 재학습(p_up IC 0.141, exp4 IC 0.212)
- **시장**: 40종목 24h 11/14 06시 -0.6% → 11/15 05:50 -7.1%(급락). 레짐 하락장 100%. p_up 평균 0.338(≥0.55 0.05%)
- **실측**: 판정 숏 24h 4건, 확정 3건 12h 100% +4.47, ZIL 22:02 10배 청산선 도달(01:00 +13% 꼬리, 권장 4배면 생존). 홀드 독립 숏 12h 79%(24). 판정 롱 24h 0건, 11/13 BAT 롱 12h -8.3%
- **실전 시뮬(10배·-6%·-1%·12h)**: 최근 24h 진입 4건(숏) 생존 75%·순합계 +13%(건당 10만원 +1.3만), 청산 1(ZIL). 10일 93건 생존 88%·건당 +7.0%·순합계 +647%(+64.7만), 청산 11(전부 숏). 10일 롱 6건 전부 손실 -184%
- **확률 필터**: 홀드 행 단위 p_up IC 0.06(0.50 이상 구간 상승률이 오히려 낮음), exp4 IC 0.21. 독립 롱후보 12h p_up≥0.55 61%(41) vs <0.45 35%(55)로 정방향 회복. 2년 근거라 유지
- **PROB_LONG_MIN 0.55 복귀 사후**: 걸러진 0.50~0.55 롱후보 독립 12h 42%(38) +0.10·24h 32% → 복귀 효과 양호, 유지
- **순위 탭(24h)**: exp4 롱 바스켓 4h 25% -0.67(급락장), 숏 바스켓 1h 83% / 4h 85% +1.54. 숏 1위 ORBS 13/24(제외 4h 100% +1.94). exp4 유지
- **보류**: 판정 숏 +max_lev≥4(→권장 레버리지 준수가 대안), 판정 숏 +매집<60(2년 검증 권장), 하락장 해제 순간 롱 대기(4건 연속 손실, n 부족)
- 리포트: reports\report_20261115.md

## 2026-11-14 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 18개 중 기준 통과 0건 — 판정 숏 +매집<60은 실전 시뮬 10일 +647→+852%·청산 10→7(4일 연속 개선)이지만 학습 12h 승률 80→79%로 주 호라이즌 미달, max_lev≥4는 홀드만 개선·시뮬 +647→+298%, 매집≥80&v7+ATR≥1.2는 학습 청산 0.5→1.0·홀드 12h 55→50%
- **수집**: 최근 24h 287회·누락 0·매회 40종목. TypeError·NoneType 0. **13:36 재시작 1회(사유 로그 없음, 코드 변경·워치독 아님)** — 차단 중 숏 종목 없어 영향 없음. 모델 11/13 14:49 재학습(p_up IC 0.151, exp4 IC 0.214)
- **시장**: 40종목 24h 11/13 06시 -2.3% → 22:45 +1.5% → 11/14 03시 -0.4%. 레짐 하락장 100%. p_up 평균 0.471. 22:45~23:40 p_up 전체 0.45→0.63 급등(시장 24h 플러스 전환과 동시) 구간에 BAT 롱 판정 → 1h -4.5%
- **실측**: 판정 숏 24h 11건, 확정 7건 12h 86% +3.08, 10배 청산 0. 홀드 독립 숏 12h 71%(24), 10배 청산 25%. 판정 롱 1건(BAT, 진행 중 손실)
- **실전 시뮬(10배·-6%·-1%·12h)**: 최근 24h 확정 7건(숏) 생존 100%·순합계 +166%(건당 10만원 +16.6만). 10일 92건 생존 89%·건당 +7.0%·순합계 +647%(+64.7만), 청산 10건(전부 숏, 11/09~11/12)
- **확률 필터**: 홀드 롱후보 12h p_up≥0.55 60%(47)·0.50~0.55 54%(56) vs <0.45 65%(34) — 홀드에서 약간 역방향(어제보다 완화). 행 단위 p_up IC 0.09, exp4 IC 0.23. 2년 근거라 유지
- **PROB_LONG_MIN 0.55 복귀 사후**: 걸러진 0.50~0.55 롱후보 독립 32건(12h 확정) 12h 47%·평균 +0.40(10배 시뮬 환산 건당 약 -3%) → 중립~약간 양호, 유지
- **순위 탭(24h)**: exp4 롱 바스켓 1h 74% / 4h 50% -0.20, 숏 바스켓 1h 74% / 4h 65% +0.90. exp4 유지
- **보류**: 판정 숏 +매집<60(시뮬 4일 연속 개선, 승률 기준 미달 — 2년 검증 권장), 하락장 해제 순간 롱 대기(3건 연속 손실, n 부족), 숏 손절차단 상태 재시작 후 유지(사용자 판단)
- 리포트: reports\report_20261114.md

## 2026-11-13 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 19개 중 기준 통과 0건 — 판정 숏 +매집<60은 실전 시뮬 10일 +473→+743%·청산 10→7(3일 연속 개선)이지만 학습 12h 승률 개선 0 → 주 호라이즌 미달, max_lev≥3/4는 홀드만 개선·시뮬 순합계 감소, 매집≥80&v7+ATR≥1.2는 청산 악화
- **수집**: 최근 24h 287회·누락 0·매회 40종목. TypeError 4·NoneType 4. **08:45 코드 변경 감지 재시작 1회**(11/12 수동 PROB_LONG_MIN 변경), 워치독 0. 모델 11/12 18:33 재학습(p_up IC 0.145, exp4 IC 0.207)
- **발견**: 재시작으로 숏 손절차단 메모리가 초기화돼 차단 중이던 WAVES·ELF·ORBS가 08:45 바로 숏 재판정 → WAVES 10배 청산(ELF·ORBS는 수익, 합 -0.5%). 차단 상태 파일 저장은 사용자 판단으로 보류. 06~08시 p_up 전체 평균 0.44→0.61 급등 구간(원인 미확인)에 CVC·ANKR 롱 판정 → 둘 다 12h -1.5%
- **시장**: 40종목 24h 11/12 06시 +0.7% → 11/13 03시 -2.8%(저점 -4.0%). 레짐 하락장 100%. p_up 평균 0.445
- **실측**: 판정 숏 24h 16건, 확정 9건 12h 89% +2.91, **10배 청산선 3건(EL 07:45, WAVES 08:46, MBL 09:01)**. 홀드 독립 숏 12h 82%(17), 10배 청산 27%. 판정 롱 2건(CVC·ANKR) 손실, 0.55 복귀 후 0건
- **실전 시뮬(10배·-6%·-1%·12h)**: 최근 24h 확정 11건 생존 73%·순합계 -124%(건당 10만원 -12.4만). 10일 80건 생존 88%·건당 +5.9%·순합계 +473%(+47.3만), 청산 10건(전부 숏, WAVES 3)
- **확률 필터**: 홀드 롱후보 12h p_up≥0.55 35%(23)·0.50~0.55 32%(34) vs <0.45 50%(36) — 홀드(하락장)에서 역방향. 행 단위 p_up IC 0.10, exp4 IC 0.25. 2년 근거라 유지
- **PROB_LONG_MIN 0.55 복귀 사후**: 걸러진 0.50~0.55 롱후보 독립 10건(12h 확정) 12h 10%·평균 -1.07% → 복귀 효과 양호
- **순위 탭(24h)**: exp4 롱 바스켓 1h 70% / 4h 50% +0.06(초과 +0.46), 숏 바스켓 1h 65% / 4h 75% +1.17. 숏 1위 WAVES 13/24. exp4 유지
- **보류**: 숏 손절차단 상태 재시작 후 유지(버그성, 사용자 판단), 판정 숏 +매집<60(시뮬 +473→+743%, 승률 기준 미달)
- 리포트: reports\report_20261113.md

## 2026-11-12 (수동, 사용자 승인) — PROB_LONG_MIN 0.50→0.55 복귀

- **변경**: trading_server.py `PROB_LONG_MIN = 0.55` (apply_prob_filter의 롱 확률 컷). reports\SETTINGS.md·SETTINGS.pdf 갱신
- **근거**: 10/30 0.50 인하 이후 판정 롱 독립 11건 중 p_up 0.50~0.55 6건 12h 33% -0.34%·24h 33% vs ≥0.55 5건 12h 80% +3.04%·24h 60%. 실전 시뮬(10배·슬리피지 -6%·수수료 -1%·12h) 최근 10일 롱 6건 +42% → ≥0.55만 2건 +82%. 독립 n이 작아 자동 기준은 미달이었지만 사용자 판단으로 적용
- **검증**: py_compile 통과, 네트워크 스텁 import 후 calc_verdict·apply_prob_filter 스모크(p 0.52 → 확률 미달 대기, p 0.56 → LONG) 정상
- **반영**: 수집기는 다음 사이클에 자동 재시작. **서버 재시작 필요**(클라는 변경 없음)
- **되돌리기**: backups\20261112_problong\trading_server.py, SETTINGS.md, SETTINGS.pdf
- **숏 필터 검토(미적용)**: 판정 v2 숏 234건(10/15~11/11)을 전반(~10/28)·후반으로 나눠 실전 시뮬 순합계 비교. 매집<60: 전반 +490→-96 / 후반 +550→+683(방향 엇갈림, 매집 60~70 숏 8건이 오히려 최고 +69%/건). max_lev≥4: +490→-327 / +550→+171. ATR<2: +490→-119 / +550→+136 — 청산은 줄지만 고변동 숏의 큰 수익까지 같이 잘려 둘 다 나빠짐 → 필터 대신 레버리지 쪽이 효과적: 5배 고정이면 전반 +845(청산 5)·후반 +445(청산 4) vs 10배 +490(20)·+550(10)

## 2026-11-12 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 19개 중 기준 통과 0건 — 숏 청산 축소 후보(+max_lev≥4/5, +ATR<2, +매집<60)는 청산 건수는 줄지만 독립 사건 12h/24h 승률이 학습·홀드 동시 +3%p 미달, PROB_LONG_MIN 0.55 복귀는 독립 n 4/0으로 기준 미달
- **수집**: 최근 24h 288회·누락 0·매회 40종목. 경고·에러 0, 재시작·워치독 0. 모델 11/11 21:32 재학습(p_up IC 0.145, exp4 IC 0.203)
- **시장**: 40종목 24h 11/11 06시 -2.4% → 11/12 03시 +1.2% → 05:55 +0.6%. 레짐 하락장 100%. p_up 평균 0.434
- **실측**: 판정 숏 24h 7건 1h 29% / 4h 43% -10.45, **10배 청산 4건(ELF 09:05, SNT 09:20, WAVES 11:40·14:05 — WAVES +63% 급등)**. 홀드 독립 숏 12h 67%(15), 10배 청산 29%. 판정 롱 24h 0건. 0.50 이후 롱 p_up 0.50~0.55 12h 33%(6) vs ≥0.55 80%(5)
- **실전 시뮬(10배·-6%·-1%·12h)**: 최근 24h 숏 5건 생존 20%·순합계 -401%(건당 10만원 -40.1만). 10일 73건 생존 90%·건당 +10.0%·순합계 +730%(+73.0만), 청산 7건(전부 숏)
- **확률 필터**: 홀드 롱후보 12h p_up≥0.50 62%(53) vs <0.45 57%(44). 행 단위 IC 0.19. 유지
- **순위 탭(24h)**: exp4 롱 바스켓 1h 65% / 4h 60% +0.35, 숏 바스켓 1h 70% / 4h 70% +0.34(판정 숏보다 안정). exp4 유지
- **보류**: PROB_LONG_MIN 0.50→0.55 복귀(사용자 판단 권장), 판정 숏 +매집<60(시뮬 +688→+821%, 승률 기준 미달)
- 리포트: reports\report_20261112.md

## 2026-11-11 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 27개 중 수치상 통과 1건 'prepump≥80 && ATR≥1.2'(24h 학습 55→67%·홀드 42→69%, 초과 개선, 청산 비악화) — 하지만 코드로 넣으면(매집 점수 상한) 판정 후보 '매집≥80&v7'도 바뀌고 그 버전은 홀드 12h 10배 청산 1.5→3.2%·타 호라이즌 -9%p로 기준 미달, 매집 점수가 entry_score에도 쓰여 보류. 홀드 창을 하루씩 당긴 4개 창 모두 24h +9~27%p로 일관 → 사용자 판단/2년 검증 권장
- **수집**: 최근 24h 288회·누락 0·매회 40종목. 경고 TypeError 1·NoneType 1, 재시작·워치독 0. 모델 11/11 00:52 재학습(p_up IC 0.150, exp4 IC 0.204)
- **시장**: 40종목 24h 11/10 09시 +0.6% → 11/11 03시 -3.1% → 05:55 -2.4%. 레짐 하락장 100%. p_up 평균 0.44, ≥0.50 17%
- **실측**: 판정 롱 24h 3건(GLM 2·ZRX, 15~18시 하락장 해제) 4h 33% / 12h 0%(1) -1.48. 판정 숏 24h 7건 1h 86% / 4h 71% +3.29 / 12h 100%(4) +6.79, 청산 0. 홀드 독립 숏 12h 77%(13) +2.64
- **확률 필터**: 홀드 롱후보 12h p_up≥0.50 68%(40) vs <0.45 38%(45). 행 단위 IC 0.19. 유지
- **순위 탭(24h)**: exp4 롱 바스켓 1h 57% / 4h 45% -0.15(초과 +0.34), 숏 바스켓 1h 83% / 4h 100% +1.15. 롱 1위 ZIL 10/24. exp4 유지
- **보류**: 매집≥80(&v7) && ATR≥1.2(청산 1건 수준 악화), 판정 숏 exp4<-0.7(2년 검증 필요)
- 리포트: reports\report_20261111.md

## 2026-11-10 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 27개 중 기준 통과 0건 — 새 후보 '매집≥80&v7 +ATR≥1.2'는 12h·24h 주 호라이즌 양쪽 통과(12h 학습 64→69%·홀드 54→82%)했지만 타 호라이즌 -8%p·학습 12h 10배 청산 1.6→1.8로 탈락, '시장 4h>0' 계열은 홀드 역방향, 나머지는 주 호라이즌 미달·청산 악화·n 부족·2년 검증 필요
- **수집**: 최근 24h 287회, **11/09 06:00·06:10 사이클 누락**(빗썸 캔들 타임아웃, 06:05 35종목), 이후 정상. 경고 TypeError 46·NoneType 29, 재시작·워치독 0. 모델 11/09 07:02·11/10 03:57 재학습(p_up IC 0.147, exp4 IC 0.200)
- **시장**: 40종목 24h 11/09 09시 -3.2% → 11/10 00시 -0.7% → 05:55 -1.0%, 21~00시 4h +1.9% 반등. 레짐 하락장 100%. p_up 평균 0.487, ≥0.50 43%
- **실측**: 판정 롱 24h 0건(4h예상 부족·확률 미달·하락장 대기). 판정 숏 24h 11건 1h 73% / 4h 73% +0.84 / 12h 71%(7), **10배 청산선 도달 2건(ZIL MAE -12.2%, ENJ -11.9%)**. 홀드 독립 숏 12h 87%(15) +2.42
- **확률 필터**: 홀드 롱후보 12h p_up≥0.50 71%(34) vs <0.45 47%(49). 행 단위 IC 0.11. 유지
- **순위 탭(24h)**: exp4 롱 바스켓 1h 61% / 4h 65% +0.31, 숏 바스켓 1h 74% / 4h 85% +0.74. 숏 1위 ZIL 10/24(제외 4h 70%). exp4 유지
- **보류**: 매집≥80&v7 && ATR≥1.2(주 호라이즌 통과, 타 호라이즌 -8%p·청산 미세 악화), 판정 숏 exp4<-0.7(2년 검증 필요)
- 리포트: reports\report_20261110.md

## 2026-11-09 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 25개 중 기준 통과 0건 — '롱 v7 && 시장 4h>0'은 12h 주 호라이즌 통과(학습 57→66%·홀드 57→64%)했지만 홀드 24h 54→50%·타 호라이즌 -17%p 탈락, '매집≥80&v7 +exp4>0.1'은 홀드 12h 54→58%지만 학습 +1%p 미달, 나머지는 주 호라이즌 미달·청산 악화·n 부족·2년 검증 필요
- **수집**: 최근 24h 288회·공백 0·재시작 0·워치독 0. 경고 TypeError 215·NoneType 142. 모델 11/08 09:57 재학습(p_up IC 0.159, exp4 IC 0.203)
- **시장**: 40종목 24h -1.3% → 11/09 02시 -2.0% → 05:55 -1.5%. 레짐 하락장 100%. p_up 평균 0.422, ≥0.50 13.7%
- **실측**: 판정 롱 24h 0건(확률 미달·하락장 대기). 판정 숏 24h 3건 1h 100% / 4h 100% +2.08 / 12h 100%(2), 청산 0. 홀드 독립 숏 12h 93%(14) +2.32, 10배 청산 0%
- **확률 필터**: 홀드 롱후보 12h p_up≥0.50 77%(13) vs 확률 미달 48%(33). 행 단위 IC 0.13. 유지
- **순위 탭(24h)**: exp4 롱 바스켓 1h 78% / 4h 60% +0.13, 숏 바스켓 1h 91% / 4h 85% +0.78. 1위 반복 30% 이상 없음. p_up 롱 바스켓 4h 45% → exp4 유지
- **보류**: 매집≥80&v7 && exp4>0.1(홀드 12h 54→58%, 학습 +1%p), 롱 v7 && 시장 4h>0(홀드 24h -4%p·타 호라이즌 -17%p)
- 리포트: reports\report_20261109.md

## 2026-11-08 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 25개 중 기준 통과 0건 — '매집≥80&v7 +시장 4h>0'은 12h 주 호라이즌 통과(학습 62→72%·홀드 69→73%)했지만 홀드 24h 82→57% 탈락, '+exp4>0.1'은 홀드 12h 69→73%지만 학습 +1%p 미달, 나머지는 주 호라이즌 미달·청산 악화·n 부족·2년 검증 필요
- **수집**: 최근 24h 284회. **11/07 15:05~15:20 빗썸 API 장애로 4회 0종목 저장(20분 공백)**, 자동 복구. 경고 TypeError 760·NoneType 690(장애 구간 집중), 재시작·워치독 0. 모델 11/07 13:27 재학습(p_up IC 0.153, exp4 IC 0.199)
- **시장**: 40종목 24h 11/07 08시 +1.2% → 05:55 -1.3%. 레짐 하락장 100%. p_up 평균 0.383, ≥0.50 1%
- **실측**: 판정 롱 24h 0건(확률 미달). 판정 숏 24h 8건 1h 57% / 4h 100%(7) +2.40 / 12h 100%(5) +3.34, 청산 0(EL MAE -6.1%). 홀드 독립 숏 12h 92%(13) +3.48, 10배 청산 0%
- **확률 필터**: 역효과 해소 — 홀드 롱후보 12h p_up≥0.50 75%(40) vs 확률 미달 44%(16). 행 단위 IC 0.15. 유지
- **순위 탭(24h)**: exp4 롱 바스켓 1h 78% / 4h 70% +0.24, 숏 바스켓 1h 91% / 4h 95% +0.77. 롱 1위 BAT 10/24. p_up 롱 바스켓 4h 45% → exp4 유지
- **보류**: 매집≥80&v7 && exp4>0.1(홀드 12h 69→73%, 학습 +1%p), 매집≥80&v7 && 시장 4h>0(홀드 24h -26%p)
- 리포트: reports\report_20261108.md

## 2026-11-07 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 22개 중 기준 통과 0건 — '매집≥80&v7 +시장 4h>0'은 12h 학습 59→69%·홀드 78→82%로 주 호라이즌 통과했지만 홀드 24h 93→70%(-23%p) 탈락, 나머지는 주 호라이즌 미달·청산 악화·n 부족·2년 검증 필요
- **수집**: 최근 24h 288회·공백 0·재시작 0·워치독 0. 경고 TypeError 8·NoneType 8. 모델 11/06 16:22 재학습(p_up IC 0.140, exp4 IC 0.198)
- **시장**: 40종목 24h 11/06 09시 -5.9%(저점 -6.2%) → 11/07 03시 +1.5% → 05:55 +0.1%. 레짐 하락장 100%
- **실측**: 판정 롱 24h 0건(하락장 대기·4h예상 부족). 판정 숏 24h 12건 1h 58% / 4h 55%(11) / 12h 60%(5), ZIL 3연속 숏 MAE -8.9/-8.2/-6.6%(01:00 급등, 이후 손절차단). 홀드 독립 숏 12h 82%(11) +2.51, 10배 청산 9%
- **확률 필터**: 역효과 완화 — 홀드 롱후보 12h p_up≥0.50 79%(53) vs <0.45 75%(16)(어제 74 vs 94), 확률 미달 후보 75%(24) vs 무작위 48%. 행 단위 IC 0.11. 유지
- **순위 탭(24h)**: exp4 롱 바스켓 1h 65% / 4h 75% +0.51, 숏 바스켓 1h 74% / 4h 65% +0.28. 롱 1위 EL 8/24. p_up 롱 바스켓 4h 50%(초과 -0.12) → exp4 유지
- **보류**: 매집≥80&v7 && 시장 4h>0(타 호라이즌 -23%p, 홀드 n 19), 매집≥80&v7 && exp4>0.1(홀드 12h 78→81%, 학습 +1%p 미달)
- 리포트: reports\report_20261107.md

## 2026-11-06 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 21개 중 기준 통과 0건 — '시장 4h>0' 계열은 학습만 개선·홀드(반등→급락) 12h 승률 하락(v8 76→64%), 판정롱 시뮬 '+시장 4h>0'은 방향 좋지만 하루 0.8건·n 6/5
- **수집**: 최근 24h 288회·공백 0·재시작 0·워치독 0. 경고 TypeError 1·NoneType 1. 모델 11/05 20:17 재학습(p_up IC 0.138, exp4 IC 0.199)
- **시장**: 40종목 24h 11/05 12시 +5.0% → 11/06 03시 -4.8%(4h -4.2%) 급락, 05:55 -3.1%. 레짐 하락장 41%·상승 33%·횡보 26%
- **실측**: 판정 롱 24h 0건(상승장 땐 4h예상 부족, 21시~ 하락장 대기 → 급락 회피). 롱컷 0.50 이후 독립 9건 12h 67% +1.62. 판정 숏 24h 7건(MEV 4·A 2·BSV) 1h 86% / 4h 100%(5) +5.07 / 12h 100%(3) +11.2
- **확률 필터**: 홀드 역효과 지속 — 확률 미달 롱후보 12h 87%(30) vs 무작위 54%, 후보 내 p_up<0.45 94%(18) > ≥0.50 74%(39). 행 단위 p_up 구간은 단조. 2년 근거라 유지
- **순위 탭(24h)**: exp4 숏 바스켓 1h 70% / 4h 95% +1.70, 롱 바스켓 1h 74% / 4h 40% -0.33(급락). 1위 MEV 롱 5·숏 6/24, p_up 숏 1위 MEV 16/24. exp4 유지
- **보류**: 롱 v8/v7 && 시장 4h>0(학습 12h 54→69%, 홀드 76→64%), 판정롱 시뮬 +시장 4h>0(학습 12h 62→67%·홀드 80→100%, n 부족)
- 리포트: reports\report_20261106.md

## 2026-11-05 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 19개 중 기준 통과 0건 — '시장 4h>0' 계열은 홀드 12h 초과수익 ~2배지만 승률 정체·1~2h -9~-15%p, 확률·하락장 컷 완화는 타 호라이즌 악화·2년 검증 필요
- **수집**: 최근 24h 288회·공백 0·재시작 0·워치독 0. 경고 TypeError 1·NoneType 1(어제 71/57). 모델 11/05 00:12 재학습(p_up IC 0.135, exp4 IC 0.196)
- **시장**: 40종목 24h +0.7% → +1.6%, 레짐 하락장 79%·상승 11%·횡보 10%. 하락장 해제 작동 → 판정 롱 3건(MEV·ELF·CVC)
- **실측**: 판정 롱 최근 3건 4h 100%(2) +2.64. 판정 숏 최근 24h 5건 1h 40% / 4h 40%(반등장), 홀드 독립 12h 89%(9) +3.75, 청산 0
- **확률 필터**: 홀드 역효과 재발 — 확률 미달 롱후보 4h 85%(48)·12h 67% vs 무작위 45%, 홀드 p_up↔24h IC 0.09. 2년 근거라 유지
- **순위 탭(24h)**: exp4 롱 바스켓 1h 70% / 4h 80% +0.97, 숏 바스켓 1h 70% / 4h 50% +0.20(12h -1.66). exp4 유지
- **보류**: 롱 v7/v8 && 시장 4h>0(홀드 12h 초과 +0.42→+0.85), 판정롱 PROB_LONG_MIN 0.45(홀드 신규 18건 12h 72%, 학습 타 호라이즌 -19%p)
- 리포트: reports\report_20261105.md

## 2026-11-04 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 19개 중 기준 통과 0건 — '시장 4h>0' 계열이 홀드에서 역방향(롱 v8 12h 47→38%), 나머지는 주 호라이즌 +3%p 미달·청산 미세 악화·2년 검증 필요 장치
- **수집**: 최근 24h 288회·공백 0·재시작 0·워치독 0. 기존 경고(TypeError 71·가격 업데이트 NoneType 57). 모델 11/04 03:27 재학습(p_up IC 0.133, exp4 IC 0.204)
- **시장**: 40종목 24h 11/03 05시 -2.2% → 11/04 05시 +0.7%. 레짐 하락장 100%. 하락장 롱 해제 조건 켜졌지만 롱 후보가 4h예상 부족·확률 미달로 판정 롱 0건
- **실측**: 판정 숏 홀드(11/01~) 독립 1h 76% / 4h 69% / 12h 94%(16) +4.60, 24h 100%(16), 12h 10배 청산 12%·권장 6%. 최근 24h 신규 숏 2건(ANKR·SNT)
- **확률 필터**: 역효과 해소 — 홀드 p_up↔24h 초과 IC 0.30, 롱 후보 p_up≥0.50 12h 61%(33) vs <0.45 48%(27). 유지
- **순위 탭(24h)**: exp4 롱 바스켓 1h 79% / 4h 76% +0.61, 숏 바스켓 1h 71% / 4h 76% +0.47 — 둘 다 p_up 기준보다 나음. 홀드 숏 1위 POWR 34/72. exp4 유지
- **보류**: 시장 4h>0 계열(학습만 개선, 홀드 악화), 판정 숏 +recent_pct<10/+max_lev≥5(홀드 청산 12.5→6.7/7.7%, 학습 승률 -2~-5%p), 롱 v7 3번째 절 제거(홀드 n 3)
- 리포트: reports\report_20261104.md

## 2026-11-03 (자동, 06:00 KST) — 변경 없음 (축소 분석)

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). PC 연결 끊김·대용량 로그 CSV 전송 시간 초과로 최근 30h 로그(11/02 00:00~11/03 06:00)와 signal_outcomes_verdict.csv만 확보 → 14일 학습/홀드 검증 불가라 적용 보류
- **수집**: 최근 24h 287회·10분 간격 1회(11/03 04:45→04:55). 모델 11/02 10:17 재학습(p_up IC 0.130, exp4 IC 0.194). collector_log 미확인
- **시장**: 40종목 24h -2.6%, 레짐 하락장 100% → 판정 롱 0건
- **실측**: 판정 숏 6건 1h 40%(5) / 4h 60%(5) / 12h 100%(3) +5.67, 청산 0. 홀드(10/31~) 독립 12h 70%(20)
- **확률 필터**: 확률 미달로 막힌 롱 후보 독립 4h 70%(20) vs 무작위 27% — 역효과 4일째(12h는 53%(15)). 30h 행 단위 p_up↔24h 초과 IC 0.32로 순위력은 회복. 유지
- **순위 탭(30h)**: exp4 숏 바스켓 4h 89% +1.05(1위 POWR 15/31), 롱 바스켓 4h 41% -0.20(초과 +0.25). exp4 유지
- **보류**: 11/02 목록 그대로(매집≥80&v7 && 시장 4h>0, 롱 v8 && 시장 4h>0, 판정 숏 && p_up<0.40)
- 리포트: reports\report_20261103.md

## 2026-11-02 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 18개 중 기준 통과 0건 — 주 호라이즌 +3%p 미달, 청산 미세 악화, 2년 검증 필요 장치
- **수집**: 최근 24h 289회·공백 0·재시작 0·워치독 0. 기존 경고(TypeError 34·가격 업데이트 NoneType 28, 11/01 21:25 집중). 모델 11/01 13:17 재학습(p_up IC 0.133, exp4 IC 0.196)
- **시장**: 40종목 24h 11/01 15시 +1.7% → 11/02 06시 -1.1%. 레짐 하락장 100%(오후 24h>0 해제로 롱 판정 5건)
- **실측**: 판정 롱 5건(TFUEL 2·ZIL 2·COS) 1h 100% / 4h 80% / 12h 75%(4). 판정 숏 11건 1h 82% / 4h 73% / 12h 88%(8) — 단 12h 10배 청산 3/8(STEEM 5분봉 +21% 꼬리, POWR MAE -11%). v2 이후 숏 10배 청산 15.2→17.1%
- **확률 필터**: 홀드 롱 후보 p_up≥0.50 독립 12h 57%(54) vs <0.45 78%(36) — 3일째 역효과. 행 단위 p_up↔24h 초과 IC 학습 0.003·홀드 0.002(exp4 0.21/0.17 정상). 2년 근거라 유지, 수동 재검증 권장
- **보류(수치)**: 매집≥80&v7 && 시장 4h>0(12h 학습 69→76%·홀드 61→77%, 24h 59→67%/67→81%, 학습 24h 10배 청산 4.1→4.2%로만 미달·calc_verdict 변경 필요) / 롱 v8 && 시장 4h>0(12h 학습 62→66%·홀드 52→76%, 학습 24h 청산 4.4→5.9%, 5일째 같은 방향) / 판정 숏 && p_up<0.40(12h 75→77%·58→61%)
- **사후 확인**: PROB_LONG_MIN 0.50 — 이후 롱 독립 6건 4h 67%·12h 60%(5), 표본 적어 유지. 롱 v8 파일 홀드 12h 52% vs v7 63%(학습 62=62%, 되돌리기 기준 미충족). 순위 탭 exp4 홀드 롱·숏 4h 74%/62% vs p_up 63%/51% → 유지. 숏 순위 1위 POWR 편중(24h 18/24)
- 리포트: reports\report_20261102.md

## 2026-11-01 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 18개 중 기준 통과 0건 — 주로 주 호라이즌 학습 +3%p 미달, 타 호라이즌 악화, 홀드 n 부족
- **수집**: 최근 24h 288회·공백 0·재시작 0·워치독 발동 0. 모델 10/31 16:32 재학습(p_up IC 0.131, exp4 IC 0.194)
- **시장**: 반등 — 40종목 24h 10/31 05시 -3.3% → 11시 +3.4% → 11/1 05시 +1.5%. 레짐 라벨 하락장 100%지만 24h>0 해제로 롱 판정 재개
- **실측**: 판정 롱 6건(TRX 3·ZIL 2·TFUEL, 5건이 p_up 0.50~0.55) 1h 67% / 4h 60%(5) / 12h 67%(3), TRX 3연속 역행. 판정 숏 12건 1h 50% / 4h 42% / 12h 50%(8), 홀드 독립 12h 58%(19)로 약화
- **확률 필터**: 홀드에서 롱 후보 p_up≥0.50 독립 12h 46%(41) vs <0.45 68%(41) — 반등장 역효과 재발. 2년 근거라 유지, 반복 시 수동 재검증 권장
- **보류(수치)**: 롱 v8 && 시장 4h>0(홀드 12h 53→76%·24h 31→59%, 학습 12h 58→59%로 미달, 4일째 같은 방향) / 매집≥80&v7 && 시장 4h>0(12h 학습 68→71%·홀드 53→69%, 타 호라이즌 -28%p) / 판정 숏 && p_up<0.40(12h 학습 80→81%·홀드 58→63%)
- **사후 확인**: PROB_LONG_MIN 0.50(10/30 수동) — 롱 6건 중 5건이 새 구간, 표본 적어 유지(3일 이내). 롱 v8 파일 홀드 12h 53% vs v7 58%(학습은 동률) 관찰. v2 이후 숏 10배 청산 15.2%(권장배율 5.3%). 순위 탭 exp4 — 홀드 롱·숏 4h 67%/61% vs p_up 62%/54% → 유지
- 리포트: reports\report_20261101.md

## 2026-10-31 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 20개 중 기준 통과 0건 — 주로 주 호라이즌 +3%p 미달, 10배 청산 악화
- **수집**: 최근 24h 287회·최대 간격 10분·워치독 발동 0. 10/30 20:24 서버 코드 변경 감지로 수집기 자동 재시작(PROB_LONG_MIN 0.50 반영 확인). 모델 10/30 19:26 재학습(p_up IC 0.140, exp4 IC 0.194)
- **시장**: 10/30 03~06시 40종목 4h -4.2% 급락(24h -4.5%) 후 회복, 10/31 05시 24h -0.4%. 레짐 24h 하락장 100%
- **실측**: 최근 24h 판정 숏 20건 1h 65% / 4h 53%(15) / 12h 25%(4) — 급락 후 반등에 약함. 홀드 독립 12h 80%(10). 판정 롱 0건 — 0.50 컷 이후 p_up≥0.50 롱 후보 138행은 4h예상 부족 82·하락장 대기 56으로 막힘
- **확률 필터**: 막힌 롱 후보(확률 미달) 홀드 독립 12h 50%(58)·24h 16%(31) ≈ 무작위(36%/18%) → 최근 며칠의 '필터 역효과' 해소(급락장)
- **보류(수치)**: 롱 v8 && 시장 4h>0(12h 학습 53→58%·홀드 49→72%, 초과 개선 — 24h 10배 청산 학습 2.7→3.5%·홀드 12.5→19.0% 악화로 미달, 3일째 같은 방향) / 매집≥80&v7 && 시장 4h>0(24h 학습 53→60%·홀드 16→30%, 홀드 24h 청산 16.1→20.0%) / 판정 숏 && p_up<0.40(12h 학습 73→75%·홀드 80→89%, +3%p 미달·2년 검증 필요)
- **사후 확인**: PROB_LONG_MIN 0.50(10/30 수동) — 이후 롱 판정 0건이라 평가 불가, 3일 이내 유지. 롱 v8 파일 홀드 12h 49% = v7 49%(초과 +0.28 vs +0.09) 유지. 손절차단 도입 후 판정 숏 독립 12h 85%(26) 유지. v2 이후 숏 10배 청산 20.0%(권장배율 7.0%). 순위 탭 exp4 — 최근 24h 롱·숏 4h 75%/70% vs p_up 50%/50% → 유지
- 리포트: reports\report_20261031.md

## 2026-10-30 (수동, 20시 KST) — 롱 확률 컷 0.55→0.50

- **배경**: 10/28~10/30 자동 리포트가 연속으로 "롱 확률 필터 홀드 역효과, PROB_LONG_MIN 수동 재검증 권장"
- **1년 워크포워드**(25/11~26/10, 매달 재학습 모델, 롱 후보 = 캔들로 계산 가능한 조건식 v7 근사 ∩ exp4>0.2 ∩ 하락장 차단, 독립 12h 쿨다운):
  - 필터 없음 2.9건/일 12h 59.4%·+0.55 초과·24h 55.1% / ≥0.45 2.0건 59.9%·+0.58·57.5% / **≥0.50 1.6건 61.0%·+0.61·58.1%·10배 청산 1.4%** / ≥0.55 1.3건 61.3%·+0.57·60.2%·1.8% (무작위 롱 12h 42.5%)
  - 구간별: 25/11~26/04 0.55 우위(12h 평균 +1.07 vs +0.86), 26/05~10 0.50 우위(+1.19 vs +0.95, 초과 +0.76 vs +0.57)
- **실전**(10/15 22:20~10/30, 판정 v2 롱 후보 독립): 확률 0.50~0.55로 막힌 45건 12h 60%·+0.39·초과 +0.72, 24h 58%·초과 +0.89 / 0.45~0.50은 24h 31%, 0.45 미만 42% → 0.50이 경계
- **적용**: trading_server.py `PROB_LONG_MIN = 0.50`. 서버 재시작 필요(수집기는 자동 재시작)
- **참고**: 4h예상 부족(exp4≤0.2)으로 막힌 롱 후보 102건은 실전 12h 75%·+1.74 → 별도 검증 후보
- 백업: backups\20261030_problong · SETTINGS.md/PDF 갱신

## 2026-10-30 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 18개 중 기준 통과 0건 — 대부분 주 호라이즌 +3%p 미달 또는 홀드 독립 n<10
- **수집**: 최근 24h 288회·공백 0·에러 1회(기존 종류)·워치독 발동 0. 모델 10/29 22:21 재학습(p_up IC 0.137, exp4 IC 0.198)
- **실측**: 최근 24h 판정 숏 6건(ZIL 2·ELF 3·MEV) 1h 67% / 4h 83% / 12h 100%(3). ELF 10/29 19:09 5분봉 +9% 꼬리로 12:04 진입분 10배 청산선 도달(권장 7배면 안전). 판정 롱 0건(p_up 최고 0.632, ≥0.55 비율 0.9%)
- **보류(수치)**: 롱 v8 && 시장 4h>0(홀드 12h 74→85%·24h 72→86%, 학습 12h 53→52%·24h 청산 3.5→6.1%로 미달) / short≥50→55(학습 12h 70→79%, 홀드 0건) / PROB_LONG_MIN 0.55→0.50(홀드 12h 50→67%(6), 학습 58→55%·청산 악화, 2년 검증 필요) / VERDICT_LONG_COND v8(차이 미미)
- **롱 확률 필터 홀드 역효과 지속**: 막힌 롱 후보(확률 미달) 홀드 독립 26건 12h 77%·초과 +0.76 vs 무작위 53% → 2년 근거라 유지, PROB_LONG_MIN 수동 재검증 권장
- **사후 확인**: 롱 v8 파일(10/29) 홀드 12h 74% vs v7 70%, 24h 72% vs 59% → 유지. 손절차단 도입 후 판정 숏 독립 12h 91%(22) → 유지. v2 이후 숏 10배 청산 18.9%(권장배율 6.6%). 순위 탭 exp4 — 최근 24h 롱 4h 승률 동률·초과 우위, 숏 1h 83% vs 61% → 유지
- 리포트: reports\report_20261030.md

## 2026-10-29 (자동, 06:00 KST) — 롱 조건식 v8 파일 추가(클라 색칠용)

- **적용**: `long_conditions_import_v8.txt` 새 파일 — v7 각 절에 `bb_percent < 20` 추가. 기존 v7 파일·서버 `VERDICT_LONG_COND`(v7)·코드 무변경. 클라 '조건식 → 가져오기(txt)'로 넣어야 반영, 서버/클라 재시작 불필요
- **근거('롱 v7 && bb<20', 독립)**: 24h 학습 47→51%(357→288)·초과 +0.09→+0.14 / 홀드 75→88%(20→16)·초과 -0.25→+0.31. 12h 학습 48→50%·홀드 73→78%. 10배 청산 학습12h 2.5→2.1%·24h 4.2→4.2%·홀드 0→0. 10/11~15·10/17 이후 구간도 같은 방향
- **판정엔 미적용 이유**: 판정 수준(매집≥80&롱조건)에 넣으면 학습 24h 초과 +0.35→+0.20 악화
- **보류(수치)**: 판정L(v1) && 시장 4h>0(12h 학습 57→63%·홀드 86→89%(9), 24h 50→63%/91→100%, 홀드 n 9·학습24h 청산 4.1→5.3%로 미달) / 롱 확률 컷 0.55→0.50(홀드 n 7) / short≥50→55(홀드 0건)
- **롱 확률 필터 홀드에서도 역효과**: 막힌 롱 후보 홀드 독립 17건 12h 92%(12)·+1.06 vs 통과 2건. 반등 구간 영향 큼(무작위 롱 12h 66%), 2년 근거라 유지 — PROB_LONG_MIN 수동 검토 권장
- **실측**: 최근 24h 판정 숏 6건 1h/4h 100%, 12h 100%(3) +4.07. 롱 판정 0건(p_up 최고 0.567). v2 이후 숏 10배 청산 20.6%(권장배율 7.8%)
- **사후 확인**: 워치독 42h 공백 0 → 유지. 손절차단 도입 후 판정 숏 독립 12h 89%(18) → 유지. 조건식 v7 우위(10/17 이후 12h 53% vs v5 49%). 반등보정 대기 0행. 순위 탭 exp4 승률 동률 → 유지
- **참고**: 10/28 16:24 빗썸 가격 API 오류 68회(로그 누락 없음). 모델 10/29 02:11 재학습(p_up IC 0.141, exp4 IC 0.196)
- 백업: `backups\20261029\`(SETTINGS.md·SETTINGS.pdf 원본). 되돌리기: 클라 조건식 목록에서 v8 줄 삭제, SETTINGS는 백업으로 덮어쓰기
- 리포트: reports\report_20261029.md

## 2026-10-28 (자동, 06:00 KST) — 변경 없음 (수집 재개 첫날)

- **수집 재개**: 10/27 09:25 수동 재시작, 11:29 워치독 코드로 재시작 후 공백 0·워치독 발동 0. 10/24 19:11~10/27 09:25(62h)는 1h 캔들 보충분을 가격으로만 사용
- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 79개 중 통과 0건 — 홀드아웃(10/25 05:55~) 실데이터가 20.5h뿐이라 홀드 12h 독립 n 0~11, 24h 0건
- **롱 판정 7일 만에 재개**: 10/27 13:54 VET·16:04 MEV(시장 24h +0.3~0.8%로 하락장 해제, p_up 일평균 0.39→0.48). 12h 50%(VET -0.47 / MEV +1.35)
- **보류(수치)**: short≥50→55(학습 12h 68→75%, 24h 70→84%, 홀드 0건) / 모델 숏 && 시장 24h<0(학습 12h 72→75%·24h 75→79%, 홀드 1건) / 판정L(v1) && 시장 4h>0(학습 10배 청산 0.8→1.8%, 홀드 n 1) / 롱 확률 필터 14일 역효과(대기 186건 12h 57% vs 통과 112건 36%) — 2년 근거라 유지
- **사후 확인**: 워치독 정상. 숏 손절차단 — 도입 후 판정 숏 독립 12h 93%(15), 차단 338행 12h 62%·+2.81% → 유지. 조건식 v7 — 10/17 13시 이후 12h 52% vs v5 47% → 유지. 반등보정 — 대기 0행 → 유지. 순위 탭 — 최근 24h exp4 우위(롱 4h 82% vs 65%) → 유지
- **실측**: 최근 24h 판정 숏 6건 1h 67% / 4h 50% / 12h 100%(3). v2 이후 숏 10배 청산 21.9%(권장배율 8.3%)
- **참고**: 모델 10/27 09:27·10/28 05:31 재학습(p_up IC 0.141, exp4 IC 0.193). 수집 에러 2회(기존 종류)
- 리포트: reports\report_20261028.md

## 2026-10-27 (수동, 11시 KST) — 수집기 워치독 추가

- **배경**: 10/24 19:14 수집기가 에러·종료 기록 없이 멈춤(행). 프로세스가 살아 있어 run_collector.bat 재시작 루프가 안 걸렸고 10/27 09:25 수동 재시작까지 약 62시간 공백(PC는 켜져 있었음). 공백은 1시간 캔들로 market_data_log_v3_20261024_20261027_backfill.csv에 별도 보충
- **적용**: data_collector.py `WATCHDOG_MIN=20`, `_watchdog()` 스레드 — 로그 저장 성공 시각을 기록하고 20분 넘게 갱신이 없으면 재시작. run_collector.bat에 `set PYRAMIDE_BAT=1` 추가(bat로 실행 중이면 종료만 하고 bat가 30초 뒤 재시작, 직접 실행 중이면 새 창으로 새 프로세스 띄우고 종료)
- **검증**: 메인 루프가 멈춘 상황을 흉내 내서 두 모드 모두 재시작 동작 확인
- **같이 추가**: 매시 07분 예약 작업 "Pyramide PC 상태 체크" — PC 연결 안 됨 / 20분 넘게 수집 기록 없음이면 알림
- 백업: backups\20261027_watchdog · SETTINGS.md/PDF 갱신

## 2026-10-27 (자동, 06:00 KST) — 변경 없음 (수집기 멈춤 3일째)

- **⛔ 수집기 멈춤 3일째**: 마지막 로그 10/24 19:11, 리포트 시각까지 약 58h45m 공백. PC는 켜져 있음(10/26 07:00 auto push 실행) → 수집기 프로세스 멈춤 추정. 폰/다른 기기 보충 데이터도 없음
- **적용**: 없음. 새 데이터 0이라 검증 불가. 분석 수치는 10/25 리포트와 동일
- 리포트: reports\report_20261027.md

## 2026-10-26 (자동, 06:00 KST) — 변경 없음 (수집기 멈춤)

- **⛔ 수집기 멈춤 2일째**: 마지막 로그 10/24 19:11, 리포트 시각까지 약 34h45m 공백. PC는 켜져 있음(10/25 07:00 auto push 실행) → 수집기 프로세스 멈춤 추정
- **적용**: 없음. 새 데이터 0이라 검증 불가. 분석 수치는 10/25 리포트와 동일
- 리포트: reports\report_20261026.md

## 2026-10-25 (자동, 06:00 KST) — 변경 없음

- **⛔ 수집기 멈춤**: 마지막 로그 저장 10/24 19:11, 리포트 시각까지 10h45m 공백(종료·에러 기록 없음 → PC 절전/프로세스 멈춤 추정). 분석은 19:11까지 데이터로 계산, 홀드아웃(10/22 06:00~) 결과 짧음
- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 64개 중 기준 전부 통과 0건. 롱 ATR 필터 계열은 초과수익 감소·청산 증가로 탈락, 모델 숏 필터는 홀드 승률이 이미 92~94%라 +3%p 여지 없음
- **롱 판정 4일째 0건**: p_up 일별 평균 0.35~0.39, 홀드 p_up≥0.55 비율 0.00% → 롱 후보 전부 '확률 미달'. 막힌 롱 후보 홀드 독립 37건 12h 61%(무작위 35%) → 롱 확률 필터 14일 기준 역효과(2년 근거라 유지, 수동 재검토 권장)
- **보류(수치)**: 판정L(v1) && 시장 4h>0(12h 학습 52→58% / 홀드 61→62%, 학습 10배 청산 0.7→1.7%로 미달) / 모델 숏 && 시장 24h<0(12h 62→67% / 94→100%, 홀드 초과 감소·청산 6.2→10.0%로 미달) / 같은 종목 숏 반복(POWR 24h 7건) 제한 — 수동 검토
- **사후 확인**: 숏 손절차단 — 도입 후 판정 숏 독립 18건 12h 92%(13), 차단 334행은 12h 61%·+2.71% → 유지. 숏 위험상한 — 막힌 15건 10배 청산 12h 33% → 유지. 조건식 v7 — 10/17 13시 이후 12h 51% vs v5 46% → 유지. 반등보정 — 대기 0행 → 유지. 확률필터 — 홀드 통과 0건, p_up 24h 시장대비 홀드 IC 0.186 → 유지. 순위 탭 — 최근 24h exp4 우위 → 유지
- **실측**: 최근 24h 판정 숏 16건 1h 50% / 4h 77%(13) / 12h 60%(5), 청산 0. v2 이후 숏 10배 청산 21.5%(권장배율 7.5%)
- **참고**: 모델 10/24 17:32 재학습(41종목, p_up IC 0.148, exp4 IC 0.195). 수집기 에러 3회(기존 종류)+DNS 실패 1회, 재시작 없음
- 리포트: reports\report_20261025.md

## 2026-10-24 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 37개 중 기준 전부 통과 0건. 홀드아웃(10/21~10/24) 반등 → 급락 → 횡보(시장 24h 10/23 06시 -5.2% → 10/24 05:50 +1.0%), 레짐 24h 하락장 100%. 롱 ATR 필터 계열은 초과수익 감소·학습 청산 증가로 탈락, 모델 숏 필터는 학습 n 부족·청산 소폭 악화
- **롱 판정 3일째 0건**: 10/21 06시 이후 p_up 평균 0.35~0.36(10/18~20은 0.51~0.54), 홀드에서 p_up≥0.55 비율 0.02% → 롱 후보 전부 '확률 미달'. 막힌 롱 후보 홀드 독립 27건 12h 67%·초과 +0.65 / 24h 50% → 롱 확률 필터 14일 기준 역효과(2년 근거라 유지, 수동 재검토 권장)
- **보류(수치)**: 판정L(v1) && 시장 4h>0(12h 학습 52→58% / 홀드 67→73%, 24h 45→50% / 50→75%, 학습 10배 청산 12h 0.7→1.8%·24h 3.6→4.4%로만 미달 — 판정 규칙 변경이라 2년 검증 필요) / 모델 숏 && 자기 24h<+10%(12h 홀드 81→93%, 홀드 청산 18.8→7.1%, 학습 승률 68→66%로 미달) / 숏 손절차단 해제 조건(차단 333행 숏 기준 12h 61%·+2.71%, 1년 검증 필요)
- **사후 확인**: 숏 손절차단 — 도입 후 판정 숏 독립 13건 12h 100%(9), 차단된 쪽도 12h 61% 수익 → 3일 이내·1년 근거라 유지. 숏 위험상한 — 막힌 15건 10배 청산 12h 36% → 유지. 조건식 v7 — 10/17 13시 이후 12h 52% vs v5 48% → 유지. 반등보정 — 대기 0행 → 유지. 확률필터 — 홀드 통과 0건, p_up 24h 시장대비 홀드 IC 0.209로 회복 → 유지. 순위 탭 — 누적 승률 동률·평균 p_up 우위 → 2년 근거라 exp4 유지
- **실측**: 최근 24h 판정 숏 9건 1h 67% / 4h 88% / 12h 100%(5), 청산 0. v2 이후 숏 10배 청산 22.7%(권장배율 8.0%)
- **참고**: 모델 10/23 20:32 재학습(41종목, p_up IC 0.146, exp4 IC 0.186). 수집기 에러 3회(기존 종류), 재시작 없음
- 리포트: reports\report_20261024.md

## 2026-10-23 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 33개 중 기준 전부 통과 0건. 홀드아웃(10/20~10/23) 반등 → 급반락(시장 24h 10/22 06시 +3.5% → 10/23 05:55 -5.3%, 10:55부터 레짐 하락장). 롱 ATR 필터 계열은 홀드 24h 하락·학습 청산 증가로 탈락, 모델 숏 필터는 학습 n 부족
- **IOST**: 10/22 02시 2.32 → 10시 1.36(-40%) → 10/23 04시 1.12. 숏 손절차단이 10/22 10:41까지 걸려 있어 급락 구간 40행 놓침(숏 기준 4h +31.8%). 차단 해제 후 IOST 숏 2건 12h +11.1/+6.4%
- **보류(수치)**: 숏 손절차단 해제 조건(최근 24h 차단 144행 숏 기준 4h 96%·+12.6%, 10/21 10:36 이후 322행 12h 53%·+2.53% — 판정 v2 변경이라 1년 워크포워드 필요, 수동) / 숏 v3 && 청산위험 아님(12h 학습 68→73% / 홀드 57→64%, 10배 청산 17.5→0%, 학습 n 22로 미달) / 어제의 '순위 탭 숏 손절차단 반영'은 오늘 순위 탭 숏 바스켓 4h 95% +3.09로 철회 쪽
- **사후 확인**: 숏 손절차단 — 첫날 -40% 회피, 둘째 날 급락 놓침, 전체로는 막은 쪽 수익 → 3일 이내·1년 근거라 유지(해제 조건 수동 검토 권장). 숏 위험상한 — 막힌 14건 10배 청산 12h 36% → 유지. 조건식 v7 — 10/17 13시 이후 12h 49% vs v5 45% → 유지. 반등보정 — 대기 0행 → 유지. 확률필터 — 홀드 롱 통과 4건 12h 100% vs 확률 미달 56%, 단 p_up 24h 시장대비 홀드 IC -0.120 → 유지(관찰). 순위 탭 — 누적 승률 동률·평균 p_up 우위 → 2년 근거라 exp4 유지
- **실측**: 최근 24h 판정 숏 14건 1h 93% / 4h 71% / 12h 100%(9), MBL 17:16 건 최대 역행 -16.8%. v2 이후 숏 10배 청산 25.6%(권장배율 9.0%)
- **참고**: 모델 10/23 00:22 재학습(41종목, p_up IC 0.144, exp4 IC 0.186). 수집기 에러 2/2회(기존 종류), 재시작 없음
- 리포트: reports\report_20261023.md

## 2026-10-22 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 29개 중 기준 전부 통과 0건. 홀드아웃(10/19~10/22) 강한 반등장(무작위 롱 24h 상승 67%, 시장 24h +3.7%, 10/21 23시부터 레짐 상승장) → 롱 신호 전반 개선, 숏 전반 부진. ATR 필터 계열은 홀드 승률 하락·학습 청산 증가로 탈락
- **IOST**: 10/21 03:05 모델 숏 진입가 1.233 → 10/22 05:55 2.34(+90%), 03:05 숏 12h -48.8%. **10/21 10:36 숏 손절차단 반영 후 IOST 숏 178행 차단** — 막힌 행 숏 기준 4h 7%·-12.7%, 12h 0%·-40.0% → 첫날부터 큰 손실 회피
- **보류(수치)**: 순위 탭 숏 목록에 손절차단 반영(최근 24h 숏 exp4 바스켓 4h 10% -2.22 → IOST 제외 50% +0.03, 1위 IOST 24/24회 — 순위 표시 변경은 2년 검증 기준이라 수동 판단) / prepump≥80 && rsi<40(12h 학습 46→47% / 홀드 78→83%, 학습 개선 부족)
- **사후 확인**: 숏 손절차단 — 위 수치로 유지. 숏 위험상한 — 막힌 49점 위험 숏 10배 청산 12h 33%·24h 40% → 유지. 조건식 v7 — 10/17 13시 이후 12h 54% vs v5 48% → 유지. 반등보정 — 대기 44행, 대기 독립 8건 1h 25% → 유지. 하락장 롱 대기 — 해제 조건으로 24h 대기 0행 → 유지. 확률필터 — p_up 24h 홀드 IC 0.211로 상승, 단 롱 통과 12h 75% < 대기 78~100%(반등장) → 유지(수동 재검토 권장). 순위 탭 — 누적 평균은 p_up 우위(숏 4h +0.66 vs exp4 +0.17) → 2년 근거라 exp4 유지
- **참고**: 모델 10/21 06:26(IC 0.145/0.185), 10/22 03:27 재학습(41종목, p_up IC 0.140, exp4 IC 0.181). 수집기 에러 4/4회(기존 종류), 코드 변경 재시작 1회(10:36) 정상 복귀. 재시작 이후 판정 신규 0건
- 리포트: reports\report_20261022.md

## 2026-10-21 (수동, 10시 KST) — 숏 손절 후 차단 추가

- **배경**: 10/20 모델 숏 20건 12h 승률 33%·평균 -3.8%. BAT 하루 6번 숏(12h -5~-9%, 최대 역행 -9~-14%), IOST 숏 스퀴즈(12h -37%, 최대 역행 -44%) 반복 손실
- **검증**: 1년 워크포워드(25/11~26/10, 매달 재학습, 숏 판정 시작 시점 1238건) 후보 3종 비교
  - A 코인별 숏 쿨다운 12h/24h: 12h 승률 62.4→63.9/64.3%, 평균·꼬리손실 거의 그대로, 후반 구간만 개선 → 미적용
  - **B 판정 후 +3% 역행 시 그 코인 24h 숏 차단: 12h 승률 62.4→65.0%, 평균 12h +1.06→+1.34%, 10% 이상 역행 9.4→6.6%, 20% 이상 3.1→2.1%, 하위5% 12h -5.0→-3.5%. 전반·후반·최근 2달 모두 개선 → 적용**
  - C 반등차단 강화(4h ≥0.5% / 24h 기준 추가): 승률·평균 그대로거나 악화, 역행 비율도 그대로 → 미적용
  - A+B 조합은 B 단독보다 나빠서 미적용
- **적용**: trading_server.py `USE_SHORT_STOP_BLOCK=True`, `SHORT_STOP_PCT=3.0`, `SHORT_STOP_WATCH_H=24`, `SHORT_STOP_BLOCK_H=24`, `_short_stop_apply()` (apply_prob_filter 판정 v2 경로 끝에서 호출, 거래소별 상태). 차단 기록은 메모리라 서버/수집기 재시작 시 초기화
- 백업: backups\20261021_shortstop · SETTINGS.md/PDF 갱신

## 2026-10-21 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 28개 중 기준 전부 통과 0건. 홀드아웃(10/18~10/21) 하락 끝 → 반등(시장 24h 10/21 00시 +3.3%), **IOST 10/20 19시~10/21 04시 +32% 급등 중 모델 숏 연속(61행)** → 최근 24h 판정 숏 18건 4h 47%·12h 40%, IOST 숏 최대 역행 -34.5%
- **보류(수치)**: prepump≥80 && ATR≥1.0(12h 학습 44→55% / 홀드 61→65%, 24h 36→47% / 44→49%, 초과 개선, 학습 24h 10배 청산 2.1→2.6%로만 미달 — 3일 연속) / 모델 숏 && 시장 4h<+0.5%(12h 학습 47→71% n17 / 홀드 84→81%, 학습 n 부족·2년 검증 필요)
- **사후 확인**: 숏 위험상한 — 막힌 49점 위험 숏 10배 청산 12h 20%·24h 50% → 유지. 조건식 v7 — 10/17 13시 이후 12h 51% vs v5 46% → 유지. 반등보정 — 숏 대기 144행 작동, 대기 7건 1h 14%·4h 71% → 유지. 하락장 롱 해제 — 롱 판정 5건 4h 100% → 유지. 확률필터 — 홀드 롱 통과 8건 12h 71% vs 대기 64~68%, p_up 24h 홀드 IC -0.049→+0.133 회복 → 유지. 순위 탭 — 숏 바스켓 누적 exp4 4h 74% vs p_up 71% → exp4 유지
- **참고**: 모델 10/20 09:27 재학습(41종목, p_up IC 0.129 — 3회 연속 하락, exp4 IC 0.176). 수집기 에러 5/3회(기존 종류), 재시작 없음
- 리포트: reports\report_20261021.md

## 2026-10-20 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 26개 중 기준 전부 통과 0건. 홀드아웃(10/17~10/20) 하락 후 반등 전환(시장 24h -6.2% → +2.3%), **ICX 10/19 14:55 약 1.0원(-90%)까지 붕괴 후 수집 목록에서 빠지고 HIVE 추가**
- **보류(수치)**: prepump≥80 && ATR≥1.0(12h 학습 46→56% / 홀드 49→55%, 24h 36→47% / 26→29%, 초과 개선, 학습 24h 10배 청산 2.5→3.2%로만 미달) / 판정L 매집경로 ATR≥1.0(12h 48→55% / 55→61%, 홀드 24h 청산 2.9→6.2%) / 모델 숏 && 청산위험 아님(홀드 12h 82→100% n6, 학습 n 5 — 2년 검증 필요)
- **사후 확인**: 숏 위험상한 — 이후 short≥50 5건 청산 0, 막힌 4건 중 1건 청산 → 유지. 조건식 v7 — 10/17 13시 이후 v7 12h 42% vs v5 35% → 유지. 반등보정 — 숏 반등 대기 첫 작동(ZIL 1건, 이후 하락), 모델 숏 독립 20건 4h 80%·12h 83% → 유지. 확률필터 — 홀드 롱 통과 4건 12h 50% vs 대기 53~55%, p_up 24h 홀드 IC -0.049(4h·12h는 양수), 2년 기준 미충족이라 유지(수동 재검토 권장 5일째). 순위 탭 — 롱 exp4 1위 ICX 반복으로 롱 바스켓 p_up 정렬이 근소 우위(누적 4h 46 vs 45%, 평균 -0.10 vs -0.56), 숏은 비슷 → 2년 근거라 exp4 유지(수동 검토 권장)
- **참고**: 모델 10/19 12:21 재학습(40종목, p_up IC 0.142, exp4 IC 0.179). 수집기 에러 2/2회(기존 종류), 재시작 없음. 레짐 10/19 11:10~15:15 고변동성 → 롱 판정 4건
- 리포트: reports\report_20261020.md

## 2026-10-19 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 24개 중 기준 전부 통과 0건. 홀드아웃(10/16~10/19) 강한 하락장(무작위 롱 24h 상승확률 11%, 시장 24h -4.9%), ICX 10/18 밤 약 -50% 급락
- **보류(수치)**: prepump≥80 && ATR≥1.2(12h 학습 45→58% / 홀드 39→42%, 24h 38→50% / 16→38%, 초과 개선, 학습 24h 10배 청산 2.5→2.9%로만 미달) / 판정L 매집경로 ATR≥1.2(24h 47→57% / 26→62%, 홀드 24h 청산 4.7→15.4%) / 모델 숏 && 청산위험 아님(홀드 12h 65→83% n6, 학습 n 3 — 2년 검증 필요)
- **사후 확인**: 숏 위험상한(10/17) 이후 short≥50 2건 전승, 막힌 3건 중 1건 청산 → 유지. 조건식 v7/v3 — 롱 v7 vs v5 승률 비슷(12h 24 vs 25%), 단기 초과 v7·장기 초과 v5 우위 → 유지. 반등보정 — 숏 대기 0회, 이후 모델 숏 독립 16건 4h 75%·12h 80% → 유지. 확률필터 — 홀드 롱 통과 4건뿐, p_up 24h 홀드 IC -0.015(급락장 구분력 소실), 2년 기준 미충족이라 유지(수동 재검토 권장 4일째). exp4 순위 96회 누적 숏 바스켓 4h 78%(p_up 74%) → 유지
- **참고**: 모델 10/18 16:16 재학습(p_up IC 0.146, exp4 IC 0.181). 수집기 에러 5/3회(기존 종류), 재시작 없음
- 리포트: reports\report_20261019.md

## 2026-10-18 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식/SETTINGS 무변경, 백업 없음). 후보 20개 중 기준 전부 통과 0건. 홀드아웃(10/15~10/18) 하락장(레짐 24h 100%, 무작위 롱 24h 상승확률 38%), 10/16 반등 후 되밀림
- **보류(수치)**: 판정L 매집경로 ATR≥1.2(12h 학습 46→52% / 홀드 48→62%, 24h 41→50% / 54→77%, 홀드 24h 10배 청산 5.9→9.4%로 미달) / 롱 v7 && ATR≥1.2(12h 45→53% / 40→54%, 홀드 24h 청산 6.3→10.6%) / 모델 숏 && 청산위험 아님(홀드 12h 44→57% n7, 24h 55→80% n5, 청산 36→20%, 학습 n 0 — 2년 검증 필요)
- **사후 확인**: 숏 위험상한(10/17) 이후 2건 — 유지. 조건식 v7/v3(10/17 13시~) — 롱 v7 12h 50%(12) vs v5 35%(20), 4h는 v5 우위 → 유지. 반등보정 — 숏 대기 0회(시장 4h 최고 +0.95%), 이후 모델 숏 독립 11건 4h 64%·12h 75%(8) → 유지. 확률필터 — 홀드 롱 통과 12h 37% < 대기 60~93% 3일 연속, 2년 기준 미충족이라 유지(수동 재검토 권장). 실측 모델 숏 위험 종목(ATR/EMA) 20건 12h 43%·9% 역행 43%(권장배율이면 청산 5%)
- **참고**: 모델 10/17 19:21 재학습(p_up IC 0.151, exp4 IC 0.179). 수집기 에러 12/11회(기존 종류), 코드 변경 재시작 4회 정상 복귀
- 리포트: reports\report_20261018.md

## 2026-10-17 (수동) — 롱/숏 조건식 절 단위 정리 (롱 v7, 숏 v3)

- **변경 trading_server.py**: `VERDICT_LONG_COND` v5→v7, `VERDICT_SHORT_COND` v1+v2→v3. 계정·주문·청산 로직은 그대로
- **새 파일**(기존 파일은 안 건드림): `long_conditions_import_v7.txt`, `short_conditions_import_v3.txt`
- **롱 v7**: v5에서 `bb_percent<30 && rsi_delta>0`, `rsi<40 && rsi_delta>0` 제거(12h 초과수익 +0.05, 후반부 마이너스). 남은 절: `rsi<35`, `recent_pct<-5 && chg_30m<-1`, `bb_percent<0 && atr_pct>1 && oi_change_pct<-1`
- **숏 v3**: v1+v2 합본 24절에서 9절 제거 — `rsi>75&&vol_z<-0.5`, `rsi>75&&ls_ratio>1.5`, `rsi>75&&ls_ratio>1.3`, `rsi>75&&funding>0`, `rsi>70&&atr_pct>1&&funding>0`, `rsi>60&&oi_change_pct>1&&funding<0`, `rsi>60&&atr_pct>1&&funding<0`, `rsi>60&&atr_pct>1&&funding<-0.01`, `vol_z>0.5&&funding>0&&recent_pct>10` (초과수익 마이너스이거나 후반부(10/9~)에서 마이너스)
- **근거(PC 로그 9/26~10/17, 독립 사건 12h 쿨다운, 2·4·6·8·10·12h)**: 롱 v5→v7 n898→653, 승률 2h 53→55·6h 55→56·8h 52→55·10h 50→54·12h 48→48, 12h 초과 +0.25→+0.47(전반 +0.36→+0.68 / 후반 +0.13→+0.26). 숏 n164→147, 4h 75→78·8h 73→74·12h 76→76, 12h 초과 +1.24→+1.32(후반 승률 63→65, 초과 +0.27→+0.40). 무작위 롱 12h 39%
- **한계**: 3주치 데이터, 숏 절별 표본 11~41건. 판정 v2에서 숏 판정은 모델만 쓰므로 숏 조건식은 롱 후보 차단(short_confirm)·클라 색칠/알림에만 영향
- **되돌리는 법**: backups\20261017_cond\trading_server.py
- **반영 조건**: **서버 재시작 필요**. 클라 조건식 색칠/알림도 바꾸려면 클라 `조건식 → 가져오기`로 새 파일 2개 불러오고 예전 것 끄기

## 2026-10-17 (수동, 10:10 KST) — Termux 수집기에서 모델 학습 시도 안 함

- **변경 data_collector.py**: 윈도우(PC)가 아니고 scikit-learn도 없으면 과거 캔들 다운로드·scikit-learn 설치·모델 재학습을 건너뜀. 대신 git pull로 받은 models/prob_model_lite.json으로 p_up·exp4 계산(기존 동작). PC 동작은 그대로
- **이유**: Termux에서 수집기를 켤 때마다 scikit-learn 빌드 시도가 실패하면서 CPU만 씀
- **되돌리는 법**: backups\20261017_termux\data_collector.py
- **반영 조건**: 각 기기 git pull 후 수집기 재시작(PC는 자동)

## 2026-10-17 (수동, 09:40 KST) — 설정값 정리 PDF + 클라 설명 갱신

- **추가**: `reports\SETTINGS.md` / `reports\SETTINGS.pdf` — 조절 가능한 설정값(판정 v2·확률필터·하락장·반등 보정·점수 보정·청산위험·모델·수집기·클라 버튼)의 현재값, 뜻, 끄는 법, 변경 이력·백업 폴더. 생성 스크립트 `analysis\build_settings_pdf.py`(md→pdf)
- **변경 trading_client.py**: '설명' 창 앞부분에 판정 v2, 확률·4h예상, 확률필터 버튼, 순위 탭, 카드 테두리·뱃지 설명 추가(설정값은 넣지 않음). 동작 변경 없음
- **변경 .gitignore**: `!reports/SETTINGS.pdf` (이 PDF만 git에 올림)
- **규칙**: 설정이 새로 생기거나 값이 바뀌면 SETTINGS.md/PDF와 설명 창을 같이 갱신
- **되돌리는 법**: backups\20261017_help\trading_client.py
- **반영 조건**: 클라이언트 재시작(설명 창만)

## 2026-10-17 (자동, 06:00 KST) — 숏 청산위험 종목 숏점수 49 상한

- **변경 trading_server.py**: `USE_SHORT_RISK_CAP = True`, `SHORT_RISK_CAP_SCORE = 49`, `apply_short_risk_cap()` 추가 — process_ticker / process_ticker_upbit에서 calc_liq_risk 직후, 위험 플래그(ATR≥2% 또는 EMA20 대비 +4% 이상)면 숏점수를 49로 상한 → short≥50 신호에서 제외. 판정 v2 모델 숏·롱 점수·레버리지·p_up/exp4 무영향
- **근거(독립 사건 12h 쿨다운, 학습 10/3~10/14 / 홀드 10/14~10/17)**: 24h 승률 76→81%(88→72건) / 83→87%(18→15건), 초과 +0.13→+0.59 / +1.50→+1.57, 12h 74→76% / 64→68%, 10배 청산 24h 11.4→1.4% / 5.6→0.0%, 12h 8.0→0.0% / 7.1→4.0%. 1~48h 전 구간 승률 악화 없음. 7일째 보류 후보(6일 연속 청산 감소)
- **보류(수치)**: 매집80+ && ATR≥1.2(12h 58→62% / 40→63%, 홀드 24h 청산 2.8→4.8%) / 롱 v6 && ATR≥1.0(12h 52→62% / 28→41%, 홀드 24h 청산 4.9→7.1%·초과 악화) / v2 모델 숏 위험 필터(학습 표본 부족, 2년 검증 필요)
- **사후 확인**: 반등보정(10/16 22:40) — 숏 반등대기 0회, 롱 해제 4건 4h 0/4(되밀림) → 3일 금지·표본 부족으로 유지. 확률필터 — 홀드아웃 롱 12h·24h에서 통과(20/32%) < 대기(52/56%) 이틀 연속 역전, 2년 기준 미충족으로 유지(수동 검토 권장). exp4 순위 48회 누적 롱 1h 60 vs 51%(p_up), 4h 이상 비슷 → 유지. ATR 1.2/0.5·v6·v7 유지
- **참고**: 모델 10/16 22:29 재학습(p_up IC 0.153, exp4 IC 0.183). 수집기 에러 6/6회(기존 종류)
- **되돌리는 법**: `USE_SHORT_RISK_CAP = False` 또는 backups\20261017\trading_server.py
- **반영 조건**: 수집기 자동 재시작, **서버 재시작 필요**(클라이언트 변경 없음)
- 리포트: reports\report_20261017.md

## 2026-10-16 (수동, 22:40 KST) — 판정 v2 시장 반등 보정

- **배경**: 10/15 22시~10/16 22시 40종목 평균 +3.3%(36/40 상승) 반등인데 레짐은 하락장 유지 → 롱 0건, 모델 숏 6건 중 5건 손실(BAT·MEV 최대 역행 -24~26%)
- **변경 trading_server.py** (apply_prob_filter, 판정 v2):
  - 40종목 평균 4h 등락 ≥ +1%(`V2_SHORT_BLOCK_MKT_R4`)면 모델 숏 대기("숏후보 시장 반등 중")
  - 하락장이라도 40종목 평균 24h 등락 > 0%(`BEAR_LONG_UNLOCK_MKT_R24`)면 롱 허용
- **근거(2년 워크포워드, 독립 사건)**: 숏 4h 승률 65.9→68.2%(A 61.8→65.1 / B 69.5→70.8), 12h 68.8→71.5%, 24h 70.5→71.6%, 하루 2.9→2.3건. 하락장+시장24h>0 롱 4h 70%(A 73 / B 65), n=43(하루 0.1건)
- **미적용**: ATR<3·급등(3일 +15/25%)·EMA 이격 종목 숏 제외 — 권장 레버리지 기준 청산률이 15%에서 안 줄고 수익만 감소
- **되돌리는 법**: `V2_SHORT_BLOCK_MKT_R4 = 999`, `BEAR_LONG_UNLOCK_MKT_R24 = 999` 또는 backups\20261016_rebound\
- **반영 조건**: 수집기 자동 재시작, 서버 재시작

## 2026-10-16 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식 무변경, 백업 없음). 후보 27개 중 기준 전부 통과 0건. 어제 저녁 수동 판정 개편(하락장 대기·v2) 8시간 경과라 판정 규칙 변경 보류. 홀드아웃(10/13~10/16) 하락 지속(무작위 롱 24h 상승확률 18%), 10/15 밤 야간 반등 1회
- **보류(수치)**: 롱 v6 && ATR≥1.0(12h 학습 51→63% / 홀드 28→48%, 초과 개선, 청산 건수 같고 분모만 줄어 비율 상승 0.3→0.6% 등으로 미달, 홀드 24h 초과 -0.06 동일) / 판정L 매집경로 ATR≥1.2(12h 50→55 / 37→55%, 홀드 24h 초과 감소·청산 3.1→4.9%) / short≥50 청산위험 제외(6일째 청산 감소 학습 12h 6.5→1.3%·홀드 16.7→0%, 승률 +3%p 미달·홀드 n 8)
- **사후 확인**: 판정 v2 — 모델 숏 4건 중 BAT(10/15 23:47) 6h -22.6%, 권장 6배로도 청산. 하락장 대기 — 막힌 롱 26건 4h 96%(야간 반등). 확률필터 — 1~6h 통과 우위, 12h 승률은 대기가 높음(31 vs 47%) → 유지. exp4 순위 첫 24회 롱·숏 바스켓 모두 p_up보다 우위(숏 4h 75 vs 70%, 롱 4h 50 vs 35%) → 유지. ATR 1.2/0.5·롱 v6·v7 유지
- **참고**: 모델 10/16 02:13 재학습(p_up IC 0.155, exp4 IC 0.189). 수집기 에러 4/4회. 10/15 수동 변경 반영엔 서버·클라 재시작 필요
- 리포트: reports\report_20261016.md

## 2026-10-15 (수동, 22:20 KST) — 판정 v2: 점수식 → 확률모델 기준

- **이유**: 2년 검증에서 누적 점수식 판정이 무작위에 가까움(롱 점수 순위상관 -0.05, 롱 판정 4h 승률 52%). 점수·조건식 위주 판정을 모델 기준으로 개편
- **변경 trading_server.py** (`VERDICT_V2 = True`, apply_prob_filter):
  - 롱 = 기존 롱 판정 ∩ p_up≥0.55 ∩ **exp4>0.2**(`V2_LONG_EXP4_MIN`) ∩ 하락장 아님(BEAR_LONG_BLOCK)
  - 숏 = **exp4<-0.5 ∩ p_up<0.45** — 점수·조건식 없이 모델만(`V2_SHORT_EXP4_MAX`, `V2_SHORT_PUP_MAX`). 사유 "모델 숏 · 4h예상 -x% · 확률 y"
  - exp4 없으면(구버전 모델) 예전 판정
- **변경 trading_client.py**: 판정 뱃지 검증치 문구 갱신(롱 4h 59%·12h 57%, 숏 4h 66%·12h 69%·24h 71%)
- **근거(2년 워크포워드, 독립 사건, 수수료 미반영)**:
  - 롱 4h 승률 52.2→58.5%(A 52.8→58.1 / B 51.2→58.8), 평균 4h +0.18→+0.48%, 하루 8.3→1.6건
  - 숏 4h 61.3→65.9%(A 61.0→61.8 / B 61.6→69.5), 12h 61.5→68.8%, 24h 64.3→70.5%, 평균 4h +0.86→+1.08%, 하루 2.6→2.9건
  - 같은 기간 무작위 롱 4h 승률 42~48%(약세장)
- **주의**: 숏 10배 청산(24h 내 9.5% 역행) 20→22% — 권장 레버리지(max_lev) 지켜야 함. 롱은 하락장에서 0건
- **되돌리는 법**: `VERDICT_V2 = False` 또는 backups\20261015_v2\
- **반영 조건**: 수집기 자동 재시작, 서버·클라이언트 재시작

## 2026-10-15 (수동, 21:15 KST) — 하락장에서 롱 판정 대기

- **변경 trading_server.py**: `BEAR_LONG_BLOCK = True` — 레짐이 하락장이면 롱 판정을 대기로 내림(사유 "롱후보(...) 하락장 대기"). 숏 판정은 그대로. 클라 '확률필터 OFF'면 필터 전 판정이 보임
- **변경 trading_client.py**: 순위 탭 안내문에 하락장 경고(롱 상위도 시장 따라 빠지기 쉬움, 숏 유리)
- **근거(2년 워크포워드, 판정 LONG∩p≥0.55 독립 사건)**: 하락장 롱 24h 승률 52%(A 51 / B 52), 평균 +0.23%로 무작위 수준 ↔ 하락장 밖 56%(60 / 52), +1.01%. 하락장 롱 제외 시 롱 판정 24h 평균 +0.61→+1.01%(A +0.73→+1.19 / B +0.45→+0.79). 하락장에선 p_up이 높을수록 오히려 악화(0.70 이상 45%). 하락장 숏 판정 24h 승률 70%(전체 64%). 실측 10/14 21시~10/15 21시: 롱 판정 122건 12h 승률 7%
- **안 한 것**: 시장 24h/72h·BTC·폭(breadth) 기준 롱 차단은 2026 구간(B)에서 승률이 오히려 떨어져서 미적용. 순위 탭 롱 바스켓에 게이트를 걸어도 건당 수익 개선 미미(+0.195→+0.21%)
- **되돌리는 법**: `BEAR_LONG_BLOCK = False` 또는 backups\20261015_bear\
- **반영 조건**: 수집기 자동 재시작, 서버·클라이언트 재시작

## 2026-10-15 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식 무변경, 백업 없음). 후보 46개 중 기준 전부 통과 0건. 홀드아웃(10/12~10/15) 하락장 지속(무작위 롱 24h 상승확률 17%, 레짐 24h 하락장 100%)
- **보류(수치)**: 롱 v6 && ATR≥1.2(12h 학습 60→66% / 홀드 32→52%, 24h 56→65% / 28→47%, 초과 개선, 학습 12h 청산 0.4→1.0%로 1건 차이 미달) / 롱 v6 && ATR≥1.0(12h 60→70% / 32→49%, 같은 사유) / prepump≥80 && ATR≥1.0(12h 60→68% / 51→58%, 24h 청산 +0.2%p) / short≥50 청산위험 제외(홀드 12h 청산 9.5→0%, 승률 +3%p 미달) / 판정 숏 후보는 홀드 n 5~6
- **사후 확인**: 확률필터 32시간 — 통과 롱 vs 대기 롱 4h 52 vs 26%, 12h 62 vs 29%, p_up 4h IC 0.16 → 유지. ATR 1.2/0.5 유지(홀드 24h 72→82%). 롱 v6 유지(홀드 12h 초과 -0.04→+0.39). 순위 탭(p_up) 숏 상위5 바스켓 4h 72% / 12h 86%, 롱 1h 66% / 4h 52%. 숏 1위 BAT 29/33회
- **참고**: 수집기 에러 674→10회로 정상화. 05:20 수동 변경(exp4) 반영엔 서버·클라 재시작 필요
- 리포트: reports\report_20261015.md

## 2026-10-15 (수동, 05:20 KST) — 순위 탭 기준을 '4h 예상수익'으로

- **변경 prob_model.py**: 모델 v2 — 기존 24h 상승확률(p_up, 판정 필터용) + **4h 시장대비 기대수익 회귀모델(exp4)** 추가. 경량 JSON에도 같이 들어감. 구버전 모델이면 수집기가 재시작 직후 자동 재학습
- **변경 trading_server.py / data_collector.py**: server_market.csv·수집 로그 맨 뒤에 `exp4` 칸
- **변경 trading_client.py**: 순위 탭 정렬을 p_up → exp4(4h 예상수익 높은 순/낮은 순)로, `기대4h` 열 추가(확률 열은 유지). 서버가 구버전이면 예전처럼 p_up으로 정렬
- **근거(2년 워크포워드, 매시 상위5 바스켓)**: 롱 4h 승률 55→61%(평균 +0.08→+0.19%), 숏 57→62%(+0.17→+0.27%), 1h 롱 56→66%. 순위상관 1h 0.09→0.20 / 4h 0.10→0.18 / 24h 0.11→0.11. A(25.04~12)·B(26.01~10) 두 구간 모두 개선. 수수료 미반영
- **되돌리는 법**: backups\20261015_exp4\ 4개 파일
- **반영 조건**: 수집기 자동 재시작·재학습(약 1분) → 30분 내 GitHub. 서버·클라이언트 재시작

## 2026-10-14 (수동, 10:20 KST) — scikit-learn 없는 기기에서도 상승확률 계산

- **변경 prob_model.py**: 학습할 때(또는 PC에서 pkl을 읽을 때) 트리 구조를 `models\prob_model_lite.json`(약 0.5MB)으로 내보내고, sklearn이 없거나 pkl이 없는 기기는 이 JSON을 numpy로 계산(sklearn 예측과 오차 0 확인). JSON은 git에 올라가서 태블릿 등은 pull만 하면 p_up·순위 탭이 동작
- **이유**: 태블릿(Termux)에 scikit-learn 설치가 안 돼서 순위 탭이 비어 있었음
- **되돌리는 법**: backups\20261014_lite\prob_model.py
- **반영 조건**: 수집기 자동 재시작(재시작 후 JSON 생성 → 30분 내 GitHub push). 다른 기기는 pull 후 서버 재시작

## 2026-10-14 (수동, 08:00 KST) — 순위 탭 스크롤

- **변경 trading_client.py**: 순위 탭에 세로 스크롤 추가(스크롤바 + 마우스휠 + 터치 드래그). 드래그 중엔 줄 클릭(티커 입력)이 안 먹게 처리
- **되돌리는 법**: backups\20261014_rankscroll\trading_client.py
- **반영 조건**: 클라이언트 재시작

## 2026-10-14 (수동, 08:00 KST) — 클라이언트 '순위' 탭

- **추가 trading_client.py**: 상단 탭 `코인 | 순위 | 포지션`. 순위 탭은 점수 누적식과 별개로 서버 `p_up`(24h 상승확률) 전 종목 순위 → 롱 상위 10(높은 순) / 숏 상위 10(낮은 순). 열: 순위·코인·확률·24h·3일·RSI·ATR·권장 레버리지·판정(판정과 방향이 같으면 행 강조). 줄 누르면 티커 입력. 거래소 토글 따라감
- **근거**: reports\longterm_20261013.md — 매일 롱 상위5+숏 하위5 동시 운용 승률 62%, 샤프 4.1(롱 단독은 약함)
- **되돌리는 법**: backups\20261014_rank\trading_client.py
- **반영 조건**: 클라이언트 재시작(서버는 이미 p_up 제공)

## 2026-10-14 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식 무변경, 백업 없음). 후보 29개 중 기준 전부 통과 0건. 홀드아웃(10/11~10/14)이 강한 하락 구간(무작위 롱 24h 상승확률 16%)
- **보류(수치)**: 판정 롱조건 v5→#4절만(12h 학습 59→62% / 홀드 51→64%, 24h 60→68% / 27→31%, 초과 개선, 청산 학습 12h 0.4→0.6·홀드 24h 4.5→7.7로 1건 차이 미달) / prepump≥80 && ATR≥1.0(12h 63→72% / 48→56%, 홀드 24h 청산 1건 차이) / short≥50 청산위험 제외(홀드 12h 청산 5.4→0%, 승률 +3%p 미달)
- **사후 확인**: 확률필터 8시간 — p_up 구간 순서대로 4h 상승률 3→28→55→72%, 통과 롱 19건 4h 78%(대기 4건), 악화 증거 없음 → 유지. ATR 1.2/0.5 유지(학습 24h 58→64%). 롱 v6 유지(적용 후 초과 v5 대비 우위). 판정 실측: 숏 독립 12h 71%(14), 롱 48%(48). BAT 분산 숏(10/13 11:26) 12h -12.2% 청산
- **주의**: 수집기 에러 로그 급증(TypeError 674회, NoneType 649회, 빗썸 캔들 실패 139회/24h), 저장 누락은 없음
- 리포트: reports\report_20261014.md

## 2026-10-14 (수동, 01:55 KST) — 진한 배경 카드 글자색

- **변경 trading_client.py**: 조건식 색이 진한 카드(빨강 등)에서 회색 2번째 줄·주황 뱃지가 안 보이던 문제 → 배경 밝기에 따라 흰/연노랑 글자로 자동 전환(`_card_text_colors`)
- **되돌리는 법**: backups\20261014_fg\trading_client.py
- **반영 조건**: 클라이언트 재시작

## 2026-10-13 (수동, 22:00 KST) — 클라이언트 확률필터 ON/OFF 버튼

- **변경 trading_client.py**: 상단 '필터' 옆에 `확률필터 ON/OFF` 버튼. OFF면 확률필터 적용 전 판정을 표시(기기별 설정, prob_filter.json). 표시만 바뀌고 서버·수집기 판정/로그는 그대로
- **변경 trading_server.py**: server_market.csv 맨 뒤에 `verdict_raw`, `verdict_reason_raw`(필터 전 판정) 칸 추가
- **되돌리는 법**: backups\20261013_probtoggle\
- **반영 조건**: 서버·클라이언트 재시작

## 2026-10-13 (수동, 21:40 KST) — 24h 상승확률 모델 + 판정 확률 필터

- **추가**: `prob_model.py` — history\ 1시간봉으로 "24h 뒤 상승" 확률을 학습(HistGradientBoosting, 피처 35개: 가격지표 22 + 시장맥락·종목간 순위 13). 모델은 `models\prob_model.pkl`, 로그 `models\train_log.txt`
- **변경 trading_server.py**: 전 종목 결과를 모은 뒤 `apply_prob_filter`로 `p_up` 계산. 판정 LONG인데 p<0.55, SHORT인데 p>0.45면 대기로 내림(`USE_PROB_FILTER`, `PROB_LONG_MIN`, `PROB_SHORT_MAX`). server_market.csv 맨 뒤에 `p_up` 칸. 주문·청산 로직 무변경
- **변경 data_collector.py**: 로그에 `p_up` 칸. 백그라운드 작업: scikit-learn 없으면 pip 설치 → history 다운로드(20h 주기) → 모델 재학습(20h 주기). 감시 파일에 prob_model.py 추가
- **변경 trading_client.py**: 카드 2번째 줄에 `확률 0.62`. 판정 뱃지 승률 문구를 2년 검증치로 교체, 확률 미달로 대기된 경우 이유 표시
- **근거**: 2년 워크포워드(reports\longterm_20261013.md). 판정 LONG 24h 승률 49.6→54.1%(A 50.8→55.3 / B 48.2→52.4), SHORT 59.9→63.6%(A 59.1→64.4 / B 60.7→62.8), 초과수익 롱 +0.14→+0.28 / 숏 +0.98→+1.44
- **되돌리는 법**: `USE_PROB_FILTER = False`(표시만 유지) 또는 backups\20261013_prob\ 3개 파일 복원
- **반영 조건**: 수집기 자동 재시작(모델 첫 학습은 재시작 직후 1분 안팎). 서버·클라이언트는 재시작 필요

## 2026-10-13 (수동, 19:40 KST) — 과거 캔들 자동 다운로드

- **추가**: `history_downloader.py` — 업비트(없으면 빗썸 v1) 공개 API에서 코인별 1시간봉 2년 / 일봉 3년을 `history\` 폴더에 CSV로 저장. 이어받기·증분 업데이트 지원, 상장일까지 다 받은 코인은 다시 안 받음. 진행상황 `history\_status.json`, 로그 `history\_download_log.txt`
- **변경**: `data_collector.py`가 시작할 때 마지막 다운로드 완료 후 20시간 지났으면 백그라운드로 실행(수집은 안 멈춤). `.gitignore`에 history/, signal_since.json, *.tmp, *.bak 추가
- **목적**: 3주치 스냅샷 대신 1~2년 데이터로 점수·판정·확률모델·순위전략을 장기 검증(10/18 점수 개편 분석에 사용)
- **되돌리는 법**: backups\20261013_history\data_collector.py

## 2026-10-13 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식 무변경, 백업 없음). 후보 56개 중 기준 전부 통과 0건. 홀드아웃(10/10~10/13)이 하락 구간(무작위 롱 24h 상승확률 24%)
- **보류(수치)**: 롱 v6 && ATR≥0.9(12h 학습 63→70% / 홀드 49→70% n20, 초과 개선, 학습 12h 청산 0.3→0.5%로 1건 차이 미달) / v6 #4절만(12h·24h 양쪽 개선, 홀드 n 9) / short≥50 청산위험 제외(홀드 24h 청산 11.5→2.3%, 승률 +3%p 미달) / 숏 v2만(24h 승률 통과, 청산 악화)
- **사후 확인**: ATR 1.2/0.5 유지(학습 24h 61→65%, 홀드 n 4). 롱 v6 유지(홀드 12h v5 44%→v6 49%, 초과 +0.16→+0.29). 판정 실측: 숏 12h 77%(독립 13), 롱 12h 47%(17, 하락장 매집 경로 다수)
- 리포트: reports\report_20261013.md

## 2026-10-12 (수동, 22:40 KST) — 수집기가 GitHub 자동 push 실행

- **변경**: `data_collector.py`가 시작할 때 + 30분마다 `auto_git_push.bat`를 백그라운드 실행(창 없음, 결과는 git_push_log.txt). 감시 파일에 `trading_client.py` 추가 → 서버/수집기/클라 중 하나라도 바뀌면 수집기 재시작 → 즉시 push
- **이유**: 코드 변경 후 다음날 07:00까지 GitHub 반영이 늦던 문제. 윈도우 작업 스케줄러(07:00)는 그대로 둬도 무방
- **되돌리는 법**: backups\20261012_push\data_collector.py
- **반영 조건**: 수집기 자동 재시작

## 2026-10-12 (수동, 22:20 KST) — 카드에 신호 시작 시각 표시

- **변경**: `trading_client.py` 카드 첫 줄 맨 오른쪽에 롱/숏 진입 테두리(초록/빨강)가 켜진 시각 `롱 mm-dd hh:mm~` / `숏 mm-dd hh:mm~` 표시. 신호가 꺼지면 지우고, 다시 켜지면 그 시각부터 새로 표시. 클라이언트 재시작 시 이어지도록 `signal_since.json`에 저장(10분 넘게 확인 안 된 건 버림)
- **되돌리는 법**: backups\20261012_since\trading_client.py
- **반영 조건**: 클라이언트 재시작

## 2026-10-12 (수동, 20:30 KST) — 진입 신호 사후 수익률 기록

- **변경**: `data_collector.py`에 `SignalTracker` 추가. 판정(LONG/SHORT)이 새로 켜진 순간을 진입으로 보고 1h/2h/4h/6h/12h 수익률(방향 반영 %), 12h 최대 유리(mfe)/불리(mae) 폭을 `signal_outcomes_verdict.csv`에 기록. 같은 티커·방향이 계속 켜져 있거나 60분 안에 다시 켜지면 같은 건. 수집기 정지로 15분 넘게 늦은 시점은 missed 표시
- **초기 데이터**: 10/11 06:23~10/12 20:14 로그로 역산해 44건 채워둠(롱 23, 숏 21)
- **되돌리는 법**: backups\20261012_regime\data_collector.py (디바운스 전 버전) 또는 이 기능 블록만 삭제
- **반영 조건**: 수집기 자동 재시작(서버/클라 무관)

## 2026-10-12 (수동, 20:10 KST) — 레짐 디바운스 시간 기준(15분)

- **변경**: `trading_server.py` `_debounce_regime`을 횟수(10초×18=3분) → 시간 기준 `REGIME_CONFIRM_SECONDS=900`(15분)으로, 공용 함수 `debounce_regime_value()` 추가. `data_collector.py`도 같은 함수로 디바운스(이전엔 매 사이클 즉시 전환)
- **이유**: 10/12 수집 로그에서 레짐이 상승장↔횡보장으로 5~10분마다 뒤집힘(하루 15회+). 레짐마다 점수 경로가 달라 점수가 출렁임
- **영향**: 새 레짐이 15분 이상 유지돼야 전환. 시작 직후(normal)는 즉시 반영. 점수 공식 자체는 무변경
- **되돌리는 법**: backups\20261012_regime\
- **반영 조건**: 서버 재시작 필요, 수집기 자동 재시작

## 2026-10-12 (수동, 07:10 KST) — 매집/분산 v7

- **변경**: `trading_server.py` `PREPUMP_SCORE_VERSION=7`, `_prepump_v7()`/`_preshort_v7()` 추가(calculate_prepump/preshort_score가 분기), `calculate_preshort_score`에 `bb_percent` 인자 추가(호출 2곳). `trading_client.py` 도움말 문구 갱신. 판정 규칙 무변경
- **근거**: reports\prepump_v7_20261012.md — 매집≥80 12h/24h 승률 ~10/4 52/55%→71/71%, 최근3일 55/53%→84/85%, 행 비율 14.6%→5.4%. 분산≥80 신호 0.6%→1.8%, ~10/4 70/68%(81건)
- **주의**: 구간 설계에 두 기간 패턴을 참고해 낙관 편향 가능. 10/4~10/9 하락 구간 매집 절대 승률은 기준선 수준(초과수익은 +)
- **되돌리는 법**: `PREPUMP_SCORE_VERSION = 6`으로 바꾸고 서버 재시작, 또는 backups\20261012_v7\
- **반영 조건**: 서버/클라이언트 재시작 필요, 수집기 자동 재시작

## 2026-10-12 (자동, 06:00 KST) — 롱 조건식 v6

- **변경**: 신규 `long_conditions_import_v6.txt` = v5 각 절에 `bb_percent < 20` 추가. 기존 v5 파일·코드 무변경(판정 `VERDICT_LONG_COND`도 v5 유지)
- **근거**(독립 사건 12h 쿨다운, 학습 9/28 05:53~10/9 05:53, 홀드아웃 10/9 05:53~10/12 05:53):
  - 학습: 12h 승률 52→56% (n 479→343), 초과 +0.39→+0.55%p, 청산 0.6→0.3% / 24h 54→57%, +0.44→+0.65%p, 청산 2.3→2.0%
  - 홀드아웃: 12h 72→84% (n 102→45), +0.39→+0.86%p, 청산 0→0% / 24h 70→85% (n 82→27), +0.28→+1.31%p, 청산 1.2→0%
  - 다른 호라이즌 최대 악화: 학습 2h -3%p. 10/11 05:53 이후 새 데이터만: 12h 48%(23)→78%(18)
- **주의**: BB 컷 15/25는 기준 미달(최적점 근처라 과적합 여지). 홀드 성과가 하락 프록시 구간에 몰림
- **되돌리는 법**: 클라이언트 조건식 창에서 v6 끄고 v5 다시 사용(파일 삭제 불필요, 백업 없음 — 기존 파일 수정 안 함)
- **반영 조건**: 서버/클라 재시작 불필요. 클라이언트 📥 가져오기로 v6 불러오고 v5 '사용' 끄기
- **사후 확인**: ATR 1.2/0.5는 홀드 12h 62→50%(n 10)로 약화됐지만 학습은 개선, 3일 금지(10/14까지) → 유지
- 리포트: reports\report_20261012.md

## 2026-10-11 (수동, 06:20 KST) — 단일 판정(롱/숏 동시 표시 제거)

- **변경**: `trading_server.py` `calc_verdict()` 추가(process_ticker/process_ticker_upbit 래퍼로 `verdict`, `verdict_reason` 부여), `server_market.csv` 끝에 2칸. `trading_client.py`는 판정이 난 경우에만 진입 테두리(초록/빨강) + "✅ 판정" 뱃지, 판정 없는 롱/숏 점수 신호는 노랑(관심)+"⏸ 대기", 예전 '단기 롱/숏 충돌' 문구 제거. `data_collector.py`에 verdict 컬럼
- **규칙**: 롱 = 롱점수≥50 또는 (매집≥80 & 롱조건 v5), 숏 확인신호 있으면 제외 / 숏 = (숏점수≥50 또는 분산≥80) & 숏조건(v1|v2), 롱점수≥50이면 제외
- **근거**(9/19~10/11, 독립 사건 12h 쿨다운, 3h/12h/24h 승률): 롱 판정 62/61/65% (301건, 최근 3일 67/70/76% 49건), 숏 판정 64/64/71% (113건, 최근 64/43/67% 11건). 기존 아무 롱 표시 49/51/54%, 아무 숏 표시 47/46/46%. 기존 표시의 18%가 롱·숏 동시 → 판정은 동시 0건
- **주의**: v5/v2는 같은 기간에서 고른 조건이라 낙관 편향 가능. 매일 리포트에서 verdict 컬럼 기준 승률 추적 필요
- **되돌리는 법**: backups\20261011_verdict\ 3개 파일
- **반영 조건**: 서버/클라이언트 재시작 필요, 수집기 자동 재시작

## 2026-10-11 (자동, 06:00 KST) — 변경 없음

- **적용**: 없음 (코드/조건식 무변경, 백업 없음)
- **보류(수치)**: ATR 감산 기준 1.2→1.5(학습 24h 57→64%, 홀드 76→80%, 단 학습 12h 청산 1.0→2.0%, 1.3은 학습 12h -8%p) / 롱 v5 && bb<20(홀드 12h 초과·청산 악화) / prepump≥80 && BB<50(3일 금지, 10/14 이후)
- **사후 확인**: 1.2/0.5 감산 유지(홀드 24h 초과 +1.59→+3.07%p). 03:12 이후 실가동 롱≥50 사건 0건
- **메모**: 수집기 03:12 재시작 후 prepump≥80 비율 4.6%→28.7% 급증(레짐 상승장/코드 차이 추정) — 컷 재검증 필요
- 리포트: reports\report_20261011_0600.md

## 2026-10-11 (수동, 05:40 KST) — 청산 위험 관리

- **변경**: 권장 최대 레버리지/청산위험 플래그 추가(점수는 안 바꿈)
  - `trading_server.py`: `calc_liq_risk()` + 상수 `LIQ_LEV_ATR_MULT=5`, `LIQ_LEV_MAX=10`, `SHORT_RISK_ATR=2.0`, `SHORT_RISK_EMA_DIST=4.0`. 결과에 `max_lev`, `liq_risk`, `server_market.csv` 끝에 2칸 추가
  - `trading_client.py`: 카드에 권장≤Nx, 숏 청산위험/선물 미상장 뱃지, 진입 시 권장 초과 확인창
  - `data_collector.py`: `max_lev`, `liq_risk` 로그 컬럼
- **근거**: reports\liquidation_analysis_20261011.md — 숏 10x 6h 청산 학습 5.5%→2.3%, 홀드아웃 17.4%→4.3%(레버리지 상한 적용 시), 롱 0%
- **채택 안 한 것**: 위험 숏 점수 ×0.5(청산은 더 줄지만 초과수익 +0.55→+0.04%로 감소) — 숏 홀드아웃 표본 쌓이면 재검토
- **되돌리는 법**: backups\20261011_liq\ 의 3개 파일로 덮어쓰기
- **반영 조건**: 서버/클라이언트 재시작 필요, 수집기는 자동 재시작

## 2026-10-11 (자동, 03:10 KST)

- **변경**: 롱 저변동 감산 강화 — `LONG_LOW_ATR_THRESHOLD` 0.9 → 1.2, `LONG_LOW_ATR_FACTOR` 0.7 → 0.5
- **파일/함수**: `trading_server.py` 상수(95~99줄). 사용처: `process_ticker`, `process_ticker_upbit`의 `long_score` 계산 직후 감산(`if atr_pct < LONG_LOW_ATR_THRESHOLD`)
- **근거**(독립 사건, 같은 티커 12h 쿨다운, long_score≥50, 감산식 오프라인 적용, 9/27~10/11 데이터):
  - 학습(9/27~10/8 02:42): 24h 승률 51%→57% (n 209→119), 초과수익 +0.42→+0.85%, 청산(≥9% 역행) 2.4→0.8% / 12h 51→56%, +0.27→+0.51%
  - 홀드아웃(10/8 02:42~10/11 02:42): 24h 60%→66% (n 55→38), +1.31→+2.68%, 청산 3.6→2.6% / 12h 62→67%, +0.18→+0.74%
  - 다른 호라이즌 최대 악화: 홀드 1h·2h -2~3%p
- **되돌리는 법**: `backups\20261011\trading_server.py`로 덮어쓰거나, 상수 두 줄을 `0.9` / `0.7`로 복원 후 서버 재시작
- **반영 조건**: 서버 재시작 필요. 수집기는 재시작 시 자동 반영
- **사후 확인 예정**: 다음 리포트부터 ATR 0.9~1.2 구간 탈락 사건과 통과 사건의 12h/24h 성과 비교

### 참고: 같은 날 수동 적용분(자동 아님, 뒤집기 금지 판단용)
- `USE_RUNUP_SHORT_BONUS = False` (10/11 OFF)
- 매집 BB%>40 감산 제거 (10/11)
- 롱 ATR<0.9 ×0.7 감산 추가 (10/11, 위 자동 변경으로 1.2/0.5로 강화)
