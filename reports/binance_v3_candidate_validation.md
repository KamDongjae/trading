# 바이낸스 V3 후보 학습과 공통 미사용 검증

수집기의 주간 V3 학습과 `train_binance_v3.bat`는 내부 홀드아웃을 통과한 모델을 `models/candidates/binance_v3/`에 저장한다. 후보 디렉터리에는 PKL, 경량 JSON, 두 파일의 SHA-256 및 학습 라벨·선택·저장 완료 시각을 담은 manifest가 들어간다. 자동 재시도 간격은 실패 후 24시간, 후보 생성 후 168시간이다. 격리 학습은 `python stage_v3_candidate.py --history <캔들 폴더> --workdir <저장소 밖 신규 폴더>`로 실행할 수 있다.

`v3_validate.py`는 명시한 모델 파일만 읽는다. 운영 PKL을 비교에 사용할 때는 신뢰할 수 있는 로컬 복사본과 `--trust-pickle`을 함께 사용한다. 검증에는 후보 manifest와 후보 파일을 같은 폴더에 둔다. 비교 전에 종목 자료를 동결한다.

```powershell
python v3_validate.py freeze-universe --history history_binance --out results/v3_universe.json
python v3_validate.py inspect --old results/v3_baseline.json --new <후보 JSON> --out results/v3_inspect.json
python v3_validate.py compare --old results/v3_baseline.json --new <후보 JSON> `
  --history <갱신을 멈춘 캔들·펀딩 스냅샷 폴더> --universe-snapshot results/v3_universe.json `
  --funding-coverage <검증한 펀딩 manifest> --out results/v3_comparison_01
```

펀딩 manifest에는 최상위 `symbols` 객체를 둔다. 종목 키 아래에 펀딩 CSV의 `sha256`, 시간대가 붙은 `start_utc`와 `end_utc`, 자료를 확인한 근거인 `evidence`, 완전성 확인 여부인 `verified_complete`가 필요하다. 실제 펀딩으로 검증할 수 없는 경우 `--funding-mode zero_scenario`로 비용 민감도를 볼 수 있다. 이 경우 판정은 `INSUFFICIENT_DATA`다.

24시간 라벨이 마감된 공통 행에서 각 모델의 상하위 5개씩을 비교한다. 기본 왕복 비용은 0.14%이며 펀딩을 별도로 반영한다. `p_up`은 절대 24시간 상승확률이고 `exp4`는 REF 대비 4시간 초과수익률이다. 주 검증 전략은 `exp4_4h.short`다. 기본 정책은 30일, 1,000행, 60개 유효 IC 시점과 상승·횡보·하락 각각의 최소 표본을 요구한다. 비교는 고정 명목금액을 사용하며 `strategy_metrics.csv`의 `win_rate`는 비용 차감 후 거래 승률이다. `comparison.json`에서 적용한 정책, 순손익, 증거 부족 사유와 시간 블록별 신뢰구간을 확인할 수 있다.

비교 종료 코드는 `0` 통과, `2` 기준 미충족, `3` 자료 부족, `4` 입력 오류다. 판정은 오프라인에서 끝나며 활성 모델 교체는 별도 결정이다. 후보를 평가 기간까지 포함해 재학습하면 새로운 후보를 생성해 다시 검증한다.

```powershell
python -m unittest discover -s tests -v
```
