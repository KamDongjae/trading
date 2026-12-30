"""[2026-12-30 사용자 요청] C: 용량 부족 대책 — 크게 쌓이는 월별 바이낸스 CSV를 D:\\trading_data 로.

- 쓰기(big_write_path): D:\\trading_data 에 그 파일이 있으면 D:, 이 폴더(C:)에 이미 있으면 그대로 C:
  (쓰던 달을 둘로 쪼개지 않음), 둘 다 없으면 D:(남은 용량 2GB 이상일 때만, 아니면 C:).
  → 지금 쓰는 2026-12 파일은 C:에 계속, 2027-01 파일부터 D:에 생김.
- 읽기(big_glob / big_path): C:와 D: 둘 다 찾음. 같은 이름이 둘 다 있으면 D: 우선.
- 끝난 달 파일은 탐색기로 D:\\trading_data 에 옮겨도 읽는 쪽은 그대로 동작.
- 되돌리기: 환경변수 PYRAMIDE_BIG_DATA_DIR 을 이 폴더 경로로 주거나, 이 파일의 BIG_DATA_DIR 을 ROOT 로.
"""
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIG_DATA_DIR = Path(os.environ.get("PYRAMIDE_BIG_DATA_DIR", r"D:\trading_data"))
MIN_FREE_BYTES = 2 * 1024 ** 3


def big_write_path(name):
    local = ROOT / name
    big = BIG_DATA_DIR / name
    try:
        if big.exists():
            return str(big)
    except OSError:
        pass
    if local.exists():
        return str(local)
    try:
        BIG_DATA_DIR.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(BIG_DATA_DIR).free >= MIN_FREE_BYTES:
            return str(big)
    except OSError:
        pass
    return str(local)


def big_path(name, root=None):
    big = BIG_DATA_DIR / name
    try:
        if big.is_file():
            return big
    except OSError:
        pass
    return Path(root or ROOT) / name


def big_glob(pattern, root=None):
    found = {}
    for path in Path(root or ROOT).glob(pattern):
        found[path.name] = path
    try:
        if BIG_DATA_DIR.is_dir():
            for path in BIG_DATA_DIR.glob(pattern):
                found[path.name] = path
    except OSError:
        pass
    return [found[k] for k in sorted(found)]
