"""Resolve paper-state paths without depending on the current Windows drive."""
import csv
import math
import ntpath
import os
import time
from datetime import datetime
from pathlib import Path

def windows_paper_root(repo_dir=None):
    if os.name != 'nt':
        return None
    repo = Path(repo_dir or Path(__file__).resolve().parent)
    marker = repo / '.git' / 'paper_state_root'
    pinned = marker.exists()
    raw = marker.read_text(encoding='utf-8-sig').strip() if pinned else (
        os.environ.get('SystemDrive', 'C:') + r'\storage\emulated\0\Documents')
    drive, tail = ntpath.splitdrive(raw)
    if not drive or not tail.startswith(('\\', '/')):
        raise RuntimeError('Paper state path must be an absolute drive path')
    root = Path(raw)
    if pinned:
        for attempt in range(5):
            try:
                validate_paper_ledger(root / 'simulation_data_usd.csv')
                break
            except (OSError, ValueError, RuntimeError):
                if attempt == 4:
                    raise
                time.sleep(0.2)
    return str(root), pinned

def validate_paper_ledger(path):
    """Refuse to initialize a new account at a configured existing state root."""
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = [row for row in csv.reader(f, strict=True) if row]
    if not rows or rows[0][0] != 'balance' or len(rows[0]) != 2:
        raise RuntimeError('Invalid paper ledger: balance missing')
    if not math.isfinite(float(rows[0][1])):
        raise RuntimeError('Invalid paper ledger: non-finite balance')
    indexes = [i for i, row in enumerate(rows) if row == ['positions']]
    if len(indexes) != 1:
        raise RuntimeError('Invalid paper ledger: positions marker missing')
    seen = set()
    for row in rows[indexes[0]+1:]:
        if len(row) < 7 or not row[0] or row[0] in seen:
            raise RuntimeError('Invalid paper ledger: malformed or duplicate position')
        if not all(math.isfinite(float(row[i])) for i in (1,2,3,5)):
            raise RuntimeError('Invalid paper ledger: non-finite position')
        if row[4] not in ('long', 'short') or float(row[1]) <= 0 or float(row[2]) <= 0 or int(row[3]) <= 0:
            raise RuntimeError('Invalid paper ledger: invalid position data')
        if row[6].strip():
            datetime.strptime(row[6], '%Y-%m-%d %H:%M:%S')
        seen.add(row[0])

if __name__ == '__main__':
    result = windows_paper_root()
    if result is None:
        raise SystemExit('This path command is Windows-only')
    print(result[0])
