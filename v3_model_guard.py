"""Stage Binance V3 models without writing the active pair or loading its cache."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import pickle
import shutil
import threading
import time
import uuid

import numpy as np
import pandas as pd

import prob_model as pm


STAGED = 'STAGED_AWAITING_COMMON_OOS'
_LOCAL_LOCK = threading.Lock()


class CandidateBusy(Exception):
    pass


@dataclass(frozen=True)
class HoldoutPolicy:
    train_rows: int = 10_000
    test_rows: int = 3_000
    test_days: int = 30
    sessions: int = 120
    coins: int = 5
    coverage: float = 0.95

    def __post_init__(self):
        counts = (self.train_rows, self.test_rows, self.test_days, self.sessions, self.coins)
        if any(type(x) is not int or x < 1 for x in counts) or not 0 < self.coverage <= 1:
            raise ValueError('invalid V3 holdout policy')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def utc_now():
    return pd.Timestamp.now(tz='UTC')


def kst_to_utc(value):
    stamp = pd.Timestamp(value)
    return (stamp.tz_localize('Asia/Seoul') if stamp.tz is None else stamp).tz_convert('UTC')


def _root(model_path):
    return Path(model_path).parent / 'candidates' / 'binance_v3'


def _atomic_json(path, value):
    tmp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        with tmp.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def _file_lock(path):
    # Keep the lock file. Replacing or deleting it could give different processes different locks.
    with path.open('a+b') as stream:
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                if exc.errno == 13 or getattr(exc, 'winerror', None) in (32, 33):
                    raise CandidateBusy(str(exc)) from exc
                raise
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise CandidateBusy(str(exc)) from exc
        yield


def _valid_schedule_time(value, now):
    # Reject malformed/future metadata; keep the legacy mtime fallback.
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if np.isfinite(value) and 0 < value <= now else None


def _candidate_completed_ts(path, now):
    try:
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if manifest.get('status') != STAGED or manifest.get('profile') != 'binance_v3':
            return None
        stamp = pd.Timestamp(manifest['completed_at_utc'])
        if stamp.tzinfo is None:
            return None
        return _valid_schedule_time(stamp.timestamp(), now)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None


def _active_trained_ts(lite_path, now):
    # The JSON is metadata only: do not load or unpickle the active model.
    try:
        lite = json.loads(lite_path.read_text(encoding='utf-8'))
        if lite.get('profile') != 'binance_v3':
            return None
        return _valid_schedule_time(lite.get('trained_ts'), now)
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def candidate_due(model_path):
    root = _root(model_path)
    now = time.time()
    interval = pm.V3_RETRAIN_HOURS * 3600
    candidates = [path for path in root.glob('*/candidate_manifest.json') if not path.parent.name.startswith('.')]
    for path in candidates:
        try:
            completed = _candidate_completed_ts(path, now)
            if completed is None:
                completed = path.stat().st_mtime
            if now - completed < interval:
                return False
        except FileNotFoundError:
            continue
        except OSError:
            return False
    try:
        state = json.loads((root / 'attempt.json').read_text(encoding='utf-8'))
        if state['status'] in (STAGED, 'REJECTED') and np.isfinite(state['next_attempt_ts']):
            return state['next_attempt_ts'] <= now
    except (OSError, ValueError, TypeError, KeyError):
        pass
    lite_path = Path(pm._paths('binance_v3')[1])
    trained = _active_trained_ts(lite_path, now)
    if trained is not None:
        return now - trained >= interval
    # Legacy/corrupt/missing metadata: preserve old file-age policy.
    for path in (Path(model_path), lite_path):
        try:
            if now - path.stat().st_mtime < interval:
                return False
        except FileNotFoundError:
            continue
        except OSError:
            return False
    return True


def cross_section_ic(ts, prediction, target, min_coins=5):
    frame = pd.DataFrame({'ts': np.asarray(ts), 'prediction': prediction, 'target': target})
    groups = frame.groupby('ts', sort=True)
    ranks = groups[['prediction', 'target']].rank()
    centered = ranks - ranks.groupby(frame['ts']).transform('mean')
    p, y = centered['prediction'], centered['target']
    sums = pd.DataFrame({'cov': p * y, 'p2': p * p, 'y2': y * y}).groupby(frame['ts']).sum()
    return (sums['cov'] / np.sqrt(sums['p2'] * sums['y2'])).where(groups.size() >= min_coins)


def _predict(model, reg, features):
    probability = np.asarray(model.predict_proba(features))
    exp4 = np.asarray(reg.predict(features))
    if (probability.shape != (len(features), 2) or exp4.shape != (len(features),)
            or not np.isfinite(probability).all() or not np.isfinite(exp4).all()
            or (probability < 0).any() or (probability > 1).any()
            or not np.allclose(probability.sum(axis=1), 1)):
        raise ValueError('invalid classifier or regressor predictions')
    return probability[:, 1], exp4


def _fit(rows, features):
    return (pm._new_model().fit(rows[features], (rows['f24'] > 0).astype(int)),
            pm._new_reg().fit(rows[features], rows['x4'].clip(-15, 15)))


def _validated_fit(history, holdout_days, policy):
    if type(holdout_days) is not int or holdout_days < policy.test_days:
        raise ValueError('holdout_days is below the minimum')
    as_of = utc_now()
    closed_before = as_of.tz_convert('Asia/Seoul').floor('h').tz_localize(None)
    table = pm.build_dataset_v3(str(history), closed_before=closed_before)
    if table is None or table.empty:
        raise ValueError('V3 history is empty')
    if table['ts'].isna().any() or table.duplicated(['ts', 'ticker']).any():
        raise ValueError('missing or duplicate V3 candle keys')
    targets = ['f24', 'f4', 'x24', 'x4']
    rows = table.loc[table['is_ref'] & table[targets].notna().all(axis=1)]
    if rows.empty or not np.isfinite(rows[targets]).all().all():
        raise ValueError('missing or nonfinite V3 targets')
    features = list(pm.V3_FEATURES)
    if np.isinf(rows[features]).any().any():
        raise ValueError('infinite V3 features')
    label_end = kst_to_utc(rows['ts'].max()) + pd.Timedelta(hours=25)
    if label_end > as_of:
        raise ValueError('the final 24h V3 label has not closed')
    cut = rows['ts'].max() - pd.Timedelta(days=holdout_days)
    train = rows.loc[rows['ts'] < cut - pd.Timedelta(days=3)]
    test = rows.loc[rows['ts'] >= cut]
    if (len(train) < policy.train_rows or len(test) < policy.test_rows
            or test['ts'].dt.normalize().nunique() < policy.test_days
            or test['ts'].nunique() < policy.sessions):
        raise ValueError('V3 holdout has insufficient rows, days or sessions')
    model, reg = _fit(train, features)
    p, exp4 = _predict(model, reg, test[features])
    diagnostics = {}
    for key, prediction, target in [('holdout_ic', p, 'x24'), ('holdout_ic_x4', exp4, 'x4')]:
        ic = cross_section_ic(test['ts'], prediction, test[target].to_numpy(), policy.coins)
        valid = ic.dropna()
        average = float(valid.mean())
        if (len(valid) < policy.sessions or len(valid) / len(ic) < policy.coverage
                or not np.isfinite(average) or average <= 0):
            raise ValueError(f'{key} failed V3 holdout: IC={average}, sessions={len(valid)}/{len(ic)}')
        diagnostics[key] = average
        diagnostics[f'{key}_sessions'] = len(valid)
    up = (test['f24'].to_numpy() > 0)
    for key, mask in [('p55', p >= .55), ('p45', p <= .45), ('all', np.ones(len(up), dtype=bool))]:
        diagnostics[f'holdout_up_rate_{key}'] = float(up[mask].mean() * 100) if mask.any() else None
        diagnostics[f'holdout_count_{key}'] = int(mask.sum())
    sample = test[features].sample(n=min(512, len(test)), random_state=0)
    # Also cover the lite tree's missing-value routing when the sampled history has no NaNs.
    sample = pd.concat([sample, pd.DataFrame(np.nan, index=[0], columns=features)], ignore_index=True)
    del model, reg, train, test, table
    final, final_reg = _fit(rows, features)
    import sklearn

    obj = {'model': final, 'model_x4': final_reg, 'version': pm.MODEL_VERSION, 'features': features,
           'trained_at': utc_now().tz_convert('Asia/Seoul').strftime('%Y-%m-%d %H:%M:%S'),
           'trained_ts': time.time(), 'rows': len(rows), 'tickers': int(rows['ticker'].nunique()),
           'data_from': str(rows['ts'].min()), 'data_to': str(rows['ts'].max()),
           'sklearn': sklearn.__version__, 'profile': 'binance_v3', 'holdout_days': holdout_days,
           **diagnostics}
    return obj, sample, label_end


def _freeze(root, model_name, lite_name, history, days, policy):
    obj, sample, label_end = _validated_fit(history, days, policy)
    candidate = root / f'{utc_now():%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex}'
    staging = root / f'.{candidate.name}'
    staging.mkdir()
    try:
        native_path, lite_path = staging / model_name, staging / lite_name
        with native_path.open('xb') as stream:
            pickle.dump(obj, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())
        pm.export_lite(obj, str(lite_path))
        with native_path.open('rb') as stream:
            native = pickle.load(stream)
        lite = json.loads(lite_path.read_text(encoding='utf-8'))
        pkl = _predict(native['model'], native['model_x4'], sample)
        json_predictions = _predict(pm._LiteModel(lite), pm._LiteModel(lite, 'trees_x4', 'baseline_x4'), sample)
        if not all(np.allclose(a, b, atol=1e-9, rtol=1e-8) for a, b in zip(pkl, json_predictions)):
            raise ValueError('V3 candidate PKL/JSON predictions differ')
        manifest = {'schema_version': 1, 'status': STAGED, 'profile': 'binance_v3',
                    'candidate': candidate.name, 'final_label_end_utc': label_end.isoformat(),
                    'selection_end_utc': label_end.isoformat(),
                    'completed_at_utc': utc_now().isoformat(),
                    'sha256': {p.name: sha256(p) for p in (native_path, lite_path)},
                    'training': {k: v for k, v in obj.items() if k not in ('model', 'model_x4')}}
        _atomic_json(staging / 'candidate_manifest.json', manifest)
        staging.rename(candidate)
        return {'status': STAGED, 'candidate_dir': str(candidate)}
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _record(result, root):
    delay = pm.V3_RETRAIN_HOURS if result['status'] == STAGED else 24
    try:
        _atomic_json(root / 'attempt.json', {**result, 'next_attempt_ts': time.time() + delay * 3600})
    except OSError as exc:
        result['state_error'] = str(exc)


def stage_candidate(history_dir=None, holdout_days=60, *, candidate_root=None, policy=HoldoutPolicy(),
                    log_training=True, only_if_due=False):
    """Return a structured staging outcome. Only the candidate root is writable."""
    native, lite, default_history = map(Path, pm._paths('binance_v3'))
    root = Path(candidate_root) if candidate_root is not None else _root(native)
    if not _LOCAL_LOCK.acquire(blocking=False):
        return {'status': 'BUSY', 'reason': 'another V3 training attempt is running'}
    try:
        root.mkdir(parents=True, exist_ok=True)
        with _file_lock(root / 'train.lock'):
            if only_if_due and not candidate_due(native):
                return {'status': 'NOT_DUE'}
            try:
                result = _freeze(root, native.name, lite.name, history_dir or default_history, holdout_days, policy)
            except Exception as exc:
                result = {'status': 'REJECTED', 'reason': f'{type(exc).__name__}: {exc}'}
            _record(result, root)
    except (CandidateBusy, OSError) as exc:
        status = 'BUSY' if isinstance(exc, CandidateBusy) else 'ERROR'
        result = {'status': status, 'reason': f'{type(exc).__name__}: {exc}'}
    finally:
        _LOCAL_LOCK.release()
    if log_training:
        try:
            pm._log(f'[바이낸스 V3] {json.dumps(result, ensure_ascii=False)}')
        except (OSError, UnicodeError):
            pass
    return result
