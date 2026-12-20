"""Inspect explicit frozen V3 JSON files and compare their common unused period."""

import argparse
import csv
import json
from pathlib import Path
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

import prob_model as pm
from v3_comparison_metrics import compare_rows, load_policy
from v3_model_guard import STAGED, kst_to_utc, sha256, utc_now


def timestamp(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError(f'timezone required: {value}')
    return stamp.tz_convert('UTC')


def json_file(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_model(path, trust_pickle=False):
    path = path.resolve(strict=True)
    digest = sha256(path)
    suffix = path.suffix.lower()
    if suffix == '.pkl' and trust_pickle:
        import sklearn
        from sklearn.exceptions import InconsistentVersionWarning

        with path.open('rb') as stream, warnings.catch_warnings():
            warnings.simplefilter('error', InconsistentVersionWarning)
            try:
                data = pickle.load(stream)  # Caller explicitly trusts this file.
            except (pickle.UnpicklingError, EOFError, InconsistentVersionWarning) as exc:
                raise ValueError(f'invalid or incompatible trusted pickle: {path}') from exc
        if data['sklearn'] != sklearn.__version__ or data.get('model_x4') is None:
            raise ValueError(f'trusted pickle requires matching sklearn and both V3 heads: {path}')
    elif suffix == '.json':
        data = json_file(path)
        if not data['trees'] or not data['trees_x4']:
            raise ValueError(f'V3 lite model requires both heads: {path}')
    else:
        raise ValueError('supply a frozen V3 lite JSON file or an explicitly trusted native pickle')
    if data['features'] != pm.V3_FEATURES or data['profile'] != 'binance_v3':
        raise ValueError(f'incompatible V3 model: {path}')
    label_end = kst_to_utc(data['data_to']) + pd.Timedelta(hours=25)
    available = pd.Timestamp(data['trained_ts'], unit='s', tz='UTC')
    if pd.isna(label_end) or pd.isna(available) or available < label_end:
        raise ValueError(f'inconsistent V3 training timestamps: {path}')
    selection_end = label_end
    provenance = 'inferred_from_legacy_metadata'
    manifest_path = path.parent / 'candidate_manifest.json'
    if manifest_path.is_file():
        manifest = json_file(manifest_path)
        if (manifest['status'] != STAGED or manifest['profile'] != 'binance_v3'
                or manifest['sha256'][path.name] != digest
                or timestamp(manifest['final_label_end_utc']) != label_end):
            raise ValueError(f'candidate manifest mismatch: {path}')
        selection_end = timestamp(manifest['selection_end_utc'])
        completed = timestamp(manifest['completed_at_utc'])
        if completed < max(available, selection_end) or selection_end < label_end:
            raise ValueError(f'inconsistent candidate manifest boundaries: {path}')
        available = completed
        provenance = 'hash_bound_candidate_manifest'
    if sha256(path) != digest:
        raise ValueError(f'model changed while reading: {path}')
    return {'path': str(path), 'sha256': digest, 'trained_at': data['trained_at'],
            'label_end_utc': label_end.isoformat(), 'selection_end_utc': selection_end.isoformat(),
            'available_utc': available.isoformat(), 'provenance': provenance}, data


def metadata(history):
    return {'symbols': json_file(history / '_symbols.json'), 'subtypes': json_file(history / '_subtypes.json')}


def read_bars(path, as_of):
    frame = pd.read_csv(path)
    kst = pd.DatetimeIndex(pd.to_datetime(frame['ts_kst'])).tz_localize('Asia/Seoul')
    utc = pd.DatetimeIndex(pd.to_datetime(frame['ts_utc'], utc=True))
    if (not kst.tz_convert('UTC').equals(utc) or utc.hasnans or utc.has_duplicates
            or not utc.is_monotonic_increasing or not (utc == utc.floor('h')).all()):
        raise ValueError(f'invalid or duplicate candle timestamps: {path}')
    columns = ['open', 'high', 'low', 'close', 'volume', 'value']
    frame = frame.loc[utc + pd.Timedelta(hours=1) <= as_of, columns].astype(float)
    frame.index = kst[frame.index].tz_localize(None)
    if frame.empty:
        return frame, pd.Series(dtype=bool)
    if (not np.isfinite(frame).all().all() or (frame[['open', 'high', 'low', 'close']] <= 0).any().any()
            or (frame[['volume', 'value']] < 0).any().any()
            or (frame['high'] < frame[['open', 'close', 'low']].max(axis=1)).any()
            or (frame['low'] > frame[['open', 'close']].min(axis=1)).any()):
        raise ValueError(f'invalid OHLCV data: {path}')
    frame = frame.asfreq('h')
    present = frame['close'].notna()
    frame['close'] = frame['close'].ffill()
    for col in ('open', 'high', 'low'):
        frame[col] = frame[col].fillna(frame['close'])
    frame[['volume', 'value']] = frame[['volume', 'value']].fillna(0)
    return frame, present


def evaluation_rows(history, universe, as_of, start, end, digests):
    issues = []
    onboard = {m['coin']: pd.Timestamp(int(m['onboard']), unit='ms') + pd.Timedelta(hours=9)
               for m in universe['symbols'].values() if m.get('onboard')}
    meme = {tk for tk, labels in universe['subtypes'].items()
            if any('meme' in str(label).lower() for label in (labels or []))}
    missing_onboard = sorted({m['coin'] for m in universe['symbols'].values()} - onboard.keys())
    if missing_onboard:
        issues.append(f'{len(missing_onboard)} frozen symbols have no listing timestamp')
    start_kst = start.tz_convert('Asia/Seoul').tz_localize(None)
    end_kst = end.tz_convert('Asia/Seoul').tz_localize(None)
    eligible = sorted(tk for tk, listed in onboard.items()
                      if listed + pd.Timedelta(days=pm.V3_AGE_D) <= end_kst
                      and tk not in meme and tk not in pm.V3_STABLES and not pm.v3_is_multiplier(tk))
    daily, chunks, btc = {}, [], None
    missing = []
    for ticker in sorted(set(eligible) | {'BTC'}):
        file = history / f'binance_{ticker}_1h.csv'
        if file.resolve().parent != history or not file.is_file():
            missing.append(ticker)
            continue
        digests[file] = sha256(file)
        candles, present = read_bars(file, as_of)
        if (len(candles) < pm.MIN_ROWS_PER_TICKER or candles.index[-1] < start_kst
                or candles.index[0] > start_kst - pd.Timedelta(hours=200)):
            missing.append(ticker)
            continue
        daily[ticker] = pm.v3_ref_inputs(candles)
        close = candles['close']
        decision = candles.index + pd.Timedelta(hours=1)
        grid = (candles.index.hour % pm.V3_STEP_H == 0) & (decision >= start_kst) & (decision < end_kst)
        if not grid.any():
            continue
        complete_back = present.rolling(201).sum().eq(201)
        full = complete_back & present.rolling(25).sum().shift(-24).eq(25)
        features = pm.build_features(candles)
        if ticker == 'BTC':
            btc = features.loc[grid & complete_back & ~features['_stale'], ['r24', 'r72', 'r168']]
        keep = features.loc[grid, pm.TICKER_FEATS].astype('float32')
        keep = keep.assign(ticker=ticker, complete=full[grid] & ~features.loc[grid, '_stale'], price=close[grid])
        for horizon in (4, 24):
            keep[f'f{horizon}'] = ((close.shift(-horizon) / close - 1) * 100)[grid].astype('float32')
        chunks.append(keep)
    if missing:
        issues.append(f'missing, stale or short candle files ({len(missing)}): {", ".join(missing)}')
    if not chunks or btc is None or btc.empty:
        return pd.DataFrame(), issues + ['no complete BTC context or evaluation candles']
    ref = pm.v3_rank_ref(daily, onboard, meme)
    frame = pd.concat(chunks).rename_axis('ts').reset_index()
    frame['ref_day'] = (frame['ts'] - pd.Timedelta(hours=9)).dt.normalize()
    membership = ref.stack().rename('member').rename_axis(['ref_day', 'ticker']).reset_index()
    frame = frame.merge(membership.loc[membership['member'], ['ref_day', 'ticker']], on=['ref_day', 'ticker'])
    expected = frame['ref_day'].map(ref.sum(axis=1))
    group = frame.groupby('ts')
    frame = frame.loc[(group['complete'].transform('size') == expected) & group['complete'].transform('all')]
    frame = frame.join(btc.add_prefix('btc_').astype('float32'), on='ts', how='inner').copy()
    frame['decision'] = frame['ts'].dt.tz_localize('Asia/Seoul').dt.tz_convert('UTC') + pd.Timedelta(hours=1)
    for horizon in (4, 24):
        frame[f'x{horizon}'] = frame[f'f{horizon}'] - frame.groupby('ts')[f'f{horizon}'].transform('mean')
    return frame, issues


def add_funding(rows, history, mode, coverage, digests):
    for horizon in (4, 24):
        rows[f'funding{horizon}'] = 0. if mode == 'zero_scenario' else np.nan
    if mode == 'zero_scenario' or not coverage:
        return
    for ticker, group in rows.groupby('ticker'):
        record = coverage.get(ticker, {})
        path = history / f'binance_{ticker}_funding.csv'
        if (record.get('verified_complete') is not True or not str(record.get('evidence') or '').strip()
                or path.resolve().parent != history or not path.is_file()):
            continue
        digests[path] = sha256(path)
        if digests[path] != record.get('sha256'):
            raise ValueError(f'funding hash mismatch for {ticker}')
        data = pd.read_csv(path)
        settlement = pd.DatetimeIndex(pd.to_datetime(data['ts_utc'], utc=True))
        kst = pd.DatetimeIndex(pd.to_datetime(data['ts_kst'])).tz_localize('Asia/Seoul')
        values = data[['funding_rate', 'mark_price']].astype(float)
        if (not settlement.equals(kst.tz_convert('UTC')) or settlement.hasnans or settlement.has_duplicates
                or not settlement.is_monotonic_increasing or not np.isfinite(values).all().all()
                or (values['mark_price'] <= 0).any()):
            raise ValueError(f'invalid funding rows: {ticker}')
        start, end = timestamp(record['start_utc']), timestamp(record['end_utc'])
        if end <= start:
            raise ValueError(f'invalid funding coverage range: {ticker}')
        cumulative = np.r_[0., (values['funding_rate'] * values['mark_price']).cumsum().to_numpy()]
        entry = pd.DatetimeIndex(group['decision'])
        for hours in (4, 24):
            exit_time = entry + pd.Timedelta(hours=hours)
            applies = (entry >= start) & (exit_time <= end)
            paid = cumulative[settlement.searchsorted(exit_time, side='right')] - cumulative[settlement.searchsorted(entry, side='right')]
            rows.loc[group.index[applies], f'funding{hours}'] = (paid / group['price'].to_numpy() * 100)[applies]


def compare(args, models, artifacts):
    history = args.history.resolve(strict=True)
    policy = load_policy(json_file(args.policy) if args.policy else {})
    as_of = timestamp(args.as_of) if args.as_of else utc_now()
    if as_of > utc_now():
        raise ValueError('as-of cannot be in the future')
    boundary = max(timestamp(model[key]) for model in models for key in ('label_end_utc', 'selection_end_utc', 'available_utc'))
    issues = []
    if args.universe_snapshot:
        universe = json_file(args.universe_snapshot)
        if universe.get('schema_version') != 1:
            raise ValueError('invalid universe snapshot schema')
        boundary = max(boundary, timestamp(universe['frozen_at_utc']))
    else:
        issues.append('no frozen point-in-time universe snapshot')
        universe = None
    if args.funding_mode == 'zero_scenario':
        issues.append('zero funding sensitivity scenario')
    elif not args.funding_coverage:
        issues.append('no verified funding coverage')
    start = timestamp(args.start) if args.start else boundary.floor('h') + pd.Timedelta(hours=1)
    if start <= boundary:
        raise ValueError('evaluation start must be strictly after every provenance boundary')
    maturity = as_of.floor('h') - pd.Timedelta(hours=24)
    end = min(timestamp(args.end), maturity + pd.Timedelta(hours=1)) if args.end else maturity + pd.Timedelta(hours=1)
    if args.end and timestamp(args.end) <= start:
        raise ValueError('end must be after start')
    first_session = start.ceil(f'{pm.V3_STEP_H}h')
    digests = {}
    rows = pd.DataFrame()
    if first_session < end:
        if universe is None:
            for name in ('_symbols.json', '_subtypes.json'):
                digests[history / name] = sha256(history / name)
            universe = metadata(history)
        rows, input_issues = evaluation_rows(history, universe, as_of, start, end, digests)
        issues.extend(input_issues)
        if not rows.empty:
            for label, data in zip(('old', 'new'), artifacts):
                X = rows[pm.V3_FEATURES]
                model = data['model'] if 'model' in data else pm._LiteModel(data)
                reg = data['model_x4'] if 'model_x4' in data else pm._LiteModel(data, 'trees_x4', 'baseline_x4')
                rows[f'p_{label}'] = model.predict_proba(X)[:, 1]
                rows[f'e_{label}'] = reg.predict(X)
            if not np.isfinite(rows[['p_old', 'p_new', 'e_old', 'e_new']]).all().all():
                raise ValueError('nonfinite frozen-model predictions')
            coverage = json_file(args.funding_coverage)['symbols'] if args.funding_coverage else {}
            add_funding(rows, history, args.funding_mode, coverage, digests)
    else:
        issues.append('no post-boundary 24h labels have matured as of the requested time')
    for path, digest in digests.items():
        if sha256(path) != digest:
            raise ValueError(f'input changed during evaluation: {path}')
    cost = 2 * (args.fee_bps + args.slippage_bps) / 100
    result = compare_rows(rows, policy, args.top_k, cost, issues)
    return {**result, 'models': models, 'as_of_utc': as_of.isoformat(), 'boundary_utc': boundary.isoformat(),
            'start_utc': start.isoformat(), 'first_grid_session_utc': first_session.isoformat(),
            'first_grid_label_ready_utc': (first_session + pd.Timedelta(hours=24)).isoformat(),
            'end_exclusive_utc': end.isoformat() if first_session < end else None,
            'rows': len(rows), 'funding_mode': args.funding_mode, 'round_trip_cost_pct': cost,
            'top_k': args.top_k, 'policy': policy}, rows


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def csv_report(path, mapping):
    rows = [{'name': key, **value} for key, value in mapping.items() if isinstance(value, dict)]
    columns = list(dict.fromkeys(k for row in rows for k in row)) or ['name']
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def output_path(path, inputs):
    path = path.resolve()
    if path.exists() or any(path == p.resolve() or path in p.resolve().parents or p.resolve() in path.parents for p in inputs if p):
        raise ValueError(f'output already exists or overlaps an input: {path}')
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    freeze = subs.add_parser('freeze-universe')
    freeze.add_argument('--history', required=True, type=Path)
    for name in ('inspect', 'compare'):
        sub = subs.add_parser(name)
        sub.add_argument('--old', required=True, type=Path)
        sub.add_argument('--new', required=True, type=Path)
        sub.add_argument('--trust-pickle', action='store_true', help='load only PKLs from a trusted local source')
    run = subs.choices['compare']
    for name in ('history', 'universe-snapshot', 'funding-coverage', 'policy'):
        run.add_argument(f'--{name}', type=Path, required=name == 'history')
    for name in ('as-of', 'start', 'end'):
        run.add_argument(f'--{name}')
    run.add_argument('--funding-mode', choices=('required', 'zero_scenario'), default='required')
    run.add_argument('--top-k', type=int, default=5)
    run.add_argument('--fee-bps', type=float, default=4.)
    run.add_argument('--slippage-bps', type=float, default=3.)
    for sub in subs.choices.values():
        sub.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        inputs = [getattr(args, key, None) for key in ('old', 'new', 'history', 'funding_coverage', 'universe_snapshot', 'policy')]
        out = output_path(args.out, inputs)
        if args.command == 'freeze-universe':
            history = args.history.resolve(strict=True)
            files = [history / name for name in ('_symbols.json', '_subtypes.json')]
            before = [sha256(path) for path in files]
            data = metadata(history)
            if [sha256(path) for path in files] != before:
                raise ValueError('universe metadata changed while freezing')
            write_json(out, {**data, 'schema_version': 1, 'frozen_at_utc': utc_now().isoformat(),
                             'source_sha256': {path.name: digest for path, digest in zip(files, before)}})
            return 0
        models, artifacts = map(list, zip(read_model(args.old, args.trust_pickle), read_model(args.new, args.trust_pickle)))
        if args.command == 'inspect':
            write_json(out, {'models': models, 'strictly_after_utc': max(
                (timestamp(m['available_utc']) for m in models)).isoformat()})
            return 0
        if args.top_k < 1 or not all(np.isfinite(v) and v >= 0 for v in (args.fee_bps, args.slippage_bps)):
            raise ValueError('invalid top-k or trading cost')
        result, rows = compare(args, models, artifacts)
        out.mkdir()
        for filename, key in [('prediction_metrics.csv', 'predictions'), ('strategy_metrics.csv', 'strategies'),
                              ('paired_intervals.csv', 'paired_intervals')]:
            csv_report(out / filename, result[key])
        if not rows.empty:
            rows.to_csv(out / 'paired_predictions.csv', index=False)
        summary = [f"# V3 common-period comparison", '', f"**{result['status']}**", '',
                   f"Paired rows: {len(rows)}. Funding: {args.funding_mode}. Round-trip cost: {result['round_trip_cost_pct']}%.",
                   '', 'Primary strategy results use fixed notional percentages. Regime drawdown uses only that regime’s sessions.',
                   '', *[f'- {reason}' for reason in result['issues'] + result['failures']]]
        (out / 'report.md').write_text('\n'.join(summary) + '\n', encoding='utf-8')
        write_json(out / 'comparison.json', result)
        print(result['status'])
        return {'PASS': 0, 'FAIL': 2, 'INSUFFICIENT_DATA': 3}[result['status']]
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 4


if __name__ == '__main__':
    raise SystemExit(main())
