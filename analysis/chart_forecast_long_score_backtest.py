"""Compare Binance long forecast targets with past-only walk-forward training.

Run from the repository root with python -m analysis.chart_forecast_long_score_backtest.
This command reads historical candles and funding CSVs and writes a separate report.
"""
import argparse
import hashlib
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from numpy.lib.stride_tricks import sliding_window_view
from threadpoolctl import threadpool_limits

import chart_forecast as cf


ROOT = Path(__file__).resolve().parents[1]
HOUR = pd.Timedelta(hours=1)
SCORES = (
    'legacy_relative_surge', 'v2_relative_surge', 'v2_relative_direction',
    'v2_relative_spread', 'relative_executable_surge', 'absolute_up_prob',
    'absolute_return', 'net_return_score', 'net_win_prob',
)
OUTCOMES = ('relative_price', 'absolute_price', 'gross_return', 'slippage_cost', 'fees',
            'funding_cost', 'net_return', 'entry_price', 'exit_price')


@dataclass
class History:
    bars: pd.DataFrame
    funding: pd.DataFrame


def kst_time(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_convert('Asia/Seoul').tz_localize(None) if stamp.tzinfo else stamp


def read_csv(path, audit):
    data = path.read_bytes()
    audit[str(path)] = hashlib.sha256(data).hexdigest()
    return pd.read_csv(io.BytesIO(data))


def read_history(directory, start, end, audit, symbols=None):
    histories = {}
    for path in sorted(directory.glob('binance_*_1h.csv')):
        ticker = path.name.removeprefix('binance_').removesuffix('_1h.csv')
        if symbols is not None and ticker not in symbols:
            continue
        bars = read_csv(path, audit).set_index('ts_kst')[cf.BAR_COLUMNS].astype(float)
        bars.index = pd.to_datetime(bars.index, format='mixed')
        bars = cf._hourly_bars(bars.loc[(bars.index >= start) & (bars.index <= end)])
        if bars.empty:
            continue
        funding_path = directory / f'binance_{ticker}_funding.csv'
        funding = pd.DataFrame(columns=['rate', 'mark'], index=pd.DatetimeIndex([]), dtype=float)
        if funding_path.is_file():
            # History batches can overlap. Count identical copies once and reject conflicting settlements.
            raw = read_csv(funding_path, audit).drop_duplicates()
            timestamps = pd.to_datetime(raw['ts_kst'], format='mixed')
            rates = pd.to_numeric(raw['funding_rate'], errors='coerce').to_numpy()
            mark = raw['mark_price'] if 'mark_price' in raw else pd.Series(np.nan, index=raw.index)
            funding = pd.DataFrame({'rate': rates, 'mark': pd.to_numeric(mark, errors='coerce').to_numpy()},
                                   index=pd.DatetimeIndex(timestamps)).sort_index()
            if funding.index.has_duplicates or funding.index.hasnans or not np.isfinite(funding['rate']).all():
                raise ValueError(f'{ticker}: invalid or duplicate funding times/rates')
        histories[ticker] = History(bars, funding)
    if 'BTC' not in histories:
        raise ValueError('BTC hourly history is required')
    return histories


def make_candidates(histories, clocks, top, minimum, regime_pct):
    """Use only data known by each signal candle's close."""
    volumes = pd.DataFrame({tk: cf._liquidity(h.bars).reindex(clocks) for tk, h in histories.items()},
                           index=clocks)
    selected = cf._select_universe(volumes, top)
    selected = selected.loc[selected['BTC'] & selected.sum(axis=1).ge(minimum)]
    frames = []
    for ticker, history in histories.items():
        times = selected.index[selected[ticker]]
        if len(times):
            rates = history.funding['rate'] * 100
            frames.append(cf.frame_rows(history.bars, ticker, label=False, fr=rates, context=True).loc[times])
    if not frames:
        raise ValueError('No signal clocks meet the past-only universe coverage requirement')
    candidates = cf.finish(frames, context=True)
    coverage = candidates['fr_last'].notna().groupby(candidates['ts']).transform('mean')
    candidates = candidates.loc[coverage.ge(cf.MIN_COVERAGE) & candidates['btc24'].notna()].copy()
    candidates['regime'] = np.select(
        [candidates['btc24'].gt(regime_pct), candidates['btc24'].lt(-regime_pct)],
        ['up', 'down'], default='flat')
    return candidates.sort_values(['ts', 'ticker']).reset_index(drop=True)


def timestamp_ns(values):
    return pd.DatetimeIndex(values).to_numpy(dtype='datetime64[ns]').view('int64')


def prefix_sum(values):
    return np.r_[0, np.cumsum(values)]


def funding_cost(funding, entry_at, expiry_at, stop_at, stop_kind, entry_fill, max_gap):
    """Conservative cashflows when a funding payment and stop share a candle."""
    stamps = timestamp_ns(funding.index)
    entries, expiries, stops = map(timestamp_ns, (entry_at, expiry_at, stop_at))
    begin = np.searchsorted(stamps, entries, side='right')
    end = np.searchsorted(stamps, expiries, side='left')
    prior = np.searchsorted(stamps, entries, side='left') - 1
    following = np.searchsorted(stamps, expiries, side='right')
    bracketed = (prior >= 0) & (following < len(stamps))
    confirmed_at = np.full(len(entries), np.datetime64('NaT'), dtype='datetime64[ns]')
    if len(stamps) < 2:
        return np.full(len(entries), np.nan), np.zeros(len(entries), dtype=bool), confirmed_at
    # Bound gaps only across the history needed by this position. Do not fill missing events with zeros.
    gaps = prefix_sum(np.diff(stamps) > max_gap.value)
    covered = bracketed & (gaps[following.clip(0, len(stamps) - 1)] == gaps[prior.clip(0)])
    first_uncertain = np.minimum(end, np.maximum(begin, np.searchsorted(stamps, stops)))
    gap_stop_end = np.searchsorted(stamps, stops, side='right')
    intrabar_end = np.searchsorted(stamps, stops + HOUR.value)
    final = np.minimum(end, np.maximum(begin, np.select(
        [stop_kind == 'gap', stop_kind == 'intrabar'], [gap_stop_end, intrabar_end], default=end)))
    first_uncertain = np.minimum(first_uncertain, final)
    marks = funding['mark'].to_numpy()
    good_marks = np.isfinite(marks) & (marks > 0)
    paid = np.where(good_marks, funding['rate'].to_numpy() * marks, 0.)
    sums, costs, missing = map(prefix_sum, (paid, paid.clip(min=0), ~good_marks))
    result = (sums[first_uncertain] - sums[begin] + costs[final] - costs[first_uncertain]) / entry_fill
    complete = covered & (missing[final] == missing[begin])
    result[~complete] = np.nan
    confirmed_at[complete] = stamps[following[complete]].view('datetime64[ns]')
    return result, final > first_uncertain, confirmed_at


def trade_outcomes(history, signal_times, cfg):
    bars = history.bars
    times = pd.DatetimeIndex(signal_times)
    output = pd.DataFrame(np.nan, index=times, columns=OUTCOMES)
    output['entry_at'] = times + (cfg.delay_hours + 1) * HOUR
    output['expiry_at'] = output['entry_at'] + cfg.hold_hours * HOUR
    output['label_observed_at'] = pd.NaT
    output['exit_observed_at'] = output['expiry_at']
    output['stop_kind'] = 'expiry'
    output['funding_uncertain'] = False
    # Relative legacy/v2 label remains at 24 hours for both holding-period studies.
    close = bars['close']
    old_price = close.reindex(times).to_numpy()
    later_price = close.reindex(times + cf.H * HOUR).to_numpy()
    valid_prices = (old_price > 0) & (later_price > 0) & np.isfinite(old_price) & np.isfinite(later_price)
    output['relative_price'] = np.divide(later_price, old_price,
                                         out=np.full(len(times), np.nan), where=valid_prices) - 1
    start = bars.index.get_indexer(output['entry_at'])
    has_window = (start >= 0) & (start + cfg.hold_hours < len(bars))
    if not has_window.any():
        return output
    i = np.flatnonzero(has_window)
    opening, high, low, closing = (bars[key].to_numpy() for key in ('open', 'high', 'low', 'close'))
    valid_bar = (np.isfinite(opening + high + low + closing) & (low > 0) &
                 (low <= np.minimum(opening, closing)) & (high >= np.maximum(opening, closing)))
    valid_path = sliding_window_view(valid_bar, cfg.hold_hours)[start[i]].all(axis=1)
    terminal_open = opening[start[i] + cfg.hold_hours]
    i = i[valid_path & np.isfinite(terminal_open) & (terminal_open > 0)]
    if not len(i):
        return output
    begin = start[i]
    entry = opening[begin]
    terminal = opening[begin + cfg.hold_hours]
    slip, fee = cfg.slippage_bps / 10000, cfg.fee_bps / 10000
    entry_fill = entry * (1 + slip)
    stop = entry_fill * (1 - cfg.stop_pct / 100)
    touched = (sliding_window_view(low, cfg.hold_hours)[begin] <= stop[:, None]) & (cfg.stop_pct > 0)
    hit = touched.any(axis=1)
    hit_at = begin + touched.argmax(axis=1)
    gaps = hit & (opening[hit_at] <= stop)
    stop_kind = np.select([gaps, hit], ['gap', 'intrabar'], default='expiry')
    exit_at = bars.index[np.where(hit, hit_at, begin + cfg.hold_hours)]
    exit_base = np.where(gaps, opening[hit_at], np.where(hit, stop, terminal))
    exit_fill = exit_base * (1 - slip)
    expiry = bars.index[begin + cfg.hold_hours]
    funding, uncertain, confirmed_at = funding_cost(history.funding, bars.index[begin], expiry, exit_at, stop_kind,
                                                    entry_fill, cfg.max_funding_gap_hours * HOUR)
    raw = exit_base / entry - 1
    filled = exit_fill / entry_fill - 1
    fees = fee * (1 + exit_fill / entry_fill)
    valid_times = times[i]
    output.loc[valid_times, list(OUTCOMES[1:])] = np.column_stack((
        terminal / entry - 1, raw, raw - filled, fees, funding, filled - fees - funding, entry_fill, exit_fill))
    output.loc[valid_times, 'exit_observed_at'] = exit_at + pd.to_timedelta((stop_kind == 'intrabar').astype(int), unit='h')
    legacy_observed_at = (valid_times + (cf.H + 1) * HOUR).to_numpy(dtype='datetime64[ns]')
    output.loc[valid_times, 'label_observed_at'] = np.maximum(confirmed_at, legacy_observed_at)
    output.loc[valid_times, 'stop_kind'] = stop_kind
    output.loc[valid_times, 'funding_uncertain'] = uncertain
    return output


def add_outcomes(histories, candidates, cfg):
    results = []
    for ticker, group in candidates.groupby('ticker', sort=False):
        frame = trade_outcomes(histories[ticker], group['ts'], cfg).reset_index(drop=True)
        frame.index = group.index
        results.append(frame)
    return candidates.join(pd.concat(results).sort_index())


def relative_labels(rows, column):
    ranks = rows.groupby('ts', sort=False)[column].rank(pct=True)
    return np.select([ranks <= .10, ranks <= .50, ranks <= .90], [0, 1, 2], default=3)


def score_fold(train, test, cfg):
    scores = test[['ts', 'ticker', 'regime']].copy()
    common = dict(max_iter=cfg.iterations, min_samples_leaf=cfg.min_leaf, early_stopping=False)
    v2 = cf.pm._new_model().set_params(**common)
    legacy = cf.pm._new_model().set_params(**{**common, 'max_iter': cfg.legacy_iterations})
    regression = cf.pm._new_reg().set_params(**common)
    x_train, x_test = train[cf.FEATURES], test[cf.FEATURES]
    old_labels = relative_labels(train, 'relative_price')
    if np.unique(old_labels).size != 4:
        raise ValueError('Training data must contain all four relative classes')
    legacy.fit(train[cf.BASE_FEATURES], old_labels)
    scores['legacy_relative_surge'] = legacy.predict_proba(test[cf.BASE_FEATURES])[:, 3]
    v2.fit(x_train, old_labels)
    probabilities = np.maximum(v2.predict_proba(x_test), 1e-12)
    probabilities = cf._balance_class_priors(probabilities, test['ts'])
    scores['v2_relative_surge'] = probabilities[:, 3]
    scores['v2_relative_direction'] = probabilities[:, 2:].sum(axis=1)
    scores['v2_relative_spread'] = probabilities[:, 3] - probabilities[:, 0]
    labels = relative_labels(train, 'absolute_price')
    if np.unique(labels).size != 4:
        raise ValueError('Training data must contain all four executable relative classes')
    v2.fit(x_train, labels)
    scores['relative_executable_surge'] = v2.predict_proba(x_test)[:, 3]
    for name, target in (
        ('absolute_up_prob', train['absolute_price'].gt(0)),
        ('net_win_prob', train['net_return'].gt(0)),
        ('stop_risk_prob', train['stop_kind'].ne('expiry')),
    ):
        if target.nunique() == 1:
            scores[name] = float(target.iloc[0])
        else:
            v2.fit(x_train, target)
            scores[name] = v2.predict_proba(x_test)[:, 1]
    for name, target in (('absolute_return', 'absolute_price'), ('net_return_score', 'net_return')):
        regression.fit(x_train, train[target])
        scores[name] = regression.predict(x_test)
    return scores


def fold_bounds(rows, start, cfg):
    cutoff = start - cfg.embargo_hours * HOUR
    train = rows.loc[rows['ts'].ge(start - pd.Timedelta(days=cfg.train_days)) & rows['ts'].lt(cutoff)]
    valid = (train['label_observed_at'].lt(cutoff) &
             np.isfinite(train[['relative_price', 'absolute_price', 'net_return']]).all(axis=1))
    train = train.loc[valid.groupby(train['ts']).transform('all')]
    train = train.loc[cf._sample_hours(train['ts'].dt.hour, train['ts'].dt.dayofyear, cfg.train_stride)]
    days = train['ts'].dt.normalize().nunique()
    if len(train) < cfg.min_train_rows or days < cfg.min_train_days:
        raise ValueError(f'{start}: common matured training data is too short ({len(train)} rows, {days} days)')
    return train, train['label_observed_at'].max(), cutoff


def walk_forward(rows, evaluation_clocks, cfg):
    predictions, audit = [], []
    start = cfg.eval_start
    while start < cfg.eval_end:
        end = min(start + pd.Timedelta(days=cfg.fold_days), cfg.eval_end)
        test = rows.loc[rows['ts'].isin(evaluation_clocks) & rows['ts'].ge(start) & rows['ts'].lt(end)]
        if not test.empty:
            train, last_label, cutoff = fold_bounds(rows, start, cfg)
            predictions.append(score_fold(train, test, cfg))
            audit.append(dict(train_start=train['ts'].min(), train_end=train['ts'].max(), last_label_at=last_label,
                              cutoff=cutoff, eval_start=start, eval_end=end, rows=len(train)))
            print(f'{start:%Y-%m-%d} → {end:%Y-%m-%d}: {len(train):,} train / {len(test):,} scored', flush=True)
        start = end
    return pd.concat(predictions).sort_index(), pd.DataFrame(audit)


def select_trades(scores, outcomes, count):
    fills = []
    for name in SCORES:
        top = scores.sort_values(['ts', name, 'ticker'], ascending=[True, False, True]).groupby('ts').head(count)
        if not top.groupby('ts').size().eq(count).all():
            raise ValueError('Not enough candidates for the same top-K at every sampled clock')
        execution = outcomes.loc[top.index, [*OUTCOMES, 'entry_at', 'expiry_at', 'exit_observed_at',
                                              'stop_kind', 'funding_uncertain']]
        missing = ~np.isfinite(execution['net_return'])
        if missing.any():
            item = top.loc[missing, ['ts', 'ticker']].iloc[0]
            raise ValueError(f"{name}: selected {item['ticker']} at {item['ts']} has an incomplete price/funding path")
        fills.append(top.join(execution).assign(model=name, selection_score=top[name]))
    return pd.concat(fills, ignore_index=True)


def paired_returns(trades, samples):
    means = trades.pivot_table(index='entry_at', columns='model', values='net_return', aggfunc='mean')
    delta = means.subtract(means['v2_relative_surge'], axis=0)
    rng = np.random.default_rng(0)
    # Partition observations into seven-day calendar blocks instead of treating adjacent fills as independent.
    by_week = delta.groupby((delta.index - delta.index.min()).days // 7)
    sums, sizes = by_week.sum().to_numpy(), by_week.size().to_numpy()
    bounds = np.full((2, len(delta.columns)), np.nan)
    if len(sizes) >= 2:
        draws = rng.integers(0, len(sizes), size=(samples, len(sizes)))
        bounds = np.quantile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None], [.025, .975], axis=0)
    return pd.DataFrame({'model': delta.columns, 'mean_difference': delta.mean().to_numpy(),
                         'low_95': bounds[0], 'high_95': bounds[1], 'calendar_blocks': len(sizes)})


def portfolio(trades, histories, cfg):
    snapshots = []
    slip, fee = cfg.slippage_bps / 10000, cfg.fee_bps / 10000
    for name, positions in trades.groupby('model', sort=False):
        cohorts = list(positions.groupby('entry_at', sort=True))
        equity = 1.0
        snapshots.append({'model': name, 'time': cohorts[0][0], 'equity': equity})
        for n, (entry, group) in enumerate(cohorts):
            end = cohorts[n + 1][0] if n + 1 < len(cohorts) else group['expiry_at'].max()
            times = pd.date_range(entry + HOUR, end, freq='h')
            paths = []
            for row in group.itertuples():
                history = histories[row.ticker]
                open_times = times[times < row.exit_observed_at]
                marks = history.bars['close'].reindex(open_times - HOUR).to_numpy()
                # Estimate the cost to close at the last observed hourly price.
                returns = marks * (1 - slip) / row.entry_price * (1 - fee) - 1 - fee
                funding = history.funding.loc[(history.funding.index > entry) &
                                              (history.funding.index < row.exit_observed_at)]
                cashflows = (funding['rate'] * funding['mark']).to_numpy()
                offsets = funding.index.searchsorted(open_times, side='left')
                returns -= prefix_sum(cashflows)[offsets] / row.entry_price
                paths.append(np.r_[returns, np.full(len(times) - len(open_times), row.net_return)])
            values = equity * (1 + np.mean(paths, axis=0))
            equity = values[-1]
            snapshots.extend({'model': name, 'time': time, 'equity': value} for time, value in zip(times, values))
    return pd.DataFrame(snapshots)


def summarize(trades, equity):
    data = pd.concat([trades, trades.assign(regime='all')])
    data = data.assign(win=data['net_return'].gt(0), stopped=data['stop_kind'].ne('expiry'),
                       holding_hours=(data['exit_observed_at'] - data['entry_at']) / HOUR)
    grouped = data.groupby(['model', 'regime'])
    metrics = ['net_return', 'win', 'stopped', 'fees', 'funding_cost', 'slippage_cost', 'holding_hours']
    summary = grouped[metrics].mean().rename(
        columns={'net_return': 'mean_net', 'win': 'win_rate', 'stopped': 'stop_rate'})
    summary['trades'] = grouped.size()
    summary['median_net'] = grouped['net_return'].median()
    for name, path in equity.groupby('model'):
        values = path['equity']
        summary.loc[(name, 'all'), 'portfolio_return'] = values.iat[-1] - 1
        summary.loc[(name, 'all'), 'hourly_max_drawdown'] = (values / values.cummax() - 1).min()
    return summary.reset_index()


def run(cfg):
    start = cfg.eval_start - pd.Timedelta(days=cfg.train_days + 10)
    end = cfg.eval_end + (max(cf.H, cfg.hold_hours) + cfg.delay_hours + 2) * HOUR
    hashes = {}
    code_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (Path(__file__), Path(cf.__file__), Path(cf.pm.__file__))}
    histories = read_history(cfg.history, start, end, hashes, cfg.symbols)
    # The cohort grid is on delayed entries at UTC midnight. Subtract close and execution delay for signal clocks.
    offset = (cfg.delay_hours + 1) * HOUR
    # Anchor at a UTC midnight so rerunning a subset never moves its observation clock.
    epoch = pd.Timestamp('1970-01-01 09:00') - offset
    step = cfg.cohort_hours * HOUR
    first = epoch + (-((epoch - cfg.eval_start) // step)) * step
    expected = pd.date_range(first, cfg.eval_end, freq=step, inclusive='left')
    if expected.empty:
        raise ValueError('Evaluation range contains no cohort clock')
    clocks = pd.date_range(cfg.eval_start - pd.Timedelta(days=cfg.train_days), cfg.eval_end,
                           freq='h', inclusive='left').union(expected)
    candidates = make_candidates(histories, clocks, cfg.universe_size, cfg.min_universe, cfg.regime_threshold_pct)
    available = expected.intersection(candidates['ts'])
    missing = expected.difference(available)
    if (len(missing) and not cfg.allow_partial_calendar) or available.empty:
        raise ValueError(f'Missing {len(missing)}/{len(expected)} evaluation clocks. First missing: {list(missing[:5])}')
    print(f'{len(histories)} symbols, {len(candidates):,} candidate rows, {len(available)}/{len(expected)} clocks',
          flush=True)
    rows = add_outcomes(histories, candidates, cfg)
    with threadpool_limits(limits=cfg.threads):
        scores, folds = walk_forward(rows, available, cfg)
    scores.to_csv(cfg.out / 'oos_scores.csv', index=False)
    folds.to_csv(cfg.out / 'fold_audit.csv', index=False)
    trades = select_trades(scores, rows, cfg.top_k)
    equity = portfolio(trades, histories, cfg)
    summary = summarize(trades, equity)
    for name, frame in (('trades', trades), ('equity_hourly', equity), ('summary_by_regime', summary),
                        ('paired_comparisons', paired_returns(trades, cfg.bootstrap_samples))):
        frame.to_csv(cfg.out / f'{name}.csv', index=False)
    audit = dict(settings=vars(cfg), inputs_sha256=hashes, features={'legacy': cf.BASE_FEATURES, 'v2': cf.FEATURES},
                 code_sha256=code_hashes,
                 versions=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                               sklearn=sklearn.__version__), expected_clocks=len(expected), evaluated_clocks=len(available),
                 missing_clocks=list(missing), rows=len(candidates), trades_per_model=len(available) * cfg.top_k)
    (cfg.out / 'run_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    table = ['| 점수 | 건수 | 순승률 | 평균 순수익 | 포트폴리오 수익 | 시간별 MDD |',
             '|---|---:|---:|---:|---:|---:|']
    for row in summary.loc[summary['regime'].eq('all')].itertuples():
        table.append(f'| {row.model} | {row.trades} | {row.win_rate:.2%} | {row.mean_net:.3%} | '
                     f'{row.portfolio_return:.2%} | {row.hourly_max_drawdown:.2%} |')
    notes = (
        '합성 자료로 실행 경로를 검증한 결과입니다.' if cfg.synthetic_data else '로컬 시장 자료로 실행한 결과입니다.',
        f'평가 시각 {len(available)}/{len(expected)}개. 보유 {cfg.hold_hours}시간, 진입 지연 {cfg.delay_hours}시간, '
        f'손절 {cfg.stop_pct:g}%, 편도 수수료 {cfg.fee_bps:g}bp, 편도 슬리피지 {cfg.slippage_bps:g}bp.',
        '워크포워드 1배 동일 비중 비교입니다. 장세는 신호 시점 BTC 직전 24시간 수익률로 구분합니다.',
        '입력은 로컬 계약 1시간봉과 정산 펀딩입니다. 과거 상장폐지 종목의 포함 여부는 입력 재고에 의존합니다.',
        '시간봉 안에서 손절과 펀딩의 순서를 확인할 수 없는 경우 비용만 반영합니다. 펀딩 파일의 정산 간격만으로 '
        '모든 원본 이벤트의 완전성을 입증할 수 없습니다.',
    )
    (cfg.out / 'report.md').write_text('\n\n'.join(('# chart_forecast 롱 점수 비교', *notes, '\n'.join(table))) + '\n',
                                       encoding='utf-8')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, default=ROOT / 'history_binance')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--eval-start', required=True, type=kst_time, help='First allowed signal hour, KST if naive')
    parser.add_argument('--eval-end', required=True, type=kst_time, help='Exclusive last signal hour, KST if naive')
    parser.add_argument('--symbols', help='Comma-separated history tickers, including BTC')
    for name, default in (
        ('hold-hours', 24), ('delay-hours', 1), ('cohort-hours', 24), ('fold-days', 30), ('train-days', 365),
        ('embargo-hours', 1), ('top-k', 5), ('universe-size', 100), ('min-universe', 90),
        ('train-stride', 3), ('min-train-days', 30), ('min-train-rows', 5000), ('iterations', 140),
        ('legacy-iterations', 200), ('min-leaf', 400), ('threads', 4), ('bootstrap-samples', 2000),
    ):
        parser.add_argument(f'--{name}', type=int, default=default)
    for name, default in (('stop-pct', 20.), ('fee-bps', 4.), ('slippage-bps', 3.),
                          ('regime-threshold-pct', 1.), ('max-funding-gap-hours', 9.)):
        parser.add_argument(f'--{name}', type=float, default=default)
    parser.add_argument('--allow-partial-calendar', action='store_true')
    parser.add_argument('--synthetic-data', action='store_true', help='Mark synthetic input in the report')
    cfg = parser.parse_args(argv)
    if cfg.symbols:
        cfg.symbols = sorted({ticker.strip().upper() for ticker in cfg.symbols.split(',') if ticker.strip()})
    cfg.out = cfg.out.resolve()
    cfg.history = cfg.history.resolve()
    if cfg.out.is_relative_to(ROOT) or cfg.out.is_relative_to(cfg.history):
        parser.error('--out must be outside the trading repository and the input history folder')
    ints = [value for value in vars(cfg).values() if type(value) is int]
    floats = [value for value in vars(cfg).values() if type(value) is float]
    if (min(ints) < 1 or not all(np.isfinite(floats)) or min(floats) < 0 or cfg.eval_start >= cfg.eval_end
            or cfg.stop_pct >= 100 or cfg.cohort_hours < cfg.hold_hours or cfg.top_k > cfg.min_universe
            or cfg.min_universe > cfg.universe_size or not 0 < cfg.max_funding_gap_hours
            or max(cfg.fee_bps, cfg.slippage_bps) >= 10000
            or any(stamp != stamp.floor('h') for stamp in (cfg.eval_start, cfg.eval_end))):
        parser.error('Invalid date, window, sample, execution or coverage parameters')
    return cfg


def main():
    cfg = parse_args()
    cfg.out.mkdir(parents=True, exist_ok=False)
    try:
        run(cfg)
    except (OSError, KeyError, ValueError) as exc:
        (cfg.out / 'failure.json').write_text(json.dumps({'error': str(exc)}, ensure_ascii=False), encoding='utf-8')
        raise SystemExit(str(exc)) from exc


if __name__ == '__main__':
    main()
