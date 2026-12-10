"""Walk-forward replay of the chart forecast's Binance paper short signals."""

import argparse
import json
import pickle
from dataclasses import asdict, dataclass, replace
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import chart_forecast as cf


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / 'results' / 'chart_forecast_entry'
HISTORY = Path(cf.pm.BINANCE_HISTORY_DIR)
BOUNDARIES = pd.to_datetime([
    '2026-04-13', '2026-05-13', '2026-06-12', '2026-07-12',
    '2026-08-11', '2026-09-10', '2026-10-10', '2026-12-09',
])
DEVELOPMENT_FOLDS = 3
LAST_SIGNAL_BAR = pd.Timestamp('2026-12-08 16:00')
FEE_PCT = 0.15
MAX_PER_HOUR = 3
LEGACY_P = 0.48
STOP = 20
HOLDS = (12, 24)
CONTEXT = ['btc24', 'btc72', 'market24', 'market72', 'market_breadth', 'ret6', 'ret24', 'ret72',
           'ret6_xs', 'ret24_xs', 'ret72_xs', 'realized_vol24', 'realized_vol72', 'rv24_rk',
           'range24', 'log_value24', 'value_ratio', 'fr_last', 'fr_mean3', 'fr_last_xs', 'tb24',
           'tb24_xs', 'tb_0', 'tr_r']


def _bar_outcomes(bars, signal_times, hold=24, stop=STOP):
    """Short next open, stop on the first crossing (pay gaps) or exit at the horizon close."""
    idx = bars.index.get_indexer(signal_times) + 1
    has_path = (idx > 0) & (idx + hold <= len(bars))
    result = np.full((len(idx), 5), np.nan)
    if not has_path.any():
        return result
    starts = idx[has_path]
    opens = bars['open'].to_numpy()
    closes = bars['close'].to_numpy()
    highs = sliding_window_view(bars['high'].to_numpy(), hold)[starts]
    entry = opens[starts]
    terminal = closes[starts + hold - 1]
    valid = np.isfinite(highs).all(axis=1) & (highs > 0).all(axis=1) & (entry > 0) & (terminal > 0)
    ceiling = entry * (1 + stop / 100)
    hits = highs >= ceiling[:, None]
    stopped = hits.any(axis=1)
    hours = np.where(stopped, hits.argmax(axis=1) + 1, hold)
    price = np.where(stopped, np.maximum(opens[starts + hours - 1], ceiling), terminal)
    values = np.column_stack((100 * (1 - price / entry), hours, stopped, 100 * (1 - terminal / entry),
                              100 * (highs.max(axis=1) / entry - 1)))
    result[has_path] = np.where(valid[:, None], values, np.nan)
    return result


def add_outcomes(rows, history=HISTORY, holds=HOLDS, *, allow_missing_history=False):
    """Check paths on an hourly index; a missing candle invalidates an outcome."""
    rows = rows.reset_index(drop=True).copy()
    timestamps = pd.DatetimeIndex(rows['ts'])
    grouping = rows.groupby('ticker', sort=False).indices
    columns = ['gross', 'exit_hour', 'stopped', 'hold_only', 'mae']
    outcomes = {h: np.full((len(rows), len(columns)), np.nan, dtype='float32') for h in holds}
    for ticker, positions in grouping.items():
        try:
            bars = pd.read_csv(
                history / f'binance_{ticker}_1h.csv', parse_dates=['ts_kst'],
                usecols=['ts_kst', 'open', 'high', 'close'],
            ).drop_duplicates('ts_kst', keep='last').set_index('ts_kst').sort_index()
        except FileNotFoundError:
            if not allow_missing_history:
                raise
            continue
        ts = timestamps[positions]
        bars = bars.loc[ts.min():ts.max() + max(holds) * cf.HOUR].asfreq('h')
        for h, output in outcomes.items():
            output[positions] = _bar_outcomes(bars, ts, h)
    for h, output in outcomes.items():
        for i, col in enumerate(columns):
            rows[f'{col}{h}'] = output[:, i]
    return rows


def _write_pickle(frame, path):
    temp = path.with_suffix('.tmp')
    frame.to_pickle(temp)
    temp.replace(path)


def _cache_file(cache, name):
    path = cache / name
    location = path.with_suffix('.location')
    if location.is_file():
        path = Path(location.read_text(encoding='utf-8').strip())
        if not path.is_absolute() or path.name != name:
            raise ValueError(f'{location.name} must name an absolute {name} path')
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def build(cache):
    path = _cache_file(cache, 'features.pkl')
    if path.exists():
        return pd.read_pickle(path)
    print('Building chronological features', flush=True)
    data_end = LAST_SIGNAL_BAR + cf.H * cf.HOUR
    dense_days = (data_end - BOUNDARIES[0]).days + 1
    data = cf.build_dataset(context=True, dense_days=dense_days, data_end=data_end)
    data = data.loc[data['ts'] <= LAST_SIGNAL_BAR].reset_index(drop=True)
    _write_pickle(data, path)
    print(f'Dataset {len(data):,} rows from {data.ts.min()} to {data.ts.max()}', flush=True)
    return data


def score_fold(x, fold):
    start, end = BOUNDARIES[fold:fold + 2]
    ts = x['ts']
    full = cf._sample_hours(ts.dt.hour, ts.dt.dayofyear) & ts.lt(start - cf.H * cf.HOUR)
    recent = full & ts.ge(start - pd.Timedelta(days=cf.FIT_DAYS))
    test = x.loc[ts.ge(start) & ts.lt(end)]
    out = test[['ts', 'ticker', 'y', 'fh', 'rel', *CONTEXT]].copy()
    print(f'Fold {fold} {start:%Y-%m-%d} to {end:%Y-%m-%d}, test {len(test):,}', flush=True)
    frozen = ROOT / 'results'
    final_fold = fold == len(BOUNDARIES) - 2
    base_path = frozen / 'cf_predictions_final_base.pkl'
    recent_path = frozen / 'cf_predictions_final_recent.pkl'
    if final_fold and base_path.exists() and recent_path.exists():
        original = pd.read_pickle(base_path).set_index(['ts', 'ticker'])
        improved = pd.read_pickle(recent_path).set_index(['ts', 'ticker'])
        idx = pd.MultiIndex.from_frame(test[['ts', 'ticker']])
        assert len(idx) == len(original) == len(improved)
        base = original.loc[idx, ['p0', 'p1', 'p2', 'p3']].to_numpy()
        current = improved.loc[idx, ['p0', 'p1', 'p2', 'p3']].to_numpy()
    else:
        print(f'  training baseline on {full.sum():,}', flush=True)
        legacy = cf.pm._new_model().fit(x.loc[full, cf.BASE_FEATURES], x.loc[full, 'y'])
        base = legacy.predict_proba(test[cf.BASE_FEATURES])
        print(f'  training current on {recent.sum():,}', flush=True)
        model = cf._new_model().fit(x.loc[recent, cf.FEATURES], x.loc[recent, 'y'])
        current = model.predict_proba(test[cf.FEATURES])
    balanced = cf._balance_class_priors(current, out['ts'])
    return out.assign(base=base[:, 0], current=balanced[:, 0], raw=current[:, 0],
                      base_surge=base[:, 3], surge=balanced[:, 3], fold=fold)


def prepare(cache, folds):
    paths = [(fold, _cache_file(cache, f'fold{fold}.pkl')) for fold in folds]
    if all(path.exists() for _, path in paths):
        return
    data = build(cache)
    for fold, path in paths:
        if not path.exists():
            _write_pickle(add_outcomes(score_fold(data, fold)), path)
            print(f'Saved {path}', flush=True)


def prepare_volatility(cache, folds):
    paths = [(fold, cache / f'volatility{fold}.pkl') for fold in folds]
    if all(path.exists() for _, path in paths):
        return
    data = build(cache)
    ts = data['ts']
    sample = cf._sample_hours(ts.dt.hour, ts.dt.dayofyear)
    features = cf.BASE_FEATURES + cf.VOLATILITY_FEATS
    window = pd.Timedelta(days=cf.FIT_DAYS)
    fixture = ROOT / 'results' / 'cf_predictions_final_vol-recent.pkl'
    for fold, path in paths:
        if path.exists():
            continue
        start, stop = BOUNDARIES[fold:fold + 2]
        te = data.loc[ts.ge(start) & ts.lt(stop)]
        keys = te[['ts', 'ticker']]
        if fold == len(BOUNDARIES) - 2 and fixture.exists():
            old = pd.read_pickle(fixture).set_index(['ts', 'ticker'])
            p = old.loc[pd.MultiIndex.from_frame(keys), ['p0', 'p1', 'p2', 'p3']].to_numpy()
        else:
            tr = sample & ts.ge(start - window) & ts.lt(start - cf.H * cf.HOUR)
            print(f'Volatility fold {fold} training on {tr.sum():,}', flush=True)
            model = cf._new_model().fit(data.loc[tr, features], data.loc[tr, 'y'])
            p = model.predict_proba(te[features])
        adjusted = cf._balance_class_priors(p, te['ts'])
        _write_pickle(keys.assign(vol_raw=p[:, 0], vol_balanced=adjusted[:, 0]), path)
        print(f'Volatility fold {fold} saved {len(te):,}', flush=True)


def _new_payoff_model():
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=500,
                                          learning_rate=.05, l2_regularization=5,
                                          early_stopping=False, random_state=0)


def _payoff_training(cache, data=None):
    path = _cache_file(cache, 'payoff_training.pkl')
    if path.exists():
        return pd.read_pickle(path)
    data = build(cache) if data is None else data
    ts = data['ts']
    window = pd.Timedelta(days=cf.FIT_DAYS)
    usable = cf._sample_hours(ts.dt.hour, ts.dt.dayofyear) & ts.ge(BOUNDARIES[0] - window)
    train = add_outcomes(data.loc[usable, ['ts', 'ticker', *CONTEXT]], holds=(24,))
    train = train.loc[train['gross24'].notna(), ['ts', *CONTEXT, 'gross24']]
    _write_pickle(train, path)
    return train


def _fit_payoff(data):
    return _new_payoff_model().fit(data[CONTEXT], data['gross24'].clip(-25, 35) - FEE_PCT)


def prepare_payoff(cache, folds):
    """Fit a separate short score to executable P&L with the 20% stop."""
    paths = [(fold, cache / f'payoff{fold}.pkl') for fold in folds]
    if all(path.exists() for _, path in paths):
        return
    data = build(cache)
    train = _payoff_training(cache, data)
    window = pd.Timedelta(days=cf.FIT_DAYS)
    ts = train['ts']
    for fold, path in paths:
        if path.exists():
            continue
        start, stop = BOUNDARIES[fold:fold + 2]
        tr = train.loc[ts.ge(start - window) & ts.lt(start - cf.H * cf.HOUR)]
        te = data.loc[data['ts'].ge(start) & data['ts'].lt(stop)]
        model = _fit_payoff(tr)
        _write_pickle(te[['ts', 'ticker']].assign(payoff=model.predict(te[CONTEXT])), path)
        print(f'Payoff fold {fold} trained {len(tr):,}, saved {len(te):,}', flush=True)


def prepare_stop_risk(cache, folds):
    """Estimate the chance of hitting the stop and payoff conditional on avoiding it."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    if all((cache / f'stop_risk{fold}.pkl').exists() for fold in folds):
        return
    data = build(cache)
    train = _payoff_training(cache, data)
    ts = train['ts']
    window = pd.Timedelta(days=cf.FIT_DAYS)
    settings = dict(max_iter=85, max_leaf_nodes=15, min_samples_leaf=500, learning_rate=.05,
                    l2_regularization=5, early_stopping=False, random_state=0)
    for fold in folds:
        path = cache / f'stop_risk{fold}.pkl'
        if path.exists():
            continue
        start, stop = BOUNDARIES[fold:fold + 2]
        tr = train.loc[ts.ge(start - window) & ts.lt(start - cf.H * cf.HOUR)]
        te = data.loc[data['ts'].ge(start) & data['ts'].lt(stop)]
        # A valid bar's high includes its close, so closing down 20% or worse
        # on a short trade necessarily crossed the 20% stop.
        stopped = tr['gross24'].le(-STOP + 1e-6)
        cls = HistGradientBoostingClassifier(**settings).fit(tr[CONTEXT], stopped)
        reg = HistGradientBoostingRegressor(**settings).fit(
            tr.loc[~stopped, CONTEXT], tr.loc[~stopped, 'gross24'].clip(-25, 35))
        risk = cls.predict_proba(te[CONTEXT])[:, 1]
        conditional = reg.predict(te[CONTEXT])
        loss = tr.loc[stopped, 'gross24'].clip(-25, 35).mean()
        expected = (1 - risk) * conditional + risk * loss - FEE_PCT
        _write_pickle(te[['ts', 'ticker']].assign(stop_risk=risk, risk_payoff=expected), path)
        print(f'Stop risk fold {fold} trained {len(tr):,}, saved {len(te):,}', flush=True)


def fit_payoff_candidate(cache):
    """Save a research-only payoff filter based on the latest matured training paths."""
    train = _payoff_training(cache)
    end = LAST_SIGNAL_BAR.floor('D') + pd.Timedelta(days=1)
    train = train.loc[train['ts'].ge(end - pd.Timedelta(days=cf.FIT_DAYS))]
    model = _fit_payoff(train)
    result = {'model': model, 'features': CONTEXT, 'hold_h': 24, 'stop_pct': STOP,
              'legacy_p': LEGACY_P, 'payoff_min': 0, 'replay_cost_pct': FEE_PCT,
              'trained_through': train['ts'].max().isoformat()}
    pkl = cache / 'payoff_candidate.pkl'
    lite = cache / 'payoff_candidate_lite.json'
    cf.pm.export_lite(result, str(lite))
    with lite.open(encoding='utf-8') as fp:
        light = cf.pm._LiteModel(json.load(fp))
    sample = train[CONTEXT].sample(min(2000, len(train)), random_state=0)
    np.testing.assert_allclose(model.predict(sample), light.predict(sample), rtol=0, atol=1e-6)
    with pkl.open('wb') as fp:
        pickle.dump(result, fp)
    print(f'Paper payoff filter saved {pkl} and {lite} ({len(train):,} matured training rows)', flush=True)


def replay(x, score, cutoff, *, hold=24, stop_cooldown=0, confirm=False, cost=FEE_PCT, allow=None):
    """Reproduce new-signal detection, cap-before-checks and stop/hold mechanics."""
    path_columns = [f'{name}{hold}' for name in ('gross', 'exit_hour', 'stopped', 'hold_only', 'mae')]
    columns = ['ts', 'ticker', 'y', 'fh', 'rel', *path_columns]
    active = score >= cutoff
    selected = x.loc[active, columns].assign(
        score=score.loc[active].to_numpy(), allow=True if allow is None else allow.loc[active].to_numpy())
    selected = selected.sort_values(['ts', 'score', 'ticker'], ascending=[True, False, True], kind='stable')
    all_times = set(pd.DatetimeIndex(x['ts'].unique()))
    held_until, fills = {}, []
    previous, previous_new, previous_ts = set(), set(), None
    counts = dict(signals=len(selected), new=0, filtered=0, capped=0, held=0, unavailable=0)
    for ts, group in groupby(selected.itertuples(index=False, name=None), key=lambda row: row[0]):
        rows = list(group)
        current = {row[1] for row in rows}
        prior_hour = ts - cf.HOUR
        adjacent = previous_ts == prior_hour
        just_crossed = current.difference(previous if adjacent else ()) if prior_hour in all_times else set()
        eligible = (current & previous_new if adjacent else set()) if confirm else just_crossed
        new = [row for row in rows if row[1] in eligible]
        allowed = [row for row in new if row[-1]]
        counts['new'] += len(new)
        counts['filtered'] += len(new) - len(allowed)
        counts['capped'] += max(0, len(allowed) - MAX_PER_HOUR)
        for _, ticker, y, fh, rel, gross, exit_h, stopped, ab, mae, p, _ in allowed[:MAX_PER_HOUR]:
            if held_until.get(ticker, ts) > ts:
                counts['held'] += 1
                continue
            if not np.isfinite(gross):
                counts['unavailable'] += 1
                continue
            held_until[ticker] = ts + (int(exit_h) + (stop_cooldown if stopped else 0)) * cf.HOUR
            fills.append((ts, ticker, p, y, fh, rel, gross - cost, ab - cost, bool(stopped), mae, exit_h))
        previous, previous_new, previous_ts = current, just_crossed, ts
    return pd.DataFrame(fills, columns=['ts', 'ticker', 'score', 'y', 'fh', 'rel', 'net', 'hold_only',
                                        'stopped', 'mae', 'exit_hour']), counts


def diagnose(x):
    base, legacy_counts = replay(x, x['base'], LEGACY_P)
    current, current_counts = replay(x, x['current'], cf.SHORT_SIGNAL_P)
    for label, fills, counts in [('base', base, legacy_counts), ('current', current, current_counts)]:
        print(f'{label} {counts} fills={len(fills)}')
        cutoff = LEGACY_P if label == 'base' else cf.SHORT_SIGNAL_P
        hours = x.loc[x[label].ge(cutoff)].sort_values(['ticker', 'ts'])
        contiguous = hours.groupby('ticker')['ts'].diff().eq(cf.HOUR)
        episodes = hours['y'].eq(0).groupby(contiguous).agg(['size', 'mean'])
        print(f"  all signals precision={hours['y'].eq(0).mean():.3%}")
        print(f"  precision by initial vs continuing hours: {episodes.round(4).to_dict('index')}")
        print(f"  executed precision={fills.y.eq(0).mean():.3%} abs_down={fills.fh.lt(0).mean():.3%}"
              f" mean={fills.net.mean():+.3f}% no_stop={fills.hold_only.mean():+.3f}%"
              f" rel={fills.rel.mean():+.3f}% pnl_sum={fills.net.sum():+.2f}"
              f" stop={fills.stopped.mean():.3%} adverse_p90={fills.mae.quantile(.9):.2f}%"
              f" names={fills.ticker.nunique()}")
        print(fills.groupby('stopped')[['net', 'hold_only', 'fh', 'rel']].agg(['size', 'mean']).round(3))
    joined = base.merge(current, on=['ts', 'ticker'], how='outer', suffixes=('_base', '_current'), indicator=True)
    print('Fill overlap and P&L')
    print(joined.groupby('_merge', observed=True)[['net_base', 'net_current']].agg(['count', 'mean', 'sum']).round(3))
    print('Monthly net, each side')
    joined['month'] = joined['ts'].dt.to_period('M')
    print(joined.groupby('month')[['net_base', 'net_current']].agg(['count', 'mean', 'sum']).round(3))
    print('Largest net changes by symbol')
    changes = joined.assign(delta=joined.net_current.fillna(0) - joined.net_base.fillna(0))
    by_coin = changes.groupby('ticker')['delta'].sum().sort_values()
    print(pd.concat([by_coin.head(6), by_coin.tail(6)]).round(2))
    base_stop, current_stop = base.stopped.mean(), current.stopped.mean()
    base_stop_net, base_other_net = (base.loc[base.stopped, 'net'].mean(), base.loc[~base.stopped, 'net'].mean())
    current_stop_net, current_other_net = (current.loc[current.stopped, 'net'].mean(),
                                           current.loc[~current.stopped, 'net'].mean())
    print(f"Mean difference {current.net.mean() - base.net.mean():+.3f}pp,"
          f" stop frequency {(current_stop - base_stop) * (base_stop_net - base_other_net):+.3f}pp,"
          f" stop fills {current_stop * (current_stop_net - base_stop_net):+.3f}pp,"
          f" other fills {(1-current_stop) * (current_other_net - base_other_net):+.3f}pp")


@dataclass(frozen=True)
class Rule:
    name: str
    family: str
    score: str
    cutoff: float | None = None
    quantile: float = .99
    gate: str = ''
    hold: int = 24
    stop_cooldown: int = 0
    confirm: bool = False


BASELINE = Rule('legacy-fixed', 'reference', 'base', LEGACY_P)
CURRENT = Rule('current-fixed', 'reference', 'current', cf.SHORT_SIGNAL_P)
CANDIDATES = [
    Rule('legacy-looser', 'filter', 'base', .45),
    Rule('legacy-tighter', 'filter', 'base', .50),
    Rule('legacy-upper', 'filter', 'base', .52),
    Rule('current-tighter', 'filter', 'current', .55),
    Rule('legacy-risk', 'filter', 'base', LEGACY_P, gate='squeeze'),
    Rule('legacy-extreme-pump', 'filter', 'base', LEGACY_P, gate='extreme_pump'),
    Rule('legacy-market', 'filter', 'base', LEGACY_P, gate='market'),
    Rule('legacy-funding', 'filter', 'base', LEGACY_P, gate='funding'),
    Rule('legacy-surge', 'filter', 'base', LEGACY_P, gate='surge'),
    Rule('current-risk', 'filter', 'current', cf.SHORT_SIGNAL_P, gate='squeeze'),
    Rule('current-extreme-pump', 'filter', 'current', cf.SHORT_SIGNAL_P, gate='extreme_pump'),
    Rule('current-market', 'filter', 'current', cf.SHORT_SIGNAL_P, gate='market'),
    Rule('current-funding', 'filter', 'current', cf.SHORT_SIGNAL_P, gate='funding'),
    Rule('current-surge', 'filter', 'current', cf.SHORT_SIGNAL_P, gate='surge'),
    Rule('legacy-stop-cooldown', 'timing', 'base', LEGACY_P, stop_cooldown=12),
    Rule('current-stop-cooldown', 'timing', 'current', cf.SHORT_SIGNAL_P, stop_cooldown=12),
    Rule('legacy-confirm', 'timing', 'base', LEGACY_P, confirm=True),
    Rule('current-confirm', 'timing', 'current', cf.SHORT_SIGNAL_P, confirm=True),
    Rule('current-pump-confirm', 'timing', 'current', cf.SHORT_SIGNAL_P, gate='extreme_pump', confirm=True),
    Rule('legacy-12h', 'timing', 'base', LEGACY_P, hold=12),
    Rule('current-12h', 'timing', 'current', cf.SHORT_SIGNAL_P, hold=12),
    Rule('raw-current', 'ensemble', 'raw'),
    Rule('legacy-weighted', 'ensemble', 'legacy_weighted'),
    Rule('blend', 'ensemble', 'blend'),
    Rule('blend-looser', 'ensemble', 'blend', quantile=.985),
    Rule('joint-confidence', 'ensemble', 'joint'),
    Rule('blend-surge-adjusted', 'ensemble', 'blend_surge'),
    Rule('funding-tilted', 'ensemble', 'funding_tilt'),
    Rule('blend-risk', 'ensemble', 'blend', gate='squeeze'),
    Rule('payoff', 'payoff', 'payoff'),
    Rule('payoff-looser', 'payoff', 'payoff', quantile=.98),
    Rule('payoff-with-confidence', 'payoff', 'payoff_confident'),
    Rule('legacy-payoff', 'payoff', 'base', LEGACY_P, gate='payoff'),
    Rule('current-payoff', 'payoff', 'current', cf.SHORT_SIGNAL_P, gate='payoff'),
    Rule('legacy-stop-risk', 'payoff', 'base', LEGACY_P, gate='stop_risk'),
    Rule('current-stop-risk', 'payoff', 'current', cf.SHORT_SIGNAL_P, gate='stop_risk'),
    Rule('stop-adjusted-payoff', 'payoff', 'risk_payoff'),
    Rule('stop-adjusted-confidence', 'payoff', 'risk_payoff_confident'),
]


def _read_fold(cache, fold, *, with_volatility=False):
    x = pd.read_pickle(_cache_file(cache, f'fold{fold}.pkl'))
    base, current = x['base'], x['current']
    x['blend'] = (base + current) / 2
    x['legacy_weighted'] = .75 * base + .25 * current
    x['joint'] = np.minimum(base / LEGACY_P, current / cf.SHORT_SIGNAL_P)
    x['blend_surge'] = x['blend'] - .35 * (x['base_surge'] + x['surge']) / 2
    x['funding_tilt'] = x['legacy_weighted'] - .10 * np.tanh(x['fr_last'].fillna(0) / .20)
    payoff = pd.read_pickle(cache / f'payoff{fold}.pkl')
    x = x.merge(payoff, on=['ts', 'ticker'], validate='one_to_one')
    risk = pd.read_pickle(cache / f'stop_risk{fold}.pkl')
    x = x.merge(risk, on=['ts', 'ticker'], validate='one_to_one')
    confident = x['base'].ge(.30) | x['current'].ge(.30)
    x['payoff_confident'] = x['payoff'].where(confident)
    x['risk_payoff_confident'] = x['risk_payoff'].where(confident)
    if not len(x) == len(payoff) == len(risk):
        raise ValueError(f'Payoff/forecast alignment: fold {fold}')
    if with_volatility:
        vol = pd.read_pickle(cache / f'volatility{fold}.pkl')
        x = x.merge(vol, on=['ts', 'ticker'], validate='one_to_one')
        if len(x) != len(vol):
            raise ValueError(f'Volatility/forecast alignment: fold {fold}')
        x['vol_blend'] = (x['vol_raw'] + x['base']) / 2
    return x


def _gate(x, name):
    if name == 'squeeze':
        return x['ret6'].le(10) & x['fr_last'].ge(-.15)
    if name == 'extreme_pump':
        return x['ret6'].le(30) | x['realized_vol24'].le(6)
    if name == 'market':
        return x['btc24'].le(2.5) & x['market24'].le(2)
    if name == 'funding':
        return x['fr_last'].ge(-.15)
    if name == 'surge':
        return x['surge'].le(.25)
    if name == 'payoff':
        return x['payoff'].gt(0)
    if name == 'stop_risk':
        return x['stop_risk'].le(.35)
    return None


def _run_rule(x, rule):
    return replay(x, x[rule.score], rule.cutoff, hold=rule.hold, stop_cooldown=rule.stop_cooldown,
                  confirm=rule.confirm, allow=_gate(x, rule.gate))[0]


def _metrics(fills):
    return dict(n=len(fills), avg=fills['net'].mean(), total=fills['net'].sum(),
                stopped=fills['stopped'].mean(), win=fills['net'].gt(0).mean())


def _calibrate(rule, folds):
    if rule.cutoff is not None:
        return rule
    scores = pd.concat([x[rule.score] for x in folds], ignore_index=True)
    finite = scores.dropna()
    target = min(len(finite), max(1, round(len(scores) * (1 - rule.quantile))))
    threshold = finite.nlargest(target).min()
    return replace(rule, cutoff=float(threshold))


def develop(cache):
    folds = [_read_fold(cache, i) for i in range(DEVELOPMENT_FOLDS)]
    baseline = [_metrics(_run_rule(x, BASELINE)) for x in folds]
    count = sum(m['n'] for m in baseline)
    total = sum(m['total'] for m in baseline)
    print(f'Development reference: n={count}, mean={total / count:+.3f}%, '
          f'fold means={[float(round(m["avg"], 3)) for m in baseline]}', flush=True)
    rank = []
    for rule in [CURRENT, *CANDIDATES]:
        rule = _calibrate(rule, folds)
        results = [_metrics(_run_rule(x, rule)) for x in folds]
        n = sum(m['n'] for m in results)
        pnl = sum(m['total'] for m in results)
        wins = sum(m['avg'] > ref['avg'] for m, ref in zip(results, baseline))
        mean = pnl / n if n else np.nan
        adequate = n >= .65 * count
        rank.append((rule, adequate, wins, pnl - total, mean))
        print(f"{rule.name:24} cutoff={rule.cutoff:.5f} n={n:4} avg={mean:+.3f}pp "
              f"sum_diff={pnl-total:+.2f} wins={wins}/{len(folds)} "
              f"folds={[float(round(m['avg'], 3)) for m in results]}", flush=True)
    chosen = []
    for family in ('filter', 'timing', 'ensemble', 'payoff'):
        rows = [row for row in rank if row[0].family == family]
        rows.sort(key=lambda row: row[1:], reverse=True)
        chosen.append(rows[0][0])
    for rule, _, _, gain, mean in rank:
        if rule.family != 'reference' and gain > 0 and mean > total / count and rule not in chosen:
            chosen.append(rule)
    target = cache / 'selection.json'
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps([asdict(rule) for rule in chosen], ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(target)
    print('Locked for validation:', [rule.name for rule in chosen], flush=True)


def _block_intervals(base, candidate, dates, *, n_resamples=2000, block=7):
    """Resample adjacent calendar days together, retaining zero-trade days."""
    groups = []
    for fills in (base, candidate):
        by_day = fills.groupby(fills['ts'].dt.normalize())['net'].agg(['sum', 'count'])
        groups.append(by_day.reindex(dates, fill_value=0).to_numpy())
    rng = np.random.default_rng(0)
    starts = rng.integers(len(dates), size=(n_resamples, int(np.ceil(len(dates) / block))))
    indices = ((starts[:, :, None] + np.arange(block)) % len(dates)).reshape(n_resamples, -1)[:, :len(dates)]
    old, new = [series[indices].sum(axis=1) for series in groups]
    valid = (new[:, 1] > 0) & (old[:, 1] > 0)
    interval = (np.percentile(new[valid, 0] / new[valid, 1] - old[valid, 0] / old[valid, 1], [2.5, 97.5])
                if valid.any() else np.full(2, np.nan))
    daily = np.percentile((new[:, 0] - old[:, 0]) / len(dates), [2.5, 97.5])
    return interval, daily


def add_funding(fills, history=HISTORY):
    """Add settlement cash flows to shorts, with entry/stop-bar boundary uncertainty excluded."""
    keys = ['ticker', 'ts', 'exit_hour', 'stopped']
    orders = fills[keys].drop_duplicates().reset_index(drop=True)
    pnl = np.full(len(orders), np.nan)
    for ticker, ix in orders.groupby('ticker', sort=False).indices.items():
        path = history / f'binance_{ticker}_funding.csv'
        if not path.exists():
            continue
        group = orders.iloc[ix]
        frame = pd.read_csv(path, parse_dates=['ts_kst'],
                            usecols=['ts_kst', 'funding_rate', 'mark_price']).dropna()
        rates = frame.drop_duplicates('ts_kst', keep='last').set_index('ts_kst').sort_index()
        if rates.empty:
            continue
        bars = pd.read_csv(history / f'binance_{ticker}_1h.csv', parse_dates=['ts_kst'],
                           usecols=['ts_kst', 'open']).drop_duplicates('ts_kst', keep='last').set_index('ts_kst')
        opened = pd.DatetimeIndex(group['ts'] + cf.HOUR)
        duration = group['exit_hour'].astype(int) + group['stopped'].eq(False).astype(int)
        end = pd.DatetimeIndex(group['ts'] + pd.to_timedelta(duration, unit='h'))
        entry = bars['open'].reindex(opened).to_numpy()
        cumulative = np.r_[0, (rates['funding_rate'] * rates['mark_price']).cumsum().to_numpy()]
        lo = rates.index.searchsorted(opened, side='right')
        hi = rates.index.searchsorted(end, side='left')
        cash = np.where(hi > lo, cumulative[hi] - cumulative[lo], 0)
        # With no settlement in the holding window the cash flow is zero.
        covered = (opened >= rates.index[0]) & (end <= rates.index[-1] + 24 * cf.HOUR)
        pnl[ix] = np.where(covered & (entry > 0), 100 * cash / entry, np.nan)
    return fills.merge(orders.assign(funding=pnl), on=keys, validate='many_to_one')


def validate(cache, *, volatility=False):
    if volatility:
        dev = [_read_fold(cache, i, with_volatility=True) for i in range(DEVELOPMENT_FOLDS)]
        variants = [_calibrate(Rule(name, 'volatility', column), dev) for name, column in
                    [('vol-raw', 'vol_raw'), ('vol-balanced', 'vol_balanced'), ('vol-legacy-blend', 'vol_blend')]]
        (cache / 'volatility_selection.json').write_text(
            json.dumps([asdict(rule) for rule in variants], indent=2), encoding='utf-8')
        print('Locked volatility cutoffs:', {rule.name: rule.cutoff for rule in variants}, flush=True)
    else:
        variants = [Rule(**obj) for obj in json.loads((cache / 'selection.json').read_text(encoding='utf-8'))]
    rules = [BASELINE, CURRENT, *variants]
    by_rule = {rule.name: [] for rule in rules}
    for fold in range(DEVELOPMENT_FOLDS, len(BOUNDARIES) - 1):
        x = _read_fold(cache, fold, with_volatility=volatility)
        start, stop = BOUNDARIES[fold:fold + 2]
        print(f'Validation {start:%Y-%m-%d} to {stop:%Y-%m-%d}', flush=True)
        for rule in rules:
            fills = _run_rule(x, rule)
            by_rule[rule.name].append(fills)
            periods = [fills]
            if (stop - start).days > 30:
                mid = start + pd.Timedelta(days=30)
                periods = [fills.loc[fills['ts'] < mid], fills.loc[fills['ts'] >= mid]]
            for part in periods:
                m = _metrics(part)
                print(f"  {rule.name:24} n={m['n']:4} mean={m['avg']:+.3f}% "
                      f"sum={m['total']:+.2f} stopped={m['stopped']:.2%} win={m['win']:.2%}", flush=True)
    dates = pd.date_range(BOUNDARIES[DEVELOPMENT_FOLDS], BOUNDARIES[-1], inclusive='left')
    baseline = pd.concat(by_rule[BASELINE.name], ignore_index=True)
    flat = add_funding(pd.concat([pd.concat(by_rule[rule.name]).assign(policy=rule.name)
                                  for rule in rules], ignore_index=True))
    stressed = flat.assign(net=flat['net'] + flat['funding'].fillna(0) - .20)
    stressed_base = stressed.loc[stressed['policy'].eq(BASELINE.name)]
    for rule in rules:
        fills = flat.loc[flat['policy'].eq(rule.name)]
        stressed_fills = stressed.loc[stressed['policy'].eq(rule.name)]
        m = _metrics(fills)
        avg_ci, total_ci = _block_intervals(baseline, fills, dates)
        stressed_avg_ci, stressed_total_ci = _block_intervals(stressed_base, stressed_fills, dates)
        suffix = 'volatility-validation' if volatility else 'validation'
        fills.to_pickle(cache / f'{rule.name}-{suffix}.pkl')
        print(f"{rule.name:24} n={m['n']:4} mean={m['avg']:+.3f}% sum={m['total']:+.2f} "
              f"stopped={m['stopped']:.2%} sum_extra_cost_0.20={m['total']-.20*m['n']:+.2f} "
              f"mean_with_funding={(fills['net'] + fills['funding'].fillna(0)).mean():+.3f}% "
              f"funding_known={fills['funding'].notna().mean():.2%} "
              f"base_diff_mean_ci={avg_ci.round(3)} sum_per_day_diff_ci={total_ci.round(3)}", flush=True)
        print(f"  funding_and_extra_cost mean={stressed_fills['net'].mean():+.3f}% "
              f"sum={stressed_fills['net'].sum():+.2f} base_diff_mean_ci={stressed_avg_ci.round(3)} "
              f"sum_per_day_diff_ci={stressed_total_ci.round(3)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', type=int, nargs='+', choices=range(len(BOUNDARIES) - 1))
    mode.add_argument('--prepare-payoff', type=int, nargs='+', choices=range(len(BOUNDARIES) - 1))
    mode.add_argument('--prepare-stop-risk', type=int, nargs='+', choices=range(len(BOUNDARIES) - 1))
    mode.add_argument('--prepare-volatility', type=int, nargs='+', choices=range(len(BOUNDARIES) - 1))
    mode.add_argument('--diagnose', action='store_true')
    mode.add_argument('--develop', action='store_true')
    mode.add_argument('--validate', action='store_true')
    mode.add_argument('--validate-volatility', action='store_true')
    mode.add_argument('--fit-payoff-candidate', action='store_true')
    mode.add_argument('--all', action='store_true')
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.diagnose:
        fold = len(BOUNDARIES) - 2
        prepare(args.cache, [fold])
        diagnose(pd.read_pickle(_cache_file(args.cache, f'fold{fold}.pkl')))
    elif args.prepare:
        prepare(args.cache, args.prepare)
    elif args.prepare_payoff:
        prepare_payoff(args.cache, args.prepare_payoff)
    elif args.prepare_stop_risk:
        prepare_stop_risk(args.cache, args.prepare_stop_risk)
    elif args.prepare_volatility:
        prepare_volatility(args.cache, args.prepare_volatility)
    elif args.develop:
        develop(args.cache)
    elif args.validate:
        validate(args.cache)
    elif args.validate_volatility:
        validate(args.cache, volatility=True)
    elif args.fit_payoff_candidate:
        fit_payoff_candidate(args.cache)
    else:
        folds = list(range(len(BOUNDARIES) - 1))
        prepare(args.cache, folds)
        prepare_payoff(args.cache, folds)
        prepare_stop_risk(args.cache, folds)
        develop(args.cache)
        validate(args.cache)
        prepare_volatility(args.cache, folds)
        validate(args.cache, volatility=True)


if __name__ == '__main__':
    main()
