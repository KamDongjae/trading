"""Paired prediction and equal-count strategy metrics for frozen V3 models."""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from v3_model_guard import cross_section_ic


REGIMES = ('up', 'flat', 'down')
POLICY = {'days': 30, 'rows': 1000, 'ic_sessions': 60, 'ic_coverage': .95,
          'trades': 100, 'regime_days': 5, 'regime_trades': 20,
          'ic_margin': .005, 'brier_margin': .002, 'net_margin': .02,
          'bootstrap_days': 3, 'bootstrap_samples': 1000, 'primary': 'exp4_4h.short'}


def load_policy(overrides):
    if overrides.keys() - POLICY.keys():
        raise ValueError('unknown comparison policy fields')
    policy = {**POLICY, **overrides}
    for key, default in POLICY.items():
        value = policy[key]
        if type(default) is int and (type(value) is not int or value <= 0):
            raise ValueError(f'invalid integer policy value: {key}')
        if type(default) is float and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError(f'invalid numeric policy value: {key}')
    if policy['ic_coverage'] > 1 or policy['primary'] not in {
        f'{strategy}.{side}' for strategy in ('exp4_4h', 'p_up_24h') for side in ('long', 'short', 'basket')
    }:
        raise ValueError('invalid IC coverage or primary strategy')
    return policy


def paired_interval(delta, policy):
    """Resample contiguous UTC day blocks. Keep row counts as weights within days."""
    if delta.empty:
        return None
    daily = delta.groupby(delta.index.normalize()).agg(['sum', 'count'])
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq='D'), fill_value=0)
    block = policy['bootstrap_days']
    if len(daily) < block or (daily['count'] > 0).sum() < 2:
        return None
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(daily) - block + 1,
                          size=(policy['bootstrap_samples'], math.ceil(len(daily) / block)))
    indices = (starts[..., None] + np.arange(block)).reshape(len(starts), -1)[:, :len(daily)]
    totals = daily.to_numpy()[indices].sum(axis=1)
    samples = totals[totals[:, 1] > 0]
    if len(samples) < .95 * len(totals):
        return None
    low, high = np.quantile(samples[:, 0] / samples[:, 1], [.025, .975])
    return {'delta': float(delta.mean()), 'low': float(low), 'high': float(high)}


def prediction_metrics(rows, label, ic_p, ic_e):
    p, e = rows[f'p_{label}'], rows[f'e_{label}']
    target = rows['f24'] > 0
    calibration = []
    for i in range(10):
        mask = np.minimum(np.floor(p * 10), 9) == i
        if mask.any():
            calibration.append({'bin': i, 'n': int(mask.sum()), 'predicted': float(p[mask].mean()),
                                'observed': float(target[mask].mean())})
    thresholds = {}
    for name, mask in [('p_ge_055', p >= .55), ('p_le_045', p <= .45)]:
        thresholds[name] = {'n': int(mask.sum()), 'up_rate': float(target[mask].mean()) if mask.any() else None,
                            'mean_f24_pct': float(rows.loc[mask, 'f24'].mean()) if mask.any() else None}
    return {'p_up_ic': float(ic_p.mean()) if ic_p.notna().any() else None,
            'p_up_valid_sessions': int(ic_p.notna().sum()), 'exp4_ic': float(ic_e.mean()) if ic_e.notna().any() else None,
            'exp4_valid_sessions': int(ic_e.notna().sum()),
            'auc': float(roc_auc_score(target, p)) if target.nunique() > 1 else None,
            'brier': float(brier_score_loss(target, p)), 'log_loss': float(log_loss(target, p, labels=[False, True])),
            'ece': sum(b['n'] * abs(b['predicted'] - b['observed']) for b in calibration) / len(rows),
            'calibration': calibration, 'thresholds': thresholds, 'up_rate': float(target.mean()),
            'mean_p_up': float(p.mean()), 'mean_exp4_pct': float(e.mean()), 'mean_x4_pct': float(rows['x4'].mean()),
            'exp4_mae_pct': float((e - rows['x4']).abs().mean()),
            'exp4_rmse_pct': float(np.sqrt(((e - rows['x4']) ** 2).mean()))}


def strategy_trades(rows, label, strategy, top_k, cost):
    horizon, score = (4, 'e') if strategy == 'exp4_4h' else (24, 'p')
    if horizon == 24:
        rows = rows.loc[rows['decision'].dt.hour == 0]
    trades = []
    small = 0
    for _, group in rows.groupby('decision', sort=True):
        if len(group) < 2 * top_k:
            small += 1
            continue
        rank = group.sort_values([f'{score}_{label}', 'ticker'], ascending=[False, True])
        for side, sign, choice in [('long', 1, rank.head(top_k)), ('short', -1, rank.tail(top_k))]:
            gross = choice[f'f{horizon}'] * sign
            funding = choice[f'funding{horizon}'] * sign
            trades.append(choice[['decision', 'regime', 'ticker']].assign(
                side=side, gross=gross, after_cost=gross - cost, funding=funding, net=gross - cost - funding))
    columns = ['decision', 'regime', 'ticker', 'side', 'gross', 'after_cost', 'funding', 'net']
    return (pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(columns=columns)), small


def strategy_metrics(trades):
    n = len(trades)
    summary = {'trades': n, 'sessions': int(trades['decision'].nunique())}
    if not n:
        return summary
    summary.update(gross_pct=float(trades['gross'].mean()), after_cost_pct=float(trades['after_cost'].mean()),
                   funding_known=int(trades['funding'].notna().sum()))
    if trades['net'].isna().any():
        return summary
    sessions = trades.groupby('decision')['net'].mean()
    equity = np.r_[0., sessions.cumsum().to_numpy()]
    wins = trades['net'] > 0
    losses = -trades.loc[trades['net'] < 0, 'net'].sum()
    return {**summary, 'funding_pct': float(trades['funding'].mean()), 'net_pct': float(trades['net'].mean()),
            'win_rate': float(wins.mean()), 'losses': int((trades['net'] < 0).sum()),
            'profit_factor': float(trades.loc[wins, 'net'].sum() / losses) if losses > 0 else None,
            'cumulative_session_pct': float(equity[-1]),
            'max_drawdown_pct': float((np.maximum.accumulate(equity) - equity).max())}


def compare_rows(rows, policy, top_k, cost, evidence_issues):
    issues = list(evidence_issues)
    failures = []
    metrics = {'predictions': {}, 'strategies': {}, 'paired_intervals': {}}
    if rows.empty:
        return {**metrics, 'status': 'INSUFFICIENT_DATA', 'issues': issues + ['no mature common rows'], 'failures': []}
    rows = rows.copy()
    rows['regime'] = np.select([rows['btc_r24'] >= 2, rows['btc_r24'] <= -2], ['up', 'down'], default='flat')
    subsets = {'all': rows, **{regime: rows.loc[rows['regime'] == regime] for regime in REGIMES}}
    if len(rows) < policy['rows']:
        issues.append('too few paired rows')
    for regime, subset in subsets.items():
        minimum_days = policy['days'] if regime == 'all' else policy['regime_days']
        if subset['decision'].dt.normalize().nunique() < minimum_days:
            issues.append(f'{regime}: too few observed days')
        if subset.empty:
            continue
        ic = {}
        for label in ('old', 'new'):
            ic[label] = {score: cross_section_ic(subset['decision'], subset[f'{score}_{label}'].to_numpy(),
                                                 subset[target].to_numpy())
                         for score, target in [('p', 'x24'), ('e', 'x4')]}
            metrics['predictions'][f'{regime}.{label}'] = prediction_metrics(subset, label, ic[label]['p'], ic[label]['e'])
        for score in ('p', 'e'):
            delta = (ic['new'][score] - ic['old'][score]).dropna()
            if (len(delta) < (policy['ic_sessions'] if regime == 'all' else 1)
                    or len(delta) / subset['decision'].nunique() < policy['ic_coverage']):
                issues.append(f'{regime}.{score}: insufficient paired IC coverage')
            if regime == 'all':
                _gate(metrics, issues, failures, f'ic.{score}', delta, policy, policy['ic_margin'])
                if ic['new'][score].mean() <= 0:
                    failures.append(f'ic.{score}: new IC is not positive')
        if regime == 'all':
            binary = subset['f24'] > 0
            brier_delta = (subset['p_old'] - binary) ** 2 - (subset['p_new'] - binary) ** 2
            _gate(metrics, issues, failures, 'brier', pd.Series(brier_delta.values, index=subset['decision']),
                  policy, policy['brier_margin'])
    for strategy in ('exp4_4h', 'p_up_24h'):
        old, skipped = strategy_trades(rows, 'old', strategy, top_k, cost)
        new, new_skipped = strategy_trades(rows, 'new', strategy, top_k, cost)
        if skipped != new_skipped or len(old) != len(new):
            raise ValueError('unpaired strategy entries')
        metrics['strategies'][f'{strategy}.skipped_sessions'] = skipped
        for regime in subsets:
            for side in ('long', 'short', 'basket'):
                name = f'{strategy}.{side}'
                group = f'{regime}.{name}'
                pair = []
                for label, trades in [('old', old), ('new', new)]:
                    selected = trades if regime == 'all' else trades.loc[trades['regime'] == regime]
                    if side != 'basket':
                        selected = selected.loc[selected['side'] == side]
                    pair.append(selected)
                    metrics['strategies'][f'{group}.{label}'] = strategy_metrics(selected)
                if name != policy['primary']:
                    continue
                a, b = pair
                minimum_trades = policy['trades'] if regime == 'all' else policy['regime_trades']
                if len(a) < minimum_trades or a['net'].isna().any() or b['net'].isna().any():
                    issues.append(f'{group}: too few complete paired net trades')
                    continue
                delta = b.groupby('decision')['net'].mean() - a.groupby('decision')['net'].mean()
                _gate(metrics, issues, failures, group, delta, policy, policy['net_margin'])
                if regime == 'all' and b['net'].mean() <= 0:
                    failures.append(f'{group}: new average net return is not positive')
    return {**metrics, 'issues': issues, 'failures': failures,
            'status': 'INSUFFICIENT_DATA' if issues else 'FAIL' if failures else 'PASS'}


def _gate(metrics, issues, failures, name, delta, policy, margin):
    interval = paired_interval(delta, policy)
    metrics['paired_intervals'][name] = interval
    if interval is None:
        issues.append(f'{name}: insufficient paired day blocks')
    elif interval['low'] < -margin:
        failures.append(f'{name}: paired interval crosses the noninferiority margin')
