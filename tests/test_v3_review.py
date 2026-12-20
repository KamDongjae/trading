from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

import prob_model as pm
import v3_model_guard as guard
import v3_validate as validator
from v3_comparison_metrics import compare_rows, load_policy, strategy_metrics, strategy_trades


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        directory = Path(self.temp.name)
        self.native = directory / 'prob_model_binance_v3.pkl'
        self.lite = directory / 'prob_model_binance_v3_lite.json'
        for path in (self.native, self.lite):
            path.write_bytes(b'active model: do not open or replace')
        self.original = [(p.read_bytes(), p.stat().st_mtime_ns) for p in (self.native, self.lite)]
        self.cache = pm._caches.copy()
        patcher = patch.object(pm, '_paths', return_value=(str(self.native), str(self.lite), str(directory)))
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(pm, '_log')
        patcher.start()
        self.addCleanup(patcher.stop)
        self.root = guard._root(self.native)

    def tearDown(self):
        self.assertEqual(self.original, [(p.read_bytes(), p.stat().st_mtime_ns) for p in (self.native, self.lite)])
        self.assertEqual(self.cache, pm._caches)

    def test_model_error_stops_before_full_fit_and_respects_cooldown(self):
        table = training_rows()
        policy = guard.HoldoutPolicy(25, 25, 2, 4, 5, .95)
        with patch.object(pm, 'build_dataset_v3', return_value=table), patch.object(guard, '_fit', side_effect=MemoryError) as fit:
            self.assertEqual(guard.stage_candidate(holdout_days=3, policy=policy)['status'], 'REJECTED')
            self.assertEqual(fit.call_count, 1)
        with patch.object(pm, 'load_model', side_effect=AssertionError):
            self.assertFalse(pm.due('binance_v3'))
            with patch.object(guard.time, 'time', return_value=guard.time.time() + 24 * 3600 + 1):
                self.assertTrue(pm.due('binance_v3'))
        self.assertEqual(list(self.root.glob('*/candidate_manifest.json')), [])

    def test_invalid_duplicate_immature_and_constant_rows_are_rejected(self):
        rows = training_rows()
        policy = guard.HoldoutPolicy(25, 25, 2, 4, 5, .95)
        cases = [(pd.concat([rows, rows.iloc[:1]]), 'duplicate'),
                 (rows.assign(ts=rows['ts'] + pd.Timedelta(days=10000)), 'not closed'),
                 (rows, 'holdout')]
        constant = (np.full(95, .5), np.zeros(95))
        for table, reason in cases:
            with self.subTest(reason=reason), patch.object(pm, 'build_dataset_v3', return_value=table), \
                    patch.object(guard, '_fit', return_value=(None, None)), \
                    patch.object(guard, '_predict', return_value=constant):
                result = guard.stage_candidate(holdout_days=3, policy=policy)
                self.assertEqual(result['status'], 'REJECTED')
                self.assertIn(reason, result['reason'])

    def test_real_sklearn_candidate_matches_json_and_preserves_both_active_files(self):
        table = training_rows()
        policy = guard.HoldoutPolicy(25, 25, 2, 4, 5, .95)
        opts = {'max_iter': 8, 'min_samples_leaf': 2, 'random_state': 0}
        with patch.object(pm, 'build_dataset_v3', return_value=table), \
                patch.object(pm, '_new_model', side_effect=lambda: HistGradientBoostingClassifier(**opts)), \
                patch.object(pm, '_new_reg', side_effect=lambda: HistGradientBoostingRegressor(**opts)):
            result = guard.stage_candidate(holdout_days=3, policy=policy)
        self.assertEqual(result['status'], guard.STAGED, result)
        candidate = Path(result['candidate_dir'])
        native = pickle.loads((candidate / self.native.name).read_bytes())
        self.assertEqual(native['rows'], len(table))
        model, _ = validator.read_model(candidate / self.lite.name)
        self.assertEqual(model['provenance'], 'hash_bound_candidate_manifest')
        with self.assertRaisesRegex(ValueError, 'explicitly trusted'):
            validator.read_model(candidate / self.native.name)
        native_model, _ = validator.read_model(candidate / self.native.name, trust_pickle=True)
        self.assertEqual(model['available_utc'], native_model['available_utc'])
        path = candidate / self.lite.name
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
            validator.read_model(path)

    def test_windows_file_lock_blocks_separate_process(self):
        self.root.mkdir(parents=True)
        path = self.root / 'train.lock'
        command = ('from pathlib import Path; import sys; from v3_model_guard import _file_lock; '
                   'lock = _file_lock(Path(sys.argv[1])); lock.__enter__(); lock.__exit__(None,None,None)')
        with guard._file_lock(path):
            blocked = subprocess.run([sys.executable, '-c', command, str(path)], capture_output=True, timeout=20)
        self.assertIn(b'CandidateBusy', blocked.stderr)
        released = subprocess.run([sys.executable, '-c', command, str(path)], capture_output=True, timeout=20)
        self.assertEqual(released.returncode, 0, released.stderr)

    def test_train_boolean_does_not_imply_active_replacement(self):
        with patch.object(guard, 'stage_candidate', return_value={'status': guard.STAGED}) as stage:
            self.assertFalse(pm.train(profile='binance_v3'))
        stage.assert_called_once()

    def test_scheduled_path_rechecks_due_before_touching_history(self):
        with patch.object(pm, 'build_dataset_v3', side_effect=AssertionError):
            self.assertEqual(guard.stage_candidate(only_if_due=True)['status'], 'NOT_DUE')

    def test_export_failure_leaves_no_visible_or_temporary_candidate(self):
        rows = training_rows()
        sample = rows[pm.V3_FEATURES].head()
        with patch.object(guard, '_validated_fit', return_value=({'model': 1}, sample, guard.utc_now())), \
                patch.object(pm, 'export_lite', side_effect=PermissionError('locked')):
            result = guard.stage_candidate()
        self.assertEqual(result['status'], 'REJECTED')
        self.assertIn('locked', result['reason'])
        self.assertTrue(all(not path.is_dir() for path in self.root.iterdir()))


def training_rows():
    timestamps = pd.date_range('2024-01-01', periods=72, freq='4h')
    ts = np.repeat(timestamps, 5)
    values = np.tile([-2., -1., 0., 1., 2.], len(timestamps))
    return pd.DataFrame({**{column: values for column in pm.V3_FEATURES}, 'ts': ts,
                         'ticker': np.tile(list('ABCDE'), len(timestamps)), 'is_ref': True,
                         'f24': values, 'f4': values, 'x24': values, 'x4': values})


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        timestamps = pd.date_range('2025-01-01', periods=180, freq='4h', tz='UTC')
        x = np.tile(np.linspace(-3, 3, 10), len(timestamps))
        ranks = (x + 4) / 8
        regime = np.repeat(np.tile([-3, 0, 3], 60), 10)
        self.rows = pd.DataFrame({'decision': np.repeat(timestamps, 10), 'ticker': np.tile(list('ABCDEFGHIJ'), 180),
                                  'btc_r24': regime, 'p_old': ranks, 'p_new': ranks, 'e_old': x, 'e_new': x,
                                  'f24': x, 'f4': x, 'x24': x, 'x4': x, 'funding4': 0., 'funding24': 0.})
        self.policy = load_policy({'bootstrap_samples': 100})

    def test_equal_model_paired_intervals_and_verified_primary_pass(self):
        result = compare_rows(self.rows, self.policy, 5, .14, [])
        self.assertEqual(result['status'], 'PASS', result)
        self.assertEqual(result['paired_intervals']['all.exp4_4h.short']['low'], 0.)
        self.assertEqual(result['strategies']['all.exp4_4h.short.old']['trades'], 900)

    def test_constant_ranks_or_missing_funding_cannot_pass(self):
        for rows in (self.rows.assign(p_new=.5), self.rows.assign(funding4=np.nan), self.rows.assign(btc_r24=0)):
            self.assertEqual(compare_rows(rows, self.policy, 5, .14, [])['status'], 'INSUFFICIENT_DATA')

    def test_reversed_rank_fails_despite_same_number_of_trades(self):
        result = compare_rows(self.rows.assign(e_new=-self.rows['e_old']), self.policy, 5, .14, [])
        self.assertEqual(result['status'], 'FAIL')
        a = result['strategies']['all.exp4_4h.short.old']
        b = result['strategies']['all.exp4_4h.short.new']
        self.assertEqual(a['trades'], b['trades'])
        self.assertGreater(a['net_pct'], b['net_pct'])

    def test_ties_are_deterministic_disjoint_and_funding_sign_is_correct(self):
        rows = self.rows.head(10).assign(e_new=0, funding4=.04, regime='flat')
        trades, skipped = strategy_trades(rows, 'new', 'exp4_4h', 5, .14)
        self.assertEqual(skipped, 0)
        self.assertEqual(trades['ticker'].tolist(), list('ABCDEFGHIJ'))
        self.assertAlmostEqual(trades.iloc[0]['funding'], .04)
        self.assertAlmostEqual(trades.iloc[-1]['funding'], -.04)
        self.assertGreater(strategy_metrics(trades.iloc[:5])['max_drawdown_pct'], 0)

    def test_evidence_bars_zero_funding_from_producing_pass(self):
        result = compare_rows(self.rows, self.policy, 5, .14, ['zero funding sensitivity scenario'])
        self.assertEqual(result['status'], 'INSUFFICIENT_DATA')

    def test_funding_uses_mark_price_and_right_closed_settlement_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            history = Path(directory).resolve()
            entry = pd.Timestamp('2025-01-01T00:00:00Z')
            times = pd.date_range(entry, periods=3, freq='4h')
            path = history / 'binance_A_funding.csv'
            pd.DataFrame({'ts_utc': times.tz_localize(None), 'ts_kst': times.tz_convert('Asia/Seoul').tz_localize(None),
                          'funding_rate': [.1, .001, .1], 'mark_price': [100, 200, 100]}).to_csv(path, index=False)
            rows = pd.DataFrame({'ticker': ['A'], 'price': [100.], 'decision': [entry]})
            coverage = {'A': {'verified_complete': True, 'evidence': 'fixture', 'sha256': guard.sha256(path),
                              'start_utc': entry.isoformat(), 'end_utc': times[-1].isoformat()}}
            validator.add_funding(rows, history, 'required', coverage, {})
            self.assertAlmostEqual(rows['funding4'].iloc[0], .2)
            self.assertTrue(pd.isna(rows['funding24'].iloc[0]))

    def test_mature_data_and_complete_reference_cross_section(self):
        with tempfile.TemporaryDirectory() as directory:
            history = Path(directory).resolve()
            start = pd.Timestamp('2025-01-20T00:00:00Z')
            times = pd.date_range('2025-01-01', periods=550, freq='h', tz='UTC')
            symbols = {ticker: {'coin': ticker, 'onboard': 1500000000000} for ticker in ['BTC', *'ABCDE']}
            for i, ticker in enumerate(symbols):
                close = 100 + np.sin(np.arange(len(times)) / 18) + np.arange(len(times)) / 1000 * (i + 1)
                raw = pd.DataFrame({'ts_utc': times.tz_localize(None), 'ts_kst': times.tz_convert('Asia/Seoul').tz_localize(None),
                                    'open': close, 'high': close + .2, 'low': close - .2, 'close': close,
                                    'volume': 1, 'value': close})
                if ticker == 'A':
                    raw = raw.loc[times != start + pd.Timedelta(hours=3)]
                raw.to_csv(history / f'binance_{ticker}_1h.csv', index=False)
            universe = {'symbols': symbols, 'subtypes': {}}
            end = start + pd.Timedelta(hours=1)
            rows, _ = validator.evaluation_rows(history, universe, start + pd.Timedelta(hours=24), start, end, {})
            self.assertTrue(rows.empty)
            path = history / 'binance_A_1h.csv'
            path.write_bytes((history / 'binance_B_1h.csv').read_bytes())
            rows, issues = validator.evaluation_rows(history, universe, start + pd.Timedelta(hours=24), start, end, {})
            self.assertFalse(issues)
            self.assertEqual(len(rows), 6)
            self.assertTrue((rows['decision'] == start).all())
            self.assertAlmostEqual(float(rows['x4'].mean()), 0., places=5)


if __name__ == '__main__':
    unittest.main()
