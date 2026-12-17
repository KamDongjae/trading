import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from analysis import chart_forecast_long_score_backtest as lab


class LongScoreBacktestTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range('2026-10-01', periods=280, freq='h')
        self.times = self.index[[200]]
        self.base = pd.DataFrame(dict(open=100., high=103., low=99., close=100., volume=1.,
                                      value=100., trades=10., taker_buy_value=50.), index=self.index)
        self.funding = pd.DataFrame(dict(rate=.001, mark=100.), index=self.index[::4])
        self.cfg = SimpleNamespace(delay_hours=1, hold_hours=8, stop_pct=20., fee_bps=4, slippage_bps=3,
                                   max_funding_gap_hours=9)

    def test_cashflows_and_entry_exit_boundaries(self):
        # 202 and 210 are entry and expiry. Only 204 and 208 are charged.
        funding = pd.DataFrame(dict(rate=.001, mark=100.),
                               index=self.index[[196, 200, 202, 204, 208, 210, 212]])
        row = lab.trade_outcomes(lab.History(self.base, funding), self.times, self.cfg).iloc[0]
        self.assertEqual(row.entry_at, self.index[202])
        self.assertEqual(row.expiry_at, self.index[210])
        self.assertAlmostEqual(row.funding_cost, .2 / 100.03)
        self.assertAlmostEqual(row.gross_return - row.slippage_cost - row.fees - row.funding_cost, row.net_return)
        self.assertEqual(row.label_observed_at, self.index[225])

    def test_gap_and_intrabar_stop_pay_only_adverse_uncertain_funding(self):
        funding = pd.DataFrame(dict(rate=[.001, -.001, .001, -.002, .001, .001], mark=100.),
                               index=self.index[[200, 203, 204, 204, 208, 212]] +
                               pd.to_timedelta([0, 0, 0, 15, 0, 0], unit='min'))
        bars = self.base.copy()
        bars.loc[self.index[204], 'low'] = 78
        row = lab.trade_outcomes(lab.History(bars, funding), self.times, self.cfg).iloc[0]
        self.assertEqual(row.stop_kind, 'intrabar')
        self.assertTrue(row.funding_uncertain)
        self.assertAlmostEqual(row.funding_cost, 0.)
        self.assertEqual(row.exit_observed_at, self.index[205])
        bars.loc[self.index[204], ['open', 'low']] = [75, 74]
        row = lab.trade_outcomes(lab.History(bars, funding), self.times, self.cfg).iloc[0]
        self.assertEqual(row.stop_kind, 'gap')
        self.assertAlmostEqual(row.exit_price, 75 * (1 - .0003))
        self.assertEqual(row.exit_observed_at, self.index[204])

    def test_gaps_and_missing_settlement_marks_make_results_incomplete(self):
        bars = self.base.copy()
        bars.loc[self.index[203], 'low'] = np.nan
        row = lab.trade_outcomes(lab.History(bars, self.funding), self.times, self.cfg).iloc[0]
        self.assertTrue(pd.isna(row.net_return))
        funding = self.funding.copy()
        funding.loc[self.index[204], 'mark'] = np.nan
        row = lab.trade_outcomes(lab.History(self.base, funding), self.times, self.cfg).iloc[0]
        self.assertTrue(pd.isna(row.net_return))
        funding = self.funding.drop(self.index[[204, 208]])
        row = lab.trade_outcomes(lab.History(self.base, funding), self.times, self.cfg).iloc[0]
        self.assertTrue(pd.isna(row.net_return))

    def test_future_bars_and_funding_cannot_change_the_candidate_snapshot(self):
        original = {'BTC': lab.History(self.base, self.funding), 'ALT': lab.History(self.base, self.funding)}
        mutated = self.base.copy()
        mutated.loc[self.index[201]:, ['close', 'value']] = [5., 1_000_000.]
        future_funding = self.funding.copy()
        future_funding.loc[self.index[204]:, 'rate'] = .2
        revised = {'BTC': original['BTC'], 'ALT': lab.History(mutated, future_funding)}
        before = lab.make_candidates(original, self.times, 2, 2, 1.)
        after = lab.make_candidates(revised, self.times, 2, 2, 1.)
        pd.testing.assert_frame_equal(before, after)

    def test_training_drops_entire_cohort_at_label_cutoff(self):
        a, b, cutoff, start = self.index[[200, 201, 230, 231]]
        rows = pd.DataFrame({'ts': [a, a, b, b], 'label_observed_at': [cutoff - lab.HOUR] * 3 + [cutoff],
                             'relative_price': .02, 'absolute_price': .02, 'net_return': .02})
        cfg = SimpleNamespace(embargo_hours=1, train_days=40, train_stride=1, min_train_rows=2, min_train_days=1)
        train, last_label, boundary = lab.fold_bounds(rows, start, cfg)
        self.assertEqual(list(train['ts']), [a, a])
        self.assertLess(last_label, boundary)

    def test_selection_does_not_replace_an_unsettled_first_choice(self):
        scores = pd.DataFrame({'ts': [self.times[0]] * 2, 'ticker': ['TOP', 'BACKUP'], 'regime': ['flat'] * 2,
                               **{name: [.9, .8] for name in lab.SCORES}})
        out = pd.DataFrame({key: [np.nan, .02] for key in lab.OUTCOMES})
        out = out.assign(entry_at=self.index[202], expiry_at=self.index[210], exit_observed_at=self.index[210],
                         stop_kind='expiry', funding_uncertain=False)
        with self.assertRaisesRegex(ValueError, 'selected TOP'):
            lab.select_trades(scores, out, 1)
        out.loc[0, 'net_return'] = .01
        trades = lab.select_trades(scores, out, 1)
        self.assertEqual(trades.groupby('model').size().tolist(), [1] * len(lab.SCORES))

    def test_report_keeps_regime_and_portfolio_statistics(self):
        trades = pd.DataFrame({'model': ['test'] * 3, 'regime': ['up', 'down', 'down'],
                               'net_return': [.03, -.02, -.01], 'stop_kind': ['expiry', 'gap', 'expiry'],
                               'fees': .001, 'funding_cost': .002, 'slippage_cost': .003,
                               'entry_at': self.index[200], 'exit_observed_at': self.index[204]})
        equity = pd.DataFrame({'model': 'test', 'equity': [1., 1.03, .999]})
        summary = lab.summarize(trades, equity).set_index('regime')
        self.assertAlmostEqual(summary.loc['down', 'median_net'], -.015)
        self.assertAlmostEqual(summary.loc['down', 'stop_rate'], .5)
        self.assertAlmostEqual(summary.loc['all', 'portfolio_return'], -.001)
        self.assertAlmostEqual(summary.loc['all', 'hourly_max_drawdown'], .999/1.03-1)


if __name__ == '__main__':
    unittest.main()
