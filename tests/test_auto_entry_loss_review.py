import csv
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import auto_entry_loss_review as review


END = datetime(2026, 12, 21, 12, 30)
HEADER = ['positions', 'type', 'entry_time', 'leverage', 'pnl_rate_pct', 'price_currency', 'entry_source']


class PaperOpenDrawdownTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'project'
        self.docs = Path(tmp.name) / 'documents'
        self.mirror = self.root / 'claude_view'
        self.mirror.mkdir(parents=True)
        self.docs.mkdir()
        patcher = patch.object(review, 'DOCUMENTS', self.docs)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def snapshot(folder, stamp, positions):
        with (folder / 'server_account.csv').open('w', newline='', encoding='utf-8') as stream:
            csv.writer(stream).writerows([['ts', stamp], HEADER, *positions])

    def test_uses_newest_valid_copy_and_margin_threshold_including_equality(self):
        self.snapshot(self.docs, '2026-12-21 12:05:00', [])
        self.snapshot(self.root, '2026-12-20 12:30:00', [])
        self.snapshot(self.mirror, '2026-12-21 12:29:00', [
            ['BOUNDARY', 'short', '2026-12-16 18:00:00', 3, -20.00, 'usd', 'manual'],
            ['ABOVE', 'long', '2026-12-20 18:00:00', 1, -19.99, 'usd', 'auto'],
            ['WON', 'long', '2026-12-20 18:00:00', 3, -35, 'krw', 'auto'],
            ['INVALID', 'long', '2026-12-20 18:00:00', 3, 'nan', 'usd', 'auto'],
        ])
        report = review.paper_open_drawdowns(self.root, END)
        self.assertTrue(report['account_snapshot_fresh'])
        self.assertEqual(report['account_snapshot_source'], 'mirror')
        self.assertEqual(report['usd_positions_observed'], 2)
        self.assertEqual(report['usd_positions_with_invalid_roi'], 1)
        self.assertEqual([x['ticker'] for x in report['open_losses']], ['BOUNDARY'])
        self.assertGreater(report['open_losses'][0]['held_hours'], 24.)

    def test_skips_partial_and_future_snapshots_and_marks_stale_as_unconfirmed(self):
        self.snapshot(self.docs, '2026-12-21 12:31:00', [])
        self.snapshot(self.root, '2026-12-21 12:29:00', [['TRUNCATED']])
        self.snapshot(self.mirror, '2026-12-21 12:05:00', [])
        report = review.paper_open_drawdowns(self.root, END)
        self.assertTrue(report['account_available'])
        self.assertFalse(report['account_snapshot_fresh'])
        self.assertEqual(report['account_snapshot_source'], 'mirror')

    def test_existing_auto_trade_reader_can_match_entries_from_mirror(self):
        self.snapshot(self.mirror, '2026-12-21 12:28:00', [
            ['MATCH', 'short', '2026-12-21 09:00:00', 3, -23, 'usd', ''],
        ])
        with (self.mirror / 'auto_entry_log.csv').open('w', newline='', encoding='utf-8') as stream:
            csv.writer(stream).writerows([['time', 'status', 'mode', 'ticker', 'side', 'exchange'],
                                         ['2026-12-21 09:00:10', 'ok', '잔고내', 'MATCH', 'short', 'binance']])
        cases, sources = review.paper_account_records(self.root, END)
        self.assertTrue(sources['auto_log_available'])
        self.assertEqual([(row['exchange'], row['status'], row['actual_roi']) for row in cases],
                         [('binance', 'unrealized', -23)])


if __name__ == '__main__':
    unittest.main()
