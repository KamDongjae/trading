"""Keep a first-seen record of experimental entry criteria before 4h outcomes."""

from contextlib import closing
import sqlite3

import pandas as pd


def connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path, timeout=30)
    database.executescript(
        """
        CREATE TABLE IF NOT EXISTS policy_start (started_at TEXT NOT NULL PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS policy_signal (
            exchange TEXT NOT NULL,
            signal_at TEXT NOT NULL,
            ticker TEXT NOT NULL,
            published_at TEXT NOT NULL,
            verdict TEXT NOT NULL,
            regime TEXT NOT NULL,
            model_direction TEXT NOT NULL,
            cost_win_probability REAL NOT NULL,
            expected_net REAL NOT NULL,
            empirical_cut REAL NOT NULL,
            projected_cut REAL NOT NULL,
            empirical_accepted INTEGER NOT NULL,
            projected_accepted INTEGER NOT NULL,
            model_revision TEXT NOT NULL,
            settled_at TEXT,
            outcome_known_at TEXT,
            net_pct REAL,
            PRIMARY KEY (exchange, signal_at, ticker)
        );
        """
    )
    return database


def start_recording(path, now):
    with closing(connect(path)) as database, database:
        database.execute(
            "INSERT INTO policy_start SELECT ? WHERE NOT EXISTS (SELECT 1 FROM policy_start)",
            (now.isoformat(),),
        )
        return pd.Timestamp(database.execute("SELECT MIN(started_at) FROM policy_start").fetchone()[0])


def save_and_settle(path, exchange, publications, settled, now, revision, horizon):
    published = []
    for frame in publications:
        for row in frame.itertuples(index=False):
            if not row.timestamp <= now < row.timestamp + horizon:
                continue
            published.append((
                exchange, row.timestamp.isoformat(), row.ticker, now.isoformat(), row.verdict,
                row.market_regime, row.model_direction, float(row.probability), float(row.expected_net),
                float(row.empirical_required_probability), float(row.required_probability),
                int(row.empirical), int(row.dynamic), revision,
            ))
    outcome = settled.loc[settled.logged_signal & settled.complete_at.le(now)]
    with closing(connect(path)) as database, database:
        database.executemany(
            """
            INSERT OR IGNORE INTO policy_signal (
                exchange, signal_at, ticker, published_at, verdict, regime, model_direction, cost_win_probability,
                expected_net, empirical_cut, projected_cut, empirical_accepted, projected_accepted, model_revision
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            published,
        )
        database.executemany(
            """
            UPDATE policy_signal SET settled_at=?, outcome_known_at=?, net_pct=?
            WHERE exchange=? AND signal_at=? AND ticker=? AND settled_at IS NULL AND published_at < ?
            """,
            [(row.exit_time.isoformat(), row.complete_at.isoformat(), float(row.logged_net), exchange,
              row.timestamp.isoformat(), row.ticker, row.complete_at.isoformat())
             for row in outcome.itertuples(index=False)],
        )
        records = pd.read_sql_query(
            "SELECT regime, empirical_accepted, projected_accepted, net_pct FROM policy_signal "
            "WHERE exchange=? AND model_revision=?",
            database, params=(exchange, revision),
        )
    return records
