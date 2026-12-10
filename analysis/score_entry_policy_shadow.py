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
            incumbent_score REAL,
            cost_win_probability REAL NOT NULL,
            expected_net REAL NOT NULL,
            empirical_cut REAL NOT NULL,
            projected_cut REAL NOT NULL,
            empirical_accepted INTEGER NOT NULL,
            projected_accepted INTEGER NOT NULL,
            model_revision TEXT NOT NULL,
            fill_at TEXT,
            settled_at TEXT,
            outcome_known_at TEXT,
            net_pct REAL,
            PRIMARY KEY (exchange, signal_at, ticker)
        );
        CREATE TABLE IF NOT EXISTS policy_coverage_trial (
            exchange TEXT NOT NULL,
            block_start TEXT NOT NULL,
            score_revision TEXT NOT NULL,
            registered_at TEXT NOT NULL,
            expires_at TEXT NOT NULL,
            plan TEXT NOT NULL,
            PRIMARY KEY (exchange, block_start)
        );
        """
    )
    columns = {row[1] for row in database.execute("PRAGMA table_info(policy_signal)")}
    for name, datatype in (("fill_at", "TEXT"), ("incumbent_score", "REAL")):
        if name not in columns:
            database.execute(f"ALTER TABLE policy_signal ADD COLUMN {name} {datatype}")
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
            incumbent = getattr(row, "incumbent_score", None)
            published.append((
                exchange, row.timestamp.isoformat(), row.ticker, now.isoformat(), row.verdict,
                row.market_regime, row.model_direction, float(incumbent) if pd.notna(incumbent) else None,
                float(row.probability), float(row.expected_net),
                float(row.empirical_required_probability), float(row.required_probability),
                int(row.empirical), int(row.dynamic), revision,
                row.fill_time.isoformat() if pd.notna(row.fill_time) else None,
            ))
    outcome = settled.loc[settled.logged_signal & settled.complete_at.le(now)]
    with closing(connect(path)) as database, database:
        database.executemany(
            """
            INSERT OR IGNORE INTO policy_signal (
                exchange, signal_at, ticker, published_at, verdict, regime, model_direction, incumbent_score, cost_win_probability,
                expected_net, empirical_cut, projected_cut, empirical_accepted, projected_accepted, model_revision, fill_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            published,
        )
        database.executemany(
            """
            UPDATE policy_signal SET fill_at=?, settled_at=?, outcome_known_at=?, net_pct=?
            WHERE exchange=? AND signal_at=? AND ticker=? AND settled_at IS NULL AND published_at < ?
            """,
            [(row.fill_time.isoformat(), row.exit_time.isoformat(), row.complete_at.isoformat(), float(row.logged_net), exchange,
              row.timestamp.isoformat(), row.ticker, row.complete_at.isoformat())
             for row in outcome.itertuples(index=False)],
        )
        records = pd.read_sql_query(
            "SELECT signal_at, verdict, regime, incumbent_score, cost_win_probability, expected_net, "
            "empirical_accepted, projected_accepted, net_pct, published_at, fill_at, model_revision FROM policy_signal "
            "WHERE exchange=? ORDER BY signal_at, ticker",
            database, params=(exchange,),
        )
    return records
