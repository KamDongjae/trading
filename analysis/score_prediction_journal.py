"""Record shadow scores before settlement and attach the first mature outcome."""
from contextlib import closing
import sqlite3

import pandas as pd


SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
    exchange TEXT NOT NULL,
    model TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    ticker TEXT NOT NULL,
    published_at TEXT NOT NULL,
    source_revision TEXT NOT NULL,
    quote_price REAL NOT NULL,
    long_score REAL,
    short_score REAL,
    chg_30m_pct REAL,
    signed_move REAL NOT NULL,
    logged_verdict TEXT,
    logged_entry_signal INTEGER,
    market_regime TEXT,
    exit TEXT,
    r240 REAL,
    PRIMARY KEY (exchange, model, timestamp, ticker)
)
"""
HORIZON = pd.Timedelta(hours=4)
MATCH_TOLERANCE = pd.Timedelta(minutes=7)
ENTRY_COLUMNS = {"logged_verdict": "TEXT", "logged_entry_signal": "INTEGER", "market_regime": "TEXT"}


def forecast_rows(exchange, data, latest_forecasts, observed_at, published_at, source_revision):
    columns = ["timestamp", "ticker", "quote_price", "long_score", "short_score", "chg_30m_pct",
               "verdict", "logged_entry_signal", "market_regime"]
    recent = data.loc[data.timestamp.ge(published_at - HORIZON + MATCH_TOLERANCE), columns]
    quotes = recent.set_index(["timestamp", "ticker"])
    rows = []
    for name, summary in latest_forecasts.items():
        timestamp = pd.Timestamp(summary["latest_snapshot_kst"])
        if timestamp > observed_at or published_at >= timestamp + HORIZON - MATCH_TOLERANCE:
            continue
        for score in summary["latest_scores"]:
            ticker = score["ticker"]
            if (timestamp, ticker) not in quotes.index:
                continue
            source = quotes.loc[(timestamp, ticker), :]
            rows.append((
                exchange, name, str(timestamp), ticker, str(published_at), source_revision,
                float(source.quote_price), float(source.long_score), float(source.short_score),
                float(source.chg_30m_pct), float(score["projected_move_pct"]),
                source.verdict if pd.notna(source.verdict) else "",
                int(source.logged_entry_signal), source.market_regime,
            ))

    return rows


def record_and_settle(path, exchange, data, market_quotes, latest_forecasts, observed_at, publication_clock,
                      source_revision, review_from=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as connection, connection:
        connection.execute(SCHEMA)
        connection.execute("CREATE INDEX IF NOT EXISTS forecast_exchange_time ON forecasts (exchange, timestamp)")
        connection.execute("BEGIN IMMEDIATE")
        present = {column[1] for column in connection.execute("PRAGMA table_info(forecasts)")}
        for column, sql_type in ENTRY_COLUMNS.items():
            if column not in present:
                connection.execute(f"ALTER TABLE forecasts ADD COLUMN {column} {sql_type}")
        rows = forecast_rows(exchange, data, latest_forecasts, observed_at, publication_clock(), source_revision)
        connection.executemany(
            "INSERT INTO forecasts (exchange, model, timestamp, ticker, published_at, source_revision,"
            " quote_price, long_score, short_score, chg_30m_pct, signed_move,"
            " logged_verdict, logged_entry_signal, market_regime)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
            rows,
        )
        bounds = "" if review_from is None else " AND timestamp >= ?"
        params = (exchange,) if review_from is None else (exchange, str(review_from))
        pending = connection.execute(
            "SELECT DISTINCT timestamp, ticker FROM forecasts WHERE exchange = ? AND exit IS NULL" + bounds,
            params,
        ).fetchall()
        if pending:
            keys = pd.DataFrame(pending, columns=["timestamp", "ticker"])
            keys.timestamp = pd.to_datetime(keys.timestamp)
            keys["target"] = keys.timestamp + HORIZON
            mature = keys[keys.target.le(observed_at - MATCH_TOLERANCE)].sort_values("target")
            if not mature.empty:
                quotes = market_quotes[market_quotes.quote_time.between(
                    mature.target.min() - MATCH_TOLERANCE, observed_at
                )].sort_values("quote_time")
                matched = pd.merge_asof(
                    mature, quotes, left_on="target", right_on="quote_time", by="ticker",
                    direction="nearest", tolerance=MATCH_TOLERANCE,
                ).dropna(subset=["quote_time", "quote_price"])
                connection.executemany(
                    "UPDATE forecasts SET exit = ?, r240 = 100 * (? / quote_price - 1)"
                    " WHERE exchange = ? AND timestamp = ? AND ticker = ? AND exit IS NULL",
                    ((str(row.quote_time), float(row.quote_price), exchange, str(row.timestamp), row.ticker)
                     for row in matched.itertuples(index=False)),
                )
        connection.commit()
        return pd.read_sql_query(
            "SELECT * FROM forecasts WHERE exchange = ?" + bounds + " ORDER BY timestamp, ticker",
            connection, params=params, parse_dates=["timestamp", "exit", "published_at"],
            dtype=dict.fromkeys(("long_score", "short_score", "chg_30m_pct", "signed_move", "r240"), "float64"),
        )
