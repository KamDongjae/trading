"""Record shadow scores before settlement and attach the first mature outcome."""
from contextlib import closing
import sqlite3

import pandas as pd
import requests
from score_entry_context import entry_returns
from upbit_entry_exit_quotes import official_entry_exit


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
ENTRY_SCHEMA = """
CREATE TABLE IF NOT EXISTS entry_signals (
    exchange TEXT NOT NULL, signal_at TEXT NOT NULL, ticker TEXT NOT NULL,
    published_at TEXT NOT NULL, verdict TEXT NOT NULL, market_regime TEXT NOT NULL,
    fill_time TEXT, fill_price REAL, exit_time TEXT, exit_price REAL,
    exit_source TEXT, fallback_checked_at TEXT, fallback_status TEXT,
    PRIMARY KEY (exchange, signal_at, ticker)
)
"""
ENTRY_TOLERANCE = pd.Timedelta(minutes=15)


def record_entry_signals(connection, exchange, tape, observed_at, published_at, review_from):
    connection.execute(ENTRY_SCHEMA)
    present = {column[1] for column in connection.execute("PRAGMA table_info(entry_signals)")}
    for column in ("exit_source", "fallback_checked_at", "fallback_status"):
        if column not in present:
            connection.execute(f"ALTER TABLE entry_signals ADD COLUMN {column} TEXT")
    signals = tape[tape.logged_entry_signal & tape.quote_time.gt(published_at - HORIZON + MATCH_TOLERANCE)
                   & tape.quote_time.le(observed_at)]
    connection.executemany(
        "INSERT INTO entry_signals (exchange, signal_at, ticker, published_at, verdict, market_regime)"
        " VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
        ((exchange, str(row.quote_time), row.ticker, str(published_at), row.verdict, row.market_regime)
         for row in signals.itertuples(index=False)),
    )
    pending = pd.read_sql_query(
        "SELECT signal_at, ticker, fill_time FROM entry_signals WHERE exchange = ? AND exit_time IS NULL"
        " AND signal_at >= ?", connection, params=(exchange, str(review_from)),
        parse_dates=["signal_at", "fill_time"],
    )
    quotes = tape.loc[tape.quote_time.le(observed_at), ["quote_time", "ticker", "quote_price"]].sort_values("quote_time")
    unfilled = pending[pending.fill_time.isna() & pending.signal_at.le(observed_at - ENTRY_TOLERANCE)]
    if not unfilled.empty:
        fills = pd.merge_asof(
            unfilled.sort_values("signal_at"), quotes, left_on="signal_at", right_on="quote_time",
            by="ticker", direction="forward", allow_exact_matches=False, tolerance=ENTRY_TOLERANCE,
        ).dropna(subset=["quote_time"])
        connection.executemany(
            "UPDATE entry_signals SET fill_time = ?, fill_price = ?"
            " WHERE exchange = ? AND signal_at = ? AND ticker = ? AND fill_time IS NULL",
            ((str(row.quote_time), float(row.quote_price), exchange, str(row.signal_at), row.ticker)
             for row in fills.itertuples(index=False)),
        )
        matched = fills[["signal_at", "ticker", "quote_time"]].rename(columns={"quote_time": "matched_fill_time"})
        pending = pending.merge(matched, on=["signal_at", "ticker"], how="left")
        pending["fill_time"] = pending.fill_time.fillna(pending.pop("matched_fill_time"))
    pending["target"] = pending.fill_time + HORIZON
    mature = pending[pending.target.le(observed_at - MATCH_TOLERANCE)]
    if not mature.empty:
        exits = pd.merge_asof(
            mature.sort_values("target"), quotes, left_on="target", right_on="quote_time",
            by="ticker", direction="nearest", tolerance=MATCH_TOLERANCE,
        ).dropna(subset=["quote_time"])
        connection.executemany(
            "UPDATE entry_signals SET exit_time = ?, exit_price = ?, exit_source = 'collector_quote'"
            " WHERE exchange = ? AND signal_at = ? AND ticker = ? AND exit_time IS NULL",
            ((str(row.quote_time), float(row.quote_price), exchange, str(row.signal_at), row.ticker)
             for row in exits.itertuples(index=False)),
        )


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
        published_at = publication_clock()
        rows = forecast_rows(exchange, data, latest_forecasts, observed_at, published_at, source_revision)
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
        if {"verdict", "market_regime", "logged_entry_signal"} <= set(market_quotes):
            record_entry_signals(connection, exchange, market_quotes, observed_at, published_at,
                                 review_from if review_from is not None else data.timestamp.min())
        connection.commit()
        return pd.read_sql_query(
            "SELECT * FROM forecasts WHERE exchange = ?" + bounds + " ORDER BY timestamp, ticker",
            connection, params=params, parse_dates=["timestamp", "exit", "published_at"],
            dtype=dict.fromkeys(("long_score", "short_score", "chg_30m_pct", "signed_move", "r240"), "float64"),
        )


def recover_upbit_exits(path, observed_at, review_from, quote_provider=official_entry_exit):
    with closing(sqlite3.connect(path, timeout=15)) as connection:
        due = connection.execute(
            "SELECT ticker, signal_at, fill_time FROM entry_signals WHERE exchange = 'upbit'"
            " AND signal_at >= ? AND fill_time <= ? AND exit_time IS NULL"
            " AND (fallback_status IS NULL OR fallback_status = 'error')"
            " AND (fallback_checked_at IS NULL OR fallback_checked_at <= ?)"
            " ORDER BY fill_time LIMIT 8",
            (str(review_from), str(observed_at - HORIZON - MATCH_TOLERANCE),
             str(observed_at - pd.Timedelta(hours=1))),
        ).fetchall()
        updates = []
        for ticker, signal_at, fill_time in due:
            try:
                exit_quote = quote_provider(ticker, pd.Timestamp(fill_time) + HORIZON, observed_at)
                status = "matched" if exit_quote else "no_trade_in_window"
            except (requests.RequestException, ValueError, KeyError):
                exit_quote = None
                status = "error"
            exit_time, price = (str(exit_quote[0]), float(exit_quote[1])) if exit_quote else (None, None)
            updates.append((str(observed_at), status, exit_time, price,
                            "upbit_1m_trade" if exit_quote else None, ticker, signal_at))
        with connection:
            connection.executemany(
                "UPDATE entry_signals SET fallback_checked_at = ?, fallback_status = ?,"
                " exit_time = ?, exit_price = ?, exit_source = ?"
                " WHERE exchange = 'upbit' AND ticker = ? AND signal_at = ? AND exit_time IS NULL",
                updates,
            )


def prospective_entry_statistics(path, exchange):
    with closing(sqlite3.connect(path, timeout=15)) as connection:
        entries = pd.read_sql_query(
            "SELECT verdict, market_regime, fill_price, exit_price, exit_source, fallback_status"
            " FROM entry_signals WHERE exchange = ?",
            connection, params=(exchange,), dtype={"fill_price": "float64", "exit_price": "float64"},
        )
    entries["gross_pct"], entries["net_pct"] = entry_returns(entries.verdict, entries.fill_price, entries.exit_price)

    def summary(group):
        net = group.net_pct.dropna()
        return {"signals": len(group), "settled": len(net),
                "net_win_pct": float(100 * net.gt(0).mean()) if len(net) else None,
                "mean_net_pct": float(net.mean()) if len(net) else None}

    return {
        **summary(entries),
        "exit_sources": {str(source): int(count) for source, count in entries.exit_source.value_counts().items()},
        "fallback_status": {str(status): int(count) for status, count in entries.fallback_status.value_counts().items()},
        "by_regime": {name: summary(rows) for name, rows in entries.groupby("market_regime")},
        "by_side": {side: summary(rows) for side, rows in entries.groupby("verdict")},
    }
