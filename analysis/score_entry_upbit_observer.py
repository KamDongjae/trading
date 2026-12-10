"""Capture Upbit's existing entry score and its official 4h outcome before model selection."""
from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd

from score_entry_context import entry_returns, five_regimes, prefill_opportunities
from score_entry_net_policy_audit import ROOT, STATES, kst_now, observed_target, prospective_score_readback
from score_entry_signal_online import PUBLICATION_WINDOW, recent_market
from score_prediction_journal import ENTRY_SCHEMA, record_entry_signals, recover_upbit_exits
from simulation_review import write_json

REPORT = ROOT / "results/score_entry_shadow_upbit_baseline.json"
JOURNAL = REPORT.with_suffix(".sqlite")


def initialize(connection, observed):
    connection.execute(ENTRY_SCHEMA)
    columns = {column[1] for column in connection.execute("PRAGMA table_info(entry_signals)")}
    if "incumbent_score" not in columns:
        connection.execute("ALTER TABLE entry_signals ADD COLUMN incumbent_score REAL")
    connection.execute("CREATE TABLE IF NOT EXISTS observer_start (started_at TEXT PRIMARY KEY)")
    connection.execute(
        "INSERT INTO observer_start SELECT ? WHERE NOT EXISTS (SELECT 1 FROM observer_start)", (str(observed),),
    )
    return pd.Timestamp(connection.execute("SELECT MIN(started_at) FROM observer_start").fetchone()[0])


def prepare_quotes(market, observed, publication, started):
    alive, capture = prefill_opportunities(market, observed, publication, started, PUBLICATION_WINDOW)
    quotes = market[["timestamp", "ticker", "price", "verdict"]].rename(
        columns={"timestamp": "quote_time", "price": "quote_price"}
    )
    quotes["logged_entry_signal"] = alive
    quotes["market_regime"] = five_regimes(market)
    scores = market.loc[alive, "long_score"].where(market.loc[alive, "verdict"].eq("LONG"), market.loc[alive, "short_score"])
    return quotes, scores, capture


def record(connection, market, observed, publication, started):
    quotes, scores, capture = prepare_quotes(market, observed, publication, started)
    record_entry_signals(connection, "upbit", quotes, observed, publication, started)
    entries = quotes.loc[scores.index]
    connection.executemany(
        "UPDATE entry_signals SET incumbent_score=? WHERE exchange='upbit' AND signal_at=? AND ticker=? "
        "AND published_at=? AND incumbent_score IS NULL",
        ((float(score) if pd.notna(score) else None, str(row.quote_time), row.ticker, str(publication))
         for row, score in zip(entries.itertuples(index=False), scores)),
    )
    return capture


def summarize(connection):
    data = pd.read_sql_query(
        "SELECT signal_at, verdict, market_regime, fill_time, fill_price, exit_time, exit_price, exit_source, "
        "published_at, fallback_status, incumbent_score FROM entry_signals WHERE exchange='upbit'",
        connection, dtype={"fill_price": "float64", "exit_price": "float64", "incumbent_score": "float64"},
    )
    _, data["net_pct"] = entry_returns(data.verdict, data.fill_price, data.exit_price)
    fill = pd.to_datetime(data.fill_time, format="mixed")
    published = pd.to_datetime(data.published_at, format="mixed")
    completed = data.net_pct.notna()
    signal = pd.to_datetime(data.signal_at, format="mixed")
    selected = data.loc[completed & published.lt(fill)].assign(
        cost_win_probability=np.nan, decision_period=signal.dt.floor("3D"), regime=data.market_regime,
    )
    return {
        "published": len(data), "settled": int(completed.sum()), "pre_entry_settled": len(selected),
        "after_entry_settled": int((completed & published.ge(fill)).sum()),
        "unresolved_exit_after_fill": int((fill.notna() & ~completed).sum()),
        "source_counts": selected.exit_source.dropna().value_counts().to_dict(),
        "official_fallback": data.fallback_status.dropna().value_counts().to_dict(),
        "incumbent_4h": observed_target(selected.net_pct),
        "incumbent_score_alignment": prospective_score_readback(selected)["incumbent"],
        "by_regime": {
            state: observed_target(selected.loc[selected.market_regime.eq(state), "net_pct"]) for state in STATES
        },
    }


def refresh():
    now = kst_now()
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(JOURNAL, timeout=15)) as connection, connection:
        started = initialize(connection, now)
    market = recent_market(now, "upbit")
    publication = kst_now()
    with closing(sqlite3.connect(JOURNAL, timeout=15)) as connection, connection:
        capture = record(connection, market, now, publication, started)
    recover_upbit_exits(JOURNAL, now, started)
    with closing(sqlite3.connect(JOURNAL, timeout=15)) as connection:
        results = summarize(connection)
    report = {
        "venue": "upbit", "status": "baseline_observation", "started_at_kst": started.isoformat(),
        "published_at_kst": publication.isoformat(),
        "latest_market_snapshot_kst": market.timestamp.max().isoformat() if not market.empty else None,
        "prospective": results, "capture_audit": capture,
    }
    write_json(REPORT, report)
    print(publication.isoformat(), "Upbit", results["published"], results["pre_entry_settled"], flush=True)


if __name__ == "__main__":
    try:
        refresh()
    except OSError as error:
        if "Collector" not in str(error):
            raise
        print(f"Skipping this poll: {error}", flush=True)
