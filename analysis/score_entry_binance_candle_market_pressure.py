"""Seal closed-hour market pressure with the paired paper signal."""

import numpy as np
import pandas as pd

import score_entry_binance_candle_calibrated_sides_paper as sides
import score_entry_binance_candle_funded_breadth_recovery as breadth
import score_entry_binance_candle_funding_paper_costs as funding


FIELDS = ["market_change_1h", "market_change_4h", "breadth_change_4h"]
SCHEMA = """
CREATE TABLE IF NOT EXISTS calibrated_paper_market_pressure (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    sealed_at TEXT NOT NULL,
    market_regime TEXT NOT NULL,
    market_change_1h REAL NOT NULL,
    market_change_4h REAL NOT NULL,
    breadth_change_4h REAL NOT NULL,
    PRIMARY KEY (revision, signal_at)
);
"""


def classify(rows, observed):
    sign = np.where(rows.verdict.eq("LONG"), 1., -1.)
    trend = (sign * rows.market_change_4h).gt(0.)
    pressure = (sign * rows.market_change_1h).gt(0.) & (sign * rows.breadth_change_4h).gt(0.)
    return np.select([~observed, trend & pressure, trend, pressure],
                     ["unknown", "trend_confirmed", "trend_not_confirmed", "reversal_pressure"], default="no_support")


def snapshot(context, *, closed):
    clock = pd.date_range(end=closed, periods=5, freq="h")
    rows = context.reindex(clock)
    if rows[["bull", "bear", "median1", "market_r4"]].isna().any(axis=None):
        return None
    bias = (rows.bull - rows.bear) / (rows.bull + rows.bear).replace(0, np.nan)
    bias = bias.fillna(0.)
    last = rows.iloc[-1]
    return {"market_regime": last.market_regime, "market_change_1h": float(last.median1), "market_change_4h": float(last.market_r4),
            "breadth_change_4h": float(bias.iloc[-1] - bias.iloc[0])}


def read_closed(frames, signal):
    closed = signal - pd.Timedelta(hours=1)
    recent = pd.date_range(end=closed, periods=5, freq="h")
    points = []
    for ticker in breadth.UNIVERSE:
        bars = frames.get(ticker)
        if bars is None or bars.empty:
            continue
        rows = breadth.hourly_features(bars.loc[:closed].asfreq("h")).reindex(recent)
        valid = rows[["close", "atr_pct"]].notna().all(axis=1)
        points.append(rows.assign(ts=recent, price_matches=valid))
    if not points:
        return None
    values = pd.concat(points, ignore_index=True)
    participants = values.loc[values.price_matches].groupby("ts").size()
    context = breadth.rotation.ARCHIVE.market_states(values).where(participants.ge(18))
    return snapshot(context, closed=closed)


def publish(db, timing, signal, reading, now):
    if reading is None:
        return "incomplete_closed_market_history"
    key = timing["revision"], signal.isoformat()
    existing = db.execute("SELECT 1 FROM calibrated_paper_market_pressure WHERE revision=? AND signal_at=?", key).fetchone()
    if existing is not None:
        return "sealed_before_fill"
    base = db.execute("""SELECT max(sealed_at) AS sealed_at,fill_at,count(*) AS sides
                         FROM calibrated_paper_signal WHERE signal_at=? AND revision IN (?,?) AND sealed_at IS NOT NULL
                           AND market_regime=? GROUP BY fill_at""",
                      (key[1], *(sides.revision(key[0], side) for side in sides.SIDES), reading["market_regime"])).fetchone()
    if base is None or base["sides"] != 2:
        return "no_paired_side_forecast"
    if not np.isfinite([reading[key] for key in FIELDS]).all():
        raise ValueError("The market phase needs a finite closed-hour and breadth record")
    with db:
        db.execute("BEGIN IMMEDIATE")
        stamp = max(now(), pd.Timestamp(base["sealed_at"]))
        if stamp >= pd.Timestamp(base["fill_at"]):
            return "missed_paper_fill"
        db.execute("INSERT OR IGNORE INTO calibrated_paper_market_pressure VALUES (?,?,?,?,?,?,?)",
                   (*key, stamp.isoformat(), reading["market_regime"], *(reading[field] for field in FIELDS)))
    return "sealed_before_fill"


def summarize(db, timing, books, observed, status):
    if set(books) != set(sides.SIDES):
        raise ValueError("Both directional books are required to summarize market pressure")
    samples = pd.read_sql_query("""SELECT signal_at,market_regime,sealed_at AS pressure_sealed_at,
                                          market_change_1h,market_change_4h,breadth_change_4h
                                   FROM calibrated_paper_market_pressure WHERE revision=?""", db, params=(timing["revision"],))
    for field in ("signal_at", "pressure_sealed_at"):
        samples[field] = pd.to_datetime(samples[field], format="ISO8601")
    categories = {}
    for side, book in books.items():
        paired = book.merge(samples, on=["signal_at", "market_regime"], validate="one_to_one")
        if (len(paired) != len(samples) or not paired.pressure_sealed_at.ge(paired.sealed_at).all()
                or not paired.pressure_sealed_at.lt(paired.timestamp).all()):
            raise ValueError("Every market phase must match both candidates sealed before the same fill")
        eligible = paired.loc[paired.probability.ge(timing["score_floor"])].copy()
        eligible["pressure_phase"] = classify(eligible, pd.Series(True, index=eligible.index))
        for state, rows in eligible.groupby("market_regime"):
            baseline = sides.study.AUDIT.BOOK(rows)
            candidate = sides.study.AUDIT.BOOK(rows.loc[rows.pressure_phase.ne("trend_not_confirmed")])
            selected = funding.paper_position_sample(candidate, observed, True)
            selected["passes_55_and_positive_net_with_funding"] &= sides.study.frontier.robust_at_cost(
                candidate.dropna(subset=["net_pct"]))
            categories[f"{state}/{side}"] = {"at_55": funding.paper_position_sample(baseline, observed, True),
                                              "exclude_unconfirmed_trend": selected}
    return {"status": "observing", "scan": status, "paired_pressure_clocks": len(samples), "by_regime_side": categories}
