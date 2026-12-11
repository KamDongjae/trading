"""Observe the public Binance order book before the modeled four-hour paper entry."""

from concurrent.futures import ThreadPoolExecutor
from math import isfinite

import pandas as pd
import requests

import score_entry_binance_candle_calibrated_sides_paper as sides
import score_entry_binance_candle_feed as feed
import score_entry_binance_candle_funding_paper_costs as funding
from score_entry_net_policy_audit import MIN_CALIBRATION, score_win_order


LIMIT = 20
BAND_BPS = 20
SCHEMA = """
CREATE TABLE IF NOT EXISTS calibrated_paper_order_book (
    revision TEXT NOT NULL,
    signal_at TEXT NOT NULL,
    contract TEXT NOT NULL,
    exchange_at TEXT NOT NULL,
    sealed_at TEXT NOT NULL,
    update_id INTEGER NOT NULL,
    best_bid REAL NOT NULL,
    best_ask REAL NOT NULL,
    spread_bps REAL NOT NULL,
    visible_bid_notional REAL NOT NULL,
    visible_ask_notional REAL NOT NULL,
    PRIMARY KEY (revision, signal_at, contract)
);
"""


def levels(raw, *, descending):
    values = [(float(price), float(quantity)) for price, quantity in raw]
    if (not 1 <= len(values) <= LIMIT
            or not all(isfinite(price) and isfinite(quantity) and price > 0 and quantity > 0 for price, quantity in values)
            or not all((left[0] > right[0]) if descending else (left[0] < right[0])
                       for left, right in zip(values, values[1:]))):
        raise ValueError("Invalid public order book levels")
    return values


def snapshot(raw):
    event, transaction, update = (int(raw[field]) for field in ("E", "T", "lastUpdateId"))
    if not 0 < transaction <= event or update <= 0:
        raise ValueError("Invalid public order book time or update ID")
    exchange_at = pd.to_datetime(event, unit="ms", utc=True).tz_convert("Asia/Seoul").tz_localize(None)
    bids = levels(raw["bids"], descending=True)
    asks = levels(raw["asks"], descending=False)
    bid, ask = bids[0][0], asks[0][0]
    if bid >= ask:
        raise ValueError("Crossed public order book")
    mid = (bid + ask) / 2
    band = BAND_BPS / 10_000
    visible_bid = sum(price * quantity for price, quantity in bids if price >= mid * (1 - band))
    visible_ask = sum(price * quantity for price, quantity in asks if price <= mid * (1 + band))
    spread = (ask - bid) / mid * 10_000
    if not all(isfinite(value) for value in (spread, visible_bid, visible_ask)):
        raise ValueError("Nonfinite public order book metrics")
    return exchange_at, update, bid, ask, spread, visible_bid, visible_ask


def fetch(contract):
    with requests.Session() as session:
        session.headers["Cache-Control"] = "no-cache"
        return feed.public(session, "/fapi/v1/depth", {"symbol": contract, "limit": LIMIT})


def publish(db, timing, signal, now, read):
    key = timing["revision"], signal.isoformat()
    parents = db.execute("""SELECT contract,fill_at,sealed_at FROM calibrated_paper_signal
                            WHERE signal_at=? AND revision IN (?,?) AND sealed_at IS NOT NULL""",
                         (key[1], *(sides.revision(key[0], side) for side in sides.SIDES))).fetchall()
    if len(parents) != len(sides.SIDES):
        return {"status": "no_paired_side_forecast"}
    fill = pd.Timestamp(parents[0]["fill_at"])
    if any(pd.Timestamp(row["fill_at"]) != fill for row in parents):
        raise ValueError("The paired forecasts must share a fill")
    last_seal = max(pd.Timestamp(row["sealed_at"]) for row in parents)
    contracts = sorted({row["contract"] for row in parents})
    saved = {row[0] for row in db.execute("SELECT contract FROM calibrated_paper_order_book WHERE revision=? AND signal_at=?", key)}
    missing = [contract for contract in contracts if contract not in saved]
    errors = {}
    if missing and last_seal <= now() < fill:
        readings = {}
        with ThreadPoolExecutor(max_workers=len(missing)) as workers:
            futures = {contract: workers.submit(read, contract) for contract in missing}
            for contract, future in futures.items():
                try:
                    reading = snapshot(future.result())
                    if last_seal <= reading[0] < fill:
                        readings[contract] = reading
                    else:
                        errors[contract] = "exchange_time_outside_prefill_window"
                except (requests.RequestException, OSError, KeyError, TypeError, ValueError, OverflowError, RuntimeError) as error:
                    errors[contract] = type(error).__name__
        if readings:
            with db:
                db.execute("BEGIN IMMEDIATE")
                checked = now()
                for contract, (exchange_at, *values) in readings.items():
                    sealed = max(checked, exchange_at)
                    if sealed >= fill:
                        errors[contract] = "missed_paper_fill"
                        continue
                    db.execute("INSERT OR IGNORE INTO calibrated_paper_order_book VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                               (*key, contract, exchange_at.isoformat(), sealed.isoformat(), *values))
                    saved.add(contract)
    elif missing:
        errors.update(dict.fromkeys(missing, "outside_publication_window"))
    status = "sealed_before_fill" if len(saved) == len(contracts) else "partial" if saved else "missed"
    return {"status": status, "requested_contracts": len(contracts), "sealed_contracts": len(saved), "missing": errors}


def summarize(db, timing, books, observed, scan):
    if set(books) != set(sides.SIDES):
        raise ValueError("Both directional books are needed to match public depth with its forecast")
    samples = pd.read_sql_query("""SELECT signal_at,contract,exchange_at,sealed_at AS book_sealed_at,spread_bps,
                                          visible_bid_notional,visible_ask_notional
                                   FROM calibrated_paper_order_book WHERE revision=?""", db, params=(timing["revision"],))
    for field in ("signal_at", "exchange_at", "book_sealed_at"):
        samples[field] = pd.to_datetime(samples[field], format="ISO8601")
    keys = ["signal_at", "contract"]
    parents = pd.concat([book[keys + ["timestamp", "sealed_at"]] for book in books.values()])
    matched = samples.merge(parents.drop_duplicates(), on=keys, how="left", validate="one_to_one")
    if not (matched.exchange_at.ge(matched.sealed_at) & matched.book_sealed_at.ge(matched.exchange_at)
            & matched.book_sealed_at.lt(matched.timestamp)).all():
        raise ValueError("Every depth observation must match a candidate after its seal and before its fill")

    categories = {}
    for side, book in books.items():
        booked = sides.study.AUDIT.BOOK(book.loc[book.probability.ge(timing["score_floor"])])
        outcomes = booked.merge(samples, on=keys, how="left", validate="one_to_one")
        for state, rows in outcomes.groupby("market_regime"):
            quoted = rows.loc[rows.exchange_at.notna()].copy()
            total = quoted.visible_bid_notional + quoted.visible_ask_notional
            sign = 1 if side == "LONG" else -1
            quoted["directional_imbalance"] = sign * (quoted.visible_bid_notional - quoted.visible_ask_notional) / total.where(total.gt(0))
            quoted["narrow_spread"] = -quoted.spread_bps
            quoted["visible_depth"] = total
            ranks = {}
            for field in ("directional_imbalance", "narrow_spread", "visible_depth"):
                paid = quoted.dropna(subset=[field, "net_pct"])
                feature_order = score_win_order(paid, field, ("block_start",))
                ranks[field] = {"verified_positions": len(paid),
                                "status": "observed" if len(paid) >= MIN_CALIBRATION and feature_order["win_loss_pairs"] else "insufficient_sample",
                                "original_score": score_win_order(paid, "probability", ("block_start",)), "order_book": feature_order}
            sample = funding.paper_position_sample(quoted, observed, len(quoted) == len(rows))
            sample["passes_55_and_positive_net_with_funding"] &= sides.study.frontier.robust_at_cost(quoted.dropna(subset=["net_pct"]))
            categories[f"{state}/{side}"] = {"eligible_positions": len(rows), "positions_with_order_book": len(quoted),
                                              "outcomes_with_order_book": sample, "win_loss_order": ranks}
    return {"status": "observing", "scan": scan, "levels_per_side": LIMIT, "mid_band_bps_per_side": BAND_BPS,
            "snapshots": len(samples), "signal_clocks": samples.signal_at.nunique(), "by_regime_side": categories}
