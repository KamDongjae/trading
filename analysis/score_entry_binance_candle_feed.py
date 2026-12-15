"""Refresh the frozen candle study from closed public Binance USDT-M bars."""
import argparse
from contextlib import closing
import hashlib
import inspect
import json
import os
import sqlite3

import joblib
import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_forward as forward
from score_entry_net_policy_audit import STATES, kst_now, observed_target, score_win_order
from simulation_review import write_json


study = forward.study
archive = study.archive
backtest = archive.v3
history_source = archive.ROOT / "history_binance"
candle_delta = archive.CACHE / "binance_candle_forward_delta.joblib"
parity_report = archive.ROOT / "results/score_entry_binance_candle_feed_parity.json"
feed_report = archive.ROOT / "results/score_entry_binance_candle_feed.json"
publication_db = feed_report.with_suffix(".sqlite")
API = "https://fapi.binance.com"
HOUR = pd.Timedelta(hours=1)
QUOTES = ["open", "high", "low", "close", "volume", "value"]
FLOW_COLUMN = "taker_buy_value"
KEY = ["timestamp", "ticker", "setup", "verdict"]


def metadata():
    catalog = json.loads((history_source / "_symbols.json").read_text(encoding="utf-8-sig"))
    subtypes = json.loads((history_source / "_subtypes.json").read_text(encoding="utf-8-sig"))
    onboard = {record["coin"]: pd.to_datetime(int(record["onboard"]), unit="ms") + pd.Timedelta(hours=9)
               for record in catalog.values() if record.get("onboard")}
    memes = {ticker for ticker, tags in subtypes.items() if any("meme" in str(tag).lower() for tag in tags)}
    return catalog, onboard, memes


def test_panel(frames, onboard, memes, start, last):
    full_start = min(frame.index.min() for frame in frames.values()).normalize()
    history = {ticker: frame.loc[start.normalize() - pd.Timedelta(days=40):last]
               for ticker, frame in frames.items()}
    daily = backtest.b4.daily_metrics({ticker: frame for ticker, frame in history.items() if not frame.empty})
    universe_age = {ticker: onboard.get(ticker, full_start) for ticker in history}
    universe = backtest.b8.band_universe(daily, universe_age, memes, *backtest.FULL)
    eligible = {ticker for coins in universe.values() for ticker in coins}
    blocks = []
    for ticker in sorted(eligible):
        frame = frames[ticker].loc[:last]
        recent = frame.loc[start - pd.Timedelta(hours=169):]
        if recent.empty:
            continue
        observations = backtest.b11.pm.build_features(recent)
        candidates = observations.loc[(observations.index >= start) & ~observations._stale]
        present = backtest.b3.membership_mask(candidates.index, np.repeat(ticker, len(candidates)), universe)
        selected = candidates.loc[present, ["p", "atr_pct", "r168"]].astype("float32").copy()
        if selected.empty:
            continue
        selected["age_d"] = ((selected.index - onboard.get(ticker, frame.index.min())).total_seconds() / 86400).astype("float32")
        selected["ticker"] = ticker
        tape = study.add_readback(frame, pd.DatetimeIndex(selected.index, name="ts"))
        combined = selected.join(tape, validate="one_to_one").rename_axis("ts").reset_index()
        blocks.append(combined)
    rows = pd.concat(blocks, ignore_index=True).sort_values(["ticker", "ts"]).reset_index(drop=True)
    rows["price_matches"] = np.isclose(rows.p, rows.quote_close, rtol=2e-6, atol=0)
    states = archive.market_states(rows)
    rows = rows.join(states[["market_regime", "market_r4"]], on="ts")
    rows["market_regime"] = rows.market_regime.fillna("unknown")
    rows["ema_breadth"] = rows.ts.map((states.bull - states.bear) / (states.bull + states.bear).replace(0, np.nan))
    return rows, states


def candidate_rows(rows, states):
    allowed = (rows.age_d.ge(600) & rows.atr_pct.gt(0.) & rows.atr_pct.lt(3.) & rows.r168.lt(50.) & rows.price_matches
               & rows.market_regime.ne("unknown"))
    previous = rows.groupby("ticker", sort=False).ts.shift()
    contiguous = rows.ts.sub(previous).eq(HOUR) & rows.price_matches.groupby(rows.ticker, sort=False).shift(fill_value=False)
    parts = []
    for direction in ("LONG", "SHORT"):
        features = study.indicators(rows, states, direction)
        for name, condition in study.signal_mask(features).items():
            ongoing = condition.groupby(rows.ticker, sort=False).shift(fill_value=False)
            offered = features.loc[condition & ~ongoing & contiguous & allowed].assign(verdict=direction, setup=name)
            gap = offered.groupby("ticker", sort=False).ts.diff()
            ready = offered.loc[gap.isna() | gap.ge(archive.COOLDOWN)].copy()
            ready["timestamp"] = ready.ts + HOUR
            ready["complete_at"] = ready.timestamp + 4 * HOUR
            ready["block_start"] = ready.timestamp.dt.to_period("M").dt.start_time
            _, ready["net_pct"] = archive.entry_returns(ready.verdict, ready.fill_price, ready.exit_price)
            for state in archive.STATES:
                if state != "unknown":
                    ready[f"state_{state}"] = ready.market_regime.eq(state).astype(int)
            parts.append(ready[[*KEY, "complete_at", "block_start", "net_pct", "market_regime", *study.FEATURES]])
    return pd.concat(parts, ignore_index=True)


def build_recipe():
    sources = (test_panel, candidate_rows, backtest.b2.load_dir, backtest.b3.membership_mask, backtest.b4.daily_metrics,
               backtest.b8.band_universe, backtest.b11.pm.build_features)
    return hashlib.sha256(repr((forward.signal_recipe(), [inspect.getsource(f) for f in sources])).encode()).hexdigest()


def verify_parity(frames, onboard, memes, saved):
    # Determine the overlap from archived symbol coverage, independently of scores or returns.
    start = pd.Timestamp("2026-12-05")
    begin = pd.Timestamp("2026-12-07")
    anchor_end = pd.Timestamp("2026-12-09 16:00")
    inputs = pd.read_pickle(study.holdout.FORECAST_2026)[["ts", "ticker"]]
    inputs = inputs.loc[inputs.ts.between(start, anchor_end)]
    candles, states = test_panel(frames, onboard, memes, start, anchor_end)
    expected_hours = pd.date_range(start, anchor_end, freq="h")
    per_hour = inputs.groupby("ts").ticker.nunique().reindex(expected_hours, fill_value=0)
    reconstructed = candles.groupby("ts").ticker.nunique().reindex(expected_hours, fill_value=0)
    incomplete = per_hour.loc[per_hour.lt(reconstructed)]
    end = incomplete.index.min() + HOUR if len(incomplete) else anchor_end - 3 * HOUR
    if end <= begin:
        raise ValueError("The archive has no contiguous complete-market interval for the parity check")
    archive_keys = inputs.loc[inputs.ts + HOUR < end].sort_values(["ts", "ticker"]).reset_index(drop=True)
    feed_keys = candles.loc[candles.ts + HOUR < end, ["ts", "ticker"]].sort_values(["ts", "ticker"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(feed_keys, archive_keys, check_dtype=False)
    candidate = candidate_rows(candles, states)
    actual = candidate.loc[candidate.timestamp.between(begin, end, inclusive="left") & candidate.net_pct.notna()]
    expected = joblib.load(study.CACHE)["rows"]
    expected = expected.loc[expected.timestamp.between(begin, end, inclusive="left")]
    columns = [*KEY, "market_regime", "net_pct", *study.FEATURES]
    actual = actual[columns].sort_values(KEY).reset_index(drop=True)
    expected = expected[columns].sort_values(KEY).reset_index(drop=True)
    if expected.empty:
        raise ValueError("The original price-only study cache has no observations in the fixed parity interval")
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-8, atol=1e-8)
    p_actual = study.score(actual, saved["models"]).probability
    p_expected = study.score(expected, saved["models"]).probability
    np.testing.assert_allclose(p_actual, p_expected, rtol=1e-9, atol=1e-10)
    proof = {"status": "matched", "adapter_recipe": build_recipe(), "frozen_revision": saved["report"]["revision"],
             "verified_at_kst": kst_now().isoformat(), "signal_start_kst": begin.isoformat(),
             "signal_end_exclusive_kst": end.isoformat(), "matched_input_rows": len(archive_keys),
             "matched_signals": len(actual), "partial_archive_hours_excluded": len(incomplete),
             "first_partial_bar_kst": incomplete.index.min().isoformat() if len(incomplete) else None,
             "first_partial_bar_symbols": int(incomplete.iloc[0]) if len(incomplete) else None}
    write_json(parity_report, proof)
    print("Exact archive parity", len(actual), flush=True)
    return proof


def public(session, resource, params=None):
    response = session.get(API + resource, params=params, timeout=(6, 12))
    response.raise_for_status()
    used = int(response.headers.get("X-MBX-USED-WEIGHT-1M", 0))
    if used >= 1800:
        raise RuntimeError(f"Binance used request weight {used}; the research feed will resume next run")
    return response.json()


def milliseconds(timestamp):
    return timestamp.tz_localize("Asia/Seoul").value // 1_000_000


def fetch_bars(session, symbol, start, end, *, with_flow=False):
    parts = []
    for first in pd.date_range(start, end, freq="72h"):
        last = min(first + 71 * HOUR, end)
        raw = public(session, "/fapi/v1/klines", {"symbol": symbol, "interval": "1h", "limit": 72,
                                                   "startTime": milliseconds(first), "endTime": milliseconds(last + HOUR) - 1})
        if with_flow:
            if any(len(entry) < 11 or int(entry[6]) != int(entry[0]) + 3_599_999 for entry in raw):
                raise ValueError(f"Incomplete or unclosed Binance flow candles for {symbol}")
            data = pd.DataFrame([(*entry[:6], entry[7], entry[10]) for entry in raw], columns=["ms", *QUOTES, FLOW_COLUMN])
        else:
            data = pd.DataFrame([(*entry[:6], entry[7]) for entry in raw], columns=["ms", *QUOTES])
        date = pd.DatetimeIndex(pd.to_datetime(data.pop("ms").astype("int64"), unit="ms") + pd.Timedelta(hours=9))
        if not date.as_unit("us").equals(pd.date_range(first, last, freq="h").as_unit("us")):
            raise ValueError(f"Incomplete or unclosed Binance hourly candles for {symbol}")
        parts.append(data.set_axis(date).astype(float))
    return pd.concat(parts)


def save_delta(frames):
    candle_delta.parent.mkdir(parents=True, exist_ok=True)
    temp = candle_delta.with_name(f"{candle_delta.name}.{os.getpid()}.tmp")
    joblib.dump(frames, temp, compress=3)
    temp.replace(candle_delta)


def refresh_candles(frames, catalog, onboard, memes):
    delta = joblib.load(candle_delta) if candle_delta.is_file() else {}
    with requests.Session() as session:
        current = pd.to_datetime(int(public(session, "/fapi/v1/time")["serverTime"]), unit="ms") + pd.Timedelta(hours=9)
        now = min(kst_now(), current)
        end = now.floor("h") - HOUR
        active = {record["symbol"] for record in public(session, "/fapi/v1/exchangeInfo")["symbols"]
                  if record.get("quoteAsset") == "USDT" and record.get("contractType") == "PERPETUAL"
                  and record.get("status") == "TRADING"}
        refresh = {symbol: record["coin"] for symbol, record in catalog.items() if symbol in active
                   and record["coin"] in onboard and record["coin"] not in memes
                   and record["coin"] not in backtest.b3.STABLES and not backtest.b3.is_multiplier(record["coin"])
                   and onboard[record["coin"]] <= end - pd.Timedelta(days=backtest.b4.AGE_D)}
        changed = 0
        try:
            for symbol, ticker in refresh.items():
                saved = delta.get(ticker)
                if ticker not in frames:
                    if saved is None:
                        saved = fetch_bars(session, symbol, end - pd.Timedelta(days=40), end)
                        delta[ticker] = saved
                        changed += 1
                    frames[ticker] = saved
                last = frames[ticker].index.max() if saved is None else max(frames[ticker].index.max(), saved.index.max())
                if last >= end:
                    continue
                new = fetch_bars(session, symbol, last + HOUR, end)
                delta[ticker] = new if saved is None else pd.concat([saved, new]).sort_index()
                changed += 1
        finally:
            if changed:
                save_delta(delta)
    for ticker, supplement in delta.items():
        if ticker in frames:
            old = frames[ticker]
            frames[ticker] = pd.concat([old, supplement.loc[supplement.index > old.index.max()]])
    return end, now, len(refresh), changed


def execution_quotes(frames, ticker, started):
    bars = frames.get(ticker)
    if bars is None:
        return np.nan, np.nan
    candles = bars.reindex(pd.date_range(started, periods=4, freq="h"))[["open", "close", "volume"]]
    if not (candles.gt(0) & np.isfinite(candles)).all().all():
        return np.nan, np.nan
    return float(candles.open.iat[0]), float(candles.close.iat[-1])


def published_execution(recorded, frames, observed_at, threshold):
    published = pd.to_datetime(recorded.published_at, format="ISO8601")
    # Require the score before the next open and exclude earlier signals first seen in a later scan.
    fresh = recorded.loc[published.ge(recorded.timestamp) & published.lt(recorded.timestamp + HOUR)].copy()
    fresh["timestamp"] += HOUR
    fresh["complete_at"] = fresh.timestamp + 4 * HOUR
    due = fresh.loc[fresh.complete_at.le(observed_at)].copy()
    quotes = pd.DataFrame([execution_quotes(frames, row.ticker, row.timestamp) for row in due.itertuples(index=False)],
                          columns=["entry", "exit"], index=due.index, dtype=float)
    _, due["net_pct"] = archive.entry_returns(due.verdict, quotes.entry, quotes.exit)
    known = due.loc[due.net_pct.notna()]
    accepted = known.loc[known.probability.ge(threshold)]
    pending = fresh.loc[fresh.complete_at.gt(observed_at)]
    return {"modeled_execution": "first_hour_open_strictly_after_score_publication_hold_4h",
            "sealed_in_signal_hour": len(fresh), "excluded_outside_signal_hour": len(recorded) - len(fresh),
            "settled": len(known), "due_missing_quotes": len(due) - len(known), "pending": len(pending),
            "pending_55": int(pending.probability.ge(threshold).sum()), "all_outcomes": observed_target(known.net_pct),
            "accepted_55": observed_target(accepted.net_pct),
            "one_position_55": observed_target(study.holdout.disjoint(accepted).net_pct),
            "accepted_55_by_regime": {state: observed_target(accepted.loc[accepted.market_regime.eq(state), "net_pct"])
                                      for state in STATES if state != "unknown"},
            "score_order": score_win_order(known, "probability", (*study.CONTEXT, "block_start"))}


def settle_recorded(journal, frames, revision, observed_at):
    due = journal.execute("""
        SELECT signal_at, ticker, setup, verdict FROM paper_score
        WHERE revision=? AND complete_at<=? AND net_pct IS NULL
    """, (revision, observed_at.isoformat())).fetchall()
    verified = []
    for signal_at, ticker, setup, verdict in due:
        entry, exit_ = execution_quotes(frames, ticker, pd.Timestamp(signal_at))
        if np.isfinite(entry):
            verified.append((signal_at, ticker, setup, verdict, entry, exit_))
    if verified:
        prices = pd.DataFrame(verified, columns=["signal_at", "ticker", "setup", "verdict", "entry", "exit"])
        _, prices["net"] = archive.entry_returns(prices.verdict, prices.entry, prices.exit)
        journal.executemany("""
            UPDATE paper_score SET net_pct=?
            WHERE revision=? AND signal_at=? AND ticker=? AND setup=? AND verdict=? AND net_pct IS NULL
        """, [(row.net, revision, row.signal_at, row.ticker, row.setup, row.verdict)
              for row in prices.itertuples(index=False)])


def record_pre_settlement(scored, frames, plan, observed_at):
    revision = plan["revision"]
    with closing(sqlite3.connect(publication_db, timeout=30)) as journal, journal:
        journal.execute("""
            CREATE TABLE IF NOT EXISTS paper_score (
                revision TEXT NOT NULL, signal_at TEXT NOT NULL, ticker TEXT NOT NULL,
                setup TEXT NOT NULL, verdict TEXT NOT NULL, regime TEXT NOT NULL,
                published_at TEXT NOT NULL, complete_at TEXT NOT NULL, probability REAL NOT NULL,
                net_pct REAL, PRIMARY KEY (revision, signal_at, ticker, setup, verdict)
            )
        """)
        journal.execute("BEGIN IMMEDIATE")
        published_at = kst_now()
        current = scored.loc[scored.complete_at.gt(published_at)]
        journal.executemany("""
            INSERT OR IGNORE INTO paper_score (revision, signal_at, ticker, setup, verdict, regime,
                                                published_at, complete_at, probability)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [(revision, row.timestamp.isoformat(), row.ticker, row.setup, row.verdict, row.market_regime,
               published_at.isoformat(), row.complete_at.isoformat(), float(row.probability))
              for row in current.itertuples(index=False)])
        journal.commit()
        settle_recorded(journal, frames, revision, observed_at)
        recorded = pd.read_sql_query("""
            SELECT signal_at, complete_at, published_at, ticker, setup, verdict, regime AS market_regime, probability, net_pct
            FROM paper_score WHERE revision=?
        """, journal, params=(revision,))
    recorded["timestamp"] = pd.to_datetime(recorded.signal_at, format="ISO8601")
    recorded["complete_at"] = pd.to_datetime(recorded.complete_at, format="ISO8601")
    recorded["block_start"] = recorded.timestamp.dt.to_period("M").dt.start_time
    known = recorded.loc[recorded.net_pct.notna()]
    accepted = known.loc[known.probability.ge(plan["threshold"])]
    missing = recorded.net_pct.isna() & recorded.complete_at.le(observed_at)
    return {"published": len(recorded), "settled": len(known), "due_missing_quotes": int(missing.sum()),
            "all_outcomes": observed_target(known.net_pct), "accepted_55": observed_target(accepted.net_pct),
            "up_long_breakout_55": observed_target(forward.rising_long_breakouts(accepted).net_pct),
            "one_position_55": observed_target(study.holdout.disjoint(accepted).net_pct),
            "after_publication_open": published_execution(recorded, frames, observed_at, plan["threshold"]),
            "score_order": score_win_order(known, "probability", (*study.CONTEXT, "block_start"))}


def forward_metrics(saved, frames, onboard, memes, end, now, *, publish=False, raw_candidates=None):
    plan = saved["report"]
    registered = pd.Timestamp(plan["registered_at_kst"])
    future = {"status": "awaiting_new_candles", "modeled_execution": "next_hour_open_with_fixed_costs",
              "observed_at_kst": now.isoformat(), "last_closed_hour_start_kst": end.isoformat(), "frozen": plan,
              "scored_signals": 0, "scored_settled": 0, "accepted_55": observed_target(pd.Series(dtype=float)),
              "up_long_breakout_55": observed_target(pd.Series(dtype=float))}
    if end + HOUR <= registered:
        return future
    if raw_candidates is None:
        panel, states = test_panel(frames, onboard, memes, registered.floor("h") - 12 * HOUR, end)
        raw_candidates = candidate_rows(panel, states)
    raw = raw_candidates
    raw = raw.loc[raw.timestamp.gt(registered) & raw.timestamp.le(now)].reset_index(drop=True)
    scored = study.score(raw, saved["models"])
    settled = scored.loc[scored.complete_at.le(now) & scored.net_pct.notna()]
    accepted = settled.loc[settled.probability.ge(plan["threshold"])]
    publications = {"pre_settlement": record_pre_settlement(scored, frames, plan, now)} if publish else {}
    return {**future, **publications, "status": "collecting" if len(settled) else "awaiting_settled_signals",
            "scored_signals": len(scored), "scored_settled": len(settled),
            "pending_55": int((scored.probability.ge(plan["threshold"]) & scored.complete_at.gt(now)).sum()),
            "accepted_55": observed_target(accepted.net_pct),
            "up_long_breakout_55": observed_target(forward.rising_long_breakouts(accepted).net_pct),
            "one_position_55": observed_target(study.holdout.disjoint(accepted).net_pct),
            "score_order": score_win_order(settled, "probability", (*study.CONTEXT, "block_start"))}


def agreement_metrics(plan, frames, observed_at):
    columns = ["signal_at", "complete_at", "published_at", "ticker", "setup", "verdict", "market_regime", "probability",
               "net_pct", "extended_net"]
    joined = pd.DataFrame(columns=columns)
    if publication_db.is_file():
        with closing(sqlite3.connect(publication_db.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)) as journal:
            joined = pd.read_sql_query("""
                SELECT a.signal_at, a.complete_at, a.ticker, a.setup, a.verdict, a.regime AS market_regime,
                       max(a.published_at,b.published_at) AS published_at,
                       min(a.probability,b.probability) AS probability, a.net_pct, b.net_pct AS extended_net
                FROM paper_score AS a JOIN paper_score AS b
                  ON b.revision=? AND a.signal_at=b.signal_at AND a.ticker=b.ticker AND a.setup=b.setup
                 AND a.verdict=b.verdict AND a.regime=b.regime AND a.complete_at=b.complete_at
                WHERE a.revision=? AND a.signal_at>?
                  AND a.published_at<a.complete_at AND b.published_at<b.complete_at
            """, journal, params=(plan["extended_revision"], plan["original_revision"], plan["registered_at_kst"]))
    joined["timestamp"] = pd.to_datetime(joined.signal_at, format="ISO8601")
    joined["complete_at"] = pd.to_datetime(joined.complete_at, format="ISO8601")
    joined["block_start"] = joined.timestamp.dt.to_period("M").dt.start_time
    complete = joined.loc[joined.complete_at.le(observed_at)].dropna(subset=["net_pct", "extended_net"])
    parity = np.isclose(complete.net_pct.astype(float), complete.extended_net.astype(float), rtol=1e-9, atol=1e-9)
    known = complete.loc[parity]
    accepted = known.loc[known.probability.ge(plan["threshold"])]
    pending = joined.complete_at.gt(observed_at) & joined.probability.ge(plan["threshold"])
    status = "collecting" if len(known) else "awaiting_settlement" if len(joined) else "awaiting_joint_publications"
    return {"status": status, "observed_at_kst": observed_at.isoformat(), "plan": plan, "both_published": len(joined),
            "both_settled": len(known), "pending_55": int(pending.sum()), "settlement_disagreements": int((~parity).sum()),
            "accepted_55": observed_target(accepted.net_pct), "one_position_55": observed_target(study.holdout.disjoint(accepted).net_pct),
            "up_long_breakout_55": observed_target(forward.rising_long_breakouts(accepted).net_pct),
            "after_publication_open": published_execution(joined, frames, observed_at, plan["threshold"]),
            "score_order": score_win_order(known, "probability", (*study.CONTEXT, "block_start"))}


def compare_forward(saved, frames, onboard, memes, end, now):
    original = saved["report"]
    registered = pd.Timestamp(original["registered_at_kst"])
    raw = None
    if end + HOUR > registered:
        panel, states = test_panel(frames, onboard, memes, registered.floor("h") - 12 * HOUR, end)
        raw = candidate_rows(panel, states)
    report = forward_metrics(saved, frames, onboard, memes, end, now, publish=True, raw_candidates=raw)
    if forward.EXTENDED_BUNDLE.is_file():
        try:
            extended = joblib.load(forward.EXTENDED_BUNDLE)
            plan = extended["report"]
            same = ("signal_recipe", "threshold", "fee_per_side", "slippage_per_side")
            if (plan["reference_revision"] != original["revision"] or extended["features"] != saved["features"]
                    or any(plan[key] != original[key] for key in same) or pd.Timestamp(plan["registered_at_kst"]) < registered):
                raise ValueError("The extended comparison does not match the frozen input, cost or registration policy")
            report["extended_training_trial"] = forward_metrics(extended, frames, onboard, memes, end, now,
                                                                 publish=True, raw_candidates=raw)
        except (KeyError, ValueError, RuntimeError, sqlite3.Error, OSError) as error:
            report["extended_training_trial"] = {"status": "unavailable", "failure": str(error)}
    if forward.AGREEMENT_PLAN.is_file():
        try:
            plan = joblib.load(forward.AGREEMENT_PLAN)
            challenger = report["extended_training_trial"]["frozen"]
            if ((plan["original_revision"], plan["extended_revision"]) != (original["revision"], challenger["revision"])
                    or plan["threshold"] != original["threshold"]):
                raise ValueError("Active score revisions differ from the registered agreement trial")
            report["agreement_trial"] = agreement_metrics(plan, frames, now)
        except (KeyError, ValueError, RuntimeError, sqlite3.Error, OSError) as error:
            report["agreement_trial"] = {"status": "unavailable", "failure": str(error)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare the candle adapter with the original historical rows")
    args = parser.parse_args()
    saved = forward.freeze()
    if saved["report"]["signal_recipe"] != forward.signal_recipe():
        raise ValueError("Frozen candle-score recipe has changed")
    if (saved["report"]["fee_per_side"], saved["report"]["slippage_per_side"]) != (archive.FEE, archive.SLIP):
        raise ValueError("Candle feed costs differ from the frozen comparison")
    with threadpool_limits(limits=4):
        catalog, onboard, memes = metadata()
        frames = backtest.b2.load_dir(history_source, "binance_*_1h.csv")
        if args.verify:
            verify_parity(frames, onboard, memes, saved)
            return
        proof = json.loads(parity_report.read_text(encoding="utf-8-sig"))
        if proof["adapter_recipe"] != build_recipe() or proof["frozen_revision"] != saved["report"]["revision"]:
            raise ValueError("The current candle recipe differs from the verified comparison")
        try:
            end, now, tracked, changed = refresh_candles(frames, catalog, onboard, memes)
            report = compare_forward(saved, frames, onboard, memes, end, now)
        except (OSError, ValueError, RuntimeError, sqlite3.Error, requests.RequestException) as error:
            prior = json.loads(feed_report.read_text(encoding="utf-8-sig")) if feed_report.is_file() else {}
            previous_ok = prior.get("last_successful_observation_kst", prior.get("observed_at_kst"))
            write_json(feed_report, {**prior, "status": "feed_unavailable", "observed_at_kst": kst_now().isoformat(),
                                     "last_successful_observation_kst": previous_ok, "failure": str(error),
                                     "frozen": saved["report"]})
            raise
    write_json(feed_report, {**report, "covered_symbols": tracked, "refreshed_symbols": changed,
                             "parity_report": str(parity_report)})
    print(report["status"], report["last_closed_hour_start_kst"], report["scored_settled"], flush=True)


if __name__ == "__main__":
    main()
