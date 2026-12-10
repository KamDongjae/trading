"""Use official Upbit trades to label earlier score triggers for training only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time

import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

from score_entry_archive_audit import CONTEXT, SIGNAL_WINDOW
from score_entry_auxiliary_journal_audit import separate_intervals
from score_entry_context import entry_returns
from score_entry_directional_model_audit import same_count
from score_entry_net_policy_audit import BLOCK, EXCHANGES, HORIZON, QUOTE_TOLERANCE, ROOT, STATES, TARGET, kst_now
from score_entry_net_policy_audit import performance, score_win_order
from score_entry_opportunity_audit import fit_classifier
from score_entry_policy_stability_audit import START, choose_scores, policy_report
from score_entry_score_trigger_audit import read_trigger_log
from score_entry_signal_model_audit import prepare
from score_entry_signals import read_market
from simulation_review import write_json

API = "https://api.upbit.com/v1/candles/minutes/5"
CACHE = ROOT / "results/.cache/upbit_early_trigger_5m_pairs.jsonl"
OUT = ROOT / "results/score_entry_upbit_early_training_audit.json"
FEATURES = ["incumbent_score", "side_short", *[f"regime_{state}" for state in STATES],
            *[f"venue_{venue}" for venue in EXCHANGES]]
EARLY_CUTOFF = pd.Timestamp("2026-11-24 00:00")
BAR = pd.Timedelta(minutes=5)


def early_signals(log):
    raw = log.loc[log.exchange.eq("upbit") & log.entry_price.gt(0) &
                  log.score.between(0, 100) & log.direction.isin(("short", "long"))]
    raw = raw.drop_duplicates("signal_id").sort_values("timestamp")
    gap = raw.groupby(["ticker", "direction"], sort=False).timestamp.diff()
    return raw.loc[(gap.isna() | gap.ge(pd.Timedelta(hours=6))) & raw.timestamp.le(EARLY_CUTOFF - SIGNAL_WINDOW - BAR)]


def pair_prices(candles, ticker, at):
    quotes = []
    for row in candles:
        if row["market"] != f"KRW-{ticker}":
            continue
        tick = pd.Timestamp(int(row["timestamp"]), unit="ms", tz="UTC").tz_convert("Asia/Seoul").tz_localize(None)
        bar_start = pd.Timestamp(row["candle_date_time_kst"])
        price = float(row["trade_price"])
        if bar_start <= tick < bar_start + BAR and np.isfinite(price) and price > 0:
            quotes.append((tick, price))
    fills = [q for q in quotes if at < q[0] <= at + pd.Timedelta(minutes=15)]
    if not fills:
        return {"status": "no_entry_quote"}
    fill, price = min(fills)
    target = fill + HORIZON
    exits = [q for q in quotes if abs(q[0] - target) <= QUOTE_TOLERANCE]
    if not exits:
        return {"status": "no_4h_quote"}
    leave, exit_price = min(exits, key=lambda q: (abs(q[0] - target), q[0]))
    return {"status": "matched", "fill_kst": fill.isoformat(), "exit_kst": leave.isoformat(),
            "fill_price": price, "exit_price": exit_price,
            "complete_at": (target + QUOTE_TOLERANCE + BAR).isoformat()}


class PublicQuotes:
    def __init__(self):
        self.lock = threading.Lock()
        self.next_request = 0.0
        self.client = threading.local()
        self.suspended = threading.Event()

    def pace(self, delay=0):
        with self.lock:
            self.next_request = max(self.next_request, time.monotonic() + delay)
            wait = self.next_request - time.monotonic()
            self.next_request += .25
        if wait > 0:
            time.sleep(wait)

    def fetch(self, row):
        if not hasattr(self.client, "session"):
            self.client.session = requests.Session()
        query = {"market": f"KRW-{row.ticker}", "count": 96,
                 "to": (row.timestamp + SIGNAL_WINDOW + BAR).ceil("min").tz_localize("Asia/Seoul").isoformat()}
        for attempt in range(3):
            if self.suspended.is_set():
                return {"signal_id": row.signal_id, "status": "rate_suspended"}
            self.pace(1 + attempt if attempt else 0)
            try:
                reply = self.client.session.get(API, params=query, timeout=9)
            except requests.RequestException:
                continue
            if reply.status_code == 200:
                try:
                    return {"signal_id": row.signal_id, **pair_prices(reply.json(), row.ticker, row.timestamp)}
                except (KeyError, TypeError, ValueError):
                    continue
            if reply.status_code == 418:
                self.suspended.set()
                return {"signal_id": row.signal_id, "status": "rate_suspended"}
            if reply.status_code == 404:
                return {"signal_id": row.signal_id, "status": "market_unavailable"}
            if reply.status_code == 400 and "market" in reply.text.lower():
                return {"signal_id": row.signal_id, "status": "market_unavailable"}
            if reply.status_code not in (429, 500, 502, 503, 504):
                return {"signal_id": row.signal_id, "status": f"http_error_{reply.status_code}"}
        return {"signal_id": row.signal_id, "status": "retryable_error"}


def recover(events, collect):
    written = {}
    if CACHE.is_file():
        with CACHE.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                written[item["signal_id"]] = item
    pending = events.loc[~events.signal_id.isin(written)]
    if collect and len(pending):
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        getter = PublicQuotes()
        with ThreadPoolExecutor(max_workers=6) as executor, CACHE.open("a", encoding="utf-8") as stream:
            for finished, item in enumerate(executor.map(getter.fetch, pending.itertuples(index=False)), start=1):
                written[item["signal_id"]] = item
                if item["status"] in ("matched", "market_unavailable", "no_entry_quote", "no_4h_quote"):
                    stream.write(json.dumps(item, allow_nan=False) + "\n")
                    stream.flush()
                if finished % 100 == 0:
                    print("Official quote windows checked", finished, "of", len(pending), flush=True)
    pairs = pd.DataFrame(written.values())
    return events.merge(pairs, on="signal_id", how="left", validate="one_to_one") if len(pairs) else events.assign(status=None)


def training_rows(events):
    rows = events.loc[events.status.eq("matched")].copy()
    if rows.empty:
        return pd.DataFrame(columns=["timestamp", "complete_at", "ticker", "logged_net", *FEATURES])
    rows["complete_at"] = pd.to_datetime(rows.complete_at)
    _, rows["logged_net"] = entry_returns(rows.direction.str.upper(), rows.fill_price, rows.exit_price)
    rows["incumbent_score"] = rows.score
    rows["market_regime"] = rows.regime.replace({"상승장": "up", "하락장": "down", "횡보장": "range"})
    rows["market_regime"] = rows.market_regime.where(rows.market_regime.isin(STATES), "unknown")
    rows["side_short"] = rows.direction.eq("short").astype(int)
    for state in STATES:
        rows[f"regime_{state}"] = rows.market_regime.eq(state).astype(int)
    for venue in EXCHANGES:
        rows[f"venue_{venue}"] = int(venue == "upbit")
    return rows[["timestamp", "complete_at", "ticker", "logged_net", *FEATURES]]


def score_test(canonical, auxiliary, now):
    batches, training_log = [], []
    for block in pd.date_range(START, now, freq=BLOCK):
        test = canonical.loc[canonical.venue.eq("upbit")
                             & canonical.timestamp.between(block, block + BLOCK, inclusive="left")].copy()
        if test.empty:
            continue
        train = canonical.loc[canonical.complete_at.lt(block)]
        extra = auxiliary.loc[auxiliary.complete_at.lt(block)]
        assert train.timestamp.lt(block).all() and extra.timestamp.lt(block).all()
        extra = separate_intervals(train.loc[train.venue.eq("upbit")], extra)
        base = fit_classifier(train.assign(win=train.logged_net.gt(0)), FEATURES, "win")
        if base is None:
            continue
        augmented = pd.concat([train, extra], ignore_index=True)
        candidate = fit_classifier(augmented.assign(win=augmented.logged_net.gt(0)), FEATURES, "win")
        test["reference"] = base.predict_proba(test[FEATURES])[:, 1]
        test["augmented"] = candidate.predict_proba(test[FEATURES])[:, 1]
        batches.append(test.assign(block_start=block))
        training_log.append({"block_kst": block.isoformat(), "canonical_training": len(train),
                             "earlier_official_training": len(extra),
                             "latest_outcome_kst": augmented.complete_at.max().isoformat()})
    return (pd.concat(batches, ignore_index=True) if batches else pd.DataFrame()), training_log


def evaluate(rows, now):
    results = {}
    for model in ("reference", "augmented"):
        scored, cuts = choose_scores(rows.assign(probability=rows[model]), now)
        result = {}
        for name in ("fixed_reference", "current_adaptive", "stable_adaptive_evidence_only"):
            selected = scored.loc[scored[name]]
            result[name] = {**policy_report(scored, selected, now),
                            "reduced_reference_rank_same_count": same_count(rows, selected)}
        results[model] = {"policies": result, "decisions": cuts}
    paired = rows.assign(net_pct=rows.logged_net)
    return {"all_test_signals": performance(rows.logged_net),
            "score_order": {m: score_win_order(paired, m, CONTEXT) for m in ("reference", "augmented")},
            "models": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Fill the public quote cache.")
    parser.add_argument("--as-of", type=pd.Timestamp)
    args = parser.parse_args()
    now = args.as_of if args.as_of is not None else kst_now()
    joined = recover(early_signals(read_trigger_log()), args.collect)
    extra = training_rows(joined)
    coverage = joined.status.fillna("not_fetched").value_counts().to_dict()
    print("Official cohort",coverage,flush=True)
    with threadpool_limits(limits=4):
        data = pd.concat([prepare(venue, now, market=read_market(venue, now)) for venue in EXCHANGES], ignore_index=True)
        scored, history = score_test(data, extra, now)
    comparison = evaluate(scored, now) if not scored.empty else {}
    write_json(OUT, {
        "stage": "research_only", "observed_at_kst": now.isoformat(), "target_win_rate": TARGET,
        "protocol": "Use earlier actual server score triggers as training only. Match each with official Upbit 5m candle closing trades by their actual timestamps: first later quote within 15min and nearest 4h exit within seven minutes with the existing execution costs. Require the outcome window to finish before Nov 24. The earlier features are only the recorded score, direction, and market state to keep feature parity. Test solely on later logged final-verdict signals with their original collector quote labels. Both reduced models use the same features and the same chronological boundary and differ only in the additional training samples.",
        "coverage": coverage, "official_training_outcomes": performance(extra.logged_net),
        "training": history, "comparison": comparison,
    })
    for name, item in comparison.get("models", {}).items():
        stats=item["policies"]["current_adaptive"]
        print(name,stats["all"],stats["reduced_reference_rank_same_count"],flush=True)


if __name__ == "__main__":
    main()
