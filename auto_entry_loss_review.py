"""Build evidence for the scheduled review from closed paper trades."""

import csv
from datetime import datetime, timedelta
import math
from pathlib import Path


DOCUMENTS = Path("C:/storage/emulated/0/Documents")
FEATURES = ("long_score", "short_score", "p_up", "exp4", "p_up_krw", "exp4_krw",
            "ema20_gap_atr", "listing_days", "model_atr_pct", "r168",
            "regime_4h_ret", "regime_24h_ret", "short_cut_applied", "model_trained_at")


def csv_rows(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def timestamp(value):
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return None


def account_positions(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream)
            for row in rows:
                if row and row[0] == "positions":
                    for position in rows:
                        if len(position) < len(row):
                            break
                        yield dict(zip(row, position))
                    break


def entry_exchanges(entries, ticker, side, entered):
    return {exchange for time, exchange in entries.get((ticker, side), ())
            if -30 <= (time - entered).total_seconds() <= 180}


def paper_account_records(root, now):
    end = now.replace(tzinfo=None)
    start = end - timedelta(days=30)
    history = next((p for p in (DOCUMENTS / "trade_history_usd.csv",
                               root / "trade_history_usd.csv",
                               root / "claude_view/trade_history_usd.csv") if p.is_file()), None)
    log = next((p for p in (DOCUMENTS / "auto_entry_log.csv",
                           root / "auto_entry_log.csv") if p.is_file()), None)
    entries = {}
    for row in csv_rows(log) if log else ():
        if row.get("status") == "ok" and row.get("mode") in ("잔고내", "잔고무시"):
            entered = timestamp(row.get("time"))
            if entered:
                entries.setdefault((row["ticker"], row["side"]), []).append((entered, row["exchange"]))

    positions = {}
    for row in csv_rows(history) if history else ():
        entered, exited = (timestamp(row.get(key)) for key in ("entry_time", "exit_time"))
        if not entered or not exited or not start <= exited <= end or exited < entered:
            continue
        side = {"롱": "long", "숏": "short"}.get(row.get("direction"))
        if not side:
            continue
        matches = entry_exchanges(entries, row["ticker"], side, entered)
        source = row.get("entry_source") or (row.get(None) or [""])[0]
        if source != "auto" and (source or len(matches) != 1):
            continue
        try:
            margin, leverage, roi = (float(row[key]) for key in ("amount", "leverage", "pnl_rate_pct"))
        except (KeyError, TypeError, ValueError):
            continue
        if not all(map(math.isfinite, (margin, leverage, roi))) or margin <= 0 or leverage <= 0:
            continue
        exchange = next(iter(matches)) if len(matches) == 1 else "unknown"
        key = (entered, row["ticker"], side, exchange)
        position = positions.setdefault(key, {"margin": 0, "weighted_roi": 0, "legs": 0,
                                              "raw_roi": 0, "leverages": set(), "liquidated": False})
        position["margin"] += margin
        position["weighted_roi"] += margin * roi * 5 / leverage
        position["raw_roi"] += margin * roi
        position["leverages"].add(leverage)
        position["liquidated"] |= row.get("type") == "강제청산"
        position["legs"] += 1

    cases = []
    for (entered, ticker, side, exchange), position in positions.items():
        cases.append({"ticker": ticker, "side": side, "exchange": exchange,
                      "entry_time": str(entered), "closed_legs": position["legs"], "status": "realized",
                      "actual_leverages": sorted(position["leverages"]),
                      "actual_roi": position["raw_roi"] / position["margin"],
                      "liquidation_recorded": position["liquidated"],
                      "roi_at_5x": position["weighted_roi"] / position["margin"]})
    account = next((p for p in (DOCUMENTS / "server_account.csv", root / "server_account.csv",
                               root / "claude_view/server_account.csv") if p.is_file()), None)
    account_time = None
    if account:
        with account.open(encoding="utf-8-sig", newline="") as stream:
            account_time = next((timestamp(row[1]) for row in csv.reader(stream)
                                 if len(row) > 1 and row[0] == "ts"), None)
    fresh_account = account_time is not None and end - timedelta(minutes=15) <= account_time <= end
    for row in account_positions(account) if fresh_account else ():
        ticker, side = row.get("positions"), row.get("type")
        entered = timestamp(row.get("entry_time"))
        if not ticker or side not in ("long", "short") or not entered or entered > account_time:
            continue
        matches = entry_exchanges(entries, ticker, side, entered)
        source = row.get("entry_source")
        if source != "auto" and (source or len(matches) != 1):
            continue
        try:
            leverage, roi = float(row["leverage"]), float(row["pnl_rate_pct"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(roi) or not math.isfinite(leverage) or leverage <= 0:
            continue
        cases.append({"ticker": ticker, "side": side, "entry_time": str(entered),
                      "exchange": next(iter(matches)) if len(matches) == 1 else "unknown",
                      "actual_leverages": [leverage], "actual_roi": roi,
                      "status": "unrealized", "roi_at_5x": roi * 5 / leverage})
    return cases, {"window_start_kst": str(start), "window_end_kst": str(end),
                   "history_available": history is not None, "auto_log_available": log is not None,
                   "account_available": account is not None, "account_snapshot_fresh": fresh_account,
                   "account_snapshot_kst": str(account_time) if account_time else None}


def attach_entry_features(root, samples):
    by_ticker = {}
    for case in samples:
        if case["exchange"] == "binance":
            entered = timestamp(case["entry_time"])
            if entered is not None:
                by_ticker.setdefault(case["ticker"], []).append((case, entered - timedelta(minutes=10), entered))
    if not by_ticker:
        return
    for path in sorted(root.glob("binance_score_diagnostics_v2_*.csv")):
        try:
            stream = path.open(encoding="utf-8-sig", newline="")
        except FileNotFoundError:
            continue
        with stream:
            rows = csv.reader(stream)
            columns = {key: index for index, key in enumerate(next(rows, []))}
            if "ticker" not in columns or "timestamp" not in columns:
                continue
            ticker, stamp = columns["ticker"], columns["timestamp"]
            required_index = max(ticker, stamp)
            fields = [(key, columns[key]) for key in FEATURES if key in columns]
            for row in rows:
                if len(row) <= required_index or row[ticker] not in by_ticker:
                    continue
                score_time = row[stamp]
                scored = timestamp(score_time)
                if scored is None:
                    continue
                for case, start, end in by_ticker[row[ticker]]:
                    if start <= scored <= end and score_time > case.get("score_time", ""):
                        case["score_time"] = score_time
                        case["entry_features"] = {key: row[index] for key, index in fields if index < len(row) and row[index]}


def collect_auto_entry_losses(root, now, prior_breaches=()):
    cases, sources = paper_account_records(root, now)
    losses = sorted((c for c in cases if c["roi_at_5x"] < -30), key=lambda c: c["roi_at_5x"])
    peers = sorted((c for c in cases if c["roi_at_5x"] >= -30),
                   key=lambda c: c["entry_time"], reverse=True)
    attach_entry_features(root, losses[:20] + peers[:20])
    def position_key(case):
        return (case["exchange"], case["ticker"], case["side"], case["entry_time"])

    breaches = {position_key(case): case
                for case in prior_breaches if sources["window_start_kst"] <= case["observed_at"]}
    for case in losses:
        if case["status"] != "unrealized":
            continue
        key = position_key(case)
        previous = breaches.get(key)
        if previous is None or case["roi_at_5x"] < previous["roi_at_5x"]:
            breaches[key] = {**case, "observed_at": sources["account_snapshot_kst"],
                             "first_breach_at": previous["first_breach_at"] if previous else sources["account_snapshot_kst"]}
    open_keys = {position_key(case) for case in cases if case["status"] == "unrealized"}
    for case in cases:
        breach = breaches.get(position_key(case))
        if breach is None:
            continue
        if case["status"] == "unrealized":
            breach["latest_observed_roi_at_5x"] = case["roi_at_5x"]
            breach["latest_observed_at"] = sources["account_snapshot_kst"]
            breach["observed_state"] = "breached" if case["roi_at_5x"] < -30 else "recovered"
        elif sources["account_snapshot_fresh"] and position_key(case) not in open_keys:
            breach["observed_state"] = "realized"
            breach["realized_roi_at_5x"] = case["roi_at_5x"]
    observed = sorted(breaches.values(), key=lambda case: case["roi_at_5x"])
    return {**sources, "matched_records": len(cases),
            "realized_loss_count": sum(c["status"] == "realized" for c in losses),
            "unrealized_loss_count": sum(c["status"] == "unrealized" for c in losses),
            "loss_examples": losses[:20], "comparison_examples": peers[:20],
            "loss_examples_with_entry_features": sum("entry_features" in c for c in losses[:20]),
            "comparison_examples_with_entry_features": sum("entry_features" in c for c in peers[:20]),
            "observed_breach_examples": observed[:20],
            "method": "종료 기록의 자동진입 표식 또는 성공 로그 매칭. 동일 진입의 청산분은 증거금 가중 집계. "
                      "보유 포지션은 진입일과 무관하게 계좌 스냅샷의 미실현 손익을 조회. "
                      "5배 등가 손익률은 증거금 수익률 × 5 / 실제 배율. "
                      "실제 5배 강제청산이나 보유 중 최대손실의 재현은 아님. 관측 이력은 15분 이내 "
                      "계좌 스냅샷에서 포착한 포지션별 최저값으로, 회복된 사례도 포함하며 손실 건수와 합산하지 않음. "
                      "바이낸스 지표는 진입 전 10분 이내의 최신 관측치이며 누락될 수 있음."}, observed
