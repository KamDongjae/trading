# -*- coding: utf-8 -*-
"""[2026-12-07 사용자 요청] 자동진입 손실 케이스 분석 — 5배 기준 손실 30% 넘는 거래의 특징.

simulation_review.py 토론(Claude·GPT)에 넘길 요약을 만든다. 백테스트(bt16)는 3배로 계산하므로
같은 거래를 5배(클라 AUTO_ENTRY_LEVERAGE=5)로 환산한다:
  - 48h 동안 최대 역행이 5배 청산선(1/5 - 2% = 18%) 이상이면 5배에선 강제청산(-90%)
  - 아니면 5배 ROI = 5 × 숏 가격수익 - 비용(진입·정리 0.7%씩 × 5배 = 7%)
손실 케이스 = 5배 ROI ≤ -30%. 끝에 회복했어도 보유 중 -30%를 넘은 거래(touch)도 따로 집계.
거래 순서·7일 차단은 3배 결과를 그대로 쓴 근사이고, 필터 효과(filters)도 '그 거래만 뺐을 때'의 근사다.
진입식 변경은 반드시 rule_trial(실제 재시뮬레이션)로 확인할 것.
"""

from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from hashlib import sha256
from heapq import heappop, heappush
from io import TextIOWrapper
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

LEV5 = 5
LOSS_ROI = -0.30
LEV3_COST = 0.042
LEV5_COST = 0.07
LIQ5_MOVE = 1.0 / LEV5 - 0.02
TOUCH_ADVERSE_PCT = (-LOSS_ROI - LEV5 * 0.007) / LEV5 * 100  # 5.3%: 진입비용 3.5% + 역행×5 ≥ 30%
FEATURES = ("exp4", "p_up", "rsi", "atr_pct", "r24", "r168", "mkt_r4", "mkt_r24", "age_d")
QUANTILES = (0.2, 0.4, 0.6, 0.8)
LOSS_BOUNDARY = Decimal("-0.30")
LIQUIDATION_PCT = Decimal("18")
MINUTE_STOP_SIM_ENABLED = False
ESTIMATE_METHOD = "시간봉 원가격 기반 추정, 원가격 누락 시 0.1%p 반올림 구간 사용"


def _num(value, digits=3):
    if value is None or not np.isfinite(value):
        return None
    return round(float(value), digits)


def with_5x(trades, *, model=False):
    if model:
        values = [_modeled_exit(row) for row in trades.to_dict("records")]
        return trades.assign(**pd.DataFrame(values, index=trades.index)) if values else trades.copy()
    t = trades.copy()
    price_ret = (t["roi"] + LEV3_COST) / 3.0          # 숏 기준 가격수익(3배 비청산 거래)
    roi5 = LEV5 * price_ret - LEV5_COST
    liq = t.get("liq", pd.Series(False, index=t.index)).astype(bool)
    liq5 = liq | (t["max_adverse_pct"] / 100.0 >= LIQ5_MOVE)
    t["roi5"] = np.where(liq5, -0.9, roi5)
    t["liq5"] = liq5
    t["pnl5"] = t["roi5"] * t["amount"]
    t["loss"] = t["roi5"] <= LOSS_ROI
    # [사용자 요청] 끝에 회복했더라도 보유 중 5배 -30%를 넘었던 거래도 검토 대상
    t["touch"] = t["loss"] | liq5 | (t["max_adverse_pct"] >= TOUCH_ADVERSE_PCT)
    return t


def _modeled_exit(row):
    reason = row.get("exit_reason")
    held = None if reason == "liquidation" else row.get("max_adverse_pct")
    result = {"roi5": None, "max_adverse_pct": held, "adverse_48h_pct": row.get("adverse_48h_pct"),
              "loss": None, "touch": None, "liq5": None,
              "exit_reason": reason, "method": ESTIMATE_METHOD, "loss_roi_threshold": float(LOSS_BOUNDARY),
              "liquidation_pct_threshold": float(LIQUIDATION_PCT), "touch_pct_threshold": None, "reason": "missing_exit_inputs"}
    if reason not in ("liquidation", "take_profit", "timeout"):
        return result
    try:
        entry_fee = Decimal(str(row["entry_fee_pct"])) / 100
        exit_fee = Decimal(str(row["exit_fee_pct"])) / 100
        if not entry_fee.is_finite() or not exit_fee.is_finite():
            return result
        touch_threshold = (-LOSS_BOUNDARY / LEV5 - entry_fee) * 100
        result["touch_pct_threshold"] = float(touch_threshold)
        if reason == "liquidation":
            return {**result, "roi5": -.90, "loss": True, "touch": True, "liq5": True, "reason": "original_liquidation"}
        prior = _adverse_interval(row, "adverse_price_before_exit", row.get("adverse_before_exit_pct"))
        through = _adverse_interval(row, "adverse_price_through_exit", held)
        prior_liq, through_liq = (_reached(interval, LIQUIDATION_PCT) for interval in (prior, through))
        prior_touch, through_touch = (_reached(interval, touch_threshold) for interval in (prior, through))
        result["estimated_adverse_candle_pct"] = float(through[0]) if through and through[0] == through[1] else None
        if prior_liq is True or (reason == "timeout" and through_liq is True):
            return {**result, "roi5": -.90, "loss": True, "touch": True, "liq5": True, "reason": "estimated_5x_liquidation"}
        if through_liq is not False:
            touch = through_touch if reason == "timeout" else True if prior_touch is True else None
            ambiguity = "take_profit_and_liquidation_in_same_candle" if reason == "take_profit" and through_liq else "unresolved_liquidation_threshold"
            return {**result, "touch": touch, "reason": ambiguity}
        if reason == "take_profit":
            price_return = Decimal(str(row["take_profit_pct"])) / 100 / Decimal(str(row["original_leverage"])) + entry_fee + exit_fee
        else:
            entry, exit_price = (Decimal(str(row[key])) for key in ("entry_price", "exit_price"))
            if not entry.is_finite() or entry <= 0 or not exit_price.is_finite() or exit_price <= 0:
                return result
            price_return = (exit_price - entry) / entry
            if row.get("side") == "short":
                price_return = -price_return
            elif row.get("side") != "long":
                return result
        roi = LEV5 * (price_return - entry_fee - exit_fee)
        if not roi.is_finite():
            return result
        loss = roi <= LOSS_BOUNDARY
        if loss or prior_touch is True:
            touch = True
        elif reason == "timeout":
            touch = through_touch
        else:
            touch = False if through_touch is False else None
        if touch is None:
            reason = "adverse_move_and_take_profit_in_same_candle" if reason == "take_profit" else "unresolved_touch_threshold"
        return {**result, "roi5": float(roi), "loss": loss, "touch": touch, "liq5": False, "reason": reason}
    except (KeyError, InvalidOperation, ZeroDivisionError):
        return result


def _adverse_interval(row, price_field, rounded):
    try:
        price, entry = (Decimal(str(row.get(field))) for field in (price_field, "entry_price"))
    except InvalidOperation:
        price = entry = Decimal("NaN")
    if price.is_finite() and entry.is_finite() and entry > 0 and price > 0 and row.get("side") in ("long", "short"):
        direction = 1 if row["side"] == "short" else -1
        move = max(Decimal(0), (price - entry) * 100 * direction / entry)
        return move, move
    try:
        recorded = Decimal(str(rounded))
    except InvalidOperation:
        return None
    resolution = Decimal("0.05")
    return (recorded - resolution, recorded + resolution) if recorded.is_finite() else None


def _reached(interval, limit):
    if interval is None:
        return None
    low, high = interval
    if low >= limit:
        return True
    return False if high < limit else None


def case_report(row, account=None):
    result = {"ts": pd.Timestamp(row["ts"]).isoformat(), "ticker": row["ticker"], "side": row["side"],
              "recorded_adverse_pct": row.get("max_adverse_pct"), "model_5x": _modeled_exit(row)}
    if account is not None:
        result["entry_ts"] = pd.Timestamp(row["entry_ts"]).isoformat()
        result["account"] = {"entry_time": account.get("entry_time"), "recorded_roi_pct": account.get("actual_roi"),
                             "linear_5x_roi_pct": account.get("roi_at_5x"),
                             "liquidation_recorded": account.get("liquidation_recorded"), "status": account.get("status")}
    return result


def _account_key(ts, ticker, side):
    try:
        time = pd.Timestamp(ts)
    except (ValueError, TypeError):
        return None
    if pd.isna(time) or not ticker or side not in ("long", "short"):
        return None
    if time.tzinfo is not None:
        time = time.tz_convert("Asia/Seoul").tz_localize(None)
    return time.floor("h"), ticker, side


def _account_match_coverage(account_index, trade_counts, source_records, matched_n):
    keys = trade_counts.keys() - {None}
    hours = [key[0] for key in keys]
    earliest, latest = (min(hours), max(hours)) if hours else (None, None)
    sides = {side for _, _, side in keys}
    contracts = {(ticker, side) for _, ticker, side in keys}
    counts = Counter()
    side_counts = Counter()
    for key, choices in account_index.items():
        hour, ticker, side = key
        n = len(choices)
        counts["binance_valid_n"] += n
        side_counts[side] += n
        if earliest is None or not earliest <= hour <= latest:
            continue
        counts["in_backtest_entry_span_n"] += n
        if side not in sides:
            continue
        counts["same_side_n"] += n
        if (ticker, side) not in contracts:
            continue
        counts["same_ticker_and_side_n"] += n
        if key in keys:
            counts["same_hour_n"] += n
    return {"source_n": source_records, **{key: counts[key] for key in (
        "binance_valid_n", "in_backtest_entry_span_n", "same_side_n", "same_ticker_and_side_n", "same_hour_n")},
        "ambiguous_exact_n": counts["same_hour_n"] - matched_n, "matched_n": matched_n,
        "outside_backtest_span_n": counts["binance_valid_n"] - counts["in_backtest_entry_span_n"],
        "in_span_mismatch_n": counts["in_backtest_entry_span_n"] - counts["same_hour_n"],
        "ambiguous_n": counts["same_hour_n"] - matched_n,
        "binance_sides": dict(side_counts),
        "earliest_backtest_entry_kst": earliest.isoformat() if earliest is not None else None,
        "latest_backtest_entry_kst": latest.isoformat() if latest is not None else None}


def _kst_time(value):
    """Return a naive KST timestamp, treating naive inputs as KST."""
    time = pd.Timestamp(value)
    if time.tzinfo is not None:
        time = time.tz_convert("Asia/Seoul").tz_localize(None)
    return time


def _near_hour_diag(coverage, records, trade_keys, account_index, matched_pairs):
    """Diagnose +/-1h backtest-entry candidates for unmatched Binance records (display only)."""
    diag = {"span_rule": "earliest-60m <= entry_kst <= latest+60m (inclusive)",
            "checked_n": 0, "outside_span_n": 0, "one_candidate_n": 0,
            "ambiguous_n": 0, "no_candidate_n": 0, "lag_minutes": [], "would_change_n": 0}
    earliest = _kst_time(coverage["earliest_backtest_entry_kst"])
    latest = _kst_time(coverage["latest_backtest_entry_kst"])
    if pd.isna(earliest) or pd.isna(latest):
        return {**diag, "span_unavailable": True}

    window = pd.Timedelta(hours=1)
    matched_accounts = {id(account) for _, account in matched_pairs}
    matched_keys = {_account_key(case["entry_ts"], case["ticker"], case["side"])
                    for case, _ in matched_pairs}
    entries = {}
    for index, (row, key) in enumerate(zip(records, trade_keys, strict=True)):
        if key is not None and row.get("exchange", "binance") == "binance":
            entries.setdefault(key[1:], []).append((index, _kst_time(row["entry_ts"])))

    # Count every claim, including ambiguous records, before considering unique matches.
    claims = Counter()
    single_candidates = []
    for key, accounts in account_index.items():
        for account in accounts:
            if id(account) in matched_accounts:
                continue
            entry = _kst_time(account["entry_time"])
            if not earliest - window <= entry <= latest + window:
                diag["outside_span_n"] += 1
                continue
            diag["checked_n"] += 1
            candidates = [(index, entry - time) for index, time in entries.get(key[1:], ())
                          if abs(entry - time) <= window]
            claims.update(index for index, _ in candidates)
            if not candidates:
                diag["no_candidate_n"] += 1
            elif len(candidates) > 1:
                diag["ambiguous_n"] += 1
            else:
                index, lag = candidates[0]
                single_candidates.append(index)
                diag["lag_minutes"].append(lag / pd.Timedelta(minutes=1))

    diag["one_candidate_n"] = len(single_candidates)
    diag["would_change_n"] = sum(claims[index] == 1 and trade_keys[index] not in matched_keys
                                 for index in single_candidates)
    return diag


def _account_model_mismatches(pairs, threshold_roi=-0.3, lev_model=5):
    """매칭된 계좌와 모델의 손익률을 백분율로 비교해 분류한다."""
    def finite(x):
        return x == x and abs(x) != float("inf")

    def number(value, reason):
        try:
            x = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(reason) from None
        if not finite(x):
            raise ValueError(reason)
        return x

    rows, key_miss_counts = [], {}
    threshold_pct = threshold_roi * 100
    fields = ("ex", "ticker", "side", "candle_ts_kst", "bt_entry_kst", "account_entry_kst",
              "realized", "account_lev", "account_roi", "account_roi_5x_linear", "model_roi5",
              "model_liq5", "mismatch_type", "unknown_reason")
    for pair in pairs:
        row = dict.fromkeys(fields)
        row["mismatch_type"] = "unknown"
        try:
            case, account = pair
            if not isinstance(case, dict) or not isinstance(account, dict):
                raise TypeError
            row.update(ex=account.get("exchange"), ticker=case.get("ticker"), side=case.get("side"),
                       candle_ts_kst=case.get("ts"), bt_entry_kst=case.get("entry_ts"),
                       account_entry_kst=account.get("entry_time"))
            if "status" in account:
                row["realized"] = account["status"] == "realized"
            model = case.get("model_5x")
            required = [(case, ("ticker", "side", "ts", "entry_ts", "model_5x")),
                        (account, ("exchange", "entry_time", "status", "actual_roi", "actual_leverages"))]
            if isinstance(model, dict):
                required.append((model, ("roi5", "liq5")))
            missing = [key for source, keys in required for key in keys if key not in source]
            if missing:
                for key in missing:
                    key_miss_counts[key] = key_miss_counts.get(key, 0) + 1
                raise KeyError(missing[0])
            if not isinstance(model, dict):
                raise ValueError("model_missing")
            row["model_liq5"] = model["liq5"]
            model_pct = number(model["roi5"], "model_nonfinite") * 100
            if not finite(model_pct):
                raise ValueError("model_nonfinite")
            row["model_roi5"] = model_pct
            roi = number(account["actual_roi"], "account_nonfinite")
            row["account_roi"] = roi
            leverages = account["actual_leverages"]
            if not isinstance(leverages, (tuple, list)) or not leverages:
                raise ValueError("account_nonfinite")
            if len(leverages) > 1:
                raise ValueError("multi_lev")
            lev = number(leverages[0], "account_nonfinite")
            row["account_lev"] = lev
            if lev <= 0:
                raise ValueError("account_lev_nonpositive")
            linear = roi * lev_model / lev
            if not finite(linear):
                raise ValueError("account_nonfinite")
            row["account_roi_5x_linear"] = linear
            if model_pct <= threshold_pct and linear > 0:
                row["mismatch_type"] = "model_loss_account_gain"
            elif model_pct > 0 and linear <= threshold_pct:
                row["mismatch_type"] = "model_gain_account_loss"
            else:
                continue
        except KeyError as exc:
            row["unknown_reason"] = f"missing_key:{exc.args[0]}"
        except TypeError:
            row["unknown_reason"] = "invalid_input"
        except ValueError as exc:
            row["unknown_reason"] = str(exc)
        rows.append(row)
    rows.sort(key=lambda row: (str(row["bt_entry_kst"]), str(row["ticker"])))
    return rows, key_miss_counts


def simulate_reentry_block(trades, block_h=72, threshold_roi=-0.30, lev=5, *, split=None, exit_offset=None):
    """Compare original trades with a ticker-level cooldown on realized 5x losses.

    Pass an exit offset when exit_ts labels the opening of the settlement candle.
    """
    if lev != LEV5:
        raise ValueError("reentry simulation requires existing 5x results")

    t = pd.DataFrame(trades).copy()
    if t.empty:
        t = pd.DataFrame(columns=["ticker", "ts", "entry_ts", "exit_ts", "pnl", "roi5", "pnl5", "liq5"])
    if "liq5" not in t:
        raise ValueError("liq5 missing")
    if "roi5" not in t:
        t["roi5"] = t["pnl5"] / t["amount"]
    if "pnl5" not in t:
        t["pnl5"] = t["roi5"] * t["amount"]

    entry = pd.to_datetime(t["entry_ts"] if "entry_ts" in t else t["ts"])
    candle = pd.to_datetime(t["ts"]) if "ts" in t else entry
    exit_time = pd.to_datetime(t["exit_ts"]) if "exit_ts" in t else entry.where(entry.isna())
    if entry.isna().any():
        raise ValueError("missing entry timestamp")
    exit_time_basis = "exit_ts as recorded"
    if exit_offset is not None:
        offset = pd.Timedelta(exit_offset)
        exit_time = exit_time + offset
        exit_time_basis = f"exit_ts is the candle open; settlement uses exit_ts + {offset}"

    t = t.assign(entry_ts=entry, ts=candle, exit_ts=exit_time, big_loss5=t["roi5"].le(threshold_roi))
    t = t.sort_values("entry_ts", kind="stable").reset_index(drop=True)
    duration = pd.Timedelta(hours=block_h)
    pending_exits, blocked_until, blocked_indices = [], {}, []
    for i, row in enumerate(t.itertuples(index=False)):
        while pending_exits and pending_exits[0][0] <= row.entry_ts:
            exit_ts, ticker = heappop(pending_exits)
            expiry = exit_ts + duration
            blocked_until[ticker] = max(expiry, blocked_until.get(ticker, expiry))
        until = blocked_until.get(row.ticker)
        if until is not None and row.entry_ts < until:
            blocked_indices.append(i)
        elif row.big_loss5 and pd.notna(row.exit_ts):
            if row.exit_ts <= row.entry_ts:
                expiry = row.exit_ts + duration
                blocked_until[row.ticker] = max(expiry, blocked_until.get(row.ticker, expiry))
            else:
                heappush(pending_exits, (row.exit_ts, row.ticker))

    blocked = t.loc[blocked_indices]
    kept = t.drop(index=blocked_indices)

    def stats(group):
        # Follow the backtest's realized-PnL order, with entry time as a fallback.
        settlement = group["exit_ts"].fillna(group["entry_ts"])
        equity = group.loc[settlement.sort_values(kind="stable").index, "pnl"].cumsum()
        drawdown = (equity - equity.cummax().clip(lower=0)).min() if len(group) else 0.0
        return {"n": len(group), "loss_n": int(group["big_loss5"].sum()),
                "liq5_n": int(group["liq5"].sum()), "pnl3": float(group["pnl"].sum()),
                "pnl5": float(group["pnl5"].sum()), "max_drawdown_pnl3": float(drawdown)}

    def compare(base, sim):
        return {"base": stats(base), "sim": stats(sim)}

    if split is None:
        first, last = t["ts"].min(), t["ts"].max()
        split = first + (last - first) / 2
    halves = {
        "h1": compare(t[t["ts"] < split], kept[kept["ts"] < split]),
        "h2": compare(t[t["ts"] >= split], kept[kept["ts"] >= split]),
    }
    by_month = {
        month: compare(group, kept.loc[kept.index.intersection(group.index)])
        for month, group in t.groupby(t["ts"].dt.strftime("%Y-%m"))
    }
    result = compare(t, kept)
    base, sim = result["base"], result["sim"]
    return {
        **result, "blocked_n": len(blocked), "blocked_loss_n": int(blocked["big_loss5"].sum()),
        "blocked_pnl3": float(blocked["pnl"].sum()), "missing_exit_n": int(t["exit_ts"].isna().sum()),
        "halves": halves, "by_month": by_month,
        "loss_definition": f"roi5<={threshold_roi:.2f}" if threshold_roi == LOSS_ROI else f"roi5<={threshold_roi}",
        "exit_time_basis": exit_time_basis,
        "passes": (base["loss_n"] > 0 and 10 * sim["loss_n"] <= 9 * base["loss_n"]
                   and sim["pnl3"] >= 0.9 * base["pnl3"]
                   and all(half["sim"]["pnl3"] > 0 for half in halves.values())),
    }


def _reentry_block_report(trades, split, *, exit_offset=None):
    try:
        return simulate_reentry_block(trades, split=split, exit_offset=exit_offset)
    except Exception as exc:
        return {"status": "error", "reason": str(exc)}


def stop_sim(trades, stops=(0.10, 0.12, 0.15), lev=3, *, split=None):
    """Simulate diagnostic stop fills from held candle extremes, excluding funding."""
    frame = pd.DataFrame(trades)
    held_sources = Counter(adverse_price_through_exit=0, missing=0)
    cost_sources = Counter(entry_exit_fees=0, LEV3_COST_fallback=0)
    before, through, costs = [], [], []
    for row in frame.to_dict("records"):
        first = _adverse_interval(row, "adverse_price_before_exit", None)
        last = _adverse_interval(row, "adverse_price_through_exit", None)
        before.append(first[0] if first else None)
        through.append(last[0] if last else None)
        held_sources["adverse_price_through_exit" if first and last else "missing"] += 1
        fees = pd.to_numeric([row.get("entry_fee_pct"), row.get("exit_fee_pct")], errors="coerce")
        if np.isfinite(fees).all() and (fees >= 0).all():
            costs.append(float(fees.sum()) * lev / 100)
            cost_sources["entry_exit_fees"] += 1
        else:
            costs.append(LEV3_COST * lev / 3)
            cost_sources["LEV3_COST_fallback"] += 1
    timestamps = pd.to_datetime(frame.get("ts", pd.Series(dtype="datetime64[ns]")))
    if split is None:
        split = timestamps.min() + (timestamps.max() - timestamps.min()) / 2
    h1 = timestamps.lt(split)
    h2 = timestamps.ge(split)
    amounts = frame.get("amount", pd.Series(dtype=float)).to_numpy()
    old = frame.get("pnl", pd.Series(dtype=float)).to_numpy()
    liq = frame.get("liq", pd.Series(False, index=frame.index)).fillna(False).astype(bool).to_numpy()
    cost = np.asarray(costs)
    original_pnl, original_liq = float(old.sum()), int(liq.sum())
    known = np.asarray([move is not None for move in before], dtype=bool)
    metrics = {}
    for stop in stops:
        threshold = Decimal(str(stop)) * 100
        was_hit = np.asarray([v is not None and v >= threshold for v in before], dtype=bool)
        is_hit = np.asarray([v is not None and v >= threshold for v in through], dtype=bool)
        stopped = was_hit | (known & is_hit)
        uncertain = stopped & ~was_hit
        proceeds = np.where(stopped, (-lev * float(stop) - cost) * amounts, old)
        pnl, early, late = (float(v.sum()) for v in (proceeds, proceeds[h1], proceeds[h2]))
        liquidated = int((liq & ~stopped).sum())
        result = {"stopped_n": int(stopped.sum()), "uncertain_n": int(uncertain.sum()),
                  "uncertain_liq_n": int((uncertain & liq).sum()), "liq3": liquidated,
                  "pnl3": pnl, "h1_pnl3": early, "h2_pnl3": late,
                  "passes": not held_sources["missing"] and pnl >= .9 * original_pnl and early > 0 and late > 0 and liquidated < original_liq}
        if held_sources["missing"]:
            result["reason"] = "held_extreme_missing"
        metrics[f"{float(stop):g}"] = result
    return {"n": len(frame), "baseline_pnl3": original_pnl, "baseline_liq3": original_liq,
            "held_source_counts": dict(held_sources), "cost_source_counts": dict(cost_sources), "funding_included": False,
            "uncertain_basis": "exit candle first touch (all); liq subset in uncertain_liq_n", "stops": metrics}


def _stop_sim_report(trades, split):
    if trades is None or trades.empty:
        return {"status": "skipped", "reason": "empty_trades"}
    try:
        return stop_sim(trades, split=split)
    except Exception as exc:
        return {"status": "error", "reason": type(exc).__name__}


def _minute_cache_dir():
    for parent in Path(__file__).resolve().parents:
        cache = parent / "results" / ".cache" / "binance_marginal_minute_klines"
        if cache.is_dir():
            return cache
    return None


def _minute_cache_day(cache, ticker, day):
    if cache is None:
        return None
    filename = f"{ticker}USDT-1m-{day}.zip"
    archive_path = cache / (sha256(filename.encode()).hexdigest() + ".zip")
    try:
        with ZipFile(archive_path) as archive:
            files = [name for name in archive.namelist() if name.endswith(".csv")]
            if len(files) != 1:
                return {}
            with archive.open(files[0]) as raw, TextIOWrapper(raw, encoding="utf-8-sig") as stream:
                prices = {}
                for row in csv.reader(stream):
                    if row and row[0] == "open_time":
                        continue
                    stamp = int(row[0])
                    if stamp in prices or len(row) < 5:
                        return {}
                    prices[stamp] = row[1:5]
                return prices
    except FileNotFoundError:
        return None
    except (BadZipFile, OSError, ValueError, IndexError, RuntimeError, csv.Error):
        return {}


def _minute_stop_input(row, read_day=None):
    """Read every minute from entry through the end of the labeled exit hour."""
    try:
        entry, exit_hour = (pd.Timestamp(row[key]) for key in ("entry_ts", "exit_ts"))
        entry, exit_hour = [
            (stamp.tz_localize("Asia/Seoul") if stamp.tzinfo is None else stamp).tz_convert("UTC")
            for stamp in (entry, exit_hour)
        ]
        ticker = row["ticker"]
        if (pd.isna(entry) or pd.isna(exit_hour) or not isinstance(ticker, str) or not ticker
                or exit_hour < entry or entry != entry.floor("min") or exit_hour != exit_hour.floor("h")):
            return None, "invalid_trade"
    except (KeyError, TypeError, ValueError, OverflowError):
        return None, "invalid_trade"
    if read_day is None:
        cache = _minute_cache_dir()
        read_day = lambda symbol, day: _minute_cache_day(cache, symbol, day)
    end = exit_hour + pd.Timedelta(hours=1)
    days = pd.date_range(entry.normalize(), (end - pd.Timedelta(minutes=1)).normalize())
    archives = {day.date(): read_day(ticker, day.date()) for day in days}
    if any(prices is None for prices in archives.values()):
        return None, "cache_missing"
    minutes = []
    for stamp in pd.date_range(entry, end, freq="min", inclusive="left"):
        prices = archives[stamp.date()].get(stamp.value // 1_000_000)
        if prices is None:
            return None, "no_minute"
        minutes.append((stamp, prices))
    return (exit_hour, minutes), None


def _checked_minute_stop(row, replay):
    """Return the simulated 3x PnL for a 5x stop signal, or an exclusion reason."""
    exit_hour, minutes = replay
    reason = row.get("exit_reason")
    side = row.get("side")
    if side not in ("short", "long") or reason not in ("take_profit", "timeout", "liquidation"):
        return None, "invalid_trade"
    direction = 1 if side == "short" else -1
    try:
        entry, leverage, entry_fee, exit_fee, amount = (
            Decimal(str(row[key])) for key in ("entry_price", "original_leverage", "entry_fee_pct", "exit_fee_pct", "amount")
        )
        if (not all(v.is_finite() for v in (entry, leverage, entry_fee, exit_fee, amount))
                or min(entry, leverage, amount) <= 0 or min(entry_fee, exit_fee) < 0):
            return None, "invalid_trade"
        entry_fee, exit_fee = entry_fee / 100, exit_fee / 100
        stop_move = -Decimal(str(LOSS_BOUNDARY)) / LEV5 - entry_fee
        liq5_move = Decimal(str(LIQUIDATION_PCT)) / 100
        original_liq = Decimal(1) / leverage - Decimal("0.02")
        stop_price = entry * (1 + direction * stop_move)
        target_move = None
        if reason == "take_profit":
            target_move = Decimal(str(row["take_profit_pct"])) / 100 / leverage + entry_fee + exit_fee
            if not target_move.is_finite() or target_move <= 0:
                return None, "invalid_trade"
        closing_price = Decimal(str(row["exit_price"])) if reason == "timeout" else None
    except (KeyError, InvalidOperation, ZeroDivisionError):
        return None, "invalid_trade"

    first_exit = None
    stop_fill = None
    stop_exclusion = None
    for stamp, prices in minutes:
        try:
            opened, high, low, close = (Decimal(str(price)) for price in prices)
            if not all(price.is_finite() for price in (opened, high, low, close)):
                return None, "no_minute"
            if not 0 < low <= min(opened, close) <= max(opened, close) <= high:
                return None, "no_minute"
        except (InvalidOperation, ValueError):
            return None, "no_minute"
        adverse, favorable = (high, low) if side == "short" else (low, high)
        adverse_move = direction * (adverse - entry) / entry
        favorable_move = direction * (entry - favorable) / entry
        open_move = direction * (opened - entry) / entry
        target_hit = target_move is not None and favorable_move >= target_move - Decimal("1e-12") / leverage
        liq_hit = adverse_move >= original_liq
        if first_exit is None:
            stop_hit = adverse_move >= stop_move
            target_on_open = target_hit and -open_move >= target_move - Decimal("1e-12") / leverage
            if stop_fill is None and stop_exclusion is None and stop_hit and not target_on_open:
                if open_move >= liq5_move or (target_hit and open_move < stop_move):
                    stop_exclusion = "ambiguous"
                else:
                    stop_fill = opened if open_move >= stop_move else stop_price
            if target_hit or liq_hit:
                first_exit = (stamp.floor("h"), "liquidation" if liq_hit else "take_profit")
    if reason == "timeout":
        if first_exit is not None or close != closing_price:
            return None, "replay_mismatch"
    elif first_exit != (exit_hour, reason):
        return None, "replay_mismatch"
    if stop_exclusion is not None:
        return None, stop_exclusion
    if stop_fill is None:
        return None, None
    price_return = direction * (entry - stop_fill) / entry
    return float((price_return - entry_fee - exit_fee) * leverage * amount), None


def _stop_sim(trades, split):
    """Report replay coverage and stop outcomes for the whole sample and both halves."""
    cache = _minute_cache_dir()
    read_day = lru_cache(maxsize=128)(lambda ticker, day: _minute_cache_day(cache, ticker, day))
    groups = {label: dict(n=0, stopped_n=0, covered_unstopped_n=0, no_minute_n=0, replay_mismatch_n=0,
                          pnl3_excluded=0.0, missed_rebound_pnl3=0.0, pnl3=0.0, reason_counts=Counter())
              for label in ("all", "h1", "h2")}
    records = [] if trades is None else trades.to_dict("records")
    for row in records:
        replay, reason = _minute_stop_input(row, read_day)
        fill = None
        if reason is None:
            fill, reason = _checked_minute_stop(row, replay)
        if reason in ("cache_missing", "no_minute"):
            bucket = "no_minute_n"
        elif reason is not None:
            bucket = "replay_mismatch_n"
        else:
            bucket = "covered_unstopped_n" if fill is None else "stopped_n"
        pnl = float(row.get("pnl", 0))
        half = "h1" if pd.Timestamp(row.get("ts", row.get("entry_ts"))) < split else "h2"
        for group in (groups["all"], groups[half]):
            group["n"] += 1
            group[bucket] += 1
            if reason is not None:
                group["reason_counts"][reason] += 1
                group["pnl3_excluded"] += pnl
            else:
                group["pnl3"] += pnl if fill is None else fill
                if fill is not None:
                    group["missed_rebound_pnl3"] += max(0, pnl)
    for group in groups.values():
        covered = group["stopped_n"] + group["covered_unstopped_n"]
        group["unstopped_n"] = group["covered_unstopped_n"] + group["replay_mismatch_n"]
        group["covered_ratio"] = covered / group["n"] if group["n"] else 0.0
        group["representative"] = False
        group["reason_counts"] = dict(group["reason_counts"])
    return groups


def summarize_backtest(trades, preds, split, *, account_records=None, account_source=None):
    result = summarize(trades, preds, split)
    if trades is None or trades.empty:
        result["reentry_block_sim"] = _reentry_block_report(trades, split)
        if MINUTE_STOP_SIM_ENABLED:
            result["minute_stop_sim"] = _stop_sim(trades, split)
        return result
    legacy = with_5x(trades)
    records = legacy.to_dict("records")
    account_index = {}
    accounts = list(account_records) if account_records is not None else []
    for account in accounts:
        if account.get("exchange") == "binance":
            key = _account_key(account.get("entry_time"), account.get("ticker"), account.get("side"))
            if key is not None:
                account_index.setdefault(key, []).append(account)
    trade_keys = [_account_key(row.get("entry_ts"), row["ticker"], row["side"]) for row in records]
    key_counts = Counter(trade_keys)
    changes, matched, modeled = [], [], []
    _mismatch_pairs = []
    for row, key in zip(records, trade_keys, strict=True):
        choices = account_index.get(key, [])
        account = choices[0] if len(choices) == 1 and key_counts[key] == 1 else None
        case = case_report(row, account)
        outcomes = case["model_5x"]
        modeled.append(outcomes)
        changed = {field: bool(row[field]) for field in ("loss", "touch", "liq5")
                   if outcomes[field] is not None and bool(row[field]) != outcomes[field]}
        if changed:
            changes.append({**{key: case[key] for key in ("ts", "ticker", "side", "recorded_adverse_pct", "model_5x")},
                            "legacy": changed})
        if account is not None:
            matched.append(case)
            _mismatch_pairs.append((case, account))
    groups = {}
    for name, keys in (("month", legacy.ts.dt.to_period("M")), ("hour_kst", legacy.ts.dt.hour), ("ticker", legacy.ticker)):
        groups[name] = {str(key): {"n": len(group), "loss_n": int(group.loss.sum()), "touch_n": int(group.touch.sum())}
                        for key, group in legacy.groupby(keys)}
    coverage = _account_match_coverage(account_index, key_counts, len(accounts), len(matched))
    if account_source is not None:
        coverage["source"] = account_source
    try:
        coverage["near_hour_diag"] = _near_hour_diag(coverage, records, trade_keys, account_index, _mismatch_pairs)
    except Exception as exc:
        coverage["near_hour_diag"] = {"error": str(exc)}
    report = {**result, "legacy_group_counts": groups,
            "model_5x": {"method": ESTIMATE_METHOD, "n": len(records),
                         "adverse_48h_period": "진입 뒤 48개 1시간 봉 전체",
                         "account_match_method": "바이낸스·종목·방향·KST 진입 시간대가 같고 일대일인 기록 연결. 공통 주문 식별자는 없음",
                         "time_basis": "캔들 ts_kst는 시작 시각, 백테스트 진입은 해당 1시간 봉의 종가 확정 시각",
                         **{f"{field}_n": sum(row[field] is True for row in modeled) for field in ("loss", "touch", "liq5")},
                         "uncertain_n": {field: sum(row[field] is None for row in modeled) for field in ("loss", "touch", "liq5")},
                         "classification_changes": changes, "account_matches": len(matched), "account_match_coverage": coverage,
                         "unmatched_account_n": len(accounts) - len(matched), "matched_account_examples": matched[:12]}}
    try:
        rows, misses = _account_model_mismatches(_mismatch_pairs)
        unknown_n = sum(row["mismatch_type"] == "unknown" for row in rows)
        report["model_5x"].update(account_model_mismatches=rows,
                                  account_model_mismatch_n=len(rows) - unknown_n,
                                  account_model_mismatch_unknown_n=unknown_n,
                                  account_model_mismatch_key_misses=misses)
    except Exception as exc:
        report["model_5x"]["account_model_mismatch_error"] = type(exc).__name__
    report["reentry_block_sim"] = _reentry_block_report(legacy, split, exit_offset=pd.Timedelta(hours=1))
    if MINUTE_STOP_SIM_ENABLED:
        report["minute_stop_sim"] = _stop_sim(trades, split)
    return report


def _half_sign(h1, h2):
    if pd.isna(h1) or pd.isna(h2) or h1 == 0 or h2 == 0:
        return "zero_or_missing"
    if h1 > 0 and h2 > 0:
        return "consistent_pos"
    if h1 < 0 and h2 < 0:
        return "consistent_neg"
    return "reversed"


assert _half_sign(46.77, -42.96) == "reversed"
assert _half_sign(-93.57, 43.78) == "reversed"
assert _half_sign(1, 2) == "consistent_pos"
assert _half_sign(0, 1) == "zero_or_missing"


# 새 청산율 열은 결측을 비청산으로 집계하며, 기존 with_5x(결측=청산)와 기준이 다름
def _filter_risk(trades):
    if trades.empty:
        return None, None
    time_col = "entry_ts" if "entry_ts" in trades else "ts"
    ordered = trades.sort_values(time_col, kind="stable")
    equity = ordered["pnl"].cumsum()
    peak = equity.cummax().clip(lower=0)
    dd3 = float((peak - equity).max())
    liqp = None
    if "liq" in trades:
        liqp = float(trades["liq"].fillna(False).astype(bool).mean() * 100)
    return dd3, liqp


def summarize(trades, preds, split, top=12):
    """trades: run_side_exit 결과, preds: ts·ticker·특성 열이 있는 예측 표."""
    if trades is None or trades.empty:
        return {"definition": "5배 ROI ≤ -30%", "n": 0, "stop_sim": _stop_sim_report(trades, split)}
    extra = [c for c in FEATURES if c not in trades.columns and c in preds.columns]
    t = trades
    if extra:
        t = t.merge(preds[["ts", "ticker", *extra]].drop_duplicates(["ts", "ticker"]),
                    on=["ts", "ticker"], how="left")
    t = with_5x(t)
    loss = t[t["loss"]]
    rest = t[~t["loss"]]
    touched = t[t["touch"]]
    calm = t[~t["touch"]]
    feats = [c for c in FEATURES if c in t.columns]

    def part(g):
        return {"n": int(len(g)), "loss_n": int(g["loss"].sum()),
                "loss_rate_pct": _num(g["loss"].mean() * 100 if len(g) else np.nan, 1),
                "touch_n": int(g["touch"].sum()),
                "touch_rate_pct": _num(g["touch"].mean() * 100 if len(g) else np.nan, 1),
                "liq5_n": int(g["liq5"].sum()), "pnl5": _num(g["pnl5"].sum(), 2),
                "loss_pnl5": _num(g.loc[g["loss"], "pnl5"].sum(), 2)}

    out = {
        "definition": ("loss=5배 최종 ROI ≤ -30% (최대역행 ≥18%면 5배 청산 -90%, 비용 7%) · "
                       "touch=보유 중 한 번이라도 5배 -30% 아래로 간 거래(역행 ≥5.3%, 회복한 것 포함). "
                       "12개월 전체 거래 대상, 3배 거래를 5배로 환산한 근사"),
        "leverage": LEV5, "threshold_roi": LOSS_ROI,
        "all": part(t),
        "halves": {"h1": part(t[t["ts"] < split]), "h2": part(t[t["ts"] >= split])},
        "pnl3_of_loss_cases": _num(loss["pnl"].sum(), 2),
        "feature_medians": {c: {"loss": _num(loss[c].median()), "not_loss": _num(rest[c].median()),
                                "touch": _num(touched[c].median()), "never_touch": _num(calm[c].median())}
                            for c in feats},
    }
    buckets = {}
    filters = []
    base_pnl3 = float(t["pnl"].sum())
    base_dd3, base_liqp = _filter_risk(t)
    for c in feats:
        s = t[c].astype(float)
        if s.notna().sum() < 10 or s.nunique() < 5:
            continue
        edges = sorted(set(float(x) for x in s.quantile(QUANTILES).values))
        bins = [-np.inf, *edges, np.inf]
        cat = pd.cut(s, bins=bins, include_lowest=True)
        rows = []
        for interval, g in t.groupby(cat, observed=True):
            rows.append({"range": f"{interval.left:.3g}~{interval.right:.3g}", "n": int(len(g)),
                         "loss_n": int(g["loss"].sum()),
                         "loss_rate_pct": _num(g["loss"].mean() * 100, 1),
                         "touch_rate_pct": _num(g["touch"].mean() * 100, 1),
                         "avg_roi5_pct": _num(g["roi5"].mean() * 100, 1)})
        buckets[c] = rows
        for edge in edges:
            for op, mask in ((">", s > edge), ("<", s < edge)):
                excluded = mask.fillna(False)
                removed = t[excluded]
                if len(removed) < max(5, 0.05 * len(t)) or len(removed) > 0.5 * len(t):
                    continue
                keep_op = "<=" if op == ">" else ">="
                h1_change = _num(-removed.loc[removed["ts"] < split, "pnl"].sum(), 2)
                h2_change = _num(-removed.loc[removed["ts"] >= split, "pnl"].sum(), 2)
                kept = t[~excluded]
                # 사전 선별용 근사이며 최종 판정은 rule_trial 실측을 따른다.
                dd3, liqp = _filter_risk(kept)
                filters.append({
                    "exclude": f"{c} {op} {edge:.4g}", "rule": f"({c} {keep_op} {edge:.4g})",
                    "removed_n": int(len(removed)), "removed_loss_n": int(removed["loss"].sum()),
                    "removed_loss_rate_pct": _num(removed["loss"].mean() * 100, 1),
                    "removed_touch_n": int(removed["touch"].sum()),
                    "pnl3_change": _num(-removed["pnl"].sum(), 2),
                    "pnl5_change": _num(-removed["pnl5"].sum(), 2),
                    "h1_pnl3_change": h1_change,
                    "h2_pnl3_change": h2_change,
                    "half_sign": _half_sign(h1_change, h2_change),
                    "kept_n": int(len(kept)),
                    "dd3_change": _num(dd3 - base_dd3, 2) if dd3 is not None else None,
                    "liqp_change": _num(liqp - base_liqp, 2) if liqp is not None else None,
                })
    base_rate = t["loss"].mean() if len(t) else 0
    filters = [f for f in filters if (f["removed_loss_rate_pct"] or 0) > base_rate * 100]
    filters.sort(key=lambda f: (-(f["removed_loss_rate_pct"] or 0), -(f["pnl3_change"] or 0)))
    out["feature_buckets"] = buckets
    out["filter_candidates"] = filters[:10]
    out["filter_note"] = (f"한 조건으로 거래를 뺐을 때 근사(순서 효과 무시). 기준 3배 손익 {base_pnl3:.2f}. "
                          "rule 열은 entry_rule에 그대로 쓸 수 있는 '남길 조건'.")
    cols = ["ts", "ticker", "roi5", "max_adverse_pct", *feats]
    worst = loss.sort_values("roi5").head(top)[[c for c in cols if c in loss.columns]]
    out["worst_cases"] = [
        {k: (v.isoformat() if isinstance(v, pd.Timestamp) else
             (_num(v) if isinstance(v, (float, np.floating)) else
              (int(v) if isinstance(v, (np.integer,)) else v)))
         for k, v in row.items()}
        for row in worst.to_dict("records")]
    recovered = t[t["touch"] & ~t["loss"]].sort_values("max_adverse_pct", ascending=False).head(8)
    out["touch_recovered_worst"] = [
        {k: (v.isoformat() if isinstance(v, pd.Timestamp) else
             (_num(v) if isinstance(v, (float, np.floating)) else
              (int(v) if isinstance(v, (np.integer,)) else v)))
         for k, v in row.items()}
        for row in recovered[[c for c in cols if c in recovered.columns]].to_dict("records")]
    if len(loss):
        out["by_month"] = {str(m): int(n) for m, n in loss.groupby(loss["ts"].dt.to_period("M")).size().items()}
        out["by_hour_kst"] = {int(h): int(n) for h, n in loss.groupby(loss["ts"].dt.hour).size().items()}
        repeat = loss["ticker"].value_counts()
        out["repeat_tickers"] = {k: int(v) for k, v in repeat[repeat >= 2].head(10).items()}
    out["stop_sim"] = _stop_sim_report(trades, split)
    return out


def _self_check_mismatch():
    def pair(ticker, model_roi, roi, leverages, *, liq=False, status="realized", hour=1):
        case = {"ts": f"2000-01-01T{hour - 1:02d}:00:00", "entry_ts": f"2000-01-01T{hour:02d}:00:00",
                "ticker": ticker, "side": "short", "model_5x": {"roi5": model_roi, "liq5": liq}}
        account = {"exchange": "binance", "ticker": ticker, "side": "short", "status": status,
                   "entry_time": f"2000-01-01 {hour:02d}:00:01", "actual_roi": roi, "actual_leverages": leverages}
        return case, account

    def check(condition):
        nonlocal passed
        if not condition:
            raise AssertionError(f"mismatch self-check failed at {passed + 1}")
        passed += 1

    passed = 0
    ace = pair("ACE", -0.30, 3.7698, [3])
    ava = pair("AVA", 0.1, -29.99, [5])
    swarms = pair("SWARMS", 0.15, -90.12, [3], hour=2)
    rows, misses = _account_model_mismatches([ace])
    check(not misses and len(rows) == 1 and rows[0]["mismatch_type"] == "model_loss_account_gain"
          and rows[0]["model_roi5"] == -30 and round(rows[0]["account_roi_5x_linear"], 3) == 6.283)
    check(_account_model_mismatches([ava]) == ([], {}))
    rows, misses = _account_model_mismatches([swarms])
    check(not misses and len(rows) == 1 and rows[0]["mismatch_type"] == "model_gain_account_loss"
          and round(rows[0]["account_roi_5x_linear"], 2) == -150.20)

    absent = pair("ABSENT", 0, 1, [5])
    absent[0]["model_5x"] = None
    for sample, reason in ((pair("NAN", -0.4, float("nan"), [5]), "account_nonfinite"),
                           (pair("ZERO", -0.4, 1, [0]), "account_lev_nonpositive"),
                           (pair("MULTI", -0.4, 1, [3, 5]), "multi_lev"),
                           (absent, "model_missing")):
        rows, misses = _account_model_mismatches([sample])
        check(not misses and len(rows) == 1 and rows[0]["mismatch_type"] == "unknown"
              and rows[0]["unknown_reason"] == reason)

    for key in ("roi5", "liq5"):
        incomplete = pair("MISS", -0.4, 1, [5])
        del incomplete[0]["model_5x"][key]
        rows, misses = _account_model_mismatches([incomplete, ace])
        check(misses == {key: 1} and len(rows) == 2 and rows[0]["mismatch_type"] == "model_loss_account_gain"
              and rows[1]["mismatch_type"] == "unknown" and rows[1]["unknown_reason"] == f"missing_key:{key}")
    check(_account_model_mismatches([]) == ([], {}))
    # 합성 입력으로 분류를 점검한다. 실제 매칭 자료는 별도 재실행에서 검증한다.
    t1 = pair("T1", -0.9, 3.77, [3], liq=True, status="realized")
    rows, misses = _account_model_mismatches([t1])
    check(not misses and len(rows) == 1 and rows[0]["mismatch_type"] == "model_loss_account_gain")
    samples = [swarms, t1, ava, ace]
    rows, misses = _account_model_mismatches(samples)
    check([r["ticker"] for r in rows] == ["ACE", "T1", "SWARMS"]
          and (rows, misses) == _account_model_mismatches(reversed(samples)))
    print(f"mismatch self-check: {passed}/{passed} passed")
