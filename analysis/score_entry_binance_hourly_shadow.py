"""Score new Binance signals with the frozen hourly model without placing orders."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.special import expit

from score_entry_binance_marginal_shadow import readback as weekly_cut_readback
from score_entry_binance_state_pause_shadow import readback as pause_readback
from score_entry_context import five_regimes, prefill_opportunities
from score_entry_context_calibration import offsets
from score_entry_net_policy_audit import HORIZON, ROOT, TARGET, kst_now, observed_target, score_win_order, shadow_revision_history
import sys  # noqa: E402
sys.path.append(str(ROOT))  # [2026-12-30] data_paths: C:+D:\trading_data 둘 다 찾기
from data_paths import big_glob, big_path  # noqa: E402
from score_entry_policy_shadow import connect, save_and_settle, start_recording
from score_entry_relative_cut_audit import nonoverlapping_entries
from score_entry_relative_strength import relative_features

import prob_model

BUNDLE = ROOT / "results/.cache/score_entry_binance_hourly_transfer.joblib"
ATR_BUNDLE = ROOT / "results/.cache/score_entry_binance_hourly_relative_atr.joblib"
SCOPE = "binance_hourly_transfer"
ATR_SCOPE = "binance_hourly_relative_atr"
API = "https://fapi.binance.com/fapi/v1/klines"
DIAGNOSTIC_FIELDS = ["timestamp", "ticker", "verdict", "model_profile", "long_model_profile", "p_up", "exp4",
                     "model_atr_pct", "r168", "regime_4h_ret", "regime_24h_ret"]


def normalize_diagnostics(rows):
    rows = rows.copy()
    rows.timestamp = pd.to_datetime(rows.timestamp)
    for field in ("p_up", "exp4", "model_atr_pct", "r168", "regime_4h_ret", "regime_24h_ret"):
        rows[field] = pd.to_numeric(rows[field], errors="coerce")
    return rows.drop_duplicates(["timestamp", "ticker", "verdict"], keep="last")


def diagnostics_tail(observed, window):
    frames = []
    for month in pd.period_range(observed - window, observed, freq="M"):
        path = big_path(f"binance_score_diagnostics_v2_{month.strftime('%Y%m')}.csv", ROOT)
        if not path.is_file():
            continue
        with path.open("rb") as file:
            header = file.readline()
            file.seek(0, 2)
            offset = max(len(header), file.tell() - 4 * 1024**2)
            file.seek(offset)
            if offset > len(header):
                file.readline()
            complete, _, _ = file.read().rpartition(b"\n")
        frames.append(pd.read_csv(BytesIO(header + complete), usecols=DIAGNOSTIC_FIELDS, low_memory=False))
    if not frames:
        return pd.DataFrame(columns=DIAGNOSTIC_FIELDS)
    rows = normalize_diagnostics(pd.concat(frames, ignore_index=True))
    return rows.loc[rows.timestamp.between(observed - window, observed)]


def closed_features(symbol, timestamp):
    # The collector logs naive KST. Query the last hour completed at that signal time.
    end = timestamp.tz_localize("Asia/Seoul").floor("h")
    cutoff = end.value // 1_000_000 - 1
    response = requests.get(API, params={"symbol": symbol, "interval": "1h", "limit": 209, "endTime": cutoff}, timeout=5)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, list) or not data:
        raise ValueError("Missing completed Binance candles")
    bars = pd.DataFrame([row[:6] for row in data], columns=["time", "open", "high", "low", "close", "volume"])
    times = pd.to_datetime(bars.pop("time"), unit="ms", utc=True)
    expected = pd.date_range(end=end.tz_convert("UTC") - pd.Timedelta(hours=1), periods=len(times), freq="h")
    if len(times) < 169 or not pd.DatetimeIndex(times).equals(expected.as_unit(times.dtype.unit)):
        raise ValueError("Incomplete or mistimed hourly candle history")
    return prob_model.ticker_features(bars.astype(float))


def make_input(row, symbols, candles=closed_features):
    if row.model_profile != "binance_v3" or (row.verdict == "LONG" and row.long_model_profile != "binance_v3"):
        return "non_v3_model_profile", None
    known = (row.p_up, row.exp4, row.model_atr_pct, row.r168, row.regime_4h_ret, row.regime_24h_ret)
    if not np.isfinite(known).all() or not 0 <= row.p_up <= 1:
        return "v3_diagnostic_incomplete", None
    try:
        features = candles(symbols.get(row.ticker, f"{row.ticker}USDT"), row.timestamp)
    except (requests.RequestException, ValueError, TypeError, IndexError):
        return "closed_candles_unavailable", None
    if features is None or not np.isfinite([features[k] for k in ("r4", "r24", "rsi", "atr_pct", "r168")]).all():
        return "closed_inputs_incomplete", None
    if not np.allclose([row.model_atr_pct, row.r168], [features["atr_pct"], features["r168"]], rtol=1e-7, atol=1e-8):
        return "closed_hour_mismatch", None
    short = row.verdict == "SHORT"
    sign = -1 if short else 1
    return "ready", {
        "edge": sign * row.exp4, "direction_prior": 1 - row.p_up if short else row.p_up,
        "atr_pct": row.model_atr_pct, "side_short": int(short), "signed_r4": sign * features["r4"],
        "signed_r24": sign * features["r24"], "signed_rsi": sign * features["rsi"],
        "signed_market4": sign * row.regime_4h_ret, "signed_market24": sign * row.regime_24h_ret,
        **{f"state_{state}": int(row.market_regime == state) for state in
           ("up", "down", "range", "surge", "crash", "unknown")},
    }


def score_inputs(rows, bundle):
    probability = pd.Series(index=rows.index, dtype=float)
    for side, group in rows.groupby("verdict"):
        raw = bundle["models"][side].predict_proba(group[list(bundle["features"])])[:, 1]
        probability.loc[group.index] = expit(offsets(pd.Series(raw, index=group.index)) + bundle["log_odds_shift"][side])
    return rows.assign(probability=probability, dynamic=probability.ge(TARGET))


def prepare(market, eligible, diagnostics, bundle, symbols):
    new = market.loc[eligible, ["timestamp", "ticker", "verdict", "long_score", "short_score"]].copy()
    if new.empty or diagnostics.empty:
        return pd.DataFrame(), ({"diagnostic_missing": len(new)} if len(new) else {})
    new["market_regime"] = five_regimes(market).reindex(new.index)
    new = new.merge(diagnostics, on=["timestamp", "ticker", "verdict"], how="left", validate="one_to_one",
                    indicator="diagnostic_join")
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = list(pool.map(lambda row: make_input(row, symbols) if row.diagnostic_join == "both"
                               else ("diagnostic_missing", None), new.itertuples(index=False)))
    statuses = Counter(status for status, _ in checks)
    ready = [i for i, (_, item) in enumerate(checks) if item is not None]
    rows = new.loc[ready].copy()
    if rows.empty:
        return rows, dict(statuses)
    inputs = pd.DataFrame([checks[i][1] for i in ready], index=ready)
    rows = score_inputs(pd.concat([rows, inputs], axis=1), bundle)
    return rows.assign(incumbent_score=rows.long_score.where(rows.verdict.eq("LONG"), rows.short_score),
                       model_direction=rows.verdict, expected_net=0., fill_time=pd.NaT,
                       empirical_required_probability=TARGET, required_probability=TARGET,
                       empirical=False), dict(statuses)


def paired_evidence(journal, revision, *, candidate_scope=SCOPE, reference_scope="binance"):
    with closing(connect(journal)) as db:
        rows = pd.read_sql_query("""
            SELECT o.signal_at, o.ticker, o.verdict, o.regime, o.net_pct, o.cost_win_probability AS hourly_score,
                   b.cost_win_probability AS original_score, o.projected_accepted AS hourly_accepted,
                   b.projected_accepted AS original_accepted
            FROM policy_signal o JOIN policy_signal b ON o.signal_at=b.signal_at AND o.ticker=b.ticker
                 AND o.verdict=b.verdict AND o.fill_at=b.fill_at AND o.net_pct=b.net_pct
            WHERE o.exchange=? AND o.model_revision=? AND b.exchange=?
                  AND o.published_at<o.fill_at AND b.published_at<b.fill_at
            """, db, params=(candidate_scope, revision, reference_scope))
    rows["timestamp"] = pd.to_datetime(rows.signal_at, format="ISO8601")
    rows["decision_period"] = rows.timestamp.dt.floor("3D")
    scores = {name: rows.loc[rows[f"{name}_accepted"].eq(1)].assign(probability=rows[f"{name}_score"])
              for name in ("original", "hourly")}
    return {"matched_pre_entry_outcomes": len(rows),
            "score_order": {name: score_win_order(rows, name, ("decision_period", "regime", "verdict"))
                            for name in ("original_score", "hourly_score")},
            "accepted": {name: observed_target(sample.net_pct) for name, sample in scores.items()},
            "nonoverlapping_4h": {name: observed_target(nonoverlapping_entries(sample).net_pct)
                                  for name, sample in scores.items()}}


def atr_trial(inputs, measured, observed, journal, window):
    if not ATR_BUNDLE.is_file():
        return {"status": "awaiting_frozen_model"}
    bundle = joblib.load(ATR_BUNDLE)
    if not bundle["latest_calibration_outcome"] < bundle["frozen_at"] <= observed:
        raise ValueError("Invalid relative ATR score chronology")
    scored = inputs
    if not scored.empty:
        scored = scored.loc[scored.timestamp.ge(bundle["frozen_at"])]
        if not scored.empty:
            scored = score_inputs(relative_features(scored), bundle)
    committed = kst_now()
    if not scored.empty:
        scored = scored.loc[scored.timestamp.ge(committed - window)]
    evidence = save_and_settle(journal, ATR_SCOPE, [scored], measured, committed, bundle["revision"], HORIZON)
    current, history = shadow_revision_history(evidence, bundle["revision"])
    try:
        state_pause = pause_readback(journal, ATR_SCOPE, bundle["revision"], committed)
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as error:
        state_pause = {"status": "error", "message": str(error)}
    try:
        weekly_cut = weekly_cut_readback(journal, ATR_SCOPE, bundle["revision"], committed)
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as error:
        weekly_cut = {"status": "error", "message": str(error)}
    try:
        from score_entry_binance_marginal_confirmation_shadow import refresh as confirmation_readback

        confirmation_trial = confirmation_readback(scored, weekly_cut, bundle["revision"])
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as error:
        confirmation_trial = {"status": "error", "message": str(error)}
    return {"status": "collecting", "published_at_kst": committed.isoformat(), "frozen_at_kst": bundle["frozen_at"].isoformat(),
            "model_revision": bundle["revision"], "threshold": TARGET, "current_poll_scored": len(scored),
            "prospective": current, "prospective_history": history,
            "paired_with_hourly_archive_model": paired_evidence(journal, bundle["revision"], candidate_scope=ATR_SCOPE,
                                                               reference_scope=SCOPE),
            "state_pause_trial": state_pause, "weekly_cut_trial": weekly_cut, "confirmation_5m_trial": confirmation_trial,
            "protocol": "Score the same already-validated live V3 input as the existing archive model. Add only the 4h and 24h direction-aligned coin return minus market return, divided by closed-hour ATR with a 0.2 percent floor. Use the same fixed probability threshold and prospective settlement table, under a distinct trial name. No additional candle fetch or order placement."}


def refresh(market, measured, observed, journal, window):
    if not BUNDLE.is_file():
        return {"status": "awaiting_frozen_model"}
    bundle = joblib.load(BUNDLE)
    if not bundle["latest_calibration_outcome"] < bundle["frozen_at"] <= observed:
        raise ValueError("Invalid archived score chronology")
    started = start_recording(journal, observed)
    eligible, capture = prefill_opportunities(market, observed, kst_now(), started, window, model_start=bundle["frozen_at"])
    inputs, statuses = pd.DataFrame(), {}
    if eligible.any():
        records = json.loads((ROOT / "history_binance/_symbols.json").read_text(encoding="utf-8"))
        symbols = {entry["coin"]: symbol for symbol, entry in records.items()}
        inputs, statuses = prepare(market, eligible, diagnostics_tail(observed, window), bundle, symbols)
    committed = kst_now()
    if not inputs.empty:
        inputs = inputs.loc[inputs.timestamp.ge(committed - window)]
    evidence = save_and_settle(journal, SCOPE, [inputs], measured, committed, bundle["revision"], HORIZON)
    current, history = shadow_revision_history(evidence, bundle["revision"])
    try:
        relative = atr_trial(inputs, measured, observed, journal, window)
    except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as error:
        relative = {"status": "error", "message": str(error)}
    return {"status": "collecting", "published_at_kst": committed.isoformat(), "model_revision": bundle["revision"],
            "frozen_at_kst": bundle["frozen_at"].isoformat(), "threshold": TARGET, "capture_audit": capture,
            "input_status": statuses, "prospective": current, "prospective_history": history,
            "paired_with_existing_binance_model": paired_evidence(journal, bundle["revision"]),
            "relative_atr_trial": relative,
            "protocol": "Parallel score of the same live Binance verdict edges. Use completed USDⓈ-M candles matched to the collector ATR and 168h return, V3 snapshot probabilities and market returns, and the logged live market regime. The archived market regime used a separate closed-hour reconstruction. Publish using the actual clock and evaluate only before the next recorded quote on the existing 4h prospective settlement. The archived model predicts win probability only; the empirical regime rule is disabled."}
