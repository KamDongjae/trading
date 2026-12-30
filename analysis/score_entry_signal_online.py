"""Publish frozen entry-signal scores before the next quote when possible."""
import argparse
import hashlib
from io import BytesIO
import os
import sqlite3
import time

import joblib
import pandas as pd

from score_entry_context import five_regimes, new_entry_signals, prefill_opportunities, snapshot_regimes
from score_entry_context_calibration import BITHUMB_CONTEXT_TRIAL
from score_entry_coverage_shadow import readback as coverage_readback
from score_entry_net_policy_audit import HORIZON, ROOT, TARGET, kst_now, shadow_revision_history
import sys  # noqa: E402
sys.path.append(str(ROOT))  # [2026-12-30] data_paths: C:+D:\trading_data 둘 다 찾기
from data_paths import big_glob, big_path  # noqa: E402
from score_entry_opportunity_audit import (
    BITHUMB_BUNDLE, LEGACY_BITHUMB_SCORE_RECIPE, bithumb_score_recipe, blend_movement, magnitude_features,
)
from score_entry_policy_shadow import save_and_settle, start_recording
from score_entry_regime_audit import QUOTE_TOLERANCE, study_signals
from score_entry_signal_model_audit import BUNDLE_PATH, FIELD_NAMES, blend, feature_rows
from replay_collector_auto_entry import FIELDS
from simulation_review import write_json

REPORT = ROOT / "results/score_entry_signal_shadow_binance.json"
BITHUMB_REPORT = ROOT / "results/score_entry_signal_shadow_bithumb.json"
LOOKBACK = pd.Timedelta(hours=12)
PUBLICATION_WINDOW = pd.Timedelta(minutes=15)
NATIVE_JOURNALS = {"binance": "signal_outcomes_verdict_binance.csv", "bithumb": "signal_outcomes_verdict.csv"}


def recent_file(path, cutoff):
    with path.open("rb") as stream:
        header = stream.readline()
        initial = os.fstat(stream.fileno())
        if time.time() - initial.st_mtime < 2:
            raise OSError("Collector is appending a snapshot")
        size = initial.st_size
        start_of_data = stream.tell()
        block = 2**21
        while True:
            offset = max(start_of_data, size - block)
            stream.seek(offset)
            if offset > start_of_data:
                stream.readline()
            payload = stream.read(size - stream.tell())
            first, _, _ = payload.partition(b"\n")
            date = pd.to_datetime(first.split(b",", 1)[0].decode("ascii"), errors="coerce")
            if offset == start_of_data or (pd.notna(date) and date <= cutoff):
                break
            block *= 2
        if size != os.fstat(stream.fileno()).st_size or not payload.endswith(b"\n"):
            raise OSError("Collector file changed during the snapshot read")
    return pd.read_csv(BytesIO(header + payload), usecols=lambda c: c in FIELDS, low_memory=False)


def recent_market(now, venue="binance"):
    cutoff = now - LOOKBACK
    months = pd.period_range(cutoff, now, freq="M")
    if venue == "binance":
        files = [big_path(f"market_data_log_binance_{month.strftime('%Y%m')}.csv", ROOT) for month in months]
    elif venue == "upbit":
        files = [ROOT / "claude_view" / f"upbit_market_log_{month.strftime('%Y%m')}.csv" for month in months]
    else:
        files = []
        for path in sorted(ROOT.glob("market_data_log_v3_????????_????????.csv")):
            first, last = path.stem.rsplit("_", 2)[-2:]
            if first <= now.strftime("%Y%m%d") and last >= cutoff.strftime("%Y%m%d"):
                files.append(path)
    frames = [recent_file(path, cutoff) for path in files if path.is_file()]
    if not frames:
        raise FileNotFoundError("No collector file for the required period")
    market = pd.concat(frames, ignore_index=True)
    market.timestamp = pd.to_datetime(market.timestamp)
    if venue == "upbit":
        market = market.rename(columns={"price": "price_krw", "cvd_diff": "cvd_1h", "chg_30m": "chg_30m_pct"})
    price_field = "price_usd" if venue == "binance" else "price_krw"
    market = market.assign(price=market[price_field])
    if "interval" in market:
        market = market.loc[market.interval.eq("1h")]
    market = market.loc[market.timestamp.between(cutoff, now) & market.price.gt(0)].copy()
    for column in ("long_net4", "short_net4", "listing_days", "exp4"):
        if column not in market:
            market[column] = float("nan")
    if venue == "bithumb":
        paths = [ROOT / f"bithumb_auto_entry_inputs_{month.strftime('%Y%m')}.csv" for month in months]
        fields = ["timestamp", "ticker", "listing_days", "long_net4", "short_net4"]
        entries = [recent_file(path, cutoff)[fields] for path in paths if path.is_file()]
        if entries:
            inputs = pd.concat(entries, ignore_index=True)
            inputs.timestamp = pd.to_datetime(inputs.timestamp)
            inputs = inputs.drop_duplicates(["timestamp", "ticker"], keep="last")
            market = market.merge(inputs, how="left", on=["timestamp", "ticker"], suffixes=("", "_logged"))
            for name in fields[2:]:
                market[name] = market.pop(f"{name}_logged").combine_first(market[name])
    return market.sort_values(["timestamp", "ticker"]).drop_duplicates(["timestamp", "ticker"], keep="last")


def proposed_rows(market, bundle, now, started):
    eligible, _ = prefill_opportunities(
        market, now, now, started, PUBLICATION_WINDOW, model_start=bundle["frozen_at"],
    )
    new = market.loc[eligible].copy()
    if new.empty:
        return new
    state = five_regimes(market).reindex(new.index)
    movement_model = bundle.get("kind") == "movement_then_logged_side"
    if movement_model:
        state = state.where(state.ne("unknown"), snapshot_regimes(market).reindex(new.index))
    new["market_regime"] = state
    rows = feature_rows(bundle["venue"], market, new)
    if movement_model:
        rows = magnitude_features(rows)
        score = blend_movement(bundle["pooled"], bundle["own"], bundle["own_count"], rows)
        rows["probability"] = score[:, 0] * score[:, 1]
        rows["expected_net"] = bundle["mean"].predict(rows[list(FIELD_NAMES)])
    else:
        rows[["probability", "expected_net"]] = blend(rows, bundle["pooled"], bundle["own"], bundle["own_count"])
    required = {name: settings["cut"] for name, settings in bundle["criteria"].items()}
    rows["empirical_required_probability"] = rows.market_regime.map(required)
    fixed = rows.probability.ge(TARGET)
    if not movement_model:
        fixed &= rows.expected_net.gt(0)
    return rows.assign(
        required_probability=TARGET, model_direction=rows.verdict, fill_time=pd.NaT,
        empirical=rows.probability.ge(rows.empirical_required_probability),
        dynamic=fixed,
    )


def shadow_model_revision(bundle, venue):
    revision = bundle.get("revision") or joblib.hash({k: v for k, v in bundle.items() if k != "frozen_at"})
    if venue == "bithumb":
        current = bithumb_score_recipe()
        if current != bundle.get("score_recipe", LEGACY_BITHUMB_SCORE_RECIPE):
            revision = f"{revision}:{current}"
    return hashlib.sha256((revision + f":{venue}_prefill_v1").encode()).hexdigest()


def native_signal_readback(path, market, observed, started):
    try:
        native = pd.read_csv(path, usecols=["start", "ticker", "direction"]).rename(
            columns={"start": "timestamp", "direction": "verdict"},
        )
        native.timestamp = pd.to_datetime(native.timestamp, errors="raise")
    except (OSError, ValueError) as error:
        return {"status": "unavailable", "error": str(error)}
    start = max(started, observed - LOOKBACK)
    native = native.loc[native.timestamp.between(start, observed)].drop_duplicates()
    tape = market.loc[market.verdict.isin(("LONG", "SHORT")), ["timestamp", "ticker", "verdict"]].copy()
    tape["previous_same_direction"] = tape.groupby(["ticker", "verdict"]).timestamp.shift()
    tape["canonical_signal"] = new_entry_signals(market).reindex(tape.index)
    text_keys = {key: "string" for key in ("ticker", "verdict")}
    native = native.astype(text_keys)
    tape = tape.astype(text_keys)
    rows = native.merge(tape, on=["timestamp", "ticker", "verdict"], how="left", validate="one_to_one")
    gap = rows.timestamp - rows.previous_same_direction
    status = pd.Series("same_direction_not_a_new_edge", index=rows.index)
    status = status.mask(rows.canonical_signal.isna(), "not_matched_to_loaded_tape")
    status = status.mask(gap.lt(pd.Timedelta(hours=6)), "inside_six_hour_cooldown")
    status = status.mask(rows.canonical_signal.eq(True), "canonical_signal")
    rows = rows.assign(
        disposition=status,
        timestamp=rows.timestamp.dt.strftime("%Y-%m-%dT%H:%M:%S"),
        previous_same_direction=rows.previous_same_direction.dt.strftime("%Y-%m-%dT%H:%M:%S").fillna(""),
    )
    latest = rows.sort_values(["timestamp", "ticker"]).tail(5)
    return {"status": "available", "native_signals": len(rows), "disposition_counts": status.value_counts().to_dict(),
            "recent_verdicts": latest[["timestamp", "ticker", "verdict", "previous_same_direction", "disposition"]].to_dict("records")}


def refresh(venue="binance"):
    now = kst_now()
    report_path = REPORT if venue == "binance" else BITHUMB_REPORT
    journal = report_path.with_suffix(".sqlite")
    bundle = joblib.load(BUNDLE_PATH if venue == "binance" else BITHUMB_BUNDLE)
    if bundle["venue"] != venue or tuple(bundle["features"]) != tuple(FIELD_NAMES):
        raise ValueError(f"{venue} candidate and live feature list differ")
    if not bundle["last_known_outcome"] < bundle["block_start"] <= bundle["frozen_at"] <= now:
        raise ValueError(f"{venue} model violates point-in-time constraints")
    revision = shadow_model_revision(bundle, venue)
    started = start_recording(journal, now)
    market = recent_market(now, venue)
    active = now < bundle["expires_at"]
    scored = proposed_rows(market, bundle, now, started) if active else pd.DataFrame()
    measured = study_signals(market, now).dropna(subset=["net_pct"])
    measured = measured.assign(logged_signal=True, logged_net=measured.net_pct,
                               complete_at=measured.target + QUOTE_TOLERANCE)
    committed = kst_now()
    if committed >= bundle["expires_at"]:
        scored = pd.DataFrame()
    if not scored.empty:
        scored = scored.loc[scored.timestamp.ge(committed - PUBLICATION_WINDOW)]
    _, capture = prefill_opportunities(
        market, now, committed, started, PUBLICATION_WINDOW,
        model_start=bundle["frozen_at"], model_active=committed < bundle["expires_at"],
    )
    evidence = save_and_settle(journal, venue, [scored], measured, committed, revision, HORIZON)
    current, history = shadow_revision_history(evidence, revision)
    report = {
        "published_at_kst": committed.isoformat(), "model_revision": revision,
        "frozen_at_kst": bundle["frozen_at"].isoformat(), "expires_at_kst": bundle["expires_at"].isoformat(),
        "market_last_observed_kst": market.timestamp.max().isoformat() if not market.empty else None,
        "status": "shadow_only" if committed < bundle["expires_at"] else "expired_model_settlement_only",
        "venue": venue, "criteria": bundle["criteria"], "prospective": current, "prospective_history": history,
        "capture_audit": capture,
        "native_signal_readback": native_signal_readback(ROOT / NATIVE_JOURNALS[venue], market, now, started),
        "projected_regime_policy": "fixed_probability" if venue == "bithumb" else "fixed_probability_and_positive_forecast",
    }
    if venue == "bithumb":
        for trial, label in ((venue, "coverage"), (BITHUMB_CONTEXT_TRIAL, "context_calibration")):
            try:
                report[f"{label}_trials"] = coverage_readback(journal, trial, evidence, committed, revision)
            except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as error:
                report[f"{label}_trial_error"] = str(error)
    if venue == "binance":
        from score_entry_binance_hourly_shadow import refresh as refresh_hourly_trial

        try:
            report["archive_hourly_trial"] = refresh_hourly_trial(market, measured, now, journal, PUBLICATION_WINDOW)
        except (KeyError, OSError, TypeError, ValueError, sqlite3.Error) as error:
            report["archive_hourly_trial"] = {"status": "error", "message": str(error)}
    write_json(report_path, report)
    print(report["published_at_kst"], report["status"], report["prospective"]["published"],
          report["prospective"]["pre_entry_settled"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venue", choices=("binance", "bithumb"), default="binance")
    args = parser.parse_args()
    try:
        refresh(args.venue)
    except OSError as error:
        if "Collector" not in str(error):
            raise
        print(f"Skipping this poll: {error}", flush=True)
