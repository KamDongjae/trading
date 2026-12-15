"""Test archived futures open interest and positioning on fixed four-hour entries."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
import requests

import score_entry_binance_candle_funding_market_transition as transition
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


AUDIT = transition.AUDIT
PAYOFF = transition.payoff
OUTPUT = PAYOFF.OUTPUT.with_stem("score_entry_binance_candle_funding_positioning")
ARCHIVE = "https://data.binance.vision/data/futures/um/daily/metrics"
BTC = "BTCUSDT"
STEP = pd.Timedelta(minutes=5)
TO_UTC = pd.Timedelta(hours=9)
LOOKBACK = pd.Timedelta(hours=4)
LAGS = (pd.Timedelta(minutes=15), pd.Timedelta(minutes=30))
HOLDOUT = pd.Timestamp("2025-01-01")
OI = "sum_open_interest"
TOP = "sum_toptrader_long_short_ratio"
FLOW = "sum_taker_long_short_vol_ratio"
FIELDS = (OI, TOP, FLOW)
POLICIES = ("verified_metrics", "avoid_crowded_build", "avoid_opposing_build", "require_aligned_build", "require_aligned_flow")


def parse_zip(data, symbol, day, *, fields=FIELDS):
    name = f"{symbol}-metrics-{day:%Y-%m-%d}.csv"
    with ZipFile(BytesIO(data)) as archive:
        with archive.open(name) as handle:
            frame = pd.read_csv(handle, usecols=["create_time", "symbol", *fields])
    clock = pd.to_datetime(frame.create_time, format="ISO8601")
    if not (frame.symbol.eq(symbol).all() and clock.notna().all()
            and clock.between(day, day + pd.Timedelta(days=1)).all()):
        raise ValueError(f"Invalid symbol or archive dates in {name}")
    payload = frame.loc[:, list(fields)].apply(pd.to_numeric, errors="coerce").set_axis(clock)
    return payload.where(np.isfinite(payload) & payload.gt(0.))


def read_day(cache, symbol, day, *, fields=FIELDS):
    stem = f"{symbol}-metrics-{day:%Y-%m-%d}.zip"
    path = cache / stem
    if path.is_file():
        try:
            data = path.read_bytes()
            return parse_zip(data, symbol, day, fields=fields), sha256(data).hexdigest(), None
        except (BadZipFile, KeyError, ValueError):
            pass
    url = f"{ARCHIVE}/{symbol}/{stem}"
    for attempt in range(2):
        try:
            response = requests.get(url, timeout=(5, 12))
            if response.status_code == 404:
                return None, None, "archive_day_missing"
            response.raise_for_status()
            data = response.content
            frame = parse_zip(data, symbol, day, fields=fields)
            with NamedTemporaryFile(dir=cache, suffix=".zip.tmp", delete=False) as stream:
                stream.write(data)
                temporary = Path(stream.name)
            try:
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            return frame, sha256(data).hexdigest(), None
        except (BadZipFile, KeyError, ValueError, requests.RequestException) as failure:
            if attempt:
                return None, None, str(failure)


def labels(signal_at, lag):
    # Allow a five-minute period after each archive label under either convention.
    latest = signal_at - TO_UTC - lag - STEP
    return pd.DatetimeIndex([latest - LOOKBACK, *pd.date_range(end=latest, periods=12, freq=STEP)])


def required_days(offers):
    required = set()
    for row in offers.itertuples():
        for lag in LAGS:
            for stamp in labels(row.signal_at, lag):
                day = stamp.normalize()
                for asset in (row.contract, BTC):
                    required.add((asset, day))
                    if stamp == day:
                        required.add((asset, day - pd.Timedelta(days=1)))
    return sorted(required)


def combine_days(parts):
    rows = pd.concat(parts).sort_index()
    # Midnight can be present in two adjacent files. Use only an identical duplicate.
    dup = rows.index.duplicated(keep=False)
    if dup.any():
        duplicates = rows.loc[dup].groupby(level=0)
        ambiguous = (duplicates.nunique(dropna=False) > 1).any(axis=1)
        rows = rows.loc[~rows.index.isin(ambiguous.index[ambiguous])]
    return rows.loc[~rows.index.duplicated()]


def archived_metrics(offers, cache):
    cache.mkdir(parents=True, exist_ok=True)
    needed = required_days(offers)
    print("Loading", len(needed), "public positioning archive days", flush=True)
    days, digests, failures = {}, {}, {}

    def fetch(key):
        return read_day(cache, *key)

    with ThreadPoolExecutor(max_workers=6) as pool:
        for count, ((asset, day), (data, digest, error)) in enumerate(zip(needed, pool.map(fetch, needed), strict=True), 1):
            key = f"{asset}/{day:%Y-%m-%d}"
            if error is None:
                days.setdefault(asset, []).append(data)
                digests[key] = digest
            else:
                failures[key] = error
            if count % 60 == 0:
                print("Positioning archives checked", count, "of", len(needed), flush=True)
    return {asset: combine_days(parts) for asset, parts in days.items()}, digests, failures


def features(rows, archive, lag):
    result = []
    empty = pd.DataFrame(columns=FIELDS, dtype=float)
    for row in rows.itertuples():
        clock = labels(row.signal_at, lag)
        asset = archive.get(row.contract, empty).reindex(clock)
        market = archive.get(BTC, empty).reindex(clock[[0, -1]])
        side = 1 if row.verdict == "LONG" else -1
        asset_start, asset_end = asset.iloc[0], asset.iloc[-1]
        oi_change = 100 * (asset_end[OI] / asset_start[OI] - 1.)
        btc_change = 100 * (market[OI].iloc[-1] / market[OI].iloc[0] - 1.)
        flow = np.log(asset[FLOW].iloc[1:])
        result.append((oi_change, oi_change - btc_change, side * np.log(asset_end[TOP]),
                       side * np.log(asset_end[TOP] / asset_start[TOP]),
                       side * flow.mean() if flow.notna().all() else np.nan))
    measured = pd.DataFrame(result, index=rows.index,
                            columns=["oi_change", "oi_above_btc", "signed_top_position", "signed_position_change", "signed_flow"])
    return rows.join(measured).assign(metrics_verified=measured.notna().all(axis=1))


def positioning_rule(rows, rule):
    if rule == "unfiltered":
        return rows
    build = rows.oi_change.ge(2.)
    crowd = build & rows.signed_top_position.ge(np.log(1.25))
    opposite = build & rows.signed_position_change.le(-np.log(1.05)) & rows.signed_flow.le(-np.log(1.05))
    aligned = build & rows.oi_above_btc.ge(2.) & rows.signed_position_change.ge(np.log(1.05))
    rules = {"verified_metrics": True, "avoid_crowded_build": ~crowd, "avoid_opposing_build": ~opposite,
             "require_aligned_build": aligned, "require_aligned_flow": ~crowd & rows.signed_flow.ge(np.log(1.05))}
    return rows.loc[rows.metrics_verified & rules[rule]]


def evaluate(weekly, offered):
    dynamic, receipts = transition.adaptive(weekly, offered, POLICIES, filter_rule=positioning_rule, holdout=HOLDOUT)
    output = {}
    for year, group in offered.groupby(offered.signal_at.dt.year):
        base = weekly.loc[weekly.signal_at.dt.year.eq(year)]
        _, booked, _ = transition.net_additions(base, group)
        with_metrics = positioning_rule(booked, "verified_metrics")
        record = {"offers": len(group), "verified_metrics": int(group.metrics_verified.sum()),
                  "booked_on_raw_55": len(booked), "booked_with_verified_metrics": len(with_metrics),
                  "raw_trade_score_order_on_verified_metrics": score_win_order(with_metrics, "probability", ("block_start", "market_regime", "verdict")),
                  "weekly_only": AUDIT.quality(AUDIT.execute(base, PAYOFF.BASE)),
                  "fixed_policies": {rule: transition.assessment(base, positioning_rule(group, rule))
                                     for rule in ("unfiltered", *POLICIES)},
                  "same_count_vs_raw_on_verified_metrics": {rule: transition.same_count(with_metrics, rule, filter_rule=positioning_rule)
                                                            for rule in POLICIES[1:]}}
        if year >= HOLDOUT.year:
            record["adaptive_policies"] = transition.assessment(base, dynamic.loc[dynamic.signal_at.dt.year.eq(year)])
        output[str(year)] = record
    return {"years": output, "training_receipts": receipts}


def main(args):
    ledger, refs, funding = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    model_refs = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    panel = PAYOFF.add_features(ledger, args.expanded_cache, model_refs)
    weekly, weekly_refs = transition.weekly_source(panel, refs)
    extra = panel.loc[panel.probability.ge(TARGET) & ~panel.signal_at.isin(weekly.signal_at)]
    years = sorted({int(ledger.signal_at.dt.year.min()), int(ledger.signal_at.dt.year.max())})
    markets = {key: transition.hourly_archive(key, years) for key in transition.MARKETS}
    extra = transition.phases(extra, markets)
    archive, digests, failures = archived_metrics(extra, args.metrics_cache)
    output = {}
    for lag in LAGS:
        lag_min = str(int(lag / pd.Timedelta(minutes=1)))
        measured = features(extra, archive, lag)
        output[lag_min] = evaluate(weekly, measured)
        print(lag_min, "minutes", {name: (view["added_only"]["verified"]["n"], view["added_only"]["verified"]["wins"],
                                        round(view["added_only"]["verified"]["sum_net_pct"], 2))
                                   for name, view in output[lag_min]["years"]["2026"]["fixed_policies"].items()}, flush=True)
    write_json(OUTPUT, {"references": {**refs, **weekly_refs}, "funding_coverage": funding, "metrics_source": ARCHIVE,
                        "archive_digests": digests, "archive_failures": failures, "fee_per_side": AUDIT.FEE,
                        "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                        "adaptive_evaluation_start_kst": HOLDOUT.isoformat(), "results": output,
                        "protocol": ("Leave another five minutes after each archived USD-M metrics label, followed by at least "
                                     "15 or 30 minutes before the sealed signal. Discard conflicting labels, nonpositive readings and incomplete "
                                     "required windows. Compare accepted candidates with equal-count controls from the same covered "
                                     "month, regime and direction. Freeze changes from earlier verified outcomes, retain the incumbent "
                                     "weekly calendar, and evaluate funded net returns over the same four-hour holding period.")})


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--metrics-cache", type=Path, required=True)
    main(parser.parse_args())
