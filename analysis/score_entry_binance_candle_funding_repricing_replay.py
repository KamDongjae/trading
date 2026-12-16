"""Test whether already paid funding changes improve exact four-hour Binance direction forecasts."""

from functools import partial
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding as funding
from score_entry_binance_candle_funded_carry_gate import quote_schedule
import score_entry_binance_candle_two_minute_direction_replay as paired
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


severity, ARCHIVE, REF, STUDY, cross = paired.severity, paired.ARCHIVE, paired.REF, paired.STUDY, paired.cross
OUT = severity.OUT.with_stem("score_entry_binance_candle_funding_repricing_replay")
LOOKBACK = pd.Timedelta(hours=72)
PAYMENT_COUNT = 6
MIN_INTERVAL, MAX_INTERVAL = pd.Timedelta(minutes=30), pd.Timedelta(hours=12)
HOUR = pd.Timedelta(hours=1)
METHODS = ("relative_funding_level", "relative_funding_repricing", "repricing_and_next_payment")
INPUTS = ["asset_level", "btc_level", "asset_shift", "btc_shift", "asset_payments", "btc_payments", "schedules_known"]


def funding_snapshot(stream, signal):
    end = stream.index.searchsorted(signal, side="left")
    prior = stream.iloc[max(0, end - PAYMENT_COUNT - 1):end]
    if len(prior) != PAYMENT_COUNT + 1 or signal - prior.index[0] > LOOKBACK:
        return None
    latest = prior.index[-1]
    elapsed = prior.index.round("min").to_series().diff().iloc[1:]
    if not elapsed.between(MIN_INTERVAL, MAX_INTERVAL).all() or signal - latest > elapsed.iloc[-1] + MIN_INTERVAL:
        return None
    per_eight_hours = prior.iloc[1:].to_numpy() * 10_000. * 8. / (elapsed / HOUR).to_numpy()
    previous = float(np.median(per_eight_hours[:-1]))
    return latest, float(per_eight_hours[-1]), float(per_eight_hours[-1] - previous)


def verified_inputs(rows):
    catalog = json.loads((funding.ARCHIVE.ROOT / "history_binance/_symbols.json").read_bytes())
    contracts = {value["coin"]: key for key, value in catalog.items()}
    recognized = rows.loc[rows.ticker.map(contracts).eq(rows.contract)]
    tapes, downloads = funding.load_funding(recognized.assign(timestamp=recognized.signal_at), funding.CACHE, lookback=LOOKBACK)
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    market = tapes.get(funding.MARKET, empty)
    found = []
    for row in recognized.itertuples():
        stream = tapes.get(row.contract, empty)
        asset = funding_snapshot(stream, row.signal_at)
        btc = funding_snapshot(market, row.signal_at)
        if asset is not None and btc is not None:
            plans = [quote_schedule(tape, row.signal_at, row.timestamp, row.complete_at) for tape in (stream, market)]
            known = all(plan[-1] == "forecast" for plan in plans)
            counts = [plan[-2] for plan in plans] if known else [0, 0]
            found.append((row.Index, asset[0], btc[0], asset[1], btc[1], asset[2], btc[2], *counts, int(known)))
    cells = pd.DataFrame(found, columns=["row", "latest_asset_payment", "latest_btc_payment", *INPUTS]).set_index("row")
    if not cells.index.is_unique:
        raise ValueError("Each nominee must have one funding observation at its signal clock")
    featured = rows.join(cells, how="inner", validate="one_to_one")
    if (not featured.latest_asset_payment.lt(featured.signal_at).all() or not featured.latest_btc_payment.lt(featured.signal_at).all()
            or not np.isfinite(featured[INPUTS]).all(axis=None)):
        raise ValueError("Funding covariates must be finite and strictly earlier than each signal")
    coverage = {**downloads, "missing_ticker_contract_mapping": len(rows) - len(recognized),
                "positions_before_filter": len(rows), "positions_with_current_funding": len(featured),
                "positions_with_both_projected_schedules": int(featured.schedules_known.sum()),
                "by_cohort": {key: {"all": len(group), "covered": int(group.index.isin(featured.index).sum())}
                              for key, group in rows.groupby("cohort")}}
    return featured, coverage


def design(rows, method):
    relative = np.tanh((rows.asset_level - rows.btc_level) / 6.)
    btc = np.tanh(rows.btc_level / 5.)
    if method == METHODS[0]:
        return np.column_stack([relative, btc])
    repriced = np.tanh((rows.asset_shift - rows.btc_shift) / 6.)
    acceleration = np.tanh(rows.relative4 / 4.)
    pressure = [relative, btc, repriced, np.tanh(rows.btc_shift / 5.), repriced * acceleration.abs()]
    if method == METHODS[1]:
        return np.column_stack(pressure)
    projected_asset = np.tanh(rows.asset_payments)
    projected_btc = np.tanh(rows.btc_payments)
    return np.column_stack([*pressure, relative * projected_asset, repriced * projected_asset, btc * projected_btc])


def run():
    rows, terms, hashes = severity.source_rows()
    features, coverage = verified_inputs(rows)
    if features.empty:
        raise ValueError("No position has a verified pre-signal funding history")
    with threadpool_limits(limits=2):
        forecasts, training = paired.walk(features, predictor=partial(paired.forecast, methods=METHODS, feature_design=design))
    anchor = forecasts.pop(paired.CONTROL)
    original_filters = paired.confirmation_filters(anchor, forecasts, methods=METHODS[:2])
    forecasts.update({"funding_agreement": original_filters["require_minute_direction_agreement"],
                      "funding_strength_confirmation": original_filters[paired.STRENGTH_FILTER]})
    frames = {key: severity.admission_frames(anchor, predictions) for key, predictions in forecasts.items()}
    adaptive = {cohort: ARCHIVE.observe(frames, cohort, cross_calendar=False) for cohort in sorted(anchor.cohort.unique())}
    stamps = ["latest_asset_payment", "latest_btc_payment"]
    receipts = features.assign(**{name: features[name].map(pd.Timestamp.isoformat) for name in stamps})
    evidence = {"coverage": coverage, "training": training, "comparisons": {key: paired.compare(anchor, rated) for key, rated in forecasts.items()},
                "adaptive_six_hours": adaptive,
                "funding_features_sha256": STUDY.proof_hash(cross.RECORD(receipts, [*REF.KEYS, *stamps, *INPUTS]))}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
              "sources": {**hashes, "move_size_replay_sha256": sha256(severity.OUT.read_bytes()).hexdigest()},
              "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Normalize strictly earlier paid rates to a common eight-hour interval for the asset and BTC. Compare the last "
                       "settlement with the prior median before predicting price direction. Estimate upcoming payments only from the "
                       "regular schedule visible before the signal. The same nominees, trade timing, exact "
                       "funding and execution costs are used in each comparison. Match counts by month, regime and predicted side. "
                       "Training and six-hour selection only see past settlements. Later confirmation is mandatory."})
    print("Funding coverage", coverage["by_cohort"], flush=True)
    for key, comparisons in evidence["comparisons"].items():
        matched = comparisons["at_55_equal_month_regime_side_count"]["all"]
        print(key, comparisons["direction_same_contract"]["trial"]["price_hits"],
              matched["trial"]["n"], matched["trial"]["wins"], round(matched["net_delta_pct_points"], 4), flush=True)
    print("Six-hour paper admissions", {cohort: metrics["positions"]["paid"]["n"] for cohort, metrics in adaptive.items()}, flush=True)


if __name__ == "__main__":
    run()
