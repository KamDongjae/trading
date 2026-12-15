"""Contrast pre-entry trade-flow confirmation and absorption on frozen funding scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_direct_outcomes as direct
import score_entry_binance_candle_funding_overlap as overlap
import score_entry_binance_candle_funding_refresh_timing as timing
import score_entry_binance_candle_funding_wick_direction as interpretation
import score_entry_binance_candle_taker_flow as taker
from score_entry_net_policy_audit import TARGET
from simulation_review import write_json


PLAN = direct.PLAN
MINUTE = PLAN.TWO.movement.minute
MARKET = PLAN.TWO.movement.confirmation.MARKET
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_taker_response.json")
MODE_FIELDS = {"price_only": ("asset_move",), "flow_confirmation": ("asset_move", "flow_with_price", "relative_flow"),
               "flow_absorption": ("asset_move", "flow_against_price")}
DYNAMIC = "regime_flow_choice"
MODES = ("existing", *MODE_FIELDS, DYNAMIC)


def load_minutes(rows):
    observations = rows[["contract", "signal_at"]].drop_duplicates()
    market = rows[["signal_at"]].drop_duplicates().assign(contract=MARKET)
    observed = pd.concat([observations, market]).drop_duplicates()
    days = (observed.signal_at - MINUTE.KST).dt.strftime("%Y-%m-%d")
    last_days = (observed.signal_at + pd.Timedelta(minutes=3) - MINUTE.KST).dt.strftime("%Y-%m-%d")
    if not days.equals(last_days):
        raise ValueError("The four closed minutes must share one UTC date on the hourly candidate calendar")
    tasks = observed.groupby(["contract", days]).signal_at.agg(list).to_dict()

    def day_features(task):
        key, signals = task
        _, tape, error, _ = MINUTE.acquire_day(key, flow=True)
        if tape is None:
            return [], {"contract": key[0], "date": key[1], "detail": error}
        values = []
        for start in signals:
            bars = tape.reindex(pd.date_range(start, periods=4, freq="min"))
            flow = taker.flow_measurement(bars)
            closes = bars.close.iloc[[1, 3]].to_numpy()
            if flow is not None and np.isfinite(closes).all() and (closes > 0.).all():
                values.append((key[0], start, flow[0], 100. * (closes[1] / closes[0] - 1.), float(bars.quote_volume.sum())))
        return values, None

    results, errors = [], []
    print("Checking four-minute taker flow on", len(tasks), "contract-days", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for count, (samples, error) in enumerate(pool.map(day_features, tasks.items()), start=1):
            results.extend(samples)
            if error is not None:
                errors.append(error)
            if count % 500 == 0:
                print("Taker-flow archive days checked", count, flush=True)
    lookup = pd.DataFrame(results, columns=["contract", "signal_at", "imbalance", "archived_prefill_move", "quote_turnover"]).set_index(["contract", "signal_at"])
    return lookup, errors


def add_features(rows, lookup):
    asset = lookup.reindex(pd.MultiIndex.from_frame(rows[["contract", "signal_at"]])).set_axis(rows.index)
    market = lookup.reindex(pd.MultiIndex.from_arrays([[MARKET] * len(rows), rows.signal_at])).set_axis(rows.index)
    for tape, field in ((asset, "prefill_move_pct"), (market, "prefill_market_pct")):
        covered = tape.archived_prefill_move.notna()
        if not np.allclose(tape.loc[covered, "archived_prefill_move"], rows.loc[covered, field], atol=1e-10, rtol=0.):
            raise ValueError("The taker-flow tape changed already frozen pre-entry quotes")
    price = (rows.prefill_move_pct / rows.atr_pct).clip(-2., 2.)
    flow = (2. * asset.imbalance).fillna(0.)
    both = asset.imbalance.notna() & market.imbalance.notna()
    shared = direct.context.shared_direction
    return rows.assign(asset_move=price, flow_with_price=shared(price, flow), flow_against_price=shared(price, -flow),
                       relative_flow=(asset.imbalance - market.imbalance).fillna(0.), flow_available=both)


def score(ledger):
    forecasts, receipts = interpretation.score_interpretations(ledger, ledger, mode_fields=MODE_FIELDS,
                                                                dynamic_name=DYNAMIC, evidence_key="flow_interpretation")
    columns = {}
    for name in MODES:
        if name == "existing":
            share = forecasts.long_share
        else:
            share = forecasts[f"score_{name}"].where(forecasts.flow_available, forecasts.score_price_only)
        movement = forecasts.p_cost_move
        columns.update({f"{name}_long_net_win": movement * share, f"{name}_short_net_win": movement * (1. - share),
                        f"{name}_neither_net_win": 1. - movement})
    return forecasts.assign(**columns), receipts


def main(proposal_cache, baseline_cache, expanded_cache):
    hashes, original, reference, counts = overlap.references(proposal_cache)
    baseline = joblib.load(baseline_cache)
    weekly = json.loads(timing.OUTPUT.read_text(encoding="utf-8"))
    if baseline["source_sha256"] != hashes["funding_sha256"] or weekly["reference_sha256"] != hashes["funding_sha256"]:
        raise ValueError("The taker-flow experiment requires both verified baseline books")
    frames = []
    for year, control in sorted(original.items()):
        cached = overlap.cached_proposals(expanded_cache, year, hashes)
        if cached is None:
            raise ValueError(f"Missing paired forecasts for {year}")
        overlap.verify_proposals(cached["proposals"], control, counts[str(year)], year)
        frames.append(direct.inputs(cached["proposals"]))
    ledger = pd.concat(frames)
    if not ledger.index.is_unique:
        raise ValueError("The replay must contain distinct origin proposals")
    lookup, errors = load_minutes(ledger)
    featured = add_features(ledger, lookup)
    covered = featured.flow_available.groupby(featured.signal_at.dt.year).agg(["sum", "size"])
    coverage = {str(year): {"covered": int(row["sum"]), "total": int(row["size"])} for year, row in covered.iterrows()}
    print("Taker-flow coverage", coverage, flush=True)
    forecast, receipts = score(featured)
    results = {}
    for year, rows in forecast.groupby(forecast.signal_at.dt.year):
        arms = direct.compare(rows, baseline["forecasts"][year], weekly["results"][str(year)], reference[str(year)], year, modes=MODES)
        results[str(year)] = arms
        for name, values in arms.items():
            row = values["both_sides_55_and_wick"]["portfolio"]
            print(year, name, row["n"], row["wins"], round(row["sum_net_pct"], 2), flush=True)
    original_weekly = direct.original_weekly(forecast, weekly, modes=MODES)
    write_json(OUTPUT, {"references": hashes, "coverage": coverage, "missing_archive_days": errors, "causal_fits": receipts,
                        "results": results, "original_calendar_adaptive_weekly": original_weekly, "win_floor": TARGET,
                        "hold_minutes": MINUTE.HOLD_MINUTES, "entry_delay_minutes": PLAN.TWO.cohort.PRIMARY_DELAY,
                        "fee_per_side": PLAN.funding.ARCHIVE.FEE, "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "protocol": ("Measure taker-buy quote flow on the first four closed minutes of each frozen proposal. Use the "
                                     "same per-ticker and BTC quote timestamps. Keep the funded probability of a cost-sized move, "
                                     "and update the conditional direction with price alone, with price-flow agreement and BTC-relative "
                                     "flow, or with a price move against taker flow. Compare both fixed approaches and a regime choice "
                                     "selected on earlier settled validation rows. Keep costs, 55% entry probability and one four-hour "
                                     "position. Compare the same instruments and a separately refitted original weekly calendar.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
