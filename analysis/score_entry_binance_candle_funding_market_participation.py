"""Test point-in-time market participation on frozen Binance funding directions."""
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
from score_entry_net_policy_audit import TARGET
from simulation_review import write_json


PLAN = direct.PLAN
ARCHIVE = PLAN.TWO.movement.archive
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_market_participation.json")
HOUR = pd.Timedelta(hours=1)
MIN_PEERS = 20
VOTES = ("four_hour_breadth", "breadth_change", "above_btc_breadth")
MODE_FIELDS = {"price_only": ("asset_move",), "market_participation": ("asset_move", "four_hour_breadth", "breadth_change"),
               "btc_relative_participation": ("asset_move", "above_btc_breadth", "breadth_change")}
DYNAMIC = "regime_participation_choice"
MODES = ("existing", *MODE_FIELDS, DYNAMIC)


def load_hourly(legacy, modern):
    parts = []
    if legacy.is_file():
        parts.append(pd.read_pickle(legacy)["frame"][["close", "volume"]])
    if modern.is_file():
        parts.append(pd.read_csv(modern, usecols=["ts_kst", "close", "volume"], parse_dates=["ts_kst"]).set_index("ts_kst"))
    joined = pd.concat(parts)
    return joined.loc[~joined.index.duplicated(keep="last")].sort_index().asfreq("1h")


def closed_returns(hourly):
    close = hourly.close.where(hourly.close.gt(0.) & hourly.volume.gt(0.))
    return 100. * close.pct_change(4, fill_method=None).where(close.notna().rolling(5).sum().eq(5))


def votes_at(hourly, clocks, bitcoin):
    moves = closed_returns(hourly)
    recent = moves.reindex(clocks)
    prior = moves.shift(4).reindex(clocks)
    observed = recent.notna() & prior.notna() & bitcoin.notna()
    r, old, btc = recent.fillna(0.).to_numpy(), prior.fillna(0.).to_numpy(), bitcoin.fillna(0.).to_numpy()
    values = np.column_stack((np.sign(r), (np.sign(r) - np.sign(old)) / 2., np.sign(r - btc)))
    return np.where(observed.to_numpy()[:, None], values, 0.), observed.to_numpy(dtype=int)


def add_participation(rows):
    legacy = ARCHIVE.ARCHIVES[2023]
    modern = ARCHIVE.ROOT / "history_binance"
    cache = {file.stem: file for file in legacy.glob("*.pkl") if file.name != ARCHIVE.FORECASTS[2023].name}
    csv_files = {file.name.removeprefix("binance_").removesuffix("_1h.csv"): file for file in modern.glob("binance_*_1h.csv")}
    universe = sorted((cache.keys() | csv_files.keys()) - {"BTC"})
    clocks = pd.DatetimeIndex(rows.signal_at.unique()).sort_values() - HOUR
    bitcoin = closed_returns(load_hourly(legacy / "BTC.pkl", modern / "binance_BTC_1h.csv")).reindex(clocks)
    totals = np.zeros((len(clocks), len(VOTES)))
    coverage = np.zeros(len(clocks), dtype=int)
    own = {}
    needed = set(rows.ticker)

    def load(ticker):
        bars = load_hourly(cache.get(ticker, legacy / f"{ticker}.pkl"), csv_files.get(ticker, modern / f"binance_{ticker}_1h.csv"))
        return votes_at(bars, clocks, bitcoin)

    print("Checking participation from", len(universe), "archived non-BTC contracts at", len(clocks), "hours", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, (ticker, (features, counts)) in enumerate(zip(universe, pool.map(load, universe), strict=True), start=1):
            totals += features
            coverage += counts
            if ticker in needed:
                own[ticker] = features, counts
            if index % 100 == 0:
                print("Hourly participation sources checked", index, flush=True)
    fragments = []
    for ticker, group in rows.groupby("ticker", sort=False):
        indices = clocks.get_indexer(group.signal_at - HOUR)
        eligible = coverage[indices].copy()
        votes = totals[indices].copy()
        if ticker in own:
            own_votes, own_count = own[ticker]
            votes -= own_votes[indices]
            eligible -= own_count[indices]
        normalized = np.divide(votes, eligible[:, None], out=np.zeros_like(votes), where=eligible[:, None] >= MIN_PEERS)
        fragments.append(pd.DataFrame(normalized, columns=VOTES, index=group.index).assign(peer_count=eligible))
    features = pd.concat(fragments)
    return rows.join(features, validate="one_to_one").assign(asset_move=(rows.prefill_move_pct / rows.atr_pct).clip(-2., 2.)), len(universe)


def score(rows):
    forecasts, receipts = interpretation.score_interpretations(rows, rows, mode_fields=MODE_FIELDS,
                                                                dynamic_name=DYNAMIC, evidence_key="participation_interpretation")
    probability = {}
    for name in MODES:
        share = (forecasts.long_share if name == "existing" else
                 forecasts[f"score_{name}"].where(forecasts.peer_count.ge(MIN_PEERS), forecasts.score_price_only))
        movement = forecasts.p_cost_move
        probability.update({f"{name}_long_net_win": movement * share, f"{name}_short_net_win": movement * (1. - share),
                            f"{name}_neither_net_win": 1. - movement})
    return forecasts.assign(**probability), receipts


def main(proposal_cache, baseline_cache, expanded_cache):
    hashes, original, reference, counts = overlap.references(proposal_cache)
    baseline = joblib.load(baseline_cache)
    weekly = json.loads(timing.OUTPUT.read_text(encoding="utf-8"))
    if baseline["source_sha256"] != hashes["funding_sha256"] or weekly["reference_sha256"] != hashes["funding_sha256"]:
        raise ValueError("Historical comparators must match the registered funding forecasts")
    sources = []
    for year, before in sorted(original.items()):
        stored = overlap.cached_proposals(expanded_cache, year, hashes)
        if stored is None:
            raise ValueError(f"Missing the verified pair archive for {year}")
        overlap.verify_proposals(stored["proposals"], before, counts[str(year)], year)
        sources.append(direct.inputs(stored["proposals"]))
    ledger = pd.concat(sources)
    if not ledger.index.is_unique:
        raise ValueError("A point-in-time proposal must appear once across years")
    featured, universe = add_participation(ledger)
    coverage = {str(year): {"proposals": len(group), "covered": int(group.peer_count.ge(MIN_PEERS).sum()),
                            "median_peers": float(group.peer_count.median()), "minimum_peers": int(group.peer_count.min())}
                for year, group in featured.groupby(featured.signal_at.dt.year)}
    print("Participation coverage", coverage, flush=True)
    forecast, receipts = score(featured)
    results = {}
    for year, rows in forecast.groupby(forecast.signal_at.dt.year):
        result = direct.compare(rows, baseline["forecasts"][year], weekly["results"][str(year)], reference[str(year)], year, modes=MODES)
        results[str(year)] = result
        for name, evidence in result.items():
            row = evidence["both_sides_55_and_wick"]["portfolio"]
            print(year, name, row["n"], row["wins"], round(row["sum_net_pct"], 2),
                  "long forecasts above 55", evidence["sides"]["LONG"]["55_before_wick"], flush=True)
    weekly_fit = direct.original_weekly(forecast, weekly, modes=("existing", "price_only", DYNAMIC))
    write_json(OUTPUT, {"references": hashes, "coverage": coverage, "archived_peer_files": universe, "minimum_peers": MIN_PEERS,
                        "monthly_evidence": receipts, "results": results, "original_calendar_refitted_weekly": weekly_fit, "win_floor": TARGET,
                        "entry_delay_minutes": PLAN.TWO.cohort.PRIMARY_DELAY, "hold_minutes": PLAN.TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": PLAN.funding.ARCHIVE.FEE, "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "protocol": ("Use only completed hourly prices from the available USD-M contract archives. Exclude BTC and the "
                                     "candidate contract from the peer calculation. Compare four-hour direction with the preceding four "
                                     "hours using the same peers at each clock, and compare peers against BTC over the same interval. "
                                     "Keep the funded cost-sized movement probability and learn a monotone conditional direction update "
                                     "using earlier settlements only. Freeze regime choices by earlier validation and use price-only if "
                                     "peer data are sparse. Keep the same 55% cutoff, entry window, prices and costs. Evaluate fixed "
                                     "candidate clocks and the refitted original-calendar weekly control and regime-choice policy.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
