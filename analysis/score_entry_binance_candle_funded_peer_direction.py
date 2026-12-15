"""Test closed-hour movement of correlated contracts as a Binance direction input."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_breadth_recovery as market
import score_entry_binance_candle_funded_four_action_calibration as calibration
import score_entry_binance_candle_funded_rank_two_switch as archives
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


PRIOR, STUDY, SCORE = calibration.PRIOR, calibration.STUDY, calibration.SCORE
OUT = calibration.OUTPUT.with_stem("score_entry_binance_candle_funded_peer_direction")
PEERS = tuple(ticker for ticker in market.UNIVERSE if ticker != "BTC")
HOUR = pd.Timedelta(hours=1)
LOOKBACK = 168
MIN_HISTORY = 120
RECENT_HOURS = 4
MAX_PEERS = 4
FIELDS = ["peer_count", "peer_last_hour", "peer_four_hours", "contract_minus_peers_four_hours"]
MODE = "regime_and_leader"


def hourly_returns(path, tickers):
    frames = {}
    history = STUDY.FRESH.DENSE.market
    for ticker in sorted(tickers):
        source = path / f"binance_{ticker}_1h.csv"
        if source.is_file():
            frames[ticker] = np.log(history.bars(source).close).diff().shift(freq=HOUR)
    if "BTC" not in frames:
        raise ValueError("The peer study requires the closed BTC reference candles")
    return pd.DataFrame(frames).sort_index()


def peer_features(past, recent, ticker, peers):
    if ticker == "BTC" or ticker not in past or not np.isfinite(recent[["BTC", ticker]]).all(axis=None):
        return (0, 0., 0., 0.)
    candidates = [peer for peer in peers if peer != ticker and peer in past]
    if not candidates:
        return (0, 0., 0., 0.)
    # Each BTC coefficient and neighbor uses only returns before the four-hour measurement.
    reference = past.BTC.to_numpy()[:, None]
    instruments = past[[ticker, *candidates]].to_numpy()
    known = np.isfinite(reference) & np.isfinite(instruments)
    btc = np.where(known, reference, 0.)
    values = np.where(known, instruments, 0.)
    n = known.sum(axis=0).clip(min=1)
    btc -= np.where(known, btc.sum(axis=0) / n, 0.)
    values -= np.where(known, values.sum(axis=0) / n, 0.)
    variance = (btc ** 2).sum(axis=0)
    beta = np.divide((values * btc).sum(axis=0), variance, out=np.zeros(len(n)), where=variance > 0.)
    residual = np.where(known, values - beta * btc, np.nan)
    scale = np.sqrt(np.nansum(residual ** 2, axis=0) / n)
    if n[0] < MIN_HISTORY or scale[0] < 1e-8:
        return (0, 0., 0., 0.)
    overlap = np.isfinite(residual[:, :1]) & np.isfinite(residual[:, 1:])
    count = overlap.sum(axis=0)
    centered = []
    for direction in (residual[:, :1], residual[:, 1:]):
        common = np.where(overlap, direction, 0.)
        centered.append(np.where(overlap, common - common.sum(axis=0) / count.clip(min=1), 0.))
    target, neighbors = centered
    denominator = np.sqrt((target ** 2).sum(axis=0) * (neighbors ** 2).sum(axis=0))
    similarity = np.divide((target * neighbors).sum(axis=0), denominator, out=np.zeros(len(count)), where=denominator > 0.)
    fresh = recent[[ticker, *candidates]].to_numpy() - recent.BTC.to_numpy()[:, None] * beta
    usable = (count >= MIN_HISTORY) & (scale[1:] >= 1e-8) & np.isfinite(fresh[:, 1:]).all(axis=0) & (similarity > 0.)
    selected = np.argsort(-similarity, kind="stable")
    selected = selected[usable[selected]][:MAX_PEERS]
    if not len(selected):
        return (0, 0., 0., 0.)
    peer_move = np.average(fresh[:, selected + 1] / scale[selected + 1], axis=1, weights=similarity[selected])
    own_move = fresh[:, 0].sum() / scale[0]
    return len(selected), float(peer_move[-1]), float(peer_move.sum()), float(own_move - peer_move.sum())


def attach(rows, history):
    features = []
    for signal, group in rows.groupby("signal_at", sort=False):
        hours = pd.date_range(end=signal, periods=LOOKBACK + RECENT_HOURS, freq=HOUR)
        usable = history.reindex(hours)
        before, recent = usable.iloc[:-RECENT_HOURS], usable.iloc[-RECENT_HOURS:]
        features.extend((index, *peer_features(before, recent, ticker, PEERS)) for index, ticker in group.ticker.items())
    compared = pd.DataFrame.from_records(features, columns=["row", *FIELDS]).set_index("row")
    return rows.join(compared, validate="one_to_one")


def peer_design(rows, mode):
    current = rows[FIELDS].to_numpy(dtype=float, copy=True)
    current[:, 0] /= MAX_PEERS
    current[:, 1:] = current[:, 1:].clip(-8., 8.) / 4.
    return np.column_stack([calibration.design(rows, mode), current])


def forecasts(training, offered):
    return {name: calibration.actions(calibration.forecast(training, offered, MODE, design_matrix=design))
            for name, design in (("without_peers", calibration.design), ("with_peers", peer_design))}


def compare(views, floor):
    base, amended = (views[name] for name in ("without_peers", "with_peers"))
    top = calibration.paid_four.top
    native = calibration.paid_four.native_control(base)
    control = top(base, ["probability"])
    ranked = top(amended, ["probability"])
    booked = ranked.loc[ranked.probability.ge(floor)]
    fixed_baseline = control.loc[control.probability.ge(floor)]
    raw = calibration.paid_four.compare(native, booked, ranked)
    matched = calibration.paid_four.compare(control, booked, ranked)
    return {"peer_model": raw, "no_peer_model_at_cut": calibration.paid_four.compare(native, fixed_baseline, control),
            "no_peer_matched_n": matched["same_count_native"], "net_delta_vs_no_peers_pct": matched["net_delta_at_same_count_pct"],
            "month_omissions_vs_no_peers_pct": matched["net_delta_by_month_omission"],
            "beats_raw_and_no_peers": bool(raw["passes_with_same_count_improvement"] and matched["passes_with_same_count_improvement"])}


def scope(panels, state):
    return {key: rows if state == "all" else rows.loc[rows.market_regime.eq(state)] for key, rows in panels.items()}


def learn(earlier):
    pieces = {"without_peers": [], "with_peers": []}
    for start, offered in earlier.groupby("block_start"):
        known = STUDY.AUDIT.recent(earlier, start)
        if known.signal_at.nunique() < 3 * MIN_CALIBRATION:
            continue
        SCORE.fit_receipt(known, start)
        for key, rows in forecasts(known, offered).items():
            pieces[key].append(rows)
    views = {key: pd.concat(rows, ignore_index=True) for key, rows in pieces.items()}
    rules = {}
    for state in SCORE.STATES:
        proposals = {floor: compare(scope(views, state), floor) for floor in calibration.contract.pair.CUTS}
        passing = {floor: proof for floor, proof in proposals.items() if proof["beats_raw_and_no_peers"]}
        if passing:
            rules[state] = max(passing, key=lambda floor: min(passing[floor]["month_omissions_vs_no_peers_pct"].values()))
    return rules


def run():
    original, added, sources = archives.sources()
    rows = calibration.contracts(archives.context.observations(original, added))
    root = STUDY.FRESH.ROTATION.ARCHIVE.ROOT
    history = hourly_returns(root / "history_binance", set(rows.ticker) | set(market.UNIVERSE))
    rows = attach(rows, history)
    feature_tape = rows[["signal_at", "contract", *FIELDS]].sort_values(["signal_at", "contract"])
    feature_digest = sha256(pd.util.hash_pandas_object(feature_tape, index=False).to_numpy().tobytes()).hexdigest()
    earlier = rows.loc[rows.calendar.eq(PRIOR.CALENDARS[0])]
    held = rows.loc[rows.calendar.isin(PRIOR.CALENDARS[1:])]
    cutoff = SCORE.REPLAY.BEFORE_2026
    fit = SCORE.fit_receipt(earlier, cutoff)
    if set(held.calendar) != set(PRIOR.CALENDARS[1:]) or held.signal_at.lt(cutoff).any():
        raise ValueError("Both validation calendars must follow the 2025-only peer fit")
    rules = learn(earlier)
    results = {}
    for calendar, rows in held.groupby("calendar"):
        panels = forecasts(earlier, rows)
        results[calendar] = {}
        for state in ("all", *SCORE.STATES):
            views = scope(panels, state)
            result = {"fixed_55": compare(views, TARGET)}
            if state in rules:
                result["prior_rule"] = compare(views, rules[state])
            results[calendar][state] = result
    passed = [state for state in rules if all(group[state]["prior_rule"]["beats_raw_and_no_peers"] for group in results.values())]
    coverage = {calendar: {"contract_windows": len(block), "with_peers": int(block.peer_count.gt(0).sum())}
                for calendar, block in pd.concat([earlier, held]).groupby("calendar")}
    costs = ("revision", "expanded_revision", *PRIOR.paper.COSTS)
    write_json(OUT, {**{key: original[key] for key in costs}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": {**sources, "features_sha256": feature_digest},
                     "fit": fit, "training_cutoffs_from_2025": rules, "peer_universe": list(PEERS), "past_hours": LOOKBACK,
                     "recent_hours": RECENT_HOURS, "feature_coverage": coverage, "by_calendar": results,
                     "passes_both_calendars_by_regime": passed})
    print("Peer direction", coverage, "prior rules", rules, "passed both", passed, flush=True)

if __name__ == "__main__":
    run()
