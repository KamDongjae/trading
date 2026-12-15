"""Test direction evidence in the order of four fully closed hourly candles."""

from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_empirical_range as market
import score_entry_binance_candle_funded_nomination_calibration as nominated
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import ROOT, TARGET, kst_now
from simulation_review import read_json, write_json


MONTH, CAL, SCORE = nominated.month_rank, nominated.CAL, nominated.SCORE
ADMISSION, AUDIT, PARENT = nominated.ADMISSION, nominated.AUDIT, nominated.PARENT
OUT = nominated.OUT.with_stem("score_entry_binance_candle_funded_closed_path")
CLOSED_HOUR = pd.Timedelta(hours=1)
KEYS = ["signal_at", "contract"]
PATH = ["close_path_curvature", "wick_imbalance_change", "flow_body_disagreement_change"]
METHODS = ("endpoint", "candle_path", "regime_candle_path")


def path_features(bars):
    log_close = np.log(bars.close)
    start = log_close.shift(4)
    scale = np.log(bars.high.rolling(4).max() / bars.low.rolling(4).min()).replace(0., np.nan)
    interior = log_close.shift().rolling(3).mean()
    curvature = (interior - (start + log_close) / 2.) / scale

    log_open, high, low = map(np.log, (bars.open, bars.high, bars.low))
    by_hour_range = (high - low).replace(0., np.nan)
    upper_wick = high - np.maximum(log_open, log_close)
    lower_wick = np.minimum(log_open, log_close) - low
    wick = (lower_wick - upper_wick) / by_hour_range
    flow = (2. * bars.taker_buy_value / bars.value - 1.).where(bars.value.gt(0.) & bars.taker_buy_value.between(0., bars.value))
    imbalance = flow - (log_close - log_open) / by_hour_range
    wick_half = wick.rolling(2).mean()
    flow_half = imbalance.rolling(2).mean()
    features = pd.DataFrame({PATH[0]: curvature, PATH[1]: wick_half - wick_half.shift(2),
                             PATH[2]: flow_half - flow_half.shift(2)}, index=bars.index)
    return features.shift(freq=CLOSED_HOUR)


def archive_paths(books):
    rows = pd.concat([book[[*KEYS, "ticker"]] for book in books], ignore_index=True).drop_duplicates()
    parts = []
    for ticker, group in rows.groupby("ticker", sort=True):
        source = ROOT / "history_binance" / f"binance_{ticker}_1h.csv"
        if source.is_file():
            hourly = path_features(market.bars(source))
            parts.append(group.join(hourly, on="signal_at", validate="many_to_one"))
    if not parts:
        raise ValueError("Closed candle paths are unavailable for the priced archive")
    features = pd.concat(parts).set_index(KEYS)[PATH].sort_index()
    return features, sha256(features.to_json(orient="split", date_format="iso", double_precision=15).encode()).hexdigest()


def enriched(actions, paths):
    selected, reference = nominated.build_book(actions)
    selected = selected.join(paths, on=KEYS, validate="one_to_one")
    complete = np.isfinite(selected[PATH]).all(axis=1)
    return selected.assign(closed_path_available=complete), reference


def design(rows):
    states = np.column_stack([rows.market_regime.eq(state) for state in SCORE.STATES])
    changes = np.tanh(rows[["r1", "r4", "relative24"]].to_numpy() / [2., 4., 10.])
    endpoint = np.column_stack([np.ones(len(rows)), states, changes])
    sequence = np.tanh(rows[PATH].where(rows.closed_path_available, 0.).to_numpy() * [4., 1.5, 1.])
    regime_effects = np.einsum("ij,ik->ijk", states, sequence).reshape(len(rows), states.shape[1] * sequence.shape[1])
    return endpoint, np.column_stack([endpoint, sequence]), np.column_stack([endpoint, sequence, .5 * regime_effects])


def models(known, offered):
    decisive = known.loc[known.either_pays]
    label = decisive.long_pays.to_numpy(dtype=float)
    weights = weighted_windows(known).loc[known.either_pays].to_numpy()
    base = conditional_long(decisive)
    held = conditional_long(offered)
    movement = offered.calibrated_long + offered.calibrated_short
    result = {}
    for method, x, future in zip(METHODS, design(decisive), design(offered), strict=True):
        fitted = nominated.fit_offset(offsets(base).to_numpy(), x, label, weights)
        adjusted = expit(offsets(held) + future @ fitted)
        if method == "endpoint":
            endpoint = adjusted
        adjusted = adjusted.where(offered.closed_path_available, endpoint)
        result[method] = CAL.actions(offered.assign(calibrated_long=movement * adjusted, calibrated_short=movement * (1. - adjusted)))
    return result


def conditional_long(rows):
    movement = rows.calibrated_long + rows.calibrated_short
    return rows.calibrated_long.div(movement.where(movement.gt(0.))).fillna(.5)


def compare(books, method, state, cut):
    parent = nominated.compare(books, method, state, cut)
    if method in METHODS[1:]:
        controls = nominated.compare({**books, "fixed": books["endpoint"]}, method, state, cut)
        return {**parent, "versus_endpoint": controls,
                "passes_both_comparisons": parent["passes_55_profit_and_direction_order"] and controls["passes_55_profit_and_direction_order"]}
    return parent


def choose_rules(replay):
    rules = {}
    for state in SCORE.STATES:
        ready = []
        for method in METHODS[1:]:
            for cut in CAL.contract.pair.CUTS:
                proof = compare(replay, method, state, cut)
                if proof["passes_both_comparisons"]:
                    parent = proof["equal_count_vs_parent"]["net_delta_by_month_omission"]
                    endpoint = proof["versus_endpoint"]["equal_count_vs_parent"]["net_delta_by_month_omission"]
                    ready.append((min(*parent.values(), *endpoint.values()), proof["paid"]["n"], -cut, method))
        if ready:
            _, _, neg_cut, method = max(ready)
            rules[state] = {"method": method, "cut": -neg_cut}
    return rules


def walk(actions, paths):
    picked, reference = enriched(actions, paths)
    parts, receipts = [], {}
    for month, next_month in picked.groupby("block_start", sort=True):
        known = AUDIT.recent(picked, month)
        if nominated.readiness(known):
            baseline = {name: rows.loc[rows.block_start.eq(month)] for name, rows in reference.items()}
            parts.append({**baseline, **models(known, next_month)})
            receipts[month.isoformat()] = SCORE.fit_receipt(known, month)
    if not parts:
        raise ValueError("The closed candle study needs enough earlier settled directions")
    return picked, {name: pd.concat([part[name] for part in parts], ignore_index=True) for name in parts[0]}, receipts


def run():
    source, hashes, upstream, earlier, held = ADMISSION.archive.priced_books()
    windows = held[["calendar", "signal_at", "timestamp", "complete_at"]].drop_duplicates().sort_values("timestamp")
    if windows.timestamp.shift(-1).lt(windows.complete_at).any():
        raise ValueError("The price-path study requires distinct four-hour funding windows")
    previous = read_json(nominated.OUT)
    if previous["sources"] != hashes:
        raise ValueError("The candle comparison must use the same exact cashflows as the nominated parent")
    paths, path_hash = archive_paths((earlier, held))
    with threadpool_limits(limits=1):
        training, prior, upstream_folds = MONTH.prior_forecasts(earlier)
        known, replay, folds = walk(prior[PARENT], paths)
        timing = SCORE.fit_receipt(known, SCORE.REPLAY.BEFORE_2026)
        rules = choose_rules(replay)
        print("Pre-2026 closed candle rules", rules, flush=True)
        fitted, _ = MONTH.fit(training)
        calendars, coverage = {}, {}
        for calendar, group in held.groupby("calendar"):
            parent = CAL.actions(ADMISSION.apply_recalibration(ADMISSION.snapshot(earlier, group), fitted[PARENT]))
            selected, reference = enriched(parent, paths)
            coverage[calendar] = {"complete": int(selected.closed_path_available.sum()), "total": len(selected)}
            books = {**reference, **models(known, selected)}
            block = {}
            for state in ("all", *SCORE.STATES):
                row = {name: compare(books, name, state, TARGET) for name in ("fixed", *METHODS)}
                expected = previous["by_calendar"][calendar][state]["fixed"]["paid"]
                if not all(np.isclose(row["fixed"]["paid"][key], expected[key], atol=1.e-10, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
                    raise ValueError("The parent nominations must reproduce the previous paid returns")
                if state in rules:
                    row["prior_rule"] = compare(books, state=state, **rules[state])
                block[state] = row
            calendars[calendar] = block
            print(calendar, coverage[calendar], {name: block["all"][name]["paid"]["win_pct"] for name in METHODS}, flush=True)
    passed = [state for state in rules if all(book[state]["prior_rule"]["passes_both_comparisons"] for book in calendars.values())]
    keys = ("revision", "expanded_revision", *ADMISSION.returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": hashes, "closed_path_inputs_sha256": path_hash, "upstream_fit": upstream, "upstream_folds": upstream_folds,
                     "path_folds": folds, "path_fit": timing, "coverage": coverage, "rules_from_2025": rules,
                     "by_calendar": calendars, "passes_both_calendars_by_regime": passed})
    print("Closed candle rules passing both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
