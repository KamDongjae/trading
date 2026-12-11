"""Rank contracts with identical Binance entry clocks and directions using settled pairs."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression, Ridge

import score_entry_binance_candle_funded_downside_rank as downside
import score_entry_binance_candle_funded_empirical_range as market
import score_entry_binance_candle_funded_score_order_gate as order_gate
import score_entry_binance_candle_funded_session_movement as session
import score_entry_binance_candle_funding_competing_contracts as competing
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_dense_training as dense
import score_entry_binance_candle_rotation_volatility_ranking as ranking
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, MODEL = competing.audit, ranking.model
OUT = competing.OUT.with_stem("score_entry_binance_candle_funded_pair_ranking")
BOUNDARY = pd.Timestamp("2026-01-01")
STATES = ("up", "down", "range", "surge", "crash")
SIDES = ("LONG", "SHORT")
FIELDS = ("logit", "relative_move", "range_room", "flow")


def interval_fields(rows):
    signal = pd.to_datetime(rows.signal_at, format="ISO8601")
    entry = signal + pd.Timedelta(minutes=5)
    return rows.assign(signal_at=signal, timestamp=entry, complete_at=entry + pd.Timedelta(hours=4),
                       block_start=signal.dt.to_period("M").dt.start_time)


def same_direction(rows, reference):
    selected = reference[["signal_at", "contract", "verdict", "market_regime"]].rename(
        columns={"contract": "original_contract", "market_regime": "reference_regime"})
    book = rows.merge(selected, on="signal_at", validate="many_to_one")
    if not book.reference_regime.eq(book.market_regime).all():
        raise ValueError("A competing contract must use the same market regime and clock")
    long = book.verdict.eq("LONG")
    return book.assign(probability=book.p_long.where(long, book.p_short),
                       net_pct=book.net_pct.where(long, book.short_net_pct))


def read_rotation(args):
    snapshot = joblib.load(args.study_panel)
    earlier = joblib.load(args.hourly_panel)
    if (earlier["references"] != snapshot["references"]
            or earlier["exact_panel_sha256"] != sha256(args.study_panel.read_bytes()).hexdigest()
            or earlier["proxy_builder_sha256"] != sha256(Path(dense.__file__).read_bytes()).hexdigest()):
        raise ValueError("The earlier hourly features must belong to the published funded rotation panel")
    exact = MODEL.panel(snapshot["books"])
    scored, _ = dense.train_proxy(earlier["hourly"], exact)
    reference = MODEL.allocate(MODEL.actions(scored))
    prior = json.loads(ranking.OUT.read_bytes())
    if prior["references"] != snapshot["references"]:
        raise ValueError("The primary rotation archive has changed")
    for year, rows in reference.groupby(reference.signal_at.dt.year):
        expected = prior["results"]["original"]["annual"][str(year)]["all_clocks"]["before"]["verified"]
        observed = AUDIT.quality(rows)["verified"]
        if not all(np.isclose(observed[k], expected[k], atol=1e-10, rtol=0.)
                   for k in ("n", "wins", "sum_net_pct")):
            raise ValueError("Original funded rotation outcomes did not reconcile")
    book = same_direction(scored.drop(columns="verdict"), reference)
    return book, snapshot["references"]


def read_session():
    raw = session.OUT.read_bytes()
    report = json.loads(raw)
    if tuple(report[k] for k in ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")) != (
            AUDIT.FEE, AUDIT.SLIP, 5, 240):
        raise ValueError("The independent calendar does not use the same cost or holding assumptions")
    books = {name: interval_fields(pd.DataFrame(records)) for name, records in report["matched_quotes"].items()}
    fixed = books[session.CONTROL]
    base = fixed.assign(verdict=np.where(fixed.p_long.ge(fixed.p_short), "LONG", "SHORT"))
    candidates = pd.concat(books.values(), ignore_index=True)
    if candidates.groupby(["signal_at", "contract"])[["net_pct", "short_net_pct"]].nunique().gt(1).any(axis=None):
        raise ValueError("A transfer contract has more than one funded result for the same position")
    return same_direction(candidates.drop_duplicates(["signal_at", "contract"]), base), sha256(raw).hexdigest()


def read_high_scores(args, refs, observed):
    raw = downside.OUT.read_bytes()
    evidence = json.loads(raw)
    previous = order_gate.OUT.read_bytes()
    report = json.loads(previous)
    if (evidence["high_score_report_sha256"] != sha256(previous).hexdigest()
            or any(report["references"][key] != value for key, value in refs.items())):
        raise ValueError("High-score alternatives must reproduce the original funded score archive")
    rows = pd.DataFrame(evidence["scored_positions"]).loc[
        lambda df: df.cohort.eq(downside.NATIVE_TEST), ["signal_at", "contract", "verdict", "market_regime", "probability", "net_pct"]]
    original = interval_fields(rows.copy())
    checks = report["results"]["funded_archive_annual"]["2026"]["portfolios"]["fixed_55"]["portfolio"]
    baseline = AUDIT.quality(original)["verified"]
    if not all(np.isclose(checks[k], baseline[k], rtol=0., atol=1e-10) for k in ("n", "wins", "sum_net_pct")):
        raise ValueError("The original high-score validation did not reconcile")
    source = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    quotes = competing.paired.OVERLAP.cached_proposals(args.expanded_cache, 2026, source)["proposals"]
    new = quotes.merge(original[["signal_at", "contract", "verdict", "market_regime", "timestamp", "complete_at"]]
                       .add_prefix("original_"), left_on="signal_at", right_on="original_signal_at", validate="many_to_one")
    new = new.loc[new.contract.ne(new.original_contract)]
    if len(new) != len(original) or not new.signal_at.is_unique:
        raise ValueError("Each original high-score clock must identify one alternate contract")
    for field in ("timestamp", "complete_at", "market_regime"):
        if not new[field].eq(new[f"original_{field}"]).all():
            raise ValueError(f"The high-score alternative changes {field} at a fixed decision clock")
    native_long = new.verdict.eq("LONG")
    new = new.assign(p_long=new.p_native.where(native_long, new.p_reverse), p_short=new.p_reverse.where(native_long, new.p_native),
                     verdict="LONG")
    priced, coverage = competing.settle_alternatives(
        new.set_index(AUDIT.ACTION, drop=False).rename_axis(["clock_key", "contract_key", "side_key"]), observed, args.alternate_receipts)
    is_long = priced.original_verdict.eq("LONG")
    priced = priced.assign(verdict=priced.original_verdict, probability=priced.p_long.where(is_long, priced.p_short),
                           net_pct=priced.long_net.where(is_long, priced.short_net))
    fields = ["signal_at", "contract", "verdict", "market_regime", "timestamp", "complete_at", "block_start", "probability", "net_pct"]
    book = pd.concat([original.assign(original_contract=original.contract)[[*fields, "original_contract"]],
                      priced[[*fields, "original_contract"]]], ignore_index=True)
    return book, coverage, sha256(raw).hexdigest()


def hourly_inputs(rows, btc):
    close = rows.close
    change = 100. * np.log(close).diff(4).where(close.rolling(5).count().eq(5))
    ranges = pd.concat([rows.high - rows.low, (rows.high - close.shift()).abs(), (rows.low - close.shift()).abs()], axis=1)
    atr = (100. * ranges.max(axis=1).rolling(24, min_periods=24).median().shift() / close).clip(lower=.5)
    quote = rows.value.where(rows.value.gt(0.) & rows.taker_buy_value.between(0., rows.value))
    flow = (2. * rows.taker_buy_value.where(quote.notna()) - quote).rolling(4).sum() / quote.rolling(4).sum()
    return pd.DataFrame({"residual": (change - btc).div(atr),
                         "room_long": (100. * (rows.high.rolling(24).max().shift() / close - 1.)).div(atr),
                         "room_short": (100. * (close / rows.low.rolling(24).min().shift() - 1.)).div(atr),
                         "flow": flow}).shift(freq=market.HOUR)


def add_inputs(pool):
    root = market.ROTATION.ARCHIVE.ROOT / "history_binance"
    symbols = json.loads((root / "_symbols.json").read_text(encoding="utf-8-sig"))
    btc = market.bars(root / "binance_BTC_1h.csv").close
    btc = 100. * np.log(btc).diff(4).where(btc.rolling(5).count().eq(5))
    parts = []
    for contract, orders in pool.groupby("contract"):
        ticker = symbols[contract]["coin"]
        rows = market.bars(root / f"binance_{ticker}_1h.csv")
        data = hourly_inputs(rows, btc.reindex(rows.index)).reindex(orders.signal_at).set_axis(orders.index)
        direction = orders.verdict.map({"LONG": 1., "SHORT": -1.})
        long = direction.gt(0.)
        parts.append(orders.assign(logit=logit(orders.probability.clip(.025, .975)),
                                   relative_move=(data.residual * direction).clip(-5., 5.),
                                   range_room=data.room_long.where(long, data.room_short).clip(-4., 8.) / 2.,
                                   flow=(data.flow * direction) * 2.))
    return pd.concat(parts).sort_index()


def design(rows):
    base = rows[list(FIELDS)].to_numpy()
    contexts = [(rows.market_regime.eq(state)) for state in STATES] + [(rows.verdict.eq(side)) for side in SIDES]
    return np.column_stack([base, *(base * context.to_numpy()[:, None] * .5 for context in contexts)])


def fit(rows):
    used = rows.dropna(subset=[*FIELDS, "net_pct"])
    features = design(used)
    locations = pd.Series(np.arange(len(used)), index=used.index)
    first, second, weights, clocks = [], [], [], 0
    for _, group in used.groupby("signal_at"):
        pairs = list(combinations(locations.loc[group.index], 2))
        if pairs:
            a, b = zip(*pairs, strict=True)
            first.extend(a)
            second.extend(b)
            weights.extend([1. / len(pairs)] * len(pairs))
            clocks += 1
    x = features[first] - features[second]
    net = used.net_pct.to_numpy()
    advantage = (net[first] - net[second]).clip(-12., 12.)
    first_wins, second_wins = net[first] > 0., net[second] > 0.
    mixed = first_wins != second_wins
    weight = np.asarray(weights)
    if clocks < MIN_CALIBRATION or mixed.sum() < MIN_CALIBRATION:
        raise ValueError("Too few earlier settled clocks or win/loss pairs to fit both models")
    label = first_wins[mixed].astype(int)
    win = LogisticRegression(C=.25, fit_intercept=False).fit(
        np.vstack([x[mixed], -x[mixed]]), np.r_[label, 1-label], sample_weight=np.tile(weight[mixed] / 2., 2))
    value = Ridge(alpha=12., fit_intercept=False).fit(x, advantage, sample_weight=weight)
    return win, value, {"paired_training_clocks": clocks, "pairs": len(x), "win_loss_pairs": int(mixed.sum()),
                        "latest_training_exit_kst": used.complete_at.max().isoformat()}


def select(pool, win, value):
    feature_set = design(pool.fillna(dict.fromkeys(FIELDS, 0.)))
    scored = pool.assign(rank_win=win.decision_function(feature_set), rank_payoff=value.predict(feature_set))
    comparable = scored[list(FIELDS)].notna().all(axis=1).groupby(scored.signal_at).transform("all")
    original = scored.contract.eq(scored.original_contract)
    scored = scored.loc[comparable | original]
    scored = scored.assign(rank_combined=scored.rank_win + scored.rank_payoff / 3.)
    base = scored.loc[scored.contract.eq(scored.original_contract)]
    categories = {"original": base}
    for field in ("probability", "rank_win", "rank_payoff", "rank_combined"):
        candidates = scored.sort_values(["signal_at", field, "contract"], ascending=[True, False, True])
        categories[field] = candidates.drop_duplicates("signal_at")
    return scored, categories


def measure(pool, arms):
    baseline = arms["original"]
    available = pool.groupby("signal_at").contract.nunique()
    verified = pool.loc[pool.net_pct.notna()].groupby("signal_at").contract.nunique()
    multi = verified.index[verified.gt(1)]
    ceiling = pool.sort_values("net_pct", ascending=False).drop_duplicates("signal_at")
    report = {"decision_clocks": len(available), "funded_clocks": len(verified),
              "offered_competing_clocks": int(available.gt(1).sum()), "verified_competing_clocks": len(multi),
              "perfect_contract_selection_same_side": AUDIT.quality(ceiling),
              "perfect_selection_on_competing_clocks": AUDIT.quality(ceiling.loc[ceiling.signal_at.isin(multi)]),
              "scores": {field: score_win_order(pool, field, ("signal_at", "verdict"))
                         for field in ("probability", "rank_win", "rank_payoff", "rank_combined")}}
    results = {}
    for name, orders in arms.items():
        match = ranking.pair_outcomes(baseline, orders)
        on_competing = ranking.pair_outcomes(baseline.loc[baseline.signal_at.isin(multi)], orders.loc[orders.signal_at.isin(multi)])
        results[name] = {"comparison": match, "competing_only": on_competing,
                         "fixed_probability_floor": costs.robust(orders.loc[orders.probability.ge(TARGET)]),
                         "by_regime_and_side": {f"{state}/{side}": ranking.pair_outcomes(
                             baseline.loc[baseline.signal_at.isin(group.signal_at)], group)
                             for (state, side), group in orders.groupby(["market_regime", "verdict"])}}
    return {**report, "rules": results}


def run(args):
    rotation, refs = read_rotation(args)
    transfer, transfer_hash = read_session()
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    high, coverage, high_hash = read_high_scores(args, refs, observed)
    windows = high[["timestamp", "complete_at"]].drop_duplicates()
    high_windows = pd.IntervalIndex.from_arrays(windows.timestamp, windows.complete_at, closed="left")
    blocked = [row.signal_at for row in rotation.drop_duplicates("signal_at").itertuples()
               if high_windows.overlaps(pd.Interval(row.timestamp, row.complete_at, closed="left")).any()]
    rotation = rotation.loc[~rotation.signal_at.isin(blocked)]
    cohorts = {"rotation": rotation, "separate_session": transfer, "high_score": high}
    clocks = pd.concat([rows[["signal_at", "timestamp", "complete_at"]].drop_duplicates("signal_at")
                        for rows in cohorts.values()]).sort_values("timestamp", ignore_index=True)
    if clocks.timestamp.shift(-1).lt(clocks.complete_at).any():
        raise ValueError("Funded training and validation calendars must not overlap")
    pool = add_inputs(pd.concat([rows.assign(cohort=name) for name, rows in cohorts.items()], ignore_index=True))
    history = AUDIT.recent(pool.loc[pool.cohort.eq("rotation")], BOUNDARY)
    win, value, training = fit(history)
    results = {}
    for name, sample in pool.loc[pool.signal_at.ge(BOUNDARY)].groupby("cohort"):
        scores, arms = select(sample, win, value)
        results[name] = measure(scores, arms)
    write_json(OUT, {"references": refs, "measured_at_kst": observed.isoformat(), "session_source_sha256": transfer_hash,
                     "high_score_source_sha256": high_hash, "hold_minutes": 240, "entry_delay_minutes": 5,
                     "rotation_excluded_for_high_score_overlap_kst": [stamp.isoformat() for stamp in sorted(blocked)],
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "raw_win_floor": TARGET,
                     "fit_before_kst": BOUNDARY.isoformat(), "fit": training, "high_score_alternate_coverage": coverage,
                     "results": results,
                     "protocol": ("Fit same-clock winner and net-return differences on earlier funded rotation contracts, "
                                  "with one total unit of weight per clock. Include regularized adjustments by regime and direction "
                                  "for closed-hour relative return, room to prior extremes, and aggressive quote flow. Preserve "
                                  "the previous entry clock, side, costs and four-hour hold across all three later calendars.")})
    print("Evaluated funded paired ranking", {name: row["verified_competing_clocks"] for name, row in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--hourly-panel", type=Path, required=True)
    parser.add_argument("--alternate-receipts", type=Path, required=True)
    run(parser.parse_args())
