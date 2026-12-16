"""Replay sealed 2022 extreme-market clocks with a model fit on earlier hours."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import requests
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_2023_replay as december
import score_entry_binance_candle_funded_breadth_recovery as breadth
import score_entry_binance_funding_payments as funding
from score_entry_binance_candle_vintages import load_earlier
from score_entry_context import entry_returns
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


V = december.volatility
DENSE, STUDY, AUDIT = december.DENSE, december.STUDY, december.AUDIT
HOUR = pd.Timedelta(hours=1)
START, RESIDUAL, TUNE, TEST = map(pd.Timestamp, ("2021-01-01", "2021-07-01", "2021-10-01", "2022-01-01"))
FOLDER = december.inventory.RESULTS / ".cache"
INVENTORY = december.inventory.RESULTS / "verification/binance_2022_holdout_inventory_2026-12-16.json"
OUT = december.inventory.RESULTS / "verification/binance_2022_signed_direction_replay_2026-12-16.json"
RECEIPTS = FOLDER / "binance_2022_signed_direction_replay_receipts.json"
FEATURES = tuple(field for field in V.FEATURES if field != "flow4")
COLUMNS = [*december.FIELDS, "pooled_signed_strength"]
STATES = december.STATES
END = pd.Timestamp("2023-01-01")


def archive():
    directory = december.inventory.RESULTS.parent / "history_binance"
    raw = (directory / "_symbols.json").read_bytes()
    symbols = json.loads(raw.decode("utf-8-sig"))
    paths = [FOLDER / "trend-efficiency-2022-training", FOLDER / "trend-efficiency-2023-archive"]
    frames, hashes = {}, {}
    for contract, member in sorted(symbols.items()):
        ticker = member["coin"]
        inputs = [folder / f"{ticker}.pkl" for folder in paths if (folder / f"{ticker}.pkl").is_file()]
        if not contract.endswith("USDT") or not inputs:
            continue
        candles = pd.concat([pd.read_pickle(path)["frame"] for path in inputs]).sort_index()
        if candles.index.duplicated().any():
            raise ValueError(f"Duplicate hourly archive clock for {contract}")
        frames[(contract, ticker)] = candles.asfreq("h")
        hashes[contract] = sha256(pd.util.hash_pandas_object(candles, index=True).to_numpy().tobytes()).hexdigest()
    return frames, {"symbol_catalog_sha256": sha256(raw).hexdigest(), "contracts_and_hours_sha256": STUDY.proof_hash(hashes)}


def market_inputs(folder, last):
    panels = []
    for ticker in breadth.UNIVERSE:
        path = FOLDER / folder / f"{ticker}.pkl"
        if path.is_file():
            bars = pd.read_pickle(path)["frame"].loc[:last]
            panels.append(breadth.hourly_features(bars).rename_axis("ts").reset_index())
    raw = pd.concat(panels, ignore_index=True).assign(price_matches=lambda rows: rows.close.notna() & rows.atr_pct.notna())
    n = raw.loc[raw.price_matches].groupby("ts").size()
    market = breadth.rotation.ARCHIVE.market_states(raw).where(n.ge(18)).shift(freq=HOUR)
    return market.assign(market_state=market.market_regime,
                         breadth_bias=((market.bull - market.bear) / (market.bull + market.bear).replace(0., np.nan))
                         .fillna(0.).where(market.market_regime.notna()),
                         avg_atr=market.atr, market_change_4h=market.market_r4, market_change_1h=market.median1)


def reserve_2022(market):
    old = load_earlier()
    fields = december.inventory.WINDOW
    known = old.loc[old.timestamp.dt.year.eq(2022), fields].drop_duplicates()
    known = known.assign(timestamp=known.timestamp - STUDY.ROTATION.ENTRY, complete_at=known.complete_at + STUDY.ROTATION.ENTRY)
    root = december.inventory.RESULTS
    files = set(root.glob("score_entry_binance*.json")) | set((root / "independent-validation").glob("*.json"))
    declared, sources = set(), {}
    for file in sorted(files):
        raw = file.read_bytes()
        if b"2022-" in raw:
            windows = set(december.inventory.archived.action_windows(json.loads(raw), 2022))
            if windows:
                declared.update(windows)
                sources[file.name] = {"windows": len(windows), "sha256": sha256(raw).hexdigest()}
    published = pd.DataFrame(sorted(declared), columns=fields).astype("datetime64[ns]")
    blocked = december.inventory.PRIOR.EXCLUSION.merge_windows(pd.concat([known, published], ignore_index=True))
    clock = market.market_state.dropna().rename("market_regime").rename_axis("signal_at").reset_index()
    clock = clock.loc[clock.signal_at.dt.year.eq(2022)].assign(
        timestamp=lambda rows: rows.signal_at + STUDY.ROTATION.ENTRY, block_start=lambda rows: rows.signal_at.dt.to_period("M").dt.start_time)
    clock["complete_at"] = clock.timestamp + STUDY.ROTATION.HOLD
    clock = clock.loc[clock.complete_at.add(AUDIT.SETTLEMENT_LAG).lt(END)]
    unused = december.TOP.balanced.without_overlap(clock, blocked)
    selected = AUDIT.BOOK(unused.assign(probability=0., ticker=""))[december.CLOCK].sort_values("timestamp")
    counts = {name: rows.market_regime.value_counts().reindex(STATES, fill_value=0).to_dict()
              for name, rows in (("market_hours", clock), ("outside_prior_proposals", unused), ("nonoverlap", selected))}
    write_json(INVENTORY, {"status": "holdout_inventory_before_pricing", "observed_at_kst": kst_now().isoformat(),
                           "scope": "2022 previously unreserved by the listed local records; cohort source includes aggregate setup studies for 2022",
                           "counts": counts, "known_setup_proposal_windows": len(known), "explicit_source_reports": sources,
                           "available_clocks": STUDY.settlement.records(selected, december.CLOCK),
                           "exclusions_sha256": STUDY.proof_hash(STUDY.settlement.records(blocked, fields))})


def panels(frames, clocks):
    btc = DENSE.asset_features(frames[("BTCUSDT", "BTC")], include_flow=False)[["r4", "r24"]]
    btc = btc.rename(columns={"r4": "btc_r4", "r24": "btc_r24"}).shift(freq=HOUR)
    clock = clocks.set_index("signal_at")
    training, held = [], []
    for (contract, ticker), bars in frames.items():
        inputs = DENSE.asset_features(bars, include_flow=False).shift(freq=HOUR)
        valid = inputs.typical.ge(DENSE.market.MIN_QUOTE)
        targets = bars.close.rolling(4).count().shift(-3).eq(4).reindex(inputs.index, fill_value=False)
        prior = inputs.loc[valid & targets & (inputs.index >= START) & (inputs.index.hour % 4 == 0)
                           & (inputs.index + STUDY.ROTATION.HOLD + AUDIT.SETTLEMENT_LAG < TEST)]
        entry = bars.open.reindex(prior.index)
        exit_price = bars.close.shift(-3).reindex(prior.index)
        good = entry.gt(0.) & exit_price.gt(0.)
        prior, entry, exit_price = prior.loc[good], entry.loc[good], exit_price.loc[good]
        _, long = entry_returns(pd.Series("LONG", index=prior.index), entry, exit_price)
        _, short = entry_returns(pd.Series("SHORT", index=prior.index), entry, exit_price)
        training.append(prior.assign(signal_at=prior.index, timestamp=prior.index, contract=contract, ticker=ticker,
                                     complete_at=prior.index + STUDY.ROTATION.HOLD,
                                     proxy_long_net=long, proxy_short_net=short, long_net=long, short_net=short, verdict=None))
        x = inputs.loc[valid].reindex(clock.index).dropna(subset=["typical"])
        held.append(clock.loc[x.index].join(x).assign(signal_at=x.index, contract=contract, ticker=ticker, verdict=None,
                                                       cohort="prior_unreserved_2022", long_net=np.nan, short_net=np.nan))
    return tuple(DENSE.market_inputs(pd.concat(parts, ignore_index=True), btc) for parts in (training, held))


def forecasts(train, residual, proposed):
    books, counts = V.fit_and_score(train, residual, proposed, features=FEATURES)
    pooled = (books["pooled_residuals"].sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
              .drop_duplicates("signal_at"))
    local = books["regime_residuals"].loc[pooled.index]
    return local.assign(original_side=pooled.verdict, original_probability=pooled.probability,
                        pooled_signed_strength=pooled.signed_strength).sort_values("timestamp"), counts


def consistent(rows):
    return rows.signed_strength.ne(0.) & rows.verdict.eq("LONG").eq(rows.signed_strength.gt(0.))


def prepare():
    study_market = market_inputs("trend-efficiency-2023-archive", END - HOUR)
    if not INVENTORY.is_file():
        reserve_2022(study_market)
    source = INVENTORY.read_bytes()
    inventory = json.loads(source)
    frames, evidence = archive()
    market = pd.concat([market_inputs("trend-efficiency-2022-training", TEST - HOUR), study_market])
    market = market.loc[~market.index.duplicated(keep="last")]
    clocks = STUDY.CALIBRATION.history.intervals(pd.DataFrame(inventory["available_clocks"]))
    original_regime = clocks.signal_at.map(market.market_state)
    mismatched = original_regime.ne(clocks.market_regime)
    if mismatched.any():
        raise ValueError(f"The archived market inputs disagree with the inventory on {mismatched.sum()} reserved regimes")
    prior, expected = panels(frames, clocks)
    needed = [*FEATURES, "market_state", "return_scale"]
    prior = V.add_context(prior, market).dropna(subset=needed).assign(
        market_regime=lambda frame:frame.market_state, block_start=lambda frame:frame.signal_at.dt.to_period("M").dt.start_time)
    expected = V.add_context(expected, market).dropna(subset=needed)
    paid = prior.complete_at + AUDIT.SETTLEMENT_LAG
    train = prior.loc[paid.lt(RESIDUAL)]
    residual = prior.loc[prior.signal_at.ge(RESIDUAL) & paid.lt(TUNE)]
    tune = prior.loc[prior.signal_at.ge(TUNE) & paid.lt(TEST)]
    with threadpool_limits(limits=2):
        calibration, _ = forecasts(train, residual, tune)
        sealed, counts = forecasts(train, residual, expected)
    congruent = calibration.loc[consistent(calibration)]
    policy = december.prior_cuts(congruent)
    prior_checks = {state: {f"{cut:.2f}": AUDIT.quality(congruent.loc[congruent.market_regime.eq(state)
                                                                    & congruent.probability.ge(cut)])["verified"]
                            for cut in december.CUTS} for state in STATES}
    periods = {name: {"rows": len(frame), "clocks": frame.signal_at.nunique(),
                      "latest_finish_kst": frame.complete_at.max().isoformat()}
               for name, frame in (("fit", train), ("residual", residual), ("threshold", calibration))}
    plan = {"orders": STUDY.settlement.records(sealed, COLUMNS), "direction_confirmed_prior_cuts": policy}
    report = {"status": "sealed_before_exact_pricing", "observed_at_kst": kst_now().isoformat(),
              "inventory_sha256": sha256(source).hexdigest(), "initial_counts": inventory["counts"], **evidence,
              "seal_sha256": STUDY.proof_hash(plan), "plan": plan, "training_end_kst": TEST.isoformat(),
              "training_periods": periods, "residual_clocks_by_regime": counts, "features": list(FEATURES),
              "prior_proxy_cut_checks": prior_checks,
              "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
              "scope": "Prior frozen 2021 price proxies, chronological 2022 prices plus actual funding. Established local 2022 setup windows excluded. "
                       "Original candidate anchors come from still identifiable contracts with retained hourly files. This is historical research."}
    write_json(OUT, report)
    print("Sealed", len(sealed), "contracts from", expected.contract.nunique(), "conditions", policy, "training", periods, flush=True)
    return report


def compare(base, selected):
    quota = selected.groupby(["block_start", "market_regime"]).size().rename("count")
    ranked = base.sort_values(["probability", "signal_at"], ascending=[False, True]).join(quota, on=["block_start", "market_regime"])
    control = ranked.loc[ranked.groupby(["block_start", "market_regime"]).cumcount().lt(ranked["count"])]
    if len(control) != len(selected):
        raise ValueError("Matched reference must use the same month, regime and trade count")

    def scope(take, reference):
        delta = take.groupby("block_start").net_pct.sum().subtract(reference.groupby("block_start").net_pct.sum(), fill_value=0.)
        losses = lambda rows: rows.net_pct.le(0.).groupby(rows.block_start).sum()
        loss_delta = losses(reference).subtract(losses(take), fill_value=0)
        omitted = {month.isoformat(): {"net_delta_pct_points": float(delta.sum() - value),
                                      "losses_reduced": int(loss_delta.sum() - loss_delta.loc[month])}
                   for month, value in delta.items()}
        return {"equal_trade_count": len(take), "net_delta_pct_points": float(delta.sum()),
                "losses_reduced": int(loss_delta.sum()), "omitting_each_entry_month": omitted,
                "passes_55_profit_and_both_improvements": bool(STUDY.frontier.robust_at_cost(take) and omitted
                    and all(item["net_delta_pct_points"] > 0. and item["losses_reduced"] > 0 for item in omitted.values()))}

    return {"selected": december.metrics(selected), "pooled_same_month_regime_counts": december.metrics(control),
            **scope(selected, control), "matched_by_regime": {state: scope(selected.loc[selected.market_regime.eq(state)],
            control.loc[control.market_regime.eq(state)]) for state in STATES}}


def settle(report):
    source = INVENTORY.read_bytes()
    inventory = json.loads(source)
    plan = report["plan"]
    if sha256(source).hexdigest() != report["inventory_sha256"] or STUDY.proof_hash(plan) != report["seal_sha256"]:
        raise ValueError("Validate the same market clocks, scores and prior thresholds sealed before the exact quotes")
    orders = STUDY.CALIBRATION.history.intervals(pd.DataFrame(plan["orders"], columns=COLUMNS))
    clocks = STUDY.CALIBRATION.history.intervals(pd.DataFrame(inventory["available_clocks"]))
    if (not orders.signal_at.is_unique or orders.timestamp.shift(-1).lt(orders.complete_at).any()
            or not pd.MultiIndex.from_frame(orders[december.CLOCK]).isin(pd.MultiIndex.from_frame(clocks[december.CLOCK])).all()):
        raise ValueError("The price check must remain on disjoint slots from the reserved calendar")
    paid, coverage = STUDY.settlement.settle(orders.assign(net_pct=np.nan), pd.Timestamp(report["observed_at_kst"]), RECEIPTS)
    exact = paid.dropna(subset=["net_pct", "original_net_pct"])
    base = exact.assign(verdict=exact.original_side, probability=exact.original_probability, net_pct=exact.original_net_pct)
    aligned = consistent(exact)
    fixed = exact.probability.ge(TARGET)
    cut = exact.market_regime.map(plan["direction_confirmed_prior_cuts"]).astype(float)
    mode = {"fixed_55": exact.loc[fixed], "direction_confirmed_fixed_55": exact.loc[fixed & aligned],
            "direction_confirmed_from_prior": exact.loc[aligned & exact.probability.ge(cut)]}
    records = {key: compare(base, selected) for key,selected in mode.items()}
    updated = {**report, "status": "settled", "settled_at_kst": kst_now().isoformat(), "coverage_exact": coverage, "results": records,
               "baseline_own_55": december.metrics(base.loc[base.probability.ge(TARGET)]),
               "direction_disagreements_at_55": december.metrics(exact.loc[fixed & ~aligned]),
               "orders": STUDY.settlement.records(paid, [*COLUMNS, *STUDY.settlement.CASHFLOW_FIELDS])}
    write_json(OUT, updated)
    print("Exact", coverage["exact_funding"], "of", len(orders), flush=True)
    for name, arm in records.items():
        print(name, arm["selected"]["all"]["verified"], "losses avoided", arm["losses_reduced"], flush=True)
    return updated


def bounded_funding(report):
    if STUDY.proof_hash(report["plan"]) != report["seal_sha256"]:
        raise ValueError("Funding bounds must use the original frozen decisions")
    fields = [*COLUMNS, *STUDY.settlement.CASHFLOW_FIELDS]
    paid = STUDY.CALIBRATION.history.intervals(pd.DataFrame(report["orders"], columns=fields))
    order_map = {row["signal_at"]: row for row in report["plan"]["orders"]}
    if not all({field: row[field] for field in COLUMNS} == order_map[row["signal_at"]] for row in report["orders"]):
        raise ValueError("The funding bounds must use the sealed 70 forecasts")
    cash = STUDY.ROTATION.native.cash
    pending = paid.loc[paid.net_pct.isna()].assign(original_pick=lambda rows: rows.verdict, verdict="LONG")
    pending = pending.set_index(AUDIT.ACTION, drop=False).rename_axis(["clock_key", "contract_key", "side_key"])
    observed = pd.Timestamp(report["observed_at_kst"])
    paths, _ = cash.archive.BRACKETS.minute_paths(pending, observed=observed) if len(pending) else ({}, {})

    def bounds(item):
        key, row = item
        try:
            tape, _ = paths[key]
            entry, exit_price = float(tape[0, 0]), float(tape[-1, 3])
            start = row.signal_at - funding.MAX_PRIOR_AGE
            end = min(row.complete_at + cash.OUTSIDE, observed)
            _, events = funding.fetch_events(row.contract, start, end)
            active = events.loc[(events.index > row.timestamp) & (events.index < row.complete_at)].copy()
            missing = active.index[active.mark.isna()]
            limits = {stamp: funding.mark_range(row.contract, stamp) for stamp in missing}
            long_low, long_high = events.copy(), events.copy()
            for stamp, (low, high) in limits.items():
                long_low.at[stamp, "mark"], long_high.at[stamp, "mark"] = low, high
            details = {}
            for arm, side in (("trial", row.original_pick), ("baseline", row.original_side)):
                _, price = entry_returns(pd.Series([side]), entry, exit_price)
                v = row.copy()
                v["net_pct"], v["verdict"] = float(price.iat[0]), side
                # Validate complete event coverage and unambiguous timing before constructing a bound.
                funding.cashflows(v, entry, long_low, require_after=True)
                endpoints = pd.concat([funding.position_payments(v, entry, frame) for frame in (long_low, long_high)], axis=1)
                details[f"{arm}_net_low_pct"] = float(price.iat[0] + endpoints.min(axis=1).sum())
                details[f"{arm}_net_high_pct"] = float(price.iat[0] + endpoints.max(axis=1).sum())
            return {"signal_at": row.signal_at, "status": "bounded_mark", "fallback_events": len(limits), **details}
        except (KeyError, requests.RequestException, ValueError) as error:
            return {"signal_at": row.signal_at, "status": "unresolved", "detail": str(error)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(bounds, pending.iterrows()))
    exact = paid.dropna(subset=["net_pct", "original_net_pct"])
    exact = exact.assign(trial_net_low_pct=exact.net_pct, trial_net_high_pct=exact.net_pct,
                         baseline_net_low_pct=exact.original_net_pct, baseline_net_high_pct=exact.original_net_pct)
    columns = ["signal_at", "trial_net_low_pct", "trial_net_high_pct", "baseline_net_low_pct", "baseline_net_high_pct"]
    fallback = pd.DataFrame(receipts).reindex(columns=columns)
    values = pd.concat([exact[columns], fallback], ignore_index=True)
    measured = paid.merge(values, on="signal_at", validate="one_to_one")
    result = {"status": "funding_mark_bounds", "verified_at_kst": kst_now().isoformat(),
              "basis": "The public rate and exact settlement time are known. Where the event omits the mark, use both bounds of the mark candle covering that minute.",
              "exact": len(exact), "bounded_additional": sum(row["status"] == "bounded_mark" for row in receipts),
              **bound_summary(measured),
              "unresolved": [{**row,"signal_at": row["signal_at"].isoformat()} for row in receipts if row["status"] == "unresolved"],
              "per_clock": STUDY.settlement.records(measured, [*december.CLOCK, "contract", "verdict", "probability", *columns[1:]])}
    result["loss_breakdown_at_55"] = admitted_loss_breakdown(report, result)
    write_json(OUT, {**report, "funding_mark_bounds": result})
    print("Funding mark bounds:", result["exact"], "exact +", result["bounded_additional"], "bounded. At 55", result["at_55"], flush=True)


def interval(rows, arm="trial"):
    columns = [f"{arm}_net_low_pct", f"{arm}_net_high_pct"]
    complete = rows.dropna(subset=columns)
    low, high = (complete[column] for column in columns)
    n = len(rows)
    return {"entered": n, "exact_or_bounded": len(complete), "unresolved": n - len(complete),
            "wins_at_least": int(low.gt(0.).sum()), "wins_at_most": int(high.gt(0.).sum()) + n - len(complete),
            "net_low_pct_points": float(low.sum()) if len(complete) == n else None,
            "net_high_pct_points": float(high.sum()) if len(complete) == n else None}


def bound_summary(measured):
    keys = ["block_start", "market_regime"]
    selected = measured.loc[measured.probability.ge(TARGET)]
    quota = selected.groupby(keys).size().rename("count")
    eligible = measured.sort_values(["original_probability", "signal_at"], ascending=[False, True]).join(quota, on=keys)
    baseline = eligible.loc[eligible.groupby(keys).cumcount().lt(eligible["count"])]
    if len(baseline) != len(selected):
        raise ValueError("The funded bounds must preserve the same trade count per month and regime")

    def paired(take, pool):
        trial, base = interval(take), interval(pool, "baseline")
        low, high = "net_low_pct_points", "net_high_pct_points"
        delta = None if trial["unresolved"] or base["unresolved"] else [trial[low] - base[high], trial[high] - base[low]]
        return {"at_55": trial, "same_count_pooled_control": base, "same_count_net_delta_range_pct_points": delta,
                "losses_reduced_range": [trial["wins_at_least"] - base["wins_at_most"], trial["wins_at_most"] - base["wins_at_least"]]}

    return {**paired(selected, baseline),
            "by_regime_at_55": {state: interval(selected.loc[selected.market_regime.eq(state)]) for state in STATES},
            "same_count_by_regime": {state: paired(selected.loc[selected.market_regime.eq(state)], baseline.loc[baseline.market_regime.eq(state)])
                                     for state in STATES},
            "omitting_each_entry_month": {month.isoformat(): paired(selected.loc[selected.block_start.ne(month)],
                                                                     baseline.loc[baseline.block_start.ne(month)])
                                          for month in sorted(selected.block_start.unique())}}


def admitted_loss_breakdown(report, bounds):
    ranges = {row["signal_at"]: row for row in bounds["per_clock"]}
    price_only = {row["signal_at"]: row["net_pct"] for row in report["coverage_exact"]["funding_errors"] if row["verdict"] == "LONG"}
    fee, slip = report["fee_per_side"], report["slippage_per_side"]
    counts = {state: {"net_win": 0, "wrong_price_direction": 0, "right_price_direction_below_cost": 0,
                      "flat_price_loss": 0, "unresolved": 0} for state in STATES}
    direction_audit = {"score_and_strength_agree": 0, "price_aligned": 0, "price_opposed": 0, "flat": 0, "unpriced": 0}
    price_opposed = []
    for row in report["orders"]:
        if row["probability"] < TARGET:
            continue
        entry = row["signal_at"]
        result = ranges[entry]
        low, high = result["trial_net_low_pct"], result["trial_net_high_pct"]
        signed = funding.SIDE[row["verdict"]]
        direction_audit["score_and_strength_agree"] += int(row["signed_strength"] * signed > 0.)
        long_net = row["long_net_pct"]
        long_price = long_net - row["long_funding_pct"] if long_net is not None else price_only.get(entry)
        if long_price is None:
            price_outcome = "unpriced"
        else:
            ratio = (1. + fee + long_price / 100.) / (1. - fee) * (1. + slip) / (1. - slip)
            move = ratio - 1.
            if abs(move) <= 1.e-12:
                price_outcome = "flat"
            else:
                price_outcome = "price_aligned" if move * signed > 0. else "price_opposed"
            if price_outcome == "price_opposed":
                price_opposed.append({**{key: row[key] for key in ("signal_at", "contract", "market_regime", "verdict",
                                                                   "probability", "signed_strength")},
                                      "price_change_pct": 100. * move, "net_range_pct": [low, high]})
        direction_audit[price_outcome] += 1
        if low is not None and low > 0.:
            category = "net_win"
        elif high is not None and high <= 0.:
            category = {"price_aligned": "right_price_direction_below_cost", "price_opposed": "wrong_price_direction",
                        "flat": "flat_price_loss", "unpriced": "unresolved"}[price_outcome]
        else:
            category = "unresolved"
        counts[row["market_regime"]][category] += 1
    return {"by_regime": counts, "all": {key: sum(view[key] for view in counts.values()) for key in next(iter(counts.values()))},
            "direction_audit_at_55": direction_audit, "price_opposed_at_55": price_opposed}


def summarize_saved_bounds(report):
    bounds = report["funding_mark_bounds"]
    if STUDY.proof_hash(report["plan"]) != report["seal_sha256"]:
        raise ValueError("Keep the original entry ranking when summarizing funding ranges")
    frozen = STUDY.CALIBRATION.history.intervals(pd.DataFrame(report["plan"]["orders"], columns=COLUMNS))
    verified = STUDY.CALIBRATION.history.intervals(pd.DataFrame(bounds["per_clock"]))
    amounts = ["signal_at", "trial_net_low_pct", "trial_net_high_pct", "baseline_net_low_pct", "baseline_net_high_pct"]
    measured = frozen.merge(verified[amounts], on="signal_at", validate="one_to_one")
    if len(measured) != len(frozen) or len(measured) != len(verified):
        raise ValueError("Funding ranges must cover the original reserve calendar")
    updated = {**bounds, **bound_summary(measured), "loss_breakdown_at_55": admitted_loss_breakdown(report, bounds)}
    write_json(OUT, {**report, "funding_mark_bounds": updated})


if __name__ == "__main__":
    import sys

    current = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare()
    if current["status"] == "sealed_before_exact_pricing" and "--prepare-only" not in sys.argv:
        current = settle(current)
    if current["status"] == "settled" and "funding_mark_bounds" not in current and "--prepare-only" not in sys.argv:
        bounded_funding(current)
    elif "funding_mark_bounds" in current and "direction_audit_at_55" not in current["funding_mark_bounds"].get("loss_breakdown_at_55", {}):
        summarize_saved_bounds(current)
