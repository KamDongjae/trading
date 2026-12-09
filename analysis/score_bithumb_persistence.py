"""Offline walk-forward tests of 4h continuation after a Bithumb rebound."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from score_entry_context import entry_returns, five_regimes
from score_entry_replacement_audit import settle
from score_long_entry_audit import compare, replay


DOWN = ("down", "crash")
PATH_FIELDS = ["entry_move", "dip", "recovery", "last_step"]
MARKET_FIELDS = ["exp4", "rsi", "rsi_delta", "atr_pct", "vol_z", "chg_30m_pct", "ema_gap", "relative_momentum"]
POLICIES = {
    "continuation_3h_4h": ("sustained", .03),
    "continuation_3h_4h_stronger_edge": ("sustained", .08),
    "continuation_2h_to_4h_retention": ("retained", .03),
    "continuation_2h_to_4h_progression": ("progressing", .02),
}
RELATIVE_POLICIES = {
    "relative_hold_cost_win": ("cost_win", .03),
    "relative_hold_cost_win_strict": ("cost_win", .05),
    "relative_hold_and_continue": ("sustained", .02),
    "relative_hold_on_30m_pressure": ("cost_win_30m", .03),
    "relative_hold_on_30m_pressure_strict": ("cost_win_30m", .05),
    "relative_hold_ranked_by_resilience": ("cost_win_30m", .03),
    "relative_hold_ranked_and_continue": ("sustained", .02),
}
RESILIENCE_POLICIES = ("relative_hold_ranked_by_resilience", "relative_hold_ranked_and_continue")


def entry_paths(rows, tapes):
    """Use signal price and quotes strictly before fill for dip and momentum."""
    paths = pd.DataFrame(index=rows.index, columns=[*PATH_FIELDS, "intermediate_quotes"], dtype=float)
    for ticker, group in rows.groupby("ticker", sort=False):
        stamps, prices = tapes[ticker]
        left = stamps.searchsorted(group.timestamp.to_numpy(), side="right")
        right = stamps.searchsorted(group.fill_time.to_numpy(), side="left")
        signal = group.signal_price.to_numpy()
        fill = group.fill_price.to_numpy()
        lows = np.array([min(price, prices[start:end].min()) if start < end else price
                         for start, end, price in zip(left, right, signal)])
        previous = np.where(left < right, prices[np.maximum(0, right - 1)], signal)
        paths.loc[group.index] = np.column_stack([
            100 * (fill / signal - 1), 100 * (1 - lows / signal),
            100 * (fill / lows - 1), 100 * (fill / previous - 1), right - left,
        ])
    return paths


def attach_outcomes(rows, quotes, as_of):
    matched = rows.copy()
    for hour in (2, 3, 4):
        matched["target"] = matched.fill_time + pd.Timedelta(hours=hour)
        matched = pd.merge_asof(
            matched.sort_values("target"),
            quotes.rename(columns={"timestamp": "quote_at", "price": "future_price"}),
            left_on="target", right_on="quote_at", by="ticker", direction="nearest",
            tolerance=pd.Timedelta(minutes=7),
        )
        _, net = entry_returns(pd.Series("LONG", index=matched.index), matched.fill_price, matched.future_price)
        matched[f"net_{hour}h"] = net.where(matched.target.le(as_of - pd.Timedelta(minutes=7)))
        matched = matched.drop(columns=["quote_at", "future_price"])
    full = matched[["net_2h", "net_3h", "net_4h"]].notna().all(axis=1)
    matched["sustained"] = (matched.net_3h.gt(0) & matched.net_4h.gt(0)).where(full)
    matched["retained"] = (matched.net_2h.gt(0) & matched.net_3h.gt(0) & matched.net_4h.gt(0)
                           & matched.net_4h.ge(.75 * matched[["net_2h", "net_3h"]].max(axis=1))).where(full)
    matched["progressing"] = (matched.net_3h.gt(matched.net_2h) & matched.net_4h.gt(matched.net_3h)
                              & matched.net_4h.gt(0)).where(full)
    matched["cost_win"] = matched.net_4h.gt(0).where(matched.net_4h.notna())
    return matched


def common_quote_market_move(snapshot, fill_quotes):
    paired = pd.concat([snapshot.price.rename("signal"), fill_quotes.rename("fill")], axis=1).dropna()
    return float((100 * (paired.fill / paired.signal - 1)).median()), len(paired)


def add_execution_features(rows, tape, benchmark):
    rows = rows.reset_index().rename(columns={"price": "signal_price"})
    rows = rows.join(entry_paths(rows, tape))
    return rows.assign(market_entry_move=benchmark, relative_entry_move=rows.entry_move - benchmark).set_index("ticker")


def predict_outcomes(rows, models):
    with threadpool_limits(limits=3):
        for label, (model, predictors) in models.items():
            rows[label] = model.predict_proba(rows[predictors])[:, 1]
    return rows


def persistence_bithumb(longs, market, as_of):
    delayed = replay(longs, market, 7)
    controls = settle(delayed, market, as_of)
    slots = delayed[delayed.market_regime.isin(DOWN) & delayed.fill_time.notna()]
    policies = {**POLICIES, **RELATIVE_POLICIES}
    plans = {name: delayed.assign(execution_ticker=delayed.ticker) for name in policies}
    diagnostics = {"down_slots": len(slots), "scored_slots": 0, "slots_with_confirmed_rebound": 0,
                   "training_blocks": []}
    diagnostics.update(dict.fromkeys((
        "slots_with_same_time_alternative", "slots_with_intermediate_alternative_quote",
        "slots_with_required_dip", "slots_with_dip_and_recovery", "slots_with_market_benchmark",
        "slots_with_market_decline", "slots_with_relative_hold", "slots_with_strict_relative_hold",
        "slots_with_30m_market_pressure", "slots_with_30m_relative_hold", "slots_with_strict_30m_relative_hold",
        "slots_with_resilience_ranked_candidates",
    ), 0))
    targets = tuple(dict.fromkeys(label for label, _ in policies.values()))
    if not slots.empty:
        quotes = market[["timestamp", "ticker", "price"]]
        tape = {ticker: (group.timestamp.to_numpy(), group.price.to_numpy())
                for ticker, group in quotes.groupby("ticker", sort=False)}
        pressure = market.groupby("timestamp").chg_30m_pct.transform("median")
        features = market.assign(
            ema_gap=100 * (market.price / market.ema20 - 1),
            relative_momentum=market.chg_30m_pct - pressure,
            market_30m_move=pressure,
        )
        features[MARKET_FIELDS] = features[MARKET_FIELDS].replace([np.inf, -np.inf], np.nan)
        times = quotes.timestamp.drop_duplicates()
        hourly = times.loc[~times.dt.floor("h").duplicated()]
        anchors = features.loc[features.timestamp.isin(hourly) & five_regimes(market).isin(DOWN),
                               ["timestamp", "ticker", "price", *MARKET_FIELDS, "market_30m_move"]].rename(
            columns={"price": "signal_price"})
        anchors["earliest"] = anchors.timestamp + pd.Timedelta(minutes=7)
        train = pd.merge_asof(
            anchors.sort_values("earliest"), quotes.rename(columns={"timestamp": "fill_time", "price": "fill_price"}),
            left_on="earliest", right_on="fill_time", by="ticker", direction="forward",
            tolerance=pd.Timedelta(minutes=8),
        ).dropna(subset=["fill_time"])
        train = train.join(entry_paths(train, tape))
        market_group = train.groupby(["timestamp", "fill_time"]).entry_move
        train["market_entry_move"] = market_group.transform("median").where(market_group.transform("size").ge(10))
        train["relative_entry_move"] = train.entry_move - train.market_entry_move
        train = attach_outcomes(train, quotes, as_of)
        snapshots = dict(tuple(features[features.timestamp.isin(slots.timestamp)].groupby("timestamp")))
        executable = quotes[quotes.timestamp.isin(slots.fill_time)].set_index(["timestamp", "ticker"]).price
        fields = [*MARKET_FIELDS, *PATH_FIELDS]
        relative_fields = [*fields, "market_entry_move", "relative_entry_move"]
        for begin in sorted(slots.timestamp.dt.floor("7D").unique()):
            past = train[train.target.le(begin - pd.Timedelta(minutes=7))]
            if len(past) < 500:
                continue
            models = {}
            label_rates = {}
            for label in targets:
                outcome = "cost_win" if label == "cost_win_30m" else label
                known = past.dropna(subset=[outcome])
                predictors = fields
                if label == "cost_win":
                    known = known.loc[known.market_entry_move.lt(0)]
                    predictors = relative_fields
                if label == "cost_win_30m":
                    known = known.loc[known.market_30m_move.le(-.10)]
                    predictors = [*relative_fields, "market_30m_move"]
                if len(known) < 500 or known[outcome].nunique() < 2:
                    continue
                model = HistGradientBoostingClassifier(max_iter=55, max_leaf_nodes=9, min_samples_leaf=100,
                                                       l2_regularization=1.0, early_stopping=False)
                with threadpool_limits(limits=3):
                    model.fit(known[predictors], known[outcome].astype(bool))
                models[label] = (model, predictors)
                label_rates[label] = 100 * float(known[outcome].mean())
            diagnostics["training_blocks"].append({
                "start_kst": str(begin), "rows": len(past),
                "training_label_rates_pct": label_rates,
            })
            block = slots[slots.timestamp.between(begin, begin + pd.Timedelta(days=7), inclusive="left")]
            for timestamp, group in block.groupby("timestamp"):
                snapshot = snapshots[timestamp].set_index("ticker")
                available = snapshot.loc[~snapshot.verdict.isin(["LONG", "SHORT"])].sort_values(
                    ["vol_24h_m", "ticker"], ascending=[False, True])
                used = set(group.ticker)
                used_resilience = used.copy()
                for slot in group.sort_values(["fill_time", "ticker"]).itertuples():
                    shortlist = available.loc[~available.index.isin(used)].head(3)
                    used.update(shortlist.index)
                    fill_quotes = executable.loc[slot.fill_time]
                    benchmark, benchmark_count = common_quote_market_move(snapshot, fill_quotes)
                    market_move = benchmark if benchmark_count >= 10 else np.nan
                    quoted = pd.concat([snapshot.loc[[slot.ticker]], shortlist]).assign(
                        fill_time=slot.fill_time, fill_price=fill_quotes)
                    rows = add_execution_features(quoted.dropna(subset=["fill_price"]), tape, market_move)
                    rows = predict_outcomes(rows, models)
                    original = rows.loc[slot.ticker]
                    possible = rows.loc[rows.index != slot.ticker]
                    dipped = possible.loc[possible.dip.ge(.10)]
                    recovered = dipped.loc[dipped.recovery.ge(.15)]
                    confirmed = recovered.loc[recovered.last_step.gt(0)]
                    declining = benchmark_count >= 10 and benchmark < 0
                    holding = possible.loc[possible.relative_entry_move.ge(.20)] if declining else possible.iloc[:0]
                    strict = holding.loc[holding.relative_entry_move.ge(.35) & holding.entry_move.ge(-.10)]
                    if not declining or benchmark > -.10:
                        strict = strict.iloc[:0]
                    market_30m_declining = original.market_30m_move <= -.10
                    hold_30m = possible.loc[possible.relative_momentum.ge(.20)
                                            & possible.relative_entry_move.ge(-.05)]
                    if not market_30m_declining:
                        hold_30m = hold_30m.iloc[:0]
                    strict_30m = hold_30m.loc[hold_30m.relative_momentum.ge(.35)
                                             & hold_30m.relative_entry_move.ge(0)]
                    resilience = possible.iloc[:0]
                    if market_30m_declining and benchmark_count >= 10:
                        pool = available.loc[~available.index.isin(used_resilience)
                                             & available.vol_24h_m.ge(available.vol_24h_m.median())
                                             & available.relative_momentum.ge(.20)].assign(
                            fill_time=slot.fill_time, fill_price=fill_quotes)
                        pool["relative_fill"] = 100 * (pool.fill_price / pool.price - 1) - benchmark
                        ranked = pool.loc[pool.relative_fill.ge(-.05)].sort_values(
                            ["relative_fill", "relative_momentum", "ticker"], ascending=[False, False, True]).head(3)
                        if not ranked.empty:
                            used_resilience.update(ranked.index)
                            resilience = predict_outcomes(add_execution_features(ranked, tape, market_move), models)
                    diagnostics["scored_slots"] += 1
                    diagnostics["slots_with_same_time_alternative"] += int(not possible.empty)
                    diagnostics["slots_with_intermediate_alternative_quote"] += int(possible.intermediate_quotes.gt(0).any())
                    diagnostics["slots_with_required_dip"] += int(not dipped.empty)
                    diagnostics["slots_with_dip_and_recovery"] += int(not recovered.empty)
                    diagnostics["slots_with_confirmed_rebound"] += int(not confirmed.empty)
                    diagnostics["slots_with_market_benchmark"] += int(benchmark_count >= 10)
                    diagnostics["slots_with_market_decline"] += int(declining)
                    diagnostics["slots_with_relative_hold"] += int(not holding.empty)
                    diagnostics["slots_with_strict_relative_hold"] += int(not strict.empty)
                    diagnostics["slots_with_30m_market_pressure"] += int(market_30m_declining)
                    diagnostics["slots_with_30m_relative_hold"] += int(not hold_30m.empty)
                    diagnostics["slots_with_strict_30m_relative_hold"] += int(not strict_30m.empty)
                    diagnostics["slots_with_resilience_ranked_candidates"] += int(not resilience.empty)
                    for name, (label, margin) in policies.items():
                        if label not in models:
                            continue
                        if name in RESILIENCE_POLICIES:
                            eligible = resilience
                        elif name == "relative_hold_on_30m_pressure_strict":
                            eligible = strict_30m
                        elif label == "cost_win_30m":
                            eligible = hold_30m
                        elif name == "relative_hold_cost_win_strict":
                            eligible = strict
                        elif name in RELATIVE_POLICIES:
                            eligible = holding
                        else:
                            eligible = confirmed
                        better = eligible[eligible[label].ge(original[label] + margin)].sort_values(label, ascending=False)
                        if not better.empty:
                            chosen = better.iloc[0]
                            plans[name].loc[slot.Index, ["execution_ticker", "fill_price"]] = [chosen.name, chosen.fill_price]
    results = {}
    for name, plan in plans.items():
        measured = settle(plan, market, as_of)
        down = measured.market_regime.isin(DOWN)
        label = policies[name][0]
        outcome = "cost_win" if label == "cost_win_30m" else label
        returns = {}
        for key, changes in (("original", controls.loc[down]), ("candidate", measured.loc[down])):
            fills = changes.loc[changes.fill_time.notna(), ["execution_ticker", "fill_time", "fill_price"]]
            fills = fills.rename(columns={"execution_ticker": "ticker"})
            path = attach_outcomes(fills, market[["timestamp", "ticker", "price"]], as_of)
            returns[key] = {"matched": int(path[outcome].notna().sum()),
                            "continued": int(path[outcome].eq(True).sum())}
        results[name] = {**compare(longs, measured), "against_7m_control": compare(controls, measured),
                         "realized_downmarket_continuation": returns, "funnel": diagnostics}
    return results
