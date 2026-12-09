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


def entry_paths(rows, tapes):
    """Use signal price and quotes strictly before fill for dip and momentum."""
    paths = pd.DataFrame(index=rows.index, columns=PATH_FIELDS, dtype=float)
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
            100 * (fill / lows - 1), 100 * (fill / previous - 1),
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
    return matched


def persistence_bithumb(longs, market, as_of):
    delayed = replay(longs, market, 7)
    controls = settle(delayed, market, as_of)
    slots = delayed[delayed.market_regime.isin(DOWN) & delayed.fill_time.notna()]
    plans = {name: delayed.assign(execution_ticker=delayed.ticker) for name in POLICIES}
    diagnostics = {"down_slots": len(slots), "scored_slots": 0, "slots_with_confirmed_rebound": 0,
                   "training_blocks": []}
    targets = tuple(dict.fromkeys(label for label, _ in POLICIES.values()))
    if not slots.empty:
        quotes = market[["timestamp", "ticker", "price"]]
        tape = {ticker: (group.timestamp.to_numpy(), group.price.to_numpy())
                for ticker, group in quotes.groupby("ticker", sort=False)}
        features = market.assign(
            ema_gap=100 * (market.price / market.ema20 - 1),
            relative_momentum=market.chg_30m_pct - market.groupby("timestamp").chg_30m_pct.transform("median"),
        )
        features[MARKET_FIELDS] = features[MARKET_FIELDS].replace([np.inf, -np.inf], np.nan)
        times = quotes.timestamp.drop_duplicates()
        hourly = times.loc[~times.dt.floor("h").duplicated()]
        anchors = features.loc[features.timestamp.isin(hourly) & five_regimes(market).isin(DOWN),
                               ["timestamp", "ticker", "price", *MARKET_FIELDS]].rename(columns={"price": "signal_price"})
        anchors["earliest"] = anchors.timestamp + pd.Timedelta(minutes=7)
        train = pd.merge_asof(
            anchors.sort_values("earliest"), quotes.rename(columns={"timestamp": "fill_time", "price": "fill_price"}),
            left_on="earliest", right_on="fill_time", by="ticker", direction="forward",
            tolerance=pd.Timedelta(minutes=8),
        ).dropna(subset=["fill_time"])
        train = attach_outcomes(train, quotes, as_of).dropna(subset=list(targets))
        train = train.join(entry_paths(train, tape))
        snapshots = dict(tuple(features[features.timestamp.isin(slots.timestamp)].groupby("timestamp")))
        executable = quotes[quotes.timestamp.isin(slots.fill_time)].set_index(["timestamp", "ticker"]).price
        fields = [*MARKET_FIELDS, *PATH_FIELDS]
        for begin in sorted(slots.timestamp.dt.floor("7D").unique()):
            past = train[train.target.le(begin - pd.Timedelta(minutes=7))]
            if len(past) < 500:
                continue
            models = {}
            for label in targets:
                if past[label].nunique() < 2:
                    continue
                model = HistGradientBoostingClassifier(max_iter=55, max_leaf_nodes=9, min_samples_leaf=100,
                                                       l2_regularization=1.0, early_stopping=False)
                with threadpool_limits(limits=3):
                    model.fit(past[fields], past[label].astype(bool))
                models[label] = model
            diagnostics["training_blocks"].append({
                "start_kst": str(begin), "rows": len(past),
                "training_label_rates_pct": {label: 100 * float(past[label].mean()) for label in targets},
            })
            block = slots[slots.timestamp.between(begin, begin + pd.Timedelta(days=7), inclusive="left")]
            for timestamp, group in block.groupby("timestamp"):
                snapshot = snapshots[timestamp].set_index("ticker")
                available = snapshot.loc[~snapshot.verdict.isin(["LONG", "SHORT"])].sort_values(
                    ["vol_24h_m", "ticker"], ascending=[False, True])
                used = set(group.ticker)
                for slot in group.sort_values(["fill_time", "ticker"]).itertuples():
                    shortlist = available.loc[~available.index.isin(used)].head(3)
                    used.update(shortlist.index)
                    rows = pd.concat([snapshot.loc[[slot.ticker]], shortlist]).reset_index()
                    rows["fill_time"] = slot.fill_time
                    keys = pd.MultiIndex.from_product([[slot.fill_time], rows.ticker])
                    rows["fill_price"] = executable.reindex(keys).to_numpy()
                    rows = rows.dropna(subset=["fill_price"]).rename(columns={"price": "signal_price"})
                    rows = rows.join(entry_paths(rows, tape))
                    with threadpool_limits(limits=3):
                        for label, model in models.items():
                            rows[label] = model.predict_proba(rows[fields])[:, 1]
                    rows = rows.set_index("ticker")
                    original = rows.loc[slot.ticker]
                    possible = rows.loc[rows.index != slot.ticker]
                    confirmed = possible.loc[possible.dip.ge(.10) & possible.recovery.ge(.15) & possible.last_step.gt(0)]
                    diagnostics["scored_slots"] += 1
                    diagnostics["slots_with_confirmed_rebound"] += int(not confirmed.empty)
                    for name, (label, margin) in POLICIES.items():
                        if label not in models:
                            continue
                        better = confirmed[confirmed[label].ge(original[label] + margin)].sort_values(label, ascending=False)
                        if not better.empty:
                            chosen = better.iloc[0]
                            plans[name].loc[slot.Index, ["execution_ticker", "fill_price"]] = [chosen.name, chosen.fill_price]
    results = {}
    for name, plan in plans.items():
        measured = settle(plan, market, as_of)
        down = measured.market_regime.isin(DOWN)
        label = POLICIES[name][0]
        returns = {}
        for key, changes in (("original", controls.loc[down]), ("candidate", measured.loc[down])):
            fills = changes.loc[changes.fill_time.notna(), ["execution_ticker", "fill_time", "fill_price"]]
            fills = fills.rename(columns={"execution_ticker": "ticker"})
            path = attach_outcomes(fills, market[["timestamp", "ticker", "price"]], as_of)
            returns[key] = {"matched": int(path[label].notna().sum()),
                            "continued": int(path[label].eq(True).sum())}
        results[name] = {**compare(longs, measured), "against_7m_control": compare(controls, measured),
                         "realized_downmarket_continuation": returns, "funnel": diagnostics}
    return results
