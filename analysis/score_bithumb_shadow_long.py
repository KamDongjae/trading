"""Compare Bithumb long rankings at fixed observation times in an offline replay."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from score_bithumb_persistence import attach_outcomes
from score_entry_context import five_regimes
from score_entry_regime_audit import ROOT, read_market


def summary(rows):
    net = rows.net_4h.dropna()
    return {"signals": len(rows), "matched": len(net), "wins": int(net.gt(0).sum()),
            "net_win_pct": float(100 * net.gt(0).mean()) if len(net) else None,
            "mean_net_pct": float(net.mean()) if len(net) else None}


def choose_by_recent_regime(base, challenger):
    base = base.sort_values("timestamp").set_index("timestamp", drop=False)
    challenger = challenger.set_index("timestamp", drop=False).reindex(base.index)
    aligned = base[["state", "target", "net_4h"]].join(
        challenger[["target", "net_4h"]], lsuffix="_base", rsuffix="_model")
    ready = aligned[["target_base", "target_model"]].max(axis=1) + pd.Timedelta(minutes=7)
    choose = []
    for timestamp, state in base.state.items():
        comparable = aligned.loc[(ready < timestamp) & aligned.state.eq(state)
                                 & (aligned.index >= timestamp - pd.Timedelta(days=14))]
        comparable = comparable.dropna(subset=["net_4h_base", "net_4h_model"])
        prefer_model = (len(comparable) >= 10
                        and comparable.net_4h_model.gt(0).sum() > comparable.net_4h_base.gt(0).sum())
        choose.append(challenger.loc[timestamp] if prefer_model else base.loc[timestamp])
    return pd.DataFrame(choose, columns=base.columns), sum(
        row.ticker != ticker for row, ticker in zip(choose, base.ticker)
    )


def rank_at_entry(anchors, quotes, slots, as_of, features):
    quote_times = quotes[["timestamp"]].drop_duplicates().rename(columns={"timestamp": "fill_time"})
    deadlines = anchors[["timestamp", "earliest"]].drop_duplicates()
    rounds = pd.merge_asof(deadlines, quote_times, left_on="earliest", right_on="fill_time",
                           direction="forward", tolerance=pd.Timedelta(minutes=8)).dropna(subset=["fill_time"])
    entries = anchors.merge(rounds[["timestamp", "fill_time"]], on="timestamp", validate="many_to_one").merge(
        quotes.rename(columns={"timestamp": "fill_time", "price": "fill_price"}),
        on=["fill_time", "ticker"], validate="many_to_one",
    )
    entries["entry_move"] = 100 * (entries.fill_price / entries.price - 1)
    entries["market_move"] = entries.groupby("timestamp").entry_move.transform("median")
    entries["relative_move"] = entries.entry_move - entries.market_move
    fields = [*features, "entry_move", "market_move", "relative_move"]
    entries = attach_outcomes(entries, quotes, as_of)
    test = entries[entries.timestamp.isin(slots)].copy()
    test["entry_cost_win"] = np.nan
    test["entry_expected_net"] = np.nan
    for start in sorted(test.timestamp.dt.floor("7D").unique()):
        past = entries[entries.target.le(start - pd.Timedelta(minutes=7)) & entries.net_4h.notna()]
        active = test.timestamp.between(start, start + pd.Timedelta(days=7), inclusive="left")
        labels = past.net_4h.gt(0)
        if len(past) < 500 or labels.nunique() < 2:
            continue
        probability = HistGradientBoostingClassifier(max_iter=55, max_leaf_nodes=9, min_samples_leaf=100,
                                                     l2_regularization=1.0, early_stopping=False)
        expectancy = HistGradientBoostingRegressor(max_iter=55, max_leaf_nodes=9, min_samples_leaf=100,
                                                    l2_regularization=1.0, early_stopping=False)
        with threadpool_limits(limits=3):
            probability.fit(past[fields], labels)
            expectancy.fit(past[fields], past.net_4h.clip(-8, 8))
            inputs = test.loc[active, fields]
            test.loc[active, "entry_cost_win"] = probability.predict_proba(inputs)[:, 1]
            test.loc[active, "entry_expected_net"] = expectancy.predict(inputs)
    test["entry_win_and_net"] = .5 * (
        test.groupby("timestamp").entry_cost_win.rank(pct=True)
        + test.groupby("timestamp").entry_expected_net.rank(pct=True)
    )
    policies = {"entry_long_score_control": "long_score", "entry_cost_win": "entry_cost_win",
                "entry_expected_net": "entry_expected_net", "entry_win_and_net": "entry_win_and_net"}
    return {name: test.sort_values([field, "ticker"], ascending=[False, True]).drop_duplicates("timestamp")
            for name, field in policies.items()}


def evaluate(market, as_of):
    columns = ["long_score", "short_score", "rsi", "rsi_delta", "atr_pct", "exp4", "chg_30m_pct", "vol_z"]
    quotes = market[["timestamp", "ticker", "price"]]
    times = market.timestamp.drop_duplicates()
    first = times[~times.dt.floor("h").duplicated()]
    frame = market.loc[market.timestamp.isin(first)].copy()
    frame["state"] = five_regimes(market).loc[frame.index]
    frame["margin"] = frame.long_score - frame.short_score
    columns.append("margin")
    relative_columns = columns.copy()
    for feature in ("margin", "chg_30m_pct", "exp4", "atr_pct"):
        rank = f"{feature}_within_snapshot"
        frame[rank] = frame.groupby("timestamp")[feature].rank(pct=True)
        relative_columns.append(rank)
    frame[relative_columns] = frame[relative_columns].replace([np.inf, -np.inf], np.nan)
    frame["earliest"] = frame.timestamp + pd.Timedelta(minutes=7)
    anchors = frame[["timestamp", "earliest", "ticker", "price", "state", *relative_columns]]
    frame = pd.merge_asof(
        frame, quotes.rename(columns={"timestamp": "fill_time", "price": "fill_price"}),
        left_on="earliest", right_on="fill_time", by="ticker", direction="forward",
        tolerance=pd.Timedelta(minutes=8),
    )
    frame["target"] = frame.fill_time + pd.Timedelta(hours=4)
    outcomes = attach_outcomes(frame.dropna(subset=["fill_time"]), quotes, as_of)
    frame = frame.drop(columns="target").merge(
        outcomes[["timestamp", "ticker", "target", "net_4h"]],
        on=["timestamp", "ticker"], how="left", validate="one_to_one",
    )
    frame["within_snapshot_outcome"] = frame.groupby("timestamp").net_4h.rank(pct=True)
    eligible = frame.timestamp.ge("2026-11-12") & frame.timestamp.le(as_of - pd.Timedelta(hours=4, minutes=22))
    # Sample fixed 4h slots to limit overlap. A missing fill remains a missed slot.
    slots = frame.loc[eligible, "timestamp"].drop_duplicates()
    slots = slots[~slots.dt.floor("4h").duplicated()]
    testing = frame[frame.timestamp.isin(slots)].copy()
    testing["cost_win"] = np.nan
    testing["regime_cost_win"] = np.nan
    testing["relative_net_rank"] = np.nan
    testing["rank_and_cost_win"] = np.nan
    for start in sorted(testing.timestamp.dt.floor("7D").unique()):
        train = frame[frame.timestamp.le(start - pd.Timedelta(hours=4, minutes=22)) & frame.net_4h.notna()]
        block = testing.timestamp.between(start, start + pd.Timedelta(days=7), inclusive="left")
        if len(train) >= 500:
            rank_model = HistGradientBoostingRegressor(max_iter=55, max_leaf_nodes=9, min_samples_leaf=100,
                                                       l2_regularization=1.0, early_stopping=False)
            with threadpool_limits(limits=3):
                rank_model.fit(train[relative_columns], train.within_snapshot_outcome)
                testing.loc[block, "relative_net_rank"] = rank_model.predict(testing.loc[block, relative_columns])
        for state in [None, *testing.loc[block, "state"].unique()]:
            source = train if state is None else train[train.state.eq(state)]
            active = block if state is None else block & testing.state.eq(state)
            if len(source) < 500 or source.net_4h.gt(0).nunique() < 2:
                if state is not None:
                    testing.loc[active, "regime_cost_win"] = testing.loc[active, "cost_win"]
                continue
            model = HistGradientBoostingClassifier(max_iter=55, max_leaf_nodes=9, min_samples_leaf=100,
                                                   l2_regularization=1.0, early_stopping=False)
            with threadpool_limits(limits=3):
                model.fit(source[columns], source.net_4h.gt(0))
                dst = "cost_win" if state is None else "regime_cost_win"
                testing.loc[active, dst] = model.predict_proba(testing.loc[active, columns])[:, 1]
    testing["rank_and_cost_win"] = .5 * (
        testing.groupby("timestamp").relative_net_rank.rank(pct=True)
        + testing.groupby("timestamp").regime_cost_win.rank(pct=True)
    )
    picks = {col: testing.sort_values([col, "ticker"], ascending=[False, True]).drop_duplicates("timestamp")
             for col in ("long_score", "cost_win", "regime_cost_win", "relative_net_rank", "rank_and_cost_win")}
    picks["recent_regime_switch"], switches = choose_by_recent_regime(picks["long_score"], picks["regime_cost_win"])
    picks.update(rank_at_entry(anchors, quotes, slots, as_of, relative_columns))
    base = picks["long_score"].set_index("timestamp")
    entry_base = picks["entry_long_score_control"].set_index("timestamp").reindex(base.index)
    last = base.index.max() - pd.Timedelta(days=7)
    report = {}
    for name, rows in picks.items():
        rows = rows.set_index("timestamp").reindex(base.index)
        rows["state"] = rows.state.fillna(base.state)
        common = base.net_4h.notna() & rows.net_4h.notna()
        by_regime = {str(key): summary(group) for key, group in rows.groupby("state")}
        report[name] = {
            **summary(rows), "retention_pct": 100 * len(rows.net_4h.dropna()) / max(1, len(base.net_4h.dropna())),
            "paired_baseline_wins": int(base.loc[common, "net_4h"].gt(0).sum()),
            "paired_candidate_wins": int(rows.loc[common, "net_4h"].gt(0).sum()),
            "by_regime": by_regime, "last_7d": summary(rows.loc[rows.index > last]),
        }
        stats = report[name]
        stats["target_met"] = stats["retention_pct"] >= 80 and (stats["net_win_pct"] or 0) > 55
        if name.startswith("entry_"):
            same = entry_base.net_4h.notna() & rows.net_4h.notna()
            stats["same_entry_comparison"] = {
                "matched": int(same.sum()), "baseline_wins": int(entry_base.loc[same, "net_4h"].gt(0).sum()),
                "candidate_wins": int(rows.loc[same, "net_4h"].gt(0).sum()),
            }
    return {"as_of_kst": str(as_of), "slots": len(slots), "recent_regime_switch_changes": switches, "policies": report}


def scheduled_shadow(cutoff, previous):
    cached = previous
    if not cached:
        path = ROOT / "results/score_bithumb_shadow_long.json"
        if path.is_file():
            cached = json.loads(path.read_text(encoding="utf-8"))
    lag = pd.Timedelta(hours=5)
    if cached and "entry_win_and_net" in cached.get("policies", {}):
        previous_cutoff = pd.Timestamp(cached["as_of_kst"])
        if (previous_cutoff - lag).floor("4h") == (cutoff - lag).floor("4h"):
            return cached
    return evaluate(read_market("bithumb", cutoff), cutoff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", required=True, type=pd.Timestamp)
    args = parser.parse_args()
    report = evaluate(read_market("bithumb", args.as_of), args.as_of)
    (ROOT / "results/score_bithumb_shadow_long.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
