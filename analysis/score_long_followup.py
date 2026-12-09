"""Audit non-upmarket longs and same-snapshot Bithumb replacements offline."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits
from score_bithumb_persistence import persistence_bithumb

from score_entry_context import entry_returns, five_regimes
from score_entry_regime_audit import ROOT, breakdown, details, read_market, study_signals
from score_entry_replacement_audit import settle
from score_long_entry_audit import compare, recover_upbit, replay
from score_entry_signals import replay_entries


TOP_BITHUMB_POLICIES = (
    "down_confirmed_discount", "down_fill_gain_10pp", "down_analog_tail_win_gain_5pp",
    "down_confirmed_relative_discount", "down_early_cost_gain_10pp",
    "gross_exp4_first_of_three_with_7m_wait", "learned_win_probability",
    "regime_first_confirmation", "regime_break_even", "regime_cost_buffer",
)
BOOK_FIELDS = ["timestamp", "ticker", "market_regime", "execution_ticker", "fill_time", "fill_price", "net_pct"]
UP_AFTER_7M = "gross_exp4_first_of_three_after_7m"
ROUTES_START_KST = pd.Timestamp("2026-12-10 06:13")
DOWN_ROUTES = ("down_fill_gain_10pp", "regime_break_even")
FROZEN_BITHUMB_ROUTES = {
    "down_complementary_7m": {"down": DOWN_ROUTES},
    "down_and_up_complementary_7m": {"down": DOWN_ROUTES, "up": (UP_AFTER_7M,)},
}


def summarize_bithumb(reference, measured, name=None):
    report = compare(reference, measured)
    if name in (*TOP_BITHUMB_POLICIES, UP_AFTER_7M, "wait_7m_control"):
        report["trades_by_signal"] = json.loads(
            measured[BOOK_FIELDS].to_json(orient="records", date_format="iso", double_precision=15))
    return report


def switched_trade_outcomes(control, measured):
    fields = ["timestamp", "ticker", "execution_ticker", "fill_time", "exit_time", "gross_pct", "net_pct"]
    switched = measured.loc[measured.ticker.ne(measured.execution_ticker), fields]
    paired = switched.merge(control[fields], on=["timestamp", "ticker"],
                            suffixes=("_new", "_original"), validate="one_to_one")
    return json.loads(paired.to_json(orient="records", date_format="iso"))


def regime_win_flips(control, measured):
    keys = ["timestamp", "ticker"]
    paired = control[[*keys, "market_regime", "net_pct"]].merge(
        measured[[*keys, "net_pct"]], on=keys, suffixes=("_control", "_candidate"), validate="one_to_one",
    ).dropna(subset=["net_pct_control", "net_pct_candidate"])
    paired["loss_to_win"] = paired.net_pct_control.le(0) & paired.net_pct_candidate.gt(0)
    paired["win_to_loss"] = paired.net_pct_control.gt(0) & paired.net_pct_candidate.le(0)
    return {
        str(regime): {"paired": len(rows), "loss_to_win": int(rows.loss_to_win.sum()),
                      "win_to_loss": int(rows.win_to_loss.sum())}
        for regime, rows in paired.groupby("market_regime")
    }


def winning_overlap(candidates):
    ledgers = {name: {(row["timestamp"], row["ticker"]): row for row in report["trades_by_signal"]}
               for name, report in candidates.items()}
    winners = {}
    execution_winners = {}
    for name, ledger in ledgers.items():
        rows = ledger.values()
        wins = [row for row in rows if row["net_pct"] is not None and row["net_pct"] > 0]
        winners[name] = {(row["timestamp"], row["ticker"]) for row in wins}
        execution_winners[name] = {
            (row["timestamp"], row["ticker"], row["execution_ticker"], row["fill_time"]) for row in wins
        }
    common = set.intersection(*winners.values())
    union = set.union(*winners.values())
    execution_common = set.intersection(*execution_winners.values())
    execution_union = set.union(*execution_winners.values())
    differences = []
    for timestamp, ticker in sorted(union - common):
        signal = (timestamp, ticker)
        details = {name: {key: ledger[signal][key] for key in ("execution_ticker", "fill_time", "net_pct")}
                   for name, ledger in ledgers.items()}
        differences.append({"signal_at_kst": timestamp, "original_ticker": ticker,
                            "market_regime": next(iter(ledgers.values()))[signal]["market_regime"], "policies": details})
    return {
        "common_winning_signals": len(common), "union_winning_signals": len(union),
        "common_winning_executions": len(execution_common), "union_winning_executions": len(execution_union),
        "disputed_winning_signals": differences,
    }


def combine_bithumb_regimes(longs, market, as_of, reports, routes):
    delayed = replay(longs, market, 7)
    plan = delayed.assign(execution_ticker=delayed.ticker)
    fields = ["execution_ticker", "fill_time", "fill_price"]
    for regime, policies in routes.items():
        segment = delayed[delayed.market_regime.eq(regime)]
        if segment.empty:
            continue
        for policy in policies:
            quotes = pd.DataFrame(reports[policy]["trades_by_signal"])
            quotes["timestamp"] = pd.to_datetime(quotes.timestamp)
            quotes["fill_time"] = pd.to_datetime(quotes.fill_time)
            matched = quotes.set_index(["timestamp", "ticker"]).reindex(
                pd.MultiIndex.from_frame(segment[["timestamp", "ticker"]]))
            matched.index = segment.index
            current = plan.loc[segment.index]
            earlier = matched.fill_time.lt(current.fill_time)
            original = current.execution_ticker.eq(current.ticker)
            eligible = (matched.fill_time.between(segment.timestamp + pd.Timedelta(minutes=7), segment.fill_time)
                        & matched.execution_ticker.ne(segment.ticker) & (earlier | original))
            plan.loc[eligible[eligible].index, fields] = matched.loc[eligible, fields]
    duplicate = plan.duplicated(["timestamp", "execution_ticker"], keep=False)
    conflicting = duplicate & plan.execution_ticker.ne(plan.ticker)
    plan.loc[conflicting, fields] = delayed.assign(execution_ticker=delayed.ticker).loc[conflicting, fields]
    measured = settle(plan, market, as_of)
    control = settle(delayed, market, as_of)
    return {
        **summarize_bithumb(longs, measured), "routes": routes,
        "baseline_7m": breakdown(control),
        "against_7m_control": compare(control, measured),
        "switch_outcomes": switched_trade_outcomes(control, measured),
        "win_flips_by_regime": regime_win_flips(control, measured),
        "by_regime": {str(state): compare(control.loc[control.market_regime.eq(state)], group)
                      for state, group in measured.groupby("market_regime")},
    }


def replacement(signals, market, forecast, gross_offset, momentum_floor, require_score=True,
                wait_for_edge=False, breadth=1, rank_score=None, minimum_minutes=0):
    result = signals.assign(execution_ticker=signals.ticker)
    snapshots = dict(tuple(market[market.timestamp.isin(signals.timestamp)].groupby("timestamp")))
    tapes = dict(tuple(market.groupby("ticker", sort=False)))
    reservations = market[market.verdict.isin(["LONG", "SHORT"]) & market.timestamp.isin(signals.timestamp)]
    counts = {"tested_slots": len(signals), "slots_with_available_alternative": 0,
              "snapshots_with_positive_forecast": 0}
    for timestamp, group in signals.groupby("timestamp"):
        snapshot = snapshots[timestamp].copy()
        projected = snapshot.price * (1 + (snapshot[forecast] + gross_offset) / 100)
        _, snapshot["edge"] = entry_returns(pd.Series("LONG", index=snapshot.index), snapshot.price, projected)
        edges = snapshot.set_index("ticker").edge
        counts["snapshots_with_positive_forecast"] += int(snapshot.edge.gt(0).any())
        qualified = snapshot.chg_30m_pct.ge(momentum_floor)
        if wait_for_edge:
            qualified &= snapshot[forecast].gt(0)
        else:
            qualified &= snapshot.edge.gt(0)
        if require_score:
            qualified &= snapshot.long_score.gt(snapshot.short_score)
        if rank_score is not None:
            qualified &= snapshot[rank_score].notna()
        ranked = snapshot[qualified].sort_values(
            [rank_score or "edge", "ticker"], ascending=[False, True])
        used = set(reservations.loc[reservations.timestamp.eq(timestamp), "ticker"]) | set(group.ticker)
        for slot in group.itertuples():
            original_edge = edges.get(slot.ticker)
            alternatives = ranked[~ranked.ticker.isin(used)]
            if pd.notna(original_edge) and not wait_for_edge:
                alternatives = alternatives[alternatives.edge.gt(original_edge)]
            if alternatives.empty:
                continue
            # Lock the shortlist at the signal. Keep the original only if
            # no replacement fill occurs by the original execution time.
            limit = slot.fill_time if wait_for_edge else timestamp + pd.Timedelta(minutes=15)
            choices = []
            shortlist = alternatives.head(breadth)
            if breadth > 1:
                used.update(shortlist.ticker)
            for alternative in shortlist.itertuples():
                tape = tapes[alternative.ticker]
                fills = tape[tape.timestamp.gt(timestamp) & tape.timestamp.le(limit)]
                if minimum_minutes:
                    fills = fills.loc[fills.timestamp.ge(timestamp + pd.Timedelta(minutes=minimum_minutes))]
                if wait_for_edge:
                    terminal = alternative.price * (1 + (getattr(alternative, forecast) + gross_offset) / 100)
                    direction = pd.Series("LONG", index=fills.index)
                    _, edge = entry_returns(direction, fills.price, terminal)
                    fills = fills[edge.gt(max(0, original_edge) if pd.notna(original_edge) else 0)]
                if fills.empty and wait_for_edge:
                    continue
                choices.append((fills.timestamp.iloc[0] if len(fills) else pd.NaT,
                                alternative.ticker, fills.price.iloc[0] if len(fills) else float("nan")))
            if not choices:
                continue
            fill_time, chosen, fill_price = min(choices)
            used.add(chosen)
            counts["slots_with_available_alternative"] += 1
            result.loc[slot.Index, "execution_ticker"] = chosen
            result.loc[slot.Index, "fill_time"] = fill_time
            result.loc[slot.Index, "fill_price"] = fill_price
    return result, counts


def shadow_binance(market, as_of):
    regime = five_regimes(market)
    direction = pd.Series("LONG", index=market.index)
    _, projected_net = entry_returns(direction, market.price, market.price * (1 + market.exp4 / 100))
    eligible = market.loc[regime.isin(["down", "range", "surge", "crash"]) & projected_net.gt(0)
                          & market.long_score.gt(market.short_score) & ~market.verdict.isin(["LONG", "SHORT"])]
    ranked = eligible.sort_values(["timestamp", "exp4", "ticker"], ascending=[True, False, True])
    slots = ranked.drop_duplicates("timestamp")
    slots = slots.loc[~slots.timestamp.dt.floor("4h").duplicated()]
    tape = market.copy()
    tape["verdict"] = ""
    tape.loc[slots.index, "verdict"] = "LONG"
    _, settled = replay_entries(tape, as_of)
    mature = slots.timestamp.le(as_of - pd.Timedelta(hours=4, minutes=22))
    settled = settled[settled.timestamp.isin(slots.loc[mature, "timestamp"])]
    return {"eligible_rows": len(eligible), "mature_candidate_slots": int(mature.sum()),
            "matched": int(settled.net_pct.notna().sum()), "net_wins": int(settled.net_pct.gt(0).sum()),
            "matched_by_regime": settled.dropna(subset=["net_pct"]).market_regime.value_counts().to_dict()}


def next_bithumb(longs, market, as_of, minimum_minutes=0):
    delayed = replay(longs, market, 7)
    planned, counts = replacement(delayed, market, "exp4", 0, 0, False, True, breadth=3,
                                  minimum_minutes=minimum_minutes)
    name = UP_AFTER_7M if minimum_minutes else "gross_exp4_first_of_three_with_7m_wait"
    return {**summarize_bithumb(longs, settle(planned, market, as_of), name), **counts}


def frozen_combinations(longs, market, as_of, sources):
    sources = {**sources, UP_AFTER_7M: next_bithumb(longs, market, as_of, minimum_minutes=7)}
    return {
        name: combine_bithumb_regimes(longs, market, as_of, sources, routes)
        for name, routes in FROZEN_BITHUMB_ROUTES.items()
    }


def regime_bithumb(longs, market, as_of):
    """Replay different setup and quote triggers for trend, range and rebound longs."""
    states = market.assign(market_regime=five_regimes(market))
    snapshots = dict(tuple(states[states.timestamp.isin(longs.timestamp)].groupby("timestamp")))
    tapes = dict(tuple(market.groupby("ticker", sort=False)))
    delayed = replay(longs, market, 7)
    control = settle(delayed, market, as_of)
    outputs = {}
    for name, buffer, early, extended in (("regime_break_even", 0.0, False, False),
                                         ("regime_cost_buffer", .25, False, False),
                                         ("regime_first_confirmation", .10, True, False),
                                         ("regime_down_reclaim_10m", .10, True, True)):
        fallback = delayed
        if extended:
            fallback = replay(longs, market, 10).where(
                longs.market_regime.isin(["down", "crash"]), delayed, axis=0)
        result = fallback.assign(execution_ticker=fallback.ticker)
        for timestamp, slots in fallback.groupby("timestamp"):
            snapshot = snapshots[timestamp].copy()
            used = set(snapshot.loc[snapshot.verdict.isin(["LONG", "SHORT"]), "ticker"]) | set(slots.ticker)
            momentum = snapshot.chg_30m_pct
            market_momentum = momentum.median()
            room = snapshot.price * (1 + snapshot.atr_pct.clip(upper=5) / 100)
            model_target = snapshot.price * (1 + snapshot.exp4 / 100)
            trend = momentum.gt(0) & momentum.ge(market_momentum) & snapshot.rsi.between(40 if early else 45, 75)
            pullback = snapshot.rsi.between(25, 52 if early else 48) & snapshot.ema20.gt(snapshot.price)
            rebound = (snapshot.rsi.between(30, 58) & snapshot.rsi_delta.gt(0)
                       & momentum.gt(market_momentum) & snapshot.ema20.gt(snapshot.price))
            if extended:
                rebound = (snapshot.rsi.between(25, 55) & momentum.ge(market_momentum)
                           & snapshot.ema20.gt(snapshot.price))
            for slot in slots.itertuples():
                if slot.market_regime in ("up", "surge"):
                    eligible = trend
                    target = model_target.combine_first(room).clip(upper=room)
                elif slot.market_regime == "range":
                    eligible = pullback
                    target = snapshot.ema20.clip(upper=room)
                elif slot.market_regime in ("down", "crash"):
                    eligible = rebound
                    target = snapshot.ema20.clip(upper=room)
                else:
                    continue
                if pd.isna(slot.fill_time):
                    continue
                choices = snapshot.assign(target_price=target).loc[eligible & target.gt(snapshot.price)]
                shortlist = choices.loc[~choices.ticker.isin(used)].sort_values(
                    ["vol_24h_m", "ticker"], ascending=[False, True]).head(3)
                used.update(shortlist.ticker)
                fills = []
                for alternative in shortlist.itertuples():
                    tape = tapes[alternative.ticker]
                    quotes = tape.loc[tape.timestamp.gt(timestamp) & tape.timestamp.le(slot.fill_time)]
                    low = quotes.price.cummin().clip(upper=alternative.price)
                    if slot.market_regime in ("up", "surge"):
                        trigger = quotes.price.ge(alternative.price * .997) & quotes.price.gt(low)
                    elif slot.market_regime == "range":
                        trigger = low.le(alternative.price * .998) & quotes.price.ge(low * 1.0015)
                    else:
                        trigger = quotes.price.ge(low * 1.003) & quotes.price.ge(alternative.price)
                    if early and slot.market_regime in ("up", "surge"):
                        trigger |= quotes.price.between(alternative.price * .995, alternative.price)
                    if early and slot.market_regime == "range":
                        trigger |= quotes.price.le(alternative.price * .998) & (alternative.rsi_delta > 0)
                    if early and slot.market_regime in ("down", "crash"):
                        trigger |= quotes.price.ge(low * 1.0015) & quotes.price.ge(alternative.price * .998)
                    if extended and slot.market_regime in ("down", "crash"):
                        trigger = low.le(alternative.price * .998) & quotes.price.ge(low * 1.0025)
                    _, net = entry_returns(pd.Series("LONG", index=quotes.index), quotes.price, alternative.target_price)
                    accepted = quotes.loc[trigger & net.gt(buffer)].head(1)
                    if not accepted.empty:
                        fills.append((accepted.timestamp.iat[0], alternative.ticker, accepted.price.iat[0]))
                if fills:
                    fill_time, ticker, price = min(fills)
                    result.loc[slot.Index, ["fill_time", "execution_ticker", "fill_price"]] = [fill_time, ticker, price]
        measured = settle(result, market, as_of)
        outputs[name] = {**summarize_bithumb(longs, measured, name), "against_wait_control": compare(control, measured),
                         "by_regime": {str(state): compare(control[control.market_regime.eq(state)], group)
                                       for state, group in measured.groupby("market_regime")}}
    return outputs


def rebound_at_fill(tape, signal_at, fill_at, signal_price, fill_price):
    """Measure the dip and recovery from observations available at entry."""
    timestamps = tape.timestamp
    start = timestamps.searchsorted(signal_at, side="right")
    stop = timestamps.searchsorted(fill_at, side="left")
    between = tape.price.iloc[start:stop]
    low = min(signal_price, between.min()) if not between.empty else signal_price
    previous = between.iat[-1] if not between.empty else signal_price
    return {
        "intermediate_quotes": len(between),
        "dip_pct": 100 * (1 - low / signal_price),
        "recovery_from_low_pct": 100 * (fill_price / low - 1),
        "last_step_pct": 100 * (fill_price / previous - 1),
    }


def down_fill_probability(longs, market, as_of, features, training, columns):
    """Compare contemporaneous executable quotes using past after-cost wins."""
    delayed = replay(longs, market, 7)
    slots = delayed[delayed.market_regime.isin(["down", "crash"]) & delayed.fill_time.notna()]
    plans = {
        name: delayed.assign(execution_ticker=delayed.ticker)
        for name in ("down_fill_gain_5pp", "down_fill_gain_10pp", "down_fill_probability_55",
                     "down_early_cost_gain_5pp", "down_early_cost_gain_10pp", "down_early_cost_probability_55")
    }
    late_fallback = replay(longs, market, 12).where(
        longs.market_regime.isin(["down", "crash"]), delayed, axis=0)
    plans["down_12m_cost_gain_5pp"] = late_fallback.assign(execution_ticker=late_fallback.ticker)
    analog_rules = ("down_analog_median", "down_analog_rebound", "down_analog_rebound_with_downside",
                    "down_analog_tail_with_net_edge", "down_analog_tail_win_advantage",
                    "down_analog_tail_win_gain_5pp", "down_analog_tail_win_55",
                    "down_analog_tail_model_win_advantage", "down_analog_tail_model_win_gain_5pp",
                    "down_confirmed_dip_recovery", "down_confirmed_signal_reclaim",
                    "down_confirmed_relative_recovery", "down_confirmed_discount",
                    "down_confirmed_relative_discount")
    for name in analog_rules:
        plans[name] = delayed.assign(execution_ticker=delayed.ticker)
    analog_funnel = dict.fromkeys(("tested_slots", "with_positive_median", "with_cost_covering_rebound",
                                  "with_rebound_and_downside_balance", "with_positive_tail",
                                  "with_positive_tail_and_higher_mean", "with_tail_and_net_edge",
                                  "with_tail_and_win_advantage", "with_tail_and_win_gain_5pp",
                                  "with_tail_and_win_55", "with_tail_and_model_win_advantage",
                                  "with_tail_and_model_win_gain_5pp", "with_confirmed_dip_recovery",
                                  "with_confirmed_signal_reclaim", "with_confirmed_relative_recovery",
                                  "with_confirmed_discount", "with_confirmed_relative_discount"), 0)
    tail_cases = []
    diagnostics = dict.fromkeys(("down_slots", "with_model", "with_shortlist", "with_same_time_quote",
                                  "with_gain_5pp", "with_gain_10pp", "with_probability_55",
                                  "with_early_quote", "with_cost_qualified_early_quote",
                                  "with_early_gain_5pp", "with_early_gain_10pp", "with_12m_cost_gain_5pp"), 0)
    diagnostics["down_slots"] = len(slots)
    if not slots.empty:
        signal_rows = market[market.timestamp.isin(slots.timestamp)].merge(
            features, on=["timestamp", "ticker"], validate="one_to_one", suffixes=("", "_feature"))
        signal_groups = dict(tuple(signal_rows.groupby("timestamp")))
        executable = market[market.timestamp.isin(slots.fill_time)].set_index(["timestamp", "ticker"]).price
        tapes = dict(tuple(market[["timestamp", "ticker", "price"]].groupby("ticker", sort=False)))
        training = training.loc[training.state.isin(["down", "crash"])].copy()
        training["entry_move"] = 100 * (training.fill_price / training.signal_price - 1)
        model_fields = [*columns, "entry_move"]
        for begin in sorted(slots.timestamp.dt.floor("7D").unique()):
            past = training[training.target.le(begin - pd.Timedelta(minutes=7))]
            labels = past.realized_net.gt(0)
            if len(past) < 500 or labels.nunique() != 2:
                continue
            model = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=9, min_samples_leaf=100,
                                                   l2_regularization=1.0, early_stopping=False)
            with threadpool_limits(limits=3):
                model.fit(past[model_fields], labels)
            # Fit on prior settled downmarket outcomes and compare similar
            # quotes using the same round-trip net return as the backtest.
            analog_fields = ["entry_move", "relative_momentum", "rsi", "rsi_delta", "atr_pct",
                             "vol_z", "ema_gap", "relative_long_score"]
            analog_inputs = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RobustScaler())
            neighbor_count = 120
            neighbors = NearestNeighbors(n_neighbors=neighbor_count)
            neighbors.fit(analog_inputs.fit_transform(past[analog_fields]))
            past_net = past.realized_net.to_numpy()
            block = slots[slots.timestamp.between(begin, begin + pd.Timedelta(days=7), inclusive="left")]
            diagnostics["with_model"] += len(block)
            for timestamp, group in block.groupby("timestamp"):
                snapshot = signal_groups[timestamp].set_index("ticker")
                available = snapshot.loc[~snapshot.verdict.isin(["LONG", "SHORT"])].sort_values(
                    ["vol_24h_m", "ticker"], ascending=[False, True])
                used = set(group.ticker)
                for slot in group.sort_values(["fill_time", "ticker"]).itertuples():
                    shortlist = available.loc[~available.index.isin(used)].head(3)
                    if shortlist.empty:
                        continue
                    used.update(shortlist.index)
                    diagnostics["with_shortlist"] += 1
                    rows = pd.concat([snapshot.loc[[slot.ticker]], shortlist]).copy()
                    keys = pd.MultiIndex.from_product([[slot.fill_time], rows.index])
                    rows["entry_quote"] = executable.reindex(keys).to_numpy()
                    rows = rows.dropna(subset=["entry_quote"])
                    rows["entry_move"] = 100 * (rows.entry_quote / rows.price - 1)
                    with threadpool_limits(limits=3):
                        rows["win_probability"] = model.predict_proba(rows[model_fields])[:, 1]
                        nearby = neighbors.kneighbors(analog_inputs.transform(rows[analog_fields]), return_distance=False)
                    realized = past_net[nearby]
                    downside, median, rebound, tail = np.quantile(realized, [.25, .50, .65, .80], axis=1)
                    rows = rows.assign(analog_median=median, analog_rebound=rebound, analog_downside=downside,
                                       analog_tail=tail, analog_mean=np.clip(realized, -8, 8).mean(axis=1),
                                       analog_wins=(realized > 0).sum(axis=1))
                    analogs = rows.drop(slot.ticker)
                    if not analogs.empty:
                        analog_funnel["tested_slots"] += 1
                        original = rows.loc[slot.ticker]
                        positive_tail = analogs.analog_tail.gt(.10)
                        higher_mean = analogs.analog_mean.ge(original.analog_mean + .25)
                        win_gain = analogs.analog_wins - original.analog_wins
                        wins_up_5pp = 20 * win_gain >= neighbor_count
                        wins_at_least_55 = 20 * analogs.analog_wins >= 11 * neighbor_count
                        model_gain = analogs.win_probability - original.win_probability
                        path = pd.DataFrame.from_dict({
                            ticker: rebound_at_fill(tapes[ticker], timestamp, slot.fill_time,
                                                   candidate.price, candidate.entry_quote)
                            for ticker, candidate in analogs.iterrows()
                        }, orient="index")
                        up_tick = path.last_step_pct.gt(0)
                        dip_recovery = path.dip_pct.ge(.10) & path.recovery_from_low_pct.ge(.15) & up_tick
                        reclaimed = path.dip_pct.ge(.10) & analogs.entry_move.ge(0) & up_tick
                        relative_recovery = (path.recovery_from_low_pct.ge(.30) & up_tick
                                             & analogs.entry_move.ge(original.entry_move + .20))
                        discounted = dip_recovery & analogs.entry_move.lt(0)
                        analog_funnel["with_positive_tail"] += int(positive_tail.any())
                        analog_funnel["with_positive_tail_and_higher_mean"] += int((positive_tail & higher_mean).any())
                        for ticker, candidate in analogs.loc[positive_tail].iterrows():
                            tail_cases.append({
                                "signal_at_kst": str(timestamp), "fill_at_kst": str(slot.fill_time),
                                "original": slot.ticker, "alternative": ticker,
                                "alternative_tail_net_pct": float(candidate.analog_tail),
                                "original_mean_net_pct": float(original.analog_mean),
                                "alternative_mean_net_pct": float(candidate.analog_mean),
                                "mean_net_gain_pp": float(candidate.analog_mean - original.analog_mean),
                                "original_win_pct": float(100 * original.analog_wins / neighbor_count),
                                "alternative_win_pct": float(100 * candidate.analog_wins / neighbor_count),
                                "win_gain_pp": float(100 * win_gain[ticker] / neighbor_count),
                                "original_model_win_pct": float(100 * original.win_probability),
                                "alternative_model_win_pct": float(100 * candidate.win_probability),
                                "entry_move_pct": float(candidate.entry_move),
                                "original_entry_move_pct": float(original.entry_move),
                                **{key: float(value) for key, value in path.loc[ticker].items()},
                            })
                        for name, field, allowed, counter in (
                            ("down_analog_median", "analog_median", analogs.analog_median.gt(.10),
                             "with_positive_median"),
                            ("down_analog_rebound", "analog_rebound", analogs.analog_rebound.gt(.10),
                             "with_cost_covering_rebound"),
                            ("down_analog_rebound_with_downside", "analog_rebound",
                             analogs.analog_rebound.gt(.10) & analogs.analog_downside.ge(original.analog_downside),
                             "with_rebound_and_downside_balance"),
                            ("down_analog_tail_with_net_edge", "analog_mean",
                             positive_tail & higher_mean & wins_up_5pp,
                             "with_tail_and_net_edge"),
                            ("down_analog_tail_win_advantage", "analog_wins",
                             positive_tail & win_gain.gt(0), "with_tail_and_win_advantage"),
                            ("down_analog_tail_win_gain_5pp", "analog_wins",
                             positive_tail & wins_up_5pp, "with_tail_and_win_gain_5pp"),
                            ("down_analog_tail_win_55", "analog_wins",
                             positive_tail & win_gain.gt(0) & wins_at_least_55,
                             "with_tail_and_win_55"),
                            ("down_analog_tail_model_win_advantage", "win_probability",
                             positive_tail & model_gain.gt(0), "with_tail_and_model_win_advantage"),
                            ("down_analog_tail_model_win_gain_5pp", "win_probability",
                             positive_tail & model_gain.ge(.05), "with_tail_and_model_win_gain_5pp"),
                            ("down_confirmed_dip_recovery", "analog_wins",
                             positive_tail & win_gain.gt(0) & dip_recovery, "with_confirmed_dip_recovery"),
                            ("down_confirmed_signal_reclaim", "analog_wins",
                             positive_tail & win_gain.gt(0) & reclaimed, "with_confirmed_signal_reclaim"),
                            ("down_confirmed_relative_recovery", "analog_wins",
                             positive_tail & win_gain.gt(0) & relative_recovery, "with_confirmed_relative_recovery"),
                            ("down_confirmed_discount", "analog_wins",
                             positive_tail & win_gain.gt(0) & discounted, "with_confirmed_discount"),
                            ("down_confirmed_relative_discount", "analog_wins",
                             positive_tail & win_gain.gt(0) & discounted
                             & analogs.entry_move.lt(original.entry_move), "with_confirmed_relative_discount"),
                        ):
                            eligible_analogs = analogs.loc[allowed & analogs[field].gt(original[field])].sort_values(
                                [field, "analog_downside"], ascending=False)
                            if not eligible_analogs.empty:
                                analog_funnel[counter] += 1
                                chosen_analog = eligible_analogs.iloc[0]
                                plans[name].loc[slot.Index, ["execution_ticker", "fill_price"]] = [
                                    chosen_analog.name, chosen_analog.entry_quote,
                                ]
                    reference = rows.loc[slot.ticker, "win_probability"]
                    alternatives = rows.drop(slot.ticker).sort_values("win_probability", ascending=False)
                    if not alternatives.empty:
                        diagnostics["with_same_time_quote"] += 1
                        chosen = alternatives.iloc[0]
                        gain = chosen.win_probability - reference
                        for name, accepted, counter in (
                            ("down_fill_gain_5pp", gain >= .05, "with_gain_5pp"),
                            ("down_fill_gain_10pp", gain >= .10, "with_gain_10pp"),
                            ("down_fill_probability_55", gain >= .05 and chosen.win_probability >= .55,
                             "with_probability_55"),
                        ):
                            if accepted:
                                diagnostics[counter] += 1
                                plans[name].loc[slot.Index, ["execution_ticker", "fill_price"]] = [
                                    chosen.name, chosen.entry_quote,
                                ]
                    late_time = late_fallback.loc[slot.Index, "fill_time"]
                    limit = late_time if pd.notna(late_time) else timestamp + pd.Timedelta(minutes=15)
                    early = early_down_quotes(snapshot, shortlist, slot, tapes, model, model_fields, limit)
                    diagnostics["with_early_quote"] += early[0]
                    eligible = early[1]
                    if eligible.empty:
                        continue
                    later = eligible.loc[eligible.gain.ge(.05)].head(1)
                    if not later.empty:
                        diagnostics["with_12m_cost_gain_5pp"] += 1
                        plans["down_12m_cost_gain_5pp"].loc[
                            slot.Index, ["fill_time", "execution_ticker", "fill_price"]
                        ] = later[["timestamp", "ticker", "price"]].iloc[0].tolist()
                    eligible = eligible.loc[eligible.timestamp.le(slot.fill_time)]
                    if eligible.empty:
                        continue
                    diagnostics["with_cost_qualified_early_quote"] += 1
                    for name, accepted, counter in (
                        ("down_early_cost_gain_5pp", eligible.gain.ge(.05), "with_early_gain_5pp"),
                        ("down_early_cost_gain_10pp", eligible.gain.ge(.10), "with_early_gain_10pp"),
                        ("down_early_cost_probability_55", eligible.gain.ge(.05) & eligible.probability.ge(.55), None),
                    ):
                        chosen = eligible.loc[accepted].head(1)
                        if not chosen.empty:
                            if counter:
                                diagnostics[counter] += 1
                            plans[name].loc[slot.Index, ["fill_time", "execution_ticker", "fill_price"]] = (
                                chosen[["timestamp", "ticker", "price"]].iloc[0].tolist()
                            )
    control = settle(delayed, market, as_of)
    outputs = {}
    for name, plan in plans.items():
        measured = settle(plan, market, as_of)
        down = measured.market_regime.isin(["down", "crash"])
        outputs[name] = {**summarize_bithumb(longs, measured, name), "against_wait_control": compare(control, measured),
                         "down_regimes": compare(control.loc[down], measured.loc[down]),
                         "funnel": analog_funnel if name in analog_rules else diagnostics}
        if name == "down_analog_tail_win_advantage":
            outputs[name]["switch_outcomes"] = switched_trade_outcomes(control, measured)
    outputs["down_analog_tail_with_net_edge"]["tail_cases"] = tail_cases
    return outputs


def early_down_quotes(snapshot, shortlist, slot, tapes, model, model_fields, limit):
    options = []
    observed_early = False
    for ticker, candidate in shortlist.iterrows():
        tape = tapes[ticker]
        quotes = tape.loc[tape.timestamp.gt(slot.timestamp) & tape.timestamp.le(limit)].copy()
        if quotes.empty:
            continue
        observed_early |= quotes.timestamp.le(slot.fill_time).any()
        technical_target = min(candidate.ema20, candidate.price * (1 + candidate.atr_pct / 100))
        model_target = candidate.price * (1 + candidate.exp4 / 100)
        targets = [value for value in (technical_target, model_target) if pd.notna(value) and value > 0]
        if not targets:
            continue
        _, net = entry_returns(pd.Series("LONG", index=quotes.index), quotes.price, max(targets))
        quotes = quotes.loc[net.gt(.10)]
        if quotes.empty:
            continue
        options.append(quotes)
    if not options:
        return int(observed_early), pd.DataFrame()
    options = pd.concat(options).sort_values(["timestamp", "ticker"])
    original = tapes[slot.ticker]
    recent = pd.merge_asof(options[["timestamp"]], original[["timestamp", "price"]], on="timestamp",
                           direction="backward", tolerance=pd.Timedelta(minutes=8))
    options["reference_quote"] = recent.price.to_numpy()
    options = options.dropna(subset=["reference_quote"]).copy()
    if options.empty:
        return int(observed_early), options
    fields = model_fields[:-1]
    alternative = shortlist.loc[options.ticker, fields].reset_index(drop=True)
    alternative["entry_move"] = 100 * (options.price.to_numpy() / shortlist.loc[options.ticker, "price"].to_numpy() - 1)
    base = snapshot.loc[[slot.ticker] * len(options), fields].reset_index(drop=True)
    base["entry_move"] = 100 * (options.reference_quote.to_numpy() / slot.price - 1)
    with threadpool_limits(limits=3):
        options["probability"] = model.predict_proba(alternative)[:, 1]
        options["gain"] = options.probability - model.predict_proba(base)[:, 1]
    return int(observed_early), options


def learned_bithumb(longs, market, as_of, down_only=False):
    """Predict a conservative 4h price using only outcomes available before each block."""
    quote = market[["timestamp", "ticker", "price"]]
    times = quote.timestamp.drop_duplicates()
    hourly = times[~times.dt.floor("h").duplicated()]
    train = quote.loc[quote.timestamp.isin(hourly)].rename(columns={"price": "signal_price"})
    fills = quote.rename(columns={"timestamp": "fill_time", "price": "fill_price"})
    train = pd.merge_asof(train, fills, left_on="timestamp", right_on="fill_time", by="ticker",
                          direction="forward", allow_exact_matches=False, tolerance=pd.Timedelta(minutes=15))
    train = train.dropna(subset=["fill_time"])
    train["target"] = train.fill_time + pd.Timedelta(hours=4)
    train = pd.merge_asof(train.sort_values("target"),
                          quote.rename(columns={"timestamp": "exit_time", "price": "exit_price"}),
                          left_on="target", right_on="exit_time", by="ticker", direction="nearest",
                          tolerance=pd.Timedelta(minutes=7)).dropna(subset=["exit_time"])
    train["future_move"] = 100 * (train.exit_price / train.signal_price - 1)
    _, train["realized_net"] = entry_returns(pd.Series("LONG", index=train.index), train.fill_price, train.exit_price)

    fields = ["exp4", "long_score", "short_score", "chg_30m_pct", "rsi", "rsi_delta", "atr_pct", "vol_z"]
    features = market[["timestamp", "ticker", *fields]].copy()
    features["relative_momentum"] = market.chg_30m_pct - market.groupby("timestamp").chg_30m_pct.transform("median")
    features["relative_long_score"] = market.groupby("timestamp").long_score.rank(pct=True)
    features["ema_gap"] = 100 * (market.price / market.ema20 - 1)
    columns = list(features.columns[2:])
    features[columns] = features[columns].replace([np.inf, -np.inf], np.nan)
    train = train.merge(features, on=["timestamp", "ticker"], validate="one_to_one")
    states = market[["timestamp", "ticker"]].assign(state=five_regimes(market))
    train = train.merge(states, on=["timestamp", "ticker"], validate="one_to_one")
    down_results = down_fill_probability(longs, market, as_of, features, train, columns)
    if down_only:
        return down_results
    forecasts = features.loc[features.timestamp.isin(longs.timestamp), ["timestamp", "ticker"]].copy()
    for name in ("learned_q45", "learned_median", "learned_win_probability"):
        forecasts[name] = np.nan
    blocks = []
    for begin in sorted(longs.timestamp.dt.floor("7D").unique()):
        end = begin + pd.Timedelta(days=7)
        # The entire exit matching window must have closed before training.
        past = train[train.target.le(begin - pd.Timedelta(minutes=7))]
        active = forecasts.timestamp.ge(begin) & forecasts.timestamp.lt(end)
        if len(past) < 500:
            continue
        blocks.append({"start_kst": str(begin), "training_rows": len(past), "forecast_rows": int(active.sum())})
        inputs = features.loc[forecasts.index[active], columns]
        for name, quantile in (("learned_q45", .45), ("learned_median", .50)):
            model = HistGradientBoostingRegressor(loss="quantile", quantile=quantile, max_iter=65,
                                                  max_leaf_nodes=9, min_samples_leaf=100,
                                                  l2_regularization=1.0, early_stopping=False)
            with threadpool_limits(limits=3):
                model.fit(past[columns], past.future_move.clip(-15, 15))
                forecasts.loc[active, name] = model.predict(inputs)
        labels = past.realized_net.gt(0)
        if labels.nunique() == 2:
            win_model = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=9, min_samples_leaf=100,
                                                       l2_regularization=1.0, early_stopping=False)
            with threadpool_limits(limits=3):
                win_model.fit(past[columns], labels)
                forecasts.loc[active, "learned_win_probability"] = win_model.predict_proba(inputs)[:, 1]
    enriched = market.merge(forecasts, on=["timestamp", "ticker"], how="left", validate="one_to_one")
    delayed = replay(longs, market, 7)
    results = {}
    for name, price_forecast, rank_score in (
        ("learned_q45", "learned_q45", None),
        ("learned_median", "learned_median", None),
        ("learned_win_probability", "exp4", "learned_win_probability"),
    ):
        planned, counts = replacement(delayed, enriched, price_forecast, 0, 0, False, True,
                                      breadth=3, rank_score=rank_score)
        settled = settle(planned, market, as_of)
        results[name] = {**summarize_bithumb(longs, settled, name), **counts, "blocks": blocks}
    return {**results, **down_results}


def recover_journal_quotes(rows, keys, as_of):
    recovered = recover_upbit(rows, as_of)
    missing = recovered.exit_time.isna() & recovered.target.notna()
    for row in recovered[missing].itertuples():
        _, _, _, _, _, exit_time, price, _ = keys[(row.timestamp, row.ticker)]
        if not exit_time:
            continue
        quote_time = pd.Timestamp(exit_time)
        if abs(quote_time - row.target) <= pd.Timedelta(minutes=7):
            gross, net = entry_returns(pd.Series(["LONG"]), pd.Series([row.fill_price]), price)
            recovered.loc[row.Index, ["exit_time", "gross_pct", "net_pct"]] = [
                quote_time, gross.iat[0], net.iat[0],
            ]
    return recovered


def revalidate_journal(path, as_of, previous=None):
    with closing(sqlite3.connect(path, timeout=15)) as connection:
        rows = connection.execute(
            "SELECT exchange, signal_at, ticker, market_regime, fill_time, fill_price,"
            " exit_time, exit_price, fallback_status FROM entry_signals WHERE verdict='LONG'"
            " ORDER BY exchange, signal_at, ticker"
        ).fetchall()
    report = {}
    for exchange in ("binance", "upbit", "bithumb"):
        logged = [list(row[1:]) for row in rows if row[0] == exchange]
        mature = [row for row in logged if pd.Timestamp(row[0]) <= as_of - pd.Timedelta(hours=4, minutes=22)]
        state = {"signals": len(logged), "mature_signals": len(mature),
                 "settled_signals": sum(row[5] is not None for row in mature)}
        if exchange == "bithumb":
            fresh_signals = sum(pd.Timestamp(row[0]) >= ROUTES_START_KST for row in logged)
            fresh_mature = sum(pd.Timestamp(row[0]) >= ROUTES_START_KST for row in mature)
            state.update(regime_combination_start_kst=str(ROUTES_START_KST), regime_combination_signals=fresh_signals,
                         regime_combination_mature=fresh_mature)
            if not fresh_mature:
                state["regime_combination"] = {"status": "awaiting_mature_longs", "routes": FROZEN_BITHUMB_ROUTES}
        if not mature:
            report[exchange] = {**state, "status": "awaiting_mature_longs"}
            continue
        revision = Path(__file__).read_bytes()
        if exchange == "bithumb":
            revision += Path(__file__).with_name("score_bithumb_persistence.py").read_bytes()
        digest = hashlib.sha256(revision + json.dumps(mature).encode()).hexdigest()
        prior = (previous or {}).get(exchange, {})
        if prior.get("journal_digest") == digest:
            report[exchange] = {**prior, **state}
            continue
        market = read_market(exchange, as_of)
        signals = study_signals(market, as_of)
        keys = {(pd.Timestamp(row[0]), row[1]): row for row in mature}
        longs = signals.loc[signals.verdict.eq("LONG") &
                            signals.set_index(["timestamp", "ticker"]).index.isin(keys)].reset_index(drop=True)
        if exchange == "binance":
            longs = longs[longs.market_regime.isin(["down", "range", "surge", "crash"])]
        if exchange == "upbit":
            longs = recover_journal_quotes(longs, keys, as_of)
        if longs.empty:
            report[exchange] = {**state, "status": "no_comparable_longs",
                                "journal_digest": digest, "evaluated_at_kst": str(as_of)}
            continue
        if exchange == "bithumb":
            candidate = next_bithumb(longs, market, as_of)
            alternatives = {**learned_bithumb(longs, market, as_of), **regime_bithumb(longs, market, as_of),
                            **persistence_bithumb(longs, market, as_of)}
            fresh = longs[longs.timestamp.ge(ROUTES_START_KST)]
            if not fresh.empty:
                combinations = frozen_combinations(fresh, market, as_of, alternatives)
                baseline = next(iter(combinations.values()))["baseline_7m"]
                state["regime_combination"] = {
                    "status": "evaluated", "baseline_7m": baseline, "candidates": combinations,
                }
            for summary in (*alternatives.values(), candidate):
                summary.pop("trades_by_signal", None)
        else:
            planned = settle(replay(longs, market, 7), market, as_of)
            if exchange == "upbit":
                planned = recover_journal_quotes(planned, keys, as_of)
            candidate = compare(longs, planned)
        report[exchange] = {**state, "status": "evaluated", "journal_digest": digest, "evaluated_at_kst": str(as_of),
                            "baseline": breakdown(longs), "candidate": candidate}
        if exchange == "bithumb":
            report[exchange]["alternative_candidates"] = alternatives
    return report


def audit(exchange, as_of):
    market = read_market(exchange, as_of)
    signals = study_signals(market, as_of)
    longs = signals.loc[signals.verdict.eq("LONG")].reset_index(drop=True)
    report = {"history_start_kst": str(market.timestamp.min()), "history_end_kst": str(market.timestamp.max())}
    if exchange == "binance":
        other = longs[longs.market_regime.isin(["down", "range", "crash", "surge"])]
        report.update(outside_up=breakdown(other), unknown=breakdown(longs[longs.market_regime.eq("unknown")]),
                      regimes={str(k): breakdown(v) for k, v in longs.groupby("market_regime")},
                      outside_up_details=details(other))
        report["timing"] = {
            name: compare(other, settle(replay(other, market, deadline, discount), market, as_of))
            for name, deadline, discount in (("wait_7m", 7, None), ("pullback_35bps", 10, .0035))
        }
        report["shadow_candidates"] = shadow_binance(market, as_of)
    elif exchange == "bithumb":
        longs = longs[longs.timestamp.ge("2026-10-23")]
        report.update(baseline=breakdown(longs), candidates={})
        delayed = replay(longs, market, 7)
        for name, forecast, offset, require_score, wait, source in (
            ("logged_net4", "long_net4", .20, True, False, longs),
            ("gross_exp4", "exp4", 0, True, False, longs),
            ("gross_exp4_without_score_gate", "exp4", 0, False, False, longs),
            ("gross_exp4_cost_at_fill", "exp4", 0, False, True, longs),
            ("gross_exp4_cost_with_7m_wait", "exp4", 0, False, True, delayed),
        ):
            planned, counts = replacement(source, market, forecast, offset, 0, require_score, wait)
            candidate = settle(planned, market, as_of)
            report["candidates"][name] = {**compare(longs, candidate), **counts,
                "forecast_rows_at_signal_times": int(market.loc[market.timestamp.isin(longs.timestamp), forecast].notna().sum())}
        report["candidates"]["gross_exp4_first_of_three_with_7m_wait"] = next_bithumb(longs, market, as_of)
        report["candidates"].update(learned_bithumb(longs, market, as_of))
        report["candidates"].update(regime_bithumb(longs, market, as_of))
        report["candidates"].update(persistence_bithumb(longs, market, as_of))
    else:
        longs = longs[longs.timestamp.ge("2026-11-27")]
        recovered = recover_upbit(longs, as_of)
        report.update(collector=breakdown(longs), recovered=breakdown(recovered), details=details(recovered))
        report["wait_7m"] = compare(recovered, recover_upbit(settle(replay(longs, market, 7), market, as_of), as_of))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", required=True, type=pd.Timestamp)
    parser.add_argument("--exchange", required=True, choices=("binance", "bithumb", "upbit"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bithumb-regimes-only", action="store_true")
    parser.add_argument("--bithumb-down-fill-only", action="store_true")
    parser.add_argument("--bithumb-persistence-only", action="store_true")
    parser.add_argument("--bithumb-top-wins-only", action="store_true")
    parser.add_argument("--bithumb-combine-from", type=Path)
    args = parser.parse_args()
    if (args.bithumb_regimes_only or args.bithumb_down_fill_only or args.bithumb_persistence_only
            or args.bithumb_top_wins_only or args.bithumb_combine_from):
        if args.exchange != "bithumb":
            parser.error("Bithumb-only audits require --exchange bithumb")
        market = read_market("bithumb", args.as_of)
        signals = study_signals(market, args.as_of)
        longs = signals.loc[signals.verdict.eq("LONG") & signals.timestamp.ge("2026-10-23")]
        if args.bithumb_combine_from:
            previous = json.loads(args.bithumb_combine_from.read_text(encoding="utf-8"))
            candidates = frozen_combinations(longs, market, args.as_of, previous["candidates"])
        elif args.bithumb_top_wins_only:
            results = {**learned_bithumb(longs, market, args.as_of), **regime_bithumb(longs, market, args.as_of)}
            results["gross_exp4_first_of_three_with_7m_wait"] = next_bithumb(longs, market, args.as_of)
            top = {name: results[name] for name in TOP_BITHUMB_POLICIES}
            result = {"baseline": breakdown(longs), "candidates": top, "winning_overlap": winning_overlap(top)}
        elif args.bithumb_persistence_only:
            candidates = persistence_bithumb(longs, market, args.as_of)
        elif args.bithumb_down_fill_only:
            candidates = learned_bithumb(longs, market, args.as_of, down_only=True)
        else:
            candidates = regime_bithumb(longs, market, args.as_of)
        if not args.bithumb_top_wins_only:
            result = {"baseline": breakdown(longs), "candidates": candidates}
            if args.bithumb_combine_from:
                result["prospective_start_kst"] = str(ROUTES_START_KST)
    else:
        result = audit(args.exchange, args.as_of)
    report = {"as_of_kst": str(args.as_of), **result}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
