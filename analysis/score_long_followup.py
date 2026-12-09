"""Audit non-upmarket longs and same-snapshot Bithumb replacements offline."""
import argparse
import json
from pathlib import Path

import pandas as pd

from score_entry_context import entry_returns, five_regimes
from score_entry_regime_audit import ROOT, breakdown, details, read_market, study_signals
from score_entry_replacement_audit import settle
from score_long_entry_audit import compare, recover_upbit, replay
from score_entry_signals import replay_entries


def replacement(signals, market, forecast, gross_offset, momentum_floor, require_score=True, wait_for_edge=False):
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
        ranked = snapshot[qualified].sort_values(
            ["edge", "ticker"], ascending=[False, True])
        used = set(reservations.loc[reservations.timestamp.eq(timestamp), "ticker"]) | set(group.ticker)
        for slot in group.itertuples():
            original_edge = edges.get(slot.ticker)
            alternatives = ranked[~ranked.ticker.isin(used)]
            if pd.notna(original_edge) and not wait_for_edge:
                alternatives = alternatives[alternatives.edge.gt(original_edge)]
            if alternatives.empty:
                continue
            # Lock one alternative at the signal. Keep the original only if
            # no replacement fill occurs by the original execution time.
            limit = slot.fill_time if wait_for_edge else timestamp + pd.Timedelta(minutes=15)
            alternative = alternatives.iloc[0]
            chosen = alternative.ticker
            tape = tapes[chosen]
            fills = tape[tape.timestamp.gt(timestamp) & tape.timestamp.le(limit)]
            if wait_for_edge:
                terminal = alternative.price * (1 + (alternative[forecast] + gross_offset) / 100)
                direction = pd.Series("LONG", index=fills.index)
                _, edge = entry_returns(direction, fills.price, terminal)
                fills = fills[edge.gt(max(0, original_edge) if pd.notna(original_edge) else 0)]
                if fills.empty:
                    continue
            used.add(chosen)
            counts["slots_with_available_alternative"] += 1
            result.loc[slot.Index, "execution_ticker"] = chosen
            result.loc[slot.Index, "fill_time"] = fills.timestamp.iloc[0] if len(fills) else pd.NaT
            result.loc[slot.Index, "fill_price"] = fills.price.iloc[0] if len(fills) else float("nan")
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
    args = parser.parse_args()
    report = {"as_of_kst": str(args.as_of), **audit(args.exchange, args.as_of)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
