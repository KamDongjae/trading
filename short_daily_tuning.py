"""Evaluate daily parameter changes for the Binance V3 short simulation."""

from itertools import product

import pandas as pd

import binance_backtest9 as b9
import binance_backtest14 as b14
import binance_backtest15 as b15
from strategy_rules import SHORT_PUP_CANDIDATES, SHORT_TAKE_PROFIT_CANDIDATES


MIN_TRADES = 30


def improves(candidate, baseline):
    return (
        min(candidate["trades"], baseline["trades"]) >= MIN_TRADES
        and candidate["pnl_usd"] > max(0, baseline["pnl_usd"])
        and candidate["max_drawdown_usd"] <= baseline["max_drawdown_usd"] + 1e-8
        and candidate["liquidation_rate_pct"] <= baseline["liquidation_rate_pct"] + 1e-8
    )


def trade_metrics(events, frames, target, exit_pct):
    trades = b15.run_side_exit(events, frames, "short", exit_pct, take_profit_pct=target or None)
    if trades.empty:
        return {"trades": 0, "pnl_usd": 0.0, "max_drawdown_usd": 0.0,
                "liquidation_rate_pct": None}
    return {"trades": len(trades), "pnl_usd": round(float(trades["pnl"].sum()), 2),
            "max_drawdown_usd": float(abs(b9.max_dd(trades))),
            "liquidation_rate_pct": float(trades["liq"].mean() * 100)}


def confirm(predictions, frames, start, end, age_min, atr_max, rule, current, challenger, exit_pct):
    events = {
        limit: b14.events(predictions, "short", age_min=age_min, atr_max=atr_max,
                          entry_rule=rule if rule != "True" else None, p_up_max=limit)
        for limit in {current[0], challenger[0]}
    }
    baseline = trade_metrics(events[current[0]], frames, current[1], exit_pct)
    candidate = trade_metrics(events[challenger[0]], frames, challenger[1], exit_pct)
    return {"current": baseline, "candidate": candidate, "approved": improves(candidate, baseline),
            "data_start": start.isoformat(), "data_end": end.isoformat()}


def evaluate(predictions, frames, start, end, age_min, atr_max, rule, current, exit_pct):
    split = end.normalize() - pd.DateOffset(months=3)
    early_frames = {ticker: frame.loc[frame.index < split] for ticker, frame in frames.items()}
    events = {
        limit: b14.events(predictions, "short", age_min=age_min, atr_max=atr_max,
                          entry_rule=rule if rule != "True" else None, p_up_max=limit)
        for limit in SHORT_PUP_CANDIDATES
    }
    early = {limit: [row for row in rows if start <= row[0] < split] for limit, rows in events.items()}
    late = {limit: [row for row in rows if split <= row[0] <= end] for limit, rows in events.items()}

    def metrics(config, event_set, candles):
        limit, target = config
        return trade_metrics(event_set[limit], candles, target, exit_pct)

    candidates = {
        config: metrics(config, early, early_frames)
        for config in product(SHORT_PUP_CANDIDATES, SHORT_TAKE_PROFIT_CANDIDATES)
    }
    baseline = candidates[current]
    eligible = [config for config, row in candidates.items() if improves(row, baseline)]
    selected = max(eligible, key=lambda config: candidates[config]["pnl_usd"], default=None)
    validation_baseline = metrics(current, late, frames)
    validation = metrics(selected, late, frames) if selected is not None else None
    approved = selected if validation is not None and improves(validation, validation_baseline) else None
    return {
        "data_start": start.isoformat(), "data_end": end.isoformat(), "split": split.isoformat(),
        "current": list(current), "selected": selected, "approved": approved,
        "selection": [{"config": config, **row} for config, row in candidates.items()],
        "validation": {"current": validation_baseline, "candidate": validation},
    }
