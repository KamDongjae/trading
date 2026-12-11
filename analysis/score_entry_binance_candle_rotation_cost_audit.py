"""Separate price direction, execution costs and funding on matched rotation entries."""
import pandas as pd

import score_entry_binance_candle_funding_broader_calibration as audit
import score_entry_binance_candle_funding_market_transition as transition
import score_entry_binance_candle_native_long_walk as native
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, observed_target, score_win_order


SIDES = ("LONG", "SHORT")
HOLDOUT = pd.Timestamp("2026-01-01")
CAPACITY_WINDOWS = 42
MIN_COMPLETE_WINDOWS = 36
GATES = (("capacity_40", .40, None), ("capacity_50", .50, None), ("capacity_40_with_edge", .40, .05))


def prior_capacity(close):
    # Closes four hours apart form non-overlapping historical observations.
    # The trailing cohort ends at the last fully closed bar at the signal.
    continuous = close.rolling(5).count().eq(5)
    earlier = close.shift(4)
    phase = close.index.hour % 4
    result = {}
    for side in SIDES:
        _, net = entry_returns(pd.Series(side, index=close.index), earlier, close)
        paid = net.gt(0.).astype(float).where(continuous)
        result[side.lower() + "_capacity"] = paid.groupby(phase).transform(
            lambda sample: sample.rolling(CAPACITY_WINDOWS, min_periods=MIN_COMPLETE_WINDOWS).mean())
    return pd.DataFrame(result)


def decomposition(rows, side):
    sign = 1 if side == "LONG" else -1
    gross = sign * rows.gross_long_pct
    before = rows[f"{side.lower()}_price_net_pct"]
    after = rows.net_pct
    return {"gross": observed_target(gross), "after_price_costs": observed_target(before), "after_funding": observed_target(after),
            "direction_wins_erased_by_price_costs": int((gross.gt(0.) & before.le(0.)).sum()),
            "price_wins_erased_by_funding": int((before.gt(0.) & after.le(0.)).sum()),
            "price_losses_rescued_by_funding": int((before.le(0.) & after.gt(0.)).sum()),
            "price_cost_drag_pct": float((gross - before).sum()), "funding_contribution_pct": float((after - before).sum())}


def apply(rows, rule):
    _, minimum, edge = next(gate for gate in GATES if gate[0] == rule)
    matches = rows.forecast.ge(minimum)
    if edge is not None:
        matches &= rows.capacity_edge.ge(edge)
    return rows.loc[matches]


def robust(rows):
    summary = audit.quality(rows)
    omissions = {month.isoformat(): audit.quality(rows.loc[rows.block_start.ne(month)])
                 for month in sorted(rows.block_start.unique())}
    passed = (len(rows) >= MIN_CALIBRATION and len(omissions) >= 3 and audit.qualifies(summary)
              and all(audit.qualifies(stats) for stats in omissions.values()))
    return {"result": summary, "omit_each_month": omissions, "passed_55_and_profit": bool(passed)}


def monthly(rows):
    accepted, receipts = [], []
    held = rows.loc[rows.signal_at.ge(HOLDOUT)]
    for month, offered in held.groupby("block_start", sort=True):
        prior = audit.recent(rows, month).dropna(subset=["net_pct", "forecast"])
        choices = {}
        for regime, group in offered.groupby("market_regime"):
            history = prior.loc[prior.market_regime.eq(regime)]
            learned = native.choose(history, include_median_filter=False) if len(history) >= MIN_CALIBRATION else {"rule": None}
            rule = learned["rule"]
            selected = native.apply(group, rule) if rule else group.iloc[:0]
            accepted.append(selected)
            choices[regime] = {"prior_exact": len(history), "rule": rule, "accepted": len(selected)}
        receipts.append({"month_kst": month.isoformat(), "latest_known_exit_kst": prior.complete_at.max().isoformat() if len(prior) else None,
                         "by_regime": choices})
    return {"holdout": robust(pd.concat(accepted) if accepted else held.iloc[:0]), "monthly_receipts": receipts}


def review(books):
    results = {}
    common = [frame.index[frame.net_pct.notna() & frame.short_net_pct.notna()] for frame in books.values()]
    paired_clocks = common[0].intersection(common[1])
    for name, book in books.items():
        priced = book.loc[book.index.isin(paired_clocks)]
        neither_price = priced.long_price_net_pct.le(0.) & priced.short_price_net_pct.le(0.)
        neither_funded = priced.net_pct.le(0.) & priced.short_net_pct.le(0.)
        if (priced.net_pct.gt(0.) & priced.short_net_pct.gt(0.)).any():
            raise ValueError("The same four-hour instrument cannot yield a funded win in both directions")
        report = {"calendar": {str(year): {"matched_instruments": len(rows),
                                           "neither_covers_price_costs": int(neither_price.loc[rows.index].sum()),
                                           "neither_profitable_with_funding": int(neither_funded.loc[rows.index].sum())}
                               for year, rows in priced.groupby(priced.signal_at.dt.year)}, "directions": {}}
        for side in SIDES:
            long = side == "LONG"
            field, opposite = ("long_capacity", "short_capacity") if long else ("short_capacity", "long_capacity")
            direct = priced.assign(verdict=side, net_pct=priced.net_pct if long else priced.short_net_pct,
                                   probability=priced.probability if long else 1. - priced.probability,
                                   forecast=priced[field], capacity_edge=priced[field] - priced[opposite])
            # The complement of the original long score supplies only an order for matching short counts.
            annual = {}
            for year, rows in direct.groupby(direct.signal_at.dt.year):
                known = rows.dropna(subset=["forecast", "capacity_edge"])
                annual[str(year)] = {"decomposition": decomposition(rows, side),
                                     "decomposition_by_regime": {state: decomposition(part, side)
                                                                 for state, part in rows.groupby("market_regime")},
                                     "known_prior_capacity": len(known),
                                     "score_order": score_win_order(known, "forecast", ("block_start", "market_regime")),
                                     "fixed_capacity_rules": {rule: {"out_of_time": robust(apply(known, rule)),
                                                                      "same_count": transition.same_count(known, rule, filter_rule=apply)}
                                                              for rule, _, _ in GATES}}
            report["directions"][side] = {"annual": annual, "adaptive_capacity_floor": monthly(direct)}
        results[name] = report
    return results
