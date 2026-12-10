"""Replay fixed four-hour signals with predeclared entry price limits and expiry."""
from itertools import product

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_minute_movement as movement
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


minute = movement.minute
execution = movement.execution
archive = movement.archive
confirmation = movement.confirmation
OUTPUT = archive.ROOT / "results/score_entry_binance_candle_entry_price_limit.json"
END = movement.HOLDOUT
HOUR = pd.Timedelta(hours=1)
START_MINUTE = 5
PREFILL_LEAD_MINUTES = 1
FILLS = (5, 15, 30)
LIMITS = (-.35, -.20, -.10, 0., .10, .20, .35, .50)
CONFIRMATION_FLOORS = (0., .15, .30, .50, .65, .80, 1.)
REGIMES = movement.REGIMES


def long_short_sign(rows):
    return rows.verdict.map({"LONG": 1, "SHORT": -1})


def build_book(offers, quotes, minute_features):
    source = offers.loc[offers.index.isin(minute_features.index) & offers.index.isin(quotes[START_MINUTE])].copy()
    source["signal_at"] = source.timestamp
    sign_original = long_short_sign(source)
    first_open = pd.Series({index: quotes[0][index][0] for index in source.index}, dtype=float)
    signed_feature = minute_features.loc[source.index, "confirmation_pct"]
    source["known_price"] = first_open * (1 + sign_original * signed_feature / 100)
    for offset in FILLS:
        prices = pd.DataFrame([quotes[offset][i] for i in source.index], index=source.index, columns=["entry", "exit"], dtype=float)
        source[f"entry_{offset}"] = prices.entry
        source[f"exit_{offset}"] = prices.exit
    source["ready_by"] = source.signal_at + pd.Timedelta(minutes=2)
    source["all_test_fills_settled_by"] = source.signal_at + pd.Timedelta(hours=4, minutes=max(FILLS))
    return source


def run_policy(book, rule=None):
    offsets = (START_MINUTE,) if rule is None else tuple(value for value in FILLS if value <= rule["expiry_minutes"])
    parts = []
    remaining = book
    sign = long_short_sign(book)
    for offset in offsets:
        candidate = remaining.copy()
        premium = 100 * sign.loc[candidate.index] * (candidate[f"entry_{offset}"] / candidate.known_price - 1)
        if rule is not None:
            if "minimum_directional_move_pct" in rule:
                candidate = candidate.loc[premium.ge(rule["minimum_directional_move_pct"] - 1e-10)]
            else:
                candidate = candidate.loc[premium.le(rule["maximum_adverse_pct"] + 1e-10)]
        if not candidate.empty:
            _, net = archive.entry_returns(candidate.verdict, candidate[f"entry_{offset}"], candidate[f"exit_{offset}"])
            entered = candidate.signal_at + pd.Timedelta(minutes=offset)
            if entered.lt(candidate.ready_by).any():
                raise ValueError("An entry was modeled before its reference price could be known")
            candidate = candidate.assign(timestamp=entered, complete_at=entered + 4 * HOUR, net_pct=net,
                                         entry_delay_minutes=offset, entry_adverse_pct=premium.reindex(candidate.index))
            parts.append(candidate)
        remaining = remaining.loc[~remaining.index.isin(candidate.index)]
    empty = book.iloc[:0].assign(complete_at=pd.Series(dtype="datetime64[ns]"), net_pct=pd.Series(dtype=float),
                                 entry_delay_minutes=pd.Series(dtype=int), entry_adverse_pct=pd.Series(dtype=float))
    return pd.concat(parts).sort_values("timestamp") if parts else empty


def validate_candidate(book, base, rule):
    allowed = run_policy(book, rule)
    slots = execution.DISJOINT(allowed)
    gain = slots.net_pct.sum() - base.net_pct.sum()
    audit = {**rule, "filled": len(allowed), "one_position": observed_target(slots.net_pct), "one_position_gain_pct": float(gain),
             "supported": False, "worst_gain_omitting_month_pct": None}
    labels = book.block_start.unique()
    if len(slots) < MIN_CALIBRATION or len(labels) < 2 or gain <= 0 or not target_hit(allowed.net_pct) or not target_hit(slots.net_pct):
        return audit
    improvements = []
    for label in labels:
        baseline = execution.DISJOINT(run_policy(book.loc[book.block_start.ne(label)]))
        sub = allowed.loc[allowed.block_start.ne(label)]
        active = execution.DISJOINT(sub)
        delta = active.net_pct.sum() - baseline.net_pct.sum()
        if delta <= 0 or not target_hit(sub.net_pct) or not target_hit(active.net_pct):
            return audit
        improvements.append(float(delta))
    return {**audit, "supported": True, "worst_gain_omitting_month_pct": min(improvements)}


def learn(book, *, directional=False):
    base = execution.DISJOINT(run_policy(book))
    if directional:
        rules = [{"minimum_directional_move_pct": floor, "expiry_minutes": START_MINUTE} for floor in CONFIRMATION_FLOORS]
    else:
        rules = [{"maximum_adverse_pct": cap, "expiry_minutes": expiry} for cap, expiry in product(LIMITS, FILLS)]
    grid = [validate_candidate(book, base, rule) for rule in rules]
    eligible = [rule for rule in grid if rule["supported"]]
    selected = max(eligible, key=lambda rule: (rule["worst_gain_omitting_month_pct"], rule["one_position"]["n"]), default=None)
    return selected, grid


def monthly_replay(book, holdout, *, directional=False):
    parts, log = [], []
    periods = holdout.signal_at.dt.to_period("M").dt.start_time
    for boundary, current in holdout.groupby(periods, sort=True):
        earlier = book.loc[book.all_test_fills_settled_by.lt(boundary) & book.signal_at.ge(boundary - pd.DateOffset(months=12))]
        decisions = {}
        for state, group in current.groupby("market_regime", observed=True):
            past = earlier.loc[earlier.market_regime.eq(state)]
            if past.timestamp.nunique() < MIN_CALIBRATION:
                rule = None
            else:
                rule, _ = learn(past, directional=directional)
            parts.append(run_policy(group, rule))
            if rule is not None:
                decisions[state] = rule
        log.append({"month_kst": boundary.isoformat(), "latest_possible_outcome_kst": earlier.all_test_fills_settled_by.max().isoformat() if len(earlier) else None,
                    "rules": decisions})
    return pd.concat(parts) if parts else run_policy(holdout.iloc[:0]), log


def contrast(book, trades):
    old = run_policy(book)
    old_slots = execution.DISJOINT(old)
    slots = execution.DISJOINT(trades)
    original_same_signals = old.loc[slots.index]
    if not slots.signal_at.equals(original_same_signals.signal_at):
        raise ValueError("An execution comparison changed the signal behind a position")
    return {"eligible_signals": len(book), "filled_signals": len(trades),
            "baseline_one_position": observed_target(old_slots.net_pct), "simulated": execution.report_sample(trades),
            "position_fill_delays": {str(key): int(value) for key, value in slots.entry_delay_minutes.value_counts().items()},
            "same_signal_same_count": {"original_five_minute_fill": observed_target(original_same_signals.net_pct),
                                       "proposed_fill": observed_target(slots.net_pct)}}


def loss_attribution(baseline):
    used = execution.DISJOINT(baseline)
    cuts = pd.cut(used.entry_adverse_pct, [-np.inf, -.5, -.2, 0., .2, .5, np.inf], right=True)
    lost = used.loc[used.net_pct.lt(0)]
    return {"by_entry_premium": {str(key): observed_target(group.net_pct) for key, group in used.groupby(cuts, observed=True)},
            "by_month_regime_side": {"/".join((month.date().isoformat(), regime, side)): observed_target(batch.net_pct)
                                     for (month, regime, side), batch in used.groupby(["block_start", "market_regime", "verdict"], observed=True)},
            "worst_slots": lost.nsmallest(5, "net_pct")[["signal_at", "ticker", "market_regime", "verdict", "entry_adverse_pct", "net_pct"]]
            .assign(signal_at=lambda rows: rows.signal_at.map(pd.Timestamp.isoformat)).to_dict("records")}


def check(book, calibration_start):
    earlier = book.loc[book.signal_at.ge(calibration_start) & book.all_test_fills_settled_by.lt(END)]
    future = book.loc[book.signal_at.ge(END)]
    pooled, grid = learn(earlier)
    best_profit = max((rule for rule in grid if rule["one_position"]["n"] >= MIN_CALIBRATION), default=None,
                      key=lambda rule: rule["one_position"]["sum_net_pct"])
    fixed = {}
    for state, rows in earlier.groupby("market_regime", observed=True):
        rule, _ = learn(rows)
        if rule is not None:
            fixed[state] = rule
    chosen = pd.concat([run_policy(rows, fixed.get(state)) for state, rows in future.groupby("market_regime", observed=True)])
    monthly, timeline = monthly_replay(book.loc[book.signal_at.ge(calibration_start)], future)
    direction, direction_grid = learn(earlier, directional=True)
    diagnostic = max((rule for rule in direction_grid if rule["one_position"]["n"] >= MIN_CALIBRATION), default=None,
                     key=lambda rule: rule["one_position"]["sum_net_pct"])
    confirmed, timestamps = monthly_replay(book.loc[book.signal_at.ge(calibration_start)], future, directional=True)
    return {"train_start": calibration_start.isoformat(), "calibration": grid,
            "loss_diagnostic_from_calibration": loss_attribution(run_policy(earlier)),
            "loss_diagnostic_2026_baseline": loss_attribution(run_policy(future)),
            "frozen_global": {"rule": pooled, "holdout": contrast(future, run_policy(future, pooled)) if pooled is not None else None},
            "frozen_regime": {"rules": fixed, "holdout": contrast(future, chosen)},
            "monthly_regime": {"decisions": timeline, "holdout": contrast(future, monthly)},
            "five_minute_direction_confirmation": {"calibration_grid": direction_grid, "fixed_from_calibration": direction,
                "holdout_for_fixed_rule": contrast(future, run_policy(future, direction)) if direction is not None else None,
                "highest_prior_net_diagnostic_rule": diagnostic,
                "holdout_for_diagnostic": contrast(future, run_policy(future, diagnostic)) if diagnostic is not None else None,
                "monthly_decisions": timestamps, "holdout_for_monthly_rule": contrast(future, confirmed)},
            "highest_calibration_net_diagnostic": {"rule": best_profit,
                "holdout": contrast(future, run_policy(future, best_profit)) if best_profit is not None else None}}


def legacy_book():
    rows, reference = minute.weekly_admissions()
    source, tapes, keys, stats = minute.load_quote_windows(rows)
    quotes, missing = minute.price_delays(source, tapes, keys)
    # The weekly book needs ticker prices only. Reuse the shared closed two-minute reader without a market comparison.
    features = {}
    for row in source.loc[source.index.isin(quotes[0])].itertuples():
        closed = confirmation.two_closed_minutes(tapes, row.contract, row.timestamp)
        if closed is not None:
            features[row.Index] = closed[2] if row.verdict == "LONG" else -closed[2]
    table = pd.DataFrame({"confirmation_pct": pd.Series(features)})
    return build_book(source, quotes, table), {"source": stats, "quote_gaps": len(missing), "revision": reference["score_revision"]}


def movement_book():
    raw, _, versions, fingerprint = movement.coverage.candidate_book()
    candidates, frames, keys, stats = minute.load_quote_windows(raw, market_contract=confirmation.MARKET)
    quotes, missing = minute.price_delays(candidates, frames, keys)
    observations, gaps = confirmation.observe(candidates, quotes[0], frames)
    labeled = movement.label_minutes(candidates.loc[observations.index].join(observations, validate="one_to_one"), quotes)
    with threadpool_limits(limits=4):
        scored = movement.forecast(labeled.loc[labeled.complete_at.lt(movement.CALIBRATION)], labeled.loc[labeled.signal_at.ge(movement.CALIBRATION)])
    admitted = scored.loc[scored.probability.ge(TARGET)]
    old = admitted.assign(timestamp=admitted.signal_at)
    book = build_book(old, quotes, observations.assign(confirmation_pct=observations.confirmation_pct * long_short_sign(old)))
    # The bar starting at minute three is fully closed one minute before the modeled fill.
    known = book.signal_at + pd.Timedelta(minutes=START_MINUTE - PREFILL_LEAD_MINUTES - 1)
    days = (known - minute.KST).dt.strftime("%Y-%m-%d")
    book["fourth_minute_close"] = [frames[(symbol, day)].at[stamp, "close"]
                                   for symbol, day, stamp in zip(book.contract, days, known, strict=True)]
    return book, {
        "source": stats, "quote_gaps": len(missing), "feature_gaps": len(gaps), "revisions": versions, "clock_book_fingerprint": fingerprint}


def main():
    legacy, legacy_source = legacy_book()
    estimated, estimated_source = movement_book()
    reports = {"registered_weekly": check(legacy, pd.Timestamp("2025-01-01")), "movement_probability_55": check(estimated, movement.CALIBRATION)}
    write_json(OUTPUT, {"stage": "retrospective_predeclared_limit_and_expiry", "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP,
                        "hold_minutes": minute.HOLD_MINUTES, "legacy_source": legacy_source, "movement_source": estimated_source,
                        "results": reports, "protocol": ("Freeze qualification and direction before execution. Use the end of the second complete "
                           "minute as the reference known to the strategy. Test fixed adverse-price bounds at modeled five-, fifteen-, and thirty-minute "
                           "opens. The first offered open meeting the limit is the sole executable opportunity; no fill is counted when none meets it or "
                           "the single modeled position slot is occupied. Hold from the actual modeled fill for four hours and use the same fees and "
                           "slippage. Tune limits and how long they may wait on 2025 only. Monthly updates use only outcomes available before the "
                           "month, allowing for the latest possible modeled exit. Also test a separately reported directional-confirmation "
                           "trigger on the five-minute open, with its minimum move fitted only in 2025. This exploratory family was motivated "
                           "by the observed premium attribution. Compare the same filled signals as well as complete portfolio samples.")})
    for name, tests in reports.items():
        for mode in ("frozen_global", "frozen_regime", "monthly_regime", "highest_calibration_net_diagnostic"):
            result = tests[mode]["holdout"]
            if result is not None:
                net = result["simulated"]["one_position"]
                print(name, mode, net["n"], net["wins"], round(net["sum_net_pct"], 2), flush=True)
        confirmation_rules = tests["five_minute_direction_confirmation"]
        for mode in ("holdout_for_fixed_rule", "holdout_for_diagnostic", "holdout_for_monthly_rule"):
            result = confirmation_rules[mode]
            if result is not None:
                net = result["simulated"]["one_position"]
                print(name, "five_minute_direction_confirmation", mode, net["n"], net["wins"], round(net["sum_net_pct"], 2), flush=True)


if __name__ == "__main__":
    main()
