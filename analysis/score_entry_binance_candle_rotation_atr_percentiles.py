"""Evaluate earlier regime-relative ATR boundaries on fixed funded Binance clocks."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_funding_market_transition as transition
import score_entry_binance_candle_leader_rotation_long as rotation
import score_entry_binance_candle_rotation_candidate_pool as expansion
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_probability as model
from score_entry_net_policy_audit import MIN_CALIBRATION, score_win_order
from simulation_review import write_json


AUDIT = model.AUDIT
OUT = model.OUT.with_stem("score_entry_binance_candle_rotation_atr_percentiles")
MODE = "calibrated_with_price_context"
PERCENTILES = (.20, .35, .50, .65, .80, .90)
SHAPES = {"up_to_q50": (None, .50), "up_to_q65": (None, .65), "up_to_q80": (None, .80),
          "up_to_q90": (None, .90), "q20_to_q80": (.20, .80), "q35_to_q90": (.35, .90)}
CONTROLS = {"atr_at_most_3": 3., "atr_at_most_4": 4.}
MIN_DISTRIBUTION = 2 * MIN_CALIBRATION


def qfield(probability):
    return f"q{int(round(100 * probability))}"


def supported(rows):
    return len(rows) >= MIN_DISTRIBUTION and rows.block_start.nunique() >= 3


def describe(history, state, side):
    same_side = history.loc[history.verdict.eq(side)]
    local = same_side.loc[same_side.market_regime.eq(state)]
    if supported(local):
        source, label = local, "regime_and_direction"
    elif supported(same_side):
        source, label = same_side, "direction"
    else:
        return None
    thresholds = {qfield(level): float(value) for level, value in source.prior_atr_pct.quantile(PERCENTILES).items()}
    return {"scope": label, "past_trades": len(source), "latest_exit_kst": source.complete_at.max().isoformat(), **thresholds}


def attach(rows, training, *, fixed_boundary=None):
    frames, audit = [], {}
    for month, pool in rows.groupby("block_start", sort=True):
        boundary = month if fixed_boundary is None else min(month, fixed_boundary)
        known = AUDIT.recent(training, boundary).dropna(subset=["net_pct", "prior_atr_pct"])
        details = {}
        for (state, side), group in pool.groupby(["market_regime", "verdict"]):
            receipt = describe(known, state, side)
            limits = {qfield(level): receipt[qfield(level)] if receipt else float("nan") for level in PERCENTILES}
            frames.append(group.assign(**limits))
            details[f"{state}/{side}"] = receipt
        audit[month.isoformat()] = {"distribution_frozen_kst": boundary.isoformat(), "contexts": details}
    return (pd.concat(frames).sort_index() if frames else rows.iloc[:0].assign(**{qfield(p): [] for p in PERCENTILES})), audit


def apply(rows, name):
    if name in CONTROLS:
        return rows.loc[rows.prior_atr_pct.le(CONTROLS[name])]
    low, high = SHAPES[name]
    keep = rows.prior_atr_pct.le(rows[qfield(high)])
    if low is not None:
        keep &= rows.prior_atr_pct.ge(rows[qfield(low)])
    return rows.loc[keep]


def choose(history):
    if len(history) < MIN_CALIBRATION or history.block_start.nunique() < 3:
        return None
    candidates = []
    for name in SHAPES:
        old = apply(history, name)
        if len(old) < MIN_CALIBRATION or not AUDIT.qualifies(AUDIT.quality(old)):
            continue
        matched = transition.same_count(history, name, filter_rule=apply)
        if matched["passed_same_count"]:
            worst = min(item["net_delta_pct"] for item in matched["omit_each_month"].values())
            candidates.append((worst, matched["net_delta_pct"], len(old), name))
    return max(candidates)[-1] if candidates else None


def select(control, *, evaluating=model.HOLDOUT):
    admitted, receipts = [], {}
    for month, period in control.loc[control.signal_at.ge(evaluating)].groupby("block_start", sort=True):
        previous = AUDIT.recent(control, month).dropna(subset=["net_pct", "q80"])
        details = {}
        for (state, side), group in period.groupby(["market_regime", "verdict"]):
            history = previous.loc[previous.market_regime.eq(state) & previous.verdict.eq(side)]
            rule = choose(history)
            picked = apply(group, rule) if rule else group.iloc[:0]
            admitted.append(picked)
            details[f"{state}/{side}"] = {"prior_mapped_trades": len(history), "rule": rule, "admitted": len(picked)}
        receipts[month.isoformat()] = {"last_prior_exit_kst": previous.complete_at.max().isoformat() if len(previous) else None,
                                      "contexts": details}
    return (model.allocate(pd.concat(admitted)) if admitted else control.iloc[:0]), receipts


def compare(book, rule):
    picked = apply(book, rule)
    return {"actual": costs.robust(picked), "equal_count": transition.same_count(book, rule, filter_rule=apply)}


def annually(rolling, fixed):
    output = {}
    for year, cohort in rolling.groupby(rolling.signal_at.dt.year):
        if year < model.HOLDOUT.year:
            continue
        prior_year = fixed.loc[fixed.signal_at.dt.year.eq(year)]
        label = {}
        for side, group in cohort.groupby("verdict"):
            historical = prior_year.loc[prior_year.verdict.eq(side)]
            label[side] = {"reference": costs.robust(group), "rolling_coverage": int(group.q80.notna().sum()),
                           "frozen_coverage": int(historical.q80.notna().sum()),
                           "absolute_controls": {rule: compare(group, rule) for rule in CONTROLS},
                           "each_month_relative": {rule: compare(group, rule) for rule in SHAPES},
                           "frozen_previous_year_relative": {rule: compare(historical, rule) for rule in SHAPES},
                           "score_order_by_volatility": {name: score_win_order(part, "probability", ("block_start", "market_regime"))
                                                         for name, part in (("above_q80", group.loc[group.prior_atr_pct.gt(group.q80)]),
                                                                            ("at_or_below_q80", apply(group, "up_to_q80")))}}
        output[str(year)] = label
    return output


def external_tape(expanded, calendar):
    frame = pd.DataFrame(expanded["incremental_clocks"]["trades"])
    for field in ("signal_at", "timestamp", "complete_at"):
        frame[field] = pd.to_datetime(frame[field], format="ISO8601")
    legacy, modern = rotation.ARCHIVE.ARCHIVES[2023], rotation.ARCHIVE.ROOT / "history_binance"
    symbols = json.loads((modern / "_symbols.json").read_text(encoding="utf-8-sig"))

    def hourly(ticker):
        return rotation.breakout.reclaim.candles(ticker, legacy / f"{ticker}.pkl", modern / f"binance_{ticker}_1h.csv")

    context = rotation.market_setup(calendar.loc[calendar.index.isin(frame.signal_at)], {name: hourly(name) for name in rotation.LEADERS})
    values = []
    for symbol in sorted(set(frame.contract)):
        ticker = symbols[symbol]["coin"]
        values.append(rotation.setup_features(hourly(ticker), context).assign(contract=symbol))
    atr = pd.concat(values).set_index(["signal_at", "contract"])[["prior_atr_pct"]]
    joined = frame.join(atr, on=["signal_at", "contract"], validate="one_to_one")
    if joined.prior_atr_pct.isna().any():
        raise ValueError("A recorded external position has no exact earlier ATR match")
    return joined.assign(ticker=joined.contract, block_start=joined.signal_at.dt.to_period("M").dt.to_timestamp())


def main(args):
    snapshot = joblib.load(args.study_panel)
    expanded = json.loads(args.expansion_report.read_bytes())
    refs, calendar, _, _ = rotation.breakout.calendar_data(args.proposal_cache, args.expanded_cache)
    if not snapshot["references"] == expanded["references"] == refs:
        raise ValueError("ATR evaluation must retain the same funded quote and signal sources")
    if (expanded["fee_per_side"], expanded["slippage_per_side"], expanded["entry_delay_minutes"], expanded["hold_minutes"]) != (AUDIT.FEE, AUDIT.SLIP, 5, 240):
        raise ValueError("ATR evaluation must retain the original four-hour costs")
    scored, _ = model.forecast(model.panel(snapshot["books"]))
    actions = model.actions(scored[MODE])
    controls = pd.concat([model.allocate(part) for _, part in actions.groupby("verdict")])
    rolling, relative = attach(controls, controls)
    fixed, fixed_limits = attach(controls.loc[controls.signal_at.ge(model.HOLDOUT)], controls, fixed_boundary=model.HOLDOUT)
    chosen, rules = select(rolling)
    held = controls.loc[controls.signal_at.ge(model.HOLDOUT)]
    same_count = {side: transition.same_count(group, "adaptive", filter_rule=lambda book, _: book.loc[book.index.isin(chosen.index)])
                  for side, group in held.groupby("verdict")}
    external = external_tape(expanded, calendar)
    measured, outside = attach(external, controls)
    report = {"references": refs, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5,
              "hold_minutes": 240, "minimum_distribution_trades": MIN_DISTRIBUTION, "shapes": SHAPES,
              "yearly": annually(rolling, fixed), "monthly_distributions": relative, "frozen_previous_year_bounds": fixed_limits,
              "monthly_shape_selection": rules, "adaptive": costs.robust(chosen), "adaptive_equal_count_by_direction": same_count,
              "additional_clocks": {"reference": costs.robust(measured), "distributions": outside,
                                    "rules": {rule: compare(measured, rule) for rule in (*SHAPES, *CONTROLS)}},
              "protocol": ("Use exact funded four-hour entries. Estimate percentile bounds from earlier settled signal ATR "
                           "within the market regime and side, or within the side when a local sample is sparse. Freeze the "
                           "reference distribution before each evaluated month and compare against frozen pre-2026 bounds. "
                           "An adaptive shape may be selected only from prior out-of-time mapped trades, with the same count, "
                           "positive net and 55% wins under month omissions. Keep previously checked expansion positions separate.")}
    write_json(OUT, report)
    print("2026 adaptive", report["adaptive"]["result"]["verified"], flush=True)
    print("Expansion-clock matches", {name: rule["actual"]["result"]["verified"]["n"]
                                      for name, rule in report["additional_clocks"]["rules"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--expansion-report", type=Path, default=expansion.OUT)
    main(parser.parse_args())
