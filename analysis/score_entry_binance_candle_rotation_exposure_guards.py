"""Validate pre-entry contract age and volatility guards on funded Binance positions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_leader_rotation_long as rotation
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_probability as model
import score_entry_binance_candle_rotation_candidate_pool as expansion
import score_entry_binance_candle_funding_market_transition as transition
from score_entry_net_policy_audit import MIN_CALIBRATION, score_win_order
from simulation_review import write_json


AUDIT = model.AUDIT
OUTPUT = model.OUT.with_stem("score_entry_binance_candle_rotation_exposure_guards")
FORECAST = "calibrated_with_price_context"
GATES = {"listed_180_days": (180., None, None), "listed_365_days": (365., None, None),
         "atr_at_most_3_pct": (None, 3., None), "atr_at_most_4_pct": (None, 4., None),
         "turnover_at_most_twice_normal": (None, None, 2.),
         "listed_365_days_and_atr_3": (365., 3., None), "atr_3_and_turnover_2": (None, 3., 2.)}
FEATURES = ("prior_atr_pct", "notional_multiple")


def ages(rows, instruments):
    onset = {symbol: record.get("onboard") for symbol, record in instruments.items()}
    starts = pd.to_datetime(rows.contract.map(onset), unit="ms", errors="coerce") + pd.Timedelta(hours=9)
    days = (rows.signal_at - starts) / pd.Timedelta(days=1)
    return rows.assign(listing_age_days=days.where(starts.ge(pd.Timestamp("2017-01-01")) & days.ge(0.)))


def apply(rows, name):
    age, atr, volume = GATES[name]
    mask = pd.Series(True, index=rows.index)
    if age is not None:
        mask &= rows.listing_age_days.ge(age)
    if atr is not None:
        mask &= rows.prior_atr_pct.le(atr)
    if volume is not None:
        mask &= rows.notional_multiple.le(volume)
    return rows.loc[mask]


def learn(history):
    if len(history) < MIN_CALIBRATION or history.block_start.nunique() < 3:
        return None
    supported = []
    for rule in GATES:
        chosen = apply(history, rule)
        if len(chosen) < MIN_CALIBRATION or chosen.block_start.nunique() < 3 or not AUDIT.qualifies(AUDIT.quality(chosen)):
            continue
        comparison = transition.same_count(history, rule, filter_rule=apply)
        if comparison["passed_same_count"]:
            worst = min(x["net_delta_pct"] for x in comparison["omit_each_month"].values())
            supported.append((worst, comparison["net_delta_pct"], len(chosen), rule))
    return max(supported)[-1] if supported else None


def adaptive(tape):
    holdout = tape.loc[tape.signal_at.ge(model.HOLDOUT)]
    picked, receipts = [], []
    for month, rows in holdout.groupby("block_start", sort=True):
        prior = AUDIT.recent(tape, month).dropna(subset=["net_pct"])
        receipt = {}
        for (state, side), batch in rows.groupby(["market_regime", "verdict"]):
            historical = prior.loc[prior.market_regime.eq(state) & prior.verdict.eq(side)]
            rule = learn(historical)
            selected = apply(batch, rule) if rule else batch.iloc[:0]
            picked.append(selected)
            receipt[f"{state}/{side}"] = {"prior_slots": len(historical), "rule": rule, "admitted": len(selected)}
        receipts.append({"month_kst": month.isoformat(), "last_prior_exit_kst": prior.complete_at.max().isoformat() if len(prior) else None,
                         "decisions": receipt})
    return (model.allocate(pd.concat(picked)) if picked else holdout.iloc[:0]), receipts


def split_outcomes(rows):
    fields = ("listing_age_days", *FEATURES)
    segments = {}
    for name, mask in (("winner", rows.net_pct.gt(0.)), ("other", rows.net_pct.le(0.)), ("loss_at_least_8_pct", rows.net_pct.le(-8.))):
        group = rows.loc[mask]
        segments[name] = {"positions": len(group), **{key: float(group[key].median()) if group[key].notna().any() else None
                                                   for key in fields}}
    return segments


def diagnostics(book):
    return {"reference": costs.robust(book), "entry_features": split_outcomes(book),
            "candidate_rules": {name: {"result": costs.robust(apply(book, name)),
                                        "same_count": transition.same_count(book, name, filter_rule=apply)}
                                for name in GATES}}


def inspect_expansion(report, quote_pool, instruments, receipts):
    result = {}
    prior_rules = {pd.Timestamp(row["month_kst"]): row["decisions"] for row in receipts}
    for label in ("original_fixed_clocks", "same_clocks", "incremental_clocks"):
        rows = pd.DataFrame(report[label]["trades"])
        for field in ("signal_at", "timestamp", "complete_at"):
            rows[field] = pd.to_datetime(rows[field], format="ISO8601")
        rows = rows.assign(block_start=rows.signal_at.dt.to_period("M").dt.to_timestamp(), ticker=rows.contract)
        tape = rows.join(quote_pool.set_index(["signal_at", "contract"])[list(FEATURES)], on=["signal_at", "contract"], validate="one_to_one")
        if tape[list(FEATURES)].isna().any(axis=None):
            raise ValueError("Missing pre-entry characteristics for a previously funded expansion trade")
        tape = ages(tape, instruments)
        keep = []
        for (month, state, side), group in tape.groupby(["block_start", "market_regime", "verdict"]):
            rule = prior_rules.get(month, {}).get(f"{state}/{side}", {}).get("rule")
            if rule:
                keep.append(apply(group, rule))
        selected = pd.concat(keep) if keep else tape.iloc[:0]
        result[label] = {**diagnostics(tape), "held_out_adaptive": costs.robust(selected)}
    return result


def main(args):
    frozen_bytes = args.expansion_report.read_bytes()
    expanded = json.loads(frozen_bytes)
    if (expanded["entry_delay_minutes"], expanded["hold_minutes"], expanded["fee_per_side"], expanded["slippage_per_side"]) != (5, 240, AUDIT.FEE, AUDIT.SLIP):
        raise ValueError("Expansion and guards must share execution costs and timing")
    stored = joblib.load(args.study_panel)
    references, calendar, _, _ = rotation.breakout.calendar_data(args.proposal_cache, args.expanded_cache)
    if not stored["references"] == references == expanded["references"]:
        raise ValueError("Earlier scores and later expansion receipts must use the same verified inputs")
    instruments = json.loads((rotation.ARCHIVE.ROOT / "history_binance" / "_symbols.json").read_text(encoding="utf-8-sig"))
    computed, fits = model.forecast(model.panel(stored["books"]))
    actions = model.actions(computed[FORECAST])
    controls = pd.concat([model.allocate(group) for _, group in ages(actions, instruments).groupby("verdict")]).sort_index()
    accepted, receipts = adaptive(controls)
    annual = {}
    for year, rows in controls.groupby(controls.signal_at.dt.year):
        annual[str(year)] = {side: diagnostics(part) for side, part in rows.groupby("verdict")}
    clocks = {pd.Timestamp(trade["signal_at"]) for label in ("original_fixed_clocks", "same_clocks", "incremental_clocks")
              for trade in expanded[label]["trades"]}
    raw, _ = rotation.scan_pool(calendar.loc[calendar.index.isin(clocks)])
    widening = inspect_expansion(expanded, raw, instruments, receipts)
    result = {"references": references, "source_expansion_sha256": sha256(frozen_bytes).hexdigest(),
              "entry_delay_minutes": 5, "hold_minutes": 240, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
              "guard_settings": GATES, "forecast_fits": fits, "annual_by_side": annual,
              "regime_guard_selection": receipts, "adaptive_holdout": costs.robust(accepted),
              "adaptive_holdout_score_order": score_win_order(accepted, "probability", ("block_start", "market_regime", "verdict")),
              "frozen_expansion_trade_diagnostics": widening,
              "protocol": ("Require settled historical results to select guards, separately by market regime and direction. Use "
                           "the original score to choose the same count for each monthly regime and side. Leave each month out "
                           "for the profit and 55 percent qualification. Evaluate the later expansion separately as fixed "
                           "diagnostics. Contract age uses the recorded USD-M listing time, ATR stops before the signal bar, "
                           "and hourly turnover describes the fully closed signal bar relative to its earlier median.")}
    write_json(OUTPUT, result)
    print("Causal adaptive", result["adaptive_holdout"]["result"]["verified"], flush=True)
    print("Incremental expansion pending gates", {key: values["result"]["result"]["verified"]["n"]
                                                   for key, values in widening["incremental_clocks"]["candidate_rules"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--expansion-report", type=Path, default=expansion.OUT)
    main(parser.parse_args())
