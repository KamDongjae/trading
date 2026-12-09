"""Diagnose logged signal outcomes and compare volume-preserving entry criteria."""
import argparse
import json
import math
from pathlib import Path

import pandas as pd

from score_entry_signals import BLOCK, EXCHANGES, FEE, HORIZON, QUOTE_TOLERANCE, ROOT, SLIP
from score_entry_signals import read_market, replay_entries, statistics


COVERAGE = 0.80
MIN_TRAIN = 12
FEATURES = ("strength", "score_margin", "expected_move", "atr_pct", "momentum", "reversal")
TIMING_POLICIES = {
    "pause_volatile_5m": {"surge": 5, "crash": 5},
    "pause_down_volatile_7m": {"down": 7, "surge": 7, "crash": 7},
}


def study_signals(market, as_of, delay_by_regime=None):
    events, settled = replay_entries(market, as_of, delay_by_regime)
    # Give even a previously unmatched signal the full window in which to settle.
    events = events[events.timestamp.le(as_of - HORIZON - QUOTE_TOLERANCE - pd.Timedelta(minutes=15))]
    data = events.merge(
        settled[["timestamp", "ticker", "exit_time", "gross_pct", "net_pct"]],
        on=["timestamp", "ticker"], how="left", validate="one_to_one",
    )
    direction = data.verdict.map({"LONG": 1, "SHORT": -1})
    data["strength"] = data.long_score.where(direction.eq(1), data.short_score)
    data["score_margin"] = direction * (data.long_score - data.short_score)
    data["expected_move"] = direction * data.exp4
    data["momentum"] = direction * data.chg_30m_pct
    data["reversal"] = -data.momentum
    return data.sort_values(["timestamp", "ticker"])


def eligible(rows, rule):
    if rule is None:
        return pd.Series(True, index=rows.index)
    feature, cut = rule
    return rows[feature].isna() | rows[feature].ge(cut)


def volume_guard(desired):
    keep = []
    omitted = 0
    for seen, accept in enumerate(desired, start=1):
        budget = seen // 5
        reject = not accept and omitted < budget
        keep.append(not reject)
        omitted += reject
    return pd.Series(keep, index=desired.index)


def learn_rule(training):
    if len(training) < MIN_TRAIN:
        return None
    baseline = training.net_pct
    best = (False, 0.0, 0.0)
    selected = None
    for feature in FEATURES:
        if training[feature].notna().sum() < MIN_TRAIN:
            continue
        for cut in training[feature].quantile([0.10, 0.20]).dropna().unique():
            rule = (feature, float(cut))
            accepted = eligible(training, rule)
            kept = training.loc[accepted, "net_pct"]
            if accepted.mean() < COVERAGE or len(kept) < MIN_TRAIN:
                continue
            win_gain = kept.gt(0).mean() - baseline.gt(0).mean()
            net_gain = (kept.sum() - baseline.sum()) / len(baseline)
            if win_gain <= 0 or net_gain <= 0:
                continue
            priority = (kept.gt(0).mean() >= 0.55 and kept.mean() > 0, win_gain, net_gain)
            if priority > best:
                best, selected = priority, rule
    return selected


def breakdown(rows):
    measured = rows[rows.net_pct.notna()]
    return {
        **statistics(rows),
        "gross_direction_losses": int(measured.gross_pct.le(0).sum()),
        "gross_wins_lost_to_cost": int((measured.gross_pct.gt(0) & measured.net_pct.le(0)).sum()),
        "missing_fill": int(rows.fill_time.isna().sum()),
        "missing_4h_exit": int((rows.fill_time.notna() & rows.exit_time.isna()).sum()),
    }


def filter_only_ceiling(rows):
    minimum = math.ceil(COVERAGE * rows.net_pct.notna().sum())
    if not minimum:
        return None
    return 100 * min(1, rows.net_pct.gt(0).sum() / minimum)


def details(rows):
    return [{key: (str(value) if isinstance(value, pd.Timestamp) else value)
             for key, value in row.items() if pd.notna(value)}
            for row in rows[["timestamp", "ticker", "verdict", "market_regime", "strength",
                             "gross_pct", "net_pct"]].to_dict("records")]


def validate(data, start, as_of):
    blocks = []
    samples = {name: [] for name in ("baseline", "fixed", "regime")}
    delay = HORIZON + QUOTE_TOLERANCE + pd.Timedelta(minutes=15)
    for begin in pd.date_range(start, as_of - BLOCK - delay, freq=BLOCK):
        sample = data[data.timestamp.between(begin, begin + BLOCK, inclusive="left")]
        if sample.empty:
            continue
        training = data[data.exit_time.lt(begin) & data.net_pct.notna()]
        fixed_rule = learn_rule(training)
        learned = {state: learn_rule(rows) for state, rows in training.groupby("market_regime") if state != "unknown"}
        changed_rules = {state: rule for state, rule in learned.items() if rule is not None}
        fixed = eligible(sample, fixed_rule)
        dynamic = fixed.copy()
        for state, rule in changed_rules.items():
            subset = sample[sample.market_regime.eq(state)]
            dynamic.loc[subset.index] = eligible(subset, rule)
        selections = {"baseline": sample, "fixed": sample.loc[volume_guard(fixed)],
                      "regime": sample.loc[volume_guard(dynamic)]}
        blocks.append({
            "start_kst": str(begin), "end_kst": str(begin + BLOCK), "training_matched": len(training),
            "fixed_rule": fixed_rule, "regime_rules": changed_rules,
            "trade_selection_changes": len(selections["fixed"].index.symmetric_difference(selections["regime"].index)),
            **{name: breakdown(rows) for name, rows in selections.items()},
            "filter_only_ceiling_pct": filter_only_ceiling(sample),
            "regime_by_market": {name: breakdown(rows) for name, rows in selections["regime"].groupby("market_regime")},
        })
        for name, rows in selections.items():
            samples[name].append(rows)
    pooled = {name: pd.concat(rows) if rows else data.iloc[:0] for name, rows in samples.items()}
    totals = {name: breakdown(rows) for name, rows in pooled.items()}
    for name, summary in totals.items():
        summary["coverage_pct"] = (100 * len(pooled[name]) / len(pooled["baseline"])
                                   if len(pooled["baseline"]) else None)
    audit = pooled["baseline"]
    return {
        "totals": totals, "blocks": blocks,
        "baseline_by_regime": {name: breakdown(rows) for name, rows in audit.groupby("market_regime")},
        "baseline_by_side": {name: breakdown(rows) for name, rows in audit.groupby("verdict")},
        "last_block_entries": details(audit[audit.timestamp.ge(pd.Timestamp(blocks[-1]["start_kst"]))]) if blocks else [],
        "filter_only_ceiling_pct": filter_only_ceiling(audit),
    }


def test_timing(market, baseline, audit, as_of):
    if not audit["blocks"]:
        return {}
    start = pd.Timestamp(audit["blocks"][0]["start_kst"])
    end = pd.Timestamp(audit["blocks"][-1]["end_kst"])
    reference = baseline[baseline.timestamp.between(start, end, inclusive="left")]
    result = {}
    for name, delays in TIMING_POLICIES.items():
        proposed = study_signals(market, as_of, delays)
        proposed = proposed[proposed.timestamp.between(start, end, inclusive="left")]
        matched = reference[["timestamp", "ticker", "net_pct", "fill_time"]].merge(
            proposed[["timestamp", "ticker", "net_pct", "fill_time"]],
            on=["timestamp", "ticker"], how="inner", suffixes=("_baseline", "_candidate"),
            validate="one_to_one",
        ).dropna(subset=["net_pct_baseline", "net_pct_candidate"])
        changed = matched[matched.fill_time_baseline.ne(matched.fill_time_candidate)]
        latest = pd.Timestamp(audit["blocks"][-1]["start_kst"])
        result[name] = {
            "delay_by_regime_minutes": delays, "total": breakdown(proposed),
            "last_block": breakdown(proposed[proposed.timestamp.ge(latest)]),
            "matched_coverage_pct": (100 * proposed.net_pct.notna().sum() / reference.net_pct.notna().sum()
                                     if reference.net_pct.notna().any() else None),
            "same_signals_different_fill": len(changed),
            "paired_net_win_pct": {key: (float(100 * changed[f"net_pct_{key}"].gt(0).mean())
                                         if len(changed) else None) for key in ("baseline", "candidate")},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=pd.Timestamp, default=pd.Timestamp("2026-11-27"))
    parser.add_argument("--as-of", type=pd.Timestamp, required=True)
    parser.add_argument("--exchange", choices=EXCHANGES)
    parser.add_argument("--output", type=Path, default=ROOT / "results/score_entry_regime_audit.json")
    args = parser.parse_args()
    report = {"minimum_coverage": COVERAGE, "target_net_win_rate": 0.55,
              "fee_per_side": FEE, "slippage_per_side": SLIP, "exchanges": {}}
    for exchange in (args.exchange,) if args.exchange else EXCHANGES:
        market = read_market(exchange, args.as_of)
        signals = study_signals(market, args.as_of)
        result = validate(signals, args.start, args.as_of)
        result["timing"] = test_timing(market, signals, result, args.as_of)
        report["exchanges"][exchange] = result
        print(exchange, result["totals"], flush=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
