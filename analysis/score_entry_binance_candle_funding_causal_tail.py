"""Learn high-score entry cutoffs before the trade month rather than matching its count afterward."""
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_paired_dependence as precedent
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


AUDIT, COSTS = precedent.AUDIT, precedent.holdout.costs
OUT = precedent.OUT.with_stem("score_entry_binance_candle_funding_causal_tail")
TEST = pd.Timestamp("2026-01-01")
ABSOLUTE = (.55, .575, .60, .625, .65, .675, .70, .725, .75)
QUANTILES = (.25, .50, .75)
ABSOLUTE_KEYS = tuple(f"fixed_{cut:.3f}" for cut in ABSOLUTE)
QUANTILE_KEYS = tuple(f"prior_quantile_{q:.2f}" for q in QUANTILES)


def supported(rows):
    return rows.signal_at.nunique() >= MIN_CALIBRATION and rows.block_start.nunique() >= 3


def calibrate(earlier):
    return {**dict(zip(ABSOLUTE_KEYS, ABSOLUTE, strict=True)),
            **{key: max(TARGET, float(earlier.probability.quantile(q)))
               for key, q in zip(QUANTILE_KEYS, QUANTILES, strict=True)}}


def quantile_archive(book):
    """Save each threshold using scores known at the start of its corresponding month."""
    frames = []
    for month, offered in book.groupby("block_start", sort=True):
        prior = AUDIT.recent(book, month).loc[lambda data: data.probability.ge(TARGET) & data.net_pct.notna()]
        for side, group in offered.groupby("verdict"):
            pooled = prior.loc[prior.verdict.eq(side)]
            for state, rows in group.groupby("market_regime"):
                local = pooled.loc[pooled.market_regime.eq(state)]
                thresholds = {}
                for scope, history in (("side", pooled), ("regime_side", local)):
                    cut = calibrate(history) if supported(history) else {key: np.nan for key in QUANTILE_KEYS}
                    thresholds.update({f"{scope}/{key}": cut[key] for key in QUANTILE_KEYS})
                frames.append(rows.assign(**thresholds))
    return pd.concat(frames).sort_index()


def compare(screened, before):
    report = COSTS.robust(screened)
    gain = float(screened.net_pct.sum() - before.net_pct.sum())
    months = sorted(set(screened.block_start) | set(before.block_start))
    gains = {month.isoformat(): float(screened.loc[screened.block_start.ne(month), "net_pct"].sum()
                                     - before.loc[before.block_start.ne(month), "net_pct"].sum()) for month in months}
    return {**report, "delta_vs_raw_55_pct": gain, "delta_omitting_each_month_pct": gains,
            "passed_vs_raw_55": report["passed_55_and_profit"] and bool(before.net_pct.notna().all())
            and gain > 0. and min(gains.values(), default=0.) > 0.}


def tested_cut(history, key, scope):
    if key in ABSOLUTE_KEYS:
        return ABSOLUTE[ABSOLUTE_KEYS.index(key)]
    return history[f"{scope}/{key}"]


def learn(history, scope):
    if not supported(history):
        return None
    base = history.loc[history.probability.ge(TARGET)]
    if not supported(base):
        return None
    options = []
    for key in (*ABSOLUTE_KEYS[1:], *QUANTILE_KEYS):
        cutoff = tested_cut(history, key, scope)
        comparable = history.loc[cutoff.notna()] if isinstance(cutoff, pd.Series) else history
        selected = comparable.loc[comparable.probability.ge(tested_cut(comparable, key, scope))]
        if not supported(selected) or not AUDIT.qualifies(AUDIT.quality(selected)):
            continue
        report = compare(selected, comparable.loc[comparable.probability.ge(TARGET)])
        if report["passed_vs_raw_55"]:
            options.append({"family": key, "scope": scope, "prior": report,
                            "prior_earliest_kst": comparable.signal_at.min().isoformat(),
                            "prior_latest_exit_kst": comparable.complete_at.max().isoformat()})
    return max(options, key=lambda rule: (min(rule["prior"]["delta_omitting_each_month_pct"].values()),
                                           rule["prior"]["result"]["booked"]), default=None)


def walk(book, *, freeze):
    admitted, receipts = [], []
    for month, offers in book.loc[book.signal_at.ge(TEST)].groupby("block_start", sort=True):
        boundary = TEST if freeze else month
        earlier = AUDIT.recent(book, boundary).dropna(subset=["net_pct"])
        snapshots = {}
        for side, rows in offers.groupby("verdict"):
            side_history = earlier.loc[earlier.verdict.eq(side)]
            pooled_rule = learn(side_history, "side")
            pooled_history = side_history.loc[side_history.probability.ge(TARGET)]
            for state, group in rows.groupby("market_regime"):
                local = side_history.loc[side_history.market_regime.eq(state)]
                local_history = local.loc[local.probability.ge(TARGET)]
                use_local = supported(local_history)
                rule = learn(local, "regime_side") if use_local else pooled_rule
                threshold = None
                if rule is not None:
                    cutoff_history = local_history if use_local else pooled_history
                    threshold = calibrate(cutoff_history)[rule["family"]]
                picks = group.loc[group.probability.ge(threshold)] if threshold is not None else group.iloc[:0]
                admitted.append(picks)
                snapshots[f"{state}/{side}"] = {"local_raw_55_candidates": len(local_history), "rule": rule,
                                                "prior_scope": "regime_side" if use_local else "side",
                                                "prior_raw_55_candidates": len(local_history if use_local else pooled_history),
                                                "threshold": threshold, "passed_clocks": len(picks)}
        receipts.append({"month_kst": month.isoformat(), "training_boundary_kst": boundary.isoformat(), "contexts": snapshots})
    return pd.concat(admitted), receipts


def sensitivity(rows):
    return {str(cut): AUDIT.quality(rows.loc[rows.probability.ge(cut)]) for cut in ABSOLUTE}


def relative_comparisons(held, base):
    results = {}
    for key in QUANTILE_KEYS:
        threshold = held[f"regime_side/{key}"].fillna(held[f"side/{key}"])
        selected = held.loc[held.probability.ge(threshold)]
        results[key] = compare(selected, base)
    return results


def main(args):
    previous = json.loads(precedent.OUT.read_bytes())
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    if refs != previous["references"]:
        raise ValueError("The causal cutoff must use the same verified proposal and cost archives")
    rated, _ = AUDIT.forecast(ledger, "probability")
    reference = AUDIT.execute(rated.loc[rated.calibrated.ge(TARGET)], "calibrated")
    book = quantile_archive(reference)
    held = book.loc[book.signal_at.ge(TEST)]
    base = held.loc[held.probability.ge(TARGET)]
    expected = previous["results"]["previous_calibrated_55_calendar"]["raw"]["above_55"]["result"]
    if AUDIT.quality(base) != expected:
        raise ValueError("Causal thresholds must reproduce the raw benchmark before comparing cutoffs")
    validation = {"raw_55": COSTS.robust(base)}
    for label, freeze in (("frozen_pre_2026", True), ("monthly_walk_forward", False)):
        selected, decisions = walk(book, freeze=freeze)
        validation[label] = {"out_of_time": compare(selected, base), "decisions": decisions}
    write_json(OUT, {"references": refs, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "certified_four_hour_positions": len(held), "fixed_cut_grid": ABSOLUTE, "quantile_grid": QUANTILES,
                     "descriptive_cut_sensitivity_by_year": {str(year): sensitivity(rows)
                                                              for year, rows in book.groupby(book.signal_at.dt.year)},
                     "predefined_quantile_comparisons_without_past_performance_gate": relative_comparisons(held, base),
                     "previous_matched_count_benchmark": previous["results"]["previous_calibrated_55_calendar"]["pair_calibration"]["above_55"],
                     "results": validation,
                     "protocol": ("Use the established nonoverlapping calibrated-55 candidate calendar. Require raw scores of at least 55%. "
                         "Relative thresholds come from earlier scores only and are tested with the original monthly thresholds. "
                         "Choose a regime/direction rule or use a direction rule when local precedent is sparse. Require earlier 55% realized net wins, "
                         "positive funded cash and improvement versus raw 55% after every one-month omission. Compare a freeze before 2026 "
                         "against monthly refreshes. Neither uses the evaluated month's entry count or payoff outcomes.")})
    print("Causal cutoff clocks", {name: arm["out_of_time"]["result"]["booked"] for name, arm in validation.items() if name != "raw_55"}, flush=True)


if __name__ == "__main__":
    main(AUDIT.argument_parser(__doc__, include_audit_only=False).parse_args())
