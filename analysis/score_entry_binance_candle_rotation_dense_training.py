"""Train on broad archived candidates and evaluate on untouched funded quote windows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_leader_rotation_long as rotation
import score_entry_binance_candle_rotation_frozen_clock_audit as frozen
import score_entry_binance_candle_rotation_probability as model
from score_entry_context import entry_returns
from simulation_review import write_json


AUDIT = model.AUDIT
OUTPUT = model.OUT.with_stem("score_entry_binance_candle_rotation_dense_training")
REFERENCE = "existing_exact_context"
PROXY = "wide_hourly_fit"
REANCHORED = "wide_fit_recalibrated_to_funding"


def proxy_outcomes(pool, exact):
    outcomes = pool.loc[pool.proxy_net_pct.notna()].copy()
    # Recover the hourly close/open ratio from the audited LONG price-cost formula.
    f, s = AUDIT.FEE, AUDIT.SLIP
    ratio = (outcomes.proxy_net_pct.div(100.) + 1. + f) * (1. + s) / ((1. - f) * (1. - s))
    if not ratio.gt(0.).all():
        raise ValueError("An hourly proxy implies an invalid instrument price")
    _, actual_long = entry_returns(pd.Series("LONG", index=ratio.index), 1., ratio)
    _, actual_short = entry_returns(pd.Series("SHORT", index=ratio.index), 1., ratio)
    if not np.allclose(actual_long, outcomes.proxy_net_pct, atol=1e-10, rtol=0.):
        raise ValueError("The dense hourly payoffs must retain the published execution costs")
    priced = outcomes.assign(timestamp=outcomes.signal_at, complete_at=outcomes.signal_at + rotation.HOLD,
                             net_pct=actual_long, short_net_pct=actual_short)
    independent = frozen.separate_from(priced, exact)
    result = model.panel({"hourly": independent})
    return result, {"available_hourly_outcomes": len(priced), "used_independent_outcomes": len(result),
                    "clock_count": int(result.signal_at.nunique()), "excluded_overlapping_hourly_outcomes": len(priced) - len(result),
                    "clock_count_by_year": {str(year): int(rows.signal_at.nunique()) for year, rows in result.groupby(result.signal_at.dt.year)}}


def train_proxy(prior, exact):
    scored, receipts = [], []
    with threadpool_limits(limits=1):
        for month, offered in exact.groupby("block_start", sort=True):
            history = AUDIT.recent(prior, month).loc[lambda earlier: earlier.known & earlier.capacity_known]
            estimates, notes = {}, {}
            targets = {"moved": history, "long_won": history.loc[history.moved]}
            for label, examples in targets.items():
                weights, fit = model.fit(examples, label, context=True)
                estimates[label] = pd.Series(expit(model.design(offered, label, context=True).to_numpy() @ weights),
                                             index=offered.index)
                notes[label] = fit
            scored.append(offered.join(model.combine(estimates["moved"], estimates["long_won"])))
            receipts.append({"month_kst": month.isoformat(), "hourly_fits": notes})
    return pd.concat(scored).sort_index(), receipts


def recalibrate(proxy):
    movement = 1. - proxy.p_neither
    direction = proxy.p_long / movement
    anchored = proxy.drop(columns=list(model.OUTCOMES)).assign(movement_prior=movement.clip(.025, .975),
                                                               direction_prior=direction.clip(.025, .975))
    estimates, receipts = model.forecast(anchored)
    return estimates["calibrated_by_regime"], [
        {"month_kst": row["month_kst"], "funded_fits": row["fits"]["calibrated_by_regime"]} for row in receipts]


def verify_existing(estimated, publication):
    for year, cohort in estimated.groupby(estimated.signal_at.dt.year):
        published = publication["results"]["calibrated_with_price_context"]["annual"][str(year)]
        accuracy = model.reliability(cohort)
        fixed = AUDIT.quality(model.allocate(model.actions(cohort)))
        if (accuracy["settled_actions"] != published["calibration"]["settled_actions"]
                or fixed["booked"] != published["forced_same_clocks"]["booked"]
                or not np.isclose(accuracy["three_class_brier"], published["calibration"]["three_class_brier"], atol=1e-10, rtol=0.)
                or not np.isclose(fixed["verified"]["sum_net_pct"], published["forced_same_clocks"]["verified"]["sum_net_pct"], atol=1e-10, rtol=0.)):
            raise ValueError(f"{year} exact comparator is inconsistent with the historical publication")


def paired_calibration(reference, alternative):
    if not reference[["signal_at", "contract"]].equals(alternative[["signal_at", "contract"]]):
        raise ValueError("Brier comparison requires the identical funded instruments and times")
    known = reference.loc[reference.known]
    if known.empty:
        return {"matched": 0, "reference_minus_candidate_brier": None, "week_resampled_95_interval": None}
    truth = np.column_stack([known.long_won, known.moved & ~known.long_won, ~known.moved])
    before = np.square(known[list(model.OUTCOMES)].to_numpy() - truth).sum(axis=1)
    after = np.square(alternative.loc[known.index, list(model.OUTCOMES)].to_numpy() - truth).sum(axis=1)
    by_clock = pd.Series(before - after, index=known.signal_at).groupby(level=0).mean()
    weeks = by_clock.groupby(by_clock.index.to_period("W-SUN")).agg(["sum", "size"])
    interval = None
    if len(weeks) >= 3:
        draws = np.random.default_rng(154).integers(len(weeks), size=(2048, len(weeks)))
        resampled = weeks["sum"].to_numpy()[draws].sum(axis=1) / weeks["size"].to_numpy()[draws].sum(axis=1)
        interval = np.quantile(resampled, [.025, .975]).tolist()
    return {"matched": len(known), "distinct_clocks": len(by_clock), "weeks": len(weeks),
            "reference_minus_candidate_brier": float(by_clock.mean()), "week_resampled_95_interval": interval}


def main(args):
    source_bytes = args.reference_report.read_bytes()
    source = json.loads(source_bytes)
    snapshot = joblib.load(args.study_panel)
    refs, calendar, _, _ = rotation.breakout.calendar_data(args.proposal_cache, args.expanded_cache)
    if not (refs == source["references"] == snapshot["references"]):
        raise ValueError("The hourly and exact funded books must come from the same archived proposal calendars")
    if (source["entry_delay_minutes"], source["hold_minutes"], source["fee_per_side"], source["slippage_per_side"]) != (5, 240, AUDIT.FEE, AUDIT.SLIP):
        raise ValueError("The exact comparator must retain the previously published cost basis")
    control = model.panel(snapshot["books"])
    before, _ = model.forecast(control)
    comparison = before["calibrated_with_price_context"]
    verify_existing(comparison, source)
    complete, scan = rotation.scan_pool(calendar)
    proxy, independent = proxy_outcomes(complete, control)
    print("Hourly training from", independent["used_independent_outcomes"], "previously unused quotes at",
          independent["clock_count"], "clocks;", int(control.known.sum()), "exact funded test proposals", flush=True)
    dense, training = train_proxy(proxy, control)
    adjusted, funding = recalibrate(dense)
    results = model.evaluate({REFERENCE: comparison, PROXY: dense, REANCHORED: adjusted}, reference_mode=REFERENCE)
    for name, forecasts in ((PROXY, dense), (REANCHORED, adjusted)):
        for year, cohorts in comparison.groupby(comparison.signal_at.dt.year):
            results[name]["annual"][str(year)]["equal_quote_calibration_delta"] = paired_calibration(cohorts, forecasts.loc[cohorts.index])
    write_json(OUTPUT, {"references": refs, "exact_comparison_sha256": sha256(source_bytes).hexdigest(),
                        "entry_delay_minutes": 5, "hold_minutes": 240, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                        "price_training_coverage": {**scan, **independent}, "exact_validation_count": int(control.known.sum()),
                        "monthly_price_fits": training, "monthly_funding_recalibration": funding, "results": results,
                        "protocol": ("Start with the full earlier hourly candidate universe. Exclude every hourly outcome whose "
                                     "holding window intersects an exact validation window. Keep each earlier historical clock "
                                     "at one unit of training weight. Compare price-only estimates with a second model recalibrated "
                                     "on previously settled, out-of-time exact funded predictions. All tested actions use the "
                                     "unchanged minute execution, original notional costs, and actual funding. Decide thresholds "
                                     "by regime and side with earlier labels only and compare results on identical clocks.")})
    print("2026 likelihood and adaptive trade sample",
          {name: (values["annual"]["2026"]["calibration"]["three_class_brier"], values["adaptive_holdout"]["result"]["verified"]["n"])
           for name, values in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, default=model.OUT)
    main(parser.parse_args())
