"""Price preselected short nominees below the registered model's calibration floor."""

import argparse
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_extreme_2026 as extremes
from score_entry_net_policy_audit import STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


BASE, cross, REF, STUDY = extremes.BASE, extremes.cross, extremes.REF, extremes.STUDY
OUT = cross.OUT.with_stem("score_entry_binance_candle_cross_section_lower_score")
RECEIPTS = OUT.parent / ".cache/binance_cross_section_lower_score_receipts.json"
BANDS = (.45, .475, .50, BASE.FLOOR)
MAX_PER_MONTH_REGIME_BAND = 2


def sample(nominees):
    shortlisted = nominees.loc[nominees.verdict.eq("SHORT") & nominees.probability.ge(BANDS[0]) & nominees.probability.lt(BANDS[-1])].copy()
    shortlisted["score_band"] = pd.cut(shortlisted.probability, BANDS, right=False, labels=False)
    ranks = [sha256(f"{r.signal_at.isoformat()}/{r.contract}".encode()).hexdigest() for r in shortlisted.itertuples()]
    selected = (shortlisted.assign(selection_order=ranks).sort_values("selection_order")
                .groupby(["block_start", "market_regime", "score_band"], sort=True).head(MAX_PER_MONTH_REGIME_BAND))
    selected = selected.sort_values("timestamp")
    if selected.duplicated(REF.KEYS).any() or selected.timestamp.shift(-1).lt(selected.complete_at).any():
        raise ValueError("The reserved short hold windows must be unique and non-overlapping within each cohort")
    return selected


def report_groups(selected, receipts):
    priced = selected.merge(receipts, on=REF.KEYS, how="left", validate="one_to_one")
    summary = {}
    for (regime, band), rows in priced.groupby(["market_regime", "score_band"], sort=True):
        paid = rows.loc[rows.short_net_pct.notna() & rows.price_sign.notna()]
        summary.setdefault(regime, {})[f"{BANDS[band]:.3f}-{BANDS[band + 1]:.3f}"] = {"reserved": len(rows),
            "exact_short_funded": observed_target(paid.short_net_pct), "actual_downward_moves": int(paid.price_sign.lt(0).sum())}
    return summary


def archived_inputs():
    earlier, later, quotes, leaders, sources, settings = BASE.sources()
    funded_bytes, extreme_bytes = BASE.OUT.read_bytes(), extremes.OUT.read_bytes()
    calibrated, extreme = map(json.loads, (funded_bytes, extreme_bytes))
    sources = {**sources, "funded_calibration_sha256": sha256(funded_bytes).hexdigest(),
               "extreme_2026_sha256": sha256(extreme_bytes).hexdigest()}
    if (calibrated["status"] != "historical_validation" or extreme["status"] != "settled"
            or extreme["sources"] != {key: value for key, value in sources.items() if key != "extreme_2026_sha256"}):
        raise ValueError("Use the original verified higher-score and extreme-market cohorts")
    return earlier, later, quotes, leaders, calibrated, extreme, sources, settings


def distinct_receipts(*reports):
    return list({tuple(row[key] for key in REF.KEYS): row for item in reports for row in item.get("new_exact_receipts", [])}.values())


def collect():
    earlier, later, quotes, leaders, calibrated, extreme, sources, settings = archived_inputs()
    historic = BASE.history.check_plan(earlier)["SHORT"]
    regular = REF.PARSE(pd.DataFrame(later["plan"]["SHORT"]["wide"]))
    regular = regular.loc[regular.cohort.eq(REF.SEPARATE)]
    supplemental = REF.PARSE(pd.DataFrame(extreme["plan"][extremes.METHODS[0]]))
    selected = {name: sample(rows) for name, rows in (("2025_calibration", historic), ("2026_reserved", regular),
                                                       ("2026_extremes", supplemental))}
    calendar = pd.concat(selected.values(), ignore_index=True).sort_values("timestamp")
    if calendar.timestamp.shift(-1).lt(calendar.complete_at).any():
        raise ValueError("The reserved cohorts must exclude each other's four-hour holds")
    if not (selected["2025_calibration"].complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all():
        raise ValueError("Every 2025 calibration position must mature before 2026")
    fields = [*cross.FIELDS, "score_band"]
    tape = {name: cross.RECORD(rows, fields) for name, rows in selected.items()}
    seal = STUDY.proof_hash(tape)
    saved = json.loads(OUT.read_bytes()) if OUT.is_file() else {}
    if saved:
        if saved["sources"] != sources or saved["seal_sha256"] != seal or STUDY.proof_hash(saved["plan"]) != seal:
            raise ValueError("Keep the originally reserved monthly, regime and score-band samples before pricing")
        if saved["status"] == "settled":
            return
    else:
        saved = {**settings, "sources": sources, "seal_sha256": seal, "plan": tape, "status": "sealed_before_pricing",
                 "observed_at_kst": kst_now().isoformat(), "scope": "Rank candidates by a deterministic contract and clock hash before reading "
                 "outcomes. Take at most two per month, regime and raw score band in each calendar. This sample studies whether earlier "
                 "funded calibration can be widened using an independent fixed candidate inventory."}
        write_json(OUT, saved)
    previous = distinct_receipts(earlier, later, quotes, leaders, calibrated, extreme, saved)
    receipts, coverage, added = cross.depth.price_plans(saved, selected, previous, all_choices=True, cache=RECEIPTS)
    report = {**saved, "status": "settled" if coverage["missing_exact"] == 0 else "incomplete_pricing", "funding_coverage": coverage,
              "new_exact_receipts": [*saved.get("new_exact_receipts", []), *added],
              "by_cohort_regime_and_band": {name: report_groups(rows, receipts) for name, rows in selected.items()}}
    write_json(OUT, report)
    print(report["status"], {name: len(rows) for name, rows in selected.items()}, coverage["missing_exact"], flush=True)


def earlier_and_held_lower(report):
    *archives, sources, _ = archived_inputs()
    if report["sources"] != sources or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]:
        raise ValueError("Use the original reservation and its verified archived sources")
    recovered = cross.depth.leaders.receipt_rows(distinct_receipts(*archives, report))
    selected = pd.concat({name: REF.PARSE(pd.DataFrame(rows)) for name, rows in report["plan"].items()}, names=["study_cohort"])
    selected = selected.reset_index(level="study_cohort").reset_index(drop=True)
    paid = selected.merge(recovered, on=REF.KEYS, how="left", validate="one_to_one")
    funded = paid.loc[paid.short_net_pct.notna() & paid.price_sign.notna()]
    if int(len(paid) - len(funded)) != report["funding_coverage"]["missing_exact"]:
        raise ValueError("Reconcile every reserved candidate before comparing scores")
    if funded.empty:
        raise ValueError("No lower-score four-hour receipts have settled")
    features = STUDY.FRESH.score_features(funded, funded.iloc[:0][REF.CLOCK], since=cross.VALIDATION)
    checked = funded.merge(features[[*REF.KEYS, *BASE.TECHNICAL]], on=REF.KEYS, how="left", validate="one_to_one")
    if checked[list(BASE.TECHNICAL)].isna().any(axis=None):
        raise ValueError("Each lower-score candidate requires all earlier closed-candle inputs")
    financial = checked.assign(initial_score=checked.probability, net_pct=checked.short_net_pct, direction_hit=checked.price_sign.lt(0.),
                               original_direction=checked.price_down_probability,
                               original_hurdle=checked.probability.div(checked.price_down_probability))
    expected = financial.study_cohort.eq("2025_calibration")
    prior, later = financial.loc[expected], financial.loc[~expected]
    if (not extremes.monthly.position_boundary(prior, REF.START).all() or not later.signal_at.ge(REF.START).all()
            or not financial.probability.le(financial.original_direction + 1.e-10).all()):
        raise ValueError("Earlier settled calibration receipts must be separate from the later evaluation")
    return prior, later


def calibration_comparison(fixed, broadened):
    fixed_signals = fixed.loc[fixed.probability.ge(TARGET)]
    revised_signals = broadened.loc[broadened.probability.ge(TARGET)]
    comparison = {"fixed_55": BASE.performance(fixed_signals), "wider_55": BASE.performance(revised_signals),
                  "earlier_unsupported_55": BASE.performance(revised_signals.loc[revised_signals.initial_score.lt(BASE.FLOOR)])}
    # Match the original admission count per month and regime and compare ranks using only pre-entry scores.
    same_count = BASE.take_budget(broadened, fixed_signals, "probability")
    comparison["same_count_as_fixed_55"] = {"fixed": comparison["fixed_55"], "wider": BASE.performance(same_count),
                                           "omit_each_month": extremes.monthly.paired_month_omissions(same_count, fixed_signals)}
    return comparison


def recalibrate():
    report = json.loads(OUT.read_bytes())
    lower_prior, lower_held = earlier_and_held_lower(report)
    prior, held, _, _, _ = extremes.funded_books()
    method = BASE.METHODS[1]
    fixed_train = prior
    wider_train = pd.concat([prior, lower_prior], ignore_index=True)
    fixed = BASE.forecast(fixed_train, held.loc[held.verdict.eq("SHORT")], method)
    combined = pd.concat([held.loc[held.verdict.eq("SHORT")], lower_held], ignore_index=True)
    if wider_train.duplicated(REF.KEYS).any() or combined.duplicated(REF.KEYS).any() or not combined.signal_at.is_unique:
        raise ValueError("The lower and higher score samples must provide one distinct short per signal")
    widened = BASE.forecast(wider_train, combined, method)
    results = {}
    for cohort, rows in widened.groupby("cohort", sort=True):
        fixed_cohort = fixed.loc[fixed.cohort.eq(cohort)]
        results[cohort] = {"all": calibration_comparison(fixed_cohort, rows), **{state: calibration_comparison(
            fixed_cohort.loc[fixed_cohort.market_regime.eq(state)], rows.loc[rows.market_regime.eq(state)]) for state in STATES}}
    diagnostics = {"validated_at_kst": kst_now().isoformat(), "lower_2025_funded": len(lower_prior), "lower_2026_funded": len(lower_held),
                   "all_reserved_receipts_complete": report["funding_coverage"]["missing_exact"] == 0, "independent": results}
    write_json(OUT, {**report, "calibration_diagnostic": diagnostics})
    print(json.dumps({cohort: {field: states["all"][field]["funded"] for field in ("fixed_55", "wider_55", "earlier_unsupported_55")}
                      for cohort, states in results.items()}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recalibrate", action="store_true", help="Compare the pooled scoring fit on settled lower and higher nominees")
    if parser.parse_args().recalibrate:
        with threadpool_limits(limits=2):
            recalibrate()
    else:
        collect()


if __name__ == "__main__":
    main()
