"""Price preselected short nominees below the registered model's calibration floor."""

from hashlib import sha256
import json

import pandas as pd

import score_entry_binance_candle_cross_section_extreme_2026 as extremes
from score_entry_net_policy_audit import kst_now, observed_target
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


def main():
    earlier, later, quotes, leaders, sources, settings = BASE.sources()
    funded_bytes, extreme_bytes = BASE.OUT.read_bytes(), extremes.OUT.read_bytes()
    calibrated, extreme = map(json.loads, (funded_bytes, extreme_bytes))
    sources = {**sources, "funded_calibration_sha256": sha256(funded_bytes).hexdigest(),
               "extreme_2026_sha256": sha256(extreme_bytes).hexdigest()}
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
    previous = {tuple(row[key] for key in REF.KEYS): row for item in (earlier, later, quotes, leaders, calibrated, extreme, saved)
                for row in item.get("new_exact_receipts", [])}
    receipts, coverage, added = cross.depth.price_plans(saved, selected, list(previous.values()), all_choices=True, cache=RECEIPTS)
    report = {**saved, "status": "settled" if coverage["missing_exact"] == 0 else "incomplete_pricing", "funding_coverage": coverage,
              "new_exact_receipts": [*saved.get("new_exact_receipts", []), *added],
              "by_cohort_regime_and_band": {name: report_groups(rows, receipts) for name, rows in selected.items()}}
    write_json(OUT, report)
    print(report["status"], {name: len(rows) for name, rows in selected.items()}, coverage["missing_exact"], flush=True)


if __name__ == "__main__":
    main()
