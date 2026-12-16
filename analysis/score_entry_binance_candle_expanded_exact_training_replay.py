"""Reserve lower-score 2025 nominees for exact pricing before refitting the same 2026 tests."""

from functools import partial
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_break_even_curve_replay as curve
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


ARCHIVE, REF, STUDY, CROSS, SEVERITY = curve.ARCHIVE, curve.REF, curve.STUDY, curve.CROSS, curve.severity
OUT = SEVERITY.OUT.with_stem("score_entry_binance_candle_expanded_exact_training_replay")
RECEIPTS = OUT.parent / ".cache/binance_expanded_exact_training_receipts.json"
ANNUAL = ARCHIVE.rank.BASE.history
BANDS = (.35, .425, .50, TARGET)
PER_CELL = 2
ALTERNATIVES = ("larger_direction_fit", "larger_break_even_fit")


def reserve(expanded, annual):
    offers = pd.concat(ANNUAL.check_plan(annual).values(), ignore_index=True)
    ready = offers.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    eligible = offers.loc[offers.probability.ge(BANDS[0]) & offers.probability.lt(BANDS[-1]) & ready.lt(REF.START)].copy()
    blocked = expanded.loc[expanded.signal_at.lt(REF.START), REF.WINDOW].drop_duplicates().sort_values("timestamp")
    available = REF.TOP.balanced.without_overlap(eligible, blocked).copy()
    available["score_band"] = pd.cut(available.probability, BANDS, right=False, labels=False)
    available["priority"] = [sha256(f"expanded-exact-2025/{row.signal_at.isoformat()}/{row.contract}".encode()).hexdigest()
                             for row in available.itertuples()]
    chosen = (available.sort_values("priority").groupby(["block_start", "market_regime", "verdict", "score_band"], sort=True)
              .head(PER_CELL).sort_values(REF.KEYS))
    windows = pd.concat([blocked, chosen[REF.WINDOW]]).drop_duplicates().sort_values("timestamp")
    if (chosen.empty or chosen.duplicated(REF.KEYS).any() or len(REF.TOP.balanced.without_overlap(chosen, blocked)) != len(chosen)
            or windows.timestamp.shift(-1).lt(windows.complete_at).any()):
        raise ValueError("Additional exact training requires new independent four-hour 2025 windows")
    fields = [*CROSS.FIELDS, "score_band"]
    return {"positions": CROSS.RECORD(chosen, fields), "raw_score_bands": list(BANDS), "max_per_month_market_side_band": PER_CELL,
            "available_unreserved_positions": len(available)}


def receive(report, positions):
    rank = ARCHIVE.rank
    ancestors = rank.source_reports()[0]
    other_reports = (rank.OUT, ARCHIVE.extension.OUT, rank.nomination.receipts.OUT, ANNUAL.OUT)
    archived = rank.nomination.receipts.distinct_receipts(*ancestors, *(json.loads(path.read_bytes()) for path in other_reports), report)
    if report["status"] == "historical_validation":
        return CROSS.depth.leaders.receipt_rows(archived), report
    exact, coverage, new = CROSS.depth.price_plans(report, {"earlier": positions}, archived, all_choices=True, cache=RECEIPTS)
    reported = {**report, "status": "priced" if not coverage["missing_exact"] else "incomplete_pricing",
                "funding_coverage": coverage, "new_exact_receipts": [*report.get("new_exact_receipts", []), *new]}
    write_json(OUT, reported)
    return exact, reported


def add_training(expanded, selected, quotes, terms):
    history = ARCHIVE.rank.nomination.settle_choices(selected, quotes)
    paid = history.dropna(subset=["price_sign", "long_net_pct", "short_net_pct", "long_funding_pct"])
    measured = STUDY.FRESH.score_features(paid, paid.iloc[:0][REF.CLOCK], since=CROSS.VALIDATION)
    fields = list(ARCHIVE.rank.BASE.TECHNICAL)
    features = paid.merge(measured[[*REF.KEYS, *fields]], on=REF.KEYS, how="left", validate="one_to_one")
    usable = features.loc[np.isfinite(features[fields]).all(axis=1)]
    if usable.empty or not (usable.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all():
        raise ValueError("Additional training samples require earlier, exact traded prices and closed forecast inputs")
    known = SEVERITY.label_moves(usable, terms)
    combined = pd.concat([expanded.assign(added_low_score=False), known.assign(added_low_score=True)], ignore_index=True)
    if combined.duplicated(REF.KEYS).any():
        raise ValueError("A training position cannot supply its paid label twice")
    info = {"selected": len(selected), "exact": len(paid), "closed_inputs": len(usable),
            "by_regime_and_side": {f"{state}/{side}": len(group) for (state, side), group in usable.groupby(["market_regime", "verdict"])}}
    return combined, info


def score(earlier, expanded, offered, forecast):
    control = forecast(earlier, offered)
    trial = forecast(expanded, offered)
    return control[curve.paired.CONTROL], {ALTERNATIVES[0]: trial[curve.paired.CONTROL], ALTERNATIVES[1]: trial[curve.CURVES[-1]],
                                          "original_break_even_fit": control[curve.CURVES[-1]]}


def training_replay(rows, forecast):
    ready = rows.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    historical = rows.loc[rows.signal_at.lt(REF.START)]
    parts, evidence = [], []
    for month, offered in historical.groupby("block_start", sort=True):
        earlier = rows.loc[ready.lt(month)]
        original = earlier.loc[~earlier.added_low_score]
        if min(original.price_sign.gt(0.).sum(), original.price_sign.lt(0.).sum()) < MIN_CALIBRATION:
            continue
        parts.append(score(original, earlier, offered.assign(cohort="earlier_2025"), forecast))
        evidence.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": ready.loc[earlier.index].max().isoformat(),
                         "original_fit": len(original), "expanded_fit": len(earlier), "scored": len(offered)})
    return parts, evidence


def run():
    original, terms, hashes = SEVERITY.source_rows()
    existing, earlier = curve.paired.supplement(original, terms)
    prior_bytes = curve.OUT.read_bytes()
    prior = json.loads(prior_bytes)
    if (prior["evidence_sha256"] != STUDY.proof_hash(prior["evidence"]) or any(prior[key] != value for key, value in terms.items())
            or prior["evidence"]["frozen_2025_validation"]["proof"]["sources"] != earlier["sources"]):
        raise ValueError("Use the verified original break-even comparison and execution settings")
    sources = {**hashes, **earlier["sources"], "break_even_curve_sha256": sha256(prior_bytes).hexdigest()}
    live = json.loads(OUT.read_bytes()) if OUT.is_file() else None
    if live is None:
        annual = json.loads(ANNUAL.OUT.read_bytes())
        tape = reserve(existing, annual)
        live = {**terms, "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": sources,
                "plan": tape, "seal_sha256": STUDY.proof_hash(tape)}
        write_json(OUT, live)
    if live["sources"] != sources or STUDY.proof_hash(live["plan"]) != live["seal_sha256"]:
        raise ValueError("Keep the reserved 2025 selections and original validation calendar on each retry")
    selected = REF.PARSE(pd.DataFrame(live["plan"]["positions"]))
    exact, live = receive(live, selected)
    combined, measured = add_training(existing, selected, exact, terms)
    print("Earlier lower-score training", measured, flush=True)
    rated, funding = curve.carry.funding_estimates(combined, curve.carry.archive.CACHE)
    rated = curve.price_labels(rated, terms)
    ready = rated.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    year = rated.loc[ready.lt(REF.START)]
    held = rated.loc[rated.signal_at.ge(REF.START)].sort_index()
    earlier_fit = year.loc[~year.added_low_score]
    if len(earlier_fit) != prior["evidence"]["frozen_2025_validation"]["fit_count"] or len(held) != len(original.loc[original.signal_at.ge(REF.START)]):
        raise ValueError("Expansion must preserve the existing earlier and later cohorts")
    forecast = partial(curve.forecast, terms=terms)
    with threadpool_limits(limits=2):
        fixed, trials = score(earlier_fit, year, held, forecast)
        past, chronology = training_replay(rated, forecast)
    archived = prior["evidence"]["frozen_2025_validation"]["comparisons"][curve.CURVES[-1]]["direction_same_contract"]["fixed"]
    if any(not np.isclose(value, archived[key], rtol=0., atol=1.e-10) for key, value in SEVERITY.directions(fixed).items()):
        raise ValueError("The unchanged frozen model must reproduce its published 2026 comparison")
    baseline = pd.concat([*(arm for arm, _ in past), fixed.assign(cohort="held_2026")])
    frames = {name: SEVERITY.admission_frames(baseline, pd.concat([*(arms[name] for _, arms in past), trial.assign(cohort="held_2026")]))
              for name, trial in trials.items()}
    proof = {"training": chronology, "frozen_at_kst": REF.START.isoformat(), "latest_prior_settlement_kst": ready.loc[year.index].max().isoformat(),
             "original_fit": len(earlier_fit), "expanded_fit": len(year), "measured": measured,
             "funding_schedule_coverage": funding, "comparisons": {name: curve.paired.compare(fixed, scored) for name, scored in trials.items()},
             "vs_unblended_cost_curve": {ALTERNATIVES[1]: curve.paired.compare(trials["original_break_even_fit"], trials[ALTERNATIVES[1]])},
             "adaptive_six_hours": ARCHIVE.observe(frames, "held_2026", cross_calendar=False)}
    write_json(OUT, {**live, "status": "historical_validation", "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
              "scope": "Reserve earlier outcomes by month, side, market and prior score without using payout labels. Reuse exact "
                       "receipts where possible and acquire both funded payoffs on the remaining reserved contracts. Exclude missing "
                       "receipts and feature inputs from fitting and keep their counts. Fit both versions before 2026, hold later "
                       "contracts and costs constant, and use separately walked 2025 forecasts for the six-hour confirmation."})
    print("Fixed 2025 fits", len(earlier_fit), len(year), "same later clocks", len(held), flush=True)
    for name, result in proof["comparisons"].items():
        scores = result["at_55_equal_month_regime_side_count"]["all"]
        print(name, scores["trial"]["n"], scores["trial"]["wins"], scores["trial"]["sum_net_pct"], scores["passes"], flush=True)
    print("Adaptive six-hour entries", proof["adaptive_six_hours"]["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
