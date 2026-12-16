"""Replay the long volatility guard on clocks outside its original score studies."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_side_pressure_and_volatility as pressure
import score_entry_binance_candle_raw_direction_independent_calendar as reference
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


STUDY, RAW = reference.STUDY, pressure.RAW
OUT = pressure.OUT.with_stem("score_entry_binance_candle_long_mid_atr_replay")
RECEIPTS = OUT.parent / ".cache/binance_long_mid_atr_replay_receipts.json"
FLOOR = .40
KEYS = reference.KEYS
FIELDS = [*reference.CLOCK, "cohort", "contract", "ticker", "verdict", "probability", "original_side",
          "native_score", "atr_pct", "middle_atr"]
PAYOUT_FIELDS = [*KEYS, "long_net_pct", "short_net_pct", "long_funding_pct", "price_sign"]


def sources():
    _, baseline, raw = reference.registered_models()
    names = {"reference": reference.OUT, "specialist": pressure.specialists.OUT, "pressure": pressure.OUT}
    content = {name: path.read_bytes() for name, path in names.items()}
    hashes = {name: sha256(data).hexdigest() for name, data in content.items()}
    book, specialist, guard = (json.loads(content[name]) for name in names)
    if (book["status"] != "settled" or guard["status"] != "historical_validation"
            or guard["sources"]["side_specialist_report_sha256"] != hashes["specialist"]
            or any(book[key] != specialist[key] or book[key] != guard[key] for key in reference.COST)):
        raise ValueError("Use the exact price model clocks, side specialist and volatility study at the same costs")
    clocks, _ = reference.verified_plan(book, raw, baseline)
    return book, specialist, clocks, hashes


def seal(book, study, clocks, hashes):
    _, _, _, earlier, _ = RAW.lag.admission.archive.priced_books()
    mark = RAW.SCORE.REPLAY.BEFORE_2026
    history = pd.concat([RAW.price_targets(offers) for _, offers, _ in RAW.lag.admission.fixed_snapshots(earlier)], ignore_index=True)
    known = pressure.specialists.role(RAW.AUDIT.recent(history, mark), "LONG")
    fit_note = RAW.SCORE.fit_receipt(known, mark)
    if fit_note != study["fit_by_side"]["LONG"]:
        raise ValueError("The long model must reproduce its original earlier-only training population")
    expanded, _, _ = reference.registered_models()
    features = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[reference.CLOCK], since=reference.START,
                                         supplemental=lambda bars: reference.closed_inputs.measurements(bars)[["atr_pct"]])
    mode = pressure.specialists.METHOD
    with threadpool_limits(limits=1):
        heads = expanded["model"].predict_proba(features[expanded["metadata"]["features"]])
        candidates = reference.paper.universe.top_directions(features.assign(p_calibrated_long=heads[:, 1], p_calibrated_short=heads[:, 2]))["LONG"]
        fitted = pressure.specialists.joint.fit(known, variants=(mode,))
        forecast = pressure.specialists.joint.forecast(fitted, candidates, mode)
    bounds = pressure.atr_bounds(known)
    atr = pd.DataFrame([bounds.get(regime, bounds["pooled"]) for regime in forecast.market_regime], index=forecast.index,
                       columns=["low", "high"])
    scored = forecast.assign(middle_atr=forecast.atr_pct.between(atr.low, atr.high), original_side="LONG",
                             native_score=forecast.p_calibrated_long).drop(columns="cohort")
    scored = scored.merge(clocks[["signal_at", "cohort"]], on="signal_at", validate="one_to_one").sort_values("timestamp")
    plan = STUDY.settlement.records(scored, FIELDS)
    result = {**{key: book[key] for key in ("revision", "expanded_revision", *reference.COST)},
        "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
        "calendar_sha256": book["seal_sha256"], "admission_floor": FLOOR, "earlier_long_fit": fit_note,
        "atr_bounds_from_2025": bounds, "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
        "scope": "The 40-point long and middle-ATR candidate was identified on the two original 2026 calendars. "
                 "Rebuild the native long leader and its earlier-only score on the third calendar. Seal all candidates before "
                 "requesting additional receipts, at the same fee, slippage and funding convention."}
    write_json(OUT, result)
    print("Sealed long leader on reserved clocks", len(scored), flush=True)
    return result


def verified_plan(report, clocks, hashes):
    if report["sources"] != hashes or STUDY.proof_hash(report["plan"]) != report["seal_sha256"] or report["admission_floor"] != FLOOR:
        raise ValueError("The long candidates and volatility decision must be unchanged before settlement")
    scored = reference.PARSE(pd.DataFrame(report["plan"]))
    clock_fields = [*reference.CLOCK, "cohort"]
    mappings = {entry["coin"]: symbol for symbol, entry in json.loads(reference.CATALOG.read_bytes()).items()}
    if (not scored.signal_at.is_unique or not pd.MultiIndex.from_frame(scored[clock_fields]).isin(pd.MultiIndex.from_frame(clocks[clock_fields])).all()
            or not scored.ticker.map(mappings).eq(scored.contract).all()):
        raise ValueError("Exact prices must belong to the sealed long contract and the unchanged 2026 window")
    return scored


def settle(report, book, scored):
    admitted = scored.loc[scored.verdict.eq("LONG") & scored.probability.ge(FLOOR)]
    old = pd.DataFrame(book["new_exact_receipts"])
    old["signal_at"] = pd.to_datetime(old.signal_at, format="ISO8601")
    missing = ~pd.MultiIndex.from_frame(admitted[KEYS]).isin(pd.MultiIndex.from_frame(old[KEYS]))
    extra = admitted.loc[missing]
    print("Longs at 40", len(admitted), "needing exact receipts", len(extra), flush=True)
    quoted, coverage = STUDY.settlement.settle(extra.assign(net_pct=np.nan), pd.Timestamp(report["observed_at_kst"]), RECEIPTS)
    licensed = quoted.loc[quoted.long_net_pct.notna() & quoted.short_net_pct.notna()]
    recomputed = RAW.price_targets(RAW.lag.RETURNS.paid_labels(licensed, report["fee_per_side"], report["slippage_per_side"]))
    receipts = pd.concat([old, recomputed[PAYOUT_FIELDS]], ignore_index=True)
    known = admitted.merge(receipts, on=KEYS, how="left", validate="one_to_one")
    results = {}
    for cohort, universe in scored.groupby("cohort"):
        results[cohort] = {}
        for state in pressure.specialists.STATES:
            rows = known.loc[known.cohort.eq(cohort) & (state == "all" or known.market_regime.eq(state))]
            priced = rows.dropna(subset=["long_net_pct"]).assign(calendar=cohort, net_pct=lambda sample: sample.long_net_pct, native=True)
            selected = priced.loc[priced.middle_atr]
            baseline = RAW.FOUR.CHOICE.raw_baseline(priced, selected)
            repeat = RAW.FOUR.compare(priced, selected, priced)
            results[cohort][state] = {"scored_clocks": len(universe if state == "all" else universe.loc[universe.market_regime.eq(state)]),
                "missing_exact": len(rows) - len(priced), "long_at_40": RAW.FOUR.metric(priced),
                "long_with_middle_atr": RAW.FOUR.metric(selected), "middle_atr_price_direction": RAW.measure_direction(selected),
                "unfiltered_at_same_count": RAW.FOUR.metric(baseline), "same_count_delta_pct_points": repeat["net_delta_at_same_count_pct"],
                "same_count_losses_avoided": repeat["losses_avoided_at_same_count"],
                "same_count_net_delta_omit_each_month": repeat["net_delta_by_month_omission"]}
    status = "settled" if known.long_net_pct.notna().all() else "incomplete_pricing"
    write_json(OUT, {**report, "status": status, "reused_exact_receipts": len(admitted) - len(extra),
                     "new_exact_receipts": STUDY.settlement.records(recomputed, PAYOUT_FIELDS), "funding_coverage": coverage,
                     "by_calendar": results, "observational_candidate": True})
    print(status, {cohort: states["all"] for cohort, states in results.items()}, flush=True)


def main():
    book, specialist, clocks, hashes = sources()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else seal(book, specialist, clocks, hashes)
    scored = verified_plan(report, clocks, hashes)
    if report["status"] != "settled":
        settle(report, book, scored)


if __name__ == "__main__":
    main()
