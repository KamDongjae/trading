"""Check the previously selected down-market short rule on separate funded clocks."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_capacity_confirmation as capacity
import score_entry_binance_candle_minute_label_refit as source
from score_entry_binance_candle_forward import save_once
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


REF, STUDY, cross, refit = source.REF, source.STUDY, source.cross, source.refit
quarterly = source.quarterly
OUT = source.OUT.with_stem("score_entry_binance_candle_frozen_down_short_confirmation")
MODEL = OUT.parent / ".cache/binance_frozen_down_short_confirmation_price.joblib"
RECEIPTS = OUT.parent / ".cache/binance_frozen_down_short_confirmation_receipts.json"
CONTROL, TRIAL = quarterly.RAW, quarterly.FROZEN
UNUSED = "outside_listed_studies"
BALANCED = REF.TOP.balanced
POLICY = quarterly.ARCHIVE.policy


def inputs():
    held, model, terms, discovery_sources, _, _ = quarterly.inputs()
    raw, independent, comparison = (path.read_bytes() for path in (source.OUT, REF.OUT, capacity.OUT))
    study, reserve, already = map(json.loads, (raw, independent, comparison))
    for report in (study, reserve, already):
        if (STUDY.proof_hash(report["plan"]) != report["seal_sha256"]
                or any(report[key] != value for key, value in terms.items())):
            raise ValueError("Preserve the original exact hold and the three sealed clocks and forecasts")
    if (study["status"] != "historical_validation" or study["sources"] != discovery_sources
            or study["held_windows_sha256"] != source.held_digest(held)
            or STUDY.proof_hash(study["evidence"]) != study["evidence_sha256"]
            or reserve["status"] != "settled" or already["status"] != "historical_validation"):
        raise ValueError("Use the unchanged discovery report and published separate validation schedules")
    trials = study["evidence"]["chronological_six_hour_review"]["transitions"]
    candidates = [row for row in trials if (row["rule"] or {}).get("model") == TRIAL]
    if not candidates or (candidates[-1]["regime"], candidates[-1]["side"], candidates[-1]["status"],
                         candidates[-1]["rule"]["cut"], candidates[-1]["rule"]["gate"]) != (
                             "down", "SHORT", "awaiting_confirmation", .50, "all"):
        raise ValueError("Confirm only the already selected down-market short rule at the unchanged 50-point floor")
    _, _, other_terms, used, hashes = capacity.inputs()
    if other_terms != terms:
        raise ValueError("Confirmation must use the same cost and settlement rules")
    published = [REF.PARSE(pd.DataFrame(report["plan"]["clocks"])) for report in (reserve, already)]
    sources = {**hashes, **{path.name: sha256(blob).hexdigest() for path, blob in
                           ((source.OUT, raw), (REF.OUT, independent), (capacity.OUT, comparison))}}
    return held, model, terms, study, candidates[-1]["rule"], published, used, sources


def select_clocks(held, published, used, dates, market):
    trained_at, cutoff = dates
    new = market.loc[market.market_state.eq("down"), "market_state"].rename("market_regime").rename_axis("signal_at").reset_index()
    new = new.assign(timestamp=new.signal_at + STUDY.ROTATION.ENTRY,
                     block_start=new.signal_at.dt.to_period("M").dt.start_time)
    new["complete_at"] = new.timestamp + STUDY.ROTATION.HOLD

    def eligible(rows):
        return rows.loc[rows.market_regime.eq("down") & rows.signal_at.gt(trained_at)
                        & (rows.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(cutoff)]

    occupied = held[REF.WINDOW]
    groups = []
    for label, rows in zip(("separate_price_calendar", "separate_capacity_calendar"), published, strict=True):
        selected = BALANCED.without_overlap(eligible(rows), occupied)[REF.CLOCK].assign(cohort=label)
        groups.append(selected)
        occupied = pd.concat([occupied, selected[REF.WINDOW]], ignore_index=True)
    all_used = pd.concat([used, occupied, *(rows[REF.WINDOW] for rows in published)], ignore_index=True).drop_duplicates()
    pool = eligible(new)
    picked, available = BALANCED.sample_clocks(pool, all_used, per_state=len(pool), salt=OUT.stem)
    groups.append(pool.loc[pool.signal_at.isin(picked), REF.CLOCK].assign(cohort=UNUSED))
    return pd.concat(groups, ignore_index=True).sort_values("timestamp", ignore_index=True), available["down"]


def frozen_fit(held, market, terms, study, sources):
    before = REF.START
    expected = study["training"][before.isoformat()]
    if not MODEL.is_file():
        raw, _ = cross.dense.closed_features(held.iloc[[-1]], label_from=cross.VALIDATION, label_before=before,
                                             supplemental=cross.measurements, include_price_ratio=True)
        panel = cross.design(raw, market)
        paired, _ = source.minute_labels(panel, held, terms)
        known = paired.loc[paired.complete_at.lt(before)]
        fields = [*REF.KEYS, *REF.WINDOW, "proxy_price_ratio", "minute_ratio"]
        label_digest = STUDY.proof_hash(cross.RECORD(known.sort_values(REF.KEYS), fields))
        if label_digest != expected["matched_labels_sha256"]:
            raise ValueError("The frozen direction head needs the exact 2025 rows from the original cutoff replay")
        fitted, timing = refit.direction_fit(known, before, cross.VALIDATION)
        payload = BytesIO()
        joblib.dump(fitted, payload, compress=3)
        material = payload.getvalue()
        save_once(MODEL, {"label_sha256": label_digest, "timing": timing, "source": sources[source.OUT.name],
                          "model_sha256": sha256(material).hexdigest(), "model_bytes": material})
    saved = joblib.load(MODEL)
    material = saved["model_bytes"]
    if (saved["label_sha256"] != expected["matched_labels_sha256"] or saved["timing"] != expected["hourly_fit"]
            or saved["source"] != sources[source.OUT.name] or sha256(material).hexdigest() != saved["model_sha256"]):
        raise ValueError("The saved model must match the original dated training evidence")
    return joblib.load(BytesIO(material)), saved["model_sha256"]


def seal(held, model, terms, study, rule, published, used, sources):
    observed = kst_now()
    cutoff = min(observed, pd.Timestamp(model["metadata"]["registered_at_kst"]))
    market = STUDY.PAYOFF.funded.market_history(observed, start=cross.START)
    clocks, free = select_clocks(held, published, used, (pd.Timestamp(rule["trained_at_kst"]), cutoff), market)
    if clocks.empty:
        raise ValueError("No separate down-market validation hours remain after the selection time")
    print("Reserved before pricing", clocks.cohort.value_counts().to_dict(), "strict unallocated hours", free, flush=True)
    all_times = pd.concat([held[REF.CLOCK], clocks[REF.CLOCK]], ignore_index=True).sort_values("signal_at")
    with threadpool_limits(limits=2):
        direction, model_digest = frozen_fit(held, market, terms, study, sources)
        tape = STUDY.FRESH.score_features(held.iloc[:0].assign(contract=""), all_times, since=REF.START,
                                         supplemental=cross.measurements)
        features = cross.design(tape, market)
        costs = model["raw_models"][1]
        anchor = features.set_index(REF.KEYS)
        original = held[[*REF.CLOCK, "cohort", "ticker", "contract"]].join(anchor[list(cross.FEATURES)], on=REF.KEYS, validate="one_to_one")
        reproduced = refit.quote_forecast(original, direction, costs)
        expected = REF.PARSE(pd.DataFrame(study["plan"][TRIAL]))
        fields = ["probability", *refit.PROBABILITIES]
        if (not reproduced.verdict.equals(expected.verdict) or not reproduced[REF.KEYS].equals(expected[REF.KEYS])
                or not np.allclose(reproduced[fields], expected[fields], rtol=0., atol=1.e-10)):
            raise ValueError("The reconstructed model must reproduce every discovery forecast before using the separate tapes")
        fresh = features.loc[features.signal_at.isin(clocks.signal_at)].drop(columns="cohort").merge(
            clocks[["signal_at", "cohort"]], on="signal_at", validate="many_to_one")
        rated = refit.quote_forecast(fresh, *model["raw_models"])
        fixed = rated.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True]).drop_duplicates("signal_at")
        trial = refit.quote_forecast(fixed, direction, costs)
    plan = {"clocks": cross.RECORD(clocks, [*REF.CLOCK, "cohort"]),
            **{name: cross.RECORD(rows, quarterly.FIELDS) for name, rows in ((CONTROL, fixed), (TRIAL, trial))}}
    report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "cutoff_before_kst": cutoff.isoformat(),
              "sources": sources, "model_sha256": model_digest, "selected_at_kst": rule["trained_at_kst"], "cut": rule["cut"],
              "uncollided_unallocated_down_hours": free, "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
    write_json(OUT, report)
    return report


def settle(report, held, rule, terms, sources):
    plan = report["plan"]
    clocks, fixed, trial = [REF.PARSE(pd.DataFrame(plan[name])) for name in ("clocks", CONTROL, TRIAL)]
    keys = [*REF.CLOCK, "cohort"]
    if (report["sources"] != sources or any(report[key] != value for key, value in terms.items())
            or (report["selected_at_kst"], report["cut"]) != (rule["trained_at_kst"], rule["cut"])
            or STUDY.proof_hash(plan) != report["seal_sha256"] or not clocks.signal_at.is_unique
            or clocks.timestamp.shift(-1).lt(clocks.complete_at).any() or not clocks.market_regime.eq("down").all()
            or not clocks.signal_at.gt(pd.Timestamp(rule["trained_at_kst"])).all()
            or not (clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(pd.Timestamp(report["cutoff_before_kst"])).all()
            or len(BALANCED.without_overlap(clocks, held[REF.WINDOW])) != len(clocks)
            or not pd.MultiIndex.from_frame(trial[keys]).isin(pd.MultiIndex.from_frame(clocks[keys])).all()
            or not fixed[[*keys, "contract"]].equals(trial[[*keys, "contract"]])
            or any(not rows.verdict.eq(np.where(rows.signed_strength.ge(0.), "LONG", "SHORT")).all() for rows in (fixed, trial))):
        raise ValueError("Only settle the original independent clocks, nominated contracts and coherent frozen scores")
    # Policy proof needs all same-side offers to compare scores and to price the original same-count budget.
    short = trial.verdict.eq("SHORT")
    choices = {TRIAL: trial.loc[short]}
    carried = report.get("new_exact_receipts", [])
    prices, coverage, new = cross.depth.price_plans(report, choices, carried, all_choices=True, cache=RECEIPTS)
    priced = {}
    for name, rows in ((CONTROL, fixed.loc[short]), (TRIAL, trial.loc[short])):
        frame = rows.merge(prices, on=REF.KEYS, how="left", validate="one_to_one")
        long = frame.verdict.eq("LONG")
        priced[name] = frame.assign(net_pct=frame.long_net_pct.where(long, frame.short_net_pct))
    old, revised = priced[CONTROL], priced[TRIAL]
    offers = quarterly.REPLAY.admission_frames(old, revised).get(("all", "down", "SHORT"), [])
    results = {label: POLICY.proof([row for row in offers if label == "all_separate_holds" or row["cohort"] == label], rule["cut"])
               for label in ("all_separate_holds", *clocks.cohort.unique())}
    checks = quarterly.ARCHIVE.confirmation_checks(offers, rule["cut"], results["all_separate_holds"])
    evidence = {"reserved": clocks.cohort.value_counts().to_dict(), "scored": len(trial), "short_offers": len(offers),
                "proofs": results, "combined_confirmation_checks": checks}
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
                     "new_exact_receipts": [*carried, *new], "funding_coverage": coverage, "evidence": evidence,
                     "evidence_sha256": STUDY.proof_hash(evidence),
                     "scope": "Keep the delayed-label study's frozen 2025 hourly price head, registered cost head, down/SHORT "
                              "regime and 50-point floor unchanged. Evaluate post-selection holds outside its discovery tape. "
                              "Keep the two previously reserved calendars distinct from holds outside the listed studies. Other "
                              "policies have inspected the earlier reserved calendars. This is a historical confirmation, "
                              "independent of rule selection, without live deployment or prospective data."})
    for label, proof in results.items():
        print(label, proof["funded"], "passes", proof["passes"], flush=True)
    print("Combined confirmation failures", checks["failed_checks"], flush=True)


def main():
    held, model, terms, study, rule, published, used, sources = inputs()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else seal(held, model, terms, study, rule, published, used, sources)
    settle(report, held, rule, terms, sources)


if __name__ == "__main__":
    main()
