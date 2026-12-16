"""Independently settle the fixed three-month Binance capacity rule on unused holds."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_capacity_cut_replay as discovery
import score_entry_binance_candle_expanded_training_holdout as expanded
import score_entry_binance_candle_extreme_candidate_depth as extremes
import score_entry_binance_candle_price_first_up_short_confirmation as previous_confirmation
import score_entry_binance_candle_regime_specialist_holdout as specialists
from score_entry_binance_candle_forward import save_once
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


vintage, BASE, REF, REPLAY, STUDY = discovery.vintage, discovery.BASE, discovery.REF, discovery.REPLAY, discovery.STUDY
refit, cross = vintage.refit, vintage.cross
OUT = discovery.OUT.with_stem("score_entry_binance_candle_capacity_confirmation")
CACHE = OUT.parent / ".cache/binance_capacity_confirmation_receipts.json"
MODELS = OUT.parent / ".cache/binance_capacity_confirmation_price_models.joblib"
COHORT = "capacity_rule_unused_2026_windows"
REFERENCE_MONTHS, FRACTION, PER_STATE = 3, .75, 192
FIELDS = [*cross.FIELDS, "raw_score", "calibrated_score", "capacity_grade", "review_at_kst",
          "reference_latest_signal_kst", "reference_scope", "reference_clocks", "reference_admission_fraction"]


def inputs():
    archive, terms, hashes = discovery.sources()
    previous = discovery.OUT.read_bytes()
    tested = json.loads(previous)
    picked = tested["evidence"]["comparisons"][str(REFERENCE_MONTHS)]["chronological"]["fixed_retention_diagnostics"]["all"]
    if (tested["status"] != "historical_validation" or tested["sources"] != hashes
            or STUDY.proof_hash(tested["evidence"]) != tested["evidence_sha256"]
            or not picked[discovery.TRIAL][f"{FRACTION:.2f}"]["outcome"]["funded"]["meets_55_and_positive_net_in_this_sample"]):
        raise ValueError("Fix the three-month ranking rule from the dated comparison before pricing the new calendar")
    model, earlier_terms, used, _ = previous_confirmation.source()
    if earlier_terms != terms:
        raise ValueError("The comparison requires the established fee, slippage and four-hour execution terms")
    calendar_inputs = ((previous_confirmation.OUT, "clocks"), (expanded.OUT, "clocks"),
                       (specialists.OUT, "clocks"), (extremes.OUT, "registered"))
    intervals = [used, archive[REF.WINDOW]]
    for path, key in calendar_inputs:
        data = path.read_bytes()
        document = json.loads(data)
        blocks = REF.PARSE(pd.DataFrame(document["plan"][key]))
        intervals.append(blocks[REF.WINDOW])
        hashes[path.name] = sha256(data).hexdigest()
    used = pd.concat(intervals, ignore_index=True).drop_duplicates().sort_values(REF.WINDOW, ignore_index=True)
    return archive, model, terms, used, {**hashes, discovery.OUT.name: sha256(previous).hexdigest()}


def registered_refits(model, market, clock, hashes):
    if not MODELS.is_file():
        marker = clock.assign(contract="BTCUSDT")
        candles, _ = cross.dense.closed_features(marker, label_from=cross.START, label_before=REF.START,
                                                supplemental=cross.measurements, include_price_ratio=True)
        panel = cross.design(candles, market)
        notes, states = {}, {}
        for mode, start in ((refit.RECENT, cross.VALIDATION), (refit.POOLED, cross.START)):
            states[mode], notes[mode] = refit.direction_fit(panel, REF.START, start)
            print(mode, notes[mode]["contract_windows"], "older candles fitted", flush=True)
        original = json.loads(refit.OUT.read_bytes())["training"][REF.START.isoformat()]
        if notes != original:
            raise ValueError("The refitted price models must reproduce their 2025-only label population")
        binary = BytesIO()
        joblib.dump(states, binary, compress=3)
        material = binary.getvalue()
        save_once(MODELS, {"sources": hashes, "revision": model["metadata"]["revision"], "training": notes,
                           "model_sha256": sha256(material).hexdigest(), "model_bytes": material})
    saved = joblib.load(MODELS)
    material = saved["model_bytes"]
    if (saved["sources"] != hashes or saved["revision"] != model["metadata"]["revision"]
            or sha256(material).hexdigest() != saved["model_sha256"]):
        raise ValueError("The refitted models must match the frozen data, revision and binary digest")
    return joblib.load(BytesIO(material)), saved["training"], saved["model_sha256"]


def reserve(market, used, cutoff):
    windows = market.loc[REF.START:, "market_state"].dropna().rename("market_regime").rename_axis("signal_at").reset_index()
    windows = windows.assign(timestamp=windows.signal_at + STUDY.ROTATION.ENTRY,
                             block_start=windows.signal_at.dt.to_period("M").dt.start_time)
    windows = windows.assign(complete_at=windows.timestamp + STUDY.ROTATION.HOLD)
    ready = windows.loc[(windows.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    selected, available = REF.TOP.balanced.sample_clocks(ready, used, per_state=PER_STATE, salt=COHORT)
    return ready.loc[ready.signal_at.isin(selected), REF.CLOCK].assign(cohort=COHORT), available


def exact_vintage_fit():
    past, _, _ = vintage.inputs()
    earlier = past.loc[(past.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START)]
    fitted = vintage.fit(earlier)
    if fitted is None:
        raise ValueError("The 2025 funded correction needs both kinds of settled outcome")
    return fitted


def vintage_forecasts(original, refitted, fitted):
    long = original.verdict.eq("LONG")
    support = original.price_up_probability.where(long, original.price_down_probability)
    price_features = original[list(cross.FEATURES)].astype("float32")
    physical = {}
    for name, model in refitted.items():
        down, _, up = model.predict_proba(price_features).T
        physical[f"{name}_support"] = np.where(long, up, down)
    supported = original.assign(raw_price_support=support, raw_cost_cover=original.probability.div(support), **physical)
    return vintage.predict(supported, fitted)


def quote_forecasts(registration, refitted, clocks, market, archive):
    features = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK],
                                         since=REF.START, supplemental=cross.measurements)
    detailed = cross.design(features, market).assign(cohort=COHORT)
    baseline = cross.rate_candidates(registration["raw_models"], detailed)
    offers = (baseline.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
              .drop_duplicates("signal_at"))
    fitted = exact_vintage_fit()
    forecast = vintage_forecasts(offers, refitted, fitted)[vintage.BOTH]
    ready = archive.loc[archive.raw_score.ge(BASE.FLOOR)]
    review_at = (forecast.signal_at - pd.Timedelta(nanoseconds=1)).dt.floor(discovery.ARCHIVE.CADENCE)
    shifted = pd.DateOffset(months=REFERENCE_MONTHS)
    pieces = []
    for (review, state, side), rows in forecast.groupby([review_at, "market_regime", "verdict"]):
        history = ready.loc[ready.signal_at.ge(review - shifted) & ready.signal_at.lt(review)]
        label, reference = discovery.earlier_group(history, state, side)
        if len(reference) and reference.signal_at.max() >= review:
            raise ValueError("Holdout forecasts can use only already published reference forecasts")
        share = float(reference.raw_score.ge(TARGET).mean()) if len(reference) else 0.
        pieces.append(rows.assign(raw_score=offers.loc[rows.index, "probability"], calibrated_score=rows.probability,
            probability=offers.loc[rows.index, "probability"],
            capacity_grade=discovery.grade(rows.probability, reference.calibrated_score, share), review_at_kst=review.isoformat(),
            reference_latest_signal_kst=reference.signal_at.max().isoformat() if len(reference) else None,
            reference_scope=label, reference_clocks=len(reference), reference_admission_fraction=share))
    return pd.concat(pieces).sort_values("signal_at")


def seal(archive, model, terms, used, hashes):
    observed = kst_now()
    market = STUDY.PAYOFF.funded.market_history(observed, start=cross.START)
    cutoff = min(observed, pd.Timestamp(model["metadata"]["registered_at_kst"]))
    clocks, available = reserve(market, used, cutoff)
    if clocks.empty:
        raise ValueError("There are no non-overlapping validation windows left in the closed archives")
    print("New clocks before outcomes", clocks.market_regime.value_counts().to_dict(), "available hourly clocks", available, flush=True)
    with threadpool_limits(limits=2):
        refitted, training, model_digest = registered_refits(model, market, clocks.iloc[[-1]], hashes)
        scored = quote_forecasts(model, refitted, clocks, market, archive)
    plan = {"clocks": cross.RECORD(clocks, [*REF.CLOCK, "cohort"]), "forecasts": cross.RECORD(scored, FIELDS),
            "excluded_windows_sha256": STUDY.proof_hash(cross.RECORD(used, REF.WINDOW))}
    report = {**terms, "status": "sealed_before_pricing", "sources": hashes, "observed_at_kst": observed.isoformat(),
              "cutoff_before_kst": cutoff.isoformat(), "training": training, "model_sha256": model_digest,
              "reference_months": REFERENCE_MONTHS, "fraction": FRACTION, "limit_per_state": PER_STATE,
              "available_clocks": available, "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
    write_json(OUT, report)
    return report


def ready_choices(report, terms, used, hashes):
    plan = report["plan"]
    clocks = REF.PARSE(pd.DataFrame(plan["clocks"])).sort_values("timestamp")
    scores = REF.PARSE(pd.DataFrame(plan["forecasts"]))
    references = scores.loc[scores.reference_clocks.gt(0)]
    direction = np.where(scores.price_up_probability.ge(scores.price_down_probability), "LONG", "SHORT")
    if (report["sources"] != hashes or any(report[key] != val for key, val in terms.items())
            or (report["reference_months"], report["fraction"], report["limit_per_state"]) != (REFERENCE_MONTHS, FRACTION, PER_STATE)
            or plan["excluded_windows_sha256"] != STUDY.proof_hash(cross.RECORD(used, REF.WINDOW))
            or STUDY.proof_hash(plan) != report["seal_sha256"] or not clocks.signal_at.is_unique
            or clocks.timestamp.shift(-1).lt(clocks.complete_at).any() or len(REF.TOP.balanced.without_overlap(clocks, used)) != len(clocks)
            or not clocks.timestamp.eq(clocks.signal_at + STUDY.ROTATION.ENTRY).all()
            or not clocks.complete_at.eq(clocks.timestamp + STUDY.ROTATION.HOLD).all()
            or not (clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(pd.Timestamp(report["cutoff_before_kst"])).all()
            or not scores.signal_at.is_unique or not scores.verdict.eq(direction).all()
            or not (pd.to_datetime(scores.review_at_kst, format="ISO8601") < scores.signal_at).all()
            or not references.reference_latest_signal_kst.lt(references.review_at_kst).all()
            or not pd.MultiIndex.from_frame(scores[REF.CLOCK]).isin(pd.MultiIndex.from_frame(clocks[REF.CLOCK])).all()):
        raise ValueError("New priced choices must match the prior-only sealed forecasts and non-overlapping original holds")
    selected = scores.loc[scores.raw_score.ge(BASE.FLOOR) & scores.capacity_grade.ge(1. / (1. + FRACTION))]
    baseline = BASE.take_budget(scores, selected, "raw_score")
    return clocks, scores, {"original_at_55": REPLAY.entries(scores), "same_count_original": baseline, "frozen_rule": selected}


def settle(report, clocks, scores, choices):
    history = report.get("new_exact_receipts", [])
    prices, coverage, new = cross.depth.price_plans(report, choices, history, all_choices=True, cache=CACHE)
    coverage["verified_receipts_in_plan"] = coverage["required_contract_clocks"] - coverage["missing_exact"]
    books = {}
    for key, rows in choices.items():
        priced = rows.merge(prices, on=REF.KEYS, how="left", validate="one_to_one")
        long = priced.verdict.eq("LONG")
        books[key] = priced.assign(net_pct=priced.long_net_pct.where(long, priced.short_net_pct),
                                   direction_hit=priced.price_sign.eq(np.where(long, 1., -1.)))
    results = {}
    for label, group in {"all": scores, **dict(vintage.refit.scopes(scores))}.items():
        frame = {key: rows.loc[rows.signal_at.isin(group.signal_at)] for key, rows in books.items()}
        results[label] = {"profiles": {key: previous_confirmation.fresh.profiles(rows) for key, rows in frame.items()}}
        if all(rows.net_pct.notna().all() for rows in frame.values()):
            fixed, trial = frame["same_count_original"], frame["frozen_rule"]
            results[label]["equal_count"] = vintage.matched(fixed, trial)
            results[label]["equal_count"]["same_signal_clocks"] = int(trial.signal_at.isin(fixed.signal_at).sum())
            results[label]["passes"] = bool(results[label]["equal_count"]["passes"]
                                            and results[label]["profiles"]["frozen_rule"]["passes_deletion_checks"])
    evidence = {"reserved_clocks": len(clocks), "reserved_by_regime": clocks.market_regime.value_counts().to_dict(),
                "scored_clocks": len(scores), "results": results}
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
                     "new_exact_receipts": [*history, *new], "funding_coverage": coverage,
                     "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
                     "scope": ("Confirm the fixed three-month reference and 75% capacity rule on clocks outside its discovery "
                               "and the listed funded study holds. Freeze the original nominee, direction, forecast distribution "
                               "and admission grades before requesting any new exact prices. Match paid portfolios by month, "
                               "regime and side using the same 4h expenses. Other studies outside the listed hold schedules "
                               "may have observed some of these market times.")})
    print("Independent paid outcomes", {arm: evidence["results"]["all"]["profiles"][arm]["paid"] for arm in books}, flush=True)
    if coverage["missing_exact"]:
        print("Missing exact traded or funding receipts", coverage["missing_exact"], flush=True)


def main():
    archive, model, terms, used, hashes = inputs()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else seal(archive, model, terms, used, hashes)
    clocks, scores, choices = ready_choices(report, terms, used, hashes)
    settle(report, clocks, scores, choices)


if __name__ == "__main__":
    main()
