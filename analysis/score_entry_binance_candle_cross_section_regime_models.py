"""Compare pooled and regime-specific price direction on the same funded Binance contracts."""

import argparse
from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_cross_section_extreme_2026 as extremes
from score_entry_binance_candle_forward import save_once
from score_entry_net_policy_audit import STATES, TARGET, kst_now
from simulation_review import write_json


BASE, cross, REF, STUDY, monthly = extremes.BASE, extremes.cross, extremes.REF, extremes.STUDY, extremes.monthly
OUT = cross.OUT.with_stem("score_entry_binance_candle_cross_section_regime_models")
PAPER_PLAN = OUT.parent / ".cache/binance_cross_section_regime_models.joblib"
PAPER_RECEIPT = OUT.with_stem(OUT.stem + "_paper_registration")
ARMS = ("pooled", "regime_direction", "regime_direction_and_cost")
REGIMES = tuple(state for state in STATES if state != "unknown")
SHRINKAGE_CLOCKS = 100
MODEL_FIELDS = ("price_up_probability", "price_down_probability", "long_hurdle", "short_hurdle")
PAPER_ARM = ARMS[2]


def train_specialists(market, expected_training):
    _, _, quotes, _, _, _ = BASE.sources()
    _, baseline, registered = REF.registered_models()
    _, original = REF.verified_plan(quotes, registered, baseline)
    panel, _ = cross.dense.closed_features(original.iloc[[-1]], label_from=cross.START, label_before=cross.VALIDATION,
                                          supplemental=cross.measurements, include_price_ratio=True)
    panel = cross.design(panel, market)
    if (len(panel) != expected_training["rows_2024"] or panel.complete_at.max().isoformat() != expected_training["latest_fit_exit_kst"]
            or not panel.complete_at.lt(cross.VALIDATION).all()):
        raise ValueError("Specialists must use the original 2024 training population and no later price outcomes")
    models, coverage = {}, {}
    for state in REGIMES:
        rows = panel.loc[panel.market_regime.eq(state)]
        clocks = rows.signal_at.nunique()
        if clocks == 0:
            raise ValueError(f"No completed 2024 training clocks for {state}")
        weight = clocks / (clocks + SHRINKAGE_CLOCKS)
        models[state] = cross.fit(rows), weight
        coverage[state] = {"contract_windows": len(rows), "distinct_four_hour_clocks": clocks, "specialist_weight": weight}
        print(state, coverage[state], flush=True)
    return models, coverage


def predict(fitted, rows):
    price, hurdle = fitted
    features = rows[list(cross.FEATURES)].astype("float32")
    down, _, up = price.predict_proba(features).T
    return pd.DataFrame({"price_up_probability": up, "price_down_probability": down,
                         "long_hurdle": hurdle["LONG"].predict_proba(features)[:, 1],
                         "short_hurdle": hurdle["SHORT"].predict_proba(features)[:, 1]}, index=rows.index)


def blend_predictions(offered, reference, specialists):
    pooled = predict(reference, offered)
    direction_only, full = pooled.copy(), pooled.copy()
    for state, (model, weight) in specialists.items():
        mask = offered.market_regime.eq(state)
        if not mask.any():
            continue
        local = predict(model, offered.loc[mask])
        for name, side in (("price_up_probability", "long"), ("price_down_probability", "short")):
            chance = (1. - weight) * pooled.loc[mask, name] + weight * local[name]
            conditional = f"{side}_hurdle"
            funded = ((1. - weight) * pooled.loc[mask, name] * pooled.loc[mask, conditional]
                      + weight * local[name] * local[conditional])
            direction_only.loc[mask, name] = chance
            full.loc[mask, name] = chance
            full.loc[mask, conditional] = funded.div(chance.where(chance.gt(0.))).fillna(0.)
    return dict(zip(ARMS, (pooled, direction_only, full), strict=True))


def candidates(earlier, held, market, reference, specialists):
    base = pd.concat([earlier, held], ignore_index=True)
    clocks = base[[*REF.CLOCK, "cohort"]].drop_duplicates()
    if not clocks.signal_at.is_unique or base.duplicated(REF.KEYS).any():
        raise ValueError("Each exact settlement must have one contract and one original signal clock")
    features = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK], since=cross.VALIDATION,
                                         supplemental=cross.measurements)
    pool = cross.design(features, market)
    offered = base[REF.KEYS].merge(pool[[*REF.KEYS, *cross.FEATURES, "market_regime"]], on=REF.KEYS, how="left", validate="one_to_one")
    if not offered.market_regime.equals(base.market_regime) or offered[list(cross.FEATURES)].isna().any(axis=None):
        raise ValueError("Original clocks and their closed, cross-section-ranked inputs must be present for each settlement")
    folded = {name: settlement_inputs(base, forecast) for name, forecast in blend_predictions(offered, reference, specialists).items()}
    incumbent = folded["pooled"]
    checks = ["probability", "price_up_probability", "price_down_probability"]
    if not incumbent.verdict.equals(base.verdict) or not np.allclose(incumbent[checks], base[checks], atol=1.e-10, rtol=0.):
        raise ValueError("Score the original nominees exactly as the registered pooled model before comparing alternatives")
    return folded, {"ranked_contract_windows": len(pool), "matched_signal_clocks": len(clocks)}


def settlement_inputs(base, forecast):
    long = forecast.price_up_probability.ge(forecast.price_down_probability)
    direction = forecast.price_up_probability.where(long, forecast.price_down_probability)
    hurdle = forecast.long_hurdle.where(long, forecast.short_hurdle)
    verdict = np.where(long, "LONG", "SHORT")
    return base.assign(incumbent_verdict=base.verdict, **{field: forecast[field] for field in MODEL_FIELDS[:2]},
                       probability=direction * hurdle, verdict=verdict, original_direction=direction, original_hurdle=hurdle,
                       net_pct=base.long_net_pct.where(long, base.short_net_pct), direction_hit=base.price_sign.eq(np.where(long, 1., -1.)))


def ranked_budget(rows, limits):
    return BASE.take_budget(rows.assign(verdict=rows.incumbent_verdict), limits, "probability").index


def matched(test, baseline, limits):
    revised = test.loc[ranked_budget(test, limits)]
    fixed = baseline.loc[ranked_budget(baseline, limits)]
    before, after = BASE.performance(fixed), BASE.performance(revised)
    return {"fixed": before, "specialist": after, "changed_cases": int((~revised.index.isin(fixed.index)).sum()),
            "opposite_side_cases": int(revised.verdict.ne(revised.incumbent_verdict).sum()),
            "net_delta_pct_points": after["funded"]["sum_net_pct"] - before["funded"]["sum_net_pct"],
            "losses_avoided": after["funded"]["wins"] - before["funded"]["wins"],
            "omit_each_month": monthly.paired_month_omissions(revised, fixed)}


def compare(baseline, trial):
    proof = {}
    for side in cross.SIDES:
        proof[side] = {}
        for state in ("all", *REGIMES):
            scope = baseline if state == "all" else baseline.loc[baseline.market_regime.eq(state)]
            offered = trial.loc[scope.index]
            anchor = scope.loc[scope.incumbent_verdict.eq(side)]
            revised = offered.loc[anchor.index]
            changed = revised.loc[revised.verdict.ne(anchor.verdict)]
            old_admitted = scope.loc[scope.verdict.eq(side)]
            new_admitted = (offered.loc[offered.verdict.eq(side)]
                            .sort_values(["probability", "contract"], ascending=[False, True]).drop_duplicates("signal_at"))
            proof[side][state] = {"examined": len(anchor), "all_original_cases": {"fixed": BASE.performance(anchor),
                "specialist": BASE.performance(revised)}, "changed_direction": {"fixed": BASE.performance(anchor.loc[changed.index]),
                "specialist": BASE.performance(changed)}, "same_original_55_count": matched(revised, anchor, anchor.loc[anchor.initial_score.ge(TARGET)]),
                "at_55": {"fixed": BASE.history.evaluate(old_admitted, side, TARGET), "specialist": BASE.history.evaluate(new_admitted, side, TARGET)}}
    return proof


def evaluate(books, frozen_calibration):
    prior, later = {}, {}
    for name, book in books.items():
        known = book.loc[monthly.position_boundary(book, REF.START)]
        held = book.loc[book.signal_at.ge(REF.START)]
        if known.empty or held.empty or len(known) + len(held) != len(book):
            raise ValueError("Holdout cases must follow all completed calibration windows")
        folds = []
        for first, end in zip(BASE.FOLDS[:-1], BASE.FOLDS[1:], strict=True):
            train = known.loc[monthly.position_boundary(known, first)]
            test = known.loc[known.signal_at.ge(first) & monthly.position_boundary(known, end)]
            folds.append(BASE.forecast(train, test, registration.METHOD))
        prior[name] = pd.concat(folds)
        later[name] = BASE.forecast(known, held, registration.METHOD)
        if name == "pooled":
            monthly.fixed_forecasts(frozen_calibration, known, held.loc[held.cohort.eq(REF.SEPARATE)])
    prior_results = {name: compare(prior["pooled"], prior[name]) for name in ARMS[1:]}
    independent = {cohort: {name: compare(group, later[name].loc[group.index]) for name in ARMS[1:]}
                   for cohort, group in later["pooled"].groupby("cohort", sort=True)}
    rules = {name: {side: [state for state in REGIMES if states[state]["at_55"]["specialist"]["passes"]]
                    for side, states in sides.items()} for name, sides in prior_results.items()}
    fields = [*BASE.FIELDS, "incumbent_verdict"]
    scores = {name: cross.RECORD(rows.sort_values(REF.KEYS), fields) for name, rows in later.items()}
    return {"prior_out_of_time": prior_results, "prior_rules_at_55": rules, "independent": independent,
            "independent_scores": scores, "scores_sha256": STUDY.proof_hash(scores)}


def at_55_matched_report(admitted, fixed):
    groups = ["block_start", "market_regime"]
    requested = admitted.groupby(groups).size()
    available = fixed.groupby(groups).size().reindex(requested.index, fill_value=0)
    if (requested > available).any():
        return {"status": "insufficient_fixed_candidates", "specialist_positions": len(admitted),
                "unmatched_count": int((requested - available).clip(lower=0).sum())}
    reference = BASE.take_budget(fixed, admitted, "probability")
    before, after = BASE.performance(reference), BASE.performance(admitted)
    return {"status": "compared", "specialist_positions": len(admitted), "fixed_positions": len(reference),
            "fixed_below_55": int(reference.probability.lt(TARGET).sum()), "fixed": before, "specialist": after,
            "net_delta_pct_points": after["funded"]["sum_net_pct"] - before["funded"]["sum_net_pct"],
            "losses_avoided": after["funded"]["wins"] - before["funded"]["wins"],
            "omit_each_month": monthly.paired_month_omissions(admitted, reference)}


def reconcile_absolute_counts(report):
    _, later, quotes, leaders, hashes, _ = BASE.sources()
    tail_data = extremes.OUT.read_bytes()
    expected = {**hashes, "funded_calibration_sha256": sha256(BASE.OUT.read_bytes()).hexdigest(),
                "extreme_2026_sha256": sha256(tail_data).hexdigest()}
    records = report["independent_scores"]
    if report["sources"] != expected or STUDY.proof_hash(records) != report["scores_sha256"]:
        raise ValueError("Reconcile the unchanged specialist predictions with their exact archived receipts")
    funding = cross.depth.leaders.receipt_rows([row for doc in (later, quotes, leaders, json.loads(tail_data))
                                               for row in doc["new_exact_receipts"]])
    books = {}
    for name, tape in records.items():
        rows = REF.PARSE(pd.DataFrame(tape)).merge(funding, on=REF.KEYS, validate="one_to_one", how="left")
        long = rows.verdict.eq("LONG")
        if rows[["long_net_pct", "short_net_pct", "price_sign"]].isna().any(axis=None):
            raise ValueError("The threshold-matched comparison requires every actual minute and funding receipt")
        books[name] = rows.assign(net_pct=rows.long_net_pct.where(long, rows.short_net_pct), direction_hit=rows.price_sign.eq(np.where(long, 1., -1.)))
    for cohort, arms in report["independent"].items():
        fixed = books["pooled"].loc[books["pooled"].cohort.eq(cohort)]
        for name, sides in arms.items():
            trial = books[name].loc[books[name].cohort.eq(cohort) & books[name].probability.ge(TARGET)]
            for side, states in sides.items():
                control = fixed.loc[fixed.verdict.eq(side)]
                selected = (trial.loc[trial.verdict.eq(side)].sort_values(["probability", "contract"], ascending=[False, True])
                            .drop_duplicates("signal_at"))
                for state, comparison in states.items():
                    old = control if state == "all" else control.loc[control.market_regime.eq(state)]
                    new = selected if state == "all" else selected.loc[selected.market_regime.eq(state)]
                    absolute = comparison["at_55"]["specialist"]["funded"]
                    if len(new) != absolute["n"] or not np.isclose(new.net_pct.sum(), absolute["sum_net_pct"], rtol=0., atol=1.e-9):
                        raise ValueError("The recalculated 55-point admissions differ from the archived specialist outcomes")
                    comparison["same_count_as_specialist_55"] = at_55_matched_report(new, old)
    report["absolute_count_audit_as_of_kst"] = kst_now().isoformat()
    return report


def load_paper(parent_revision, path=PAPER_PLAN):
    if not path.is_file():
        return None
    pack = joblib.load(path)
    meta, models = pack["metadata"], pack["model_bytes"]
    digest = STUDY.proof_hash({key: value for key, value in meta.items() if key != "revision"})
    if (meta["revision"] != digest[:24] or sha256(models).hexdigest() != meta["models_sha256"]
            or meta["parent_revision"] != parent_revision or meta["method"] != PAPER_ARM or meta["mode"] != "paper_only"
            or meta["model_inputs"] != list(cross.FEATURES) or meta["calibration_floor"] != BASE.FLOOR):
        raise ValueError("The registered regime model must reproduce the designated paper study and pooled parent")
    return {"metadata": meta, **joblib.load(BytesIO(models))}


def paper_shorts(model, parent, ranked, nominees):
    supported = {item["contract"]: item["verdict"] for item in nominees if item["probability"] >= model["metadata"]["calibration_floor"]}
    offered = ranked.loc[ranked.contract.isin(supported)]
    if offered.empty:
        return []
    estimate = blend_predictions(offered, parent["raw_models"], model["specialists"])[PAPER_ARM]
    shorts = estimate.loc[estimate.price_down_probability.gt(estimate.price_up_probability)]
    if shorts.empty:
        return []
    inputs = offered.loc[shorts.index].assign(verdict="SHORT", original_direction=shorts.price_down_probability,
                                              original_hurdle=shorts.short_hurdle)
    scored = BASE.apply_adjustments(model["adjustment"], inputs, registration.METHOD)
    ranked = scored.assign(funded_score=scored.probability.where(scored.direction_probability.ge(.5)),
                           probability=shorts.price_down_probability * shorts.short_hurdle,
                           price_up_probability=shorts.price_up_probability, price_down_probability=shorts.price_down_probability,
                           incumbent_verdict=inputs.contract.map(supported))
    top = ranked.sort_values(["funded_score", "probability", "contract"], ascending=[False, False, True]).iloc[0]
    fields = ("contract", "ticker", "verdict", "probability", "price_up_probability", "price_down_probability", "incumbent_verdict")
    return [{**{key: top[key] for key in fields}, "funded_score": float(top.funded_score) if pd.notna(top.funded_score) else None}]


def register_paper_model(reference, models, known, previous, reproduced):
    if (previous["sources"] != reproduced["sources"] or previous["scores_sha256"] != reproduced["scores_sha256"]
            or STUDY.proof_hash(previous["independent_scores"]) != previous["scores_sha256"]):
        raise ValueError("Freeze only the specialist that reproduces every original independent comparison score")
    evidence = previous["independent"][REF.SEPARATE][PAPER_ARM]["SHORT"]["all"]
    matched = evidence["same_count_as_specialist_55"]
    if (not evidence["at_55"]["specialist"]["passes"] or matched["status"] != "compared" or not matched["omit_each_month"]
            or not all(month["net_delta_pct_points"] > 0. and month["losses_avoided"] > 0 for month in matched["omit_each_month"].values())):
        raise ValueError("Require aggregate holdout support at 55 and improvement at matched monthly trade counts before observation")
    parent = reference["metadata"]["revision"]
    stream = BytesIO()
    joblib.dump({"specialists": models, "adjustment": BASE.fit_adjustments(known, registration.METHOD)}, stream, compress=3)
    model_bytes = stream.getvalue()
    meta = {"registered_at_kst": kst_now().isoformat(), "parent_revision": parent, "method": PAPER_ARM, "mode": "paper_only",
            "model_inputs": list(cross.FEATURES), "calibration_floor": BASE.FLOOR,
            "study_scores_sha256": previous["scores_sha256"], "sources": previous["sources"], "models_sha256": sha256(model_bytes).hexdigest()}
    save_once(PAPER_PLAN, {"metadata": {**meta, "revision": STUDY.proof_hash(meta)[:24]}, "model_bytes": model_bytes})
    saved = load_paper(parent)
    if saved["metadata"]["study_scores_sha256"] != previous["scores_sha256"]:
        raise ValueError("A different prospective regime model is already registered")
    write_json(PAPER_RECEIPT, saved["metadata"])
    print("Prospective regime model registered", saved["metadata"]["revision"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-at-55", action="store_true", help="Reconcile an existing frozen study without refitting")
    mode.add_argument("--register-paper", action="store_true", help="Reproduce the study and freeze its model for new paper observations")
    args = parser.parse_args()
    if args.audit_at_55:
        write_json(OUT, reconcile_absolute_counts(json.loads(OUT.read_bytes())))
        return
    registered = registration.load()
    locked = json.loads(OUT.read_bytes()) if args.register_paper else None
    if args.register_paper and registered is not None:
        existing = load_paper(registered["metadata"]["revision"])
        if existing is not None:
            if existing["metadata"]["study_scores_sha256"] != locked["scores_sha256"]:
                raise ValueError("The existing paper model does not match the frozen study")
            write_json(PAPER_RECEIPT, existing["metadata"])
            return
    earlier, held, calibration, sources, settings = extremes.funded_books()
    fixed = registered
    if fixed is None or fixed["metadata"]["sources"] != {key: value for key, value in sources.items() if key != "extreme_2026_sha256"}:
        raise ValueError("Use the registered pooled model and the two reserved exact settlement sets")
    market = STUDY.PAYOFF.funded.market_history(kst_now(), start=cross.START)
    specialists, coverage = train_specialists(market, fixed["metadata"]["training"])
    tapes, universe = candidates(earlier, held, market, fixed["raw_models"], specialists)
    result = evaluate(tapes, calibration)
    for cohort, group in result["independent"].items():
        for name, sides in group.items():
            print(cohort, name, {side: {key: states["all"]["same_original_55_count"][key] for key in ("net_delta_pct_points", "losses_avoided")}
                                 for side, states in sides.items()}, flush=True)
    report = {**settings, **result, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": sources, "pooled_revision": fixed["metadata"]["revision"], "train_by_regime": coverage,
                     "universe": universe, "calibration_contracts": len(earlier), "validation_contracts": len(held),
                     "scope": "Train specialists on 2024 closed-price labels and blend with the pooled model using earlier market-clock "
                     "counts. Refit each score's funding adjustment on preceding 2025 receipts. Compare the same exact 2026 nominated "
                     "contracts, including funded receipts on the opposite side when a specialist flips the predicted price direction. "
                     "The 2026 cohorts were evaluated in other studies. Same-count diagnostics use the incumbent's original side; "
                     "the absolute 55 result uses the chosen side and one contract per side and clock."}
    if locked is None:
        write_json(OUT, reconcile_absolute_counts(report))
    else:
        known = tapes[PAPER_ARM].loc[monthly.position_boundary(tapes[PAPER_ARM], REF.START)]
        register_paper_model(fixed, specialists, known, locked, report)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
