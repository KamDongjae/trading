"""Test a fully refreshed four-hour model on contracts outside the old score support."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_vintage_contract_selection as earlier
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


confirmation, vintage, BASE, REF, STUDY, cross = earlier.confirmation, earlier.vintage, earlier.BASE, earlier.REF, earlier.STUDY, earlier.cross
OUT = earlier.OUT.with_stem("score_entry_binance_candle_refitted_candidate_pool")
MODELS = OUT.parent / ".cache/binance_refitted_candidate_pool.joblib"
RECEIPTS = OUT.parent / ".cache/binance_refitted_candidate_pool_receipts.json"
RAW, TIGHT, WIDE, TWO_SIDED = "registered", "refit_original_support", "refit_wide_same_side", "refit_wide_two_sided"
ARMS = (RAW, TIGHT, WIDE, TWO_SIDED)
FIELDS = [*cross.FIELDS, "original_score_on_selected_side", "original_direction", "selection_model"]


def inputs():
    model, terms, controls, stored, hashes, anchor = earlier.source_book()
    raw = earlier.OUT.read_bytes()
    previous = json.loads(raw)
    prior = earlier.verified_plan(previous, terms, controls, hashes, anchor)
    from_comparison = previous["evidence"]
    if (previous["status"] != "historical_validation"
            or STUDY.proof_hash(from_comparison) != previous["evidence_sha256"]
            or from_comparison["settled_choice_win_upper_bound"]["all"]["remaining_wins_needed_even_with_hindsight"] <= 0):
        raise ValueError("The original dated comparison must establish the known candidate-pool limit")
    earlier.merge_receipts(stored, previous["new_exact_receipts"])
    return (model, terms, controls, stored, {**hashes, earlier.OUT.name: sha256(raw).hexdigest()},
            anchor, prior, from_comparison)


def fit_pool(model, market, marker_clock, hashes, training):
    if not MODELS.is_file():
        marker = marker_clock.assign(contract="BTCUSDT")
        candles, _ = cross.dense.closed_features(marker, label_from=cross.START, label_before=REF.START,
                                                supplemental=cross.measurements, include_price_ratio=True)
        panel = cross.design(candles, market)
        latest = panel.complete_at.max().isoformat()
        if (len(panel) != training["contract_windows"] or latest != training["latest_label_end_kst"]
                or panel.signal_at.nunique() != training["four_hour_clocks"] or not panel.complete_at.lt(REF.START).all()):
            raise ValueError("Reproduce the original full 2024–2025 direction population for the joint refit")
        print("Fitting physical direction and both cost-clearance models on", len(panel), "closed market labels", flush=True)
        joint = cross.fit(panel, before=REF.START)
        blob = BytesIO()
        joblib.dump(joint, blob, compress=3)
        material = blob.getvalue()
        confirmation.save_once(MODELS, {"source_hashes": hashes, "raw_revision": model["metadata"]["revision"],
            "trained_before_kst": REF.START.isoformat(), "training": training, "sha256": sha256(material).hexdigest(),
            "model_bytes": material})
    saved = joblib.load(MODELS)
    material = saved["model_bytes"]
    if (saved["source_hashes"] != hashes or saved["raw_revision"] != model["metadata"]["revision"]
            or saved["trained_before_kst"] != REF.START.isoformat() or saved["training"] != training
            or saved["sha256"] != sha256(material).hexdigest()):
        raise ValueError("The joint direction and cost model must use the frozen pre-2026 inputs")
    return joblib.load(BytesIO(material)), saved["sha256"]


def top_at_55(fixed, offered):
    admitted = offered.loc[offered.probability.ge(TARGET)]
    proposed = (admitted.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
                .drop_duplicates("signal_at"))
    fallback = fixed.loc[~fixed.signal_at.isin(proposed.signal_at)]
    return pd.concat([proposed, fallback], ignore_index=True).sort_values("signal_at", ignore_index=True)


def nominees(raw, refreshed, controls, incumbent_model):
    keys = [*REF.KEYS, "verdict", "market_regime"]
    original = (raw.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
                .drop_duplicates("signal_at").reset_index(drop=True))
    if not original[keys].equals(controls[keys]) or not np.allclose(original.probability, controls.probability, atol=1.e-10, rtol=0.):
        raise ValueError("The closed-candle re-score must reproduce every original nominee before offering new choices")
    _, old_cost = incumbent_model
    features = raw[list(cross.FEATURES)].astype("float32")
    old_long = raw.price_up_probability * old_cost["LONG"].predict_proba(features)[:, 1]
    old_short = raw.price_down_probability * old_cost["SHORT"].predict_proba(features)[:, 1]
    new_long = refreshed.verdict.eq("LONG")
    original_long = raw.verdict.eq("LONG")
    same_clock = refreshed.signal_at.map(controls.set_index("signal_at").verdict)
    new = refreshed.assign(original_score_on_selected_side=old_long.where(new_long, old_short),
                           original_direction=raw.verdict, selection_model="refitted_through_2025")
    fixed = original.assign(original_score_on_selected_side=original.probability, original_direction=original.verdict, selection_model=RAW)
    same_direction = new.loc[new.verdict.eq(same_clock)]
    older_support = same_direction.loc[same_direction.original_score_on_selected_side.ge(BASE.FLOOR)
                                       & same_direction.verdict.eq(same_direction.original_direction)]
    if not np.allclose(raw.probability, old_long.where(original_long, old_short), atol=1.e-10, rtol=0.):
        raise ValueError("Recover both prior funded scores from the original price and cost models")
    return {RAW: fixed, TIGHT: top_at_55(fixed, older_support),
            WIDE: top_at_55(fixed, same_direction), TWO_SIDED: top_at_55(fixed, new)}


def prepare(model, terms, controls, hashes, anchor, previous):
    observed = kst_now()
    market = STUDY.PAYOFF.funded.market_history(observed, start=cross.START)
    calendar = controls[[*REF.CLOCK, "cohort"]]
    training = anchor["training"][confirmation.refit.POOLED]
    with threadpool_limits(limits=2):
        fitted, model_hash = fit_pool(model, market, controls.iloc[[-1]][REF.CLOCK], hashes, training)
        raw = STUDY.FRESH.score_features(calendar.iloc[:0].assign(contract=""), calendar[REF.CLOCK], since=REF.START,
                                         supplemental=cross.measurements)
        featured = cross.design(raw, market).drop(columns="cohort").merge(calendar[["signal_at", "cohort"]],
                                                                         on="signal_at", validate="many_to_one")
        original = cross.rate_candidates(model["raw_models"], featured)
        refreshed = cross.rate_candidates(fitted, featured)
        choices = nominees(original, refreshed, controls, model["raw_models"])
    plan = {mode: cross.RECORD(frame, FIELDS) for mode, frame in choices.items()}
    note = {"original_clocks": len(controls), "screened_contracts": len(featured), "fitted_training": training,
            "older_ceiling": previous["settled_choice_win_upper_bound"]["all"]}
    report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": hashes,
              "model_sha256": model_hash, "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "design": note}
    write_json(OUT, report)
    return report


def verify(report, terms, controls, hashes):
    if (report["sources"] != hashes or any(report[key] != value for key, value in terms.items())
            or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]):
        raise ValueError("Use the frozen expanded pool and unchanged original execution terms")
    fields = [*REF.CLOCK, "cohort"]
    arms = {mode: REF.PARSE(pd.DataFrame(report["plan"][mode])) for mode in ARMS}
    incumbent = controls.reset_index(drop=True)
    for mode, rows in arms.items():
        aligned = np.where(rows.price_up_probability.ge(rows.price_down_probability), "LONG", "SHORT")
        support = rows.price_up_probability.where(rows.verdict.eq("LONG"), rows.price_down_probability)
        if (not rows[fields].equals(incumbent[fields]) or not rows.probability.between(TARGET, support).all()
                or not rows.verdict.eq(aligned).all() or (mode != TWO_SIDED and not rows.verdict.equals(incumbent.verdict))):
            raise ValueError("Every new nominee must keep its clock and four-hour terms and have a coherent side and score")
    if (not arms[RAW].contract.equals(incumbent.contract)
            or not arms[TIGHT].original_score_on_selected_side.ge(BASE.FLOOR).all()
            or not np.allclose(arms[RAW].probability, incumbent.probability, atol=1.e-10, rtol=0.)):
        raise ValueError("The old score-support arm and control must retain their original identity")
    return arms


def replacement_costs(reference, trial):
    complete = reference.net_pct.notna() & trial.net_pct.notna()
    fixed, chosen = reference.loc[complete], trial.loc[complete]
    changed = chosen.contract.ne(fixed.contract) | chosen.verdict.ne(fixed.verdict)
    gain = chosen.net_pct - fixed.net_pct
    breakdown = {}
    below = chosen.original_score_on_selected_side.lt(BASE.FLOOR)
    for label, subset in (("old_support", changed & ~below), ("below_old_support", changed & below),
                          ("direction_switched", chosen.verdict.ne(fixed.verdict))):
        breakdown[label] = {"positions": int(subset.sum()), "original_wins": int(fixed.loc[subset].net_pct.gt(0.).sum()),
                            "replacement_wins": int(chosen.loc[subset].net_pct.gt(0.).sum()),
                            "net_delta_pct_points": float(gain.loc[subset].sum())}
    adverse = gain.loc[changed & gain.lt(0.)].nsmallest(3)
    breakdown["largest_adverse_replacements"] = cross.RECORD(chosen.loc[adverse.index, REF.KEYS].assign(
        original_contract=fixed.loc[adverse.index, "contract"], original_side=fixed.loc[adverse.index, "verdict"],
        new_side=chosen.loc[adverse.index, "verdict"], original_net_pct=fixed.loc[adverse.index, "net_pct"],
        replacement_net_pct=chosen.loc[adverse.index, "net_pct"], net_delta_pct_points=adverse),
        [*REF.KEYS, "original_contract", "original_side", "new_side", "original_net_pct", "replacement_net_pct", "net_delta_pct_points"])
    breakdown["net_delta_without_largest_adverse_replacement_pct_points"] = float(gain.sum() - adverse.iloc[0]) if len(adverse) else float(gain.sum())
    return breakdown


def evaluate(report, choices, older, stored):
    known = stored.copy()
    earlier.merge_receipts(known, report.get("new_exact_receipts", []))
    required = {key for table in choices.values() for key in table[REF.KEYS].itertuples(index=False, name=None)}
    carried = [known[key] for key in sorted(required.intersection(known))]
    exact, coverage, new = cross.depth.price_plans(report, choices, carried, all_choices=True, cache=RECEIPTS)
    earlier.merge_receipts(known, new)
    priced_new = [known[key] for key in sorted(required.intersection(known).difference(stored))]
    available = cross.depth.leaders.receipt_rows(list(known.values()))
    paid = earlier.price_first.depth.price_choices(choices, exact)
    past = earlier.price_first.depth.price_choices({mode: rows.reset_index(drop=True) for mode, rows in older.items()}, available)
    incumbent = paid[RAW]
    groups = {"all": incumbent, **dict(vintage.refit.scopes(incumbent)),
              **{f"calendar/{name}": group for name, group in incumbent.groupby("cohort", sort=True)}}
    tests = {}
    for label, group in groups.items():
        tests[label] = {}
        for mode in ARMS[1:]:
            chosen = paid[mode].loc[group.index]
            proof = earlier.compare(group, chosen)
            tests[label][mode] = {**proof, "below_old_score_support": int(chosen.original_score_on_selected_side.lt(BASE.FLOOR).sum()),
                                  "new_model_selected_clocks": int(chosen.selection_model.ne(RAW).sum())}
    combined = {RAW: incumbent, **{mode: rows for mode, rows in past.items() if mode != earlier.CONTROL},
                **{mode: rows for mode, rows in paid.items() if mode != RAW}}
    ceiling = {label: earlier.paid_win_upper_bound(group, combined) for label, group in groups.items()}
    facts = {"comparisons": tests, "broader_paid_win_upper_bound": ceiling,
             "replacement_costs": {mode: replacement_costs(incumbent, paid[mode]) for mode in ARMS[1:]}}
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
                     "quote_coverage": {**coverage, "verified_receipts_in_plan": len(exact)}, "new_exact_receipts": priced_new,
                     "evidence": facts, "evidence_sha256": STUDY.proof_hash(facts),
                     "scope": ("Refit both price direction and conditional cost clearance on 2024–2025 closed-hour price proxies. "
                               "Keep the original four-hour clocks and modeled fees, slippage and exact funding. Compare refitted "
                               "55-point nominations within the old 52.5-point support, across all liquid contracts for the original "
                               "side, and across both sides. Keep the original nominee if a rule finds no qualifying alternative. "
                               "Freeze every choice before new minute and funding receipts. The combined hindsight bound covers "
                               "only the verified old and new choices, not unpriced contracts.")})
    for mode, row in tests["all"].items():
        print(mode, row["trial"]["wins"], "/", row["trial"]["n"], "paid, delta", round(row["net_delta_pct_points"], 3),
              "pp, changed", row["different_contracts"], "below old support", row["below_old_score_support"], flush=True)
    print("New exact receipts", len(priced_new), "missing", coverage["missing_exact"], "broader bound", ceiling["all"], flush=True)


def run():
    model, terms, controls, stored, hashes, anchor, older, previous = inputs()
    current = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(model, terms, controls, hashes, anchor, previous)
    choices = verify(current, terms, controls, hashes)
    evaluate(current, choices, older, stored)


if __name__ == "__main__":
    run()
