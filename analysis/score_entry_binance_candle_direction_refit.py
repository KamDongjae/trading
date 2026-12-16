"""Retest the Binance price-direction model on more recent closed-candle outcomes."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_conditional_tail_walk as tails
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


BASE, ARCHIVE, REPLAY = tails.BASE, tails.ARCHIVE, tails.REPLAY
REF, STUDY, cross = BASE.REF, BASE.STUDY, BASE.cross
OUT = cross.OUT.with_stem("score_entry_binance_candle_direction_refit")
EARLIER = pd.Timestamp("2025-07-01")
REGISTERED, RECENT, POOLED = "registered_2024", "latest_12_months", "all_available_since_2024"
MODES = (REGISTERED, RECENT, POOLED)
PROBABILITIES = ("price_down_probability", "flat_probability", "price_up_probability")
INPUT_NAMES = ("cross_section_2025_exact", "cross_section_funded_calibration", "admission_walk",
               "cross_section_pair_rank", "followthrough_extension", "cross_section_fresh_holds", "cross_section_paper_registration")
FIELDS = [*REF.KEYS, "verdict", "probability", *PROBABILITIES, "signed_strength"]


def source_book():
    archived, _, terms, _ = ARCHIVE.sources()
    known, _ = tails.confidence.training_book()
    fresh, _ = tails.fresh_entries(terms)
    earlier = known.loc[known.signal_at.ge(EARLIER)]
    held = pd.concat([archived, fresh], ignore_index=True)
    book = pd.concat([earlier, held], ignore_index=True).sort_values(REF.KEYS, ignore_index=True)
    clocks = book[REF.CLOCK].drop_duplicates().sort_values("signal_at")
    paid_fields = ["long_net_pct", "short_net_pct", "price_sign"]
    if (book.duplicated(REF.KEYS).any() or book[paid_fields].isna().any(axis=None) or not clocks.signal_at.is_unique
            or clocks.timestamp.shift(-1).lt(clocks.complete_at).any()
            or not (earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all()
            or not held.signal_at.ge(REF.START).all()):
        raise ValueError("Use unique, non-overlapping clocks with both exact funded outcomes and a separate later calendar")
    parent = registration.load()
    if (parent["metadata"]["parent_revision"] != terms["revision"]
            or parent["metadata"] != json.loads(registration.RECEIPT.read_bytes())):
        raise ValueError("The baseline direction and cost heads must be the registered models")
    files = (OUT.parent / f"score_entry_binance_candle_{name}.json" for name in INPUT_NAMES)
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in files}
    return book, clocks, parent, terms, hashes


def direction_fit(panel, cutoff, start):
    sample = panel.loc[panel.signal_at.ge(start) & panel.complete_at.lt(cutoff)]
    price_change = sample.proxy_price_ratio - 1.
    labels = np.sign(price_change.where(price_change.abs().gt(cross.depth.RAW.FLAT_TOLERANCE), 0.))
    if set(labels) != {-1., 0., 1.}:
        raise ValueError("Each earlier fit needs all three realized physical price labels")
    weights = 1. / sample.groupby("signal_at").contract.transform("size")
    fitted = cross.model().fit(sample[list(cross.FEATURES)].astype("float32"), labels, sample_weight=weights / weights.mean())
    return fitted, {"start_kst": start.isoformat(), "fit_before_kst": cutoff.isoformat(),
                    "latest_label_end_kst": sample.complete_at.max().isoformat(), "contract_windows": len(sample),
                    "four_hour_clocks": sample.signal_at.nunique(),
                    "direction_labels": {str(int(sign)): int(n) for sign, n in labels.value_counts().items()}}


def quote_forecast(rows, fitted, costs):
    inputs = rows[list(cross.FEATURES)].astype("float32")
    probabilities = fitted.predict_proba(inputs)
    down, flat, up = probabilities.T
    longs = up >= down
    score = np.where(longs, up * costs["LONG"].predict_proba(inputs)[:, 1], down * costs["SHORT"].predict_proba(inputs)[:, 1])
    if not (np.allclose(probabilities.sum(axis=1), 1., rtol=0., atol=1.e-10)
            and np.isfinite(score).all() and np.all(score <= np.maximum(up, down))):
        raise ValueError("The score must use a feasible chance of the stronger physical price direction")
    return rows.assign(verdict=np.where(longs, "LONG", "SHORT"), price_down_probability=down, flat_probability=flat,
                       price_up_probability=up, probability=score, signed_strength=up - down)


def forecasts(book, clocks, parent):
    market = STUDY.PAYOFF.funded.market_history(kst_now(), start=cross.START)
    # The dense loader also looks up a reserved contract. Use a 2026 marker outside both fit windows.
    raw, _ = cross.dense.closed_features(book.iloc[[-1]], label_from=cross.START, label_before=REF.START,
                                        supplemental=cross.measurements, include_price_ratio=True)
    panel = cross.design(raw, market)
    features = STUDY.FRESH.score_features(book.iloc[:0], clocks[REF.CLOCK], since=EARLIER, supplemental=cross.measurements)
    inputs = cross.design(features, market).set_index(REF.KEYS)[list(cross.FEATURES)]
    offered = book[REF.KEYS].join(inputs, on=REF.KEYS, validate="one_to_one")
    if not pd.MultiIndex.from_frame(offered[REF.KEYS]).isin(inputs.index).all() or offered[list(cross.FEATURES)].isna().all(axis=1).any():
        raise ValueError("Rebuild each nominee using the full, closed, contemporaneous contract cross-section")
    registered, costs = parent["raw_models"]
    rated = {REGISTERED: quote_forecast(offered, registered, costs)}
    amounts = ["probability", "price_up_probability", "price_down_probability"]
    if not (rated[REGISTERED].verdict.equals(book.verdict) and np.allclose(rated[REGISTERED][amounts], book[amounts], atol=1.e-10, rtol=0.)):
        raise ValueError("The comparison must reproduce each registered direction and score on the original candidates")
    folds, receipts = {mode: [] for mode in MODES[1:]}, {}
    for cutoff, end in ((EARLIER, REF.START), (REF.START, book.signal_at.max() + pd.Timedelta(hours=1))):
        future = offered.loc[offered.signal_at.ge(cutoff) & offered.signal_at.lt(end)]
        starts = (cutoff - pd.DateOffset(months=12), cross.START)
        notes = {}
        for mode, start in zip(MODES[1:], starts, strict=True):
            fitted, notes[mode] = direction_fit(panel, cutoff, start)
            folds[mode].append(quote_forecast(future, fitted, costs))
            print(cutoff.date(), mode, notes[mode]["contract_windows"], "training labels", len(future), "forecasts", flush=True)
        receipts[cutoff.isoformat()] = notes
    rated.update({mode: pd.concat(parts).sort_index() for mode, parts in folds.items()})
    return {mode: cross.RECORD(rows, FIELDS) for mode, rows in rated.items()}, receipts


def attach_outcomes(book, sealed):
    for mode, rows in sealed.items():
        forecast = pd.DataFrame(rows)
        forecast["signal_at"] = pd.to_datetime(forecast.signal_at, format="ISO8601")
        if (not forecast[REF.KEYS].equals(book[REF.KEYS])
                or not forecast.verdict.eq(np.where(forecast.signed_strength.ge(0.), "LONG", "SHORT")).all()):
            raise ValueError("Settlement must keep each original contract and match score direction to signed strength")
        shared = book.drop(columns=list(set(book.columns).intersection(FIELDS).difference(REF.KEYS)))
        trial = shared.join(forecast.drop(columns=REF.KEYS), validate="one_to_one")
        long = trial.verdict.eq("LONG")
        yield mode, trial.assign(direction_hit=trial.price_sign.eq(np.where(long, 1., -1.)),
                                 net_pct=trial.long_net_pct.where(long, trial.short_net_pct))


def direction_stats(rows):
    won = rows.net_pct.gt(0.)
    target = np.equal.outer(rows.price_sign.to_numpy(), (-1., 0., 1.))
    forecast = rows[list(PROBABILITIES)].to_numpy()
    return {"priced": len(rows), "hits": int(rows.direction_hit.sum()),
            "right_direction_without_net_win": int((rows.direction_hit & ~won).sum()),
            "brier_three_way": float(np.square(forecast - target).sum(axis=1).mean()) if len(rows) else None,
            "score_strength_aligned": int(rows.verdict.eq(np.where(rows.signed_strength.ge(0.), "LONG", "SHORT")).sum()),
            "funded": observed_target(rows.net_pct)}


def comparison(fixed, trial):
    actual = REPLAY.robust_comparison(fixed, trial)
    before, after = int(fixed.direction_hit.sum()), int(trial.direction_hit.sum())
    monthly = trial.groupby("block_start").direction_hit.sum() - fixed.groupby("block_start").direction_hit.sum()
    paired = {}
    if fixed.index.equals(trial.index) or (fixed.index.is_unique and trial.index.is_unique and fixed.index.difference(trial.index).empty):
        aligned = fixed.loc[trial.index]
        hit = trial.direction_hit.astype(int) - aligned.direction_hit.astype(int)
        paired = {"direction_changes": int(trial.verdict.ne(aligned.verdict).sum()),
                  "corrected": int(hit.gt(0).sum()), "broken": int(hit.lt(0).sum())}
    return {**actual, **paired, "fixed_direction_hits": before, "trial_direction_hits": after,
            "passes": bool(actual["passes"] and after > before and (after - before - monthly).gt(0).all())}


def summarize(fixed, trial):
    controls = REPLAY.entries(fixed)
    admitted = REPLAY.entries(trial)
    comparable = REPLAY.matched_entries(fixed, trial, strata=REPLAY.GROUPS)
    return {"all_fixed_contracts": direction_stats(trial),
            "same_original_55_entries": comparison(controls, trial.loc[controls.index]),
            "trial_at_55": direction_stats(admitted),
            "matched_at_55": comparison(*comparable)}


def scopes(rows):
    for state in tails.confidence.REGIMES:
        for side in cross.SIDES:
            yield f"{state}/{side}", rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side)]


def derive_routes(earlier):
    base = earlier[REGISTERED]
    results, routes = {}, {}
    for context, group in scopes(base):
        checks = {mode: summarize(group, frame.loc[group.index]) for mode, frame in earlier.items()}
        results[context] = checks
        passing = {mode: result["same_original_55_entries"]["net_delta_pct_points"] for mode, result in checks.items()
                   if result["same_original_55_entries"]["passes"]}
        routes[context] = max(passing, key=passing.get, default=REGISTERED)
    return results, routes


def main():
    book, clocks, parent, terms, hashes = source_book()
    print("Verified exact funded forecast windows", len(book), "across", len(clocks), "clocks", flush=True)
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else None
    if report is None:
        with threadpool_limits(limits=2):
            sealed, receipts = forecasts(book, clocks, parent)
        report = {**terms, "status": "forecasts_sealed", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
                  "model_revision": parent["metadata"]["revision"], "plan": sealed, "plan_sha256": STUDY.proof_hash(sealed),
                  "training": receipts, "scope": ("Refit only the physical, three-class four-hour price direction on closed hourly "
                  "candle proxies available before July 2025 or January 2026. Keep the original costs model for both arms. "
                  "Compare exact market prices and fee-, slippage- and funding-adjusted cashflows on the same nominees. "
                  "Earlier exact outcomes may select a refit by market and original direction. Use only pre-2026 data for "
                  "the final model and keep the 2026 outcomes separate from training and selection.")}
        write_json(OUT, report)
    if (report["sources"] != hashes or report["model_revision"] != parent["metadata"]["revision"]
            or report["plan_sha256"] != STUDY.proof_hash(report["plan"]) or any(report[key] != val for key, val in terms.items())):
        raise ValueError("Reconcile the frozen plan with the registered costs and the original funded forecasts")
    earlier = book.signal_at.lt(REF.START)
    frames = dict(attach_outcomes(book, report["plan"]))
    learning = {mode: frame.loc[earlier] for mode, frame in frames.items()}
    prior, routes = derive_routes(learning)
    if report.get("routes_sealed_from_2025", routes) != routes:
        raise ValueError("Independent 2026 outcomes cannot update any of the earlier route decisions")
    write_json(OUT, {**report, "status": "routes_sealed", "routes_sealed_from_2025": routes})
    held = {mode: frame.loc[~earlier] for mode, frame in frames.items()}
    baseline = held[REGISTERED]
    held["earlier_selected"] = pd.concat([held[routes[context]].loc[group.index] for context, group in scopes(baseline)]).sort_index()
    if not held["earlier_selected"].index.equals(baseline.index):
        raise ValueError("The prior rules must cover every independently priced nominee")
    independent = {}
    groups = {"all": baseline, **dict(tuple(baseline.groupby("cohort"))), **dict(scopes(baseline))}
    for scope, rows in groups.items():
        independent[scope] = {mode: summarize(rows, frame.loc[rows.index]) for mode, frame in held.items()}
    proof = {"prior_cases": int(earlier.sum()), "held_cases": len(baseline),
             "earlier_2025_all": {mode: summarize(learning[REGISTERED], frame) for mode, frame in learning.items()},
             "earlier_2025_by_context": prior, "independent_2026": independent}
    write_json(OUT, {**report, "status": "historical_validation", "routes_sealed_from_2025": routes,
                     "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof)})
    for mode, result in independent["all"].items():
        direction, same = result["all_fixed_contracts"], result["same_original_55_entries"]
        print(mode, direction["hits"], "/", direction["priced"], "actual directions;",
              same["trial"]["wins"], "/", same["trial"]["n"], "paid fixed-budget wins;",
              "net", round(same["net_delta_pct_points"], 3), "pp", flush=True)


if __name__ == "__main__":
    main()
