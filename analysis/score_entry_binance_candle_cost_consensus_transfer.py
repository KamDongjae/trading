"""Transfer the frozen cost-consensus rule to other exact Binance hold calendars."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_volatility_cost_clearance as clearance
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, REPLAY = clearance.REF, clearance.STUDY, clearance.REPLAY
CROSS = clearance.ordered.refit.cross
OUT = clearance.OUT.with_stem("score_entry_binance_candle_cost_consensus_transfer")
CACHE = OUT.parent / ".cache/binance_cost_consensus_transfer_receipts.json"
ARCHIVES = {
    "expanded_training_holdout": "nominees",
    "capacity_confirmation": "forecasts",
    "frozen_down_short_confirmation": "registered",
    "cross_section_fresh_holds": "forecasts",
    "local_veto_pending_confirmation": "offered",
    "up_short_variance_confirmation": "offered",
    "up_short_variance_extension": "new_offers",
}
METHODS = (clearance.ordered.RAW, clearance.ordered.CONTROL, clearance.GUARDED)
FIELDS = [*REF.CLOCK, "ticker", "contract", "cohort", "verdict", "probability", *clearance.ordered.refit.PROBABILITIES,
          "signed_strength"]
PAID = ["long_net_pct", "short_net_pct", "long_funding_pct", "price_sign"]


def source_book(path, terms):
    material = path.read_bytes()
    report = json.loads(material)
    if (report["status"] not in ("historical_validation", "settled") or any(report[key] != value for key, value in terms.items())
            or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]
            or ("evidence_sha256" in report and STUDY.proof_hash(report["evidence"]) != report["evidence_sha256"])):
        raise ValueError(f"{path.name} must retain its original forecasts and modeled execution")
    return report, sha256(material).hexdigest()


def reserve(held, terms):
    exclusions = [held[REF.WINDOW]]
    sources, receipts = {}, []
    for path in clearance.ordered.TRANSFER_ARCHIVES.values():
        report, sources[path.name] = source_book(path, terms)
        exclusions.append(REF.PARSE(pd.DataFrame(report["plan"]["clocks"]))[REF.WINDOW])
        receipts.extend(report["new_exact_receipts"])
    blocked = pd.concat(exclusions, ignore_index=True).drop_duplicates()
    calendars, availability = [], {}
    for label, key in ARCHIVES.items():
        path = OUT.with_stem(f"score_entry_binance_candle_{label}")
        archive, sources[path.name] = source_book(path, terms)
        rated = REF.PARSE(pd.DataFrame(archive["plan"][key]))
        if (not rated.timestamp.eq(rated.signal_at + STUDY.ROTATION.ENTRY).all()
                or not rated.complete_at.eq(rated.timestamp + STUDY.ROTATION.HOLD).all()
                or not rated.verdict.eq(np.where(rated.price_up_probability.ge(rated.price_down_probability), "LONG", "SHORT")).all()
                or rated.signal_at.lt(REF.START).any() or rated.duplicated(REF.KEYS).any()):
            raise ValueError(f"{label} must use the original model direction and signal timing")
        leaders = REPLAY.entries(rated, cut=0.).sort_values("timestamp").assign(cohort=label)
        usable = REF.TOP.balanced.without_overlap(leaders, blocked)
        if usable.timestamp.shift(-1).lt(usable.complete_at).any():
            raise ValueError(f"{label} overlaps its own previously reserved entry slots")
        availability[label] = {"initial_leaders": len(leaders), "outside_previous_windows": len(usable),
                               "by_regime": usable.market_regime.value_counts().to_dict()}
        calendars.append(usable)
        blocked = pd.concat([blocked, usable[REF.WINDOW]], ignore_index=True)
        receipts.extend(archive["new_exact_receipts"])
    rows = pd.concat(calendars, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    if rows.empty or not rows.signal_at.is_unique or rows.timestamp.shift(-1).lt(rows.complete_at).any():
        raise ValueError("The validation must retain distinct non-overlapping four-hour opportunities")
    return rows, receipts, availability, sources


def make_plan(earlier, offered, parent):
    keys = [*REF.KEYS, "ticker"]
    candidates = pd.concat([earlier[keys], offered[keys]], ignore_index=True).drop_duplicates()
    directory = STUDY.ROTATION.ARCHIVE.ROOT / "history_binance"
    vol = clearance.volatility(candidates, directory, parent["round_trip_cost_pct"])
    measured = candidates.assign(volatility_scale=vol, volatility_supported=vol.notna()).set_index(keys)
    earlier = clearance.with_volatility(earlier, measured)
    offered = clearance.with_volatility(offered, measured)
    fitted = clearance.fit(earlier, REF.START)
    if fitted[-1] != parent["frozen_fit"]:
        raise ValueError("The pre-2026 volatility model must exactly reproduce the earlier frozen fit")
    prepared = REPLAY.attach_prior(offered)
    long = prepared.verdict.eq("LONG")
    physical = prepared.price_up_probability.where(long, prepared.price_down_probability)
    if not physical.gt(0.).all() or not prepared.probability.between(0., physical + 1.e-10).all():
        raise ValueError("An archived cost forecast cannot exceed its physical direction probability")
    prepared = prepared.assign(original_hurdle=prepared.probability.div(physical).clip(0., 1.),
                               flat_probability=prepared.original_flat,
                               signed_strength=prepared.price_up_probability - prepared.price_down_probability)
    variants = {clearance.ordered.RAW: prepared, **clearance.predict(prepared, fitted, REF.START)}
    return {key: CROSS.RECORD(variants[key], FIELDS) for key in METHODS}, int(prepared.volatility_supported.sum())


def settle(report, archive_receipts):
    planned = {label: REF.PARSE(pd.DataFrame(raw)) for label, raw in report["plan"].items()}
    exact = CROSS.depth.leaders.receipt_rows([*archive_receipts, *report.get("new_exact_receipts", [])])
    conflicts = exact.groupby(REF.KEYS)[PAID]
    if ((conflicts.max() - conflicts.min()).abs() > 1.e-8).any(axis=None):
        raise ValueError("Reused quotes disagree on the original contract or funded outcome")
    existing = CROSS.RECORD(exact.drop_duplicates(REF.KEYS), [*REF.KEYS, *PAID])
    admitted = {name: REPLAY.entries(rows, cut=TARGET) for name, rows in planned.items()}
    priced, coverage, added = CROSS.depth.price_plans(report, admitted, existing, all_choices=True, cache=CACHE)
    data = {}
    for method, book in admitted.items():
        filled = book.merge(priced, on=REF.KEYS, how="left", validate="one_to_one")
        long = filled.verdict.eq("LONG")
        data[method] = filled.assign(net_pct=filled.long_net_pct.where(long, filled.short_net_pct),
                                     direction_hit=filled.price_sign.eq(np.where(long, 1., -1.)))
    return planned, data, coverage, added


def attribution(rows):
    verified = rows.dropna(subset=PAID)
    correct = verified.direction_hit
    won = verified.net_pct.gt(0.)
    other_side = verified.long_net_pct.where(verified.verdict.eq("SHORT"), verified.short_net_pct)
    return {"selected_price_wrong": int((~correct & verified.price_sign.ne(0.)).sum()),
            "flat_price": int(verified.price_sign.eq(0.).sum()),
            "correct_price_but_no_net_win": int((correct & ~won).sum()),
            "at_least_one_profitable_side": int((won | other_side.gt(0.)).sum()),
            "opposite_side_at_same_clocks_diagnostic": observed_target(other_side)}


def evaluate(planned, admitted):
    windows = planned[clearance.ordered.RAW]
    contexts = {"all": windows, **dict(clearance.ordered.refit.scopes(windows))}
    contexts.update({f"source/{key}": group for key, group in windows.groupby("cohort")})
    results = {}
    for label, group in contexts.items():
        paid = {key: book.loc[book.signal_at.isin(group.signal_at)] for key, book in admitted.items()}
        proof = {key: {"admitted": len(book), "missing": int(book.net_pct.isna().sum()), "actual": observed_target(book.net_pct),
                       "physical_direction_hits": int(book.direction_hit.sum()), "attribution": attribution(book)}
                 for key, book in paid.items()}
        if not any(row["missing"] for row in proof.values()):
            trial = paid[clearance.GUARDED]
            proof["equal_count"] = {control: REPLAY.robust_comparison(
                *REPLAY.matched_entries(book, trial, strata=REPLAY.GROUPS)) for control, book in paid.items()
                if control != clearance.GUARDED}
        results[label] = proof
    return results


def main():
    earlier, held, terms, initial = clearance.archived.inputs()
    parent, fingerprint = source_book(clearance.OUT, terms)
    offered, prior_receipts, availability, sources = reserve(held, terms)
    plan, supported = make_plan(earlier, offered, parent)
    print("Distinct reserved opportunities:", len(offered), "with closed volatility:", supported, flush=True)
    initial = {**terms, "status": "sealed_before_quoting", "observed_at_kst": kst_now().isoformat(),
        "sources": {**initial, **sources, clearance.OUT.name: fingerprint}, "available": availability,
        "prior_guarded_seal_sha256": parent["seal_sha256"], "volatility_supported": supported,
        "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if any(report[key] != initial[key] for key in (*terms, "sources", "plan", "seal_sha256")):
            raise ValueError("Only quote the original transfer plan at the fixed floor")
    else:
        report = initial
        write_json(OUT, report)
    planned, priced, coverage, added = settle(report, prior_receipts)
    proof = evaluate(planned, priced)
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
        "new_exact_receipts": [*report.get("new_exact_receipts", []), *added], "funding_coverage": coverage,
        "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
        "scope": "Repeat the frozen 55-point cost-consensus rule on original nominations from seven other pre-priced study "
                 "calendars. Exclude any holding time overlapping the primary development tape or the two earlier transfer "
                 "schedules. Preserve the original raw direction and rank; prefer the listed calendar order for overlapping "
                 "holds before inspecting funded returns. Price every candidate admitted by any arm, with identical costs "
                 "and no refit or cutoff selection. These are historical comparisons independent of this rule's development."})
    for name in METHODS:
        stats = proof["all"][name]
        result = stats["actual"]
        print(name, result["wins"], "/", result["n"], round(result["sum_net_pct"], 2), "net pts;",
              stats["missing"], "missing", flush=True)


if __name__ == "__main__":
    main()
