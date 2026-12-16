"""Test earlier-calibrated Binance nomination on the same four-hour clock and side."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_capacity_confirmation as confirmation
import score_entry_binance_candle_cross_section_price_first as price_first
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


vintage, BASE, REF, REPLAY, STUDY, cross = confirmation.vintage, confirmation.BASE, confirmation.REF, confirmation.REPLAY, confirmation.STUDY, confirmation.cross
OUT = confirmation.OUT.with_stem("score_entry_binance_candle_vintage_contract_selection")
CACHE = OUT.parent / ".cache/binance_vintage_contract_selection_receipts.json"
CONTROL, EXACT, VINTAGE, GUARDED = "registered", "exact_cost_calibration", "vintage_calibration", "vintage_gain_one_point"
ARMS = (CONTROL, EXACT, VINTAGE, GUARDED)
GAIN = .01
FIELDS = [*cross.FIELDS, "calibrated_score", "raw_score", "context_score"]


def receipt_key(row):
    return pd.Timestamp(row["signal_at"]), row["contract"]


def merge_receipts(tape, rows):
    for receipt in rows:
        identity = receipt_key(receipt)
        previous = tape.get(identity)
        if previous is not None and any(not np.isclose(previous[amount], receipt[amount], rtol=0., atol=1.e-9)
                                        for amount in ("long_net_pct", "short_net_pct", "price_sign")):
            raise ValueError("Archived settlements for one contract clock disagree")
        tape[identity] = receipt


def source_book():
    model, terms, _, expected, receipts = price_first.sources()
    reports = {
        "original": (price_first.OUT, price_first.OUT.read_bytes()),
        "confirmation": (confirmation.OUT, confirmation.OUT.read_bytes()),
    }
    original, new = (json.loads(data) for _, data in reports.values())
    for report in (original, new):
        if (report["status"] != "historical_validation" or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]
                or STUDY.proof_hash(report["evidence"]) != report["evidence_sha256"]
                or any(report[key] != val for key, val in terms.items())):
            raise ValueError("The reference clocks must have their original sealed forecasts and exact costs")
    original_candidates = REF.PARSE(pd.DataFrame(original["plan"][CONTROL]))
    identities = [*REF.KEYS, "verdict"]
    if not original_candidates[identities].reset_index(drop=True).equals(expected[identities].reset_index(drop=True)):
        raise ValueError("The earlier forecast archive must reproduce the original registered candidates")
    fresh = REPLAY.entries(REF.PARSE(pd.DataFrame(new["plan"]["forecasts"])))
    controls = pd.concat([expected.loc[expected.signal_at.ge(REF.START), cross.FIELDS], fresh[cross.FIELDS]], ignore_index=True)
    controls = controls.sort_values("signal_at", ignore_index=True)
    if (not controls.signal_at.is_unique or controls.timestamp.shift(-1).lt(controls.complete_at).any()
            or not controls.probability.ge(TARGET).all()):
        raise ValueError("Same-side nomination requires one non-overlapping registered entry per clock")
    price_tape = {}
    merge_receipts(price_tape, receipts)
    for report, fields in ((original, ("held_new_receipts",)), (new, ("new_exact_receipts",))):
        for key in fields:
            merge_receipts(price_tape, report[key])
    hashes = {path.name: sha256(data).hexdigest() for path, data in reports.values()}
    return model, terms, controls, price_tape, hashes, new


def first_per_clock(rows, rank):
    fills = ["signal_at", rank] if rank == "raw_score" else ["signal_at", rank, "raw_score"]
    order = [True] + [False] * (len(fills) - 1)
    return (rows.sort_values([*fills, "contract"], ascending=[*order, True])
            .drop_duplicates("signal_at").set_index("signal_at", drop=False))


def select(offers, reference):
    fixed = first_per_clock(offers, "raw_score")
    expected = reference.set_index("signal_at", drop=False)
    if (not fixed[[*REF.KEYS, "verdict", "market_regime"]].equals(expected[[*REF.KEYS, "verdict", "market_regime"]])
            or not np.allclose(fixed.raw_score, expected.probability, rtol=0., atol=1.e-10)):
        raise ValueError("The full closed cross-section did not reproduce all original entries")
    exact = first_per_clock(offers, "context_score")
    nominated = first_per_clock(offers, "calibrated_score")
    gain = nominated.calibrated_score - fixed.calibrated_score
    replaces = gain.ge(GAIN)
    protected = pd.concat([fixed.loc[~replaces], nominated.loc[replaces]]).sort_index()
    return {CONTROL: fixed, EXACT: exact, VINTAGE: nominated, GUARDED: protected}


def prepare(model, terms, controls, hashes, prior):
    observed = kst_now()
    market = STUDY.PAYOFF.funded.market_history(observed, start=cross.START)
    clocks = controls[[*REF.CLOCK, "cohort"]]
    inputs = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK], since=REF.START,
                                       supplemental=cross.measurements)
    ranked = cross.design(inputs, market).drop(columns="cohort").merge(clocks[["signal_at", "cohort"]],
                                                                         on="signal_at", validate="many_to_one")
    with threadpool_limits(limits=2):
        weights, training, digest = confirmation.registered_refits(model, market, clocks.iloc[[-1]], prior["sources"])
        if digest != prior["model_sha256"] or training != prior["training"]:
            raise ValueError("The newer price heads must match the separate frozen capacity confirmation")
        raw = cross.rate_candidates(model["raw_models"], ranked)
        same = raw.loc[raw.probability.ge(BASE.FLOOR)].merge(controls[["signal_at", "verdict"]], how="inner",
                                                             on=["signal_at", "verdict"], validate="many_to_one")
        variants = confirmation.vintage_forecasts(same, weights, confirmation.exact_vintage_fit())
    offered = same.assign(raw_score=same.probability, calibrated_score=variants[vintage.BOTH].probability,
                          context_score=variants[vintage.EXACT].probability)
    candidates = select(offered, controls)
    plan = {mode: cross.RECORD(rows, FIELDS) for mode, rows in candidates.items()}
    report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": hashes,
              "model_sha256": digest, "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
              "supported_contract_windows": len(offered), "minimum_raw_score": BASE.FLOOR, "minimum_replacement_gain": GAIN}
    write_json(OUT, report)
    return report


def verified_plan(report, terms, controls, hashes, prior):
    if (report["sources"] != hashes or any(report[key] != val for key, val in terms.items())
            or report["model_sha256"] != prior["model_sha256"] or report["minimum_raw_score"] != BASE.FLOOR
            or report["minimum_replacement_gain"] != GAIN or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]):
        raise ValueError("Use the earlier-frozen exact contract choices and verified four-hour costs")
    identity = [*REF.CLOCK, "cohort", "verdict"]
    expected = controls.set_index("signal_at", drop=False)
    frames = {arm: REF.PARSE(pd.DataFrame(report["plan"][arm])).set_index("signal_at", drop=False) for arm in ARMS}
    for arm, frame in frames.items():
        if (not frame[identity].equals(expected[identity]) or not frame.raw_score.ge(BASE.FLOOR).all()
                or not frame.verdict.eq(np.where(frame.price_up_probability.ge(frame.price_down_probability), "LONG", "SHORT")).all()):
            raise ValueError("Every option must preserve its originally approved entry time, regime, side and holding interval")
        if arm == CONTROL and (not frame.contract.equals(expected.contract) or not np.allclose(
                frame.raw_score, expected.probability, rtol=0., atol=1.e-10)):
            raise ValueError("The comparison base must equal the original candidate selection")
    fresh = REPLAY.entries(REF.PARSE(pd.DataFrame(prior["plan"]["forecasts"]))).set_index("signal_at")
    registered = frames[CONTROL].loc[fresh.index]
    if not np.allclose(registered.calibrated_score, fresh.calibrated_score, rtol=0., atol=1.e-10):
        raise ValueError("Reproduce the calibrated scores on every original entry from the independent capacity test")
    return frames


def compare(fixed, candidate):
    priced = fixed.net_pct.notna() & candidate.net_pct.notna()
    previous, trial = fixed.loc[priced], candidate.loc[priced]
    result = vintage.matched(previous, trial)
    new_contract = trial.contract.ne(previous.contract)
    new_side = trial.verdict.ne(previous.verdict)
    changed = new_contract | new_side
    proof = {"offered_clocks": len(candidate), "exact_clocks": len(trial), "different_contracts": int(new_contract.sum()),
             "same_contract_clocks": int((~new_contract).sum()), "different_directions": int(new_side.sum()),
             "different_actions": int(changed.sum()),
             "net_delta_on_changed_clocks_pct_points": float((trial.net_pct - previous.net_pct).loc[changed].sum()),
             "actual_direction_hit_change": int(trial.direction_hit.sum() - previous.direction_hit.sum())}
    return {**result, **proof, "passes": bool(priced.all() and changed.any() and result["passes"])}


def paid_win_upper_bound(fixed, choices):
    cash = pd.concat([arm.loc[fixed.index, "net_pct"].rename(name) for name, arm in choices.items()], axis=1)
    priced = cash.notna().all(axis=1)
    full = cash.loc[priced]
    wins = full.gt(0.).any(axis=1)
    before = int(full[CONTROL].gt(0.).sum())
    positions, best_wins = len(full), int(wins.sum())
    required = (round(100 * TARGET) * positions + 99) // 100
    return {"fully_verified_clocks": positions, "incomplete_clocks": int((~priced).sum()),
            "original_wins": before, "maximum_paid_wins_using_any_priced_choice": best_wins,
            "maximum_win_pct": 100. * best_wins / positions if positions else None,
            "wins_required_for_55": required, "remaining_wins_needed_even_with_hindsight": max(0, required - best_wins)}


def settle(report, choices, old):
    prior = old.copy()
    merge_receipts(prior, report.get("new_exact_receipts", []))
    needed = {identity for frame in choices.values() for identity in frame[REF.KEYS].itertuples(index=False, name=None)}
    carried = [prior[key] for key in sorted(needed.intersection(prior))]
    exact, coverage, new = cross.depth.price_plans(report, choices, carried, all_choices=True, cache=CACHE)
    merge_receipts(prior, new)
    verified_new = [prior[key] for key in sorted(needed.intersection(prior).difference(old))]
    paid = price_first.depth.price_choices({arm: rows.reset_index(drop=True) for arm, rows in choices.items()}, exact)
    fixed = paid[CONTROL]
    groups = {"all": fixed, **dict(confirmation.vintage.refit.scopes(fixed)),
              **{f"calendar/{name}": rows for name, rows in fixed.groupby("cohort", sort=True)}}
    periods = {**groups, **{name: fixed.loc[mask] for name, mask in (
        ("first_half_2026", fixed.signal_at.dt.month.le(6)), ("second_half_2026", fixed.signal_at.dt.month.gt(6)))}}
    comparisons = {scope: {arm: compare(rows, paid[arm].loc[rows.index]) for arm in ARMS[1:]} for scope, rows in periods.items()}
    ceiling = {scope: paid_win_upper_bound(rows, paid) for scope, rows in periods.items()}
    evidence = {"comparisons": comparisons, "settled_choice_win_upper_bound": ceiling}
    status = "incomplete_pricing" if coverage["missing_exact"] else "historical_validation"
    write_json(OUT, {**report, "status": status, "new_exact_receipts": verified_new,
                     "quote_coverage": {**coverage, "verified_receipts_in_plan": len(exact)},
                     "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
                     "scope": ("At every existing 55-point entry time compare other original-direction contracts eligible at "
                               "52.5 raw points. Use the 2025-funded direction and cost adjustment, add forecasts from "
                               "updated price-model vintages, and the latter only when it gains a whole score point. Lock full "
                               "four-hour selections before retrieving any missing exact price and funding receipts. Use "
                               "existing study clocks with new alternate contracts and a separate new calendar from the "
                               "capacity confirmation. Keep the original side, expenses, exposure and number of slots. "
                               "The hindsight upper bound assumes an outcome-perfect choice among only the contracts already priced.")})
    for arm, result in comparisons["all"].items():
        print(arm, result["trial"]["wins"], "/", result["trial"]["n"], "funded wins",
              "changed", result["different_contracts"], "net delta", round(result["net_delta_pct_points"], 3),
              "price hits delta", result["actual_direction_hit_change"], flush=True)
    print("New exact receipts", len(new), "missing exact receipts", coverage["missing_exact"], flush=True)
    print("Maximum possible paid wins among priced choices", ceiling["all"], flush=True)


def main():
    model, terms, controls, old, hashes, prior = source_book()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(model, terms, controls, hashes, prior)
    choices = verified_plan(report, terms, controls, hashes, prior)
    settle(report, choices, old)


if __name__ == "__main__":
    main()
