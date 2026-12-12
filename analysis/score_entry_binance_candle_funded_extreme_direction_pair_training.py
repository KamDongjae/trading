"""Add exact pre-2026 surge and crash pairs and retest frozen direction choice."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_direction_pair_choice as choice
import score_entry_binance_candle_funded_extreme_paired_training as extreme
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


PRIOR, SCORE, STUDY = choice.PRIOR, choice.SCORE, choice.STUDY
OUT = choice.OUT.with_stem("score_entry_binance_candle_funded_extreme_direction_pair_training")
RECEIPTS = OUT.parent / ".cache/binance_extreme_direction_pair_training_receipts.json"
STATES = extreme.STATES
CLOCK = PRIOR.TOP.CLOCK
HELDOUT_COHORTS = ("separate_extremes", "top_sides")


def calendars(earlier, supplemental, observed):
    raw = earlier.loc[earlier.verdict.eq("LONG"), CLOCK]
    old_rare = raw.loc[raw.market_regime.isin(STATES)]
    old = PRIOR.PARSE(pd.DataFrame(supplemental["sealed_choices"]["full"]))
    remembered = PRIOR.TOP.balanced.without_overlap(old, old_rare)[CLOCK]
    remaining, available = extreme.training_clocks(pd.concat([old_rare, remembered]), observed)
    added = pd.concat([remembered, remaining], ignore_index=True).sort_values("signal_at")
    kept = PRIOR.TOP.balanced.without_overlap(raw, added)
    combined = pd.concat([kept, added]).sort_values("timestamp")
    if (not combined.signal_at.is_unique or combined.timestamp.shift(-1).lt(combined.complete_at).any()
            or not old_rare.signal_at.isin(kept.signal_at).all()):
        raise ValueError("Prioritize rare candles while retaining a single training position per four-hour clock")
    sizes = {name: frame.market_regime.value_counts().to_dict() for name, frame in (("before", raw), ("remembered", remembered),
             ("newly_reserved", remaining), ("retained", kept), ("after", combined))}
    manifest = {"original_retained": STUDY.settlement.records(kept, CLOCK), "added": STUDY.settlement.records(added, CLOCK)}
    return manifest, added, remembered, {**sizes, "availability_outside_retained_extremes": available}


def prepare(earlier, source, supplemental, calibration, hashes):
    observed = kst_now()
    manifest, added, remembered, coverage = calendars(earlier, supplemental, observed)
    print("Reserved extra 2025 paired clocks", coverage["after"], flush=True)
    _, fitted_sources, _, old, pool = SCORE.study_data()
    prior, _, _, timing = SCORE.chronological_sets(old, pool)
    if (timing["fit_before_2025"] != source["prior_score_fit"]
            or any(calibration["sources"][key] != value for key, value in fitted_sources.items())):
        raise ValueError("Use the same pre-2025 exact-label model for the added directions")
    model = SCORE.expansion.fit_label_model(prior, "funded_label")
    market = STUDY.FRESH.score_features(added.iloc[:0].assign(contract=""), added, since=SCORE.REPLAY.BEFORE_2025, include_turnover=True)
    with threadpool_limits(limits=1):
        joint = model.predict_proba(market[SCORE.expansion.FEATURES])
    if not np.isfinite(joint).all() or not np.allclose(joint.sum(axis=1), 1., atol=1e-10, rtol=0.):
        raise ValueError("The pre-2025 model must cover the full order book with normalized scores")
    rated = market[CLOCK + ["contract", "ticker"]].assign(p_calibrated_long=joint[:, 1], p_calibrated_short=joint[:, 2],
                                                          scope="added_2025_extremes", cohort="added_2025_extremes")
    directions = PRIOR.paper.top_directions(rated)
    joint_winner = PRIOR.CAL.universe.pair.highest(pd.concat(directions.values(), ignore_index=True)).set_index("signal_at").sort_index()
    older = PRIOR.PARSE(pd.DataFrame(supplemental["sealed_choices"]["full"])).set_index("signal_at").loc[remembered.signal_at].sort_index()
    identity = ["contract", "verdict"]
    if (not joint_winner.loc[older.index, identity].equals(older[identity])
            or not np.allclose(joint_winner.loc[older.index, "probability"], older.probability, atol=1e-10, rtol=0.)):
        raise ValueError("The independently fixed earlier leaders must reproduce their original contracts and probabilities")
    manifest["choices"] = {side: STUDY.settlement.records(rows, PRIOR.FIELDS) for side, rows in directions.items()}
    result = {**{key: source[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS)}, "status": "sealed_before_pricing",
              "observed_at_kst": observed.isoformat(), "sources": hashes, "prior_score_fit": timing["fit_before_2025"],
              "calendar": coverage, "plan": manifest, "seal_sha256": STUDY.proof_hash(manifest), "protocol": (
                  "Reserve additional 2025 rare clocks with the same closed-hour regime labels before requesting prices. Keep the existing "
                  "rare pairs, displace overlapping common-market clocks and choose each side with the same pre-2025 exact model. "
                  "Train the original joint models on the upgraded prior calendar. Keep the 2026 clocks, candidates and costs fixed, "
                  "and report the recorded extreme cohorts separately. Both 2026 cohorts were used in earlier research.")}
    write_json(OUT, result)
    return result


def settle(report, earlier, supplemental):
    plan = report["plan"]
    if STUDY.proof_hash(plan) != report["seal_sha256"]:
        raise ValueError("The pre-price directional choices and retained training windows are immutable")
    added = PRIOR.PARSE(pd.DataFrame(plan["added"])).sort_values("signal_at").reset_index(drop=True)
    retained = PRIOR.PARSE(pd.DataFrame(plan["original_retained"]))
    if (not retained.signal_at.isin(earlier.signal_at).all() or not added.market_regime.isin(STATES).all()
            or len(PRIOR.TOP.balanced.without_overlap(retained, added)) != len(retained)):
        raise ValueError("Remove overlaps before pricing the additional rare training windows")
    candidates = {side: PRIOR.PARSE(pd.DataFrame(rows)).sort_values("signal_at").reset_index(drop=True) for side, rows in plan["choices"].items()}
    for side, rows in candidates.items():
        if not rows[CLOCK].equals(added[CLOCK]) or not rows.verdict.eq(side).all() or not rows.probability.eq(rows[PRIOR.paper.SIDE_HEADS[side]]).all():
            raise ValueError("Both earlier choices must match all archived times and their corresponding score head")
    references = {**{name: PRIOR.PARSE(pd.DataFrame(rows)) for name, rows in supplemental["settled_training_choices"].items()}, "earlier": earlier}
    reused = PRIOR.CAL.universe.pair.receipts_for_plans(references, plan["choices"])
    orders = {side: [{**row, "original_side": side} for row in rows] for side, rows in plan["choices"].items()}
    payments, coverage = PRIOR.TOP.pairs.prices(orders, reused, RECEIPTS, pd.Timestamp(report["observed_at_kst"]))
    books = {}
    for side, rows in candidates.items():
        frame = rows.join(payments, on=PRIOR.KEYS, validate="one_to_one")
        books[side] = frame.assign(net_pct=frame.long_net_pct if side == "LONG" else frame.short_net_pct, calendar="prior_2025")
    return books, retained, {"funding_coverage": coverage, "reused_receipts": len(reused),
                             "verified_by_side": {side: int(rows.net_pct.notna().sum()) for side, rows in books.items()}}


def assess(scored, rules):
    periods = {"pooled": scored, **{name: scored.loc[scored.scope.eq(name)] for name in HELDOUT_COHORTS},
               "jan_jun": scored.loc[scored.signal_at.dt.month.le(6)], "jul_dec": scored.loc[scored.signal_at.dt.month.gt(6)]}
    results = {name: choice.test(rows, rules) for name, rows in periods.items()}

    def repeated(parts):
        return [state for state in STATES if state in rules and all(
            results[name]["by_regime"][state]["earlier_rule"]["passes_with_same_count_improvement"] for name in parts)]

    return {"heldout_results": results, "passes_both_recorded_2026_cohorts": repeated(HELDOUT_COHORTS),
            "passes_both_halves_of_2026": repeated(("jan_jun", "jul_dec"))}


def recheck(report, held):
    scored = PRIOR.PARSE(pd.DataFrame(report["predictions"])).set_index("signal_at", drop=False)
    if not scored.index.is_unique or len(scored) * len(PRIOR.SIDES) != len(held):
        raise ValueError("The stored predictions must have exactly one pair for each held-out clock")
    for side in PRIOR.SIDES:
        key = side.lower()
        known = held.loc[held.verdict.eq(side)].set_index("signal_at", drop=False).reindex(scored.index)
        fields = {f"{key}_{name}": known[name] for name in ("contract", "probability", "net_pct")}
        if not scored[choice.CLOCK].equals(known[choice.CLOCK]) or any(not scored[name].equals(values) for name, values in fields.items()):
            raise ValueError("Recheck the same held-out clocks, contracts, raw heads and funded payouts")
        scored[f"{key}_ticker"] = known.ticker
    rules = {state: rule for state, rule in report["rules_from_2025"].items() if state in STATES}
    return {**report, "rules_from_2025": rules, **assess(scored.reset_index(drop=True), rules)}


def run():
    paths = {"directional": PRIOR.OUT, "supplemental": extreme.OUT, "before_extension": choice.OUT,
             "calibration": PRIOR.CAL.OUT}
    sources = {name: path.read_bytes() for name, path in paths.items()}
    hashes = {name: sha256(raw).hexdigest() for name, raw in sources.items()}
    current, supplemental, initial, base = (json.loads(sources[name]) for name in paths)
    if (any(report["status"] != "settled" or any(report[key] != current[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS))
            for report in (supplemental, initial, base)) or initial["directional_source_sha256"] != hashes["directional"]
            or supplemental["sources"]["calibration_sha256"] != hashes["calibration"]
            or current["prior_score_fit"] != supplemental["earlier_exact_fit"]
            or STUDY.proof_hash(supplemental["sealed_choices"]) != supplemental["seal_sha256"]):
        raise ValueError("All frozen 2025 choices must share the same original model, timing and exact cost assumptions")
    paid = choice.rescore.sealed_prices(current)
    earlier = paid.loc[paid.calendar.eq("prior_2025")]
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(earlier, current, supplemental, base, hashes)
    if report["sources"] != hashes or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]:
        raise ValueError("Repeat pricing with the unchanged source evidence and frozen candidate menus")
    held = paid.loc[paid.calendar.eq("earlier_2026") & paid.market_regime.isin(STATES)]
    if report["status"] == "settled":
        result = recheck(report, held)
        write_json(OUT, result)
        print("Rechecked recorded extreme cohorts and the two chronological halves", result["passes_both_halves_of_2026"], flush=True)
        return
    priced, retained, coverage = settle(report, earlier, supplemental)
    complete = all(np.isfinite(rows[[*PRIOR.PAYMENTS, "net_pct"]]).all(axis=None) for rows in priced.values())
    result = {**report, **coverage, "status": "settled" if complete else "incomplete_pricing"}
    if complete:
        keep = earlier.loc[earlier.signal_at.isin(retained.signal_at)]
        combined = pd.concat([keep, held, *priced.values()], ignore_index=True)
        pairs = choice.pair(choice.rescore.inputs(combined))
        fitted = pairs.loc[pairs.calendar.eq("prior_2025")]
        fit = SCORE.fit_receipt(fitted, SCORE.REPLAY.BEFORE_2026)
        rules, diagnostics = choice.learn(fitted)
        rules = {state: rule for state, rule in rules.items() if state in STATES}
        scored = choice.train(fitted, pairs.loc[pairs.calendar.eq("earlier_2026")])
        fields = [*choice.CLOCK, "long_contract", "short_contract", "long_probability", "short_probability", *choice.PAYOFFS,
                  "long_expected_net", "short_expected_net", *(f"{name}_{key}" for name in choice.MODELS for key in ("long", "short", "both"))]
        result.update({"fit": fit, "rules_from_2025": rules, "prior_out_of_time": diagnostics, **assess(scored, rules),
                       "before_extension": {state: initial["heldout_results"]["earlier_2026"]["by_regime"][state] for state in STATES},
                       "predictions": STUDY.settlement.records(scored, fields),
                       "settled_training_choices": {side: STUDY.settlement.records(rows, [*PRIOR.FIELDS, *PRIOR.PAYMENTS, "net_pct"]) for side, rows in priced.items()}})
    write_json(OUT, result)
    print("Extreme direction training", result["status"], coverage["verified_by_side"], result.get("passes_both_recorded_2026_cohorts"), flush=True)


if __name__ == "__main__":
    run()
