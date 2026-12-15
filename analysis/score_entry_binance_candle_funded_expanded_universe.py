"""Seal and price full-universe exact-label choices on the same four-hour clocks."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_exit_paper as paper
import score_entry_binance_candle_funded_2026_extreme_scores as extremes
import score_entry_binance_candle_funded_expanded_pair_selection as pair
import score_entry_binance_candle_funded_unrecorded_direction as gaps
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


TOP, STUDY, SCORE = pair.TOP, pair.STUDY, pair.score
OUT = pair.OUT.with_stem("score_entry_binance_candle_funded_expanded_universe")
RECEIPTS = OUT.parent / ".cache/binance_expanded_universe_receipts.json"
FIELDS = [*pair.FIELDS, "estimated_severe_loss", "risk_ceiling"]
METHODS = ("original", "fixed_contract", "two_contracts", "full_universe", "full_universe_loss_veto")
HEADS = {"LONG": "p_calibrated_long", "SHORT": "p_calibrated_short"}


def archives(meta):
    paths = {"two_contracts": pair.OUT, "disagreements": gaps.OUT, "separate_extremes": extremes.OUT}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    previous, gap, extreme = (json.loads(data) for data in raw.values())
    if (any(item["status"] != "settled" or item["revision"] != meta["parent_revision"]
            or any(item[key] != meta[key] for key in paper.COSTS) for item in (previous, gap, extreme))
            or previous["sources"]["exact_label_model"] != meta["revision"]
            or gap["expanded_revision"] != meta["revision"] or extreme["expanded_revision"] != meta["revision"]
            or STUDY.proof_hash(previous["sealed_choices"]) != previous["seal_sha256"]):
        raise ValueError("The full-universe comparison needs the same three published archives and score revision")
    gaps.unaltered_plan(gap)
    parse = STUDY.CALIBRATION.history.intervals
    control = parse(pd.DataFrame(previous["settled_choices"]["original"]))
    if STUDY.settlement.records(control, pair.FIELDS) != previous["sealed_choices"]["original"]:
        raise ValueError("The earlier settled incumbent must match its sealed selection")
    disagreement = parse(pd.DataFrame(gap["settled_orders"])).assign(scope="unrecorded_disagreements")
    if STUDY.settlement.records(disagreement, gaps.FIELDS) != gap["plan"]["disagreed_orders"]:
        raise ValueError("The earlier disagreement settlements must preserve their sealed selections")
    earlier = pd.concat([control, disagreement.assign(verdict=disagreement.original_side, probability=disagreement.original_probability,
                                                     net_pct=disagreement.original_net_pct)], ignore_index=True)
    other = pd.DataFrame(extreme["forecasts"]["original"])
    other["signal_at"] = pd.to_datetime(other.signal_at, format="ISO8601")
    other = other.assign(scope="separate_extremes", cohort=other.origin, timestamp=other.signal_at + STUDY.ROTATION.ENTRY,
                         block_start=other.signal_at.dt.to_period("M").dt.start_time)
    other["complete_at"] = other.timestamp + STUDY.ROTATION.HOLD
    fields = [*TOP.CLOCK, "scope", "cohort"]
    calendar = pd.concat([earlier[fields], other[fields]], ignore_index=True).sort_values("timestamp")
    if (not calendar.signal_at.is_unique or calendar.timestamp.shift(-1).lt(calendar.complete_at).any()
            or calendar.signal_at.lt(pd.Timestamp(meta["training_cutoff_kst"])).any()):
        raise ValueError("Every test signal must own a separate post-training four-hour clock")
    reused = {name: parse(pd.DataFrame(rows)) for name, rows in previous["settled_choices"].items()}
    reused["disagreements"] = disagreement
    return calendar, earlier.set_index("signal_at"), reused, {f"{name}_sha256": sha256(data).hexdigest() for name, data in raw.items()}


def choose(calendar, earlier, registered, expanded, veto):
    universe = TOP.score_universe(calendar, registered)
    anchor = pair.highest(universe).set_index("signal_at").reindex(earlier.index)
    identity = ["contract", "verdict", "market_regime"]
    if not earlier[identity].equals(anchor[identity]) or not np.allclose(earlier.probability, anchor.probability, rtol=0., atol=1e-10):
        raise ValueError("The original universe scan must reproduce each of the 491 historical incumbent choices")

    top_keys = pd.MultiIndex.from_frame(pd.concat([pair.highest(universe, field) for field in HEADS.values()])[pair.KEYS].drop_duplicates())
    features = expanded["metadata"]["features"]
    with threadpool_limits(limits=1):
        exact = expanded["model"].predict_proba(universe[features])
    info = calendar[["signal_at", "scope", "cohort"]]
    base = pair.highest(universe).drop(columns="cohort").merge(info, on="signal_at", validate="one_to_one")
    pool = universe.assign(p_calibrated_long=exact[:, 1], p_calibrated_short=exact[:, 2],
                           shortlisted=pd.MultiIndex.from_frame(universe[pair.KEYS]).isin(top_keys))
    meta = veto["metadata"]
    fit = meta["fit"]
    arms = []
    for side, head in HEADS.items():
        distributions = paper.loss_veto.band_probabilities(veto["models"], features, fit["pooled_band_prior"], fit["pooled_prior_share"], pool, side)
        cap = pool.market_regime.map({state: meta["ceilings"][f"{state}/{side}"] for state in SCORE.STATES})
        arms.append(pool.assign(verdict=side, probability=pool[head], estimated_severe_loss=distributions[:, 1:].sum(axis=1), risk_ceiling=cap))
    actions = pd.concat(arms, ignore_index=True).drop(columns="cohort").merge(info, on="signal_at", validate="many_to_one")
    if not np.isfinite(actions[["probability", "estimated_severe_loss", "risk_ceiling"]]).all(axis=None):
        raise ValueError("Every universe choice must use finite closed-feature scores and earlier risk limits")
    plans = {"original": base.assign(estimated_severe_loss=np.nan, risk_ceiling=np.nan),
             "fixed_contract": pair.highest(actions.loc[pd.MultiIndex.from_frame(actions[pair.KEYS]).isin(pd.MultiIndex.from_frame(base[pair.KEYS]))]),
             "two_contracts": pair.highest(actions.loc[actions.shortlisted]), "full_universe": pair.highest(actions),
             "full_universe_loss_veto": pair.highest(actions.loc[actions.estimated_severe_loss.le(actions.risk_ceiling)])}
    if any(not frame.signal_at.is_unique or not frame.signal_at.isin(calendar.signal_at).all() for frame in plans.values()):
        raise ValueError("Seal at most one action per strategy on every reserved clock")
    if any(len(plans[name]) != len(calendar) for name in METHODS[:-1]):
        raise ValueError("Every ranked strategy needs a complete market scan on each reserved clock")
    print("Market scans and score crossings", len(universe), {name: int(rows.probability.ge(TARGET).sum()) for name, rows in plans.items()}, flush=True)
    return {name: STUDY.settlement.records(rows, FIELDS) for name, rows in plans.items()}, len(universe)


def outcomes(base, experiments):
    fixed = experiments["fixed_contract"]
    return {name: {**pair.compare(base, rows), "versus_fixed_contract_same_clocks": pair.compare(fixed, rows),
                   "above_floor_when_fixed_contract_below": int((rows.probability.ge(TARGET) & fixed.probability.reindex(rows.index).lt(TARGET)).sum())}
            for name, rows in experiments.items()}


def settle(report, earlier, reused):
    plans = report["sealed_choices"]
    if STUDY.proof_hash(plans) != report["seal_sha256"]:
        raise ValueError("Settle the same universe choices that were locked before pricing")
    reference_side = {row["signal_at"]: row["verdict"] for row in plans["original"]}
    orders = {name: [{**row, "original_side": reference_side[row["signal_at"]]} for row in rows] for name, rows in plans.items()}
    archives, _, _ = SCORE.REPLAY.archive.sealed_calendars()
    reuse = pair.receipts_for_plans({**reused, **archives}, plans)
    receipts, coverage = TOP.pairs.prices(orders, reuse, RECEIPTS, pd.Timestamp(report["observed_at_kst"]))
    priced = {}
    for name, records in plans.items():
        rows = STUDY.CALIBRATION.history.intervals(pd.DataFrame(records, columns=FIELDS)).join(receipts, on=pair.KEYS, validate="one_to_one")
        priced[name] = rows.assign(net_pct=rows.long_net_pct.where(rows.verdict.eq("LONG"), rows.short_net_pct)).set_index("signal_at", drop=False)
    reference = priced["original"]
    if not np.allclose(reference.loc[earlier.index, "net_pct"], earlier.net_pct, rtol=0., atol=1e-10):
        raise ValueError("The earlier incumbent settlements must reproduce their published cashflows")

    groups = {}
    for scope, base in reference.groupby("scope"):
        forecasts = {name: rows.loc[rows.index.isin(base.index)] for name, rows in priced.items()}
        groups[scope] = {"clocks": len(base), "fixed_floor": outcomes(base, forecasts), "by_regime": {
            state: outcomes(rows, {name: choices.loc[choices.index.isin(rows.index)] for name, choices in forecasts.items()})
            for state, rows in base.groupby("market_regime")}}
    complete = coverage["planned_distinct_actions"] == coverage["exact_funding"]
    by_regime = {}
    for state in SCORE.STATES:
        tests = [rows["by_regime"][state] for rows in groups.values() if state in rows["by_regime"]]
        by_regime[state] = [name for name in METHODS[3:] if complete and len(tests) >= 2 and all(
            result[name]["passed"] and result[name]["versus_fixed_contract_same_clocks"]["passed"] for result in tests)]
    write_json(OUT, {**report, "status": "settled" if complete else "incomplete_pricing", "reused_receipts": len(reuse),
                     "funding_coverage": coverage, "heldouts": groups, "passes_all_eligible_samples_by_regime": by_regime,
                     "settled_choices": {name: STUDY.settlement.records(rows, [*FIELDS, *pair.PAYMENTS, "net_pct"]) for name, rows in priced.items()}})
    print("Settled", coverage["exact_funding"], "of", coverage["planned_distinct_actions"], "added positions with", len(reuse), "reused", by_regime, flush=True)


def run():
    _, registered, _ = TOP.pairs.inputs(TOP.pairs.paper.PLAN)
    expanded = paper.load(registered["metadata"])
    if expanded is None:
        raise ValueError("Register the exact-label model before the full market test")
    meta = expanded["metadata"]
    veto = paper.loss_veto.load(meta)
    if veto is None:
        raise ValueError("Register the earlier risk forecast before testing the loss veto")
    calendar, earlier, reuse, sources = archives(meta)
    sources.update(exact_label_revision=meta["revision"], risk_revision=veto["metadata"]["revision"])
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if report["sources"] != sources:
            raise ValueError("Retry the sealed choices with the same scores, archives and risk model")
    else:
        plans, scanned = choose(calendar, earlier, registered, expanded, veto)
        report = {**{key: meta[key] for key in paper.COSTS}, "revision": meta["parent_revision"], "expanded_revision": meta["revision"],
                  "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": sources, "scanned_contract_clocks": scanned,
                  "sealed_choices": plans, "seal_sha256": STUDY.proof_hash(plans),
                  "protocol": "Keep all historical clocks and modeled costs fixed. Rank the original liquid book, the original contract under "
                              "the exact-label score, the original two side leaders, and every eligible contract and side under the exact-label score. "
                              "Also apply the frozen downside ceiling before ranking the full book. Seal every action before requesting missing pricing. "
                              "The first three calendars reuse incumbent controls. The supplementary extreme clocks reconstruct a fresh original top "
                              "candidate on the old setup clock. Compare funded outcomes at identical clocks and collect score evidence below 55."}
        write_json(OUT, report)
    settle(report, earlier, reuse)


if __name__ == "__main__":
    run()
