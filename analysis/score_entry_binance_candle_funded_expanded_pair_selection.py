"""Compare exact-label scoring across the incumbent's two top contracts on identical clocks."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_exit_paper as expanded_paper
import score_entry_binance_candle_funded_factorized_score as score
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


TOP, STUDY = score.expansion.TOP, score.STUDY
OUT = score.OUT.with_stem("score_entry_binance_candle_funded_expanded_pair_selection")
RECEIPTS = OUT.parent / ".cache/binance_expanded_pair_selection_receipts.json"
METHODS = ("original", "fixed_contract", "fixed_direction", "both_contracts")
FIELDS = [*TOP.CLOCK, "scope", "cohort", "contract", "ticker", "verdict", "probability", "p_calibrated_long", "p_calibrated_short"]
PAYMENTS = ["long_net_pct", "short_net_pct", "long_funding_pct"]
KEYS = ["signal_at", "contract"]


def highest(rows, field="probability"):
    return rows.sort_values(["signal_at", field, "contract", "verdict"], ascending=[True, False, True, True]).drop_duplicates("signal_at")


def locked_choices(original, registered, exact_model):
    calendar = original[[*TOP.CLOCK, "scope", "cohort"]]
    universe = TOP.score_universe(calendar, registered)
    identity = ["contract", "verdict", "market_regime"]
    probabilities = ["p_calibrated_long", "p_calibrated_short"]
    before = original.set_index("signal_at").sort_index()
    after = highest(universe).set_index("signal_at").reindex(before.index)
    if not before[identity].equals(after[identity]) or not np.allclose(before[probabilities], after[probabilities], rtol=0., atol=1e-10):
        mismatches = before[identity].ne(after[identity]).any(axis=1) | ~np.isclose(before[probabilities], after[probabilities], rtol=0., atol=1e-10).all(axis=1)
        raise ValueError(f"The incumbent was not reconstructed on {int(mismatches.sum())} selected clocks")

    side_winners = pd.concat([highest(universe, column) for column in probabilities]).drop_duplicates(KEYS)
    incumbent_keys = pd.MultiIndex.from_frame(original[KEYS])
    if not incumbent_keys.isin(side_winners.set_index(KEYS).index).all():
        raise ValueError("The two original side winners must contain the incumbent contract on every clock")
    chosen = side_winners.drop(columns="cohort").merge(calendar[["signal_at", "scope", "cohort"]], on="signal_at", validate="many_to_one")
    with threadpool_limits(limits=1):
        estimates = exact_model["model"].predict_proba(chosen[exact_model["metadata"]["features"]])
    chosen = chosen.assign(p_calibrated_long=estimates[:, 1], p_calibrated_short=estimates[:, 2])
    actions = pd.concat([chosen.assign(verdict=side, probability=chosen[field])
                         for side, field in zip(("LONG", "SHORT"), probabilities, strict=True)], ignore_index=True)
    actions = actions.join(before[["contract", "verdict"]].add_prefix("original_"), on="signal_at", validate="many_to_one")
    plans = {"original": original, "fixed_contract": highest(actions.loc[actions.contract.eq(actions.original_contract)]),
             "fixed_direction": highest(actions.loc[actions.verdict.eq(actions.original_verdict)]), "both_contracts": highest(actions)}
    if any(not rows.signal_at.is_unique or set(rows.signal_at) != set(original.signal_at) for rows in plans.values()):
        raise ValueError("Each scoring method must preserve a choice on every original clock")
    return {name: STUDY.settlement.records(rows, FIELDS) for name, rows in plans.items()}


def receipts_for_plans(arms, plans):
    recorded = pd.concat(arms.values(), ignore_index=True)
    paid = recorded[[*KEYS, *PAYMENTS]].dropna()
    wanted = pd.MultiIndex.from_tuples({(pd.Timestamp(row["signal_at"]), row["contract"])
                                       for rows in plans.values() for row in rows}, names=KEYS)
    paid = paid.loc[pd.MultiIndex.from_frame(paid[KEYS]).isin(wanted)]
    for _, group in paid.loc[paid.duplicated(KEYS, keep=False)].groupby(KEYS):
        if not np.allclose(group[PAYMENTS], group[PAYMENTS].iloc[0], rtol=0., atol=1e-10):
            raise ValueError("Published receipts disagree about the same four-hour contract and clock")
    return paid.drop_duplicates(KEYS)


def compare(reference, forecasts):
    checked = forecasts.loc[forecasts.probability.ge(TARGET)]
    base = reference.reindex(checked.index)
    same_clock = ["timestamp", "complete_at", "market_regime"]
    if not checked.index.isin(reference.index).all() or not checked[same_clock].equals(base[same_clock]):
        raise ValueError("The comparison needs the original action on every admitted clock")
    coverage = checked.net_pct.notna() & base.net_pct.notna()
    checked, base = checked.loc[coverage], base.loc[coverage]
    comparisons = score.REPLAY.archive.measure(checked, base)
    order = score.REPLAY.concordance(forecasts.dropna(subset=["net_pct"]), score.REPLAY.ORDER_CONTEXT)
    return {**comparisons, "probability_55_positions": len(coverage), "unverified_positions": int((~coverage).sum()),
            "changed_contract": int(checked.contract.ne(base.contract).sum()), "changed_direction": int(checked.verdict.ne(base.verdict).sum()),
            "score_order": order, "passed": (bool(coverage.all() and forecasts.net_pct.notna().all())
                                              and comparisons["passes_55_profit_and_omissions"] and order["ordering_supported"])}


def on_joint_admissions(forecasts):
    joint = forecasts["both_contracts"]
    joint = joint.loc[joint.probability.ge(TARGET)]
    base = forecasts["original"].loc[joint.index]
    on_same_clocks = {name: TOP.pairs.paired.matched_comparison(rows.loc[joint.index], base, same_side=False)
                      for name, rows in forecasts.items()}
    by_change = {}
    contract, direction = joint.contract.ne(base.contract), joint.verdict.ne(base.verdict)
    for label, mask in (("unchanged", ~contract & ~direction), ("only_contract", contract & ~direction),
                        ("only_direction", ~contract & direction), ("both_changed", contract & direction)):
        by_change[label] = TOP.pairs.paired.matched_comparison(joint.loc[mask], base.loc[mask], same_side=False)
    return {"all_choices": on_same_clocks, "by_action_change": by_change}


def settle(report, prior, published):
    plans = report["sealed_choices"]
    if STUDY.proof_hash(plans) != report["seal_sha256"]:
        raise ValueError("Price only the same four sealed choice sets")
    arms, _, _ = score.REPLAY.archive.sealed_calendars()
    reused = receipts_for_plans(arms, plans)
    original_sides = {row["signal_at"]: row["verdict"] for row in plans["original"]}
    settlement_orders = {name: [{**row, "original_side": original_sides[row["signal_at"]]} for row in rows] for name, rows in plans.items()}
    quotes, coverage = TOP.pairs.prices(settlement_orders, reused, RECEIPTS, pd.Timestamp(report["observed_at_kst"]))
    priced = {}
    for name, choices in plans.items():
        rows = STUDY.CALIBRATION.history.intervals(pd.DataFrame(choices)).join(quotes, on=KEYS, validate="one_to_one")
        priced[name] = rows.assign(net_pct=rows.long_net_pct.where(rows.verdict.eq("LONG"), rows.short_net_pct)).set_index("signal_at", drop=False)
    reference = priced["original"]
    if not np.allclose(reference.net_pct, prior.set_index("signal_at").loc[reference.index, "net_pct"], rtol=0., atol=1e-10):
        raise ValueError("Original four-hour returns did not survive the same-clock replay")
    heldouts = {}
    for scope, base in reference.groupby("scope"):
        forecasts = {name: rows.loc[base.index] for name, rows in priced.items()}
        results = {name: compare(base, rows) for name, rows in forecasts.items()}
        for name, control in (("original", "original"), ("fixed_contract", "funded_training")):
            measured = results[name]["selected"]["verified"]
            expected = published[scope]["fixed"][control]["selected"]["verified"]
            if not all(np.isclose(measured[key], expected[key], rtol=0., atol=1e-10) for key in ("n", "wins", "sum_net_pct")):
                raise ValueError("Control admissions, win counts and cashflows must reproduce the earlier study")
        heldouts[scope] = {"fixed_floor": results, "on_joint_55_clocks": on_joint_admissions(forecasts), "by_regime": {state: {
            name: compare(base.loc[base.market_regime.eq(state)], rows.loc[rows.market_regime.eq(state)])
            for name, rows in forecasts.items()} for state in score.STATES}}
    passed = [name for name in METHODS[1:] if all(r["fixed_floor"][name]["passed"] for r in heldouts.values())]
    final = {**report, "status": "settled" if coverage["exact_funding"] == coverage["planned_distinct_actions"] else "incomplete_pricing",
             "reused_receipts": len(reused), "funding_coverage": coverage, "heldouts": heldouts, "passes_both_samples": passed,
             "settled_choices": {name: STUDY.settlement.records(rows, [*FIELDS, *PAYMENTS, "net_pct"]) for name, rows in priced.items()}}
    write_json(OUT, final)
    print("Same-clock paid coverage and passing rules", len(reused), coverage["exact_funding"], coverage["planned_distinct_actions"], passed, flush=True)


def run():
    existing, settings, references = score.AUDIT.concentration.candidates()
    expanded_raw = score.expansion.OUT.read_bytes()
    expanded = json.loads(expanded_raw)
    _, registered, _ = TOP.pairs.inputs(TOP.pairs.paper.PLAN)
    locked = expanded_paper.load(registered["metadata"])
    label_raw = score.AUDIT.OUT.read_bytes()
    hashes = {"expanded_training_sha256": sha256(expanded_raw).hexdigest(), "audited_labels_sha256": sha256(label_raw).hexdigest()}
    if locked is None or any(locked["metadata"][name] != value for name, value in hashes.items()):
        raise ValueError("Pricing requires the registered expanded model and validated exact-label study")
    original = existing.loc[existing.scope.ne("prior")].sort_values("timestamp")
    expected = set(expanded["heldout_results"])
    if set(original.scope) != expected or original.timestamp.shift(-1).lt(original.complete_at).any():
        raise ValueError("Use the two original, separate holdout calendars")
    # Preserve the same exact-minute coverage as the study that registered this score.
    label_keys = pd.DataFrame(json.loads(label_raw)["label_receipts"])[[*KEYS, "scope"]]
    label_keys["signal_at"] = pd.to_datetime(label_keys.signal_at, format="ISO8601")
    original = original.merge(label_keys, on=[*KEYS, "scope"], validate="one_to_one").sort_values("timestamp")
    sources = {**references, "exact_label_model": locked["metadata"]["revision"], "expanded_training_sha256": hashes["expanded_training_sha256"]}
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if report["sources"] != sources:
            raise ValueError("Retry with the same verified receipts, registration and sealed model")
    else:
        plans = locked_choices(original, registered, locked)
        report = {**settings, "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": sources,
                  "sealed_choices": plans, "seal_sha256": STUDY.proof_hash(plans),
                  "protocol": "On each previous validation clock reconstruct the incumbent and the highest original candidate for "
                              "each direction. Score both contracts with the registered expanded exact-label model. Within the same 55 "
                              "point floor contrast fixed contract, fixed direction, and unrestricted choice. Freeze all choices before "
                              "requesting any missing quotes. Compare paid P&L at identical admitted clocks, including month omissions. "
                              "Also compare every policy on the unrestricted policy's 55-point clocks. These are the existing two held "
                              "calendars with newly sealed alternatives."}
        write_json(OUT, report)
    settle(report, original, expanded["heldout_results"])


if __name__ == "__main__":
    run()
