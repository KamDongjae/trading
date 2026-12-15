"""Compare funded movement, direction, and contract choice on the same priced clocks."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_direction_training_window as window
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import read_json, write_json


MONTH, ADMISSION, AUDIT, CAL, SCORE = window.MONTH, window.ADMISSION, window.AUDIT, window.CAL, window.SCORE
FOUR = window.nomination.FOUR
PARENT = window.PARENT
HEADS = ("direction", "opportunity_and_direction")
SCOPES = ("same_contract", "all_quoted")
OUT = window.OUT.with_stem("score_entry_binance_candle_funded_candidate_opportunity")


def contracts(actions):
    return actions.drop_duplicates(window.KEYS).copy()


def forecast(known, external, offered, cutoff):
    training = window.training_sets(known, external, cutoff)[-1]
    decisive = training[window.PAYOUTS].gt(0.).any(axis=1)
    long = training.long_net.gt(0.)
    features = SCORE.design(training, by_regime=True)
    weights = window.weights(training)
    move_model = SCORE.binary_fit(features, decisive, weights)
    side_model = SCORE.binary_fit(features.loc[decisive], long.loc[decisive], weights.loc[decisive])

    x = SCORE.design(offered, by_regime=True)
    base_move = offered.calibrated_long + offered.calibrated_short
    base_long = offered.calibrated_long.div(base_move.where(base_move.gt(0.))).fillna(.5)
    long_probability = (1. - window.DIRECTION_BLEND) * base_long + window.DIRECTION_BLEND * side_model.predict_proba(x)[:, 1]
    movement = (1. - window.DIRECTION_BLEND) * base_move + window.DIRECTION_BLEND * move_model.predict_proba(x)[:, 1]
    result = {name: CAL.actions(offered.assign(calibrated_long=chance * long_probability, calibrated_short=chance * (1. - long_probability)))
              for name, chance in zip(HEADS, (base_move, movement), strict=True)}
    sources = training.training_source.replace({"nominated_2025": "priced_candidates_2025"}).value_counts().to_dict()
    return result, {**SCORE.fit_receipt(training, cutoff), "source_counts": sources, "decisive_positions": int(decisive.sum())}


def comparisons(actions, fixed):
    parent = FOUR.top(fixed, ["probability"])
    contract = actions.signal_at.map(parent.set_index("signal_at").contract)
    locked = FOUR.top(actions.loc[actions.contract.eq(contract)], ["probability"])
    broad = FOUR.top(actions, ["probability"])
    return parent, locked, broad


def comparison(books, head, scope, state, cut):
    fixed, offered = (ADMISSION.scope(books[name], state) for name in ("fixed", head))
    parent, locked, broad = comparisons(offered, fixed)
    ranked = locked if scope == "same_contract" else broad
    booked = ranked.loc[ranked.probability.ge(cut)]
    delta = booked.net_pct - booked.signal_at.map(parent.set_index("signal_at").net_pct)
    base_choice = parent.set_index("signal_at")
    switched = booked.contract.ne(booked.signal_at.map(base_choice.contract))
    reversed_side = booked.verdict.ne(booked.signal_at.map(base_choice.verdict)) & ~switched
    from_fixed = FOUR.compare(parent, booked, ranked)
    from_raw = FOUR.compare(FOUR.native_control(fixed), booked, ranked)
    from_locked = FOUR.compare(locked, booked, ranked)
    order = ADMISSION.returns.direction_order(offered)
    fixed_order = ADMISSION.returns.direction_order(fixed)["fixed"]["score_order_pct"]
    win_order, raw_order = (order[name]["score_order_pct"] for name in ("fixed", "raw"))
    direction = (order["fixed"]["ordering_supported"] and all(p is not None for p in (win_order, raw_order, fixed_order))
                 and win_order > max(raw_order, fixed_order))
    qualified = (direction and from_fixed["passes_with_same_count_improvement"] and from_raw["passes_with_same_count_improvement"]
                 and (scope == "same_contract" or (switched.any() and from_locked["passes_with_same_count_improvement"])))
    return {"cut": cut, "paid": from_fixed["paid"], "versus_parent": from_fixed, "versus_raw": from_raw,
            "versus_same_contract": from_locked, "direction_order": order, "parent_direction_order_pct": fixed_order,
            "switched_contracts": int(switched.sum()), "same_clock_net_delta_on_switches_pct": float(delta.loc[switched].sum()),
            "same_contract_reversals": int(reversed_side.sum()), "same_clock_net_delta_on_reversals_pct": float(delta.loc[reversed_side].sum()),
            "passes_all_comparisons": bool(qualified)}


def choose_rules(prior):
    chosen = {}
    for state in SCORE.STATES:
        candidates = []
        for head in HEADS:
            for scope in SCOPES:
                for cut in CAL.contract.pair.CUTS:
                    proof = comparison(prior, head, scope, state, cut)
                    if proof["passes_all_comparisons"]:
                        checks = ("versus_parent", "versus_raw") if scope == "same_contract" else ("versus_parent", "versus_raw", "versus_same_contract")
                        worst = min(min(proof[name]["net_delta_by_month_omission"].values()) for name in checks)
                        candidates.append((worst, proof["paid"]["n"], -cut, head, scope))
        if candidates:
            _, _, neg_cut, head, scope = max(candidates)
            chosen[state] = {"head": head, "scope": scope, "cut": -neg_cut}
    return chosen


def prior_walk(actions, external):
    quoted = contracts(actions)
    parts, receipts = [], {}
    for month, rows in quoted.groupby("block_start", sort=True):
        known = AUDIT.recent(quoted, month)
        long, short = known.long_net_pct.gt(0.), known.short_net_pct.gt(0.)
        labeled = known.assign(either_pays=long | short, long_pays=long)
        if window.nomination.readiness(labeled):
            predicted, proof = forecast(known, external, rows, month)
            parts.append({"fixed": actions.loc[actions.block_start.eq(month)], **predicted})
            receipts[month.isoformat()] = proof
    if not parts:
        raise ValueError("Candidate opportunities require earlier settled outcomes in both directions")
    return quoted, {method: pd.concat([panel[method] for panel in parts], ignore_index=True) for method in parts[0]}, receipts


def run():
    previous = read_json(window.OUT)
    with threadpool_limits(limits=1):
        external, sources = window.archived_training(previous)
    if previous["additional_receipts"] != sources:
        raise ValueError("Keep the funded training archives used by the earlier nomination comparison")
    source, hashes, upstream, earlier, held = ADMISSION.archive.priced_books()
    clocks = held[["calendar", "signal_at", "timestamp", "complete_at"]].drop_duplicates().sort_values("timestamp")
    if previous["sources"] != hashes or clocks.timestamp.shift(-1).lt(clocks.complete_at).any():
        raise ValueError("Use the same funded labels on two non-overlapping validation calendars")
    validation = {}
    coverage = held.groupby("calendar").agg(quoted_contract_clocks=("contract", "size"), entry_clocks=("signal_at", "nunique"))
    with threadpool_limits(limits=1):
        training, prior, upstream_folds = MONTH.prior_forecasts(earlier)
        known, walked, folds = prior_walk(prior[PARENT], external)
        rules = choose_rules(walked)
        print("Pre-2026 candidate opportunity rules", rules, flush=True)
        coefficients, _ = MONTH.fit(training)
        for calendar, offered in held.groupby("calendar"):
            base = ADMISSION.apply_recalibration(ADMISSION.snapshot(earlier, offered), coefficients[PARENT])
            fixed = CAL.actions(base)
            rates, fit = forecast(known, external, base, SCORE.REPLAY.BEFORE_2026)
            panels = {"fixed": fixed, **rates}
            result = {}
            for state in ("all", *SCORE.STATES):
                baseline = FOUR.top(ADMISSION.scope(fixed, state), ["probability"])
                actual = FOUR.metric(baseline.loc[baseline.probability.ge(TARGET)])
                expected = previous["by_calendar"][calendar][state]["fixed"]["paid"]
                if not all(np.isclose(actual[key], expected[key], rtol=0., atol=1.e-10) for key in ("n", "wins", "sum_net_pct")):
                    raise ValueError("Booked parent scores must reproduce the original paid baseline")
                panel = {head: {scope: comparison(panels, head, scope, state, TARGET) for scope in SCOPES} for head in HEADS}
                result[state] = {"parent_at_55": actual, **panel}
                if state in rules:
                    result[state]["prior_rule"] = comparison(panels, state=state, **rules[state])
            validation[calendar] = result
            print(calendar, {head: {scope: (proof["paid"]["n"], proof["paid"]["win_pct"], proof["switched_contracts"])
                                    for scope, proof in result["all"][head].items()} for head in HEADS}, flush=True)
    passed = [state for state in rules if all(results[state]["prior_rule"]["passes_all_comparisons"] for results in validation.values())]
    keys = ("revision", "expanded_revision", *ADMISSION.returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": hashes, "additional_receipts": sources, "upstream_fit": upstream, "upstream_folds": upstream_folds,
                     "candidate_folds": folds, "candidate_fit": fit, "coverage": coverage.to_dict(orient="index"),
                     "rules_from_2025": rules, "by_calendar": validation, "passes_both_calendars_by_regime": passed})
    print("Candidate opportunity rules passing both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
