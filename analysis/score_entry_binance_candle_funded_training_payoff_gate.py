"""Test a positive payoff requirement on the funded direction training arms."""

import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor, Ridge
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_direction_training_window as window
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import read_json, write_json


MONTH, ADMISSION, AUDIT, CAL, SCORE = window.MONTH, window.ADMISSION, window.AUDIT, window.CAL, window.SCORE
FOUR = window.nomination.FOUR
SCORERS = window.METHODS[1:]
GATES = ("conditional_net", "direct_net", "both_positive")
OUT = window.OUT.with_stem("score_entry_binance_candle_funded_training_payoff_gate")
PAYOUT_CAP = 25.


def design(rows):
    sign = np.where(rows.verdict.eq("LONG"), 1., -1.)
    movement = np.tanh(rows[["r1", "r4", "relative24"]].to_numpy() / [2., 4., 10.])
    states = np.column_stack([rows.market_regime.eq(state) for state in SCORE.STATES])
    scale = (2. * rows.sd24.to_numpy()).clip(min=.25)
    location = 2. * rows.location24.to_numpy() - 1.
    x = np.column_stack([sign, states, movement * sign[:, None], location * sign, 3. * rows.flow4 * sign,
                         np.log(scale).clip(-3., 3.), np.abs(movement)])
    return x, scale


def fit_payoff(rows):
    sample_weights = window.weights(rows) / 2.
    paid = pd.concat([rows.assign(verdict=side, net_pct=rows[field], weight=sample_weights)
                      for side, field in zip(("LONG", "SHORT"), window.PAYOUTS, strict=True)], ignore_index=True)
    x, scale = design(paid)
    cashflow = paid.net_pct.to_numpy().clip(-PAYOUT_CAP, PAYOUT_CAP)
    win = cashflow > 0.
    magnitude = (np.abs(cashflow) / scale).clip(min=.001)
    amount = tuple(GammaRegressor(alpha=.2, max_iter=400).fit(x[mask], magnitude[mask], sample_weight=paid.weight.loc[mask])
                   for mask in (win, ~win))
    net = Ridge(alpha=25.).fit(x, cashflow, sample_weight=paid.weight)
    return (*amount, net)


def estimated(actions, estimates):
    gain_model, loss_model, net_model = estimates
    ranked = FOUR.top(actions, ["probability"])
    x, scale = design(ranked)
    gain, loss = ((model.predict(x) * scale).clip(0., PAYOUT_CAP) for model in (gain_model, loss_model))
    conditional = ranked.probability * gain - (1. - ranked.probability) * loss
    direct = net_model.predict(x)
    return ranked.assign(conditional_net=conditional, direct_net=direct, both_positive=np.minimum(conditional, direct))


def forecast(previous, external, offered, cutoff):
    scores, proof = window.project(previous, external, offered, cutoff)
    rows = window.training_sets(previous, external, cutoff)[-1]
    payout = fit_payoff(rows)
    return scores, {method: estimated(scores[method], payout) for method in SCORERS}, proof


def compare(book, scorer, gate, state, cut):
    raw, fixed, scored = (ADMISSION.scope(book[name], state) for name in ("raw", "fixed", scorer))
    estimates = ADMISSION.scope(book[f"estimated_{scorer}"], state)
    parent = FOUR.top(fixed, ["probability"])
    at_score = estimates.loc[estimates.probability.ge(cut)]
    admissible = at_score if gate == "score_only" else at_score.loc[at_score[gate].gt(0.)]
    against_score = FOUR.compare(estimates, admissible, estimates)
    against_parent = FOUR.compare(parent, admissible, estimates)
    against_raw = FOUR.compare(raw, admissible, estimates)
    live_clocks = admissible.signal_at
    paired = ADMISSION.returns.direction_order(scored.loc[scored.signal_at.isin(live_clocks)])
    parent_paired = ADMISSION.returns.direction_order(fixed.loc[fixed.signal_at.isin(live_clocks)])["fixed"]["score_order_pct"]
    concordance, raw_concordance = (paired[name]["score_order_pct"] for name in ("fixed", "raw"))
    supported = (paired["fixed"]["ordering_supported"] and
                 all(value is not None for value in (concordance, raw_concordance, parent_paired))
                 and concordance > max(raw_concordance, parent_paired))
    passed = supported and all(c["passes_with_same_count_improvement"] for c in (against_score, against_parent, against_raw))
    return {"cut": cut, "gate": gate, "score_only_positions": len(at_score), "paid": against_score["paid"],
            "against_score_only": against_score, "against_parent": against_parent, "against_raw": against_raw,
            "paired_direction_on_admitted_clocks": paired, "parent_direction_on_admitted_clocks_pct": parent_paired,
            "passes_all_comparisons": bool(passed)}


def choose_rules(prior):
    result = {}
    for state in SCORE.STATES:
        ready = []
        for scorer in SCORERS:
            for gate in GATES:
                for cut in CAL.contract.pair.CUTS:
                    proof = compare(prior, scorer, gate, state, cut)
                    if proof["passes_all_comparisons"]:
                        worst = min(min(proof[key]["net_delta_by_month_omission"].values())
                                    for key in ("against_score_only", "against_parent", "against_raw"))
                        ready.append((worst, proof["paid"]["n"], -cut, scorer, gate))
        if ready:
            _, _, neg_cut, scorer, gate = max(ready)
            result[state] = {"scorer": scorer, "gate": gate, "cut": -neg_cut}
    return result


def fit_walk(actions, external):
    selected, controls = window.nomination.build_book(actions)
    parts, receipts = [], {}
    for month, offered in selected.groupby("block_start", sort=True):
        previous = AUDIT.recent(selected, month)
        if window.nomination.readiness(previous):
            scored, forecasts, proof = forecast(previous, external, offered, month)
            refs = {name: rows.loc[rows.block_start.eq(month)] for name, rows in controls.items()}
            parts.append({**refs, **scored, **{f"estimated_{name}": arm for name, arm in forecasts.items()}})
            receipts[month.isoformat()] = proof
    if not parts:
        raise ValueError("The expected payoff comparison requires earlier out-of-time forecasts")
    return selected, {name: pd.concat([part[name] for part in parts], ignore_index=True) for name in parts[0]}, receipts


def run():
    previous = read_json(window.OUT)
    with threadpool_limits(limits=1):
        external, archives = window.archived_training(previous)
    if archives != previous["additional_receipts"]:
        raise ValueError("The payoff gate must keep the direction model's earlier funded archives")
    source, hashes, upstream, earlier, held = ADMISSION.archive.priced_books()
    dates = held[["calendar", "signal_at", "timestamp", "complete_at"]].drop_duplicates().sort_values("timestamp")
    if previous["sources"] != hashes or dates.timestamp.shift(-1).lt(dates.complete_at).any():
        raise ValueError("Use the same two separate four-hour test calendars and costs")
    results = {}
    with threadpool_limits(limits=1):
        training, prior, upstream_folds = MONTH.prior_forecasts(earlier)
        known, fit_prior, folds = fit_walk(prior[window.PARENT], external)
        rules = choose_rules(fit_prior)
        print("Pre-2026 payoff gate rules", rules, flush=True)
        coefficients, _ = MONTH.fit(training)
        for calendar, sample in held.groupby("calendar"):
            scored_parent = CAL.actions(ADMISSION.apply_recalibration(ADMISSION.snapshot(earlier, sample), coefficients[window.PARENT]))
            selected, control = window.nomination.build_book(scored_parent)
            scored, estimates, fit = forecast(known, external, selected, SCORE.REPLAY.BEFORE_2026)
            if fit != previous["training_windows"]:
                raise ValueError("The direction fits must keep their published earlier training receipts")
            book = {**control, **scored, **{f"estimated_{name}": arm for name, arm in estimates.items()}}
            scope_book = {}
            for state in ("all", *SCORE.STATES):
                row = {name: {gate: compare(book, name, gate, state, TARGET) for gate in ("score_only", *GATES)} for name in SCORERS}
                for name in SCORERS:
                    reference = previous["by_calendar"][calendar][state][name]["paid"]
                    control_paid = row[name]["score_only"]["paid"]
                    if not all(np.isclose(control_paid[key], reference[key], atol=1.e-10, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
                        raise ValueError("The no-payoff-filter arm must reproduce the earlier direction portfolio")
                if state in rules:
                    row["prior_rule"] = compare(book, state=state, **rules[state])
                scope_book[state] = row
            results[calendar] = scope_book
            print(calendar, {name: {gate: (arm["paid"]["n"], arm["paid"]["win_pct"])
                                    for gate, arm in scope_book["all"][name].items()} for name in SCORERS}, flush=True)
    passed = [state for state in rules if all(block[state]["prior_rule"]["passes_all_comparisons"] for block in results.values())]
    fields = ("revision", "expanded_revision", *ADMISSION.returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in fields}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": hashes, "additional_receipts": archives, "archive_fit": upstream, "upstream_folds": upstream_folds,
                     "gate_folds": folds, "training_windows": fit, "payoff_label_cap_pct": PAYOUT_CAP,
                     "rules_from_2025": rules, "by_calendar": results, "passes_both_calendars_by_regime": passed})
    print("Payoff gates passing both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
