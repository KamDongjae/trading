"""Separate the direction of small and cost-covering four-hour price moves."""

from functools import partial
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_raw_direction_regime_interactions as evidence
import score_entry_binance_candle_monthly_price_refresh_replay as calendar
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


RAW, REF, STUDY, INDEPENDENT = calendar.RAW, calendar.REF, calendar.STUDY, calendar.independent
OUT = RAW.OUT.with_stem("score_entry_binance_candle_funded_move_size")
REPLAY = RAW.OUT.with_stem("score_entry_binance_candle_move_size_replay")
RECEIPTS = OUT.parent / ".cache/binance_move_size_receipts.json"
MODEL = "price_only"
VARIANTS = ("separate_move_directions", "separate_move_directions_and_costs")
BRANCHES = ((False, -1.), (False, 1.), (True, -1.), (True, 1.))


def break_even_log_move(fee, slip):
    return np.log1p(fee) - np.log1p(-fee) + np.log1p(slip) - np.log1p(-slip)


def size_design(rows):
    signed = RAW.price_features(rows, False)
    states = len(RAW.SCORE.STATES)
    volatility = np.log1p(rows[list(RAW.COST_INPUTS)].to_numpy(dtype=float) / list(RAW.COST_INPUTS.values()))
    return np.column_stack([signed[:, :states], np.abs(signed[:, states:]), volatility])


def direction_design(rows, large):
    signed = RAW.price_features(rows, False)
    large = np.broadcast_to(large, len(rows)).astype(float)
    return np.column_stack([signed, large, .5 * large[:, None] * signed[:, len(RAW.SCORE.STATES):]])


def fit(known, barrier):
    base = RAW.fit(known, methods=(MODEL,))
    observed = known.loc[known.price_sign.ne(0.)]
    large = np.log(observed.raw_price_ratio).abs().ge(barrier)
    weights = weighted_windows(observed)
    if min(int(large.sum()), int((~large).sum())) < MIN_CALIBRATION:
        return {"base": base}
    scale = LogisticRegression(C=.10, max_iter=500).fit(size_design(observed), large, sample_weight=weights)
    direction = LogisticRegression(C=.10, max_iter=500).fit(direction_design(observed, large), observed.price_sign.gt(0.),
                                                             sample_weight=weights)
    anchored = RAW.cost_anchors(observed)
    branches = {}
    for size, sign in BRANCHES:
        group = anchored.loc[large.eq(size) & anchored.price_sign.eq(sign)]
        branches[size, sign] = (RAW.CAL.fit_adjustment(group, RAW.lag.RETURNS.REGIME_MODE, design_matrix=RAW.cost_features)
                                if len(group) >= MIN_CALIBRATION else base[1][sign])
    return {"base": base, "size": scale, "direction": direction, "funded_by_size_and_sign": branches}


def stratified_forecasts(fitted, offered):
    _, sign_costs, flat_rate, state_rate, flat_paid = fitted["base"]
    flat = offered.market_regime.map(state_rate).fillna(flat_rate).to_numpy()
    large = fitted["size"].predict_proba(size_design(offered))[:, 1]
    up = {size: fitted["direction"].predict_proba(direction_design(offered, size))[:, 1] for size in (False, True)}
    nonflat = {False: (1. - flat) * (1. - large), True: (1. - flat) * large}
    branch_mass = {(size, sign): nonflat[size] * (up[size] if sign == 1. else 1. - up[size]) for size, sign in BRANCHES}
    down = branch_mass[False, -1.] + branch_mass[True, -1.]
    rise = branch_mass[False, 1.] + branch_mass[True, 1.]
    if not np.allclose(down + flat + rise, 1., atol=1.e-10, rtol=0.):
        raise ValueError("Move size and direction must describe one price distribution")
    anchored = RAW.cost_anchors(offered)

    def funded(coefficients):
        return RAW.CAL.apply_adjustment(anchored, coefficients, RAW.lag.RETURNS.REGIME_MODE,
                                        design_matrix=RAW.cost_features)[RAW.HEADS].to_numpy()

    original_paid = flat[:, None] * flat_paid + down[:, None] * funded(sign_costs[-1.]) + rise[:, None] * funded(sign_costs[1.])
    updated_paid = flat[:, None] * flat_paid + sum(branch_mass[key][:, None] * funded(coefficients)
                                                  for key, coefficients in fitted["funded_by_size_and_sign"].items())
    return {variant: RAW.assign_price_forecast(offered, rise, down, flat, probabilities)
            for variant, probabilities in zip(VARIANTS, (original_paid, updated_paid), strict=True)}


def predict(fitted, offered):
    base = RAW.forecast(fitted["base"], offered, MODEL)
    result = {"fixed": RAW.FOUR.top(RAW.CAL.actions(offered), ["probability"]), MODEL: base}
    result.update(stratified_forecasts(fitted, offered) if "size" in fitted else dict.fromkeys(VARIANTS, base))
    return {name: rows.assign(net_pct=rows.long_net_pct.where(rows.verdict.eq("LONG"), rows.short_net_pct))
            for name, rows in result.items()}


def historical(source, hashes, earlier, later, prior, barrier):
    previous, walked, folds = RAW.train_walk(earlier, predictor=lambda known, offered: predict(fit(known, barrier), offered))
    cutoff = RAW.SCORE.REPLAY.BEFORE_2026
    known = previous.loc[(previous.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    origin = earlier.loc[(earlier.complete_at + RAW.AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    fit_note = RAW.SCORE.fit_receipt(known, cutoff)
    if fit_note != prior["prior_fit"]:
        raise ValueError("Use the same earlier paid clock and original contract for each direction fit")

    def audit(panel):
        return {state: {f"{name}/{floor:.3f}": evidence.evaluate(RAW.lag.scope(panel, state), name, floor)
                        for name in (MODEL, *VARIANTS) for floor in RAW.lag.CUTS} for state in ("all", *RAW.SCORE.STATES)}

    prior_rules = audit(walked)
    locked = {}
    for state, options in prior_rules.items():
        candidates = [key for key, item in options.items() if not key.startswith(f"{MODEL}/") and item["passes"]]
        if candidates:
            locked[state] = max(candidates, key=lambda key: (min(options[key]["same_count_pooled_net_delta_omit_each_month"].values()),
                                                              options[key]["funded"]["n"]))
    fitted, held, compact = fit(known, barrier), {}, {}
    for name, rows in later.groupby("calendar"):
        current = RAW.price_targets(RAW.lag.nominate(RAW.lag.admission.snapshot(origin, rows)))
        held[name] = audit(predict(fitted, current))
        groups = compact[name] = {}
        for state, options in held[name].items():
            actual = options[f"{MODEL}/{TARGET:.3f}"]["funded"]
            expected = prior["by_calendar"][name][state][MODEL]["paid"]
            if any(not np.isclose(actual[key], expected[key], atol=1.e-9, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
                raise ValueError("Reproduce the published price-only control before comparing move size")
            groups[state] = {key: {**{field: item["funded"][field] for field in ("n", "wins", "win_pct", "sum_net_pct")},
                                  **{field: item[field] for field in ("gross_price_direction", "same_count_pooled_net_delta_pct_points",
                                                                     "same_count_pooled_losses_avoided", "passes")}}
                             for key, item in options.items() if key.endswith("/0.550") or key == locked.get(state)}
        print(name, compact[name]["all"], flush=True)
    confirmed = [state for state, key in locked.items() if all(group[state][key]["passes"] for group in held.values())]
    nonflat = known.loc[known.price_sign.ne(0.)]
    counts = pd.crosstab(np.log(nonflat.raw_price_ratio).abs().ge(barrier), nonflat.price_sign)
    report = {**{key: source[key] for key in ("revision", "expanded_revision", *REF.COST)}, "status": "historical_validation",
              "observed_at_kst": kst_now().isoformat(), "sources": hashes, "fit": fit_note, "folds": folds,
              "gross_move_barrier_log_pct": 100. * barrier, "observations_by_gross_size": {
                  "below_cost_barrier": int(counts.loc[False].sum()), "at_or_above_cost_barrier": int(counts.loc[True].sum())},
              "rules_from_2025": locked, "prior_tests": prior_rules, "by_calendar": held, "policy_admissions_by_calendar": compact,
              "passes_both_calendars_by_regime": confirmed,
              "scope": "Learn the probability of a gross move large enough to cover fee and slippage, then the direction within "
                       "each size class. Compare the original funded-win calibration with new class-specific calibration against exact "
                       "fees, slippage and funding. Both predict sign and hurdle probabilities from pre-entry inputs only."}
    write_json(OUT, report)
    return fitted, locked


def main():
    expanded, baseline, registered = REF.registered_models()
    book, leaders, prior, hashes = calendar.sources()
    forecast_calendar, original = REF.verified_plan(book, registered, baseline)
    if not REPLAY.is_file():
        settings, archive_hashes, _, earlier, later = RAW.lag.admission.archive.priced_books()
        if (any(prior["sources"].get(key) != value for key, value in archive_hashes.items())
                or prior["prior_fit"] != registered["metadata"]["training"]):
            raise ValueError("The new gross size fit needs the published earlier price labels and costs")
        barrier = break_even_log_move(book["fee_per_side"], book["slippage_per_side"])
        fitted, rules = historical(settings, {**archive_hashes, **hashes}, earlier, later, prior, barrier)
        offered = calendar.closed_holdout(leaders, original, expanded, baseline, registered)
        draft = {name: rows.set_index(REF.KEYS) for name, rows in predict(fitted, offered.reset_index()).items() if name != "fixed"}
        reference = original.set_index(REF.KEYS).sort_index()
        anchor = draft[MODEL]
        fields = ["probability", "price_up_probability", "price_down_probability", "price_flat_probability"]
        if (not anchor.index.equals(reference.index) or not anchor.verdict.eq(reference.verdict).all()
                or not np.allclose(anchor[fields], reference[fields], atol=1.e-9, rtol=0.)):
            raise ValueError("The move-size comparison must reproduce the original score on every independent clock")
        for name in VARIANTS:
            reference[f"{name}_verdict"] = draft[name].verdict
            reference[f"{name}_probability"] = draft[name].probability
        fields = [*REF.FIELDS, *(f"{name}_{field}" for name in VARIANTS for field in ("verdict", "probability"))]
        plan = STUDY.settlement.records(reference.reset_index().sort_values("signal_at"), fields)
        report = {**{key: book[key] for key in ("revision", "expanded_revision", *REF.COST)}, "status": "sealed_before_pricing",
                  "observed_at_kst": kst_now().isoformat(), "sources": {**hashes, "earlier_move_size_sha256": sha256(OUT.read_bytes()).hexdigest()},
                  "original_calendar_sha256": book["seal_sha256"], "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
                  "earlier_rules": rules, "variants": VARIANTS, "scored_clocks": len(forecast_calendar)}
        write_json(REPLAY, report)
    else:
        report = json.loads(REPLAY.read_bytes())
    rebuilt = INDEPENDENT.verified_plan(report, original, {**hashes, "earlier_move_size_sha256": sha256(OUT.read_bytes()).hexdigest()})
    if report["status"] != "settled":
        INDEPENDENT.settle(report, rebuilt, book, output=REPLAY, receipts=RECEIPTS)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
