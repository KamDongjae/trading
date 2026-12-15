"""Test whether capped-upside expectancy stabilizes the fixed raw-price direction policy."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_raw_price_direction as direction
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


LAG, FOUR, AUDIT, SCORE = direction.lag, direction.FOUR, direction.AUDIT, direction.SCORE
OUT = direction.OUT.with_stem("score_entry_binance_candle_funded_capped_price_expectancy")
UPPER_RETURN_PCT = 8.
METHOD = "price_only"
VARIANTS = ("expected_net", "upside_capped_net")
RANKING_FIELDS = (*VARIANTS, "low_loss_risk")
CUTS = LAG.CUTS
RETAIN = (.50, .70)
RANK_LOOKBACK = pd.Timedelta(days=90)


def features(rows):
    sign = np.where(rows.verdict.eq("LONG"), 1., -1.)
    raw = rows[list(direction.PRICE_INPUTS)].to_numpy(dtype=float)
    price = np.tanh(raw / list(direction.PRICE_INPUTS.values())) * sign[:, None]
    vol = np.log1p(rows[list(direction.COST_INPUTS)].to_numpy(dtype=float) / list(direction.COST_INPUTS.values()))
    return np.column_stack([*(rows.market_regime.eq(state).to_numpy(float) for state in SCORE.STATES),
        sign, price, vol, rows.probability, rows.raw_direction_confidence, rows.price_flat_probability])


def forecasts(known, offered):
    targets = known[["net_pct"]].assign(upside_capped_net=known.net_pct.clip(upper=UPPER_RETURN_PCT))
    weight = weighted_windows(known) * np.where(known.probability.ge(TARGET), 4., 1.)
    model = Ridge(alpha=20.).fit(features(known), targets, sample_weight=weight)
    x_future = features(offered)
    predicted = model.predict(x_future)
    if not np.isfinite(predicted).all():
        raise ValueError("Payoff estimates need finite prefill probabilities and closed price inputs")
    severe = known.net_pct.le(-UPPER_RETURN_PCT)
    pooled = float(np.average(severe, weights=weight))
    risk = (LogisticRegression(C=.12, max_iter=400).fit(features(known), severe, sample_weight=weight).predict_proba(x_future)[:, 1]
            if severe.value_counts().reindex([False, True], fill_value=0).min() >= MIN_CALIBRATION else pooled)
    return offered.assign(**{key: predicted[:, index] for index, key in enumerate(VARIANTS)}, low_loss_risk=-risk)


def trailing_ranks(history, offered):
    """Rank candidate scores against earlier signals without consulting their outcomes."""
    book = pd.concat([history, offered], ignore_index=True).sort_values("signal_at")
    if book.signal_at.duplicated().any():
        raise ValueError("A trailing payoff rank needs an unambiguous clock")
    time = book.signal_at.to_numpy()
    state = book.market_regime.to_numpy()
    positions = np.searchsorted(time, offered.signal_at.to_numpy())
    window = RANK_LOOKBACK.to_timedelta64()
    out = {}
    for floor in CUTS:
        score_ok = book.probability.ge(floor).to_numpy()
        ranks = np.full((len(offered), len(RANKING_FIELDS)), np.nan)
        values = book[list(RANKING_FIELDS)].to_numpy(dtype=float)
        for index, position in enumerate(positions):
            if not score_ok[position]:
                continue
            same = score_ok[:position] & (state[:position] == state[position])
            recent = time[:position] >= time[position] - window
            eligible = same & recent
            if eligible.sum() < MIN_CALIBRATION:
                eligible = same
            if eligible.sum() < MIN_CALIBRATION:
                continue
            preceding = values[:position][eligible]
            current = values[position]
            ranks[index] = ((preceding < current).sum(axis=0) + .5 * (preceding == current).sum(axis=0)) / len(preceding)
        for field, rank in zip(RANKING_FIELDS, ranks.T, strict=True):
            out[f"rank_{field}_{floor:.3f}"] = rank
    return offered.assign(**out)


def payoff_walk(earlier):
    prior = earlier[METHOD]
    forecasts_by_month, fits = [], []
    for month, offered in prior.groupby("block_start", sort=True):
        known = AUDIT.recent(prior, month)
        if known.signal_at.nunique() < 3 * MIN_CALIBRATION:
            continue
        fits.append(SCORE.fit_receipt(known, month))
        forecasts_by_month.append(forecasts(known, offered))
    if not forecasts_by_month:
        raise ValueError("Fit payoff terms on earlier out-of-time raw direction predictions")
    walked = pd.concat(forecasts_by_month, ignore_index=True)
    reference = earlier["fixed"].loc[lambda rows: rows.signal_at.isin(walked.signal_at)]
    return walked, reference, fits


def leave_winner(entered):
    wins = entered.loc[entered.net_pct.gt(0.)]
    if wins.empty:
        return FOUR.metric(entered)
    return FOUR.metric(entered.drop(wins.net_pct.idxmax()))


def inspect_rule(priced, fixed, state, floor, method, minimum=0., keep_fraction=None):
    if state != "all":
        priced, fixed = (rows.loc[rows.market_regime.eq(state)] for rows in (priced, fixed))
    reference = priced.loc[priced.probability.ge(floor)]
    if keep_fraction is not None:
        entered = reference.loc[reference[f"rank_{method}_{floor:.3f}"].ge(1. - keep_fraction)]
    else:
        entered = reference if method == "none" else reference.loc[reference[method].gt(minimum)]
    base = FOUR.compare(fixed, entered, priced)
    price_only = FOUR.compare(priced, entered, priced)
    raw_direction = direction.measure_direction(entered)
    uncapped_month = {month.isoformat() : FOUR.metric(entered.loc[entered.block_start.ne(month)])
                      for month in sorted(entered.block_start.unique())}
    without_winner = leave_winner(entered)
    paid = base["paid"]
    actual_direction_rate = raw_direction["gross_price_direction_accuracy_pct"]
    passed = bool(base["passes_with_same_count_improvement"] and price_only["passes_with_same_count_improvement"]
                  and base["losses_avoided_at_same_count"] > 0 and price_only["losses_avoided_at_same_count"] > 0
                  and without_winner["meets_55_and_positive_net_in_this_sample"] and actual_direction_rate is not None
                  and actual_direction_rate >= 100. * TARGET)
    return {"method": method, "score_floor": floor, "expected_payoff_floor": minimum if keep_fraction is None else None,
            "trailing_rank_keep_fraction": keep_fraction, "funded": paid, "raw_direction": raw_direction,
            "reference_at_own_cut": FOUR.metric(reference), "same_count_fixed": base["same_count_native"],
            "same_count_unfiltered_price_head": price_only["same_count_native"],
            "same_count_delta_vs_fixed_pct_points": base["net_delta_at_same_count_pct"],
            "same_count_delta_vs_price_pct_points": price_only["net_delta_at_same_count_pct"],
            "losses_avoided_vs_fixed": base["losses_avoided_at_same_count"],
            "losses_avoided_vs_price": price_only["losses_avoided_at_same_count"],
            "lift_vs_fixed_omit_each_month_pct_points": base["net_delta_by_month_omission"],
            "lift_vs_price_omit_each_month_pct_points": price_only["net_delta_by_month_omission"],
            "paid_omit_each_month": uncapped_month, "paid_without_best_winner": without_winner,
            "admission_score_order": base["score_order"], "passes": passed}


def choose(walked, fixed):
    records, rules, floors = {}, {}, {}
    for regime in ("all", *SCORE.STATES):
        scope = walked if regime == "all" else walked.loc[walked.market_regime.eq(regime)]
        options = {f"{mode}/{floor:.3f}": (mode, floor, 0., None) for mode in ("none", *VARIANTS) for floor in CUTS}
        for floor in CUTS:
            sample = scope.loc[scope.probability.ge(floor)]
            if len(sample) >= MIN_CALIBRATION:
                for mode in VARIANTS:
                    for fraction in RETAIN:
                        options[f"{mode}/{floor:.3f}/static{fraction:.2f}"] = (mode, floor, float(sample[mode].quantile(1. - fraction)), None)
                for mode in RANKING_FIELDS:
                    for fraction in RETAIN:
                        options[f"{mode}/{floor:.3f}/rolling{fraction:.2f}"] = (mode, floor, 0., fraction)
        samples = {name: inspect_rule(walked, fixed, regime, floor, mode, minimum, fraction)
                   for name,(mode,floor,minimum,fraction) in options.items()}
        good = [value for value in samples.values() if value["method"] != "none" and value["passes"]]
        records[regime] = samples
        floors[regime] = options
        if good:
            best = max(good, key=lambda row: (min(row["lift_vs_price_omit_each_month_pct_points"].values()),
                                             min(row["lift_vs_fixed_omit_each_month_pct_points"].values()), row["funded"]["n"]))
            rules[regime] = {"method": best["method"], "floor": best["score_floor"],
                             "minimum": best["expected_payoff_floor"], "keep_fraction": best["trailing_rank_keep_fraction"]}
    return rules, records, floors


def run(dataset=None):
    source, hashes, upstream, past, held = LAG.source_rows() if dataset is None else dataset
    reference_raw = direction.OUT.read_bytes()
    published = json.loads(reference_raw)
    mark = SCORE.REPLAY.BEFORE_2026
    prior_nominations, prior, _ = direction.train_walk(past)
    training = prior_nominations.loc[(prior_nominations.complete_at + AUDIT.SETTLEMENT_LAG).lt(mark)]
    origin = past.loc[(past.complete_at + AUDIT.SETTLEMENT_LAG).lt(mark)]
    known = prior[METHOD].loc[(prior[METHOD].complete_at + AUDIT.SETTLEMENT_LAG).lt(mark)]
    if SCORE.fit_receipt(training, mark) != published["prior_fit"]:
        raise ValueError("Earlier funded raw-price heads must reproduce the published model")
    score_history, fixed, folds = payoff_walk(prior)
    walked = trailing_ranks(score_history.iloc[:0], score_history)
    policies, learned, alternatives = choose(walked, fixed)
    print("Prior capped-expectancy rules", policies, "calibration rows", len(known), flush=True)
    validation = {}
    for calendar, offered in held.groupby("calendar"):
        current = direction.price_targets(LAG.nominate(LAG.admission.snapshot(origin, offered)))
        panel = direction.predict(training, current)
        options = trailing_ranks(score_history, forecasts(known, panel[METHOD]))
        states = validation[calendar] = {}
        for state in ("all", *SCORE.STATES):
            results = states[state] = {name: inspect_rule(options, panel["fixed"], state, floor, mode, minimum, fraction)
                                       for name,(mode,floor,minimum,fraction) in alternatives[state].items()}
            if state in policies:
                results["prior_rule"] = inspect_rule(options, panel["fixed"], state, **policies[state])
            original = results["none/0.550"]["funded"]
            expected = published["by_calendar"][calendar][state][METHOD]["paid"]
            if not all(np.isclose(original[key], expected[key], atol=1.e-10, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
                raise ValueError("Portfolio comparisons must reproduce the original at the same fixed cutoff")
        print(calendar, {mode: (states["up"][mode]["funded"]["n"], states["up"][mode]["funded"]["wins"],
                               states["up"][mode]["funded"]["sum_net_pct"])
                         for mode in ("none/0.550", "upside_capped_net/0.550/static0.70", "upside_capped_net/0.550/rolling0.70",
                                      "low_loss_risk/0.550/rolling0.70") if mode in states["up"]}, flush=True)

    passed = [state for state in policies if all(group[state]["prior_rule"]["passes"] for group in validation.values())]
    summary = {calendar: {state: {key: {k: row["funded"][k] for k in ("n","wins","win_pct","sum_net_pct")}
                                  | {"same_count_delta_vs_price_pct_points": row["same_count_delta_vs_price_pct_points"],
                                     "losses_avoided_vs_price": row["losses_avoided_vs_price"], "passes": row["passes"]}
                                  for key,row in options.items() if "/0.550" in key or key=="prior_rule"}
                          for state,options in states.items()} for calendar,states in validation.items()}
    write_json(OUT, {"status": "historical_validation", "observed_at_kst": kst_now().isoformat(), **{
        key: source[key] for key in ("revision", "expanded_revision", *LAG.RETURNS.PRIOR.paper.COSTS)},
        "sources": {**hashes, "raw_price_direction_sha256": sha256(reference_raw).hexdigest()},
        "scope": "Two previously priced, disjoint 2026 calendars, paired on the same fixed contract and close. "
                 "The price model continues choosing the side. The optional capped-payoff model only changes which scores enter.",
        "upstream_fit": upstream, "payoff_fit": SCORE.fit_receipt(known, mark), "payoff_monthly_fits": folds,
        "upside_cap_pct": UPPER_RETURN_PCT, "prior_cap_retention_choices": RETAIN, "prior_entry_sample_weight_multiplier": 4.,
        "trailing_rank_days": RANK_LOOKBACK.days, "trailing_minimum_same_regime_scores": MIN_CALIBRATION,
        "rules_from_2025": policies, "prior_tests": learned, "by_calendar": validation,
        "policy_admissions_by_calendar": summary, "passes_both_calendars_by_regime": passed})
    print("Eligibility on both funded calendars", passed, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
