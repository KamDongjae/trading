"""Test partially pooled price-direction effects by market regime on fixed contract nominations."""

from hashlib import sha256
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_raw_price_direction as raw
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


OUT = raw.OUT.with_stem("score_entry_binance_candle_funded_raw_direction_regime_interactions")
POOLED = "price_only"
INTERACTION_SCALE = .5


def interactions(rows, with_lag):
    pooled = raw.price_features(rows, with_lag)
    states = len(raw.SCORE.STATES)
    gates = pooled[:, :states]
    closed_returns = pooled[:, states:states + len(raw.PRICE_INPUTS)]
    local = (gates[:, :, None] * closed_returns[:, None, :]).reshape(len(rows), states * len(raw.PRICE_INPUTS))
    return np.column_stack([pooled, INTERACTION_SCALE * local])


def with_baseline_prior(rows, with_lag):
    anchors = rows[raw.HEADS].to_numpy(dtype=float).clip(1.e-6, 1.)
    prior = np.log(anchors[:, 0] / anchors[:, 1]).clip(-3., 3.) / 3.
    return np.column_stack([interactions(rows, with_lag), prior])


DESIGNS = {"regime_interactions": interactions, "regime_interactions_with_baseline_prior": with_baseline_prior}


def fit_designs(earlier, designs):
    pooled, *cost_terms = raw.fit(earlier, methods=(POOLED,))
    known = earlier.loc[earlier.price_sign.ne(0.)]
    label = known.price_sign.gt(0.)
    weight = weighted_windows(known)
    scores = {name: LogisticRegression(C=.10, max_iter=500).fit(design(known, False), label, sample_weight=weight)
              for name, design in designs.items()}
    return ({**pooled, **scores}, *cost_terms)


def forecast_designs(fitted, offered, designs):
    models, *cost_terms = fitted
    output = {"fixed": raw.FOUR.top(raw.CAL.actions(offered), ["probability"])}
    for name, design in ((POOLED, raw.price_features), *designs.items()):
        rows = raw.forecast(({POOLED: models[name]}, *cost_terms), offered, POOLED, price_design=design)
        output[name] = rows.assign(net_pct=rows.long_net_pct.where(rows.verdict.eq("LONG"), rows.short_net_pct))
    return output


def predict(earlier, offered, *, designs=DESIGNS):
    return forecast_designs(fit_designs(earlier, designs), offered, designs)


def evaluate(panel, name, floor):
    result = raw.compare(panel, name, floor)
    trial = panel[name]
    same_count = raw.FOUR.compare(panel[POOLED], trial.loc[trial.probability.ge(floor)], trial)
    prior_direction = raw.measure_direction(panel[POOLED])
    net = result["paid"]
    accepted = trial.loc[trial.probability.ge(floor)]
    best_removed = raw.FOUR.metric(accepted.drop(accepted.net_pct.idxmax())) if len(accepted) else net
    actual = result["raw_direction_on_all_nominated"]
    return {"funded": net, "gross_price_direction": actual, "gross_price_direction_at_cut": result["raw_direction_at_55"],
            "same_pooled_clock_price_directions_added": actual["correct"] - prior_direction["correct"],
            "same_count_pooled_net_delta_pct_points": same_count["net_delta_at_same_count_pct"],
            "same_count_pooled_losses_avoided": same_count["losses_avoided_at_same_count"],
            "same_count_pooled_net_delta_omit_each_month": same_count["net_delta_by_month_omission"],
            "same_count_fixed_net_delta_pct_points": result["net_delta_at_same_count_pct"],
            "funded_without_best_trade": best_removed,
            "passes": bool(result["passes_direction_and_funded_target"]
                           and same_count["passes_with_same_count_improvement"] and same_count["losses_avoided_at_same_count"] > 0
                           and actual["correct"] > prior_direction["correct"] and best_removed["meets_55_and_positive_net_in_this_sample"])}


def run():
    source, hashes, _, earlier, held = raw.lag.source_rows()
    saved = raw.OUT.read_bytes()
    original = json.loads(saved)
    mark = raw.SCORE.REPLAY.BEFORE_2026
    nominated, walked, folds = raw.train_walk(earlier, predictor=predict)
    settled = nominated.loc[(nominated.complete_at + raw.AUDIT.SETTLEMENT_LAG).lt(mark)]
    origin = earlier.loc[(earlier.complete_at + raw.AUDIT.SETTLEMENT_LAG).lt(mark)]
    if raw.SCORE.fit_receipt(settled, mark) != original["prior_fit"]:
        raise ValueError("Regime comparisons must use the original pre-2026 nominated clocks")

    def compare(panel, state):
        fixture = raw.lag.scope(panel, state)
        return {f"{name}/{floor:.3f}": evaluate(fixture, name, floor)
                for name in (POOLED, *DESIGNS) for floor in raw.lag.CUTS}

    states = ("all", *raw.SCORE.STATES)
    prior = {state: compare(walked, state) for state in states}
    rules = {}
    for state, options in prior.items():
        eligible = [key for key, item in options.items() if item["passes"]]
        if eligible:
            rules[state] = max(eligible, key=lambda key: (min(options[key]["same_count_pooled_net_delta_omit_each_month"].values()),
                                                        options[key]["funded"]["n"]))
    print("Pre-2026 regime-direction rules", rules, flush=True)
    validation = {}
    for calendar, offered in held.groupby("calendar"):
        current = raw.price_targets(raw.lag.nominate(raw.lag.admission.snapshot(origin, offered)))
        panel = predict(settled, current)
        measured = validation[calendar] = {state: compare(panel, state) for state in states}
        for state, options in measured.items():
            paid = options[f"{POOLED}/{TARGET:.3f}"]["funded"]
            expected = original["by_calendar"][calendar][state][POOLED]["paid"]
            if any(not np.isclose(paid[key], expected[key], atol=1.e-10, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
                raise ValueError("The paid price-only control must reproduce its published evidence")
        print(calendar, {key: item["funded"] for key, item in measured["all"].items() if key.endswith("/0.550")}, flush=True)

    adopted = [state for state, key in rules.items() if all(group[state][key]["passes"] for group in validation.values())]
    summary = {calendar: {state: {key: {**{name: item["funded"][name] for name in ("n", "wins", "win_pct", "sum_net_pct")},
                                        **{name: item[name] for name in ("same_pooled_clock_price_directions_added",
                                            "same_count_pooled_net_delta_pct_points", "same_count_pooled_losses_avoided", "passes")}}
                                  for key, item in options.items() if key.endswith("/0.550") or key == rules.get(state)}
                           for state, options in group.items()} for calendar, group in validation.items()}
    write_json(OUT, {"status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     **{key: source[key] for key in ("revision", "expanded_revision", *raw.lag.RETURNS.PRIOR.paper.COSTS)},
                     "score_floor": TARGET, "sources": {**hashes, "raw_price_direction_sha256": sha256(saved).hexdigest()},
                     "scope": "Previously priced disjoint 2026 calendars; same nominated contract, holding period and costs. "
                              "Only the up/down price model changes. Earlier out-of-time comparisons select a candidate cutoff per regime.",
                     "interaction_scale": INTERACTION_SCALE, "folds": folds, "rules_from_2025": rules, "prior_tests": prior,
                     "by_calendar": validation, "policy_admissions_by_calendar": summary, "passes_both_calendars_by_regime": adopted})
    print("Regimes passing both funded calendars", adopted, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
