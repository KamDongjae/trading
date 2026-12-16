"""Test a pre-entry veto for large losses on the frozen four-hour return score."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_return_scale as returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


FOUR = returns.calibration.paid_four
AUDIT = returns.STUDY.AUDIT
SCORE = returns.SCORE
OUT = returns.OUT.with_stem("score_entry_binance_candle_funded_return_tail_veto")
LOSS = -8.
RETENTIONS = (.50, .65, .80)
MODE = "constant_adjustment"
VOLATILITY = ("sd24", "range24", "atr_pct")


def side_rows(rows):
    return pd.concat([rows.assign(verdict=side, net_pct=rows[f"{side.lower()}_net_pct"],
                                  opposite_paid=rows[f"{opposite.lower()}_net_pct"].gt(0.))
                      for side, opposite in (("LONG", "SHORT"), ("SHORT", "LONG"))], ignore_index=True)


def risk_inputs(rows):
    sign = np.where(rows.verdict.eq("LONG"), 1., -1.)
    move = np.tanh(rows[["r4", "relative24"]].to_numpy() / [4., 10.]) * sign[:, None]
    volatility = np.log((rows[list(VOLATILITY)].to_numpy() + [.15, .5, .2]) / [1., 5., 2.]).clip(-3., 3.)
    regime = np.column_stack([rows.market_regime.eq(state) for state in SCORE.STATES])
    return np.column_stack([move, volatility, sign, regime])


def forecast(past, offered):
    known = side_rows(past).loc[lambda rows: rows.opposite_paid]
    label = known.net_pct.le(LOSS)
    if label.value_counts().reindex([False, True], fill_value=0).min() < MIN_CALIBRATION:
        raise ValueError("The earlier opposite-winning contracts need enough ordinary and severe losses")
    distribution = returns.fit_distribution(past, MODE)
    ranked = returns.calibration.actions(returns.forecast_return(offered, distribution, MODE))
    model = LogisticRegression(C=.08, max_iter=400)
    with threadpool_limits(limits=1):
        model.fit(risk_inputs(known), label, sample_weight=returns.weighted_windows(known))
        conditional = model.predict_proba(risk_inputs(ranked))[:, 1]
    opposite = ranked.calibrated_short.where(ranked.verdict.eq("LONG"), ranked.calibrated_long)
    return ranked.assign(severe_loss_probability=opposite * conditional)


def ranked_positions(actions):
    return FOUR.top(actions, ["probability"])


def entered_positions(ranked):
    return ranked.loc[ranked.probability.ge(TARGET)]


def compare(entered, ceiling):
    selected = entered.loc[entered.severe_loss_probability.le(ceiling)]
    score_matched = FOUR.compare(entered, selected, selected)
    low_volatility = entered.assign(probability=-entered.sd24)
    vol_matched = FOUR.compare(low_volatility, selected, selected)
    count = score_matched["paid"]["losses_at_least_8_pct"]
    saved = score_matched["same_count_native"]["losses_at_least_8_pct"] - count
    saved_vs_volatility = vol_matched["same_count_native"]["losses_at_least_8_pct"] - count
    return {**score_matched, "risk_ceiling": ceiling,
            "severe_losses_avoided_at_same_count": saved,
            "low_volatility_control": vol_matched["same_count_native"],
            "net_delta_vs_low_volatility_pct": vol_matched["net_delta_at_same_count_pct"],
            "net_delta_vs_low_volatility_omitting_each_month_pct": vol_matched["net_delta_by_month_omission"],
            "severe_losses_avoided_vs_low_volatility": saved_vs_volatility,
            "passes_55_profit_tail_and_controls": bool(saved > 0 and saved_vs_volatility >= 0
                                                         and score_matched["passes_with_same_count_improvement"]
                                                         and vol_matched["passes_with_same_count_improvement"])}


def scope(rows, state):
    return rows if state == "all" else rows.loc[rows.market_regime.eq(state)]


def prior_picks(earlier):
    folds = []
    for month, future in earlier.groupby("block_start"):
        known = AUDIT.recent(earlier, month)
        if known.signal_at.nunique() < 3 * MIN_CALIBRATION:
            continue
        opposite_winners = side_rows(known).loc[lambda rows: rows.opposite_paid]
        groups = opposite_winners.net_pct.le(LOSS).value_counts().reindex([False, True], fill_value=0)
        if groups.min() < MIN_CALIBRATION:
            continue
        SCORE.fit_receipt(known, month)
        folds.append(entered_positions(ranked_positions(forecast(known, future))))
    return pd.concat(folds, ignore_index=True)


def learn(walked):
    trials, rules = {}, {}
    for state in ("all", *SCORE.STATES):
        prior = scope(walked, state)
        trials[state] = {str(fraction): compare(prior, float(prior.severe_loss_probability.quantile(fraction)))
                         for fraction in RETENTIONS} if len(prior) else {}
        passing = [trial for trial in trials[state].values() if trial["passes_55_profit_tail_and_controls"]]
        if passing:
            best = max(passing, key=lambda trial: (min(trial["net_delta_by_month_omission"].values()), trial["paid"]["n"]))
            rules[state] = best["risk_ceiling"]
    return trials, rules


def evaluate(actions, trials, rules):
    ranked = ranked_positions(actions)
    report = {}
    for state in ("all", *SCORE.STATES):
        entered = entered_positions(scope(ranked, state))
        severe = entered.net_pct.le(LOSS)
        direction = returns.direction_order(scope(actions, state))
        tests = {fraction: compare(entered, prior["risk_ceiling"]) for fraction, prior in trials[state].items()}
        report[state] = {"unfiltered_55": FOUR.metric(entered), "same_contract_direction_order": direction,
                         "severe_loss_brier_at_55": float((entered.severe_loss_probability - severe).pow(2).mean()) if len(entered) else None,
                         "frozen_2025_quantile_tests": tests}
        if state in rules:
            report[state]["frozen_2025_rule"] = next(test for test in tests.values() if test["risk_ceiling"] == rules[state])
    return report


def priced_books(*, feature_builder=None):
    source, supplement, hashes = returns.archive.sources()
    original = returns.archive.context.observations(source, supplement)
    rows = returns.calibration.contracts(original)
    rows = returns.paid_labels(rows, source["fee_per_side"], source["slippage_per_side"])
    rows = (feature_builder or returns.archive.context.RE.inputs)(rows)
    if not np.isfinite(rows[["r4", "relative24", *VOLATILITY]]).all(axis=None) or rows[list(VOLATILITY)].lt(0.).any(axis=None):
        raise ValueError("The tail model requires verified closed-hour features for every priced contract")
    paired = side_rows(rows)
    if (paired.net_pct.le(LOSS) & ~paired.opposite_paid).any():
        raise ValueError("An exact severe loss must imply a funded win on the opposite side for this model")
    train, *validation = returns.PRIOR.CALENDARS
    earlier = rows.loc[rows.calendar.eq(train)]
    held = rows.loc[rows.calendar.isin(validation)]
    cutoff = SCORE.REPLAY.BEFORE_2026
    fit = SCORE.fit_receipt(earlier, cutoff)
    if set(held.calendar) != set(validation) or held.signal_at.lt(cutoff).any() or held.duplicated(["signal_at", "contract"]).any():
        raise ValueError("Use two distinct held-out paid calendars after the earlier-only fit")
    return source, hashes, fit, earlier, held


def run():
    source, hashes, fit, earlier, held = priced_books()
    print("Testing severe-loss veto on the frozen funded score", fit["clocks"], "training clocks", flush=True)
    trials, rules = learn(prior_picks(earlier))
    result = {name: evaluate(forecast(earlier, group), trials, rules) for name, group in held.groupby("calendar")}
    passed = [state for state in rules if all(report[state]["frozen_2025_rule"]["passes_55_profit_tail_and_controls"]
                                               and report[state]["same_contract_direction_order"]["fixed"]["ordering_supported"]
                                               for report in result.values())]
    keys = ("revision", "expanded_revision", *returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": hashes, "fit": fit, "parent_method": MODE, "severe_loss_pct": LOSS,
                     "earlier_out_of_time_trials": trials, "rules_from_2025": rules,
                     "by_calendar": result, "passes_both_calendars_by_regime": passed})
    print("Severe-loss veto earlier rules", rules, "passed both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
