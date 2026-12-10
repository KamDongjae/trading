"""Test prefill loss filters with unchanged trade directions, costs and hold times."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_direct_regime as direct
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


limits = direct.limits
movement = direct.movement
OUTPUT = limits.archive.ROOT / "results/score_entry_binance_candle_prefill_loss_filter.json"
CONTEXT = ["block_start", "market_regime", "verdict"]
STATES = movement.REGIMES
SIDES = ("LONG", "SHORT")
GUARDS = ("net_payoff", "downside_adjusted_payoff", "low_expected_loss")
RANKS = ("base_probability", "signed_prefill_move", *GUARDS)
QUANTILES = (.35, .50, .65, .80)
FEATURES = [*direct.BASE_FEATURES, *direct.PREFILL_FEATURES, "signed_prefill_move", "signed_prefill_relative"]


def directional_inputs(rows, side):
    sign = 1 if side == "LONG" else -1
    return rows.assign(signed_prefill_move=sign * rows.prefill_move_pct,
                       signed_prefill_relative=sign * (rows.prefill_move_pct - rows.prefill_market_pct))


def fit_payoff(training, side):
    earlier = directional_inputs(training, side)
    signed = earlier[f"{side.lower()}_net_pct"]
    weight = weighted_windows(earlier)
    models = {}
    for key, response in (("gain", signed.clip(lower=0)), ("loss", (-signed).clip(lower=0))):
        target = response.clip(upper=response.quantile(.98))
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True, add_indicator=True),
                              StandardScaler(), Ridge(alpha=40.))
        model.fit(earlier[FEATURES], target, ridge__sample_weight=weight / weight.mean())
        models[key] = model
    return models


def score_payoff(models, validation, side):
    current = directional_inputs(validation, side)
    forecasts = {key: model.predict(current[FEATURES]).clip(min=0) for key, model in models.items()}
    return current.assign(net_payoff=forecasts["gain"] - forecasts["loss"],
                          downside_adjusted_payoff=forecasts["gain"] - 1.5 * forecasts["loss"],
                          low_expected_loss=-forecasts["loss"])


def payoff_forecasts(training, validation, side):
    return score_payoff(fit_payoff(training, side), validation, side)


def matched_count(options, reference, field):
    quota = reference.groupby(CONTEXT, observed=True).size().rename("quota")
    eligible = options.join(quota, on=CONTEXT).dropna(subset=["quota"])
    ordered = eligible.sort_values([field, "timestamp", "ticker"], ascending=[False, True, True])
    chosen = ordered.loc[ordered.groupby(CONTEXT, sort=False, observed=True).cumcount().lt(ordered.quota)]
    if not chosen.groupby(CONTEXT, observed=True).size().sort_index().equals(quota.sort_index()):
        raise ValueError("The comparator changed the trade count for a month, regime or direction")
    return chosen


def outcome(rows):
    returns = rows.net_pct
    return {**observed_target(returns), "loss_count": int(returns.lt(0).sum()),
            "loss_pct_sum": float(returns.loc[returns.lt(0)].sum()), "win_pct_sum": float(returns.loc[returns.gt(0)].sum())}


def ranking_trial(bank):
    reference = bank.loc[bank.reference_probability.ge(TARGET)]
    result = {"opportunity_clocks": len(bank), "score_reference": outcome(reference), "alternatives": {}}
    months = sorted(reference.block_start.unique())
    for field in RANKS:
        picked = matched_count(bank, reference, field)
        omissions = {}
        for month in months:
            before = outcome(reference.loc[reference.block_start.ne(month)])
            after = outcome(picked.loc[picked.block_start.ne(month)])
            omissions[month.date().isoformat()] = {"net_delta_pct": after["sum_net_pct"] - before["sum_net_pct"],
                                                   "loss_count_delta": after["loss_count"] - before["loss_count"]}
        result["alternatives"][field] = {"outcome": outcome(picked), "overlap_with_reference": len(picked.index.intersection(reference.index)),
                                         "omit_each_month": omissions}
    return result


def learn_guard(history):
    choices = []
    for field in GUARDS:
        for quantile, threshold in history[field].quantile(QUANTILES).items():
            selected = history.loc[history[field].ge(threshold)]
            months = sorted(selected.block_start.unique())
            if len(selected) < MIN_CALIBRATION or len(months) < 3 or not target_hit(selected.net_pct):
                continue
            baseline = matched_count(history, selected, "reference_probability")
            if selected.net_pct.sum() <= baseline.net_pct.sum() or selected.net_pct.lt(0).sum() > baseline.net_pct.lt(0).sum():
                continue
            deltas = []
            for month in months:
                v = selected.loc[selected.block_start.ne(month), "net_pct"]
                prior = baseline.loc[baseline.block_start.ne(month), "net_pct"]
                delta = float(v.sum() - prior.sum())
                if not target_hit(v) or delta <= 0 or v.lt(0).sum() > prior.lt(0).sum():
                    break
                deltas.append(delta)
            if len(deltas) == len(months):
                choices.append({"field": field, "training_quantile": float(quantile), "cut": float(threshold),
                                "history": outcome(selected), "same_count_probability_reference": outcome(baseline),
                                "worst_omitted_month_improvement_pct": min(deltas)})
    return max(choices, key=lambda item: (item["history"]["n"], item["worst_omitted_month_improvement_pct"]), default=None)


def rules(rows):
    return {(state, side): learn_guard(rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side)])
            for state in STATES for side in SIDES}


def apply(rows, decisions):
    picks = [rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side) & rows[rule["field"]].ge(rule["cut"])]
             for (state, side), rule in decisions.items() if rule is not None]
    return pd.concat(picks) if picks else rows.iloc[:0]


def describe(decisions):
    return {f"{state}/{side}": rule for (state, side), rule in decisions.items() if rule is not None}


def monthly(scored, future):
    calendar, picks = [], []
    for month, current in future.groupby("block_start", sort=True):
        settled = scored.loc[scored.complete_at.lt(month) & scored.signal_at.ge(month - pd.DateOffset(months=12))]
        selected = rules(settled)
        picks.append(apply(current, selected))
        calendar.append({"month_kst": month.isoformat(), "latest_known_outcome_kst": settled.complete_at.max().isoformat() if len(settled) else None,
                         "rules": describe(selected)})
    return (pd.concat(picks) if picks else future.iloc[:0]), calendar


def report(rows):
    one = direct.execution.DISJOINT(rows)
    return {"one_position": outcome(one), "stability": direct.execution.report_sample(rows)["holdout_55_profit_and_omissions"],
            "by_regime": {key: outcome(one.loc[one.market_regime.eq(key)]) for key in STATES}}


def main():
    offers, _, revisions, fingerprint = direct.coverage.candidate_book()
    orig, frames, lookup, sources = direct.minute.load_quote_windows(offers, market_contract=limits.confirmation.MARKET)
    complete, price_gaps, feature_gaps = movement.assemble(orig, frames, lookup)
    paired = direct.prefill_inputs(complete, frames)
    original_training = complete.loc[complete.complete_at.lt(movement.CALIBRATION)]
    training = paired.loc[paired.complete_at.lt(movement.CALIBRATION)]
    evaluation = paired.loc[paired.signal_at.ge(movement.CALIBRATION)]
    with threadpool_limits(limits=4):
        base_score = movement.score_direction(movement.fit_models(original_training), evaluation)
        base = direct.choose_direction(evaluation, base_score[["long_probability", "short_probability"]])
        reference = direct.direct(training, evaluation, direct.BASE_FEATURES)
        fixed = base.assign(base_probability=base.probability,
                            reference_probability=reference.long_probability.where(base.verdict.eq("LONG"), reference.short_probability))
        scored = pd.concat([payoff_forecasts(training, fixed.loc[fixed.verdict.eq(side)], side) for side in SIDES])
    if not scored.index.sort_values().equals(evaluation.index.sort_values()) or training.complete_at.max() >= scored.signal_at.min():
        raise ValueError("All scored opportunities must use settled earlier models and the same fixed directions")
    past = scored.loc[scored.complete_at.lt(limits.END)]
    future = scored.loc[scored.signal_at.ge(limits.END)]
    thresholds = rules(past)
    adaptive, calendar = monthly(scored, future)
    cases = {"fixed_probability_55_on_unchanged_direction": future.loc[future.reference_probability.ge(TARGET)],
             "frozen_guard": apply(future, thresholds), "monthly_guard": adaptive}
    match = {}
    for key, sample in (("2025_h2", past), ("2026", future)):
        scope = {"portfolio": direct.execution.DISJOINT(sample), **{state: sample.loc[sample.market_regime.eq(state)] for state in STATES}}
        for state in STATES:
            if len(scope[state]) != len(direct.execution.DISJOINT(scope[state])):
                raise ValueError("Each regime's original clock book must already be non-overlapping")
        match[key] = {name: ranking_trial(rows) for name, rows in scope.items()}
    write_json(OUTPUT, {"stage": "chronological_direction_preserving_prefill_loss_filter", "source": sources,
                        "quote_gaps": len(price_gaps), "first_two_minutes_gaps": len(feature_gaps), "prefill_gaps": len(complete) - len(paired),
                        "candidate_fingerprint": fingerprint, "candle_revisions": revisions, "held_2026": len(future),
                        "fee_per_side": limits.archive.FEE, "slippage_per_side": limits.archive.SLIP,
                        "entry_delay_minutes": limits.START_MINUTE, "hold_minutes": direct.minute.HOLD_MINUTES,
                        "slot_matched_rank_diagnostic": match, "frozen_rules_from_2025_h2": describe(thresholds),
                        "monthly_decisions": calendar, "causal_2026": {name: report(rows) for name, rows in cases.items()},
                        "score_order": {state: {field: score_win_order(future.loc[future.market_regime.eq(state)], field, CONTEXT)
                                                for field in ("reference_probability", *RANKS)} for state in STATES},
                        "protocol": ("Freeze the incumbent long/short direction for every historical five-minute entry. Forecast upside "
                                     "and downside magnitude with separate ridge models trained only through the first half of 2025. Features "
                                     "stop at the fourth completed minute. Rank trades by expected return, by expected return with 1.5 times "
                                     "the downside, or by downside alone. Retrospective ranking uses the same realized opportunity counts "
                                     "within month, market state and direction, and never chooses direction. This retrospective study can "
                                     "rank later signals in the same month, so executable filters are replayed separately. Select filters by "
                                     "market state and side only when settled calibration trades pass 55% and positive net, gain over the "
                                     "same-count probability method and have no rise in losing trade count even after omitting any selected "
                                     "month. Freeze on 2025 H2 or refresh monthly from the trailing 12 months of already settled outcomes. "
                                     "2026 chronological returns informed the research question and remain historical evidence.")})
    for name, rows in cases.items():
        sample = report(rows)["one_position"]
        print(name, sample["n"], sample["wins"], sample["loss_count"], round(sample["sum_net_pct"], 2), flush=True)


if __name__ == "__main__":
    main()
