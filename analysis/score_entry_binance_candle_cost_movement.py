"""Test whether Binance candle signals predict enough post-publication movement to cover costs."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_delayed as delayed
from score_entry_context import entry_returns
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from score_entry_opportunity_audit import fit_classifier
from simulation_review import write_json


study = delayed.study
OUTPUT = study.archive.ROOT / "results/score_entry_binance_candle_cost_movement.json"
SIDES = ("LONG", "SHORT")
ABSOLUTE = ("relative4", "market_strength", "ema_breadth", "turn", "previous_relative")
MAGNITUDE = ["atr_pct", "volume_ratio", "signal_strength", *(f"abs_{field}" for field in ABSOLUTE),
             *(f"state_{state}" for state in delayed.REGIMES)]
BATCH = ["signal_at", *study.CONTEXT]
BATCH_QUANTILES = (.95, .99)
SCORE_FIELDS = ("direction_only", "direct_net_win", "two_stage_net_win", "payoff_rank")


def quote_hurdles():
    direction = pd.Series(SIDES)
    favorable = pd.Series([1.01, .99])
    _, flat = entry_returns(direction, 1., 1.)
    _, up_one_pct = entry_returns(direction, 1., favorable)
    return dict(zip(direction, -flat / (up_one_pct - flat)))


def movement_labels(rows, hurdles):
    favorable = rows.verdict.map(hurdles)
    opposite = rows.verdict.map({"LONG": hurdles["SHORT"], "SHORT": hurdles["LONG"]})
    labeled = rows.assign(direction_correct=rows.gross_pct.gt(0), cost_sized_move=rows.gross_pct.gt(favorable) | rows.gross_pct.lt(-opposite),
                          net_win=rows.net_pct.gt(0))
    if not (labeled.net_win == (labeled.cost_sized_move & labeled.direction_correct)).all():
        raise ValueError("The cost hurdle does not recreate the exact recorded outcomes for both directions")
    return labeled.assign(**{f"abs_{field}": labeled[field].abs() for field in ABSOLUTE})


def outcome_breakdown(rows):
    right = rows.direction_correct
    won = rows.net_win
    lost = rows.net_pct.lt(0)
    return {"samples": len(rows), "correct_direction": int(right.sum()), "net_wins": int(won.sum()),
            "correct_direction_lost_to_cost": int((right & ~won).sum()),
            "cost_sized_in_either_direction": int(rows.cost_sized_move.sum()),
            "net_win_pct_given_correct_direction": float(won.sum() / right.sum() * 100) if right.any() else None,
            "gross_win_pct": float(right.mean() * 100) if len(rows) else None,
            "mean_winning_net_pct": float(rows.loc[won, "net_pct"].mean()) if won.any() else None,
            "mean_losing_net_pct": float(rows.loc[lost, "net_pct"].mean()) if lost.any() else None,
            "net": observed_target(rows.net_pct)}


def partition_breakdown(rows):
    ranges = pd.cut(rows.atr_pct, [0, 1., 1.5, 2., 2.5, 3.], right=False)
    return {"overall": outcome_breakdown(rows),
            "regimes": {regime: outcome_breakdown(rows.loc[rows.market_regime.eq(regime)]) for regime in delayed.REGIMES},
            "by_side_and_regime": {"/".join(context): outcome_breakdown(group)
                                   for context, group in rows.groupby(["verdict", "market_regime"], observed=True)},
            "by_signal_atr_pct": {str(range_): outcome_breakdown(group) for range_, group in rows.groupby(ranges, observed=True)}}


def score_offers(training, offers):
    scored = offers.assign(cost_movement=np.nan, direction_if_cost_sized=np.nan,
                           **{key: np.nan for key in SCORE_FIELDS})
    for (setup, side), sample in training.groupby(study.CONTEXT[:2], sort=False, observed=True):
        test = offers.loc[offers.setup.eq(setup) & offers.verdict.eq(side)]
        weight = weighted_windows(sample)
        specs = {
            "cost_movement": (sample, MAGNITUDE, "cost_sized_move"),
            "direction_if_cost_sized": (sample.loc[sample.cost_sized_move], study.FEATURES, "direction_correct"),
            "direction_only": (sample, study.FEATURES, "direction_correct"),
            "direct_net_win": (sample, study.FEATURES, "net_win"),
        }
        for key, (subjects, fields, label) in specs.items():
            model = fit_classifier(subjects, fields, label, sample_weight=weight)
            if model is None:
                raise ValueError(f"Missing either label class for {setup}/{side}/{key}")
            scored.loc[test.index, key] = model.predict_proba(test[list(fields)])[:, 1]

        # Restrict the influence of extreme training returns. Held-out outcomes are measured at full size.
        low, high = sample.net_pct.quantile([.005, .995])
        payoff = HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=12, min_samples_leaf=150, learning_rate=.06,
                                               l2_regularization=5, early_stopping=False, random_state=0)
        payoff.fit(sample[list(study.FEATURES)], sample.net_pct.clip(low, high), sample_weight=weight / weight.mean())
        scored.loc[test.index, "payoff_rank"] = payoff.predict(test[list(study.FEATURES)])
    scored["two_stage_net_win"] = scored.cost_movement * scored.direction_if_cost_sized
    if not np.isfinite(scored[["cost_movement", "direction_if_cost_sized", *SCORE_FIELDS]]).all().all():
        raise ValueError("A score is missing on the matched historical cohort")
    return scored


def strategy_test(scored, field, payoff_gate=False):
    scored = scored.assign(probability=scored[field])
    if payoff_gate:
        scored = scored.loc[scored.payoff_rank.gt(0)]
    earlier = scored.loc[scored.complete_at.lt(study.HOLDOUT_START)]
    later = scored.loc[scored.signal_at.ge(study.HOLDOUT_START)]
    frozen = delayed.rules_from(earlier)
    fixed = later.loc[later.probability.ge(TARGET)]
    adaptive, decisions = delayed.monthly_test(scored)
    return {"offers_2025": len(earlier), "offers_2026": len(later),
            "fixed_55_2025": delayed.sample_report(earlier.loc[earlier.probability.ge(TARGET)]),
            "fixed_55_2026": delayed.sample_report(fixed),
            "frozen_context_cuts_2025": {"/".join(key): value for key, value in frozen.items()},
            "frozen_context_2026": delayed.sample_report(delayed.apply_rules(later, frozen)),
            "monthly_context_2026": delayed.sample_report(adaptive), "monthly_decisions": decisions,
            "scheduled_hour_fixed_55_2026": delayed.sample_report(fixed.loc[fixed.signal_at.dt.hour.mod(6).eq(0)]),
            "scheduled_hour_monthly_2026": delayed.sample_report(adaptive.loc[adaptive.signal_at.dt.hour.mod(6).eq(0)])}


def build_batches(rows):
    summaries = rows.groupby(BATCH, sort=False, observed=True).agg(candidates=("ticker", "size"),
                                                                   magnitude=("cost_movement", "max"),
                                                                   timestamp=("timestamp", "first"),
                                                                   complete_at=("complete_at", "first"))
    return summaries.loc[summaries.candidates.ge(2)].sort_index()


def matched_batch_ranks(rows, policy_batches):
    # The common slot allocation depends on the batch opportunity, so every ranking uses identical batches and hours.
    calendar = policy_batches.reset_index().assign(probability=policy_batches.magnitude.to_numpy())
    calendar["ticker"] = ["/".join(cell) for cell in calendar[study.CONTEXT].itertuples(index=False, name=None)]
    slots = pd.MultiIndex.from_frame(study.holdout.disjoint(calendar)[BATCH])
    report = {}
    for rule in SCORE_FIELDS:
        ranking = rows.sort_values([rule, "ticker"], ascending=[False, True]).drop_duplicates(BATCH).set_index(BATCH)
        trades = ranking.loc[policy_batches.index]
        one = trades.loc[slots]
        months = trades.block_start.unique()
        omissions = {month.date().isoformat(): {"all": observed_target(trades.loc[trades.block_start.ne(month), "net_pct"]),
                     "fixed_slot": observed_target(one.loc[one.block_start.ne(month), "net_pct"])} for month in sorted(months)}
        report[rule] = {"all": outcome_breakdown(trades), "fixed_slot": outcome_breakdown(one),
                        "by_regime": {regime: outcome_breakdown(one.loc[one.index.get_level_values("market_regime") == regime])
                                      for regime in delayed.REGIMES}, "omit_signal_month": omissions}
    return report


def exact_count_test(earlier, later):
    calibration = build_batches(earlier)
    offers = build_batches(later)
    sides = offers.index.get_level_values("signal_at").hour % 6 == 0
    results = {}
    levels = calibration.groupby(level=study.CONTEXT, observed=True).magnitude.quantile(BATCH_QUANTILES)
    for quantile in BATCH_QUANTILES:
        cuts = levels.xs(quantile, level=-1).rename("cut")
        matched = offers.reset_index().join(cuts, on=study.CONTEXT, validate="many_to_one").set_index(BATCH).reindex(offers.index)
        eligible = matched.magnitude.ge(matched.cut)
        results[str(quantile)] = {"magnitude_cut_from_2025": {"/".join(key): float(cut) for key, cut in cuts.items()},
                                 "all_hours": matched_batch_ranks(later, matched.loc[eligible]),
                                 "scheduled_hours": matched_batch_ranks(later, matched.loc[eligible & sides])}
    return results


def main():
    candles, coverage, fingerprint = delayed.load_labeled_archive()
    hurdles = quote_hurdles()
    rows = movement_labels(candles, hurdles)
    training = rows.loc[rows.complete_at.lt(study.TRAIN_END)]
    offers = rows.loc[rows.signal_at.ge(study.TRAIN_END)]
    with threadpool_limits(limits=4):
        scored = score_offers(training, offers)
    earlier = scored.loc[scored.complete_at.lt(study.HOLDOUT_START)]
    later = scored.loc[scored.signal_at.ge(study.HOLDOUT_START)]
    yearly = {str(year): partition_breakdown(window) for year, window in ((2025, earlier), (2026, later))}
    for year, view in yearly.items():
        whole = view["overall"]
        print(year, "correct direction", whole["correct_direction"], "lost to cost", whole["correct_direction_lost_to_cost"],
              "net wins", whole["net_wins"], "of", whole["samples"], flush=True)
    ranks = {name: score_win_order(later, name, (*study.CONTEXT, "block_start")) for name in (*SCORE_FIELDS, "signal_strength")}
    batches = exact_count_test(earlier, later)
    candidates = {}
    for field in ("direct_net_win", "two_stage_net_win"):
        for gate in (False, True):
            name = f"{field}_positive_payoff" if gate else field
            candidates[name] = strategy_test(scored, field, gate)
            result = candidates[name]
            print(name, {key: (result[key]["all"]["n"], result[key]["all"]["wins"], round(result[key]["all"]["sum_net_pct"], 2))
                         for key in ("fixed_55_2026", "frozen_context_2026", "monthly_context_2026")}, flush=True)
    write_json(OUTPUT, {"stage": "retrospective_execution_aligned_movement_scoring", "coverage": coverage,
                        "candidate_snapshot_fingerprint": fingerprint, "absolute_break_even_move_pct_by_side": hurdles,
                        "fee_per_side": study.archive.FEE, "slippage_per_side": study.archive.SLIP,
                        "target_win_rate": TARGET, "scheduled_signal_clock_kst": [0, 6, 12, 18],
                        "cost_decomposition": yearly, "winner_ranking_2026": ranks,
                        "direction_55_2026": outcome_breakdown(later.loc[later.direction_only.ge(TARGET)]),
                        "entry_tests": candidates, "same_batch_same_trade_count_2026": batches,
                        "protocol": ("Replay only the existing price-only candle signals, assume a modeled entry one hour after the signal "
                                     "and hold from that fill for four hours. Use exactly the original costs. Compare the same direct probability "
                                     "with P(move outside the break-even band) times P(correct direction given a move outside that band). "
                                     "Fit through 2024; score 2025 and 2026 on identical rows. The optional payoff gate uses predictions from a "
                                     "regression fit to clipped training outcomes, and evaluates all holdout trades at full realized size. "
                                     "Compare fixed 55%, cuts frozen using only 2025 outcomes, and monthly cut updates using strictly earlier settled "
                                     "outcomes. Same-batch comparisons use the same signal hour, setup, direction and regime, at least two offered "
                                     "symbols, and the same portfolio time slots. The batch filter is based on 2025 score quantiles by context. "
                                     "The scheduled-hour replay retains only the signal hours visible at a six-hour, quarter-past poll assuming "
                                     "on-time completion. The scheduled-hour result does not imply historical scores were published.")})


if __name__ == "__main__":
    main()
