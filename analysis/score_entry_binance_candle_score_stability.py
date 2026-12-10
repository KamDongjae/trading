"""Check concentration and chronological score refreshes on the Binance candle cohort."""
import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_forward as forward
import score_entry_binance_candle_setups as study
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target, score_win_order
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


OUTPUT = study.archive.ROOT / "results/score_entry_binance_candle_score_stability.json"
TAIL_QUANTILES = (.90, .95, .975, .99, .995, .9975, .999)
LOOKBACK_MONTHS = 6


def walk_scores(rows, lookback_months):
    relevant = rows.loc[rows.timestamp.ge(study.TRAIN_END)]
    quarters = relevant.timestamp.dt.to_period("Q").dt.start_time
    publications, decisions = [], []
    for begin, test in relevant.groupby(quarters, sort=True):
        training = rows.loc[rows.complete_at.lt(begin)]
        if lookback_months is not None:
            training = training.loc[training.timestamp.ge(begin - pd.DateOffset(months=lookback_months))]
        assert training.timestamp.lt(begin).all()
        models, metadata = study.fit_models(training)
        publications.append(study.score(test, models))
        decisions.append({"quarter_kst": begin.isoformat(), "latest_training_outcome_kst": training.complete_at.max().isoformat(),
                          "training_samples": len(training), "by_setup_and_side": metadata})
    return pd.concat(publications).sort_index(), decisions


def pick_tail(history):
    if len(history) < MIN_CALIBRATION:
        return None
    levels = sorted({float(x) for x in history.probability.quantile(TAIL_QUANTILES)} | {TARGET})
    accepted = []
    for level in levels:
        rows = history.loc[history.probability.ge(level)]
        months = rows.block_start.unique()
        if len(months) < 2 or not target_hit(rows.net_pct):
            continue
        slot = study.holdout.disjoint(rows)
        if len(slot) < MIN_CALIBRATION or not target_hit(slot.net_pct):
            continue
        # Reallocate the free slot after removing a month, rather than removing settled rows from a prior allocation.
        omitted = [rows.loc[rows.block_start.ne(month)] for month in months]
        if all(target_hit(sample.net_pct) and target_hit(study.holdout.disjoint(sample).net_pct) for sample in omitted):
            accepted.append((len(slot), min(float(sample.net_pct.sum()) for sample in omitted), len(rows), level))
    if not accepted:
        return None
    n_one, minimum_net, n, cut = max(accepted)
    return {"cut": cut, "past_trades": n, "past_one_position": n_one, "minimum_raw_net_omitting_a_month_pct": minimum_net}


def weekly_tails(scores, lookback_months=LOOKBACK_MONTHS):
    test = scores.loc[scores.timestamp.ge(study.HOLDOUT_START)]
    chosen, pooled, changes = [], [], []
    weeks = test.timestamp.dt.to_period("W-SUN").dt.start_time
    for week, current in test.groupby(weeks, sort=True):
        begin = max(week, study.HOLDOUT_START)
        earlier = scores.loc[scores.complete_at.lt(begin) & scores.timestamp.ge(begin - pd.DateOffset(months=lookback_months))]
        assert earlier.timestamp.lt(begin).all()
        past = dict(tuple(earlier.groupby(study.CONTEXT, observed=True)))
        prior = {key: pick_tail(sample) for key, sample in earlier.groupby(study.CONTEXT[:2], observed=True)}
        already, fallback = {}, {}
        for cell, offered in current.groupby(study.CONTEXT, observed=True):
            local = past.get(cell, earlier.iloc[:0])
            rule = pick_tail(local)
            if rule is not None:
                accepted = offered.loc[offered.probability.ge(rule["cut"])]
                chosen.append(accepted)
                pooled.append(accepted)
                already["/".join(cell)] = rule
                continue
            rule = prior.get(cell[:2])
            if rule is None:
                continue
            tested = local.loc[local.probability.ge(rule["cut"])]
            if len(tested) >= MIN_CALIBRATION or (len(tested) and not target_hit(tested.net_pct)):
                continue
            pooled.append(offered.loc[offered.probability.ge(rule["cut"])])
            fallback["/".join(cell)] = {**rule, "local_past_trades": len(tested)}
        changes.append({"week_kst": begin.isoformat(), "latest_known_kst": earlier.complete_at.max().isoformat() if len(earlier) else None,
                        "criteria": already, "pooled_fallback": fallback})
    holdings = {"weekly_tail_2026": chosen, "weekly_pooled_tail_2026": pooled}
    return {name: pd.concat(rows) if rows else test.iloc[:0] for name, rows in holdings.items()}, changes


def paired_performance(picked):
    return {"all": observed_target(picked.net_pct), "one_position": observed_target(study.holdout.disjoint(picked).net_pct)}


def concentration(rows):
    result = {**paired_performance(rows), "days": int(rows.timestamp.dt.normalize().nunique()),
              "by_cell": {"/".join(key): paired_performance(sample) for key, sample in rows.groupby(study.CONTEXT, observed=True)}}
    for label, values in (("omit_month", rows.block_start), ("omit_day", rows.timestamp.dt.normalize()),
                          ("omit_ticker", rows.ticker)):
        cases = []
        for value in values.unique():
            sample = rows.loc[values.ne(value)]
            evidence = paired_performance(sample)
            key = value.isoformat() if isinstance(value, pd.Timestamp) else value
            cases.append((evidence["all"]["sum_net_pct"], key, evidence))
        result[label] = {key: summary for _, key, summary in cases}
    if not rows.empty:
        strongest = rows.loc[rows.net_pct.idxmax()]
        result["without_largest_win"] = {"ticker": strongest.ticker, "signal_kst": strongest.timestamp.isoformat(),
                                         "removed_net_pct": float(strongest.net_pct),
                                         **paired_performance(rows.drop(index=strongest.name))}
    return result


def evaluate(name, scores, training):
    comparisons = {}
    for year, window in scores.groupby(scores.timestamp.dt.year):
        raw = window.loc[window.probability.ge(TARGET)]
        comparisons[str(year)] = {"fixed_55": concentration(raw),
                                  "rising_long_breakout_55": concentration(forward.rising_long_breakouts(raw)),
                                  "rank_order": {column: score_win_order(window, column, (*study.CONTEXT, "block_start"))
                                                 for column in ("signal_strength", "probability")}}
    variable, audit = weekly_tails(scores)
    print(name, [(year, group["fixed_55"]["all"]["n"], group["fixed_55"]["all"]["wins"],
                  round(group["fixed_55"]["all"]["sum_net_pct"], 2)) for year, group in comparisons.items()],
          [(key, len(rows), int(rows.net_pct.gt(0).sum()), round(rows.net_pct.sum(), 2))
           for key, rows in variable.items()], flush=True)
    return {"training": training, "annual": comparisons, **{key: concentration(rows) for key, rows in variable.items()},
            "weekly_decisions": audit}


def main():
    bundle = joblib.load(forward.BUNDLE)
    if bundle["report"]["signal_recipe"] != forward.signal_recipe():
        raise ValueError("The candle score inputs must match the frozen study")
    with threadpool_limits(limits=4):
        data = study.load_panel()
        scores = study.score(data.loc[data.timestamp.ge(study.TRAIN_END)], bundle["models"])
        analyses = {"frozen_2024": evaluate("frozen_2024", scores, bundle["report"]["training"])}
        for label, length in (("expanding_quarterly", None), ("recent_12m_quarterly", 12)):
            scores, audit = walk_scores(data, length)
            analyses[label] = evaluate(label, scores, audit)
    write_json(OUTPUT, {"stage": "retrospective_walk_forward_research", "fee_per_side": study.archive.FEE,
                        "slippage_per_side": study.archive.SLIP, "target_win_rate": TARGET,
                        "frozen_revision": bundle["report"]["revision"], "rank_quantiles": TAIL_QUANTILES,
                        "lookback_months": LOOKBACK_MONTHS, "analyses": analyses,
                        "protocol": "Compare the frozen candle score with quarterly refits on expanding or twelve-month training data. Each fit uses outcomes settled before the quarter begins. Weekly state/direction/setup quantile thresholds use only earlier settled predictions from the past six calendar months. A threshold needs 55 percent, positive net and at least twelve disjoint positions. It must retain both performance targets after omitting each month in both unrestricted and reallocated single-position records. The pooled experiment can borrow a qualifying same-setup/direction cut when local results are sparse and do not contradict it. Reuse the same four-hour fills and costs. No forward scores or trading rules are updated."})


if __name__ == "__main__":
    main()
