"""Compare two simultaneous Binance long candidates with independently timed fits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_native_long_walk as native
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


OUTPUT = native.OUTPUT.with_stem("score_entry_binance_candle_paired_long_choice")
BOOK = native.BOOK
OVERLAP = native.overlap
STATES = tuple(OVERLAP.plan.pair.STATES)
CLOCK = ("signal_at", "market_regime")
OWN = ("raw_probability", "conditional_long", "relative_long_confidence")
CONTEXT = ("atr_pct", "prefill_atr", "long_wick_to_atr", "volume_log", "signed_funding_vs_btc_bps",
           "prefill_market_pct", "ema_breadth", *STATES)
CHOICE = (*OWN, "is_short_origin", *CONTEXT)
OPEN = ("max_conditional_long", "max_raw_probability", "prefill_market_pct", "ema_breadth", "max_atr", *STATES)


def prepare(proposal_cache, expanded_cache):
    references, original, _, counts = OVERLAP.references(proposal_cache)
    records = []
    for year, baseline in sorted(original.items()):
        stored = OVERLAP.cached_proposals(expanded_cache, year, references)
        if stored is None:
            raise ValueError(f"Missing verified paired opportunities for {year}")
        proposals = stored["proposals"]
        OVERLAP.verify_proposals(proposals, baseline, counts[str(year)], year)
        if not proposals.atr_pct.gt(0.).all() or not proposals.p_cost_move.gt(0.).all():
            raise ValueError("All paired clocks need positive movement probability and ATR")
        short = proposals.verdict.eq("SHORT")
        raw = proposals.p_reverse.where(short, proposals.p_native)
        if not raw.between(0., 1.).all() or not raw.le(proposals.p_cost_move).all():
            raise ValueError("The LONG forecast must not exceed the probability of a profitable price move")
        enriched = proposals.assign(raw_probability=raw, conditional_long=raw / proposals.p_cost_move,
                                     prefill_atr=(proposals.prefill_move_pct / proposals.atr_pct).clip(-3., 3.),
                                     volume_log=np.log1p(proposals.volume_ratio.clip(0., 20.)),
                                     net_pct=proposals.long_return, is_short_origin=short.astype(int), verdict="LONG")
        records.append(enriched[[*CLOCK, "timestamp", "complete_at", "block_start", "ticker", "contract", "net_pct", "verdict",
                                 "is_short_origin", native.ORIGINAL, "raw_probability", "conditional_long", *CONTEXT]])
    rows = pd.concat(records).sort_index()
    grouped = rows.groupby(list(CLOCK), sort=False, observed=True)
    if (not rows.index.is_unique or not grouped.size().eq(2).all()
            or grouped[["timestamp", "complete_at", native.ORIGINAL]].nunique().ne(1).any(axis=None)):
        raise ValueError("The two candidate outcomes must share the same original entry and exit clocks")
    wins = rows.net_pct.gt(0.).astype(int)
    relatives = 2 * rows.conditional_long - grouped.conditional_long.transform("sum")
    return references, rows.assign(win=wins, any_win=wins.groupby([rows[field] for field in CLOCK], observed=True).transform("max"),
                                   relative_long_confidence=relatives, max_conditional_long=grouped.conditional_long.transform("max"),
                                   max_raw_probability=grouped.raw_probability.transform("max"), max_atr=grouped.atr_pct.transform("max"))


def fit(training):
    clocks = training.loc[training.is_short_origin.eq(0)]
    possible = training.loc[training.any_win.eq(1)]
    settings = {"max_iter": 60, "max_depth": 3, "max_leaf_nodes": 6, "min_samples_leaf": 35,
                "learning_rate": .05, "l2_regularization": 12., "early_stopping": False, "random_state": 23}
    opportunity = HistGradientBoostingClassifier(**settings, monotonic_cst=[1, 1, *([0] * (len(OPEN) - 2))])
    selector = HistGradientBoostingClassifier(**settings, monotonic_cst=[int(key in OWN) for key in CHOICE])
    return (opportunity.fit(clocks[list(OPEN)], clocks.any_win),
            selector.fit(possible[list(CHOICE)], possible.win))


def predict(rows, models):
    opportunity, selector = models
    anchor = rows.loc[rows.is_short_origin.eq(0)]
    window_features = anchor[list(OPEN)]
    window_probability = opportunity.predict_proba(window_features)[:, 1]
    for key in OPEN[:2]:
        stronger = window_features.assign(**{key: window_features[key] + .01})
        if (opportunity.predict_proba(stronger)[:, 1] < window_probability - 1e-12).any():
            raise ValueError(f"Increasing {key} must preserve the probability of a long opportunity")
    pooled = anchor[list(CLOCK)].assign(p_any=window_probability).set_index(list(CLOCK)).p_any
    p_any = pooled.reindex(pd.MultiIndex.from_frame(rows[list(CLOCK)])).to_numpy()
    features = rows[list(CHOICE)]
    share = selector.predict_proba(features)[:, 1]
    for key in OWN:
        stronger = features.assign(**{key: features[key] + .01})
        if (selector.predict_proba(stronger)[:, 1] < share - 1e-12).any():
            raise ValueError(f"Increasing {key} moved the conditional LONG score against the candidate")
    p_long = p_any * share
    if not np.isfinite(p_long).all() or not ((0. <= p_long) & (p_long <= p_any)).all():
        raise ValueError("The paired LONG probability must be bounded by its opportunity probability")
    return rows.assign(forecast=p_long, p_any=p_any, conditional_any=share)


def winner_per_clock(rows, field):
    ordered = rows.sort_values([field, "ticker", "is_short_origin"], ascending=[False, True, True], kind="stable")
    best = ordered.drop_duplicates(list(CLOCK))
    return best.assign(probability=best[field]).set_index(list(CLOCK), drop=False).rename_axis(["clock_key", "regime_key"]).sort_index()


def walk(rows):
    predictions, decisions, closest, receipts = [], [], [], []
    candidates = rows.loc[rows.signal_at.ge(native.TEST_FROM)]
    for month, group in candidates.groupby("block_start", sort=True):
        boundary = month - native.CALIBRATION_LOOKBACK
        train = rows.loc[rows.complete_at.lt(boundary) & rows.signal_at.ge(month - native.FIT_LOOKBACK)]
        valid = rows.loc[rows.signal_at.ge(boundary) & rows.complete_at.lt(month)]
        if len(train) < 2 * native.MIN_FIT or train.any_win.nunique() != 2 or valid.empty:
            raise ValueError(f"The {month:%Y-%m} paired model needs both earlier training and calibration")
        with threadpool_limits(limits=2):
            model = fit(train)
            prediction = predict(group, model)
            calibration = predict(valid, model)
        predictions.append(prediction)
        preferred = winner_per_clock(prediction, "forecast")
        known = winner_per_clock(calibration, "forecast")
        for state, offered in preferred.groupby("market_regime"):
            precedent = known.loc[known.market_regime.eq(state)]
            rules = (native.choose(precedent, include_median_filter=False) if len(BOOK(precedent)) >= MIN_CALIBRATION
                     else {"rule": None, "closest": None, "supported_options": 0})
            accepted = native.apply(offered, rules["rule"]) if rules["rule"] is not None else offered.iloc[:0]
            diagnostic = native.apply(offered, rules["closest"]) if rules["closest"] is not None else offered.iloc[:0]
            decisions.append(accepted)
            closest.append(diagnostic)
            receipts.append({"month_kst": month.isoformat(), "market_regime": state, "training_clocks": len(train) // 2,
                             "training_last_exit_kst": train.complete_at.max().isoformat(),
                             "calibration_clocks": len(precedent), "calibration_last_exit_kst": valid.complete_at.max().isoformat(),
                             "offered": len(offered), "passed": len(accepted), "diagnostic_offers": len(diagnostic), **rules})
    return pd.concat(predictions), pd.concat(decisions), pd.concat(closest), receipts


def opportunity_metrics(rows):
    per_clock = rows.loc[rows.is_short_origin.eq(0)]
    long_any = per_clock.any_win.astype(bool)
    best = winner_per_clock(rows, "forecast")
    avg = float(per_clock.p_any.mean())
    return {"n": len(per_clock), "any_long_wins_in_hindsight": int(long_any.sum()),
            "any_long_wins_pct": float(100 * long_any.mean()), "estimated_opportunity_pct": 100. * avg,
            "brier": float((per_clock.p_any - long_any).pow(2).mean()),
            "opportunity_at_or_above_55": int(per_clock.p_any.ge(TARGET).sum()),
            "chosen_conditional_at_or_above_55": int(best.conditional_any.ge(TARGET).sum()),
            "chosen_long_probability_at_or_above_55": int(best.forecast.ge(TARGET).sum()),
            "max_opportunity_pct": 100 * float(per_clock.p_any.max()),
            "max_chosen_long_probability_pct": 100 * float(best.forecast.max())}


def compare_same_clocks(rows):
    native_origin = winner_per_clock(rows.loc[rows.is_short_origin.eq(0)], "raw_probability")
    reversed_origin = winner_per_clock(rows.loc[rows.is_short_origin.eq(1)], "raw_probability")
    baseline = winner_per_clock(rows, "raw_probability")
    revised = winner_per_clock(rows, "forecast")
    universe = BOOK(native_origin).index
    outcomes = {"native": native_origin.loc[universe], "short_origin_as_long": reversed_origin.loc[universe],
                "highest_original_score": baseline.loc[universe], "paired_model_choice": revised.loc[universe]}
    native_win = native_origin.loc[universe].win
    inverse_win = reversed_origin.loc[universe].win
    only_one = native_win.ne(inverse_win)
    change = outcomes["paired_model_choice"].ticker.ne(outcomes["highest_original_score"].ticker)
    return {"matched_nonoverlapping_clocks": len(universe),
            "one_winning_candidate": int(only_one.sum()),
            "one_winner_chosen_by_original": int(outcomes["highest_original_score"].loc[only_one, "win"].sum()),
            "one_winner_chosen_by_paired_model": int(outcomes["paired_model_choice"].loc[only_one, "win"].sum()),
            "total_changed_instruments": int(change.sum()),
            "by_model": {name: observed_target(frame.net_pct) for name, frame in outcomes.items()}}


def main(proposal_cache, expanded_cache):
    references, rows = prepare(proposal_cache, expanded_cache)
    forecasts, accepted, diagnostics, receipts = walk(rows)
    annual = {}
    terminal_arms = {}
    for year, block in forecasts.groupby(forecasts.signal_at.dt.year):
        raw = winner_per_clock(block, "raw_probability")
        predicted = winner_per_clock(block, "forecast")
        arms = {"original_long_55": raw.loc[raw.probability.ge(TARGET)],
                "paired_probability_55": predicted.loc[predicted.probability.ge(TARGET)],
                "passed_prior_market_calibration": accepted.loc[accepted.signal_at.dt.year.eq(year)],
                "closest_prior_rule_diagnostic": diagnostics.loc[diagnostics.signal_at.dt.year.eq(year)]}
        annual[str(year)] = {
            "both_origins_same_clock": compare_same_clocks(block),
            "by_market_regime": {state: {"any_long_opportunity": opportunity_metrics(part), "matched": compare_same_clocks(part)}
                                 for state, part in block.groupby("market_regime")},
            "price_costs_one_position": {name: native.outcome(group) for name, group in arms.items()},
        }
        print(year, {name: (result["one_position"]["n"], result["one_position"]["wins"], round(result["one_position"]["sum_net_pct"], 2))
                     for name, result in annual[str(year)]["price_costs_one_position"].items()}, flush=True)
        terminal_arms = arms
    # Multiple policies can choose different contracts on one clock. Keep both funding receipts.
    terminal_arms = {name: group.set_index(["signal_at", "market_regime", "contract"], drop=False).rename_axis(
        ["clock_key", "regime_key", "contract_key"]) for name, group in terminal_arms.items()}
    observed = min(native.cash.recent.kst_now(), native.cash.recent.movement.exchange_clock())
    funded = native.add_exact_funding(terminal_arms, observed)
    write_json(OUTPUT, {"references": references, "paired_market_clocks": len(rows) // 2, "independent_since_kst": native.TEST_FROM.isoformat(),
                        "entry_delay_minutes": int(native.cash.recent.COMBINED.ENTRY / native.cash.recent.COMBINED.MINUTE),
                        "hold_minutes": int(native.cash.recent.COMBINED.HOLD / native.cash.recent.COMBINED.MINUTE),
                        "fee_per_side": native.cash.recent.funding.audit.FEE, "slippage_per_side": native.cash.recent.funding.audit.SLIP,
                        "annual": annual, "past_only_market_calibration": receipts, "last_year_exact_funding": funded,
                        "protocol": ("Learn whether either simultaneous LONG would cover costs. On earlier clocks with at least one "
                                     "winner, learn the conditional probability that each contract is profitable. Both can win. "
                                     "Multiply the opportunity probability and the conditional probability per contract. Pick one "
                                     "ticker, preserving the pre-entry information time. Compare on the same completed slots and "
                                     "test thresholds qualified on a separate prior calibration by regime. Each forward candidate "
                                     "uses the closed four-hour price result with the same price costs, and shortlisted last-year "
                                     "trades are additionally reconciled to exact funding.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.expanded_cache)
