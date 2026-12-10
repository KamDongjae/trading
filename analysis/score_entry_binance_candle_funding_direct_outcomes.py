"""Fit three mutually exclusive Binance four-hour outcomes on the frozen paired quotes."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_action_rank as rank
import score_entry_binance_candle_funding_components as components
import score_entry_binance_candle_funding_directional_confirmation as context
import score_entry_binance_candle_funding_downside as downside
import score_entry_binance_candle_funding_overlap as overlap
import score_entry_binance_candle_funding_refresh_timing as timing
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from simulation_review import write_json


PLAN = overlap.plan
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_direct_outcomes.json")
MODES = ("existing", "direct", "direct_anchored", "direct_anchored_by_regime")
CLASSES = ("long_net_win", "short_net_win", "neither_net_win")
MONOTONE = ("signed_agreement", "signed_signal_strength", "signed_confirmation", "asset_prefill_atr")
DIRECTION = (*MONOTONE, "asset_four_hour", "market_prefill", "funding_vs_btc", *PLAN.pair.STATES)
MOVEMENT = ("atr_pct", "log_volume", "four_minute_range", "absolute_market_prefill", *PLAN.pair.STATES)
PRIOR = float(MIN_CALIBRATION)


def inputs(raw):
    rows = components.inputs(raw)
    sign = rows.verdict.map({"LONG": 1., "SHORT": -1.})
    if not rows.atr_pct.gt(0.).all() or sign.isna().any():
        raise ValueError("The forecast requires a known origin direction and a positive ATR")
    long = rows.p_cost_move * rows.long_share
    short = rows.p_cost_move - long
    labels = np.select([rows.long_win, rows.short_return.gt(0.)], [0, 1], default=2)
    return rows.assign(long_net_win=long, short_net_win=short, neither_net_win=1. - rows.p_cost_move, outcome=labels,
                       signed_agreement=sign * rows.agreement, signed_signal_strength=sign * (rows.signal_strength / 5).clip(0, 2),
                       signed_confirmation=sign * (rows.confirmation_pct / rows.atr_pct).clip(-2, 2),
                       asset_prefill_atr=(rows.prefill_move_pct / rows.atr_pct).clip(-2, 2),
                       asset_four_hour=sign * (rows.relative4 / 4).clip(-2, 2),
                       market_prefill=(rows.prefill_market_pct / .10).clip(-2, 2),
                       funding_vs_btc=sign * (rows.signed_funding_vs_btc_bps / 10).clip(-2, 2),
                       log_volume=np.log1p(rows.volume_ratio.clip(0, 20)),
                       four_minute_range=rows.range_to_atr.clip(0, 3),
                       absolute_market_prefill=(rows.prefill_market_pct.abs() / .10).clip(0, 2))


def design(rows):
    direction = np.column_stack([np.ones(len(rows)), rows[list(DIRECTION)].fillna(0.).to_numpy()])
    size = np.column_stack([np.ones(len(rows)), rows[list(MOVEMENT)].fillna(0.).to_numpy()])
    if not np.isfinite(direction).all() or not np.isfinite(size).all():
        raise ValueError("All inputs to the direct outcome model must be finite after filling missing features")
    return direction, size


def prior_logits(rows, anchored):
    if not anchored:
        return np.zeros((len(rows), len(CLASSES)))
    base = rows[list(CLASSES)].to_numpy()
    if (base < -1e-12).any() or not np.allclose(base.sum(axis=1), 1., atol=1e-12, rtol=0.):
        raise ValueError("The earlier outcome probabilities must add up to one")
    return np.log(base.clip(1e-9))


def logits(params, direction, size, offset):
    n = direction.shape[1]
    move = size @ params[n:]
    side = direction @ params[:n]
    return offset + np.column_stack([move + side, move - side, np.zeros(len(side))])


def fit(history, anchored, prior):
    weights = weighted_windows(history).to_numpy()
    mass = float(weights.sum())
    count = history.outcome.value_counts().reindex(range(len(CLASSES)), fill_value=0)
    receipt = {"earlier_proposals": len(history), "effective_windows": mass,
               "outcomes": {name: int(value) for name, value in zip(CLASSES, count, strict=True)}}
    if mass < MIN_CALIBRATION or count.min() < 2:
        return prior, {**receipt, "fitted": False}
    direction, size = design(history)
    offset = prior_logits(history, anchored)
    indicator = np.eye(len(CLASSES))[history.outcome.to_numpy(dtype=int)]

    def objective(params):
        value = logits(params, direction, size, offset)
        error = weights[:, None] * (softmax(value, axis=1) - indicator)
        deviation = params - prior
        loss = np.dot(weights, logsumexp(value, axis=1) - (indicator * value).sum(axis=1))
        derivative = np.r_[direction.T @ (error[:, 0] - error[:, 1]), size.T @ (error[:, 0] + error[:, 1])]
        return float(loss + .5 * PRIOR * (deviation @ deviation)), derivative + PRIOR * deviation

    monotone = len(MONOTONE)
    bounds = [(None, None), *[(0., None)] * monotone, *[(None, None)] * (len(prior) - 1 - monotone)]
    result = minimize(objective, prior, method="L-BFGS-B", jac=True, bounds=bounds)
    if not result.success or not np.isfinite(result.x).all() or (result.x[1:1 + monotone] < 0).any():
        raise ValueError(f"The direct outcome fit failed: {result.message}")
    return result.x, {**receipt, "fitted": True}


def probabilities(rows, anchored, params):
    direction, size = design(rows)
    scored = softmax(logits(params, direction, size, prior_logits(rows, anchored)), axis=1)
    if not np.isfinite(scored).all() or not np.allclose(scored.sum(axis=1), 1., atol=1e-12, rtol=0):
        raise ValueError("Every direct outcome forecast must be a valid three-class distribution")
    return pd.DataFrame(scored, index=rows.index, columns=CLASSES)


def score_months(ledger, *, months=None):
    book, evidence = [], []
    prior = np.zeros(len(DIRECTION) + len(MOVEMENT) + 2)
    offered = ledger if months is None else ledger.loc[ledger.block_start.isin(months)]
    for month, rows in offered.groupby("block_start", sort=True):
        history = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - components.LOOKBACK)]
        scores = {"existing": rows[list(CLASSES)]}
        receipts, fit_by_mode = {}, {}
        for name, anchored in (("direct", False), ("direct_anchored", True)):
            params, notes = fit(history, anchored, prior)
            fit_by_mode[name] = params
            scores[name] = probabilities(rows, anchored, params) if notes["fitted"] else scores["existing"]
            receipts[name] = notes
        local_scores, state_notes = [], {}
        for state, group in rows.groupby("market_regime"):
            local, notes = fit(history.loc[history.market_regime.eq(state)], True, fit_by_mode["direct_anchored"])
            local_scores.append(probabilities(group, True, local) if notes["fitted"] else scores["direct_anchored"].loc[group.index])
            state_notes[state] = notes
        scores["direct_anchored_by_regime"] = pd.concat(local_scores).loc[rows.index]
        fields = {f"{name}_{label}": values[label] for name, values in scores.items() for label in CLASSES}
        book.append(rows.assign(**fields))
        latest = history.complete_at.max()
        evidence.append({"month_kst": month.isoformat(), "latest_known_settlement_kst": latest.isoformat() if pd.notna(latest) else None,
                         "global_fits": receipts, "regime_fits": state_notes})
    return pd.concat(book), evidence


def prospective_actions(rows, mode):
    if mode == "existing":
        return components.actions(rows, "raw")
    win = rows[f"{mode}_long_net_win"]
    movement = win + rows[f"{mode}_short_net_win"]
    return components.actions(rows.assign(calibrated_move=movement, calibrated_long_share=win / movement), "both")


def reliability(rows, mode):
    scored = rows[[f"{mode}_{label}" for label in CLASSES]].to_numpy()
    labels = np.eye(len(CLASSES))[rows.outcome.to_numpy(dtype=int)]
    return {"proposals": len(rows), "three_class_brier": float(np.square(scored - labels).sum(axis=1).mean()),
            "three_class_log_loss": float(-(np.log(scored.clip(1e-9)) * labels).sum(axis=1).mean())}


def compare(rows, prior, weekly, reference, year, *, modes=MODES):
    original = rows.loc[rows[overlap.ORIGINAL]]
    published = context.reference_parity(original, prior, year)
    existing = prospective_actions(rows, "existing")
    wick = reference["frozen_wick"]
    matches = {side: rank.best(existing.loc[existing.verdict.eq(side)], "probability") for side in ("LONG", "SHORT")}
    reports = {}
    for mode in modes:
        actions = prospective_actions(rows, mode)
        choices = rank.best(actions, "probability")
        fixed = PLAN.ranges.apply(choices, wick)
        above = choices.loc[choices.probability.ge(TARGET)]
        if mode == "existing":
            pd.testing.assert_frame_equal(above.loc[above[overlap.ORIGINAL], published.columns], published, rtol=0., atol=1e-12)
        weekly_picked = rank.weekly_eligible(prior, above)
        learned = components.summarize(weekly_picked)
        if mode == "existing" and components.summarize(weekly_picked.loc[weekly_picked[overlap.ORIGINAL]])["portfolio"] != weekly["policies"]["week_monday"]["one_position"]:
            raise ValueError("The direct-outcome comparison must preserve the original weekly benchmark")
        sides = {}
        for side, matched in matches.items():
            candidate = actions.loc[actions.verdict.eq(side)]
            selected = rank.best(candidate, "probability")
            keys = [*rank.KEY, "origin_side"]
            aligned = candidate.set_index(keys).probability.reindex(pd.MultiIndex.from_frame(matched[keys]))
            if not aligned.notna().all():
                raise ValueError("Comparison must use identical quoted instruments and times")
            order = matched.assign(probability=aligned.to_numpy())
            sides[side] = {"score_order_same_instruments": score_win_order(order, "probability", ("block_start", "market_regime")),
                           "55_before_wick": int(selected.probability.ge(TARGET).sum()),
                           "new_55_signals": context.newly_qualified(selected, side, wick),
                           "only_side_55_with_wick": components.summarize(PLAN.ranges.apply(selected, wick))}
        reports[mode] = {"same_proposal_quality": reliability(rows, mode), "both_sides_55_and_wick": components.summarize(fixed),
                         "both_sides_55_before_wick": components.summarize(above), "weekly_rules_on_same_scores": learned, "sides": sides}
    return reports


def verified_archive(proposal_cache, expanded_cache):
    hashes, frozen, reference, counts = overlap.references(proposal_cache)
    pieces = []
    for year, base in sorted(frozen.items()):
        cached = overlap.cached_proposals(expanded_cache, year, hashes)
        if cached is None:
            raise ValueError(f"Missing the verified paired proposal archive for {year}")
        quotes = cached["proposals"]
        overlap.verify_proposals(quotes, base, counts[str(year)], year)
        pieces.append(inputs(quotes))
    proposals = pd.concat(pieces)
    if not proposals.index.is_unique:
        raise ValueError("The original and restored proposal sets must not duplicate any origin clock")
    return hashes, reference, proposals


def score_archive(proposal_cache, expanded_cache):
    hashes, reference, proposals = verified_archive(proposal_cache, expanded_cache)
    with threadpool_limits(limits=2):
        scores, evidence = score_months(proposals)
    return hashes, reference, scores, evidence


def original_weekly(scores, weekly, *, modes=MODES):
    paired = scores.loc[scores[overlap.ORIGINAL]]
    forecasts = {name: rank.best(prospective_actions(paired, name), "probability") for name in dict.fromkeys(("existing", *modes))}
    comparisons = {}
    for year, rows in forecasts["existing"].groupby(forecasts["existing"].signal_at.dt.year):
        reference = weekly["results"][str(year)]
        prior = rank.BOOK(downside.weekly_choices(rows.loc[rows.probability.ge(TARGET)], reference))
        baseline = components.summarize(prior)
        if baseline["portfolio"] != reference["policies"]["week_monday"]["one_position"]:
            raise ValueError("The original weekly settlement book must reproduce the published rule")
        results = {"existing": {"portfolio": baseline, "net_delta_pct": 0.}}
        for name in forecasts:
            if name == "existing":
                continue
            history = forecasts[name]
            offered = history.loc[history.signal_at.dt.year.eq(year) & history.probability.ge(TARGET)]
            booked = rank.BOOK(rank.weekly_eligible(history, offered))
            portfolio = components.summarize(booked)
            months = sorted(set(prior.block_start.unique()) | set(booked.block_start.unique()))
            omissions = {month.date().isoformat(): float(booked.loc[booked.block_start.ne(month), "net_pct"].sum()
                                                        - prior.loc[prior.block_start.ne(month), "net_pct"].sum()) for month in months}
            delta = float(booked.net_pct.sum() - prior.net_pct.sum())
            results[name] = {"portfolio": portfolio, "net_delta_pct": delta, "omit_each_month_delta_pct": omissions,
                             "passes_relative_to_published": bool(portfolio["holdout_55_profit_and_omissions"] and delta > 0
                                                                  and omissions and min(omissions.values()) > 0)}
        comparisons[str(year)] = results
        print(year, "original weekly results", {name: (v["portfolio"]["portfolio"]["n"], v["portfolio"]["portfolio"]["wins"],
                                                        round(v["portfolio"]["portfolio"]["sum_net_pct"], 2)) for name, v in results.items()}, flush=True)
    return comparisons


def main(proposal_cache, baseline_cache, expanded_cache):
    hashes, reference, scores, evidence = score_archive(proposal_cache, expanded_cache)
    original = joblib.load(baseline_cache)
    week = json.loads(timing.OUTPUT.read_text(encoding="utf-8"))
    if any(value != hashes["funding_sha256"] for value in (original["source_sha256"], week["reference_sha256"])):
        raise ValueError("Both registered benchmarks must match the frozen paired forecasts")
    reports = {}
    for year, rows in scores.groupby(scores.signal_at.dt.year, sort=True):
        result = compare(rows, original["forecasts"][year], week["results"][str(year)], reference[str(year)], year)
        reports[str(year)] = result
        for mode, value in result.items():
            balance = value["both_sides_55_and_wick"]["portfolio"]
            long = value["sides"]["LONG"]
            print(year, mode, "longs above 55", long["55_before_wick"], "score order", long["score_order_same_instruments"]["winning_score_higher_pct"],
                  "combined", balance["n"], balance["wins"], round(balance["sum_net_pct"], 2), flush=True)
    own_weekly = original_weekly(scores, week)
    write_json(OUTPUT, {"references": hashes, "fit_receipts": evidence, "results": reports,
                        "original_calendar_adaptive_weekly": own_weekly, "win_floor": TARGET,
                        "entry_delay_minutes": PLAN.TWO.cohort.PRIMARY_DELAY, "hold_minutes": PLAN.TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": PLAN.funding.ARCHIVE.FEE, "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "protocol": ("Use the same four-hour USD-M outcomes on the original and restored proposal clocks. Make long net win, "
                                     "short net win and neither win mutually exclusive. Every month's direct models learn only from prior "
                                     "settled forecast rows over the trailing year. Compare free-standing and previous-probability offsets with "
                                     "an optional partially pooled adjustment by regime. Keep signed, pre-entry trend evidence monotone within "
                                     "the same regime. Check rankings on the same instruments and apply unchanged 55% admission, quotes, costs "
                                     "and sequential one-position capacity. Compare frozen weekly rules on the wider clock set and a separate "
                                     "original-calendar run that refits the weekly conditions on each direct model's prior settled forecasts.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
