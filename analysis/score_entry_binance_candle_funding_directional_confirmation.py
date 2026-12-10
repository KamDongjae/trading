"""Replay cost-adjusted direction with monotone agreement between pre-entry observations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

import score_entry_binance_candle_funding_action_rank as rank
import score_entry_binance_candle_funding_components as components
import score_entry_binance_candle_funding_paper_plan as plan
from score_entry_binance_candle_paper_audit import SIDES
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from simulation_review import write_json


OUTPUT = plan.blend.OUTPUT.with_name("score_entry_binance_candle_funding_directional_confirmation.json")
FIELDS = ("asset_move", "market_move", "shared_move", "breadth_agreement", "regime_agreement")
REGIME_SIGN = {"up": 1., "surge": 1., "range": 0., "down": -1., "crash": -1.}
MODES = ("raw", "intercept_only", "asset_only", "market_confirmation", "regime_confirmation")


def shared_direction(first, second):
    return np.minimum(first.clip(lower=0.), second.clip(lower=0.)) + np.maximum(first.clip(upper=0.), second.clip(upper=0.))


def features(rows):
    # Returns are in percentage points. ATR scales the asset move, and 0.10% scales the BTC move.
    asset = (rows.prefill_move_pct / rows.atr_pct).clip(-2., 2.)
    bitcoin = (rows.prefill_market_pct / .10).clip(-2., 2.)
    breadth = rows.ema_breadth.where(rows.verdict.eq("LONG"), -rows.ema_breadth).fillna(0.)
    regime = rows.market_regime.map(REGIME_SIGN)
    frame = pd.DataFrame({"asset_move": asset, "market_move": bitcoin, "shared_move": shared_direction(asset, bitcoin),
                          "breadth_agreement": shared_direction(asset, breadth), "regime_agreement": shared_direction(asset, regime)})
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("The confirmation features must use finite pre-entry observations and a known regime")
    return frame


def design(rows, fields):
    return np.column_stack([np.ones(len(rows)), rows[list(fields)].to_numpy()])


def fit(history, fields, prior):
    weights = weighted_windows(history).to_numpy()
    effective = float(weights.sum())
    receipt = {"earlier_moving_proposals": len(history), "effective_windows": effective}
    if effective < MIN_CALIBRATION or history.long_win.nunique() != 2:
        return prior, {**receipt, "fitted": False}

    inputs = design(history, fields)
    anchor = offsets(history.long_share).to_numpy()
    wins = history.long_win.to_numpy(dtype=float)

    def objective(coef):
        logits = anchor + inputs @ coef
        residual = expit(logits) - wins
        regularizer = coef - prior
        value = np.dot(weights, np.logaddexp(0., logits) - wins * logits) + .5 * MIN_CALIBRATION * np.dot(regularizer, regularizer)
        gradient = inputs.T @ (weights * residual) + MIN_CALIBRATION * regularizer
        return float(value), gradient

    fitted = minimize(objective, prior, method="L-BFGS-B", jac=True, bounds=[(None, None), *[(0., None)] * len(fields)])
    if not fitted.success or not np.isfinite(fitted.x).all() or (fitted.x[1:] < 0).any():
        raise ValueError(f"Direction confirmation fit failed to preserve ordering: {fitted.message}")
    return fitted.x, {**receipt, "fitted": True}


def apply(rows, fields, params):
    return expit(offsets(rows.long_share) + design(rows, fields) @ params)


def score_months(ledger, future):
    batches, receipts = [], []
    for month, rows in future.groupby("block_start", sort=True):
        history = ledger.loc[ledger.move & ledger.complete_at.lt(month) & ledger.signal_at.ge(month - components.LOOKBACK)]
        predicted = {"raw": rows.long_share}
        notes, coefficients = {}, {}
        for name, fields in (("intercept_only", ()), ("asset_only", FIELDS[:1]), ("market_confirmation", FIELDS)):
            params, evidence = fit(history, fields, np.zeros(len(fields) + 1))
            coefficients[name] = params
            predicted[name] = apply(rows, fields, params) if evidence["fitted"] else rows.long_share
            notes[name] = {**evidence, "parameters": dict(zip(("intercept", *fields), params.tolist(), strict=True))}
        by_regime = pd.Series(index=rows.index, dtype=float)
        for state, group in rows.groupby("market_regime"):
            local, evidence = fit(history.loc[history.market_regime.eq(state)], FIELDS, coefficients["market_confirmation"])
            by_regime.loc[group.index] = apply(group, FIELDS, local) if evidence["fitted"] else predicted["market_confirmation"].loc[group.index]
            notes[state] = {**evidence, "parameters": dict(zip(("intercept", *FIELDS), local.tolist(), strict=True))}
        predicted["regime_confirmation"] = by_regime
        batches.append(rows.assign(**{f"score_{name}": value for name, value in predicted.items()}))
        latest = history.complete_at.max()
        receipts.append({"month_kst": month.isoformat(), "latest_prior_moving_settlement_kst": latest.isoformat() if pd.notna(latest) else None,
                         "fits": notes})
    return pd.concat(batches), receipts


def reference_parity(scored, ledger, year):
    columns = ["ticker", "verdict", "probability", "net_pct"]
    original = plan.blend.direction.action(scored)
    published = ledger.loc[ledger.signal_at.ge(pd.Timestamp(year, 1, 1)), columns]
    pd.testing.assert_frame_equal(original[columns], published, rtol=0., atol=1e-12)
    return original.loc[original.probability.ge(TARGET), columns]


def newly_qualified(rows, side, wick_rule):
    raw_share = rows.long_share if side == "LONG" else 1 - rows.long_share
    qualified_scores = rows.assign(raw_probability=rows.p_cost_move * raw_share)
    new = qualified_scores.loc[qualified_scores.probability.ge(TARGET) & qualified_scores.raw_probability.lt(TARGET)]
    qualified = plan.ranges.apply(new, wick_rule)
    return [{"signal_at_kst": row.signal_at.isoformat(), "ticker": row.ticker, "regime": row.market_regime,
             "raw_probability_pct": 100 * row.raw_probability, "new_probability_pct": 100 * row.probability,
             "adverse_wick_to_atr": float(row.adverse_wick_to_atr) if pd.notna(row.adverse_wick_to_atr) else None,
             "passes_frozen_wick": row.Index in qualified.index, "net_pct": float(row.net_pct)} for row in new.itertuples()]


def compare(scored, ledger, reference, year, *, modes=MODES):
    published = reference_parity(scored, ledger, year)
    old_actions = components.actions(scored, "raw")
    wick_rule = reference["frozen_wick"]
    matches = {side: rank.best(old_actions.loc[old_actions.verdict.eq(side)], "probability") for side in SIDES}
    output = {}
    for name in modes:
        share = scored[f"score_{name}"]
        offered = components.actions(scored.assign(calibrated_long_share=share), "direction_only")
        main = rank.best(offered, "probability")
        above = main.loc[main.probability.ge(TARGET)]
        approved = components.summarize(plan.ranges.apply(main, wick_rule))
        if name == "raw":
            pd.testing.assert_frame_equal(above[published.columns], published, rtol=0., atol=1e-12)
            expected = reference["models"]["monthly_regime_blend"]["policies"]["fixed_55_and_wick"]["one_position"]
            if approved["portfolio"] != expected:
                raise ValueError(f"{year}: the unchanged control did not reproduce the original fills")
        scores = {}
        for side, frozen in matches.items():
            current = offered.loc[offered.verdict.eq(side)]
            by_origin = [*rank.KEY, "origin_side"]
            aligned = current.set_index(by_origin).probability.reindex(pd.MultiIndex.from_frame(frozen[by_origin]))
            if not aligned.notna().all():
                raise ValueError("The matched side comparisons must use exactly the original instruments and clocks")
            same = frozen.assign(probability=aligned.to_numpy())
            selected = rank.best(current, "probability")
            accepted = components.summarize(plan.ranges.apply(selected, wick_rule))
            scores[side] = {"55_clocks_before_wick": len(selected.loc[selected.probability.ge(TARGET)]),
                            "newly_qualified_before_wick": newly_qualified(selected, side, wick_rule),
                            "same_instruments_score_order": score_win_order(same, "probability", ("block_start", "market_regime")),
                            "same_instruments_brier": float(((same.probability - same.net_pct.gt(0)) ** 2).mean()),
                            "55_and_wick_with_side_fixed": accepted}
        moving = scored.loc[scored.move]
        output[name] = {"conditional_direction_brier": float(((share.loc[moving.index] - moving.long_win) ** 2).mean()),
                        "mixed_55": components.summarize(above), "mixed_55_and_wick": approved, "sides": scores}
    return output


def main(proposal_cache, baseline_cache):
    published = plan.blend.OUTPUT.read_bytes()
    source_sha = sha256(published).hexdigest()
    pairs, baseline = joblib.load(proposal_cache), joblib.load(baseline_cache)
    if any(item["source_sha256"] != source_sha for item in (pairs, baseline)):
        raise ValueError("Both archives must reproduce the published funding backtest")
    proposals = {}
    for year, raw in sorted(pairs["proposals"].items()):
        proposals[year] = pd.concat([components.inputs(raw), features(raw)], axis=1)
    book = pd.concat(proposals.values())
    if not book.index.is_unique:
        raise ValueError("An origin proposal may appear only once in the historical tape")
    reference = json.loads(published)["results"]
    results = {}
    for year, archived in proposals.items():
        scored, fits = score_months(book, archived)
        modes = compare(scored, baseline["forecasts"][year], reference[str(year)], year)
        results[str(year)] = {"modes": modes, "causal_fits": fits, "frozen_wick": reference[str(year)]["frozen_wick"]}
        for name, report in modes.items():
            long = report["sides"]["LONG"]
            control = report["mixed_55_and_wick"]["portfolio"]
            print(year, name, "long p55", long["55_clocks_before_wick"], "long order",
                  round(long["same_instruments_score_order"]["winning_score_higher_pct"], 2),
                  "mixed", control["n"], control["wins"], round(control["sum_net_pct"], 2), flush=True)
    write_json(OUTPUT, {"source_sha256": source_sha, "results": results, "win_floor": TARGET,
                        "fee_per_side": plan.funding.ARCHIVE.FEE, "slippage_per_side": plan.funding.ARCHIVE.SLIP,
                        "entry_delay_minutes": plan.TWO.cohort.PRIMARY_DELAY, "hold_minutes": plan.TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Keep the funded cost-movement probability and use the log-odds of its conditional long share as an "
                                     "offset. At each month use only the previous twelve months of completed four-hour outcomes that "
                                     "moved enough for either direction to cover costs. Learn a shared and a partially pooled per-regime "
                                     "direction correction. Keep confirmation feature coefficients non-negative so aligned evidence "
                                     "can only increase the supported direction, with the other evidence held fixed. Check the paired "
                                     "side probabilities on identical instruments and compare the same 55% cutoff, archived wick limit, "
                                     "execution delay, costs and one-position allocation. Full two-origin records begin in 2023.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache)
