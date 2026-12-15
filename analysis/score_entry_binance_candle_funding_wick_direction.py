"""Separate a price-rejection wick from adverse movement in Binance direction scores."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_action_rank as rank
import score_entry_binance_candle_funding_components as components
import score_entry_binance_candle_funding_directional_confirmation as direction
import score_entry_binance_candle_funding_downside as downside
import score_entry_binance_candle_funding_paper_plan as plan
import score_entry_binance_candle_funding_refresh_timing as timing
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


OUTPUT = plan.blend.OUTPUT.with_name("score_entry_binance_candle_funding_wick_direction.json")
VALIDATION = pd.DateOffset(months=3)
WICK_SCALE = .25
MODE_FIELDS = {"price_only": ("asset_move",), "wick_rejection": ("asset_move", "lower_minus_upper"),
               "wick_adverse": ("asset_move", "upper_minus_lower")}
MODES = ("raw", *MODE_FIELDS, "regime_wick_choice")


def features(rows):
    wicks = rows[["long_wick_to_atr", "short_wick_to_atr"]]
    if not np.isfinite(wicks.to_numpy()).all() or wicks.lt(0).any(axis=None):
        raise ValueError("The frozen four-minute paths must include both non-negative wicks")
    measure = ((wicks.long_wick_to_atr - wicks.short_wick_to_atr) / WICK_SCALE).clip(-2., 2.)
    asset = (rows.prefill_move_pct / rows.atr_pct).clip(-2., 2.)
    if not np.isfinite(asset.to_numpy()).all():
        raise ValueError("A direction score requires a known pre-entry price move and ATR")
    return rows.assign(asset_move=asset, lower_minus_upper=measure, upper_minus_lower=-measure)


def fit_models(history, mode_fields):
    return {name: direction.fit(history, fields, np.zeros(len(fields) + 1)) for name, fields in mode_fields.items()}


def historical_interpretations(known, begin, mode_fields):
    earlier = known.loc[known.complete_at.lt(begin)]
    validation = known.loc[known.signal_at.ge(begin)]
    predictions = {}
    for name, (coefficients, meta) in fit_models(earlier, mode_fields).items():
        if meta["fitted"]:
            probabilities = direction.apply(validation, mode_fields[name], coefficients)
            predictions[name] = (probabilities - validation.long_win) ** 2
    errors = pd.DataFrame(predictions, index=validation.index)
    return validation, errors, earlier.complete_at.max()


def choose_by_regime(validation, errors, state):
    sample = validation.loc[validation.market_regime.eq(state)]
    weights = weighted_windows(sample)
    evidence = {"validation_proposals": len(sample), "validation_effective_windows": float(weights.sum())}
    if weights.sum() < MIN_CALIBRATION or errors.empty or sample.long_win.nunique() != 2:
        return "price_only", {**evidence, "validation_brier": {}}
    loss = errors.loc[sample.index].mul(weights, axis=0).sum() / weights.sum()
    return loss.idxmin(), {**evidence, "validation_brier": loss.to_dict()}


def score_interpretations(ledger, future, *, mode_fields, dynamic_name, evidence_key):
    batches, receipts = [], []
    for month, rows in future.groupby("block_start", sort=True):
        history = ledger.loc[ledger.move & ledger.complete_at.lt(month)
                             & ledger.signal_at.ge(month - components.LOOKBACK)]
        begin = month - VALIDATION
        validation, errors, fit_through = historical_interpretations(history, begin, mode_fields)
        fitted = fit_models(history, mode_fields)
        probabilities = {"raw": rows.long_share}
        notes = {}
        for name, (coefficients, evidence) in fitted.items():
            fields = mode_fields[name]
            probabilities[name] = direction.apply(rows, fields, coefficients) if evidence["fitted"] else rows.long_share
            notes[name] = {**evidence, "parameters": dict(zip(("intercept", *fields), coefficients.tolist(), strict=True))}
        local_scores = pd.Series(index=rows.index, dtype=float)
        choices = {}
        for state, group in rows.groupby("market_regime"):
            chosen, validation_evidence = choose_by_regime(validation, errors, state)
            fields = mode_fields[chosen]
            local = history.loc[history.market_regime.eq(state)]
            coefficients, evidence = direction.fit(local, fields, fitted[chosen][0])
            local_scores.loc[group.index] = (direction.apply(group, fields, coefficients) if evidence["fitted"]
                                            else probabilities[chosen].loc[group.index])
            choices[state] = {evidence_key: chosen, **validation_evidence, "refit": evidence,
                              "parameters": dict(zip(("intercept", *fields), coefficients.tolist(), strict=True))}
        probabilities[dynamic_name] = local_scores
        if any(not values.between(0, 1).all() for values in probabilities.values()):
            raise ValueError("Every proposed direction must retain a finite conditional probability")
        batches.append(rows.assign(**{f"score_{name}": values for name, values in probabilities.items()}))
        receipts.append({"month_kst": month.isoformat(), "validation_begin_kst": begin.isoformat(), "pooled_refits": notes,
                         "calibration_latest_settlement_kst": fit_through.isoformat() if pd.notna(fit_through) else None,
                         "validation_latest_settlement_kst": validation.complete_at.max().isoformat() if len(validation) else None,
                         "regime_choices": choices})
    return pd.concat(batches), receipts


def score_months(ledger, future):
    return score_interpretations(ledger, future, mode_fields=MODE_FIELDS, dynamic_name="regime_wick_choice",
                                 evidence_key="wick_interpretation")


def corrected_long(scored):
    offered = components.actions(scored.assign(calibrated_long_share=scored.score_regime_wick_choice), "direction_only")
    return rank.best(offered.loc[offered.verdict.eq("LONG")], "probability")


def long_additions(scored, proposed, original, long_ledger, reference):
    raw = plan.blend.direction.action(scored)
    original_offers = downside.weekly_choices(raw.loc[raw.probability.ge(TARGET)], reference)
    original_fills = rank.BOOK(original_offers)
    expected = reference["policies"]["week_monday"]["one_position"]
    if plan.pair.policy_summary(original_fills)["one_position"] != expected:
        raise ValueError("An additive long policy must reproduce the published weekly control")

    above = proposed.loc[proposed.probability.ge(TARGET)]
    offered = above.loc[~above.timestamp.isin(original_offers.timestamp)]
    arms = {"weekly_reference": (original_fills, 0)}
    for name, source in (("weekly_evidence_can_pool_sides", original), ("weekly_evidence_from_corrected_longs_only", long_ledger)):
        eligible = rank.weekly_eligible(source, offered)
        arms[name] = rank.BOOK(pd.concat([original_offers, eligible])), len(eligible)

    months = sorted(set().union(*(fills.block_start.unique() for fills, _ in arms.values())))
    arms_report = {}
    for name, (fills, eligible_count) in arms.items():
        before = original_fills.loc[~original_fills.index.isin(fills.index)]
        after = fills.loc[~fills.index.isin(original_fills.index)]
        new = after.loc[~after.index.isin(original_offers.index)]
        restored = after.loc[after.index.isin(original_offers.index)]
        if not new.verdict.eq("LONG").all():
            raise ValueError("The overlay may only introduce long trades")
        report = components.summarize(fills)
        actions = ["signal_at", "ticker", "market_regime", "verdict", "probability", "net_pct"]
        records = {field: rows[actions].assign(signal_at=rows.signal_at.map(pd.Timestamp.isoformat)).to_dict(orient="records")
                   for field, rows in (("added_long_fills", new), ("restored_incumbent_fills", restored), ("displaced_fills", before))}
        omissions = {month.date().isoformat(): float(fills.loc[fills.block_start.ne(month), "net_pct"].sum()
                                                    - original_fills.loc[original_fills.block_start.ne(month), "net_pct"].sum()) for month in months}
        arms_report[name] = {**report, **records,
                             "long_clocks_above_55": len(above), "long_clocks_with_no_incumbent_at_same_entry": len(offered),
                             "weekly_eligible_long_clocks": eligible_count,
                             "net_delta_vs_weekly_pct": float(fills.net_pct.sum() - original_fills.net_pct.sum()),
                             "net_delta_leaving_each_month_pct": omissions}
    return arms_report


def main(proposal_cache, baseline_cache):
    published = plan.blend.OUTPUT.read_bytes()
    source_sha = sha256(published).hexdigest()
    archive, original = joblib.load(proposal_cache), joblib.load(baseline_cache)
    weekly = json.loads(timing.OUTPUT.read_text(encoding="utf-8"))
    if any(item["source_sha256"] != source_sha for item in (archive, original)) or weekly["reference_sha256"] != source_sha:
        raise ValueError("The proposed wick scores require the identical frozen funding forecasts")
    proposals = {year: features(components.inputs(raw)) for year, raw in sorted(archive["proposals"].items())}
    ledger = pd.concat(proposals.values())
    if not ledger.index.is_unique:
        raise ValueError("Each quoted origin must be unique across years")
    reference = json.loads(published)["results"]
    results, earlier_longs = {}, []
    for year, rows in proposals.items():
        scored, fits = score_months(ledger, rows)
        arms = direction.compare(scored, original["forecasts"][year], reference[str(year)], year, modes=MODES)
        proposed = corrected_long(scored)
        earlier_longs.append(proposed)
        overlay = long_additions(scored, proposed, original["forecasts"][year], pd.concat(earlier_longs), weekly["results"][str(year)])
        results[str(year)] = {"modes": arms, "causal_fits": fits, "frozen_wick": reference[str(year)]["frozen_wick"],
                              "long_additions_to_existing_weekly": overlay}
        for name, arm in arms.items():
            long = arm["sides"]["LONG"]
            summary = arm["mixed_55_and_wick"]["portfolio"]
            soft = arm["mixed_55"]["portfolio"]
            print(year, name, "long p55", long["55_clocks_before_wick"], "55 with filter",
                  (summary["n"], summary["wins"], round(summary["sum_net_pct"], 2)), "55 without filter",
                  (soft["n"], soft["wins"], round(soft["sum_net_pct"], 2)), flush=True)
        print(year, "weekly long additions", {name: (len(arm["added_long_fills"]), len(arm["displaced_fills"]),
                                                     round(arm["net_delta_vs_weekly_pct"], 2)) for name, arm in overlay.items()}, flush=True)
    write_json(OUTPUT, {"source_sha256": source_sha, "results": results, "win_floor": TARGET,
                        "fee_per_side": plan.funding.ARCHIVE.FEE, "slippage_per_side": plan.funding.ARCHIVE.SLIP,
                        "entry_delay_minutes": plan.TWO.cohort.PRIMARY_DELAY, "hold_minutes": plan.TWO.movement.minute.HOLD_MINUTES,
                        "wick_scale_atr": WICK_SCALE,
                        "protocol": ("Use the same four closed minutes, entry, prices, outcomes, 55% probability floor and one open "
                                     "position. The conditional direction update keeps the funded movement probability fixed. Compare a "
                                     "price-only update, treating a lower wick as evidence of upward rejection, and treating it as evidence "
                                     "of adverse movement. Each calendar month also chooses a meaning for each regime by Brier loss on the "
                                     "last three months of complete out-of-sample directional outcomes within the trailing year, then fits "
                                     "the chosen model locally with shrinkage toward the pooled fit. Score strength remains monotonic for the "
                                     "prefill price move and the chosen wick interpretation. Compare scoring with and without the archived wick "
                                     "veto and report new 55% entries individually. A separate replay adds 55% longs at clocks without an "
                                     "approved weekly incumbent. The earlier weekly evidence can use the old portfolio or only the new "
                                     "long forecasts. Positions can still displace later forecasts if already open. Full two-origin records "
                                     "begin in 2023.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache)
