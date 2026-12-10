"""Test funding strategies on quoted Binance clocks skipped by the original spacing rule."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_candidate_calendar as calendar
import score_entry_binance_candle_funding_action_rank as rank
import score_entry_binance_candle_funding_components as components
import score_entry_binance_candle_funding_downside as downside
import score_entry_binance_candle_funding_paper_plan as plan
import score_entry_binance_candle_funding_refresh_timing as timing
import score_entry_binance_candle_funding_wick_direction as wick_direction
import score_entry_binance_candle_short_trigger_pairs as existing
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


TWO = plan.TWO
ORIGINAL = TWO.ORIGINAL_CALENDAR
OUTPUT = plan.blend.OUTPUT.with_name("score_entry_binance_candle_funding_overlap.json")
COHORTS = ((historical.candidates_2023, {}, (2023,)),
           (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
           (TWO.modern_clocks, {}, (2026,)))


def verify_proposals(expanded, original, counts, year):
    prior = expanded.loc[expanded[ORIGINAL]]
    columns = ["contract", "verdict", "timestamp", "complete_at", "p_cost_move", "p_native", "p_reverse", "long_return",
               "short_return", "long_wick_to_atr", "short_wick_to_atr"]
    pd.testing.assert_frame_equal(prior[columns].sort_index(), original[columns].sort_index(), rtol=0, atol=1e-12)
    n = expanded.index.droplevel("origin_key").nunique()
    old = prior.index.droplevel("origin_key").nunique()
    if (old, n - old) != (counts["original_clocks"], counts["added_clocks"]) or not expanded.index.is_unique or len(expanded) != 2 * n:
        raise ValueError(f"{year}: the funding replay must retain both origins and the published spacing-only expansion")


def references(proposal_cache):
    published = plan.blend.OUTPUT.read_bytes()
    spacing = calendar.OUTPUT.read_bytes()
    hashes = {"funding_sha256": sha256(published).hexdigest(), "spacing_sha256": sha256(spacing).hexdigest()}
    baseline = joblib.load(proposal_cache)
    if baseline["source_sha256"] != hashes["funding_sha256"]:
        raise ValueError("The baseline two-origin quotes must reproduce the registered funding study")
    return hashes, baseline["proposals"], json.loads(published)["results"], json.loads(spacing)["results"]


def cached_proposals(directory, year, hashes):
    target = directory / f"proposals_{year}.joblib"
    if target.is_file():
        loaded = joblib.load(target)
        if loaded["reference"] == hashes:
            return loaded
    return None


def prepare(funding_cache, proposal_cache, expanded_cache):
    hashes, baseline, reference, amounts = references(proposal_cache)
    expanded_cache.mkdir(parents=True, exist_ok=True)
    for builder, options, years in COHORTS:
        missing = [year for year in years if cached_proposals(expanded_cache, year, hashes) is None]
        if not missing:
            continue
        ticker, clocks = plan.archived_panel(builder, funding_cache, include_overlapping_pairs=True, **options)
        native_long = ticker.loc["LONG", ORIGINAL].reindex(clocks.index)
        if not native_long.equals(ticker.loc["SHORT", ORIGINAL].reindex(clocks.index)):
            raise ValueError("Both directions must agree whether a clock was in the original calendar")
        clocks[ORIGINAL] = native_long
        for year in missing:
            predicted, fit = existing.forecast_proposals(ticker, clocks, year, reference[str(year)])
            verify_proposals(predicted, baseline[year], amounts[str(year)], year)
            output = expanded_cache / f"proposals_{year}.joblib"
            temporary = output.with_suffix(f".{os.getpid()}.tmp")
            try:
                joblib.dump({"reference": hashes, "proposals": predicted, "fit": fit}, temporary, compress=3)
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)
            print(year, "verified original and restored funding clocks", len(predicted) // 2, flush=True)


def frozen_policies(expanded, ledger, reference, weekly, year):
    selected = plan.blend.direction.action(expanded)
    original = selected.loc[selected[ORIGINAL]]
    columns = ["contract", "verdict", "probability", "net_pct"]
    pd.testing.assert_frame_equal(original[columns], ledger.loc[ledger.signal_at.ge(pd.Timestamp(year, 1, 1)), columns],
                                  rtol=0, atol=1e-12)
    wick = reference["frozen_wick"]
    original_above = original.loc[original.probability.ge(TARGET)]
    expanded_above = selected.loc[selected.probability.ge(TARGET)]
    weekly_before = downside.weekly_choices(original_above, weekly)
    weekly_after = rank.weekly_eligible(ledger, expanded_above)
    pd.testing.assert_frame_equal(weekly_before[columns].sort_index(),
                                  weekly_after.loc[weekly_after[ORIGINAL], columns].sort_index(), rtol=0, atol=1e-12)
    expanded_monthly, _ = plan.pooled.pooled_monthly(ledger, selected)
    original_monthly = expanded_monthly.loc[expanded_monthly[ORIGINAL]]
    expected = reference["models"]["monthly_regime_blend"]["policies"]
    controls = {name: expected[name]["one_position"] for name in ("fixed_55", "fixed_55_and_wick", "monthly_regime_evidence")}
    controls["weekly_regime_evidence"] = weekly["policies"]["week_monday"]["one_position"]
    variants = {"fixed_55": (original_above, expanded_above),
                "fixed_55_and_wick": (plan.ranges.apply(original, wick), plan.ranges.apply(selected, wick)),
                "monthly_regime_evidence": (original_monthly, expanded_monthly),
                "weekly_regime_evidence": (weekly_before, weekly_after)}
    reports = {}
    for name, (before, after) in variants.items():
        if before.probability.lt(TARGET).any() or after.probability.lt(TARGET).any():
            raise ValueError("Neither the original nor the wider calendar can bypass 55%")
        if plan.pair.policy_summary(before)["one_position"] != controls[name]:
            raise ValueError(f"{year}: {name} does not reproduce the frozen portfolio")
        old_fills = rank.BOOK(before)
        initial = calendar.policy_result(before, old_fills)
        wider = calendar.policy_result(after, old_fills)
        reports[name] = {"original": initial, "expanded": wider,
                         "net_delta_pct": wider["one_position"]["sum_net_pct"] - initial["one_position"]["sum_net_pct"]}
    return reports


def long_models(scored, ledger, preceding_longs, reference, weekly):
    old = scored.loc[scored[ORIGINAL]]
    reports = {}
    for name in ("raw", "regime_wick_choice"):
        proposals = components.actions(scored.assign(calibrated_long_share=scored[f"score_{name}"]), "direction_only")
        long = rank.best(proposals.loc[proposals.verdict.eq("LONG")], "probability")
        original, extra = long.loc[long[ORIGINAL]], long.loc[~long[ORIGINAL]]
        preceding_longs[name].append(long)
        prior_long_scores = pd.concat(preceding_longs[name])
        before = plan.ranges.apply(original, reference["frozen_wick"])
        after = plan.ranges.apply(long, reference["frozen_wick"])
        old_fills = rank.BOOK(before)
        cases = {"original": original, "restored": extra}
        reports[name] = {"side_score_order": {scope: score_win_order(rows, "probability", ("block_start", "market_regime"))
                                               for scope, rows in cases.items()},
                         "clocks_above_55": {scope: int(rows.probability.ge(TARGET).sum()) for scope, rows in cases.items()},
                         "original_fixed_55_and_wick": calendar.policy_result(before, old_fills),
                         "expanded_fixed_55_and_wick": calendar.policy_result(after, old_fills),
                         "restored_longs_added_to_published_weekly": wick_direction.long_additions(old, extra, ledger, prior_long_scores, weekly)}
    return reports


def replay(proposal_cache, baseline_cache, expanded_cache):
    hashes, base, refs, counts = references(proposal_cache)
    frozen = joblib.load(baseline_cache)
    weekly = json.loads(timing.OUTPUT.read_text(encoding="utf-8"))
    if frozen["source_sha256"] != hashes["funding_sha256"] or weekly["reference_sha256"] != hashes["funding_sha256"]:
        raise ValueError("The baseline settlement tape must match the registered funding forecasts")
    history = pd.concat([wick_direction.features(components.inputs(raw)) for raw in base.values()])
    if not history.index.is_unique:
        raise ValueError("The original scored history must have unique proposals")
    report, preceding_longs = {}, {"raw": [], "regime_wick_choice": []}
    for year in sorted(base):
        stored = cached_proposals(expanded_cache, year, hashes)
        if stored is None:
            raise ValueError(f"The expanded cache has no verified proposals for {year}")
        expanded = stored["proposals"]
        verify_proposals(expanded, base[year], counts[str(year)], year)
        original_ledger = frozen["forecasts"][year]
        weekly_reference = weekly["results"][str(year)]
        source = wick_direction.features(components.inputs(expanded))
        scored, receipts = wick_direction.score_months(history, source)
        conditions = frozen_policies(source, original_ledger, refs[str(year)], weekly_reference, year)
        longs = long_models(scored, original_ledger, preceding_longs, refs[str(year)], weekly_reference)
        added = source.loc[~source[ORIGINAL] & source.verdict.eq("LONG")]
        report[str(year)] = {"original_clocks": counts[str(year)]["original_clocks"],
                             "restored_clocks": counts[str(year)]["added_clocks"],
                             "restored_by_regime": added.market_regime.value_counts().to_dict(),
                             "forecast_fit": stored["fit"], "score_fit_boundaries": receipts, "mixed": conditions, "long_only": longs}
        print(year, "restored", len(added), "combined fixed weekly changes",
              {name: round(arm["net_delta_pct"], 2) for name, arm in conditions.items()},
              "new long p55", {name: arm["clocks_above_55"]["restored"] for name, arm in longs.items()}, flush=True)
    write_json(OUTPUT, {"references": hashes, "results": report, "win_floor": TARGET, "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY,
                        "hold_minutes": TWO.movement.minute.HOLD_MINUTES, "fee_per_side": plan.funding.ARCHIVE.FEE,
                        "slippage_per_side": plan.funding.ARCHIVE.SLIP,
                        "protocol": ("Restore quoted pairs that passed the native-long hourly threshold but were skipped by the old four-hour "
                                     "spacing before the funding model could score them. Keep the funding fit and blend weights unchanged, and "
                                     "verify every original probability and return. The standalone long score can also use regime-dependent wick "
                                     "calibration trained only on the completed original calendar. Preserve all transaction costs, the 55% floor "
                                     "and the true one-position limit after scoring. Test admission on the fixed, monthly and weekly policies, "
                                     "including adding only independently eligible restored longs to the published weekly book.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funding-cache", type=Path, default=plan.funding.CACHE)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.baseline_cache is None and not args.prepare_only:
        parser.error("--baseline-cache is required to replay the expanded proposals")
    prepare(args.funding_cache, args.proposal_cache, args.expanded_cache)
    if not args.prepare_only:
        replay(args.proposal_cache, args.baseline_cache, args.expanded_cache)
