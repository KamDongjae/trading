"""Replay one-origin clocks excluded by the paired Binance funding calendar."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_candidate_calendar as calendar
import score_entry_binance_candle_funding_action_rank as rank
import score_entry_binance_candle_funding_overlap as overlap
import score_entry_binance_candle_funding_refresh_timing as timing
import score_entry_binance_candle_short_trigger_pairs as frozen
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


PLAN = overlap.plan
TWO = PLAN.TWO
ORIGINAL = TWO.ORIGINAL_CALENDAR
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_single_origins.json")


def prepare(candidates, cache, years, reference):
    start = pd.Timestamp(min(years), 1, 1)
    latest = pd.Timestamp(reference[str(max(years))]["latest_signal_kst"])
    sample = candidates.loc[candidates.timestamp.ge(start - pd.DateOffset(years=1)) & candidates.timestamp.le(latest)
                            & (candidates[ORIGINAL] | candidates.timestamp.ge(start))]
    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(PLAN.funding.load_funding, sample, cache)
        quoted, coverage = TWO.load_paths(sample, fourth_minute=True, extra_features=PLAN.ranges.attach_ranges, ranges=True)
        tapes, funding_coverage = request.result()

    # A paired clock with a missing quote must remain excluded.
    sizes = quoted.groupby(TWO.KEY).verdict.transform("size")
    matched = quoted.loc[(quoted[ORIGINAL] & sizes.eq(2)) | ~quoted[ORIGINAL]]
    ticker, clock = PLAN.pair.pair_features(PLAN.funding.attach(matched, tapes), allow_single=True)
    flags = ticker[ORIGINAL].groupby(level=["clock_key", "regime_key"])
    if (flags.nunique().ne(1).any() or not flags.first().reindex(clock.index).equals(clock.candidate_count.eq(2))
            or not ticker.loc[~ticker[ORIGINAL], "native_tail"].all()):
        raise ValueError("Only a genuine lone native proposal can expand the quoted pair calendar")
    counts = sample.loc[~sample[ORIGINAL]].groupby([sample.timestamp.dt.year, "verdict"]).size()
    return ticker, clock.assign(**{ORIGINAL: clock.candidate_count.eq(2)}), counts, {"minute": coverage, "funding": funding_coverage}


def compare(proposals, original_proposals, ledger, earlier_singles, reference, weekly_reference, year):
    columns = ["contract", "verdict", "timestamp", "complete_at", "p_cost_move", "p_native", "p_reverse", "long_return", "short_return"]
    pd.testing.assert_frame_equal(proposals.loc[proposals[ORIGINAL], columns].sort_index(),
                                  original_proposals[columns].sort_index(), rtol=0., atol=1e-12)
    scored = PLAN.blend.direction.action(proposals)
    original = scored.loc[scored[ORIGINAL]]
    single = scored.loc[~scored[ORIGINAL]]
    comparable = ["ticker", "verdict", "probability", "net_pct", "adverse_wick_to_atr"]
    pd.testing.assert_frame_equal(original[comparable], ledger.loc[ledger.signal_at.ge(pd.Timestamp(year, 1, 1)), comparable],
                                  rtol=0., atol=1e-12)
    wick = reference["frozen_wick"]
    old_fixed = PLAN.ranges.apply(original, wick)
    new_fixed = PLAN.ranges.apply(scored, wick)
    above = scored.loc[scored.probability.ge(TARGET)]
    old_weekly = rank.weekly_eligible(ledger, above.loc[above[ORIGINAL]])
    new_weekly = rank.weekly_eligible(ledger, above)
    expected = reference["models"]["monthly_regime_blend"]["policies"]["fixed_55_and_wick"]["one_position"]
    if PLAN.pair.policy_summary(old_fixed)["one_position"] != expected:
        raise ValueError("The original yearly 55% and wick control changed")
    if PLAN.pair.policy_summary(old_weekly)["one_position"] != weekly_reference["policies"]["week_monday"]["one_position"]:
        raise ValueError("The original weekly control changed")
    pd.testing.assert_frame_equal(old_weekly[comparable].sort_index(),
                                  new_weekly.loc[new_weekly[ORIGINAL], comparable].sort_index())
    history = pd.concat([*earlier_singles, single])
    qualified = rank.weekly_eligible(history, single.loc[single.probability.ge(TARGET)])
    policies = {"original_fixed_wick": (old_fixed, old_fixed), "extended_fixed_wick": (new_fixed, old_fixed),
                "original_weekly": (old_weekly, old_weekly), "extended_weekly": (new_weekly, old_weekly),
                "weekly_with_separately_validated_singles": (pd.concat([old_weekly, qualified]), old_weekly)}
    results = {}
    for name, (rows, baseline) in policies.items():
        if rows.probability.lt(TARGET).any():
            raise ValueError("A one-origin replay bypassed the 55% probability floor")
        result = calendar.policy_result(rows, rank.BOOK(baseline))
        latest = rank.BOOK(rows)
        result["added_fills_by_direction"] = {side: observed_target(group.net_pct) for side, group in
                                               latest.loc[~latest[ORIGINAL]].groupby("verdict")}
        results[name] = result
    return {"original_clocks": len(original), "quoted_single_origin_clocks": len(single),
            "single_at_or_above_55_by_side": {side: observed_target(rank.BOOK(group).net_pct) for side, group in
                                              single.loc[single.probability.ge(TARGET)].groupby("verdict")},
            "single_score_order": score_win_order(rank.BOOK(single), "probability", PLAN.strength.COMPARABLE),
            "policies": results}, single


def run(funding_cache, proposal_cache, baseline_cache):
    document = PLAN.blend.OUTPUT.read_bytes()
    reference_sha = sha256(document).hexdigest()
    reference = json.loads(document)["results"]
    frozen_sources = joblib.load(proposal_cache)
    ledger = joblib.load(baseline_cache)
    weekly = json.loads(timing.OUTPUT.read_text(encoding="utf-8"))
    if not reference_sha == frozen_sources["source_sha256"] == ledger["source_sha256"] == weekly["reference_sha256"]:
        raise ValueError("The funding sources and weekly controls must refer to the same frozen archive")
    results, earlier_singles, coverage = {}, [], {}
    for builder, options, years in overlap.COHORTS:
        candidates, _ = builder(include_single_origins=True, **options)
        ticker, clock, counts, provenance = prepare(candidates, funding_cache, years, reference)
        coverage[builder.__name__] = provenance
        for year in years:
            proposals, fit = frozen.forecast_proposals(ticker, clock, year, reference[str(year)])
            report, single = compare(proposals, frozen_sources["proposals"][year], ledger["forecasts"][year], earlier_singles,
                                     reference[str(year)], weekly["results"][str(year)], year)
            earlier_singles.append(single)
            attempted = {side: int(counts.get((year, side), 0)) for side in TWO.SIDES}
            results[str(year)] = {**report, "eligible_raw_single_clocks_by_origin": attempted, "fit": fit}
            print(year, attempted, "quoted singles", len(single),
                  {name: (v["one_position"]["n"], v["one_position"]["wins"], round(v["one_position"]["sum_net_pct"], 2))
                   for name, v in report["policies"].items()}, flush=True)
    write_json(OUTPUT, {"funding_reference_sha256": reference_sha, "results": results, "source_coverage": coverage,
                        "win_floor": TARGET, "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY,
                        "hold_minutes": TWO.movement.minute.HOLD_MINUTES, "fee_per_side": PLAN.funding.ARCHIVE.FEE,
                        "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "protocol": ("Score a lone native proposal when its own earlier regime tail qualifies and the opposite native "
                                     "proposal did not exist. Preserve complete original pairs, their score fits, funding weights and "
                                     "published policies. A missing quote cannot turn a pair into a lone proposal. Compare the unchanged "
                                     "55% and wick policy, the original weekly regime evidence, and weekly evidence from previously settled "
                                     "one-origin forecasts alone. Allocate at most one simultaneous four-hour position and report any "
                                     "displaced original fills. Neither entry delay nor costs change.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funding-cache", type=Path, default=PLAN.funding.CACHE)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    args = parser.parse_args()
    run(args.funding_cache, args.proposal_cache, args.baseline_cache)
