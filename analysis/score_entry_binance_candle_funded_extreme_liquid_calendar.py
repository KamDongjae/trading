"""Price new nonoverlapping 2025 Binance extreme-market clocks using pre-2025 scores."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_depth_persistence as depth
import score_entry_binance_candle_funded_top_sides as top
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


STUDY = top.STUDY
PRIOR = STUDY.ORIGIN.new_year
EXCLUSION = STUDY.FRESH.past_ranges
OUT = STUDY.OUT.with_stem("score_entry_binance_candle_funded_extreme_liquid_calendar")
RECEIPTS = OUT.parent / ".cache/binance_funded_extreme_liquid_calendar_prices.json"
DEPTH_RECEIPTS = OUT.parent / ".cache/binance_funded_extreme_liquid_calendar_depth.json"
START, END = depth.BEFORE_2025, depth.BEFORE_2026
STATES = ("surge", "crash")
COHORT = "unused_2025_liquid_extremes"
WINDOW = ["timestamp", "complete_at"]


def published_windows(exact, observed):
    top_blob, range_blob = (path.read_bytes() for path in (top.OUT, EXCLUSION.OUT))
    top_report, range_report = map(json.loads, (top_blob, range_blob))
    format_times = STUDY.CALIBRATION.history.intervals
    directional = format_times(pd.DataFrame(top_report["reserved_clocks"]))
    used, counts = EXCLUSION.previously_used(exact.iloc[:0], observed, since=START - STUDY.ROTATION.HOLD)
    earlier_ranges = [row["signal_at"] for book in range_report["calendars"].values()
                      for row in book["matched_orders"].get("original", [])]
    fills = pd.to_datetime(earlier_ranges, format="ISO8601") + STUDY.ROTATION.ENTRY
    range_windows = pd.DataFrame({"timestamp": fills, "complete_at": fills + STUDY.ROTATION.HOLD})
    blocked = EXCLUSION.merge_windows(pd.concat([exact[WINDOW], used[WINDOW], directional[WINDOW], range_windows], ignore_index=True))
    counts.pop("rotation_funded")
    return blocked, {**counts, "joint_exact_archive": len(exact), "reserved_directional_clocks": len(directional),
                     "earlier_matched_range_pairs": len(earlier_ranges)}, {
        "top_sides_sha256": sha256(top_blob).hexdigest(), "matched_range_sha256": sha256(range_blob).hexdigest(),
        "excluded_intervals_sha256": STUDY.proof_hash(STUDY.settlement.records(blocked, WINDOW))}


def calendar(blocked, observed):
    market = STUDY.PAYOFF.funded.market_history(observed).market_state.dropna()
    clocks = market.loc[market.isin(STATES)].rename("market_regime").rename_axis("signal_at").reset_index()
    clocks = clocks.assign(timestamp=clocks.signal_at + STUDY.ROTATION.ENTRY,
                           block_start=clocks.signal_at.dt.to_period("M").dt.start_time)
    clocks["complete_at"] = clocks.timestamp + STUDY.ROTATION.HOLD
    clocks = clocks.loc[(clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
    earlier = clocks.loc[clocks.signal_at.ge(START) & clocks.complete_at.lt(END)]
    later = clocks.loc[clocks.signal_at.ge(END)]
    fresh_2025, fresh_2026 = (top.balanced.without_overlap(rows, blocked) for rows in (earlier, later))
    chosen = STUDY.AUDIT.BOOK(fresh_2025.assign(probability=0., ticker="")).loc[:, top.CLOCK]
    if (chosen.empty or chosen.timestamp.shift(-1).lt(chosen.complete_at).any()
            or len(top.balanced.without_overlap(chosen, blocked)) != len(chosen)):
        raise ValueError("The new validation clocks must have disjoint four-hour holds outside all exclusions")
    proof = {str(year): {"market_clocks": {state: int(all_rows.market_regime.eq(state).sum()) for state in STATES},
                         "unused_hourly_clocks": {state: int(new_rows.market_regime.eq(state).sum()) for state in STATES}}
             for year, all_rows, new_rows in ((2025, earlier, fresh_2025), (2026, later, fresh_2026))}
    return chosen, proof


def frozen_scores(wide, exact, settings, sources, *, include_market=False):
    control_blob, origin_blob = (path.read_bytes() for path in (PRIOR.OUT, STUDY.ORIGIN.OUT))
    previous, prior_blend = map(json.loads, (control_blob, origin_blob))
    if (previous["status"] != "settled" or sources["origin_scores_sha256"] != sha256(origin_blob).hexdigest()
            or any(previous[key] != settings[key] for key in ("references", "fee_per_side", "slippage_per_side", "hold_minutes", "entry_delay_minutes"))):
        raise ValueError("The payoff model and exact prior archive must match their published receipts")
    pinned = STUDY.CALIBRATION.history.intervals(pd.DataFrame(previous["sealed_orders"]))
    fields = [*STUDY.FRESH.FIELDS, "cohort"]
    features = STUDY.FRESH.score_features(pinned[fields], wide, since=START)
    existing, earlier_crash, _, _, _ = PRIOR.read_previous()
    raw, receipt = PRIOR.train_2025(existing, earlier_crash, features)
    if receipt != previous["training"] or pd.Timestamp(receipt["last_closed_kst"]) >= START:
        raise ValueError("The 2025 fit must reproduce its published pre-2025 training receipt")
    indexed = ["signal_at", "contract", "cohort"]
    prior = pinned.set_index(indexed).sort_index()
    rated = raw.set_index(indexed).reindex(prior.index)
    if not np.allclose(rated[["p_long", "p_short"]], prior[["p_long", "p_short"]], atol=1e-10, rtol=0.):
        raise ValueError("The earlier frozen payoff model failed to reproduce its published 2025 scores")
    fits = prior_blend["chronology"][STUDY.selection.INCUMBENT]["fit"]
    fit = next(item for item in fits if pd.Timestamp(item["month_kst"]) == START)
    if pd.Timestamp(fit["trained_before_kst"]) != START or pd.Timestamp(fit["latest_prior_exit_kst"]) >= START:
        raise ValueError("The 2025 context calibration must have completed before the first validation clock")
    controls = exact.loc[exact.signal_at.ge(START) & exact.signal_at.lt(END)].set_index(indexed).sort_index()
    reproduced = STUDY.fixed_calibration(controls, fit)
    heads = list(depth.joint.PRIOR)
    if not np.allclose(controls[heads], reproduced[heads], atol=1e-10, rtol=0.):
        raise ValueError("The 2025 probability correction must reproduce the original published scores")
    available = raw.signal_at.isin(wide.signal_at)
    if include_market:
        available &= raw.cohort.eq(STUDY.FRESH.WIDE)
    fresh = raw.loc[available].assign(
        cohort=COHORT, origin=STUDY.ORIGIN.LIQUID, original_side=None, long_net=np.nan, short_net=np.nan)
    scores = STUDY.fixed_calibration(fresh, fit)
    selected = scores.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True]).drop_duplicates("signal_at")
    audit = {"raw_score_controls": len(rated), "calibrated_score_controls": len(controls), "training": receipt,
             "latest_calibration_exit_kst": fit["latest_prior_exit_kst"], "raw_score_report_sha256": sha256(control_blob).hexdigest()}
    return (selected, audit, scores) if include_market else (selected, audit)


def prepare():
    exact, settings, sources = depth.joint.read_tapes()
    observed = kst_now()
    blocked, counts, references = published_windows(exact, observed)
    wide, availability = calendar(blocked, observed)
    print("Unused extreme clock availability", availability, "scheduled for 2025", wide.market_regime.value_counts().to_dict(), flush=True)
    scores, model = frozen_scores(wide, exact, settings, sources)
    seal = STUDY.settlement.records(scores, STUDY.FIELDS)
    missing = sorted(set(wide.signal_at) - set(scores.signal_at))
    report = {**settings, "score_floor": TARGET, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(),
              "sources": {**sources, **references}, "excluded_source_counts": counts, "availability": availability, "fit": model,
              "sealed_orders": seal, "sealed_plan_sha256": STUDY.proof_hash(seal),
              "unscored_reserved_clocks_kst": [value.isoformat() for value in missing],
              "protocol": "Keep only Binance extreme market states identified from fully closed market data. Exclude the exact calibration "
                          "archive, the directional records, matched range positions and previous exploratory calendars. Schedule the maximum number "
                          "of disjoint four-hour clocks in the residual 2025 calendar by earliest finish. Select the most confident USD-M contract "
                          "using payoff and context models fitted before 2025. Seal both direction scores before loading exact minute and funding receipts."}
    write_json(OUT, report)
    return report


def test_earlier_cuts(funded, report):
    exact, _, sources = depth.joint.read_tapes()
    if any(report["sources"][key] != value for key, value in sources.items()):
        raise ValueError("The cutoff test needs the exact archive used to exclude earlier clocks")
    earlier = exact.loc[exact.origin.eq(STUDY.ORIGIN.LIQUID) & exact.cohort.isin(STUDY.ORIGIN.TRAIN)
                        & exact.market_regime.isin(STATES) & exact.signal_at.lt(START)]
    extension = funded.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    augmented = pd.concat([earlier, extension], ignore_index=True).sort_values("timestamp")
    if (augmented.timestamp.shift(-1).lt(augmented.complete_at).any()
            or not (augmented.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(END).all()):
        raise ValueError("A cutoff can only be chosen on completed, non-overlapping earlier positions")
    held, _, fingerprints = depth.archive.sealed_calendars()
    if fingerprints["top_sides"] != report["sources"]["top_sides_sha256"]:
        raise ValueError("The 2026 holdout must remain the same as the exclusion manifest")
    held = held["top_sides"].rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    held["original_net_pct"] = held.long_net.where(held.original_side.eq("LONG"), held.short_net)
    held = STUDY.AUDIT.BOOK(depth.original_scores(held.loc[held.market_regime.isin(STATES)]))
    results = {}
    for state in STATES:
        later = held.loc[held.market_regime.eq(state)]
        choices = {}
        for label, data in (("through_2024", earlier), ("with_new_2025_clocks", augmented)):
            pool = depth.original_scores(data.loc[data.market_regime.eq(state)])
            proof = STUDY.selection.candidate_rule(pool)
            cut = proof["rule"]
            selected = later.loc[later.probability.ge(cut["cut"])] if cut else later.iloc[:0]
            choices[label] = {"prior": proof, "held_2026": STUDY.AUDIT.quality(selected),
                              "passes_55_and_profit_2026": STUDY.frontier.robust_at_cost(selected)}
        results[state] = {"available_held_2026": len(later), "existing_fixed_55": STUDY.summarize(later), "choices": choices}
    return {"frozen_at_kst": END.isoformat(), "by_regime": results}


def test_depth_extension(funded, report):
    base, _, sources = depth.candidates()
    original = depth.read_depth(base, sources, False)
    extra = funded.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    extra = depth.original_scores(extra).assign(scope="prior", read_at=extra.signal_at - pd.Timedelta(hours=9) + depth.archive.READ_AT)
    extra.index = pd.RangeIndex(len(base), len(base) + len(extra), name="position")
    added = depth.read_depth(extra, {"exact_plan_sha256": report["sealed_plan_sha256"]}, False, cache=DEPTH_RECEIPTS)

    def match(rows, archive):
        windows = pd.DataFrame(archive["windows"], columns=["position", *depth.MARKS]).set_index("position")
        return rows.join(windows, how="inner", validate="one_to_one")

    covered, extra_covered = match(base, original), match(extra, added)
    prior = covered.loc[covered.scope.eq("prior")]
    enhanced = pd.concat([prior, extra_covered]).sort_values("timestamp")
    old_2025 = prior.loc[prior.signal_at.ge(START)]
    old_training = prior.loc[(prior.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(START)]
    held = covered.loc[~covered.scope.eq("prior") & covered.market_regime.isin(STATES)]
    if (enhanced.timestamp.shift(-1).lt(enhanced.complete_at).any()
            or not (enhanced.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(END).all()):
        raise ValueError("New depth evidence must retain the earlier independent funded clocks")
    cases = {}
    for label, fit, earlier in (("original_prior", prior, old_2025),
                                ("with_new_2025_clocks", enhanced, pd.concat([old_2025, extra_covered]))):
        rated, _ = depth.forecast(fit, held)
        early, _ = depth.forecast(old_training, earlier)
        rules = depth.choose_rules(early)
        evidence = {scope: depth.evaluate(rows, {name: scores.loc[rows.index] for name, scores in rated.items()}, rules)
                    for scope, rows in held.groupby("scope")}
        cases[label] = {"prior_positions": len(fit), "past_rule_decisions": {state: rules[state] for state in STATES},
                        "held_2026": evidence}
    windows = extra_covered[["contract", "signal_at", *depth.MARKS]].assign(signal_at=extra_covered.signal_at.map(pd.Timestamp.isoformat))
    return {"sealed_added_positions": len(extra), "covered_added_positions": len(windows),
            "extra_windows": windows.to_dict("records"), "archival_feature_revision": added["revision"],
            "extra_archive_sha256": added["day_sha256"], "unavailable_days": added["unavailable_days"],
            "available_held_2026": {scope: rows.market_regime.value_counts().to_dict() for scope, rows in held.groupby("scope")},
            "cases": cases}


def settle(report):
    seal = report["sealed_orders"]
    if not seal or STUDY.proof_hash(seal) != report["sealed_plan_sha256"]:
        raise ValueError("Retry requires the same pre-pricing candidate seal")
    plan = STUDY.CALIBRATION.history.intervals(pd.DataFrame(seal)).assign(net_pct=np.nan)
    funded, coverage = STUDY.settlement.settle(plan, pd.Timestamp(report["observed_at_kst"]), RECEIPTS)
    records = STUDY.settlement.records(funded, [*STUDY.FIELDS, *STUDY.settlement.CASHFLOW_FIELDS])
    frozen = [{key: row[key] for key in STUDY.FIELDS} for row in records]
    if STUDY.proof_hash(frozen) != report["sealed_plan_sha256"]:
        raise ValueError("The settlement must retain the sealed contract, direction, clocks and probability")
    complete = funded[["long_net_pct", "short_net_pct", "net_pct"]].notna().all(axis=None)
    trial = {state: STUDY.summarize(funded.loc[funded.market_regime.eq(state)]) for state in STATES}
    result = {**report, "status": "settled" if complete else "incomplete_pricing", "funding_coverage": coverage,
              "results": trial, "settled_orders": records}
    write_json(OUT, result)
    print("Exact funded", coverage["exact_funding"], "of", len(plan), "extreme positions", flush=True)
    if complete:
        result["earlier_cut_transfer"] = test_earlier_cuts(funded, report)
        write_json(OUT, result)
        result["depth_transfer"] = test_depth_extension(funded, report)
        write_json(OUT, result)


if __name__ == "__main__":
    settle(json.loads(OUT.read_bytes()) if OUT.is_file() else prepare())
