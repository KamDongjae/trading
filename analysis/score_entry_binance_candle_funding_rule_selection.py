"""Choose among audited Binance entry rules using only settled prior evidence."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_funding_direct_outcomes as direct
import score_entry_binance_candle_funding_overlap as overlap
from score_entry_binance_candle_paper_audit import REGIMES
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


PLAN = direct.PLAN
RANK = overlap.rank
BASE = "original_weekly"
LOOKBACK = pd.DateOffset(months=12)
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_rule_selection.json")
CONTEXTS = tuple(product(REGIMES, PLAN.TWO.SIDES))


def published_families(scores, preceding, reference, weekly, controls, direct_report):
    families = {key: [] for key in (BASE, "original_fixed_wick", "original_monthly", "wider_weekly",
                                   "wider_direct_anchored", "wider_direct_anchored_by_regime")}
    for year, rows in scores.groupby(scores.signal_at.dt.year, sort=True):
        key = str(year)
        original = rows.loc[rows[overlap.ORIGINAL]]
        current = direct.context.reference_parity(original, preceding[year], year)
        raw = RANK.best(direct.prospective_actions(rows, "existing"), "probability")
        raw_above = raw.loc[raw.probability.ge(TARGET)]
        original_above = raw_above.loc[raw_above[overlap.ORIGINAL]]
        columns = ["ticker", "verdict", "probability", "net_pct"]
        pd.testing.assert_frame_equal(original_above[columns], current[columns], rtol=0., atol=1e-12)
        wick = reference[key]["frozen_wick"]
        incumbent = direct.downside.weekly_choices(original_above, weekly[key])
        monthly, _ = PLAN.pooled.pooled_monthly(preceding[year], original_above)
        offered = {BASE: incumbent, "original_fixed_wick": PLAN.ranges.apply(original_above, wick),
                   "original_monthly": monthly, "wider_weekly": RANK.weekly_eligible(preceding[year], raw_above)}
        published = controls[key]["mixed"]
        expected = {BASE: weekly[key]["policies"]["week_monday"]["one_position"],
                    "original_fixed_wick": published["fixed_55_and_wick"]["original"]["one_position"],
                    "original_monthly": published["monthly_regime_evidence"]["original"]["one_position"],
                    "wider_weekly": published["weekly_regime_evidence"]["expanded"]["one_position"]}
        for mode in ("direct_anchored", "direct_anchored_by_regime"):
            actions = RANK.best(direct.prospective_actions(rows, mode), "probability")
            offered[f"wider_{mode}"] = PLAN.ranges.apply(actions, wick)
            expected[f"wider_{mode}"] = direct_report[key][mode]["both_sides_55_and_wick"]["portfolio"]
        for name, offers in offered.items():
            if offers.probability.lt(TARGET).any() or not offers.index.is_unique:
                raise ValueError(f"{year} {name}: expected one qualified action per candidate clock")
            if observed_target(RANK.BOOK(offers).net_pct) != expected[name]:
                raise ValueError(f"{year} {name}: archived family no longer matches its published result")
            families[name].append(offers)
    return {name: pd.concat(parts) for name, parts in families.items()}


def evidence(incumbent, challenger):
    before = RANK.BOOK(incumbent)
    after = RANK.BOOK(challenger)
    summary = observed_target(after.net_pct)
    delta = float(after.net_pct.sum() - before.net_pct.sum())
    months = sorted(set(incumbent.block_start.unique()) | set(challenger.block_start.unique()))
    omissions = {}
    if len(after) >= MIN_CALIBRATION and after.block_start.nunique() >= 3 and target_hit(after.net_pct) and delta > 0.:
        for month in months:
            kept = RANK.BOOK(challenger.loc[challenger.block_start.ne(month)]).net_pct
            control = RANK.BOOK(incumbent.loc[incumbent.block_start.ne(month)]).net_pct
            omissions[month.isoformat()] = {"net_delta_pct": float(kept.sum() - control.sum()), "passes_55_and_profit": target_hit(kept)}
    qualified = bool(omissions and all(item["passes_55_and_profit"] and item["net_delta_pct"] > 0. for item in omissions.values()))
    return {"settled_trades": summary, "incumbent_trades": len(before), "net_delta_pct": delta,
            "omit_month": omissions, "qualified": qualified}


def walk_forward(families, calendar):
    selections, receipts = [], []
    periods = calendar.signal_at.dt.to_period("W-SUN").dt.start_time
    for boundary, times in calendar.groupby(periods, sort=True):
        end = boundary + pd.Timedelta(days=7)
        prior = {name: rows.loc[rows.complete_at.lt(boundary) & rows.signal_at.ge(boundary - LOOKBACK)]
                 for name, rows in families.items()}
        offered = {name: rows.loc[rows.signal_at.ge(boundary) & rows.signal_at.lt(end)] for name, rows in families.items()}
        latest = max((rows.complete_at.max() for rows in prior.values() if not rows.empty), default=pd.NaT)
        decisions = {}
        for state, side in CONTEXTS:
            history = {name: rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side)] for name, rows in prior.items()}
            measures = {name: evidence(history[BASE], rows) for name, rows in history.items() if name != BASE}
            approved = [name for name, item in measures.items() if item["qualified"]]
            chosen = max(approved, key=lambda name: (min(item["net_delta_pct"] for item in measures[name]["omit_month"].values()),
                                                      measures[name]["settled_trades"]["n"], name), default=BASE)
            options = offered[chosen]
            filtered = options.loc[options.market_regime.eq(state) & options.verdict.eq(side)]
            selections.append(filtered.assign(rule_family=chosen))
            decisions[f"{state}/{side}"] = {"chosen": chosen, "offered": len(filtered), "alternatives": measures}
        receipts.append({"boundary_kst": boundary.isoformat(), "covered_clocks": len(times),
                         "latest_prior_settlement_kst": latest.isoformat() if pd.notna(latest) else None, "decisions": decisions})
    offers = pd.concat(selections, ignore_index=True)
    return RANK.best(offers, "probability"), receipts


def annual_outcome(selected, reference, calendar):
    results = {}
    for year in sorted(calendar.signal_at.dt.year.unique()):
        before = reference.loc[reference.signal_at.dt.year.eq(year)]
        after = selected.loc[selected.signal_at.dt.year.eq(year)]
        baseline, challenger = RANK.BOOK(before), RANK.BOOK(after)
        proof = evidence(before, after)
        common = baseline.index.intersection(challenger.index)
        changed = (baseline.loc[common, "ticker"].ne(challenger.loc[common, "ticker"])
                   | baseline.loc[common, "verdict"].ne(challenger.loc[common, "verdict"]))
        results[str(year)] = {"incumbent": PLAN.pair.policy_summary(before), "selected": PLAN.pair.policy_summary(after),
                              "relative_validation": proof,
                              "new_clocks": len(challenger.index.difference(baseline.index)),
                              "displaced_clocks": len(baseline.index.difference(challenger.index)),
                              "changed_instrument_or_side": int(changed.sum()),
                              "booked_by_family": challenger.rule_family.value_counts().to_dict()}
        print(year, len(baseline), len(challenger), "net delta", round(proof["net_delta_pct"], 2),
              "used families", results[str(year)]["booked_by_family"], flush=True)
    return results


def main(proposals, baseline, expanded):
    print("Rebuilding the point-in-time funding forecasts", flush=True)
    hashes, reference, scores, fits = direct.score_archive(proposals, expanded)
    original = joblib.load(baseline)
    weekly = json.loads(direct.timing.OUTPUT.read_bytes())
    controls = json.loads(overlap.OUTPUT.read_bytes())
    published = json.loads(direct.OUTPUT.read_bytes())
    if (original["source_sha256"] != hashes["funding_sha256"] or weekly["reference_sha256"] != hashes["funding_sha256"]
            or published["references"] != hashes or published["fit_receipts"] != fits):
        raise ValueError("Each calibrated forecast and benchmark must match the immutable funding evidence")
    families = published_families(scores, original["forecasts"], reference, weekly["results"], controls["results"], published["results"])
    calendar = scores[["signal_at", "market_regime"]].drop_duplicates()
    print("Verified", len(families), "published rule families on", len(calendar), "clocks", flush=True)
    selected, receipts = walk_forward(families, calendar)
    if selected.probability.lt(TARGET).any():
        raise ValueError("Rule selection cannot bypass the 55% admission floor")
    write_json(OUTPUT, {"references": {**hashes, "weekly_sha256": sha256(direct.timing.OUTPUT.read_bytes()).hexdigest()},
                        "source_clocks": len(calendar), "family_candidates": {name: len(rows) for name, rows in families.items()},
                        "win_floor": TARGET, "lookback_months": LOOKBACK.kwds["months"], "min_calibration": MIN_CALIBRATION,
                        "entry_delay_minutes": PLAN.TWO.cohort.PRIMARY_DELAY, "hold_minutes": PLAN.TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": PLAN.funding.ARCHIVE.FEE, "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "weekly_decisions": receipts, "annual": annual_outcome(selected, families[BASE], calendar),
                        "protocol": ("Reconstruct six published entry policies on their sealed candidate calendars and verify their "
                                     "yearly single-position controls. Each Monday choose a rule separately by regime and side, "
                                     "using four-hour positions settled before the boundary within the preceding twelve months. "
                                     "Require 55% wins, positive net, at least the existing minimum trade count across three months, "
                                     "and positive advantage against the incumbent after omitting each month and rebooking. Use the "
                                     "incumbent if no challenger qualifies. Rebook the selected policies together with one open position.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    options = parser.parse_args()
    main(options.proposal_cache, options.baseline_cache, options.expanded_cache)
