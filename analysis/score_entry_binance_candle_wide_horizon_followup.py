"""Replay frozen wide models on additional non-overlapping Binance four-hour contracts."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_fresh_holds as fresh
import score_entry_binance_candle_cross_section_long_coverage as coverage
import score_entry_binance_candle_extreme_candidate_depth as extremes
import score_entry_binance_candle_pool_down_short_followup as quarterly
import score_entry_binance_candle_wide_horizon_replay as wide
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


OUT = wide.OUT.with_stem("score_entry_binance_candle_wide_horizon_followup")
CACHE = OUT.parent / ".cache/binance_wide_horizon_followup_receipts.json"
REF, STUDY, CROSS = quarterly.REF, quarterly.STUDY, quarterly.CROSS
DEPTH, PAID = CROSS.depth, quarterly.transfer.PAID
PICK, REPLAY = quarterly.PICK, wide.METRICS
REGISTERED = "registered"
TERMS = ("revision", "expanded_revision", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")
FIELDS = [*REF.CLOCK, "cohort", "contract", "ticker", "verdict", "probability", "price_up_probability", "price_down_probability",
          "signed_strength", "expected_net_proxy", "passes_loss_gate"]


def inputs():
    paths = (wide.OUT, wide.replay.archive.PARENT.OUT, fresh.OUT, quarterly.OUT, coverage.OUT, extremes.OUT)
    raw = {path.name: path.read_bytes() for path in paths}
    before, original, fresh_book, quarter_book, long_book, extreme_book = (json.loads(raw[path.name]) for path in paths)
    terms = {name: before[name] for name in TERMS}
    for report in (before, original, fresh_book, quarter_book, long_book, extreme_book):
        if (any(report[key] != value for key, value in terms.items())
                or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]):
            raise ValueError("Source forecasts must have matching costs and intact nominations")
    carried = [*fresh_book["new_exact_receipts"], *quarter_book["new_exact_receipts"],
               *long_book["held_exact_receipts"], *extreme_book["new_exact_receipts"]]
    sources = {path.name: sha256(raw[path.name]).hexdigest() for path in paths}
    return before, original, fresh_book, quarter_book, carried, terms, sources


def reserve(original, first, second):
    old = REF.PARSE(pd.DataFrame(original["plan"][REGISTERED]))
    occupied = old[REF.WINDOW].drop_duplicates()
    first_rows = REF.PARSE(pd.DataFrame(first["plan"]["forecasts"]))
    first_rows = PICK.without_overlap(first_rows, occupied)
    again = pd.concat([occupied, first_rows[REF.WINDOW]], ignore_index=True).drop_duplicates()
    second_rows = PICK.without_overlap(REF.PARSE(pd.DataFrame(second["plan"][REGISTERED])), again)
    offered = pd.concat([first_rows.assign(cohort="reserved_market_calendar"),
                         second_rows.assign(cohort="additional_q4_down_calendar")], ignore_index=True)
    ranked = offered.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
    leaders = ranked.drop_duplicates("signal_at").reset_index(drop=True)
    down_long = ranked.loc[ranked.verdict.eq("LONG") & ranked.market_regime.isin(("down", "crash"))]
    probe = down_long.drop_duplicates("signal_at").reset_index(drop=True)
    if (leaders.empty or leaders.timestamp.shift(-1).lt(leaders.complete_at).any()
            or len(PICK.without_overlap(leaders, occupied)) != len(leaders)
            or not leaders.timestamp.eq(leaders.signal_at + STUDY.ROTATION.ENTRY).all()
            or not leaders.complete_at.eq(leaders.timestamp + STUDY.ROTATION.HOLD).all()):
        raise ValueError("The follow-up requires disjoint four-hour holds outside the original wide replay")
    return old, {"registered_leader": leaders, "down_and_crash_long_nominee": probe}


def rerate(before, original, anchors):
    # Rebuild the same earlier model once, then verify all archived forecasts before using it on new contracts.
    earlier, _, _ = wide.build_panel(wide.replay.HISTORY)
    fit = before["wide_fit"]
    if len(earlier) != fit["rows"] or earlier.clock.nunique() != fit["clocks"] or earlier.ticker.nunique() != fit["tickers"]:
        raise ValueError("The earlier training panel no longer matches the original fit")
    union = pd.concat([original.assign(group="original"), *(rows.assign(group=name) for name, rows in anchors.items())], ignore_index=True)
    union, _ = wide.replay.attach(union.assign(long_net_pct=np.nan, short_net_pct=np.nan, price_sign=np.nan))
    calibration = before["exact_calibration"]["parameters"]
    with threadpool_limits(limits=2):
        fitted = wide.fit_panel(earlier)
        forecasts = wide.comparisons(union, wide.predict_offers(union, fitted), calibration)
    plan = {}
    for mode, scores in forecasts.items():
        previous = pd.DataFrame(before["plan"][mode])
        previous["signal_at"] = pd.to_datetime(previous.signal_at, format="ISO8601")
        reproduced = scores.loc[scores.group.eq("original")].reset_index(drop=True)
        derived = ["price_up_probability", "price_down_probability", "signed_strength", "probability", "expected_net_proxy"]
        if (not previous[[*REF.KEYS, "verdict", "passes_loss_gate"]].equals(reproduced[[*REF.KEYS, "verdict", "passes_loss_gate"]])
                or not np.allclose(previous[derived], reproduced[derived], rtol=0., atol=1.e-9)):
            raise ValueError(f"The rebuilt model differs from the fixed wide forecast: {mode}")
        plan[mode] = scores
    books = {}
    for name, rows in anchors.items():
        rated = {mode: scores.loc[scores.group.eq(name)] for mode, scores in plan.items()}
        scored_keys = pd.MultiIndex.from_frame(rated[wide.ARMS[0]][REF.KEYS])
        control = rows.loc[pd.MultiIndex.from_frame(rows[REF.KEYS]).isin(scored_keys)]
        books[name] = {REGISTERED: CROSS.RECORD(control.assign(signed_strength=control.price_up_probability - control.price_down_probability,
                                                             expected_net_proxy=np.nan, passes_loss_gate=True), FIELDS),
                       **{mode: CROSS.RECORD(scores, FIELDS) for mode, scores in rated.items()}}
    return books


def report_scope(base, books, *, require_long=False):
    settled_base = base.loc[base.net_pct.notna()]
    if require_long:
        settled_base = settled_base.loc[settled_base.verdict.eq("LONG")]
    results = {}
    for name, rows in books.items():
        offered = rows.loc[rows.verdict.eq("LONG")] if require_long else rows
        eligible = REPLAY.entries(offered.loc[offered.passes_loss_gate])
        settled = eligible.loc[eligible.net_pct.notna()]
        scores = offered.loc[offered.net_pct.notna()]
        matched = REPLAY.robust_comparison(*REPLAY.matched_entries(settled_base, settled, strata=REPLAY.GROUPS))
        fresh_profile = fresh.profiles(eligible)
        results[name] = {"scored": len(offered), "exact": len(scores), "price_hits": int(scores.direction_hit.sum()),
                         "higher_price_probability_matches_side": int(offered.verdict.eq(np.where(offered.price_up_probability.ge(offered.price_down_probability), "LONG", "SHORT")).sum()),
                         "highest_score": float(offered.probability.max()) if len(offered) else None,
                         "below_55_diagnostic": observed_target(scores.loc[scores.probability.lt(TARGET), "net_pct"]),
                         "at_55": fresh_profile, "matched_at_55": matched}
    return results


def summarize(source, paid):
    base = paid[REGISTERED]
    groups = {"all": base.index}
    for key in ("cohort", "market_regime"):
        groups.update({label: rows.index for label, rows in base.groupby(key)})
    return {name: report_scope(base.loc[index], {mode: rows.loc[index] for mode, rows in paid.items()},
                               require_long=(source == "down_and_crash_long_nominee")) for name, index in groups.items()}


def main():
    before, original, first, second, receipts, terms, sources = inputs()
    raw, anchors = reserve(original, first, second)
    if OUT.exists():
        report = json.loads(OUT.read_bytes())
        if report["sources"] != sources or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]:
            raise ValueError("A pricing retry must preserve the original study calendar and predictions")
    else:
        forecasts = rerate(before, raw, anchors)
        calendar = {name: CROSS.RECORD(rows, [*REF.CLOCK, "cohort", "contract", "ticker"]) for name, rows in anchors.items()}
        plan = {"calendar": calendar, "forecasts": forecasts}
        report = {**terms, "sources": sources, "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
                  "observed_at_kst": kst_now().isoformat(), "status": "sealed_before_pricing",
                  "reproduced_original_wide_clocks": len(raw), "original_wide_plan_sha256": before["seal_sha256"]}
        write_json(OUT, report)
    carried = DEPTH.leaders.receipt_rows([*receipts, *report.get("new_exact_receipts", [])])
    duplicate_checks = carried.groupby(REF.KEYS)[PAID].agg(["min", "max"])
    if (duplicate_checks.xs("max", level=1, axis=1) - duplicate_checks.xs("min", level=1, axis=1)).abs().gt(1.e-8).any(axis=None):
        raise ValueError("Conflicting archived settlements on a follow-up contract")
    prior = CROSS.RECORD(carried.drop_duplicates(REF.KEYS), [*REF.KEYS, *PAID])
    books = {key: {mode: REF.PARSE(pd.DataFrame(rows, columns=FIELDS)) for mode, rows in section.items()}
             for key, section in report["plan"]["forecasts"].items()}
    all_offers = {f"{name}/{mode}": rows for name, book in books.items() for mode, rows in book.items()}
    quotes, price_coverage, new = DEPTH.price_plans({**report, "observed_at_kst": kst_now().isoformat()}, all_offers,
                                                   prior, all_choices=True, cache=CACHE)
    outcomes = {}
    for name, book in books.items():
        paid = {}
        for mode, offers in book.items():
            rows = offers.merge(quotes[[*REF.KEYS, *PAID]], on=REF.KEYS, how="left", validate="one_to_one")
            long = rows.verdict.eq("LONG")
            paid[mode] = rows.assign(net_pct=rows.long_net_pct.where(long, rows.short_net_pct),
                                     direction_hit=rows.price_sign.eq(np.where(long, 1., -1.)))
        outcomes[name] = summarize(name, paid)
        for mode, result in outcomes[name]["all"].items():
            stat = result["at_55"]["paid"]
            print(name, mode, result["scored"], "offers;", result["price_hits"], "direction hits;",
                  stat["wins"], "/", stat["n"], "funded wins;", round(stat["sum_net_pct"], 3), flush=True)
    write_json(OUT, {**report, "status": "historical_validation", "priced_at_kst": kst_now().isoformat(),
        "funding_coverage": price_coverage, "new_exact_receipts": [*report.get("new_exact_receipts", []), *new],
        "evidence": outcomes, "evidence_sha256": STUDY.proof_hash(outcomes)})


if __name__ == "__main__":
    main()
