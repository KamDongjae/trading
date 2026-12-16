"""Replay the same funded price score with one, two, four and eight candidates per side."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_two_leader_replay as leaders
from score_entry_net_policy_audit import STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


REF, RAW, STUDY = leaders.REF, leaders.RAW, leaders.STUDY
OUT = REF.OUT.with_stem("score_entry_binance_candle_candidate_depth_price_replay")
RECEIPTS = OUT.parent / ".cache/binance_candidate_depth_price_receipts.json"
LONG_RECEIPTS = OUT.parent / ".cache/binance_candidate_depth_long_receipts.json"
DEPTHS = (1, 2, 4, 8)
RANKS = ("long_rank", "short_rank")
FIELDS = [*REF.CLOCK, "cohort", "ticker", "contract", "verdict", "probability",
          "price_up_probability", "price_down_probability", "price_flat_probability", "native", *RANKS]
PAID = leaders.PAID
RECORD = STUDY.settlement.records


def rank_candidates(rated):
    ranked = []
    for role, head in REF.paper.universe.SIDE_HEADS.items():
        order = rated.sort_values(["signal_at", head, "contract"], ascending=[True, False, True])
        rank = order.groupby("signal_at", sort=False).cumcount() + 1
        column = f"{role.lower()}_rank"
        ranked.append(order.assign(**{column: rank}).loc[rank.le(max(DEPTHS)), [*REF.KEYS, column]])
    both = ranked[0].merge(ranked[1], how="outer", on=REF.KEYS, validate="one_to_one")
    return (rated.merge(both, on=REF.KEYS, validate="one_to_one")
            .assign(long_leader=lambda rows: rows.long_rank.eq(1), short_leader=lambda rows: rows.short_rank.eq(1)))


def prepare(clocks, expanded, baseline, registered):
    assembled = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK], since=REF.START,
                                           supplemental=lambda bars: REF.closed_inputs.measurements(bars)[["atr_pct"]])
    submitted = expanded["model"].predict_proba(assembled[expanded["metadata"]["features"]])
    rated = assembled.assign(p_calibrated_long=submitted[:, 1], p_calibrated_short=submitted[:, 2],
                             long_net_pct=np.nan, short_net_pct=np.nan)
    qualified = rank_candidates(rated.drop(columns="cohort").merge(clocks[["signal_at", "cohort"]], on="signal_at", validate="many_to_one"))
    anchors = RAW.lag.RETURNS.forecast_return(qualified, np.asarray(baseline["coefficients"]), baseline["mode"])
    original = RAW.lag.nominate(anchors.loc[anchors.long_leader | anchors.short_leader])
    scored = RAW.forecast(registered["model"], anchors, leaders.HOURLY.CONTROL)
    selected = {"registered": RAW.forecast(registered["model"], original, leaders.HOURLY.CONTROL)}
    for depth in DEPTHS:
        eligible = scored.loc[scored.long_rank.le(depth) | scored.short_rank.le(depth)]
        selected[f"top_{depth}_per_side"] = RAW.FOUR.top(eligible, ["probability"])
    return {"candidate_scores": RECORD(scored.sort_values(REF.KEYS), FIELDS),
            "choices": {name: RECORD(rows.sort_values("signal_at"), FIELDS) for name, rows in selected.items()}}


def verify_plan(plan, original):
    universe = REF.PARSE(pd.DataFrame(plan["candidate_scores"]))
    if universe.duplicated(REF.KEYS).any() or not universe.groupby("signal_at")[list(RANKS)].apply(lambda group: group.eq(1).sum()).eq(1).all(axis=None):
        raise ValueError("Each independent clock must retain the original top-ranked long and short contracts")
    symbols = {row["coin"]: symbol for symbol, row in json.loads(REF.CATALOG.read_bytes()).items()}
    if (not universe.ticker.map(symbols).eq(universe.contract).all()
            or not universe.verdict.eq(np.where(universe.price_up_probability.ge(universe.price_down_probability), "LONG", "SHORT")).all()
            or not universe.probability.between(0., 1.).all()):
        raise ValueError("Use USD-M contract identity and the direction of the closed price-strength forecast")
    choices = {name: REF.PARSE(pd.DataFrame(rows)).sort_values("signal_at").reset_index(drop=True)
               for name, rows in plan["choices"].items()}
    reference = original.sort_values("signal_at").reset_index(drop=True)
    known = choices["registered"]
    identity = [*REF.CLOCK, "cohort", "contract", "ticker", "verdict"]
    probabilities = ["probability", "price_up_probability", "price_down_probability", "price_flat_probability"]
    if not known[identity].equals(reference[identity]) or not np.allclose(known[probabilities], reference[probabilities], atol=1.e-9, rtol=0.):
        raise ValueError("Reproduce the independently sealed original contract and strictly pre-entry forecast")
    for rank in DEPTHS:
        eligible = universe.loc[universe.long_rank.le(rank) | universe.short_rank.le(rank)]
        best = RAW.FOUR.top(eligible, ["probability"])
        chosen = choices[f"top_{rank}_per_side"]
        if (not chosen[[*REF.CLOCK, "cohort"]].equals(reference[[*REF.CLOCK, "cohort"]])
                or RECORD(best, FIELDS) != RECORD(chosen, FIELDS)):
            raise ValueError("Each expanded choice must rank the sealed candidate menu at its unchanged clock")
    return choices, universe


def menu_coverage(universe):
    report = {}
    for cohort, available in universe.groupby("cohort", sort=True):
        states = report[cohort] = {}
        for state in ("all", *STATES):
            whole = available if state == "all" else available.loc[available.market_regime.eq(state)]
            states[state] = {}
            for depth in DEPTHS:
                valid = whole.loc[whole.long_rank.le(depth) | whole.short_rank.le(depth)]
                sides = states[state][str(depth)] = {}
                for side in ("LONG", "SHORT"):
                    group = valid.loc[valid.verdict.eq(side)]
                    sides[side] = {"contract_clocks": len(group), "clocks": group.signal_at.nunique(),
                                   "admissible_clocks_at_55": group.loc[group.probability.ge(TARGET), "signal_at"].nunique(),
                                   "highest_score": float(group.probability.max()) if len(group) else None}
    return report


def price_plans(report, quotes, previous_prices, *, all_choices=False, cache=RECEIPTS):
    sealed = pd.concat(quotes.values(), ignore_index=True)
    watched = sealed.signal_at if all_choices else sealed.loc[sealed.probability.ge(TARGET) | sealed.cohort.eq(REF.STRICT), "signal_at"]
    required = sealed.loc[sealed.signal_at.isin(watched)].drop_duplicates(REF.KEYS)
    existing = leaders.receipt_rows(previous_prices)
    if existing.duplicated(REF.KEYS).any():
        raise ValueError("Each carried four-hour contract and clock must have one exact receipt")
    covered = pd.MultiIndex.from_frame(required[REF.KEYS]).isin(pd.MultiIndex.from_frame(existing[REF.KEYS]))
    unpriced = required.loc[~covered].assign(original_side=lambda rows: rows.verdict, net_pct=np.nan)
    print("Pricing sealed depth selections", len(required), "distinct contracts, including", len(unpriced), "new receipts", flush=True)
    checked, coverage = STUDY.settlement.settle(unpriced, pd.Timestamp(report["observed_at_kst"]), cache)
    known = checked.loc[checked.long_net_pct.notna() & checked.short_net_pct.notna()]
    exact = RAW.price_targets(RAW.lag.RETURNS.paid_labels(known, report["fee_per_side"], report["slippage_per_side"]))
    return pd.concat([existing, exact[PAID]], ignore_index=True), {"required_contract_clocks": len(required), "new_exact": len(exact),
            "reused_exact": int(covered.sum()), "missing_exact": len(unpriced) - len(exact), **coverage}, RECORD(exact, PAID)


def compare_depth(choices, receipts):
    paid = {name: rows.merge(receipts, on=REF.KEYS, how="left", validate="one_to_one") for name, rows in choices.items()}
    calendars = {}
    for cohort, fixed in paid["registered"].groupby("cohort", sort=True):
        states = calendars[cohort] = {}
        for state in ("all", *STATES):
            control = fixed if state == "all" else fixed.loc[fixed.market_regime.eq(state)]
            prior = paid["top_1_per_side"].loc[paid["top_1_per_side"].signal_at.isin(control.signal_at)]
            scopes = states[state] = {}
            for depth in DEPTHS:
                challenger = paid[f"top_{depth}_per_side"]
                current = challenger.loc[challenger.signal_at.isin(control.signal_at)]
                scopes[str(depth)] = {"vs_registered": leaders.compare(control, current, TARGET),
                                      "vs_two_original_leaders": leaders.compare(prior, current, TARGET)}
        print(cohort, {rank: (result["vs_registered"]["funded"]["wins"], result["vs_registered"]["funded"]["n"],
                              result["vs_registered"]["funded"]["sum_net_pct"], result["vs_registered"]["admitted_by_side"])
                       for rank, result in states["all"].items()}, flush=True)
    return calendars


def audit_long_scores(report, universe, previous_prices):
    existing = report.get("long_score_audit", {})
    selected = RAW.FOUR.top(universe.loc[universe.verdict.eq("LONG")], ["probability"])
    plan = RECORD(selected.sort_values("signal_at"), FIELDS)
    digest = STUDY.proof_hash(plan)
    if existing and existing["seal_sha256"] != digest:
        raise ValueError("Keep the preselected long contract on every available clock")
    if existing.get("status") == "settled":
        return report
    planned = {"status": "sealed_before_pricing", "plan": plan, "seal_sha256": digest,
               "scope": "For each clock with a long forecast, settle the highest-scored long and the opposite side on its same contract. "
                        "All previously sealed scores enter this diagnostic and floors are not selected from realized results."}
    write_json(OUT, {**report, "long_score_audit": planned})
    paid, coverage, exact = price_plans(report, {"long_forecast": selected}, previous_prices, all_choices=True, cache=LONG_RECEIPTS)
    settled = selected.merge(paid, on=REF.KEYS, how="left", validate="one_to_one")
    results = {}
    for cohort, rows in settled.groupby("cohort", sort=True):
        states = results[cohort] = {}
        for state in ("all", *STATES):
            scope = rows if state == "all" else rows.loc[rows.market_regime.eq(state)]
            states[state] = {}
            for cutoff in (0., .50, .52, TARGET):
                sample = scope.loc[scope.probability.ge(cutoff)]
                fully_priced = sample.loc[sample.price_sign.notna()]
                states[state][f"{cutoff:.2f}"] = {"offered": len(sample), "long_funded": observed_target(fully_priced.long_net_pct),
                    "same_contract_short_funded": observed_target(fully_priced.short_net_pct),
                    "long_price_direction_hits": int(fully_priced.price_sign.gt(0.).sum()),
                    "nonflat_quotes": int(fully_priced.price_sign.ne(0.).sum())}
    return {**report, "long_score_audit": {**planned, "status": "settled" if not coverage["missing_exact"] else "incomplete_pricing",
                                          "funding_coverage": coverage, "new_exact_receipts": exact, "by_calendar": results}}


def main():
    expanded, baseline, registered = REF.registered_models()
    base_bytes, pair_bytes = REF.OUT.read_bytes(), leaders.OUT.read_bytes()
    book, pair = json.loads(base_bytes), json.loads(pair_bytes)
    sources = {"reference_quotes_sha256": sha256(base_bytes).hexdigest(), "two_leader_replay_sha256": sha256(pair_bytes).hexdigest()}
    if (book["status"] != "settled" or pair["status"] != "settled" or pair["sources"]["reference_quotes_sha256"] != sources["reference_quotes_sha256"]
            or any(book[key] != pair[key] for key in ("revision", "expanded_revision", *REF.COST))):
        raise ValueError("Use the frozen independent calendar and the exact two-leader quotes at the same execution costs")
    clocks, original = REF.verified_plan(book, registered, baseline)
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
    else:
        plan = prepare(clocks, expanded, baseline, registered)
        report = {**{key: book[key] for key in ("revision", "expanded_revision", *REF.COST)}, "status": "sealed_before_pricing",
                  "observed_at_kst": kst_now().isoformat(), "sources": sources, "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
                  "original_calendar_sha256": book["seal_sha256"], "depths_per_side": DEPTHS,
                  "scope": "Use the original price-direction model on progressively wider ranked menus. Keep the time, cost, "
                           "portfolio limit and score floor fixed. Wider ranks are a diagnostic outside the original nominee calibration."}
        write_json(OUT, report)
    if report["sources"] != sources or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]:
        raise ValueError("Score and candidate identity must be sealed before retrieving new prices")
    fixed, universe = verify_plan(report["plan"], original)
    menus = menu_coverage(universe)
    previous_prices = [*book["new_exact_receipts"], *pair["new_exact_receipts"]]
    if report["status"] != "settled":
        receipts, coverage, exact = price_plans(report, fixed, previous_prices)
        results = compare_depth(fixed, receipts)
        report = {**report, "status": "settled" if not coverage["missing_exact"] else "incomplete_pricing",
                  "funding_coverage": coverage, "new_exact_receipts": exact, "by_calendar": results}
    report = {**report, "candidate_menu_by_calendar": menus}
    if report["status"] == "settled":
        report = audit_long_scores(report, universe, [*previous_prices, *report["new_exact_receipts"]])
    write_json(OUT, report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
