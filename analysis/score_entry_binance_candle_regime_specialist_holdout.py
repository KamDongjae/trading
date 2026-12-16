"""Replay the registered Binance regime specialist outside its earlier test clocks."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_paper as paper
import score_entry_binance_candle_cross_section_regime_nomination as nomination
import score_entry_binance_candle_funded_holdout_inventory as inventory
from score_entry_net_policy_audit import STATES, TARGET, kst_now
from simulation_review import write_json


BASE, cross, REF, STUDY, regime = nomination.BASE, nomination.cross, nomination.REF, nomination.STUDY, nomination.regime
OUT = cross.OUT.with_stem("score_entry_binance_candle_regime_specialist_holdout")
CACHE = OUT.parent / ".cache/binance_regime_specialist_holdout_receipts.json"
PRIOR = {"raw_price_calendar": REF.OUT, "extreme_market_calendar": nomination.extremes.OUT,
         "cross_section_original": cross.OUT, "specialist_study": regime.OUT,
         "whole_universe_nomination": nomination.OUT, "lower_score_calendar": nomination.receipts.OUT}
SEPARATE = "outside_cross_section_tests"
FIELDS = [*cross.FIELDS, "funded_score", "incumbent_verdict"]
RAW_CUTS = tuple(cut for cut in cross.FLOORS if cut >= TARGET)


def sources():
    parent, specialist = nomination.paper_inputs()
    archived = {name: path.read_bytes() for name, path in PRIOR.items()}
    evidence = {"parent_revision": parent["metadata"]["revision"], "specialist_revision": specialist["metadata"]["revision"],
                "history_sha256": {name: sha256(content).hexdigest() for name, content in archived.items()}}
    return parent, specialist, evidence, {name: json.loads(content) for name, content in archived.items()}


def clocks_outside_tests(market, history, observed):
    tested = {pair for report in history.values() for pair in inventory.archived.action_windows(report, 2026)}
    calendars = [history["raw_price_calendar"]["plan"]["clocks"], history["extreme_market_calendar"]["clocks"]]
    tested.update((pd.Timestamp(row["timestamp"]), pd.Timestamp(row["complete_at"]))
                  for calendar in calendars for row in calendar if pd.Timestamp(row["timestamp"]).year == 2026)
    if paper.DB.is_file():
        with closing(sqlite3.connect(paper.DB.as_uri() + "?mode=ro", uri=True)) as db:
            tested.update((pd.Timestamp(start), pd.Timestamp(end)) for start, end in db.execute(
                "SELECT DISTINCT fill_at,complete_at FROM cross_section_clock"))
    model_used = inventory.PRIOR.EXCLUSION.merge_windows(pd.DataFrame(sorted(tested), columns=REF.WINDOW))
    known, _, ranges = inventory.occupied(observed)
    wholly_used = inventory.PRIOR.EXCLUSION.merge_windows(pd.concat([model_used, known, inventory.summary_ranges(ranges)], ignore_index=True))

    market_rows = market.market_state.loc[REF.START:].dropna().rename("market_regime").rename_axis("signal_at").reset_index()
    possible = market_rows.assign(timestamp=lambda rows: rows.signal_at + STUDY.ROTATION.ENTRY,
                                  block_start=lambda rows: rows.signal_at.dt.to_period("M").dt.start_time)
    possible["complete_at"] = possible.timestamp + STUDY.ROTATION.HOLD
    possible = possible.loc[possible.complete_at.add(STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]

    def reserve(blocked, name):
        outside = REF.TOP.balanced.without_overlap(possible, blocked)
        picked = STUDY.AUDIT.BOOK(outside.assign(probability=0., ticker=""))
        return picked[[*REF.CLOCK]].assign(cohort=name)

    strict = reserve(wholly_used, REF.STRICT)
    modeled = inventory.PRIOR.EXCLUSION.merge_windows(pd.concat([model_used, strict[REF.WINDOW]], ignore_index=True))
    narrower = reserve(modeled, SEPARATE)
    combined = pd.concat([strict, narrower], ignore_index=True).sort_values("timestamp")
    if (combined.signal_at.duplicated().any() or combined.timestamp.shift(-1).lt(combined.complete_at).any()
            or len(REF.TOP.balanced.without_overlap(combined, model_used)) != len(combined)):
        raise ValueError("A reserved test clock overlaps an earlier model test or another position")
    blocked = {"prior_model": cross.RECORD(model_used, REF.WINDOW), "all_recorded": cross.RECORD(wholly_used, REF.WINDOW)}
    return combined, blocked


def funded_score(model, rows):
    adjusted = BASE.apply_adjustments(model, rows, regime.registration.METHOD) if len(rows) else rows.assign(direction_probability=np.nan)
    return adjusted.probability.where(adjusted.direction_probability.ge(.5))


def score_calendar(rows, parent, specialist):
    halves = cross.offer(parent["raw_models"], rows)
    pooled = pd.concat(halves.values()).assign(incumbent_verdict=lambda current: current.verdict)
    direction = pooled.price_up_probability.where(pooled.verdict.eq("LONG"), pooled.price_down_probability)
    pooled = pooled.assign(original_direction=direction, original_hurdle=pooled.probability.div(direction))
    supported = pooled.loc[pooled.probability.ge(BASE.FLOOR)]
    pooled["funded_score"] = funded_score(parent["funded_adjustment"], supported)

    probabilities = regime.blend_predictions(supported, parent["raw_models"], specialist["specialists"])[regime.PAPER_ARM] if len(supported) else pd.DataFrame(index=supported.index, columns=regime.MODEL_FIELDS, dtype=float)
    predicted = probabilities.loc[probabilities.price_down_probability.gt(probabilities.price_up_probability)]
    shorts = supported.loc[predicted.index].assign(verdict="SHORT", price_up_probability=predicted.price_up_probability,
        price_down_probability=predicted.price_down_probability, original_direction=predicted.price_down_probability,
        original_hurdle=predicted.short_hurdle, probability=predicted.price_down_probability * predicted.short_hurdle)
    shorts["funded_score"] = funded_score(specialist["adjustment"], shorts)
    shorts = shorts.sort_values(["signal_at", "funded_score", "probability", "contract"], ascending=[True, False, False, True]).drop_duplicates("signal_at")
    return pooled, shorts


def check_paper_choices(ranked, pooled, shorts, parent, specialist):
    eligible = set(shorts.loc[shorts.funded_score.ge(TARGET), "signal_at"])
    eligible.update(ranked.signal_at.drop_duplicates().iloc[::29])
    pooled_by_hour = dict(tuple(pooled.groupby("signal_at")))
    shorts_by_hour = dict(tuple(shorts.groupby("signal_at")))
    for signal, rows in ranked.loc[ranked.signal_at.isin(eligible)].groupby("signal_at"):
        original = paper.candidates(parent, rows)
        trial = regime.paper_shorts(specialist, parent, rows, original)
        for expected, groups in ((original, pooled_by_hour), (trial, shorts_by_hour)):
            match = groups.get(signal, ranked.iloc[:0])
            actual = {row.contract: row for row in match.itertuples()}
            if len(actual) != len(expected):
                raise ValueError(f"Paper selection changed at {signal}")
            for choice in expected:
                row = actual[choice["contract"]]
                numbers = ["probability", "price_up_probability", "price_down_probability", "funded_score"]
                planned = [np.nan if choice[key] is None else choice[key] for key in numbers]
                if (row.verdict != choice["verdict"] or row.incumbent_verdict != choice.get("incumbent_verdict", row.verdict)
                        or not np.allclose([getattr(row, key) for key in numbers], planned, equal_nan=True, atol=1.e-10, rtol=0.)):
                    raise ValueError(f"The batch forecast differs from the paper policy at {signal}")
    return len(eligible)


def prepare(parent, specialist, evidence, history):
    observed = pd.Timestamp(kst_now())
    market = STUDY.PAYOFF.funded.market_history(observed, start=REF.START)
    clocks, blocked = clocks_outside_tests(market, history, observed)
    print("Independent clocks by scope and regime:", clocks.groupby(["cohort", "market_regime"]).size().to_dict(), flush=True)
    if clocks.empty:
        raise ValueError("The archived market supplies no completed four-hour interval outside the named tests")
    inputs = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK], since=REF.START,
                                        supplemental=cross.measurements)
    ranked = cross.design(inputs, market).drop(columns="cohort").merge(clocks[["signal_at", "cohort"]], on="signal_at", validate="many_to_one")
    with threadpool_limits(limits=2):
        pooled, shorts = score_calendar(ranked, parent, specialist)
        paper_checks = check_paper_choices(ranked, pooled, shorts, parent, specialist)
    tape = {"clocks": cross.RECORD(clocks, [*REF.CLOCK, "cohort"]), "exclusions": blocked,
            "pooled": cross.RECORD(pooled, FIELDS), "specialist": cross.RECORD(shorts, FIELDS)}
    settings = {key: parent["metadata"][key] for key in ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes", "score_floor")}
    return {**settings, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": evidence,
            "plan": tape, "seal_sha256": STUDY.proof_hash(tape), "ranked_contract_windows": len(ranked), "paper_checks": paper_checks,
            "scope": "Use the deployed paper selection and 55-point cut without fitting. The strict tier excludes all named research activity. "
            "The larger tier excludes the named cross-section and raw-direction calendars but overlaps other historical research. "
            "Both tiers use strictly disjoint four-hour windows. These are historical observations, with no live orders."}


def price_candidates(pooled, trial, clocks):
    planned = {}
    groups = ["block_start", "market_regime", "verdict"]
    for cohort in clocks.cohort.unique():
        baseline = pooled.loc[pooled.cohort.eq(cohort)]
        control_shorts = baseline.loc[baseline.verdict.eq("SHORT")]
        shortlisted = trial.loc[trial.cohort.eq(cohort) & trial.funded_score.ge(TARGET)]
        counts = control_shorts.groupby(groups).size().rename("available")
        ranked = shortlisted.sort_values(["funded_score", "signal_at", "contract"], ascending=[False, True, True]).join(counts, on=groups)
        comparable = ranked.loc[ranked.groupby(groups).cumcount().lt(ranked.available)].drop(columns="available")
        matched = BASE.take_budget(control_shorts, comparable, "probability")
        same_time = control_shorts.loc[control_shorts.signal_at.isin(shortlisted.signal_at)]
        planned[cohort] = {"pooled_55": baseline.loc[baseline.funded_score.ge(TARGET)],
                           "pooled_raw_55": baseline.loc[baseline.probability.ge(RAW_CUTS[0])], "specialist_55": shortlisted,
                           "specialist_same_counts": comparable, "pooled_same_counts": matched, "pooled_same_clock": same_time}
    return planned


def comparison(choices, exact, state, clocks, offered):
    def scope(rows):
        return rows if state == "all" else rows.loc[rows.market_regime.eq(state)]

    selected = {name: nomination.settle_choices(scope(rows), exact) for name, rows in choices.items()}
    trial, revised, matched = (selected[name] for name in ("specialist_55", "specialist_same_counts", "pooled_same_counts"))
    fixed = selected["pooled_55"]
    absolute = {side: BASE.performance(fixed.loc[fixed.verdict.eq(side)]) for side in cross.SIDES}
    raw = selected["pooled_raw_55"]
    raw_benchmark = {side: {f"{cut:.3f}": BASE.history.evaluate(raw.loc[raw.verdict.eq(side)], side, cut) for cut in RAW_CUTS}
                     for side in cross.SIDES}
    proof = {"reserved_clocks": len(scope(clocks)), "specialist_offered": len(scope(offered)),
             "specialist_with_funded_score": int(scope(offered).funded_score.notna().sum()),
             "pooled_at_55": absolute, "pooled_raw_fixed_cuts": raw_benchmark, "specialist_short_at_55": BASE.performance(trial),
             "specialist_months": int(trial.block_start.nunique()), "pooled_same_raw_rank_counts": BASE.performance(matched),
             "matched_pooled_below_funded_55": int((matched.funded_score.isna() | matched.funded_score.lt(TARGET)).sum()),
             "specialist_same_counts": BASE.performance(revised), "same_count_unmatched": len(trial) - len(revised),
             "same_clock_vs_pooled_short": nomination.compare_same_clock(trial, selected["pooled_same_clock"])}
    if any(rows.net_pct.isna().any() for rows in selected.values()):
        return {**proof, "status": "incomplete_pricing", "passes": False}
    omitted = nomination.extremes.monthly.paired_month_omissions(revised, matched)
    paid = BASE.history.evaluate(trial.assign(probability=trial.funded_score), "SHORT", TARGET)
    joint = {"net_delta_pct_points": float(revised.net_pct.sum() - matched.net_pct.sum()),
             "losses_avoided": int(matched.net_pct.le(0.).sum() - revised.net_pct.le(0.).sum())}
    return {**proof, **joint, "status": "compared", "omit_each_month": omitted, "specialist_robustness": paid,
            "passes": bool(paid["passes"] and len(trial) == len(revised) and revised.direction_hit.sum() > matched.direction_hit.sum()
                and joint["net_delta_pct_points"] > 0. and joint["losses_avoided"] > 0
                and all(row["net_delta_pct_points"] > 0. and row["losses_avoided"] > 0 for row in omitted.values()))}


def main():
    parent, specialist, evidence, history = sources()
    saved = json.loads(OUT.read_bytes()) if OUT.is_file() else None
    if saved is None:
        saved = prepare(parent, specialist, evidence, history)
        write_json(OUT, saved)
    plan = saved["plan"]
    if saved["sources"] != evidence or STUDY.proof_hash(plan) != saved["seal_sha256"]:
        raise ValueError("Keep the earlier model revision, clock exclusions and candidate choices sealed before getting fills")
    pooled, trial = (REF.PARSE(pd.DataFrame(plan[method], columns=FIELDS)) for method in ("pooled", "specialist"))
    clocks = REF.PARSE(pd.DataFrame(plan["clocks"]))
    planned = price_candidates(pooled, trial, clocks)
    price_book = {f"{cohort}/{arm}": rows for cohort, arms in planned.items() for arm, rows in arms.items()}
    if any(not rows.empty for rows in price_book.values()):
        exact, coverage, new = cross.depth.price_plans(saved, price_book, saved.get("new_exact_receipts", []), all_choices=True, cache=CACHE)
    else:
        exact, coverage, new = cross.depth.leaders.receipt_rows([]), {"required_contract_clocks": 0, "missing_exact": 0}, []
    outcomes = {cohort: {state: comparison(arms, exact, state, clocks.loc[clocks.cohort.eq(cohort)], trial.loc[trial.cohort.eq(cohort)])
                         for state in ("all", *STATES)} for cohort, arms in planned.items()}
    status = "settled" if coverage["missing_exact"] == 0 else "incomplete_pricing"
    write_json(OUT, {**saved, "status": status, "funding_coverage": coverage, "by_calendar": outcomes,
                     "raw_benchmark_scope": "Apply the original fixed raw-score cuts to every pooled nominee. The matched portfolios used the "
                     "same forecast tape and saw some of these fills before this benchmark. No cutoff is selected from this replay.",
                     "new_exact_receipts": [*saved.get("new_exact_receipts", []), *new]})
    print(status, {cohort: {"specialist": record["all"]["specialist_short_at_55"], "passes": record["all"]["passes"]}
                   for cohort, record in outcomes.items()}, flush=True)


if __name__ == "__main__":
    main()
