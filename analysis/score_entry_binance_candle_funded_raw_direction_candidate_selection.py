"""Compare fixed and expanded priced nominees under the raw-price direction model."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_raw_price_direction as direction
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


LAG, FOUR, AUDIT, SCORE = direction.lag, direction.FOUR, direction.AUDIT, direction.SCORE
OUT = direction.OUT.with_stem("score_entry_binance_candle_funded_raw_direction_candidate_selection")
APPROACHES = ("rerank_original_fit", "rerank_two_candidate_fit")


def panel(nominations, earlier):
    anchor = direction.price_targets(LAG.nominate(nominations))
    old = FOUR.top(LAG.CAL.actions(anchor), ["probability"])
    prior = direction.price_targets(earlier)
    controlled_fit = direction.fit(LAG.nominate(prior))
    broader_fit = direction.fit(prior)
    variants = {"fixed_returns": old}
    for name, fitted, book in (("fixed_price_model", controlled_fit, anchor),
                               (APPROACHES[0], controlled_fit, nominations),
                               (APPROACHES[1], broader_fit, nominations)):
        priced = direction.forecast(fitted, direction.price_targets(book), "price_only")
        priced = priced.assign(net_pct=priced.long_net_pct.where(priced.verdict.eq("LONG"), priced.short_net_pct))
        variants[name] = FOUR.top(priced, ["probability"])
    return variants


def audit(variants, state, name, floor):
    scope = LAG.scope(variants, state)
    trial, benchmark, other = (scope[key] for key in (name, "fixed_price_model", "fixed_returns"))
    entered = trial.loc[trial.probability.ge(floor)]
    same = entered.merge(benchmark[["signal_at", "contract", "verdict", "net_pct"]], on="signal_at",
                         validate="one_to_one", suffixes=("", "_original"))
    replacement = same.contract.ne(same.contract_original)
    event_delta = same.net_pct - same.net_pct_original
    simple = FOUR.compare(other, entered, trial)
    matched = FOUR.compare(benchmark, entered, trial)
    previous = benchmark.loc[benchmark.probability.ge(TARGET)]
    baseline_clocks = trial.set_index("signal_at").loc[previous.signal_at].reset_index()
    gross = direction.measure_direction(baseline_clocks)
    old_gross = direction.measure_direction(previous)
    passes = (matched["passes_with_same_count_improvement"] and simple["passes_with_same_count_improvement"]
              and matched["losses_avoided_at_same_count"] > 0 and simple["losses_avoided_at_same_count"] > 0
              and gross["correct"] > old_gross["correct"] and replacement.any())
    return {"method": name, "floor": floor, "funded": matched["paid"], "changed_contract": int(replacement.sum()),
            "same_count_delta_vs_fixed_price_pct_points": matched["net_delta_at_same_count_pct"],
            "same_count_delta_vs_fixed_returns_pct_points": simple["net_delta_at_same_count_pct"],
            "same_clock_delta_vs_fixed_price_pct_points": matched["net_delta_at_same_clocks_pct"],
            "same_clock_delta_where_contract_changed_pct_points": float(event_delta[replacement].sum()),
            "omitting_each_month_vs_fixed_price_delta_pct_points": matched["net_delta_by_month_omission"],
            "omitting_each_month_vs_fixed_returns_delta_pct_points": simple["net_delta_by_month_omission"],
            "losses_avoided_vs_fixed_price": matched["losses_avoided_at_same_count"],
            "losses_avoided_vs_fixed_returns": simple["losses_avoided_at_same_count"],
            "gross_price_direction_at_55": direction.measure_direction(entered), "gross_price_direction_on_original_clocks": gross,
            "old_gross_price_direction_at_55": old_gross, "funded_score_order": matched["score_order"], "passes": bool(passes)}


def train(earlier):
    reference, stages, fits = [], [], []
    for month, future, base_timing in LAG.admission.fixed_snapshots(earlier):
        if reference:
            previous = AUDIT.recent(pd.concat(reference, ignore_index=True), month)
            anchor = LAG.nominate(previous)
            count = direction.raw_direction(anchor).value_counts()
            if min(count.get(-1.,0), count.get(1.,0)) >= MIN_CALIBRATION:
                stages.append(panel(future, previous))
                fits.append({"base_timing": base_timing, "candidate_timing": SCORE.fit_receipt(previous, month),
                             "nominated_timing": SCORE.fit_receipt(anchor, month)})
        reference.append(future)
    return pd.concat(reference, ignore_index=True), {key: pd.concat([p[key] for p in stages], ignore_index=True)
                                                      for key in ("fixed_returns","fixed_price_model",*APPROACHES)}, fits


def policy_summary(calendars):
    return {calendar: {state: {name: {**{key: result["funded"][key] for key in ("n", "wins", "win_pct", "sum_net_pct")},
                                     "changed_contract": result["changed_contract"], "passes": result["passes"]}
                                     for name, result in variants.items()} for state, variants in results.items()}
            for calendar, results in calendars.items()}


def run(dataset=None):
    source, hashes, base_fit, earlier, held = LAG.source_rows() if dataset is None else dataset
    published = json.loads(direction.OUT.read_bytes())
    history, prior, receipts = train(earlier)
    cutoff = SCORE.REPLAY.BEFORE_2026
    history, earlier = (part.loc[(part.complete_at + AUDIT.SETTLEMENT_LAG).lt(cutoff)] for part in (history, earlier))
    past, locked = {}, {}
    for state in ("all", *SCORE.STATES):
        samples = past[state] = {f"{name}/{floor:.3f}": audit(prior, state, name, floor)
                                 for name in APPROACHES for floor in LAG.CUTS}
        good = [r for r in samples.values() if r["passes"]]
        if good:
            winner = max(good,key=lambda r:(min(r["omitting_each_month_vs_fixed_price_delta_pct_points"].values()),r["funded"]["n"]))
            locked[state] = {"name": winner["method"], "floor": winner["floor"]}
    output = {}
    for calendar, fresh in held.groupby("calendar"):
        candidates = panel(LAG.admission.snapshot(earlier, fresh), history)
        states = output[calendar] = {}
        for state in ("all", *SCORE.STATES):
            fixed = LAG.scope(candidates, state)["fixed_price_model"]
            original = FOUR.metric(fixed.loc[fixed.probability.ge(TARGET)])
            proof = published["by_calendar"][calendar][state]["price_only"]["paid"]
            if not all(np.isclose(original[k], proof[k], rtol=0., atol=1.e-10) for k in ("n","wins","sum_net_pct")):
                raise ValueError("The anchored raw direction comparator must reproduce its published payout")
            totals = states[state] = {name: audit(candidates, state, name, TARGET) for name in APPROACHES}
            if state in locked:
                totals["prior_rule"] = audit(candidates, state, **locked[state])
        print(calendar,{k:(r["funded"]["n"],r["funded"]["wins"],r["funded"]["sum_net_pct"],r["changed_contract"])
                        for k,r in states["all"].items()},flush=True)
    passed = [state for state in locked if all(cal[state]["prior_rule"]["passes"] for cal in output.values())]
    fields = ("revision","expanded_revision",*LAG.RETURNS.PRIOR.paper.COSTS)
    write_json(OUT, {**{key:source[key] for key in fields},"status":"historical_validation","observed_at_kst":kst_now().isoformat(),
                     "scope":"Exact closed 2025 calibration, two previously priced disjoint 2026 calendars. Hold, costs and price target unchanged.",
                     "sources": hashes,"base_fit":base_fit,"fit_receipts":receipts,"rules_from_2025":locked,"prior_tests":past,
                     "by_calendar":output,"policy_admissions_by_calendar":policy_summary(output),"passes_both_calendars_by_regime":passed})
    print("Candidate selection rules",locked,"passed both",passed,flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
