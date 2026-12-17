"""Check frozen four-hour observers inside the incumbent's unsupported raw-score band."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_break_even_paper as curve
import score_entry_binance_candle_cost_consensus_transfer as calendar
import score_entry_binance_candle_funded_outcome_offsets_paper as outcome
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, REPLAY, CROSS = calendar.REF, calendar.STUDY, calendar.REPLAY, calendar.CROSS
OUT = calendar.OUT.with_stem("score_entry_binance_candle_low_raw_score_transfer")
CACHE = OUT.parent / ".cache/binance_low_raw_score_transfer_receipts.json"
CONTROL, EXPANDED, JOINT = "registered", "expanded_training", "funded_outcome"
METHODS = (CONTROL, "break_even", EXPANDED, JOINT)
NOMINEE_FIELDS = [*REF.CLOCK, "ticker", "contract", "verdict", "probability", "price_up_probability", "price_down_probability"]
PLAN_FIELDS = [*NOMINEE_FIELDS, "calendar", "raw_probability", "raw_side", "signed_strength", "low_raw_score"]
EXTENDED = "expanded_training_holdout"


def model_candidates(held, terms):
    _, prior_receipts, _, sources = calendar.reserve(held, terms)
    path = OUT.with_stem(f"score_entry_binance_candle_{EXTENDED}")
    held_report, sources[path.name] = calendar.source_book(path, terms)
    expanded = REF.PARSE(pd.DataFrame(held_report["plan"]["nominees"]))
    selected = REF.TOP.balanced.without_overlap(expanded, held[REF.WINDOW])
    carried = [*prior_receipts, *held_report["new_exact_receipts"]]
    previous, sources[calendar.OUT.name] = calendar.source_book(calendar.OUT, terms)
    extra = REF.PARSE(pd.DataFrame(previous["plan"][calendar.clearance.ordered.RAW]))
    other = REF.TOP.balanced.without_overlap(extra, selected[REF.WINDOW])
    cohorts = {"primary_2026": held, "additional_expanded_holdout": selected, "additional_archives": other}
    tape = pd.concat([rows[NOMINEE_FIELDS].assign(calendar=name) for name, rows in cohorts.items()], ignore_index=True)
    tape = tape.loc[tape.probability.ge(curve.RAW_FLOOR)].reset_index(drop=True)
    reserved = tape[REF.WINDOW].drop_duplicates().sort_values("timestamp")
    if tape.duplicated(REF.KEYS).any() or reserved.timestamp.shift(-1).lt(reserved.complete_at).any():
        raise ValueError("Four-hour validation windows must be unique across the historical calendars")
    paid = CROSS.RECORD(held, [*REF.KEYS, *calendar.PAID])
    return tape, [*carried, *previous["new_exact_receipts"], *paid], sources, held_report


def funding_features(tape, held_report):
    fixed_rows = pd.DataFrame(held_report["plan"]["funding_schedule"])
    fixed_rows["signal_at"] = pd.to_datetime(fixed_rows.signal_at, format="ISO8601")
    funding_fields = ["schedule_status", "sum_median_prior_rate", "most_recent_rate_kst"]
    fixed_rows["most_recent_rate_kst"] = pd.to_datetime(fixed_rows.most_recent_rate_kst, format="ISO8601")
    exact = tape.loc[tape.calendar.eq("additional_expanded_holdout")].join(
        fixed_rows.set_index(REF.KEYS)[funding_fields], on=REF.KEYS, validate="one_to_one")
    remaining, _ = curve.curve.carry.funding_estimates(tape.loc[~tape.index.isin(exact.index)], curve.curve.carry.archive.CACHE)
    supported = pd.concat([exact, remaining]).sort_index()
    has_rate = supported.most_recent_rate_kst.notna()
    if not supported.most_recent_rate_kst.loc[has_rate].lt(supported.signal_at.loc[has_rate]).all() or supported.schedule_status.isna().any():
        raise ValueError("The funding estimate must use only payments known at the original signal")
    return supported


def forecast(tape, parent, fixed_model, new_model, joint_model):
    rated = tape.assign(raw_probability=tape.probability, raw_side=tape.verdict)
    rated = rated.assign(low_raw_score=rated.probability.lt(parent["metadata"]["calibration_floor"]))
    named = REPLAY.attach_prior(rated)
    proposed_long = named.verdict.eq("LONG")
    price = named.price_up_probability.where(proposed_long, named.price_down_probability)
    named = named.assign(original_hurdle=named.probability.div(price))
    supported = named.loc[~named.low_raw_score].assign(original_direction=price)
    adjusted = calendar.clearance.archived.BASE.apply_adjustments(parent["funded_adjustment"], supported,
                                                                 curve.paired.registration.METHOD)
    published = adjusted.probability.where(adjusted.direction_probability.ge(.5))
    incumbent = named.assign(probability=published.reindex(named.index),
                             signed_strength=named.price_up_probability - named.price_down_probability)
    named["sum_median_prior_rate"] = named.sum_median_prior_rate.fillna(0.)
    fixed = curve.scores(fixed_model, named)[1]
    expanded = curve.scores(new_model, named)[1]
    joint = outcome.score(joint_model, fixed_model, fixed, named)
    scored = {CONTROL: incumbent}
    for name, rows in (("break_even", fixed), (EXPANDED, expanded), (JOINT, joint)):
        aligned = rows.verdict.eq(np.where(rows.signed_strength.ge(0.), "LONG", "SHORT"))
        if (not aligned.all() or not rows.probability.between(0., np.maximum(rows.prefill_price_up, rows.prefill_price_down)).all()):
            raise ValueError("An observed funded score must agree with its stronger physical price direction")
        scored[name] = named.assign(verdict=rows.verdict, probability=rows.probability, signed_strength=rows.signed_strength,
                                    price_up_probability=rows.prefill_price_up, price_down_probability=rows.prefill_price_down)
    return scored


def choose(rows):
    candidates = REPLAY.entries(rows)
    fields = [*REF.KEYS, "timestamp", "complete_at"]
    windows = candidates[fields].rename(columns={"timestamp": "fill_at"})
    positions = REPLAY.archive.policy.disjoint_entries(windows.to_dict("records"))
    keys = pd.MultiIndex.from_tuples([(row["signal_at"], row["contract"]) for row in positions], names=REF.KEYS)
    return candidates.loc[pd.MultiIndex.from_frame(candidates[REF.KEYS]).isin(keys)]


def summarize(scored, priced):
    settled = {}
    for arm, rows in scored.items():
        selected = choose(rows)
        booked = selected.merge(priced, on=REF.KEYS, how="left", validate="one_to_one")
        long = booked.verdict.eq("LONG")
        settled[arm] = booked.assign(net_pct=booked.long_net_pct.where(long, booked.short_net_pct),
                                     direction_hit=booked.price_sign.eq(np.where(long, 1., -1.)))
    outcomes = {}
    for label in sorted(scored[CONTROL].calendar.unique()):
        scopes = ["all", *(f"{state}/{side}" for state in calendar.clearance.archived.confidence.REGIMES for side in CROSS.SIDES)]
        outcomes[label] = {}
        for scope in scopes:
            output = {}
            portfolios = {}
            for arm, choices in settled.items():
                sample = choices.loc[choices.calendar.eq(label)]
                if scope != "all":
                    state, side = scope.split("/")
                    sample = sample.loc[sample.market_regime.eq(state) & sample.verdict.eq(side)]
                portfolios[arm] = sample
                low = sample.loc[sample.low_raw_score]
                net = low.net_pct.dropna()
                trimmed = net.drop(net.idxmax()) if len(net) else net
                output[arm] = {"admitted": len(sample), "missing_exact": int(sample.net_pct.isna().sum()),
                               "all": observed_target(sample.net_pct), "low_raw_score": observed_target(low.net_pct),
                               "low_price_direction_hits": int(low.direction_hit.sum()),
                               "low_months": int(low.dropna(subset=["net_pct"]).block_start.nunique()),
                               "low_without_best_trade": observed_target(trimmed),
                               "low_omit_each_month": {month.isoformat(): observed_target(low.loc[low.block_start.ne(month), "net_pct"])
                                                      for month in sorted(low.block_start.unique())},
                               "low_switched_direction": int(low.verdict.ne(low.raw_side).sum())}
            if not any(item["missing_exact"] for item in output.values()):
                for arm in METHODS[1:]:
                    output[arm]["matched_vs_registered"] = REPLAY.robust_comparison(
                        *REPLAY.matched_entries(portfolios[CONTROL], portfolios[arm], strata=REPLAY.GROUPS))
            outcomes[label][scope] = output
    return outcomes


def main():
    _, held, terms, reference = calendar.clearance.archived.inputs()
    tape, prior, sources, original = model_candidates(held, terms)
    parent = curve.paired.registration.load()
    baseline = curve.load(parent["metadata"])
    expanded = curve.load_expanded(parent["metadata"], baseline)
    joint = outcome.load(parent["metadata"], baseline)
    if any(model is None or model["metadata"]["fit_before_kst"] != REF.START.isoformat() for model in (baseline, expanded, joint)):
        raise ValueError("Each tested forecast must reproduce a registered pre-2026 training cutoff")
    sources = {**reference, **sources, **{p.name: sha256(p.read_bytes()).hexdigest()
               for p in (curve.RECEIPT, curve.EXPANDED_RECEIPT, outcome.RECEIPT)}}
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if (report["sources"] != sources or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]
                or any(report[key] != value for key, value in terms.items())):
            raise ValueError("Keep the original proof of scores before acquiring any new outcomes")
    else:
        enriched = STUDY.FRESH.score_features(tape, tape.iloc[:0][REF.CLOCK], since=REF.START, supplemental=CROSS.measurements)
        if len(enriched) != len(tape) or enriched.duplicated(REF.KEYS).any():
            raise ValueError("Each sealed nominee needs its closed-hour features")
        rated = funding_features(enriched, original)
        with threadpool_limits(limits=2):
            candidates = forecast(rated, parent, baseline, expanded, joint)
        expected = pd.DataFrame(original["plan"]["forecasts"]["trial"])
        expected["signal_at"] = pd.to_datetime(expected.signal_at, format="ISO8601")
        reproduced = candidates[EXPANDED].loc[lambda rows: rows.calendar.eq("additional_expanded_holdout")]
        compared = reproduced.join(expected.set_index(REF.KEYS)[["probability", "verdict"]], on=REF.KEYS, rsuffix="_archived")
        if (not np.allclose(compared.probability, compared.probability_archived, atol=1.e-10, rtol=0.)
                or not compared.verdict.eq(compared.verdict_archived).all()):
            raise ValueError("The frozen expanded model must reproduce the original independent forecasts")
        plan = {arm: CROSS.RECORD(rows, PLAN_FIELDS) for arm, rows in candidates.items()}
        report = {**terms, "status": "sealed_before_quote", "observed_at_kst": kst_now().isoformat(), "sources": sources,
                  "raw_low_score_interval": [curve.RAW_FLOOR, parent["metadata"]["calibration_floor"]],
                  "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
        write_json(OUT, report)
    candidates = {arm: REF.PARSE(pd.DataFrame(book)) for arm, book in report["plan"].items()}
    available = CROSS.depth.leaders.receipt_rows([*prior, *report.get("new_exact_receipts", [])])
    duplicates = available.groupby(REF.KEYS)[calendar.PAID]
    if ((duplicates.max() - duplicates.min()).abs() > 1.e-8).any(axis=None):
        raise ValueError("Original held-window receipts must have identical funded endpoints")
    carry = CROSS.RECORD(available.drop_duplicates(REF.KEYS), [*REF.KEYS, *calendar.PAID])
    booked = {arm: choose(rows).assign(cohort=lambda rows: rows.calendar) for arm, rows in candidates.items()}
    priced, coverage, added = CROSS.depth.price_plans(report, booked, carry,
                                                   all_choices=True, cache=CACHE)
    result = summarize(candidates, priced)
    write_json(OUT, {**report, "status": "historical_validation" if not coverage["missing_exact"] else "incomplete_pricing",
        "new_exact_receipts": [*report.get("new_exact_receipts", []), *added], "funding_coverage": coverage,
        "evidence": result, "evidence_sha256": STUDY.proof_hash(result),
        "scope": "Run the registered pre-2026 cost and joint-outcome forecasts on identical original nominations. Keep the "
                 "55-point funded entry cutoff, price each arm's non-overlapping four-hour selections, and measure nominees "
                 "whose original raw score was below the incumbent's calibration floor. These are historical comparisons; "
                 "the funded-outcome observer remains observational."})
    for name, slices in result.items():
        for arm, row in slices["all"].items():
            print(name, arm, "all", row["all"]["wins"], "/", row["all"]["n"], "lower", row["low_raw_score"]["wins"],
                  "/", row["low_raw_score"]["n"], round(row["low_raw_score"]["sum_net_pct"], 2), "missing", row["missing_exact"], flush=True)


if __name__ == "__main__":
    main()
