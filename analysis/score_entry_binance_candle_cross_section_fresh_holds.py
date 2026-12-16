"""Verify the frozen Binance score and cost-only calibration on unused family hold windows."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_direction_confidence as confidence
import score_entry_binance_candle_vintage_rank_transfer as vintage
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, TARGET, kst_now, observed_target
from simulation_review import write_json


ARCHIVE, REPLAY = confidence.ARCHIVE, confidence.replay
REF, STUDY, cross = registration.REF, registration.STUDY, registration.cross
OUT = cross.OUT.with_stem("score_entry_binance_candle_cross_section_fresh_holds")
CACHE = OUT.parent / ".cache/binance_cross_section_fresh_holds_receipts.json"
PER_REGIME = 64
SALT = "binance-cross-section-fresh-holds-v1"
COHORT = "outside_cross_section_and_funded_vintages"
METHODS = ("registered", "cost_only")
SCORES = ["raw_score", "cost_score"]
FORECAST_FIELDS = [*cross.FIELDS, *SCORES]


def sources():
    earlier, hashes = confidence.training_book()
    discovery, _, terms, _ = ARCHIVE.sources()
    archived, vintages = vintage.source_books()
    exact = vintage.historical_rows(archived).loc[lambda rows: rows.exact & rows.signal_at.ge(REF.START)]
    parent = registration.load()
    parent_meta = parent["metadata"]
    if (parent_meta["parent_revision"] != terms["revision"] or pd.Timestamp(parent_meta["training"]["latest_fit_exit_kst"]) >= REF.START
            or pd.Timestamp(parent_meta["training"]["latest_calibration_receipt_kst"]) >= REF.START
            or any(parent_meta[key] != terms[key] for key in vintage.TIMING)):
        raise ValueError("The registered price and conditional cost models must predate 2026 and share the archived costs")
    blocked = pd.concat([discovery[REF.WINDOW], exact[REF.WINDOW]], ignore_index=True).drop_duplicates().sort_values("timestamp")
    refs = (ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.trend.OUT, ARCHIVE.extension.OUT, registration.PLAN)
    hashes = {**hashes, **vintages, **{path.name: sha256(path.read_bytes()).hexdigest() for path in refs}}
    return earlier, discovery, terms, parent, blocked, hashes


def reserve(market, blocked, observed):
    states = market.loc[REF.START:, "market_state"].dropna().rename("market_regime")
    clocks = states.rename_axis("signal_at").reset_index()
    clocks = clocks.assign(timestamp=clocks.signal_at + STUDY.ROTATION.ENTRY,
                           block_start=clocks.signal_at.dt.to_period("M").dt.start_time)
    clocks = clocks.assign(complete_at=clocks.timestamp + STUDY.ROTATION.HOLD, cohort=COHORT)
    earlier = clocks.loc[(clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
    selected, availability = REF.TOP.balanced.sample_clocks(earlier, blocked, per_state=PER_REGIME, salt=SALT)
    if earlier.loc[earlier.signal_at.isin(selected)].empty:
        raise ValueError("The exact recorded hold windows leave no closed comparison clock")
    return earlier.loc[earlier.signal_at.isin(selected), [*REF.CLOCK, "cohort"]].sort_values("timestamp"), availability


def rate(clocks, market, parent, training):
    candles = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK],
                                         since=REF.START, supplemental=cross.measurements)
    features = cross.design(candles, market).drop(columns="cohort").merge(clocks[["signal_at", "cohort"]],
                                                                         on="signal_at", validate="many_to_one")
    with threadpool_limits(limits=2):
        nominated = pd.concat(cross.offer(parent["raw_models"], features).values(), ignore_index=True)
        prior = REPLAY.attach_prior(nominated)
        long = prior.verdict.eq("LONG")
        direction = prior.price_up_probability.where(long, prior.price_down_probability)
        prior = prior.assign(original_direction=direction, original_hurdle=prior.probability.div(direction))
        hurdle = confidence.conditional_costs(prior, confidence.fit_costs(training.loc[training.price_sign.ne(0.)]))
    cost_score = direction * np.where(long, hurdle["LONG"], hurdle["SHORT"])
    return prior.assign(raw_score=prior.probability, cost_score=cost_score).sort_values(REF.KEYS)


def sealed_plan(earlier, terms, parent, blocked, hashes):
    observed = kst_now()
    market = STUDY.PAYOFF.funded.market_history(observed, start=REF.START)
    # The exact frozen registration separates the historical test from prospective observation.
    observed = min(observed, pd.Timestamp(parent["metadata"]["registered_at_kst"]))
    clocks, availability = reserve(market, blocked, observed)
    print("Reserved untested family hold windows", clocks.market_regime.value_counts().to_dict(), flush=True)
    rows = rate(clocks, market, parent, earlier)
    plan = {"clock_availability": availability, "clocks": cross.RECORD(clocks, [*REF.CLOCK, "cohort"]),
            "forecasts": cross.RECORD(rows, FORECAST_FIELDS)}
    report = {**terms, "sources": hashes, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(),
              "paper_revision": parent["metadata"]["revision"], "per_regime": PER_REGIME,
              "blocked_windows": len(blocked), "blocked_sha256": STUDY.proof_hash(cross.RECORD(blocked, REF.WINDOW)),
              "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
              "scope": ("Retain the frozen 2024 price model and compare the original 55-point cut with a 2025-frozen recalibration "
                        "of the probability of covering costs given the same price direction. Select four-hour windows before "
                        "rating candidates and exclude all overlapping discovery and archived funded-vintage holds. Other research "
                        "outside these source books may have seen some intervals. Each regime contributes a capped number of "
                        "windows. Report regime results separately, including each calendar half, contract deletions and month deletions.")}
    write_json(OUT, report)
    return report


def verified_plan(report, terms, parent, blocked, hashes):
    plan = report["plan"]
    clocks, scores = (REF.PARSE(pd.DataFrame(plan[name])).sort_values("timestamp") for name in ("clocks", "forecasts"))
    long = scores.price_up_probability.ge(scores.price_down_probability)
    if (any(report[key] != value for key, value in terms.items()) or report["sources"] != hashes
            or report["paper_revision"] != parent["metadata"]["revision"] or report["per_regime"] != PER_REGIME
            or STUDY.proof_hash(plan) != report["seal_sha256"]
            or STUDY.proof_hash(cross.RECORD(blocked, REF.WINDOW)) != report["blocked_sha256"]
            or not clocks.signal_at.is_unique or clocks.timestamp.shift(-1).lt(clocks.complete_at).any()
            or not clocks.timestamp.eq(clocks.signal_at + STUDY.ROTATION.ENTRY).all()
            or not clocks.complete_at.eq(clocks.timestamp + STUDY.ROTATION.HOLD).all()
            or len(REF.TOP.balanced.without_overlap(clocks, blocked)) != len(clocks)
            or scores.duplicated(REF.KEYS).any() or scores.duplicated(["signal_at", "verdict"]).any()
            or not scores.verdict.eq(np.where(long, "LONG", "SHORT")).all()
            or not scores[SCORES].apply(lambda series: series.between(0., 1.)).all(axis=None)
            or not pd.MultiIndex.from_frame(scores[REF.CLOCK]).isin(pd.MultiIndex.from_frame(clocks[REF.CLOCK])).all()):
        raise ValueError("Use the original sealed candidate list, non-overlapping clocks, and fixed model and costs")
    return clocks, scores


def profiles(rows):
    counts = observed_target(rows.net_pct.dropna())
    complete = counts["n"] == len(rows)
    confirmed = rows.dropna(subset=["net_pct"])
    by_month = {month.isoformat(): observed_target(confirmed.loc[confirmed.block_start.ne(month), "net_pct"])
                for month in sorted(confirmed.block_start.unique())}
    by_contract = {contract: observed_target(confirmed.loc[confirmed.contract.ne(contract), "net_pct"])
                   for contract in sorted(confirmed.contract.unique())}
    without_best = observed_target(confirmed.net_pct.drop(confirmed.net_pct.idxmax()) if len(confirmed) else confirmed.net_pct)
    trials = [counts, without_best, *by_month.values(), *by_contract.values()]
    return {"positions": len(rows), "missing_receipts": len(rows) - counts["n"], "paid": counts,
            "physical_hits": int(confirmed.direction_hit.sum()), "distinct_contracts": len(by_contract),
            "without_best": without_best, "omit_months": by_month, "omit_contracts": by_contract,
            "passes_deletion_checks": bool(complete and counts["n"] >= MIN_CALIBRATION
                                           and len(by_month) >= MIN_CONFIRMATION_MONTHS
                                           and all(outcome["meets_55_and_positive_net_in_this_sample"] for outcome in trials))}


def viewed(rows):
    scopes = {"all": rows, **{f"regime/{state}": rows.loc[rows.market_regime.eq(state)] for state in confidence.REGIMES},
              **{f"regime/{state}/{side}": part for (state, side), part in rows.groupby(["market_regime", "verdict"])}}
    outcomes = {}
    for scope, group in scopes.items():
        early = group.signal_at.dt.month.le(6)
        first, second = profiles(group.loc[early]), profiles(group.loc[~early])
        outcomes[scope] = {"all": profiles(group), "first_half": first, "second_half": second,
                           "passes_both_halves": first["passes_deletion_checks"] and second["passes_deletion_checks"]}
    return outcomes


def settle(report, clocks, scores, training, discovery):
    staged = {}
    for arm, field in zip(METHODS, SCORES, strict=True):
        # One order per market clock, irrespective of the number of eligible sides.
        staged[arm] = REPLAY.entries(scores.assign(probability=scores[field]))
    existing = report.get("new_exact_receipts", [])
    prices, coverage, new = cross.depth.price_plans(report, staged, existing, all_choices=True, cache=CACHE)
    settled = {}
    for arm, frame in staged.items():
        paid = frame.merge(prices, on=REF.KEYS, how="left", validate="one_to_one")
        long = paid.verdict.eq("LONG")
        settled[arm] = paid.assign(net_pct=paid.long_net_pct.where(long, paid.short_net_pct),
                                   direction_hit=paid.price_sign.eq(np.where(long, 1., -1.)))
    baselines = {}
    for name, book in (("reference_2025", training), ("discovery_2026", discovery)):
        original = REPLAY.entries(book)
        baselines[name] = {state: profiles(original.loc[original.market_regime.eq(state)]) for state in confidence.REGIMES}
    pairs = REPLAY.matched_entries(*[table.dropna(subset=["net_pct"]) for table in settled.values()], strata=REPLAY.GROUPS)
    parity = {state: REPLAY.robust_comparison(*(rows.loc[rows.market_regime.eq(state)] for rows in pairs))
              for state in confidence.REGIMES}
    outcomes = {arm: viewed(rows) for arm, rows in settled.items()}
    evidence = {"reserved_signal_clocks": len(clocks), "rated_signal_clocks": scores.signal_at.nunique(),
                "reserved_by_regime": clocks.market_regime.value_counts().to_dict(), "prior_books_at_55": baselines,
                "fresh_holds": outcomes, "matched_counts_by_regime": parity}
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "settled",
                     "new_exact_receipts": [*existing, *new], "funding_coverage": coverage,
                     "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence)})
    for arm, result in outcomes.items():
        print(arm, {scope: (panels["all"]["paid"]["n"], panels["all"]["paid"]["wins"],
                            round(panels["all"]["paid"]["sum_net_pct"], 3))
                    for scope, panels in result.items() if scope.count("/") <= 1}, flush=True)
    print("Exact receipts missing", coverage["missing_exact"], flush=True)


def main():
    earlier, discovery, terms, parent, blocked, hashes = sources()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else sealed_plan(earlier, terms, parent, blocked, hashes)
    clocks, scores = verified_plan(report, terms, parent, blocked, hashes)
    settle(report, clocks, scores, earlier, discovery)


if __name__ == "__main__":
    main()
