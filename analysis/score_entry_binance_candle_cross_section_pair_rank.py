"""Learn Binance contract rankings from profitable and losing pairs at the same clock."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_cross_section_regime_nomination as nomination
import score_entry_binance_candle_regime_specialist_holdout as extension
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, STATES, TARGET, kst_now
from simulation_review import write_json


BASE, REF, STUDY, cross = nomination.BASE, nomination.REF, nomination.STUDY, nomination.cross
OUT = cross.OUT.with_stem("score_entry_binance_candle_cross_section_pair_rank")
CACHE = OUT.parent / ".cache/binance_cross_section_pair_rank_receipts.json"
RAW_SUPPORT = .45
PAIRS_PER_SIDE_AND_HOUR = 14
CLOCKS_PER_MONTH_REGIME = 4
FIELDS = [*nomination.FIELDS, "pair_rank"]
REGIMES = tuple(state for state in STATES if state != "unknown")


def source_reports():
    earlier, later, quotes, leaders, funded, tail, sources, settings = nomination.receipts.archived_inputs()
    recent = {"nomination": nomination.OUT.read_bytes(), "extension": extension.OUT.read_bytes()}
    reserved, extra = (json.loads(recent[key]) for key in ("nomination", "extension"))
    parent = registration.load()
    if (any(report["status"] != "settled" or STUDY.proof_hash(report["plan"]) != report["seal_sha256"] for report in (reserved, extra))
            or extra["sources"]["parent_revision"] != parent["metadata"]["revision"]):
        raise ValueError("Use the original disjoint calendars and the registered four-hour price forecasts")
    all_reports = [earlier, later, quotes, leaders, funded, tail, reserved, extra]
    hashes = {**sources, **{f"{key}_sha256": sha256(data).hexdigest() for key, data in recent.items()},
              "parent_revision": parent["metadata"]["revision"]}
    return all_reports, parent, hashes, settings


def ranked_calendar(reserved, extra):
    existing = pd.DataFrame([*reserved["plan"]["pooled"], *extra["plan"]["pooled"]])
    forecasts = REF.PARSE(existing)
    clocks = forecasts[[*REF.CLOCK, "cohort"]].drop_duplicates()
    if not clocks.signal_at.is_unique:
        raise ValueError("A validation clock belongs to only one earlier-independent calendar")
    priority = [sha256(f"pair-ranking-v1/{signal.isoformat()}".encode()).hexdigest() for signal in clocks.signal_at]
    sample = (clocks.assign(priority=priority).sort_values("priority")
              .groupby(["cohort", "block_start", "market_regime"], sort=True).head(CLOCKS_PER_MONTH_REGIME)
              .drop(columns="priority").sort_values("timestamp"))
    if sample.timestamp.shift(-1).lt(sample.complete_at).any():
        raise ValueError("Do not compare overlapping four-hour holding clocks")
    return sample, forecasts.loc[forecasts.signal_at.isin(sample.signal_at)]


def design(rows, center, scale):
    regular = np.tanh(((rows[list(cross.FEATURES)] - center) / scale).fillna(0.).to_numpy())
    movable = rows[["r4", "relative4", "range24", "trend_efficiency12", "rank_log_turnover"]]
    interactions = np.tanh(((movable - center[movable.columns]) / scale[movable.columns]).fillna(0.).to_numpy())
    return np.column_stack([regular, *(0.5 * interactions * rows.market_regime.eq(state).to_numpy()[:, None] for state in REGIMES)])


def pair_model(training):
    columns = list(cross.FEATURES)
    center = training[columns].median()
    scale = (training[columns].quantile(.75) - training[columns].quantile(.25)).clip(lower=.05)
    X = design(training, center, scale)
    if not np.isfinite(X).all():
        raise ValueError("The ranking design requires fully closed training features")
    tables = dict(tuple(training.groupby("signal_at", sort=True)))
    generator = np.random.default_rng(1747)
    fitted, proof = {}, {}
    for side in cross.SIDES:
        column = f"proxy_{side.lower()}_net"
        comparisons = []
        for rows in tables.values():
            profitable = rows.index[rows[column].gt(0.)].to_numpy()
            unprofitable = rows.index[rows[column].le(0.)].to_numpy()
            if not len(profitable) or not len(unprofitable):
                continue
            winners = generator.choice(profitable, PAIRS_PER_SIDE_AND_HOUR, replace=len(profitable) < PAIRS_PER_SIDE_AND_HOUR)
            losers = generator.choice(unprofitable, PAIRS_PER_SIDE_AND_HOUR, replace=len(unprofitable) < PAIRS_PER_SIDE_AND_HOUR)
            comparisons.append(X[winners] - X[losers])
        preferred = np.vstack(comparisons)
        differences = np.vstack([preferred, -preferred])
        labels = np.repeat([1, 0], len(preferred))
        fitted[side] = LogisticRegression(C=.02, fit_intercept=False, max_iter=400).fit(differences, labels)
        proof[side] = {"training_clocks_with_both_outcomes": len(comparisons), "winner_nonwinner_pairs": len(preferred)}
    return fitted, center, scale, proof


def train(quotes, parent, market):
    _, raw_baseline, frozen = REF.registered_models()
    _, original = REF.verified_plan(quotes, frozen, raw_baseline)
    raw, _ = cross.dense.closed_features(original.iloc[[-1]], label_from=cross.START, label_before=cross.VALIDATION,
                                         supplemental=cross.measurements, include_price_ratio=True)
    rows = cross.design(raw, market).reset_index(drop=True)
    expected = parent["metadata"]["training"]
    if (not rows.complete_at.lt(cross.VALIDATION).all() or len(rows) != expected["rows_2024"]
            or rows.complete_at.max().isoformat() != expected["latest_fit_exit_kst"]):
        raise ValueError("The alternative ranker only uses the frozen early contract-minute proxy population")
    fitted, center, scale, proof = pair_model(rows)
    return fitted, center, scale, {"training_windows": len(rows), "latest_proxy_exit_kst": rows.complete_at.max().isoformat(), "minimum_raw_support": RAW_SUPPORT, **proof}


def nominate(reports, parent):
    _, _, quotes, _, _, _, reserved, extra = reports
    clocks, expected = ranked_calendar(reserved, extra)
    market = STUDY.PAYOFF.funded.market_history(pd.Timestamp(kst_now()), start=cross.START)
    with threadpool_limits(limits=2):
        fitted, center, scale, training = train(quotes, parent, market)
    universe = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK], since=cross.VALIDATION,
                                          supplemental=cross.measurements)
    ranked = cross.design(universe, market).drop(columns="cohort").merge(clocks[["signal_at", "cohort"]], on="signal_at", validate="many_to_one")
    with threadpool_limits(limits=2):
        scored = cross.rate_candidates(parent["raw_models"], ranked)
    seen = nomination.leaders(scored).sort_values(REF.KEYS).reset_index(drop=True)
    known = expected.sort_values(REF.KEYS).reset_index(drop=True)
    fields = [*REF.KEYS, "verdict", "market_regime"]
    numbers = ["probability", "price_up_probability", "price_down_probability"]
    if not seen[fields].equals(known[fields]) or not np.allclose(seen[numbers], known[numbers], atol=1.e-10, rtol=0.):
        raise ValueError("Reproduce every original candidate and direction on the same selected clocks")
    offered = scored.loc[scored.probability.ge(RAW_SUPPORT)].copy()
    original = nomination.leaders(offered).assign(pair_rank=np.nan)
    arms = []
    for side, rows in offered.groupby("verdict"):
        rank = fitted[side].decision_function(design(rows, center, scale))
        arms.append(rows.assign(pair_rank=rank))
    alternative = nomination.leaders(pd.concat(arms, ignore_index=True), "pair_rank")
    key = ["signal_at", "verdict"]
    if not original[key].sort_values(key).reset_index(drop=True).equals(alternative[key].sort_values(key).reset_index(drop=True)):
        raise ValueError("Each alternative must have exactly one same-side baseline at the original clock")
    tape = {"clocks": cross.RECORD(clocks, [*REF.CLOCK, "cohort"]),
            "pooled": cross.RECORD(original.sort_values(REF.KEYS), FIELDS),
            "paired_rank": cross.RECORD(alternative.sort_values(REF.KEYS), FIELDS)}
    return {"plan": tape, "seal_sha256": STUDY.proof_hash(tape), "training": training, "universe_contract_windows": len(ranked),
            "reserve_by_calendar": clocks.groupby("cohort").size().to_dict()}


def compare(previous, revised):
    outcome = {}
    for side in cross.SIDES:
        outcome[side] = {}
        for state in ("all", *REGIMES):
            def pick(rows):
                scope = rows.loc[rows.verdict.eq(side)]
                return scope if state == "all" else scope.loc[scope.market_regime.eq(state)]

            fixed, alternative = (pick(rows).sort_values("signal_at") for rows in (previous, revised))
            if not fixed.signal_at.reset_index(drop=True).equals(alternative.signal_at.reset_index(drop=True)):
                raise ValueError("Compare the same clocks within each market regime and side")
            absolute = BASE.history.evaluate(alternative, side, TARGET)
            booked = alternative.loc[alternative.probability.ge(TARGET)]
            same_clock = nomination.compare_same_clock(booked, fixed)
            paired = nomination.compare_admitted_counts(alternative, fixed)
            stable = paired.get("omit_each_month", {})
            outcome[side][state] = {"offered": len(alternative), "all_same_clocks": nomination.compare_same_clock(alternative, fixed),
                "baseline_55": BASE.history.evaluate(fixed, side, TARGET), "alternative_55": absolute,
                "same_clock_at_alternative_55": same_clock, "same_count_at_55": paired,
                "passes": bool(absolute["passes"] and len(stable) >= MIN_CONFIRMATION_MONTHS and paired["positions_per_arm"] >= MIN_CALIBRATION
                    and paired["trial"]["gross_direction_hits"] > paired["fixed"]["gross_direction_hits"]
                    and all(row["net_delta_pct_points"] > 0. and row["losses_avoided"] > 0 for row in stable.values()))}
    return outcome


def paid_scores(plan, exact):
    original, trial = (nomination.settle_choices(plan[key], exact) for key in ("pooled", "paired_rank"))
    together = {"pooled": original, "paired_rank": trial}
    now = {}
    for arm, tape in together.items():
        prior = tape.loc[(tape.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START)]
        paid = tape.loc[tape.signal_at.ge(REF.START)]
        if prior.net_pct.isna().any() or paid.net_pct.isna().any() or not prior.cohort.eq("exact_2025").all():
            raise ValueError("Use earlier exact 2025 funding for each selector before testing its 2026 contracts")
        score = BASE.forecast(prior, paid, registration.METHOD)
        now[arm] = score.assign(probability=score.probability.where(score.direction_probability.ge(.5)))
    return now


def main():
    reports, parent, hashes, costs = source_reports()
    saved = json.loads(OUT.read_bytes()) if OUT.is_file() else None
    if saved is None:
        saved = {**costs, **nominate(reports, parent), "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
                 "scope": "Learn contract rankings from winning and losing instruments at the same historical clock. The original price "
                          "direction determines eligible sides. Seal alternative nominations, reprice their exact four-hour cash flows, "
                          "and calibrate each selector on 2025 funding before its 2026 validation. Compare new nominations at the same "
                          "signal times and at equal monthly, regime and side counts."}
        write_json(OUT, saved)
    if saved["sources"] != hashes or STUDY.proof_hash(saved["plan"]) != saved["seal_sha256"]:
        raise ValueError("Do not price choices from a different ranking, market calendar or model revision")
    plans = {key: REF.PARSE(pd.DataFrame(saved["plan"][key], columns=FIELDS)) for key in ("pooled", "paired_rank")}
    previous = nomination.receipts.distinct_receipts(*reports, saved)
    if saved["status"] == "settled" and saved["funding_coverage"]["missing_exact"] == 0:
        exact, coverage, updated = cross.depth.leaders.receipt_rows(previous), saved["funding_coverage"], []
    else:
        exact, coverage, updated = cross.depth.price_plans(saved, plans, previous, all_choices=True, cache=CACHE)
    report = {**saved, "status": "settled" if coverage["missing_exact"] == 0 else "incomplete_pricing", "funding_coverage": coverage,
              "new_exact_receipts": [*saved.get("new_exact_receipts", []), *updated]}
    if not coverage["missing_exact"]:
        forecast = paid_scores(plans, exact)
        report["independent"] = {cohort: compare(forecast["pooled"].loc[forecast["pooled"].cohort.eq(cohort)], rows)
                                 for cohort, rows in forecast["paired_rank"].groupby("cohort")}
        report["independent_sha256"] = STUDY.proof_hash(report["independent"])
    write_json(OUT, report)
    print(report["status"], report["reserve_by_calendar"], coverage["required_contract_clocks"], "with", coverage["missing_exact"], "missing", flush=True)


if __name__ == "__main__":
    main()
