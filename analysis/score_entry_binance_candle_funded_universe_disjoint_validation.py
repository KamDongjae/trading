"""Price frozen calibrated choices on four-hour clocks outside the recorded studies."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_expanded_universe as universe
import score_entry_binance_candle_funded_liquidity_loss_score as liquidity
import score_entry_binance_candle_universe_calibration_paper as observer
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


TOP, STUDY, SCORE, GAPS = universe.TOP, universe.STUDY, universe.SCORE, universe.gaps
OUT = universe.OUT.with_stem("score_entry_binance_candle_funded_universe_disjoint_validation")
RECEIPTS = OUT.parent / ".cache/binance_universe_disjoint_validation_receipts.json"
ARMS = ("original", "fixed", "full")
FIELDS = [*universe.pair.FIELDS, "raw_probability"]
PAYMENTS = universe.pair.PAYMENTS
KEYS = universe.pair.KEYS
PARSE = STUDY.CALIBRATION.history.intervals
HALF_YEAR = pd.Timestamp("2026-07-01")


def forecasts(clocks, parent, expanded, calibration):
    book = TOP.score_universe(clocks, parent)
    exact_model = expanded["model"]
    with threadpool_limits(limits=1):
        joint = exact_model.predict_proba(book[calibration["features"]])
    if not np.isfinite(joint).all() or not np.allclose(joint.sum(axis=1), 1., rtol=0., atol=1e-10):
        raise ValueError("Each closed candidate needs three coherent exact-label probabilities")
    incumbent = universe.pair.highest(book)
    exact = book.assign(p_calibrated_long=joint[:, 1], p_calibrated_short=joint[:, 2],
                        probability=joint[:, 1:].max(axis=1), verdict=np.where(joint[:, 1] >= joint[:, 2], "LONG", "SHORT"))
    fixed = exact.loc[exact.index.isin(incumbent.index)]
    arms = {"original": incumbent, "fixed": fixed, "full": universe.pair.highest(exact)}
    for name, rows in arms.items():
        rows = rows.assign(raw_probability=rows.probability)
        if name != "original":
            offset, slope = calibration["curves"][name]
            rows = rows.assign(probability=expit(offset + slope * logit(rows.raw_probability.clip(1e-6, 1. - 1e-6))))
        arms[name] = rows.drop(columns="cohort").merge(clocks[["signal_at", "scope", "cohort"]], on="signal_at", validate="one_to_one")
    return arms


def verify_plan(report, calibration):
    plan, blocked = report["plan"], report["excluded_windows"]
    if (STUDY.proof_hash(plan) != report["seal_sha256"] or STUDY.proof_hash(blocked) != report["excluded_windows_sha256"]
            or report["paper_calibration_revision"] != calibration["revision"]
            or report["expanded_revision"] != calibration["expanded_revision"]
            or any(report[key] != calibration[key] for key in observer.COSTS)):
        raise ValueError("Only settle the sealed clocks, choices and paper calibration at its registered costs")
    clocks = PARSE(pd.DataFrame(plan["reserved_clocks"])).sort_values("signal_at").set_index("signal_at", drop=False)
    used = pd.DataFrame(blocked, columns=GAPS.prior.WINDOW).apply(pd.to_datetime, format="ISO8601")
    if (not clocks.index.is_unique or clocks.timestamp.shift(-1).lt(clocks.complete_at).any()
            or len(TOP.balanced.without_overlap(clocks, used)) != len(clocks)
            or not clocks.signal_at.dt.year.eq(2026).all()
            or not clocks.timestamp.eq(clocks.signal_at + STUDY.ROTATION.ENTRY).all()
            or not clocks.complete_at.eq(clocks.timestamp + STUDY.ROTATION.HOLD).all()):
        raise ValueError("Holdout windows must stay separate from recorded actions and each other")
    if any(pd.Timestamp(fit["cutoff_kst"]) > clocks.signal_at.min() for fit in calibration["training"].values()):
        raise ValueError("Fit both probability curves before the first held-out clock")
    clock_fields = [*TOP.CLOCK, "scope", "cohort"]
    arms = {name: PARSE(pd.DataFrame(plan["choices"][name])).sort_values("signal_at").set_index("signal_at", drop=False) for name in ARMS}
    for name, rows in arms.items():
        heads = rows[["p_calibrated_long", "p_calibrated_short"]]
        if (not rows[clock_fields].equals(clocks[clock_fields]) or not np.isfinite(heads).all(axis=None)
                or not rows.verdict.eq(np.where(heads.iloc[:, 0] >= heads.iloc[:, 1], "LONG", "SHORT")).all()
                or not np.allclose(rows.raw_probability, heads.max(axis=1), atol=1e-10, rtol=0.)):
            raise ValueError("Every arm must preserve one exact pre-price choice per shared clock")
        adjusted = rows.raw_probability.map(lambda raw: observer.adjusted(raw, calibration["curves"][name])) if name != "original" else rows.raw_probability
        if not np.allclose(rows.probability, adjusted, atol=1e-10, rtol=0.):
            raise ValueError("Each curve must reproduce its paper probabilities before prices are read")
    if (not arms["original"].contract.equals(arms["fixed"].contract)
            or arms["full"].raw_probability.lt(arms["fixed"].raw_probability).any()):
        raise ValueError("Compare the original contract and the exact-label leader of the same book")
    return arms


def prepare(parent, expanded, calibration):
    observed = kst_now()
    exact, settings, sources = GAPS.prior.depth.joint.read_tapes()
    if any(settings.get(key, calibration[key]) != calibration[key] for key in observer.COSTS):
        raise ValueError("The archive must have the same costs as the calibrated paper arms")
    blocked, evidence = GAPS.exclusions(exact, observed)
    earlier_raw = GAPS.OUT.read_bytes()
    earlier = json.loads(earlier_raw)
    if earlier["status"] != "settled":
        raise ValueError("Earlier direction reservations must finish pricing their sealed disagreements")
    GAPS.unaltered_plan(earlier)
    direction_windows = set(GAPS.action_windows(earlier["plan"]["disagreed_orders"])) | set(GAPS.action_windows(earlier["settled_orders"]))
    declared = pd.DataFrame(sorted(direction_windows), columns=GAPS.prior.WINDOW)
    blocked = GAPS.prior.EXCLUSION.merge_windows(pd.concat([blocked, declared], ignore_index=True))
    evidence["earlier_direction_sha256"] = sha256(earlier_raw).hexdigest()
    evidence["earlier_direction_priced_or_sealed_windows"] = len(declared)
    clocks, counts = GAPS.calendar(blocked, observed)
    if clocks.empty:
        raise ValueError("No four-hour clocks remain outside recorded studies")
    clocks = clocks.assign(scope=np.where(clocks.signal_at < HALF_YEAR, "jan_jun", "jul_dec"), cohort="disjoint_calibration_2026")
    print("Reserved unduplicated four-hour clocks", len(clocks), counts["reserved"], flush=True)
    choices = forecasts(clocks, parent, expanded, calibration)
    plan = {"reserved_clocks": STUDY.settlement.records(clocks, [*TOP.CLOCK, "scope", "cohort"]),
            "choices": {name: STUDY.settlement.records(choices[name], FIELDS) for name in ARMS}}
    exclusions = STUDY.settlement.records(blocked, GAPS.prior.WINDOW)
    report = {**{key: calibration[key] for key in observer.COSTS}, "revision": parent["metadata"]["revision"],
              "expanded_revision": calibration["expanded_revision"], "paper_calibration_revision": calibration["revision"],
              "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": {**sources, **evidence},
              "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "excluded_windows": exclusions,
              "excluded_windows_sha256": STUDY.proof_hash(exclusions), "calendar_availability": counts,
              "protocol": "Apply the two registered pre-2026 probability curves and the original score on the same closed books. "
                          "Exclude explicit prior-study and paper windows. The earlier direction-only study reserved clocks across 2026 "
                          "and exclusively sealed and priced disagreements. Its unpriced, unselected reservations are eligible here. "
                          "Seal all three choices before requesting these outcomes. Compare all clocks, each half-year, and each "
                          "market regime with the registered 55-point floor and identical funded costs."}
    verify_plan(report, calibration)
    write_json(OUT, report)
    return report


def score_metrics(sample, floor):
    chosen = sample.loc[sample.probability.ge(floor)]
    ranked = SCORE.REPLAY.concordance(sample, SCORE.REPLAY.ORDER_CONTEXT)
    return {"settled": STUDY.AUDIT.quality(chosen)["verified"], "score_order": ranked,
            "brier": float((sample.probability - sample.net_pct.gt(0.)).pow(2).mean()) if len(sample) else None,
            "passes_score_win_and_profit": bool(STUDY.frontier.robust_at_cost(chosen) and ranked["ordering_supported"])}


def assess(arms, floor):
    def measures(reference):
        metrics = {}
        for name, rows in arms.items():
            sample = rows.loc[reference.index]
            metrics[name] = {**score_metrics(sample, floor), "by_side": {
                side: score_metrics(sample.loc[sample.verdict.eq(side)], floor) for side in ("LONG", "SHORT")}}
        full = arms["full"].loc[reference.index]
        admitted = full.loc[full.probability.ge(floor)]
        peers = {name: liquidity.contrast(admitted, arms[name].loc[admitted.index]) for name in ("original", "fixed")} if len(admitted) else {}
        return {"clocks": len(reference), "arms": metrics, "full_vs_same_clock": peers}

    result = {}
    base = arms["original"]
    for scope, rows in (("all", base), *base.groupby("scope")):
        result[scope] = {"all": measures(rows), "by_regime": {state: measures(rows.loc[rows.market_regime.eq(state)]) for state in SCORE.STATES}}
    qualified = {state: [name for name in ARMS if all(
        scope in result and result[scope]["by_regime"][state]["arms"][name]["passes_score_win_and_profit"]
        for scope in ("jan_jun", "jul_dec"))] for state in SCORE.STATES}
    return result, qualified


def settle(report, calibration):
    arms = verify_plan(report, calibration)
    plans = {name: [{**row, "original_side": row["verdict"]} for row in rows] for name, rows in report["plan"]["choices"].items()}
    empty = arms["original"][KEYS].iloc[:0].assign(**dict.fromkeys(PAYMENTS, np.nan))
    receipts, coverage = TOP.pairs.prices(plans, empty, RECEIPTS, pd.Timestamp(report["observed_at_kst"]))
    paid = {}
    for name, rows in arms.items():
        cash = rows.rename_axis(None).join(receipts, on=KEYS, validate="one_to_one")
        paid[name] = cash.assign(net_pct=cash.long_net_pct.where(cash.verdict.eq("LONG"), cash.short_net_pct))
    counts = {name: int(rows.net_pct.notna().sum()) for name, rows in paid.items()}
    complete = all(rows[[*PAYMENTS, "net_pct"]].notna().all(axis=None) for rows in paid.values())
    result = {**report, "status": "settled" if complete else "incomplete_pricing", "funding_coverage": coverage, "verified_clocks": counts}
    if complete:
        measures, qualified = assess(paid, report["score_floor"])
        result.update({"results": measures, "passes_both_halves_by_regime": qualified,
                       "settled_choices": {name: STUDY.settlement.records(rows, [*FIELDS, *PAYMENTS, "net_pct"]) for name, rows in paid.items()}})
    write_json(OUT, result)
    print("Disjoint calibrated outcomes", result["status"], counts, result.get("passes_both_halves_by_regime"), flush=True)


def run():
    _, parent, _ = TOP.pairs.inputs(TOP.pairs.paper.PLAN)
    expanded = universe.paper.load(parent["metadata"])
    if expanded is None or (calibration := observer.load(expanded["metadata"])) is None:
        raise ValueError("Register both live comparison curves before evaluating the same choices")
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(parent, expanded, calibration)
    if report["revision"] != parent["metadata"]["revision"]:
        raise ValueError("Keep the same original contract selection model on this calendar")
    settle(report, calibration)


if __name__ == "__main__":
    run()
