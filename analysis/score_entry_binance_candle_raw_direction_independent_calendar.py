"""Replay the registered price score on four-hour clocks outside its prior 2026 tests."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_exit_paper as expanded_paper
import score_entry_binance_candle_funded_directional_rescore as closed_inputs
import score_entry_binance_candle_funded_raw_price_direction as model
import score_entry_binance_candle_funded_unrecorded_direction as inventory
import score_entry_binance_candle_joint_direction_shadow as paired_paper
import score_entry_binance_candle_raw_price_direction_paper as paper
from score_entry_net_policy_audit import STATES, TARGET, kst_now
from simulation_review import write_json


TOP, STUDY = inventory.TOP, inventory.STUDY
START = pd.Timestamp("2026-01-01")
OUT = model.OUT.with_stem("score_entry_binance_candle_raw_direction_independent_calendar")
RECEIPTS = OUT.parent / ".cache/binance_raw_direction_independent_calendar_receipts.json"
CLOCK, WINDOW = list(TOP.CLOCK), inventory.prior.WINDOW
STRICT, SEPARATE = "outside_recorded_activity", "outside_price_model_tests"
COST = paper.universe.COSTS
SCORES = ("fixed_side", "fixed_score", "verdict", "probability", "price_up_probability", "price_down_probability", "price_flat_probability")
KEYS = ["signal_at", "contract"]
FIELDS = [*CLOCK, "cohort", "contract", "ticker", "original_side", *SCORES]
PARSE = STUDY.CALIBRATION.history.intervals
CATALOG = paper.ROOT / "history_binance/_symbols.json"


def archived_contracts_match(rows, catalog_path=None):
    """Validate already-sealed pairs, including retired USD-M candle archives."""
    path = CATALOG if catalog_path is None else catalog_path
    catalog = json.loads(path.read_bytes())
    by_ticker = {entry["coin"]: symbol for symbol, entry in catalog.items()}
    for ticker, contract in rows[["ticker", "contract"]].drop_duplicates().itertuples(index=False, name=None):
        if ticker in by_ticker:
            if by_ticker[ticker] != contract:
                return False
        elif (not isinstance(ticker, str) or not ticker.isalnum() or contract in catalog
              or contract != f"{ticker}USDT" or not path.with_name(f"binance_{ticker}_1h.csv").is_file()):
            return False
    return True


def registered_models():
    expanded_parent = joblib.load(TOP.pairs.paper.PLAN)["metadata"]
    expanded = expanded_paper.load(expanded_parent)
    calibration = paper.universe.load(expanded["metadata"])
    joint = paired_paper.load(calibration)["metadata"]
    baseline = paper.baseline.load(joint)
    price = paper.load(baseline)
    if (joint["universe_revision"] != calibration["revision"] or baseline["sources"] != price["metadata"]["sources"]
            or pd.Timestamp(expanded["metadata"]["training_cutoff_kst"]) > START
            or pd.Timestamp(price["metadata"]["training"]["cutoff_kst"]) > START
            or any(expanded["metadata"][key] != price["metadata"][key] for key in COST)):
        raise ValueError("Use the registered forecasts and the same pre-2026 calibration and costs")
    return expanded, baseline, price


def occupied(observed):
    source = model.lag.RETURNS.PRIOR.OUT.read_bytes()
    old = json.loads(source)
    if STUDY.proof_hash(old["sealed_choices"]) != old["seal_sha256"]:
        raise ValueError("The original scored calendars must match their sealed clocks")
    selected = [row for key, rows in old["sealed_choices"].items() if "2026" in key for row in rows]
    used = PARSE(pd.DataFrame(selected))[WINDOW].drop_duplicates()
    if TOP.pairs.paper.DB.is_file():
        with closing(sqlite3.connect(TOP.pairs.paper.DB.as_uri() + "?mode=ro", uri=True)) as db:
            live = db.execute("SELECT DISTINCT fill_at,complete_at FROM calibrated_paper_signal WHERE sealed_at IS NOT NULL").fetchall()
        live = pd.DataFrame(live, columns=WINDOW).apply(pd.to_datetime, format="ISO8601")
        used = pd.concat([used, live], ignore_index=True)
    exact, _, _ = inventory.prior.depth.joint.read_tapes()
    excluded, evidence = inventory.exclusions(exact, observed, output=OUT)
    already_used = inventory.prior.EXCLUSION.merge_windows(used)
    strictly_used = inventory.prior.EXCLUSION.merge_windows(pd.concat([used, excluded], ignore_index=True))
    return already_used, strictly_used, {"directional_plan_sha256": sha256(source).hexdigest(), "known_intervals": evidence}


def reserve(observed, already_used, strictly_used):
    states = STUDY.PAYOFF.funded.market_history(observed, start=START).market_state.dropna()
    clocks = states.loc[START:].rename("market_regime").rename_axis("signal_at").reset_index()
    clocks = clocks.assign(timestamp=clocks.signal_at + STUDY.ROTATION.ENTRY, block_start=clocks.signal_at.dt.to_period("M").dt.start_time)
    clocks["complete_at"] = clocks.timestamp + STUDY.ROTATION.HOLD
    ready = clocks.loc[(clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]

    def group(blocked, name):
        candidates = TOP.balanced.without_overlap(ready, blocked)
        return STUDY.AUDIT.BOOK(candidates.assign(probability=0., ticker=""))[CLOCK].assign(cohort=name)

    strict = group(strictly_used, STRICT)
    strict_and_used = inventory.prior.EXCLUSION.merge_windows(pd.concat([already_used, strict[WINDOW]], ignore_index=True))
    separate = group(strict_and_used, SEPARATE)
    return pd.concat([strict, separate], ignore_index=True).sort_values("timestamp")


def frozen_leaders(clocks, expanded, baseline):
    features = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[CLOCK], since=START,
                                         supplemental=lambda bars: closed_inputs.measurements(bars)[["atr_pct"]])
    return leaders_from_features(features, expanded, baseline)


def leaders_from_features(features, expanded, baseline):
    fields = expanded["metadata"]["features"]
    with threadpool_limits(limits=1):
        submitted = expanded["model"].predict_proba(features[fields])
        rated = features.assign(p_calibrated_long=submitted[:, 1], p_calibrated_short=submitted[:, 2],
                                long_net_pct=np.nan, short_net_pct=np.nan)
        leaders = paper.universe.top_directions(rated)
        offers = model.CAL.contracts(pd.concat(leaders.values(), ignore_index=True))
        return model.lag.RETURNS.forecast_return(offers, np.asarray(baseline["coefficients"]), baseline["mode"])


def frozen_nominations(clocks, expanded, baseline):
    return model.lag.nominate(frozen_leaders(clocks, expanded, baseline))


def score(clocks, expanded, baseline, price):
    named = frozen_nominations(clocks, expanded, baseline)
    with threadpool_limits(limits=1):
        fixed = model.FOUR.top(model.CAL.actions(named), ["probability"])[[*KEYS, "verdict", "probability"]]
        forecast = model.forecast(price["model"], named, paper.METHOD)
    fixed = fixed.rename(columns={"verdict": "fixed_side", "probability": "fixed_score"})
    score_rows = forecast.drop(columns="cohort").merge(fixed, on=KEYS, validate="one_to_one")
    return score_rows.merge(clocks[["signal_at", "cohort"]], on="signal_at", validate="one_to_one").assign(original_side=lambda rows: rows.fixed_side)


def seal(expanded, baseline, price):
    observed = kst_now()
    used, strictly_used, evidence = occupied(observed)
    clocks = reserve(observed, used, strictly_used)
    record = STUDY.settlement.records
    plan = {"clocks": record(clocks, [*CLOCK, "cohort"]), "model_test_exclusions": record(used, WINDOW),
            "strict_exclusions": record(strictly_used, WINDOW)}
    print("Reserved outside the original clocks", clocks.groupby(["cohort", "market_regime"]).size().to_dict(), flush=True)
    if clocks.empty:
        raise ValueError("There are no closed four-hour windows outside the two original calendars")
    scored = score(clocks, expanded, baseline, price)
    plan["forecasts"] = record(scored.sort_values("signal_at"), FIELDS)
    report = {**{key: price["metadata"][key] for key in COST}, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(),
              "revision": expanded["metadata"]["parent_revision"], "expanded_revision": expanded["metadata"]["revision"],
              "raw_price_direction_revision": price["metadata"]["revision"], "fixed_revision": baseline["revision"],
              "sources": evidence, "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
              "scope": "Historical replay with frozen models. The strict cohort avoids all recorded local sample intervals. "
                       "The separate cohort avoids this score's training and original 2026 tests, all sealed paper fills, and the strict cohort. "
                       "Other strategies may have previously used some of the separate cohort. All forecasts were sealed before requesting these receipts."}
    write_json(OUT, report)
    print("Sealed models and clocks", len(scored), "out of", len(clocks), flush=True)
    return report


def verified_plan(report, price, baseline):
    plan = report["plan"]
    if (STUDY.proof_hash(plan) != report["seal_sha256"] or report["raw_price_direction_revision"] != price["metadata"]["revision"]
            or report["fixed_revision"] != baseline["revision"] or any(report[key] != price["metadata"][key] for key in COST)):
        raise ValueError("Only settle the sealed candidate list using its original registered models and costs")
    clocks, rated = (PARSE(pd.DataFrame(plan[key])).sort_values("signal_at") for key in ("clocks", "forecasts"))
    old, strict = (pd.DataFrame(plan[key], columns=WINDOW).apply(pd.to_datetime, format="ISO8601")
                   for key in ("model_test_exclusions", "strict_exclusions"))
    strict_clocks = clocks.loc[clocks.cohort.eq(STRICT)]
    if (not clocks.signal_at.is_unique or not rated.signal_at.is_unique or clocks.timestamp.shift(-1).lt(clocks.complete_at).any()
            or not clocks.timestamp.eq(clocks.signal_at + STUDY.ROTATION.ENTRY).all()
            or not clocks.complete_at.eq(clocks.timestamp + STUDY.ROTATION.HOLD).all()
            or len(TOP.balanced.without_overlap(clocks, old)) != len(clocks)
            or len(TOP.balanced.without_overlap(strict_clocks, strict)) != len(strict_clocks)
            or not pd.MultiIndex.from_frame(rated[[*CLOCK, "cohort"]]).isin(pd.MultiIndex.from_frame(clocks[[*CLOCK, "cohort"]])).all()):
        raise ValueError("Both archives must remain chronological, exact and disjoint from the excluded observations")
    if (not rated[["fixed_score", "probability"]].apply(lambda column: column.between(0., 1.)).all(axis=None)
            or not np.allclose(rated[["price_up_probability", "price_down_probability", "price_flat_probability"]].sum(axis=1), 1., atol=1.e-10, rtol=0.)
            or not rated.verdict.eq(np.where(rated.price_up_probability.ge(rated.price_down_probability), "LONG", "SHORT")).all()):
        raise ValueError("The price direction must agree with the sealed strength on every replayed clock")
    if not archived_contracts_match(rated):
        raise ValueError("The minute quote lookup must resolve every ticker to its sealed USD-M contract")
    return clocks, rated


def settle(report, price, baseline):
    clocks, forecasts = verified_plan(report, price, baseline)
    requested = forecasts.loc[forecasts.cohort.eq(STRICT) | forecasts.probability.ge(TARGET) | forecasts.fixed_score.ge(TARGET)]
    print("Pricing identical contracts at their original clock", len(requested), flush=True)
    settled, coverage = STUDY.settlement.settle(requested.assign(net_pct=np.nan), pd.Timestamp(report["observed_at_kst"]), RECEIPTS)
    paid = settled.loc[settled.long_net_pct.notna() & settled.short_net_pct.notna()]
    verified = model.lag.RETURNS.paid_labels(paid, report["fee_per_side"], report["slippage_per_side"])
    verified = model.price_targets(verified)
    result = {}
    for name, group in clocks.groupby("cohort"):
        result[name] = {}
        for state in ("all", *STATES):
            offered, priced, reserved = (rows.loc[rows.cohort.eq(name) & (state == "all" or rows.market_regime.eq(state))]
                                          for rows in (forecasts, verified, group))
            trial = priced.long_net_pct.where(priced.verdict.eq("LONG"), priced.short_net_pct)
            fixed = priced.long_net_pct.where(priced.fixed_side.eq("LONG"), priced.short_net_pct)
            proofs = paper.cohort_metrics(STUDY.settlement.records(priced.assign(trial_net=trial, fixed_net=fixed),
                ["signal_at", "price_sign", "verdict", "probability", "fixed_side", "fixed_score", "trial_net", "fixed_net"]))
            trial_admitted = int(offered.probability.ge(TARGET).sum())
            fixed_admitted = int(offered.fixed_score.ge(TARGET).sum())
            result[name][state] = {"reserved_clocks": len(reserved), "scored_clocks": len(offered), "priced_clocks": len(priced),
                                   "trial_admitted": trial_admitted, "fixed_admitted": fixed_admitted,
                                   "missing_trial_admissions": trial_admitted - proofs["trial"]["funded_at_55"]["n"],
                                   "missing_fixed_admissions": fixed_admitted - proofs["fixed"]["funded_at_55"]["n"], **proofs}
    status = "settled" if len(paid) == len(requested) else "incomplete_pricing"
    write_json(OUT, {**report, "status": status, "funding_coverage": coverage, "by_calendar": result,
        "new_exact_receipts": STUDY.settlement.records(verified, [*KEYS, "long_net_pct", "short_net_pct", "long_funding_pct", "price_sign"])})
    print(status, {cohort: {arm: state["all"][arm]["funded_at_55"] for arm in ("trial", "fixed")}
                   for cohort, state in result.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal-only", action="store_true")
    opts = parser.parse_args()
    expanded, baseline, price = registered_models()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else seal(expanded, baseline, price)
    if opts.seal_only or report["status"] == "settled":
        verified_plan(report, price, baseline)
    else:
        settle(report, price, baseline)


if __name__ == "__main__":
    main()
