"""Repeat the frozen follow-through forecast on the remaining four-hour candidate clocks."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_trend_followthrough_replay as trend
import score_entry_binance_candle_raw_short_paper as raw_short
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


BASE, REF, STUDY, cross = trend.BASE, trend.REF, trend.STUDY, trend.cross
nominee, rank = trend.nominee, trend.nominee.rank
OUT = trend.OUT.with_stem("score_entry_binance_candle_followthrough_extension")
PROXY = OUT.parent / ".cache/binance_followthrough_extension_proxy.json"
RECEIPTS = OUT.parent / ".cache/binance_followthrough_extension_receipts.json"
FORECAST_FIELDS = [*cross.FIELDS, "prefill_price_up", "prefill_price_down", "signed_strength"]


def remaining(reports, reserved):
    pooled = REF.PARSE(pd.DataFrame([row for report in reports[-2:] for row in report["plan"]["pooled"]]))
    eligible = pooled.loc[pooled.signal_at.ge(REF.START) & ~pooled.signal_at.isin(reserved.signal_at)]
    candidates = eligible.loc[eligible.probability.ge(rank.RAW_SUPPORT)].copy()
    clocks = candidates[REF.CLOCK].drop_duplicates().sort_values("timestamp")
    if (not clocks.signal_at.is_unique or candidates.duplicated(REF.KEYS).any() or clocks.timestamp.shift(-1).lt(clocks.complete_at).any()
            or len(cross.dense.windows.separate_from(clocks, reserved[REF.WINDOW])) != len(clocks)):
        raise ValueError("Every extension window must be distinct and outside the earlier follow-through test")
    return candidates.sort_values(REF.KEYS).reset_index(drop=True), clocks


def attach(old, plan, exact):
    rows = rank.nomination.settle_choices(plan, exact)
    return pd.concat([old, rows], ignore_index=True).sort_values(REF.KEYS).reset_index(drop=True)


def closed_calibration_inputs(plan):
    fields = list(BASE.TECHNICAL)
    missing = plan[fields].isna().any(axis=1)
    if not missing.any():
        return plan
    selected = plan.loc[missing, [*REF.CLOCK, "contract", "ticker"]]
    observed = STUDY.FRESH.score_features(selected, selected.iloc[:0][REF.CLOCK], since=REF.START)
    indexed = plan.set_index(REF.KEYS)
    indexed[fields] = indexed[fields].fillna(observed.set_index(REF.KEYS)[fields])
    if indexed[fields].isna().any(axis=None):
        raise ValueError("Each reserved nominee needs its strictly prior closed calibration inputs")
    return indexed.reset_index()


def score(book, rows):
    proxy = pd.DataFrame(rows)
    proxy["signal_at"] = pd.to_datetime(proxy.signal_at, format="ISO8601")
    proxy = book[REF.KEYS].merge(proxy, on=REF.KEYS, how="left", validate="one_to_one")
    if proxy[list(trend.METHODS)].isna().any(axis=None):
        raise ValueError("Every original or additional contract must have a frozen forecast")
    with threadpool_limits(limits=2):
        arms, calibration = nominee.evaluate(nominee.attach_prior(book), proxy, methods=trend.METHODS)
    return arms, calibration


def freeze(old, reserved, parent, reports, prior, hashes, costs):
    plan, clocks = remaining(reports, reserved)
    plan = closed_calibration_inputs(plan)
    initial = rank.nomination.receipts.distinct_receipts(*reports)
    book = attach(old, plan, cross.depth.leaders.receipt_rows(initial))
    proof = trend.forecasts(book, pd.concat([reserved[REF.CLOCK], clocks], ignore_index=True), parent, hashes, cache=PROXY)
    if proof["training"] != prior["proof"]["training"]:
        raise ValueError("The extension cannot change any early training cohort or model support")
    arms, calibration = score(book, proof["proxy_forecasts"])
    values = prior["proof"]["calibration"]
    fit_fields = ("calibration_contracts", "calibration_first_signal_kst", "calibration_last_settlement_kst")
    if (any(calibration[key] != values[key] for key in fit_fields)
            or calibration["calibration_last_settlement_kst"] >= calibration["test_first_signal_kst"]):
        raise ValueError("Use the original earlier exact calibration without new quotes")
    sealed = {}
    for method, rows in arms.items():
        old_scores = REF.PARSE(pd.DataFrame(prior["proof"]["forecasts"][method]))
        anchor = rows.loc[~rows.signal_at.isin(plan.signal_at)].sort_values(REF.KEYS).reset_index(drop=True)
        original = old_scores.sort_values(REF.KEYS).reset_index(drop=True)
        rates = ["probability", "prefill_price_up", "prefill_price_down", "signed_strength"]
        if (not original[[*REF.KEYS, "verdict"]].equals(anchor[[*REF.KEYS, "verdict"]])
                or not np.allclose(original[rates], anchor[rates], atol=1.e-10, rtol=0.)):
            raise ValueError("Reproduce the originally published forecasts before pricing the extension")
        sealed[method] = cross.RECORD(rows.loc[rows.signal_at.isin(plan.signal_at)], FORECAST_FIELDS)
    frozen = {"plan": cross.RECORD(plan, rank.nomination.FIELDS), "proxy_forecasts": proof["proxy_forecasts"], "forecasts": sealed,
              "training": proof["training"], "calibration": calibration}
    report = {**costs, "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
              "frozen": frozen, "seal_sha256": STUDY.proof_hash(frozen), "extension_clock_count": len(clocks)}
    write_json(OUT, report)
    return report


def robustness(control, trial):
    combined = trial.assign(delta=trial.net_pct - control.net_pct, price_gain=trial.direction_hit.astype(int) - control.direction_hit.astype(int),
                            loss_gain=control.net_pct.le(0.).astype(int) - trial.net_pct.le(0.).astype(int))
    totals = {}
    for cohort, rows in combined.groupby("cohort"):
        delta_by_month = rows.groupby("block_start")[["delta", "price_gain", "loss_gain"]].sum()
        sums = delta_by_month.sum()
        totals[cohort] = {"without_best_switch_pct_points": float(rows.delta.sum() - rows.delta.clip(lower=0.).max()),
            "omit_each_month": {month.isoformat(): {"net_delta_pct_points": float(sums.delta - item.delta),
                "price_hits_added": int(sums.price_gain - item.price_gain), "losses_avoided": int(sums.loss_gain - item.loss_gain)}
                for month, item in delta_by_month.iterrows()}}
    return totals


def registered_short(plan, receipts, parent_revision):
    registration = raw_short.load(parent_revision)
    if registration is None:
        return None
    side, state, cut = (registration[key] for key in ("side", "regime", "cut"))
    settled = rank.nomination.settle_choices(plan, receipts)
    raw = settled.loc[settled.market_regime.eq(state) & settled.verdict.eq(side)]
    return {"revision": registration["revision"], "mode": registration["mode"], "side": side, "regime": state, "cut": cut,
            "by_calendar": {cohort: BASE.history.evaluate(raw.loc[raw.cohort.eq(cohort)], side, cut)
                            for cohort in sorted(settled.cohort.unique())}}


def main():
    old, reserved, parent, costs, hashes = nominee.source_book()
    reports, _, _, _ = rank.source_reports()
    initial = trend.OUT.read_bytes()
    prior = json.loads(initial)
    if prior["sources"] != hashes or STUDY.proof_hash(prior["proof"]) != prior["proof_sha256"]:
        raise ValueError("Only extend the verified follow-through study")
    hashes = {**hashes, "trend_followthrough_sha256": sha256(initial).hexdigest()}
    saved = json.loads(OUT.read_bytes()) if OUT.is_file() else freeze(old, reserved, parent, reports, prior, hashes, costs)
    frozen = saved["frozen"]
    if saved["sources"] != hashes or STUDY.proof_hash(frozen) != saved["seal_sha256"]:
        raise ValueError("Preserve the original model and exact extension prices on every retry")
    plan = REF.PARSE(pd.DataFrame(frozen["plan"]))
    carried = rank.nomination.receipts.distinct_receipts(*reports, saved)
    if saved["status"] in {"priced", "settled"}:
        exact, coverage, added = cross.depth.leaders.receipt_rows(carried), saved["funding_coverage"], []
    else:
        exact, coverage, added = cross.depth.price_plans(saved, {"extension": plan}, carried, all_choices=True, cache=RECEIPTS)
    receipts = [*saved.get("new_exact_receipts", []), *added]
    coverage = {**coverage, "new_exact": len(receipts),
                "reused_exact": coverage["required_contract_clocks"] - coverage["missing_exact"] - len(receipts)}
    report = {**saved, "status": "priced" if not coverage["missing_exact"] else "incomplete_pricing", "funding_coverage": coverage,
              "new_exact_receipts": receipts,
              "scope": "Apply the frozen follow-through model and exact 2025 calibration to the remaining disjoint 2026 nomination clocks. "
                       "Verify the original five-minute entry delay, four-hour hold, fees, slippage and funding for both directions."}
    if saved["status"] != "settled":
        write_json(OUT, report)
    if coverage["missing_exact"]:
        print("Missing exact extension receipts", coverage["missing_exact"], flush=True)
        return
    rated, _ = score(attach(old, plan, exact), frozen["proxy_forecasts"])
    extended = {name: frame.loc[frame.signal_at.isin(plan.signal_at)] for name, frame in rated.items()}
    if any(cross.RECORD(rows, FORECAST_FIELDS) != frozen["forecasts"][name] for name, rows in extended.items()):
        raise ValueError("The four-hour receipts cannot change the sealed extension forecasts")
    outcomes = nominee.verify(extended)
    adaptive = nominee.adaptive_replay(extended[trend.METHODS[0]], extended[trend.METHODS[-1]])
    chronological = nominee.adaptive_replay(extended[trend.METHODS[0]], extended[trend.METHODS[-1]], use_earlier_same_calendar=True)
    checks = {name: robustness(extended[trend.METHODS[0]], rows) for name, rows in extended.items() if name != trend.METHODS[0]}
    independent = {"by_method": outcomes, "robustness": checks, "adaptive_replay": adaptive, "adaptive_rolling_earlier_settlements": chronological,
                   "registered_raw_short": registered_short(plan, exact, parent["metadata"]["revision"])}
    write_json(OUT, {**report, "status": "settled", "independent": independent, "independent_sha256": STUDY.proof_hash(independent)})
    for calendar, row in outcomes[trend.METHODS[-1]].items():
        print(calendar, row["paired_price_direction"]["all"]["more_correct_directions"],
              round(row["paired_price_direction"]["all"]["net_delta_pct_points"], 2), flush=True)


if __name__ == "__main__":
    main()
