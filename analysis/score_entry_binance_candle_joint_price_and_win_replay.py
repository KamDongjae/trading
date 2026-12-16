"""Validate the earlier-only joint head on the third, separately reserved calendar."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_joint_price_and_win as joint
import score_entry_binance_candle_raw_direction_independent_calendar as reference
from score_entry_net_policy_audit import STATES, TARGET, kst_now
from simulation_review import write_json


OUT = joint.OUT.with_stem("score_entry_binance_candle_joint_price_and_win_replay")
RECEIPTS = OUT.parent / ".cache/binance_joint_price_and_win_replay_receipts.json"
RAW, STUDY, PARSE = joint.raw, reference.STUDY, reference.PARSE
FIELDS = [*reference.FIELDS, *(f"{name}_{field}" for name in joint.VARIANTS for field in ("verdict", "probability"))]
RECEIPT_FIELDS = [*reference.KEYS, "long_net_pct", "short_net_pct", "long_funding_pct", "price_sign"]


def sources():
    _, baseline, price = reference.registered_models()
    book_bytes, training_bytes = reference.OUT.read_bytes(), joint.OUT.read_bytes()
    book, training = json.loads(book_bytes), json.loads(training_bytes)
    if book["status"] != "settled" or training["status"] != "historical_validation" or training["fit"] != price["metadata"]["training"]:
        raise ValueError("Use the exact funded held windows and the same earlier-only training clocks")
    if any(book[key] != training[key] for key in reference.COST):
        raise ValueError("The predeclared joint heads must face the same four-hour execution and funding costs")
    _, quotes = reference.verified_plan(book, price, baseline)
    saved = joblib.load(joint.MODEL_PATH)
    if saved["fit"] != training["fit"] or sha256(saved["model_bytes"]).hexdigest() != training["model_sha256"]:
        raise ValueError("Do not refit the earlier joint distribution on its validation outcomes")
    labels = {"earlier_joint_report_sha256": sha256(training_bytes).hexdigest(),
              "reference_quotes_sha256": sha256(book_bytes).hexdigest()}
    return quotes, book, training, joblib.load(BytesIO(saved["model_bytes"])), labels


def seal(quotes, book, training, fitted, labels):
    use = quotes[[*reference.CLOCK, "contract", "ticker", "verdict", "cohort"]]
    features = STUDY.FRESH.score_features(use, use.iloc[:0][reference.CLOCK], since=reference.START,
        supplemental=lambda bars: reference.closed_inputs.measurements(bars)[["atr_pct"]])
    keys = pd.MultiIndex.from_frame(quotes[reference.KEYS])
    closed = features.set_index(reference.KEYS)
    if not closed.index.is_unique or not keys.is_unique:
        raise ValueError("Each clock and nominated contract need one closed feature row")
    closed = closed.reindex(keys)
    required = [*RAW.PRICE_INPUTS, *RAW.COST_INPUTS]
    if not np.isfinite(closed[required]).all(axis=None):
        raise ValueError("Each unchanged nomination must reconstruct its own closed inputs")
    scored = quotes.set_index(reference.KEYS)
    with threadpool_limits(limits=1):
        for name in joint.VARIANTS:
            estimate = joint.forecast(fitted, closed, name)
            scored[[f"{name}_verdict", f"{name}_probability"]] = estimate[["verdict", "probability"]].to_numpy()
    plan = STUDY.settlement.records(scored.reset_index(), FIELDS)
    report = {**{key: book[key] for key in ("revision", "expanded_revision", *reference.COST)},
              "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": labels,
              "original_calendar_sha256": book["seal_sha256"], "joint_model_sha256": training["model_sha256"],
              "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "earlier_rules": training["rules_from_2025"],
              "scope": "Retain every contract and clock from the prior model-disjoint calendar. New joint scores are locked before "
                       "requesting additional receipts. Earlier exact receipts only settle the same already sealed actions. "
                       "The 55-point comparisons describe this holdout; only rules selected in 2025 are candidates for promotion."}
    write_json(OUT, report)
    print("Sealed joint distributions on unchanged contracts", len(scored), flush=True)
    return report


def verified_plan(report, quotes, labels):
    if report["sources"] != labels or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]:
        raise ValueError("The challenger scores and comparison receipts must remain sealed")
    scored = PARSE(pd.DataFrame(report["plan"])).sort_values("signal_at").reset_index(drop=True)
    if STUDY.settlement.records(scored, reference.FIELDS) != STUDY.settlement.records(quotes, reference.FIELDS):
        raise ValueError("No score or admitted trade may change the underlying contract or clock")
    return scored


def settle(report, scored, book, *, output=OUT, receipts=RECEIPTS):
    variants = tuple(report.get("variants", joint.VARIANTS))
    existing = pd.DataFrame(book["new_exact_receipts"])
    existing["signal_at"] = pd.to_datetime(existing.signal_at, format="ISO8601")
    unpriced = ~pd.MultiIndex.from_frame(scored[reference.KEYS]).isin(pd.MultiIndex.from_frame(existing[reference.KEYS]))
    offered = scored.loc[unpriced & scored[[f"{name}_probability" for name in variants]].max(axis=1).ge(TARGET)]
    print("Reusing", len(existing), "original exact receipts and requesting", len(offered), "additional exact valuations", flush=True)
    settled, coverage = STUDY.settlement.settle(offered.assign(net_pct=np.nan), pd.Timestamp(report["observed_at_kst"]), receipts)
    exact = settled.loc[settled.long_net_pct.notna() & settled.short_net_pct.notna()]
    labeled = RAW.price_targets(RAW.lag.RETURNS.paid_labels(exact, report["fee_per_side"], report["slippage_per_side"]))
    full = pd.concat([existing, labeled[RECEIPT_FIELDS]], ignore_index=True)
    merged = scored.merge(full, on=reference.KEYS, how="left", validate="one_to_one")
    by_calendar, qualified = {}, {}
    for cohort, group in merged.groupby("cohort"):
        reports = by_calendar[cohort] = {}
        for state in ("all", *STATES):
            sample = group if state == "all" else group.loc[group.market_regime.eq(state)]
            state_report = reports[state] = {}
            rule = report["earlier_rules"].get(state)
            for name in variants:
                estimated = sample.assign(trial_side=sample[f"{name}_verdict"], trial_score=sample[f"{name}_probability"])
                evaluated = estimated.loc[estimated.price_sign.notna()].copy()
                evaluated["trial_net"] = evaluated.long_net_pct.where(evaluated.trial_side.eq("LONG"), evaluated.short_net_pct)
                evaluated["fixed_net"] = evaluated.long_net_pct.where(evaluated.verdict.eq("LONG"), evaluated.short_net_pct)
                view = evaluated.assign(fixed_side=evaluated.verdict, fixed_score=evaluated.probability,
                                        verdict=evaluated.trial_side, probability=evaluated.trial_score)
                rows = STUDY.settlement.records(view, ["signal_at", "price_sign", "verdict", "probability", "fixed_side", "fixed_score", "trial_net", "fixed_net"])
                evidence = reference.paper.cohort_metrics(rows)
                admissions = {side: int((estimated.trial_score.ge(TARGET) & estimated.trial_side.eq(side)).sum()) for side in ("LONG", "SHORT")}
                state_report[name] = {"admitted_by_side": admissions, "missing_admissions_at_55": sum(admissions.values()) - evidence["trial"]["funded_at_55"]["n"],
                                      "paid_by_side_at_55": {side: RAW.FOUR.metric(view.loc[view.verdict.eq(side) & view.probability.ge(TARGET)].assign(net_pct=lambda values: values.trial_net))
                                                            for side in ("LONG", "SHORT")},
                                      "groups_before_funding": {side: int(estimated.trial_side.eq(side).sum()) for side in ("LONG", "SHORT")},
                                      "max_score_by_side": {side: (float(estimated.loc[estimated.trial_side.eq(side), "trial_score"].max())
                                                                   if estimated.trial_side.eq(side).any() else None) for side in ("LONG", "SHORT")}, **evidence}
                if rule and rule.split("/")[0] == name:
                    cut = float(rule.split("/")[1])
                    proof = reference.paper.entry_policy.proof(rows, cut)
                    complete = int(estimated.trial_score.ge(cut).sum()) == proof["verified_clocks"]
                    qualified.setdefault(cohort, {})[state] = {**proof, "passes": bool(complete and proof["passes"])}
    status = "settled" if len(exact) == len(offered) else "incomplete_pricing"
    write_json(output, {**report, "status": status, "reused_exact_receipts": len(existing), "funding_coverage": coverage,
                     "new_exact_receipts": STUDY.settlement.records(labeled, RECEIPT_FIELDS), "by_calendar": by_calendar,
                     "earlier_rule_confirmation": qualified})
    print(status, {cohort: {name: (item["admitted_by_side"], item["trial"]["funded_at_55"])
                             for name, item in states["all"].items()} for cohort, states in by_calendar.items()}, flush=True)


def main():
    quotes, book, training, fitted, labels = sources()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else seal(quotes, book, training, fitted, labels)
    scored = verified_plan(report, quotes, labels)
    if report["status"] != "settled":
        settle(report, scored, book)


if __name__ == "__main__":
    main()
