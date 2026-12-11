"""Apply the published pre-fill guards to the newly funded top-side candidates."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_prefill_veto as prefill
import score_entry_binance_candle_funded_top_sides as top
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


STUDY = top.STUDY
OUT = top.OUT.with_stem("score_entry_binance_candle_funded_top_sides_prefill")
CONTEXT = ["market_regime", "verdict"]


def inputs(book, archived):
    if (book["status"] != "settled" or STUDY.proof_hash(book["sealed_arms"]) != book["seal_sha256"]
            or any(book[key] != archived[key] for key in (*top.pairs.TIMINGS, "score_floor"))
            or archived["fixed_cuts"] != prefill.FIXED_CUTS or archived["prior_quantile"] != prefill.PRIOR_QUANTILE
            or archived["prefill_closed_minutes"] != prefill.BAR_COUNT or archived["market_contract"] != prefill.MARKET):
        raise ValueError("The new books must use the same exact quotes, fees and published pre-fill procedure")
    scopes = []
    for side, records in book["settled_arms"].items():
        fields = [{key: row[key] for key in top.FIELDS} for row in records]
        if fields != book["sealed_arms"][side]:
            raise ValueError("The later settlement must retain the original contract and side")
        scoped = STUDY.CALIBRATION.history.intervals(pd.DataFrame(records))
        if not np.allclose(scoped.net_pct, scoped[f"{side.lower()}_net_pct"], rtol=0., atol=1e-10):
            raise ValueError("The pre-fill gate must retain the verified four-hour and funding outcome")
        scopes.append(scoped.loc[scoped.probability.ge(TARGET)])
    test = pd.concat(scopes, ignore_index=True).sort_values("timestamp", ignore_index=True)
    final_2025 = STUDY.ORIGIN.BEFORE_2026
    rated = pd.DataFrame(archived["rated"])
    for field in ("signal_at", "timestamp", "complete_at", "last_feature_close"):
        rated[field] = pd.to_datetime(rated[field], format="ISO8601")
    rated["block_start"] = rated.signal_at.dt.to_period("M").dt.start_time
    train = rated.loc[rated.complete_at.lt(final_2025)]
    if (len(train) != archived["training_clocks"] or train.complete_at.max().isoformat() != archived["last_training_settlement_kst"]
            or not train.last_feature_close.lt(train.timestamp).all() or not test.signal_at.ge(final_2025).all()):
        raise ValueError("Pre-fill calibration must be settled in 2025 and observed before every fill")
    cuts = {field: prefill.stress.causal.prior_context_quantiles(train, field, prefill.PRIOR_QUANTILE) for field in prefill.FIXED_CUTS}
    for field, table in cuts.items():
        expected = archived["prior_cutoffs"][field]
        if set(expected) != {"/".join(key) for key in table} or any(
                expected["/".join(key)] != value for key, value in table.items()):
            raise ValueError("The previous context thresholds must reproduce from 2025 before testing")
    reported = pd.DataFrame(archived["rated"] + archived["missing"])
    used = reported[["timestamp", "complete_at"]].apply(lambda column: pd.to_datetime(column, format="ISO8601"))
    extra = top.balanced.without_overlap(test, used)
    return test.assign(outside_prior_prefill=test.index.isin(extra.index)), train, cuts


def baseline_metrics(rows, cuts):
    result = prefill.audit(rows, cuts)
    available = rows.loc[rows.last_feature_close.notna()]
    for name, keep in prefill.policy_masks(available, cuts).items():
        chosen = available.loc[keep]
        result["policies"][name]["rejected"] = STUDY.AUDIT.quality(available.loc[~keep])
        result["policies"][name]["against_all"] = {
            "net_delta_pct": float(chosen.net_pct.sum() - available.net_pct.sum()),
            "severe_losses_avoided": int(available.net_pct.le(prefill.stress.LIQUIDITY.LOSS).sum()
                                         - chosen.net_pct.le(prefill.stress.LIQUIDITY.LOSS).sum())}
        result["policies"][name]["passed_minimum_55_profit_and_omissions"] = (
            len(available) == len(rows) and STUDY.frontier.robust_at_cost(chosen))
        result["policies"][name]["score_order"] = score_win_order(chosen, "probability", ("block_start",))
    return result


def choose_guards(history, cuts):
    rules = {}
    for context, group in history.groupby(CONTEXT):
        choices = []
        for name, keep in prefill.policy_masks(group, cuts).items():
            selected = group.loc[keep]
            if not STUDY.frontier.robust_at_cost(selected) or not STUDY.concordance(selected)["ordering_supported"]:
                continue
            result = prefill.compare(group, selected)
            deltas = [value["net_delta_pct"] for value in result["omit_each_month"].values()]
            if result["delta_net_pct"] > 0. and all(value >= 0. for value in deltas):
                choices.append((min(deltas), len(selected), name))
        if choices:
            _, count, name = max(choices)
            rules[context] = {"rule": name, "settled_prior_positions": count}
    return rules


def prior_guard_book(rows, rules, cuts):
    chosen = []
    for context, group in rows.loc[rows.last_feature_close.notna()].groupby(CONTEXT):
        if context in rules:
            chosen.append(group.loc[prefill.policy_masks(group, cuts)[rules[context]["rule"]]])
    candidate = pd.concat(chosen).sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True]) if chosen else rows.iloc[:0]
    position = candidate.drop_duplicates("signal_at")
    return {"portfolio": STUDY.AUDIT.quality(position),
            "passed_minimum_55_profit_and_omissions": STUDY.frontier.robust_at_cost(position)}


def run():
    book, prior = (path.read_bytes() for path in (top.OUT, prefill.OUT))
    source, historical = json.loads(book), json.loads(prior)
    tape, earlier, cuts = inputs(source, historical)
    rules = choose_guards(earlier, cuts)
    rated, coverage = prefill.acquire(tape)
    timed = rated.loc[rated.last_feature_close.notna()]
    if not timed.last_feature_close.lt(timed.timestamp).all():
        raise ValueError("No input candle can reach the window used for filling or funding")
    results = {}
    for name, group in (("all_top_side_candidates", rated), ("outside_prior_prefill", rated.loc[rated.outside_prior_prefill])):
        results[name] = {"before_entry_rules_from_2025": prior_guard_book(group, rules, cuts),
                         "by_regime_side": {"/".join(key): baseline_metrics(subset, cuts) for key, subset in group.groupby(CONTEXT)}}
    rated = rated.assign(last_feature_close=rated.last_feature_close.map(lambda at: at.isoformat() if pd.notna(at) else None))
    fields = [*top.FIELDS, "net_pct", "last_feature_close", *prefill.FIXED_CUTS, "outside_prior_prefill", "missing_prefill"]
    write_json(OUT, {**{key: source[key] for key in (*top.pairs.TIMINGS, "revision", "score_floor")},
                     "observed_at_kst": kst_now().isoformat(), "top_sides_sha256": sha256(book).hexdigest(),
                     "published_prefill_sha256": sha256(prior).hexdigest(), "prefill_quote_coverage": coverage,
                     "prior_guards_by_regime_side": {"/".join(key): item for key, item in rules.items()}, "results": results,
                     "rated_candidates": STUDY.settlement.records(rated, fields),
                     "protocol": ("Keep both the pre-selected calibrated direction and original four-hour outcome unchanged. "
                                  "Apply the previously published four closed one-minute guards and 2025 thresholds. Remove any "
                                  "clock that overlaps an interval from the prior pre-fill study for the separate holdout. "
                                  "Compare counts at the original score, report omission tests, and choose adaptive guards from "
                                  "robust funded 2025 rule results only. Mixed-side allocations take at most one position per clock.")})
    print(f"Verified pre-fill candles for {len(timed)}/{len(rated)} above-floor candidates", flush=True)


if __name__ == "__main__":
    run()
