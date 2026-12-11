"""Audit hourly outcome labels and learn their mapping to actual funded four-hour labels."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_top_sides_breakeven as break_even
import score_entry_binance_candle_funded_top_trader_concentration as concentration
import score_entry_binance_marginal_minute as minute
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


REPLAY = concentration.replay
STUDY = REPLAY.archive.STUDY
TOP = REPLAY.archive.top
OUT = REPLAY.OUT.with_stem("score_entry_binance_candle_funded_label_transition")
M = pd.Timedelta(minutes=1)
CLASSES = ("neither", "LONG", "SHORT")
LABELS = ("hourly_label", "delayed_price_label", "funded_label")
MODES = ("original", "hourly_raw", "correct_delay", "correct_delay_and_funding", "funded_by_regime",
         "hourly_calibrated", "calibrated_then_translated", "fitted_directly_to_funding")
KEYS = ["signal_at", "contract"]
HEADS = ["p_long", "p_short"]


def original_heads(offers, settings):
    exact, _, _ = REPLAY.joint.read_tapes()
    extension = json.loads(concentration.extreme.OUT.read_bytes())
    extra = STUDY.CALIBRATION.history.intervals(pd.DataFrame(extension["settled_orders"]))
    prior = pd.concat([exact[KEYS + HEADS], extra[KEYS + HEADS]], ignore_index=True)
    top_raw = TOP.OUT.read_bytes()
    report = json.loads(top_raw)
    plan = joblib.load(TOP.pairs.paper.PLAN)
    metadata = plan["metadata"]
    if (report["revision"] != settings["revision"] or metadata["revision"] != settings["revision"]
            or pd.Timestamp(metadata["training_cutoff_kst"]) != REPLAY.BEFORE_2026):
        raise ValueError("The 2026 raw score must come from the same frozen registration")
    tape = STUDY.CALIBRATION.history.intervals(pd.DataFrame([row for rows in report["settled_arms"].values() for row in rows]))
    top = break_even.original_features(tape, plan)[KEYS + HEADS].drop_duplicates()
    known = offers.loc[~offers.scope.eq("top_sides")].merge(prior, on=KEYS, validate="one_to_one")
    new = offers.loc[offers.scope.eq("top_sides")].merge(top, on=KEYS, validate="one_to_one")
    combined = pd.concat([known, new], ignore_index=True)
    p = combined[HEADS]
    if len(combined) != len(offers) or not np.isfinite(p).all(axis=None) or p.lt(0.).any(axis=None) or p.sum(axis=1).gt(1.+1e-12).any():
        raise ValueError("Each earlier exact outcome needs its original raw joint forecast on the same contract")
    return combined, sha256(top_raw).hexdigest()


def label(long, short):
    return np.select([np.asarray(long) > 0., np.asarray(short) > 0.], [1, 2], default=0)


def quote_keys(offers):
    points = (offers.signal_at, offers.signal_at + pd.Timedelta(hours=4) - M, offers.timestamp, offers.complete_at - M)
    keys = set()
    for times in points:
        days = (times - minute.KST).dt.strftime("%Y-%m-%d")
        keys.update(zip(offers.contract, days))
    return sorted(keys)


def price_labels(offers, settings):
    keys = quote_keys(offers)
    minute.CACHE.mkdir(parents=True, exist_ok=True)
    print("Comparing exact minute endpoints on", len(keys), "Binance contract-days", flush=True)
    quotes, unavailable = {}, []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for key, table, error, source in pool.map(minute.acquire_day, keys):
            if table is None:
                unavailable.append({"contract": key[0], "day": key[1], "error": error})
            else:
                quotes[key] = table

    def at(contract, stamp, field):
        table = quotes.get((contract, (stamp - minute.KST).date().isoformat()))
        if table is None or stamp not in table.index or not table.at[stamp, "volume"] > 0.:
            return np.nan
        return table.at[stamp, field]

    points = ((offers.signal_at, "open"), (offers.signal_at + pd.Timedelta(hours=4) - M, "close"),
              (offers.timestamp, "open"), (offers.complete_at - M, "close"))
    endpoints = pd.DataFrame({field: [at(contract, stamp, side) for contract, stamp in zip(offers.contract, stamps)]
                              for field, (stamps, side) in zip(("zero_entry", "zero_exit", "delayed_entry", "delayed_exit"), points, strict=True)},
                             index=offers.index)
    available = np.isfinite(endpoints).all(axis=1) & endpoints.gt(0.).all(axis=1)
    paid = offers.loc[available]
    quotes_used = endpoints.loc[available]
    moves = {}
    for model, (start, finish) in (("hourly", ("zero_entry", "zero_exit")), ("delayed", ("delayed_entry", "delayed_exit"))):
        for side in ("LONG", "SHORT"):
            _, moves[f"{model}_{side.lower()}"] = entry_returns(pd.Series(side, index=paid.index), quotes_used[start], quotes_used[finish])
    basis = pd.DataFrame(moves, index=paid.index)
    long_funding = paid.long_net - basis.delayed_long
    short_funding = paid.short_net - basis.delayed_short
    slip = settings["slippage_per_side"]
    exact = np.isclose(-long_funding * (1 + slip) / (1 - slip), short_funding, rtol=0., atol=1e-7)
    matched = paid.loc[exact].join(basis.loc[exact]).join(quotes_used.loc[exact]).assign(long_funding_pct=long_funding.loc[exact])
    matched = matched.assign(hourly_label=label(matched.hourly_long, matched.hourly_short),
                             delayed_price_label=label(matched.delayed_long, matched.delayed_short),
                             funded_label=label(matched.long_net, matched.short_net))
    coverage = {"required_contract_days": len(keys), "unavailable_contract_days": unavailable, "offers": len(offers),
                "no_exact_minute_endpoints": int((~available).sum()), "unreconciled_funding_pairs": int((~exact).sum()),
                "matched": len(matched)}
    print("Matched paid label basis", coverage, flush=True)
    return matched, coverage


def matrix(before, after):
    counts = np.zeros((3, 3), dtype=float)
    np.add.at(counts, (before.to_numpy(), after.to_numpy()), 1.)
    return counts


def transition(past, target, *, regime):
    prior = matrix(past.hourly_label, past[target]) + np.eye(3) * MIN_CALIBRATION
    pooled = prior / prior.sum(axis=1, keepdims=True)
    tables = {"pooled": pooled}
    if regime:
        for state, rows in past.groupby("market_regime"):
            local = matrix(rows.hourly_label, rows[target]) + pooled * MIN_CALIBRATION
            tables[state] = local / local.sum(axis=1, keepdims=True)
    return tables


def revised(rows, p):
    long, short = p[:, 1], p[:, 2]
    left = long >= short
    return rows.assign(p_calibrated_long=long, p_calibrated_short=short, probability=np.maximum(long, short),
                       verdict=np.where(left, "LONG", "SHORT"), net_pct=rows.long_net.where(left, rows.short_net))


def calibrated_probabilities(past, rows, target):
    def design(frame):
        return np.column_stack([np.ones(len(frame)), *[frame.market_regime.eq(state) for state in REPLAY.STATES]])

    training, current = (frame.assign(p_calibrated_long=frame.p_long, p_calibrated_short=frame.p_short)
                         for frame in (past, rows))
    if target == "hourly":
        training = training.assign(long_net=training.hourly_long, short_net=training.hourly_short)
    then, now = (design(frame) for frame in (training, current))
    fit = REPLAY.joint.fit_columns(training, then, then)
    result = REPLAY.joint.predict_columns(current, fit, now, now)
    return REPLAY.joint.prior_probabilities(result), fit.tolist()


def forecasts(past, rows):
    if len(past) < MIN_CALIBRATION:
        raise ValueError("The transition table needs earlier exact labels")
    raw = rows[HEADS].to_numpy()
    distributions = np.column_stack([np.maximum(0., 1. - raw.sum(axis=1)), raw])
    results = {"original": rows, "hourly_raw": revised(rows, distributions)}
    tables = {}
    for name, target, regime in (("correct_delay", "delayed_price_label", False), ("correct_delay_and_funding", "funded_label", False),
                                 ("funded_by_regime", "funded_label", True)):
        fitted = transition(past, target, regime=regime)
        correction = np.stack([fitted.get(state, fitted["pooled"]) for state in rows.market_regime])
        adjusted = np.einsum("ij,ijk->ik", distributions, correction)
        results[name] = revised(rows, adjusted)
        tables[name] = {state: model.tolist() for state, model in fitted.items()}
    with threadpool_limits(limits=1):
        hourly, proxy_fit = calibrated_probabilities(past, rows, "hourly")
        funded, exact_fit = calibrated_probabilities(past, rows, "funded")
    conversion = np.stack([tables["funded_by_regime"].get(state, tables["funded_by_regime"]["pooled"])
                           for state in rows.market_regime])
    results.update({"hourly_calibrated": revised(rows, hourly), "calibrated_then_translated": revised(rows, np.einsum("ij,ijk->ik", hourly, conversion)),
                    "fitted_directly_to_funding": revised(rows, funded)})
    tables["proxy_calibration_coefficients"] = proxy_fit
    tables["direct_funding_coefficients"] = exact_fit
    return results, tables


def summary(rows):
    picked = np.where(rows.verdict.eq("LONG"), 1, 2)
    return {"positions": len(rows),
            "changed_due_to_delay": int(rows.hourly_label.ne(rows.delayed_price_label).sum()),
            "changed_due_to_funding_at_delayed_prices": int(rows.delayed_price_label.ne(rows.funded_label).sum()),
            "hourly_vs_exact_total_changes": int(rows.hourly_label.ne(rows.funded_label).sum()),
            "original_direction_wins": {name: int(rows[name].eq(picked).sum()) for name in LABELS},
            "hourly_to_delayed_counts": matrix(rows.hourly_label, rows.delayed_price_label).astype(int).tolist(),
            "hourly_to_funded_counts": matrix(rows.hourly_label, rows.funded_label).astype(int).tolist()}


def run():
    offers, settings, sources = concentration.candidates()
    scores, top_proof = original_heads(offers, settings)
    paired, coverage = price_labels(scores, settings)
    prior = paired.loc[paired.scope.eq("prior")]
    training = prior.loc[(prior.complete_at + REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(REPLAY.BEFORE_2025)]
    earlier = prior.loc[prior.signal_at.ge(REPLAY.BEFORE_2025)]
    if not (prior.complete_at + REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(REPLAY.BEFORE_2026).all():
        raise ValueError("The 2026 corrections must use only settled prior labels")
    earlier_prediction, early_tables = forecasts(training, earlier)
    rules = REPLAY.choose_rules(earlier_prediction)
    held = paired.loc[~paired.scope.eq("prior")]
    corrected, later_tables = forecasts(prior, held)
    evaluation = {scope: REPLAY.evaluate(rows, {name: values.loc[rows.index] for name, values in corrected.items()}, rules)
                  for scope, rows in held.groupby("scope")}
    if set(evaluation) != {"top_sides", "disjoint_archive"}:
        raise ValueError("Two independent 2026 price calendars are required")
    results = [name for name in (*MODES, "earlier_selected") if all(
        (item["earlier_selected"] if name == "earlier_selected" else item["fixed"][name])["passes_score_win_and_profit"]
        for item in evaluation.values())]
    by_period = {}
    for (year, scope), rows in paired.groupby([paired.signal_at.dt.year, "scope"]):
        by_period[f"{year}/{scope}"] = {**summary(rows), "at_original_55": summary(rows.loc[rows.probability.ge(TARGET)]),
                                       "by_regime": {state: summary(data)
                                                                      for state, data in rows.groupby("market_regime")}}
    receipts = paired[["signal_at", "scope", "contract", "verdict", "probability", *LABELS, "zero_entry", "zero_exit", "delayed_entry", "delayed_exit",
                       "hourly_long", "hourly_short", "delayed_long", "delayed_short",
                       "long_funding_pct", "long_net", "short_net"]].assign(signal_at=paired.signal_at.map(pd.Timestamp.isoformat))
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "sources": {**sources, "raw_top_sides_sha256": top_proof},
                     "class_order": CLASSES, "coverage": coverage, "label_changes": by_period, "label_receipts": receipts.to_dict("records"),
                     "fit": {"before_2025": {"last_exit_kst": training.complete_at.max().isoformat(), "tables": early_tables},
                             "before_2026": {"last_exit_kst": prior.complete_at.max().isoformat(), "tables": later_tables}},
                     "prior_rules": rules, "results": evaluation, "passes_both_samples": results,
                     "protocol": "Compare the first-minute open and final-minute close of the original hourly proxy with a five-minute "
                                 "delayed entry and a full four-hour hold. Fees and slippage apply to both. Reconcile the difference between "
                                 "the paid long and short receipts and the independently calculated delayed-price payoffs as signed funding. "
                                 "Fit prior-only mappings from the observed hourly outcome classes to the delayed-price or paid outcome classes. "
                                 "Apply the mappings to published raw and earlier calibrated hourly forecast probabilities and compare a direct "
                                 "funded-label calibration on the same observations. Choose any regime policy on out-of-time "
                                 "2025 forecasts and evaluate unchanged costs on the two existing disjoint 2026 calendars."})
    print("Hourly label changes by period", {key: (item["changed_due_to_delay"], item["changed_due_to_funding_at_delayed_prices"])
                                             for key, item in by_period.items()}, "robust models", results, flush=True)


if __name__ == "__main__":
    run()
