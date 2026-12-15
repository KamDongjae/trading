"""Test whether prior downside on the same four-hour horizon improves funded entry selection."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import score_entry_binance_candle_funded_empirical_range as market
import score_entry_binance_candle_funded_score_order_gate as published
import score_entry_binance_candle_funded_session_admission as admission
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, COSTS = admission.AUDIT, admission.HOLDOUT.costs
MODEL = market.model
OUT = admission.OUT.with_stem("score_entry_binance_candle_funded_downside_rank")
LOSS = -8.
WINDOWS = 84
MIN_WINDOW = 42
QUANTILES = (.50, 2. / 3.)
KEYS = ["block_start", "market_regime", "verdict"]
NATIVE_TRAIN = "original_score_55_training"
NATIVE_TEST = "original_score_55_holdout"


def prior_downside(bars, orders):
    complete = bars.close.rolling(4).count().eq(4)
    entry = bars.open.shift(3).where(complete)
    phases = bars.index.hour % 4
    features = []
    for name, items in orders.groupby("verdict"):
        _, realized = entry_returns(pd.Series(name, index=bars.index), entry, bars.close)
        loss = realized.le(0).astype(float).where(realized.notna())
        deep = realized.le(LOSS).astype(float).where(realized.notna())
        excess = (LOSS - realized).clip(lower=0.)

        def by_phase(values, op):
            result = values.groupby(phases).transform(lambda sample: getattr(sample.rolling(WINDOWS, min_periods=MIN_WINDOW), op)())
            return result.reindex(pd.DatetimeIndex(items.signal_at - market.HOUR)).set_axis(items.index)

        count = by_phase(loss, "sum")
        frequency = (by_phase(deep, "sum") + .5) / (count + 5.)
        burden = by_phase(excess, "mean")
        features.append(pd.DataFrame({"tail_given_loss_prior": frequency, "tail_excess_per_trade": burden}, index=items.index))
    return pd.concat(features)


def read_clock_book(args):
    raw = admission.OUT.read_bytes()
    report = json.loads(raw)
    if (report["fee_per_side"], report["slippage_per_side"], report["entry_delay_minutes"], report["hold_minutes"]) != (AUDIT.FEE, AUDIT.SLIP, 5, 240):
        raise ValueError("The four-hour entries must use the original fees, slippage, and hold")
    rows = pd.DataFrame(report["observations"])
    for key in ("signal_at", "timestamp", "complete_at", "block_start"):
        rows[key] = pd.to_datetime(rows[key], format="ISO8601")
    scores, references, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    prior = published.OUT.read_bytes()
    control = json.loads(prior)
    if references != report["references"] or references != control["references"]:
        raise ValueError("The published high-score cohort must use the same price and funding archives")
    booked = AUDIT.execute(scores.loc[scores.probability.ge(TARGET)], "probability")
    high = booked.loc[booked.signal_at.ge(admission.FIRST_TEST)]
    history = booked.loc[booked.signal_at.ge(pd.Timestamp("2025-01-01")) & booked.signal_at.lt(admission.FIRST_TEST)].dropna(subset=["net_pct"])
    original = control["results"]["funded_archive_annual"]["2026"]["portfolios"]["fixed_55"]["portfolio"]
    known_high = AUDIT.quality(high)["verified"]
    if not all(np.isclose(known_high[k], original[k], rtol=0, atol=1e-10) for k in ("n", "wins", "sum_net_pct")):
        raise ValueError("The funded fixed-55 cohort did not reproduce its published baseline")
    keys = ["signal_at", "timestamp", "complete_at", "block_start", "contract", "ticker", "market_regime", "verdict", "probability", "net_pct"]
    rows = pd.concat([rows[keys + ["cohort"]], history[keys].assign(cohort=NATIVE_TRAIN), high[keys].assign(cohort=NATIVE_TEST)], ignore_index=True)
    if (rows.net_pct.isna().any() or rows.signal_at.sort_values().diff().dropna().lt(market.ROTATION.HOLD).any()
            or not rows.probability.between(0., 1.).all() or not rows.verdict.isin(("LONG", "SHORT")).all()):
        raise ValueError("Original scores and complete nonoverlapping returns are required")
    archive = market.ROTATION.ARCHIVE.ROOT / "history_binance"
    factors = [prior_downside(market.bars(archive / f"binance_{coin}_1h.csv"), offers) for coin, offers in rows.groupby("ticker")]
    return rows.join(pd.concat(factors), validate="one_to_one"), {"admission_report_sha256": sha256(raw).hexdigest(),
                                                                  "high_score_report_sha256": sha256(prior).hexdigest()}


def design(rows, head, context):
    return pd.DataFrame({"intercept": 1., "prior_logit": logit(rows.tail_given_loss_prior),
                         "tail_excess": np.log1p(rows.tail_excess_per_trade), "short": rows.verdict.eq("SHORT").astype(float),
                         **{state: rows.market_regime.eq(state).astype(float) for state in MODEL.REGIMES}}, index=rows.index)


def monthly_scores(rows, training_cohorts):
    history = rows.loc[rows.cohort.isin(training_cohorts)].dropna(subset=["tail_given_loss_prior", "tail_excess_per_trade"])
    forecasts, audit = [], []
    for month, due in rows.groupby("block_start"):
        past = admission.in_scope(history, month)
        losses = past.loc[past.net_pct.le(0)].assign(severe=lambda x: x.net_pct.le(LOSS))
        support = losses.severe.value_counts().reindex([False, True], fill_value=0)
        if len(losses) >= MIN_CALIBRATION and support.min() >= 4:
            beta, fit = MODEL.fit(losses, "severe", False, design_fn=design, nonnegative_fields=("tail_excess",))
            available = due.dropna(subset=["tail_given_loss_prior", "tail_excess_per_trade"])
            conditional = pd.Series(expit(design(available, "severe", False).to_numpy() @ beta), index=available.index)
            conditional = conditional.reindex(due.index).fillna(due.tail_given_loss_prior)
        else:
            conditional = due.tail_given_loss_prior
            fit = {"fit": "empirical_prior", "latest_exit_kst": None}
        wins = past.loc[past.net_pct.gt(0), "net_pct"]
        ordinary = -past.loc[past.net_pct.le(0) & past.net_pct.gt(LOSS), "net_pct"]
        severe = -past.loc[past.net_pct.le(LOSS), "net_pct"]
        weight = (float(np.clip((severe.mean() - ordinary.mean()) / (wins.mean() + ordinary.mean()), 1., 4.))
                  if min(len(wins), len(ordinary), len(severe)) >= 4 else 2.)
        risk = (1. - due.probability) * conditional
        forecasts.append(due.assign(tail_probability=risk, low_tail_probability=-risk, net_score=due.probability - weight * risk))
        audit.append({"month_kst": month.isoformat(), "session_history": len(past), "known_severe_losses": int(support.iloc[1]),
                      "latest_prior_exit_kst": past.complete_at.max().isoformat() if len(past) else None,
                      "loss_penalty_weight": weight, "parameters": fit})
    return pd.concat(forecasts).sort_index(), audit


def same_count_report(full, selected):
    result = admission.assess(full, selected)
    control = admission.matching.matched_count(full, selected, "probability")
    before, after = int(control.net_pct.le(LOSS).sum()), int(selected.net_pct.le(LOSS).sum())
    for month, omission in result["omit_each_month"].items():
        boundary = pd.Timestamp(month)
        retained = selected.loc[selected.block_start.ne(boundary), "net_pct"]
        reference = control.loc[control.block_start.ne(boundary), "net_pct"]
        omission["deep_loss_count_delta"] = int(retained.le(LOSS).sum() - reference.le(LOSS).sum())
    return {**result, "deep_losses": after, "same_count_deep_losses": before, "deep_losses_avoided": before - after}


def frozen_allocation(rows):
    sorted_score = rows.sort_values(["probability", "timestamp", "ticker"], ascending=[False, True, True])
    context = sorted_score.groupby(KEYS, sort=False, observed=True)
    quota = (context.probability.transform("size") + 1) // 2
    reference = sorted_score.loc[context.cumcount().lt(quota)]
    return {name: same_count_report(rows, admission.matching.matched_count(rows, reference, field))
            for name, field in (("score_reference", "probability"), ("lowest_tail_risk", "low_tail_probability"),
                                ("score_penalized_for_tail", "net_score"))}


def validated_threshold(history):
    if len(history) < MIN_CALIBRATION:
        return None
    matches = []
    for cutoff in history.net_score.quantile(QUANTILES):
        selected = history.loc[history.net_score.ge(cutoff)]
        proof = same_count_report(history, selected)
        if (proof["filtered"]["passed_55_and_profit"] and proof["deep_losses_avoided"] > 0 and proof["net_delta_pct"] > 0
                and all(p["net_delta_pct"] > 0 and p["loss_count_delta"] <= 0 and p["deep_loss_count_delta"] <= 0
                        for p in proof["omit_each_month"].values())):
            matches.append((min(v["net_delta_pct"] for v in proof["omit_each_month"].values()), float(cutoff), len(selected)))
    if not matches:
        return None
    worst_month_gain, threshold, retained = max(matches)
    return {"net_score_floor": threshold, "earlier_retained": retained, "worst_month_omission_gain_pct": worst_month_gain}


def walk(scored, test, training_cohorts, *, rule_cache=None):
    archive = scored.loc[scored.cohort.isin(training_cohorts)]
    rules = {} if rule_cache is None else rule_cache
    trades, audit = [], []
    for month, due in test.groupby("block_start"):
        previous = admission.in_scope(archive, month)
        decisions = {}
        for (regime, side), batch in due.groupby(["market_regime", "verdict"]):
            sample = previous.loc[previous.market_regime.eq(regime) & previous.verdict.eq(side)]
            key = (month, regime, side)
            if key not in rules:
                rules[key] = validated_threshold(sample)
            certified = rules[key]
            if certified is not None:
                trades.append(batch.loc[batch.net_score.ge(certified["net_score_floor"])])
            decisions[f"{regime}/{side}"] = {"earlier_positions": len(sample), "rule": certified}
        audit.append({"month_kst": month.isoformat(), "latest_prior_exit_kst": previous.complete_at.max().isoformat() if len(previous) else None,
                      "decisions": decisions})
    return (pd.concat(trades) if trades else test.iloc[:0]), audit


def evaluate(known, test, training_cohorts):
    gate, audit = walk(known, test, training_cohorts)
    expected_loss = test.net_pct.le(LOSS)
    labels = test.assign(net_pct=np.where(expected_loss, -1., 1.))
    return {"opportunities": len(test), "large_losses": int(expected_loss.sum()),
            "predicted_large_losses": float(test.tail_probability.sum()),
            "risk_brier": float((test.tail_probability - expected_loss).pow(2).mean()),
            "risk_score_order": score_win_order(labels, "low_tail_probability", tuple(KEYS)),
            "adjusted_score_win_order": score_win_order(test, "net_score", tuple(KEYS)),
            "raw_score_win_order": score_win_order(test, "probability", tuple(KEYS)),
            "same_count": frozen_allocation(test), "verified_monthly_gate": same_count_report(test, gate), "gate_decisions": audit}


def run(args):
    rows, sources = read_clock_book(args)
    rated, coefficients = monthly_scores(rows, ("session",))
    known = rated.dropna(subset=["tail_probability", "net_score"])
    out = {cohort: evaluate(known, test, ("session",))
           for cohort, test in known.loc[known.signal_at.ge(admission.FIRST_TEST)].groupby("cohort")}
    native_cohorts = (NATIVE_TRAIN, NATIVE_TEST)
    native, native_fits = monthly_scores(rows.loc[rows.cohort.isin(native_cohorts)], native_cohorts)
    native = native.dropna(subset=["tail_probability", "net_score"])
    native_holdout = native.loc[native.cohort.eq(NATIVE_TEST)]
    native_result = evaluate(native, native_holdout, native_cohorts)
    fields = ["signal_at", "contract", "cohort", "market_regime", "verdict", "probability", "tail_given_loss_prior",
              "tail_excess_per_trade", "tail_probability", "net_score", "net_pct"]
    evidence = rated[fields].assign(signal_at=rated.signal_at.map(pd.Timestamp.isoformat)).astype(object)
    write_json(OUT, {**sources, "recorded_at_kst": kst_now().isoformat(), "booked_positions": len(rows),
                     "known_downside_features": len(known), "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "entry_delay_minutes": 5, "hold_minutes": 240, "large_loss_at_or_below_pct": LOSS, "realized_win_floor": TARGET,
                     "nonoverlapping_lookback_windows": WINDOWS, "minimum_windows": MIN_WINDOW, "monthly_model_decisions": coefficients,
                     "results_2026": out, "native_high_score_calibration": {"monthly_model_decisions": native_fits, "result": native_result},
                     "scored_positions": evidence.where(evidence.notna(), None).to_dict("records"),
                     "protocol": ("Estimate downside from nonoverlapping four-hour price windows completed before entry. Estimate "
                                  "the probability of a large loss conditional on failing to win; use only earlier settled session "
                                  "positions to calibrate it. Retest the high-score cohort using its own earlier settlements as a separate model. "
                                  "Compare equal trade counts within each month, regime and direction. "
                                  "Reserve the separate previously quoted cohorts for transfer. Treat equal-count rankings as offline "
                                  "diagnostics; deployable cuts require preceding positive net and 55% realized wins after monthly omissions.")})
    print("Filed pre-entry risk scores for", len(known), "of", len(rows), "exact four-hour entries", flush=True)


if __name__ == "__main__":
    run(AUDIT.argument_parser(__doc__, include_audit_only=False).parse_args())
