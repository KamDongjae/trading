"""Estimate four-hour cost clearance after funding events while preserving the original price direction."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_post_funding_confirmation as confirm
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


EVENT, REF, STUDY, CROSS, ARCHIVE, SEVERITY = confirm.event, confirm.REF, confirm.STUDY, confirm.CROSS, confirm.ARCHIVE, confirm.SEVERITY
CURVE = EVENT.depth.observer.replay.CURVE
OUT = EVENT.OUT.with_stem("score_entry_binance_candle_post_funding_cost_clearance")
CACHE = OUT.parent / ".cache/binance_post_funding_cost_clearance_receipts.json"
POOLED, LOCAL = "exact_move_fee_only", "exact_local_move_and_carry"
METHODS = (POOLED, LOCAL)
CUTS = (.45, .50, TARGET)
FUNDING = ("schedule_status", "sum_median_prior_rate", "forecast_payments", "most_recent_rate_kst")
FIELDS = (*EVENT.PLAN_FIELDS, *FUNDING, *METHODS)


def inputs():
    excluded, terms, refs, original, previous = confirm.exclusions()
    material = confirm.OUT.read_bytes()
    confirmation = json.loads(material)
    if (confirmation["status"] != "historical_validation" or confirmation["sources"] != refs
            or STUDY.proof_hash(confirmation["plan"]) != confirmation["seal_sha256"]
            or STUDY.proof_hash(confirmation["evidence"]) != confirmation["evidence_sha256"]
            or confirmation["funding_coverage"]["missing_exact"] or any(confirmation[key] != value for key, value in terms.items())):
        raise ValueError("Reserve fresh post-funding experiments outside the fully verified original and confirmation prices")
    fresh = EVENT.valid_plan(confirmation, excluded)
    excluded = pd.concat([excluded, fresh[REF.WINDOW]], ignore_index=True).drop_duplicates()
    return excluded, terms, {**refs, "post_funding_confirmation_sha256": sha256(material).hexdigest()}, original, previous


def funding_inputs(rows):
    quoted, _ = CURVE.carry.funding_estimates(rows, CURVE.carry.archive.CACHE)
    recent = quoted.most_recent_rate_kst
    if not (recent.isna() | recent.lt(quoted.signal_at)).all():
        raise ValueError("Cost forecasts may only use funding observed before the signal")
    return quoted


def to_plan(rows, fields):
    book = rows.copy()
    for name in ("paid_at", "most_recent_rate_kst"):
        if name in fields:
            book[name] = book[name].map(lambda stamp: pd.Timestamp(stamp).isoformat() if pd.notna(stamp) else None)
    return CROSS.RECORD(book, list(fields))


def price_model(fit_prices, fixed, terms):
    fee, slip = terms["fee_per_side"], terms["slippage_per_side"]
    history = CURVE.price_labels(fit_prices.assign(sd24=fit_prices.volatility), terms)
    market_features = lambda rows: np.column_stack([np.tanh(rows.surprise_bps / 25.), np.tanh(rows.relative_hour / rows.volatility),
                                                    np.tanh(rows.log_turnover), np.tanh(np.log(rows.volatility))])
    scores = {method: pd.Series(index=fixed.index, dtype=float) for method in METHODS}
    for side, direction in (("LONG", 1.), ("SHORT", -1.)):
        trials = fixed.loc[fixed.verdict.eq(side)]
        if trials.empty:
            continue
        earlier = history.loc[history.price_sign.eq(direction)]
        if len(earlier) < MIN_CALIBRATION:
            raise ValueError("Earlier exact price magnitudes must cover both favorable directions")
        vol = 2. * trials.volatility.to_numpy()
        scale = earlier.price_magnitude.to_numpy()
        price_chance = trials.prefill_price_up if side == "LONG" else trials.prefill_price_down
        boundary = CURVE.price_threshold(np.zeros(len(trials)), side, fee, slip)
        cleared = scale[None, :] > boundary[:, None] / vol[:, None]
        base = (cleared.sum(axis=1) + 1.) / (len(earlier) + 2.)
        scores[POOLED].loc[trials.index] = price_chance * base

        relative_rate = trials.sum_median_prior_rate.where(trials.schedule_status.eq("forecast"), 0.).to_numpy()
        prior_rate = earlier.sum_median_prior_rate.where(earlier.schedule_status.eq("forecast"), 0.).to_numpy()
        paid_rate = -earlier.long_funding_pct.to_numpy() * (1. + slip) / 100.
        funded = earlier.schedule_status.eq("forecast") & earlier.forecast_payments.gt(0)
        residual = np.where(funded, paid_rate - prior_rate, 0.)
        anticipate_payment = (trials.schedule_status.eq("forecast") & trials.forecast_payments.gt(0)).to_numpy()
        predicted_rate = relative_rate[:, None] + anticipate_payment[:, None] * residual[None, :]
        # Keep each prior price magnitude paired with its own funding estimation error.
        adjusted_boundary = CURVE.price_threshold(predicted_rate, side, fee, slip)
        passes = scale[None, :] > adjusted_boundary / vol[:, None]
        dev = market_features(trials)[:, None, :] - market_features(earlier)[None, :, :]
        same_regime = trials.market_regime.to_numpy()[:, None] == earlier.market_regime.to_numpy()[None, :]
        weights = np.exp(-np.square(dev).sum(axis=2) / (2. * .6 ** 2)) * np.where(same_regime, 1., .25)
        pooled_with_carry = (passes.sum(axis=1) + 1.) / (len(earlier) + 2.)
        survival = ((weights * passes).sum(axis=1) + 24. * pooled_with_carry) / (weights.sum(axis=1) + 24.)
        scores[LOCAL].loc[trials.index] = price_chance * survival
    limit = fixed.prefill_price_up.where(fixed.verdict.eq("LONG"), fixed.prefill_price_down)
    if any(not (score.between(0., 1.) & score.le(limit)).all() for score in scores.values()):
        raise ValueError("An estimated paid win must be consistent with the unchanged original price direction")
    return fixed.assign(**scores)


def reserve(offers, used, observed):
    held = offers.loc[offers.signal_at.ge(REF.START) & (offers.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
    parts, coverage = [], {}
    blocked = used
    for month, group in held.groupby("block_start", sort=True):
        clocks, coverage[month.isoformat()] = EVENT.HOLDOUT.sample_clocks(group, blocked, per_state=6, salt="post-funding-exact-clearance-v1")
        selected = group.loc[group.signal_at.isin(clocks)]
        if len(selected):
            parts.append(selected)
            blocked = pd.concat([blocked, selected[REF.WINDOW]], ignore_index=True)
    rows = pd.concat(parts).sort_values("signal_at")
    return rows.assign(cohort=np.where(rows.signal_at.lt(EVENT.MIDYEAR), "first_half_cost_test", "second_half_cost_test")), coverage


def prepare(used, terms, refs, original, earlier_scores):
    observed = kst_now()
    candidates = EVENT.candidates(observed)
    earlier = EVENT.earlier_proxies(candidates)
    test, available = reserve(candidates, used, observed)
    with threadpool_limits(limits=2):
        repeated = EVENT.score(earlier, earlier_scores)
        fixed = EVENT.score(earlier, test)
    numeric = [name for name in EVENT.SCORES if name != "verdict"]
    if (len(earlier) != original["plan"]["training_proxy_clocks"] or not repeated.verdict.equals(earlier_scores.verdict)
            or not np.allclose(repeated[numeric], earlier_scores[numeric], rtol=0., atol=1.e-10)):
        raise ValueError("The cost study must reproduce every original event direction and probability before quoting new outcomes")
    earlier = earlier.assign(cohort="2025_exact_development", verdict="LONG", probability=0.)
    joined = funding_inputs(pd.concat([earlier, fixed], ignore_index=True))
    fit = joined.loc[joined.cohort.eq("2025_exact_development")]
    study = joined.loc[~joined.cohort.eq("2025_exact_development")]
    frozen = {"development": to_plan(fit, (*REF.CLOCK, "contract", "ticker", "cohort", "verdict", "probability", *EVENT.EVENT_FIELDS, *FUNDING)),
              "test_baseline": to_plan(study, (*EVENT.PLAN_FIELDS, *FUNDING)), "coverage": available,
              "excluded_windows_sha256": STUDY.proof_hash(EVENT.depth.holdout.time_windows(used)),
              "frozen_at_kst": REF.START.isoformat(), "reproduced_original_scores": len(repeated)}
    report = {**terms, "status": "sealed_development", "observed_at_kst": observed.isoformat(), "sources": refs,
              "initial_plan": frozen, "initial_seal_sha256": STUDY.proof_hash(frozen)}
    write_json(OUT, report)
    return report


def quote_development(report, train, future):
    materials = ARCHIVE.rank.source_reports()[0]
    previous = report.get("development_receipts", [])
    reusable = ARCHIVE.rank.nomination.receipts.distinct_receipts(*materials, {"new_exact_receipts": previous})
    exact, coverage, new = CROSS.depth.price_plans(report, {"development": train}, reusable, all_choices=True, cache=CACHE)
    report = {**report, "development_coverage": coverage, "development_receipts": [*previous, *new]}
    if coverage["missing_exact"]:
        write_json(OUT, report)
        return report
    known = train.merge(exact, on=REF.KEYS, how="left", validate="one_to_one").dropna(subset=["long_net_pct", "short_net_pct", "price_sign"])
    scored = price_model(known, future, report)
    seal = to_plan(scored, FIELDS)
    report = {**report, "status": "sealed_before_pricing", "test_plan": seal, "test_seal_sha256": STUDY.proof_hash(seal)}
    write_json(OUT, report)
    return report


def assess(rows):
    baseline = EVENT.arm(rows, "model")
    results = {}
    for cohort, same in baseline.groupby("cohort"):
        results[cohort] = {}
        for method in METHODS:
            trial = same.assign(probability=same[method])
            cuts = {}
            for cut in CUTS:
                fixed, updated = SEVERITY.matched_entries(same, trial, strata=SEVERITY.GROUPS, fixed_cut=cut, trial_cut=cut)
                selected = SEVERITY.entries(trial, cut)
                cuts[f"{cut:.2f}"] = {"fixed": EVENT.robust_model(SEVERITY.entries(same, cut)), "trial": EVENT.robust_model(selected),
                                       "equal_count": SEVERITY.robust_comparison(fixed, updated),
                                       "by_regime_and_side": {f"{state}/{side}": EVENT.robust_model(group)
                                                              for (state, side), group in selected.groupby(["market_regime", "verdict"])}}
            results[cohort][method] = {"baseline_brier": float((same.probability - same.net_pct.gt(0.)).pow(2).mean()),
                                       "trial_brier": float((trial.probability - trial.net_pct.gt(0.)).pow(2).mean()), "at_cut": cuts}
    joint = baseline.assign(cohort="post_funding_exact_clearance")
    frames = {method: SEVERITY.admission_frames(joint, joint.assign(probability=joint[method])) for method in METHODS}
    return {"independent": results, "adaptive_six_hours": ARCHIVE.observe(frames, "post_funding_exact_clearance", cross_calendar=False, cuts=CUTS)}


def run():
    used, terms, refs, original, earlier_scores = inputs()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(used, terms, refs, original, earlier_scores)
    initial = report["initial_plan"]
    train, check = (REF.PARSE(pd.DataFrame(initial[name])) for name in ("development", "test_baseline"))
    if (report["sources"] != refs or any(report[key] != value for key, value in terms.items())
            or STUDY.proof_hash(initial) != report["initial_seal_sha256"]
            or initial["excluded_windows_sha256"] != STUDY.proof_hash(EVENT.depth.holdout.time_windows(used))
            or not train.complete_at.add(STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all() or len(EVENT.HOLDOUT.without_overlap(check, used)) != len(check)
            or not check.signal_at.is_unique or check.timestamp.shift(-1).lt(check.complete_at).any()):
        raise ValueError("The development receipts and unseen test windows must retain their frozen scope")
    if report["status"] == "sealed_development":
        report = quote_development(report, train, check)
        if report["status"] == "sealed_development":
            print("Development funding receipts still pending", report["development_coverage"]["missing_exact"], flush=True)
            return
    seal = report["test_plan"]
    choices = REF.PARSE(pd.DataFrame(seal))
    if (STUDY.proof_hash(seal) != report["test_seal_sha256"] or not choices[REF.KEYS].equals(check[REF.KEYS])
            or not choices.verdict.equals(check.verdict) or not choices.signed_strength.equals(check.signed_strength)):
        raise ValueError("The market direction and clock must stay fixed when recomputing the required price move")
    before = report.get("test_receipts", [])
    exact, coverage, fresh = CROSS.depth.price_plans(report, {"test": choices}, before, all_choices=True, cache=CACHE)
    paid = choices.merge(exact, on=REF.KEYS, how="left", validate="one_to_one").dropna(subset=["price_sign", "long_net_pct", "short_net_pct"])
    evidence = assess(paid)
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] or report["development_coverage"]["missing_exact"] else "historical_validation",
                    "funding_coverage": coverage, "test_receipts": [*before, *fresh], "evidence": evidence,
                    "evidence_sha256": STUDY.proof_hash(evidence), "scope": "Preserve the earlier price direction. Replace the original hurdle model with the "
                    "exact 2025 conditional four-hour magnitude distribution and test the incremental contribution of prior projected carry and paired "
                    "funding error. Seal forecasts before obtaining prices on an unused 2026 calendar."})
    print("Exact development", report["development_coverage"]["required_contract_clocks"] - report["development_coverage"]["missing_exact"],
          "of", len(train), "exact independent", len(paid), "of", len(choices), flush=True)
    for cohort, models in evidence["independent"].items():
        print(cohort, {name: [(cell["trial"]["funded"]["wins"], cell["trial"]["funded"]["n"], cell["trial"]["funded"]["mean_net_pct"])
                              for cell in summary["at_cut"].values()] for name, summary in models.items()}, flush=True)
    print("Six-hour admissions", evidence["adaptive_six_hours"]["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
