"""Blend price direction and cost coverage separately on earlier out-of-time funded forecasts."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_break_even_curve_replay as curve
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


ARCHIVE, REF, STUDY, CROSS = curve.ARCHIVE, curve.REF, curve.STUDY, curve.CROSS
SEVERITY, PAIRED = curve.severity, curve.paired
PAID = SEVERITY.paid
OUT = SEVERITY.OUT.with_stem("score_entry_binance_candle_factorized_probability_blend_replay")
METHODS = ("pooled_factor_blend", "market_and_side_factor_blend")
SIDES = {"LONG": 1, "SHORT": -1}
SHRINKAGE = float(MIN_CALIBRATION)


def heads(known, offered, terms):
    fitted, _ = SEVERITY.fit_forecasts(known)
    matrix = PAID.design(offered, "hourly")
    log_odds = lambda series: logit(series.clip(1.e-4, 1. - 1.e-4))
    prices = {"size_direction": SEVERITY.conditional_up(offered, fitted),
              "pooled_direction": expit(log_odds(offered.original_up_nonflat) + matrix @ fitted["pooled"])}
    prior_rates = offered.sum_median_prior_rate.where(offered.schedule_status.eq("forecast"), 0.)
    cost = {}
    for side, (beta, fallback) in fitted["costs"].items():
        prior = PAID.hurdle_inputs(offered, side, fallback).original_cost_clear
        boundary = curve.price_threshold(prior_rates, side, terms["fee_per_side"], terms["slippage_per_side"])
        cost[f"{side}_incumbent"] = expit(log_odds(prior) + matrix @ beta)
        cost[f"{side}_curve"] = curve.survival(known, offered, boundary, side, local=True)
    return offered.assign(**prices, **cost)


def weight(sample, first, second, label, *, previous=0., regularization=0.):
    delta = (sample[second] - sample[first]).to_numpy()
    residual = (label.astype(float) - sample[first]).to_numpy()
    per_clock = (1. / sample.groupby("signal_at").signal_at.transform("size")).to_numpy()
    energy = np.dot(per_clock, delta * delta)
    if energy <= 1.e-12:
        return float(previous)
    scale = regularization * energy / per_clock.sum()
    return float(np.clip((np.dot(per_clock, delta * residual) + scale * previous) / (energy + scale), 0., 1.))


def fit(predicted):
    nonflat = predicted.loc[predicted.price_sign.ne(0.)]
    direction_fields = ("size_direction", "pooled_direction")
    base = weight(nonflat, *direction_fields, nonflat.price_sign.gt(0.))
    pooled, local = {"direction": base}, {}
    for state, rows in nonflat.groupby("market_regime"):
        local[state] = {"direction": weight(rows, *direction_fields, rows.price_sign.gt(0.), previous=base, regularization=SHRINKAGE)}
    for side, sign in SIDES.items():
        columns = (f"{side}_incumbent", f"{side}_curve")
        true_side = nonflat.loc[nonflat.price_sign.eq(sign)]
        outcome = f"{side.lower()}_net_pct"
        base = weight(true_side, *columns, true_side[outcome].gt(0.))
        pooled[side] = base
        for state, rows in true_side.groupby("market_regime"):
            local[state][side] = weight(rows, *columns, rows[outcome].gt(0.), previous=base, regularization=SHRINKAGE)
    return {"pooled": pooled, "by_regime": {state: {**pooled, **values} for state, values in local.items()}}


def scores(rows, fitted=None, *, local=False):
    pooled = {"direction": 0., "LONG": 0., "SHORT": 0.} if fitted is None else fitted["pooled"]
    regimes = fitted["by_regime"] if local else {}

    def blend(key, left, right):
        share = rows.market_regime.map({state: values[key] for state, values in regimes.items()}).fillna(pooled[key])
        return rows[left] + share * (rows[right] - rows[left])

    conditional = blend("direction", "size_direction", "pooled_direction")
    up, down = (1. - rows.original_flat) * conditional, (1. - rows.original_flat) * (1. - conditional)
    long = up.ge(down)
    long_hurdle = blend("LONG", "LONG_incumbent", "LONG_curve")
    short_hurdle = blend("SHORT", "SHORT_incumbent", "SHORT_curve")
    long_score, short_score = up * long_hurdle, down * short_hurdle
    odds = long_score.where(long, short_score)
    direction = up.where(long, down)
    if not ((0. <= odds) & odds.le(direction) & np.isfinite(odds) & (up + down).le(1. + 1.e-12)).all():
        raise ValueError("A blended score must not exceed its selected price direction probability")
    return rows.assign(verdict=np.where(long, "LONG", "SHORT"), probability=odds, prefill_price_up=up, prefill_price_down=down,
                       long_funded_score=long_score, short_funded_score=short_score,
                       signed_strength=up - down, net_pct=rows.long_net_pct.where(long, rows.short_net_pct),
                       direction_hit=rows.price_sign.eq(np.where(long, 1, -1)))


def causal_heads(rows, terms):
    settled = rows.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    parts, chronology = [], []
    for month, offered in rows.groupby("block_start", sort=True):
        known = rows.loc[settled.lt(month)]
        if min(known.price_sign.gt(0.).sum(), known.price_sign.lt(0.).sum()) < MIN_CALIBRATION:
            continue
        parts.append(heads(known, offered, terms))
        chronology.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": settled.loc[known.index].max().isoformat(),
                           "hp_fit_positions": len(known), "predicted_positions": len(offered)})
    return pd.concat(parts).sort_index(), chronology


def starts_below_score(rows):
    coverage = {}
    for cohort, group in rows.groupby("cohort"):
        direction = group[["prefill_price_up", "prefill_price_down"]].max(axis=1)
        coverage[str(cohort)] = {"signals": len(group), "selected_direction_below_55": int(direction.lt(TARGET).sum()),
                                "selected_direction_at_55_but_funded_below_55": int((direction.ge(TARGET) & group.probability.lt(TARGET)).sum()),
                                "funded_at_55": int(group.probability.ge(TARGET).sum())}
    return coverage


def joint_error(rows):
    actual = rows[["long_net_pct", "short_net_pct"]].gt(0.).to_numpy(dtype=float)
    predicted = rows[["long_funded_score", "short_funded_score"]].to_numpy()
    if (actual.sum(axis=1) > 1.).any() or (predicted.sum(axis=1) > 1. + 1.e-12).any():
        raise ValueError("The exact and projected funded outcomes must be mutually exclusive")
    difference = predicted - actual
    error = np.square(difference).sum(axis=1) + np.square(difference.sum(axis=1))
    return float(pd.Series(error, index=rows.index).groupby(rows.signal_at).mean().mean())


def run():
    original, terms, hashes = SEVERITY.source_rows()
    expanded, extended = PAIRED.supplement(original, terms)
    modeled, _ = curve.carry.funding_estimates(expanded, curve.carry.archive.CACHE)
    modeled = curve.price_labels(modeled, terms)
    settled = modeled.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    past, later = modeled.loc[settled.lt(REF.START)], modeled.loc[modeled.signal_at.ge(REF.START)]
    report_bytes = curve.OUT.read_bytes()
    paid_study = json.loads(report_bytes)
    proof = paid_study["evidence"]
    frozen = proof["frozen_2025_validation"]
    if (STUDY.proof_hash(proof) != paid_study["evidence_sha256"] or frozen["fit_count"] != len(past)
            or frozen["proof"]["sources"] != extended["sources"] or any(paid_study[k] != v for k, v in terms.items())):
        raise ValueError("Use the same funded execution model, prior sample and later independent candidates")
    with threadpool_limits(limits=2):
        prior, chronology = causal_heads(past, terms)
        evaluated = heads(past, later, terms)
    controls = scores(evaluated)
    published = frozen["comparisons"][curve.CURVES[-1]]
    previous = published["direction_same_contract"]["fixed"]
    if any(not np.isclose(value, previous[key], rtol=0., atol=1.e-10) for key, value in SEVERITY.directions(controls).items()):
        raise ValueError("The frozen incumbent probability and direction must reproduce the break-even control")
    fitted = fit(prior)
    variants = {name: scores(evaluated, fitted, local=name == METHODS[1]) for name in METHODS}
    curve_only = scores(evaluated, {"pooled": {"direction": 0., "LONG": 1., "SHORT": 1.}})
    full_curve_check = PAIRED.compare(controls, curve_only)["at_55_equal_month_regime_side_count"]["all"]
    published_check = published["at_55_equal_month_regime_side_count"]["all"]
    if any(not np.isclose(full_curve_check[arm][key], published_check[arm][key], rtol=0., atol=1.e-10)
           for arm in ("fixed", "trial") for key in ("n", "wins", "sum_net_pct")):
        raise ValueError("The unblended local cost curve must reproduce the previously matched positions")
    trained_models = {name: [] for name in METHODS}
    known_through = prior.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    blended_history = []
    for month, cohort in prior.groupby("block_start", sort=True):
        learned = prior.loc[known_through.lt(month)]
        if min(learned.price_sign.gt(0.).sum(), learned.price_sign.lt(0.).sum()) < MIN_CALIBRATION:
            continue
        blended_history.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": known_through.loc[learned.index].max().isoformat(),
                                "fit_positions": len(learned)})
        earlier_blend = fit(learned)
        for name in METHODS:
            trained_models[name].append(scores(cohort, earlier_blend, local=name == METHODS[1]))
    baseline = pd.concat([scores(prior), controls.assign(cohort="held_2026")])
    frames = {name: SEVERITY.admission_frames(baseline, pd.concat([*trained_models[name], rows.assign(cohort="held_2026")]))
              for name, rows in variants.items()}
    adaptive = ARCHIVE.observe(frames, "held_2026", cross_calendar=False)
    arms = {"incumbent": controls, "unblended_cost_curve": curve_only, **variants}
    evidence = {"training": [*chronology, *blended_history], "frozen_at_kst": REF.START.isoformat(),
                "latest_prior_settlement_kst": settled.loc[past.index].max().isoformat(), "blend_fit_contracts": len(prior),
                "weights": fitted, "score_coverage": {name: starts_below_score(rows) for name, rows in arms.items()},
                "joint_funded_brier": {name: joint_error(rows) for name, rows in arms.items()},
                "comparisons": {name: PAIRED.compare(controls, scored) for name, scored in variants.items()},
                "vs_unblended_cost_curve": {name: PAIRED.compare(curve_only, scored) for name, scored in variants.items()},
                "adaptive_six_hours": adaptive}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
              "sources": {**hashes, **extended["sources"], "break_even_curve_sha256": sha256(report_bytes).hexdigest()},
              "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Learn bounded direction weights from earlier out-of-time raw price signs. Learn cost-clearing weights "
                       "separately on the actual matching price direction, using pooled or regime and side estimates with shrinkage. "
                       "Apply the same flat probability, four-hour receipts and costs. Assess the fixed 2025 fit on unchanged 2026 "
                       "clocks, compare with the unblended cost curve on those same clocks, and grade adaptive six-hour rules "
                       "on the earlier predictions actually available at each review."})
    print("Score coverage", evidence["score_coverage"], flush=True)
    for name, result in evidence["comparisons"].items():
        group = result["at_55_equal_month_regime_side_count"]
        print(name, group["all"]["trial"], "gain", group["all"]["net_delta_pct_points"], "passed",
              [key for key, row in group.items() if row["passes"]], flush=True)
    print("Independent adaptive entries", adaptive["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
