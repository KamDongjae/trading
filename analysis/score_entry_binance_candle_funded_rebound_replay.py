"""Verify a local reversal correction on original exact four-hour Binance forecasts."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_regime_shock_replay as baseline
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now
from simulation_review import write_json


JOINT, AGREEMENT, ARCHIVE = baseline.JOINT, baseline.AGREEMENT, baseline.ARCHIVE
REF, STUDY, CURVE, SEVERITY = baseline.REF, baseline.STUDY, baseline.CURVE, baseline.SEVERITY
OUT = JOINT.OUT.with_stem("score_entry_binance_candle_funded_rebound_replay")
SOURCE = AGREEMENT.CROSS.dense
REFERENCE, PRICE, FLOW = "registered_joint", "relative_price_turn", "flow_confirmed_turn"
METHODS = (PRICE, FLOW)
ADMISSION = {"price_turn_win_discount": PRICE, "flow_turn_win_discount": FLOW, "flow_turn_veto": FLOW}
FIELDS = ("residual1", "residual_previous3", "relative_flow1", "hourly_scale")


def hourly_flow(bars):
    value = bars.value.where(bars.value.gt(0.) & bars.taker_buy_value.between(0., bars.value))
    return (2. * bars.taker_buy_value / value - 1.).rename("flow1").to_frame()


def measurements(rows):
    needs = rows[[*REF.CLOCK, "contract", "ticker"]].drop_duplicates(REF.KEYS)
    tape = STUDY.FRESH.score_features(needs, needs.iloc[:0][REF.CLOCK], since=needs.signal_at.min().floor("D"), supplemental=hourly_flow)
    btc = SOURCE.market.bars(REF.CATALOG.with_name("binance_BTC_1h.csv"))
    closed_btc = SOURCE.asset_features(btc)[["r1"]].join(hourly_flow(btc)).shift(freq=SOURCE.HOUR)
    return tape.join(closed_btc.add_prefix("btc_"), on="signal_at", validate="many_to_one").assign(
        residual1=lambda data: data.r1 - data.btc_r1,
        residual_previous3=lambda data: data.relative4 - data.residual1,
        relative_flow1=lambda data: .5 * (data.flow1 - data.btc_flow1),
        hourly_scale=lambda data: data.sd24.clip(lower=.25)).set_index(REF.KEYS)[list(FIELDS)]


def attached(rows, measured):
    values = measured.reindex(pd.MultiIndex.from_frame(rows[REF.KEYS])).set_axis(rows.index)
    return rows.join(values)


def turn_intensity(rows, joint, method):
    price = joint.sum(axis=2)
    side = np.where(price[:, 2] >= price[:, 0], 1., -1.)
    previous = side * rows.residual_previous3 / rows.hourly_scale
    adverse = -side * rows.residual1 / rows.hourly_scale
    flow = -side * rows.relative_flow1
    enabled = previous.ge(.50) & adverse.ge(.35)
    if method == FLOW:
        enabled &= flow.ge(.05)
    intensity = np.tanh(adverse.where(enabled, 0.))
    return -side * intensity.to_numpy()


def fit_offset(prior, labels, weights, change):
    active = change != 0.
    x, y, w, p = (part[active] for part in (change, labels, weights, prior))
    if len(y) < MIN_CALIBRATION or np.unique(y).size < 2:
        return 0.

    def loss(beta):
        logits = p + x * beta[0]
        value = w @ (np.logaddexp(0., logits) - y * logits) + .5 * MIN_CALIBRATION * beta[0] ** 2
        slope = (w * x) @ (expit(logits) - y) + MIN_CALIBRATION * beta[0]
        return value, np.array([slope])

    result = minimize(loss, [0.], jac=True, bounds=[(0., None)], method="L-BFGS-B")
    if not result.success:
        raise ValueError(f"The prior rebound calibration did not converge: {result.message}")
    return float(result.x[0])


def learn(rows, joint):
    price = joint.sum(axis=2)
    anchor = logit(price[:, 2] / (price[:, 0] + price[:, 2]))
    target = rows.price_sign.eq(1.).to_numpy(dtype=float)
    weights = weighted_windows(rows).to_numpy()
    fitted = {}
    for method in METHODS:
        correction = turn_intensity(rows, joint, method)
        usable = (correction != 0.) & rows.price_sign.ne(0.).to_numpy()
        coefficient = fit_offset(anchor, target, weights, np.where(usable, correction, 0.))
        fitted[method] = {"tilt": coefficient, "earlier_eligible": int(usable.sum()), "earlier_up": int(target[usable].sum())}
    return fitted


def apply_turn(rows, joint, fit, method):
    tilt = fit["tilt"] * turn_intensity(rows, joint, method)
    active = tilt != 0.
    adjusted = joint.copy()
    active_joint = joint[active]
    price = active_joint.sum(axis=2)
    moving = price[:, 0] + price[:, 2]
    up = expit(logit(price[:, 2] / moving) + tilt[active]) * moving
    adjusted[active, 2] *= (up / price[:, 2])[:, None]
    adjusted[active, 0] *= ((moving - up) / price[:, 0])[:, None]
    if not np.allclose(adjusted.sum(axis=(1, 2)), 1., rtol=0., atol=1.e-10):
        raise ValueError("A rebound adjustment must preserve the complete joint price and paid outcome distribution")
    return JOINT.quote(rows, adjusted, retain_price=False).assign(rebound_applied=active)


def earlier_predictions(rows, priors):
    ready = rows.complete_at + baseline.FILL_LAG
    forecasts, indices, chronology = [], [], []
    for month, due in rows.groupby("block_start", sort=True):
        past = ready.lt(month)
        known = rows.loc[past]
        if min(known.price_sign.eq(sign).sum() for sign in (-1., 1.)) < MIN_CALIBRATION:
            continue
        fit = JOINT.fit(known, priors[past.to_numpy()])
        forecasts.append(JOINT.distribution(priors[due.index], JOINT.design(due), fit))
        indices.extend(due.index)
        chronology.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": ready.loc[past].max().isoformat(),
                           "fit_contracts": len(known), "scored": len(due)})
    return rows.loc[indices], np.concatenate(forecasts), chronology


def assess(reference, trial):
    applied = trial.rebound_applied
    flipped = reference.verdict.ne(trial.verdict)
    return {"fixed_directions": baseline.failures(reference), "trial_directions": baseline.failures(trial),
            "affected": {"fixed": baseline.failures(reference.loc[applied]), "trial": baseline.failures(trial.loc[applied])},
            "flipped_regime_and_prior_side": {f"{state}/{side}": {"fixed": baseline.failures(reference.loc[indices]),
                                                      "trial": baseline.failures(trial.loc[indices])}
                                               for (state, side), indices in reference.loc[flipped].groupby(["market_regime", "verdict"]).groups.items()},
            "equal_count_and_cost": baseline.compare(reference, trial)}


def admission_book(reference, joint):
    return reference.assign(**{f"{method}_severity": np.abs(turn_intensity(reference, joint, method)) for method in METHODS})


def admission_fit(rows):
    anchor = logit(rows.probability.clip(1.e-8, 1. - 1.e-8).to_numpy())
    labels = rows.net_pct.gt(0.).to_numpy(dtype=float)
    weights = weighted_windows(rows).to_numpy()
    fits = {}
    for method in METHODS:
        change = -rows[f"{method}_severity"].to_numpy()
        triggered = change != 0.
        fits[method] = {"discount": fit_offset(anchor, labels, weights, change), "earlier_triggered": int(triggered.sum()),
                        "earlier_wins": int(labels[triggered].sum()), "earlier_net_pct": float(rows.loc[triggered, "net_pct"].sum())}
    return fits


def adjust_admission(reference, fits):
    scored = {}
    for name, pattern in ADMISSION.items():
        severity = reference[f"{pattern}_severity"]
        triggered = severity.gt(0.)
        if name == "flow_turn_veto":
            probability = reference.probability.where(~triggered, 0.)
        else:
            shift = fits[pattern]["discount"] * severity
            anchor = logit(reference.probability.clip(1.e-8, 1. - 1.e-8))
            discounted = np.minimum(reference.probability, expit(anchor - shift))
            probability = reference.probability.where(shift.eq(0.), discounted)
        if not (probability.between(0., 1.) & probability.le(reference.probability)).all():
            raise ValueError("A rebound admission discount must preserve direction and can only lower the admission score")
        scored[name] = reference.assign(probability=probability, rebound_applied=probability.lt(reference.probability))
    return scored


def earlier_admission(reference):
    ready = reference.complete_at + baseline.FILL_LAG
    pieces = {name: [] for name in ADMISSION}
    training = []
    for month, due in reference.groupby("block_start", sort=True):
        earlier = ready.lt(month)
        if earlier.sum() < MIN_CALIBRATION:
            continue
        fitted = admission_fit(reference.loc[earlier])
        for name, rows in adjust_admission(due, fitted).items():
            pieces[name].append(rows)
        training.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": ready.loc[earlier].max().isoformat(),
                         "fit_contracts": int(earlier.sum()), "scored": len(due)})
    return {name: pd.concat(frames).sort_index() for name, frames in pieces.items()}, training


def admission_evidence(earlier, books):
    fits = admission_fit(earlier)
    walk, chronology = earlier_admission(earlier)
    fresh = {cohort: adjust_admission(reference, fits) for cohort, reference in books.items()}
    control = pd.concat([earlier.loc[next(iter(walk.values())).index], *(book.assign(cohort=JOINT.LATER) for book in books.values())],
                        ignore_index=True)
    replay = {name: pd.concat([walk[name], *(group[name].assign(cohort=JOINT.LATER) for group in fresh.values())], ignore_index=True)
              for name in ADMISSION}
    adaptive = ARCHIVE.observe({name: SEVERITY.admission_frames(control, trial) for name, trial in replay.items()}, JOINT.LATER, cross_calendar=False)
    independent = {cohort: {name: assess(books[cohort], variant) for name, variant in scores.items()} for cohort, scores in fresh.items()}
    return {"fit": fits, "training": chronology, "independent": independent, "adaptive_six_hours": adaptive}


def run():
    _, year, later, independent, terms, _, extra, sources = AGREEMENT.sources()
    published_bytes = JOINT.OUT.read_bytes()
    registration = json.loads(baseline.observer.RECEIPT.read_bytes())
    if sha256(published_bytes).hexdigest() != registration["replay_sha256"]:
        raise ValueError("Use the unchanged registered status quo for each local price turn")
    published = json.loads(published_bytes)["evidence"]
    parent = year.loc[~year.added_low_score]
    range_rows, range_hash = JOINT.load_range(later, extra, terms, sources)
    added = JOINT.analog.additional_inputs(independent[0], extra)
    measured = measurements(pd.concat([year, later, range_rows, added], ignore_index=True))
    with threadpool_limits(limits=2):
        before, anchors, base_chronology = JOINT.earlier_base(year, terms)
        earlier, predictions, chronology = earlier_predictions(before, anchors)
        ready = earlier.complete_at + baseline.FILL_LAG
        if not ready.lt(REF.START).all() or not (before.complete_at + baseline.FILL_LAG).lt(REF.START).all():
            raise ValueError("A reversal correction may see only earlier out-of-time prices and their paid outcomes")
        earlier = attached(earlier, measured)
        fits = learn(earlier, predictions)
        earlier_reference = admission_book(JOINT.quote(earlier, predictions, retain_price=False), predictions)
        coefficients = np.asarray(published["frozen_coefficients"])
        control_2026 = CURVE.forecast(parent, later.assign(cohort=JOINT.LATER), terms=terms)[CURVE.CURVES[-1]]
        calendars = {JOINT.LATER: control_2026, added.cohort.iat[0]: added, range_rows.cohort.iat[0]: range_rows}
        books = {}
        for name, offers in calendars.items():
            joint = JOINT.distribution(JOINT.prior_distribution(parent, offers, terms), JOINT.design(offers), coefficients)
            offers = attached(offers, measured)
            reference = admission_book(JOINT.quote(offers, joint, retain_price=False), joint)
            if SEVERITY.directions(reference) != published["comparisons"][name][JOINT.METHODS[1]]["eligible_directions"]["trial"]:
                raise ValueError("Every control must reproduce the registered earlier outcome comparison")
            books[name] = {REFERENCE: reference, **{method: apply_turn(offers, joint, fits[method], method) for method in METHODS}}

    combined = {key: pd.concat([book[key].assign(cohort=JOINT.LATER) for book in books.values()], ignore_index=True)
                for key in (REFERENCE, *METHODS)}
    adaptive = ARCHIVE.observe({name: SEVERITY.admission_frames(combined[REFERENCE], combined[name]) for name in METHODS}, JOINT.LATER, cross_calendar=False)
    evidence = {"frozen_at_kst": REF.START.isoformat(), "latest_prior_settlement_kst": ready.max().isoformat(), "training_contracts": len(earlier),
                "parent_chronology": base_chronology, "training": chronology, "frozen_rebound_adjustments": fits,
                "measurement_sha256": STUDY.proof_hash(AGREEMENT.CROSS.RECORD(measured.reset_index().sort_values(REF.KEYS), [*REF.KEYS, *FIELDS])),
                "coverage": {name: {"forecast": len(book[REFERENCE]), "closed_turn_inputs": int(book[REFERENCE][list(FIELDS)].notna().all(axis=1).sum())}
                             for name, book in books.items()},
                "independent": {name: {method: assess(book[REFERENCE], book[method]) for method in METHODS} for name, book in books.items()},
                "adaptive_six_hours": adaptive,
                "admission_only": admission_evidence(earlier_reference, {name: book[REFERENCE] for name, book in books.items()})}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                    "sources": {**sources, "range_positioning_confirmation_sha256": range_hash, "registered_outcome_sha256": registration["replay_sha256"]},
                    "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
                    "scope": "Use the last closed hour's move against the forecast after a three-hour BTC-relative trend in its favor. Compare a "
                             "price-only reversal with confirmation by relative taker flow. Learn a local directional correction from earlier "
                             "out-of-time forecasts and preserve the joint economics conditional on direction at every unchanged clock. In a separate "
                             "comparison, retain every original direction and test a paid-win discount or a flow-confirmed admission veto."})
    for calendar, methods in evidence["independent"].items():
        print(calendar, {method: {"affected": row["affected"]["trial"]["subjects"],
                                  "price_hits": [row[arm]["price_hits"] for arm in ("fixed_directions", "trial_directions")]}
                         for method, row in methods.items()}, flush=True)
    print("Frozen correction", fits, "six-hour admissions", adaptive["positions"]["paid"]["n"], flush=True)
    admission = evidence["admission_only"]
    print("Fixed-direction discounts", admission["fit"], "six-hour admissions", admission["adaptive_six_hours"]["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
