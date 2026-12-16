"""Test whether closed market impulse and breadth improve exact four-hour direction forecasts."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_outcome_offsets_paper as observer
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, observed_target
from simulation_review import write_json


JOINT = observer.replay
AGREEMENT, ARCHIVE, SEVERITY = JOINT.agreement, JOINT.ARCHIVE, JOINT.SEVERITY
REF, STUDY, CURVE = JOINT.REF, JOINT.STUDY, JOINT.CURVE
OUT = JOINT.OUT.with_stem("score_entry_binance_candle_funded_regime_shock_replay")
MARKET = ("avg_atr", "market_change_1h", "market_change_4h", "breadth_bias", "breadth_change_4h")
METHODS = ("registered_joint", "closed_market_context", "regime_specific_context")
CUTS = (*JOINT.CUTS, TARGET)
FILL_LAG = STUDY.AUDIT.SETTLEMENT_LAG


def join_market(rows, states):
    data = rows.join(states[list(MARKET)], on="signal_at", validate="many_to_one")
    if not np.isfinite(data[list(MARKET)]).all(axis=None):
        raise ValueError("Every paired forecast needs a complete closed-hour breadth and impulse measurement")
    return data


def inputs(rows):
    scale = (2. * rows.avg_atr).clip(lower=.5)
    impulse = np.tanh(rows.market_change_4h / scale)
    acceleration = np.tanh((4. * rows.market_change_1h - rows.market_change_4h) / scale)
    breadth = np.tanh(2. * rows.breadth_change_4h)
    relative = np.tanh(rows.relative4 / CURVE.return_scale(rows))
    state_inputs = np.column_stack([impulse, acceleration, rows.breadth_bias, breadth])
    base = JOINT.design(rows)
    context = np.column_stack([base, state_inputs, relative * impulse, relative * breadth])
    # Regime adjustments are more tightly shrunk than the common context slopes.
    specialist = np.column_stack([context, *(state_inputs * rows.market_regime.eq(state).to_numpy()[:, None] * .5
                                              for state in ARCHIVE.policy.REGIMES)])
    return dict(zip(METHODS, (base, context, specialist), strict=True))


def fit(rows, prior):
    return {name: JOINT.fit(rows, prior, inputs=matrix) for name, matrix in inputs(rows).items()}


def quote(rows, prior, fits):
    scored = {name: JOINT.quote(rows, JOINT.distribution(prior, matrix, fits[name]), retain_price=False)
              for name, matrix in inputs(rows).items()}
    for forecast in scored.values():
        if (not forecast.verdict.eq(np.where(forecast.signed_strength.ge(0.), "LONG", "SHORT")).all()
                or not forecast[REF.KEYS].equals(rows[REF.KEYS])):
            raise ValueError("Keep score and direction coherent on the exact same contract and four-hour clock")
    return scored


def walk(offers, priors):
    history = {name: [] for name in METHODS}
    chronology = []
    settled = offers.complete_at + FILL_LAG
    for month, due in offers.groupby("block_start", sort=True):
        ready = settled.lt(month)
        known = offers.loc[ready]
        if min(known.price_sign.eq(side).sum() for side in (-1., 1.)) < MIN_CALIBRATION:
            continue
        fits = fit(known, priors[ready.to_numpy()])
        for name, rows in quote(due, priors[due.index], fits).items():
            history[name].append(rows)
        chronology.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": settled.loc[ready].max().isoformat(),
                           "training_contracts": len(known), "scored": len(due)})
    return {name: pd.concat(parts).sort_index() for name, parts in history.items()}, chronology


def failures(rows):
    lost = rows.net_pct.le(0.)
    actual_opposite = rows.price_sign.ne(0.) & ~rows.direction_hit
    return {**SEVERITY.directions(rows), "paid": observed_target(rows.net_pct),
            "opposite_price_losses": int((lost & actual_opposite).sum()),
            "right_price_direction_losses": int((lost & rows.direction_hit).sum())}


def price_context(rows):
    sign = np.where(rows.verdict.eq("LONG"), 1., -1.)
    same_market = sign * rows.market_change_4h >= 0.
    same_relative = sign * rows.relative4 >= 0.
    return {f"{market}/{relative}": failures(rows.loc[same_market.eq(m) & same_relative.eq(r)])
            for market, m in (("with_market", True), ("against_market", False))
            for relative, r in (("with_relative_move", True), ("against_relative_move", False))}


def compare(fixed, trial):
    cuts = {}
    for cut in CUTS:
        left, right = SEVERITY.matched_entries(fixed, trial, strata=SEVERITY.GROUPS, fixed_cut=cut, trial_cut=cut)
        selected = SEVERITY.entries(trial, cut)
        contexts = {"all": (left, right, selected)}
        for state, side in right.groupby(["market_regime", "verdict"]).groups:
            contexts[f"{state}/{side}"] = tuple(rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side)]
                                                 for rows in (left, right, selected))
        cuts[f"{cut:.2f}"] = {}
        for name, (control, challenger, full) in contexts.items():
            matched = SEVERITY.robust_comparison(control, challenger)
            added_hits = int(challenger.direction_hit.sum() - control.direction_hit.sum())
            paid = observed_target(full.net_pct)
            cuts[f"{cut:.2f}"][name] = {**matched, "added_price_hits": added_hits, "full_trial": paid,
                                        "passes": bool(matched["passes"] and added_hits >= 0 and paid["meets_55_and_positive_net_in_this_sample"])}
    return cuts


def evaluate(scores):
    reference = scores[METHODS[0]]
    buckets = {key: list(group.index) for key, group in reference.groupby(["market_regime", "verdict"])}
    results = {}
    for name, rows in scores.items():
        flipped = rows.verdict.ne(reference.verdict)
        results[name] = {"all_directions": failures(rows),
                         "by_original_regime_and_side": {f"{state}/{side}": failures(rows.loc[indices]) for (state, side), indices in buckets.items()},
                         "price_context": price_context(rows), "changed_directions": {"fixed": failures(reference.loc[flipped]),
                                                                                      "trial": failures(rows.loc[flipped])},
                         "equal_count_and_cost": compare(reference, rows)}
    return results


def run():
    _, year, later, independent, terms, _, extra, sources = AGREEMENT.sources()
    report_bytes = JOINT.OUT.read_bytes()
    registration = json.loads(observer.RECEIPT.read_bytes())
    if sha256(report_bytes).hexdigest() != registration["replay_sha256"]:
        raise ValueError("Compare against the exact registered joint outcome fit")
    published = json.loads(report_bytes)["evidence"]
    parent = year.loc[~year.added_low_score]
    states = STUDY.PAYOFF.funded.market_history(kst_now(), start=year.signal_at.min().floor("D") - pd.Timedelta(days=2))
    range_rows, range_hash = JOINT.load_range(later, extra, terms, sources)
    additional = JOINT.analog.additional_inputs(independent[0], extra)
    with threadpool_limits(limits=2):
        earlier, earlier_prior, base_chronology = JOINT.earlier_base(year, terms)
        earlier = join_market(earlier, states)
        past, chronology = walk(earlier, earlier_prior)
        settled = earlier.complete_at + FILL_LAG
        if len(earlier) != registration["training_contracts"] or not settled.lt(REF.START).all():
            raise ValueError("Fit both expanded context variants only on the registered earlier forecast inventory")
        fits = fit(earlier, earlier_prior)
        if not np.allclose(fits[METHODS[0]], published["frozen_coefficients"], rtol=0., atol=1.e-9):
            raise ValueError("The earlier score fit must reproduce the registered coefficients")
        fixed = CURVE.forecast(parent, later.assign(cohort=JOINT.LATER), terms=terms)[CURVE.CURVES[-1]]
        calendars = {JOINT.LATER: fixed, additional.cohort.iat[0]: additional, range_rows.cohort.iat[0]: range_rows}
        held = {name: quote(join_market(rows, states), JOINT.prior_distribution(parent, rows, terms), fits) for name, rows in calendars.items()}
    for name, scores in held.items():
        previous = published["comparisons"][name][JOINT.METHODS[1]]["eligible_directions"]["trial"]
        if previous != SEVERITY.directions(scores[METHODS[0]]):
            raise ValueError("The comparator must retain the published direction and paid outcomes")
    inputs_used = pd.concat([earlier, *(scores[METHODS[0]] for scores in held.values())]).drop_duplicates("signal_at").sort_values("signal_at")
    control = pd.concat([past[METHODS[0]], *(scores[METHODS[0]].assign(cohort=JOINT.LATER) for scores in held.values())], ignore_index=True)
    full = {name: pd.concat([past[name], *(scores[name].assign(cohort=JOINT.LATER) for scores in held.values())], ignore_index=True)
            for name in METHODS[1:]}
    adaptive = ARCHIVE.observe({name: SEVERITY.admission_frames(control, rows) for name, rows in full.items()}, JOINT.LATER, cross_calendar=False)
    evidence = {"frozen_at_kst": REF.START.isoformat(), "latest_prior_settlement_kst": settled.max().isoformat(),
                "training_contracts": len(earlier), "parent_chronology": base_chronology, "training": chronology,
                "market_inputs_sha256": STUDY.proof_hash(AGREEMENT.CROSS.RECORD(inputs_used, ["signal_at", *MARKET])),
                "coefficients": {name: values.tolist() for name, values in fits.items()},
                "earlier_out_of_time": evaluate(past), "independent": {name: evaluate(scores) for name, scores in held.items()},
                "adaptive_six_hours": adaptive}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                    "sources": {**sources, "range_positioning_confirmation_sha256": range_hash, "registered_outcome_sha256": registration["replay_sha256"]},
                    "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
                    "scope": "Fit pooled and partially pooled regime context slopes on closed-hour market breadth, four-hour impulse, one-hour "
                             "acceleration, and disagreement with the contract's BTC-relative move. Keep the registered joint distribution as the "
                             "comparator. Check exact price direction, funded losses, equal-count costs, each month omitted and six-hour decisions "
                             "on three disjoint archived holdouts."})
    for calendar, methods in evidence["independent"].items():
        print(calendar, {name: (result["all_directions"]["price_hits"], result["all_directions"]["subjects"],
                                result["all_directions"]["large_moves_wrong"]) for name, result in methods.items()}, flush=True)
    print("Six-hour admissions", adaptive["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
