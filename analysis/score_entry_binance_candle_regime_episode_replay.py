"""Test regime-age direction forecasts without counting nearby hours as independent episodes."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_regime_shock_replay as baseline
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now, observed_target
from simulation_review import write_json


JOINT, AGREEMENT, ARCHIVE, SEVERITY = baseline.JOINT, baseline.AGREEMENT, baseline.ARCHIVE, baseline.SEVERITY
REF, STUDY, CURVE = baseline.REF, baseline.STUDY, baseline.CURVE
OUT = JOINT.OUT.with_stem("score_entry_binance_candle_regime_episode_replay")
HOUR = pd.Timedelta(hours=1)
REFERENCE, CONTEXT, EPISODE_FIT = "registered_joint", "episode_context_all_prior_labels", "episode_context_first_per_side"
METHODS = (REFERENCE, CONTEXT, EPISODE_FIT)
INPUTS = ("episode_at", "episode_hours", "episode_momentum", "hour_acceleration", "atr_change")


def episode_context(market):
    # A single high-volatility episode can alternate between surge and crash.
    regime = market.market_state.replace({"surge": "stress", "crash": "stress"})
    clock = market.index.to_series()
    start = regime.ne(regime.shift()) | clock.diff().ne(HOUR)
    episode = clock.where(start).ffill().where(regime.notna())
    momentum = market.market_change_1h.groupby(episode).expanding().mean().reset_index(level=0, drop=True).reindex(market.index)
    prior_momentum = momentum.groupby(episode).shift()
    scale = market.avg_atr.clip(lower=.25)
    atr_move = market.avg_atr.groupby(episode).diff().div(scale).fillna(0.)
    return pd.DataFrame({"episode_at": episode, "episode_regime": market.market_state, "episode_hours": (clock - episode).dt.total_seconds() / 3600.,
                         "episode_momentum": np.tanh(momentum / scale),
                         "hour_acceleration": np.tanh((market.market_change_1h - prior_momentum.fillna(market.market_change_1h)) / scale),
                         "atr_change": np.tanh(atr_move)}, index=market.index)


def attach(rows, episodes):
    book = rows.join(episodes, on="signal_at", validate="many_to_one")
    if book[list(INPUTS)].isna().any(axis=None) or not book.episode_at.le(book.signal_at).all():
        raise ValueError("Every exact price comparison needs an episode classified from already closed market hours")
    return book


def design(rows):
    age = np.tanh(rows.episode_hours / 6.)
    strength = rows.prefill_price_up - rows.prefill_price_down
    moving = rows.episode_momentum
    acceleration = rows.hour_acceleration
    severe = rows.market_regime.isin(("surge", "crash"))
    additions = [age, moving, acceleration, rows.atr_change, age * strength, age * moving, .5 * moving * severe, .5 * acceleration * severe]
    return np.column_stack([JOINT.design(rows), *additions])


def fit(rows, prior):
    first = ~rows.duplicated(["episode_at", "verdict"]).to_numpy()
    support = rows.loc[first, "price_sign"].value_counts()
    if min(support.get(-1., 0), support.get(1., 0)) < MIN_CALIBRATION:
        raise ValueError("A regime-episode fit needs earlier independent examples on each price side")
    return {CONTEXT: JOINT.fit(rows, prior, inputs=design(rows)),
            EPISODE_FIT: JOINT.fit(rows.loc[first], prior[first], inputs=design(rows.loc[first]))}, int(first.sum())


def score(rows, prior, original, trials):
    result = {REFERENCE: JOINT.quote(rows, JOINT.distribution(prior, JOINT.design(rows), original), retain_price=False)}
    for method, coefficients in trials.items():
        candidate = JOINT.quote(rows, JOINT.distribution(prior, design(rows), coefficients), retain_price=False)
        if not candidate.verdict.eq(np.where(candidate.signed_strength.ge(0.), "LONG", "SHORT")).all():
            raise ValueError("Price signal and score direction must agree on every episode candidate")
        result[method] = candidate
    return result


def independent_rows(reference):
    first = reference.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True]).drop_duplicates("episode_at")
    return STUDY.AUDIT.BOOK(first)


def metric(rows):
    return {**baseline.failures(rows), "independent_episodes": rows.episode_at.nunique()}


def slices(reference, alternative):
    result = {}
    state_sides = {("all", "all"): reference.index}
    state_sides.update(reference.groupby(["market_regime", "verdict"]).groups)
    for (state, side), rows in state_sides.items():
        control, updated = reference.loc[rows], alternative.loc[rows]
        candidates = {}
        for cut in baseline.CUTS:
            fixed, selected = SEVERITY.matched_entries(control, updated, strata=SEVERITY.GROUPS, fixed_cut=cut, trial_cut=cut)
            exact = SEVERITY.entries(updated, cut)
            paired = SEVERITY.robust_comparison(fixed, selected)
            paid = observed_target(exact.net_pct)
            candidates[f"{cut:.2f}"] = {"all_at_cut": paid, "same_count": paired,
                                        "extra_price_hits_at_same_count": int(selected.direction_hit.sum() - fixed.direction_hit.sum()),
                                        "passes": bool(paired["passes"] and paid["meets_55_and_positive_net_in_this_sample"]
                                                       and selected.direction_hit.sum() >= fixed.direction_hit.sum())}
        result[f"{state}/{side}"] = {"fixed": metric(control), "trial": metric(updated), "by_cut": candidates}
    return result


def run():
    _, year, later, independent, terms, _, additional, sources = AGREEMENT.sources()
    material = JOINT.OUT.read_bytes()
    registration = json.loads(baseline.observer.RECEIPT.read_bytes())
    key = sha256(material).hexdigest()
    if registration["replay_sha256"] != key:
        raise ValueError("The comparator must be the registered exact joint outcome score")
    original = json.loads(material)["evidence"]
    market = STUDY.PAYOFF.funded.market_history(kst_now(), start=year.signal_at.min().floor("D") - pd.Timedelta(days=7))
    episodes = episode_context(market)
    fit_source = year.loc[~year.added_low_score]
    range_rows, range_hash = JOINT.load_range(later, additional, terms, sources)
    extra = JOINT.analog.additional_inputs(independent[0], additional)
    with threadpool_limits(limits=2):
        earlier, anchors, chronology = JOINT.earlier_base(year, terms)
        earlier = attach(earlier, episodes)
        if not earlier.complete_at.add(baseline.FILL_LAG).lt(REF.START).all():
            raise ValueError("Episode training needs only exact labels paid before the 2026 test")
        fits, fit_count = fit(earlier, anchors)
        fixed = CURVE.forecast(fit_source, later.assign(cohort=JOINT.LATER), terms=terms)[CURVE.CURVES[-1]]
        cohorts = {JOINT.LATER: fixed, extra.cohort.iat[0]: extra, range_rows.cohort.iat[0]: range_rows}
        held = {name: score(attach(rows, episodes), JOINT.prior_distribution(fit_source, rows, terms),
                            np.asarray(original["frozen_coefficients"]), fits) for name, rows in cohorts.items()}
    for name, scored in held.items():
        registered = original["comparisons"][name][JOINT.METHODS[1]]["eligible_directions"]["trial"]
        if registered != SEVERITY.directions(scored[REFERENCE]):
            raise ValueError("The archived price and payout comparison must reproduce the registered joint result")

    combined = {method: pd.concat([scores[method].assign(cohort=name) for name, scores in held.items()], ignore_index=True) for method in METHODS}
    baseline_all = combined[REFERENCE]
    episode_sample = independent_rows(baseline_all).index
    separated = baseline_all.loc[episode_sample]
    output = {name: {method: slices(group, combined[method].loc[group.index]) for method in METHODS[1:]}
              for name, group in separated.groupby("cohort")}
    frames = {method: SEVERITY.admission_frames(separated.assign(cohort=JOINT.LATER), combined[method].loc[episode_sample].assign(cohort=JOINT.LATER))
              for method in METHODS[1:]}
    adaptive = ARCHIVE.observe(frames, JOINT.LATER, cross_calendar=False)
    availability = {name: {state: {"quoted_contracts": int(frame.market_regime.eq(state).sum()),
                                  "episodes_within_calendar": int(frame.loc[frame.market_regime.eq(state), "episode_at"].nunique()),
                                  "independent_across_calendars": int((separated.cohort.eq(name) & separated.market_regime.eq(state)).sum())}
                           for state in ARCHIVE.policy.REGIMES} for name, frame in baseline_all.groupby("cohort")}
    last_settlement = (earlier.complete_at + baseline.FILL_LAG).max().isoformat()
    evidence = {"frozen_at_kst": REF.START.isoformat(), "latest_prior_settlement_kst": last_settlement,
                "training": [{"frozen_at_kst": REF.START.isoformat(), "latest_prior_settlement_kst": last_settlement}],
                "parent_chronology": chronology, "earlier_paid_labels": len(earlier), "earlier_first_per_episode_and_side": fit_count,
                "coefficients": {key: value.tolist() for key, value in fits.items()}, "availability": availability, "independent": output,
                "original_labels_different_from_episode_feed": int(baseline_all.market_regime.ne(baseline_all.episode_regime).sum()),
                "adaptive_six_hours": adaptive}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                    "sources": {**sources, "range_positioning_confirmation_sha256": range_hash, "registered_outcome_sha256": key},
                    "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence), "scope": "Learn how price direction and cost clearance change with closed "
                    "episode age, accumulated price impulse, a change in the last hour, and volatility. Keep flips between surge and crash inside "
                    "the same stress episode. Validate once per episode at the original contract and clock, with both labels and candidate scores "
                    "from the archived preselected 2026 calendars. The historical clocks are not new forward observations."})
    print("Quoted clocks versus distinct episodes by regime", availability, flush=True)
    print("First-per-episode-and-side fit", fit_count, "from", len(earlier), "exact earlier forecasts", flush=True)
    for cohort, alternatives in output.items():
        print(cohort, {method: (test["all/all"]["fixed"]["price_hits"], test["all/all"]["trial"]["price_hits"],
                                test["all/all"]["trial"]["subjects"]) for method, test in alternatives.items()}, flush=True)
    print("Six-hour admissions", adaptive["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
