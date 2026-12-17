"""Recalibrate the sealed equal price blend without changing its chosen sides."""

import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_paired_model_pool as pool
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


PARENT, RANK, REPLAY = pool.PARENT, pool.RANK, pool.REPLAY
OUT = pool.OUT.with_stem("score_entry_binance_candle_pool_score_calibration")
RAW, EQUAL = pool.RAW, pool.EQUAL
PRICE, HURDLE, POOLED, CONTEXT = "physical_confidence", "cost_clearance", "joint_calibration", "regime_side_calibration"
METHODS = (PRICE, HURDLE, POOLED, CONTEXT)
LOOKBACK, HALF_LIFE, MIN_FIT = pool.LOOKBACK, pool.HALF_LIFE, 36
CONFIG = {"cadence": "weekly", "lookback_days": LOOKBACK.days, "half_life_days": HALF_LIFE,
          "minimum_labels": MIN_FIT, "focus": "down/SHORT", "regime_interaction_scale": .5}
FIELDS = [*PARENT.FIELDS, "disagreement", "fit_boundary", "conditional_correct", "conditional_clearance"]


def anchor(rows):
    up, down = rows.price_up_probability, rows.price_down_probability
    selected = up.where(rows.verdict.eq("LONG"), down)
    movement = up + down
    if (not rows.verdict.eq(np.where(up.ge(down), "LONG", "SHORT")).all()
            or not movement.between(1.e-10, 1. + 1.e-10).all()
            or not rows.probability.between(0., selected + 1.e-10).all()):
        raise ValueError("Use finite gross probabilities and a consistent sealed paid score")
    return rows.assign(movement=movement, conditional_correct=selected / movement,
                       conditional_clearance=rows.probability.div(selected).clip(0., 1.), original_up_nonflat=up / movement)


def design(rows, probability, contextual):
    score = logit(rows[probability].clip(1.e-4, 1. - 1.e-4)).to_numpy()
    cells = [np.ones(len(rows)), score - (1. if probability == "conditional_clearance" else 0.)]
    if contextual:
        short = rows.verdict.eq("SHORT").to_numpy(dtype=float)
        regimes = [rows.market_regime.eq(state).to_numpy(dtype=float) for state in PARENT.policy.REGIMES]
        cells.extend([short, rows.disagreement.to_numpy(dtype=float), *regimes])
        cells.extend(.5 * state * short for state in regimes)
    return np.column_stack(cells)


def calibrate(prior, offered, probability, target, review, *, contextual):
    label = prior[target]
    count = len(label)
    enough = count >= MIN_FIT and min(int(label.sum()), int((~label).sum())) >= 6
    if not enough:
        return offered[probability], False
    age = (review - prior.complete_at).dt.total_seconds().to_numpy() / 86_400.
    mass = np.exp2(-age / HALF_LIFE)
    x = design(prior, probability, contextual)
    # A positive slope preserves score order within a market and agreement context.
    bounds = ((None, None), (-.65, 1.)) + ((None, None),) * (x.shape[1] - 2)
    beta = pool.consensus.direction.fit_research_adjustment(x, prior[probability], label, mass, bounds=bounds)
    odds = logit(offered[probability].clip(1.e-4, 1. - 1.e-4))
    calibrated = expit(odds + design(offered, probability, contextual) @ beta)
    return calibrated, True


def rate(offered, correct, clearance):
    # The price blend owns the direction. Confidence below even odds is kept at its floor.
    correct = correct.clip(lower=.5 + 1.e-9)
    long = offered.verdict.eq("LONG")
    selected = offered.movement * correct
    opposite = offered.movement - selected
    up, down = selected.where(long, opposite), opposite.where(long, selected)
    strength = up - down
    score = selected * clearance
    if (not offered.verdict.eq(np.where(strength.ge(0.), "LONG", "SHORT")).all()
            or not score.between(0., selected + 1.e-10).all()):
        raise ValueError("Confidence and paid score must remain tied to the original side")
    return offered.assign(price_up_probability=up, price_down_probability=down, signed_strength=strength,
                          original_up_nonflat=up / offered.movement, probability=score,
                          conditional_correct=correct, conditional_clearance=clearance)


def walk(book, *, excluded=None, history=None):
    boundary = (book.signal_at - pd.Timedelta(nanoseconds=1)).dt.to_period("W-SUN").dt.start_time
    reference = book if history is None else history
    available = reference.complete_at + PARENT.policy.READY_LAG
    partitions = {name: [] for name in METHODS}
    chronology = []
    allowed = reference.cohort.ne(excluded)
    for review, offered in book.groupby(boundary, sort=True):
        prior = reference.loc[allowed & available.lt(review) & reference.signal_at.ge(review - LOOKBACK)]
        price_labels = prior.loc[prior.price_sign.ne(0.)]
        cost_labels = price_labels.loc[price_labels.direction_hit]
        estimates, fitted = {}, {}
        for contextual in (False, True):
            correct, used_price = calibrate(price_labels, offered, "conditional_correct", "direction_hit", review,
                                            contextual=contextual)
            clears, used_cost = calibrate(cost_labels, offered, "conditional_clearance", "funded_win", review,
                                         contextual=contextual)
            estimates[contextual] = (correct, clears)
            fitted[contextual] = used_price or used_cost
        correct, clears = estimates[False]
        configurations = {PRICE: (correct, offered.conditional_clearance), HURDLE: (offered.conditional_correct, clears),
                          POOLED: (correct, clears), CONTEXT: estimates[True]}
        for name, factors in configurations.items():
            partitions[name].append(rate(offered, *factors).assign(fit_boundary=review))
        chronology.append({"fit_boundary": review.isoformat(), "first_forecast": offered.signal_at.min().isoformat(),
                           "latest_training_receipt": available.loc[prior.index].max().isoformat() if len(prior) else None,
                           "sources": sorted(prior.cohort.unique()), "matured_price_labels": len(price_labels),
                           "matured_cost_labels": len(cost_labels), "fitted_pooled": fitted[False], "fitted_context": fitted[True]})
    return {name: pd.concat(rows).sort_index() for name, rows in partitions.items()}, chronology


def evidence(raw, equal, predictions, calendar):
    mask = raw.cohort.eq(calendar) if calendar != RANK.COMBINED else pd.Series(True, index=raw.index)
    down_short = mask & equal.market_regime.eq("down") & equal.verdict.eq("SHORT")
    priced = pool.consensus.rates_with_funding({RAW: raw, EQUAL: equal, **predictions})
    scopes = {"all": mask, "down_short": down_short}
    scopes.update({f"{state}/{side}": mask & equal.market_regime.eq(state) & equal.verdict.eq(side)
                   for state, side in equal[["market_regime", "verdict"]].drop_duplicates().itertuples(index=False, name=None)})
    diagnostics = {scope: {name: pool.consensus.attribution(priced[RAW], arm, priced[EQUAL], selected, baseline_name=EQUAL)
                           for name, arm in priced.items()} for scope, selected in scopes.items()}
    frames = {name: REPLAY.admission_frames(priced[RAW], rows if calendar != RANK.COMBINED else rows.assign(cohort=calendar))
              for name, rows in priced.items()}
    sequential = PARENT.walk.observe(frames, calendar, cross_calendar=calendar != RANK.COMBINED, cuts=PARENT.policy.CUTS)
    return {"results": diagnostics, "six_hour_rules": sequential}


def source_book():
    parent, _, _, carry, terms, sources = pool.consensus.recovery.dissent.load_inputs()
    previous, digest = PARENT.archive.source_book(pool.OUT, terms)
    if (any(previous["sources"][name] != value for name, value in sources.items())
            or PARENT.STUDY.proof_hash(previous["plan"]) != previous["seal_sha256"]):
        raise ValueError("Reproduce the settled source lineage and sealed equal blend")
    choices = [previous["plan"][cal][EQUAL] for cal in (RANK.COMBINED, *RANK.CALENDARS)]
    if any(choices[0] != choice for choice in choices[1:]):
        raise ValueError("The static equal blend must be identical across independent protocol arms")
    exact, coverage, _ = PARENT.settled_predictions(parent, carry)
    raw = exact[RAW]
    raw = anchor(raw.assign(cohort=raw.cohort.where(raw.cohort.eq("primary_2026"), "other_calendars")))
    equal = anchor(PARENT.REF.PARSE(pd.DataFrame(choices[0])))
    if coverage["missing_across_all_calendars"] or not raw[PARENT.REF.KEYS].equals(equal[PARENT.REF.KEYS]):
        raise ValueError("Every sealed selection needs the original exact four-hour receipts")
    equal = pool.consensus.lead.study.score_funded({EQUAL: equal}, raw)[EQUAL]
    equal = equal.assign(funded_win=equal.net_pct.gt(0.))
    return raw, equal, terms, {**sources, pool.OUT.name: digest}


def main():
    raw, equal, terms, sources = source_book()
    with threadpool_limits(limits=1):
        cases = {calendar: walk(equal, excluded=calendar if calendar in RANK.CALENDARS else None)
                 for calendar in (RANK.COMBINED, *RANK.CALENDARS)}
    plan = {cal: {name: PARENT.CROSS.RECORD(rows.assign(fit_boundary=rows.fit_boundary.map(pd.Timestamp.isoformat)), FIELDS)
                  for name, rows in models.items()} for cal, (models, _) in cases.items()}
    report = {**terms, "status": "sealed_before_evaluation", "observed_at_kst": kst_now().isoformat(),
              "sources": sources, "plan": plan, "seal_sha256": PARENT.STUDY.proof_hash(plan),
              "settings": CONFIG, "scope": "Use the sealed equal directional blend and preserve its chosen long or short. Fit monotone "
              "probability calibrations for price direction and conditional cost clearance separately, and together with "
              "regime, side and original head disagreement. Exclude the full evaluated calendar and use only previously "
              "matured receipts. Follow up on down-market shorts with the same nominations, holding time, paid costs and funding."}
    if OUT.exists():
        archived = json.loads(OUT.read_bytes())
        if any(archived[key] != report[key] for key in ("sources", "seal_sha256", "settings")):
            raise ValueError("The sealed calibration test cannot be replaced after evaluating its historical results")
        report["observed_at_kst"] = archived["observed_at_kst"]
    else:
        write_json(OUT, report)
    outcomes = {}
    for calendar, (models, chronology) in cases.items():
        result = evidence(raw, equal, models, calendar)
        outcomes[calendar] = {**result, "fit_chronology": chronology}
        for scope in ("all", "down_short"):
            print(calendar, scope, {name: (row["admitted_at_55"]["wins"], row["admitted_at_55"]["n"],
                  round(row["admitted_at_55"]["sum_net_pct"], 2)) for name, row in result["results"][scope].items()}, flush=True)
        print(calendar, "adaptive", result["six_hour_rules"]["positions"]["paid"]["n"], flush=True)
    write_json(OUT, {**report, "status": "historical_validation", "evidence": outcomes,
                     "evidence_sha256": PARENT.STUDY.proof_hash(outcomes)})


if __name__ == "__main__":
    main()
