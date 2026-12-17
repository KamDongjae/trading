"""Fit a convex direction forecast to the paired errors of three sealed models."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_consensus_error as consensus
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


PARENT, REPLAY, CONFIDENCE = consensus.PARENT, consensus.REPLAY, consensus.CONFIDENCE
RANK, RAW = consensus.rank, consensus.RAW
OUT = PARENT.OUT.with_stem("score_entry_binance_candle_paired_model_pool")
HEADS = ("registered", "hourly", "delayed_minute")
EQUAL, POOLED, LOCAL = "equal_price_pool", "paired_error_pool", "regime_agreement_pool"
FROZEN_COST = "registered_direction_common_cost"
METHODS = (EQUAL, POOLED, LOCAL)
FLAT_WEIGHTS = np.full(len(HEADS), 1. / len(HEADS))
MIN_FIT, MIN_LOCAL = 48, 18
LOOKBACK, HALF_LIFE = pd.Timedelta(days=180), 60.
RIDGE = .04
CONFIG = {"cadence": "weekly", "lookback_days": LOOKBACK.days, "half_life_days": HALF_LIFE,
          "minimum_fit": MIN_FIT, "minimum_local": MIN_LOCAL, "ridge": RIDGE}
FIELDS = [*PARENT.FIELDS, "disagreement", "fit_boundary", "weight_registered", "weight_hourly", "weight_delayed_minute"]


def prepare(parent, labels):
    raw, hourly, minute = consensus.recovery.paired_label_forecasts(parent, labels)
    original_side = raw.price_up_probability.where(raw.verdict.eq("LONG"), raw.price_down_probability)
    rows = REPLAY.attach_prior(raw.assign(original_hurdle=raw.probability.div(original_side)))
    return rows.assign(cohort=rows.cohort.where(rows.cohort.eq("primary_2026"), "other_calendars"),
                       registered=rows.original_up_nonflat,
                       hourly=hourly.price_up_probability.div(hourly.price_up_probability + hourly.price_down_probability),
                       delayed_minute=minute.price_up_probability.div(minute.price_up_probability + minute.price_down_probability),
                       disagreement=~(raw.verdict.eq(hourly.verdict) & raw.verdict.eq(minute.verdict)))


def mixture_weights(prior, review, anchor, minimum):
    if not consensus.enough_labels(prior, minimum):
        return anchor, False
    forecasts = prior[list(HEADS)].to_numpy()
    labels = prior.price_sign.gt(0.).to_numpy(dtype=float)
    ages = (review - prior.complete_at).dt.total_seconds().to_numpy() / 86_400.
    mass = np.exp2(-ages / HALF_LIFE)
    mass /= mass.sum()

    def objective(weights):
        # Fit the ensemble loss, retaining the cross-products between the paired errors.
        residual = forecasts @ weights - labels
        delta = weights - anchor
        loss = mass @ np.square(residual) + RIDGE * (delta @ delta)
        grad = 2. * (forecasts.T @ (mass * residual) + RIDGE * delta)
        return loss, grad

    result = minimize(objective, anchor, jac=True, method="SLSQP", bounds=[(0., 1.)] * len(HEADS),
                      constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.,
                                   "jac": lambda weights: np.ones_like(weights)},
                      options={"ftol": 1.e-12})
    if not result.success or not np.isclose(result.x.sum(), 1.) or not np.isfinite(result.x).all():
        raise ValueError("The direction blend needs finite weights with unit total")
    return result.x, True


def fit_weights(book, *, excluded=None):
    boundaries = (book.signal_at - pd.Timedelta(nanoseconds=1)).dt.to_period("W-SUN").dt.start_time
    ready = book.complete_at + PARENT.policy.READY_LAG
    eligible = book.price_sign.ne(0.) & book.cohort.ne(excluded)
    pools = {name: pd.DataFrame(np.tile(FLAT_WEIGHTS, (len(book), 1)), index=book.index, columns=HEADS)
             for name in METHODS}
    chronology = []
    for start, offered in book.groupby(boundaries, sort=True):
        prior = book.loc[eligible & ready.lt(start) & book.signal_at.ge(start - LOOKBACK)]
        pooled, fitted = mixture_weights(prior, start, FLAT_WEIGHTS, MIN_FIT)
        pools[POOLED].loc[offered.index] = pooled
        context_fits = 0
        for (state, disagreement), group in offered.groupby(["market_regime", "disagreement"], sort=True):
            context = prior.loc[prior.market_regime.eq(state) & prior.disagreement.eq(disagreement)]
            local, used = mixture_weights(context, start, pooled, MIN_LOCAL)
            pools[LOCAL].loc[group.index] = local
            context_fits += int(used)
        chronology.append({"fit_boundary": start.isoformat(), "first_forecast": offered.signal_at.min().isoformat(),
                           "latest_training_receipt": ready.loc[prior.index].max().isoformat() if len(prior) else None,
                           "sources": sorted(prior.cohort.unique()), "label_count": len(prior),
                           "fitted_pooled": fitted, "context_fits": context_fits})
    return pools, boundaries, chronology


def rate(book, conditional, costs):
    up = (1. - book.original_flat) * conditional
    down = (1. - book.original_flat) * (1. - conditional)
    strength = up - down
    is_long = strength.ge(0.)
    score = (up * costs["LONG"]).where(is_long, down * costs["SHORT"])
    if not score.between(0., np.maximum(up, down) + 1.e-10).all():
        raise ValueError("Entry score must remain consistent with the price-based side")
    return book.assign(price_up_probability=up, price_down_probability=down, signed_strength=strength,
                       verdict=np.where(is_long, "LONG", "SHORT"), original_up_nonflat=conditional, probability=score)


def evaluate(raw, predictions, target):
    priced = consensus.rates_with_funding({RAW: raw, **predictions})
    allowed = raw.cohort.eq(target) if target != RANK.COMBINED else pd.Series(True, index=raw.index)
    scopes = {"all": allowed, "disagreement": allowed & raw.disagreement,
              "unanimous": allowed & ~raw.disagreement}
    scopes.update({f"{state}/{side}": allowed & raw.market_regime.eq(state) & raw.verdict.eq(side)
                   for state, side in raw[["market_regime", "verdict"]].drop_duplicates().itertuples(index=False, name=None)})
    results = {scope: {name: consensus.attribution(priced[RAW], rows, priced[EQUAL], mask, baseline_name=EQUAL)
                       for name, rows in priced.items()} for scope, mask in scopes.items()}
    frames = {name: REPLAY.admission_frames(priced[RAW], rows if target != RANK.COMBINED else rows.assign(cohort=target))
              for name, rows in priced.items()}
    walk = PARENT.walk.observe(frames, target, cross_calendar=target != RANK.COMBINED, cuts=PARENT.policy.CUTS)
    return {"results": results, "six_hour_rules": walk}


def main():
    parent, labels, _, carry, terms, sources = consensus.recovery.dissent.load_inputs()
    book = prepare(parent, labels)
    seed, seed_sources = CONFIDENCE.training_book()
    if not (seed.complete_at + PARENT.policy.READY_LAG).lt(PARENT.REF.START).all():
        raise ValueError("The shared execution hurdle must be fitted before the evaluation year")
    exact, coverage, _ = PARENT.settled_predictions(parent, carry)
    if coverage["missing_across_all_calendars"]:
        raise ValueError("All fixed four-hour windows need the original two-sided price and funding receipts")
    book = consensus.lead.study.score_funded({RAW: book}, exact[RAW])[RAW]
    cases, plan = {}, {}
    with threadpool_limits(limits=1):
        clearance = CONFIDENCE.conditional_costs(book, CONFIDENCE.fit_costs(seed.loc[seed.price_sign.ne(0.)]))
        for target in (RANK.COMBINED, *RANK.CALENDARS):
            weights, boundary, history = fit_weights(book, excluded=None if target == RANK.COMBINED else target)
            fixed = rate(book, book.original_up_nonflat, clearance)
            models = {FROZEN_COST: fixed}
            for name, blend in weights.items():
                forecast = rate(book, (blend * book[list(HEADS)]).sum(axis=1), clearance)
                models[name] = forecast.join(blend.add_prefix("weight_"), validate="one_to_one")
            cases[target] = (models, history)
            plan[target] = {name: PARENT.CROSS.RECORD(rows.assign(fit_boundary=boundary.map(pd.Timestamp.isoformat)),
                                                     FIELDS if name in METHODS else FIELDS[:-len(HEADS)])
                            for name, rows in models.items()}
    report = {**terms, "status": "sealed_before_evaluation", "observed_at_kst": kst_now().isoformat(),
              "sources": {**sources, **seed_sources}, "plan": plan, "seal_sha256": PARENT.STUDY.proof_hash(plan),
              "settings": CONFIG, "scope": "Use three already sealed price forecasts on the same fixed contracts, four-hour "
              "entry and exit clocks, costs and funding. Compare a fixed equal blend against convex weights trained on "
              "earlier paired Brier errors, pooled and by market regime and head disagreement. Independent fits omit the "
              "entire evaluation calendar. The fourth benchmark uses the original direction and the same frozen 2025 cost model. "
              "The six-hour rule still requires later confirmation and validated wins and profit at fixed costs."}
    if OUT.exists():
        previous = json.loads(OUT.read_bytes())
        if any(previous[key] != report[key] for key in ("sources", "seal_sha256", "settings")):
            raise ValueError("The sealed model-pool comparison cannot be changed after evaluation")
        report["observed_at_kst"] = previous["observed_at_kst"]
    else:
        write_json(OUT, report)
    evidence = {}
    for target, (models, history) in cases.items():
        record = evaluate(book, models, target)
        evidence[target] = {**record, "fit_chronology": history}
        for name, row in record["results"]["all"].items():
            paid = row["admitted_at_55"]
            print(target, name, "direction", row["actual_direction_hits"], "/", row["nominees"],
                  "paid", paid["wins"], "/", paid["n"], "net", round(paid["sum_net_pct"], 3), flush=True)
        print(target, "adaptive", record["six_hour_rules"]["positions"]["paid"]["n"], flush=True)
    write_json(OUT, {**report, "status": "historical_validation", "evidence": evidence,
                     "evidence_sha256": PARENT.STUDY.proof_hash(evidence)})


if __name__ == "__main__":
    main()
