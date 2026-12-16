"""Test earlier-only model weights on exact Binance four-hour price and funded outcomes."""

from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_direction_confidence as confidence
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


ARCHIVE, STUDY, REPLAY = confidence.ARCHIVE, confidence.STUDY, confidence.replay
OUTPUT = confidence.OUTPUT.with_stem("score_entry_binance_candle_direction_model_weights")
MODELS = ("raw", *ARCHIVE.trend.METHODS)
FORECAST = ["prefill_price_up", "prefill_price_down"]
HALF_LIFE_DAYS = 60
PRIOR_CLOCKS = 24
TEMPERATURE = 12.
VARIANTS = ("equal_weights", "global_price_weights", "regime_price_weights", "regime_paid_weights")


def sealed_probabilities(book, forecasts):
    heads = [book[["price_up_probability", "price_down_probability"]].to_numpy()]
    for model in MODELS[1:]:
        rows = book[ARCHIVE.REF.KEYS].merge(forecasts[model], on=ARCHIVE.REF.KEYS, how="left", validate="one_to_one")
        probabilities = rows[FORECAST].to_numpy()
        sign = probabilities[:, 0] - probabilities[:, 1]
        if (not rows.verdict.eq(np.where(sign >= 0., "LONG", "SHORT")).all()
                or not np.allclose(sign, rows.signed_strength, rtol=0., atol=1.e-12)):
            raise ValueError("Each sealed model must reproduce its recorded direction and strength")
        heads.append(probabilities)
    prices = np.stack(heads, axis=1)
    moving = prices.sum(axis=2)
    if (not np.isfinite(prices).all() or np.any(prices < 0.) or np.any((moving <= 0.) | (moving > 1. + 1.e-12))
            or set(book.signal_at.dt.year) != {2026}):
        raise ValueError("Use finite probabilities on the earlier sealed independent calendars")
    return prices


def settled_losses(book, prices, clear):
    moved = np.column_stack([book.price_sign.gt(0.), book.price_sign.lt(0.), book.price_sign.eq(0.)])
    distribution = np.dstack([prices, 1. - prices.sum(axis=2)])
    won = book[["long_net_pct", "short_net_pct"]].gt(0.).to_numpy()
    price_error = np.square(distribution - moved[:, None, :]).mean(axis=2)
    paid_error = np.square(prices * clear[:, None, :] - won[:, None, :]).mean(axis=2)
    losses = pd.DataFrame(np.concatenate([price_error, paid_error], axis=1),
                          columns=[f"{event}/{model}" for event in ("price", "paid") for model in MODELS])
    fields = ["signal_at", "complete_at", "market_regime", "cohort"]
    if book.groupby("signal_at")[fields[1:]].nunique().gt(1).any(axis=None):
        raise ValueError("Use one vote per non-overlapping signal clock")
    clocks = pd.concat([book[fields], losses], axis=1).groupby(fields, as_index=False).mean(numeric_only=True)
    return clocks.assign(ready_at=clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG)


def model_weights(contexts, errors, ages, state):
    prior = PRIOR_CLOCKS / len(MODELS)
    global_losses = (ages @ errors + prior) / (ages.sum() + PRIOR_CLOCKS)
    local = ages * contexts
    regime_losses = (local @ errors + PRIOR_CLOCKS * global_losses) / (local.sum() + PRIOR_CLOCKS)
    return softmax(-TEMPERATURE * (regime_losses if state else global_losses))


def walk(book, prices, clear, losses, *, independent):
    weights = {name: np.full(prices.shape[:2], 1. / len(MODELS)) for name in VARIANTS}
    # A forecast at the review instant still uses the previous sealed review.
    reviews = (book.signal_at - pd.Timedelta(nanoseconds=1)).dt.floor(ARCHIVE.CADENCE)
    tape = []
    for (review, calendar), indices in book.groupby([reviews, "cohort"]).groups.items():
        prior = losses.loc[losses.ready_at.lt(review)]
        if independent:
            prior = prior.loc[prior.cohort.ne(calendar)]
        ages = np.exp2(-(review - prior.ready_at).dt.total_seconds().to_numpy() / (86_400 * HALF_LIFE_DAYS))
        errors = {event: prior[[f"{event}/{model}" for model in MODELS]].to_numpy() for event in ("price", "paid")}
        for state, group in book.loc[indices].groupby("market_regime"):
            match = prior.market_regime.eq(state).to_numpy()
            for name, event, local in (("global_price_weights", "price", False), ("regime_price_weights", "price", True),
                                        ("regime_paid_weights", "paid", True)):
                weights[name][group.index] = model_weights(match, errors[event], ages, local)
            tape.append({"review_at_kst": review.isoformat(), "first_signal_at_kst": group.signal_at.min().isoformat(),
                         "latest_prior_receipt_kst": prior.ready_at.max().isoformat() if len(prior) else None,
                         "evaluation_calendar": calendar, "regime": state, "earlier_clocks": len(prior),
                         "earlier_regime_clocks": int(match.sum()), "earlier_calendars": sorted(prior.cohort.unique())})
    return {name: scored(book, np.einsum("ij,ijk->ik", weight, prices), clear) for name, weight in weights.items()}, tape, {
        state: {name: dict(zip(MODELS, weight[group.index].mean(axis=0).tolist())) for name, weight in weights.items()}
        for state, group in book.groupby("market_regime")}


def scored(book, prices, clear):
    up, down = prices.T
    long = up >= down
    return book.assign(verdict=np.where(long, "LONG", "SHORT"), price_up_probability=up, price_down_probability=down,
                       original_up_nonflat=up / (up + down), probability=np.where(long, up * clear[:, 0], down * clear[:, 1]),
                       direction_hit=book.price_sign.eq(np.where(long, 1, -1)),
                       net_pct=book.long_net_pct.where(long, book.short_net_pct))


def compare(rows, models):
    raw, anchor = (models[name].loc[rows.index] for name in ("registered", "raw_common_cost"))
    scores = {name: confidence.summarize(model.loc[rows.index], anchor, raw, baseline_name="raw_common_cost")
              for name, model in models.items()}
    return scores


def adaptive_admission(book, models):
    # Simulate ordinary operation too, with all previously settled observations available.
    raw = book.assign(cohort="chronological_2026")
    frames = {name: REPLAY.admission_frames(raw, rows.assign(cohort=raw.cohort))
              for name, rows in {"registered": book, **models}.items()}
    return ARCHIVE.observe(frames, "chronological_2026", cross_calendar=False)


def main():
    book, forecasts, terms, _ = ARCHIVE.sources()
    book = REPLAY.attach_prior(book.reset_index(drop=True))
    training, sources = confidence.training_book()
    with threadpool_limits(limits=2):
        fit = confidence.fit_costs(training.loc[training.price_sign.ne(0.)])
    hurdles = confidence.conditional_costs(book, fit)
    clear = np.column_stack([hurdles["LONG"], hurdles["SHORT"]])
    prices = sealed_probabilities(book, forecasts)
    losses = settled_losses(book, prices, clear)
    independent, chronology, profile = walk(book, prices, clear, losses, independent=True)
    chronological, operating_chronology, _ = walk(book, prices, clear, losses, independent=False)
    benchmarks = {"registered": book, "raw_common_cost": scored(book, prices[:, 0], clear)}
    models = {**benchmarks, **independent}
    by_calendar = dict(tuple(book.groupby("cohort")))
    states = {state: book.loc[book.market_regime.eq(state)] for state in confidence.REGIMES}
    scopes = {"all": book, **by_calendar, **{f"regime/{state}": group for state, group in states.items() if len(group)}}
    outcomes = {scope: compare(group, models) for scope, group in scopes.items()}
    contextual = {state: {calendar: compare(selected, models) for calendar, selected in group.groupby("cohort")}
                  for state, group in states.items()}
    repeated = {model: [state for state, calendars in contextual.items() if len(calendars) >= 2
                        and all(a[model]["matched_at_55_vs_raw_common_cost"]["passes"] for a in calendars.values())]
                for model in VARIANTS}
    files = (ARCHIVE.trend.OUT, ARCHIVE.extension.OUT, ARCHIVE.OUT, ARCHIVE.rank.OUT)
    evidence = {"compared_clocks": len(losses), "earlier_cost_fit_n": len(training),
                "latest_cost_fit_receipt_kst": (training.complete_at.max() + STUDY.AUDIT.SETTLEMENT_LAG).isoformat(),
                "models": MODELS, "independent": outcomes, "by_regime_and_calendar": contextual,
                "regimes_passing_across_calendars": repeated, "mean_independent_weights_by_regime": profile,
                "independent_weight_chronology": chronology, "operating_weight_chronology": operating_chronology,
                "operating_outcomes": compare(book, {**benchmarks, **chronological}),
                "adaptive_six_hours": adaptive_admission(book, chronological)}
    write_json(OUTPUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "half_life_days": HALF_LIFE_DAYS, "prior_clocks": PRIOR_CLOCKS, "temperature": TEMPERATURE,
        "sources": {**sources, **{path.name: sha256(path.read_bytes()).hexdigest() for path in files}},
        "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence), "scope": (
            "Compare four sealed price forecasts. Every six hours exponential weights use earlier settled, clock-averaged Brier errors. "
            "Shrink each market regime toward all regimes. Independent evaluation omits the current calendar entirely when computing weights. "
            "Every adjusted arm uses the same conditional cost model frozen on 2025 receipts. Choose LONG or SHORT from gross price probability "
            "and apply the same fitted probability of covering costs given that direction. Verify the original fixed entries and compare "
            "the 55-point cutoff under matching counts, months, market regimes, sides and actual costs. The separate operational walk "
            "allows all earlier settled calendars and runs the existing six-hour confirmation gate.")})
    for name, result in outcomes["all"].items():
        paid = result["admitted_at_55"]
        print(name, result["actual_direction_hits"], result["nominees"], paid["n"], paid["wins"], round(paid["sum_net_pct"], 3))
    print("Confirmed six-hour positions:", evidence["adaptive_six_hours"]["positions"]["paid"]["n"])


if __name__ == "__main__":
    main()
