"""Test whether closed BTC-adjusted persistence improves Binance four-hour directions."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_parallel_regime_confirmation as prior
import score_entry_binance_candle_payoff_weighted_direction as direction
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import ROOT, TARGET, kst_now
from simulation_review import write_json


OUT = prior.OUT.with_stem("score_entry_binance_candle_residual_persistence")
RAW, CONTROL, TRIAL = prior.RAW, "calibrated_direction", "residual_persistence"
HORIZON = 4
WINDOW, MIN_HOURS = 168, 120
HOUR = pd.Timedelta(hours=1)
FEATURES = ("continuation_impulse", "reversion_impulse")
REPLAY, CONFIDENCE = direction.REPLAY, direction.confidence


def closed_returns(path):
    prices = pd.read_csv(path, usecols=["ts_kst", "close", "volume"], parse_dates=["ts_kst"])
    bars = prices.drop_duplicates("ts_kst", keep="last").set_index("ts_kst").sort_index().asfreq("h")
    close = bars.close.where(bars.close.gt(0.) & bars.volume.gt(0.))
    returns = np.log(close).diff().mul(100.)
    return returns.set_axis(returns.index + HOUR)


def persistence_features(asset, market):
    market = market.reindex(asset.index).where(asset.notna())
    asset = asset.where(market.notna())
    small_asset, small_market = asset.clip(-5., 5.), market.clip(-5., 5.)
    btc_variance = small_market.rolling(WINDOW, min_periods=MIN_HOURS).var()
    covariance = small_asset.rolling(WINDOW, min_periods=MIN_HOURS).cov(small_market)
    # The fitted hedge at an hour is already known before that hour's return.
    beta = covariance.div(btc_variance.where(btc_variance.gt(1.e-10))).shift(1).clip(-1., 4.)
    residual = (asset - beta * market).clip(-12., 12.)
    impulse = residual.rolling(HORIZON).sum()
    # Exclude all four hours of the current impulse from the persistence estimate and normalization.
    hourly_variance = residual.rolling(WINDOW, min_periods=MIN_HOURS).var().shift(HORIZON)
    impulse_variance = impulse.rolling(WINDOW, min_periods=MIN_HOURS).var().shift(HORIZON)
    reference = (HORIZON * hourly_variance).where(hourly_variance.gt(1.e-10))
    persistence = np.log(impulse_variance.div(reference).clip(.25, 4.))
    scaled = np.tanh(impulse.div(np.sqrt(reference)) / 2.)
    return pd.DataFrame({"continuation_impulse": scaled * persistence.clip(lower=0.),
                         "reversion_impulse": scaled * (-persistence).clip(lower=0.)}, index=asset.index)


def measure(request):
    directory = ROOT / "history_binance"
    market = closed_returns(directory / "binance_BTC_1h.csv")

    def ticker_features(group):
        ticker, rows = group
        path = directory / f"binance_{ticker}_1h.csv"
        if not path.is_file():
            return pd.DataFrame(np.nan, index=rows.index, columns=FEATURES)
        asset = market if ticker == "BTC" else closed_returns(path)
        return persistence_features(asset, market).reindex(pd.DatetimeIndex(rows.signal_at)).set_axis(rows.index)

    with ThreadPoolExecutor(max_workers=4) as pool:
        features = pd.concat(pool.map(ticker_features, request.groupby("ticker", sort=False))).sort_index()
    return request.join(features, validate="one_to_one")


def fit_and_forecast(known, offered):
    nonflat = known.loc[known.price_sign.ne(0.)]
    supported = nonflat.dropna(subset=list(FEATURES))
    target = nonflat.price_sign.gt(0.)
    design = lambda rows: CONFIDENCE.direction_design(rows, "learned_slope")
    bounds = ((None, None),) * (design(nonflat).shape[1] - 1) + ((-.75, 1.),)
    weights = weighted_windows(nonflat)
    base = direction.fit_research_adjustment(design(nonflat), nonflat.original_up_nonflat, target, weights, bounds=bounds)
    past = expit(logit(supported.original_up_nonflat.clip(1.e-4, 1. - 1.e-4)) + design(supported) @ base)
    effects = direction.fit_research_adjustment(supported[list(FEATURES)].to_numpy(), past, supported.price_sign.gt(0.),
                                                weighted_windows(supported), bounds=((0., None), (None, 0.)))
    costs = CONFIDENCE.conditional_costs(offered, CONFIDENCE.fit_costs(nonflat))
    anchor = logit(offered.original_up_nonflat.clip(1.e-4, 1. - 1.e-4)) + design(offered) @ base
    adjustments = offered[list(FEATURES)].fillna(0.).to_numpy() @ effects
    scores = {RAW: offered.assign(signed_strength=offered.price_up_probability - offered.price_down_probability)}
    for name, odds in ((CONTROL, anchor), (TRIAL, anchor + adjustments)):
        conditional = expit(odds)
        up = (1. - offered.original_flat) * conditional
        down = (1. - offered.original_flat) * (1. - conditional)
        long = up.ge(down)
        score = (up * costs["LONG"]).where(long, down * costs["SHORT"])
        scores[name] = offered.assign(price_up_probability=up, price_down_probability=down, signed_strength=up - down,
                                      verdict=np.where(long, "LONG", "SHORT"), probability=score, original_up_nonflat=conditional)
    for rows in scores.values():
        winning_direction = np.maximum(rows.price_up_probability, rows.price_down_probability)
        if (not rows.probability.between(0., winning_direction + 1.e-10).all()
                or not rows.verdict.eq(np.where(rows.signed_strength.ge(0.), "LONG", "SHORT")).all()):
            raise ValueError("The funded score must stay consistent with the forecast price direction")
    return scores, {"settled_nonflat": len(nonflat), "training_with_closed_features": len(supported),
                    "directional_intercept_and_slope": base.tolist(), "persistence_effects": dict(zip(FEATURES, effects))}


def score_funded(forecasts, outcomes):
    keys = prior.REF.KEYS
    prices = outcomes[[*keys, *prior.archive.PAID]]
    priced = {}
    for name, rows in forecasts.items():
        settled = rows.merge(prices, on=keys, how="left", validate="one_to_one")
        if settled[prior.archive.PAID].isna().any(axis=None):
            raise ValueError("Every compared signal needs both paid sides from the original ledger")
        long = settled.verdict.eq("LONG")
        priced[name] = settled.assign(net_pct=settled.long_net_pct.where(long, settled.short_net_pct),
                                      direction_hit=settled.price_sign.eq(np.where(long, 1., -1.)))
    return priced


def matched_capacity(forecasts):
    """Check ranking at equal original volume. The held monthly quota is diagnostic only."""
    ranked = {name: REPLAY.entries(rows, cut=TARGET if name == RAW else 0.) for name, rows in forecasts.items()}
    dimensions = REPLAY.GROUPS
    sizes = [rows.groupby(dimensions).size() for rows in ranked.values()]
    quota = pd.concat(sizes, axis=1).fillna(0.).min(axis=1).rename("allowed")
    matched = {}
    for name, rows in ranked.items():
        rank = rows.groupby(dimensions, sort=False).cumcount()
        matched[name] = rows.loc[rank.lt(rows.join(quota, on=dimensions).allowed)]
    trial = matched[TRIAL]
    return {"original_budget": len(ranked[RAW]), "matched_n": len(trial),
            "price_direction_hits": {name: int(rows.direction_hit.sum()) for name, rows in matched.items()},
            "against_registered": REPLAY.robust_comparison(matched[RAW], trial),
            "against_calibrated": REPLAY.robust_comparison(matched[CONTROL], trial)}


def evaluate(forecasts):
    fixed, control = forecasts[RAW], forecasts[CONTROL]
    archive = fixed.cohort.where(fixed.cohort.eq("primary_2026"), "other_calendars")
    scopes = {"all": fixed, **dict(tuple(fixed.groupby(archive, sort=True)))}
    scopes.update({f"{name}/{state}/{side}": cell for (name, state, side), cell in
                   fixed.groupby([archive, "market_regime", "verdict"], sort=True)})
    results, budgets = {}, {}
    for scope, book in scopes.items():
        rates = {name: rows.loc[book.index] for name, rows in forecasts.items()}
        results[scope] = {name: CONFIDENCE.summarize(rows, control.loc[book.index], book, baseline_name=CONTROL)
                          for name, rows in rates.items()}
        budgets[scope] = matched_capacity(rates)
    return results, budgets


def main():
    _, carry, terms, sources = prior.inputs()
    parent_bytes = prior.OUT.read_bytes()
    parent = json.loads(parent_bytes)
    locked = parent["plan"]
    if (any(parent[key] != value for key, value in terms.items()) or parent["sources"] != sources
            or parent["status"] != "historical_validation" or parent["funding_coverage"]["missing_across_all_calendars"]
            or prior.STUDY.proof_hash(locked) != parent["seal_sha256"]):
        raise ValueError("Use the fully settled, originally nominated non-overlapping contracts from both calendars")
    known, references = CONFIDENCE.training_book()
    expected = prior.REF.PARSE(pd.DataFrame(locked[RAW]))
    offered = REPLAY.attach_prior(expected.assign(original_hurdle=expected.probability.div(
        expected.price_up_probability.where(expected.verdict.eq("LONG"), expected.price_down_probability))))
    train_ready = known.complete_at + direction.STUDY.AUDIT.SETTLEMENT_LAG
    if not train_ready.lt(prior.REF.START).all() or not offered.signal_at.ge(prior.REF.START).all():
        raise ValueError("Every input outcome used for the fit must be available before the first held forecast")
    requested = pd.concat([known, offered], ignore_index=True)
    features = measure(requested[["signal_at", "ticker"]])[list(FEATURES)]
    known = known.join(features.iloc[:len(known)].set_axis(known.index))
    offered = offered.join(features.iloc[len(known):].set_axis(offered.index))
    with threadpool_limits(limits=2):
        scored, fit = fit_and_forecast(known, offered)
    fields = [*prior.FIELDS, "original_up_nonflat", *FEATURES]
    plan = {name: prior.CROSS.RECORD(rows, fields) for name, rows in scored.items()}
    report = {**terms, "status": "sealed_before_outcomes", "observed_at_kst": kst_now().isoformat(),
              "sources": {**references, prior.OUT.name: sha256(parent_bytes).hexdigest()},
              "source_plan_sha256": parent["seal_sha256"], "plan": plan, "seal_sha256": prior.STUDY.proof_hash(plan),
              "fit": {**fit, "latest_training_receipt_kst": train_ready.max().isoformat(), "fit_before_kst": prior.REF.START.isoformat()},
              "features_sha256": sha256(features.to_csv(index=False).encode()).hexdigest(),
              "protocol": {"hours": WINDOW, "minimum_hours": MIN_HOURS, "impulse_hours": HORIZON, "fixed_score_floor": TARGET,
                           "scope": "Fit on settled 2025 data only. Both 2026 books use the originally sealed nominee. Compare the same "
                                    "cost and calibrated model with two constrained effects for trailing BTC-hedged return persistence. "
                                    "The held outcomes are historical and were linked only after computing and sealing the scores."}}
    if OUT.exists():
        previous = json.loads(OUT.read_bytes())
        if any(previous[key] != report[key] for key in ("sources", "seal_sha256", "features_sha256", "fit", "protocol")):
            raise ValueError("Do not change the frozen candidate or evidence after evaluating these calendars")
        report["observed_at_kst"] = previous["observed_at_kst"]
    else:
        write_json(OUT, report)
    priced, coverage, _ = prior.settled_predictions(parent, carry)
    if coverage["missing_across_all_calendars"]:
        raise ValueError("The original exact settlement ledger has an incomplete price or funding receipt")
    readings, budgets = evaluate(score_funded(scored, priced[RAW]))
    archive = offered.cohort.where(offered.cohort.eq("primary_2026"), "other_calendars")
    coverage = {name: {"supported": int(rows[list(FEATURES)].notna().all(axis=1).sum()), "clocks": len(rows)}
                for name, rows in offered.groupby(archive)}
    write_json(OUT, {**report, "status": "historical_validation", "feature_coverage": coverage,
                     "evidence": readings, "evidence_sha256": prior.STUDY.proof_hash(readings),
                     "fixed_capacity_diagnostic": budgets, "capacity_sha256": prior.STUDY.proof_hash(budgets)})
    for name in ("all", *coverage):
        print(name, {arm: (row["actual_direction_hits"], row["admitted_at_55"]["n"], row["admitted_at_55"]["wins"],
                          round(row["admitted_at_55"]["sum_net_pct"], 2)) for arm, row in readings[name].items()}, flush=True)
        proof = budgets[name]["against_registered"]
        print("same capacity", budgets[name]["matched_n"], "net delta", round(proof["net_delta_pct_points"], 2),
              "losses avoided", proof["losses_avoided"], "admission evidence", proof["passes"], flush=True)


if __name__ == "__main__":
    main()
