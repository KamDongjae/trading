"""Test whether regularly sampled closed candles improve four-hour cost clearance forecasts."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_break_even_curve_replay as hurdle
import score_entry_binance_candle_parallel_regime_confirmation as prior
import score_entry_binance_candle_payoff_weighted_direction as direction
import score_entry_binance_candle_residual_persistence as archive
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import ROOT, TARGET, kst_now, observed_target, score_win_order
from simulation_review import write_json


OUT = prior.OUT.with_stem("score_entry_binance_candle_empirical_cost_coverage")
RAW, CONTROL = prior.RAW, prior.archive.clearance.ordered.CONTROL
SYMMETRIC, SIDE = "empirical_absolute_moves", "empirical_directional_moves"
SIDES = {"LONG": 1., "SHORT": -1.}
HOURS, DAYS, MIN_CLOCKS, SHRINK = 4, 28, 56, 16.
SAMPLES = DAYS * 24 // HOURS
PRICE_DISTRIBUTION_SMOOTHING = 5.e-5
FIELDS = tuple(f"{side.lower()}_{field}" for side in SIDES for field in ("absolute", "directional"))


def phase_rates(hourly, boundaries):
    # A forecast may use the newly closed price. Sample non-overlapping four-hour intervals
    # ending at that signal's hour modulo four, and preserve gaps in the candle history.
    if hourly.empty:
        return pd.DataFrame(index=hourly.index, columns=FIELDS, dtype=float)
    moves = hourly.rolling(HOURS).sum()
    result = []
    for _, history in moves.groupby(moves.index.hour % HOURS):
        live = history.notna()
        nonflat = history.abs().gt(1.e-10).where(live)
        usable = nonflat.rolling(SAMPLES, min_periods=MIN_CLOCKS).sum()
        features = {}
        for side, sign in SIDES.items():
            signed = sign * history
            clears = signed.gt(boundaries[side]).where(live).rolling(SAMPLES, min_periods=MIN_CLOCKS).sum()
            opposite = signed.lt(-boundaries[side]).where(live).rolling(SAMPLES, min_periods=MIN_CLOCKS).sum()
            correct = signed.gt(1.e-10).where(live).rolling(SAMPLES, min_periods=MIN_CLOCKS).sum()
            absolute = (clears + opposite + 1.) / (usable + 2.)
            directional = (clears + SHRINK * absolute) / (correct + SHRINK)
            features.update({f"{side.lower()}_absolute": absolute, f"{side.lower()}_directional": directional})
        result.append(pd.DataFrame(features))
    return pd.concat(result).sort_index()


def measure(request, boundaries):
    directory = ROOT / "history_binance"

    def per_ticker(group):
        ticker, rows = group
        file = directory / f"binance_{ticker}_1h.csv"
        if not file.is_file():
            return pd.DataFrame(np.nan, index=rows.index, columns=FIELDS)
        historical = archive.closed_returns(file)
        return phase_rates(historical, boundaries).reindex(pd.DatetimeIndex(rows.signal_at)).set_axis(rows.index)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return pd.concat(pool.map(per_ticker, request.groupby("ticker", sort=False))).reindex(request.index)


def features(rows, side, center):
    absolute, directional = (logit(rows[f"{side.lower()}_{name}"].clip(.02, .98)) for name in ("absolute", "directional"))
    return np.column_stack([(absolute - center).fillna(0.), (directional - absolute).fillna(0.)])


def fit(known):
    exact = known.loc[known.price_sign.ne(0.)]
    costs = direction.confidence.fit_costs(exact)
    effects = {}
    for side, sign in SIDES.items():
        book = exact.loc[exact.price_sign.eq(sign)].dropna(subset=[f"{side.lower()}_absolute", f"{side.lower()}_directional"])
        center = float(logit(book[f"{side.lower()}_absolute"].clip(.02, .98)).median())
        regressors = features(book, side, center)
        anchor = direction.confidence.conditional_costs(book, costs)[side]
        label = book[f"{side.lower()}_net_pct"].gt(0.)
        weights = weighted_windows(book)
        estimates = {mode: direction.fit_research_adjustment(regressors[:, :width], anchor, label, weights,
                                                              bounds=((0., None),) * width).tolist()
                     for mode, width in ((SYMMETRIC, 1), (SIDE, 2))}
        effects[side] = {"training_n": len(book), "clears": int(label.sum()), "center": center, "coefficients": estimates}
    return costs, effects


def forecast(offered, registered_cost, fitted):
    costs, effects = fitted
    baseline = direction.confidence.conditional_costs(offered, costs)
    long = offered.verdict.eq("LONG")
    physical = offered.price_up_probability.where(long, offered.price_down_probability)
    locked = registered_cost.probability
    same_side_probability = (physical * baseline["LONG"]).where(long, physical * baseline["SHORT"])
    # Reproduce the archived five-outcome distribution, which gives each class a 1e-5 floor.
    mass = 1. - PRICE_DISTRIBUTION_SMOOTHING
    if not np.allclose(locked, same_side_probability * mass + PRICE_DISTRIBUTION_SMOOTHING / 5., rtol=0., atol=1.e-10):
        raise ValueError("The cost baseline must reproduce the original calibration on identical held contracts")
    book = {RAW: offered, CONTROL: offered.assign(probability=locked)}
    for mode in (SYMMETRIC, SIDE):
        covered = {}
        for side, effect in effects.items():
            beta = np.asarray(effect["coefficients"][mode])
            x = features(offered, side, effect["center"])[:, :len(beta)]
            covered[side] = expit(logit(baseline[side]) + x @ beta)
        # Apply only the change in the conditional hurdle. Zero corrections keep the locked score exactly.
        calibrated = (covered["LONG"] - baseline["LONG"]).where(long, covered["SHORT"] - baseline["SHORT"])
        score = (locked + mass * physical * calibrated).clip(0., physical)
        book[mode] = offered.assign(probability=score)
    if any(not rows.probability.between(0., physical + 1.e-10).all() for rows in book.values()):
        raise ValueError("A cost clearance score cannot exceed the unchanged physical direction probability")
    return book


def trade_outcomes(book):
    paid = book.net_pct.gt(0.)
    price_right = book.direction_hit
    return {**observed_target(book.net_pct), "price_hits": int(price_right.sum()),
            "right_price_but_nonpositive_after_costs": int((price_right & ~paid).sum()),
            "fixed_signal_win_ceiling_without_cost_losses": int((price_right | paid).sum())}


def evidence(offers):
    baseline = offers[RAW]
    calendar = baseline.cohort.where(baseline.cohort.eq("primary_2026"), "other_calendars")
    scopes = {"all": baseline, **dict(tuple(baseline.groupby(calendar, sort=True)))}
    scopes.update({f"{source}/{regime}/{side}": group for (source, regime, side), group in
                   baseline.groupby([calendar, "market_regime", "verdict"], sort=True)})
    results = {}
    for scope, rows in scopes.items():
        controls = {key: offers[key].loc[rows.index] for key in (RAW, CONTROL)}
        results[scope] = {}
        for key, forecasts in offers.items():
            candidate = forecasts.loc[rows.index]
            admitted = archive.REPLAY.entries(candidate)
            matches = {}
            for name, control in controls.items():
                fixed, test = archive.REPLAY.matched_entries(control, candidate, strata=archive.REPLAY.GROUPS)
                matches[name] = archive.REPLAY.robust_comparison(fixed, test)
            original_budget, reranked = archive.REPLAY.matched_entries(rows, candidate, strata=archive.REPLAY.GROUPS, trial_cut=0.)
            results[scope][key] = {"opportunities": len(rows), "at_55": trade_outcomes(admitted),
                                   "equal_count": matches,
                                   "original_55_volume_diagnostic": archive.REPLAY.robust_comparison(original_budget, reranked),
                                   "score_order": score_win_order(candidate, "probability", ("market_regime", "verdict"))}
    return results


def main():
    _, carry, terms, sources = prior.inputs()
    material = prior.OUT.read_bytes()
    parent = json.loads(material)
    if (parent["status"] != "historical_validation" or parent["sources"] != sources
            or any(parent[key] != value for key, value in terms.items()) or parent["funding_coverage"]["missing_across_all_calendars"]
            or prior.STUDY.proof_hash(parent["plan"]) != parent["seal_sha256"]):
        raise ValueError("Use the same independently settled original contract and costs")
    known, refs = direction.confidence.training_book()
    available = known.complete_at + direction.STUDY.AUDIT.SETTLEMENT_LAG
    registered = prior.REF.PARSE(pd.DataFrame(parent["plan"][RAW]))
    registered_cost = prior.REF.PARSE(pd.DataFrame(parent["plan"][CONTROL]))
    if (not registered[prior.REF.KEYS].equals(registered_cost[prior.REF.KEYS])
            or not registered.verdict.eq(registered_cost.verdict).all() or not available.lt(prior.REF.START).all()
            or not registered.signal_at.ge(prior.REF.START).all()):
        raise ValueError("Forecasts must use the original price direction and only earlier training outcomes")
    offered = direction.REPLAY.attach_prior(registered.assign(original_hurdle=registered.probability.div(
        registered.price_up_probability.where(registered.verdict.eq("LONG"), registered.price_down_probability))))
    boundaries = {side: float(hurdle.price_threshold(pd.Series([0.]), side, terms["fee_per_side"], terms["slippage_per_side"]).iloc[0])
                  for side in SIDES}
    requested = pd.concat([known, offered], ignore_index=True)[["signal_at", "ticker"]]
    measures = measure(requested, boundaries)
    train = known.join(measures.iloc[:len(known)].set_axis(known.index))
    prepared = offered.join(measures.iloc[len(known):].set_axis(offered.index))
    with threadpool_limits(limits=2):
        fitted = fit(train)
        forecasts = forecast(prepared, registered_cost, fitted)
    plan = {name: prior.CROSS.RECORD(rows, [*prior.FIELDS, *FIELDS]) for name, rows in forecasts.items()}
    report = {**terms, "status": "sealed_before_outcomes", "observed_at_kst": kst_now().isoformat(),
              "sources": {**refs, prior.OUT.name: sha256(material).hexdigest()},
              "plan": plan, "seal_sha256": prior.STUDY.proof_hash(plan), "fit": fitted[1],
              "latest_training_receipt_kst": available.max().isoformat(),
              "protocol": {"hold_hours": HOURS, "lookback_days": DAYS, "minimum_closed_positions": MIN_CLOCKS,
                           "side_prior_observations": SHRINK, "zero_funding_break_even_log_return_pct": boundaries},
              "scope": "Use regular, non-overlapping past four-hour traded candles for each symbol and hour phase. "
                       "Estimate absolute and same-direction fractions clearing the original fees and slippage. Train the "
                       "correction on exact 2025 receipts including funding and freeze all physical directions. Evaluate "
                       "both historical 2026 calendars with the original exact costs and funding."}
    if OUT.exists():
        old = json.loads(OUT.read_bytes())
        if any(old[key] != report[key] for key in ("sources", "seal_sha256", "fit", "protocol")):
            raise ValueError("Retain the same predictions and input sources after examining the held outcomes")
        report["observed_at_kst"] = old["observed_at_kst"]
    else:
        write_json(OUT, report)
    settled, coverage, _ = prior.settled_predictions(parent, carry)
    if coverage["missing_across_all_calendars"]:
        raise ValueError("Each opportunity requires the same exact held settlement")
    outcomes = evidence(archive.score_funded(forecasts, settled[RAW]))
    write_json(OUT, {**report, "status": "historical_validation", "clocks_with_features": int(prepared[list(FIELDS)].notna().all(axis=1).sum()),
                     "evidence": outcomes, "evidence_sha256": prior.STUDY.proof_hash(outcomes)})
    for scope in ("primary_2026", "other_calendars"):
        print(scope, {arm: (row["at_55"]["n"], row["at_55"]["wins"], round(row["at_55"]["sum_net_pct"], 2))
                      for arm, row in outcomes[scope].items()}, flush=True)


if __name__ == "__main__":
    main()
