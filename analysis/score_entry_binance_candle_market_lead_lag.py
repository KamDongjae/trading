"""Test a contract's delayed response to recently closed market candles."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_residual_persistence as study
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import ROOT, TARGET, kst_now
from simulation_review import write_json


PARENT, CONFIDENCE, REPLAY = study.prior, study.CONFIDENCE, study.REPLAY
OUT = study.OUT.with_stem("score_entry_binance_candle_market_lead_lag")
RAW, CALIBRATED = study.RAW, "calibrated_direction"
MARKET, DELAYED, CONFIRMED = "market_impulse", "market_lead_lag", "registered_with_lead_lag_confirmation"
BASE, TRIAL = ("btc_impulse", "alt_impulse"), ("btc_lead", "alt_lead")
MAJORS = ("ETH", "SOL", "BNB")
HOURS, PHASE_WINDOWS, MIN_PAIRS, SHRINKAGE = 4, 252, 120, 60


def phased_impulse(returns):
    return returns.rolling(HOURS, min_periods=HOURS).sum().clip(-20., 20.)


def delayed_impulse(market, contract):
    """One four-hour phase at a time, with prior outcomes ending before the current impulse."""
    readings = []
    for _, rows in pd.concat({"market": market, "contract": contract}, axis=1).groupby(market.index.hour % HOURS):
        predictor = rows.market.shift(1)
        valid = predictor.notna() & rows.contract.notna()
        pairs = valid.rolling(PHASE_WINDOWS).sum().shift(1)
        correlation = predictor.rolling(PHASE_WINDOWS, min_periods=MIN_PAIRS).corr(rows.contract).shift(1)
        scale = rows.market.rolling(PHASE_WINDOWS, min_periods=MIN_PAIRS).std().shift(1).clip(lower=.10)
        impulse = np.tanh(rows.market / (2. * scale))
        lead = impulse * correlation.clip(-1., 1.) * pairs.div(pairs + SHRINKAGE)
        readings.append(pd.DataFrame({"impulse": impulse, "lead": lead}))
    return pd.concat(readings).reindex(market.index)


def measure(request):
    directory = ROOT / "history_binance"
    references = {coin: study.closed_returns(directory / f"binance_{coin}_1h.csv") for coin in ("BTC", *MAJORS)}

    def measure_contract(group):
        ticker, rows = group
        file = directory / f"binance_{ticker}_1h.csv"
        if not file.is_file():
            return pd.DataFrame(np.nan, index=rows.index, columns=[*BASE, *TRIAL])
        hourly = references[ticker] if ticker in references else study.closed_returns(file)
        asset = phased_impulse(hourly)
        btc = phased_impulse(references["BTC"].reindex(asset.index))
        peers = pd.concat([references[coin].reindex(asset.index) for coin in MAJORS if coin != ticker], axis=1)
        alt = phased_impulse(peers.mean(axis=1, skipna=False) - references["BTC"].reindex(asset.index))
        btc_features = delayed_impulse(btc, asset).set_axis([BASE[0], TRIAL[0]], axis=1)
        alt_features = delayed_impulse(alt, asset).set_axis([BASE[1], TRIAL[1]], axis=1)
        return btc_features.join(alt_features).reindex(pd.DatetimeIndex(rows.signal_at)).set_axis(rows.index)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return pd.concat(pool.map(measure_contract, request.groupby("ticker", sort=False))).reindex(request.index)


def fit_direction(known):
    nonflat = known.loc[known.price_sign.ne(0.)]
    design = CONFIDENCE.direction_design(nonflat, "learned_slope")
    target = nonflat.price_sign.gt(0.)
    bound = ((None, None),) * (design.shape[1] - 1) + ((-.75, 1.),)
    learn = study.direction.fit_research_adjustment
    direction = learn(design, nonflat.original_up_nonflat, target, weighted_windows(nonflat), bounds=bound)
    odds = logit(nonflat.original_up_nonflat.clip(1.e-4, 1. - 1.e-4)) + design @ direction
    supported = nonflat[[*BASE, *TRIAL]].notna().all(axis=1)
    closed = nonflat.loc[supported]
    common = learn(closed[list(BASE)].to_numpy(), expit(odds.loc[supported]), target.loc[supported], weighted_windows(closed))
    with_market = odds.loc[supported] + closed[list(BASE)].to_numpy() @ common
    # The additional effect is a contract response in the same direction as its fitted lag.
    delayed = learn(closed[list(TRIAL)].to_numpy(), expit(with_market), target.loc[supported], weighted_windows(closed),
                    bounds=((0., None), (0., None)))
    coefficients = (direction, common, delayed)
    evidence = {"exact_nonflat_training": len(nonflat), "supported_training": len(closed),
                "base_price_coefficients": direction.tolist(), "market": dict(zip(BASE, common.tolist(), strict=True)),
                "lag": dict(zip(TRIAL, delayed.tolist(), strict=True))}
    return coefficients, CONFIDENCE.fit_costs(nonflat), evidence


def rate(offered, coefficients, costs):
    direction, common, delayed = coefficients
    base = logit(offered.original_up_nonflat.clip(1.e-4, 1. - 1.e-4))
    base += CONFIDENCE.direction_design(offered, "learned_slope") @ direction
    features = offered[[*BASE, *TRIAL]].fillna(0.)
    market = base + features[list(BASE)].to_numpy() @ common
    delta = features[list(TRIAL)].to_numpy() @ delayed
    clearance = CONFIDENCE.conditional_costs(offered, costs)
    result = {RAW: offered.assign(signed_strength=offered.price_up_probability - offered.price_down_probability)}
    for mode, odds in ((CALIBRATED, base), (MARKET, market), (DELAYED, market + delta)):
        conditional = expit(odds)
        up = (1. - offered.original_flat) * conditional
        down = (1. - offered.original_flat) * (1. - conditional)
        long = up.ge(down)
        score = (up * clearance["LONG"]).where(long, down * clearance["SHORT"])
        result[mode] = offered.assign(original_up_nonflat=conditional, price_up_probability=up, price_down_probability=down,
                                      verdict=np.where(long, "LONG", "SHORT"), probability=score, signed_strength=up - down)

    supported = offered[[*BASE, *TRIAL]].notna().all(axis=1)
    backing = np.where(offered.verdict.eq("LONG"), delta, -delta) > 1.e-10
    confirm = supported & backing & result[DELAYED].verdict.eq(offered.verdict)
    result[CONFIRMED] = result[RAW].assign(probability=offered.probability.where(confirm, 0.))
    for rated in result.values():
        side = np.where(rated.signed_strength.ge(0.), "LONG", "SHORT")
        supported_score = np.maximum(rated.price_up_probability, rated.price_down_probability)
        if not rated.verdict.eq(side).all() or not rated.probability.between(0., supported_score + 1.e-10).all():
            raise ValueError("A forecast must preserve agreement between the funded score, strength and physical direction")
    return result


def evaluate(priced):
    fixed = priced[RAW]
    archive = fixed.cohort.where(fixed.cohort.eq("primary_2026"), "other_calendars")
    scopes = {"all": fixed, **dict(tuple(fixed.groupby(archive)))}
    scopes.update({f"{source}/{state}/{side}": rows for (source, state, side), rows in
                   fixed.groupby([archive, "market_regime", "verdict"])})
    report = {}
    for name, rows in scopes.items():
        reference = priced[MARKET].loc[rows.index]
        treatments = {}
        for mode, rated in priced.items():
            local = rated.loc[rows.index]
            reading = CONFIDENCE.summarize(local, reference, rows, baseline_name=MARKET)
            base, trial = REPLAY.matched_entries(rows, local, strata=REPLAY.GROUPS, trial_cut=1.e-10 if mode != RAW else TARGET)
            match = REPLAY.robust_comparison(base, trial)
            match["price_hit_difference"] = int(trial.direction_hit.sum() - base.direction_hit.sum())
            treatments[mode] = {**reading, "registered_volume_diagnostic": match}
        report[name] = treatments
    return report


def main():
    _, carry, terms, sources = PARENT.inputs()
    parent, digest = PARENT.archive.source_book(PARENT.OUT, terms)
    if parent["sources"] != sources or parent["funding_coverage"]["missing_across_all_calendars"]:
        raise ValueError("An unchanged complete reference ledger is required")
    known, training_sources = CONFIDENCE.training_book()
    offered = PARENT.REF.PARSE(pd.DataFrame(parent["plan"][RAW]))
    winning = offered.price_up_probability.where(offered.verdict.eq("LONG"), offered.price_down_probability)
    offered = REPLAY.attach_prior(offered.assign(original_hurdle=offered.probability.div(winning)))
    latest_training = (known.complete_at + study.direction.STUDY.AUDIT.SETTLEMENT_LAG).max()
    if latest_training >= PARENT.REF.START or not offered.signal_at.ge(PARENT.REF.START).all():
        raise ValueError("Fit only on receipts fully settled before the holdout calendar")
    if not offered.signal_at.is_unique or offered.timestamp.shift(-1).lt(offered.complete_at).any():
        raise ValueError("The holdout needs one original candidate per non-overlapping four-hour clock")

    request = pd.concat([known, offered], ignore_index=True)[["signal_at", "ticker"]]
    features = measure(request)
    known = known.join(features.iloc[:len(known)].set_axis(known.index))
    offered = offered.join(features.iloc[len(known):].set_axis(offered.index))
    with threadpool_limits(limits=1):
        coefficients, costs, fit = fit_direction(known)
        ratings = rate(offered, coefficients, costs)
    fields = [*PARENT.FIELDS, *BASE, *TRIAL]
    plan = {name: PARENT.CROSS.RECORD(rows, fields) for name, rows in ratings.items()}
    report = {**terms, "status": "sealed_before_outcomes", "observed_at_kst": kst_now().isoformat(),
              "sources": {**training_sources, PARENT.OUT.name: digest}, "plan": plan,
              "seal_sha256": PARENT.STUDY.proof_hash(plan),
              "feature_sha256": sha256(features.to_csv(index=False).encode()).hexdigest(),
              "fit": {**fit, "latest_training_receipt_kst": latest_training.isoformat(),
                      "frozen_before_kst": PARENT.REF.START.isoformat()},
              "protocol": {"impulse_hours": HOURS, "rolling_four_hour_periods": PHASE_WINDOWS,
                           "minimum_pairs": MIN_PAIRS, "shrinkage": SHRINKAGE, "score_floor": TARGET},
              "scope": "Fit corrections on exact 2025 receipts. Estimate how each asset responds to the preceding non-overlapping "
                       "four-hour BTC and major-alt impulses. Correlation training pairs end before the current impulse starts. "
                       "Keep each historical holdout contract, original entry/exit clock, fees, slippage, and actual funding. "
                       "Report 55-point outcomes, month/regime/side equal-count comparisons and six-hour replayed admissions."}
    if OUT.exists():
        previous = json.loads(OUT.read_bytes())
        if any(previous[key] != report[key] for key in ("sources", "seal_sha256", "feature_sha256", "fit", "protocol")):
            raise ValueError("The previously sealed comparison cannot be silently replaced")
        report["observed_at_kst"] = previous["observed_at_kst"]
    else:
        write_json(OUT, report)

    exact, coverage, _ = PARENT.settled_predictions(parent, carry)
    if coverage["missing_across_all_calendars"]:
        raise ValueError("The original historical tape must retain all exact price and funding receipts")
    comparisons = study.score_funded(ratings, exact[RAW])
    metrics = evaluate(comparisons)
    assessment = {name: REPLAY.admission_frames(comparisons[RAW].assign(cohort=PARENT.PANEL), rows.assign(cohort=PARENT.PANEL))
                  for name, rows in comparisons.items()}
    adaptive = PARENT.parallel_confirmation(assessment)
    evidence = {"books": metrics, "parallel_admission": adaptive,
                "closed_feature_coverage": int(offered[[*BASE, *TRIAL]].notna().all(axis=1).sum())}
    write_json(OUT, {**report, "status": "historical_validation", "evidence": evidence,
                     "evidence_sha256": PARENT.STUDY.proof_hash(evidence)})
    for name in ("primary_2026", "other_calendars"):
        print(name, {mode: (row["actual_direction_hits"], row["admitted_at_55"]["n"], row["admitted_at_55"]["wins"],
                            round(row["admitted_at_55"]["sum_net_pct"], 2))
                     for mode, row in metrics[name].items()}, flush=True)
    print("Parallel admissions", adaptive["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    main()
