"""Test whether closed volatility improves funded scores without changing the price direction."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import score_entry_binance_candle_ordered_price_and_cost as ordered
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, REPLAY = ordered.REF, ordered.STUDY, ordered.REPLAY
archived, confidence = ordered.archived, ordered.archived.confidence
OUT = ordered.OUT.with_stem("score_entry_binance_candle_volatility_cost_clearance")
TRIAL = "volatility_cost_clearance"
GUARDED = "both_cost_forecasts_clear_cut"
METHODS = (ordered.RAW, ordered.CONTROL, TRIAL, GUARDED)
HOUR = pd.Timedelta(hours=1)


def volatility(history, directory, round_trip_cost_pct):
    def measure(item):
        ticker, requested = item
        path = directory / f"binance_{ticker}_1h.csv"
        if not path.is_file():
            return pd.Series(np.nan, index=requested.index)
        prices = pd.read_csv(path, usecols=["ts_kst", "close", "volume"], parse_dates=["ts_kst"])
        closes = prices.drop_duplicates("ts_kst", keep="last").set_index("ts_kst").sort_index().asfreq("h")
        traded = closes.close.where(closes.close.gt(0.) & closes.volume.gt(0.))
        hourly = 100. * np.log(traded).diff()
        # At the signal, the candle stamped one hour earlier is the newest closed candle.
        scale = hourly.rolling(24).std().mul(2.).shift(freq=HOUR)
        scaled = np.log1p(scale / round_trip_cost_pct)
        return pd.Series(scaled.reindex(requested.signal_at).to_numpy(), index=requested.index)

    with ThreadPoolExecutor(max_workers=4) as pool:
        scores = list(pool.map(measure, history.groupby("ticker", sort=False)))
    return pd.concat(scores).reindex(history.index)


def with_volatility(rows, measured):
    joined = rows.join(measured, on=[*REF.KEYS, "ticker"], validate="many_to_one")
    return joined.assign(volatility_scale=joined.volatility_scale.fillna(0.))


def fit(known, cutoff):
    available = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    if known.empty or not available.lt(cutoff).all():
        raise ValueError("Fit cost clearance only on fully settled positions before the cutoff")
    realized = known.loc[known.price_sign.ne(0.)]
    baseline = confidence.fit_costs(realized)
    effects = {}
    for side, sign in (("LONG", 1.), ("SHORT", -1.)):
        paid = realized.loc[realized.price_sign.eq(sign) & realized.volatility_supported]
        if paid.empty:
            effects[side] = {"center": 0., "slope": 0.}
            continue
        pooled = confidence.conditional_costs(paid, baseline)[side]
        # Estimate just the extra effect. Missing features retain the baseline cost forecast.
        center = float(paid.volatility_scale.median())
        inputs = paid[["volatility_scale"]].to_numpy() - center
        outcome = paid[f"{side.lower()}_net_pct"].gt(0.)
        slope = archived.fit_research_adjustment(inputs, pooled, outcome, weighted_windows(paid), bounds=((0., None),))
        effects[side] = {"center": center, "slope": float(slope[0])}
    return baseline, effects, {
        "known": len(known), "known_with_closed_volatility": int(known.volatility_supported.sum()),
        "last_available_at_kst": available.max().isoformat(), "coefficients": effects,
    }


def predict(rows, fitted, cutoff):
    baseline, effects, _ = fitted
    original = ordered.forecasts(rows, (baseline, {}, {}), cutoff)[ordered.CONTROL]
    covered = confidence.conditional_costs(rows, baseline)
    scales = rows.volatility_scale
    up, down = rows.price_up_probability, rows.price_down_probability
    adjusted = {side: expit(logit(covered[side]) + (scales - effect["center"]) * effect["slope"])
                for side, effect in effects.items()}
    long_paid, short_paid = up * adjusted["LONG"], down * adjusted["SHORT"]
    # Use the same five-outcome smoothing as the baseline, and its exact physical probabilities.
    score = np.where(original.verdict.eq("LONG"), long_paid, short_paid) * (1. - 5.e-5) + 1.e-5
    score = np.where(rows.volatility_supported, score, original.probability)
    if not np.isfinite(score).all() or not (score <= np.maximum(original.price_up_probability, original.price_down_probability)).all():
        raise ValueError("The funded probability cannot exceed the chance of its physical direction")
    return {ordered.CONTROL: original, TRIAL: original.assign(probability=score),
            GUARDED: original.assign(probability=np.minimum(original.probability, score))}


def evaluations(fixed, forecasts):
    reported = {ordered.RAW: fixed, **{method: archived.settle(fixed, rows) for method, rows in forecasts.items()}}
    scopes = {"all": fixed, **dict(ordered.refit.scopes(fixed))}
    results = {}
    for scope, rows in scopes.items():
        indexes = rows.index
        options = {name: reported[name].loc[indexes] for name in METHODS}
        result = {}
        for name, offered in options.items():
            admitted = REPLAY.entries(offered)
            same_count = {control: REPLAY.robust_comparison(*REPLAY.matched_entries(baseline, offered, strata=REPLAY.GROUPS))
                          for control, baseline in options.items() if control in METHODS[:2] and control != name}
            without_best = admitted.net_pct.drop(admitted.net_pct.idxmax()) if len(admitted) else admitted.net_pct
            result[name] = {"at_55": ordered.refit.direction_stats(admitted), "without_best_trade": observed_target(without_best),
                            "matched_at_same_count": same_count}
        results[scope] = result
    return results


def main():
    known, held, terms, sources = archived.inputs()
    parent_bytes = ordered.OUT.read_bytes()
    parent = json.loads(parent_bytes)
    if (STUDY.proof_hash(parent["plan"]) != parent["seal_sha256"] or parent["status"] != "historical_validation"
            or any(parent[key] != value for key, value in terms.items())):
        raise ValueError("The unchanged ordered-cost study must match the original four-hour terms")
    other = {state: ordered.contract.transfer_book(held, terms, path, state)
             for state, path in ordered.TRANSFER_ARCHIVES.items()}
    keys = [*REF.KEYS, "ticker"]
    market_data = pd.concat([group[keys] for group in (known, held, *(group[0] for group in other.values()))],
                            ignore_index=True).drop_duplicates()
    directory = STUDY.ROTATION.ARCHIVE.ROOT / "history_binance"
    fee, slip = terms["fee_per_side"], terms["slippage_per_side"]
    cost = 100. * ((1. + fee) * (1. + slip) / ((1. - fee) * (1. - slip)) - 1.)
    raw = volatility(market_data, directory, cost)
    measured = market_data.assign(volatility_scale=raw, volatility_supported=raw.notna()).set_index(keys)
    known, held = (with_volatility(rows, measured) for rows in (known, held))
    frozen = fit(known, REF.START)
    plans = {"2026": predict(held, frozen, REF.START)}
    for name, (offered, _, _) in other.items():
        plans[f"{name}_transfer"] = predict(with_volatility(offered, measured), frozen, REF.START)
    fields = [*REF.KEYS, "verdict", "probability", *ordered.refit.PROBABILITIES, "signed_strength"]
    for book, forecasts in plans.items():
        baseline = forecasts[ordered.CONTROL]
        expected = pd.DataFrame(parent["plan"][book][ordered.CONTROL])
        if (not baseline.contract.tolist() == expected.contract.tolist()
                or not baseline.verdict.tolist() == expected.verdict.tolist()
                or not np.allclose(baseline[fields[3:]], expected[fields[3:]], rtol=0., atol=1.e-10)):
            raise ValueError(f"The control changed on {book}")
    evidence = {"2026": evaluations(held, plans["2026"])}
    for state, (_, priced, _) in other.items():
        name = f"{state}_transfer"
        evidence[name] = evaluations(archived.settle(priced, priced), plans[name])
    settled = {name: [] for name in METHODS}
    training = {}
    available = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    for cutoff, offered in known.loc[known.signal_at.ge(archived.FIRST_VALIDATION)].groupby("block_start", sort=True):
        earlier = fit(known.loc[available.lt(cutoff)], cutoff)
        training[cutoff.isoformat()] = earlier[-1]
        settled[ordered.RAW].append(offered)
        for name, forecast in predict(offered, earlier, cutoff).items():
            settled[name].append(archived.settle(offered, forecast))
    native = pd.concat([*settled[ordered.RAW], held], ignore_index=True)
    frames = {}
    for name in METHODS:
        predictions = plans["2026"]
        priced = held if name == ordered.RAW else archived.settle(held, predictions[name])
        merged = pd.concat([*settled[name], priced], ignore_index=True).assign(cohort=TRIAL)
        frames[name] = REPLAY.admission_frames(native, merged)
    evidence["six_hour_replay"] = ordered.refit.ARCHIVE.observe(frames, TRIAL, cross_calendar=False)
    plan = {key: {name: ordered.refit.cross.RECORD(rows, fields) for name, rows in forecasts.items()}
            for key, forecasts in plans.items()}
    features = measured.reset_index()
    feature_fields = [*keys, "volatility_scale", "volatility_supported"]
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": {**sources, ordered.OUT.name: sha256(parent_bytes).hexdigest(),
                    **{ordered.TRANSFER_ARCHIVES[name].name: check["source_sha256"] for name, (_, _, check) in other.items()}},
        "training_by_cutoff": training, "frozen_fit": frozen[-1], "round_trip_cost_pct": cost,
        "feature_sha256": STUDY.proof_hash(ordered.refit.cross.RECORD(features, feature_fields)),
        "feature_coverage": {key: int(forecasts[TRIAL].volatility_supported.sum()) for key, forecasts in plans.items()},
        "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
        "scope": "Keep direction and holding clock fixed. Test a single nonnegative coefficient per side on closed "
                 "hourly volatility relative to round-trip execution cost. Also compare an exploratory rule requiring both "
                 "cost estimates to clear the same cutoff. Learn only from outcomes available before each fit. "
                 "Use the frozen pre-2026 fit on the main calendar and the separate range and up calendars. The separate up "
                 "calendar includes only previously quoted high-score shorts. Missing hourly data use the pooled forecast."})
    for book in plans:
        for name, result in evidence[book]["all"].items():
            stats = result["at_55"]["funded"]
            print(book, name, stats["wins"], "/", stats["n"], round(stats["sum_net_pct"], 2), "net percentage points", flush=True)
    print("55-point target:", TARGET, "; six-hour actions:", len(evidence["six_hour_replay"]["actions"]), flush=True)


if __name__ == "__main__":
    main()
