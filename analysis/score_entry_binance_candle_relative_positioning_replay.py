"""Test whether contract positioning relative to BTC improves frozen four-hour direction scores."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_analog_net_gate_replay as analog
import score_entry_binance_candle_expanded_score_agreement_replay as agreement
import score_entry_binance_candle_funding_positioning as metrics
from score_entry_binance_candle_regime_input_drift_replay import pending_confirmation
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now
from simulation_review import write_json


OUT = agreement.OUT.with_stem("score_entry_binance_candle_relative_positioning_replay")
CACHE = OUT.parent / ".cache"
STUDY, REF = agreement.STUDY, agreement.REF
CURVE, SEVERITY, ARCHIVE = agreement.CURVE, agreement.SEVERITY, agreement.ARCHIVE
METRIC_FIELDS = ("oi_change", "signed_top_position", "signed_position_change", "signed_flow")
PRIMARY = 30
DELAYS = {int(lag.total_seconds() / 60): lag for lag in metrics.LAGS}
METHODS = ("price_recalibration", "contract_positioning", "contract_relative_to_btc")
LATER = "held_2026"


def acquire(rows):
    days = metrics.required_days(rows)
    market = CACHE / "binance_market_positioning"
    contracts = CACHE / "binance_top_trader_metrics"
    for path in (market, contracts):
        path.mkdir(parents=True, exist_ok=True)

    def read(key):
        return metrics.read_day(market if key[0] == metrics.BTC else contracts, *key)

    by_contract, hashes, errors = {}, {}, {}
    print("Loading", len(days), "contract and BTC positioning archive days", flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, ((contract, day), (data, digest, error)) in enumerate(zip(days, pool.map(read, days), strict=True), 1):
            key = f"{contract}/{day:%Y-%m-%d}"
            if error is None:
                by_contract.setdefault(contract, []).append(data)
                hashes[key] = digest
            else:
                errors[key] = error
            if i % 200 == 0:
                print("Positioning archive days checked", i, "of", len(days), flush=True)
    tapes = {contract: metrics.combine_days(parts) for contract, parts in by_contract.items()}
    return tapes, {"source": metrics.ARCHIVE, "required_days": len(days), "verified_days": len(hashes), "archive_sha256": STUDY.proof_hash(hashes),
                   "missing_days": errors}


def measurements(positions, tapes):
    offered = positions[REF.KEYS].assign(verdict="LONG")
    bitcoin = offered.drop_duplicates("signal_at").assign(contract=metrics.BTC)
    parts = []
    for minutes, lag in DELAYS.items():
        asset = metrics.features(offered, tapes, lag)
        market = metrics.features(bitcoin, tapes, lag).set_index("signal_at")[list(METRIC_FIELDS)]
        extra = asset.join(market.add_prefix("btc_"), on="signal_at", validate="many_to_one")
        names = [*METRIC_FIELDS, *(f"btc_{field}" for field in METRIC_FIELDS)]
        parts.append(extra.set_index(REF.KEYS)[names].add_prefix(f"lag{minutes}_"))
    joined = pd.concat(parts, axis=1, verify_integrity=True)
    joined["both_lags_verified"] = np.isfinite(joined).all(axis=1)
    return joined


def design(rows, method, minutes):
    base = SEVERITY.paid.BASE.design(rows, False)
    if method == METHODS[0]:
        return base
    prefix = f"lag{minutes}_"
    names = [prefix + field for field in METRIC_FIELDS]
    asset = rows[names].to_numpy(dtype=float)
    if method == METHODS[2]:
        asset = asset - rows[[prefix + "btc_" + field for field in METRIC_FIELDS]].to_numpy(dtype=float)
    oi, position, change, flow = np.tanh(asset / [3., .3, .12, .20]).T
    return np.column_stack([base, oi, position, change, flow, oi.clip(min=0.) * flow, (-oi).clip(min=0.) * flow])


def anchored(rows, measured):
    observed = measured.reindex(pd.MultiIndex.from_frame(rows[REF.KEYS])).set_axis(rows.index)
    movement = rows.prefill_price_up + rows.prefill_price_down
    if not movement.gt(0.).all():
        raise ValueError("Each nominal candidate requires a valid original price direction probability")
    return rows.join(observed).assign(price_anchor=rows.prefill_price_up.div(movement))


def fit(earlier, minutes):
    paid = earlier.loc[earlier.both_lags_verified & earlier.price_sign.ne(0.)]
    support = paid.price_sign.value_counts()
    if min(support.get(1., 0), support.get(-1., 0)) < MIN_CALIBRATION:
        return None, len(paid)
    fits = {method: SEVERITY.paid.BASE.regularized_adjustment(
        paid, paid.price_sign.gt(0.), "price_anchor", False,
        design_matrix=lambda rows, _, method=method: design(rows, method, minutes)) for method in METHODS}
    return fits, len(paid)


def score(known, offers, coefficients, minutes, terms):
    selected = offers.loc[offers.both_lags_verified]
    if selected.empty or coefficients is None:
        return {name: offers.copy() for name in METHODS}
    p = logit(selected.price_anchor.clip(1.e-4, 1. - 1.e-4))
    forecasts = {}
    for method, values in coefficients.items():
        conditional_up = expit(p + design(selected, method, minutes) @ values)
        p_up = conditional_up * (1. - selected.original_flat)
        p_down = (1. - conditional_up) * (1. - selected.original_flat)
        long = p_up.ge(p_down)
        directed = selected.assign(verdict=np.where(long, "LONG", "SHORT"), prefill_price_up=p_up, prefill_price_down=p_down,
                                   signed_strength=p_up - p_down, direction_hit=selected.price_sign.eq(np.where(long, 1, -1)),
                                   net_pct=selected.long_net_pct.where(long, selected.short_net_pct))
        probability = CURVE.cost_curve_scores(known, selected, directed, terms, methods=(CURVE.CURVES[-1],))[CURVE.CURVES[-1]]
        forecasts[method] = pd.concat([offers.loc[~offers.both_lags_verified], directed.assign(probability=probability)]).reindex(offers.index)
    return forecasts


def earlier_scores(year, terms):
    paid_at = year.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    forecasts, chronology = [], []
    for month, offers in year.groupby("block_start", sort=True):
        known = year.loc[paid_at.lt(month) & ~year.added_low_score]
        if min(known.price_sign.eq(sign).sum() for sign in (-1, 1)) < MIN_CALIBRATION:
            continue
        rows = CURVE.forecast(known, offers.assign(cohort="earlier_2025"), terms=terms)[CURVE.CURVES[-1]]
        forecasts.append(rows)
        chronology.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": paid_at.loc[known.index].max().isoformat(),
                           "parent_fit_contracts": len(known), "paired_forecasts": len(offers)})
    return pd.concat(forecasts).sort_index(), chronology


def adaptive_history(history, year, terms):
    parts, chronology = {name: [] for name in METHODS}, []
    model_ready = history.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    settled = year.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    for month, offers in history.groupby("block_start", sort=True):
        known = history.loc[model_ready.lt(month)]
        coefficients, fit_size = fit(known, PRIMARY)
        original = year.loc[settled.lt(month) & ~year.added_low_score]
        for method, candidate in score(original, offers, coefficients, PRIMARY, terms).items():
            parts[method].append(candidate)
        if coefficients is not None:
            chronology.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": model_ready.loc[known.index].max().isoformat(),
                               "covered_prior_forecasts": fit_size, "scored": len(offers)})
    return {name: pd.concat(rows).sort_index() for name, rows in parts.items()}, chronology


def comparisons(fixed, scored):
    coverage = fixed.both_lags_verified
    control = scored[METHODS[0]]
    return {name: {"eligible_directions": {"fixed": SEVERITY.directions(fixed.loc[coverage]),
                                           "trial": SEVERITY.directions(candidate.loc[coverage])},
                   "outcomes": CURVE.paired.compare(fixed, candidate),
                   "covered_only": CURVE.paired.compare(control.loc[coverage], candidate.loc[coverage]) if name != METHODS[0] else None,
                   "vs_price_recalibration": CURVE.paired.compare(control, candidate) if name != METHODS[0] else None}
            for name, candidate in scored.items()}


def run():
    _, year, later, independent, terms, prior, separate, hashes = agreement.sources()
    parent = year.loc[~year.added_low_score]
    with threadpool_limits(limits=2):
        primary, expanded = [CURVE.forecast(known, later.assign(cohort=LATER), terms=terms)[CURVE.CURVES[-1]] for known in (parent, year)]
        history, parent_chronology = earlier_scores(year, terms)
    agreement.check_directions(prior["evidence"]["vs_unblended_cost_curve"][agreement.TRAINING.ALTERNATIVES[1]]["direction_same_contract"], primary, expanded)
    agreement.check_directions(separate["evidence"]["comparison"]["direction_same_contract"], *independent)
    additional = analog.additional_inputs(independent[0], separate)
    positions = pd.concat([rows[REF.KEYS] for rows in (history, primary, additional)], ignore_index=True)
    if positions.duplicated(REF.KEYS).any() or not (history.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all():
        raise ValueError("Use identical paid candidates and strictly earlier out-of-time 2025 forecasts for the new inputs")
    tapes, archive = acquire(positions)
    measured = measurements(positions, tapes)
    history, primary, additional = (anchored(rows, measured) for rows in (history, primary, additional))
    coverage = {name: {"offered": len(rows), "both_lags": int(rows.both_lags_verified.sum())} for name, rows in (
        ("earlier_2025", history), (LATER, primary), (additional.cohort.iat[0], additional))}
    comparisons_by_lag, variants, fits = {}, {}, {}
    with threadpool_limits(limits=2):
        history_variants, chronology = adaptive_history(history, year, terms)
        for minute in DELAYS:
            coefficients, support = fit(history, minute)
            fits[str(minute)] = {"paid_earlier_forecasts": support,
                                 "coefficients": {name: values.tolist() for name, values in (coefficients or {}).items()}}
            variants[minute] = {name: score(parent, rows, coefficients, minute, terms)
                                for name, rows in ((LATER, primary), (additional.cohort.iat[0], additional))}
            comparisons_by_lag[str(minute)] = {name: comparisons(rows, variants[minute][name])
                                               for name, rows in ((LATER, primary), (additional.cohort.iat[0], additional))}
    all_fixed = pd.concat([history, primary, additional.assign(cohort=LATER)], ignore_index=True)
    frames = {}
    for method in METHODS:
        later_trials = [book[method].assign(cohort=LATER) for book in variants[PRIMARY].values()]
        all_trial = pd.concat([history_variants[method], *later_trials], ignore_index=True)
        if not all_trial[REF.KEYS].equals(all_fixed[REF.KEYS]):
            raise ValueError("Preserve candidate identity when replaying the chronological admissions")
        frames[method] = SEVERITY.admission_frames(all_fixed, all_trial)
    adaptive = ARCHIVE.observe(frames, LATER, cross_calendar=False)
    evidence = {"frozen_at_kst": REF.START.isoformat(),
                "latest_prior_settlement_kst": (history.complete_at.max() + STUDY.AUDIT.SETTLEMENT_LAG).isoformat(),
                "earlier_paired_forecasts": len(history), "training": chronology, "parent_chronology": parent_chronology,
                "positioning_coverage": coverage, "primary_delay_minutes": PRIMARY, "fits": fits,
                "comparisons": comparisons_by_lag[str(PRIMARY)], "delay_sensitivity": comparisons_by_lag["15"],
                "adaptive_six_hours": adaptive, "pending_confirmations": pending_confirmation(frames, adaptive, LATER)}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
              "positioning_archive": archive, "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Correct the frozen four-hour price direction on earlier out-of-time price forecasts. Test contract open interest, "
                       "crowding and taker ratios alone or relative to BTC. Leave five minutes after each metrics label, plus 30 minutes "
                       "before the signal in the primary test or 15 minutes for sensitivity. Missing input at either delay retains the original "
                       "forecast. Use identical exact funded receipts and price-cost curves in both 2026 cohorts and all entry rules."})
    print("Coverage of both delays", coverage, flush=True)
    for delay, cohorts in comparisons_by_lag.items():
        for cohort, models in cohorts.items():
            for name, row in models.items():
                reference = row["vs_price_recalibration"] or row["outcomes"]
                matched = reference["at_55_equal_month_regime_side_count"]
                print(delay, cohort, name, "same-coverage direction hits", row["eligible_directions"]["trial"]["price_hits"],
                      "same count", [(matched["all"][arm]["n"], matched["all"][arm]["wins"], round(matched["all"][arm]["sum_net_pct"], 3))
                                     for arm in ("fixed", "trial")], "passing", [key for key, item in matched.items() if item["passes"]], flush=True)
    print("Six-hour admissions", adaptive["positions"]["paid"]["n"], flush=True)
    print("Pending confirmations", [(item["market_regime"], item["verdict"], item["cut"], item["later_paid"]["n"],
                                      item["enough_evidence"]) for item in evidence["pending_confirmations"]], flush=True)


if __name__ == "__main__":
    run()
