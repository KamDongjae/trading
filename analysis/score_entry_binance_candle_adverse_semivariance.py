"""Replay a guard for asymmetric pre-entry volatility on exact funded four-hour trades."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_ordered_price_and_cost as ordered
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, REPLAY, refit = ordered.REF, ordered.STUDY, ordered.REPLAY, ordered.refit
OUT = ordered.OUT.with_stem("score_entry_binance_candle_adverse_semivariance")
SOURCE = ordered.CONTROL
SYMMETRIC, ADVERSE = "total_variance", "adverse_semivariance"
ARMS = (SYMMETRIC, ADVERSE)
SEVERE_LOSS = -8.
RETAIN = .75
HOUR = pd.Timedelta(hours=1)
FEATURES = ("log_variance24", "log_variance168", "adverse_share24", "adverse_share_change", "adverse_largest_hour_share")


def closed_returns(path):
    bars = (pd.read_csv(path, usecols=["ts_kst", "close"], index_col="ts_kst", parse_dates=["ts_kst"])
            .sort_index().asfreq("h"))
    return 100. * np.log(bars.close.where(bars.close.gt(0.))).diff().shift(freq=HOUR)


def variance_features(returns, signal_times, *, short):
    squared = returns.pow(2)
    adverse = squared.where(returns.gt(0.) if short else returns.lt(0.), 0.).where(returns.notna())
    variance = squared.rolling(24).sum()
    long_variance = squared.rolling(168).sum()
    share = (adverse.rolling(24).sum() + .05) / (variance + .10)
    past_share = (adverse.rolling(168).sum() + .05) / (long_variance + .10)
    result = pd.DataFrame({"log_variance24": np.log1p(variance / 24.), "log_variance168": np.log1p(long_variance / 168.),
                           "adverse_share24": share, "adverse_share_change": share - past_share,
                           "adverse_largest_hour_share": adverse.rolling(24).max() / (variance + .10)})
    return result.reindex(pd.DatetimeIndex(signal_times)).set_axis(signal_times.index)


def attach(rows):
    directory = STUDY.ROTATION.ARCHIVE.ROOT / "history_binance"

    def measure(item):
        ticker, positions = item
        path = directory / f"binance_{ticker}_1h.csv"
        if not path.is_file():
            return pd.DataFrame(index=positions.index, columns=FEATURES, dtype=float)
        returns = closed_returns(path)
        return pd.concat([variance_features(returns, offers.signal_at, short=side == "SHORT")
                          for side, offers in positions.groupby("verdict")])

    with ThreadPoolExecutor(max_workers=4) as pool:
        features = pd.concat(pool.map(measure, rows.groupby("ticker")))
    return rows.join(features, validate="one_to_one")


def design(rows, arm):
    columns = [rows.verdict.eq("SHORT"), *(rows.market_regime.eq(state) for state in ordered.archived.confidence.REGIMES),
               rows.probability, rows.signed_strength.abs(), rows.log_variance24.clip(0., 6.), rows.log_variance168.clip(0., 6.)]
    if arm == ADVERSE:
        columns.extend([rows.adverse_share24, rows.adverse_share_change, rows.adverse_largest_hour_share])
    return np.column_stack(columns)


def fit_risk(known):
    covered = known.dropna(subset=list(FEATURES))
    target = covered.net_pct.le(SEVERE_LOSS)
    if min(target.sum(), (~target).sum()) < MIN_CALIBRATION:
        raise ValueError("Each risk fit needs both tail and non-tail positions in its earlier exact receipts")
    models = {}
    for arm in ARMS:
        model = LogisticRegression(C=.25, max_iter=400)
        model.fit(design(covered, arm), target, sample_weight=weighted_windows(covered))
        models[arm] = model
    return models, {"training_candidates": len(covered), "training_severe_losses": int(target.sum())}


def rate(known, offered):
    models, audit = fit_risk(known)
    observable = offered.dropna(subset=list(FEATURES))
    arms = {}
    for arm, model in models.items():
        scores = pd.Series(index=observable.index, dtype=float)
        if not observable.empty:
            scores[:] = model.predict_proba(design(observable, arm))[:, 1]
        arms[arm] = offered.assign(risk=scores.reindex(offered.index))
    return arms, {**audit, "scored_candidates": len(observable)}


def forecast_control(known, offered, cutoff):
    available = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    if not available.lt(cutoff).all():
        raise ValueError("The cost baseline must use only finalized earlier trades")
    costs = ordered.archived.confidence.fit_costs(known.loc[known.price_sign.ne(0.)])
    rated = ordered.forecasts(offered, (costs, {}, {}), cutoff)[SOURCE]
    if not rated.verdict.equals(offered.verdict):
        raise ValueError("The loss guard must preserve the previously chosen physical side")
    return rated


def score_control(known, offered, cutoff):
    return ordered.archived.settle(offered, forecast_control(known, offered, cutoff))


def chronological_cost_scores(known):
    ready = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    earlier = []
    for cutoff, offered in known.groupby("block_start", sort=True):
        # Reserve January and February for initializing the historical cost score.
        if cutoff >= pd.Timestamp("2025-03-01"):
            earlier.append(score_control(known.loc[ready.lt(cutoff)], offered, cutoff))
    return pd.concat(earlier, ignore_index=True)


def validate_control(rows, archive):
    published = pd.DataFrame(archive[SOURCE])
    published["signal_at"] = pd.to_datetime(published.signal_at, format="ISO8601")
    fields = [*REF.KEYS, "verdict", "probability"]
    measured = rows[fields].reset_index(drop=True)
    if (not measured[fields[:-1]].equals(published[fields[:-1]]) or
            not np.allclose(measured.probability, published.probability, rtol=0., atol=1.e-10)):
        raise ValueError("Reproduce the previous model's frozen cost scores on these exact receipts")


def comparison(fixed, trial):
    baseline, selected = REPLAY.matched_entries(fixed, trial, strata=REPLAY.GROUPS)
    proof = ordered.contract.compare(baseline, selected, remove_best_contract=True)
    return {**proof, "severe_losses_avoided": int(baseline.net_pct.le(SEVERE_LOSS).sum() - selected.net_pct.le(SEVERE_LOSS).sum())}


def evaluate(control, scores, cutoffs):
    covered = control.dropna(subset=list(FEATURES))
    accepted = {arm: rows.loc[rows.risk.le(cutoffs[arm])] for arm, rows in scores.items()}
    broad = REPLAY.entries(control)
    eligible = REPLAY.entries(covered)
    result = {"all_original_55": observed_target(broad.net_pct), "feature_verified_55": observed_target(eligible.net_pct), "arms": {}}
    for arm, rows in accepted.items():
        entered = REPLAY.entries(rows)
        result["arms"][arm] = {"funded": observed_target(entered.net_pct),
            "severe_losses": int(entered.net_pct.le(SEVERE_LOSS).sum()), "matched_raw": comparison(covered, rows),
            "matched_variance_guard": comparison(accepted[SYMMETRIC], rows)}
    return result


def evaluate_contexts(control, scores, cutoffs):
    groups = {"all": control, **dict(refit.scopes(control))}
    return {name: evaluate(rows, {arm: offers.loc[rows.index] for arm, offers in scores.items()}, cutoffs)
            for name, rows in groups.items()}


def main():
    known, held, terms, sources = ordered.archived.inputs()
    material = ordered.OUT.read_bytes()
    prior = json.loads(material)
    if (prior["status"] != "historical_validation" or any(prior[key] != value for key, value in terms.items())
            or STUDY.proof_hash(prior["plan"]) != prior["seal_sha256"]):
        raise ValueError("Use the last verified frozen cost policy and its corresponding execution terms")
    sources[ordered.OUT.name] = sha256(material).hexdigest()
    historical = chronological_cost_scores(known)
    transfers = {}
    for regime, archive in ordered.TRANSFER_ARCHIVES.items():
        _, priced, facts = ordered.contract.transfer_book(held, terms, archive, regime)
        transfers[f"{regime}_transfer"] = score_control(known, priced, REF.START)
        sources[archive.name] = facts["source_sha256"]
    scored = {"2026": score_control(known, held, REF.START), **transfers}
    for name, rows in scored.items():
        validate_control(rows, prior["plan"][name])
    book = pd.concat([historical.assign(study_sample="2025"), *(rows.assign(study_sample=name) for name, rows in scored.items())],
                     ignore_index=True)
    featured = attach(book)
    training = featured.loc[featured.study_sample.eq("2025")]
    mature = training.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    walked, timing = {arm: [] for arm in ARMS}, {}
    with threadpool_limits(limits=2):
        for cutoff, offered in training.loc[training.signal_at.ge(ordered.archived.FIRST_VALIDATION)].groupby("block_start", sort=True):
            prior_rows = training.loc[mature.lt(cutoff)]
            forecast, audit = rate(prior_rows, offered)
            timing[cutoff.isoformat()] = {**audit, "latest_prior_receipt": mature.loc[prior_rows.index].max().isoformat()}
            for arm, rows in forecast.items():
                walked[arm].append(rows)
        tests, audit = rate(training, featured.loc[featured.study_sample.ne("2025")])
    earlier = {arm: pd.concat(parts) for arm, parts in walked.items()}
    cutoffs = {arm: float(REPLAY.entries(rows).risk.dropna().quantile(RETAIN)) for arm, rows in earlier.items()}
    if not np.isfinite(list(cutoffs.values())).all():
        raise ValueError("The fixed risk cap needs earlier out-of-time scored entries")
    diagnostics = {name: evaluate_contexts(rows, {arm: data.loc[rows.index] for arm, data in tests.items()}, cutoffs)
                   for name, rows in featured.loc[featured.study_sample.ne("2025")].groupby("study_sample")}
    replay_id = "directional_risk_from_closed_hours"
    context_native = pd.concat([earlier[SYMMETRIC], tests[SYMMETRIC].loc[tests[SYMMETRIC].study_sample.eq("2026")]], ignore_index=True)
    contexts = {}
    for arm in ARMS:
        windows = pd.concat([earlier[arm], tests[arm].loc[tests[arm].study_sample.eq("2026")]], ignore_index=True)
        screened = windows.assign(cohort=replay_id, probability=windows.probability.where(windows.risk.le(cutoffs[arm]), -1.))
        contexts[arm] = REPLAY.admission_frames(context_native, screened)
    seal_fields = [*REF.KEYS, "study_sample", "verdict", "probability", *FEATURES, "risk"]
    plan = {arm: refit.cross.RECORD(rows, seal_fields) for arm, rows in tests.items()}
    proof = {"coverage": {name: {"all": len(rows), "available": len(rows.dropna(subset=list(FEATURES)))}
                          for name, rows in featured.groupby("study_sample")}, "comparisons": diagnostics,
             "chronological_six_hours": refit.ARCHIVE.observe(contexts, replay_id, cross_calendar=False)}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": sources,
        "severe_loss_pct": SEVERE_LOSS, "historical_retention_quantile": RETAIN, "risk_cutoffs": cutoffs, "chronology": timing,
        "final_fit": {**audit, "latest_prior_receipt": mature.max().isoformat()}, "plan": plan,
        "seal_sha256": STUDY.proof_hash(plan), "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
        "scope": "Compare total volatility and the adverse direction share of squared hourly returns. For each signal use 24 "
                 "and 168 contiguous hours closed before fills. Build the two risk models only from earlier settled 2025 cashflows, "
                 "fix caps from the 75th percentile of earlier out-of-time risk on entries, and do not adjust them on 2026 prices. "
                 "Preserve the original four-hour receipts and direction. Match the exact costs and trade counts within "
                 "month, regime and side, then check the two disjoint additional archives separately."})
    for name, contexts in diagnostics.items():
        print(name, {arm: (item["funded"]["n"], item["funded"]["wins"], round(item["funded"]["sum_net_pct"], 2),
                          item["matched_raw"]["severe_losses_avoided"]) for arm, item in contexts["all"]["arms"].items()}, flush=True)


if __name__ == "__main__":
    main()
