"""Validate agreement between original and hourly fitted directions on exact funded positions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import binance_public_hourly_backfill as backfill
import score_entry_binance_candle_funded_crash_volatility_transfer as crash
import score_entry_binance_candle_funded_payoff_distribution as payoff
import score_entry_binance_candle_funded_volatility_score as volatility
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT = volatility.AUDIT
OUT = volatility.OUT.with_stem("score_entry_binance_candle_funded_model_agreement")
BOUNDARY = volatility.BOUNDARY
MODE = "regime_residuals"
KEYS = ["signal_at", "contract", "cohort"]
COMPARISON_GROUPS = ["cohort", "block_start", "market_regime", "original_side"]
STRENGTH_CUTS = (.35, .40, .45, .50, TARGET)


def load_predictions():
    raw_payoff, raw_volatility = payoff.OUT.read_bytes(), volatility.OUT.read_bytes()
    bands, scaled = json.loads(raw_payoff), json.loads(raw_volatility)
    settings = ["references", "admission_report_sha256", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes"]
    if any(bands[key] != scaled[key] for key in settings):
        raise ValueError("The models must use the same original positions, four-hour horizon and cash costs")
    prior = pd.DataFrame(bands["predictions"])
    scale = pd.DataFrame(scaled["predictions"][MODE]).loc[lambda x: x.cohort.ne("prior_model_selected_transfer")]
    scale = scale[[*KEYS, "market_regime", "p_long", "p_short", "verdict", "net_pct"]]
    rows = prior.merge(scale, on=KEYS, suffixes=("", "_scaled"), validate="one_to_one")
    if len(rows) != len(prior) or len(rows) != len(scale):
        raise ValueError("Every previously settled position requires both model scores")
    if not rows.market_regime.equals(rows.market_regime_scaled):
        raise ValueError("The archived market regime must match on every scored clock")
    scaled_net = rows.long_net.where(rows.verdict_scaled.eq("LONG"), rows.short_net)
    native_net = rows.long_net.where(rows.verdict.eq("LONG"), rows.short_net)
    if not (np.allclose(scaled_net, rows.net_pct_scaled, atol=1e-10, rtol=0)
            and np.allclose(native_net, rows.net_pct, atol=1e-10, rtol=0)):
        raise ValueError("The two models must agree on the cashflow of the same trade direction")
    all_scores = rows[["probability", "p_long", "p_short", "p_long_scaled", "p_short_scaled"]]
    if not np.isfinite(all_scores).all(axis=None) or not (all_scores.ge(0.) & all_scores.le(1.)).all(axis=None):
        raise ValueError("Directional scores are probabilities with complete coverage")
    for suffix in ("", "_scaled"):
        if (rows["p_long" + suffix] + rows["p_short" + suffix] > 1. + 1e-10).any():
            raise ValueError("A single funded position cannot win in both directions")
    signal = pd.to_datetime(rows.signal_at, format="ISO8601")
    entry = signal + pd.Timedelta(minutes=bands["entry_delay_minutes"])
    exit_at = entry + pd.Timedelta(minutes=bands["hold_minutes"])
    scores = rows.rename(columns={"verdict": "original_side", "probability": "original_score", "net_pct": "original_net"})
    scores = scores.assign(signal_at=signal, timestamp=entry, complete_at=exit_at, block_start=signal.dt.to_period("M").dt.start_time)
    scores = scores.sort_values("timestamp", ignore_index=True)
    if scores.timestamp.shift(-1).lt(scores.complete_at).any():
        raise ValueError("Funding evaluation requires a single position on all original clocks")
    references = {key: bands[key] for key in settings}
    sources = {"payoff_distribution": sha256(raw_payoff).hexdigest(), "volatility_score": sha256(raw_volatility).hexdigest()}
    return scores, references, sources


def agreement(rows):
    p_long = np.minimum(rows.p_long, rows.p_long_scaled)
    p_short = np.minimum(rows.p_short, rows.p_short_scaled)
    sign_payoff = np.sign(rows.p_long - rows.p_short)
    sign_scaled = np.sign(rows.p_long_scaled - rows.p_short_scaled)
    same = (sign_payoff == sign_scaled) & (sign_payoff != 0.)
    long = sign_payoff > 0.
    direction = np.where(long, "LONG", "SHORT")
    related = np.where(same, np.where(direction == rows.original_side, "confirm_original", "reverse_original"), "model_disagreement")
    return rows.assign(agreement=related, verdict=direction,
                       probability=p_long.where(long, p_short), net_pct=rows.long_net.where(long, rows.short_net),
                       expected_payoff=rows.expected_long.where(long, rows.expected_short),
                       shared_long_probability=p_long, shared_short_probability=p_short)


def incumbent(rows):
    return rows.assign(verdict=rows.original_side, probability=rows.original_score, net_pct=rows.original_net)


def measure(rows):
    return {"performance": payoff.direction.costs.robust(rows),
            "score_order": score_win_order(rows, "probability", ("block_start", "market_regime", "verdict"))}


def same_counts(all_rows, selected):
    if selected.empty:
        return all_rows.iloc[:0]
    quotas = selected.groupby(COMPARISON_GROUPS, sort=False).size().rename("trades")
    ranked = all_rows.sort_values(["original_score", "timestamp"], ascending=[False, True]).join(quotas, on=COMPARISON_GROUPS)
    position = ranked.groupby(COMPARISON_GROUPS, sort=False).cumcount()
    matched = ranked.loc[position.lt(ranked.trades)]
    if len(matched) != len(selected):
        raise ValueError("The original top-score comparison must use the same trade count in each group")
    return matched


def comparison(selected, reference):
    matched = same_counts(reference, selected)
    comparison = incumbent(matched)
    unchanged = incumbent(selected)
    tested = measure(selected)
    without_top = selected
    if selected.net_pct.gt(0.).any():
        without_top = selected.drop(selected.net_pct.idxmax())
    robust = tested["performance"]["passed_55_and_profit"] and AUDIT.qualifies(AUDIT.quality(without_top))
    return {"selected": tested, "original_rank_same_counts": measure(comparison), "original_on_same_clocks": AUDIT.quality(unchanged),
            "net_delta_same_counts_pct": float(selected.net_pct.sum() - comparison.net_pct.sum()),
            "passed_55_profit_and_largest_win_omission": robust,
            "by_regime_and_side": {f"{state}/{side}": AUDIT.quality(part)
                                   for (state, side), part in selected.groupby(["market_regime", "verdict"])}}


def decisions(rated):
    masks = {"confirm_original": rated.agreement.eq("confirm_original"),
             "confirm_or_reverse": rated.agreement.ne("model_disagreement"),
             "agreed_and_positive_payoff": rated.agreement.ne("model_disagreement") & rated.expected_payoff.gt(0.)}
    results, decisions = {}, {}
    future = rated.loc[rated.signal_at.ge(BOUNDARY)]
    training = payoff.direction.TRAIN_COHORTS
    samples = {"archive_2026": future.loc[future.cohort.isin(training)],
               "independent_2026": future.loc[~future.cohort.isin(training)]}
    for name, allowed in masks.items():
        eligible = rated.loc[allowed]
        target = eligible.loc[eligible.signal_at.ge(BOUNDARY)]
        monthly, monthly_trace = volatility.adaptive(eligible, target)
        frozen, frozen_trace = volatility.adaptive(eligible, target, freeze_at=BOUNDARY)
        decisions[name] = {"monthly": monthly_trace, "frozen_before_2026": frozen_trace}
        results[name] = {}
        for label, reference in samples.items():
            offered = target.loc[target.index.isin(reference.index)]
            fixed = {str(cut): comparison(offered.loc[offered.probability.ge(cut)], reference) for cut in STRENGTH_CUTS}
            results[name][label] = {"all_agreed": comparison(offered, reference), "fixed_cut_diagnostics": fixed,
                                    "monthly_prior_certified": comparison(monthly.loc[monthly.index.isin(reference.index)], reference),
                                    "frozen_prior_certified": comparison(frozen.loc[frozen.index.isin(reference.index)], reference)}
    return samples, results, decisions


def agreement_readback(future):
    reports = {}
    for state, offers in future.groupby("market_regime"):
        reports[state] = {}
        for group, rows in offers.groupby("agreement"):
            reports[state][group] = {"original": AUDIT.quality(incumbent(rows))}
            if group != "model_disagreement":
                reports[state][group]["agreed_direction"] = AUDIT.quality(rows)
                reports[state][group]["score_order"] = score_win_order(rows, "probability", ("block_start", "verdict"))
    return reports


def bound_transfer():
    source = crash.transfer.OUT.read_bytes()
    original = json.loads(source)
    scaled = json.loads(volatility.OUT.read_bytes())
    identity = sha256(source).hexdigest()
    if identity != scaled["transfer_receipt_sha256"] or original["status"] != "settled":
        raise ValueError("The separate model-selected clocks must match their exact funded cashflows")
    settled = pd.DataFrame(original["settled_orders"])
    forecasts = pd.DataFrame(scaled["predictions"][MODE]).loc[lambda x: x.cohort.eq("prior_model_selected_transfer")]
    fields = ["signal_at", "contract", "verdict", "p_long", "p_short", "net_pct"]
    keys = ["signal_at", "contract"]
    matched = settled.merge(forecasts[fields], on=keys, suffixes=("", "_scaled"), validate="one_to_one")
    true_net = matched.long_net_pct.where(matched.verdict_scaled.eq("LONG"), matched.short_net_pct)
    if (len(matched) != len(settled) or len(matched) != len(forecasts)
            or not np.allclose(true_net, matched.net_pct_scaled, atol=1e-10, rtol=0)):
        raise ValueError("The reported volatility directions must reconcile against the separately priced payoff positions")
    matched["block_start"] = pd.to_datetime(matched.block_start, format="ISO8601")
    strength = np.minimum(matched.confidence, np.maximum(matched.p_long, matched.p_short))
    agreed = matched.assign(probability=strength).loc[matched.verdict.eq(matched.verdict_scaled)]
    reports = {}
    for cohort, baseline in matched.groupby("cohort"):
        sampled = agreed.loc[agreed.cohort.eq(cohort)]
        reports[cohort] = {"all_earlier_payoff_selected": AUDIT.quality(baseline), "same_direction_and_positive_payoff": measure(sampled),
                           "fixed_cut_diagnostics": {str(cut): measure(sampled.loc[sampled.probability.ge(cut)])
                                                     for cut in STRENGTH_CUTS}}
    return {"selection_source_sha256": identity, "results": reports, "selection": "positive payoff and minimum 0.45 in the earlier model"}


def history_transfer(history, original):
    source = crash.OUT.with_stem(crash.OUT.stem + "_2024").read_bytes()
    earlier = json.loads(source)
    if earlier["status"] != "settled" or earlier["fixed_score_floor"] != TARGET:
        raise ValueError("The 2024 comparison requires the previously sealed 55% crash sample")
    manifest = history / "hourly_2023_manifest.json"
    backfill.build(crash.ROTATION.ARCHIVE.ROOT / "history_binance", history)
    fingerprint = sha256(manifest.read_bytes()).hexdigest()
    if fingerprint != earlier["earlier_hourly_archive"]["manifest_sha256"]:
        raise ValueError("The 2023 training candles changed since the 2024 scores were published")
    boundary = pd.Timestamp("2024-01-01")
    start = boundary - pd.DateOffset(years=1)
    hourly, _ = payoff.dense.closed_features(original, label_from=start, label_before=boundary, history=history)
    earlier_fit = earlier["earlier_fit"]
    training, calibration = volatility.fold_inputs(hourly, boundary)
    if (len(training), len(calibration)) != (earlier_fit["trained"], earlier_fit["calibrated"]):
        raise ValueError("The payoff fit must use the same pre-2024 hourly source")
    settled = pd.DataFrame(earlier["settled_orders"]).drop(columns="original_side")
    quoted = settled.rename(columns={"p_long": "p_long_scaled", "p_short": "p_short_scaled", "long_net_pct": "long_net",
                                     "short_net_pct": "short_net", "verdict": "original_side", "net_pct": "original_net",
                                     "probability": "original_score"})
    for key in ("signal_at", "timestamp", "complete_at", "block_start"):
        quoted[key] = pd.to_datetime(quoted[key], format="ISO8601")
    if (len(quoted) != earlier["funding_coverage"]["exact_funding"]
            or not np.allclose(quoted.long_net.where(quoted.original_side.eq("LONG"), quoted.short_net),
                               quoted.original_net, atol=1e-10, rtol=0)):
        raise ValueError("The exact 2024 long and short cashflows must reconcile with the sealed direction")
    market_columns = ["signal_at", "timestamp", "complete_at", "block_start", "market_regime"]
    shaped = crash.transfer.score_features(quoted, quoted[market_columns].iloc[:0], since=boundary)
    if len(shaped) != len(quoted):
        raise ValueError("The archived volatility sample lost its closed-hour payoff inputs")
    with threadpool_limits(limits=2):
        fitted, _ = payoff.fit_bands(hourly)
        scores = payoff.predict_bands(fitted, shaped)
    rated = agreement(scores)
    shared = rated.loc[rated.agreement.ne("model_disagreement") & rated.expected_payoff.gt(0.)]
    results = {}
    for cohort, rows in rated.groupby("cohort"):
        accepted = shared.loc[shared.cohort.eq(cohort)]
        results[cohort] = {"all_earlier_volatility_selected": AUDIT.quality(incumbent(rows)),
                           "same_direction_and_positive_payoff": measure(accepted),
                           "fixed_cut_diagnostics": {str(cut): measure(accepted.loc[accepted.probability.ge(cut)])
                                                     for cut in STRENGTH_CUTS}}
    return {"source_sha256": sha256(source).hexdigest(), "hourly_manifest_sha256": fingerprint,
            "prior_hourly_labels": len(hourly), "last_payoff_training_exit_kst": hourly.complete_at.max().isoformat(),
            "selection": "earlier volatility score at least 0.55 in crash windows",
            "results": results}


def run(history=None):
    raw, references, sources = load_predictions()
    rated = agreement(raw)
    samples, reports, traces = decisions(rated)
    detail_fields = [*KEYS, "market_regime", "agreement", "verdict", "original_side", "original_score",
                     "probability", "expected_payoff", "net_pct", "original_net",
                     "shared_long_probability", "shared_short_probability"]
    details = rated[detail_fields].assign(signal_at=rated.signal_at.map(pd.Timestamp.isoformat))
    write_json(OUT, {**references, "source_sha256": sources, "observed_at_kst": kst_now().isoformat(), "win_target": TARGET,
                     "comparison_groups": COMPARISON_GROUPS, "score_cuts": STRENGTH_CUTS, "results": reports,
                     "original_by_sample": {name: measure(incumbent(sample)) for name, sample in samples.items()},
                     "regime_agreement_diagnostics": {name: agreement_readback(sample) for name, sample in samples.items()},
                     "payoff_selected_transfer_2026": bound_transfer(),
                     "volatility_selected_transfer_2024": history_transfer(history, raw) if history is not None else None,
                     "threshold_audit": traces, "predictions": details.to_dict("records"),
                     "protocol": ("Pair the original direction with two precomputed hourly scores fitted without these outcomes. "
                                  "Use the lower same-direction probability only when the two hourly scores choose the same side. "
                                  "Compare confirming the original side, allowing a reversal, and requiring a positive payoff forecast. "
                                  "For adaptive qualification use only earlier eligible archived outcomes; separately freeze the cut "
                                  "before 2026 and test rolling cuts. Compare the original direction on identical clocks and the "
                                  "original highest scores with identical cohort, month, regime and native-side counts. Keep 2026 independent "
                                  "clocks out of threshold selection. Assess agreement separately on transfer cohorts selected by the "
                                  "earlier payoff or volatility model. Agreement of models trained on shared hourly input is not independent probability.")})
    for name, segments in reports.items():
        report = segments["independent_2026"]
        cells = {"all_agreed": report["all_agreed"], "fixed_55": report["fixed_cut_diagnostics"][str(TARGET)],
                 "monthly": report["monthly_prior_certified"], "frozen": report["frozen_prior_certified"]}
        print(name, {label: (value["n"], value["wins"], round(value["sum_net_pct"], 3))
                     for label, arm in cells.items() for value in [arm["selected"]["performance"]["result"]["verified"]]}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-archive", type=Path)
    run(parser.parse_args().historical_archive)
