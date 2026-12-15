"""Test pre-entry downside vetoes fit on both funded sides of earlier contracts."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_2025_label_training as training
import score_entry_binance_candle_funded_2026_extreme_scores as extremes
import score_entry_binance_candle_funded_combination_causal as causal
import score_entry_binance_candle_funded_liquidity_loss_score as liquidity
import score_entry_binance_candle_paid_loss_veto_paper as paper
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


SCORE, BLEND, STUDY, REPLAY = training.SCORE, training.BLEND, training.STUDY, training.REPLAY
OUT = SCORE.OUT.with_stem("score_entry_binance_candle_funded_paid_loss_veto")
SIDES = {"LONG": "long_net", "SHORT": "short_net"}
WIN_MODELS = ("original", "registered_training")
VETOES = ("closed_hour_volatility", "severe_probability", "tiered_loss")
SEVERE, CATASTROPHIC, QUANTILE = -8., -20., .75


def fit_risk(past, cutoff):
    if past.empty:
        raise ValueError("Loss estimates require earlier settled examples")
    fit = SCORE.fit_receipt(past, cutoff)
    _, weights = training.sample_weights(past)
    bands = {side: np.select([past[payout].le(CATASTROPHIC), past[payout].le(SEVERE)], [2, 1], default=0)
             for side, payout in SIDES.items()}
    pooled = sum(np.bincount(target, weights=weights, minlength=3) for target in bands.values()) + .5
    pooled /= pooled.sum()
    prior_share = MIN_CALIBRATION / (weights.sum() + MIN_CALIBRATION)
    fit["pooled_band_prior"] = pooled.tolist()
    fit["pooled_prior_share"] = float(prior_share)
    models = {}
    for side, target in bands.items():
        classes = tuple(int(value) for value in np.unique(target))
        model = None if len(classes) == 1 else SCORE.expansion.fit_label_model(
            past.assign(paid_loss=target), "paid_loss", sample_weight=weights, classes=classes)
        models[side] = model, classes
        fit[side] = {"losses_8_pct": int((target >= 1).sum()), "losses_20_pct": int((target == 2).sum()), "observed_bands": list(classes)}
    return models, fit


def risk_forecast(past, future, cutoff):
    if future.signal_at.lt(cutoff).any():
        raise ValueError("Loss estimates require a training cutoff before the forecast")
    models, fit = fit_risk(past, cutoff)
    result = future[["sd24"]].rename(columns={"sd24": "closed_hour_volatility"})
    for side in SIDES:
        probability = paper.band_probabilities(models, training.FEATURES, fit["pooled_band_prior"], fit["pooled_prior_share"], future, side)
        severe = probability[:, 1:].sum(axis=1)
        result[side + "_severe_probability"] = severe
        result[side + "_tiered_loss"] = -SEVERE * severe + (SEVERE - CATASTROPHIC) * probability[:, 2]
    return result, fit


def attached_risk(rows, risk):
    table = risk.loc[rows.index]
    columns = {field: table["LONG_" + field].where(rows.verdict.eq("LONG"), table["SHORT_" + field]) for field in VETOES[1:]}
    return rows.assign(closed_hour_volatility=table.closed_hour_volatility, **columns)


def earlier_risk(pool, extra, forecasts):
    lag = REPLAY.joint.AUDIT.SETTLEMENT_LAG
    combined = pd.concat([pool, extra], ignore_index=True)
    predictions, fit = [], {}
    for month, rows in forecasts.groupby("block_start"):
        earlier = combined.loc[(combined.complete_at + lag).lt(month)]
        risk, receipt = risk_forecast(earlier, rows, month)
        predictions.append(risk)
        fit[month.isoformat()] = {"offered": len(rows), **receipt}
    return pd.concat(predictions), fit


def benchmark(rows, field, cuts):
    ceilings = pd.Series([cuts[state, side]["cutoff"] for state, side in rows[["market_regime", "verdict"]].itertuples(index=False, name=None)],
                         index=rows.index, dtype=float)
    kept = rows.loc[rows[field].le(ceilings)]
    control = liquidity.original_at_selected_counts(rows, kept)
    proof = liquidity.contrast(kept, control)
    rank = REPLAY.concordance(kept, ("market_regime", "verdict"))
    risk_rank = REPLAY.concordance(rows.assign(net_pct=np.where(rows.net_pct.le(SEVERE), 1., -1.), probability=rows[field]),
                                   ("market_regime", "verdict"))
    rejected = rows.loc[~rows.index.isin(kept.index)].nsmallest(1, "net_pct")
    proof.update({"score_order": rank, "severe_loss_order": risk_rank, "large_losses_20_pct": int(kept.net_pct.le(CATASTROPHIC).sum()),
                  "same_count_large_losses_20_pct": int(control.net_pct.le(CATASTROPHIC).sum()),
                  "worst_excluded": STUDY.settlement.records(rejected, ["signal_at", "contract", "verdict", "net_pct"]),
                  "passes_score_win_and_profit": bool(proof["passes_profit_win_floor_and_month_omissions"] and STUDY.frontier.robust_at_cost(kept)
                                                     and rank["ordering_supported"] and proof["severe_losses_avoided"] > 0)})
    return proof


def evaluate(rows, cuts):
    offered = rows.loc[rows.probability.ge(TARGET)]
    return {"at_55": STUDY.AUDIT.quality(offered)["verified"],
            "vetoes": {name: benchmark(offered, name, cuts[name]) for name in VETOES}}


def run():
    settings, sources, _, original, pool = SCORE.study_data()
    early, calibration, held, timing = SCORE.chronological_sets(original, pool)
    extra, receipt = training.additional_features(settings, sources, timing, early, pool)
    prior, _ = training.prior_forecasts(pool, calibration, extra)
    prior_risk, monthly_fit = earlier_risk(pool, extra, prior["original"])
    cutoffs = {}
    for name in WIN_MODELS:
        rows = attached_risk(prior[name], prior_risk)
        eligible = rows.loc[rows.probability.ge(TARGET)]
        cutoffs[name] = {field: causal.prior_context_quantiles(eligible, field, QUANTILE) for field in VETOES}
    print("Earlier monthly risk fits and cutoffs frozen from", len(prior_risk), "2025 clocks", flush=True)

    _, registered, _ = SCORE.expansion.TOP.pairs.inputs(SCORE.expansion.TOP.pairs.paper.PLAN)
    locked = training.paper.load(registered["metadata"])
    if locked is None or locked["metadata"]["expanded_training_sha256"] != sources["expanded_training_sha256"]:
        raise ValueError("The benchmark needs the unchanged registered pre-2026 model")
    revision = locked["metadata"]["revision"]
    gap, gap_sha = BLEND.newly_priced(registered, locked)
    previous, previous_sha = extremes.recent_validation(settings, sources, revision)
    exact, exact_costs, refs = extremes.archive.prior.depth.joint.read_tapes()
    if any(settings[key] != exact_costs[key] for key in SCORE.COSTS if key != "score_floor"):
        raise ValueError("The separate extreme archive must use the same costs and timing")
    observed = kst_now()
    added, _ = extremes.exact_extremes(exact, previous, registered, observed)
    extreme_raw = extremes.OUT.read_bytes()
    pinned = json.loads(extreme_raw)
    expected = {row["signal_at"]: row["contract"] for row in pinned["forecasts"]["original"]}
    actual = dict(zip(added.signal_at.map(pd.Timestamp.isoformat), added.contract, strict=True))
    if (pinned["expanded_revision"] != revision or pinned["sources"]["recent_validation_sha256"] != previous_sha or expected != actual):
        raise ValueError("The added extremes must match the frozen supplementary test archive")
    held = pd.concat([held, gap, added.assign(scope="separate_extremes")], ignore_index=True).sort_values("timestamp")
    if held.timestamp.shift(-1).lt(held.complete_at).any() or len(held) != len(previous) + len(added):
        raise ValueError("Every evaluation clock must have a distinct four-hour holding window")

    risk, final_fit = risk_forecast(pd.concat([pool, extra], ignore_index=True), held, REPLAY.BEFORE_2026)
    with threadpool_limits(limits=1):
        exact_label = SCORE.AUDIT.revised(held, locked["model"].predict_proba(held[training.FEATURES]))
    candidates = {"original": attached_risk(held, risk), "registered_training": attached_risk(exact_label, risk)}
    results = {}
    for scope, offers in held.groupby("scope"):
        methods = {name: rows.loc[offers.index] for name, rows in candidates.items()}
        results[scope] = {"offered": len(offers), "all": {name: evaluate(rows, cutoffs[name]) for name, rows in methods.items()},
                          "by_regime": {state: {name: evaluate(rows.loc[group.index], cutoffs[name]) for name, rows in methods.items()}
                                        for state, group in offers.groupby("market_regime")}}
    passed = {}
    for state in SCORE.STATES:
        tested = [group["by_regime"][state] for group in results.values() if state in group["by_regime"]]
        passed[state] = [f"{name}/{veto}" for name in WIN_MODELS for veto in VETOES if len(tested) >= 2 and all(
            sample[name]["vetoes"][veto]["passes_score_win_and_profit"] for sample in tested)]
    write_json(OUT, {**settings, "status": "settled", "observed_at_kst": observed.isoformat(), "expanded_revision": revision,
                     "sources": {**sources, **refs, "disagreements_sha256": gap_sha, "recent_validation_sha256": previous_sha,
                                 "separate_extremes_sha256": sha256(extreme_raw).hexdigest()}, "additional_training": receipt,
                     "loss_thresholds_pct": [SEVERE, CATASTROPHIC], "cutoff_quantile": QUANTILE, "fit": {"monthly_2025": monthly_fit, "before_2026": final_fit},
                     "cutoffs": {name: {veto: {"/".join(key): value for key, value in table.items()}
                                        for veto, table in by_veto.items()} for name, by_veto in cutoffs.items()},
                     "heldout_results": results, "passes_all_eligible_samples_by_regime": passed,
                     "protocol": "Fit disjoint paid loss bands separately for long and short. Compare closed-hour volatility, the estimated chance "
                                 "of losing 8 percent, and a tiered loss score that adds twelve points of loss mass at 20 percent. Freeze the 75th "
                                 "percentile after smoothing rare outcomes with a pooled prior estimated from both earlier sides. Set the veto "
                                 "by market regime and side on monthly out-of-time 2025 predictions. Evaluate the two existing "
                                 "55-point win scores without changing direction, exact execution or trade count in each comparison cell. "
                                 "Test the three previous calendars and the supplementary extreme archive separately."})
    print("Paid downside vetoes qualifying by regime", passed, flush=True)


if __name__ == "__main__":
    run()
