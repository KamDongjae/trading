"""Blend two pre-entry joint win forecasts with weights learned from earlier funding receipts."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_top_sides_breakeven as study
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


MODEL, TOP, STUDY = study.MODEL, study.top, study.STUDY
OUT = study.OUT.with_stem("score_entry_binance_candle_funded_btc_score_blend")
HEADS = ["p_calibrated_long", "p_calibrated_short"]
BITCOIN = ["btc_long", "btc_short"]
PROFIT_WEIGHTS = (0., .25, .5, .75, 1.)


def distribution(rows, columns):
    sides = rows[columns].to_numpy(dtype=float)
    none = 1. - sides.sum(axis=1)
    if not np.isfinite(sides).all() or (sides < 0.).any() or (none < -1e-12).any():
        raise ValueError("Blend inputs must be valid three-outcome funded forecasts")
    return np.column_stack([np.maximum(none, 0.), sides])


def bitcoin_heads(rows, params):
    with threadpool_limits(limits=1):
        adjustment = MODEL.btc.ordered.score(rows, params, "bitcoin", design_fn=MODEL.BTC_SCORE)
    return rows.assign(btc_long=adjustment.p_calibrated_long, btc_short=adjustment.p_calibrated_short)


def fit(earlier):
    origin = distribution(earlier, HEADS)
    delta = distribution(earlier, BITCOIN) - origin
    truth = np.eye(3)[MODEL.JOINT.joint_target(earlier)]
    mass = MODEL.JOINT.weighted_windows(earlier).to_numpy()
    variance = mass * np.square(delta).sum(axis=1)
    response = mass * ((truth - origin) * delta).sum(axis=1)
    total = float(variance.sum())
    if not total > 0.:
        raise ValueError("The earlier forecasts must exhibit measurable disagreement")
    global_weight = float(np.clip(response.sum() / total, 0., 1.))
    regularization = MIN_CALIBRATION * total / mass.sum()
    checks = {}
    for state in STUDY.CALIBRATION.STATES:
        local = earlier.market_regime.eq(state).to_numpy()
        slope = (response[local].sum() + regularization * global_weight) / (variance[local].sum() + regularization)
        checks[state] = {"btc_share": float(np.clip(slope, 0., 1.)), "earlier_clocks": int(local.sum())}
    return global_weight, checks


def outcome(rows):
    known = rows.loc[rows.probability.ge(TARGET)]
    stake = known.loc[known.probability.gt(known.break_even)]
    original_rank = rows.p_calibrated_long.where(rows.verdict.eq("LONG"), rows.p_calibrated_short)
    control = MODEL.payoff.liquidity.original_at_selected_counts(rows.assign(probability=original_rank), stake)
    return {"at_55": STUDY.AUDIT.quality(known), "at_55_and_positive_expectancy": STUDY.AUDIT.quality(stake),
            "same_count_by_original_score": STUDY.AUDIT.quality(control),
            "net_delta_vs_same_count_original_pct": float(stake.net_pct.sum() - control.net_pct.sum()),
            "passes_55_profit_and_omissions": STUDY.frontier.robust_at_cost(stake),
            "score_order": score_win_order(rows, "probability", ("block_start", "cohort", "market_regime", "verdict"))}


def assess(rows, weight):
    alpha = np.asarray(weight, dtype=float).reshape(-1, 1)
    if not np.isfinite(alpha).all() or not ((alpha >= 0.) & (alpha <= 1.)).all():
        raise ValueError("A probability blend must use bounded, verified weights")
    original = distribution(rows, HEADS)
    blend = original + alpha * (distribution(rows, BITCOIN) - original)
    truth = np.eye(3)[MODEL.JOINT.joint_target(rows)]
    all_in = rows.assign(probability=np.where(rows.verdict.eq("LONG"), blend[:, 1], blend[:, 2]))
    strongest = all_in.sort_values(["signal_at", "probability", "contract"],
                                  ascending=[True, False, True]).drop_duplicates("signal_at")
    forecasts = rows[["signal_at", "contract"]].assign(joint_error=np.square(blend - truth).sum(axis=1))
    by_clock = forecasts.drop_duplicates(["signal_at", "contract"]).groupby("signal_at").joint_error.mean()
    return {"joint_brier": float(by_clock.mean()) if len(by_clock) else None, "joint_brier_clocks": len(by_clock),
            "one_candidate_per_clock": outcome(strongest),
            "by_regime_side": {f"{state}/{side}": outcome(all_in.loc[all_in.market_regime.eq(state) & all_in.verdict.eq(side)])
                               for state in STUDY.CALIBRATION.STATES for side in TOP.sides.SIDES}}


def with_payoff(rows, frozen):
    with threadpool_limits(limits=1):
        raw = MODEL.predict(rows, frozen["probability"], frozen["sizes"])[MODEL.SIZE_CONTROL]
    key = raw.market_regime + "/" + raw.verdict
    g = raw.expected_gain * (key + "/gain").map(frozen["multipliers"])
    l = raw.expected_loss * (key + "/loss").map(frozen["multipliers"])
    if not (g.gt(0.) & l.gt(0.)).all():
        raise ValueError("Every archived calibrated candidate requires the registered payoff forecasts")
    return raw.assign(btc_long=raw.btc_long_probability, btc_short=raw.btc_short_probability, break_even=l / (g + l))


def choose_profitable_weights(prior):
    candidates, rules = {}, {}
    original = prior.p_calibrated_long.where(prior.verdict.eq("LONG"), prior.p_calibrated_short)
    btc = prior.btc_long.where(prior.verdict.eq("LONG"), prior.btc_short)
    for state, group in prior.groupby("market_regime"):
        trials, valid = {}, []
        for weight in PROFIT_WEIGHTS:
            p = (1. - weight) * original.loc[group.index] + weight * btc.loc[group.index]
            direction = group.assign(probability=p)
            selected = direction.loc[p.ge(TARGET) & p.gt(direction.break_even)]
            ordering = STUDY.concordance(selected, ("verdict",))["ordering_supported"]
            stable = STUDY.frontier.robust_at_cost(selected)
            trials[str(weight)] = {"result": STUDY.AUDIT.quality(selected)["verified"],
                                   "passes_55_profit_and_omissions": stable, "ordering_supported": ordering}
            if stable and ordering:
                weakest = selected.net_pct.sum() - selected.groupby("block_start").net_pct.sum().max()
                valid.append((weakest, len(selected), weight))
        candidates[state] = trials
        if valid:
            rules[state] = max(valid)[-1]
    return rules, candidates


def run():
    base_bytes, model_bytes, ev_bytes = (file.read_bytes() for file in (TOP.OUT, MODEL.OUT, study.OUT))
    source, published, economics = map(json.loads, (base_bytes, model_bytes, ev_bytes))
    tape, base, frozen = study.inputs(source, model_bytes)
    if (economics["top_sides_sha256"] != sha256(base_bytes).hexdigest() or economics["magnitude_model"] != frozen["metadata"]):
        raise ValueError("Every top-side payoff forecast must use the same registered model and original selections")
    archive, costs, refs, _, features = MODEL.inputs()
    if (refs != published["sources"] or features != published["btc_report_sha256"]
            or any(costs[key] != source[key] for key in study.paper.COSTS)):
        raise ValueError("Score blending needs the original closed feature archives and execution costs")
    cutoff, boundary = MODEL.ORIGIN.BEFORE_2025, MODEL.ORIGIN.BEFORE_2026
    with threadpool_limits(limits=1):
        vintage, sizes, proof = MODEL.fit(archive, cutoff)
    if proof != published["fit_clocks"][cutoff.isoformat()] or not proof["last_settled_fit_kst"] < cutoff.isoformat():
        raise ValueError("The earlier Bitcoin forecasts need the reproduced model fitted before 2025")
    use = (archive.cohort.isin(MODEL.ORIGIN.TRAIN) & archive.signal_at.ge(cutoff)
           & (archive.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(boundary))
    prior = bitcoin_heads(archive.loc[use], vintage)
    global_weight, regimes = fit(prior)
    adjustments = published["prior_magnitude_fit"]["frozen"][cutoff.isoformat()]
    if not adjustments["last_settled_fit_kst"] < cutoff.isoformat():
        raise ValueError("The earlier break-even estimate must also be frozen before 2025")
    payoff = {"probability": vintage, "sizes": sizes,
              "multipliers": {key: value["factor"] for key, value in adjustments["ratios"].items()}}
    economic_weights, monthly_evidence = choose_profitable_weights(with_payoff(prior, payoff))
    stored = STUDY.CALIBRATION.history.intervals(pd.DataFrame(economics["dated_forecasts"]))
    fresh, _ = MODEL.btc.attach(study.original_features(tape, base))
    fresh = bitcoin_heads(fresh, frozen["probability"])
    fresh = fresh.merge(stored[[*study.KEYS, "break_even", "btc_probability", "net_pct"]], on=study.KEYS, validate="one_to_one",
                        suffixes=("_raw", ""))
    original = tape.set_index(study.KEYS)
    keys = pd.MultiIndex.from_frame(fresh[study.KEYS])
    fresh = fresh.assign(long_net=original.long_net_pct.reindex(keys).to_numpy(),
                         short_net=original.short_net_pct.reindex(keys).to_numpy())
    adjusted = fresh.btc_long.where(fresh.verdict.eq("LONG"), fresh.btc_short)
    if fresh.break_even.isna().any() or not np.allclose(adjusted, fresh.btc_probability, rtol=0., atol=1e-10):
        raise ValueError("The frozen top-side Bitcoin and break-even forecasts must reproduce")
    reserved = STUDY.CALIBRATION.history.intervals(pd.DataFrame(source["reserved_clocks"]))[["timestamp", "complete_at"]]
    park = archive.loc[archive.signal_at.ge(boundary) & archive.origin.eq(MODEL.ORIGIN.LIQUID)]
    disjoint = with_payoff(TOP.balanced.without_overlap(park, reserved), frozen)
    scopes = {"top_sides": fresh, "outside_recorded_windows": fresh.loc[fresh.cohort.eq("outside_recorded_windows")],
              "disjoint_archive": disjoint}
    results = {}
    for name, rows in scopes.items():
        weights = rows.market_regime.map({regime: item["btc_share"] for regime, item in regimes.items()})
        results[name] = {rule: assess(rows, weight) for rule, weight in (
            ("original", 0.), ("btc_only", 1.), ("equal", .5), ("prior_global", global_weight), ("prior_by_regime", weights))}
        certified = rows.loc[rows.market_regime.isin(economic_weights)]
        results[name]["prior_profitable_regimes"] = assess(certified, certified.market_regime.map(economic_weights))
    write_json(OUT, {**costs, "observed_at_kst": kst_now().isoformat(), "revision": source["revision"],
                     "candidate_book_sha256": sha256(base_bytes).hexdigest(), "payoff_replay_sha256": sha256(ev_bytes).hexdigest(),
                     "sources": refs, "prior_positions": len(prior), "last_training_exit_kst": prior.complete_at.max().isoformat(),
                     "btc_share_global": global_weight, "btc_share_by_regime": regimes, "results": results,
                     "prior_profitable_regime_weights": economic_weights, "prior_realized_selection_evidence": monthly_evidence,
                     "protocol": ("Blend original and Bitcoin probabilities of a long win, short win or neither. Fix weights using "
                                  "the 2025 exact receipts and the Bitcoin model frozen before 2025. Fit one BTC share per market "
                                  "regime with shrinkage to the pooled Brier optimum. Retain the fixed prior directions, execution "
                                  "costs, four-hour returns and prospective positive break-even gate. Compare the remaining count "
                                  "to the highest original scores in the same calendar month, market regime and side. Separately "
                                  "test a 2025-funded weight grid requiring stable 55% wins, positive net and supported score ordering.")})
    print("BTC share global/per state", global_weight, regimes, flush=True)


if __name__ == "__main__":
    run()
