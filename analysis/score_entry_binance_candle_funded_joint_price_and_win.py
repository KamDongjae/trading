"""Estimate one distribution for actual four-hour price movement and funded outcomes."""

from hashlib import sha256
from io import BytesIO
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_raw_price_direction as raw
from score_entry_binance_candle_forward import save_once
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


OUT = raw.OUT.with_stem("score_entry_binance_candle_funded_joint_price_and_win")
MODEL_PATH = OUT.parent / ".cache/binance_joint_price_and_win_pre2026.joblib"
CONTROL = "price_only"
VARIANTS = ("joint_price_and_win", "joint_price_and_win_by_regime")
CUTS = raw.lag.CUTS


def learn_label(rows):
    signs = rows.price_sign.to_numpy()
    outcomes = rows[list(raw.CAL.PAYOFFS)].to_numpy(dtype=float)
    if not np.isin(signs, (-1, 0, 1)).all() or not np.isfinite(outcomes).all() or (outcomes > 0.).all(axis=1).any():
        raise ValueError("Joint targets require one exact price sign and mutually exclusive paid outcomes")
    paid = np.select([outcomes[:, 0] > 0., outcomes[:, 1] > 0.], [1, 2], default=0)
    return 3 * (signs.astype(int) + 1) + paid


def design(rows, regime):
    returns = raw.price_features(rows, False)
    state_count = len(raw.SCORE.STATES)
    scaled_price = returns[:, state_count:]
    volatility = np.log1p(rows[list(raw.COST_INPUTS)].to_numpy(dtype=float) / list(raw.COST_INPUTS.values()))
    main = np.column_stack([returns, volatility, np.abs(scaled_price[:, :3])])
    if not regime:
        return main
    states = returns[:, :state_count]
    interacting = np.column_stack([scaled_price, volatility])
    effects = (states[:, :, None] * interacting[:, None, :]).reshape(len(rows), state_count * interacting.shape[1])
    return np.column_stack([main, .5 * effects])


def fit(earlier, *, variants=VARIANTS):
    label = learn_label(earlier)
    support = earlier.price_sign.value_counts()
    if min(support.get(-1, 0), support.get(1, 0)) < MIN_CALIBRATION:
        raise ValueError("A joint head needs enough earlier up and down moves")
    weights = weighted_windows(earlier)
    return {name: LogisticRegression(C=.10, max_iter=500).fit(design(earlier, name == VARIANTS[1]), label, sample_weight=weights)
            for name in variants}


def forecast(fitted, offered, name):
    model = fitted[name]
    raw_probabilities = model.predict_proba(design(offered, name == VARIANTS[1]))
    allocated = np.zeros((len(offered), 9))
    allocated[:, model.classes_] = raw_probabilities
    joint = allocated.reshape(len(offered), 3, 3)
    price_down, price_flat, price_up = joint.sum(axis=2).T
    _, funded_long, funded_short = joint.sum(axis=1).T
    if (not np.isfinite(joint).all() or (joint < 0.).any() or not np.allclose(joint.sum(axis=(1, 2)), 1., rtol=0., atol=1.e-10)):
        raise ValueError("Both reported probabilities must be marginals of the same outcome distribution")
    long = price_up >= price_down
    verdict = np.where(long, "LONG", "SHORT")
    scored = offered.assign(verdict=verdict, probability=np.where(long, funded_long, funded_short),
        price_up_probability=price_up, price_down_probability=price_down, price_flat_probability=price_flat,
        raw_direction_confidence=np.maximum(price_up, price_down), calibrated_long=funded_long, calibrated_short=funded_short,
        funded_gate_agrees=long == (funded_long >= funded_short))
    if set(("long_net_pct", "short_net_pct", "long_leader", "short_leader")) <= set(scored):
        scored = scored.assign(net_pct=scored.long_net_pct.where(long, scored.short_net_pct),
                               native=scored.long_leader.where(long, scored.short_leader))
    return scored


def predict(earlier, offered, *, fitted=None):
    priced = raw.fit(earlier, methods=(CONTROL,))
    current = raw.forecast(priced, offered, CONTROL)
    result = {"fixed": raw.FOUR.top(raw.CAL.actions(offered), ["probability"]),
              CONTROL: current.assign(net_pct=current.long_net_pct.where(current.verdict.eq("LONG"), current.short_net_pct))}
    if fitted is None:
        fitted = fit(earlier)
    return {**result, **{name: forecast(fitted, offered, name) for name in VARIANTS}}


def side_statistics(ranked, cut):
    result = {}
    for side in ("LONG", "SHORT"):
        group = ranked.loc[ranked.verdict.eq(side)]
        sample = group.loc[group.probability.ge(cut)]
        result[side] = {"proposed": len(group), "highest_selected_side_score": float(group.probability.max()) if len(group) else None,
                        "funded": raw.FOUR.metric(sample), "price_direction": raw.measure_direction(sample)}
    return result


def measure(panel, name, cut):
    ranked = panel[name]
    entered = ranked.loc[ranked.probability.ge(cut)]
    old = panel[CONTROL]
    proof = raw.compare(panel, name, cut)
    matched = raw.FOUR.compare(old, entered, ranked)
    baseline = raw.FOUR.CHOICE.raw_baseline(old, entered)
    loss_delta = (baseline.net_pct.le(0.).groupby(baseline.block_start).sum()
                  - entered.net_pct.le(0.).groupby(entered.block_start).sum())
    loss_omissions = {month.isoformat(): int(loss_delta.drop(month).sum()) for month in loss_delta.index}
    trimmed = raw.FOUR.metric(entered.drop(entered.net_pct.idxmax())) if len(entered) else proof["paid"]
    return {"funded": proof["paid"], "funded_without_best_trade": trimmed, "side_admissions": side_statistics(ranked, cut),
            "price_direction": proof["raw_direction_on_all_nominated"],
            "same_count_pooled_net_delta_pct_points": matched["net_delta_at_same_count_pct"],
            "same_count_pooled_losses_avoided": matched["losses_avoided_at_same_count"],
            "same_count_pooled_net_delta_omit_each_month": matched["net_delta_by_month_omission"],
            "same_count_pooled_losses_avoided_omit_each_month": loss_omissions,
            "passes": bool(proof["passes_direction_and_funded_target"] and matched["passes_with_same_count_improvement"]
                           and len(loss_omissions) >= 3 and min(loss_omissions.values()) > 0
                           and trimmed["meets_55_and_positive_net_in_this_sample"])}


def evaluate(panel):
    return {state: {f"{name}/{cut:.3f}": measure(raw.lag.scope(panel, state), name, cut)
                    for name in (CONTROL, *VARIANTS) for cut in CUTS} for state in ("all", *raw.SCORE.STATES)}


def run():
    source, hashes, _, earlier, held = raw.lag.admission.archive.priced_books()
    existing = raw.OUT.read_bytes()
    registered = json.loads(existing)
    windows = held.drop_duplicates("signal_at").sort_values("timestamp")
    if windows.timestamp.shift(-1).lt(windows.complete_at).any():
        raise ValueError("Portfolio evidence needs the original disjoint four-hour clocks")
    mark = raw.SCORE.REPLAY.BEFORE_2026
    nominations, walked, folds = raw.train_walk(earlier, predictor=predict)
    settled = nominations.loc[(nominations.complete_at + raw.AUDIT.SETTLEMENT_LAG).lt(mark)]
    if raw.SCORE.fit_receipt(settled, mark) != registered["prior_fit"]:
        raise ValueError("The challenger must preserve the original earlier clock sample")
    final_fit = fit(settled)
    model_file = BytesIO()
    joblib.dump(final_fit, model_file, compress=3)
    model_bytes = model_file.getvalue()
    model_hash = sha256(model_bytes).hexdigest()
    save_once(MODEL_PATH, {"fit": registered["prior_fit"], "model_sha256": model_hash, "model_bytes": model_bytes})
    if joblib.load(MODEL_PATH)["model_sha256"] != model_hash:
        raise ValueError("The archived challenger must remain the earlier-only fitted distribution")
    origin = earlier.loc[(earlier.complete_at + raw.AUDIT.SETTLEMENT_LAG).lt(mark)]
    prior, rules = evaluate(walked), {}
    for state, options in prior.items():
        eligible = [key for key, item in options.items() if item["passes"]]
        if eligible:
            rules[state] = max(eligible, key=lambda key: (min(options[key]["same_count_pooled_net_delta_omit_each_month"].values()),
                                                        options[key]["funded"]["n"]))
    print("Rules qualifying on earlier clocks", rules, flush=True)
    results = {}
    for calendar, offers in held.groupby("calendar"):
        current = raw.price_targets(raw.lag.nominate(raw.lag.admission.snapshot(origin, offers)))
        group = results[calendar] = evaluate(predict(settled, current, fitted=final_fit))
        for state, options in group.items():
            control = options[f"{CONTROL}/{TARGET:.3f}"]["funded"]
            expected = registered["by_calendar"][calendar][state][CONTROL]["paid"]
            if any(not np.isclose(control[key], expected[key], atol=1.e-10, rtol=0.) for key in ("n", "wins", "sum_net_pct")):
                raise ValueError("The existing price model must reproduce its published funded portfolio")
        print(calendar, {name: {side: (item["funded"]["wins"], item["funded"]["n"], item["funded"]["sum_net_pct"])
                                for side, item in tests["side_admissions"].items()}
                         for name, tests in group["all"].items() if name.endswith("/0.550")}, flush=True)
    accepted = [state for state, key in rules.items() if all(by_state[state][key]["passes"] for by_state in results.values())]
    compact = {calendar: {state: {key: {**{name: item["funded"][name] for name in ("n", "wins", "win_pct", "sum_net_pct")},
                                        "n_by_side": {side: part["funded"]["n"] for side, part in item["side_admissions"].items()},
                                        "passes": item["passes"]}
                                  for key, item in options.items() if key.endswith("/0.550") or key == rules.get(state)}
                           for state, options in group.items()} for calendar, group in results.items()}
    write_json(OUT, {"status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        **{key: source[key] for key in ("revision", "expanded_revision", *raw.lag.RETURNS.PRIOR.paper.COSTS)},
        "score_floor": TARGET, "sources": {**hashes, "price_only_report_sha256": sha256(existing).hexdigest()},
        "scope": "Same nominated contracts and exact costs in the two original 2026 calendars. Only earlier price and funded labels fit "
                 "the nine outcomes. Natural clock weights preserve class rates. Forecasts choose the greater price-direction marginal.",
        "fit": registered["prior_fit"], "model_sha256": model_hash, "folds": folds, "rules_from_2025": rules, "prior_tests": prior,
        "by_calendar": results, "policy_admissions_by_calendar": compact, "passes_both_calendars_by_regime": accepted})
    print("Rules passing both original calendars", accepted, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
