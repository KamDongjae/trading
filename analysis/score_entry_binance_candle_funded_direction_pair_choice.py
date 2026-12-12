"""Learn whether either funded directional leader should enter on a shared four-hour clock."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_directional_rescore as rescore
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


PRIOR, SCORE, STUDY = rescore.prior, rescore.SCORE, rescore.STUDY
OUT = PRIOR.OUT.with_stem("score_entry_binance_candle_funded_direction_pair_choice")
MODELS = ("joint_linear", "joint_tree")
CUTS = (.55, .575, .60)
CLOCK = [*PRIOR.TOP.CLOCK, "calendar", "scope", "cohort"]
PAYOFFS = ("long_net_pct", "short_net_pct")
GROUPS = ("calendar", "block_start", "market_regime")
SIDE_FIELDS = [name for name in rescore.FIELDS if not name.startswith("regime_") and name not in ("btc_r4", "btc_r24")]
INPUTS = [*(f"{side}_{field}" for side in ("long", "short") for field in SIDE_FIELDS),
          "btc_r4", "btc_r24", "score_gap", "same_contract", *(f"regime_{state}" for state in SCORE.STATES)]


def pair(book):
    fields = ["contract", "ticker", "probability", "net_pct", *rescore.FIELDS]
    parts = {side.lower(): book.loc[book.verdict.eq(side), [*CLOCK, *fields]].set_index(CLOCK).sort_index() for side in PRIOR.SIDES}
    long, short = parts["long"], parts["short"]
    if (not long.index.is_unique or not long.index.equals(short.index) or not np.allclose(long[["btc_r4", "btc_r24"]], short[["btc_r4", "btc_r24"]])):
        raise ValueError("Each paired observation must share its dated market context")
    common = ["btc_r4", "btc_r24", *(f"regime_{state}" for state in SCORE.STATES)]
    joined = long[common].join(long.drop(columns=common).add_prefix("long_")).join(short.drop(columns=common).add_prefix("short_")).reset_index()
    if not joined.signal_at.is_unique or joined.timestamp.shift(-1).lt(joined.complete_at).any():
        raise ValueError("A live policy can select only one position per non-overlapping four-hour clock")
    return joined.assign(score_gap=joined.long_probability - joined.short_probability,
                         same_contract=joined.long_contract.eq(joined.short_contract).astype(float))


def fit(earlier, *, inputs=INPUTS, recency_weight=None):
    wins = earlier.long_net_pct.gt(0).astype(int) + 2 * earlier.short_net_pct.gt(0).astype(int)
    weight = weighted_windows(earlier)
    if recency_weight is not None:
        weight = weight * recency_weight
    raw = earlier[inputs].replace([np.inf, -np.inf], np.nan)
    lower, upper = raw.quantile(.01), raw.quantile(.99)
    median = raw.median().fillna(0.)
    train_x = raw.clip(lower, upper, axis=1).fillna(median)
    with threadpool_limits(limits=1):
        scale = StandardScaler().fit(train_x, sample_weight=weight)
        past = scale.transform(train_x)
        linear = LogisticRegression(C=.08, max_iter=400).fit(past, wins, sample_weight=weight)
        tree = HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=8, min_samples_leaf=36, l2_regularization=8.,
                                              early_stopping=False, random_state=24).fit(past, wins, sample_weight=weight)
        value = Ridge(alpha=40.).fit(past, earlier[list(PAYOFFS)].clip(-rescore.PAYOFF_CAP, rescore.PAYOFF_CAP), sample_weight=weight)
    return {"inputs": list(inputs), "lower": lower, "upper": upper, "median": median, "scale": scale,
            "linear": linear, "tree": tree, "value": value}


def forecast(model, offered):
    test_x = (offered[model["inputs"]].replace([np.inf, -np.inf], np.nan)
              .clip(model["lower"], model["upper"], axis=1).fillna(model["median"]))
    with threadpool_limits(limits=1):
        held = model["scale"].transform(test_x)
        expected = model["value"].predict(held)
        result = offered.assign(long_expected_net=expected[:, 0], short_expected_net=expected[:, 1])
        for name, estimator in zip(MODELS, (model["linear"], model["tree"]), strict=True):
            probabilities = estimator.predict_proba(held)
            if (not np.array_equal(estimator.classes_, [0, 1, 2, 3]) or not np.isfinite(probabilities).all()
                    or not np.allclose(probabilities.sum(axis=1), 1., atol=1e-10, rtol=0.)):
                raise ValueError("Use a probability for each jointly possible outcome")
            result[f"{name}_both"] = probabilities[:, 3]
            result[f"{name}_long"] = probabilities[:, 1] + probabilities[:, 3]
            result[f"{name}_short"] = probabilities[:, 2] + probabilities[:, 3]
    return result


def train(earlier, offered, *, inputs=INPUTS):
    return forecast(fit(earlier, inputs=inputs), offered)


def choose(rows, model, cut, payoff_gate):
    columns = ("long_probability", "short_probability") if model == "raw" else (f"{model}_long", f"{model}_short")
    long_score, short_score = (rows[column] for column in columns)
    long, short = long_score.ge(cut), short_score.ge(cut)
    if payoff_gate:
        long &= rows.long_expected_net.gt(0.)
        short &= rows.short_expected_net.gt(0.)
    pick = long | short
    take_long = (long & (~short | long_score.ge(short_score))) | (~pick & long_score.ge(short_score))
    return rows.assign(verdict=np.where(take_long, "LONG", "SHORT"), probability=long_score.where(take_long, short_score),
                       net_pct=rows.long_net_pct.where(take_long, rows.short_net_pct),
                       contract=rows.long_contract.where(take_long, rows.short_contract),
                       ticker=rows.long_ticker.where(take_long, rows.short_ticker), admitted=pick)


def raw_baseline(rows, selected):
    quota = selected.groupby(list(GROUPS)).size().rename("quota")
    ranked = rows.sort_values(["probability", "signal_at"], ascending=[False, True]).join(quota, on=list(GROUPS))
    match = ranked.loc[ranked.groupby(list(GROUPS)).cumcount().lt(ranked.quota)]
    if len(match) != len(selected):
        raise ValueError("The raw control must fill the same number of positions by month and market regime")
    return match


def measure(rows, scored):
    base = choose(rows, "raw", 0., False)
    admitted = scored.loc[scored.admitted].copy()
    control = raw_baseline(base, admitted)
    a, b = (STUDY.AUDIT.quality(item)["verified"] for item in (admitted, control))
    counterpart = base.set_index("signal_at").reindex(admitted.signal_at)
    same_clock_delta = admitted.net_pct.to_numpy() - counterpart.net_pct.to_numpy()
    monthly = {stamp.isoformat(): float(admitted.loc[admitted.block_start.ne(stamp), "net_pct"].sum()
                                       - control.loc[control.block_start.ne(stamp), "net_pct"].sum())
               for stamp in sorted(admitted.block_start.unique())}
    rank = SCORE.REPLAY.concordance(scored, ("market_regime", "verdict"))
    matched_gain = a["sum_net_pct"] - b["sum_net_pct"]
    passed = bool(STUDY.frontier.robust_at_cost(admitted) and rank["ordering_supported"])
    return {"clocks": len(rows), "paid": a, "score_order": rank, "same_count_raw": b, "net_delta_at_same_count_pct": matched_gain,
            "net_delta_at_same_clocks_pct": float(same_clock_delta.sum()), "losses_avoided": b["losses"] - a["losses"],
            "net_delta_by_month_omission": monthly, "passes_55_net_and_score": passed,
            "passes_with_same_count_improvement": bool(passed and matched_gain > 0. and all(delta > 0. for delta in monthly.values()))}


def learn(earlier, *, inputs=INPUTS):
    prior_pred = []
    for month, offered in earlier.groupby("block_start", sort=True):
        if month.month < 5:
            continue
        known = earlier.loc[(earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(month)]
        SCORE.fit_receipt(known, month)
        prior_pred.append(train(known, offered, inputs=inputs))
    walk = pd.concat(prior_pred).sort_values("signal_at")
    rules, diagnostics = {}, {}
    for state in SCORE.STATES:
        sample = walk.loc[walk.market_regime.eq(state)]
        passing, counts = [], []
        for method in MODELS:
            for cut in CUTS:
                scored = choose(sample, method, cut, True)
                admitted = scored.loc[scored.admitted]
                counts.append(len(admitted))
                if not STUDY.frontier.robust_at_cost(admitted):
                    continue
                result = measure(sample, scored)
                if result["passes_with_same_count_improvement"]:
                    passing.append((min(result["net_delta_by_month_omission"].values()), len(admitted), -cut, method, result))
        if passing:
            _, _, neg_cut, method, evidence = max(passing, key=lambda item: item[:-1])
            rules[state] = {"method": method, "cut": -neg_cut, "prior_out_of_time": evidence}
        diagnostics[state] = {"clocks": len(sample), "months": int(sample.block_start.nunique()), "maximum_positions": max(counts),
                              "qualified_combinations": len(passing)}
    return rules, diagnostics


def test(forecast, rules):
    results = {}
    for state in SCORE.STATES:
        sample = forecast.loc[forecast.market_regime.eq(state)]
        comparisons = {"raw_55": measure(sample, choose(sample, "raw", TARGET, False))}
        for name in MODELS:
            for gated in (False, True):
                method = f"{name}_and_payoff" if gated else name
                comparisons[method] = measure(sample, choose(sample, name, TARGET, gated))
        if state in rules:
            rule = rules[state]
            comparisons["earlier_rule"] = measure(sample, choose(sample, rule["method"], rule["cut"], True))
        results[state] = comparisons
    aggregate = {"raw_55": measure(forecast, choose(forecast, "raw", TARGET, False))}
    for name in MODELS:
        aggregate[name] = measure(forecast, choose(forecast, name, TARGET, False))
        aggregate[f"{name}_and_payoff"] = measure(forecast, choose(forecast, name, TARGET, True))
    return {"all": aggregate, "by_regime": results}


def run():
    raw = PRIOR.OUT.read_bytes()
    source = json.loads(raw)
    pairs = pair(rescore.inputs(rescore.sealed_prices(source)))
    earlier = pairs.loc[pairs.calendar.eq("prior_2025")]
    held = pairs.loc[~pairs.calendar.eq("prior_2025")]
    fit = SCORE.fit_receipt(earlier, SCORE.REPLAY.BEFORE_2026)
    if held.signal_at.lt(SCORE.REPLAY.BEFORE_2026).any() or set(held.calendar) != set(PRIOR.CALENDARS[1:]):
        raise ValueError("The two held-out calendars must follow the 2025 training cutoff")
    rules, diagnostics = learn(earlier)
    print("Paired 2025 training clocks", len(earlier), "qualified regimes", list(rules), flush=True)
    forecast = train(earlier, held)
    results = {calendar: test(sample, rules) for calendar, sample in forecast.groupby("calendar")}
    passed = [state for state in rules if all(rows["by_regime"][state]["earlier_rule"]["passes_with_same_count_improvement"]
                                              for rows in results.values())]
    fields = [*CLOCK, "long_contract", "short_contract", "long_probability", "short_probability", *PAYOFFS,
              "long_expected_net", "short_expected_net", *(f"{name}_{key}" for name in MODELS for key in ("long", "short", "both"))]
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "directional_source_sha256": sha256(raw).hexdigest(),
                     "seal_sha256": source["seal_sha256"], "inputs": INPUTS, "fit": fit, "earlier_regime_evidence": diagnostics,
                     "rules_from_2025": rules, "heldout_results": results, "passes_both_calendars_by_regime": passed,
                     "predictions": STUDY.settlement.records(forecast, fields), "protocol": (
                         "Use the paid long and short leaders on each dated four-hour clock. Predict four joint outcomes on 2025 pairs "
                         "and estimate each side's marginal chance of positive net, counting simultaneous wins from distinct contracts. "
                         "Use 2025 monthly out-of-time results to choose a 55-point-or-higher floor by state, subject to positive estimated "
                         "capped net and improvement after dropping any month. Compare frozen choices with the raw best side at the "
                         "same count and at the same clocks on both established 2026 calendars. Cap exposure at one position per clock.")})
    print("Paired rules passing both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
