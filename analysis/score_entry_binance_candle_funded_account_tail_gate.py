"""Test a prior-only account-concentration risk overlay on original four-hour admissions."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_top_trader_concentration as concentration
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, score_win_order
from simulation_review import write_json


REPLAY = concentration.replay
STUDY = REPLAY.archive.STUDY
LIQUIDITY = REPLAY.archive.liquidity
OUT = concentration.OUT.with_stem("score_entry_binance_candle_funded_account_tail_gate")
TAIL = abs(LIQUIDITY.LOSS)
BUCKETS = ("severe_loss", "ordinary_loss", "ordinary_win", "large_win")
MODELS = ("context_only", "positions_only", "positions_and_accounts")
CEILINGS = (.10, .20, .30)
RETENTION = (.50, .75)
KEYS = ["signal_at", "contract", "scope"]
FEATURES = ["position_size", "position_change", "account_gap", "account_gap_change", "open_interest_change"]


def outcomes(rows):
    net = rows.net_pct
    return pd.Series(np.select([net.le(-TAIL), net.le(0.), net.ge(TAIL)], [BUCKETS[0], BUCKETS[1], BUCKETS[3]],
                               default=BUCKETS[2]), index=rows.index)


def design(rows, method):
    side = np.where(rows.verdict.eq("LONG"), 1., -1.)
    states = np.column_stack([rows.market_regime.eq(state) for state in REPLAY.STATES])
    common = np.column_stack([rows.probability, side, states, states * side[:, None]])
    if method == "context_only":
        return common
    position = np.column_stack([common, side * rows.position_size.clip(-2., 2.), side * rows.position_change.clip(-2., 2.),
                                (10. * rows.open_interest_change).clip(-2., 2.)])
    if method == "positions_only":
        return position
    gap = side * rows.account_gap.clip(-2., 2.).to_numpy()
    return np.column_stack([position, gap, side * rows.account_gap_change.clip(-2., 2.), states * gap[:, None]])


def conditional_fit(inputs, labels):
    if labels.nunique() < 2:
        return float((labels.sum() + .5) / (len(labels) + 1.))
    return LogisticRegression(C=.15, max_iter=300).fit(inputs, labels)


def conditional_predict(model, inputs):
    if isinstance(model, float):
        return np.full(len(inputs), model)
    return model.predict_proba(inputs)[:, 1]


def fit(past, method):
    if len(past) < MIN_CALIBRATION or not past.net_pct.notna().all():
        raise ValueError("The account-tail gate needs completed earlier funded observations")
    labels = outcomes(past)
    matrix = design(past, method)
    wins = past.net_pct.gt(0.)
    severe = conditional_fit(matrix[~wins], labels.loc[~wins].eq("severe_loss"))
    large = conditional_fit(matrix[wins], labels.loc[wins].eq("large_win"))
    pooled = past.groupby(labels).net_pct.mean().reindex(BUCKETS)
    if pooled.isna().any():
        raise ValueError("The pooled gain/loss estimates need earlier examples of all four payoff buckets")
    local = past.assign(bucket=labels).groupby(["market_regime", "verdict", "bucket"]).net_pct.agg(["sum", "count"])
    basis = local.index.get_level_values("bucket").map(pooled).to_numpy()
    amounts = ((local["sum"] + MIN_CALIBRATION * basis) / (local["count"] + MIN_CALIBRATION)).unstack("bucket")
    return (severe, large, pooled, amounts)


def predict(rows, params, method):
    severe, large, pooled, local = params
    matrix = design(rows, method)
    win = rows.probability.to_numpy()
    tail = (1. - win) * conditional_predict(severe, matrix)
    large_win = win * conditional_predict(large, matrix)
    weights = np.column_stack([tail, 1. - win - tail, win - large_win, large_win])
    context = pd.MultiIndex.from_frame(rows[["market_regime", "verdict"]])
    payoffs = local.reindex(context, columns=list(BUCKETS)).fillna(pooled).to_numpy()
    expected = (weights * payoffs).sum(axis=1)
    return rows.assign(severe_loss_probability=tail, lower_tail_risk=-tail, expected_net=expected)


def known_receipts(offers, report, lag):
    receipts = pd.DataFrame(report["results"][str(lag)]["observation_receipts"])
    receipts["signal_at"] = pd.to_datetime(receipts.signal_at, format="ISO8601")
    latest = pd.to_datetime(receipts.latest_quote_utc, format="ISO8601") + pd.Timedelta(hours=9)
    first = pd.to_datetime(receipts.initial_quote_utc, format="ISO8601") + pd.Timedelta(hours=9)
    if not ((receipts.signal_at - latest).eq(pd.Timedelta(minutes=lag + 5)) & (latest - first).eq(pd.Timedelta(hours=4))).all():
        raise ValueError("All archived position readings must end at their registered pre-entry time")
    joined = offers.merge(receipts[KEYS + FEATURES], on=KEYS, validate="one_to_one")
    if len(joined) != len(receipts) or not np.isfinite(joined[FEATURES]).all(axis=None):
        raise ValueError("Every archived account reading must match its original contract and exact settlement")
    return joined


def forecasts(history, offered):
    with threadpool_limits(limits=1):
        return {method: predict(offered, fit(history, method), method) for method in MODELS}


def select(rows, positive_expectation, ceiling):
    accepted = rows.expected_net.gt(0.) if positive_expectation else pd.Series(True, index=rows.index)
    return rows.loc[accepted & rows.severe_loss_probability.le(ceiling)]


def comparison(pool, picked):
    base = LIQUIDITY.original_at_selected_counts(pool, picked)
    return measure(picked, base)


def measure(picked, base):
    proof = REPLAY.archive.measure(picked, base)
    proof["passes_55_and_profit_with_fewer_severe_losses"] = (proof["passes_55_profit_and_omissions"]
                                                              and proof["severe_losses_avoided"] > 0)
    return proof


def choose(calibration):
    chosen = {}
    for (state, side), pool in calibration["context_only"].groupby(["market_regime", "verdict"]):
        qualified = []
        tested = 0
        for method, scored in calibration.items():
            rated = scored.loc[pool.index]
            for positive in (False, True):
                for ceiling in CEILINGS:
                    picked = select(rated, positive, ceiling)
                    tested += 1
                    if len(picked) < MIN_CALIBRATION:
                        continue
                    proof = comparison(rated, picked)
                    if proof["passes_55_and_profit_with_fewer_severe_losses"]:
                        worst_month = min(month["net_delta_pct"] for month in proof["omit_each_month"].values())
                        qualified.append((worst_month, len(picked), method, positive, ceiling, proof))
        best = max(qualified, key=lambda item: item[:5], default=None)
        chosen[f"{state}/{side}"] = {"earlier_positions": len(pool), "tested_rules": tested,
                                     "rule": ({"method": best[2], "require_positive_expectation": best[3],
                                               "maximum_severe_loss_probability": best[4], "earlier_matched_proof": best[5]}
                                              if best else None)}
    return chosen


def risk_caps(calibration):
    caps = {}
    for method, rows in calibration.items():
        groups = rows.groupby(["market_regime", "verdict"]).severe_loss_probability
        counts = groups.size()
        weight = counts / (counts + MIN_CALIBRATION)
        caps[method] = {}
        for fraction in RETENTION:
            pooled = float(rows.severe_loss_probability.quantile(fraction))
            local = groups.quantile(fraction) * weight + pooled * (1. - weight)
            caps[method][str(fraction)] = {"pooled": pooled, "by_regime_side": {
                f"{state}/{side}": value for (state, side), value in local.items()}}
    return caps


def use_risk_cap(rows, cap):
    context = rows.market_regime + "/" + rows.verdict
    limit = context.map(cap["by_regime_side"]).fillna(cap["pooled"])
    return rows.loc[rows.severe_loss_probability.le(limit)]


def ordering(rows):
    severe = rows.net_pct.le(-TAIL)
    tails = rows.assign(net_pct=np.where(severe, 1., -1.))
    return {"number_of_severe_losses": int(severe.sum()),
            "severe_loss_brier": float((rows.severe_loss_probability - severe).pow(2).mean()) if len(rows) else None,
            "severe_loss_order": score_win_order(tails, "severe_loss_probability", LIQUIDITY.GROUPS),
            "original_win_order": score_win_order(rows, "probability", LIQUIDITY.GROUPS),
            "expectancy_win_order": score_win_order(rows, "expected_net", LIQUIDITY.GROUPS)}


def account_effect(positions, accounts):
    tests = {}
    for fraction in RETENTION:
        tests[str(fraction)] = {score: measure(LIQUIDITY.matched_rank(accounts, score, fraction),
                                               LIQUIDITY.matched_rank(positions, score, fraction))
                                for score in ("lower_tail_risk", "expected_net")}
    selected = accounts.loc[accounts.expected_net.gt(0.)]
    baseline = LIQUIDITY.original_at_selected_counts(positions.assign(probability=positions.expected_net), selected)
    return {"retrospective_rank_quotas": tests, "fixed_positive_expectation": measure(selected, baseline)}


def holdout(pool, forecasts_by_model, policies, caps):
    methods = {}
    for method, rated in forecasts_by_model.items():
        quotas = {str(fraction): {score: comparison(rated, LIQUIDITY.matched_rank(rated, score, fraction))
                                  for score in ("lower_tail_risk", "expected_net")} for fraction in RETENTION}
        forward_caps = {fraction: comparison(rated, use_risk_cap(rated, cap)) for fraction, cap in caps[method].items()}
        methods[method] = {"score_alignment": ordering(rated), "retrospective_rank_quotas": quotas,
                           "prior_quantile_caps": forward_caps,
                           "fixed_positive_expectation": comparison(rated, rated.loc[rated.expected_net.gt(0.)])}
    adopted, by_context = [], {}
    for (state, side), rows in pool.groupby(["market_regime", "verdict"]):
        key = f"{state}/{side}"
        rule = policies.get(key, {}).get("rule")
        selected = (select(forecasts_by_model[rule["method"]].loc[rows.index], rule["require_positive_expectation"],
                           rule["maximum_severe_loss_probability"]) if rule else rows.iloc[:0])
        adopted.append(selected)
        by_context[key] = {"at_original_55": STUDY.AUDIT.quality(rows), "earlier_chosen_rule": comparison(rows, selected)}
    selected = pd.concat(adopted) if adopted else pool.iloc[:0]
    return {"at_original_55": STUDY.AUDIT.quality(pool), "earlier_only_rule": comparison(pool, selected),
            "by_regime_side": by_context, "fixed_models": methods,
            "account_effect_vs_positions_only": account_effect(forecasts_by_model["positions_only"],
                                                               forecasts_by_model["positions_and_accounts"])}


def evaluate(rows):
    prior = rows.loc[rows.scope.eq("prior")]
    fit_before_2025 = prior.loc[(prior.complete_at + REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(REPLAY.BEFORE_2025)]
    calibration = prior.loc[prior.signal_at.ge(REPLAY.BEFORE_2025) & prior.probability.ge(TARGET)]
    if calibration.empty:
        raise ValueError("No earlier 55-point candidates are available for choosing a forward risk cap")
    earlier = forecasts(fit_before_2025, calibration)
    policies, caps = choose(earlier), risk_caps(earlier)
    if not (prior.complete_at + REPLAY.joint.AUDIT.SETTLEMENT_LAG).lt(REPLAY.BEFORE_2026).all():
        raise ValueError("The held-out year must not contribute to the account-loss fit")
    held = rows.loc[~rows.scope.eq("prior") & rows.probability.ge(TARGET)]
    scored = forecasts(prior, held)
    results = {scope: holdout(pool, {method: frame.loc[pool.index] for method, frame in scored.items()}, policies, caps)
               for scope, pool in held.groupby("scope")}
    if set(results) != {"disjoint_archive", "top_sides"}:
        raise ValueError("Both immutable held-out calendars need verified original 55-point candidates")
    return {"prior_fit_positions": {"before_2025": len(fit_before_2025), "before_2026": len(prior)},
            "prior_last_exit_kst": {"before_2025": fit_before_2025.complete_at.max().isoformat(),
                                    "before_2026": prior.complete_at.max().isoformat()},
            "calibration_2025_at_55": len(calibration), "prior_rules": policies, "prior_risk_caps": caps, "holdouts": results}


def run():
    offers, settings, sources = concentration.candidates()
    blob = concentration.OUT.read_bytes()
    source = json.loads(blob)
    if source["sources"] != sources or any(source[key] != settings[key] for key in settings):
        raise ValueError("The archived positioning receipts must match the frozen original forecasts and settlement prices")
    results = {lag: evaluate(known_receipts(offers, source, int(lag))) for lag in source["results"]}
    passes = all(scope["earlier_only_rule"]["passes_55_and_profit_with_fewer_severe_losses"]
                 for lag in results.values() for scope in lag["holdouts"].values())
    prospective = [f"{method}/{fraction}" for method in MODELS for fraction in map(str, RETENTION) if
                   all(scope["fixed_models"][method]["prior_quantile_caps"][fraction]["passes_55_and_profit_with_fewer_severe_losses"]
                       for lag in results.values() for scope in lag["holdouts"].values())]
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "sources": sources,
                     "positioning_report_sha256": sha256(blob).hexdigest(), "tail_threshold_pct": -TAIL,
                     "results": results, "passes_all_cohorts_and_lags": passes, "passing_prior_quantile_caps": prospective,
                     "protocol": "Keep the original contract, trade side, 55-point admission score, costs and exact funded payoff. Fit severe-loss "
                                 "and large-win likelihoods conditional on losing or winning, respectively. Combine them with the original win "
                                 "probability and shrunk earlier payout estimates. Learn any rule on 2025 predictions trained before 2025. Refit with "
                                 "pre-2026 settlements and verify across both existing 2026 outcome calendars and both archive delays. Fix "
                                 "risk caps from 2025 predicted risk quantiles, shrinking each regime and side toward the pooled sample. "
                                 "Retrospective ranking quotas match counts by cohort, month, regime and side, and do not define forward admissions."})
    print("Account-loss policies", {lag: [key for key, item in trial["prior_rules"].items() if item["rule"]]
                                    for lag, trial in results.items()}, "passed all", passes, flush=True)


if __name__ == "__main__":
    run()
