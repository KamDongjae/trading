"""Test lagged market-shock transfer on already priced four-hour contract nominations."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_admission_recalibration as admission
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, ROOT, TARGET, kst_now, score_win_order
from simulation_review import write_json


RETURNS, CAL, FOUR, AUDIT, SCORE = admission.returns, admission.CAL, admission.FOUR, admission.AUDIT, admission.SCORE
TAIL = admission.archive
OUT = RETURNS.OUT.with_stem("score_entry_binance_candle_funded_direction_lag")
HOUR = pd.Timedelta(hours=1)
LAGS = 3
MARKET_FIELDS = ["market", *(f"market_lag{lag}" for lag in range(1, LAGS + 1))]
LOOKBACK = 168
RECENT = 4
MIN_HISTORY = 120
FIELDS = ("lagged_market_pressure", "unexplained_asset_move")
METHODS = ("fixed", "regime_calibration", "lag_and_residual", "lag_admission_only")
CUTS = (TARGET, .575, .60)
RISK_RETENTION = .65


def closed_returns(path):
    frame = RETURNS.STUDY.FRESH.DENSE.market.bars(path)
    return np.log(frame.close).diff().shift(freq=HOUR)


def lag_features(history, signal, ticker):
    times = pd.date_range(end=signal, periods=LOOKBACK + RECENT, freq=HOUR)
    look = history.loc[times[0]:signal, [*MARKET_FIELDS, ticker]].reindex(times)
    prior = look.iloc[:-RECENT].dropna()
    current = look.iloc[-RECENT:]
    if len(prior) < MIN_HISTORY or current.isna().any(axis=None):
        return 0., 0., False
    low, high = prior.quantile(.02), prior.quantile(.98)
    clipped = prior.clip(low, high, axis=1)
    scale = clipped[ticker].std()
    market_scale = clipped.market.std()
    if min(scale, market_scale) < 1.e-6:
        return 0., 0., False
    x = clipped[MARKET_FIELDS].to_numpy() / market_scale
    y = clipped[ticker].to_numpy() / scale
    means, center = x.mean(axis=0), y.mean()
    x = x - means
    coefficients = np.linalg.solve(x.T @ x + 12. * np.eye(len(MARKET_FIELDS)), x.T @ (y - center))
    unscaled_market = current.market.to_numpy() / market_scale
    # The newest shock contributes to all its outstanding lags. Future market returns are not observed.
    carry = sum(coefficients[lag] * unscaled_market[-lag:].sum() for lag in range(1, LAGS + 1))
    observed_design = current[MARKET_FIELDS].to_numpy() / market_scale
    actual = current[ticker].to_numpy() / scale
    residual = (actual - (center + (observed_design - means) @ coefficients)).sum()
    return float(carry), float(residual), True


def lagged_history(history):
    return history.assign(**{f"market_lag{lag}": history.market.shift(lag) for lag in range(1, LAGS + 1)})


def closed_inputs(offers, path):
    tickers = set(offers.ticker) | {"BTC", "ETH"}
    returns = {}
    for ticker in sorted(tickers):
        source = path / f"binance_{ticker}_1h.csv"
        if source.is_file():
            returns[ticker] = closed_returns(source)
    history = pd.DataFrame(returns).sort_index()
    factor = history[["BTC", "ETH"]].mean(axis=1, skipna=False)
    history = lagged_history(history.assign(market=factor))
    features = [lag_features(history, row.signal_at, row.ticker) if row.ticker in history else (0., 0., False)
                for row in offers.itertuples()]
    values = pd.DataFrame(features, index=offers.index, columns=[*FIELDS, "lag_available"])
    return offers.join(values, validate="one_to_one")


def market_design(rows, use_lags):
    state = [np.ones(len(rows)), *(rows.market_regime.eq(regime).to_numpy(dtype=float) for regime in SCORE.STATES),
             rows.long_leader.to_numpy(dtype=float), rows.short_leader.to_numpy(dtype=float)]
    if not use_lags:
        return np.column_stack(state)
    signals = [np.tanh(rows[field].to_numpy() / 3.) for field in FIELDS]
    interactions = [signal * mask for signal in signals for mask in state[1:1 + len(SCORE.STATES)]]
    return np.column_stack([*state, *signals, *interactions])


def direction_share(rows):
    chance = rows.calibrated_long + rows.calibrated_short
    return rows.calibrated_long.div(chance.where(chance.gt(0.))).fillna(.5)


def fit(earlier, use_lags):
    decisive = earlier.long_net_pct.gt(0.) | earlier.short_net_pct.gt(0.)
    known = earlier.loc[decisive]
    y = known.long_net_pct.gt(0.).to_numpy(dtype=float)
    if len(known) < MIN_CALIBRATION or y.min() == y.max():
        raise ValueError("Calibrate the nominated direction with earlier funded winners on both sides")
    weight = weighted_windows(known).to_numpy()
    matrix = market_design(known, use_lags)
    initial = offsets(direction_share(known)).to_numpy()
    penalty = np.r_[4., np.full(len(SCORE.STATES) + 2, 18.),
                    np.full(len(FIELDS), 18.) if use_lags else [],
                    np.full(len(FIELDS) * len(SCORE.STATES), 60.) if use_lags else []]

    def objective(coef):
        z = initial + matrix @ coef
        error = np.dot(weight, np.logaddexp(0., z) - y * z)
        return error + .5 * np.dot(penalty, coef ** 2), matrix.T @ (weight * (expit(z) - y)) + penalty * coef

    result = minimize(objective, np.zeros(matrix.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return result.x


def forecast(rows, coef, use_lags):
    chance = rows.calibrated_long + rows.calibrated_short
    direction = expit(offsets(direction_share(rows)) + market_design(rows, use_lags) @ coef)
    return rows.assign(calibrated_long=chance*direction, calibrated_short=chance*(1.-direction))


def nominate(rows):
    chosen = FOUR.top(CAL.actions(rows), ["probability"])[FOUR.KEYS]
    nominated = rows.merge(chosen, on=FOUR.KEYS, validate="one_to_one")
    assert len(nominated) == rows.signal_at.nunique()
    return nominated


def views(nominated, earlier):
    fixed = CAL.actions(nominated)
    lagged = CAL.actions(forecast(nominated, fit(earlier, True), True))
    original_orders = FOUR.top(fixed, ["probability"])[["signal_at", "contract", "verdict"]]
    admission_only = lagged.merge(original_orders, on=["signal_at", "contract", "verdict"], validate="one_to_one")
    if len(admission_only) != len(nominated):
        raise ValueError("Entry-only lag adjustment must retain the original direction")
    known = TAIL.side_rows(earlier).loc[lambda rows: rows.opposite_paid]
    loss = known.net_pct.le(TAIL.LOSS)
    if loss.value_counts().reindex([False, True], fill_value=0).min() >= MIN_CALIBRATION:
        risk = LogisticRegression(C=.08, max_iter=400).fit(TAIL.risk_inputs(known), loss, sample_weight=weighted_windows(known))
        opposite = admission_only.calibrated_short.where(admission_only.verdict.eq("LONG"), admission_only.calibrated_long)
        admission_only["severe_loss_probability"] = opposite * risk.predict_proba(TAIL.risk_inputs(admission_only))[:, 1]
    else:
        admission_only["severe_loss_probability"] = np.nan
    return {"fixed": fixed, "regime_calibration": CAL.actions(forecast(nominated, fit(earlier, False), False)),
            "lag_and_residual": lagged, "lag_admission_only": admission_only}


def historical(earlier):
    base_history, panels, folds = [], [], []
    for month, batch, return_proof in admission.fixed_snapshots(earlier):
        current = nominate(batch)
        if base_history:
            past = AUDIT.recent(pd.concat(base_history, ignore_index=True), month)
            decisive = past.loc[past.long_net_pct.gt(0.) | past.short_net_pct.gt(0.)]
            if decisive.signal_at.nunique() >= 3 * MIN_CALIBRATION and decisive.long_net_pct.gt(0.).nunique() == 2:
                panels.append(views(current, past))
                folds.append({"returns": return_proof, "direction": SCORE.fit_receipt(past, month)})
        base_history.append(current)
    if not panels:
        raise ValueError("The direction study needs monthly out-of-time nominations before evaluation")
    known = pd.concat(base_history, ignore_index=True)
    return known, {name: pd.concat([panel[name] for panel in panels], ignore_index=True) for name in METHODS}, folds


def comparison(arms, mode, floor, risk_ceiling=None):
    control, challenge = (FOUR.top(arms[name], ["probability"]) for name in ("fixed", mode))
    calibration = FOUR.top(arms["regime_calibration"], ["probability"])
    selected = challenge.loc[challenge.probability.ge(floor)]
    if risk_ceiling is not None:
        selected = selected.loc[selected.severe_loss_probability.le(risk_ceiling)]
    perf = FOUR.compare(control, selected, challenge)
    additional = FOUR.compare(calibration, selected, challenge)
    same = challenge.merge(control[["signal_at","contract","verdict","probability","net_pct"]],
                           on=["signal_at","contract"], suffixes=("", "_fixed"), validate="one_to_one")
    if len(same) != len(control):
        raise ValueError("The candidate must retain the exact contract nominated by the incumbent")
    diff = same.loc[same.verdict.ne(same.verdict_fixed)]
    paid = same.loc[same.probability_fixed.ge(TARGET)]
    order = score_win_order(arms[mode], "probability", ("signal_at", "contract"))
    old_order = score_win_order(arms["fixed"], "probability", ("signal_at", "contract"))
    delta = paid.net_pct - paid.net_pct_fixed
    preserves_direction = mode == "lag_admission_only"
    if preserves_direction and len(diff):
        raise ValueError("An entry-only policy cannot change a funded direction")
    ordering = preserves_direction or (order["win_loss_pairs"] >= MIN_CALIBRATION
                    and order["winning_score_higher_pct"] > old_order["winning_score_higher_pct"])
    return {**perf, "matched_delta_vs_calibration_only_pct": additional["net_delta_at_same_count_pct"],
            "matched_month_omissions_vs_calibration_only_pct": additional["net_delta_by_month_omission"],
            "same_contract_clock_direction_order": order, "fixed_contract_clock_direction_order": old_order,
            "same_contract_direction_changes": len(diff), "same_contract_changed_net_delta_pct": float((diff.net_pct-diff.net_pct_fixed).sum()),
            "preserved_fixed_direction": preserves_direction, "score_floor": floor, "risk_ceiling": risk_ceiling,
            "severe_losses_avoided_at_same_count": perf["same_count_native"]["losses_at_least_8_pct"] - perf["paid"]["losses_at_least_8_pct"],
            "forced_direction_on_incumbent_55_clocks": {"count": len(paid), "net_delta_pct": float(delta.sum()),
                 "losses_avoided": int(paid.net_pct_fixed.le(0).sum() - paid.net_pct.le(0).sum())},
            "passes_funded_improvement": bool(perf["passes_with_same_count_improvement"] and additional["passes_with_same_count_improvement"]
                and perf["losses_avoided_at_same_count"] > 0 and ordering)}


def scope(panel, regime):
    return {arm: rows if regime == "all" else rows.loc[rows.market_regime.eq(regime)] for arm, rows in panel.items()}


def source_rows():
    source, hashes, upstream, past, held = admission.archive.priced_books()
    boxes = held.drop_duplicates("signal_at").sort_values("timestamp")
    if boxes.timestamp.shift(-1).lt(boxes.complete_at).any():
        raise ValueError("The two paid validation calendars must have non-overlapping positions")
    rows = closed_inputs(pd.concat([past, held], ignore_index=True), ROOT / "history_binance")
    prior, validation = (rows.loc[rows.calendar.isin(part.calendar.unique())] for part in (past, held))
    print("Closed-hour lag features", rows.lag_available.value_counts().to_dict(), flush=True)
    return source, hashes, upstream, prior, validation


def run(dataset=None):
    source, hashes, upstream, prior, validation = source_rows() if dataset is None else dataset
    rows = pd.concat([prior, validation], ignore_index=True)
    known, walked, folds = historical(prior)
    cutoff = SCORE.REPLAY.BEFORE_2026
    known = known.loc[(known.complete_at + AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    earlier = prior.loc[(prior.complete_at + AUDIT.SETTLEMENT_LAG).lt(cutoff)]
    rules, evidence = {}, {}
    risk_caps = {}
    for state in ("all", *SCORE.STATES):
        data = scope(walked, state)
        earlier_risk = data["lag_admission_only"].loc[lambda rows: rows.probability.ge(TARGET), "severe_loss_probability"].dropna()
        cap = float(earlier_risk.quantile(RISK_RETENTION)) if len(earlier_risk) >= MIN_CALIBRATION else None
        risk_caps[state] = cap
        options = {f"{mode}/{cut:.3f}": comparison(data, mode, cut)
                   for mode in ("lag_and_residual", "lag_admission_only") for cut in CUTS}
        if cap is not None:
            options.update({f"lag_admission_only_lower_tail/{cut:.3f}": comparison(data, "lag_admission_only", cut, cap)
                            for cut in CUTS})
        accepted = [(min(result["net_delta_by_month_omission"].values()), result["paid"]["n"], key)
                    for key, result in options.items() if result["passes_funded_improvement"]]
        evidence[state] = options
        if accepted:
            key = max(accepted)[2]
            chosen = options[key]
            rules[state] = {"mode": "lag_admission_only" if chosen["preserved_fixed_direction"] else "lag_and_residual",
                            "floor": chosen["score_floor"], "risk_ceiling": chosen["risk_ceiling"]}
    results = {}
    for calendar, offered in validation.groupby("calendar"):
        matched = views(nominate(admission.snapshot(earlier, offered)), known)
        calendar_result = results[calendar] = {}
        for state in ("all", *SCORE.STATES):
            panels = scope(matched, state)
            calendar_result[state] = {key: comparison(panels, key, TARGET) for key in METHODS[1:]}
            if state in risk_caps and risk_caps[state] is not None:
                calendar_result[state]["lag_admission_only_lower_tail"] = comparison(panels, "lag_admission_only", TARGET, risk_caps[state])
            if state in rules:
                calendar_result[state]["earlier_rule"] = comparison(panels, **rules[state])
        summary = calendar_result["all"]["lag_and_residual"]
        print(calendar, "similar positions", summary["paid"]["n"], "win %", summary["paid"]["win_pct"],
              "same-count net delta", summary["net_delta_at_same_count_pct"], "flips", summary["same_contract_direction_changes"], flush=True)
    passed = [state for state in rules if all(slices[state]["earlier_rule"]["passes_funded_improvement"] for slices in results.values())]
    keys = ["signal_at", "contract", *FIELDS, "lag_available"]
    proof = sha256(rows[keys].to_json(orient="split", date_format="iso", double_precision=15).encode()).hexdigest()
    def counts(item):
        return {"settled": item["paid"]["n"], "wins": item["paid"]["wins"], "win_pct": item["paid"]["win_pct"],
                "net_pct_points": item["paid"]["sum_net_pct"], "same_count_delta_pct_points": item["net_delta_at_same_count_pct"],
                "same_count_losses_avoided": item["losses_avoided_at_same_count"]}

    write_json(OUT, {"status": "historical_validation", "observed_at_kst": kst_now().isoformat(), **{
        key: source[key] for key in ("revision", "expanded_revision", *RETURNS.PRIOR.paper.COSTS)},
        "sources": {**hashes, "closed_lag_inputs_sha256": proof}, "upstream_fit": upstream, "folds": folds,
        "funded_prior_fit": SCORE.fit_receipt(known, cutoff), "rules_from_2025": rules, "prior_tests": evidence,
        "policy_admissions_by_calendar": {calendar: {state: {method: counts(item) for method, item in panels.items()}
            for state, panels in states.items()} for calendar, states in results.items()},
        "lag_coverage_by_calendar": {name: {"contracts": len(sample), "with_lag": int(sample.lag_available.sum())}
                                     for name, sample in rows.groupby("calendar")},
        "by_calendar": results, "passes_both_calendars_by_regime": passed,
        "scope": "Pre-2026 training and two previously used, disjoint 2026 funded calendars. Fixed instrument nomination and four-hour hold. "
                 "The calibrated any-win mass is shared across all models. Lag coefficients use observations strictly before the latest four closed hours."})
    print("Earlier rules", rules, "passed both", passed, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
