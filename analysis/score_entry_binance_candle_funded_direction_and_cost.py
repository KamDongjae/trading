"""Separate four-hour direction errors from moves that fail to pay modeled costs."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler

import score_entry_binance_candle_funded_contract_calibration as contract
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


ARCHIVE, PRIOR, STUDY, SCORE = contract.archive, contract.PRIOR, contract.STUDY, contract.SCORE
OUTPUT = PRIOR.OUT.with_stem("score_entry_binance_candle_funded_direction_and_cost")
METHODS = ("direct", "direction_times_cost_coverage")
MOVES = ("r4", "r24", "btc_r4", "btc_r24")
FEATURES = (*MOVES, "atr_pct", "sd24", "trend_efficiency4", "trend_efficiency24", "log_quote_volume",
            "is_long", *(f"regime_{state}" for state in SCORE.STATES))


def cashflows(offers, settings):
    fee, slip = settings["fee_per_side"], settings["slippage_per_side"]
    rows = offers.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    components = STUDY.frontier.price_components(rows, fee, slip)
    priced = STUDY.frontier.at_slippage(components, slip, fee)
    before_cost = priced.price_move_pct + priced.paid_funding_pct
    won = priced.net_pct.gt(0.)
    if (not np.allclose(priced.net_pct, rows.net_pct, atol=1e-9, rtol=0.)
            or not np.allclose(components.funding_before_slipped_entry_pct / (1. + slip),
                               rows.long_funding_pct, atol=1e-9, rtol=0.)
            or (won & before_cost.le(0.)).any()):
        raise ValueError("Execution and funding must reconcile every originally sealed outcome")
    return offers.assign(price_move_pct=priced.price_move_pct, before_execution_pct=before_cost)


def features(offers):
    rows = ARCHIVE.inputs(offers)
    long, short = (rows[PRIOR.paper.SIDE_HEADS[side]] for side in ("LONG", "SHORT"))
    movement = long + short
    if not movement.between(0., 1. + 1e-10).all():
        raise ValueError("The original model must retain its mutually exclusive funded directions")
    direction = rows.verdict.map({"LONG": 1., "SHORT": -1.})
    adjusted = {name: rows[name] * direction for name in MOVES}
    return rows.assign(**adjusted, is_long=direction.eq(1.).astype(float), raw=rows.probability,
                       movement_prior=movement.clip(0., 1.), direction_prior=rows.probability.div(movement.where(movement.gt(0.))).fillna(.5),
                       favorable=rows.before_execution_pct.gt(0.), won=rows.net_pct.gt(0.))


def offset_forecast(past, offered, fields, prior, label):
    weight = weighted_windows(past).to_numpy()
    target = past[label].to_numpy(dtype=float)
    lower, upper = past[list(fields)].quantile(.02), past[list(fields)].quantile(.98)
    columns = lower.index[upper.gt(lower)]
    medians = past[columns].median()
    before, after = (rows[columns].clip(lower[columns], upper[columns], axis=1).fillna(medians) for rows in (past, offered))
    scale = StandardScaler().fit(before, sample_weight=weight)
    x, test = (np.column_stack([np.ones(len(rows)), scale.transform(rows)]) for rows in (before, after))
    base = offsets(past[prior]).to_numpy()
    penalty = np.r_[2., np.full(len(columns), 12.)]

    def loss(beta):
        logits = base + x @ beta
        likelihood = np.dot(weight, np.logaddexp(0., logits) - target * logits)
        gradient = x.T @ (weight * (expit(logits) - target)) + penalty * beta
        return likelihood + .5 * np.dot(penalty, beta ** 2), gradient

    fitted = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    if not fitted.success:
        raise RuntimeError(f"Four-hour calibration failed for {label}: {fitted.message}")
    return expit(offsets(offered[prior]).to_numpy() + test @ fitted.x)


def forecast(past, offered):
    direction = offset_forecast(past, offered, FEATURES, "direction_prior", "favorable")
    coverage = offset_forecast(past.loc[past.favorable], offered, FEATURES, "movement_prior", "won")
    direct = offset_forecast(past, offered, FEATURES, "raw", "won")
    return offered.assign(direct=direct, direction_times_cost_coverage=direction * coverage)


def loss_breakdown(all_offers, selected):
    exact = all_offers.set_index(["signal_at", "verdict"])
    if not exact.index.is_unique:
        raise ValueError("Each clock must have one price receipt per original leader")
    opposite = selected.verdict.map({"LONG": "SHORT", "SHORT": "LONG"})
    paired = exact.reindex(pd.MultiIndex.from_arrays([selected.signal_at, opposite]))
    if paired.net_pct.isna().any():
        raise ValueError("Every chosen trade needs the other original leader at the same hour")
    loses = selected.net_pct.le(0.).to_numpy()
    is_long = selected.verdict.eq("LONG").to_numpy()
    right_price = selected.price_move_pct.gt(0.).to_numpy()
    before_cost = selected.before_execution_pct.gt(0.).to_numpy()
    alternative = paired.net_pct.gt(0.).to_numpy()
    different = paired.contract.to_numpy() != selected.contract.to_numpy()
    reverse = np.where(is_long, selected.short_net_pct, selected.long_net_pct) > 0.
    same_other = different & (np.where(is_long, paired.long_net_pct, paired.short_net_pct) > 0.)
    reverse_other = different & alternative
    options = reverse.astype(int) + same_other + reverse_other
    return {"positions": len(selected), "wins": int((~loses).sum()),
            "price_direction_wrong_and_net_loss": int((~right_price & loses).sum()),
            "price_direction_right_and_net_loss": int((right_price & loses).sum()),
            "positive_before_execution_and_net_loss": int((before_cost & loses).sum()),
            "other_leader_won_among_losses": int((loses & alternative).sum()),
            "both_leaders_lost": int((loses & ~alternative).sum()),
            "best_leader_wins_in_hindsight": int((~loses | alternative).sum()),
            "losers_by_profitable_alternative": {
                "reverse_same_contract_only": int((loses & reverse & (options == 1)).sum()),
                "other_contract_same_direction_only": int((loses & same_other & (options == 1)).sum()),
                "other_contract_and_direction_only": int((loses & reverse_other & (options == 1)).sum()),
                "several_worked": int((loses & (options > 1)).sum()),
                "none_worked": int((loses & (options == 0)).sum()),
            }}


def compare(rows, method, floor):
    control = STUDY.AUDIT.execute(rows.assign(probability=rows.raw), "probability")
    offered = rows.assign(probability=rows[method])
    selected = STUDY.AUDIT.execute(offered.loc[offered.probability.ge(floor)], "probability")
    proof = contract.portfolio(offered, control, floor=floor)
    if proof["qualified_signals"] != len(selected):
        raise ValueError("The rule and comparison selected different trade counts")
    return {**proof, "loss_breakdown": loss_breakdown(rows, selected)}


def learn(earlier):
    parts = []
    for month, offered in earlier.groupby("block_start", sort=True):
        past = STUDY.AUDIT.recent(earlier, month)
        if len(past) < 3 * MIN_CALIBRATION:
            continue
        SCORE.fit_receipt(past, month)
        parts.append(forecast(past, offered))
    walked = pd.concat(parts, ignore_index=True)
    rules = {}
    for state, group in walked.groupby("market_regime"):
        accepted = []
        for method in METHODS:
            for floor in contract.pair.CUTS:
                proof = compare(group, method, floor)
                if proof["improves_raw"]:
                    accepted.append((min(proof["gain_omitting_each_month_pct"].values()), proof["paid"]["n"], -floor, method))
        if accepted:
            _, _, negative_floor, method = max(accepted)
            rules[state] = {"method": method, "floor": -negative_floor}
    return rules


def evaluate(forecasts, rules):
    contexts = {"all": forecasts, **{state: forecasts.loc[forecasts.market_regime.eq(state)] for state in SCORE.STATES}}
    result = {}
    for state, rows in contexts.items():
        result[state] = {method: compare(rows, method, TARGET) for method in ("raw", *METHODS)}
        if state in rules:
            rule = rules[state]
            result[state]["frozen_2025_rule"] = compare(rows, rule["method"], rule["floor"])
    return result


def run():
    source = PRIOR.OUT.read_bytes()
    settings = json.loads(source)
    offers = cashflows(ARCHIVE.sealed_prices(settings), settings)
    by_side = offers.groupby(["calendar", "signal_at"]).verdict.nunique()
    if (offers.duplicated(["signal_at", "verdict"]).any() or not by_side.eq(2).all()
            or not (offers.complete_at - offers.timestamp).eq(pd.Timedelta(hours=4)).all()):
        raise ValueError("Use two original leaders and the same four-hour hold for every clock")
    rows = features(offers)
    earlier = rows.loc[rows.calendar.eq(PRIOR.CALENDARS[0])]
    held = rows.loc[rows.calendar.isin(PRIOR.CALENDARS[1:])]
    receipt = SCORE.fit_receipt(earlier, contract.CUTOFF)
    if held.signal_at.lt(contract.CUTOFF).any() or set(held.calendar) != set(PRIOR.CALENDARS[1:]):
        raise ValueError("Both comparison calendars must follow the frozen calibration")
    rules = learn(earlier)
    tested = forecast(earlier, held)
    outcomes = {name: evaluate(ledger, rules) for name, ledger in tested.groupby("calendar")}
    qualified = [state for state in rules if all(rows[state]["frozen_2025_rule"]["improves_raw"] for rows in outcomes.values())]
    write_json(OUTPUT, {**{key: settings[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS)},
                       "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                       "source_sha256": sha256(source).hexdigest(), "fit": receipt, "rules_from_2025": rules,
                       "closed_feature_actions_by_calendar": {key: len(table) for key, table in rows.groupby("calendar")},
                       "by_calendar": outcomes, "passes_both_calendars_by_regime": qualified})
    print("Direction and cost coverage", "earlier rules", rules, "passed both", qualified, flush=True)


if __name__ == "__main__":
    run()
