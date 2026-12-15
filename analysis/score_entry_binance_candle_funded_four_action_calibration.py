"""Calibrate both directions on the two contracts with scores sealed before the fill."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

import score_entry_binance_candle_funded_contract_calibration as contract
import score_entry_binance_candle_funded_four_action_choice as paid_four
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


PRIOR, STUDY, SCORE = contract.PRIOR, contract.STUDY, contract.SCORE
OUTPUT = PRIOR.OUT.with_stem("score_entry_binance_candle_funded_four_action_calibration")
MODES = ("pooled", "regime_and_leader")
HEADS = ("p_calibrated_long", "p_calibrated_short")
PAYOFFS = ("long_net_pct", "short_net_pct")
STATES = SCORE.STATES


def contracts(book):
    key = ["signal_at", "contract"]
    grouped = book.groupby(key)
    if (book.duplicated(["signal_at", "verdict"]).any()
            or not book.groupby("signal_at").verdict.nunique().eq(2).all()
            or grouped[list(HEADS + PAYOFFS)].nunique().gt(1).any(axis=None)
            or book[list(PAYOFFS)].gt(0.).all(axis=1).any()):
        raise ValueError("Both archived leaders need identical probabilities and payouts on a shared contract")
    roles = pd.crosstab([book.signal_at, book.contract], book.verdict).reindex(columns=PRIOR.SIDES, fill_value=0).astype(bool)
    roles.columns = [side.lower() + "_leader" for side in roles.columns]
    return book.drop_duplicates(key).join(roles, on=key, validate="one_to_one").reset_index(drop=True)


def design(rows, mode):
    values = [np.ones(len(rows))]
    if mode == "regime_and_leader":
        values.extend(rows.market_regime.eq(state).to_numpy(dtype=float) for state in STATES)
        values.extend(rows[key].to_numpy(dtype=float) for key in ("long_leader", "short_leader"))
    return np.column_stack(values)


def prior_logits(rows):
    native = rows[list(HEADS)].to_numpy(dtype=float)
    missing = 1. - native.sum(axis=1)
    if not np.isfinite(native).all() or (native < 0.).any() or (missing < -1e-10).any():
        raise ValueError("Original long, short and no-win probabilities must sum to one")
    return np.log(np.clip(np.column_stack([missing, native]), 1e-6, 1.))


def fitted_logits(base, matrix, coefficients):
    amended = base.copy()
    amended[:, 1:] += matrix @ coefficients
    return amended - logsumexp(amended, axis=1, keepdims=True)


def fit_adjustment(past, mode, *, design_matrix=design):
    base, x = prior_logits(past), design_matrix(past, mode)
    y = np.select([past.long_net_pct.gt(0.), past.short_net_pct.gt(0.)], [1, 2], default=0)
    outcomes = np.eye(3)[y]
    weight = weighted_windows(past).to_numpy()
    penalty = np.r_[2., np.full(x.shape[1] - 1, 12.)][:, None]

    def objective(parameters):
        beta = parameters.reshape(x.shape[1], 2)
        log_probability = fitted_logits(base, x, beta)
        loss = -np.dot(weight, log_probability[np.arange(len(y)), y])
        gradient = x.T @ (weight[:, None] * (np.exp(log_probability[:, 1:]) - outcomes[:, 1:]))
        return loss + .5 * np.sum(penalty * beta ** 2), (gradient + penalty * beta).ravel()

    fitted = minimize(objective, np.zeros(x.shape[1] * 2), jac=True, method="L-BFGS-B")
    if not fitted.success:
        raise RuntimeError(f"The {mode} four-action calibration did not converge: {fitted.message}")
    return fitted.x.reshape(x.shape[1], 2)


def apply_adjustment(offered, coefficients, mode, *, design_matrix=design):
    probability = np.exp(fitted_logits(prior_logits(offered), design_matrix(offered, mode), coefficients))
    return offered.assign(calibrated_long=probability[:, 1], calibrated_short=probability[:, 2])


def forecast(past, offered, mode, *, design_matrix=design):
    coefficients = fit_adjustment(past, mode, design_matrix=design_matrix)
    return apply_adjustment(offered, coefficients, mode, design_matrix=design_matrix)


def actions(forecasts):
    return pd.concat([forecasts.assign(verdict=side, native=forecasts[f"{side.lower()}_leader"], raw_score=forecasts[head],
                                       probability=forecasts[f"calibrated_{side.lower()}"], net_pct=forecasts[net])
                      for side, head, net in zip(("LONG", "SHORT"), HEADS, PAYOFFS, strict=True)], ignore_index=True)


def compare(offers, floor, *, four):
    incumbent = paid_four.native_control(offers)
    native = offers.loc[offers.native]
    available = offers if four else native
    booked = paid_four.top(available.loc[available.probability.ge(floor)], ["probability"])
    ranked = paid_four.top(available, ["probability"])
    adjusted_native = paid_four.top(native, ["probability"])
    proof = paid_four.compare(incumbent, booked, ranked)
    counterpart = paid_four.compare(adjusted_native, booked, ranked)
    return {**proof, "same_count_calibrated_native": counterpart["same_count_native"],
            "delta_vs_calibrated_native_same_count_pct": counterpart["net_delta_at_same_count_pct"],
            "beats_both_controls": bool(proof["passes_with_same_count_improvement"]
                                         and (not four or counterpart["passes_with_same_count_improvement"]))}


def walk(earlier):
    accumulated = {mode: [] for mode in MODES}
    for block, offered in earlier.groupby("block_start", sort=True):
        past = STUDY.AUDIT.recent(earlier, block)
        if past.signal_at.nunique() < 3 * MIN_CALIBRATION:
            continue
        SCORE.fit_receipt(past, block)
        for mode in MODES:
            accumulated[mode].append(actions(forecast(past, offered, mode)))
    return {mode: pd.concat(parts, ignore_index=True) for mode, parts in accumulated.items()}


def select_rules(past):
    rules = {}
    for state in STATES:
        candidates = []
        for mode, actions_book in past.items():
            offered = actions_book.loc[actions_book.market_regime.eq(state)]
            for floor in contract.pair.CUTS:
                proof = compare(offered, floor, four=True)
                if proof["beats_both_controls"]:
                    candidates.append((min(proof["net_delta_by_month_omission"].values()), proof["paid"]["n"], -floor, mode))
        if candidates:
            _, _, negative_floor, mode = max(candidates)
            rules[state] = {"mode": mode, "floor": -negative_floor}
    return rules


def evaluate(forecasts, rules):
    outcomes = {}
    for state in ("all", *STATES):
        panels = {mode: rows if state == "all" else rows.loc[rows.market_regime.eq(state)] for mode, rows in forecasts.items()}
        results = {mode: {"two_actions": compare(rows, TARGET, four=False), "four_actions": compare(rows, TARGET, four=True)}
                   for mode, rows in panels.items()}
        if state in rules:
            rule = rules[state]
            results["frozen_2025_rule"] = compare(panels[rule["mode"]], rule["floor"], four=True)
        outcomes[state] = results
    return outcomes


def run():
    source = PRIOR.OUT.read_bytes()
    settings = json.loads(source)
    rows = contracts(contract.archive.sealed_prices(settings))
    earlier = rows.loc[rows.calendar.eq(PRIOR.CALENDARS[0])]
    held = rows.loc[rows.calendar.isin(PRIOR.CALENDARS[1:])]
    receipt = SCORE.fit_receipt(earlier, contract.CUTOFF)
    if held.signal_at.lt(contract.CUTOFF).any() or set(held.calendar) != set(PRIOR.CALENDARS[1:]):
        raise ValueError("The two funded validation calendars must follow the frozen calibration")
    rules = select_rules(walk(earlier))
    result = {calendar: evaluate({mode: actions(forecast(earlier, offers, mode)) for mode in MODES}, rules)
              for calendar, offers in held.groupby("calendar")}
    passed = [state for state in rules if all(book[state]["frozen_2025_rule"]["beats_both_controls"] for book in result.values())]
    write_json(OUTPUT, {**{key: settings[key] for key in ("revision", "expanded_revision", *PRIOR.paper.COSTS)},
                       "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                       "source_sha256": sha256(source).hexdigest(), "fit": receipt, "rules_from_2025": rules,
                       "by_calendar": result, "passes_both_calendars_by_regime": passed})
    print("Four-action calibration", "prior rules", rules, "passed both", passed, flush=True)


if __name__ == "__main__":
    run()
