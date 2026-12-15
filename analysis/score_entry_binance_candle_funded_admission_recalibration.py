"""Calibrate competing four-hour scores on earlier, out-of-time entry decisions."""

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_return_scale as returns
import score_entry_binance_candle_funded_return_tail_veto as archive
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


CAL = returns.calibration
FOUR, AUDIT, SCORE = CAL.paid_four, returns.STUDY.AUDIT, returns.SCORE
MODE = "constant_adjustment"
OUT = returns.OUT.with_stem("score_entry_binance_candle_funded_admission_recalibration")
SIDES = ("long", "short")
METHODS = ("all_quoted_contracts", "entry_contracts")


def snapshot(past, offered):
    scores = returns.forecast_return(offered, returns.fit_distribution(past, MODE), MODE)
    return entry_flags(scores)


def entry_flags(scores):
    actions = CAL.actions(scores)
    fixed = FOUR.top(actions, ["probability"])
    raw = FOUR.native_control(actions)
    flags = {}
    for name, ranked in (("raw", raw), ("fixed", fixed)):
        eligible = ranked.loc[ranked.probability.ge(TARGET)].set_index("signal_at")
        contract = scores.signal_at.map(eligible.contract)
        direction = scores.signal_at.map(eligible.verdict)
        for side in SIDES:
            flags[f"{name}_{side}_entry"] = scores.contract.eq(contract) & direction.eq(side.upper())
    return scores.assign(**flags)


def entry_contracts(scored):
    return scored[[f"{name}_{side}_entry" for name in ("raw", "fixed") for side in SIDES]].any(axis=1)


def design(rows, mode):
    changes = np.column_stack([rows[f"calibrated_{side}"] - rows[head] for side, head in zip(SIDES, CAL.HEADS, strict=True)])
    conflicts = []
    for side in SIDES:
        raw, fixed = rows[f"raw_{side}_entry"], rows[f"fixed_{side}_entry"]
        conflicts.extend((raw & ~fixed, fixed & ~raw))
    market = np.tanh(rows[["r4", "relative24", "atr_pct"]].to_numpy() / [4., 10., 3.])
    states = np.column_stack([rows.market_regime.eq(state) for state in SCORE.STATES])
    return np.column_stack([CAL.design(rows, mode), changes * 5., *conflicts, market,
                            states * changes[:, :1] * 5., states * changes[:, 1:] * 5.])


def anchored(rows):
    fixed_inputs = {head: rows[f"calibrated_{side}"] for head, side in zip(CAL.HEADS, SIDES, strict=True)}
    # Design uses the saved original heads. The likelihood starts at the fixed heads.
    return rows.rename(columns={head: f"original_{head}" for head in CAL.HEADS}).assign(**fixed_inputs)


def original_context(rows, mode):
    return design(rows.assign(**{head: rows[f"original_{head}"] for head in CAL.HEADS}), mode)


def fit_recalibration(known):
    return CAL.fit_adjustment(anchored(known), returns.REGIME_MODE, design_matrix=original_context)


def apply_recalibration(current, coefficients):
    adjusted = CAL.apply_adjustment(anchored(current), coefficients, returns.REGIME_MODE, design_matrix=original_context)
    return adjusted.assign(**{head: current[head] for head in CAL.HEADS})


def recalibrate(known, current):
    result = {}
    entries = known.loc[entry_contracts(known)]
    if entries.signal_at.nunique() < 3 * MIN_CALIBRATION:
        return result
    for method, training in zip(METHODS, (known, entries), strict=True):
        result[method] = CAL.actions(apply_recalibration(current, fit_recalibration(training)))
    return result


def fixed_snapshots(earlier):
    for month, offered in earlier.groupby("block_start", sort=True):
        base = AUDIT.recent(earlier, month)
        if base.signal_at.nunique() < 3 * MIN_CALIBRATION:
            continue
        base_proof = SCORE.fit_receipt(base, month)
        yield month, snapshot(base, offered), base_proof


def prior_forecasts(earlier):
    first_stage, predictions, seals = [], {name: [] for name in ("fixed", *METHODS)}, {}
    for month, current, base_proof in fixed_snapshots(earlier):
        if first_stage:
            known = AUDIT.recent(pd.concat(first_stage, ignore_index=True), month)
            if adjusted := recalibrate(known, current):
                seals[month.isoformat()] = {"first_stage": base_proof, "recalibration": SCORE.fit_receipt(known, month),
                                            "entry_training_clocks": known.loc[entry_contracts(known)].signal_at.nunique()}
                adjusted["fixed"] = CAL.actions(current)
                for name, actions in adjusted.items():
                    predictions[name].append(actions)
        first_stage.append(current)
    if not seals:
        raise ValueError("The calibration needs earlier out-of-time scores before independent evaluation")
    return pd.concat(first_stage, ignore_index=True), {name: pd.concat(parts, ignore_index=True) for name, parts in predictions.items()}, seals


def scope(rows, state):
    return rows if state == "all" else rows.loc[rows.market_regime.eq(state)]


def compare(predictions, method, state, cut):
    fixed, model = (scope(predictions[name], state) for name in ("fixed", method))
    control = FOUR.native_control(fixed)
    fixed_rank = FOUR.top(fixed, ["probability"])
    ranked = FOUR.top(model, ["probability"])
    booked = ranked.loc[ranked.probability.ge(cut)]
    raw_proof = FOUR.compare(control, booked, ranked)
    fixed_proof = FOUR.compare(fixed_rank, booked, ranked)
    order = returns.direction_order(model)
    paired = order["fixed"]["score_order_pct"]
    raw_order = order["raw"]["score_order_pct"]
    fixed_order = returns.direction_order(fixed)["fixed"]["score_order_pct"]
    return {"cut": cut, "paid": raw_proof["paid"], "raw_matched": raw_proof["same_count_native"],
            "fixed_matched": fixed_proof["same_count_native"], "net_delta_vs_raw_pct": raw_proof["net_delta_at_same_count_pct"],
            "net_delta_vs_fixed_pct": fixed_proof["net_delta_at_same_count_pct"],
            "without_each_month_vs_raw": raw_proof["net_delta_by_month_omission"],
            "without_each_month_vs_fixed": fixed_proof["net_delta_by_month_omission"],
            "same_contract_direction_order": order, "fixed_return_direction_order_pct": fixed_order,
            "passes_55_profit_and_direction_order": bool(raw_proof["passes_with_same_count_improvement"]
                and fixed_proof["passes_with_same_count_improvement"] and order["fixed"]["ordering_supported"]
                and paired is not None and raw_order is not None and fixed_order is not None and paired > max(raw_order, fixed_order))}


def choose_rules(prior):
    rules = {}
    for state in ("all", *SCORE.STATES):
        qualified = []
        for method in METHODS:
            for cut in returns.calibration.contract.pair.CUTS:
                proof = compare(prior, method, state, cut)
                if proof["passes_55_profit_and_direction_order"]:
                    worst = min(*proof["without_each_month_vs_raw"].values(), *proof["without_each_month_vs_fixed"].values())
                    qualified.append((worst, proof["paid"]["n"], cut, method))
        if qualified:
            _, _, cut, method = max(qualified)
            rules[state] = {"method": method, "cut": cut}
    return rules


def run():
    source, hashes, first_stage_fit, earlier, held = archive.priced_books()
    training, out_of_time, timing = prior_forecasts(earlier)
    rules = choose_rules(out_of_time)
    fit = SCORE.fit_receipt(training, SCORE.REPLAY.BEFORE_2026)
    print("Admission recalibration fitted with", fit["clocks"], "out-of-time clocks", flush=True)
    result = {}
    for calendar, offered in held.groupby("calendar"):
        current = snapshot(earlier, offered)
        forecasts = {"fixed": CAL.actions(current), **recalibrate(training, current)}
        result[calendar] = {state: {method: compare(forecasts, method, state, TARGET) for method in METHODS}
                            for state in ("all", *SCORE.STATES)}
        for state, rule in rules.items():
            result[calendar][state]["prior_rule"] = compare(forecasts, state=state, **rule)
    passed = [state for state in rules if all(calendar[state]["prior_rule"]["passes_55_profit_and_direction_order"]
                                               for calendar in result.values())]
    keys = ("revision", "expanded_revision", *returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": hashes, "first_stage_fit": first_stage_fit, "recalibration_fit": fit, "prior_folds": timing,
                     "rules_from_2025": rules, "by_calendar": result, "passes_both_calendars_by_regime": passed})
    print("Admission recalibration rules", rules, "passed both", passed, flush=True)


if __name__ == "__main__":
    run()
