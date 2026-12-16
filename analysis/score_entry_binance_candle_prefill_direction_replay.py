"""Test four-minute price and taker-flow observations on exact Binance entries."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_context_analog_replay as context
import score_entry_binance_candle_funding_taker_response as flow_archive
from score_entry_net_policy_audit import MIN_CALIBRATION, STATES, TARGET, kst_now
from simulation_review import write_json


BASE, REF, STUDY, cross = context.BASE, context.REF, context.STUDY, context.cross
OUT = cross.OUT.with_stem("score_entry_binance_candle_prefill_direction_replay")
MINUTES = 4
REGIMES = tuple(state for state in STATES if state != "unknown")
METHODS = ("hourly", "prefill_price", "prefill_price_and_flow")
PREFILL = ("asset_move", "btc_move", "asset_imbalance", "btc_imbalance", "asset_quote_turnover")


def prefill_book(book):
    if (not book.timestamp.eq(book.signal_at + pd.Timedelta(minutes=MINUTES + 1)).all()
            or not book.complete_at.eq(book.timestamp + pd.Timedelta(hours=4)).all()):
        raise ValueError("Finish collecting the prefill bars one minute before the original four-hour trade")
    lookup, errors = flow_archive.load_minutes(book)
    asset = lookup.reindex(pd.MultiIndex.from_frame(book[["contract", "signal_at"]])).set_axis(book.index)
    btc = lookup.reindex(pd.MultiIndex.from_arrays([[flow_archive.MARKET] * len(book), book.signal_at])).set_axis(book.index)
    measured = book.assign(asset_move=asset.archived_prefill_move, btc_move=btc.archived_prefill_move,
                           asset_imbalance=asset.imbalance, btc_imbalance=btc.imbalance, asset_quote_turnover=asset.quote_turnover)
    available = measured.loc[measured[list(PREFILL)].notna().all(axis=1) & measured.asset_quote_turnover.gt(0.)].copy()
    p_up = available.price_up_probability
    move = p_up + available.price_down_probability
    if not (p_up.ge(0.) & move.gt(0.) & move.le(1. + 1e-10)).all():
        raise ValueError("The original directional probabilities must form a single price distribution")
    closed_at = measured.signal_at.add(pd.Timedelta(minutes=MINUTES)).map(pd.Timestamp.isoformat)
    observation = cross.RECORD(measured.assign(prefill_complete_at=closed_at),
                               [*REF.KEYS, "prefill_complete_at", *PREFILL])
    coverage = {cohort: {"offered": len(rows), "four_closed_minutes_verified": int(rows.index.isin(available.index).sum())}
                for cohort, rows in book.groupby("cohort")}
    return available.assign(original_up_nonflat=p_up.div(move), original_flat=(1. - move).clip(0., 1.)), observation, coverage, errors


def design(rows, method):
    levels = [np.ones(len(rows)), *(rows.market_regime.eq(state) for state in REGIMES), np.tanh(rows.r4 / 4.),
              np.tanh(rows.relative4 / 4.), np.tanh(rows.sd24 / 2.), np.tanh(rows.log_turnover)]
    if method == "hourly":
        return np.column_stack(levels)
    relative = np.tanh((rows.asset_move - rows.btc_move) / .4)
    close_move = np.tanh(rows.btc_move / .3)
    levels.extend((relative, close_move))
    if method == "prefill_price_and_flow":
        relative_flow = (rows.asset_imbalance - rows.btc_imbalance).clip(-1., 1.)
        agreement = np.sign(relative) == np.sign(relative_flow)
        shared = np.sign(relative) * np.minimum(relative.abs(), relative_flow.abs())
        levels.extend((relative_flow, shared.where(agreement, 0.), shared.where(~agreement, 0.), np.tanh(np.log1p(rows.asset_quote_turnover) / 8.)))
    return np.column_stack(levels)


def hurdle_inputs(rows, side, fallback):
    return rows.assign(original_cost_clear=rows.original_hurdle.where(rows.verdict.eq(side), fallback))


def fit(known, method, *, feature_design=design):
    ordered = known.loc[known.price_sign.ne(0.)]
    matrix = lambda rows, _: feature_design(rows, method)
    direction = BASE.regularized_adjustment(ordered, ordered.price_sign.gt(0.), "original_up_nonflat", True, design_matrix=matrix)
    costs = {}
    for side, sign in (("LONG", 1), ("SHORT", -1)):
        paid = ordered.loc[ordered.price_sign.eq(sign)]
        if len(paid) < MIN_CALIBRATION:
            raise ValueError("Each funded-cost head needs earlier correct-direction trades")
        outcome = paid[f"{side.lower()}_net_pct"].gt(0.)
        prior = float((outcome.sum() + 1.) / (len(outcome) + 2.))
        anchors = hurdle_inputs(paid, side, prior)
        costs[side] = (BASE.regularized_adjustment(anchors, outcome, "original_cost_clear", True, design_matrix=matrix), prior)
    return direction, costs


def predict(offered, fitted, method, *, feature_design=design):
    price_fit, costs = fitted
    inputs = feature_design(offered, method)
    log_odds = lambda values: logit(values.clip(1.e-4, 1. - 1.e-4))
    conditional_up = expit(log_odds(offered.original_up_nonflat) + inputs @ price_fit)
    p_up = (1. - offered.original_flat) * conditional_up
    p_down = (1. - offered.original_flat) * (1. - conditional_up)
    long = p_up.ge(p_down)
    verify = {}
    for side, (coefficients, prior) in costs.items():
        cost_anchor = hurdle_inputs(offered, side, prior).original_cost_clear
        verify[side] = expit(log_odds(cost_anchor) + inputs @ coefficients)
    strength = p_up - p_down
    score = p_up.mul(verify["LONG"]).where(long, p_down.mul(verify["SHORT"]))
    verdict = np.where(long, "LONG", "SHORT")
    if not (score.le(p_up.where(long, p_down)) & np.isfinite(score)).all():
        raise ValueError("A funded-side probability cannot exceed the chance of that price direction")
    return {"verdict": verdict, "probability": score, "prefill_price_up": p_up, "prefill_price_down": p_down,
            "signed_strength": strength}


def score(offered, fitted, method, *, feature_design=design):
    prediction = predict(offered, fitted, method, feature_design=feature_design)
    long = prediction["verdict"] == "LONG"
    return offered.assign(incumbent_side=offered.verdict, incumbent_net=offered.net_pct, incumbent_price_hit=offered.direction_hit,
                          **prediction,
                          net_pct=offered.long_net_pct.where(long, offered.short_net_pct), direction_hit=offered.price_sign.eq(np.where(long, 1, -1)))


def walk(book):
    recorded, audit, fixed = {}, [], {}
    paid_at = book.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    earlier_2025 = book.loc[paid_at.lt(REF.START)]
    for method in METHODS:
        fixed[method] = fit(earlier_2025, method)
    for (cohort, month), offered in book.loc[book.signal_at.ge(REF.START)].groupby(["cohort", "block_start"]):
        earlier = book.loc[paid_at.lt(month) & book.cohort.ne(cohort)]
        if not offered.signal_at.ge(month).all():
            raise ValueError("The confirmation model must be frozen before each month's first signal")
        audit.append({"calendar": cohort, "issue_month_kst": month.isoformat(), "fixed_fit_before_kst": REF.START.isoformat(),
                      "latest_monthly_paid_kst": paid_at.loc[earlier.index].max().isoformat(), "earlier_exact": len(earlier), "held_clocks": offered.signal_at.nunique()})
        for method in METHODS:
            for timing, selected in (("fixed_2025", fixed[method]), ("monthly_other_calendars", fit(earlier, method))):
                recorded.setdefault(f"{timing}/{method}", []).append(score(offered, selected, method))
    return {name: pd.concat(rows).sort_values(REF.KEYS) for name, rows in recorded.items()}, audit


def position_summary(rows):
    fixed = BASE.performance(rows.assign(net_pct=rows.incumbent_net, direction_hit=rows.incumbent_price_hit))
    trial = BASE.performance(rows)
    return {"reference": fixed, "trial": trial, "same_instrument_signals": len(rows), "changed_direction": int(rows.verdict.ne(rows.incumbent_side).sum()),
            "more_correct_directions": trial["gross_direction_hits"] - fixed["gross_direction_hits"],
            "net_delta_pct_points": float(rows.net_pct.sum() - rows.incumbent_net.sum()),
            "losses_avoided": int(rows.incumbent_net.le(0.).sum() - rows.net_pct.le(0.).sum())}


def matched_admissions(trial, fixed):
    groups = ["block_start", "market_regime", "verdict"]
    quotas = fixed.groupby(groups).size().rename("budget")
    ranked = trial.sort_values(["probability", "signal_at", "contract"], ascending=[False, True, True]).join(quotas, on=groups)
    comparable = ranked.loc[ranked.groupby(groups).cumcount().lt(ranked.budget)]
    control = BASE.take_budget(fixed, comparable, "initial_score")
    omitted = context.nomination.extremes.monthly.paired_month_omissions(comparable, control)
    return {"trial": BASE.performance(comparable), "raw_same_counts": BASE.performance(control), "matched_trades_per_arm": len(control),
            "unmatched_trial_trades": len(trial) - len(comparable), "net_delta_pct_points": float(comparable.net_pct.sum() - control.net_pct.sum()),
            "losses_avoided": int(control.net_pct.le(0.).sum() - comparable.net_pct.le(0.).sum()),
            "more_correct_directions": int(comparable.direction_hit.sum() - control.direction_hit.sum()), "omit_each_month": omitted}


def summarize(panel):
    leaders = panel.sort_values(["probability", "signal_at", "contract"], ascending=[False, True, True]).drop_duplicates(["signal_at", "verdict"])
    paired, admissions = {}, {}
    for side in cross.SIDES:
        paired[side], admissions[side] = {}, {}
        for state in ("all", *REGIMES):
            def cell(rows):
                return rows if state == "all" else rows.loc[rows.market_regime.eq(state)]

            records = cell(panel.loc[panel.incumbent_side.eq(side)])
            changed = records.loc[records.verdict.ne(records.incumbent_side)]
            paired[side][state] = {**position_summary(records), "changed_only": position_summary(changed)}
            selected = cell(leaders.loc[leaders.verdict.eq(side)])
            absolute = BASE.history.evaluate(selected, side, TARGET)
            reference = records.assign(verdict=records.incumbent_side, net_pct=records.incumbent_net, direction_hit=records.incumbent_price_hit)
            counts = matched_admissions(selected.loc[selected.probability.ge(TARGET)], reference)
            admissions[side][state] = {"at_55": absolute, "same_count": counts, "passes": bool(absolute["passes"] and not counts["unmatched_trial_trades"]
                and counts["more_correct_directions"] > 0 and counts["losses_avoided"] > 0 and counts["net_delta_pct_points"] > 0.
                and all(row["net_delta_pct_points"] > 0. and row["losses_avoided"] > 0 for row in counts["omit_each_month"].values()))}
    return {"same_contract_4h": paired, "trade_policy": admissions, "forecast_contract_windows": len(panel)}


def paired_with_hourly(predictions):
    results = {}
    for timing in ("fixed_2025", "monthly_other_calendars"):
        fixed = predictions[f"{timing}/hourly"]
        for method in METHODS[1:]:
            key = f"{timing}/{method}"
            trial = predictions[key]
            if not trial[REF.KEYS].equals(fixed[REF.KEYS]):
                raise ValueError("Isolate the prefill inputs on the same exact price windows")
            comparison = trial.assign(incumbent_side=fixed.verdict, incumbent_net=fixed.net_pct, incumbent_price_hit=fixed.direction_hit)
            scopes = results[key] = {}
            for cohort, rows in comparison.groupby("cohort"):
                scopes[cohort] = {"overall": position_summary(rows)}
                for state in REGIMES:
                    scopes[cohort][state] = position_summary(rows.loc[rows.market_regime.eq(state)])
    return results


def main():
    book, settings, hashes = context.archivable_inputs()
    tape, observations, coverage, errors = prefill_book(book)
    print("Closed-minute coverage", coverage, flush=True)
    with threadpool_limits(limits=2):
        predictions, audit = walk(tape)
    results = {name: {cohort: summarize(rows) for cohort, rows in scored.groupby("cohort")} for name, scored in predictions.items()}
    fields = [*cross.FIELDS, "incumbent_side", "prefill_price_up", "prefill_price_down", "signed_strength"]
    forecasts = {name: cross.RECORD(rows, fields) for name, rows in predictions.items()}
    proof = {"forecasts": forecasts, "observations": observations, "fit_audit": audit}
    write_json(OUT, {**settings, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
                     "minute_coverage": coverage, "quote_archive_errors": errors, "results": results,
                     "same_contract_with_and_without_prefill": paired_with_hourly(predictions), "proof": proof,
                     "proof_sha256": STUDY.proof_hash(proof),
                     "scope": "Use the same preselected instruments, four-hour fill windows, fees and paid funding. Learn the realized price sign "
                              "first and cost clearance separately for both sides. Add only four fully closed minutes known at least one minute "
                              "before entry. Monthly fits exclude the entire validation calendar. Paired direction tests apply both forecasts to "
                              "the identical underlying price and funding receipts; policy comparisons retain the same monthly and regime counts."})
    for name, calendars in results.items():
        print(name, {calendar: {side: (row["all"]["changed_direction"], row["all"]["more_correct_directions"],
                                       round(row["all"]["net_delta_pct_points"], 2))
                                for side, row in case["same_contract_4h"].items()} for calendar, case in calendars.items()}, flush=True)


if __name__ == "__main__":
    main()
