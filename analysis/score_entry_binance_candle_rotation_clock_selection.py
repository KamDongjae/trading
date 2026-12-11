"""Test a four-hour entry filter at the decision-clock level."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_market_transition as transition
import score_entry_binance_candle_rotation_cost_audit as costs
import score_entry_binance_candle_rotation_dense_training as dense
import score_entry_binance_candle_rotation_payoff_ranking as payoff
import score_entry_binance_candle_rotation_probability as model
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


AUDIT = model.AUDIT
OUT = model.OUT.with_stem("score_entry_binance_candle_rotation_clock_selection")
MODES = ("original_probability", "direct_clock_score", "opportunity_and_choice_score")


def clock_book(probabilities):
    if not probabilities.known.all():
        raise ValueError("The opportunity ceiling needs exact funding for both directions of every offered contract")
    offers = model.actions(probabilities)
    chosen = model.allocate(offers)
    earlier = probabilities.groupby("signal_at").p_neither.min().rsub(1.)
    book = chosen.join(earlier.rename("movement_ceiling_seed"), on="signal_at", validate="one_to_one")
    maxima = offers.groupby("signal_at").net_pct.max()
    best_contract = offers.groupby(["signal_at", "contract"]).net_pct.max()
    best_side = offers.groupby(["signal_at", "verdict"]).net_pct.max()
    book = book.join(maxima.rename("best_available_net_pct"), on="signal_at", validate="one_to_one")
    book = book.join(best_contract.rename("best_selected_contract_pct"), on=["signal_at", "contract"], validate="one_to_one")
    book = book.join(best_side.rename("best_selected_side_pct"), on=["signal_at", "verdict"], validate="one_to_one")
    labels = np.select([book.net_pct.gt(0.), book.best_selected_contract_pct.gt(0.), book.best_selected_side_pct.gt(0.),
                        book.best_available_net_pct.gt(0.)], ["selected_win", "other_side_same_contract", "other_contract_same_side",
                                                              "other_contract_and_side"], default="no_profitable_action")
    prior = book.movement_ceiling_seed.clip(.025, .975)
    conditional = (book.probability / prior).clip(.025, .975)
    return book.assign(actual=book.net_pct.gt(0.), any_profitable=book.best_available_net_pct.gt(0.),
                       realized_disposition=labels, opening_probability=book.probability,
                       movement_prior=prior, direction_prior=conditional)


def ceilings(rows):
    counts = rows.realized_disposition.value_counts().to_dict()
    oracle = AUDIT.quality(rows.assign(net_pct=rows.best_available_net_pct))["verified"]
    book = AUDIT.quality(rows)["verified"]
    return {"positions": len(rows), "fixed_choice": book, "best_in_hindsight": oracle, "outcome_breakdown": counts}


def fit_and_score(earlier, offered, field, target, values, *, context):
    # The common calibrated movement head also fits the selected-action and opportunity labels.
    training = earlier.assign(moved=earlier[target], movement_prior=earlier[field])
    future = offered.assign(movement_prior=offered[field])
    terms, details = model.fit(training, "moved", context)
    matrix = model.design(future, "moved", context)
    values[field] = details
    return pd.Series(expit(matrix.to_numpy() @ terms), index=offered.index)


def clock_scores(book):
    plans = {name: [] for name in MODES}
    receipts = []
    with threadpool_limits(limits=1):
        for month, offers in book.groupby("block_start", sort=True):
            history = AUDIT.recent(book, month).copy()
            # Preserve the selected-action probability as the neutral fallback and clamp the numerical logit inputs.
            history["direct_seed"] = history.opening_probability.clip(.025, .975)
            offers = offers.assign(direct_seed=offers.opening_probability.clip(.025, .975))
            fits = {}
            direct = fit_and_score(history, offers, "direct_seed", "actual", fits, context=True)
            opportunity = fit_and_score(history, offers, "movement_prior", "any_profitable", fits, context=True)
            conditional = fit_and_score(history.loc[history.any_profitable], offers, "direction_prior", "actual", fits, context=False)
            selected = opportunity * conditional
            if not (selected.le(opportunity).all() and selected.between(0., 1.).all()):
                raise ValueError("A selected-action win cannot be more likely than a profitable opportunity on its clock")
            plans[MODES[0]].append(offers.assign(forecast=offers.opening_probability, probability=offers.opening_probability))
            plans[MODES[1]].append(offers.assign(forecast=direct, probability=direct))
            plans[MODES[2]].append(offers.assign(forecast=selected, probability=selected, estimated_opportunity=opportunity))
            receipts.append({"month_kst": month.isoformat(), "fits": fits})
    return {name: pd.concat(parts).sort_index() for name, parts in plans.items()}, receipts


def matched_count(reference, selected):
    lookup = selected.index
    return transition.same_count(reference, "qualifying", filter_rule=lambda rows, _: rows.loc[rows.index.isin(lookup)])


def evaluate(arms):
    reference = arms[MODES[0]]
    result = {}
    for mode, rows in arms.items():
        if not rows[["signal_at", "verdict", "contract"]].equals(reference[["signal_at", "verdict", "contract"]]):
            raise ValueError("An entry filter must preserve the original choice at each clock")
        selected, receipts = model.adaptive(rows)
        years = {}
        for year, cohort in rows.groupby(rows.signal_at.dt.year):
            baseline = reference.loc[reference.signal_at.dt.year.eq(year)]
            proposed = cohort.loc[cohort.probability.ge(TARGET)]
            forecasts = cohort.probability - cohort.actual.astype(float)
            record = {"clock_count": len(cohort), "selected_action_brier": float(forecasts.pow(2).mean()),
                      "score_order": score_win_order(cohort, "probability", ("block_start", "market_regime", "verdict")),
                      "fixed_above_55": costs.robust(proposed), "fixed_above_55_equal_count": matched_count(baseline, proposed)}
            if "estimated_opportunity" in cohort:
                record["opportunity_brier"] = float((cohort.estimated_opportunity - cohort.any_profitable.astype(float)).pow(2).mean())
            years[str(year)] = record
        real = reference.loc[reference.signal_at.ge(model.HOLDOUT)]
        result[mode] = {"annual": years, "adaptive_holdout": costs.robust(selected),
                        "adaptive_same_count": matched_count(real, selected), "threshold_decisions": receipts}
    return result


def main(args):
    snapshot = joblib.load(args.study_panel)
    source = args.dense_report.read_bytes()
    prior = json.loads(source)
    refs = snapshot["references"]
    if (refs != prior["references"]
            or (prior["hold_minutes"], prior["entry_delay_minutes"], prior["fee_per_side"], prior["slippage_per_side"])
            != (240, 5, AUDIT.FEE, AUDIT.SLIP)):
        raise ValueError("The clock-level study must start from the exact earlier costs and signals")
    tape = model.panel(snapshot["books"])
    history, _ = payoff.proxy_sample(args, tape, refs)
    estimates, _ = dense.train_proxy(history, tape)
    book = clock_book(estimates)
    deployed_control = AUDIT.quality(book.loc[book.signal_at.dt.year.eq(model.HOLDOUT.year)])["verified"]
    known = prior["results"][dense.PROXY]["annual"][str(model.HOLDOUT.year)]["forced_same_clocks"]["verified"]
    if (deployed_control["wins"] != known["wins"]
            or not np.isclose(deployed_control["sum_net_pct"], known["sum_net_pct"], atol=1e-10, rtol=0.)):
        raise ValueError("The original choice payoff no longer matches the last dense probability study")
    periods = {}
    for year, group in book.groupby(book.signal_at.dt.year):
        periods[str(year)] = {"all": ceilings(group),
                             "by_regime": {state: ceilings(part) for state, part in group.groupby("market_regime")}}
    scored, fits = clock_scores(book)
    result = evaluate(scored)
    write_json(OUT, {"references": refs, "source_dense_sha256": sha256(source).hexdigest(), "fee_per_side": AUDIT.FEE,
                     "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "retrospective_feasibility": periods, "clock_score_fits": fits, "clock_selection": result,
                     "protocol": ("Keep the conventionally selected contract, side and execution time fixed. Retrospectively "
                                  "measure which alternatives could have paid costs, then keep those outcome labels out of the "
                                  "current forecast. Train direct selection scores and a factored opportunity/choice score with "
                                  "only earlier funded outcomes. Compare the same number of trades in each month, market "
                                  "regime and side, and choose adaptive cutoffs from earlier out-of-time predictions.")})
    print("Adaptive trades", {k: (v["adaptive_holdout"]["result"]["verified"]["n"], v["adaptive_holdout"]["result"]["verified"]["wins"])
                              for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--hourly-panel", type=Path)
    parser.add_argument("--dense-report", type=Path, default=dense.OUTPUT)
    main(parser.parse_args())
