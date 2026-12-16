"""Check whether other liquid contracts' price forecasts improve an exact-funded nominee."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_cross_section_extreme_2026 as extremes
from score_entry_net_policy_audit import STATES, TARGET, kst_now
from simulation_review import write_json


BASE, cross, REF, STUDY = extremes.BASE, extremes.cross, extremes.REF, extremes.STUDY
OUT = cross.OUT.with_stem("score_entry_binance_candle_cross_section_peer_direction")
PEERS = ("peer_agreement", "peer_margin", "peer_contract_count")
METHODS = ("paid_baseline", "peer_direction", "peer_direction_and_cost")


def peer_features(rated):
    count = rated.groupby("signal_at").contract.transform("size") - 1
    long = rated.verdict.eq("LONG")
    long_peers = long.groupby(rated.signal_at).transform("sum") - long
    signed_margin = rated.price_up_probability - rated.price_down_probability
    market_margin = signed_margin.groupby(rated.signal_at).transform("sum") - signed_margin
    available = count.gt(0)
    agreement = long_peers.where(long, count - long_peers).div(count.where(available))
    edge = (market_margin * np.where(long, 1., -1.)).div(count.where(available))
    return rated.assign(peer_agreement=agreement, peer_margin=edge, peer_contract_count=count)


def make_tapes(earlier, later, quotes, leaders, paid, tail, fitted):
    historic = {side: rows.loc[rows.probability.ge(BASE.FLOOR)] for side, rows in BASE.history.check_plan(earlier).items()}
    regular = pd.concat([REF.PARSE(pd.DataFrame(row["wide"])) for row in later["plan"].values()], ignore_index=True)
    regular = regular.loc[regular.cohort.eq(REF.SEPARATE) & regular.probability.ge(BASE.FLOOR)]
    added = REF.PARSE(pd.DataFrame(tail["plan"][extremes.METHODS[0]]))
    added = added.loc[added.probability.ge(BASE.FLOOR)]
    fixed = pd.concat([*historic.values(), regular, added], ignore_index=True)
    clocks = fixed[[*REF.CLOCK, "cohort"]].drop_duplicates()
    if not clocks.signal_at.is_unique or fixed.duplicated(REF.KEYS).any():
        raise ValueError("Every historical peer vote needs one original clock and exact contract")
    market = STUDY.PAYOFF.funded.market_history(kst_now(), start=cross.START)
    quotes_in_pool = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK], since=cross.VALIDATION,
                                                supplemental=cross.measurements)
    shaped = cross.design(quotes_in_pool, market).drop(columns="cohort").merge(clocks[["signal_at", "cohort"]], on="signal_at", validate="many_to_one")
    rated = peer_features(cross.rate_candidates(fitted["raw_models"], shaped))
    identified = fixed.merge(rated, on=REF.KEYS, how="left", suffixes=("", "_replay"), validate="one_to_one")
    evidence = ["probability", "price_up_probability", "price_down_probability"]
    if (not np.allclose(identified[evidence], identified[[f"{key}_replay" for key in evidence]], atol=1.e-10, rtol=0.)
            or not identified.verdict.eq(identified.verdict_replay).all()):
        raise ValueError("Peer statistics must reproduce the exact previously sealed candidate and raw scores")
    prior, held = BASE.combined_books(earlier, later, quotes, leaders, historic, paid, additional_later=added,
                                     extra_receipts=tail["new_exact_receipts"], extra_fields=PEERS, prepared_features=rated)
    return prior, held, {"universe_contract_windows": len(rated), "score_clocks": len(clocks),
                         "peer_counts_min": int(identified.peer_contract_count.min()), "peer_counts_max": int(identified.peer_contract_count.max())}


def peer_design(rows, use_volatility):
    return np.column_stack([BASE.design(rows, use_volatility),
                            2. * rows.peer_agreement - 1., np.tanh(rows.peer_margin / .25)])


def forecast(known, offered):
    correct = known.loc[known.direction_hit]
    original = BASE.fit_adjustments(known, registration.METHOD)
    dir_fit = BASE.regularized_adjustment(known, known.direction_hit, "original_direction", True, design_matrix=peer_design)
    cost_fit = BASE.regularized_adjustment(correct, correct.net_pct.gt(0.), "original_hurdle", True, design_matrix=peer_design)
    x = peer_design(offered, True)
    probability = expit(logit(offered.original_direction.clip(1.e-4, 1.-1.e-4)) + x @ dir_fit)
    old = BASE.apply_adjustments(original, offered, registration.METHOD)
    updated_hurdle = expit(logit(offered.original_hurdle.clip(1.e-4, 1.-1.e-4)) + x @ cost_fit)
    return {METHODS[0]: old, METHODS[1]: old.assign(direction_probability=probability, probability=probability * old.clears_cost_given_direction),
            METHODS[2]: old.assign(direction_probability=probability, probability=probability * updated_hurdle,
                                   clears_cost_given_direction=updated_hurdle)}


def compare(reference, test):
    arms = {}
    for side in cross.SIDES:
        arms[side] = {}
        matched = reference.loc[reference.verdict.eq(side)]
        offered = test.loc[test.verdict.eq(side)]
        for state in ("all", *STATES):
            limits = matched if state == "all" else matched.loc[matched.market_regime.eq(state)]
            choices = offered if state == "all" else offered.loc[offered.market_regime.eq(state)]
            original_budget = limits.loc[limits.initial_score.ge(TARGET)]
            known, revised = (BASE.take_budget(rows, original_budget, "probability") for rows in (limits, choices))
            before, after = (BASE.performance(rows) for rows in (known, revised))
            pair = {"positions_per_arm": len(known), "fixed": before, "with_peers": after,
                    "net_delta_pct_points": after["funded"]["sum_net_pct"] - before["funded"]["sum_net_pct"],
                    "losses_avoided": after["funded"]["wins"] - before["funded"]["wins"],
                    "omit_each_month": extremes.monthly.paired_month_omissions(revised, known)}
            arms[side][state] = {"offered": len(choices), "at_55": BASE.performance(choices.loc[choices.probability.ge(TARGET)]),
                                 "fixed_at_55": BASE.performance(limits.loc[limits.probability.ge(TARGET)]), "matched": pair}
    return arms


def summarize(earlier, held):
    past, chronology = {name: [] for name in METHODS}, []
    for start, end in zip(BASE.FOLDS[:-1], BASE.FOLDS[1:], strict=True):
        train = earlier.loc[extremes.monthly.position_boundary(earlier, start)]
        test = earlier.loc[earlier.signal_at.ge(start) & extremes.monthly.position_boundary(earlier, end)]
        for name, estimates in forecast(train, test).items():
            past[name].append(estimates)
        chronology.append({"before_kst": start.isoformat(), "closed_by_kst": end.isoformat(), "training": len(train), "scored": len(test)})
    earlier_scored = {name: pd.concat(groups, ignore_index=True) for name, groups in past.items()}
    later = forecast(earlier, held)
    checks = {name: compare(earlier_scored[METHODS[0]], book) for name, book in earlier_scored.items() if name != METHODS[0]}
    independent = {}
    for cohort, reference in later[METHODS[0]].groupby("cohort", sort=True):
        independent[cohort] = {}
        for name in METHODS[1:]:
            scored = later[name].loc[later[name].cohort.eq(cohort)]
            independent[cohort][name] = {"comparisons": compare(reference, scored), "forecast_error": BASE.forecast_error(scored)}
            print(cohort, name, {side: state["all"]["matched"]["net_delta_pct_points"]
                                for side, state in independent[cohort][name]["comparisons"].items()}, flush=True)
    fields = [*BASE.FIELDS, *PEERS]
    records = {name: cross.RECORD(rows.sort_values(REF.KEYS), fields) for name, rows in later.items()}
    return {"prior_out_of_time": checks, "independent": independent, "chronology": chronology,
            "independent_scores": records, "scores_sha256": STUDY.proof_hash(records)}


def main():
    earlier, later, reference, leaders, hashes, settings = BASE.sources()
    funded_bytes, extreme_bytes = (path.read_bytes() for path in (BASE.OUT, extremes.OUT))
    paid, tail = map(json.loads, (funded_bytes, extreme_bytes))
    hashes = {**hashes, "funded_calibration_sha256": sha256(funded_bytes).hexdigest()}
    frozen = registration.load()
    if (paid["status"] != "historical_validation" or tail["status"] != "settled" or tail["sources"] != hashes
            or frozen is None or frozen["metadata"]["sources"] != hashes
            or STUDY.proof_hash({key: tail[key] for key in ("clocks", "plan")}) != tail["seal_sha256"]):
        raise ValueError("Use the same frozen broad candle model, exact funded archives and later cohorts")
    train, held, universe = make_tapes(earlier, later, reference, leaders, paid, tail, frozen)
    if not extremes.monthly.position_boundary(train, REF.START).all() or held.signal_at.min() < REF.START:
        raise ValueError("The 2026 outcomes must be separate from all fitted data")
    report = summarize(train, held)
    write_json(OUT, {**settings, **report, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "sources": {**hashes, "extreme_2026_sha256": sha256(extreme_bytes).hexdigest()}, "universe": universe,
                     "fit": {"mature_2025_contracts": len(train), "registered_model": frozen["metadata"]["revision"]},
                     "scope": "At each closed clock measure other contracts' forecast direction and margin without including the chosen "
                              "contract in its own peer statistics. Keep the same original USD-M nominees. Fit adjustments on 2025 "
                              "funded data only and compare with the fixed calibration on separate 2026 windows. Equal-count ranking "
                              "is diagnostic and does not bypass the absolute 55 score floor."})


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
