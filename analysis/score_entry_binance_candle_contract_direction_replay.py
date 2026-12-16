"""Test whether a contract's previous direction errors transfer to later four-hour trades."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import score_entry_binance_candle_payoff_weighted_direction as previous
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, REPLAY, refit = previous.REF, previous.STUDY, previous.REPLAY, previous.refit
OUT = previous.OUT.with_stem("score_entry_binance_candle_contract_direction_replay")
REGISTERED = previous.REGISTERED
ADJUSTED = "contract_direction"
POOLED = "pooled_direction"
METHODS = (REGISTERED, POOLED, ADJUSTED)
CONTRACT_PENALTY = 8.
RANGE_ARCHIVE = OUT.with_stem("score_entry_binance_candle_range_positioning_confirmation")


def contract_adjustments(known, base):
    sample = known.assign(base=base, weight=weighted_windows(known), went_up=known.price_sign.gt(0.))
    corrections = {}
    for contract, group in sample.groupby("contract"):
        odds = group.base.to_numpy()
        weights = group.weight.to_numpy()
        label = group.went_up.to_numpy()
        shift = 0.
        for _ in range(20):
            fitted = expit(odds + shift)
            gradient = weights @ (fitted - label) + CONTRACT_PENALTY * shift
            curvature = weights @ (fitted * (1. - fitted)) + CONTRACT_PENALTY
            step = gradient / curvature
            shift -= step
            if abs(step) < 1.e-10:
                break
        else:
            raise ValueError(f"The earlier direction correction did not converge for {contract}")
        corrections[contract] = float(shift)
    return corrections


def fit_and_score(known, offered, cutoff):
    ready = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    if not ready.lt(cutoff).all() or not offered.signal_at.ge(cutoff).all():
        raise ValueError("A direction forecast can use only trades settled before its fixed cutoff")
    sample = known.loc[known.price_sign.ne(0.)]
    if sample.price_sign.value_counts().reindex([-1., 1.], fill_value=0).min() < MIN_CALIBRATION:
        raise ValueError("The pooled control needs earlier outcomes in both price directions")
    model = previous.BASE.regularized_adjustment(sample, sample.price_sign.gt(0.), "original_up_nonflat", "fixed_slope",
        design_matrix=previous.confidence.direction_design)
    offsets = contract_adjustments(sample, logit(pooled(sample, model).clip(1.e-4, 1. - 1.e-4)))
    raw = pooled(offered, model)
    shift = offered.contract.map(offsets).fillna(0.)
    refitted = expit(logit(raw.clip(1.e-4, 1. - 1.e-4)) + shift)
    costs = previous.confidence.fit_costs(sample)
    forecasts = {name: previous.forecast(offered, rates, costs, np.zeros(2))
                 for name, rates in ((POOLED, raw), (ADJUSTED, refitted))}
    return forecasts, {"training_positions": len(sample), "contracts_seen": len(offsets),
        "held_positions": len(offered), "held_positions_with_contract_history": int(offered.contract.isin(offsets).sum()),
        "last_receipt_available_kst": ready.max().isoformat(), "offsets": offsets}


def pooled(rows, coefficients):
    design = previous.confidence.direction_design(rows, "fixed_slope")
    return expit(logit(rows.original_up_nonflat.clip(1.e-4, 1. - 1.e-4)) + design @ coefficients)


def compare(fixed, trial, *, remove_best_contract=False):
    proof = refit.comparison(fixed, trial)
    if remove_best_contract and len(trial):
        largest = trial.groupby("contract").net_pct.sum().idxmax()
        proof["best_trial_contract"] = str(largest)
        proof["without_best_trial_contract"] = observed_target(trial.loc[trial.contract.ne(largest), "net_pct"])
        proof["passes_with_contract_concentration_check"] = bool(proof["passes"] and
            proof["without_best_trial_contract"]["meets_55_and_positive_net_in_this_sample"])
    return proof


def rank_at_original_budget(original, trial):
    # This diagnostic uses the original realized capacity for each cell; 55-point replay below does not.
    return REPLAY.matched_entries(original, trial, strata=REPLAY.GROUPS, trial_cut=0.)


def comparisons(held, models, seen):
    panels = {"all": held, **dict(refit.scopes(held)),
        "contract_with_history": held.loc[held.contract.isin(seen)],
        "contract_without_history": held.loc[~held.contract.isin(seen)]}
    for name, rows in held.groupby("cohort"):
        panels[f"calendar/{name}"] = rows
    result = {}
    for name, control in panels.items():
        native = REPLAY.entries(control)
        baseline = models[POOLED].loc[control.index]
        result[name] = {}
        for method, rows in models.items():
            trial = rows.loc[control.index]
            at_floor = REPLAY.entries(trial)
            result[name][method] = {"directions": refit.direction_stats(trial), "at_55": refit.direction_stats(at_floor),
                "same_original_55_clocks": compare(native, trial.loc[native.index], remove_best_contract=True),
                "same_count_at_55": compare(*REPLAY.matched_entries(control, trial, strata=REPLAY.GROUPS),
                                            remove_best_contract=True),
                "same_count_vs_pooled_at_55": compare(*REPLAY.matched_entries(baseline, trial, strata=REPLAY.GROUPS),
                                                     remove_best_contract=True),
                "same_original_budget_rank_diagnostic": compare(*rank_at_original_budget(control, trial),
                                                                 remove_best_contract=True)}
    return result


def transfer_book(held, terms, archive, regime):
    raw = archive.read_bytes()
    source = json.loads(raw)
    plan = source["plan"]
    if (source["status"] != "historical_validation" or any(source[key] != value for key, value in terms.items())
            or STUDY.proof_hash(plan) != source["seal_sha256"] or source["funding_coverage"]["missing_exact"]):
        raise ValueError("The transfer calendar needs verified forecasts, quotes and identical costs")
    clock = REF.PARSE(pd.DataFrame(plan["clocks"])).sort_values("timestamp")
    nominations = plan["nominees"] if "nominees" in plan else plan["forecasts"]["registered"]
    offers = REF.PARSE(pd.DataFrame(nominations))
    if not offers.signal_at.isin(clock.signal_at).all() or not offers.market_regime.eq(regime).all():
        raise ValueError("Use only the reserved nominations for the selected regime")
    free = REF.TOP.balanced.without_overlap(clock, held[REF.WINDOW])
    offered = (offers.loc[offers.signal_at.isin(free.signal_at)]
               .sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
               .drop_duplicates("signal_at").reset_index(drop=True))
    if not len(offered) or clock.timestamp.shift(-1).lt(clock.complete_at).any():
        raise ValueError("The transfer book must contain separate four-hour holds")
    offered = REPLAY.attach_prior(offered)
    direction = offered.price_up_probability.where(offered.verdict.eq("LONG"), offered.price_down_probability)
    if not direction.gt(0.).all() or not offered.probability.between(0., direction + 1.e-10).all():
        raise ValueError("The archived cost hurdle must agree with the underlying price forecast")
    offered["original_hurdle"] = offered.probability.div(direction).clip(0., 1.)
    offered["flat_probability"] = offered.original_flat
    offered["signed_strength"] = offered.price_up_probability - offered.price_down_probability
    quotes = refit.cross.depth.leaders.receipt_rows(source["new_exact_receipts"])
    priced = offered.join(quotes.set_index(REF.KEYS), on=REF.KEYS, validate="one_to_one")
    if priced[["price_sign", "long_net_pct", "short_net_pct"]].isna().any(axis=None):
        raise ValueError("Every additional forecast needs both funded outcomes")
    return offered, priced, {"source_sha256": sha256(raw).hexdigest(), "reserved_clocks": len(clock),
                             "overlapping_clocks_removed": len(clock) - len(free), "additional_exact_nominees": len(priced)}


def range_transfer(known, held, terms, previous_fit):
    offered, priced, archive = transfer_book(held, terms, RANGE_ARCHIVE, "range")
    forecasts, fit = fit_and_score(known, offered, REF.START)
    if fit["offsets"] != previous_fit["offsets"]:
        raise ValueError("The transfer may not refit the original rule")
    settled = {method: previous.settle(priced, rows) for method, rows in {REGISTERED: offered, **forecasts}.items()}
    checked = comparisons(settled[REGISTERED], settled, fit["offsets"])
    return {**archive, "comparisons": {name: checked[name] for name in ("all", "range/LONG", "range/SHORT")}}


def main():
    known, held, terms, sources = previous.inputs()
    earlier, audits = {method: [] for method in METHODS}, {}
    available = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    for cutoff, offers in known.loc[known.signal_at.ge(previous.FIRST_VALIDATION)].groupby("block_start", sort=True):
        eligible = known.loc[available.lt(cutoff)]
        rated, audits[cutoff.isoformat()] = fit_and_score(eligible, offers, cutoff)
        earlier[REGISTERED].append(offers)
        for method, rows in rated.items():
            earlier[method].append(previous.settle(offers, rows))
    forecasts, final = fit_and_score(known, held, REF.START)
    models = {REGISTERED: held, **{method: previous.settle(held, rows) for method, rows in forecasts.items()}}
    checked = comparisons(held, models, final["offsets"])
    transfer = range_transfer(known, held, terms, final)
    cohort = "contract_direction_earlier_receipts_only"
    native = pd.concat([*earlier[REGISTERED], held], ignore_index=True)
    frames = {}
    for method in METHODS:
        scored = pd.concat([*earlier[method], models[method]], ignore_index=True).assign(cohort=cohort)
        frames[method] = REPLAY.admission_frames(native, scored)
    replay = refit.ARCHIVE.observe(frames, cohort, cross_calendar=False)
    fields = [*REF.KEYS, "verdict", "probability", "signed_strength", *refit.PROBABILITIES]
    plan = {method: refit.cross.RECORD(rows, fields) for method, rows in forecasts.items()}
    evidence = {"held_clocks": len(held), "comparisons": checked, "range_transfer": transfer, "six_hour_review": replay}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": {**sources, RANGE_ARCHIVE.name: transfer["source_sha256"]},
        "contract_penalty": CONTRACT_PENALTY, "chronological_2025": audits, "final_fit": final,
        "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
        "scope": "Estimate a fixed, strongly regularized log-odds correction per nomination contract from only earlier exact "
                 "price-direction outcomes beyond the pooled direction model. Contracts without earlier outcomes use the pooled "
                 "forecast. Compare both models with identical cost heads, contracts, fee, slippage, funding and four-hour holds. "
                 "The original monthly capacity rank comparison is descriptive. The six-hour replay uses only matured receipts. "
                 "Reapply the same fit and 55-point floor to a separately reserved range calendar after removing overlapping holds."})
    print("Historical 2026 clocks:", len(held), "; with earlier contract outcomes:", final["held_positions_with_contract_history"], flush=True)
    for method, row in checked["all"].items():
        paid = row["at_55"]["funded"]
        print(method, row["directions"]["hits"], "direction hits;", paid["wins"], "/", paid["n"],
              "paid wins at 55;", round(paid["sum_net_pct"], 2), "pp", flush=True)


if __name__ == "__main__":
    main()
