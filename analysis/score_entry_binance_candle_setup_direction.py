"""Test setup-specific directional evidence on frozen four-hour Binance candidates."""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_net_policy_audit import TARGET, observed_target, score_win_order
from simulation_review import write_json


TWO = pair.two
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_setup_direction.json")
SETUP = "is_relative_reversal"
LEGS = ("setup_first_leg", "setup_second_leg")
SETUPS = ("close_breakout", "relative_reversal")
SHRINKAGE_WINDOWS = 80.
MIN_SAMPLES_LEAF = 20
SETUP_FIELDS = [field for field in pair.DIRECTION if field != "relative4"] + [SETUP, *LEGS]
MONOTONIC = (*strength.ALL_CONSTRAINTS, *LEGS)
VARIANTS = ("aligned_control", "pooled_setup_strength", "specialized_setup_strength")


def setup_strength(rows):
    if not rows.setup.isin(SETUPS).all():
        raise ValueError("Each quoted signal must have a known candle setup")
    reversal = rows.setup.eq(SETUPS[1])
    leg1 = rows.turn.where(reversal, rows.breakout)
    leg2 = (-rows.previous_relative).where(reversal, rows.relative4)
    if not np.allclose(leg1 + leg2, rows.signal_strength, rtol=0, atol=1e-10):
        raise ValueError("The two setup inputs must reproduce the source signal strength")
    return rows.assign(**{SETUP: reversal.astype(int), LEGS[0]: leg1, LEGS[1]: leg2})


class SetupDirection:
    """Fit a pooled estimator and optionally shrink local estimates toward it."""

    def __init__(self, specialize):
        self.specialize = specialize

    def classifier(self):
        return HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=6, min_samples_leaf=MIN_SAMPLES_LEAF,
                                              learning_rate=.05, l2_regularization=8., early_stopping=False, random_state=0,
                                              monotonic_cst={field: 1 for field in MONOTONIC})

    def fit(self, features, target, sample_weight):
        self.global_model = self.classifier().fit(features, target, sample_weight=sample_weight)
        self.specialists, self.evidence = {}, {}
        for value, name in enumerate(SETUPS):
            local = features[SETUP].eq(value)
            outcomes = target.loc[local]
            mass = float(sample_weight.loc[local].sum())
            weight = 0.
            if self.specialize and outcomes.sum() >= MIN_SAMPLES_LEAF and (~outcomes).sum() >= MIN_SAMPLES_LEAF:
                weight = mass / (mass + SHRINKAGE_WINDOWS)
                estimator = self.classifier().fit(features.loc[local], outcomes, sample_weight=sample_weight.loc[local])
                self.specialists[value] = estimator, weight
            self.evidence[name] = {"prior_cost_sized_candidates": len(outcomes), "native_wins": int(outcomes.sum()),
                                   "window_weight": mass, "specialized_fraction": weight}
        return self

    def predict_proba(self, features):
        probabilities = self.global_model.predict_proba(features)
        for value, (estimator, weight) in self.specialists.items():
            local = features[SETUP].eq(value).to_numpy()
            if local.any():
                probabilities[local] = (1 - weight) * probabilities[local] + weight * estimator.predict_proba(features.loc[local])
        return probabilities


def period(ticker, clock, beginning, cutoff, end, variant):
    tape = ticker.loc[ticker.signal_at.ge(beginning) & ticker.signal_at.lt(end)]
    hours = clock.loc[clock.signal_at.ge(beginning) & clock.signal_at.lt(end)]
    inputs = strength.MODELS["aligned_strength"].copy()
    probes = strength.STRENGTH_PROBES
    model = None
    if variant != "aligned_control":
        model = SetupDirection(specialize=variant == "specialized_setup_strength")
        inputs.update(direction_fields=SETUP_FIELDS, monotonic_fields=MONOTONIC, direction_model=model)
        probes = probes + tuple((field, .15) for field in LEGS)
    priced, _, fit = pair.fit_and_score(tape, hours, cutoff, strength_probes=probes, **inputs)
    if any(test["native_decreased"] or test["reverse_increased"] for test in fit["full_score_strength_probes"].values()):
        raise ValueError("Stronger evidence for a setup must preserve the chosen-side probability ordering")
    return (guards.add_wick(pair.choose_action(priced, reverse=True)),
            {**fit, "forecast_begin_kst": cutoff.isoformat(), "setup_fit": model.evidence if model is not None else None})


def compare(ticker, clock, year, preceding):
    start = pd.Timestamp(year, 1, 1)
    jan, july, end = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6), start + pd.DateOffset(years=1)
    fits, seeds, offers, reports, approved = {}, {}, {}, {}, {}
    for variant in VARIANTS:
        h2, training = period(ticker, clock, jan, july, start, variant)
        forward, holdout = period(ticker, clock, jan, start, end, variant)
        seeds[variant] = h2.loc[h2.complete_at.lt(start)]
        offers[variant] = forward
        fits[variant] = {"prior_initial_fit": training, "holdout_fit": holdout}
    control = offers["aligned_control"]
    slots = pair.EXECUTION.DISJOINT(control)
    wick = guards.wick_rule(seeds["aligned_control"])
    for variant, future in offers.items():
        if not future.index.equals(control.index):
            raise ValueError("Each setup variant must score the same quoted candidate clocks")
        seed = seeds[variant]
        earlier = preceding[variant].loc[preceding[variant].signal_at.lt(july)] if variant in preceding else seed.iloc[:0]
        ledger = pd.concat([earlier, seed, future])
        if not ledger.index.is_unique:
            raise ValueError("Adaptive calibration must contain unique prior forecasts")
        monthly, audits = pooled.pooled_monthly(ledger, future)
        cases = {"fixed_55": future.loc[future.probability.ge(TARGET)], "fixed_55_and_wick": ranges.apply(future, wick),
                 "monthly_regime_evidence": monthly}
        if any(rows.probability.lt(TARGET).any() for rows in cases.values()):
            raise ValueError("The comparison must preserve the 55% win probability floor")
        same = future.loc[slots.index]
        reports[variant] = {"fits": fits[variant], "monthly_audit": audits,
                            "same_slots": {**observed_target(same.net_pct), "direction_changes": int(same.verdict.ne(slots.verdict).sum()),
                                           "ticker_changes": int(same.ticker.ne(slots.ticker).sum()),
                                           "score_order": score_win_order(same, "probability", strength.COMPARABLE)},
                            "policies": {label: {**pair.policy_summary(rows),
                                                 "fills_by_setup": {name: observed_target(group.net_pct) for name, group
                                                                    in pair.EXECUTION.DISJOINT(rows).groupby("setup")}}
                                         for label, rows in cases.items()}}
        approved[variant] = cases
    return ({"clocks": len(control), "latest_signal_kst": control.signal_at.max().isoformat(),
             "same_control_slots": len(slots), "wick_rule": wick, "models": reports}, offers, approved)


def main():
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage, preceding, fills = {}, {}, {}, {}
    for load, options, years in sources:
        candidates, _ = load(**options)
        quoted, coverage[load.__name__] = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(setup_strength(quoted))
        for year in years:
            report, preceding, approved = compare(ticker, clock, year, preceding)
            results[str(year)] = report
            for name, strategies in approved.items():
                for label, rows in strategies.items():
                    fills.setdefault(name, {}).setdefault(label, []).append(rows)
            print(year, {name: {label: (metrics["one_position"]["n"], metrics["one_position"]["wins"],
                                        round(metrics["one_position"]["sum_net_pct"], 2))
                                for label, metrics in variant["policies"].items()}
                         for name, variant in report["models"].items()}, flush=True)
    aggregate = {variant: {label: pair.policy_summary(pd.concat(parts)) for label, parts in policies.items()}
                 for variant, policies in fills.items()}
    write_json(OUTPUT, {"stage": "two_leg_setup_strength_and_partial_pooling", "results": results, "all_years": aggregate,
                        "sources": coverage, "win_floor": TARGET, "specialist_shrinkage_windows": SHRINKAGE_WINDOWS,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "protocol": ("Keep the same cost-sized movement model. For each setup, supply both directional components "
                                     "of the existing strength score and constrain each component to nondecreasing native-direction "
                                     "probability. Compare this pooled classifier with local setup estimates mixed toward the pooled "
                                     "score using earlier window weights. Each specialist needs at least 20 settled candidates of "
                                     "each direction. Train through preceding periods only. Compare the same clocks, one-position "
                                     "fills, 55% floor, and frozen optional wick cap. Monthly evidence uses only earlier settlements.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
