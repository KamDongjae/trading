"""Test whether learning the strength of the Binance price forecast improves four-hour directions."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_severity_direction_replay as replay
from score_entry_net_policy_audit import STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


ARCHIVE, PAID = replay.archive, replay.paid
BASE, REF, STUDY = PAID.BASE, PAID.REF, PAID.STUDY
OUTPUT = replay.OUT.with_stem("score_entry_binance_candle_direction_confidence")
REGIMES = tuple(state for state in STATES if state != "unknown")
VARIANTS = ("fixed_slope", "learned_slope", "regime_slopes")


def training_book():
    annual, _, _, _, hashes, _ = BASE.sources()
    raw = BASE.OUT.read_bytes()
    proof = json.loads(raw)
    selected = {side: rows.loc[rows.probability.ge(BASE.FLOOR)]
                for side, rows in BASE.history.check_plan(annual).items()}
    plan = {side: BASE.cross.RECORD(rows, BASE.cross.FIELDS) for side, rows in selected.items()}
    if (proof["status"] != "historical_validation" or proof["sources"] != hashes
            or proof["training_screen_floor"] != BASE.FLOOR or proof["funding_coverage"]["missing_exact"]
            or STUDY.proof_hash(plan) != proof["training_seal_sha256"]):
        raise ValueError("The 2025 fit needs all of the preselected, exactly funded nominees")
    prices = BASE.cross.depth.leaders.receipt_rows([*annual["new_exact_receipts"], *proof["new_exact_receipts"]])
    rows = pd.concat(selected.values(), ignore_index=True).merge(prices, on=REF.KEYS, how="left", validate="one_to_one")
    available = rows.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    if (rows[["long_net_pct", "short_net_pct", "price_sign"]].isna().any(axis=None) or not available.lt(REF.START).all()
            or not rows.signal_at.dt.year.eq(2025).all()):
        raise ValueError("Fit only from verified 2025 positions settled before the independent calendar")
    long = rows.verdict.eq("LONG")
    direction = rows.price_up_probability.where(long, rows.price_down_probability)
    rows = replay.attach_prior(rows.assign(original_hurdle=rows.probability.div(direction),
        net_pct=rows.long_net_pct.where(long, rows.short_net_pct), direction_hit=rows.price_sign.eq(np.where(long, 1, -1))))
    return rows, {BASE.OUT.name: sha256(raw).hexdigest(), BASE.history.OUT.name: hashes["cross_section_2025_exact_sha256"]}


def direction_design(rows, method):
    regimes = [rows.market_regime.eq(state).to_numpy(dtype=float) for state in REGIMES]
    features = [np.ones(len(rows)), *regimes]
    strength = logit(rows.original_up_nonflat.clip(1.e-4, 1. - 1.e-4))
    if method != "fixed_slope":
        features.append(strength)
    if method == "regime_slopes":
        features.extend(strength * indicator for indicator in regimes)
    return np.column_stack(features)


def fit_costs(nonflat):
    costs = {}
    for side, sign in (("LONG", 1), ("SHORT", -1)):
        correct = nonflat.loc[nonflat.price_sign.eq(sign)]
        won = correct[f"{side.lower()}_net_pct"].gt(0.)
        prior = float((won.sum() + 1.) / (len(won) + 2.))
        costs[side] = (BASE.regularized_adjustment(PAID.hurdle_inputs(correct, side, prior), won, "original_cost_clear", False,
                       design_matrix=lambda rows, _: direction_design(rows, "fixed_slope")), prior)
    return costs


def fit(known):
    nonflat = known.loc[known.price_sign.ne(0.)]
    direction = {name: BASE.regularized_adjustment(nonflat, nonflat.price_sign.gt(0.), "original_up_nonflat", False,
                 design_matrix=lambda rows, _: direction_design(rows, name)) for name in VARIANTS}
    return direction, fit_costs(nonflat)


def conditional_costs(held, costs):
    amounts = direction_design(held, "fixed_slope")
    hurdle = {}
    for side, (fit_cost, prior) in costs.items():
        anchor = PAID.hurdle_inputs(held, side, prior).original_cost_clear.clip(1.e-4, 1. - 1.e-4)
        hurdle[side] = expit(logit(anchor) + amounts @ fit_cost)
    return hurdle


def rate(held, fitted, *, price_design=direction_design):
    coefficients, costs = fitted
    hurdle = conditional_costs(held, costs)
    forecasts = {"registered": held}
    for name, fit_direction in coefficients.items():
        initial = logit(held.original_up_nonflat.clip(1.e-4, 1. - 1.e-4))
        conditional_up = expit(initial + price_design(held, name) @ fit_direction)
        up = (1. - held.original_flat) * conditional_up
        down = (1. - held.original_flat) * (1. - conditional_up)
        long = up.ge(down)
        forecasts[name] = held.assign(original_up_nonflat=conditional_up, verdict=np.where(long, "LONG", "SHORT"),
            probability=(up * hurdle["LONG"]).where(long, down * hurdle["SHORT"]),
            price_up_probability=up, price_down_probability=down, net_pct=held.long_net_pct.where(long, held.short_net_pct),
            direction_hit=held.price_sign.eq(np.where(long, 1, -1)))
    return forecasts


def summarize(scored, baseline, registered, *, baseline_name="fixed_slope"):
    priced = scored.loc[scored.price_sign.ne(0.)]
    admitted = replay.entries(scored)
    control, trial = replay.matched_entries(baseline, scored, strata=replay.GROUPS)
    fixed_entries = replay.entries(registered)
    revised_entries = scored.loc[fixed_entries.index]
    same_trades = replay.outcome(fixed_entries, revised_entries)
    same_trades.update(fixed_price_hits=int(fixed_entries.direction_hit.sum()), trial_price_hits=int(revised_entries.direction_hit.sum()))
    matched = replay.robust_comparison(control, trial)
    matched["price_hit_difference"] = int(trial.direction_hit.sum() - control.direction_hit.sum())
    return {"nominees": len(scored), "actual_direction_hits": int(scored.direction_hit.sum()),
            "changed_directions_vs_registered": int(scored.verdict.ne(registered.verdict).sum()),
            "price_brier_nonflat": float((priced.original_up_nonflat - priced.price_sign.gt(0.)).pow(2).mean()) if len(priced) else None,
            "admitted_at_55": observed_target(admitted.net_pct), "price_hits_at_55": int(admitted.direction_hit.sum()),
            f"matched_at_55_vs_{baseline_name}": matched,
            "same_registered_entries": same_trades}


def walk_2025_fit(known, held, predict):
    """Score 2025 out of time and freeze the final fit before the 2026 calendars."""
    walked, fit_timing = [], []
    available = known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    windows = [(when, rows) for when, rows in known.groupby("block_start", sort=True) if when.month >= 4]
    with threadpool_limits(limits=2):
        for cutoff, offered in [*windows, (REF.START, held)]:
            usable = known.loc[available.lt(cutoff)]
            if usable.empty or not offered.signal_at.ge(cutoff).all():
                raise ValueError("Each out-of-time forecast requires earlier settled training outcomes")
            fit_timing.append({"fit_before_kst": cutoff.isoformat(), "latest_receipt_kst": available.loc[usable.index].max().isoformat(),
                               "training_contracts": len(usable), "scored_contracts": len(offered)})
            walked.append(predict(usable, offered))
    return walked[-1], {name: pd.concat([fold[name] for fold in walked]).sort_index() for name in walked[-1]}, fit_timing


def main():
    known, sources = training_book()
    held, terms, _ = replay.source_rows()
    held = held.loc[held.signal_at.ge(REF.START)].copy()
    if held.empty or set(held.signal_at.dt.year) != {2026} or held.duplicated(REF.KEYS).any():
        raise ValueError("Compare on the original disjoint 2026 receipt calendars")
    with threadpool_limits(limits=2):
        fitted = fit(known)
        forecasts = rate(held, fitted)
    fixed = forecasts["fixed_slope"]
    scopes = {"all": held, **dict(tuple(held.groupby("cohort")))}
    scopes.update({f"regime/{state}": held.loc[held.market_regime.eq(state)] for state in REGIMES})
    for state in REGIMES:
        for side in ("LONG", "SHORT"):
            scopes[f"regime/{state}/original_{side.lower()}"] = held.loc[held.market_regime.eq(state) & held.verdict.eq(side)]
    outcomes = {name: {variant: summarize(table.loc[scope.index], fixed.loc[scope.index], scope)
                       for variant, table in forecasts.items()} for name, scope in scopes.items()}
    coefficients = fitted[0]
    pooled_slope = 1. + coefficients["learned_slope"][-1]
    regime_slope, *regime_adjustments = coefficients["regime_slopes"][-(len(REGIMES) + 1):]
    evidence = {"training": {"nominees": len(known), "calendar_cutoff_kst": REF.START.isoformat(),
                             "latest_receipt_kst": (known.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).max().isoformat(),
                             "original_score_floor": BASE.FLOOR},
                "fitted_log_odds_slopes": {"fixed": 1., "pooled": float(pooled_slope), "by_regime": {
                    state: float(1. + regime_slope + adjustment) for state, adjustment in zip(REGIMES, regime_adjustments, strict=True)}},
                "independent": outcomes}
    files = (ARCHIVE.OUT, ARCHIVE.rank.OUT, ARCHIVE.extension.OUT)
    write_json(OUTPUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": {**sources, **{path.name: sha256(path.read_bytes()).hexdigest() for path in files}},
        "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
        "scope": "Fit on preselected exact 2025 nominees and freeze direction and cost adjustments before 2026. "
                 "The learned variants use the same 2026 contracts, realized funding, fees and slippage and the same conditional cost heads. "
                 "Compare fixed and learned reliability of signed price probabilities, overall and by market regime. "
                 "At 55 score points compare equal counts by month, regime and predicted side. Separately force the original entries "
                 "and change only the direction where forecasts differ. The 2025 fit covers raw scores from 52.5 points."})
    print({name: (row["actual_direction_hits"], row["nominees"], row["admitted_at_55"]["n"], row["admitted_at_55"]["wins"])
           for name, row in outcomes["all"].items()}, flush=True)


if __name__ == "__main__":
    main()
