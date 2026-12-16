"""Audit contract concentration and test four-hour calibration on withheld contracts."""

from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_context_analog_replay as context
from score_entry_net_policy_audit import MIN_CALIBRATION, STATES, kst_now, observed_target
from simulation_review import write_json


BASE, REF, STUDY, cross = context.BASE, context.REF, context.STUDY, context.cross
nomination = context.nomination
OUT = cross.OUT.with_stem("score_entry_binance_candle_contract_transfer")
FOLDS = 4
AGE_BOUNDS = (0., 90., 365., np.inf)
AGE_GROUPS = ("under_90_days", "90_to_364_days", "365_days_or_older")
MACRO = tuple(state for state in STATES if state != "unknown")


def contract_info(book):
    source = REF.CATALOG.read_bytes()
    catalog = json.loads(source)
    dates = {name: catalog.get(name, {}).get("onboard") for name in sorted(book.contract.unique())}
    listed = pd.to_datetime(book.contract.map(dates), unit="ms", errors="coerce") + pd.Timedelta(hours=9)
    age = (book.signal_at - listed) / pd.Timedelta(days=1)
    verified = listed.ge(pd.Timestamp("2017-01-01")) & age.ge(0.)
    contract_folds = {name: int(sha256(name.encode()).hexdigest()[:8], 16) % FOLDS for name in book.contract.unique()}
    group = pd.cut(age.where(verified), AGE_BOUNDS, right=False, labels=AGE_GROUPS).astype("object").fillna("unknown")
    return book.assign(listing_age_days=age.where(verified), onboard_at=listed.where(verified), withheld_fold=book.contract.map(contract_folds),
                       age_group=group,
                       listed_after_raw_training=verified & listed.ge(cross.VALIDATION)), dates, sha256(source).hexdigest()


def concentration(rows):
    counts = rows.groupby("contract").size().sort_values(ascending=False)
    recent = rows.loc[rows.listed_after_raw_training]
    omitted = {name: observed_target(rows.loc[rows.contract.ne(name), "net_pct"]) for name in counts.index}
    return {"observed": BASE.performance(rows), "unique_contracts": len(counts), "top_three_position_count": int(counts.head(3).sum()),
            "unknown_listing_age": int(rows.listing_age_days.isna().sum()), "listed_after_raw_training": BASE.performance(recent),
            "omitting_any_one_contract_worst_win_pct": min((item["win_pct"] for item in omitted.values() if item["n"]), default=None),
            "omitting_any_one_contract_worst_net_pct_points": min((item["sum_net_pct"] for item in omitted.values() if item["n"]), default=None),
            "by_listing_age": {age: BASE.performance(bucket) for age, bucket in rows.groupby("age_group", dropna=False)},
            "largest_contract_exposures": [{"contract": name, "positions": int(count),
                "funded": observed_target(rows.loc[rows.contract.eq(name), "net_pct"])} for name, count in counts.head(6).items()]}


def same_contract_budget(left, right):
    counts = pd.concat([rows.groupby("contract").size() for rows in (left, right)], axis=1).fillna(0.).min(axis=1).rename("budget")

    def ranked(rows):
        order = rows.sort_values(["initial_score", "signal_at"], ascending=[False, True]).join(counts, on="contract")
        return order.loc[order.groupby("contract").cumcount().lt(order.budget)]

    old, new = ranked(left), ranked(right)
    if not old.groupby("contract").size().equals(new.groupby("contract").size()):
        raise ValueError("Match the same number of trades for each repeated contract")
    return {"matched_contracts": int(old.contract.nunique()), "positions_per_arm": len(old), "earlier": BASE.performance(old),
            "later": BASE.performance(new), "earlier_omitted_positions": len(left) - len(old), "later_omitted_positions": len(right) - len(new)}


def cutoff_readback(book):
    shorts = book.loc[book.verdict.eq("SHORT") & book.market_regime.eq("down") & book.initial_score.ge(.575)]
    panels = dict(tuple(shorts.groupby("cohort")))
    return {"separate_calendars": {name: concentration(rows) for name, rows in panels.items()},
            "same_contract_counts": {f"{left}/{right}": same_contract_budget(panels[left], panels[right])
                                     for left, right in combinations(panels, 2)}}


def age_design(rows, with_volatility):
    base = BASE.design(rows, with_volatility)
    years = rows.listing_age_days / 365.
    maturity = np.tanh(np.log1p(years) - np.log(2.))
    recent = rows.listing_age_days.lt(90.).astype(float)
    signed = np.where(rows.verdict.eq("LONG"), 1., -1.)
    return np.column_stack([base, maturity, recent, maturity * signed,
                            *(maturity * rows.market_regime.eq(state) for state in MACRO)])


def fit(known, design):
    direction = known.direction_hit
    cleared = known.loc[direction]
    sign = BASE.regularized_adjustment(known, direction, "original_direction", True, design_matrix=design)
    cost = BASE.regularized_adjustment(cleared, cleared.net_pct.gt(0.), "original_hurdle", True, design_matrix=design)
    return sign, cost


def rate(offered, fitted, design):
    price_fit, hurdle_fit = fitted
    matrix = design(offered, True)
    price = expit(logit(offered.original_direction.clip(1.e-4, 1. - 1.e-4)) + matrix @ price_fit)
    hurdle = expit(logit(offered.original_hurdle.clip(1.e-4, 1. - 1.e-4)) + matrix @ hurdle_fit)
    score = (price * hurdle).where(price.ge(.5))
    return offered.assign(probability=score, direction_probability=price, clears_cost_given_direction=hurdle)


def walk(book):
    known = book.loc[book.listing_age_days.notna()]
    designs = {"without_age": BASE.design, "with_age": age_design}
    methods = {(mode, name): [] for mode in ("frozen_2025", "monthly") for name in designs}
    boundaries, frozen = [], {}
    for month, window in known.loc[known.signal_at.ge(REF.START)].groupby("block_start"):
        for fold, offered in window.groupby("withheld_fold"):
            reference = known.loc[known.withheld_fold.ne(fold)]
            if set(reference.contract).intersection(offered.contract):
                raise ValueError("Do not fit a calibration on any contract assigned to its validation fold")
            completed = reference.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
            for mode, sealed_at in (("frozen_2025", REF.START), ("monthly", month)):
                earlier = reference.loc[completed.lt(sealed_at)]
                if not offered.signal_at.ge(sealed_at).all() or earlier.direction_hit.sum() < MIN_CALIBRATION:
                    raise ValueError("Seal all coefficients from other contracts and settled outcomes")
                boundaries.append({"mode": mode, "issue_month_kst": month.isoformat(), "sealed_at_kst": sealed_at.isoformat(), "withheld_fold": int(fold),
                                   "latest_training_paid_kst": completed.loc[earlier.index].max().isoformat(), "training_contracts": earlier.contract.nunique(),
                                   "offered_contracts": offered.contract.nunique(), "training": len(earlier), "offered": len(offered)})
                for name, design in designs.items():
                    if mode == "frozen_2025":
                        key = fold, name
                        if key not in frozen:
                            frozen[key] = fit(earlier, design)
                        models = frozen[key]
                    else:
                        models = fit(earlier, design)
                    methods[mode, name].append(rate(offered, models, design))
    return {f"{mode}/{name}": pd.concat(pieces).sort_values(REF.KEYS) for (mode, name), pieces in methods.items()}, boundaries


def calculate(book, methods):
    def calibration(rows):
        if rows.empty:
            return None
        probability = rows.direction_probability * rows.clears_cost_given_direction
        return {"price_direction_brier": float(np.square(rows.direction_probability - rows.direction_hit).mean()),
                "funded_win_brier": float(np.square(probability - rows.net_pct.gt(0.)).mean())}

    measures = {}
    for name, tape in methods.items():
        measures[name] = {}
        for cohort, after in tape.groupby("cohort"):
            raw = book.loc[book.cohort.eq(cohort)]
            newer = after.loc[after.listed_after_raw_training]
            measures[name][cohort] = {"all_known_onboard_dates": context.compare(after),
                                      "listed_after_raw_model_training": context.compare(newer),
                                      "probability_error_all": calibration(after), "probability_error_new_contracts": calibration(newer),
                                      "not_scored_due_to_missing_onboard_date": len(raw) - len(after)}
    return measures


def paired_ages(methods):
    measures = {}
    for mode in ("frozen_2025", "monthly"):
        before, after = (methods[f"{mode}/{name}"] for name in ("without_age", "with_age"))
        compared = measures[mode] = {}
        for cohort, group in after.groupby("cohort"):
            previous = before.loc[before.cohort.eq(cohort)]
            if not previous[REF.KEYS].equals(group[REF.KEYS]):
                raise ValueError("Calibrate the same held-out instruments with and without listing age")
            compared[cohort] = {}
            for side in cross.SIDES:
                trial, fixed = (rows.loc[rows.verdict.eq(side)] for rows in (group, previous))
                compared[cohort][side] = {state: nomination.compare_admitted_counts(
                    trial if state == "all" else trial.loc[trial.market_regime.eq(state)],
                    fixed if state == "all" else fixed.loc[fixed.market_regime.eq(state)]) for state in ("all", *MACRO)}
    return measures


def main():
    signals, costs, sources = context.archivable_inputs()
    book, listing_dates, catalog_digest = contract_info(signals)
    inspection = cutoff_readback(book)
    with threadpool_limits(limits=2):
        methods, boundaries = walk(book)
    measures = calculate(book, methods)
    fields = [*cross.FIELDS, "withheld_fold", "listing_age_days", "listed_after_raw_training", "direction_probability", "clears_cost_given_direction"]
    forecasts = {name: cross.RECORD(tape, fields) for name, tape in methods.items()}
    report = {**costs, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
              "sources": {**sources, "symbol_catalog_sha256": catalog_digest}, "raw_57_5_down_short": inspection, "fit_boundaries": boundaries,
              "contract_folds": FOLDS, "fit_boundaries_sha256": STUDY.proof_hash(boundaries),
              "forecasts": forecasts, "forecasts_sha256": STUDY.proof_hash(forecasts), "by_method": measures,
              "sealed_listing_dates": listing_dates, "listing_dates_sha256": STUDY.proof_hash(listing_dates),
              "listing_age_same_55_trade_counts": paired_ages(methods),
              "scope": "Use observed listing dates and four deterministic contract folds. Calibration never sees outcomes from the "
                       "contracts it scores. The 2024 raw nominator is unchanged and could include older contracts; report contracts listed "
                       "after its training separately. Historical four-hour outcomes precede their calibration month. Both score variants "
                       "use the same training and holdout contracts, with and without a listing-age adjustment. At fixed equal counts, "
                       "compare the cost-adjusted return and raw direction of the same historical universe."}
    write_json(OUT, report)
    print("Distinct contracts and validation cutoffs", book.contract.nunique(), len(boundaries), flush=True)
    for name, cohorts in measures.items():
        print(name, {cohort: {side: (states["all"]["at_55"]["funded"]["n"], states["all"]["at_55"]["funded"]["win_pct"],
                                    [state for state, row in states.items() if row["passes"]])
                            for side, states in data["all_known_onboard_dates"].items()} for cohort, data in cohorts.items()}, flush=True)


if __name__ == "__main__":
    main()
