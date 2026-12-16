"""Check whether earlier, similar Binance markets improve four-hour entry scores."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_regime_nomination as nomination
import score_entry_binance_candle_raw_direction_policy as entry_policy
import score_entry_binance_candle_regime_specialist_holdout as holdout
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, STATES, TARGET, kst_now
from simulation_review import write_json


BASE, REF, STUDY, cross = nomination.BASE, nomination.REF, nomination.STUDY, nomination.cross
OUT = cross.OUT.with_stem("score_entry_binance_candle_context_analog_replay")
MARKET = ("avg_atr", "market_change_4h", "market_change_1h", "breadth_bias", "breadth_change_4h")
FEATURES = (*MARKET, "r4", "relative4", "sd24", "log_turnover")
PRIOR_STRENGTH = 12.
HALF_LIFE_DAYS = 180.
NEIGHBORS = 64


def archivable_inputs():
    prior, held, _, sources, costs = nomination.extremes.funded_books()
    raw = holdout.OUT.read_bytes()
    extension = json.loads(raw)
    if (extension["status"] != "settled" or extension["funding_coverage"]["missing_exact"]
            or STUDY.proof_hash(extension["plan"]) != extension["seal_sha256"]
            or extension["sources"]["history_sha256"]["cross_section_original"] != sources["cross_section_sha256"]
            or any(extension[key] != costs[key] for key in REF.COST)):
        raise ValueError("Use the frozen extended calendar and the original paid four-hour terms")
    plan = REF.PARSE(pd.DataFrame(extension["plan"]["pooled"], columns=holdout.FIELDS))
    cutoff = plan.loc[plan.probability.ge(TARGET)]
    extended = nomination.settle_choices(cutoff, cross.depth.leaders.receipt_rows(extension["new_exact_receipts"]))
    technical = STUDY.FRESH.score_features(cutoff, cutoff.iloc[:0][REF.CLOCK], since=REF.START)
    extended = extended.merge(technical[[*REF.KEYS, *BASE.TECHNICAL]], on=REF.KEYS, validate="one_to_one")
    if len(extended) != len(cutoff):
        raise ValueError("Reconstruct closed technical inputs for every exact extension position")
    book = pd.concat([prior, held, extended], ignore_index=True)
    book = book.loc[book.initial_score.ge(TARGET)].sort_values(["signal_at", "verdict", "contract"]).reset_index(drop=True)
    clocks = book[REF.CLOCK].drop_duplicates().sort_values("timestamp")
    if (book.duplicated(REF.KEYS).any() or book.duplicated(["signal_at", "verdict"]).any()
            or clocks.timestamp.shift(-1).lt(clocks.complete_at).any()
            or book[["net_pct", "price_sign", "long_net_pct", "short_net_pct"]].isna().any(axis=None)):
        raise ValueError("Every original nomination needs exact cash flows on an independent four-hour clock")
    market = STUDY.PAYOFF.funded.market_history(pd.Timestamp(kst_now()), start=cross.VALIDATION)
    book = book.join(market[["market_state", *MARKET]], on="signal_at", validate="many_to_one")
    if book[list(FEATURES)].isna().any(axis=None) or not book.market_state.eq(book.market_regime).all():
        raise ValueError("Rebuild the original regimes from fully closed market snapshots")
    recorded = cross.RECORD(book, [*cross.FIELDS, *FEATURES, "price_sign", "net_pct"])
    hashes = {**sources, "extension_sha256": sha256(raw).hexdigest(), "closed_inputs_sha256": STUDY.proof_hash(recorded)}
    return book, costs, hashes


def design(rows):
    side = np.where(rows.verdict.eq("LONG"), 1., -1.)
    market_scale = rows.avg_atr.clip(lower=.25)
    contract_scale = rows.sd24.mul(2.).clip(lower=.25)
    return np.column_stack([np.tanh(side * rows.market_change_4h / market_scale),
                            np.tanh(side * rows.market_change_1h / market_scale), side * rows.breadth_bias,
                            np.tanh(side * rows.breadth_change_4h), np.tanh(rows.avg_atr / 3.),
                            np.tanh(side * rows.r4 / contract_scale), np.tanh(side * rows.relative4 / contract_scale),
                            np.tanh(rows.log_turnover), 2. * rows.original_direction - 1., 2. * rows.original_hurdle - 1.])


def analog_scores(known, offered, sealed_at, *, use_recency):
    earlier, current = design(known), design(offered)
    distance = np.square(current[:, None, :] - earlier).mean(axis=2)
    penalty = np.where(offered.market_regime.to_numpy()[:, None] == known.market_regime.to_numpy(), 1., .25)
    penalty *= np.where(offered.verdict.to_numpy()[:, None] == known.verdict.to_numpy(), 1., .25)
    weights = np.exp(-4. * distance) * penalty
    if use_recency:
        age = (sealed_at - known.signal_at).dt.total_seconds().to_numpy() / 86400.
        weights *= np.exp2(-age / HALF_LIFE_DAYS)
    if len(known) > NEIGHBORS:
        nearest = np.argsort(-weights, axis=1, kind="stable")[:, :NEIGHBORS]
        keep = np.zeros_like(weights, dtype=bool)
        np.put_along_axis(keep, nearest, True, axis=1)
        weights *= keep
    # Use one unit of evidence per market clock, whether one or two sides were nominated.
    weights *= 1. / known.groupby("signal_at").signal_at.transform("size").to_numpy()
    mass = weights.sum(axis=1)
    hits = weights @ known.direction_hit.to_numpy(dtype=float)
    pays = weights @ (known.direction_hit & known.net_pct.gt(0.)).to_numpy(dtype=float)
    direction = (PRIOR_STRENGTH * offered.original_direction + hits) / (PRIOR_STRENGTH + mass)
    hurdle = (PRIOR_STRENGTH * offered.original_hurdle + pays) / (PRIOR_STRENGTH + hits)
    return offered.assign(direction_probability=direction, clears_cost_given_direction=hurdle,
                          probability=(direction * hurdle).where(direction.ge(.5)), local_outcome_weight=mass)


def chronology(book):
    fit_end = REF.START
    paid = book.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    earlier = book.loc[paid.lt(fit_end)]
    fixed_adjustment = BASE.fit_adjustments(earlier, BASE.METHODS[1])
    policy = {"fixed_2025_calibration": [], "similar_markets_2025": [], "similar_markets_monthly": []}
    folds = []
    for month, future in book.loc[book.signal_at.ge(fit_end)].groupby("block_start"):
        available = book.loc[paid.lt(month)]
        if not future.signal_at.ge(month).all() or month < fit_end:
            raise ValueError("Seal each evaluation month before reading its settlements")
        locked = BASE.apply_adjustments(fixed_adjustment, future, BASE.METHODS[1])
        locked["probability"] = locked.probability.where(locked.direction_probability.ge(.5))
        policy["fixed_2025_calibration"].append(locked)
        policy["similar_markets_2025"].append(analog_scores(earlier, future, fit_end, use_recency=False))
        policy["similar_markets_monthly"].append(analog_scores(available, future, month, use_recency=True))
        folds.append({"sealed_at_kst": month.isoformat(), "latest_training_receipt_kst": (
            available.complete_at.max() + STUDY.AUDIT.SETTLEMENT_LAG).isoformat(), "available": len(available), "offered": len(future)})
    return {name: pd.concat(monthly).sort_values(REF.KEYS) for name, monthly in policy.items()}, folds


def compare(scored):
    matched = {}
    for side in cross.SIDES:
        by_side = scored.loc[scored.verdict.eq(side)]
        matched[side] = {}
        for state in ("all", *STATES):
            rows = by_side if state == "all" else by_side.loc[by_side.market_regime.eq(state)]
            entered = rows.loc[rows.probability.ge(TARGET)]
            control = BASE.take_budget(rows, entered, "initial_score")
            baseline = BASE.history.evaluate(rows.assign(probability=rows.initial_score), side, .575)
            result = BASE.history.evaluate(rows, side, TARGET)
            comparison = nomination.extremes.monthly.paired_month_omissions(entered, control)
            more_price_hits = int(entered.direction_hit.sum() - control.direction_hit.sum())
            delta = float(entered.net_pct.sum() - control.net_pct.sum())
            losses_avoided = int(control.net_pct.le(0.).sum() - entered.net_pct.le(0.).sum())
            matched[side][state] = {"offered": len(rows), "direction_vetoes": int(rows.probability.isna().sum()), "raw_57_5": baseline,
                "at_55": result, "control_same_counts": BASE.performance(control), "additional_price_hits": more_price_hits,
                "net_delta_pct_points": delta, "losses_avoided": losses_avoided, "omit_each_month": comparison,
                "ranking_diagnostic_at_raw_57_5_count": equal_raw_count(rows),
                "passes": bool(result["passes"] and more_price_hits > 0 and delta > 0. and losses_avoided > 0
                               and all(note["net_delta_pct_points"] > 0. and note["losses_avoided"] > 0 for note in comparison.values()))}
    return matched


def equal_raw_count(rows):
    groups = ["block_start", "market_regime", "verdict"]
    fixed = rows.loc[rows.initial_score.ge(.575)]
    counts = fixed.groupby(groups).size().rename("baseline_budget")
    offers = rows.dropna(subset=["probability"]).sort_values(["probability", "signal_at", "contract"], ascending=[False, True, True])
    ranked = offers.join(counts, on=groups)
    trial = ranked.loc[ranked.groupby(groups).cumcount().lt(ranked.baseline_budget)]
    baseline = BASE.take_budget(fixed, trial, "initial_score")
    return {"trial": BASE.performance(trial), "baseline": BASE.performance(baseline), "unmatched_baseline_positions": len(fixed) - len(trial),
            "net_delta_pct_points": float(trial.net_pct.sum() - baseline.net_pct.sum()),
            "losses_avoided": int(baseline.net_pct.le(0.).sum() - trial.net_pct.le(0.).sum()),
            "additional_price_hits": int(trial.direction_hit.sum() - baseline.direction_hit.sum())}


def adaptive_raw_cut(earlier):
    candidates = []
    for cut in holdout.RAW_CUTS:
        selected = earlier.loc[earlier.initial_score.ge(cut)]
        if len(selected) < MIN_CALIBRATION or selected.block_start.nunique() < MIN_CONFIRMATION_MONTHS:
            continue
        result = BASE.history.evaluate(selected, selected.verdict.iat[0], cut)
        if result["passes"]:
            worst_month = min(item["sum_net_pct"] for item in result["month_omissions"].values())
            candidates.append((worst_month, result["funded"]["n"], -cut))
    return -max(candidates)[2] if candidates else None


def adaptive_raw_replay(book):
    answers, decisions = {}, []
    for cohort, canaries in book.loc[book.signal_at.ge(REF.START)].groupby("cohort"):
        locked = []
        available = book.loc[book.cohort.ne(cohort)]
        labels_at = available.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
        reviews_at = (canaries.signal_at - pd.Timedelta(microseconds=1)).dt.floor(f"{entry_policy.REVIEW_HOURS}h")
        for (review_at, side, state), next_signals in canaries.groupby([reviews_at, "verdict", "market_regime"]):
            earlier = available.loc[labels_at.lt(review_at) & available.signal_at.ge(review_at - pd.DateOffset(months=6))
                                    & available.verdict.eq(side) & available.market_regime.eq(state)]
            cutoff = adaptive_raw_cut(earlier)
            for row in next_signals.itertuples():
                locked.append({"cohort": cohort, "signal_at": row.signal_at.isoformat(), "contract": row.contract,
                               "side": side, "regime": state, "locked_at_kst": review_at.isoformat(), "cut": cutoff,
                               "last_training_paid_kst": labels_at.loc[earlier.index].max().isoformat() if len(earlier) else None,
                               "training_trades": len(earlier), "admitted": bool(cutoff is not None and row.initial_score >= cutoff)})
        decisions.extend(locked)
        records = pd.DataFrame(locked).assign(signal_at=lambda rows: pd.to_datetime(rows.signal_at, format="ISO8601"))
        entered = canaries.merge(records.loc[records.admitted, REF.KEYS], on=REF.KEYS, validate="one_to_one")
        answers[cohort] = {side: {} for side in cross.SIDES}
        for side in cross.SIDES:
            for state in ("all", *STATES):
                def cell(rows):
                    selected = rows.loc[rows.verdict.eq(side)]
                    return selected if state == "all" else selected.loc[selected.market_regime.eq(state)]

                raw, trial = cell(canaries), cell(entered)
                control = BASE.take_budget(raw, trial, "initial_score")
                omitted = nomination.extremes.monthly.paired_month_omissions(trial, control)
                summary = BASE.performance(trial)
                absolute = BASE.history.evaluate(trial.assign(probability=TARGET), side, TARGET)["passes"]
                answers[cohort][side][state] = {"opportunities": len(raw), "adaptive_6h": summary, "pooled_same_counts": BASE.performance(control),
                    "omit_each_month": omitted, "passes": bool(absolute and trial.direction_hit.sum() > control.direction_hit.sum()
                        and all(row["net_delta_pct_points"] > 0. and row["losses_avoided"] > 0. for row in omitted.values()))}
    return answers, decisions


def diagnosis(book):
    watched = book.loc[book.verdict.eq("SHORT") & book.market_regime.eq("down") & book.initial_score.ge(.575)]
    output = {}
    for cohort, rows in watched.groupby("cohort"):
        hits = rows.loc[rows.direction_hit]
        forecast = analog_scores(book.loc[book.complete_at.add(STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START)], rows,
                                 REF.START, use_recency=False) if rows.signal_at.min() >= REF.START else None
        output[cohort] = {"results": BASE.performance(rows), "wins_given_correct_price_direction": int(hits.net_pct.gt(0.).sum()),
                          "median_inputs_at_signal": rows[list(FEATURES)].median().to_dict(),
                          "price_hit_rate": float(rows.direction_hit.mean()),
                          "wins_given_direction_rate": float(hits.net_pct.gt(0.).mean()) if len(hits) else None,
                          "similar_2025_market_expected_win_rate": float(forecast.direction_probability.mul(
                              forecast.clears_cost_given_direction).mean()) if forecast is not None else None}
    return output


def main():
    book, costs, hashes = archivable_inputs()
    with threadpool_limits(limits=2):
        scored, folds = chronology(book)
        context = diagnosis(book)
    reports = {name: {cohort: compare(rows) for cohort, rows in tape.groupby("cohort")} for name, tape in scored.items()}
    policy, rules = adaptive_raw_replay(book)
    fields = [*cross.FIELDS, "initial_score", "direction_probability", "clears_cost_given_direction", "local_outcome_weight"]
    forecasts = {name: cross.RECORD(tape.reindex(columns=fields), fields) for name, tape in scored.items()}
    report = {**costs, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
              "closed_nominees_by_calendar": book.groupby("cohort").size().to_dict(), "monthly_fit_boundaries": folds,
              "diagnosis_on_raw_down_short_57_5": context, "by_method": reports, "forecasts": forecasts,
              "forecasts_sha256": STUDY.proof_hash(forecasts),
              "raw_6h_policy": {"by_calendar": policy, "decisions": rules, "decisions_sha256": STUDY.proof_hash(rules),
                                "cut_floor_choices": list(holdout.RAW_CUTS), "review_lookback_months": 6},
              "similarity_settings": {"neighbors": NEIGHBORS, "prior_strength": PRIOR_STRENGTH, "recency_half_life_days": HALF_LIFE_DAYS},
              "scope": "Use earlier closed relative momentum, volatility and market breadth to weight earlier exact four-hour outcomes. "
              "Test both a frozen 2025 library and a month-by-month library that gives more weight to recent settled outcomes. "
              "Choose the direction and cost estimates separately. Skip a nomination if its direction is unsupported. Compare "
              "net outcomes with the same trade counts by month, market regime and side. The calendars are historical validation."}
    write_json(OUT, report)
    print("Priced market candidates", report["closed_nominees_by_calendar"], flush=True)
    for method, calendars in reports.items():
        print(method, {name: {side: (r["all"]["at_55"]["funded"]["n"], r["all"]["at_55"]["funded"]["win_pct"],
                                           round(r["all"]["at_55"]["funded"]["sum_net_pct"], 2),
                                           [state for state, row in r.items() if row["passes"]]) for side, r in result.items()}
                       for name, result in calendars.items()}, flush=True)
    print("Admissions from previously sealed six-hour cuts", sum(row["admitted"] for row in rules),
          "of", len(rules), "historical opportunities", flush=True)


if __name__ == "__main__":
    main()
