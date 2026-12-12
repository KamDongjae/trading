"""Calibrate the probability of the highest-scoring contract after market-wide selection."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_2025_unrecorded_replay as previous_year
import score_entry_binance_candle_funded_expanded_universe as universe
import score_entry_binance_candle_funded_extreme_direction_replay as extremes
import score_entry_binance_candle_funded_liquidity_loss_score as liquidity
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


SCORE, STUDY, TOP = universe.SCORE, universe.STUDY, universe.TOP
OUT = universe.OUT.with_stem("score_entry_binance_candle_funded_universe_calibration")
RECEIPTS = OUT.parent / ".cache/binance_universe_calibration_receipts.json"
STATS = ("runner_up_gap", "direction_gap", "share_at_55", "log_contracts")
FIELDS = [*universe.pair.FIELDS, *STATS]
METHODS = ("raw", "monotone", "market_context")
CLOCK_FIELDS = [*TOP.CLOCK, "scope", "cohort"]


def source_calendars(settings, calibration, expanded):
    paths = {"prior_market": previous_year.OUT, "prior_extremes": extremes.OUT, "heldout_market": universe.OUT}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    before, extreme, after = (json.loads(value) for value in raw.values())
    if (any(report["status"] != "settled" or any(report[key] != settings[key] for key in ("revision", *SCORE.COSTS))
            for report in (before, extreme, after)) or after["expanded_revision"] != expanded["metadata"]["revision"]
            or STUDY.proof_hash(after["sealed_choices"]) != after["seal_sha256"]):
        raise ValueError("Calibration needs the published pre-2026 and later full-book records on identical costs")
    previous_year.verify_plan(before)
    parse = STUDY.CALIBRATION.history.intervals
    prior = parse(pd.DataFrame(before["plan"]["reserved_clocks"])).assign(cohort="remaining_market_clocks")
    rare = parse(pd.DataFrame(extreme["settled_positions"])).assign(cohort=lambda rows: rows.holdout)
    extra = pd.concat([prior, rare], ignore_index=True)[[*TOP.CLOCK, "cohort"]].sort_values("timestamp")
    if extra.timestamp.shift(-1).lt(extra.complete_at).any():
        raise ValueError("The earlier market and extreme clocks must not overlap")
    unused = TOP.balanced.without_overlap(calibration, extra)
    prior_calendar = pd.concat([extra, unused[[*TOP.CLOCK, "cohort"]]], ignore_index=True).assign(scope="prior_2025").sort_values("timestamp")
    SCORE.fit_receipt(prior_calendar, SCORE.REPLAY.BEFORE_2026)
    test = parse(pd.DataFrame(after["settled_choices"]["full_universe"]))
    if (not prior_calendar.signal_at.is_unique or prior_calendar.timestamp.shift(-1).lt(prior_calendar.complete_at).any()
            or not test.signal_at.is_unique or test.timestamp.shift(-1).lt(test.complete_at).any()
            or test.signal_at.lt(SCORE.REPLAY.BEFORE_2026).any()):
        raise ValueError("Use distinct four-hour windows and keep all calibration positions before 2026")
    paid = {"older_receipts": parse(pd.DataFrame(before["settled_orders"])),
            "held_receipts": parse(pd.DataFrame(after["settled_choices"]["full_universe"]))}
    return prior_calendar[CLOCK_FIELDS], test, paid, {name + "_sha256": sha256(blob).hexdigest() for name, blob in raw.items()}


def book_leaders(clocks, model, since):
    universe_rows = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[TOP.CLOCK], since=since, include_turnover=True)
    return leaders_from_book(clocks, universe_rows, model)


def leaders_from_book(clocks, universe_rows, model):
    with threadpool_limits(limits=1):
        estimates = model.predict_proba(universe_rows[SCORE.expansion.FEATURES])
    long, short = estimates[:, 1], estimates[:, 2]
    offers = universe_rows.assign(p_calibrated_long=long, p_calibrated_short=short, direction_gap=np.abs(long - short),
                                  probability=np.maximum(long, short), verdict=np.where(long >= short, "LONG", "SHORT"))
    offers = offers.sort_values(["signal_at", "probability", "contract"], ascending=[True, False, True])
    grouped = offers.groupby("signal_at", sort=False)
    stats = grouped.probability.agg(contract_count="size", share_at_55=lambda values: values.ge(TARGET).mean())
    runner = offers.loc[grouped.cumcount().eq(1)].set_index("signal_at").probability
    top = offers.drop_duplicates("signal_at").set_index("signal_at")
    top = top.join(stats).assign(runner_up_gap=top.probability - runner.reindex(top.index).fillna(top.probability))
    top = top.assign(log_contracts=np.log1p(top.contract_count)).drop(columns="cohort").reset_index()
    chosen = top.merge(clocks[["signal_at", "scope", "cohort"]], on="signal_at", validate="one_to_one")
    if len(chosen) != len(clocks) or not np.isfinite(chosen[["probability", *STATS]]).all(axis=None):
        raise ValueError("Every reserved clock needs a complete closed-hour universe score and ranking context")
    print("Book leaders", len(chosen), "across", len(offers), "contract-clocks", flush=True)
    return chosen[FIELDS]


def heldout_receipts(chosen, expected):
    left, right = (frame.set_index("signal_at").sort_index() for frame in (chosen, expected))
    identity = ["contract", "verdict", "scope", "cohort", "market_regime"]
    if not left[identity].equals(right[identity]) or not np.allclose(left.probability, right.probability, rtol=0., atol=1e-10):
        raise ValueError("The new context must preserve every archived 2026 full-universe leader")


def design(rows, means, scales, contextual):
    raw = logit(rows.probability.to_numpy().clip(1e-6, 1. - 1e-6))
    base = np.column_stack([np.ones(len(rows)), raw])
    if not contextual:
        return base
    context = (rows[list(STATS)].to_numpy() - means) / scales
    return np.column_stack([base, context, rows.verdict.eq("LONG"), *[rows.market_regime.eq(state) for state in SCORE.STATES]])


def fit_calibration(past, contextual, *, sample_weight=None):
    values = past[list(STATS)].to_numpy()
    means, scales = values.mean(axis=0), values.std(axis=0)
    scales[scales == 0.] = 1.
    matrix = design(past, means, scales, contextual)
    target = past.net_pct.gt(0.).to_numpy(dtype=float)
    weights = weighted_windows(past).to_numpy() if sample_weight is None else np.asarray(sample_weight, dtype=float)
    prior = np.zeros(matrix.shape[1])
    prior[1] = 1.
    penalty = np.full(len(prior), MIN_CALIBRATION, dtype=float)

    def loss(parameters):
        log_odds = matrix @ parameters
        offset = parameters - prior
        value = weights @ (np.logaddexp(0., log_odds) - target * log_odds) + .5 * (penalty @ np.square(offset))
        slope = matrix.T @ (weights * (expit(log_odds) - target)) + penalty * offset
        return value, slope

    fit = minimize(loss, prior, method="L-BFGS-B", jac=True, bounds=[(None, None), (.15, 3.)] + [(None, None)] * (len(prior) - 2))
    if not fit.success:
        raise ValueError(f"Could not fit earlier full-book calibration: {fit.message}")
    return {"coefficients": fit.x.tolist(), "means": means.tolist(), "scales": scales.tolist(), "contextual": contextual}


def score_book(rows, fit):
    matrix = design(rows, np.asarray(fit["means"]), np.asarray(fit["scales"]), fit["contextual"])
    return rows.assign(probability=expit(matrix @ fit["coefficients"]))


def compare(raw, scored):
    chosen = scored.loc[scored.probability.ge(TARGET)]
    order = SCORE.REPLAY.concordance(scored, SCORE.REPLAY.ORDER_CONTEXT)
    paired = SCORE.REPLAY.archive.measure(chosen, liquidity.original_at_selected_counts(raw, chosen))
    label = scored.net_pct.gt(0.)
    return {**paired, "score_order": order, "brier": float((scored.probability - label).pow(2).mean()) if len(scored) else None,
            "passes_score_win_and_profit": bool(STUDY.frontier.robust_at_cost(chosen) and order["ordering_supported"])}


def paid_books(report, receipts):
    plans = report["sealed_books"]
    if STUDY.proof_hash(plans) != report["seal_sha256"]:
        raise ValueError("Use the same earlier and later leaders and pre-price score context on replay")
    reused = universe.pair.receipts_for_plans(receipts, plans)
    orders = {name: [{**row, "original_side": row["verdict"]} for row in rows] for name, rows in plans.items()}
    paid, coverage = TOP.pairs.prices(orders, reused, RECEIPTS, pd.Timestamp(report["observed_at_kst"]))
    books = {}
    for name, records in plans.items():
        rows = STUDY.CALIBRATION.history.intervals(pd.DataFrame(records)).join(paid, on=universe.pair.KEYS, validate="one_to_one")
        books[name] = rows.assign(net_pct=rows.long_net_pct.where(rows.verdict.eq("LONG"), rows.short_net_pct))
    return books, coverage, len(reused)


def settle(report, receipts):
    books, coverage, reused = paid_books(report, receipts)
    earlier, test = books["prior_2025"], books["held_2026"]
    if earlier.net_pct.isna().any() or test.net_pct.isna().any():
        write_json(OUT, {**report, "status": "incomplete_pricing", "reused_receipts": reused, "funding_coverage": coverage})
        return
    fit_proof = SCORE.fit_receipt(earlier, SCORE.REPLAY.BEFORE_2026)
    fitted = {name: fit_calibration(earlier, name == "market_context") for name in METHODS[1:]}
    forecasts = {"raw": test, **{name: score_book(test, fit) for name, fit in fitted.items()}}
    by_scope = {}
    for scope, rows in test.groupby("scope"):
        fixed = {name: compare(rows, rated.loc[rows.index]) for name, rated in forecasts.items()}
        by_regime = {state: {name: compare(group, rated.loc[group.index]) for name, rated in forecasts.items()}
                     for state, group in rows.groupby("market_regime")}
        by_scope[scope] = {"fixed": fixed, "by_regime": by_regime}
    eligible = {}
    for state in SCORE.STATES:
        tests = [scope["by_regime"][state] for scope in by_scope.values() if state in scope["by_regime"]]
        eligible[state] = [name for name in METHODS[1:] if len(tests) >= 2 and all(case[name]["passes_score_win_and_profit"] for case in tests)]
    records = {name: STUDY.settlement.records(rows, [*FIELDS, "net_pct"]) for name, rows in forecasts.items()}
    write_json(OUT, {**report, "status": "settled", "reused_receipts": reused, "funding_coverage": coverage, "fit": fit_proof,
                     "calibration_models": fitted, "heldout_results": by_scope, "passes_all_eligible_samples_by_regime": eligible,
                     "settled_2026_predictions": records})
    print("Full-book probability calibration", len(earlier), len(test), eligible, flush=True)


def run():
    settings, hashes, _, original, pool = SCORE.study_data()
    early, calibration, _, timing = SCORE.chronological_sets(original, pool)
    _, registered, _ = TOP.pairs.inputs(TOP.pairs.paper.PLAN)
    locked = universe.paper.load(registered["metadata"])
    if locked is None or locked["metadata"]["expanded_training_sha256"] != hashes["expanded_training_sha256"]:
        raise ValueError("Use the exact-label model frozen before the independent score test")
    prior, later, receipts, sources = source_calendars(settings, calibration, locked)
    sources.update(hashes, expanded_revision=locked["metadata"]["revision"])
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if report["sources"] != sources:
            raise ValueError("Reprice only the previously sealed score context and matching archives")
    else:
        earlier_model = SCORE.expansion.fit_label_model(early, "funded_label")
        early_book = book_leaders(prior, earlier_model, SCORE.REPLAY.BEFORE_2025)
        held = book_leaders(later[CLOCK_FIELDS], locked["model"], SCORE.REPLAY.BEFORE_2026)
        heldout_receipts(held, later)
        plans = {"prior_2025": STUDY.settlement.records(early_book, FIELDS), "held_2026": STUDY.settlement.records(held, FIELDS)}
        report = {**settings, "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(), "sources": sources,
                  "expanded_revision": locked["metadata"]["revision"], "prior_score_fit": timing["fit_before_2025"],
                  "sealed_books": plans, "seal_sha256": STUDY.proof_hash(plans),
                  "protocol": "Score the 2025 liquid books with a model trained on pre-2025 payouts. Seal every top contract and side plus the gap "
                              "from the next contract, directional gap, book size and 55-point share. Price all earlier leaders before fitting probability "
                              "corrections. Use the same held-out 2026 leaders and exact outcomes to compare raw scores, monotone calibration, and a "
                              "regularized correction with the earlier market ranking features and regime. Apply the common 55-point floor to each."}
        write_json(OUT, report)
    settle(report, receipts)


if __name__ == "__main__":
    run()
