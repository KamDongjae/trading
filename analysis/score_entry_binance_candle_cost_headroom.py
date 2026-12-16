"""Trace exact four-hour losses to price, execution or funding and test a price-margin gate."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_cost_frontier as frontier
import score_entry_binance_candle_vintage_rank_transfer as vintage
from score_entry_context_calibration import offsets, weighted_windows
from score_entry_net_policy_audit import STATES, TARGET, kst_now, observed_target
from simulation_review import write_json


STUDY, SEVERITY, ARCHIVE = vintage.STUDY, vintage.SEVERITY, vintage.ARCHIVE
OUTPUT = vintage.OUT.with_stem("score_entry_binance_candle_cost_headroom")
REGIMES = tuple(state for state in STATES if state != "unknown")
SIDES = ("LONG", "SHORT")
BOUNDARY = pd.Timestamp("2026-01-01")
PRICE_MARGIN = .50
CONDITIONAL_FLOORS = (.75, .85, .90)
RAW, CALIBRATED = "registered", "calibrated_paid_win"


def cash_breakdown(rows):
    fee, slip = (vintage.TERMS[key] for key in ("fee_per_side", "slippage_per_side"))
    sides = rows.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    price = frontier.price_components(sides, fee, slip)
    exact = frontier.at_slippage(price, slip, fee)
    other = frontier.at_slippage(price.assign(verdict=rows.verdict.map({"LONG": "SHORT", "SHORT": "LONG"})), slip, fee)
    other_cash = rows.short_net_pct.where(rows.verdict.eq("LONG"), rows.long_net_pct)
    if (not np.allclose(exact.net_pct, rows.net_pct, atol=1.e-9, rtol=0.)
            or not np.allclose(other.net_pct, other_cash, atol=1.e-9, rtol=0.)
            or not np.allclose(price.funding_before_slipped_entry_pct / (1. + slip), rows.long_funding_pct, atol=1.e-9, rtol=0.)
            or not exact.execution_cost_pct.gt(0.).all() or not exact.fees_pct.gt(0.).all()):
        raise ValueError("Both original payoffs and recovered funding must reconcile at the original modeled costs")
    sign = np.sign(price.raw_price_ratio.sub(1.).where(price.raw_price_ratio.sub(1.).abs().gt(1.e-10), 0.))
    no_funding = exact.price_move_pct - exact.execution_cost_pct - exact.fees_pct
    return rows.assign(price_sign=sign, gross_pct=exact.price_move_pct, after_slippage_pct=exact.price_move_pct - exact.execution_cost_pct,
        before_funding_pct=no_funding, funding_pct=exact.paid_funding_pct, win=rows.net_pct.gt(0.),
        margin_supported=no_funding.gt(PRICE_MARGIN), either_direction_pays=rows.net_pct.gt(0.) | other_cash.gt(0.))


def attribution(rows):
    lost = ~rows.win
    gross = rows.direction_hit
    after_slip = rows.after_slippage_pct.gt(0.)
    before_carry = rows.before_funding_pct.gt(0.)
    labels = {"wrong_or_flat_price_and_loss": lost & ~gross,
              "direction_hit_lost_after_slippage": lost & gross & ~after_slip,
              "direction_hit_lost_after_fees": lost & after_slip & ~before_carry,
              "direction_hit_lost_after_funding": lost & before_carry,
              "win_supported_by_price_after_execution": rows.win & before_carry,
              "win_created_by_funding": rows.win & ~before_carry}
    classes = {label: int(mask.sum()) for label, mask in labels.items()}
    if sum(classes.values()) != len(rows) or not sum(labels.values()).eq(1).all():
        raise ValueError("Each position must have precisely one cost-stage outcome")
    rescue_ceiling = int((gross | rows.win).sum())
    required = (round(100 * TARGET) * len(rows) + 99) // 100
    return {"actual_price_hits": int(gross.sum()), "price_hit_but_lost": int((gross & lost).sum()),
            "either_direction_paid_on_selected_contract": int(rows.either_direction_pays.sum()),
            "wins_if_all_correct_direction_losses_were_rescued": rescue_ceiling,
            "wins_required_for_55": required, "additional_wins_needed_after_rescue": max(0, required - rescue_ceiling),
            "funded": observed_target(rows.net_pct), "outcome_stages": classes}


def design(rows):
    side = rows.verdict.eq("LONG").astype(float)
    left, right = rows.p_long, rows.p_short
    magnitude = left + right
    if not magnitude.between(0., 1. + 1.e-10).all():
        raise ValueError("Two mutually exclusive paid directions must share a valid probability mass")
    state = [rows.market_regime.eq(regime).astype(float) for regime in REGIMES]
    return np.column_stack([offsets(rows.probability), offsets(magnitude.clip(0., 1.)), side, *state, *(x * side for x in state)])


def train(known):
    fit = LogisticRegression(C=.12, max_iter=350)
    paid = fit.fit(design(known), known.win, sample_weight=weighted_windows(known))
    winners = known.loc[known.win]
    durable = LogisticRegression(C=.12, max_iter=350).fit(design(winners), winners.margin_supported,
                                                          sample_weight=weighted_windows(winners))
    return paid, durable


def forecast(rows, models):
    fields = design(rows)
    paid, conditional = (estimator.predict_proba(fields)[:, 1] for estimator in models)
    variants = {RAW: rows, CALIBRATED: rows.assign(probability=paid)}
    for floor in CONDITIONAL_FLOORS:
        variants[f"price_margin_{floor:.2f}"] = rows.assign(probability=np.where(conditional >= floor, paid, 0.))
    return variants


def compare(control, trial):
    booked = SEVERITY.entries(trial)
    fixed, matched = SEVERITY.matched_entries(control, trial, strata=SEVERITY.GROUPS)
    results = SEVERITY.robust_comparison(fixed, matched)
    return {"at_55": attribution(booked), "same_count_at_55": {**results,
        "fixed_price_hits": int(fixed.direction_hit.sum()), "trial_price_hits": int(matched.direction_hit.sum()),
        "passes": bool(results["passes"] and matched.direction_hit.sum() >= fixed.direction_hit.sum())}}


def scope_parts(rows):
    return {"all": rows, **{f"{state}/{side}": rows.loc[rows.market_regime.eq(state) & rows.verdict.eq(side)]
                             for state in REGIMES for side in SIDES}}


def main():
    archives, sources = vintage.source_books()
    history = vintage.historical_rows(archives)
    exact = cash_breakdown(history.loc[history.exact])
    usable = exact.loc[exact.score_side_aligned].copy()
    known = usable.loc[usable.stream.eq("paired_2025") & usable.available_at.lt(BOUNDARY)]
    held = usable.loc[usable.signal_at.ge(BOUNDARY)]
    if known.empty or set(held.stream) != {"earlier_2026", "disjoint_2026"}:
        raise ValueError("Use both separate 2026 calendars after the frozen 2025 fit")
    fits, pieces = [], []
    with threadpool_limits(limits=2):
        for start, rows in known.groupby("block_start", sort=True):
            if start.month < 4:
                continue
            eligible = known.loc[known.available_at.lt(start)]
            pieces.append(forecast(rows, train(eligible)))
            fits.append({"fit_before_kst": start.isoformat(), "latest_receipt_kst": eligible.available_at.max().isoformat(),
                         "positions": len(eligible)})
        predictions = forecast(held, train(known))
    results = {}
    previous = {name: pd.concat([piece[name] for piece in pieces]).sort_index() for name in predictions}
    for calendar, offered in {"all_2026": held, **dict(tuple(held.groupby("stream")))}.items():
        results[calendar] = {context: {name: compare(predictions[CALIBRATED if name.startswith("price_margin_") else RAW].loc[rows.index],
                                     table.loc[rows.index]) for name, table in predictions.items()}
                             for context, rows in scope_parts(offered).items()}
    repeated = {name: [context for context in results["all_2026"]
                       if all(results[calendar][context][name]["same_count_at_55"]["passes"]
                              for calendar in ("earlier_2026", "disjoint_2026"))]
                for name in predictions if name != RAW}
    stream_parts = {"all": usable, **dict(tuple(usable.groupby("stream")))}
    audit = {key: {context: {"all_clock_leaders": attribution(SEVERITY.entries(group, cut=0.)),
                             "raw_55_clock_leaders": attribution(SEVERITY.entries(group))}
                   for context, group in scope_parts(rows).items()} for key, rows in stream_parts.items()}
    combined = {name: pd.concat([previous[name], variant]).sort_index().assign(
                    cohort=lambda table: np.where(table.signal_at.lt(BOUNDARY), "prior_2025_walk", "held_2026"))
                for name, variant in predictions.items()}
    raw = combined[RAW]
    adaptive = ARCHIVE.observe({name: SEVERITY.admission_frames(raw, table) for name, table in combined.items()},
                               "held_2026", cross_calendar=False)
    proof = {"training": {"fit_before_kst": BOUNDARY.isoformat(), "positions": len(known),
                          "latest_receipt_kst": known.available_at.max().isoformat(), "past_folds": fits},
             "coverage": {"exact_candidates": len(exact), "score_direction_aligned": len(usable),
                          "excluded_without_exact_receipt": int((~history.exact).sum()),
                          "held_out_candidates": len(held)}, "historical_cost_stages": audit,
             "independent": results, "passes_both_2026_calendars": repeated, "adaptive_six_hours": adaptive}
    write_json(OUTPUT, {**vintage.TERMS, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": sources, "minimum_price_margin_pct": PRICE_MARGIN, "floor": TARGET,
        "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof), "scope": (
            "Trace the actual recorded return through price move, modeled slippage, fees, and verified funding. The opposite-side payoff "
            "and rescue of all correct-direction losses are hindsight diagnostics on the same instruments and entries. Preserve the published "
            "signal orientation and nominate at most one position per "
            "four-hour clock within each comparison. Fit the chance of a net win and, among wins, the chance its price move still clears "
            "fees and slippage by 0.50 percentage points before funding. A gate uses only the estimated conditional probability. Keep exact "
            "costs unchanged. Compare equal monthly, regime and side trade counts on the 2026 calendars and replay six-hour reviews.")})
    print("Historical positions", audit["all"]["all"]["all_clock_leaders"], flush=True)
    print("Adaptive trades", adaptive["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    main()
