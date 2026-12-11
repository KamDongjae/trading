"""Learn cost-sized movement and conditional direction from exact rotation outcomes."""
import argparse
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_leader_rotation_long as rotation
import score_entry_binance_candle_rotation_cost_audit as costs
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from simulation_review import write_json


AUDIT = rotation.AUDIT
OUT = rotation.OUTPUT.with_stem("score_entry_binance_candle_rotation_probability")
HOLDOUT = pd.Timestamp("2026-01-01")
REGIMES = ("up", "down", "surge", "crash")
MODES = ("capacity_reference", "calibrated_by_regime", "calibrated_with_price_context")
OUTCOMES = ("p_long", "p_short", "p_neither")


def load_panel(args):
    if args.study_panel is not None and args.study_panel.is_file():
        frozen = joblib.load(args.study_panel)
        references, *_ = rotation.native.overlap.references(args.proposal_cache)
        if (frozen["source_sha256"] == sha256(Path(rotation.__file__).read_bytes()).hexdigest()
                and frozen["references"] == references):
            return frozen["references"], frozen["books"], frozen["verification"]
    references, calendar, _, _ = rotation.breakout.calendar_data(args.proposal_cache, args.expanded_cache)
    ranks, _ = rotation.scan(calendar)
    scored = {name: rotation.historical_scores(ranks[name], name)[0] for name in rotation.RANKS}
    clocks = rotation.fixed_clock_sample(scored)
    now = min(rotation.native.cash.recent.kst_now(), rotation.native.cash.recent.movement.exchange_clock())
    books, verification = rotation.settle(scored, clocks, now, cache=args.funding_receipts)
    return references, books, verification


def panel(books):
    both = pd.concat(books.values(), ignore_index=True)
    keys = ["signal_at", "contract"]
    exact = both.dropna(subset=["net_pct", "short_net_pct"])
    if exact.groupby(keys)[["net_pct", "short_net_pct"]].nunique().gt(1).any(axis=None):
        raise ValueError("The same contract and clock have different settled payoffs")
    tape = both.sort_values(keys, kind="stable").drop_duplicates(keys).reset_index(drop=True)
    good = tape.net_pct.notna() & tape.short_net_pct.notna()
    long_win, short_win = good & tape.net_pct.gt(0.), good & tape.short_net_pct.gt(0.)
    if (long_win & short_win).any():
        raise ValueError("The three funded outcomes must be mutually exclusive")
    movement = tape.long_capacity + tape.short_capacity
    if movement.gt(1. + 1e-12).any():
        raise ValueError("Prior upward and downward price wins cannot exceed the historical window count")
    direction = (tape.long_capacity + .025) / (movement + .05)
    return tape.assign(known=good, moved=long_win | short_win, long_won=long_win,
                       capacity_known=movement.notna(), movement_prior=movement.fillna(.5).clip(.025, .975),
                       direction_prior=direction.fillna(.5).clip(.025, .975))


def design(rows, head, context):
    field = "movement_prior" if head == "moved" else "direction_prior"
    values = {"intercept": 1., "prior_logit": logit(rows[field]),
              **{regime: rows.market_regime.eq(regime).astype(float) for regime in REGIMES}}
    if context:
        relative = rows.latest_return_pct / rows.prior_atr_pct
        if head == "moved":
            values.update(log_atr=np.log(rows.prior_atr_pct).clip(-3., 3.),
                          absolute_recent_atr=relative.abs().clip(upper=4.),
                          notional=np.log1p(rows.notional_multiple).clip(upper=3.))
        else:
            values.update(relative_momentum=rows.relative_momentum.clip(-2., 2.),
                          recent_atr=relative.clip(-4., 4.),
                          rebound_atr=rows.last_hour_signed_atr.clip(0., 3.))
    matrix = pd.DataFrame(values, index=rows.index)
    if not np.isfinite(matrix.to_numpy()).all():
        raise ValueError("The probability model requires finite pre-entry context")
    return matrix


def fit(history, head, context, *, design_fn=design, nonnegative_fields=()):
    matrix = design_fn(history, head, context)
    x = matrix.to_numpy()
    labels = history[head].to_numpy(dtype=float)
    clock_weight = (1 / history.groupby("signal_at").signal_at.transform("size")).to_numpy()
    weight = float(clock_weight.sum())
    default = np.zeros(len(matrix.columns))
    default[1] = 1.
    observations = {"earlier_actions": len(history), "earlier_effective_clocks": weight, "earlier_wins": int(labels.sum())}
    if weight < MIN_CALIBRATION or min(labels.sum(), len(history) - labels.sum()) < 4:
        return default, {**observations, "fit": "prior_no_calibration", "latest_exit_kst": None}
    penalty = np.full(len(default), 10.)
    penalty[0] = 4.

    def objective(coefficients):
        z = x @ coefficients
        gap = coefficients - default
        loss = np.dot(clock_weight, np.logaddexp(0., z) - labels * z) + .5 * np.dot(penalty, gap ** 2)
        gradient = x.T @ (clock_weight * (expit(z) - labels)) + penalty * gap
        return float(loss), gradient

    # Increasing the corresponding historical evidence may not lower its component probability.
    bounded = {"log_atr", *nonnegative_fields}
    bounds = [(.05, 3.) if name == "prior_logit" else (0., None) if name in bounded else (None, None)
              for name in matrix.columns]
    model = minimize(objective, default, jac=True, method="L-BFGS-B", bounds=bounds)
    if not model.success or not np.isfinite(model.x).all():
        raise ValueError(f"Cost movement and direction calibration failed: {model.message}")
    return model.x, {**observations, "fit": "settled_clock_weighted_logistic", "latest_exit_kst": history.complete_at.max().isoformat(),
                     "coefficients": dict(zip(matrix.columns, model.x.tolist(), strict=True))}


def combine(movement, direction):
    chances = pd.DataFrame({"p_long": movement * direction, "p_short": movement * (1. - direction),
                            "p_neither": 1. - movement}, index=movement.index)
    if not chances.apply(lambda values: values.between(0., 1.).all()).all() or not np.allclose(chances.sum(axis=1), 1., rtol=0., atol=1e-12):
        raise ValueError("Net long, short and neither probabilities must add to one")
    return chances


def forecast(tape):
    outputs = {mode: [] for mode in MODES}
    receipts = []
    with threadpool_limits(limits=1):
        for month, rows in tape.groupby("block_start", sort=True):
            history = AUDIT.recent(tape, month).loc[lambda old: old.known & old.capacity_known]
            targets = {"moved": history, "long_won": history.loc[history.moved]}
            outputs[MODES[0]].append(rows.join(combine(rows.movement_prior, rows.direction_prior)))
            fits = {}
            for name, context in zip(MODES[1:], (False, True), strict=True):
                predictions, notes = {}, {}
                for head, earlier in targets.items():
                    weights, record = fit(earlier, head, context)
                    p = expit(design(rows, head, context).to_numpy() @ weights)
                    predictions[head] = pd.Series(p, index=rows.index)
                    notes[head] = record
                outputs[name].append(rows.join(combine(predictions["moved"], predictions["long_won"])))
                fits[name] = notes
            receipts.append({"month_kst": month.isoformat(), "fits": fits})
    return {name: pd.concat(parts).sort_index() for name, parts in outputs.items()}, receipts


def reliability(rows):
    exact = rows.loc[rows.known]
    if exact.empty:
        return {"settled_actions": 0, "three_class_brier": None, "movement_brier": None, "conditional_direction_brier": None}
    labels = np.column_stack([exact.long_won, exact.moved & ~exact.long_won, ~exact.moved])
    predicted = exact[list(OUTCOMES)].to_numpy()
    raw_move = 1. - exact.p_neither
    direction = (exact.p_long / raw_move).where(exact.moved)
    return {"settled_actions": len(exact), "three_class_brier": float(np.square(predicted - labels).sum(axis=1).mean()),
            "movement_brier": float(np.square(raw_move - exact.moved).mean()),
            "conditional_direction_brier": float(np.square(direction - exact.long_won).mean()) if exact.moved.any() else None}


def actions(rows):
    frames = [rows.assign(verdict="LONG", forecast=rows.p_long, probability=rows.p_long),
              rows.assign(verdict="SHORT", forecast=rows.p_short, probability=rows.p_short, net_pct=rows.short_net_pct)]
    return pd.concat(frames, ignore_index=True)


def allocate(rows):
    ranked = rows.sort_values(["signal_at", "probability", "contract", "verdict"], ascending=[True, False, True, True], kind="stable")
    return rotation.native.BOOK(ranked.drop_duplicates("signal_at"))


def adaptive(rows):
    picks, receipts = [], []
    for month, offered in rows.loc[rows.signal_at.ge(HOLDOUT) & rows.capacity_known].groupby("block_start", sort=True):
        previous = AUDIT.recent(rows, month).loc[lambda past: past.known & past.capacity_known]
        decisions = {}
        for (state, side), choices in offered.groupby(["market_regime", "verdict"]):
            history = previous.loc[previous.market_regime.eq(state) & previous.verdict.eq(side)]
            chosen = allocate(history)
            rule = rotation.native.choose(chosen, include_median_filter=False)["rule"] if len(chosen) >= MIN_CALIBRATION else None
            selected = rotation.native.apply(choices, rule) if rule else choices.iloc[:0]
            picks.append(selected)
            decisions[f"{state}/{side}"] = {"prior_booked": len(chosen), "rule": rule, "offers_passed": len(selected)}
        receipts.append({"month_kst": month.isoformat(), "latest_known_exit_kst": previous.complete_at.max().isoformat() if len(previous) else None,
                         "decisions": decisions})
    return (allocate(pd.concat(picks)) if picks else rows.iloc[:0]), receipts


def evaluate(scored, *, reference_mode=MODES[0]):
    reports, selections = {}, {}
    comparison_key = "same_clock_vs_uncalibrated" if reference_mode == MODES[0] else "same_clock_vs_reference"
    for name, tape in scored.items():
        candidates = actions(tape)
        forced, years = {}, {}
        for year, rows in candidates.groupby(candidates.signal_at.dt.year):
            arm = rows.loc[rows.capacity_known]
            deposits = allocate(arm.loc[arm.probability.ge(TARGET)])
            forced[str(year)] = allocate(rows).set_index("signal_at", drop=False)
            sort_score = {side: score_win_order(group, "probability", ("block_start", "market_regime"))
                          for side, group in rows.dropna(subset=["net_pct"]).groupby("verdict")}
            years[str(year)] = {"calibration": reliability(tape.loc[tape.signal_at.dt.year.eq(year)]),
                                "realized_score_order": sort_score,
                                "forced_same_clocks": AUDIT.quality(forced[str(year)]),
                                "fixed_above_55": costs.robust(deposits),
                                "fixed_55_by_regime": {f"{state}/{side}": costs.robust(group) for (state, side), group in
                                                       deposits.groupby(["market_regime", "verdict"])}}
        adaptive_book, receipts = adaptive(candidates)
        selections[name] = forced
        reports[name] = {"annual": years, "adaptive_holdout": costs.robust(adaptive_book), "threshold_fits": receipts}
    for name in scored:
        if name == reference_mode:
            continue
        for year, alternative in selections[name].items():
            reference = selections[reference_mode][year]
            if not reference.index.equals(alternative.index):
                raise ValueError("The forced ranking comparison changed the set of booked clocks")
            mask = reference.net_pct.notna() & alternative.net_pct.notna()
            diff = alternative.loc[mask, "net_pct"] - reference.loc[mask, "net_pct"]
            proof = reports[name]["annual"][year]
            proof[comparison_key] = {"matched": int(mask.sum()), "delta_net_pct": float(diff.sum()),
                                     "changed_direction": int((reference.verdict.ne(alternative.verdict) & mask).sum()),
                                     "omit_each_month_delta_pct": {month.isoformat(): float(diff.loc[reference.loc[diff.index, "block_start"].ne(month)].sum())
                                                                   for month in sorted(reference.loc[mask, "block_start"].unique())}}
    return reports


def main(args):
    references, books, coverage = load_panel(args)
    tape = panel(books)
    print("Matched exact instrument proposals", int(tape.known.sum()), "across", tape.signal_at.nunique(), "sealed clocks", flush=True)
    forecasts, receipts = forecast(tape)
    results = evaluate(forecasts)
    write_json(OUT, {"references": references, "exact_funding_coverage": coverage, "holdout_starts_kst": HOLDOUT.isoformat(),
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "monthly_fits": receipts, "results": results,
                     "protocol": ("Estimate a funded profitable move and the chance it favors a long conditional on a move. "
                                  "Use normalized historical four-hour price coverage as the increasing prior for both components, "
                                  "monthly settled outcomes for probability calibration, and a separate higher-context specification. "
                                  "Count related alternatives at a signal as one effective training clock. Choose a regime and direction "
                                  "cut from past out-of-time predictions. Compare the identical sealed slots at the original costs and "
                                  "verify that long, short and neither outcomes conserve probability on the same instrument.")})
    print("2026 paper-entry backtest",
          {name: (entry["annual"]["2026"]["fixed_above_55"]["result"]["booked"], entry["adaptive_holdout"]["result"]["booked"])
           for name, entry in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--funding-receipts", type=Path)
    parser.add_argument("--study-panel", type=Path)
    main(parser.parse_args())
