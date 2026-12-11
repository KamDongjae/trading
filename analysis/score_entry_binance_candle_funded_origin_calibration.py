"""Verify source-aware, monotone probability calibration against exact funded outcomes."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

import score_entry_binance_candle_funded_exact_payoff_calibration as calibration
import score_entry_binance_candle_funded_liquidity_loss_score as liquidity
import score_entry_binance_candle_funded_regime_payoff_2025 as new_year
from score_entry_context_calibration import fit_intercept, offsets, weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


AUDIT = calibration.AUDIT
OUT = calibration.OUT.with_stem("score_entry_binance_candle_funded_origin_calibration")
BEFORE_2025, BEFORE_2026 = new_year.BOUNDARY, calibration.BOUNDARY
MODELS = ("regime_offset", "origin_offset", "origin_regime_offset", "origin_regime_slope")
ORIGINAL, LIQUID, SETUP = "original_proposal", "highest_score_across_contracts", "technical_setup"
ORIGINS = (ORIGINAL, LIQUID, SETUP)
TRAIN = (*calibration.TRAIN_COHORTS, *new_year.NEW.values())


def inputs():
    rows, _, costs, calibration_report, confidence_hash = new_year.read_previous()
    source = new_year.OUT.read_bytes()
    previous = json.loads(source)
    if previous["status"] != "settled" or previous["old_report_sha256"] != confidence_hash or any(previous[k] != value for k, value in costs.items()):
        raise ValueError("The earlier calibration and the 2025 extension must use the original paid costs and timings")
    new = pd.DataFrame(previous["settled_orders"]).rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    new = new.assign(cohort=new.cohort.map(new_year.NEW))
    empty = new[calibration.FIELDS].iloc[:0]
    added = calibration.candidates(new[calibration.FIELDS], empty, empty, costs)
    if len(added) != previous["funding_coverage"]["exact_funding"]:
        raise ValueError("Every newly calibrated 2025 row needs its paid four-hour settlement")
    origin = {
        calibration.PAST[0]: ORIGINAL, calibration.PAST[1]: LIQUID,
        new_year.NEW[calibration.fresh.LEGACY]: ORIGINAL, new_year.NEW[calibration.fresh.WIDE]: LIQUID,
        "original_score_55_training": ORIGINAL, "original_score_55_holdout": ORIGINAL,
        "unused_original_score_below_55": ORIGINAL, "balanced_veto_holdout": ORIGINAL,
        "session": SETUP, "transfer": SETUP,
    }
    combined = pd.concat([rows, added], ignore_index=True).sort_values("timestamp", ignore_index=True)
    combined["origin"] = combined.cohort.map(origin)
    extra = json.loads(calibration.fresh.OUT.read_bytes())
    special = pd.DataFrame(extra["settled_orders"])
    special["signal_at"] = pd.to_datetime(special.signal_at, format="ISO8601")
    special["origin"] = special.cohort.map({calibration.fresh.LEGACY: ORIGINAL, calibration.fresh.WIDE: LIQUID})
    keys = ["signal_at", "contract"]
    transfer = combined.cohort.eq(calibration.TRANSFER)
    combined.loc[transfer, "origin"] = special.set_index(keys).origin.reindex(pd.MultiIndex.from_frame(combined.loc[transfer, keys])).to_numpy()
    if combined.origin.isna().any() or combined.timestamp.shift(-1).lt(combined.complete_at).any():
        raise ValueError("Each funded clock must be non-overlapping and have a known candidate source")
    return combined, costs, {"prior_calibration": confidence_hash, "new_2025": sha256(source).hexdigest()}


def fit(rows, prior, *, slope=False):
    if not slope:
        return fit_intercept(rows, prior[0]), 1.
    if rows.empty:
        return prior
    design = np.column_stack([np.ones(len(rows)), offsets(rows.probability)])
    actual = rows.logged_net.gt(0.).to_numpy(dtype=float)
    mass = weighted_windows(rows).to_numpy()
    regularization = np.array([.25, 1.]) * MIN_CALIBRATION

    def loss(parameters):
        prediction = design @ parameters
        difference = parameters - prior
        score = mass @ (np.logaddexp(0., prediction) - actual * prediction)
        penalty = .5 * (regularization @ (difference ** 2))
        gradient = design.T @ (mass * (expit(prediction) - actual)) + regularization * difference
        return score + penalty, gradient

    answer = minimize(loss, np.asarray(prior), jac=True, method="L-BFGS-B", bounds=[(None, None), (.15, 3.)])
    if not answer.success:
        raise ValueError(f"Cannot establish the monotone probability fit: {answer.message}")
    return tuple(answer.x)


def contexts(history, probability, target, mode):
    book = history.assign(probability=history[probability], logged_net=history[target].astype(float))
    if mode == "regime_offset":
        values = {}
        for state in calibration.STATES:
            market = book.market_regime.eq(state)
            values[state] = fit(book.loc[market], fit(book.loc[~market], (0., 1.)))
        return {(origin, state): coefficient for origin in ORIGINS for state, coefficient in values.items()}
    results = {}
    for origin in ORIGINS:
        in_origin = book.origin.eq(origin)
        learn_slope = mode == "origin_regime_slope"
        outside_origin = fit(book.loc[~in_origin], (0., 1.), slope=learn_slope)
        if mode == "origin_offset":
            values = fit(book.loc[in_origin], outside_origin)
            results.update({(origin, state): values for state in calibration.STATES})
            continue
        for state in calibration.STATES:
            market = book.market_regime.eq(state)
            within_origin = fit(book.loc[in_origin & ~market], outside_origin, slope=learn_slope)
            results[origin, state] = fit(book.loc[in_origin & market], within_origin, slope=learn_slope)
    return results


def adjusted(batch, model, column, tuples):
    event = batch[column]
    coefficients = np.asarray([model[key] for key in tuples])
    shift, slope = coefficients[:, 0], coefficients[:, 1]
    calibrated = pd.Series(expit(shift + slope * offsets(event)), index=batch.index)
    return calibrated.where((shift != 0.) | (slope != 1.), event)


def forecast(rows, mode):
    archive = rows.loc[rows.cohort.isin(TRAIN)]
    projections, audit = [], []
    learned = {}
    for month, batch in rows.groupby("block_start"):
        cutoff = BEFORE_2026 if month >= BEFORE_2026 else BEFORE_2025 if month >= BEFORE_2025 else month
        if cutoff not in learned:
            prior = AUDIT.recent(archive, cutoff)
            move = contexts(prior, "move_probability", "exact_move", mode)
            tilt = contexts(prior.loc[prior.exact_move], "long_given_move", "exact_long", mode)
            learned[cutoff] = (prior, move, tilt)
        prior, move, tilt = learned[cutoff]
        groups = list(batch[["origin", "market_regime"]].itertuples(index=False, name=None))
        p_move = adjusted(batch, move, "move_probability", groups)
        p_long = adjusted(batch, tilt, "long_given_move", groups)
        predictions = calibration.published_scores(batch, p_move, p_long)
        projections.append(predictions)
        latest = prior.complete_at.max()
        audit.append({"month_kst": month.isoformat(), "trained_before_kst": cutoff.isoformat(),
                      "latest_prior_exit_kst": latest.isoformat() if pd.notna(latest) else None,
                      "prior_positions_by_source": prior.origin.value_counts().to_dict(),
                      "contexts": {f"{origin}/{state}": {"movement": move[origin, state], "direction": tilt[origin, state]}
                                   for origin, state in move}})
    return pd.concat(projections).sort_values("timestamp"), audit


def compare(rows, accepted):
    raw = rows.p_long.where(rows.verdict.eq("LONG"), rows.p_short)
    baseline = liquidity.original_at_selected_counts(rows.assign(probability=raw), accepted)
    metrics = calibration.outcome(accepted)
    return {**metrics, "same_count_ranked_by_existing_strength": AUDIT.quality(baseline)}


def evaluate(rows):
    after_2025 = rows.loc[rows.signal_at.ge(BEFORE_2025) & rows.signal_at.lt(BEFORE_2026)]
    after_2026 = rows.loc[rows.signal_at.ge(BEFORE_2026)]
    first, receipts_2025 = calibration.volatility.adaptive(rows, after_2025, freeze_at=BEFORE_2025, training_cohorts=TRAIN)
    second, receipts_2026 = calibration.volatility.adaptive(rows, after_2026, freeze_at=BEFORE_2026, training_cohorts=TRAIN)
    holdout = after_2026.loc[~after_2026.cohort.isin(TRAIN) & after_2026.cohort.ne(calibration.TRANSFER)]
    separate = after_2026.loc[after_2026.cohort.eq(calibration.TRANSFER)]
    cases = {label: after_2025.loc[after_2025.cohort.eq(label)] for label in new_year.NEW.values()}
    cases.update({"independent_2026": holdout, "independent_2026_original": holdout.loc[holdout.origin.eq(ORIGINAL)],
                  "independent_2026_setup": holdout.loc[holdout.origin.eq(SETUP)], "prior_selected_2026": separate})
    report = {}
    combined = pd.concat([first, second])
    for label, full in cases.items():
        accepted = combined.loc[combined.index.isin(full.index)]
        report[label] = {"same_clocks": calibration.outcome(full), "fixed_55": compare(full, full.loc[full.probability.ge(TARGET)]),
                         "certified_from_earlier": compare(full, accepted)}
    return report, {"2025": receipts_2025, "2026": receipts_2026}


def run():
    rows, costs, sources = inputs()
    results, evidence, predictions = {}, {}, {}
    for name in MODELS:
        forecast_rows, fits = forecast(rows, name)
        results[name], cuts = evaluate(forecast_rows)
        evidence[name] = {"fit": fits, "cut_decisions": cuts}
        fields = [*calibration.KEYS, "origin", "market_regime", "verdict", "probability", "net_pct",
                  "p_calibrated_long", "p_calibrated_short"]
        predictions[name] = forecast_rows[fields].assign(signal_at=forecast_rows.signal_at.map(pd.Timestamp.isoformat)).to_dict("records")
        print(name, {label: (score["n"], score["wins"], round(score["sum_net_pct"], 2)) for label, item in results[name].items()
                     for score in [item["fixed_55"]["performance"]["observed"]["result"]["verified"]]}, flush=True)
    write_json(OUT, {**costs, "observed_at_kst": kst_now().isoformat(), "exact_positions": len(rows), "source_sha256": sources,
                     "floor": TARGET, "results": results, "chronology": evidence, "predictions": predictions,
                     "protocol": ("Use only prior funded outcomes to adjust cost-covering movement and conditional direction odds. "
                                  "Treat original proposals, ranked liquid-contract searches and technical setups as separate "
                                  "candidate sources. Shrink each source and regime to evidence from other cells. Compare "
                                  "intercepts alone with positive-slope odds calibration. Freeze before 2025 and before 2026, "
                                  "reserve independent calendars and compare equal counts ranked by original strength in the "
                                  "same chosen direction, cohort, month and market regime.")})


if __name__ == "__main__":
    run()
