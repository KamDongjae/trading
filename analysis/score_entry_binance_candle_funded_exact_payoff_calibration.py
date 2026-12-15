"""Recalibrate four-hour USD-M forecasts with previously settled payout and funding evidence."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_frozen_payoff_transfer as fresh
import score_entry_binance_candle_funded_liquidity_loss_score as liquidity
import score_entry_binance_candle_funded_regime_payoff_2024 as history
import score_entry_binance_candle_funded_volatility_score as volatility
from score_entry_context_calibration import fit_intercept, offsets
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


AUDIT, DENSE, PAYOFF = fresh.AUDIT, fresh.DENSE, fresh.payoff
OUT = fresh.OUT.with_stem("score_entry_binance_candle_funded_exact_payoff_calibration")
STATES = volatility.STATES
BOUNDARY = volatility.BOUNDARY
KEYS = ["signal_at", "contract", "cohort"]
SETTINGS = ("references", "fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")
MODELS = ("raw", "pooled_frozen", "regime_frozen", "regime_monthly")
PAST = ("historical_2024_original", "historical_2024_liquid")
TRANSFER = "prior_model_selected_transfer"
TRAIN_COHORTS = (*PAST, *PAYOFF.direction.TRAIN_COHORTS)
FIELDS = [*KEYS, "market_regime", "verdict", "p_long", "p_short", "net_pct", "long_net", "short_net"]


def exact_sources():
    files = {"payoff": PAYOFF.OUT, "history": history.OUT, "transfer": fresh.OUT}
    raw = {name: file.read_bytes() for name, file in files.items()}
    data = {name: json.loads(blob) for name, blob in raw.items()}
    settings = {key: data["payoff"][key] for key in SETTINGS}
    if any(data[name][key] != value for key, value in settings.items() for name in files):
        raise ValueError("Every calibration and evaluation trade must use the same hold, prices and funded costs")
    if data["history"]["status"] != "settled" or data["transfer"]["status"] != "settled":
        raise ValueError("Both additional calendars must have completed funded settlement")
    known = pd.DataFrame(data["payoff"]["predictions"])
    historic = pd.DataFrame(data["history"]["settled_orders"]).rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    historic = historic.assign(cohort=historic.cohort.map({fresh.LEGACY: PAST[0], fresh.WIDE: PAST[1]}))
    if historic.cohort.isna().any() or len(historic) != data["history"]["funding_coverage"]["exact_funding"]:
        raise ValueError("The complete 2024 tape must contain both original and liquid-universe positions")
    return known, historic, data, settings, {name: sha256(blob).hexdigest() for name, blob in raw.items()}


def complete_transfer(args, known, reports, settings):
    book, refs, digest, _ = volatility.evaluation_book(args)
    if refs != settings["references"] or digest != reports["payoff"]["admission_report_sha256"]:
        raise ValueError("The transfer must use the same frozen payoff archive")
    training, live = DENSE.closed_features(book)
    before = training.loc[training.signal_at.ge(BOUNDARY - pd.DateOffset(years=1)) & training.complete_at.lt(BOUNDARY)]
    if len(before) != reports["payoff"]["training_folds"][-1]["training_rows"]:
        raise ValueError("The 2026 payoff fit must reproduce the same pre-2026 hourly calendar")
    with threadpool_limits(limits=2):
        model, _ = PAYOFF.fit_bands(before)
        recomputed = PAYOFF.predict_bands(model, live.loc[live.signal_at.ge(BOUNDARY)])
    fields = ["p_long", "p_short", "expected_long", "expected_short"]
    expected = known.assign(signal_at=pd.to_datetime(known.signal_at, format="ISO8601"))
    expected = expected.loc[expected.signal_at.ge(BOUNDARY)].set_index(KEYS).sort_index()
    current = recomputed.loc[recomputed.cohort.ne(TRANSFER)].set_index(KEYS).sort_index()
    if not current.index.equals(expected.index) or not np.allclose(current[fields], expected[fields], atol=1e-10, rtol=0.):
        raise ValueError("Recomputed transfer probabilities must preserve every existing 2026 raw forecast")
    received = recomputed.loc[recomputed.cohort.eq(TRANSFER), FIELDS + fields[2:]].copy()
    received["signal_at"] = received.signal_at.map(pd.Timestamp.isoformat)
    frozen = pd.DataFrame(reports["transfer"]["settled_orders"])
    proof = frozen.merge(received, on=["signal_at", "contract"], suffixes=("", "_replayed"), validate="one_to_one")
    selected_long = proof.verdict.eq("LONG")
    same_score = proof.p_long.where(selected_long, proof.p_short)
    chosen_value = proof.expected_long.where(selected_long, proof.expected_short)
    if (len(proof) != len(frozen) or len(proof) != len(received)
            or not np.allclose(proof.confidence, same_score, atol=1e-10, rtol=0.)
            or not np.allclose(proof.expected_payout, chosen_value, atol=1e-10, rtol=0.)):
        raise ValueError("The original sealed 2026 transfer must preserve its scores and chosen directions")
    return received[FIELDS], {"archived_forecasts_matched": len(expected), "transfer_scores_matched": len(proof),
                              "training_rows": len(before), "latest_training_exit_kst": before.complete_at.max().isoformat()}


def saved_transfer(prior, digests):
    saved = json.loads(OUT.read_bytes())
    if saved["source_sha256"] != digests:
        raise ValueError("The saved transfer scores must match all three source archives")
    receipt = pd.DataFrame(prior["transfer"]["settled_orders"]).rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    receipt["cohort"] = TRANSFER
    raw = pd.DataFrame(saved["predictions"]["raw"]).rename(columns={"p_calibrated_long": "p_long", "p_calibrated_short": "p_short"})
    raw = raw.loc[raw.cohort.eq(TRANSFER)]
    ref = receipt.merge(raw[[*KEYS, "p_long", "p_short"]], on=KEYS, validate="one_to_one")
    if (len(ref) != len(receipt) or len(ref) != len(raw)
            or not np.allclose(ref.confidence, ref.p_long.where(ref.verdict.eq("LONG"), ref.p_short), atol=1e-10, rtol=0.)):
        raise ValueError("Reused two-direction forecasts must reproduce the original sealed confidence")
    return ref[FIELDS], saved["transfer_score_proof"]


def candidates(known, historic, transfer, settings):
    combined = pd.concat([known[FIELDS], historic[FIELDS], transfer[FIELDS]], ignore_index=True)
    actual = combined.long_net.where(combined.verdict.eq("LONG"), combined.short_net)
    if not np.allclose(actual, combined.net_pct, atol=1e-10, rtol=0.):
        raise ValueError("Original decisions and both exact direction payouts must reconcile")
    move = combined.p_long + combined.p_short
    if not combined[["p_long", "p_short"]].ge(0.).all(axis=None) or not move.between(0., 1. + 1e-10).all():
        raise ValueError("Raw direction probabilities must fit a single three-outcome position")
    if (combined.long_net.gt(0.) & combined.short_net.gt(0.)).any():
        raise ValueError("Both directions cannot win on the same closed price and cost window")
    signal = pd.to_datetime(combined.signal_at, format="ISO8601")
    entry = signal + pd.Timedelta(minutes=settings["entry_delay_minutes"])
    table = combined.rename(columns={"net_pct": "original_net", "verdict": "original_side"})
    table = table.assign(signal_at=signal, timestamp=entry, complete_at=entry + pd.Timedelta(minutes=settings["hold_minutes"]),
                         block_start=signal.dt.to_period("M").dt.start_time,
                         move_probability=move.clip(0., 1.), long_given_move=combined.p_long.div(move.where(move.gt(0.))).fillna(.5),
                         exact_move=combined.long_net.gt(0.) | combined.short_net.gt(0.),
                         exact_long=combined.long_net.gt(0.)).sort_values("timestamp", ignore_index=True)
    if table.timestamp.shift(-1).lt(table.complete_at).any():
        raise ValueError("Calibration and evaluation must remain separate non-overlapping four-hour intervals")
    return table


def log_odds_fit(earlier, head, target):
    source = earlier.assign(probability=earlier[head], logged_net=earlier[target].astype(float))
    common = fit_intercept(source, 0.)
    local = {}
    for regime in STATES:
        mask = source.market_regime.eq(regime)
        outside = fit_intercept(source.loc[~mask], 0.)
        local[regime] = fit_intercept(source.loc[mask], outside)
    return common, local


def published_scores(rows, move, tilt):
    up = move * tilt
    down = move * (1. - tilt)
    select_long = up.ge(down)
    return rows.assign(p_calibrated_long=up, p_calibrated_short=down, probability=up.where(select_long, down),
                       verdict=np.where(select_long, "LONG", "SHORT"),
                       net_pct=rows.long_net.where(select_long, rows.short_net))


def chronological_scores(rows):
    base = rows.loc[rows.cohort.isin(TRAIN_COHORTS)]
    ones, audits = {name: [] for name in MODELS}, []
    for month, batch in rows.groupby("block_start"):
        move, tilt = batch.move_probability, batch.long_given_move
        ones["raw"].append(published_scores(batch, move, tilt))
        details = {}
        for name in MODELS[1:]:
            before = month if name == "regime_monthly" else min(month, BOUNDARY)
            earlier = AUDIT.recent(base, before)
            direction = earlier.loc[earlier.exact_move]
            pooled_move, state_move = log_odds_fit(earlier, "move_probability", "exact_move")
            pooled_long, state_long = log_odds_fit(direction, "long_given_move", "exact_long")
            move_shift = pd.Series(pooled_move, index=batch.index) if name == "pooled_frozen" else batch.market_regime.map(state_move)
            long_shift = pd.Series(pooled_long, index=batch.index) if name == "pooled_frozen" else batch.market_regime.map(state_long)
            adjusted_move = pd.Series(expit(offsets(move) + move_shift), index=batch.index).where(move_shift != 0, move)
            adjusted_long = pd.Series(expit(offsets(tilt) + long_shift), index=batch.index).where(long_shift != 0, tilt)
            ones[name].append(published_scores(batch, adjusted_move, adjusted_long))
            latest = earlier.complete_at.max()
            details[name] = {"before_kst": before.isoformat(), "earlier": len(earlier), "earlier_moved": len(direction),
                             "latest_earlier_exit": latest.isoformat() if pd.notna(latest) else None,
                             "movement_log_odds_offset": pooled_move if name == "pooled_frozen" else state_move,
                             "long_log_odds_offset": pooled_long if name == "pooled_frozen" else state_long}
        audits.append({"month_kst": month.isoformat(), "models": details})
    return {name: pd.concat(batches).sort_values("timestamp") for name, batches in ones.items()}, audits


def outcome(rows):
    direction = rows.exact_long.astype(int)
    observed = np.column_stack([direction, (rows.exact_move & ~rows.exact_long).astype(int), (~rows.exact_move).astype(int)])
    forecast = np.column_stack([rows.p_calibrated_long, rows.p_calibrated_short, 1 - rows.p_calibrated_long - rows.p_calibrated_short])
    return {"performance": fresh.evidence(rows.assign(confidence=rows.probability)),
            "original_direction_same_clocks": AUDIT.quality(rows.assign(net_pct=rows.original_net)),
            "three_outcome_brier": float(np.square(observed - forecast).sum(axis=1).mean()) if len(rows) else None,
            "three_outcome_log_loss": float(-np.multiply(observed, np.log(forecast.clip(1e-10, 1.))).sum(axis=1).mean()) if len(rows) else None}


def previous_risk(settings):
    blob = liquidity.OUT.read_bytes()
    report = json.loads(blob)
    if any(report[k] != value for k, value in settings.items()):
        raise ValueError("The previously fixed liquidity ceiling must retain the same funded costs")
    tails = pd.DataFrame(report["raw_exact_predictions"])
    tails["signal_at"] = pd.to_datetime(tails.signal_at, format="ISO8601")
    tails = tails.set_index(KEYS)[["liquidity_long", "liquidity_short"]]
    ceilings = pd.DataFrame(report["risk_ceiling_audit"]).rename(columns={"side": "verdict", "month_kst": "block_start"})
    ceilings["block_start"] = pd.to_datetime(ceilings.block_start, format="ISO8601")
    exits = pd.to_datetime(ceilings.latest_training_exit, format="ISO8601")
    if (exits.notna() & (exits + AUDIT.SETTLEMENT_LAG).ge(ceilings.block_start)).any():
        raise ValueError("The previously published ceilings must use strictly earlier settlements")
    ceilings = ceilings.set_index(["block_start", "market_regime", "verdict"])[["risk_ceiling"]]
    if not tails.index.is_unique or not ceilings.index.is_unique:
        raise ValueError("Earlier loss forecasts and ceilings must have unique keys")
    return tails, ceilings, sha256(blob).hexdigest()


def apply_risk(fixed, tails, ceilings):
    offered = fixed.join(tails, on=KEYS, validate="one_to_one").join(ceilings, on=["block_start", "market_regime", "verdict"],
                                                                    validate="many_to_one")
    risk = offered.liquidity_long.where(offered.verdict.eq("LONG"), offered.liquidity_short)
    if risk.isna().any():
        raise ValueError("Every scored 2026 direction must have the original pre-entry loss forecast")
    kept = offered.loc[offered.risk_ceiling.isna() | risk.le(offered.risk_ceiling)]
    control = liquidity.original_at_selected_counts(fixed, kept)
    return {"accepted": outcome(kept), "same_count_without_liquidity_ceiling": AUDIT.quality(control),
            "missing_prior_ceiling": int(offered.risk_ceiling.isna().sum())}


def evaluate(projections, tails, ceilings):
    blocks, audit = {}, {}
    for name, rows in projections.items():
        future = rows.loc[rows.signal_at.ge(BOUNDARY)]
        seen = future.cohort.isin(TRAIN_COHORTS)
        moved = future.cohort.eq(TRANSFER)
        samples = {"independent_2026": future.loc[~(seen | moved)], "historical_archive_2026": future.loc[seen],
                   "payoff_selected_transfer_2026": future.loc[moved], "challenge_2025": rows.loc[rows.signal_at.dt.year.eq(2025)]}
        approved, audit[name] = volatility.adaptive(rows, future, freeze_at=None if name == "regime_monthly" else BOUNDARY,
                                                   training_cohorts=TRAIN_COHORTS)
        blocks[name] = {}
        for label, sample in samples.items():
            fixed = sample.loc[sample.probability.ge(TARGET)]
            report = {"all_same_clocks": outcome(sample), "fixed_55": outcome(fixed)}
            if label != "challenge_2025":
                report["certified_from_earlier"] = outcome(approved.loc[approved.index.isin(sample.index)])
                report["fixed_55_with_prior_liquidity_ceiling"] = apply_risk(fixed, tails, ceilings)
            blocks[name][label] = report
    return blocks, audit


def run(args):
    known, historic, prior, settings, digests = exact_sources()
    transfer, verification = saved_transfer(prior, digests) if args.reuse_transfer_scores else complete_transfer(args, known, prior, settings)
    table = candidates(known, historic, transfer, settings)
    forecasts, model_audit = chronological_scores(table)
    tails, ceilings, risk_digest = previous_risk(settings)
    results, cuts = evaluate(forecasts, tails, ceilings)
    fields = [*KEYS, "market_regime", "verdict", "probability", "net_pct", "p_calibrated_long", "p_calibrated_short"]
    details = {name: batch[fields].assign(signal_at=batch.signal_at.map(pd.Timestamp.isoformat)).to_dict("records")
               for name, batch in forecasts.items()}
    write_json(OUT, {**settings, "observed_at_kst": kst_now().isoformat(), "source_sha256": digests,
                     "liquidity_ceiling_report_sha256": risk_digest,
                     "realized_win_floor": TARGET, "transfer_score_proof": verification, "positions": len(table),
                     "models": model_audit, "cuts": cuts, "results": results, "predictions": details,
                     "protocol": ("Learn corrections from previously settled funded outcomes. Separate cost-covering movement "
                                  "from long-versus-short direction conditional on movement. Use a fixed coefficient of one on "
                                  "the original log odds and shrink regime shifts toward the pooled odds from other regimes. "
                                  "Compare before-year and monthly corrections against earlier-only thresholds and matched exact "
                                  "2026 outcomes. Apply the already frozen liquidity veto as a separate comparison. Neither "
                                  "independent 2026 calendar enters estimation or threshold selection.")})
    for name, results_by_sample in results.items():
        report = results_by_sample["independent_2026"]
        print(name, {key: (x["n"], x["wins"], round(x["sum_net_pct"], 3))
                     for key, result in report.items()
                     for x in [result.get("accepted", result)["performance"]["observed"]["result"]["verified"]]}, flush=True)


if __name__ == "__main__":
    parse = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parse.add_argument("--receipts", type=Path, required=True)
    parse.add_argument("--reuse-transfer-scores", action="store_true", help="Reuse reconciled paired 2026 forecasts from the saved report")
    run(parse.parse_args())
