"""Estimate actual win, ordinary-loss and severe-loss sizes for fixed four-hour entries."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit

import score_entry_binance_candle_funded_exact_payoff_calibration as calibration
import score_entry_binance_candle_funded_liquidity_loss_score as liquidity
from score_entry_context_calibration import fit_intercept, offsets
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


AUDIT, FRESH = calibration.AUDIT, calibration.fresh
OUT = calibration.OUT.with_stem("score_entry_binance_candle_funded_payout_magnitudes")
BOUNDARY = calibration.BOUNDARY
MODE = "regime_monthly"
MIN_OUTCOME = 4
KEYS = calibration.KEYS
VARIANTS = ("scaled_mean", "separate_severe_loss")
MODEL_TRAINING = calibration.TRAIN_COHORTS


def inputs():
    source = calibration.OUT.read_bytes()
    scored = json.loads(source)
    old, historic, receipts, settings, sources = calibration.exact_sources()
    if scored["source_sha256"] != sources or any(scored[key] != value for key, value in settings.items()):
        raise ValueError("The calibrated scores and both settled directions must use the same sources")
    extra, proof = calibration.saved_transfer(receipts, sources)
    tape = calibration.candidates(old, historic, extra, settings)
    forecasts = pd.DataFrame(scored["predictions"][MODE])
    forecasts["signal_at"] = pd.to_datetime(forecasts.signal_at, format="ISO8601")
    fields = ["p_calibrated_long", "p_calibrated_short", "verdict", "probability", "net_pct"]
    rows = tape.merge(forecasts[[*KEYS, *fields]], on=KEYS, validate="one_to_one")
    exact = rows.long_net.where(rows.verdict.eq("LONG"), rows.short_net)
    if len(rows) != len(tape) or len(rows) != len(forecasts) or not np.allclose(exact, rows.net_pct, atol=1e-10, rtol=0.):
        raise ValueError("The calibrated chosen direction must reproduce its original exact funded payout")
    data = FRESH.ROTATION.ARCHIVE.ROOT / "history_binance"
    symbols = json.loads((data / "_symbols.json").read_text(encoding="utf-8-sig"))
    rows["ticker"] = rows.contract.map({contract: meta["coin"] for contract, meta in symbols.items()})
    timeline = ["signal_at", "timestamp", "complete_at", "block_start", "market_regime"]
    featured = FRESH.score_features(rows, rows[timeline].iloc[:0], since=pd.Timestamp("2024-01-01"))
    if len(featured) != len(rows):
        raise ValueError("Every paid trade must retain its pre-entry closed-hour price volatility")
    tails, _, fingerprint = calibration.previous_risk(settings)
    if scored["liquidity_ceiling_report_sha256"] != fingerprint:
        raise ValueError("The payout model must use the original earlier liquidity estimates")
    featured = featured.join(tails, on=KEYS, validate="one_to_one")
    featured = featured.assign(return_scale=2. * featured.sd24.clip(lower=.125))
    return featured.sort_values("timestamp"), settings, sha256(source).hexdigest(), fingerprint, proof


def paired(rows):
    data = []
    for side in ("long", "short"):
        p = rows[f"p_calibrated_{side}"]
        amount = rows[f"{side}_net"]
        risk = rows[f"liquidity_{side}"]
        data.append(rows.assign(p_win=p, amount=amount, direction=side.upper(),
                                conditional_tail=(risk / (1. - p).clip(lower=1e-6)).clip(0., 1.)))
    return pd.concat(data, ignore_index=True)


def weights(previous, upcoming):
    score = (upcoming.p_win.to_numpy()[:, None] - previous.p_win.to_numpy()) / .10
    vol = (np.log(upcoming.return_scale.to_numpy())[:, None] - np.log(previous.return_scale.to_numpy())) / .50
    matching_state = upcoming.market_regime.to_numpy()[:, None] == previous.market_regime.to_numpy()
    return np.exp(-.5 * (score ** 2 + vol ** 2)) * np.where(matching_state, 1., .25)


def magnitude(previous, upcoming, weight, category, fallback, fallback_category):
    observed = (previous.amount.abs() / previous.return_scale).loc[category].to_numpy()
    pooled = (fallback.amount.abs() / fallback.return_scale).loc[fallback_category]
    support = len(pooled)
    if support < MIN_OUTCOME:
        return pd.Series(np.nan, index=upcoming.index)
    local = weight[:, category.to_numpy()]
    scaled = (local @ observed + MIN_CALIBRATION * pooled.mean()) / (local.sum(axis=1) + MIN_CALIBRATION)
    return scaled * upcoming.return_scale


def forecast_side(previous, upcoming, fallback):
    kern = weights(previous, upcoming)
    win, tail = previous.amount.gt(0.), previous.amount.le(liquidity.LOSS)
    pooled_win, pooled_tail = fallback.amount.gt(0.), fallback.amount.le(liquidity.LOSS)
    gain = magnitude(previous, upcoming, kern, win, fallback, pooled_win)
    loss = magnitude(previous, upcoming, kern, ~win, fallback, ~pooled_win)
    ordinary = magnitude(previous, upcoming, kern, ~win & ~tail, fallback, ~pooled_win & ~pooled_tail)
    severe = magnitude(previous, upcoming, kern, tail, fallback, pooled_tail)

    losing = kern[:, ~win.to_numpy()]
    prior_tail_share = float(pooled_tail.sum() / max(1, (~pooled_win).sum()))
    empirical_tail = (losing @ tail.loc[~win].to_numpy(dtype=float) + MIN_CALIBRATION * prior_tail_share) / (
        losing.sum(axis=1) + MIN_CALIBRATION)
    aligned = previous.loc[~win & previous.conditional_tail.notna()]
    fitted = fit_intercept(aligned.assign(probability=aligned.conditional_tail, logged_net=aligned.amount.le(liquidity.LOSS).astype(float)), 0.)
    corrected = pd.Series(expit(offsets(upcoming.conditional_tail) + fitted), index=upcoming.index)
    tail_probability = corrected.fillna(pd.Series(empirical_tail, index=upcoming.index))
    split_loss = (1. - tail_probability) * ordinary + tail_probability * severe
    p = upcoming.p_win
    return upcoming.assign(expected_gain=gain, expected_loss=loss, expected_tail_loss=severe, loss_tail_share=tail_probability,
                           breakeven_scaled=loss / (gain + loss),
                           breakeven_tail=split_loss / (gain + split_loss),
                           scaled_mean=p * gain - (1. - p) * loss,
                           separate_severe_loss=p * gain - (1. - p) * split_loss), len(aligned)


def forecast(rows, *, freeze_at=None):
    both = paired(rows)
    earlier = both.loc[both.cohort.isin(MODEL_TRAINING)]
    offers = both.loc[both.direction.eq(both.verdict)]
    pieces, audit = [], []
    for month, offered in offers.groupby("block_start"):
        cutoff = month if freeze_at is None or month < freeze_at else freeze_at
        previous = AUDIT.recent(earlier, cutoff)
        sample_sizes = {}
        for side, future in offered.groupby("direction"):
            history = previous.loc[previous.direction.eq(side)]
            fallback = history if len(history) >= MIN_CALIBRATION else previous
            priced, tail_samples = forecast_side(history, future, fallback)
            sample_sizes[side] = {"same_side": len(history), "paired_tail_training_losses": tail_samples}
            pieces.append(priced)
        latest = previous.complete_at.max()
        audit.append({"month_kst": month.isoformat(), "before_kst": cutoff.isoformat(), "prior_positions": previous.signal_at.nunique(),
                      "latest_prior_exit_kst": latest.isoformat() if pd.notna(latest) else None, "sides": sample_sizes})
    return pd.concat(pieces).sort_values("timestamp"), audit


def compare(rows, baseline):
    proof = FRESH.evidence(rows.assign(confidence=rows.probability))
    raw = liquidity.original_at_selected_counts(baseline, rows)
    old = AUDIT.quality(raw)
    new = proof["observed"]["result"]["verified"]
    return {"results": proof, "same_counts_by_original_score": old,
            "net_delta_same_counts_pct": new["sum_net_pct"] - old["verified"]["sum_net_pct"],
            "losses_avoided_same_counts": old["verified"]["losses"] - new["losses"],
            "severe_losses_avoided_same_counts": old["verified"]["losses_at_least_8_pct"] - new["losses_at_least_8_pct"]}


def samples(data):
    releasable = data.loc[data.signal_at.ge(BOUNDARY)]
    archived = releasable.cohort.isin(MODEL_TRAINING)
    separate = releasable.cohort.eq(calibration.TRANSFER)
    return {"independent_2026": releasable.loc[~(archived | separate)], "archive_2026": releasable.loc[archived],
            "payoff_selected_transfer_2026": releasable.loc[separate], "prior_challenge_2025": data.loc[data.signal_at.dt.year.eq(2025)]}


def evaluate(data, frozen):
    reports = {}
    cuts = {}
    variants = {}
    for model in VARIANTS:
        valid = data.loc[data[model].gt(0.)]
        picks, cuts[model] = calibration.volatility.adaptive(valid, valid.loc[valid.signal_at.ge(BOUNDARY)],
                                                            freeze_at=BOUNDARY if frozen else None,
                                                            training_cohorts=MODEL_TRAINING)
        variants[model] = picks
    for label, rows in samples(data).items():
        fixed = rows.loc[rows.probability.ge(TARGET)]
        result = {"calibrated_55": AUDIT.quality(fixed), "variants": {}}
        for mode, measure in zip(VARIANTS, ("breakeven_scaled", "breakeven_tail"), strict=True):
            paid = fixed.loc[fixed[mode].gt(0.)]
            report = {"expected_net_positive_at_55": compare(paid, fixed),
                      "median_estimated_breakeven": float(fixed[measure].median()) if fixed[measure].notna().any() else None,
                      "estimates_at_55": int(fixed[mode].notna().sum())}
            if label != "prior_challenge_2025":
                admitted = variants[mode].loc[variants[mode].index.isin(rows.index)]
                report["earlier_certified"] = compare(admitted, rows)
            result["variants"][mode] = report
        reports[label] = result
    return reports, cuts


def run():
    tape, settings, digest, loss_digest, pairing = inputs()
    reports, traces, predictions = {}, {}, {}
    for mode in ("frozen_before_2026", "monthly"):
        frozen = mode == "frozen_before_2026"
        predicted, history = forecast(tape, freeze_at=BOUNDARY if frozen else None)
        reports[mode], cuts = evaluate(predicted, frozen)
        traces[mode] = {"fit_history": history, "earlier_cut_decisions": cuts}
        columns = [*KEYS, "market_regime", "verdict", "probability", "net_pct", "return_scale", "expected_gain", "expected_loss",
                   "expected_tail_loss", "loss_tail_share", "breakeven_scaled", "breakeven_tail", *VARIANTS]
        current = predicted.loc[predicted.signal_at.ge(BOUNDARY), columns]
        current = current.assign(signal_at=current.signal_at.map(pd.Timestamp.isoformat))
        predictions[mode] = current.astype(object).where(current.notna(), None).to_dict("records")
        for sample, stats in reports[mode].items():
            print(mode, sample, {name: (q["n"], q["wins"], round(q["sum_net_pct"], 3))
                                 for name, result in stats["variants"].items()
                                 for q in [result["expected_net_positive_at_55"]["results"]["observed"]["result"]["verified"]]}, flush=True)
    write_json(OUT, {**settings, "entry_model": MODE, "observed_at_kst": kst_now().isoformat(), "entry_report_sha256": digest,
                     "liquidity_forecast_sha256": loss_digest, "pairing_evidence": pairing, "paired_entry_clocks": len(tape),
                     "severe_threshold_pct": liquidity.LOSS, "win_target": TARGET, "results": reports,
                     "chronology": traces, "predictions": predictions,
                     "protocol": ("Learn payout magnitudes from both sides on earlier funded windows. Normalize payouts by "
                                  "completed-hour volatility for the individual contract. Compare one non-winning payout "
                                  "estimate with a mixture of ordinary and severe losses plus the earlier liquidity risk. "
                                  "Leave direction and the four-hour hold fixed. Compare positive expected-net admissions "
                                  "against equal counts from the same cohort, month, regime and side. Independent 2026 windows "
                                  "supply neither fitting labels nor threshold decisions.")})


if __name__ == "__main__":
    run()
