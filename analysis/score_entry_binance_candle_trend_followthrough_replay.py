"""Test closed-candle failed breakouts as a predictor of four-hour price direction."""

import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_nominee_direction_replay as nominee
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


BASE, REF, STUDY, cross = nominee.BASE, nominee.REF, nominee.STUDY, nominee.cross
OUT = cross.OUT.with_stem("score_entry_binance_candle_trend_followthrough_replay")
CACHE = OUT.parent / ".cache/binance_trend_followthrough_proxy.json"
FEATURES = ("early_three_hours", "upper_rejection", "lower_rejection", "upper_breakout", "lower_breakout", "close_location")
MARKET_FIELDS = ("market_change_1h",)
METHODS = ("registered_direction", "trend_momentum", "trend_and_failed_breakout")


def measurements(bars):
    close, high, low = (np.log(bars[column]) for column in ("close", "high", "low"))
    prior_high = high.shift(4).rolling(24).max()
    prior_low = low.shift(4).rolling(24).min()
    recent_high = high.rolling(4).max()
    recent_low = low.rolling(4).min()
    scale = (high - low).shift(4).rolling(24).median().clip(lower=.0005)
    crossed_high, crossed_low = recent_high.gt(prior_high), recent_low.lt(prior_low)
    size = high - low
    added = pd.DataFrame({
        "early_three_hours": 100. * (close.shift(1) - close.shift(4)),
        "upper_rejection": (prior_high - close).clip(lower=0.).where(crossed_high, 0.).div(scale),
        "lower_rejection": (close - prior_low).clip(lower=0.).where(crossed_low, 0.).div(scale),
        "upper_breakout": (close - prior_high).clip(lower=0.).div(scale),
        "lower_breakout": (prior_low - close).clip(lower=0.).div(scale),
        "close_location": (2. * (close - low) - size).div(size.where(size.gt(0.))),
    }, index=bars.index)
    return cross.measurements(bars).join(added, validate="one_to_one")


def orient(rows):
    side = np.where(rows.r4.gt(0.), 1., np.where(rows.r4.lt(0.), -1., np.where(rows.verdict.eq("LONG"), 1., -1.)))
    continuation = rows.original_up_nonflat.where(side == 1., 1. - rows.original_up_nonflat)
    return rows.assign(prior_trend=side, original_follow_probability=continuation)


def predictors(rows, method):
    sign = rows.prior_trend
    scale = (2. * rows.sd24).clip(lower=.25)
    market_scale = rows.avg_atr.clip(lower=.25)
    signed_move = lambda field: np.tanh(sign * rows[field] / scale)
    changes = [signed_move(field) for field in ("r1", "r4", "r12", "r24", "relative4", "relative24")]
    levels = [np.ones(len(rows)), *changes, sign * rows.trend_efficiency12, sign * rows.flow4,
              np.tanh(sign * rows.market_change_4h / market_scale), np.tanh(sign * rows.breadth_bias),
              *(rows.market_regime.eq(state) for state in nominee.rank.REGIMES)]
    if method == "trend_and_failed_breakout":
        upper = sign.gt(0.)
        rejected = rows.upper_rejection.where(upper, rows.lower_rejection)
        extension = rows.upper_breakout.where(upper, rows.lower_breakout)
        recovery = rows.lower_rejection.where(upper, rows.upper_rejection)
        market_final = np.tanh(sign * rows.market_change_1h / market_scale)
        levels.extend([signed_move("early_three_hours"), np.tanh(rejected), np.tanh(extension), np.tanh(recovery),
                       sign * rows.close_location, market_final, np.tanh(rejected) * market_final])
    return pd.DataFrame(dict(enumerate(levels)), index=rows.index).fillna(0.).to_numpy(dtype=float)


def fit_proxy(training, held, reserved):
    moves = training.proxy_price_ratio - 1.
    later = training.loc[moves.abs().gt(cross.depth.RAW.FLAT_TOLERANCE)]
    embargo = reserved[REF.WINDOW].drop_duplicates().sort_values("timestamp")
    periods = later[REF.WINDOW].drop_duplicates()
    if (not later.complete_at.lt(nominee.FIT_BEFORE).all()
            or len(cross.dense.windows.separate_from(periods, embargo)) != len(periods)):
        raise ValueError("Learn continuation only on earlier price windows outside all reserved exact clocks")
    past, current = orient(later), orient(held)
    target = past.proxy_price_ratio.gt(1.).eq(past.prior_trend.gt(0.))
    if target.nunique() != 2:
        raise ValueError("The earlier archive must include both continuation and reversal outcomes")
    probabilities = {METHODS[0]: current.original_up_nonflat}
    anchor = logit(current.original_follow_probability.clip(1.e-4, 1. - 1.e-4))
    training_proof = {}
    for method in METHODS[1:]:
        fit = BASE.regularized_adjustment(past, target, "original_follow_probability", True,
                                         design_matrix=lambda rows, _: predictors(rows, method))
        follow = expit(anchor + predictors(current, method) @ fit)
        probabilities[method] = np.where(current.prior_trend.gt(0.), follow, 1. - follow)
        training_proof[method] = {"windows": len(past), "clocks": past.signal_at.nunique(), "continuation": int(target.sum()),
            "last_proxy_end_kst": past.complete_at.max().isoformat(), "failed_extreme_in_trend": int((past.upper_rejection.where(past.prior_trend.gt(0.), past.lower_rejection) > 0.).sum())}
    current = current.assign(**probabilities, trend_rejected=current.upper_rejection.where(current.prior_trend.gt(0.), current.lower_rejection).gt(0.))
    return {"training": training_proof, "proxy_forecasts": cross.RECORD(current, [*REF.KEYS, *METHODS, "prior_trend", "trend_rejected"])}


def forecasts(book, reserved, parent, hashes, *, cache=CACHE):
    if cache.is_file():
        old = json.loads(cache.read_bytes())
        if old["sources"] == hashes and STUDY.proof_hash(old["proof"]) == old["proof_sha256"]:
            return old["proof"]
    train, held = nominee.panels(book, reserved, parent, supplemental=measurements, extras=FEATURES, market_fields=MARKET_FIELDS)
    print("Learning continuation and reversal on", len(train), "earlier closed contract windows", flush=True)
    with threadpool_limits(limits=2):
        proof = fit_proxy(train, held, reserved)
    write_json(cache, {"sources": hashes, "proof": proof, "proof_sha256": STUDY.proof_hash(proof)})
    return proof


def followthrough_audit(scored, proxy):
    base = scored["trend_momentum"]
    current = scored["trend_and_failed_breakout"]
    actual = current.join(proxy[["prior_trend", "trend_rejected"]], validate="one_to_one")
    actual = actual.assign(base_hit=base.direction_hit, base_net=base.net_pct, base_side=base.verdict)
    cases = {}
    for (calendar, rejected), rows in actual.groupby(["cohort", "trend_rejected"]):
        changes = rows.loc[rows.verdict.ne(rows.base_side)]
        cash = (rows.net_pct - rows.base_net)
        cases.setdefault(calendar, {})["failed_extreme" if rejected else "other"] = {
            "settled_windows": len(rows), "realized_continuation": int(rows.price_sign.eq(rows.prior_trend).sum()),
            "direction_switches": len(changes), "baseline_price_hits": int(rows.base_hit.sum()), "with_rejection_price_hits": int(rows.direction_hit.sum()),
            "net_delta_pct_points": float(cash.sum()), "delta_without_best_change_pct_points": float(cash.sum() - cash.clip(lower=0.).max())}
    return cases


def main():
    book, reserved, parent, costs, hashes = nominee.source_book()
    immutable = forecasts(book, reserved, parent, hashes)
    tape = pd.DataFrame(immutable["proxy_forecasts"])
    tape["signal_at"] = pd.to_datetime(tape.signal_at, format="ISO8601")
    proxy = book[REF.KEYS].merge(tape, on=REF.KEYS, validate="one_to_one", how="left")
    if proxy[[*METHODS, "prior_trend", "trend_rejected"]].isna().any(axis=None):
        raise ValueError("Each original nominee needs both causal price-sign forecasts")
    with threadpool_limits(limits=2):
        arms, calibration = nominee.evaluate(nominee.attach_prior(book), proxy, methods=METHODS)
    outcomes = nominee.verify(arms)
    adaptive = nominee.adaptive_replay(arms[METHODS[0]], arms[METHODS[-1]])
    compact = {name: cross.RECORD(rows, [*cross.FIELDS, "prefill_price_up", "prefill_price_down", "signed_strength"])
               for name, rows in arms.items()}
    proof = {**immutable, "calibration": calibration, "forecasts": compact, "independent": outcomes,
             "failed_extreme_audit": followthrough_audit(arms, proxy), "adaptive_replay": adaptive}
    write_json(OUT, {**costs, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
        "scope": "Compare continuation and reversals after the observed four-hour trend. A failed breakout crosses the earlier 24-hour "
                 "high or low during the four hours before the signal and closes back inside. Use first-half 2025 hourly training "
                 "outside the settlement calendar, exact late-2025 calibration, and independent 2026 four-hour receipts. "
                 "Match the registered forecast on instruments, timing, funding, fees and slippage.",
        "proof": proof, "proof_sha256": STUDY.proof_hash(proof)})
    for name, sections in outcomes.items():
        print(name, {calendar: (row["paired_price_direction"]["all"]["more_correct_directions"],
                                 round(row["paired_price_direction"]["all"]["net_delta_pct_points"], 3))
                     for calendar, row in sections.items()}, flush=True)


if __name__ == "__main__":
    main()
