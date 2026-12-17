"""Compare absolute price targets on the same sealed four-hour Binance contracts."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from threadpoolctl import threadpool_limits

import prob_model
import score_entry_binance_candle_direction_confidence as confidence
import score_entry_binance_candle_pool_score_calibration as archive
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


OUT = archive.OUT.with_stem("score_entry_binance_candle_target_horizon_replay")
HISTORY = Path(prob_model.BINANCE_HISTORY_DIR)
START = pd.Timestamp("2026-01-01")
CALIBRATION = pd.Timestamp("2025-10-01")
HOUR = pd.Timedelta(hours=1)
FIELDS = ("rsi", "d_e20", "d_e60", "atr_pct", "vol_z", "r4", "r24", "btc_r24")
MARKS = tuple(f"market_{state}" for state in confidence.REGIMES)
METHODS = {"absolute_24h": "moves24", "absolute_4h": "moves4", "exact_4h": "price_sign"}
GUARDED = "exact_4h_with_loss_gate"
REPLAY, STUDY = archive.REPLAY, archive.PARENT.STUDY
SIDES = ("LONG", "SHORT")


def read_bars(path, *, with_turnover=False):
    raw = path.read_bytes()
    columns = ["ts_kst", "open", "high", "low", "close", "volume"]
    if with_turnover:
        columns.append("value")
    bars = pd.read_csv(BytesIO(raw), usecols=lambda name: name in columns)
    bars["ts_kst"] = pd.to_datetime(bars.ts_kst, format="ISO8601")
    bars = bars.drop_duplicates("ts_kst", keep="last").set_index("ts_kst").sort_index().asfreq("h")
    return bars, sha256(raw).hexdigest()


def closed_features(bars, traded):
    return prob_model.build_features(bars).loc[traded, list(FIELDS[:-1])].shift(freq=HOUR)


def bar_inputs(path):
    """Use open timestamps for prices, and expose a feature only after its bar closes."""
    bars, digest = read_bars(path)
    traded = bars.volume.gt(0.) & bars.close.gt(0.)
    close = bars.close.where(traded)
    moves = pd.DataFrame({f"moves{h}": np.sign(close.shift(-h) / close - 1.) for h in (4, 24)}).shift(freq=HOUR)
    return closed_features(bars, traded), moves, digest


def attach(rows, directory=HISTORY):
    hashes = {}
    btc, _, hashes["BTC"] = bar_inputs(directory / "binance_BTC_1h.csv")
    work = rows.assign(feature_at=rows.signal_at.dt.floor("h"))
    work["btc_r24"] = work.feature_at.map(btc.r24)
    records = []
    for ticker, offers in work.groupby("ticker", sort=False):
        path = directory / f"binance_{ticker}_1h.csv"
        if path.is_file():
            features, moves, hashes[ticker] = bar_inputs(path)
            records.append(offers.join(features.join(moves), on="feature_at", validate="many_to_one"))
    result = pd.concat(records).sort_index().replace([np.inf, -np.inf], np.nan)
    for state, name in zip(confidence.REGIMES, MARKS, strict=True):
        result[name] = result.market_regime.eq(state).astype(float)
    return result.dropna(subset=list(FIELDS)), hashes


def scale(rows):
    feature = rows[list(FIELDS)]
    spread = ((feature.quantile(.75) - feature.quantile(.25)) / 1.349).where(lambda value: value.gt(0.), 1.)
    return feature.median(), spread


def design(rows, fitted_scale):
    center, spread = fitted_scale
    feature = ((rows[list(FIELDS)] - center) / spread).clip(-4., 4.)
    return np.column_stack([feature, rows[list(MARKS)]])


def classify(rows, target, fitted_scale):
    if min(int(target.sum()), int((~target).sum())) < 12:
        raise ValueError("Insufficient earlier examples for both classifier outcomes")
    return LogisticRegression(C=.15, max_iter=300).fit(design(rows, fitted_scale), target,
                                                       sample_weight=weighted_windows(rows))


def fit(known, boundary):
    # The longest target matures at the close exactly 24 hours after the feature clock.
    available = (known.feature_at + 24 * HOUR).where(known.feature_at + 24 * HOUR > known.complete_at,
                                                    known.complete_at)
    available += STUDY.AUDIT.SETTLEMENT_LAG
    rows = known.loc[available.lt(boundary)].dropna(subset=[*METHODS.values(), "long_net_pct", "short_net_pct"])
    fitted_scale = scale(rows)
    directions, cost, loss = {}, {}, {}
    for method, field in METHODS.items():
        each = rows.loc[rows[field].ne(0.)]
        directions[method] = classify(each, each[field].gt(0.), fitted_scale)
    for side, sign in zip(SIDES, (1., -1.), strict=True):
        net = rows[f"{side.lower()}_net_pct"]
        correct = rows.loc[rows.price_sign.eq(sign)]
        cost[side] = classify(correct, net.loc[correct.index].gt(0.), fitted_scale)
        adverse = rows.loc[net.le(0.)]
        magnitude = -net.loc[adverse.index].clip(lower=-20.)
        loss[side] = Ridge(alpha=24.).fit(design(adverse, fitted_scale), magnitude,
                                         sample_weight=weighted_windows(adverse))
    return (fitted_scale, directions, cost, loss), {"boundary_kst": boundary.isoformat(), "rows": len(rows),
        "latest_label_ready_kst": available.loc[rows.index].max().isoformat()}


def predict(rows, models):
    fitted_scale, directions, cost, loss = models
    matrix = design(rows, fitted_scale)
    hurdle = {side: model.predict_proba(matrix)[:, 1] for side, model in cost.items()}
    adverse = {side: model.predict(matrix).clip(0., 20.) for side, model in loss.items()}
    forecasts = {}
    for label, model in directions.items():
        up = model.predict_proba(matrix)[:, 1]
        long = up >= .5
        signed = 2. * up - 1.
        probability = np.where(long, up * hurdle["LONG"], (1. - up) * hurdle["SHORT"])
        verdict = np.where(long, "LONG", "SHORT")
        forecasts[label] = rows.assign(price_up_probability=up, price_down_probability=1. - up,
            signed_strength=signed, probability=probability, verdict=verdict,
            net_pct=np.where(long, rows.long_net_pct, rows.short_net_pct),
            direction_hit=rows.price_sign.eq(np.where(long, 1., -1.)),
            expected_loss=(1. - probability) * np.where(long, adverse["LONG"], adverse["SHORT"]),
            passes_loss_gate=True)
    return forecasts


def evidence(base, candidate, unguarded):
    eligible = candidate.loc[candidate.passes_loss_gate]
    selected = REPLAY.entries(eligible)
    base_hits = base.price_sign.eq(np.where(base.verdict.eq("LONG"), 1., -1.))
    net = selected.net_pct
    matched = REPLAY.robust_comparison(*REPLAY.matched_entries(base, eligible, strata=REPLAY.GROUPS))
    matched_against_unguarded = REPLAY.robust_comparison(*REPLAY.matched_entries(unguarded, eligible, strata=REPLAY.GROUPS))
    loss = net.loc[net.le(0.)]
    return {"nominees": len(candidate), "registered_price_hits": int(base_hits.sum()),
        "price_hits": int(candidate.direction_hit.sum()),
        "same_clocks_without_admission": REPLAY.outcome(base, candidate),
        "admitted_at_55": observed_target(net), "losses_below_minus_5": int(loss.lt(-5.).sum()),
        "average_loss_pct": float(loss.mean()) if len(loss) else None,
        "direction_correct_but_not_profitable": int((selected.direction_hit & net.le(0.)).sum()),
        "internal_alignment": int(candidate.verdict.eq(np.where(candidate.signed_strength.ge(0.), "LONG", "SHORT")).sum()),
        "matched_count_cost": matched, "matched_vs_exact_4h": matched_against_unguarded}


def main():
    known, sources = confidence.training_book()
    raw, _, terms, held_sources = archive.source_book()
    book = pd.concat([known, raw], ignore_index=True)
    book, feature_hashes = attach(book)
    known = book.loc[book.signal_at.lt(START)]
    held = book.loc[book.signal_at.ge(START)].copy()
    if held[archive.PARENT.REF.KEYS].duplicated().any() or not held.signal_at.dt.year.eq(2026).all():
        raise ValueError("Use the original exact 2026 contract clocks")
    with threadpool_limits(limits=1):
        first, timing = fit(known, CALIBRATION)
        recent = known.loc[known.signal_at.ge(CALIBRATION)]
        scored = predict(recent, first)["exact_4h"]
        cut = scored.groupby("verdict").expected_loss.quantile(.75)
        if not set(SIDES) <= set(cut.index):
            raise ValueError("Require out-of-time risk references for both sides")
        final, timing_final = fit(known, START)
        forecasts = predict(held, final)
    exact = forecasts["exact_4h"]
    retained = exact.expected_loss.le(exact.verdict.map(cut))
    forecasts[GUARDED] = exact.assign(passes_loss_gate=retained)
    plan_columns = ["signal_at", "contract", "verdict", "cohort", "market_regime", "price_up_probability",
                    "signed_strength", "probability", "expected_loss", "passes_loss_gate"]
    plan = {name: REPLAY.archive.cross.RECORD(rows, plan_columns) for name, rows in forecasts.items()}
    scopes = {"all": held, **dict(tuple(held.groupby("cohort")))}
    outcomes = {}
    for name, sample in scopes.items():
        rows = sample.index
        results = {method: evidence(sample, trial.loc[rows], exact.loc[rows]) for method, trial in forecasts.items()}
        contexts = {f"{state}/{side}": evidence(held.loc[group.index], group, exact.loc[group.index])
                    for (state, side), group in exact.loc[rows].groupby(["market_regime", "verdict"])}
        outcomes[name] = {"results": results, "exact_4h_contexts": contexts}
    frames = {method: REPLAY.admission_frames(held, forecasts[method].loc[forecasts[method].passes_loss_gate])
              for method in ("exact_4h", GUARDED)}
    adaptive = {calendar: archive.PARENT.walk.observe(frames, calendar, cross_calendar=True,
                                                     cuts=archive.PARENT.policy.CUTS)
                for calendar in sorted(held.cohort.unique())}
    result = {"outcomes": outcomes, "six_hour_rules": adaptive}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": {**sources, **held_sources}, "hourly_sha256": feature_hashes,
        "coverage": {"held_original": len(raw), "held_with_closed_features": len(held), "training_with_closed_features": len(known)},
        "fit_chronology": [timing, timing_final], "loss_cut_basis": "2025 Q4, predicted from before October, by chosen side",
        "loss_cuts": cut.to_dict(), "plan": plan, "seal_sha256": STUDY.proof_hash(plan),
        "evidence": result, "evidence_sha256": STUDY.proof_hash(result)})
    for calendar, scope in outcomes.items():
        for label, metrics in scope["results"].items():
            paid = metrics["admitted_at_55"]
            print(calendar, label, metrics["price_hits"], "/", metrics["nominees"], "direction hits;",
                  paid["wins"], "/", paid["n"], "paid wins;", round(paid["sum_net_pct"], 3), flush=True)


if __name__ == "__main__":
    main()
