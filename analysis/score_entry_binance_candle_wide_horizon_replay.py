"""Train on earlier USD-M contracts and compare on the same exact four-hour ledger."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import prob_model
import score_entry_binance_candle_cross_section_direction as cross
import score_entry_binance_candle_funded_regime_transition_direction as regimes
import score_entry_binance_candle_target_horizon_replay as replay
from score_entry_context import entry_returns
from score_entry_binance_candle_probability_readback import temperature
from score_entry_net_policy_audit import kst_now, observed_target
from simulation_review import write_json


OUT = replay.OUT.with_stem("score_entry_binance_candle_wide_horizon_replay")
EARLY = pd.Timestamp("2025-01-01")
WIDE_END = replay.CALIBRATION
HOUR = replay.HOUR
MIN_LISTED = pd.Timedelta(days=90)
TOP_TURNOVER = 120
MOVE_CAP = 20.
WIDTHS = (4, 24)
INPUTS = [*replay.FIELDS, *replay.MARKS]
ARMS = ("wide_24h", "wide_4h", "wide_4h_exact_calibrated", "wide_4h_exact_with_payoff_gate")
METRICS = replay.REPLAY


def panel_rows(bars, *, start=EARLY, fit_before=WIDE_END, phases=(0,)):
    # The decision uses the previous fully closed hour. Hourly labels start at the next hour's open.
    traded = bars.volume.gt(0.) & bars.open.gt(0.) & bars.close.gt(0.)
    available = bars.index[traded]
    if not len(available):
        return pd.DataFrame()
    features = replay.closed_features(bars, traded)
    clocks = features.index[(features.index >= max(start, available[0] + MIN_LISTED))
                            & (features.index + 24 * HOUR < fit_before) & (features.index.hour % 4).isin(phases)]
    if not len(clocks):
        return pd.DataFrame()
    volume = bars["value"] if "value" in bars else bars.volume * bars.close
    turnover = volume.where(traded).rolling(24, min_periods=20).sum().shift(freq=HOUR)
    results = features.loc[clocks].assign(turnover=turnover.reindex(clocks))
    fill = bars.open.where(traded).reindex(clocks)
    for horizon in WIDTHS:
        uninterrupted = traded.rolling(horizon).sum().shift(1 - horizon).eq(horizon)
        exit_price = bars.close.where(traded).shift(1 - horizon).where(uninterrupted).reindex(clocks)
        results[f"move{horizon}"] = 100. * (exit_price / fill - 1.)
        if horizon == 4:
            for side in replay.SIDES:
                _, net = entry_returns(pd.Series(side, index=clocks), fill, exit_price)
                results[f"net_{side}"] = net
    return results.dropna(subset=["turnover", *replay.FIELDS[:-1]]).rename_axis("clock").reset_index()


def build_panel(folder, *, start=EARLY, fit_before=WIDE_END, phases=(0,)):
    btc, _, _ = replay.bar_inputs(folder / "binance_BTC_1h.csv")
    market = regimes.market_history(fit_before, start=start, history=folder).market_state
    hashes, parts = {}, []
    for path in sorted(folder.glob("binance_*_1h.csv")):
        ticker = path.name.removeprefix("binance_").removesuffix("_1h.csv")
        if ticker in prob_model.V3_STABLES or prob_model.v3_is_multiplier(ticker):
            continue
        bars, hashes[path.name] = replay.read_bars(path, with_turnover=True)
        if bars.empty or bars.index[0] + MIN_LISTED + 24 * HOUR >= fit_before or bars.index[-1] < start:
            continue
        rows = panel_rows(bars, start=start, fit_before=fit_before, phases=phases)
        if len(rows):
            parts.append(rows.assign(ticker=ticker))
    book = pd.concat(parts, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    # Rank eligibility before removing rows whose later prices are unavailable.
    book = book.sort_values(["clock", "turnover", "ticker"], ascending=[True, False, True])
    top = book.loc[book.groupby("clock").cumcount().lt(TOP_TURNOVER)].copy()
    top["btc_r24"] = top.clock.map(btc.r24)
    top["market_regime"] = top.clock.map(market)
    for state, name in zip(replay.confidence.REGIMES, replay.MARKS, strict=True):
        top[name] = top.market_regime.eq(state).astype(float)
    usable = top.dropna(subset=[*INPUTS, "market_regime", "move4", "move24", "net_LONG", "net_SHORT"])
    if usable.empty or not (usable.clock + 24 * HOUR).lt(fit_before).all():
        raise ValueError("Wide labels must mature before the calibration period")
    print("Earlier hourly training", len(usable), "of", len(top), "archived contract-windows", flush=True)
    return usable, hashes, len(top)


def fit_panel(rows, *, widths=WIDTHS, fit_payoff=True):
    inputs = rows[INPUTS].astype("float32")
    weights = 1. / rows.groupby("clock").ticker.transform("size")
    prices, hurdle = {}, {}
    for hours in widths:
        target = np.sign(rows[f"move{hours}"])
        if set(target) != {-1., 0., 1.}:
            raise ValueError("Use all observed price movement classes")
        prices[hours] = cross.model().fit(inputs, target, sample_weight=weights / weights.mean())
    for side, sign in zip(replay.SIDES, (1., -1.), strict=True):
        correct = np.sign(rows.move4).eq(sign)
        own = weights.loc[correct]
        hurdle[side] = cross.model().fit(inputs.loc[correct], rows.loc[correct, f"net_{side}"].gt(0.),
                                         sample_weight=own / own.mean())
    payoff = None
    if fit_payoff:
        payoff = HistGradientBoostingRegressor(max_iter=90, max_leaf_nodes=18, min_samples_leaf=160,
                                               l2_regularization=12., early_stopping=False, random_state=41)
        payoff.fit(inputs, rows.move4.clip(-MOVE_CAP, MOVE_CAP), sample_weight=weights / weights.mean())
    return prices, hurdle, payoff


def predict_offers(rows, fitted):
    prices, hurdle, payoff = fitted
    inputs = rows[INPUTS].astype("float32")
    cost = {side: model.predict_proba(inputs)[:, 1] for side, model in hurdle.items()}
    gross = payoff.predict(inputs)
    expected = {side: entry_returns(pd.Series(side, index=rows.index), 1., 1. + gross / 100.)[1]
                for side in replay.SIDES}
    return {width: model.predict_proba(inputs) for width, model in prices.items()}, cost, expected


def calibrate(rows, forecasts):
    if (not rows.signal_at.ge(WIDE_END).all()
            or not (rows.complete_at + replay.STUDY.AUDIT.SETTLEMENT_LAG).lt(replay.START).all()):
        raise ValueError("Calibrate on later exact fills settled before the held-out year")
    prices, cost, _ = forecasts
    down, _, up = prices[4].T
    nonflat = rows.price_sign.ne(0.).to_numpy()
    price_fit = temperature(rows.loc[nonflat].assign(probability=(up / (up + down))[nonflat],
                                                    logged_net=rows.loc[nonflat, "price_sign"]))
    cost_fit = {}
    for side, sign in zip(replay.SIDES, (1., -1.), strict=True):
        correct = rows.price_sign.eq(sign).to_numpy()
        cost_fit[side] = temperature(rows.loc[correct].assign(probability=cost[side][correct],
                                                          logged_net=rows.loc[correct, f"{side.lower()}_net_pct"]))
    return price_fit, cost_fit


def adjust(probability, fitted):
    slope, intercept = fitted
    return expit(intercept + slope * logit(np.clip(probability, 1.e-6, 1. - 1.e-6)))


def direction_score(values, cost):
    down, _, up = values.T
    long = up >= down
    return down, up, long, np.where(long, up * cost["LONG"], down * cost["SHORT"])


def score(rows, values, cost, expected):
    down, up, long, score = direction_score(values, cost)
    sign = np.where(long, 1., -1.)
    return rows.assign(price_up_probability=up, price_down_probability=down, signed_strength=up - down,
        verdict=np.where(long, "LONG", "SHORT"), probability=score,
        direction_hit=rows.price_sign.eq(sign), net_pct=np.where(long, rows.long_net_pct, rows.short_net_pct),
        expected_net_proxy=np.where(long, expected["LONG"], expected["SHORT"]), passes_loss_gate=True)


def comparisons(held, estimates, calibration):
    prices, cost, expected = estimates
    base24, base4 = (score(held, prices[width], cost, expected) for width in (24, 4))
    down, flat, up = prices[4].T
    up = (1. - flat) * adjust(up / (up + down), calibration[0])
    corrected = np.column_stack([1. - flat - up, flat, up])
    costs = {side: adjust(cost[side], parameters) for side, parameters in calibration[1].items()}
    exact = score(held, corrected, costs, expected)
    gated = exact.assign(passes_loss_gate=exact.expected_net_proxy.gt(0.))
    return dict(zip(ARMS, (base24, base4, exact, gated), strict=True))


def rate_plan(records, held, keys):
    forecasts = pd.DataFrame(records)
    forecasts["signal_at"] = pd.to_datetime(forecasts.signal_at, format="ISO8601")
    columns = [*keys, "timestamp", "complete_at", "block_start", "long_net_pct", "short_net_pct", "price_sign"]
    rows = forecasts.join(held[columns].set_index(keys), on=keys, validate="one_to_one")
    identity = [*keys, "cohort", "market_regime"]
    if (not rows[identity].reset_index(drop=True).equals(held[identity].reset_index(drop=True))
            or rows[["long_net_pct", "short_net_pct", "price_sign"]].isna().any(axis=None)):
        raise ValueError("Preserve each sealed position on the common funded calendar")
    long = rows.verdict.eq("LONG")
    return rows.set_axis(held.index).assign(net_pct=rows.long_net_pct.where(long, rows.short_net_pct).to_numpy(),
                                            direction_hit=rows.price_sign.eq(np.where(long, 1., -1.)).to_numpy())


def summarize(rows, trial, exact, narrow):
    outcome = replay.evidence(rows, trial, exact)
    eligible = trial.loc[trial.passes_loss_gate]
    entered = METRICS.entries(eligible)
    outcome["matched_vs_narrow_4h"] = METRICS.robust_comparison(*METRICS.matched_entries(narrow, eligible, strata=METRICS.GROUPS))
    outcome["by_regime_and_side_at_55"] = {
        f"{state}/{side}": {**observed_target(group.net_pct), "price_hits": int(group.direction_hit.sum()),
                            "traded_contracts": int(group.contract.nunique())}
        for (state, side), group in entered.groupby(["market_regime", "verdict"])
    }
    outcome["omit_each_repeated_contract_at_55"] = {
        contract: observed_target(entered.loc[entered.contract.ne(contract), "net_pct"])
        for contract, count in entered.contract.value_counts().items() if count >= 2
    }
    return outcome


def main():
    previous_bytes = replay.OUT.read_bytes()
    previous = json.loads(previous_bytes)
    actual, prior_hashes = replay.confidence.training_book()
    raw, _, terms, source_hashes = replay.archive.source_book()
    if (previous["status"] != "historical_validation"
            or replay.STUDY.proof_hash(previous["plan"]) != previous["seal_sha256"]):
        raise ValueError("Preserve the preceding narrow-trained archive")
    upstream = {**prior_hashes, **source_hashes, replay.OUT.name: sha256(previous_bytes).hexdigest()}
    keys = replay.archive.PARENT.REF.KEYS
    if OUT.exists():
        report = json.loads(OUT.read_bytes())
        if (report["sources"] != upstream or any(report[key] != value for key, value in terms.items())
                or replay.STUDY.proof_hash(report["plan"]) != report["seal_sha256"]):
            raise ValueError("Refresh settlement diagnostics without changing the original fit or choices")
        held = raw
    else:
        panel, hourly_hashes, candidates = build_panel(replay.HISTORY)
        book, offer_hashes = replay.attach(pd.concat([actual, raw], ignore_index=True))
        earlier = book.loc[book.signal_at.ge(WIDE_END) & book.signal_at.lt(replay.START)
                           & (book.complete_at + replay.STUDY.AUDIT.SETTLEMENT_LAG).lt(replay.START)]
        held = book.loc[book.signal_at.ge(replay.START)]
        if not held[keys].reset_index(drop=True).equals(raw[keys].reset_index(drop=True)):
            raise ValueError("Preserve every exact held-out contract and signal clock")
        with threadpool_limits(limits=2):
            frozen = fit_panel(panel)
            calibration = calibrate(earlier, predict_offers(earlier, frozen))
            estimates = comparisons(held, predict_offers(held, frozen), calibration)
        fields = [*keys, "cohort", "market_regime", "verdict", "price_up_probability", "price_down_probability", "signed_strength", "probability",
                  "expected_net_proxy", "passes_loss_gate"]
        plan = {name: cross.RECORD(rows, fields) for name, rows in estimates.items()}
        report = {**terms, "sources": upstream, "hourly_sha256": hourly_hashes, "offer_hourly_sha256": offer_hashes, "held_clocks": len(held),
            "wide_fit": {"rows": len(panel), "clocks": int(panel.clock.nunique()), "tickers": int(panel.ticker.nunique()),
                         "selected_before_missing_quotes": candidates, "latest_24h_label_kst": (panel.clock.max() + 24 * HOUR).isoformat(),
                         "fit_before_kst": WIDE_END.isoformat(), "top_by_previous_24h_turnover": TOP_TURNOVER},
            "exact_calibration": {"rows": len(earlier), "ends_before_kst": replay.START.isoformat(),
                                  "latest_verified_receipt_kst": (earlier.complete_at.max() + replay.STUDY.AUDIT.SETTLEMENT_LAG).isoformat(),
                                  "parameters": calibration},
            "plan": plan, "seal_sha256": replay.STUDY.proof_hash(plan)}
    forecasts = {name: rate_plan(rows, held, keys) for name, rows in report["plan"].items()}
    narrow = rate_plan(previous["plan"]["exact_4h"], held, keys)
    exact = forecasts[ARMS[2]]
    outcomes = {}
    for calendar, base in [("all", held), *held.groupby("cohort")]:
        rows = base.index
        outcomes[calendar] = {name: summarize(base, trial.loc[rows], exact.loc[rows], narrow.loc[rows]) for name, trial in forecasts.items()}
    frames = {name: METRICS.admission_frames(held, trial.loc[trial.passes_loss_gate]) for name, trial in forecasts.items() if name in ARMS[1:]}
    adaptive = {name: replay.archive.PARENT.walk.observe(frames, name, cross_calendar=True, cuts=replay.archive.PARENT.policy.CUTS)
                for name in sorted(held.cohort.unique())}
    evidence = {"outcomes": outcomes, "six_hour_rules": adaptive}
    write_json(OUT, {**report, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "evidence": evidence, "evidence_sha256": replay.STUDY.proof_hash(evidence)})
    for calendar, methods in outcomes.items():
        for name, row in methods.items():
            paid = row["admitted_at_55"]
            print(calendar, name, row["price_hits"], "/", row["nominees"], "price hits;",
                  paid["wins"], "/", paid["n"], "paid wins;", round(paid["sum_net_pct"], 3), flush=True)


if __name__ == "__main__":
    main()
