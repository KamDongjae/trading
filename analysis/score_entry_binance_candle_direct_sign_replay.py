"""Compare direct price-direction learning on previously settled Binance contracts."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_direction as cross
import score_entry_binance_candle_funded_2022_signed_direction as archived
from score_entry_context import FEE, SLIP, entry_returns
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


STUDY, DECEMBER = archived.STUDY, archived.december
OUT = archived.OUT.with_name("binance_direct_sign_score_replay.json")
KEYS = ["signal_at", "contract"]
FEATURES = [*archived.FEATURES, *(f"is_{state}" for state in archived.STATES)]
FORECAST = [*DECEMBER.CLOCK, "contract", "verdict", "probability", "price_up_probability", "price_down_probability"]


def state_inputs(rows):
    return rows.assign(**{f"is_{state}": rows.market_state.eq(state) for state in archived.STATES})


def read_plans():
    plans, reports = {}, {}
    for year, path, key in (("2022", archived.OUT, "plan"), ("2023-12", DECEMBER.OUT, "sealed_plan")):
        raw = path.read_bytes()
        report = json.loads(raw)
        plan = report[key]
        if (STUDY.proof_hash(plan) != report["seal_sha256"] or report["fee_per_side"] != FEE
                or report["slippage_per_side"] != SLIP or report["entry_delay_minutes"] != 5 or report["hold_minutes"] != 240):
            raise ValueError(f"Use the original sealed contracts, clocks and costs for {year}")
        plans[year] = STUDY.CALIBRATION.history.intervals(pd.DataFrame(plan["orders"]))
        reports[year] = report, sha256(raw).hexdigest()
    return plans, reports


def predict(plans, *, fit_models=cross.fit, rate_candidates=cross.rate_candidates, forecast_fields=FORECAST):
    fit_market = archived.market_inputs("trend-efficiency-2022-training", archived.TEST - archived.HOUR)
    market_2022 = archived.market_inputs("trend-efficiency-2023-archive", archived.END - archived.HOUR)
    market = pd.concat([fit_market, market_2022]).loc[lambda rows: ~rows.index.duplicated(keep="last")]
    frames, evidence = archived.archive()
    clocks_2022 = plans["2022"][DECEMBER.CLOCK]
    prior, held = archived.panels(frames, clocks_2022)
    prior = state_inputs(archived.V.add_context(prior, market).dropna(subset=[*archived.FEATURES, "market_state"]))
    fit = prior.loc[prior.complete_at.add(STUDY.AUDIT.SETTLEMENT_LAG).lt(archived.RESIDUAL)].copy()
    fit["proxy_price_ratio"] = np.exp(archived.V.proxy_return(fit) / 100.)
    train = {"before_kst": archived.RESIDUAL.isoformat(), "latest_exit_kst": fit.complete_at.max().isoformat(),
             "rows": len(fit), "clocks": fit.signal_at.nunique(), "features": FEATURES, **evidence}

    # The original 2022 model nominated the contracts. Give the alternative the exact same instruments.
    fixed = plans["2022"][KEYS].merge(held, on=KEYS, how="left", validate="one_to_one")
    plans_2023 = plans["2023-12"][[*DECEMBER.CLOCK, "contract", "ticker"]]
    held_2023 = STUDY.FRESH.score_features(plans_2023, plans_2023.iloc[:0], since=DECEMBER.DATES[3])
    market_2023 = archived.V.payoff.funded.market_history(DECEMBER.DATES[-1], start=DECEMBER.DATES[3])
    offered = {"2022": state_inputs(archived.V.add_context(fixed, market)),
               "2023-12": state_inputs(archived.V.add_context(held_2023, market_2023))}
    forecasts = {}
    with threadpool_limits(limits=2):
        models = fit_models(fit, features=FEATURES, before=archived.RESIDUAL)
        for year, rows in offered.items():
            if (set(map(tuple, rows[KEYS].to_numpy())) != set(map(tuple, plans[year][KEYS].to_numpy()))
                    or rows[[*archived.FEATURES, "market_state"]].isna().any(axis=None)
                    or not rows.market_state.eq(rows.market_regime).all()):
                raise ValueError(f"Missing a sealed contract, closed feature or market regime for {year}")
            rated = rate_candidates(models, rows, features=FEATURES).sort_values("signal_at")
            forecasts[year] = STUDY.settlement.records(rated, forecast_fields)
    return train, forecasts


def recorded_cash(report, year):
    if year == "2022":
        rows = pd.DataFrame(report["orders"])
        bounds = pd.DataFrame(report["funding_mark_bounds"]["per_clock"])
        rows = rows.merge(bounds[[*KEYS, "trial_net_low_pct", "trial_net_high_pct"]], on=KEYS, validate="one_to_one")
        long_only = {row["signal_at"]: row["net_pct"] for row in report["coverage_exact"]["funding_errors"]
                     if row["verdict"] == "LONG"}
    else:
        rows = pd.DataFrame(report["settled_orders"])
        rows = rows.assign(trial_net_low_pct=rows.net_pct, trial_net_high_pct=rows.net_pct)
        long_only = {}
    long_price = (rows.long_net_pct - rows.long_funding_pct).fillna(rows.signal_at.map(long_only))
    ratio = (1. + FEE + long_price / 100.) / (1. - FEE) * (1. + SLIP) / (1. - SLIP)
    if not np.isfinite(ratio).all() or not ratio.gt(0.).all():
        raise ValueError(f"A sealed position in {year} lacks a valid raw price change")
    _, price_net = entry_returns(rows.verdict, 1., ratio)
    new_cash = []
    for bound in ("trial_net_high_pct", "trial_net_low_pct"):
        opposite, price, funding = archived.funding.opposite_returns(rows.assign(price_net_pct=price_net, funding_pct=rows[bound] - price_net))
        new_cash.append(price + funding)
    alternate_exact = rows.short_net_pct.where(rows.verdict.eq("LONG"), rows.long_net_pct)
    exact = alternate_exact.notna()
    if not (np.allclose(new_cash[0][exact], alternate_exact[exact], atol=1.e-9, rtol=0.)
            and np.allclose(new_cash[1][exact], alternate_exact[exact], atol=1.e-9, rtol=0.)):
        raise ValueError("Opposite-side returns must reproduce the stored exact settlements")
    return rows.assign(price_change_pct=100. * (ratio - 1.), opposite=opposite, opposite_low=new_cash[0], opposite_high=new_cash[1])


def summarize(rows):
    prior, trial = archived.interval(rows), archived.interval(rows, "direct")
    raw_sign = rows.price_change_pct.where(rows.price_change_pct.abs().gt(1.e-10), 0.)
    price_hits = {name: int(np.sign(raw_sign).eq(rows[field].map(archived.funding.SIDE)).sum())
                  for name, field in (("original", "verdict"), ("direct", "verdict_direct"))}
    metrics = {"original": prior, "direct": trial, "price_hits": price_hits,
               "changed_side": int(rows.verdict.ne(rows.verdict_direct).sum())}
    if prior["unresolved"] or trial["unresolved"]:
        return metrics
    changed = rows.loc[rows.verdict.ne(rows.verdict_direct)]
    return {**metrics, "losses_avoided": int(changed.direct_net_low_pct.gt(0.).sum() - changed.trial_net_high_pct.gt(0.).sum()),
            "net_delta_lower_pct_points": float((changed.direct_net_low_pct - changed.trial_net_high_pct).sum()),
            "net_delta_upper_pct_points": float((changed.direct_net_high_pct - changed.trial_net_low_pct).sum())}


def compare(replay, forecast):
    forecast = pd.DataFrame(forecast)
    rows = replay.merge(forecast[[*KEYS, "verdict", "probability"]], on=KEYS, suffixes=("", "_direct"), validate="one_to_one")
    if len(rows) != len(replay) or len(rows) != len(forecast):
        raise ValueError("Review both scores on the same contracts and times")
    same = rows.verdict.eq(rows.verdict_direct)
    rows["direct_net_low_pct"] = rows.trial_net_low_pct.where(same, rows.opposite_low)
    rows["direct_net_high_pct"] = rows.trial_net_high_pct.where(same, rows.opposite_high)
    original_55 = rows.loc[rows.probability.ge(TARGET)]
    direct_55 = rows.loc[rows.probability_direct.ge(TARGET)]
    scope = summarize(original_55)
    omit = {month: summarize(original_55.loc[original_55.block_start.ne(month)]) for month in sorted(original_55.block_start.unique())}
    live_candidate = archived.interval(direct_55, "direct")
    meets_sample = live_candidate["unresolved"] == 0 and STUDY.frontier.robust_at_cost(
        direct_55.assign(net_pct=direct_55.direct_net_low_pct))
    paired_improvement = (scope.get("losses_avoided", 0) > 0 and scope.get("net_delta_lower_pct_points", 0.) > 0.
                          and scope["price_hits"]["direct"] > scope["price_hits"]["original"]
                          and all(row.get("losses_avoided", 0) > 0 and row.get("net_delta_lower_pct_points", 0.) > 0. for row in omit.values()))
    return {"all_same_clocks": summarize(rows), "original_55_same_clocks": scope, "omitting_each_original_55_month": omit,
            "original_55_by_regime": {state: summarize(bucket) for state, bucket in original_55.groupby("market_regime")},
            "direct_55": live_candidate, "direct_55_months": int(direct_55.block_start.nunique()),
            "passes": bool(meets_sample and paired_improvement)}


def main():
    plans, reports = read_plans()
    training, forecasts = predict(plans)
    source = {year: digest for year, (_, digest) in reports.items()}
    plan = {"training": training, "forecasts": forecasts, "sources_sha256": source,
            "protocol": "Predict the raw four-hour price sign directly. Fit the cost hurdle separately conditional on that sign. "
            "Fit both on January–June 2021 closed hourly proxies only, and evaluate at 55 and on fixed historical instruments. "
            "Archived minute fills and funding are used for settlement, not training. Historical cohorts with known benchmarks."}
    report = {"status": "historical_paired_replay", "observed_at_kst": kst_now().isoformat(), "plan": plan,
              "seal_sha256": STUDY.proof_hash(plan), "fee_per_side": FEE, "slippage_per_side": SLIP,
              "calendars": {year: compare(recorded_cash(old, year), forecasts[year]) for year, (old, _) in reports.items()}}
    write_json(OUT, report)
    for year, values in report["calendars"].items():
        print(year, values["original_55_same_clocks"], "Direct at 55", values["direct_55"], "passes", values["passes"], flush=True)


if __name__ == "__main__":
    main()
