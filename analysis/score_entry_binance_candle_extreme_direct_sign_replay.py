"""Compare direction models on the original 2022 and December 2023 Binance contracts."""

import numpy as np
import pandas as pd

import score_entry_binance_candle_direct_sign_replay as direct
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


OUT = direct.OUT.with_name("binance_extreme_direct_sign_score_replay.json")
SIZE_IN_LOCAL_VOLATILITY = 1.
SEVERE_PRICE_PCT = 4.


def fit_models(early, *, features, before):
    ordinary, hurdle = direct.cross.fit(early, features=features, before=before)
    log_return = 100. * np.log(early.proxy_price_ratio)
    nonflat = early.proxy_price_ratio.sub(1.).abs().gt(direct.cross.depth.RAW.FLAT_TOLERANCE)
    sign = np.sign(log_return).where(nonflat, 0.).astype(int)
    large = log_return.abs().ge(SIZE_IN_LOCAL_VOLATILITY * early.return_scale)
    label = sign * (1 + large.astype(int))
    if set(label) != {-2, -1, 0, 1, 2}:
        raise ValueError("Each move size and side must be represented in the earlier fit")
    weights = 1. / early.groupby("signal_at").contract.transform("size")
    sized = direct.cross.model().fit(early[list(features)].astype("float32"), label, sample_weight=weights / weights.mean())
    return ordinary, sized, hurdle


def rate_candidates(fitted, rows, *, features):
    ordinary, sized, hurdle = fitted
    anchor = direct.cross.rate_candidates((ordinary, hurdle), rows, features=features)
    inputs = rows[list(features)].astype("float32")
    probabilities = sized.predict_proba(inputs)
    up = probabilities[:, sized.classes_ > 0].sum(axis=1)
    down = probabilities[:, sized.classes_ < 0].sum(axis=1)
    long = up >= down
    return rows.assign(verdict=np.where(long, "LONG", "SHORT"), price_up_probability=up, price_down_probability=down,
                       probability=np.where(long, up * hurdle["LONG"].predict_proba(inputs)[:, 1],
                                            down * hurdle["SHORT"].predict_proba(inputs)[:, 1]),
                       direct_verdict=anchor.verdict, direct_probability=anchor.probability,
                       direct_price_up_probability=anchor.price_up_probability, direct_price_down_probability=anchor.price_down_probability)


def audit_severe(cash, forecasts):
    severe = cash.loc[cash.price_change_pct.abs().ge(SEVERE_PRICE_PCT)]
    for_year = severe.merge(forecasts, on=direct.KEYS, suffixes=("", "_sized"), validate="one_to_one")
    for_year["actual"] = np.where(for_year.price_change_pct.gt(0.), "LONG", "SHORT")
    admitted = for_year.probability.ge(TARGET)
    fields = {"original": "verdict", "direct": "direct_verdict", "move_size": "verdict_sized"}
    return {key: {"n": len(mask), **{arm: int(mask[field].ne(mask.actual).sum())
                                   for arm, field in fields.items()}}
            for key, mask in (("all", for_year), ("original_55", for_year.loc[admitted]))}


def run():
    plans, reports = direct.read_plans()
    fields = [*direct.FORECAST, "direct_verdict", "direct_probability", "direct_price_up_probability", "direct_price_down_probability"]
    training, predictions = direct.predict(plans, fit_models=fit_models, rate_candidates=rate_candidates, forecast_fields=fields)
    plan = {"training": training, "sources_sha256": {year: digest for year, (_, digest) in reports.items()},
            "forecasts": predictions, "threshold_volatility_multiple": SIZE_IN_LOCAL_VOLATILITY, "severe_price_abs_pct": SEVERE_PRICE_PCT}
    calendars = {}
    for year, forecasts in predictions.items():
        cash = direct.recorded_cash(reports[year][0], year)
        forecast = pd.DataFrame(forecasts)
        paired = forecast[[*direct.KEYS, "direct_verdict", "direct_probability"]].rename(
            columns={"direct_verdict": "verdict", "direct_probability": "probability"})
        calendars[year] = {"direct_sign": direct.compare(cash, paired), "move_size": direct.compare(cash, forecast[direct.FORECAST]),
                           "wrong_large_price_moves": audit_severe(cash, forecast)}
    write_json(OUT, {"status": "historical_paired_replay", "observed_at_kst": kst_now().isoformat(),
                     "plan": plan, "seal_sha256": direct.STUDY.proof_hash(plan),
                     "fee_per_side": direct.FEE, "slippage_per_side": direct.SLIP, "hold_minutes": 240, "entry_delay_minutes": 5,
                     "calendars": calendars, "evidence_sha256": direct.STUDY.proof_hash(calendars),
                     "scope": "Fit on January–June 2021 closed hourly proxies. Compare the original direction, direct price-sign "
                              "learning and price-sign learning with distinct ordinary and large moves. Both classifiers use a "
                              "common cost hurdle and the original minute fills and funded outcomes."})
    for year, result in calendars.items():
        print(year, [(name, arm["original_55_same_clocks"]["price_hits"], arm["direct_55"]["wins_at_least"],
                      arm["direct_55"]["entered"], arm["passes"]) for name, arm in result.items() if "original_55_same_clocks" in arm],
              "large wrong", result["wrong_large_price_moves"], flush=True)


if __name__ == "__main__":
    run()
