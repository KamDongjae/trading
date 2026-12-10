"""Replay confirmed Binance long entries with four hours measured from the fill."""
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_archive_4h as archive
import score_entry_binance_up_long_market as study
from score_entry_binance_hourly_2026 import disjoint
from score_entry_context import entry_returns
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


OUTPUT = archive.ROOT / "results/score_entry_binance_up_long_execution.json"
RULES = {"original_open": 0, "next_open_control": 1, "pullback_close": 1, "same_hour_reclaim": 1,
         "momentum_confirmation": 1, "two_hour_reclaim": 2}
QUANTILES = (.95, .98, .99)


def quote_panel(rows):
    pieces = []
    for ticker, sample in rows.groupby("ticker", sort=False):
        through = int(sample.timestamp.dt.year.max())
        bars = archive.history(through, ticker, ranges=True).asfreq("1h")
        start = sample.timestamp.min() - pd.Timedelta(hours=1)
        finish = sample.timestamp.max() + pd.Timedelta(hours=5)
        bars = bars.loc[start:finish]
        active = bars.volume.gt(0) & bars.open.gt(0) & bars.close.gt(0)
        close = bars.close.where(active)
        result = {"prior_close": close.shift(), "close_1": close, "low_1": bars.low.where(active & bars.low.gt(0)),
                  "close_2": close.shift(-1)}
        label = pd.Series("LONG", index=bars.index)
        for delay in sorted(set(RULES.values())):
            # The fill opens a new candle. Its fourth candle closes exactly four hours later.
            complete = active.rolling(4).sum().shift(-3 - delay).eq(4)
            _, net = entry_returns(label, bars.open.shift(-delay), close.shift(-3 - delay))
            result[f"net_delay_{delay}"] = net.where(complete)
        quote = pd.DataFrame(result).reindex(sample.timestamp)
        quote.index = sample.index
        pieces.append(quote)
    merged = rows.join(pd.concat(pieces), validate="one_to_one")
    np.testing.assert_allclose(merged.net_delay_0, merged.net_pct, rtol=1e-11, atol=1e-9, equal_nan=False)
    return merged


def triggers(rows):
    scale = rows.atr_pct.clip(lower=.2)
    first = 100 * (rows.close_1 / rows.prior_close - 1) / scale
    low = 100 * (rows.low_1 / rows.prior_close - 1) / scale
    return {"original_open": rows.net_pct.notna(), "next_open_control": rows.close_1.notna(),
            "pullback_close": first.le(-.25), "same_hour_reclaim": low.le(-.50) & first.ge(0),
            "momentum_confirmation": first.ge(.50),
            "two_hour_reclaim": first.le(-.25) & rows.close_2.ge(rows.prior_close)}


def with_entry(rows, signals, rule, cut):
    delay = RULES[rule]
    scope = rows.linear_core.ge(cut) & signals[rule]
    proposed = rows.loc[scope].copy()
    proposed["signal_at"] = proposed.timestamp
    proposed["timestamp"] += pd.Timedelta(hours=delay)
    proposed["complete_at"] = proposed.timestamp + pd.Timedelta(hours=4)
    proposed["net_pct"] = proposed[f"net_delay_{delay}"]
    end = pd.to_datetime((proposed.signal_at.dt.year + 1).astype(str) + "-01-01")
    observed = proposed.loc[proposed.net_pct.notna() & proposed.complete_at.lt(end)]
    return observed.assign(probability=observed.linear_core, block_start=observed.signal_at.dt.to_period("M").dt.start_time)


def measure_pair(candidate, baseline, calendar):
    matched = baseline.loc[baseline.index.isin(candidate.index)]
    assert len(matched) == len(candidate)
    net = candidate.net_pct
    matched_net = matched.net_pct.reindex(candidate.index)
    return {"all": observed_target(net), "one_position": observed_target(disjoint(candidate).net_pct),
            "original_open_same_signals": observed_target(matched_net),
            "paid_delay_gain_pct": float(net.sum() - matched_net.sum()),
            "amount_without_entry_month": {month.isoformat(): observed_target(candidate.loc[candidate.block_start.ne(month), "net_pct"])
                                           for month in calendar}}


def select(calibration, thresholds):
    signals = triggers(calibration)
    qualified, nearest = [], []
    for rule in RULES:
        if rule in ("original_open", "next_open_control"):
            continue
        for name, cut in thresholds.items():
            tested = with_entry(calibration, signals, rule, cut)
            slot = disjoint(tested)
            if len(slot) < MIN_CALIBRATION or tested.block_start.nunique() < 2:
                continue
            overall, one = tested.net_pct, slot.net_pct
            rank = (min(float(overall.sum()), float(one.sum())), float(one.gt(0).mean()), len(one))
            nearest.append((rank, (rule, name)))
            if target_hit(overall) and target_hit(one) and all(target_hit(tested.loc[tested.block_start.ne(month), "net_pct"])
                                                              for month in tested.block_start.unique()):
                qualified.append((rank, (rule, name)))
    return {"qualified_rule": max(qualified, key=lambda item: item[0])[1] if qualified else None,
            "best_supported_by_net": max(nearest, key=lambda item: item[0])[1] if nearest else None,
            "qualified_count": len(qualified), "supported_count": len(nearest)}


def evaluate(rows, thresholds, selection):
    signals = triggers(rows)
    baseline = with_entry(rows, signals, "original_open", thresholds["all"])
    calendar = sorted(rows.block_start.unique())
    output = {rule: {name: measure_pair(with_entry(rows, signals, rule, cut), baseline, calendar)
                     for name, cut in thresholds.items()} for rule in RULES}
    for key in ("qualified_rule", "best_supported_by_net"):
        chosen = selection[key]
        if chosen is not None:
            output[key] = output[chosen[0]][chosen[1]]
    return output


def main():
    bundle = joblib.load(study.online.ATR_BUNDLE)
    with threadpool_limits(limits=4):
        features = study.load_panel(bundle)
        forecasts, training = study.fit_scores(features)
        quotes = quote_panel(forecasts)
        validation = quotes.loc[quotes.timestamp.lt(study.HOLDOUT_START)]
        holdout = quotes.loc[quotes.timestamp.ge(study.HOLDOUT_START)]
        assert validation.complete_at.lt(study.HOLDOUT_START).all()
        thresholds = {"all": 0., **{f"top_{round(100 * (1 - q))}": float(validation.linear_core.quantile(q)) for q in QUANTILES}}
        selection = select(validation, thresholds)
        years = {"2025": evaluate(validation, thresholds, selection), "2026": evaluate(holdout, thresholds, selection)}
    write_json(OUTPUT, {"stage": "retrospective_year_holdout", "score_revision": bundle["revision"],
                        "training": training, "fee_per_side": archive.FEE, "slippage_per_side": archive.SLIP,
                        "target_win_rate": TARGET, "thresholds_from_2025": thresholds, "selection": selection,
                        "protocol": "Keep the early positive Binance signals and score from the 2023-2024 training split. The original fill is the next open. Delayed entries wait for one or two completed candles before filling at the following open, then hold for exactly four hours. Reject gaps in the four-hour holding window. Keep the same costs and test criteria fixed from 2025 onto 2026. The original-open comparison on those same raw signals is paired retrospectively because the confirmation candle is not yet known at the original open.",
                        "years": years})
    print(selection, flush=True)
    for year, results in years.items():
        chosen = results.get("best_supported_by_net")
        if chosen:
            print(year, chosen["all"], chosen["one_position"], chosen["original_open_same_signals"], flush=True)


if __name__ == "__main__":
    main()
