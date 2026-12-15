"""Walk forward with BTC-adjusted momentum and the existing Binance 55% floor."""
import argparse

import numpy as np
import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


TWO = pair.two
ARCHIVE = TWO.movement.archive
OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_btc_residual.json")
HOUR = pd.Timedelta(hours=1)
LOOKBACK = 14 * 24
MIN_HOURS = 12 * 24
SIGNED = ("signed_btc_residual_4h", "signed_btc_residual_prefill")
ABSOLUTE = ("abs_btc_residual_4h", "abs_btc_residual_prefill")
INPUTS = ("btc_beta", *SIGNED, *ABSOLUTE)
RESIDUAL_DIRECTION = {"direction_fields": [*pair.DIRECTION, *SIGNED],
                      "monotonic_fields": (*strength.ALL_CONSTRAINTS, *SIGNED)}
MODES = {
    "aligned_control": strength.MODELS["aligned_strength"],
    "residual_direction": {**strength.MODELS["aligned_strength"], **RESIDUAL_DIRECTION},
    "residual_direction_and_magnitude": {**RESIDUAL_DIRECTION, "move_fields": [*strength.VOLATILITY_INPUTS, *ABSOLUTE]},
}


def close_returns(bars):
    hourly = bars.sort_index().asfreq("h")
    valid = hourly.volume.gt(0.) & hourly.open.gt(0.) & hourly.close.gt(0.)
    moves = 100 * np.log(hourly.close.where(valid)).diff()
    return moves.set_axis(moves.index + HOUR)


def load_returns(symbol, years):
    source = []
    for year in years:
        try:
            bars = ARCHIVE.history(year, symbol)[["open", "close", "volume"]]
        except FileNotFoundError:
            continue
        source.append(bars)
    if not source:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    rows = pd.concat(source)
    return close_returns(rows.loc[~rows.index.duplicated(keep="last")])


def residual_features(asset, btc):
    """Fit beta on aligned closed hours ending before the four-hour signal window."""
    market = btc.reindex(asset.index)
    joint = asset.notna() & market.notna()
    stock = asset.where(joint).clip(-5., 5.)
    market_clipped = market.where(joint).clip(-5., 5.)
    btc_var = market_clipped.rolling(LOOKBACK, min_periods=MIN_HOURS).var()
    covariance = stock.rolling(LOOKBACK, min_periods=MIN_HOURS).cov(market_clipped)
    beta = covariance.div(btc_var.where(btc_var.gt(1e-12))).shift(4).clip(-1., 4.)
    four_hour = asset.where(joint).rolling(4).sum() - beta * market.where(joint).rolling(4).sum()
    return pd.DataFrame({"btc_beta": beta, "residual_4h": four_hour}, index=asset.index)


def attach(rows, years):
    market = load_returns("BTC", years)
    if market.empty:
        raise ValueError("BTC hourly quotes are required to estimate market-adjusted returns")
    pieces = []
    for ticker, signals in rows.groupby("ticker", sort=False):
        asset = load_returns(ticker, years)
        known = residual_features(asset, market).reindex(pd.DatetimeIndex(signals.signal_at)).set_axis(signals.index)
        sign = np.where(signals.verdict.eq("LONG"), 1., -1.)
        scale = signals.atr_pct.clip(lower=.2)
        relative = 100 * (np.log1p(signals.prefill_move_pct / 100) - known.btc_beta * np.log1p(signals.prefill_market_pct / 100))
        pieces.append(known.assign(signed_btc_residual_4h=sign * known.residual_4h / scale,
                                   signed_btc_residual_prefill=sign * relative / scale).drop(columns="residual_4h"))
    enriched = rows.join(pd.concat(pieces), validate="one_to_one")
    return enriched.assign(**dict(zip(ABSOLUTE, (enriched[field].abs() for field in SIGNED), strict=True)))


def period(ticker, clock, beginning, cutoff, end, options):
    proposals = ticker.loc[ticker.signal_at.ge(beginning) & ticker.signal_at.lt(end)]
    clocks = clock.loc[clock.signal_at.ge(beginning) & clock.signal_at.lt(end)]
    scored, _, fit = pair.fit_and_score(proposals, clocks, cutoff, strength_probes=strength.STRENGTH_PROBES, **options)
    if any(row["native_decreased"] or row["reverse_increased"] for row in fit["full_score_strength_probes"].values()):
        raise ValueError("The final probability must preserve the signal-strength direction")
    return guards.add_wick(pair.choose_action(scored, reverse=True)), {**fit, "holdout_start_kst": cutoff.isoformat()}


def compare(ticker, clock, year, preceding):
    start = pd.Timestamp(year, 1, 1)
    january, july, end = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6), start + pd.DateOffset(years=1)
    fits, prior, choices, policies, reports = {}, {}, {}, {}, {}
    for name, options in MODES.items():
        h2, h2_fit = period(ticker, clock, january, july, start, options)
        fresh, holdout_fit = period(ticker, clock, january, start, end, options)
        prior[name] = h2.loc[h2.complete_at.lt(start)]
        choices[name] = fresh
        fits[name] = {"prior_h2": h2_fit, "holdout": holdout_fit}
    control = choices["aligned_control"]
    common = pair.EXECUTION.DISJOINT(control)
    wick = guards.wick_rule(prior["aligned_control"])
    for name, offers in choices.items():
        if not offers.index.equals(control.index):
            raise ValueError("Every model must see the same quoted opportunity clocks")
        seed = prior[name]
        earlier = preceding[name].loc[preceding[name].signal_at.lt(july)] if name in preceding else seed.iloc[:0]
        ledger = pd.concat([earlier, seed, offers])
        if not ledger.index.is_unique:
            raise ValueError("Monthly decisions require unique out-of-sample predictions")
        adaptive, audit = pooled.pooled_monthly(ledger, offers)
        selected = {"fixed_55": offers.loc[offers.probability.ge(TARGET)], "fixed_55_and_wick": ranges.apply(offers, wick),
                    "monthly_regime_evidence": adaptive}
        if any(rows.probability.lt(TARGET).any() for rows in selected.values()):
            raise ValueError("Every strategy must preserve the 55% floor")
        same = offers.loc[common.index]
        reports[name] = {"fit": fits[name], "monthly_decisions": audit,
                         "policies": {label: pair.policy_summary(rows) for label, rows in selected.items()},
                         "same_slots": {**ranges.outcome(same), "ticker_switches": int(same.ticker.ne(common.ticker).sum()),
                                        "side_switches": int(same.verdict.ne(common.verdict).sum()),
                                        "score_order": score_win_order(same, "probability", strength.COMPARABLE)}}
        policies[name] = selected
    offered_rows = ticker.loc[ticker.signal_at.ge(start) & ticker.signal_at.lt(end)]
    return ({"clocks": len(control), "same_slots": len(common), "ticker_proposals": len(offered_rows),
             "missing_ticker_inputs": {field: int(offered_rows[field].isna().sum()) for field in INPUTS},
             "last_signal_kst": control.signal_at.max().isoformat(), "wick_rule": wick, "models": reports}, choices, policies)


def main():
    sources = ((historical.candidates_2023, {}, (2023,), (2022, 2023)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025), (2023, 2026)),
               (TWO.modern_clocks, {}, (2026,), (2026,)))
    results, coverage, preceding, fills = {}, {}, {}, {}
    for load, options, years, archive_years in sources:
        candidates, _ = load(**options)
        quoted, coverage[load.__name__] = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(attach(quoted, archive_years))
        for year in years:
            result, preceding, strategies = compare(ticker, clock, year, preceding)
            results[str(year)] = result
            for name, policies in strategies.items():
                for label, rows in policies.items():
                    fills.setdefault(name, {}).setdefault(label, []).append(rows)
            print(year, {name: {label: (row["one_position"]["n"], row["one_position"]["wins"], round(row["one_position"]["sum_net_pct"], 2))
                                for label, row in variant["policies"].items()} for name, variant in result["models"].items()}, flush=True)
    aggregate = {name: {label: pair.policy_summary(pd.concat(parts)) for label, parts in policies.items()} for name, policies in fills.items()}
    write_json(OUTPUT, {"stage": "btc_beta_adjusted_closed_candle_signals", "results": results, "all_years": aggregate, "sources": coverage,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP, "win_floor": TARGET,
                        "beta_lookback_hours": LOOKBACK, "beta_min_joint_hours": MIN_HOURS,
                        "protocol": ("Estimate a rolling BTC coefficient from joint closed one-hour log returns, clipping each "
                                     "fit return to five percent in magnitude and beta between minus one and four. Freeze the "
                                     "coefficient before the four-hour signal window. Subtract beta times BTC's log return "
                                     "from the ticker's four-hour return and its closed prefill move. Scale by the logged hourly "
                                     "ATR. Add signed residuals to the strength-constrained direction model and separately "
                                     "test adding their magnitude to the move model. Keep missing results on the same clocks "
                                     "as the control. Use identical costs and one-position slots, the control's optional "
                                     "frozen wick threshold, and monthly decisions from earlier settled forecasts.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
