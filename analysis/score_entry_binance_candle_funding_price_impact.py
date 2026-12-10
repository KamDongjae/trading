"""Test liquidity-normalized adverse price moves on frozen Binance funding trades."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_continuation_veto as controls
import score_entry_binance_candle_funding_protective_exits as archived
import score_entry_binance_candle_funding_taker_response as tape
from score_entry_binance_candle_prefill_loss_filter import matched_count
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


PLAN = controls.PLAN
ARCHIVE = PLAN.TWO.movement.archive
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_price_impact.json")
RULES = {"typical_hourly_turnover": (.20, .35), "prefill_turnover_ratio": (.20, .35, .65, .80),
         "hourly_turnover_ratio": (.20, .35, .65, .80), "prefill_adverse_impact": (.65, .80),
         "hourly_adverse_impact": (.65, .80), "hourly_adverse_with_turnover": (.65, .80)}
HOUR = pd.Timedelta(hours=1)


def hourly_history(ticker):
    pieces = []
    try:
        pieces.append(ARCHIVE.history(2023, ticker)[["close", "volume", "value"]])
    except FileNotFoundError:
        pass
    recent = ARCHIVE.ROOT / "history_binance" / f"binance_{ticker}_1h.csv"
    if recent.is_file():
        pieces.append(pd.read_csv(recent, usecols=["ts_kst", "close", "volume", "value"], parse_dates=["ts_kst"]).set_index("ts_kst"))
    bars = pd.concat(pieces) if pieces else pd.DataFrame(columns=["close", "volume", "value"], index=pd.DatetimeIndex([]), dtype=float)
    hourly = bars.loc[~bars.index.duplicated(keep="last")].sort_index().asfreq("1h")
    valid = hourly.close.gt(0.) & hourly.volume.gt(0.) & hourly.value.gt(0.)
    close, value = hourly.close.where(valid), hourly.value.where(valid)
    normal = value.shift(4).rolling(168, min_periods=112).median()
    move = (100. * close.pct_change(4, fill_method=None)).where(valid.rolling(5).sum().eq(5))
    return pd.DataFrame({"typical_hourly_turnover": normal, "hourly_turnover_ratio": value.rolling(4).sum() / (4 * normal),
                         "hourly_move": move})


def attach(rows, lookup):
    frame = lookup.reindex(pd.MultiIndex.from_frame(rows[["contract", "signal_at"]])).set_axis(rows.index)
    available = frame.archived_prefill_move.notna()
    if not np.allclose(frame.loc[available, "archived_prefill_move"], rows.loc[available, "prefill_move_pct"], atol=1e-10, rtol=0.):
        raise ValueError("The pre-entry quote turnover must share the frozen entry-price tape")
    market = hourly_history("BTC").hourly_move
    history = pd.concat([hourly_history(ticker).reindex(group.signal_at - HOUR).set_axis(group.index)
                         for ticker, group in rows.groupby("ticker", sort=False)])
    featured = rows.join(history, validate="one_to_one")
    market_move = market.reindex(rows.signal_at - HOUR).set_axis(rows.index)
    sign = rows.verdict.map({"LONG": -1., "SHORT": 1.})
    if not rows.atr_pct.gt(0.).all() or sign.isna().any():
        raise ValueError("Adverse impact requires a known side and positive pre-entry ATR")
    prefill = 15 * frame.quote_turnover / featured.typical_hourly_turnover
    adverse_prefill = (sign * (rows.prefill_move_pct - rows.prefill_market_pct) / rows.atr_pct).clip(lower=0.)
    adverse_hourly = (sign * (featured.hourly_move - market_move) / rows.atr_pct).clip(lower=0.)
    hourly_scale = np.sqrt(featured.hourly_turnover_ratio.where(featured.hourly_turnover_ratio.gt(0.)))
    return featured.assign(prefill_quote_turnover=frame.quote_turnover, prefill_turnover_ratio=prefill,
                           prefill_adverse_impact=adverse_prefill / np.sqrt(prefill.where(prefill.gt(0.))),
                           hourly_adverse_impact=adverse_hourly / hourly_scale, hourly_adverse_with_turnover=adverse_hourly * hourly_scale)


def keep(rows, rule):
    values = rows[rule["field"]]
    unsafe = values.gt(rule["cut"]) if rule["quantile"] > .5 else values.lt(rule["cut"])
    return rows.loc[~unsafe]


def fit(known, rules=RULES):
    candidates = []
    if len(known) < MIN_CALIBRATION or known.block_start.nunique() < 3:
        return {"eligible_history_slots": len(known), "rule": None}
    for field, quantiles in rules.items():
        observed = known[field].dropna()
        if len(observed) < MIN_CALIBRATION:
            continue
        for quantile, value in observed.quantile(quantiles).items():
            rule = {"field": field, "quantile": quantile, "cut": float(value)}
            picked = keep(known, rule)
            if not MIN_CALIBRATION <= len(picked) < len(known) or picked.block_start.nunique() < 3 or not target_hit(picked.net_pct):
                continue
            result = controls.compare(known, picked)
            if result["same_count_losses_avoided"] <= 0 or result["deep_losses_avoided_vs_same_count"] < 0:
                continue
            omissions = result["omit_each_month"]
            worst = min(v["same_count_net_delta_pct"] for v in omissions.values())
            if worst > 1e-10 and all(v["same_count_losses_avoided"] >= 0 and v["same_count_deep_losses_avoided"] >= 0
                                     and target_hit(picked.loc[picked.block_start.ne(pd.Timestamp(month)), "net_pct"])
                                     for month, v in omissions.items()):
                candidates.append({**rule, "worst_month_omission_net_delta_pct": worst, "retained_trades": len(picked)})
    rule = max(candidates, key=lambda r: (r["worst_month_omission_net_delta_pct"], r["retained_trades"]), default=None)
    return {"eligible_history_slots": len(known), "rule": rule}


def apply_before(history, sample, boundary, rules=RULES):
    known = history.loc[history.complete_at.lt(boundary) & history.signal_at.ge(boundary - controls.LOOKBACK)]
    pooled, picks, decisions = fit(known, rules), [], {}
    sides = {side: fit(known.loc[known.verdict.eq(side)], rules) for side in sample.verdict.unique()}
    for (state, side), rows in sample.groupby(["market_regime", "verdict"]):
        local = fit(known.loc[known.market_regime.eq(state) & known.verdict.eq(side)], rules)
        source, rule = PLAN.pooled.choose_evidence(local, sides[side], pooled)
        picks.append(keep(rows, rule) if rule else rows)
        decisions[f"{state}/{side}"] = {"source": source, "rule": rule}
    started = pd.concat(picks).sort_index() if picks else sample.iloc[:0]
    latest = known.complete_at.max()
    return started, {"boundary_kst": boundary.isoformat(), "latest_earlier_settlement_kst": latest.isoformat() if pd.notna(latest) else None,
                     "source_trades": len(known), "decisions": decisions}


def run(book, history, rules=RULES):
    results = {}
    for year in range(2023, 2027):
        rows = book.loc[book.signal_at.dt.year.eq(year)]
        annual, proof = apply_before(history, rows, pd.Timestamp(year, 1, 1), rules)
        pieces = [apply_before(history, block, month, rules) for month, block in rows.groupby("block_start", sort=True)]
        adaptive = pd.concat([picked for picked, _ in pieces]).sort_index() if pieces else rows.iloc[:0]
        # Diagnostic only: rank within the same month, regime and side and retain the same number of trades.
        quota = rows.groupby(["block_start", "market_regime", "verdict"], sort=False).cumcount()
        sizes = rows.groupby(["block_start", "market_regime", "verdict"], sort=False).probability.transform("size")
        reference = rows.loc[quota.lt((sizes + 1) // 2)]
        fixed = {}
        for field, quantiles in rules.items():
            # Missing observations receive the least restrictive rank and never trigger a veto.
            for prefer_lower in sorted({q > .5 for q in quantiles}):
                rank = -rows[field] if prefer_lower else rows[field]
                ranked = (matched_count(rows.assign(liquidity_order=rank.fillna(np.inf)), reference, "liquidity_order")
                          if len(reference) else reference)
                name = f"prefer_{'lower' if prefer_lower else 'higher'}_{field}"
                fixed[name] = controls.compare(rows, ranked)
        results[str(year)] = {"baseline": controls.metrics(rows), "annual_frozen": {"receipt": proof, "comparison": controls.compare(rows, annual)},
                              "monthly": {"receipts": [receipt for _, receipt in pieces], "comparison": controls.compare(rows, adaptive)},
                              "same_count_rank_diagnostic": fixed}
    return results


def main(proposal_cache, baseline_cache, expanded_cache):
    references, books = archived.entry_books(proposal_cache, baseline_cache, expanded_cache)
    rows = pd.concat(books.values()).sort_index()
    rows = rows.loc[~rows.index.duplicated()]
    lookup, errors = tape.load_minutes(rows)
    featured = attach(rows, lookup)
    report = {}
    for name, book in books.items():
        prefix = name.split("_", 1)[0]
        history = featured.loc[books[f"{prefix}_fixed_55_and_wick"].index]
        report[name] = run(featured.loc[book.index], history)
        print(name, {year: (v["baseline"]["n"], v["monthly"]["comparison"]["results"]["n"],
                            round(v["monthly"]["comparison"]["results"]["sum_net_pct"], 2))
                     for year, v in report[name].items()}, flush=True)
    coverage = {str(year): {field: int(group[field].notna().sum()) for field in (*RULES, "net_pct")}
                for year, group in featured.groupby(featured.signal_at.dt.year)}
    fields = ["signal_at", "ticker", "verdict", "market_regime", "probability", "net_pct", *RULES]
    tails = featured.nsmallest(12, "net_pct")[fields].assign(signal_at=lambda rows: rows.signal_at.map(pd.Timestamp.isoformat))
    write_json(OUTPUT, {"references": references, "results": report, "feature_coverage": coverage, "missing_minute_days": errors,
                        "largest_losses": tails.astype(object).where(tails.notna(), None).to_dict(orient="records"), "win_floor": TARGET,
                        "entry_delay_minutes": PLAN.TWO.cohort.PRIMARY_DELAY, "hold_minutes": PLAN.TWO.movement.minute.HOLD_MINUTES,
                        "fee_per_side": PLAN.funding.ARCHIVE.FEE, "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "protocol": ("Use actual quote turnover in four closed minutes and the last four closed hours, compared with "
                                     "a median of preceding hourly turnover. Test unusually low and unusually high relative turnover. "
                                     "Compare adverse BTC-relative price movement in ATR units divided by or multiplied by the square "
                                     "root of relative turnover. These are liquidity proxies. Keep frozen forecasts and all "
                                     "original fills and costs except for trades vetoed without replacement. A yearly or monthly veto "
                                     "must be justified by earlier fixed-and-wick settlements, with equal trade counts by month, state "
                                     "and side, positive net and 55% wins after omitting each earlier month. Diagnostics rank fixed counts "
                                     "without learning a production rule.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
