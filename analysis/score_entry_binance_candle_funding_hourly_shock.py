"""Test causal, contract-relative hourly shock checks on incremental funding entries."""
import argparse
from pathlib import Path

import pandas as pd

import score_entry_binance_candle_funding_incremental_admission as audit
from score_entry_net_policy_audit import MIN_CALIBRATION, observed_target
from simulation_review import write_json


ARCHIVE = audit.election.PLAN.funding.ARCHIVE
OUTPUT = audit.OUTPUT.with_name("score_entry_binance_candle_funding_hourly_shock.json")
HOUR = pd.Timedelta(hours=1)
REFERENCE_HOURS = 30 * 24
MIN_HOURS = 20 * 24
PRICE_PERCENTILE = .99
TURNOVER_PERCENTILE = .95
DEEP_LOSS = -8.
RULES = ("one_hour_price_shock", "one_hour_price_and_turnover_shock", "four_hour_price_and_turnover_shock")


def history(ticker):
    parts = []
    try:
        parts.append(ARCHIVE.history(2023, ticker)[["close", "volume", "value"]])
    except FileNotFoundError:
        pass
    latest = ARCHIVE.ROOT / "history_binance" / f"binance_{ticker}_1h.csv"
    if latest.is_file():
        parts.append(pd.read_csv(latest, usecols=["ts_kst", "close", "volume", "value"], parse_dates=["ts_kst"]).set_index("ts_kst"))
    if not parts:
        return pd.DataFrame(columns=["close", "volume", "value"], index=pd.DatetimeIndex([]), dtype=float)
    merged = pd.concat(parts)
    return merged.loc[~merged.index.duplicated(keep="last")].sort_index().asfreq("1h")


def shock_features(bars, rows):
    hourly = bars.asfreq("1h")
    valid = hourly.close.gt(0.) & hourly.volume.gt(0.) & hourly.value.gt(0.)
    close, turnover = hourly.close.where(valid), hourly.value.where(valid)
    at = rows.signal_at - HOUR
    is_short = rows.verdict.eq("SHORT")
    if not rows.verdict.isin(("LONG", "SHORT")).all():
        raise ValueError("A directional shock requires a known LONG or SHORT action")
    summary = {}

    def sample(values):
        return values.reindex(at).set_axis(rows.index)

    for duration in (1, 4):
        move = (100 * close.pct_change(duration, fill_method=None)).where(valid.rolling(duration + 1).sum().eq(duration + 1))
        active = turnover.rolling(duration).sum()
        # Leave the entire observed window out of its own shock reference.
        baseline = move.shift(duration).rolling(REFERENCE_HOURS, min_periods=MIN_HOURS)
        typical_up = sample(baseline.quantile(PRICE_PERCENTILE))
        typical_down = -sample(baseline.quantile(1 - PRICE_PERCENTILE))
        threshold = typical_up.where(is_short, typical_down)
        adverse = sample(move).where(is_short, -sample(move))
        volume_limit = sample(active.shift(duration).rolling(REFERENCE_HOURS, min_periods=MIN_HOURS).quantile(TURNOVER_PERCENTILE))
        turnover_now = sample(active)
        summary.update({f"adverse_{duration}h_pct": adverse, f"adverse_{duration}h_threshold_pct": threshold.where(threshold.gt(0.)),
                        f"turnover_{duration}h_usdt": turnover_now,
                        f"turnover_{duration}h_threshold_usdt": volume_limit.where(volume_limit.gt(0.))})
    features = pd.DataFrame(summary, index=rows.index)
    one = features.adverse_1h_pct.ge(features.adverse_1h_threshold_pct)
    return features.assign(one_hour_price_shock=one,
                           one_hour_price_and_turnover_shock=one & features.turnover_1h_usdt.ge(features.turnover_1h_threshold_usdt),
                           four_hour_price_and_turnover_shock=(features.adverse_4h_pct.ge(features.adverse_4h_threshold_pct)
                                                             & features.turnover_4h_usdt.ge(features.turnover_4h_threshold_usdt)))


def attach(rows, cached):
    return rows.join(pd.concat([shock_features(cached[ticker], group) for ticker, group in rows.groupby("ticker")]), validate="one_to_one")


def learn(training):
    if len(training) < MIN_CALIBRATION or training.block_start.nunique() < 3:
        return None
    baseline = audit.BOOK(training)
    choices = []
    for rule in RULES:
        retained = training.loc[~training[rule]]
        fills = audit.BOOK(retained)
        gain = float(fills.net_pct.sum() - baseline.net_pct.sum())
        avoided = int(baseline.net_pct.le(DEEP_LOSS).sum() - fills.net_pct.le(DEEP_LOSS).sum())
        if gain <= 0. or avoided <= 0 or len(fills) < MIN_CALIBRATION:
            continue
        proof = audit.election.evidence(training, retained)
        if proof["qualified"]:
            worst = min(item["net_delta_pct"] for item in proof["omit_month"].values())
            choices.append({"rule": rule, "earlier_net_delta_pct": gain, "earlier_deep_losses_avoided": avoided,
                            "worst_month_omission_delta_pct": worst, "earlier_retained": len(fills)})
    return max(choices, key=lambda row: (row["worst_month_omission_delta_pct"], row["earlier_retained"]), default=None)


def walk_forward(offers, training):
    kept, receipts = [], []
    for boundary, rows in offers.groupby(offers.signal_at.dt.to_period("W-SUN").dt.start_time, sort=True):
        history = training.loc[training.complete_at.lt(boundary) & training.signal_at.ge(boundary - audit.election.LOOKBACK)]
        for (state, side, original), sample in rows.groupby(["market_regime", "verdict", audit.ORIGINAL]):
            before = history.loc[history.market_regime.eq(state) & history.verdict.eq(side) & history[audit.ORIGINAL].eq(original)]
            rule = learn(before)
            accepted = sample if rule is None else sample.loc[~sample[rule["rule"]]]
            kept.append(accepted)
            latest = before.complete_at.max()
            receipts.append({"boundary_kst": boundary.isoformat(), "latest_prior_settlement_kst": latest.isoformat() if pd.notna(latest) else None,
                             "market_regime": state, "direction": side, "original_calendar": bool(original),
                             "earlier_trades": len(before), "offered": len(sample), "retained": len(accepted), "rule": rule})
    return pd.concat(kept), receipts


def measures(base, featured, picked):
    reference = audit.add_open_clocks(base, featured)
    changed = audit.add_open_clocks(base, picked)
    before, after, dropped, restored = audit.partition(reference, changed)
    relative = audit.compare(base, changed)
    return {"versus_original_weekly": relative, "removed_vs_no_veto": observed_target(dropped.net_pct),
            "newly_booked_vs_no_veto": observed_target(restored.net_pct),
            "net_delta_vs_no_veto_pct": float(after.net_pct.sum() - before.net_pct.sum()),
            "deep_loss_delta_vs_no_veto": int(after.net_pct.le(DEEP_LOSS).sum() - before.net_pct.le(DEEP_LOSS).sum())}


def independent_candidates(base, primary, training, cached):
    excluded = base.index.union(primary.index)
    results = {}
    for name, source in training.items():
        distinct = source.loc[~source.index.isin(excluded)]
        if distinct.empty:
            results[name] = {}
            continue
        rows = attach(distinct, cached)
        reports = {}
        for year, block in rows.groupby(rows.signal_at.dt.year):
            incumbent = base.loc[base.signal_at.dt.year.eq(year)]
            kept = block.loc[~block.one_hour_price_shock]
            reports[str(year)] = {"distinct_candidates": len(block), "flagged": int(block.one_hour_price_shock.sum()),
                                  "no_veto": measures(incumbent, block, block), "one_hour_price_shock": measures(incumbent, block, kept)}
        results[name] = reports
    return results


def load_featured_books(proposal_cache, baseline_cache, expanded_cache):
    selector, registered, (base, _, offers) = audit.load_replay(proposal_cache, baseline_cache, expanded_cache)
    training_hashes, training_books = audit.protection.entry_books(proposal_cache, baseline_cache, expanded_cache)
    if any(training_hashes[key] != registered["references"][key] for key in ("funding_sha256", "spacing_sha256")):
        raise ValueError("The shock check requires the same verified quotes for training and testing")
    source = training_books["expanded_fixed_55_and_wick"]
    separate = {name: training_books[name] for name in ("expanded_fixed_55_and_wick", "expanded_weekly_regime_evidence")}
    cached = {ticker: history(ticker) for ticker in set(offers.ticker).union(*(set(book.ticker) for book in separate.values()))}
    return selector, registered, training_hashes, base, attach(offers, cached), attach(source, cached), separate, cached


def main(proposal_cache, baseline_cache, expanded_cache):
    selector, registered, training_hashes, base, featured, training, separate, cached = load_featured_books(
        proposal_cache, baseline_cache, expanded_cache)
    adaptive, receipts = walk_forward(featured, training)
    arms = {"no_veto": featured, **{name: featured.loc[~featured[name]] for name in RULES}, "weekly_validated_veto": adaptive}
    results = {}
    for year, group in featured.groupby(featured.signal_at.dt.year):
        incumbent = base.loc[base.signal_at.dt.year.eq(year)]
        variants = {name: measures(incumbent, group, picked.loc[picked.signal_at.dt.year.eq(year)]) for name, picked in arms.items()}
        results[str(year)] = variants
        print(year, {name: (row["versus_original_weekly"]["result"]["n"], row["versus_original_weekly"]["result"]["wins"],
                            round(row["net_delta_vs_no_veto_pct"], 2)) for name, row in variants.items()}, flush=True)
    fields = ["signal_at", "ticker", "market_regime", "verdict", audit.ORIGINAL, "probability", "net_pct",
              *[name for name in featured if name.startswith(("adverse_", "turnover_")) and name.endswith(("_pct", "_usdt"))], *RULES]
    detail_rows = featured.loc[:, fields].assign(signal_at=lambda rows: rows.signal_at.map(pd.Timestamp.isoformat)).astype(object)
    details = detail_rows.where(detail_rows.notna(), None).to_dict("records")
    largest_loss = featured.loc[featured.net_pct.idxmin()]
    year = largest_loss.signal_at.year
    comparison = featured.loc[featured.signal_at.dt.year.eq(year)].drop(largest_loss.name)
    influence = {"year": year, "excluded_ticker": largest_loss.ticker, "excluded_signal_at_kst": largest_loss.signal_at.isoformat(),
                 "comparison": measures(base.loc[base.signal_at.dt.year.eq(year)], comparison,
                                        comparison.loc[~comparison.one_hour_price_shock])}
    write_json(OUTPUT, {"references": registered["references"], "selector_sha256": selector, "training_references": training_hashes,
                        "lookback_hours": REFERENCE_HOURS, "minimum_history_hours": MIN_HOURS, "price_percentile": PRICE_PERCENTILE,
                        "turnover_percentile": TURNOVER_PERCENTILE, "training_trades": len(training), "novel_offers": len(featured),
                        "coverage": {field: int(featured[field].notna().sum()) for field in ("adverse_1h_threshold_pct", "adverse_4h_threshold_pct",
                                                                                          "turnover_1h_threshold_usdt", "turnover_4h_threshold_usdt")},
                        "weekly_evidence": receipts, "annual": results, "candidates": details, "largest_loss_exclusion": influence,
                        "distinct_candidate_clocks": independent_candidates(base, featured, separate, cached),
                        **{key: registered[key] for key in ("win_floor", "entry_delay_minutes", "hold_minutes", "fee_per_side", "slippage_per_side")},
                        "protocol": ("Flag adverse signed price moves above their own 30-day 99th percentile, alone or when quote "
                                     "turnover also exceeds its own 95th percentile. Use only closed hours and leave the measured "
                                     "window out of its own reference. Check each fixed rule descriptively and a distinct weekly "
                                     "rule that requires earlier qualified evidence from frozen wider-calendar fixed-wick trades "
                                     "in the same regime, side and calendar class. Filter only incremental candidates, preserve "
                                     "incumbent priority at its own clock, and keep a single four-hour position. Report missing hourly "
                                     "references and do not trigger a veto without the necessary history.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
