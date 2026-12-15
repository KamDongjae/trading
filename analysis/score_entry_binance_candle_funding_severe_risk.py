"""Predict severe four-hour losses on frozen Binance funding actions before entry."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funding_overlap as overlap
import score_entry_binance_candle_funding_protective_exits as books_source
import score_entry_binance_candle_prefill_loss_filter as controls
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


PLAN = overlap.plan
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_severe_risk.json")
LOSS = -8.
LOOKBACK = pd.DateOffset(months=12)
CAPS = (.05, .10, .15, .20)
PRICE_FIELDS = ("atr_pct", "log_volume_ratio", "range_to_atr", "adverse_wick_to_atr", "adverse_relative_prefill_atr",
                "directional_asset_four_hour", "directional_market_four_hour", "short_action", *PLAN.pair.STATES)
FUNDING_FIELDS = (*PRICE_FIELDS, "position_funding_bps", "position_funding_vs_market_bps")
HISTORY_FIELDS = ("adverse_1h_peak_24h", "adverse_4h_peak_72h", "volatility_24h", "log_approx_turnover_24h")
RANKS = {"price": PRICE_FIELDS, "price_and_funding": FUNDING_FIELDS,
         "price_funding_and_hourly_history": (*FUNDING_FIELDS, *HISTORY_FIELDS)}
HOUR = pd.Timedelta(hours=1)


def features(rows):
    direction = rows.verdict.map({"LONG": 1., "SHORT": -1.})
    native_direction = direction.where(~rows.reversed, -direction)
    if direction.isna().any() or not rows.atr_pct.gt(0.).all():
        raise ValueError("Risk features need a chosen direction and positive pre-entry ATR")
    return rows.assign(log_volume_ratio=np.log1p(rows.volume_ratio.clip(lower=0.)),
                       adverse_relative_prefill_atr=-direction * (rows.prefill_move_pct - rows.prefill_market_pct) / rows.atr_pct,
                       directional_asset_four_hour=direction * native_direction * rows.relative4,
                       directional_market_four_hour=direction * native_direction * rows.market_strength,
                       short_action=direction.lt(0).astype(int),
                       position_funding_bps=rows.signed_funding_bps.where(~rows.reversed, -rows.signed_funding_bps),
                       position_funding_vs_market_bps=rows.signed_funding_vs_btc_bps.where(~rows.reversed, -rows.signed_funding_vs_btc_bps))


def closed_hour_history(bars, rows):
    hourly = bars.asfreq("1h")
    valid = hourly.close.gt(0.) & hourly.volume.gt(0.)
    close = hourly.close.where(valid)
    move_1h = 100 * close.pct_change(fill_method=None)
    move_4h = (100 * close.pct_change(4, fill_method=None)).where(valid.rolling(5).sum().eq(5))
    spot = rows.signal_at - HOUR
    directional = pd.DataFrame(index=rows.index)
    for field, values, hours, minimum in (("adverse_1h_peak_24h", move_1h, 24, 20), ("adverse_4h_peak_72h", move_4h, 72, 48)):
        down = -values.rolling(hours, min_periods=minimum).min().reindex(spot).set_axis(rows.index)
        up = values.rolling(hours, min_periods=minimum).max().reindex(spot).set_axis(rows.index)
        directional[field] = down.where(rows.verdict.eq("LONG"), up).clip(lower=0.)
    directional["volatility_24h"] = move_1h.rolling(24, min_periods=20).std().reindex(spot).to_numpy()
    turnover = (hourly.volume * close).rolling(24, min_periods=20).median()
    directional["log_approx_turnover_24h"] = np.log1p(turnover).reindex(spot).to_numpy()
    return directional


def contract_history(actions, *, readback=closed_hour_history, fields=HISTORY_FIELDS, ranges=False):
    archive = PLAN.TWO.movement.archive
    extra = []
    columns = ["close", "volume", *(["high", "low"] if ranges else [])]
    for ticker, group in actions.groupby("ticker", sort=False):
        sources = []
        years = [2023, int(actions.signal_at.dt.year.max())] if group.signal_at.min().year <= 2024 else [int(actions.signal_at.dt.year.max())]
        for year in years:
            try:
                sources.append(archive.history(year, ticker, ranges=ranges)[columns])
            except FileNotFoundError:
                continue
        if not sources:
            extra.append(pd.DataFrame(index=group.index, columns=fields, dtype=float))
            continue
        bars = pd.concat(sources)
        bars = bars.loc[~bars.index.duplicated(keep="last")].sort_index()
        extra.append(readback(bars, group))
    return actions.join(pd.concat(extra), validate="one_to_one")


def predict(history, candidates):
    weights = weighted_windows(history)
    severe = history.net_pct.le(LOSS)
    count = float(weights.sum())
    base = float((.5 + weights.loc[severe].sum()) / (1. + count))
    # The model estimates severity conditional on a non-win. Its mass cannot exceed the current chance of not winning.
    no_win = 1. - candidates.probability
    result = {"prior_frequency": base * no_win}
    fitted = count >= MIN_CALIBRATION and min(int(severe.sum()), int((~severe).sum())) >= 6
    for name, fields in RANKS.items():
        if fitted:
            estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                      StandardScaler(), LogisticRegression(C=.25, max_iter=300))
            estimator.fit(history[list(fields)], severe, logisticregression__sample_weight=weights)
            result[name] = estimator.predict_proba(candidates[list(fields)])[:, 1] * no_win
        else:
            result[name] = result["prior_frequency"]
    if any(not value.between(0., 1.).all() or value.gt(no_win + 1e-12).any() for value in result.values()):
        raise ValueError("Severe-loss probability must be bounded by the chance of a non-win")
    receipt = {"prior_non_wins": len(history), "prior_severe_losses": int(severe.sum()), "effective_windows": count, "fitted": fitted}
    return candidates.assign(**{f"risk_{name}": value for name, value in result.items()}), receipt


def walk_forward(ledger):
    forecasts, receipts = [], []
    with threadpool_limits(limits=2):
        for month, offered in ledger.groupby("block_start", sort=True):
            past = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - LOOKBACK) & ledger.net_pct.le(0.)]
            scored, fit = predict(past, offered)
            forecasts.append(scored)
            latest = past.complete_at.max()
            receipts.append({"month_kst": month.isoformat(), "latest_earlier_loss_kst": latest.isoformat() if pd.notna(latest) else None, **fit})
    return pd.concat(forecasts), receipts


def outcome(rows):
    return {**controls.outcome(rows), "severe_losses": int(rows.net_pct.le(LOSS).sum())}


def quality(rows):
    severe = rows.net_pct.le(LOSS)
    evidence = {"n": len(rows), "severe": int(severe.sum())}
    for name in ("prior_frequency", *RANKS):
        risk = rows[f"risk_{name}"]
        ordered = rows.assign(net_pct=1 - 2 * severe.astype(int), low_risk=-risk)
        evidence[name] = {"brier": float(((risk - severe) ** 2).mean()) if len(rows) else None,
                          "mean_risk_pct": float(100 * risk.mean()) if len(rows) else None,
                          "low_risk_ranking": score_win_order(ordered, "low_risk", ("block_start", "market_regime", "verdict"))}
    return evidence


def learn(history, field="risk_price_and_funding"):
    empty = {"eligible_history_slots": len(history), "rule": None}
    if len(history) < MIN_CALIBRATION or history.block_start.nunique() < 3:
        return empty
    proposals = []
    for cap in CAPS:
        kept = history.loc[history[field].le(cap)]
        if len(kept) < MIN_CALIBRATION or kept.block_start.nunique() < 3 or not target_hit(kept.net_pct):
            continue
        matched = controls.matched_count(history, kept, "probability")
        tails_avoided = int(matched.net_pct.le(LOSS).sum() - kept.net_pct.le(LOSS).sum())
        if tails_avoided <= 0:
            continue
        deltas = []
        for month in sorted(history.block_start.unique()):
            sample = kept.loc[kept.block_start.ne(month), "net_pct"]
            prior = matched.loc[matched.block_start.ne(month), "net_pct"]
            delta = float(sample.sum() - prior.sum())
            if not target_hit(sample) or delta <= 0 or sample.le(LOSS).sum() > prior.le(LOSS).sum():
                break
            deltas.append(delta)
        if len(deltas) == history.block_start.nunique():
            proposals.append({"cap": cap, "slots": len(kept), "same_count_severe_losses_avoided": tails_avoided,
                              "worst_month_omission_net_gain_pct": min(deltas)})
    rule = max(proposals, key=lambda x: (x["worst_month_omission_net_gain_pct"], x["slots"]), default=None)
    return {**empty, "rule": rule}


def vetted_cap(history, offered, field):
    picks, receipts = [], []
    for month, rows in offered.groupby("block_start", sort=True):
        settled = history.loc[history.complete_at.lt(month) & history.signal_at.ge(month - LOOKBACK)]
        broad = learn(settled, field)
        side_pool = {side: learn(settled.loc[settled.verdict.eq(side)], field) for side in rows.verdict.unique()}
        notes = {}
        for (state, side), group in rows.groupby(["market_regime", "verdict"]):
            local = learn(settled.loc[settled.market_regime.eq(state) & settled.verdict.eq(side)], field)
            scope, rule = PLAN.pooled.choose_evidence(local, side_pool[side], broad)
            picks.append(group if rule is None else group.loc[group[field].le(rule["cap"])])
            notes[f"{state}/{side}"] = {"source": scope, "rule": rule}
        latest = settled.complete_at.max()
        receipts.append({"month_kst": month.isoformat(), "latest_known_settlement_kst": latest.isoformat() if pd.notna(latest) else None,
                         "decisions": notes})
    return (pd.concat(picks).sort_index() if picks else offered.iloc[:0]), receipts


def comparison(rows, earlier):
    adapted, schedule = vetted_cap(earlier, rows, "risk_price_and_funding")
    hourly, hourly_schedule = vetted_cap(earlier, rows, "risk_price_funding_and_hourly_history")
    quality_report = quality(rows)
    arms = {"unchanged": rows, "prior_month_risk_cap": adapted, "prior_month_hourly_risk_cap": hourly}
    fixed = {f"{model}_cap_{cap:g}": rows.loc[rows[f"risk_{model}"].le(cap)] for model in RANKS for cap in CAPS}
    arms.update(fixed)
    results = {}
    months = sorted(rows.block_start.unique())
    for name, accepted in arms.items():
        stats = outcome(accepted)
        matched = controls.matched_count(rows, accepted, "probability") if len(accepted) else accepted
        omissions = {}
        for month in months:
            original = matched.loc[matched.block_start.ne(month), "net_pct"]
            candidate = accepted.loc[accepted.block_start.ne(month), "net_pct"]
            omissions[month.date().isoformat()] = {"same_count_net_delta_pct": float(candidate.sum() - original.sum()),
                                                  "same_count_severe_losses_avoided": int(original.le(LOSS).sum() - candidate.le(LOSS).sum())}
        results[name] = {**stats, "same_count_probability_control": outcome(matched),
                         "same_count_net_delta_pct": float(accepted.net_pct.sum() - matched.net_pct.sum()),
                         "same_count_severe_losses_avoided": int(matched.net_pct.le(LOSS).sum() - accepted.net_pct.le(LOSS).sum()),
                         "omit_each_entry_month": omissions}
    return {"quality": quality_report, "policies": results, "prior_month_risk_cap_decisions": schedule,
            "prior_month_hourly_risk_cap_decisions": hourly_schedule}


def main(proposal_cache, baseline_cache, expanded_cache):
    hashes, books = books_source.entry_books(proposal_cache, baseline_cache, expanded_cache)
    references, original, _, counts = overlap.references(proposal_cache)
    actions = []
    for year, base in sorted(original.items()):
        cached = overlap.cached_proposals(expanded_cache, year, references)["proposals"]
        overlap.verify_proposals(cached, base, counts[str(year)], year)
        actions.append(features(PLAN.blend.direction.action(cached)))
    combined = pd.concat(actions).sort_index()
    if not combined.index.is_unique:
        raise ValueError("Only the registered best action may be scored on each candidate clock")
    observed = contract_history(combined)
    coverage = observed[list(HISTORY_FIELDS)].notna().all(axis=1).groupby(observed.signal_at.dt.year).agg(["sum", "size"])
    risk, fit_receipts = walk_forward(observed)
    reports = {}
    for name, base in books.items():
        covered = risk.loc[base.index]
        if not np.allclose(covered.net_pct, base.net_pct, atol=1e-12, rtol=0) or covered.probability.lt(TARGET).any():
            raise ValueError("A risk veto may only subset the original booked actions at the original 55% floor")
        scope = name.split("_", maxsplit=1)[0]
        source = risk.loc[books[f"{scope}_fixed_55_and_wick"].index]
        reports[name] = {str(year): comparison(covered.loc[covered.signal_at.dt.year.eq(year)], source) for year in sorted(original)}
        latest = reports[name][str(max(original))]["policies"]
        print(name, {method: (row["n"], row["wins"], round(row["sum_net_pct"], 2), row["severe_losses"])
                     for method, row in latest.items()}, flush=True)
    write_json(OUTPUT, {"references": hashes, "results": reports, "fit_receipts": fit_receipts, "loss_net_threshold_pct": LOSS,
                        "complete_hourly_feature_clocks": {str(year): {"complete": int(row["sum"]), "total": int(row["size"])}
                                                           for year, row in coverage.iterrows()},
                        "win_floor": TARGET, "entry_delay_minutes": PLAN.TWO.cohort.PRIMARY_DELAY,
                        "hold_minutes": PLAN.TWO.movement.minute.HOLD_MINUTES, "fee_per_side": PLAN.funding.ARCHIVE.FEE,
                        "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "protocol": ("Freeze the original forecast, 55% floor, position slots and four-hour net returns. Each KST month "
                                     "fits on completed losses and break-even outcomes from prior original and restored proposal clocks. "
                                     "Estimate severe-loss probability conditional on a non-win, then multiply by the frozen chance of "
                                     "a non-win. Compare price, funding, and recent same-contract hour features against a prior-rate benchmark. "
                                     "Hourly inputs end with the candle that closed at the signal, and include volatility, adverse moves and "
                                     "turnover approximated from close times volume. Risk vetoes "
                                     "never refill an excluded slot. The static cap and equal-count controls are descriptive. A monthly "
                                     "cap is used only where earlier fixed-55-and-wick slots show higher net returns and fewer deep losses "
                                     "at equal counts, including after each prior month is omitted.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
