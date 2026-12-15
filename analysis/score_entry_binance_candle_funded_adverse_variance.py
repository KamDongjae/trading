"""Check adverse 24-hour variance and jump concentration on funded entries."""
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_score_order_gate as ordering
import score_entry_binance_candle_funding_continuation_veto as veto
import score_entry_binance_candle_funding_price_impact as impact
import score_entry_binance_candle_funding_severe_risk as hourly
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


AUDIT = ordering.AUDIT
OUT = ordering.OUT.with_stem("score_entry_binance_candle_funded_adverse_variance")
WINDOW = 24
QUANTILE = .80
FIELDS = ("adverse_variance_share", "adverse_relative_variance_share", "adverse_jump_share")
HOUR = pd.Timedelta(hours=1)


def hourly_log_return(bars):
    regular = bars.asfreq("h")
    valid = regular.close.gt(0.) & regular.volume.gt(0.)
    return np.log(regular.close.where(valid)).diff()


def read_variance(market, bars, rows):
    absolute = hourly_log_return(bars)
    relative = absolute - market.reindex(absolute.index)
    variants = []
    for side in ("LONG", "SHORT"):
        sign = -1 if side == "LONG" else 1
        adverse = (sign * absolute).clip(lower=0.).pow(2)
        adverse_relative = (sign * relative).clip(lower=0.).pow(2)
        variance = absolute.pow(2).rolling(WINDOW).sum().replace(0., np.nan)
        relative_variance = relative.pow(2).rolling(WINDOW).sum().replace(0., np.nan)
        stats = pd.DataFrame({FIELDS[0]: adverse.rolling(WINDOW).sum() / variance,
                              FIELDS[1]: adverse_relative.rolling(WINDOW).sum() / relative_variance,
                              FIELDS[2]: adverse.rolling(WINDOW).max() / variance})
        chosen = rows.loc[rows.verdict.eq(side)]
        variants.append(stats.reindex(chosen.signal_at - HOUR).set_axis(chosen.index))
    return pd.concat(variants).reindex(rows.index)


def attach(archive):
    source = hourly.PLAN.TWO.movement.archive
    btc = pd.concat([source.history(year, "BTC")[["close", "volume"]] for year in (2023, 2026)])
    btc = hourly_log_return(btc.loc[~btc.index.duplicated(keep="last")].sort_index())
    return hourly.contract_history(archive, readback=lambda bars, rows: read_variance(btc, bars, rows), fields=FIELDS)


def quantile_veto(offers, prior, field):
    pieces, evidence = [], {}
    for (regime, side), rows in offers.groupby(ordering.CONTEXT):
        by_side = prior.loc[prior.verdict.eq(side)]
        local = by_side.loc[by_side.market_regime.eq(regime), field].dropna()
        pool = by_side[field].dropna()
        reference = local if len(local) >= MIN_CALIBRATION else pool
        cut = float(reference.quantile(QUANTILE)) if len(reference) >= MIN_CALIBRATION else None
        pieces.append(rows.loc[~rows[field].gt(cut)] if cut is not None else rows)
        evidence[f"{regime}/{side}"] = {"regime_side_samples": len(local), "side_samples": len(pool), "cut": cut}
    return (pd.concat(pieces) if pieces else offers.iloc[:0]), evidence


def evaluate(book, approved):
    result = veto.compare(book, approved)
    omissions = result["omit_each_month"]
    stays_profitable = all(observed_target(approved.loc[approved.block_start.ne(pd.Timestamp(month)), "net_pct"])
                           ["meets_55_and_positive_net_in_this_sample"] for month in omissions)
    keeps_improvement = all(item["same_count_net_delta_pct"] > 0. and item["same_count_losses_avoided"] >= 0
                            and item["same_count_deep_losses_avoided"] >= 0 for item in omissions.values())
    result["passes_55_profit_and_matches"] = (
        len(approved) >= MIN_CALIBRATION and len(omissions) >= 2 and stays_profitable and keeps_improvement
        and result["results"]["meets_55_and_positive_net_in_this_sample"]
        and result["same_count_losses_avoided"] > 0 and result["deep_losses_avoided_vs_same_count"] > 0)
    return result


def compare(book, approved):
    by_context = {}
    for (regime, side), rows in book.groupby(ordering.CONTEXT):
        selected = approved.loc[approved.index.isin(rows.index)]
        by_context[f"{regime}/{side}"] = evaluate(rows, selected)
    return {**evaluate(book, approved), "by_regime_and_side": by_context}


def study(archive, book):
    policy_samples = {field: [] for field in (*FIELDS, "validated_veto")}
    traces = []
    for month, offers in book.loc[book.signal_at.ge(ordering.FIRST)].groupby("block_start", sort=True):
        prior = AUDIT.recent(archive, month).dropna(subset=["net_pct"])
        past = AUDIT.recent(book, month).dropna(subset=["net_pct"])
        verdicts = {}
        for field in FIELDS:
            allowed, verdicts[field] = quantile_veto(offers, prior, field)
            policy_samples[field].append(allowed)
        active, evidence = impact.apply_before(past, offers, month, {field: (QUANTILE,) for field in FIELDS})
        policy_samples["validated_veto"].append(active)
        latest = prior.complete_at.max()
        traces.append({"month_kst": month.isoformat(), "latest_earlier_exit_kst": latest.isoformat() if pd.notna(latest) else None,
                       "prior_quantile_rules": verdicts, "validated_veto": evidence})
    selected = {k: (pd.concat(v) if v else book.iloc[:0]) for k, v in policy_samples.items()}
    reports = {}
    for year, sample in book.loc[book.signal_at.ge(ordering.FIRST)].groupby(book.signal_at.dt.year):
        reports[str(year)] = {"baseline": veto.metrics(sample),
                              "feature_coverage": {field: int(sample[field].notna().sum()) for field in FIELDS},
                              "policies": {key: compare(sample, rows.loc[rows.signal_at.dt.year.eq(year)])
                                           for key, rows in selected.items()}}
    return {"annual": reports, "monthly_decisions": traces}


def main(args):
    archive, refs, coverage = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    reference = json.loads(ordering.OUT.read_bytes())
    if reference["references"] != refs:
        raise ValueError("The variance checks must retain the funded score-order study's source data")
    featured = attach(archive.reset_index(drop=True))
    ordered, _ = ordering.walk_forward(archive, featured)
    fixed = ordered.loc[ordered.probability.ge(TARGET)]
    books = {"fixed_55": AUDIT.execute(fixed, "probability"),
             "prior_score_ordering": AUDIT.execute(fixed.loc[fixed.earlier_ordering], "probability")}
    results = {name: study(featured, book) for name, book in books.items()}
    for name, cohort in results.items():
        for year, record in cohort["annual"].items():
            expected = reference["results"]["funded_archive_annual"][year]["portfolios"][name]["portfolio"]
            if any(record["baseline"][key] != expected[key] for key in ("n", "wins", "sum_net_pct")):
                raise ValueError("The risk test did not reproduce the exact same starting trade book")
            print(name, year, {key: (v["results"]["n"], v["results"]["wins"], round(v["results"]["sum_net_pct"], 2),
                                     v["same_count_losses_avoided"], v["deep_losses_avoided_vs_same_count"])
                               for key, v in record["policies"].items()}, flush=True)
    write_json(OUT, {"references": refs, "funding_coverage": coverage, "results": results, "variance_lookback_hours": WINDOW,
                     "veto_quantile": QUANTILE, "win_floor": TARGET, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "entry_delay_minutes": 5, "hold_minutes": 240,
                     "protocol": ("Use exactly the last 24 completed hourly changes for adverse realized variance, adverse variance "
                                  "of the contract minus BTC, and the largest adverse squared hourly change as a share of total variance. "
                                  "Estimate cutoffs from settlements preceding the month, falling back to the same direction when a "
                                  "regime is sparse. Keep missing observations and never replace a vetoed trade. Compare against the "
                                  "highest frozen scores at equal counts per month, regime and side. Preserve all prices and funding.")})


if __name__ == "__main__":
    main(AUDIT.argument_parser(__doc__, include_audit_only=False).parse_args())
