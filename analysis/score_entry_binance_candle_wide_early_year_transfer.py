"""Carry one frozen 2023 direction model across exact 2024–2026 contracts."""

from hashlib import sha256
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_wide_horizon_vintage as vintage
from score_entry_net_policy_audit import kst_now, observed_target
from simulation_review import write_json


WIDE, REF, STUDY, CROSS, REPLAY = vintage.WIDE, vintage.REF, vintage.STUDY, vintage.CROSS, vintage.REPLAY
OUT = vintage.OUT.with_stem("score_entry_binance_candle_wide_early_year_transfer")
FIRST_YEAR = OUT.with_stem("score_entry_binance_candle_funded_regime_payoff_2024")
START, FIT_BEFORE, FIRST_SIGNAL = (pd.Timestamp(d) for d in ("2023-01-01", "2023-10-01", "2024-01-01"))
DEFAULT_ARCHIVE = Path("D:/trading-cache/binance_funding/crash_volatility_hours_2023")
BASE, TRIAL = "reference", "wide_2023_frozen"
TIMING = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")


def fixed_2024(document, terms):
    fields = [*REF.CLOCK, "ticker", "contract", "cohort", "verdict", "confidence", "expected_payout"]
    if (document["status"] != "settled" or any(document[key] != terms[key] for key in TIMING)
            or STUDY.proof_hash(document["sealed_orders"]) != document["sealed_plan_sha256"]):
        raise ValueError("Preserve the original 2024 four-hour calendar, actions and cost terms")
    prices = REF.PARSE(pd.DataFrame(document["settled_orders"]))
    plan = REF.PARSE(pd.DataFrame(document["sealed_orders"]))
    if (not prices[fields].equals(plan[fields]) or len(prices) != document["held_out_contracts"]
            or not np.isfinite(prices[["long_net_pct", "short_net_pct", "long_funding_pct"]]).all(axis=None)):
        raise ValueError("Every original 2024 position needs two verified paid outcomes")
    fee, slip = terms["fee_per_side"], terms["slippage_per_side"]
    # Remove the exact long cashflow and undo the two execution prices to recover the unlevered mark move.
    ratio = (1. + fee + (prices.long_net_pct - prices.long_funding_pct) / 100.) * (1. + slip) / ((1. - slip) * (1. - fee))
    paid = prices.long_net_pct.where(prices.verdict.eq("LONG"), prices.short_net_pct)
    if not ratio.gt(0.).all() or not np.allclose(paid, prices.net_pct, rtol=0., atol=1.e-9):
        raise ValueError("The exact long cashflow and fixed-side receipt must reconcile")
    original = prices.verdict.eq("LONG")
    sign = np.sign(ratio.sub(1.).where(ratio.sub(1.).abs().gt(1.e-10), 0.))
    return prices.assign(price_sign=sign, direction_hit=sign.eq(np.where(original, 1., -1.)),
                         probability=prices.confidence, passes_loss_gate=prices.expected_payout.gt(0.))


def closed_inputs(rows, early):
    ancient = rows.loc[rows.signal_at.lt(pd.Timestamp("2025-01-01"))]
    recent = rows.loc[~rows.index.isin(ancient.index)]
    use_earlier = ancient.ticker.map(lambda ticker: (early / f"binance_{ticker}_1h.csv").is_file())
    parts, hashes = [], {}
    for name, book, folder in (("early_archive", ancient.loc[use_earlier], early),
                               ("later_archive", pd.concat([ancient.loc[~use_earlier], recent]), WIDE.replay.HISTORY)):
        if len(book):
            features, hashes[name] = WIDE.replay.attach(book, directory=folder)
            parts.append(features)
    return pd.concat(parts).sort_index(), hashes


def frozen_benchmark(records, receipts):
    return WIDE.rate_plan(records, receipts, REF.KEYS).assign(ticker=receipts.ticker)


def settle_plan(records, reference):
    planned = REF.PARSE(pd.DataFrame(records))
    frozen = reference.set_index(REF.KEYS).reindex(pd.MultiIndex.from_frame(planned[REF.KEYS])).reset_index()
    fields = ["timestamp", "complete_at", "block_start"]
    if not planned[fields].equals(frozen[fields]):
        raise ValueError("The sealed wide forecasts must preserve the original entry, exit and calendar block")
    # Use the verified receipt for the execution fields after checking the sealed copy.
    compact = planned.drop(columns=fields).to_dict(orient="records")
    return frozen, WIDE.rate_plan(compact, frozen, REF.KEYS)


def establish(reference, history, archive_hash):
    features, offer_hashes = closed_inputs(reference, history)
    covered = reference.loc[features.index]
    if set(covered.signal_at.dt.year) != {2024, 2025, 2026}:
        raise ValueError("Every tested calendar year needs closed feature coverage")
    panel, training_hashes, _ = WIDE.build_panel(history, start=START, fit_before=FIT_BEFORE)
    last = panel.clock.max() + 24 * WIDE.HOUR
    if not last < FIT_BEFORE < reference.signal_at.min():
        raise ValueError("All model outcomes must mature in 2023 before any tested position opens")
    with threadpool_limits(limits=2):
        price, cost, _ = WIDE.fit_panel(panel, widths=(4,), fit_payoff=False)
        model = {"features": WIDE.INPUTS, "price_model": price[4], "cost_models": cost}
        forecasts = vintage.choose(features, vintage.directional_prices(model, features))
    fields = [*REF.CLOCK, "ticker", "contract", "verdict", "cohort", "probability", "price_up_probability",
              "price_down_probability", "signed_strength", "passes_loss_gate"]
    proof = {"archive_manifest_sha256": archive_hash, "training_dates": {"from_kst": START.isoformat(),
            "before_kst": FIT_BEFORE.isoformat(), "last_24h_label_kst": last.isoformat(), "rows": len(panel),
            "clocks": int(panel.clock.nunique()), "tickers": int(panel.ticker.nunique())},
            "training_hourly_sha256": training_hashes, "offer_hourly_sha256": offer_hashes,
            "feature_coverage": {
                str(year): {"planned": len(group), "scored": int(group.index.isin(features.index).sum())}
                for year, group in reference.groupby(reference.signal_at.dt.year)},
            "plan": CROSS.RECORD(forecasts, fields)}
    return {**proof, "seal_sha256": STUDY.proof_hash(proof["plan"])}


def metrics(fixed, trial):
    baseline = REPLAY.entries(fixed.loc[fixed.passes_loss_gate])
    proposed = REPLAY.entries(trial)
    common = proposed.loc[proposed.index.intersection(baseline.index)]
    forced = trial.loc[baseline.index]
    matched = REPLAY.robust_comparison(*REPLAY.matched_entries(fixed.loc[fixed.passes_loss_gate], trial, strata=REPLAY.GROUPS))
    return {"clocks": len(fixed), "reference_direction_hits": int(fixed.direction_hit.sum()), "wide_direction_hits": int(trial.direction_hit.sum()),
            "wide_internal_alignment": int(trial.verdict.eq(np.where(trial.signed_strength.ge(0.), "LONG", "SHORT")).sum()),
            "reference_at_55": observed_target(baseline.net_pct), "wide_at_55": observed_target(proposed.net_pct),
            "wide_same_reference_entries": REPLAY.outcome(baseline, forced), "equal_count": matched,
            "both_enter_at_55": len(common), "wide_stability": vintage.PREVIOUS.fresh.profiles(proposed)}


def main(history):
    bank, _, terms, hashes, _ = vintage.sources()
    old_bytes, comparison_bytes = FIRST_YEAR.read_bytes(), vintage.OUT.read_bytes()
    old, comparison = json.loads(old_bytes), json.loads(comparison_bytes)
    archive_bytes = (history / "hourly_2023_manifest.json").read_bytes()
    archive_hash = sha256(archive_bytes).hexdigest()
    archive_files = json.loads(archive_bytes)["files"]
    if (archive_hash != old["training_archive_sha256"] or comparison["status"] != "historical_validation"
            or comparison["sources"] != hashes or STUDY.proof_hash(comparison["plan"]) != comparison["seal_sha256"]
            or any(comparison[key] != value for key, value in terms.items())):
        raise ValueError("Use the preserved 2023 hourly archive and unchanged verified 2025–2026 exact calendar")
    reference_24 = fixed_2024(old, terms)
    source_25 = bank.loc[bank.cohort.eq("exact_2025")]
    source_26 = bank.loc[bank.signal_at.ge(WIDE.replay.START)]
    reference_25 = frozen_benchmark(comparison["plan"]["older_2025_test"], source_25)
    reference_26 = frozen_benchmark(comparison["plan"]["wide_2025"], source_26)
    reference = pd.concat([reference_24, reference_25, reference_26], ignore_index=True).sort_values("signal_at", ignore_index=True)
    if (not reference.signal_at.is_unique or reference.timestamp.shift(-1).lt(reference.complete_at).any()
            or not reference.timestamp.eq(reference.signal_at + STUDY.ROTATION.ENTRY).all()
            or not reference.complete_at.eq(reference.timestamp + STUDY.ROTATION.HOLD).all()):
        raise ValueError("Retain one contract per independently held clock and its original execution interval")
    manifest = {**hashes, FIRST_YEAR.name: sha256(old_bytes).hexdigest(), vintage.OUT.name: sha256(comparison_bytes).hexdigest()}
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if (report["sources"] != manifest or report["archive_manifest_sha256"] != archive_hash
                or any(report[key] != val for key, val in terms.items()) or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]):
            raise ValueError("Keep the earlier training and forecasts frozen when refreshing their sealed outcomes")
    else:
        report = {**terms, "sources": manifest, **establish(reference, history, archive_hash)}
    if any(archive_files.get(name, {}).get("sha256") != checksum for name, checksum in report["training_hourly_sha256"].items()):
        raise ValueError("The training files must match the archived 2023 candle manifest")
    if not OUT.is_file():
        write_json(OUT, {**report, "status": "sealed_before_comparison", "observed_at_kst": kst_now().isoformat()})
    frozen, trial = settle_plan(report["plan"], reference)
    combined = {str(year): rows for year, rows in frozen.groupby(frozen.signal_at.dt.year)}
    outcomes = {label: metrics(rows, trial.loc[rows.index]) for label, rows in combined.items()}
    by_regime = {f"{year}/{state}/{side}": metrics(rows, trial.loc[rows.index])
                 for (year, state, side), rows in frozen.groupby([frozen.signal_at.dt.year, "market_regime", "verdict"])}
    histories = {name: rows.assign(cohort=rows.signal_at.dt.year.astype(str)) for name, rows in ((BASE, frozen), (TRIAL, trial))}
    frames = {TRIAL: REPLAY.admission_frames(histories[BASE], histories[TRIAL])}
    adaptive = WIDE.replay.archive.PARENT.walk.observe(frames, "2026", cross_calendar=False,
                                                       cuts=WIDE.replay.archive.PARENT.policy.CUTS)
    result = {"years": outcomes, "by_reference_regime_side": by_regime, "six_hour_rules": adaptive}
    write_json(OUT, {**report, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "evidence": result, "evidence_sha256": STUDY.proof_hash(result)})
    for year, row in outcomes.items():
        paid = row["wide_at_55"]
        fixed = row["reference_at_55"]
        print(year, row["clocks"], "exact clocks,", row["wide_direction_hits"], "price hits;",
              f'{paid["wins"]}/{paid["n"]} paid, net {paid["sum_net_pct"]:+.4f};',
              f'reference {fixed["wins"]}/{fixed["n"]}, {fixed["sum_net_pct"]:+.4f}', flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    main(args.archive)
