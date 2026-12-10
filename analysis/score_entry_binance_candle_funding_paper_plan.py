"""Freeze the verified monthly funding challenger for future paper signals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_combined_forward as combined
import score_entry_binance_candle_funding as funding
import score_entry_binance_candle_funding_blend as blend
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_paper_audit as audit
import score_entry_binance_candle_pooled_regime as pooled
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_net_policy_audit import TARGET, kst_now


TWO = pair.two
PLANS = TWO.movement.archive.CACHE / "binance_funding_paper"
PLAN_VERSION = 2
FUNDING_DIRECTION = [*pair.DIRECTION, *funding.SIDE_FIELDS]


def month_path(month, directory):
    return directory / f"{month:%Y-%m}.zip"


def revision(plan):
    fields = {key: value for key, value in plan["metadata"].items() if key != "revision"}
    return sha256(json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load(path, control):
    with ZipFile(path) as archive:
        payload = archive.read("plan.joblib")
        expected = archive.read("plan.sha256").decode("ascii")
    if sha256(payload).hexdigest() != expected:
        raise ValueError(f"Funding paper model checksum mismatch: {path.name}")
    plan = joblib.load(BytesIO(payload))
    metadata = plan["metadata"]
    if (metadata["plan_version"] != PLAN_VERSION or metadata["base_revision"] != control["metadata"]["revision"]
            or metadata["base_recipe"] != control["metadata"]["recipe"] or metadata["revision"] != revision(plan)
            or pd.Timestamp(metadata["month_kst"]).strftime("%Y-%m") != path.stem):
        raise ValueError(f"Unverified funding paper plan: {path.name}")
    if (metadata["win_floor"] != TARGET or metadata["fee_per_side"] != funding.ARCHIVE.FEE
            or metadata["slippage_per_side"] != funding.ARCHIVE.SLIP):
        raise ValueError(f"Funding paper plan execution settings differ: {path.name}")
    return plan


def save_plan(path, plan, control):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    stream = BytesIO()
    joblib.dump(plan, stream)
    payload = stream.getvalue()
    try:
        with ZipFile(temporary, "x", compression=ZIP_DEFLATED) as archive:
            archive.writestr("plan.joblib", payload)
            archive.writestr("plan.sha256", sha256(payload).hexdigest())
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    finally:
        temporary.unlink(missing_ok=True)
    saved = load(path, control)
    if saved["metadata"]["revision"] != plan["metadata"]["revision"]:
        raise ValueError("A different funding plan was already registered")
    return saved


def archived_panel(builder, cache, **options):
    candidates, _ = builder(**options)
    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(funding.load_funding, candidates, cache)
        quoted, _ = TWO.load_paths(candidates, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        tapes, _ = request.result()
    return pair.pair_features(funding.attach(quoted, tapes))


def freeze_rules(ledger, mixed, month):
    beginning = month - pd.DateOffset(years=1)
    settled = ledger.complete_at.lt(month) & ledger.signal_at.ge(beginning)
    moves = ledger.loc[settled & ledger.cost_sized_move & ledger[list(funding.SIDE_FIELDS)].notna().all(axis=1)]
    weights = {}
    for regime in audit.REGIMES:
        inside = moves.market_regime.eq(regime)
        prior, _ = blend.fit_weight(moves.loc[~inside], 0.)
        value, _ = blend.fit_weight(moves.loc[inside], prior)
        weights[regime] = value
    scored = blend.direction.action(mixed)
    former = scored.loc[scored.complete_at.lt(month) & scored.signal_at.ge(beginning)]
    # These rows enumerate contexts only. Their prices or returns are never used to fit a rule.
    contexts = pd.MultiIndex.from_product([audit.REGIMES, audit.SIDES], names=["market_regime", "verdict"]).to_frame(index=False)
    probe = contexts.assign(probability=TARGET, adverse_wick_to_atr=0.)
    _, evidence = pooled.forecast_month(former, probe)
    return weights, evidence, former.complete_at.max()


def register(cache, directory=PLANS, now=kst_now):
    control = combined.load()
    if control is None:
        raise ValueError("Register the baseline combined paper strategy first")
    month = now().to_period("M").start_time
    path = month_path(month, directory)
    if path.is_file():
        return load(path, control)
    raw = blend.OUTPUT.read_bytes()
    reference = json.loads(raw)["results"][str(month.year)]
    rule_report = reference["models"]["monthly_regime_blend"]
    weight_receipt = next(row for row in reference["training_months"] if row["month_kst"] == month.isoformat())
    rule_receipt = next(row for row in rule_report["monthly_filter_audit"] if row["month_kst"] == month.isoformat())
    if not rule_report["policies"]["monthly_regime_evidence"]["holdout_55_profit_and_omissions"]:
        raise ValueError("The research report has not confirmed the monthly funding challenger")
    start = pd.Timestamp(month.year, 1, 1)
    jan, july = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6)
    end = start + pd.DateOffset(years=1)
    latest = pd.Timestamp(reference["latest_signal_kst"])
    old_ticker, old_clock = archived_panel(TWO.earlier_clocks, cache, years=(jan.year - 1, jan.year), use_cached_panel=True)
    previous, _ = blend.score_period(old_ticker, old_clock, jan - pd.DateOffset(years=1), jan, july)
    ticker, clock = archived_panel(TWO.modern_clocks, cache)
    ticker = ticker.loc[ticker.signal_at.le(latest)]
    clock = clock.loc[clock.signal_at.le(latest)]
    reproduced, scored, _ = blend.compare(ticker, clock, month.year, previous)
    for name in ("aligned_control", "monthly_regime_blend"):
        for label, expected in reference["models"][name]["policies"].items():
            actual = reproduced["models"][name]["policies"][label]
            if (actual["one_position"] != expected["one_position"]
                    or actual["holdout_55_profit_and_omissions"] != expected["holdout_55_profit_and_omissions"]):
                raise ValueError(f"Paper plan could not reproduce {name}/{label}")
    h2, _ = blend.score_period(ticker, clock, jan, july, start)
    ledger = pd.concat([previous, h2.loc[h2.complete_at.lt(start)], scored])
    mixed = blend.monthly(ledger, ledger)[1]
    weights, decisions, last_outcome = freeze_rules(ledger, mixed, month)
    for regime, earlier in weight_receipt["by_regime"].items():
        if not np.isclose(weights[regime], earlier["funding_weight"], rtol=0, atol=1e-12):
            raise ValueError(f"Paper weight differs from the as-of receipt for {regime}")
    if any(decisions[context] != previous_rule for context, previous_rule in rule_receipt["decisions"].items()):
        raise ValueError("Paper admission limits differ from the as-of regime receipts")
    if not last_outcome < month:
        raise ValueError("Monthly paper limits must be based on earlier settlements")
    training = ticker.loc[ticker.signal_at.ge(jan) & ticker.complete_at.lt(start)]
    with threadpool_limits(limits=4):
        challenger_magnitude, model = pair.fit_action_probabilities(training, strength.VOLATILITY_INPUTS,
                                                                   FUNDING_DIRECTION, strength.ALL_CONSTRAINTS)
        baseline_magnitude, baseline_direction = control["models"]
        checks = ((model.predict_proba(scored[FUNDING_DIRECTION])[:, 1], scored.q_funding),
                  (baseline_direction.predict_proba(scored[pair.DIRECTION])[:, 1], scored.q_price),
                  (baseline_magnitude.predict_proba(scored[strength.VOLATILITY_INPUTS])[:, 1], scored.p_cost_move),
                  (challenger_magnitude.predict_proba(scored[strength.VOLATILITY_INPUTS])[:, 1], scored.p_cost_move))
    if any(not np.allclose(a, b, rtol=0, atol=1e-12) for a, b in checks):
        raise ValueError("The frozen models do not reproduce archived funding scores")
    plan = {"metadata": {"plan_version": PLAN_VERSION, "month_kst": month.isoformat(),
                         "registered_at_kst": now().isoformat(), "latest_rule_outcome_kst": last_outcome.isoformat(),
                         "base_revision": control["metadata"]["revision"], "base_recipe": control["metadata"]["recipe"],
                         "weights": weights, "decisions": decisions, "win_floor": TARGET,
                         "wick_rule": reference["frozen_wick"], "fee_per_side": funding.ARCHIVE.FEE,
                         "slippage_per_side": funding.ARCHIVE.SLIP, "evidence_sha256": sha256(raw).hexdigest(),
                         "verified_replay": {name: rule_report["policies"][name]["one_position"]
                                             for name in ("fixed_55_and_wick", "monthly_regime_evidence")}},
            "funding_model": model}
    plan["metadata"]["revision"] = revision(plan)
    return save_plan(path, plan, control)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funding-cache", type=Path, default=funding.CACHE)
    parser.add_argument("--plan-directory", type=Path, default=PLANS)
    args = parser.parse_args()
    print(json.dumps(register(args.funding_cache, args.plan_directory)["metadata"], ensure_ascii=False), flush=True)
