"""Freeze 2023 payoff scores and market cuts, then price unused 2024 USD-M positions."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import binance_public_hourly_backfill as backfill
import score_entry_binance_candle_funded_crash_volatility_transfer as crash
import score_entry_binance_candle_funded_frozen_payoff_transfer as fresh
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


PAYOFF, AUDIT, DENSE = fresh.payoff, fresh.AUDIT, fresh.DENSE
ROTATION, HOLDOUT = fresh.ROTATION, fresh.HOLDOUT
OUT = fresh.OUT.with_stem("score_entry_binance_candle_funded_regime_payoff_2024")
START, FIT_END, TEST = (pd.Timestamp(d) for d in ("2023-01-01", "2023-10-01", "2024-01-01"))
FIXED_CUTS = (.45, TARGET)
SAMPLE_LIMITS = {fresh.LEGACY: 18, fresh.WIDE: 36}
CALIBRATION = "earlier_exact_archive"


def intervals(rows):
    fields = ["signal_at", "timestamp", "complete_at", "block_start"]
    return rows.assign(**{field: pd.to_datetime(rows[field], format="ISO8601") for field in fields})


def earlier_quotes(archive):
    eligible = archive.loc[archive.signal_at.ge(FIT_END) & archive.complete_at.lt(TEST) & archive.net_pct.notna()]
    rows = AUDIT.execute(eligible, "probability")
    _, price, funding = PAYOFF.paired.opposite_returns(rows)
    reversed_net = price + funding
    long = rows.verdict.eq("LONG")
    return rows.assign(cohort=CALIBRATION, long_net=rows.net_pct.where(long, reversed_net),
                       short_net=reversed_net.where(long, rows.net_pct))


def calendars(args, used, refs, market, observed, *, year=2024, limits=SAMPLE_LIMITS):
    start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
    blocked, exclusions = fresh.prior_windows(args, used, refs, observed, since=start - ROTATION.HOLD)
    proposals, original = fresh.archived_calendar(args, refs, year)
    original = original.loc[original.signal_at.ge(start) & original.complete_at.lt(end)]
    unused = DENSE.windows.separate_from(original, blocked)
    clocks, legacy_counts = HOLDOUT.sample_clocks(unused, blocked, per_state=limits[fresh.LEGACY],
                                                  salt=f"prior-payoff-{year}-original-v1")
    legacy = unused.loc[unused.signal_at.isin(clocks), [*fresh.FIELDS, "probability"]].reset_index(drop=True).assign(cohort=fresh.LEGACY)
    known = market.loc[(market.index >= start) & (market.index < end), "market_state"].dropna()
    timeline = known.rename("market_regime").rename_axis("signal_at").reset_index()
    timeline = timeline.assign(timestamp=timeline.signal_at + ROTATION.ENTRY)
    timeline["complete_at"] = timeline.timestamp + ROTATION.HOLD
    timeline = timeline.loc[timeline.complete_at.lt(end)]
    blocked_wide = fresh.past_ranges.merge_windows(pd.concat([blocked, proposals], ignore_index=True))
    wide = DENSE.windows.separate_from(timeline, blocked_wide)
    clocks, wide_counts = HOLDOUT.sample_clocks(wide, blocked_wide, per_state=limits[fresh.WIDE],
                                                salt=f"prior-payoff-{year}-liquid-v1")
    wide = wide.loc[wide.signal_at.isin(clocks)].copy()
    wide["block_start"] = wide.signal_at.dt.to_period("M").dt.start_time
    return legacy, wide, {**exclusions, "unused_original": legacy_counts, "unused_wide": wide_counts,
                          "sampled_original": legacy.market_regime.value_counts().to_dict(),
                          "sampled_wide": wide.market_regime.value_counts().to_dict()}


def rank(rows):
    long = rows.p_long.ge(rows.p_short)
    return rows.assign(chosen_side=np.where(long, "LONG", "SHORT"), original_side=rows.get("verdict"),
                       confidence=rows.p_long.where(long, rows.p_short),
                       expected_payout=rows.expected_long.where(long, rows.expected_short))


def best_in_slot(rows):
    return (rows.sort_values(["confidence", "expected_payout", "contract"], ascending=[False, False, True])
            .drop_duplicates("signal_at").sort_values("timestamp"))


def choose_cut(sample):
    for cut in PAYOFF.PRIOR_CUTS:
        selected = sample.loc[sample.confidence.ge(cut) & sample.expected_payout.gt(0.)]
        if len(selected) < MIN_CALIBRATION:
            return None
        proof = fresh.evidence(selected)
        if proof["passed_55_profit_and_largest_win_omission"]:
            return {"probability_floor": cut, "settled_n": len(selected),
                    "win_pct": proof["observed"]["result"]["verified"]["win_pct"],
                    "net_sum_pct": proof["observed"]["result"]["verified"]["sum_net_pct"]}
    return None


def learn(earlier):
    policies = {}
    for side in ("LONG", "SHORT"):
        by_side = earlier.loc[earlier.verdict.eq(side)]
        for state in HOLDOUT.STATES:
            regime = by_side.loc[by_side.market_regime.eq(state)]
            local = len(regime) >= MIN_CALIBRATION and regime.block_start.nunique() >= 3
            rows = regime if local else by_side
            policies[state, side] = {"scope": "regime/side" if local else "side", "prior_trades": len(rows),
                                     "rule": choose_cut(rows)}
    return policies


def apply(rows, policies):
    floors = rows.apply(lambda e: policies[e.market_regime, e.verdict]["rule"], axis=1)
    floors = floors.map(lambda x: x["probability_floor"] if x else np.nan)
    return rows.loc[rows.confidence.ge(floors) & rows.expected_payout.gt(0.)]


def selected_calibration(fit, hourly, market, earlier, legacy_features):
    raw = hourly.loc[hourly.signal_at.ge(FIT_END) & hourly.complete_at.lt(TEST)]
    raw = raw.join(market.market_state.rename("market_regime"), on="signal_at", validate="many_to_one").dropna(subset="market_regime")
    raw = raw.assign(block_start=raw.signal_at.dt.to_period("M").dt.start_time)
    proxy = best_in_slot(rank(PAYOFF.predict_bands(fit, raw)))
    proxy_long = proxy.chosen_side.eq("LONG")
    proxy = proxy.assign(verdict=proxy.chosen_side, net_pct=proxy.proxy_long_net.where(proxy_long, proxy.proxy_short_net))
    verified = legacy_features.loc[legacy_features.cohort.eq(CALIBRATION)].merge(
        earlier[["signal_at", "contract", "long_net", "short_net"]], on=["signal_at", "contract"], validate="one_to_one")
    exact = rank(PAYOFF.predict_bands(fit, verified))
    exact = exact.assign(verdict=exact.chosen_side, net_pct=exact.long_net.where(exact.chosen_side.eq("LONG"), exact.short_net))
    return {"exact_2023": exact, "hourly_proxy_2023": proxy}


def summary(rows, policies):
    tests = {"all_priced": rows, **{f"fixed_{cut:.2f}": rows.loc[rows.confidence.ge(cut) & rows.expected_payout.gt(0.)]
                                   for cut in FIXED_CUTS},
             **{f"cuts_from_{name}": apply(rows, cuts) for name, cuts in policies.items()}}
    result = {}
    for label, orders in tests.items():
        proof = fresh.evidence(orders)
        legacy = orders.loc[orders.original_side.notna()]
        proof["original_direction_same_clocks"] = AUDIT.quality(legacy.assign(net_pct=legacy.original_net_pct))
        result[label] = proof
    return result


def run(args):
    book, refs, _, _ = crash.volatility.evaluation_book(args)
    old_blob = crash.OUT.with_stem(crash.OUT.stem + "_2024").read_bytes()
    old = json.loads(old_blob)
    if old["references"] != refs or old["status"] != "settled":
        raise ValueError("The earlier 2024 crash trades must be part of the exclusion ledger")
    earlier_crash = intervals(pd.DataFrame(old["settled_orders"]))
    archive, identity, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    if identity != refs:
        raise ValueError("The prior exact calibration must come from the same linked archive")
    earlier = earlier_quotes(archive)
    history = args.historical_archive
    backfill.build(ROTATION.ARCHIVE.ROOT / "history_binance", history)
    archive_digest = sha256((history / "hourly_2023_manifest.json").read_bytes()).hexdigest()
    if archive_digest != old["earlier_hourly_archive"]["manifest_sha256"]:
        raise ValueError("The completed 2023 training archive changed")
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    market = PAYOFF.funded.market_history(observed, start=START, history=history)
    legacy, wide, availability = calendars(args, pd.concat([book, earlier_crash], ignore_index=True), refs, market, observed)
    print("Unused 2024 clocks reserved:", {k: v for k, v in availability.items() if k.startswith("sampled")}, flush=True)
    exact_routes = earlier[[*fresh.FIELDS, "probability", "cohort"]].reset_index(drop=True)
    earlier_features = fresh.score_features(exact_routes, wide.iloc[:0], since=FIT_END, history=history)
    features = fresh.score_features(legacy, wide, since=TEST)
    hourly, _ = DENSE.closed_features(pd.concat([book, earlier, earlier_crash], ignore_index=True), label_from=START, label_before=TEST, history=history)
    training = hourly.loc[hourly.complete_at.lt(FIT_END)]
    with threadpool_limits(limits=2):
        model, fit = PAYOFF.fit_bands(training)
        calibration = selected_calibration(model, hourly, market, earlier, earlier_features)
        checked = rank(PAYOFF.predict_bands(model, features))
    policies = {name: learn(data) for name, data in calibration.items()}
    print("Calibrated 2023 positions:", {k: len(v) for k, v in calibration.items()}, flush=True)
    chosen = best_in_slot(checked).assign(verdict=lambda x: x.chosen_side, probability=lambda x: x.confidence)
    if chosen.timestamp.shift(-1).lt(chosen.complete_at).any():
        raise ValueError("The separate 2024 calendars must occupy distinct holding slots")
    fields = [*fresh.FIELDS, "cohort", "original_side", "p_long", "p_short", "confidence", "expected_payout"]
    plan = crash.records(chosen, fields)
    report = {"status": "sealed_before_funding", "references": refs, "observed_at_kst": observed.isoformat(),
              "training_archive_sha256": archive_digest, "excluded_crash_report_sha256": sha256(old_blob).hexdigest(),
              "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
              "availability": availability, "held_out_contracts": len(chosen), "prior_exact_offered": len(earlier), "training": {"n": len(training),
              "latest_training_exit_kst": training.complete_at.max().isoformat(), **fit}, "fixed_floors": FIXED_CUTS,
              "prior_months": {kind: {"n": len(rows), "latest_exit_kst": rows.complete_at.max().isoformat(),
                                      "choices": {f"{state}/{side}": rule for (state, side), rule in policies[kind].items()}}
                               for kind, rows in calibration.items()},
              "sealed_plan_sha256": sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(), "sealed_orders": plan,
              "protocol": ("Fit payoff bands using price labels settled before October 2023. Learn state and direction cuts from "
                           "the next three months on separate exact quotes and on price-only proxies. In 2024 seal one candidate "
                           "per unused clock based on its frozen win score. Compare fixed and earlier-adaptive admissions using "
                           "the same quoted candidates, original entry delay, fees, slippage and actual funding.")}
    write_json(OUT, report)
    chosen = chosen.assign(net_pct=np.nan)
    priced, coverage = crash.settle(chosen, observed, args.new_receipts)
    outcomes = {label: summary(rows, policies) for label, rows in priced.groupby("cohort")}
    write_json(OUT, {**report, "status": "settled", "funding_coverage": coverage, "results": outcomes,
                     "settled_orders": crash.records(priced, [*fields, *crash.CASHFLOW_FIELDS])})


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--historical-archive", type=Path, required=True)
    parser.add_argument("--new-receipts", type=Path, required=True)
    run(parser.parse_args())
