"""Seal an additional funded comparison on Binance clocks absent from prior reports."""
from hashlib import sha256
import json
import re

import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_btc_payoff as model
import score_entry_binance_candle_funded_combination_holdout as holdout
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


OUT = model.OUT.with_stem("score_entry_binance_candle_funded_btc_payoff_holdout")
RECEIPTS = OUT.parent / ".cache/binance_btc_payoff_holdout_receipts.json"
TRANSFER, FRESH, AUDIT = holdout.TRANSFER, holdout.FRESH, holdout.AUDIT
CUTOFF = model.ORIGIN.BEFORE_2026
TIMESTAMP = re.compile(rb'"(2026-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:\+09:00)?)"')
COHORT = "outside_recorded_validation_windows"
FIELDS = [*TRANSFER.FIELDS, "expected_gain", "expected_loss", "payoff_estimate"]
KEYS = ["signal_at", "contract"]
FRACTION = .75


def exclusions(exact):
    values, sources = set(), {}
    for path in sorted(OUT.parent.glob("score_entry_binance*.json")):
        if path == OUT:
            continue
        raw = path.read_bytes()
        clocks = set(TIMESTAMP.findall(raw))
        if clocks:
            sources[path.name] = {"sha256": sha256(raw).hexdigest(), "timestamp_count": len(clocks)}
            values.update(clocks)
    stamps = pd.to_datetime(sorted(item.decode().replace("+09:00", "") for item in values), format="ISO8601")
    entries = stamps.floor("h").unique() + TRANSFER.ROTATION.ENTRY
    windows = pd.DataFrame({"timestamp": entries, "complete_at": entries + TRANSFER.ROTATION.HOLD})
    blocked = FRESH.past_ranges.merge_windows(pd.concat([windows, exact], ignore_index=True))
    return blocked, sources


def calendar(blocked, observed):
    regimes = TRANSFER.PAYOFF.funded.market_history(observed).market_state.dropna().loc[CUTOFF:]
    clocks = regimes.rename("market_regime").rename_axis("signal_at").reset_index()
    clocks["timestamp"] = clocks.signal_at + TRANSFER.ROTATION.ENTRY
    clocks["complete_at"] = clocks.timestamp + TRANSFER.ROTATION.HOLD
    eligible = clocks.loc[(clocks.complete_at + AUDIT.SETTLEMENT_LAG).lt(observed)]
    reachable, counts = FRESH.HOLDOUT.sample_clocks(eligible, blocked, per_state=120, salt="binance-btc-payoff-reported-gaps-v1")
    chosen = clocks.loc[clocks.signal_at.isin(reachable)].copy()
    if (chosen.timestamp.shift(-1).lt(chosen.complete_at).any()
            or len(TRANSFER.DENSE.windows.separate_from(chosen, blocked)) != len(chosen)):
        raise ValueError("Every sampled opportunity must be disjoint from the archived validation windows and other opportunities")
    return chosen.assign(block_start=chosen.signal_at.dt.to_period("M").dt.start_time), counts


def score_candidates(empty, clocks, frozen, training, source):
    features = FRESH.score_features(empty, clocks, supplemental=model.payoff.tails, include_turnover=True)
    features = features.assign(origin=TRANSFER.ORIGIN.LIQUID, long_net=float("nan"), short_net=float("nan"))
    with threadpool_limits(limits=1):
        rows = TRANSFER.fixed_calibration(TRANSFER.PAYOFF.predict_bands(frozen["payoff"], features), frozen["calibration"])
        top = rows.sort_values(["probability", "contract"], ascending=[False, True]).drop_duplicates("signal_at")
        top = top.assign(original_side=top.verdict, cohort=COHORT).sort_values("timestamp")
        covered, missing = model.btc.attach(top)
        probability, sizes, proof = model.fit(training, CUTOFF)
        forecast = model.predict(covered, probability, sizes)[model.SIZE_CONTROL]
    correction = source["prior_magnitude_fit"]["frozen"][CUTOFF.isoformat()]
    if any(note["last_settled_fit_kst"] is None or note["last_settled_fit_kst"] >= CUTOFF.isoformat() for note in (proof, correction)):
        raise ValueError("The holdout cannot train or tune after the model freeze")
    factors = correction["ratios"]
    key = forecast.market_regime + "/" + forecast.verdict
    gain, loss = (forecast[f"expected_{kind}"] * (key + "/" + kind).map({k: v["factor"] for k, v in factors.items()})
                  for kind in ("gain", "loss"))
    result = forecast.assign(expected_gain=gain, expected_loss=loss,
                             payoff_estimate=forecast.probability * gain - (1. - forecast.probability) * loss)
    if result[["expected_gain", "expected_loss", "payoff_estimate", "probability"]].isna().any(axis=None):
        raise ValueError("The frozen forecasts must be available before requesting any new prices")
    return result, {**proof, "clocks_with_candidates": len(top), "clocks_without_btc_features": len(missing)}


def prepare(previous_trial=None):
    exact, settings, references, _, beta_report = model.inputs()
    previous = model.OUT.read_bytes()
    frozen_payoff = json.loads(previous)
    _, frozen, prior_model = holdout.PAIRS.inputs(holdout.PAIRS.paper.PLAN)
    if (frozen_payoff["btc_report_sha256"] != beta_report or frozen_payoff["sources"] != references
            or any(frozen_payoff[key] != settings[key] or prior_model[key] != settings[key] for key in holdout.PAIRS.TIMINGS)):
        raise ValueError("The independent run must reproduce the earlier BTC/payoff model and fee plan")
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    blocked, manifests = exclusions(exact)
    clocks, available = calendar(blocked, observed)
    if clocks.empty:
        raise ValueError("No disjoint, previously undocumented four-hour clocks remain")
    print("Sampled disjoint clocks", clocks.market_regime.value_counts().to_dict(), flush=True)
    ranked, training = score_candidates(exact.iloc[:0], clocks, frozen, exact, frozen_payoff)
    accepted = ranked.loc[ranked.probability.ge(TARGET)]
    rejected = ranked.loc[ranked.probability.lt(TARGET)]
    selectors = {"positive_expected_net": accepted.loc[accepted.payoff_estimate.gt(0.)],
                 "payoff_rank_retention": model.payoff.liquidity.matched_rank(accepted, "payoff_estimate", FRACTION)}
    comparisons = {name: {"selected": TRANSFER.settlement.records(chosen, FIELDS),
                           "same_count_by_btc_score": TRANSFER.settlement.records(
                               model.payoff.liquidity.original_at_selected_counts(accepted, chosen), FIELDS)}
                   for name, chosen in selectors.items()}
    plan = {"above_55": TRANSFER.settlement.records(accepted, FIELDS), "below_55": TRANSFER.settlement.records(rejected, FIELDS),
            "comparisons": comparisons}
    sampled = [stamp.isoformat() for stamp in clocks.signal_at]
    prior_proof = {}
    if previous_trial is not None:
        old = previous_trial["sealed"]
        if (TRANSFER.proof_hash(old) != previous_trial["seal_sha256"] or sampled != previous_trial["sampled_clocks_kst"]
                or old["above_55"] != plan["above_55"] or old["comparisons"] != plan["comparisons"]):
            raise ValueError("Expanding diagnostics must preserve every previously sealed admission and trade comparison")
        lower = {(order["signal_at"], order["contract"]): order for order in plan["below_55"]}
        if any(lower.get((order["signal_at"], order["contract"])) != order for order in old["below_55"]):
            raise ValueError("The expanded seal must preserve forecasts on all previously priced diagnostic clocks")
        prior_proof = {"previous_seal_sha256": previous_trial["seal_sha256"],
                       "previously_sealed_clocks": len(old["above_55"]) + len(old["below_55"]),
                       "previous_paid_results": [{field: row[field] for field in (*KEYS, "net_pct")}
                                                 for row in previous_trial["settled_orders"] if row["net_pct"] is not None]}
    blocked_records = TRANSFER.settlement.records(blocked, ["timestamp", "complete_at"])
    signal_count = len(plan["above_55"]) + len(plan["below_55"])
    print(f"Sealed {signal_count} distinct clocks before loading settlement prices", flush=True)
    report = {**settings, **prior_model, "score_floor": TARGET, "observed_at_kst": observed.isoformat(),
              "prior_btc_payoff_report_sha256": sha256(previous).hexdigest(), "training_cutoff_kst": CUTOFF.isoformat(),
              "training": training, "report_exclusions": manifests, "covered_regime_clock_counts": available,
              "sampled_clocks_kst": sampled, "excluded_windows": blocked_records,
              "excluded_windows_sha256": TRANSFER.proof_hash(blocked_records), **prior_proof,
              "status": "sealed_before_pricing", "sealed": plan, "seal_sha256": TRANSFER.proof_hash(plan),
              "protocol": ("Exclude exact score-tape intervals and every 2026 timestamp recorded in earlier Binance result reports. "
                           "Sample remaining nonoverlapping clocks by regime before forecasts, then seal above-floor BTC entries and "
                           "below-floor diagnostics. Match ranking comparisons by cohort, month, market regime and direction. Use models "
                           "fit before 2026, the published prior size multipliers, and exact fees and funding. Report-based exclusions "
                           "cover recorded timestamps; this remains a retrospective comparison on historical dates.")}
    write_json(OUT, report)
    return report


def settle(report):
    plan = report["sealed"]
    if TRANSFER.proof_hash(plan) != report["seal_sha256"]:
        raise ValueError("Refusing to price entries different from the saved seal")
    if TRANSFER.proof_hash(report["excluded_windows"]) != report["excluded_windows_sha256"]:
        raise ValueError("The source intervals must match the exclusion proof saved with the seal")
    locked = pd.DataFrame(plan["above_55"] + plan["below_55"], columns=FIELDS)
    locked = TRANSFER.CALIBRATION.history.intervals(locked).assign(net_pct=float("nan"))
    if not locked.signal_at.is_unique:
        raise ValueError("A seal must reserve only one contract and side at each historical clock")
    paid, coverage = TRANSFER.settlement.settle(locked, pd.Timestamp(report["observed_at_kst"]), RECEIPTS)
    if TRANSFER.proof_hash(TRANSFER.settlement.records(paid, FIELDS)) != TRANSFER.proof_hash(
            TRANSFER.settlement.records(locked.sort_values("timestamp"), FIELDS)):
        raise ValueError("Settlement changed a signed clock or forecast")
    indexed = paid.set_index(KEYS)
    for previous in report.get("previous_paid_results", ()):
        key = pd.Timestamp(previous["signal_at"]), previous["contract"]
        net = indexed.at[key, "net_pct"]
        if pd.notna(net) and abs(net - previous["net_pct"]) > 1e-10:
            raise ValueError("A diagnostic expansion changed an earlier funded settlement")

    def realized(rows):
        forecasts = TRANSFER.CALIBRATION.history.intervals(pd.DataFrame(rows, columns=FIELDS))
        return forecasts.join(indexed.net_pct, on=KEYS, validate="one_to_one")

    above, below = (realized(plan[field]) for field in ("above_55", "below_55"))
    comparisons = {name: {"full": holdout.compare({"combined": realized(trial["selected"]),
                                                    "incumbent": realized(trial["same_count_by_btc_score"])})}
                   for name, trial in plan["comparisons"].items()}
    complete = coverage["exact_funding"] == coverage["planned_distinct_actions"]
    context = ["cohort", "block_start", "market_regime", "verdict"]
    verified = paid.dropna(subset=["net_pct"])
    result = {"above_55": AUDIT.quality(above), "below_55_diagnostic": AUDIT.quality(below), "comparisons": comparisons,
              "score_order": {field: score_win_order(verified, field, context) for field in ("probability", "payoff_estimate")},
              "regimes": {state: AUDIT.quality(rows) for state, rows in above.groupby("market_regime")}}
    print("Exact funded settlements", coverage["exact_funding"], "/", coverage["planned_distinct_actions"], flush=True)
    write_json(OUT, {**report, "status": "settled" if complete else "incomplete_funding_or_prices", "funding_coverage": coverage,
                     "results": result, "settled_orders": TRANSFER.settlement.records(paid, [*FIELDS, *holdout.PAID_FIELDS, "net_pct"])})


if __name__ == "__main__":
    settle(json.loads(OUT.read_bytes()) if OUT.is_file() else prepare())
