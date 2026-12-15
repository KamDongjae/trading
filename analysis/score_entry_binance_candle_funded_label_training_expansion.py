"""Add independent prior minute-and-funding labels and compare matched training targets."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_label_transition as audit
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


REPLAY, STUDY, TOP = audit.REPLAY, audit.STUDY, audit.TOP
EXTREME = audit.concentration.extreme
OUT = audit.OUT.with_stem("score_entry_binance_candle_funded_label_training_expansion")
RECEIPTS = OUT.parent / ".cache/binance_funded_expanded_training_receipts.json"
PER_REGIME_YEAR = 12
FEATURES = list(STUDY.DENSE.FEATURES)
NEW = "new_training_clocks"
BASE_FIELDS = [*TOP.CLOCK, "ticker", "contract", "cohort", "verdict", "original_side", "probability"]
PLAN_FIELDS = [*BASE_FIELDS, *FEATURES, "turnover_band"]
MODELS = ("original", "hourly_training", "delayed_training", "funded_training", "funded_without_extra")


def choose_training_clocks(known, observed):
    base, _, _ = REPLAY.joint.read_tapes()
    blocked, _, refs = EXTREME.published_windows(base, observed)
    times = STUDY.FRESH.past_ranges.merge_windows(pd.concat([blocked, known], ignore_index=True))
    market = STUDY.PAYOFF.funded.market_history(observed).market_state.dropna()
    calendar = market.rename("market_regime").rename_axis("signal_at").reset_index()
    calendar = calendar.assign(timestamp=calendar.signal_at + STUDY.ROTATION.ENTRY,
                               block_start=calendar.signal_at.dt.to_period("M").dt.start_time)
    calendar["complete_at"] = calendar.timestamp + STUDY.ROTATION.HOLD
    groups, availability = [], {}
    for year in (2024, 2025):
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        earlier = calendar.loc[calendar.signal_at.ge(start) & (calendar.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(end)]
        selected, counts = TOP.balanced.sample_clocks(earlier, times, per_state=PER_REGIME_YEAR, salt=f"funded-expanded-labels-{year}-v1")
        picked = earlier.loc[earlier.signal_at.isin(selected)]
        groups.append(picked)
        availability[str(year)] = {"available": counts, "sampled": picked.market_regime.value_counts().to_dict()}
    clocks = pd.concat(groups).sort_values("timestamp")
    if clocks.timestamp.shift(-1).lt(clocks.complete_at).any() or len(TOP.balanced.without_overlap(clocks, times)) != len(clocks):
        raise ValueError("Expanded training times overlap existing evidence or each other")
    refs["additional_exclusion_sha256"] = STUDY.proof_hash(STUDY.settlement.records(times, ["timestamp", "complete_at"]))
    return clocks, availability, refs


def contracts_for_clocks(clocks):
    features = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks, since=pd.Timestamp("2024-01-01"), include_turnover=True)
    ranked = features.sort_values(["signal_at", "typical", "contract"], ascending=[True, False, True]).copy()
    ranks = ranked.groupby("signal_at").cumcount()
    ranked["turnover_band"] = pd.cut(ranks, [0, 10, 30, 60], right=False, labels=[1, 2, 3])
    candidates = ranked.dropna(subset=["turnover_band"]).copy()
    candidates["band_pick"] = [sha256(f"prior-funded-label-v1:{at.isoformat()}:{contract}".encode()).hexdigest()
                               for at, contract in candidates[["signal_at", "contract"]].itertuples(index=False, name=None)]
    selected = candidates.sort_values(["signal_at", "turnover_band", "band_pick"]).drop_duplicates(["signal_at", "turnover_band"])
    # The common settlement path uses LONG to calculate the two directional cashflows for each training row.
    return selected.assign(cohort=NEW, verdict="LONG", original_side=None, probability=.5,
                           turnover_band=selected.turnover_band.astype(int)).sort_values(["timestamp", "contract"])


def prepare(existing, settings, sources):
    observed = kst_now()
    clocks, availability, refs = choose_training_clocks(existing, observed)
    print("Expanded prior training clocks", availability, flush=True)
    chosen = contracts_for_clocks(clocks)
    if chosen.empty or chosen[FEATURES].isna().any(axis=None):
        raise ValueError("The selected contract clocks need all closed-hour features")
    records = STUDY.settlement.records(chosen, PLAN_FIELDS)
    report = {**settings, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": {**sources, **refs},
              "clock_availability": availability, "sealed_orders": records, "sealed_plan_sha256": STUDY.proof_hash(records),
              "reserved_clocks": STUDY.settlement.records(clocks, TOP.CLOCK),
              "protocol": "Sample earlier clocks before requesting outcomes and exclude already priced or reserved intervals. Within each clock "
                          "use earlier median USD-M turnover to form three liquidity bands. Seal one deterministic contract per available band "
                          "using closed-hour features only. Reconstruct both funded directions with the original execution cost and a five-minute "
                          "entry delay. Match training rows when comparing hourly, delayed-price and funded labels. Cap the training weight per clock."}
    write_json(OUT, report)
    return report


def settle(report):
    plan = report["sealed_orders"]
    if not plan or STUDY.proof_hash(plan) != report["sealed_plan_sha256"]:
        raise ValueError("Pricing must preserve the pre-outcome feature and contract manifest")
    rows = STUDY.CALIBRATION.history.intervals(pd.DataFrame(plan)).assign(net_pct=np.nan)
    paid, coverage = STUDY.settlement.settle(rows, pd.Timestamp(report["observed_at_kst"]), RECEIPTS)
    paid = paid.sort_values(["timestamp", "contract"])
    records = STUDY.settlement.records(paid, [*PLAN_FIELDS, *STUDY.settlement.CASHFLOW_FIELDS])
    if STUDY.proof_hash([{field: row[field] for field in PLAN_FIELDS} for row in records]) != report["sealed_plan_sha256"]:
        raise ValueError("Paid rows must retain the original pre-outcome plan")
    paid = paid.rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
    complete = paid.loc[paid[["long_net", "short_net"]].notna().all(axis=1)].assign(scope="training_expansion")
    quotes, labels = audit.price_labels(complete, report)
    result = {**report, "status": "settled" if len(quotes) == len(rows) else "partially_settled",
              "funding_coverage": coverage, "label_coverage": labels, "settled_orders": records,
              "label_receipts": STUDY.settlement.records(quotes, [*PLAN_FIELDS, *audit.LABELS, "long_net", "short_net"])}
    write_json(OUT, result)
    print("Expanded exact training labels", len(quotes), "of", len(rows), "contracts", flush=True)
    return result, quotes


def paired_history(existing, labels):
    empty = existing.iloc[:0][TOP.CLOCK]
    fields = [field for field in BASE_FIELDS if field != "original_side"]
    features = STUDY.FRESH.score_features(existing[[*fields, "scope"]], empty, since=pd.Timestamp("2024-01-01"))
    fields = ["signal_at", "contract", "scope", *audit.LABELS, "long_net", "short_net"]
    raw = labels["label_receipts"]
    prices = pd.DataFrame(raw)
    prices["signal_at"] = pd.to_datetime(prices.signal_at, format="ISO8601")
    paired = features.merge(prices[fields], on=["signal_at", "contract", "scope"], validate="one_to_one")
    return paired.merge(existing[["signal_at", "contract", "scope", "p_calibrated_long", "p_calibrated_short", "net_pct"]],
                        on=["signal_at", "contract", "scope"], validate="one_to_one")


def fit_label_model(train, label, *, sample_weight=None, classes=(0, 1, 2)):
    if set(train[label]) != set(classes):
        raise ValueError("Every fitting stage needs examples of each configured paid outcome class")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.18, max_iter=300))
    weights = weighted_windows(train) if sample_weight is None else sample_weight
    with threadpool_limits(limits=1):
        model.fit(train[FEATURES], train[label], logisticregression__sample_weight=weights)
    return model


def forecast(prior, held, extra):
    data = pd.concat([prior, extra])
    models = {"original": held}
    fits = {}
    for name, label in zip(MODELS[1:], (*audit.LABELS, "funded_label"), strict=True):
        train = prior if name == "funded_without_extra" else data
        model = fit_label_model(train, label)
        with threadpool_limits(limits=1):
            heads = model.predict_proba(held[FEATURES])
        models[name] = audit.revised(held, heads)
        fits[name] = {"positions": len(train), "distinct_clocks": train.signal_at.nunique(),
                      "last_settled_kst": train.complete_at.max().isoformat()}
    return models, fits


def evaluate(existing, source, report, additional):
    paired = paired_history(existing, source)
    prior = paired.loc[paired.scope.eq("prior")]
    exit_lag = REPLAY.joint.AUDIT.SETTLEMENT_LAG
    early_base = prior.loc[(prior.complete_at + exit_lag).lt(REPLAY.BEFORE_2025)]
    early_extra = additional.loc[(additional.complete_at + exit_lag).lt(REPLAY.BEFORE_2025)]
    calibration = prior.loc[prior.signal_at.ge(REPLAY.BEFORE_2025)]
    training = pd.concat([prior, additional])
    if not (training.complete_at + exit_lag).lt(REPLAY.BEFORE_2026).all():
        raise ValueError("The enlarged training set cannot include the 2026 validation outcomes")
    early, proof_early = forecast(early_base, calibration, early_extra)
    policies = REPLAY.choose_rules(early)
    late = paired.loc[~paired.scope.eq("prior")]
    projections, proof_late = forecast(prior, late, additional)
    results = {scope: REPLAY.evaluate(rows, {name: offered.loc[rows.index] for name, offered in projections.items()}, policies)
               for scope, rows in late.groupby("scope")}
    if set(results) != {"disjoint_archive", "top_sides"}:
        raise ValueError("Every training variant needs both distinct 2026 holdouts")
    qualified = [name for name in (*MODELS, "earlier_selected") if all(
        (item["earlier_selected"] if name == "earlier_selected" else item["fixed"][name])["passes_score_win_and_profit"]
        for item in results.values())]
    write_json(OUT, {**report, "training": {"before_2025": proof_early, "before_2026": proof_late},
                     "prior_rules": policies, "heldout_results": results, "passes_both_samples": qualified})
    print("Qualification on both independent samples", qualified, flush=True)


def run():
    existing, settings, sources = audit.concentration.candidates()
    raw = audit.OUT.read_bytes()
    label_audit = json.loads(raw)
    sources["existing_label_audit_sha256"] = sha256(raw).hexdigest()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(existing, settings, sources)
    if any(report["sources"][key] != value for key, value in sources.items()):
        raise ValueError("The earlier model and paid labels cannot change after reserving training clocks")
    report, additional = settle(report)
    evaluate(existing, label_audit, report, additional)


if __name__ == "__main__":
    run()
