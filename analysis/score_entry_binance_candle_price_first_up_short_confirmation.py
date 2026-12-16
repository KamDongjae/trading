"""Independently reprice the fixed up-market SHORT price-first hypothesis."""

from hashlib import sha256
import json

import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_cross_section_price_first as discovery
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


depth, fresh = discovery.depth, discovery.fresh
REF, STUDY, cross = depth.REF, depth.STUDY, depth.cross
OUT = cross.OUT.with_stem("score_entry_binance_candle_price_first_up_short_confirmation")
CACHE = OUT.parent / ".cache/binance_price_first_up_short_confirmation_receipts.json"
COHORT = "up_short_outside_discovery_holds"
LIMIT = 192
TEST = "price_first_at_52_5"


def source():
    raw = discovery.OUT.read_bytes()
    previous = json.loads(raw)
    if (previous["status"] != "historical_validation" or STUDY.proof_hash(previous["evidence"]) != previous["evidence_sha256"]
            or STUDY.proof_hash(previous["plan"]) != previous["seal_sha256"]
            or not previous["evidence"]["independent_2026"]["up/SHORT"][TEST]["passes"]):
        raise ValueError("Confirm only the earlier identified up-market SHORT rule on different clocks")
    _, _, terms, model, used, refs = fresh.sources()
    first_bytes = fresh.OUT.read_bytes()
    first = json.loads(first_bytes)
    all_discovery = REF.PARSE(pd.DataFrame(previous["plan"]["registered"]))
    sampled = REF.PARSE(pd.DataFrame(first["plan"]["clocks"]))
    blocked = pd.concat([used, all_discovery[REF.WINDOW], sampled[REF.WINDOW]], ignore_index=True).drop_duplicates()
    return model, terms, blocked, {**refs, discovery.OUT.name: sha256(raw).hexdigest(), fresh.OUT.name: sha256(first_bytes).hexdigest()}


def reserve(market, blocked, observed):
    state = market.loc[REF.START:, "market_state"].loc[lambda group: group.eq("up")]
    clocks = state.rename("market_regime").rename_axis("signal_at").reset_index()
    clocks = clocks.assign(timestamp=clocks.signal_at + STUDY.ROTATION.ENTRY,
                           block_start=clocks.signal_at.dt.to_period("M").dt.start_time)
    clocks = clocks.assign(complete_at=clocks.timestamp + STUDY.ROTATION.HOLD)
    clocks = clocks.loc[(clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]
    picked, available = REF.TOP.balanced.sample_clocks(clocks, blocked, per_state=LIMIT, salt=COHORT)
    return clocks.loc[clocks.signal_at.isin(picked), REF.CLOCK].assign(cohort=COHORT), available


def seal(model, terms, blocked, hashes):
    observed = kst_now()
    market = STUDY.PAYOFF.funded.market_history(observed, start=cross.VALIDATION)
    clocks, available = reserve(market, blocked, min(observed, pd.Timestamp(model["metadata"]["registered_at_kst"])))
    print("Separate up-market windows", len(clocks), flush=True)
    raw = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK],
                                     since=REF.START, supplemental=cross.measurements)
    featured = cross.design(raw, market).drop(columns="cohort").merge(clocks[["signal_at", "cohort"]],
                                                                     on="signal_at", validate="many_to_one")
    with threadpool_limits(limits=2):
        scores = cross.rate_candidates(model["raw_models"], featured)
    picked = depth.REPLAY.entries(scores)
    incumbent = picked.loc[picked.verdict.eq("SHORT")]
    nominees = depth.nominate(scores, incumbent, include_second=False)
    plan = {"clocks": cross.RECORD(clocks, [*REF.CLOCK, "cohort"]),
            "forecasts": {name: cross.RECORD(nominees[name], depth.FIELDS) for name in ("registered", TEST)}}
    report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": hashes,
        "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "available_closed_hours": available,
        "scope": ("Test the highest price-down probability among the same-side candidates with raw score at least 52.5 "
                  "after the original strategy would have chosen an up-market SHORT at 55 or above. Exclude all four-hour "
                  "holds used in the main cross-section comparison, the previously sampled fresh calendar and other archived "
                  "funded vintages. Keep clock, costs, side and holding length identical for each pair. The rule was fixed "
                  "after the earlier discovery comparison.")}
    write_json(OUT, report)
    return report


def main():
    model, terms, blocked, hashes = source()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else seal(model, terms, blocked, hashes)
    plan = report["plan"]
    clocks = REF.PARSE(pd.DataFrame(plan["clocks"])).sort_values("timestamp")
    if (report["sources"] != hashes or any(report[key] != value for key, value in terms.items())
            or STUDY.proof_hash(plan) != report["seal_sha256"] or clocks.timestamp.shift(-1).lt(clocks.complete_at).any()
            or len(REF.TOP.balanced.without_overlap(clocks, blocked)) != len(clocks)):
        raise ValueError("The fixed confirmation must not share earlier candidate holding windows")
    expected = REF.PARSE(pd.DataFrame(plan["forecasts"]["registered"]))
    frozen = {**report, "plan": plan["forecasts"], "seal_sha256": STUDY.proof_hash(plan["forecasts"])}
    choices = depth.validate(frozen, terms, hashes, expected)
    if (not expected.verdict.eq("SHORT").all() or not expected.market_regime.eq("up").all()
            or not expected.signal_at.isin(clocks.signal_at).all()):
        raise ValueError("Use only the previously sealed up-market SHORT confirmation")
    previous = report.get("new_exact_receipts", [])
    receipts, coverage, new = cross.depth.price_plans(report, choices, previous, all_choices=True, cache=CACHE)
    paired = depth.price_choices(choices, receipts)
    proof = {"reserved_clocks": len(clocks), "compared": depth.compare(paired["registered"], paired[TEST])}
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
        "funding_coverage": coverage, "new_exact_receipts": [*previous, *new], "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof)})
    result = proof["compared"]
    print("Exact pairs", result["trial"]["n"], "wins", result["fixed"]["wins"], result["trial"]["wins"],
          "actual directions", result["fixed_physical_hits"], result["trial_physical_hits"],
          "net delta", round(result["net_delta_pct_points"], 3), "passes", result["passes"], flush=True)


if __name__ == "__main__":
    main()
