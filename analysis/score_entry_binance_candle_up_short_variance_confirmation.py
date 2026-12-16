"""Reprice the frozen up-market short volatility guard on unused post-selection clocks."""

from hashlib import sha256
import json

import pandas as pd
from threadpoolctl import threadpool_limits

import register_binance_cross_section_paper as registration
import score_entry_binance_candle_adverse_semivariance as discovery
from score_entry_net_policy_audit import TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, REPLAY, refit = discovery.REF, discovery.STUDY, discovery.REPLAY, discovery.refit
CROSS = refit.cross
OUT = discovery.OUT.with_stem("score_entry_binance_candle_up_short_variance_confirmation")
CACHE = OUT.parent / ".cache/binance_up_short_variance_confirmation_receipts.json"
COHORT = "up_short_volatility_guard_post_selection"
ARM = discovery.SYMMETRIC
LIMIT = 220


def source(terms, base):
    raw = discovery.OUT.read_bytes()
    prior = json.loads(raw)
    if (prior["status"] != "historical_validation" or any(prior[key] != val for key, val in terms.items())
            or STUDY.proof_hash(prior["evidence"]) != prior["evidence_sha256"]
            or STUDY.proof_hash(prior["plan"]) != prior["seal_sha256"]):
        raise ValueError("The confirmation needs the earlier sealed discovery report on the same costs")
    replay = prior["evidence"]["chronological_six_hours"]
    chosen = [row for row in replay["transitions"] if row["regime"] == "up" and row["side"] == "SHORT"
              and row["status"] == "awaiting_confirmation" and row["rule"]["model"] == ARM]
    if len(chosen) != 1 or replay["positions"]["paid"]["n"]:
        raise ValueError("Confirm exactly the earlier frozen upswing short hypothesis")
    rule = chosen[0]["rule"]
    if rule["cut"] != TARGET:
        raise ValueError("The frozen rule must use the 55-point floor shared by the matched comparison")
    lock = {"floor": rule["cut"], "risk_ceiling": prior["risk_cutoffs"][ARM], "chosen_at": rule["trained_at_kst"]}
    excluded = [base[REF.WINDOW]]
    sources = {discovery.OUT.name: sha256(raw).hexdigest()}
    for archive in discovery.ordered.TRANSFER_ARCHIVES.values():
        material = archive.read_bytes()
        if sha256(material).hexdigest() != prior["sources"][archive.name]:
            raise ValueError("Keep all earlier external market clocks out of this confirmation")
        clocks = REF.PARSE(pd.DataFrame(json.loads(material)["plan"]["clocks"]))
        excluded.append(clocks[REF.WINDOW])
        sources[archive.name] = sha256(material).hexdigest()
    blocked = pd.concat(excluded, ignore_index=True).drop_duplicates().sort_values(REF.WINDOW, ignore_index=True)
    return lock, sources, blocked, prior


def eligible_clocks(market, boundary, observed):
    eligible = market.loc[(market.index > boundary) & market.market_state.eq("up"), "market_state"]
    clocks = eligible.rename("market_regime").rename_axis("signal_at").reset_index()
    clocks = clocks.assign(timestamp=clocks.signal_at + STUDY.ROTATION.ENTRY,
                           block_start=clocks.signal_at.dt.to_period("M").dt.start_time)
    clocks["complete_at"] = clocks.timestamp + STUDY.ROTATION.HOLD
    return clocks.loc[(clocks.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(observed)]


def quote_nominees(known, terms, lock, prior, clocks, market):
    boundary = pd.Timestamp(lock["chosen_at"])
    features = STUDY.FRESH.score_features(clocks.iloc[:0].assign(contract=""), clocks[REF.CLOCK],
                                         since=boundary, supplemental=CROSS.measurements)
    panel = CROSS.design(features, market)
    model = registration.load()
    if model["metadata"]["parent_revision"] != terms["revision"]:
        raise ValueError("The quote plan needs the same original forecast model")
    with threadpool_limits(limits=2):
        scored = CROSS.rate_candidates(model["raw_models"], panel)
        original = REPLAY.entries(scored, cut=0.)
        original = original.loc[original.verdict.eq("SHORT")].copy()
        anchor = original.probability.div(original.price_down_probability)
        if not anchor.between(0., 1.).all():
            raise ValueError("The raw cost estimate must agree with the nominated price direction")
        original = REPLAY.attach_prior(original.assign(original_hurdle=anchor))
        cost = discovery.forecast_control(known, original, REF.START)
        baseline = REPLAY.entries(cost, cut=lock["floor"]).reset_index(drop=True).assign(cohort=clocks.cohort.iloc[0])
        historical = discovery.attach(discovery.chronological_cost_scores(known))
        masked = discovery.attach(baseline)
        predictions, audit = discovery.rate(historical, masked)
    if any(prior["final_fit"][key] != audit[key] for key in ("training_candidates", "training_severe_losses")):
        raise ValueError("Use exactly the same 2025 receipts that trained the original risk model")
    return predictions[ARM], audit


def freeze(known, terms, lock, sources, blocked, prior):
    observed = kst_now()
    boundary = pd.Timestamp(lock["chosen_at"])
    market = STUDY.PAYOFF.funded.market_history(observed, start=CROSS.VALIDATION)
    ready = eligible_clocks(market, boundary, observed)
    chosen, counts = REF.TOP.balanced.sample_clocks(ready, blocked, per_state=LIMIT, salt=COHORT)
    clocks = ready.loc[ready.signal_at.isin(chosen), REF.CLOCK].assign(cohort=COHORT)
    print("Reserved", len(clocks), "from", counts["up"], "previously unused up-market hours", flush=True)
    held, audit = quote_nominees(known, terms, lock, prior, clocks, market)
    plan = {"clocks": CROSS.RECORD(clocks, [*REF.CLOCK, "cohort"]),
            "offered": CROSS.RECORD(held, [*CROSS.FIELDS, "risk", *discovery.FEATURES])}
    report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": observed.isoformat(), "sources": sources,
              "lock": lock, "history": audit, "available_hours": counts["up"], "plan": plan,
              "seal_sha256": STUDY.proof_hash(plan), "blocked_sha256": STUDY.proof_hash(CROSS.RECORD(blocked, REF.WINDOW))}
    write_json(OUT, report)
    return report


def affordable_trades(offers, prices):
    quoted = offers.merge(prices, on=REF.KEYS, how="left", validate="one_to_one")
    full = quoted.dropna(subset=["short_net_pct", "long_net_pct", "price_sign"])
    return full.assign(net_pct=full.short_net_pct, direction_hit=full.price_sign.lt(0.))


def evaluate(full, lock):
    guarded = full.loc[full.risk.le(lock["risk_ceiling"])]
    return {"complete_funded": len(full), "guard_unverified": int(full.risk.isna().sum()),
            "baseline": observed_target(full.net_pct), "guarded": observed_target(guarded.net_pct),
            "matched": discovery.comparison(full, guarded)}


def main():
    known, initial, terms, sources = discovery.ordered.archived.inputs()
    lock, hashes, blocked, prior = source(terms, initial)
    hashes.update(sources)
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else freeze(known, terms, lock, hashes, blocked, prior)
    plan = report["plan"]
    clocks = REF.PARSE(pd.DataFrame(plan["clocks"])).sort_values("timestamp")
    if (report["sources"] != hashes or report["lock"] != lock
            or any(report[key] != val for key, val in terms.items()) or report["seal_sha256"] != STUDY.proof_hash(plan)
            or report["blocked_sha256"] != STUDY.proof_hash(CROSS.RECORD(blocked, REF.WINDOW))
            or clocks.timestamp.shift(-1).lt(clocks.complete_at).any()
            or len(REF.TOP.balanced.without_overlap(clocks, blocked)) != len(clocks)):
        raise ValueError("The same post-lock non-overlapping market clocks and frozen policy are required")
    offers = REF.PARSE(pd.DataFrame(plan["offered"]))
    if (not offers.signal_at.isin(clocks.signal_at).all() or not offers.signal_at.gt(pd.Timestamp(lock["chosen_at"])).all()
            or not offers.market_regime.eq("up").all() or not offers.verdict.eq("SHORT").all()
            or not offers.probability.ge(lock["floor"]).all()):
        raise ValueError("The confirmation requires only eligible upswing shorts after the selection time")
    carried = report.get("new_exact_receipts", [])
    prices, coverage, additional = CROSS.depth.price_plans(report, {COHORT: offers}, carried, all_choices=True, cache=CACHE)
    full = affordable_trades(offers, prices)
    evaluated = evaluate(full, lock)
    matched = evaluated["matched"]
    proof = {"reserved_clocks": len(clocks), "eligible_shorts": len(offers), **evaluated,
             "confirmation_passed": bool(not coverage["missing_exact"] and matched.get("passes_with_contract_concentration_check")
                                         and matched["severe_losses_avoided"] > 0)}
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
        "funding_coverage": coverage, "new_exact_receipts": [*carried, *additional],
        "evidence": proof, "evidence_sha256": STUDY.proof_hash(proof),
        "scope": "Test the single previously selected short rule with its original risk model, score floor and risk cap. "
                 "Reserve post-selection up-market clocks outside the main discovery and both archived transfers. "
                 "Freeze the registered nominee and both entry decisions before looking up exact four-hour net payoffs. "
                 "Evaluate the same contracts, execution costs and funded quotes. This remains a historical confirmation."})
    print("Priced", len(full), "of", len(offers), "shorts; guarded", proof["guarded"], "pass", proof["confirmation_passed"], flush=True)


if __name__ == "__main__":
    main()
