"""Test whether range-market shorts transfer between separately funded years."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_admission_walk as admission
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now, observed_target
from simulation_review import write_json


REF, STUDY, cross = admission.REF, admission.STUDY, admission.cross
BASE, history = admission.rank.BASE, admission.rank.BASE.history
OUT = cross.OUT.with_stem("score_entry_binance_candle_range_short_transfer")
CACHE = OUT.parent / ".cache/binance_range_short_transfer_receipts.json"
CUTS = (.45, .475, .50, .525, .55, .575, .60)
MARKET_FIELDS = ("market_change_1h", "market_change_4h", "breadth_change_4h", "avg_atr")
METHODS = ("contract_only", "with_market_pressure")


def eligible(rows):
    return rows.loc[rows.market_regime.eq("range") & rows.verdict.eq("SHORT") & rows.probability.ge(CUTS[0])]


def source_plan():
    later, _, terms, hashes = admission.sources()
    material = history.OUT.read_bytes()
    original = json.loads(material)
    if original["status"] != "settled" or any(original[key] != value for key, value in terms.items()):
        raise ValueError("Match the original 2024-fit nominees and their fixed execution settings")
    earlier = eligible(history.check_plan(original)["SHORT"]).sort_values("signal_at")
    later = eligible(later).sort_values("signal_at")
    if (not earlier.signal_at.is_unique or not later.signal_at.is_unique
            or earlier.timestamp.shift(-1).lt(earlier.complete_at).any()
            or later.timestamp.shift(-1).lt(later.complete_at).any()
            or not (earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START).all()
            or not later.signal_at.ge(REF.START).all()):
        raise ValueError("Reserve one range short per four-hour window and separate the two years")
    lower = admission.rank.nomination.receipts
    reused = json.loads(lower.OUT.read_bytes())
    *_, lower_sources, lower_terms = lower.archived_inputs()
    if (reused["status"] != "settled" or reused["sources"] != lower_sources or lower_terms != terms
            or STUDY.proof_hash(reused["plan"]) != reused["seal_sha256"]):
        raise ValueError("Use the earlier sealed low-score receipts at the same cost")
    archives = admission.rank.source_reports()[0]
    extra = (admission.rank.OUT, admission.extension.OUT, lower.OUT)
    blobs = {path.name: path.read_bytes() for path in extra}
    history_receipts = lower.distinct_receipts(*archives, *(json.loads(blob) for blob in blobs.values()))
    source_hashes = {**hashes, "cross_section_2025_exact_sha256": sha256(material).hexdigest(),
                     **{name: sha256(blob).hexdigest() for name, blob in blobs.items()}}
    return earlier, later, history_receipts, terms, source_hashes


def price_earlier(offers, receipts, terms, hashes):
    plan = cross.RECORD(offers, cross.FIELDS)
    digest = STUDY.proof_hash(plan)
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if (report["sources"] != hashes or report["seal_sha256"] != digest
                or STUDY.proof_hash(report["plan_2025"]) != digest or report["cuts"] != list(CUTS)):
            raise ValueError("Use the same preselected contracts, score floors and sources across attempts")
    else:
        report = {**terms, "sources": hashes, "observed_at_kst": kst_now().isoformat(), "status": "sealed_before_pricing",
                  "seal_sha256": digest, "plan_2025": plan, "cuts": list(CUTS)}
        write_json(OUT, report)
    if report.get("status") == "historical_validation":
        prices = cross.depth.leaders.receipt_rows([*receipts, *report["new_exact_receipts"]])
        return report, admission.rank.nomination.settle_choices(offers, prices)
    prices, coverage, exact = cross.depth.price_plans(report, {"range_short_2025": offers}, receipts,
                                                     all_choices=True, cache=CACHE)
    report = {**report, "status": "priced" if not coverage["missing_exact"] else "incomplete_pricing",
              "funding_coverage": coverage, "new_exact_receipts": exact}
    write_json(OUT, report)
    if coverage["missing_exact"]:
        raise ValueError("Wait for exact receipts for every reserved candidate before ranking the scores")
    return report, admission.rank.nomination.settle_choices(offers, prices)


def pressure_inputs(rows, with_volatility):
    contract = BASE.design(rows, with_volatility)
    scale = rows.avg_atr.clip(lower=.25)
    return np.column_stack([contract, np.tanh(rows.market_change_1h / scale),
                            np.tanh((rows.market_change_1h - .25 * rows.market_change_4h) / scale),
                            rows.breadth_change_4h.clip(-1., 1.)])


def recent_price_scores(fixed, offered, locked_at, method):
    paid = fixed.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    if (not paid.lt(locked_at).all() or not offered.signal_at.ge(locked_at).all()
            or len(fixed) < MIN_CALIBRATION or fixed.direction_hit.sum() < MIN_CALIBRATION):
        raise ValueError("A range-specific model needs earlier exact settlements and sufficient price hits")
    nonflat = fixed.loc[fixed.price_sign.ne(0.)]
    short_given_move = nonflat.price_down_probability / (nonflat.price_up_probability + nonflat.price_down_probability)
    design = pressure_inputs if method == "with_market_pressure" else BASE.design
    price = BASE.regularized_adjustment(nonflat.assign(short_given_move=short_given_move), nonflat.price_sign.lt(0.),
                                         "short_given_move", True, design_matrix=design)
    down = nonflat.loc[nonflat.price_sign.lt(0.)]
    cost = BASE.regularized_adjustment(down, down.short_net_pct.gt(0.), "original_hurdle", True, design_matrix=design)
    features = design(offered, True)
    movement = offered.price_up_probability + offered.price_down_probability
    conditional_short = expit(logit((offered.price_down_probability / movement).clip(1.e-4, 1. - 1.e-4)) + features @ price)
    clears_cost = expit(logit(offered.original_hurdle.clip(1.e-4, 1. - 1.e-4)) + features @ cost)
    strength = movement * (2. * conditional_short - 1.)
    keep_short = strength.gt(0.)
    score = movement * conditional_short * clears_cost
    rated = offered.assign(fixed_score=offered.probability, fixed_net=offered.short_net_pct, fixed_side="SHORT",
                           trial_net=offered.short_net_pct, score_valid=keep_short, signed_short_strength=strength,
                           probability=score.where(keep_short, -1.), fill_at=offered.timestamp)
    return rated, {"locked_at_kst": locked_at.isoformat(), "last_training_settlement_kst": paid.max().isoformat(),
                   "training_contracts": len(fixed)}


def run_earlier(earlier, method):
    scored, locks = [], []
    ready = earlier.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    for month, offered in earlier.groupby("block_start"):
        train = earlier.loc[ready.lt(month)]
        if len(train) >= MIN_CALIBRATION and train.direction_hit.sum() >= MIN_CALIBRATION:
            predicted, lock = recent_price_scores(train, offered, month, method)
            scored.append(predicted)
            locks.append(lock)
    return pd.concat(scored).sort_values("signal_at"), locks


def evaluate(rows, cut):
    held = history.evaluate(rows, "SHORT", cut)
    records = cross.RECORD(rows, admission.FIELDS)
    matched = admission.policy.matched_trade_outcomes(records, cut)
    omissions = matched["omit_each_month"].values()
    passes = (held["passes"] and matched["positions_per_arm"] >= MIN_CALIBRATION and len(omissions) >= admission.MIN_CONFIRMATION_MONTHS
              and all(row["net_delta_pct_points"] > 0. and row["losses_avoided"] > 0 for row in omissions))
    return {**held, "equal_counts_by_month_vs_raw_55": matched, "passes_comparison": bool(passes)}


def direction_summary(rows):
    control = rows.price_down_probability.gt(rows.price_up_probability)
    revised = rows.signed_short_strength.gt(0.)
    down = rows.price_sign.lt(0.)
    hits = lambda side: int((side.eq(down) & rows.price_sign.ne(0.)).sum())
    return {"contracts": len(rows), "raw_direction_hits": hits(control), "revised_direction_hits": hits(revised),
            "upward_overrides": int((~revised).sum())}


def adaptive_replay(earlier, later, variants):
    raw = pd.concat([earlier.assign(cohort="exact_2025"), later.assign(cohort="held_2026")], ignore_index=True)
    raw = raw.assign(fixed_score=raw.probability, fixed_net=raw.short_net_pct, trial_net=raw.short_net_pct,
                     fixed_side="SHORT", score_valid=True, fill_at=raw.timestamp)
    frames = {"raw_score": raw}
    for method, (walked, frozen) in variants.items():
        frames[method] = pd.concat([walked.assign(cohort="exact_2025"), frozen.assign(cohort="held_2026")], ignore_index=True)
    prepared = {name: {("all", "range", "SHORT"): cross.RECORD(rows.sort_values("signal_at"), admission.FIELDS)}
                for name, rows in frames.items()}
    return admission.observe(prepared, "held_2026", cross_calendar=False)


def main():
    earlier, later, receipts, terms, hashes = source_plan()
    report, priced = price_earlier(earlier, receipts, terms, hashes)
    if priced[["short_net_pct", "price_sign"]].isna().any(axis=None):
        raise ValueError("Coverage and exact minute outcomes must agree")
    features = STUDY.FRESH.score_features(earlier, earlier.iloc[:0][REF.CLOCK], since=cross.VALIDATION)
    priced = priced.merge(features[[*REF.KEYS, *BASE.TECHNICAL]], on=REF.KEYS, validate="one_to_one", how="left")
    if not np.isfinite(priced[list(BASE.TECHNICAL)]).all(axis=None):
        raise ValueError("Calibration requires the original closed-candle inputs for every earlier trade")
    market = STUDY.PAYOFF.funded.market_history(pd.Timestamp(kst_now()), start=cross.VALIDATION)
    prior, held = (rows.join(market[["market_state", *MARKET_FIELDS]], on="signal_at", validate="many_to_one")
                   for rows in (priced, later))
    context = pd.concat([prior, held])
    if not context.market_state.eq("range").all() or not np.isfinite(context[list(MARKET_FIELDS)]).all(axis=None):
        raise ValueError("Use only the same closed market regime and breadth data available before the recorded signal")
    alternatives, reviews, rankings = {}, {}, []
    with threadpool_limits(limits=2):
        for method in METHODS:
            walked, locks = run_earlier(prior, method)
            earlier_results = {f"{cut:.3f}": evaluate(walked, cut) for cut in CUTS}
            for floor, result in earlier_results.items():
                if result["passes_comparison"]:
                    matched = result["equal_counts_by_month_vs_raw_55"]
                    rankings.append((matched["positions_per_arm"], matched["net_delta_pct_points"], method, floor))
            frozen, lock = recent_price_scores(prior, held, REF.START, method)
            alternatives[method] = (walked, frozen)
            reviews[method] = {"walked_2025": earlier_results,
                               "frozen_2026_diagnostic_only": {f"{cut:.3f}": evaluate(frozen, cut) for cut in CUTS},
                               "direction_2025": direction_summary(walked), "direction_2026": direction_summary(frozen),
                               "training": [*locks, lock]}
    raw = {name: {f"{cut:.3f}": history.evaluate(rows, "SHORT", cut) for cut in CUTS}
           for name, rows in (("2025", priced), ("2026", later))}
    candidate = None
    if rankings:
        _, _, method, floor = max(rankings)
        candidate = {"method": method, "floor": float(floor), "confirmation": reviews[method]["frozen_2026_diagnostic_only"][floor]}
    context_hash = STUDY.proof_hash(cross.RECORD(context.sort_values("signal_at"), [*REF.KEYS, *MARKET_FIELDS]))
    evidence = {"raw_floors": raw, "recalibrated": reviews, "earlier_candidate": candidate,
                "market_context_sha256": context_hash, "adaptive_2026": adaptive_replay(priced, later, alternatives)}
    output = {**report, "status": "historical_validation", "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Range SHORT on the same raw contract selector and costs across separately matured years. Reconstruct the "
                       "direction and funded-cost score on earlier receipts only. Choose a candidate from the 2025 chronological walk "
                       "before quoting its 2026 result. Check whether adding closed-hour breadth and market pressure helps. "
                       "Other 2026 floors are diagnostics. Compare by equal monthly trade counts and require profitability, real win "
                       "rate, month and trade omissions. Replay six-hour reviews using only prior exact outcomes and later confirmation."}
    write_json(OUT, output)
    print("Earlier/later exact", len(priced), len(later), "earlier selected cutoff", candidate, flush=True)
    print("Frozen directional evidence", {key: row["direction_2026"] for key, row in reviews.items()},
          "six-hour admissions", evidence["adaptive_2026"]["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    main()
