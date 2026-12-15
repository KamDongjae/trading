"""Seal a BTC reranking of same-side Binance contracts before pricing replacements."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_btc_payoff_holdout as holdout
import score_entry_binance_candle_funded_calibrated_pair_selection as pairs
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


OUT = holdout.OUT.with_stem("score_entry_binance_candle_funded_btc_contract_selection")
CACHE = OUT.parent / ".cache/binance_btc_contract_selection_receipts.json"
TRANSFER, FRESH, MODEL = holdout.TRANSFER, holdout.FRESH, holdout.model
FIELDS = [*holdout.FIELDS, "original_side_probability", "shortlist_rank"]
SHORTLIST = 3
KEYS = ["signal_at", "contract"]


def shortlist(scores, original):
    reference = original[["signal_at", "contract", "verdict"]].rename(columns={"contract": "incumbent", "verdict": "chosen_side"})
    ranked = scores.merge(reference, on="signal_at", validate="many_to_one")
    p = ranked.p_calibrated_long.where(ranked.chosen_side.eq("LONG"), ranked.p_calibrated_short)
    ranked = ranked.assign(original_side_probability=p, preferred=ranked.contract.eq(ranked.incumbent))
    ranked = ranked.sort_values(["signal_at", "original_side_probability", "preferred", "contract"], ascending=[True, False, False, True])
    ranked["shortlist_rank"] = ranked.groupby("signal_at", sort=False).cumcount() + 1
    top = ranked.loc[ranked.shortlist_rank.eq(1)].set_index("signal_at").contract
    if not top.equals(original.set_index("signal_at").contract.sort_index()):
        raise ValueError("The directional shortlist must reproduce the earlier highest original score on every clock")
    kept = ranked.loc[ranked.shortlist_rank.le(SHORTLIST)]
    return kept.assign(verdict=kept.chosen_side, original_side=kept.chosen_side, cohort=holdout.COHORT)


def forecast(rows, archive, published):
    observed, missing = MODEL.btc.attach(rows)
    probability, sizes, proof = MODEL.fit(archive, holdout.CUTOFF)
    groups = []
    for _, group in observed.groupby("shortlist_rank"):
        groups.append(MODEL.predict(group, probability, sizes)[MODEL.SIZE_CONTROL])
    estimates = pd.concat(groups, ignore_index=True)
    frozen = published["prior_magnitude_fit"]["frozen"][holdout.CUTOFF.isoformat()]
    if not proof["last_settled_fit_kst"] < holdout.CUTOFF.isoformat() or not frozen["last_settled_fit_kst"] < holdout.CUTOFF.isoformat():
        raise ValueError("The contract reranking must use only the historical locked model")
    factors = {key: v["factor"] for key, v in frozen["ratios"].items()}
    context = estimates.market_regime + "/" + estimates.verdict
    gain = estimates.expected_gain * (context + "/gain").map(factors)
    loss = estimates.expected_loss * (context + "/loss").map(factors)
    ranked = estimates.assign(expected_gain=gain, expected_loss=loss,
                              payoff_estimate=estimates.probability * gain - (1. - estimates.probability) * loss)
    if ranked[["probability", "payoff_estimate"]].isna().any(axis=None):
        raise ValueError("A replacement choice requires complete frozen scores before settlement")
    return ranked, {**proof, "shortlisted_contract_clocks": len(rows), "missing_btc_history": len(missing)}


def choose(ranked, incumbent):
    incumbent = incumbent.sort_values("signal_at")
    available = ranked.loc[ranked.signal_at.isin(incumbent.signal_at)]
    by_score = available.sort_values(["signal_at", "probability", "shortlist_rank", "contract"], ascending=[True, False, True, True])
    strongest = by_score.drop_duplicates("signal_at")
    qualified = strongest.loc[strongest.probability.ge(TARGET)]
    profitable = by_score.loc[by_score.probability.ge(TARGET) & by_score.payoff_estimate.gt(0.)]
    by_payoff = profitable.sort_values(["signal_at", "payoff_estimate", "probability", "shortlist_rank", "contract"],
                                       ascending=[True, False, False, True, True]).drop_duplicates("signal_at")
    return {"incumbent": incumbent, "highest_btc_score_diagnostic": strongest,
            "highest_btc_score_at_55": qualified, "highest_positive_payoff_at_55": by_payoff}


def prepare(original, prior_hash):
    expected = original["sealed"]["above_55"] + original["sealed"]["below_55"]
    if (original["status"] != "settled" or TRANSFER.proof_hash(original["sealed"]) != original["seal_sha256"]
            or len(expected) != original["funding_coverage"]["exact_funding"]):
        raise ValueError("Replacement validation requires the original sealed and exactly funded clocks")
    fixed = TRANSFER.CALIBRATION.history.intervals(pd.DataFrame(expected)).sort_values("signal_at")
    tape, settings, references, _, btc_proof = MODEL.inputs()
    prior_payoff = MODEL.OUT.read_bytes()
    published = json.loads(prior_payoff)
    _, plan, execution = pairs.inputs(pairs.paper.PLAN)
    if (sha256(prior_payoff).hexdigest() != original["prior_btc_payoff_report_sha256"] or published["btc_report_sha256"] != btc_proof
            or published["sources"] != references or any(settings[k] != original[k] or execution[k] != original[k] for k in pairs.TIMINGS)):
        raise ValueError("The reranking must preserve the earlier model revision, entry timing, and costs")
    wide = fixed[["signal_at", "timestamp", "complete_at", "block_start", "market_regime"]]
    features = FRESH.score_features(tape.iloc[:0], wide, supplemental=MODEL.payoff.tails, include_turnover=True)
    features = features.assign(origin=TRANSFER.ORIGIN.LIQUID, long_net=np.nan, short_net=np.nan)
    with threadpool_limits(limits=1):
        scores = TRANSFER.fixed_calibration(TRANSFER.PAYOFF.predict_bands(plan["payoff"], features), plan["calibration"])
        ranked, training = forecast(shortlist(scores, fixed), tape, published)
    incumbent = ranked.loc[ranked.shortlist_rank.eq(1)].sort_values("signal_at")
    fields = ["probability", "p_calibrated_long", "p_calibrated_short", "payoff_estimate"]
    if (not incumbent.signal_at.reset_index(drop=True).equals(fixed.signal_at.reset_index(drop=True))
            or not np.allclose(incumbent[fields], fixed[fields], rtol=0., atol=1e-10)):
        raise ValueError("The original BTC scores and expected payoffs must reproduce before alternative prices are read")
    arms = choose(ranked, incumbent)
    seal = {key: TRANSFER.settlement.records(rows, FIELDS) for key, rows in arms.items()}
    report = {**settings, "previous_holdout_sha256": prior_hash, "observed_at_kst": original["observed_at_kst"],
              "score_floor": TARGET, "shortlist_size": SHORTLIST, "training_cutoff_kst": holdout.CUTOFF.isoformat(),
              "coverage": {**training, "incumbent_clocks": len(incumbent), "clock_count_with_alternatives": int(
                  ranked.groupby("signal_at").size().gt(1).sum())},
              "status": "sealed_before_pricing", "sealed_arms": seal, "seal_sha256": TRANSFER.proof_hash(seal),
              "protocol": ("Limit alternatives to the three best original scores in the incumbent direction. Keep the original "
                           "historical clocks, direction, fill schedule and funding costs. Verify the original BTC scores then "
                           "seal alternative contracts before requesting new outcomes. The original contracts were already funded. "
                           "Report above-floor qualified alternatives separately from the full-clock ranking diagnostic.")}
    write_json(OUT, report)
    print("Sealed incumbent, diagnostic and two qualifying policy arms", {key: len(rows) for key, rows in arms.items()}, flush=True)
    return report


def compare(offers, incumbent):
    rows = incumbent.iloc[:0] if offers.empty else offers
    control = incumbent.loc[incumbent.signal_at.isin(rows.signal_at)]
    outcome = pairs.compare(control, rows, False)
    outcome["positive_net_at_55_after_omissions"] &= not outcome["below_fixed_score_floor"]
    compared = pd.concat([control, rows], ignore_index=True).drop_duplicates(KEYS)
    return {**outcome, "incumbent_below_55": int(control.probability.lt(TARGET).sum()),
            "paired_score_order": score_win_order(compared, "probability", ("signal_at", "verdict"))}


def settle(report, original, prior_hash):
    seal = report["sealed_arms"]
    if TRANSFER.proof_hash(seal) != report["seal_sha256"] or report["previous_holdout_sha256"] != prior_hash:
        raise ValueError("Replacement settlement requires the original portfolio and the exact sealed choices")
    old = TRANSFER.CALIBRATION.history.intervals(pd.DataFrame(original["settled_orders"]))
    receipts, coverage = pairs.prices(seal, old, CACHE, pd.Timestamp(report["observed_at_kst"]))

    def realized(rows):
        forecasts = TRANSFER.CALIBRATION.history.intervals(pd.DataFrame(rows, columns=FIELDS))
        exact = forecasts.join(receipts, on=KEYS, validate="one_to_one")
        return exact.assign(net_pct=exact.long_net_pct.where(exact.verdict.eq("LONG"), exact.short_net_pct))

    outcomes = {key: realized(rows) for key, rows in seal.items()}
    previous = outcomes["incumbent"]
    results = {}
    for key, rows in outcomes.items():
        if key == "incumbent":
            continue
        data = compare(rows, previous)
        results[key] = {**data, "by_regime": {state: compare(rows.loc[rows.market_regime.eq(state)], previous)
                                               for state in TRANSFER.CALIBRATION.STATES}}
        print(key, data["matched_funded_count"], data["changed_contract"], round(data["net_delta_pct"], 3), flush=True)
    write_json(OUT, {**report, "status": "settled" if coverage["planned_distinct_actions"] == coverage["exact_funding"] else "incomplete_funding_or_prices",
                     "funding_coverage": coverage, "results": results,
                     "settled_arms": {key: TRANSFER.settlement.records(rows, [*FIELDS, "net_pct", "long_net_pct", "short_net_pct", "long_funding_pct"])
                                      for key, rows in outcomes.items()}})


if __name__ == "__main__":
    source = holdout.OUT.read_bytes()
    original, digest = json.loads(source), sha256(source).hexdigest()
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else prepare(original, digest)
    settle(report, original, digest)
