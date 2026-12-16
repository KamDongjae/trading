"""Check every remaining eligible hour for the fixed upswing short volatility guard."""

from hashlib import sha256
import json

import pandas as pd

import score_entry_binance_candle_up_short_variance_confirmation as confirmed
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


REF, STUDY, CROSS = confirmed.REF, confirmed.STUDY, confirmed.CROSS
OUT = confirmed.OUT.with_stem("score_entry_binance_candle_up_short_variance_extension")
CACHE = OUT.parent / ".cache/binance_up_short_variance_extension_receipts.json"
COHORT = "up_short_variance_all_remaining_hours"
FIELDS = [*CROSS.FIELDS, "risk", *confirmed.discovery.FEATURES]


def earlier_quotes(terms, lock, sources):
    blob = confirmed.OUT.read_bytes()
    prior = json.loads(blob)
    if (prior["status"] != "historical_validation" or prior["lock"] != lock or prior["sources"] != sources
            or any(prior[key] != value for key, value in terms.items())
            or STUDY.proof_hash(prior["plan"]) != prior["seal_sha256"]
            or STUDY.proof_hash(prior["evidence"]) != prior["evidence_sha256"] or prior["funding_coverage"]["missing_exact"]):
        raise ValueError("Preserve the first completed confirmation and its unchanged forecasts")
    return prior, {**sources, confirmed.OUT.name: sha256(blob).hexdigest()}


def nonoverlap(rows):
    selected, next_entry = [], pd.Timestamp.min
    for row in rows.sort_values(["timestamp", "contract"]).itertuples():
        if row.timestamp >= next_entry:
            selected.append(row.Index)
            next_entry = row.complete_at
    return rows.loc[selected]


def freeze(known, terms, lock, sources, blocked, discovery, first):
    observed = pd.Timestamp(first["observed_at_kst"])
    market = STUDY.PAYOFF.funded.market_history(observed.to_pydatetime(), start=CROSS.VALIDATION)
    ready = confirmed.eligible_clocks(market, pd.Timestamp(lock["chosen_at"]), observed)
    calendar = REF.TOP.balanced.without_overlap(ready, blocked)[REF.CLOCK].assign(cohort=COHORT)
    print("Scoring every remaining non-discovery up-market hour:", len(calendar), flush=True)
    eligible, audit = confirmed.quote_nominees(known, terms, lock, discovery, calendar, market)
    selected = nonoverlap(eligible)
    print("Unquoted shorts at the fixed floor:", len(eligible), "; chronological non-overlapping positions:", len(selected), flush=True)
    plan = {"clocks": CROSS.RECORD(calendar, [*REF.CLOCK, "cohort"]), "eligible": CROSS.RECORD(eligible, FIELDS),
            "new_offers": CROSS.RECORD(selected, FIELDS)}
    report = {**terms, "status": "sealed_before_pricing", "observed_at_kst": kst_now().isoformat(),
              "original_calendar_cutoff_kst": first["observed_at_kst"], "lock": lock, "sources": sources, "history": audit,
              "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "blocked_sha256": STUDY.proof_hash(CROSS.RECORD(blocked, REF.WINDOW))}
    write_json(OUT, report)
    return report


def main():
    known, original, terms, sources = confirmed.discovery.ordered.archived.inputs()
    lock, links, blocked, discovery = confirmed.source(terms, original)
    first, hashes = earlier_quotes(terms, lock, {**links, **sources})
    initial = REF.PARSE(pd.DataFrame(first["plan"]["offered"]))
    blocked = pd.concat([blocked, initial[REF.WINDOW]], ignore_index=True).drop_duplicates().sort_values(REF.WINDOW, ignore_index=True)
    report = json.loads(OUT.read_bytes()) if OUT.is_file() else freeze(known, terms, lock, hashes, blocked, discovery, first)
    plan = report["plan"]
    calendar = REF.PARSE(pd.DataFrame(plan["clocks"]))
    eligible = REF.PARSE(pd.DataFrame(plan["eligible"], columns=FIELDS))
    offers = REF.PARSE(pd.DataFrame(plan["new_offers"], columns=FIELDS))
    if (report["sources"] != hashes or report["lock"] != lock or report["original_calendar_cutoff_kst"] != first["observed_at_kst"]
            or any(report[key] != value for key, value in terms.items()) or report["seal_sha256"] != STUDY.proof_hash(plan)
            or report["blocked_sha256"] != STUDY.proof_hash(CROSS.RECORD(blocked, REF.WINDOW))
            or len(REF.TOP.balanced.without_overlap(calendar, blocked)) != len(calendar)
            or not calendar.signal_at.gt(pd.Timestamp(lock["chosen_at"])).all()
            or not (calendar.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(pd.Timestamp(first["observed_at_kst"])).all()
            or not eligible.signal_at.isin(calendar.signal_at).all() or not eligible.market_regime.eq("up").all()
            or not eligible.verdict.eq("SHORT").all() or not eligible.probability.ge(lock["floor"]).all()
            or STUDY.proof_hash(CROSS.RECORD(nonoverlap(eligible), FIELDS)) != STUDY.proof_hash(plan["new_offers"])):
        raise ValueError("The original price-independent booking and settlement cutoff must stay frozen")
    prior_quotes = first["new_exact_receipts"]
    carried = report.get("new_exact_receipts", [])
    combined = pd.concat([initial, offers], ignore_index=True)
    if combined.duplicated(REF.KEYS).any():
        raise ValueError("The old and expanded samples must contain distinct positions")
    prices, coverage, new = CROSS.depth.price_plans(report, {COHORT: combined}, [*prior_quotes, *carried],
                                                   all_choices=True, cache=CACHE)
    priced = confirmed.affordable_trades(combined, prices)
    supplemental = priced.loc[priced.cohort.eq(COHORT)]
    combined_result = confirmed.evaluate(priced, lock)
    matched = combined_result["matched"]
    proof = {"remaining_market_hours": len(calendar), "eligible_before_booking": len(eligible),
             "initial_positions": len(initial), "new_positions": len(offers), "updated_combined": combined_result,
             "supplement_only": confirmed.evaluate(supplemental, lock),
             "confirmation_passed": bool(not coverage["missing_exact"] and matched.get("passes_with_contract_concentration_check")
                                         and matched["severe_losses_avoided"] > 0)}
    write_json(OUT, {**report, "status": "incomplete_pricing" if coverage["missing_exact"] else "historical_validation",
        "funding_coverage": coverage, "new_exact_receipts": [*carried, *new], "evidence": proof,
        "evidence_sha256": STUDY.proof_hash(proof),
        "scope": "Expand the previous confirmation by scoring every remaining admissible up-market hour through the original "
                 "settlement cutoff. Exclude all previously used discovery windows and the four already priced positions. "
                 "Rank the original contract at each hour, hold the cost score and risk cap fixed, and retain non-overlapping "
                 "opportunities in arrival order. Keep prior receipts and report the new positions separately as well as in the union. "
                 "The second batch increases coverage of the historical calendar while keeping identical funded execution settings."})
    print("Combined positions:", len(priced), "; later batch positions:", len(supplemental), "; guarded:",
          combined_result["guarded"], "; passes:", proof["confirmation_passed"], flush=True)


if __name__ == "__main__":
    main()
