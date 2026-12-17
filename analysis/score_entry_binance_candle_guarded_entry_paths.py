"""Audit losses on the already selected four-hour cost-consensus entries."""

import argparse
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_cross_section_confirmed_exits as protection
import score_entry_binance_candle_volatility_cost_clearance as clearance
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


REF, STUDY, REPLAY = clearance.REF, clearance.STUDY, clearance.REPLAY
EARLY, STOP = protection.EARLY, protection.STOP
OUT = clearance.OUT.with_stem("score_entry_binance_candle_guarded_entry_paths")
CACHE = OUT.parent / ".cache/binance_guarded_entry_path_events.json"
RECIPES = {key: protection.RECIPES[key] for key in (EARLY.FIXED, "resting_stop_8", "closed_3_of_5_below_minus_8")}
PROFIT_RECIPES = {EARLY.FIXED: {}, "take_5": EARLY.POLICIES["take_5"], "take_6": {"take": 6.},
                  "paper_trailing": protection.exits.trailing.POLICIES["paper_trailing"]}
KEYS = REF.KEYS
ENTRY_FIELDS = [*REF.CLOCK, "ticker", "contract", "verdict", "probability", "signed_strength", "net_pct", "price_sign"]


def load_book():
    _, held, terms, sources = clearance.archived.inputs()
    raw = clearance.OUT.read_bytes()
    forecasts = json.loads(raw)
    if (forecasts["status"] != "historical_validation" or STUDY.proof_hash(forecasts["plan"]) != forecasts["seal_sha256"]
            or STUDY.proof_hash(forecasts["evidence"]) != forecasts["evidence_sha256"]
            or any(forecasts[key] != value for key, value in terms.items())
            or (terms["fee_per_side"], terms["slippage_per_side"], terms["hold_minutes"]) != (STOP.FEE, STOP.SLIP, 240)):
        raise ValueError("Use the unchanged cost-consensus forecasts and four-hour execution terms")
    price_books = {"2026": held}
    for state, path in clearance.ordered.TRANSFER_ARCHIVES.items():
        _, priced, source = clearance.ordered.contract.transfer_book(held, terms, path, state)
        if forecasts["sources"][path.name] != source["source_sha256"]:
            raise ValueError("An external price calendar changed after the original comparison")
        price_books[f"{state}_transfer"] = priced
        sources[path.name] = source["source_sha256"]
    selected = []
    for calendar, priced in price_books.items():
        offers = pd.DataFrame(forecasts["plan"][calendar][clearance.GUARDED])
        offers["signal_at"] = pd.to_datetime(offers.signal_at, format="ISO8601")
        context = [*REF.CLOCK, "contract", "verdict", "ticker", "long_net_pct", "short_net_pct", "price_sign"]
        admitted = REPLAY.entries(offers).merge(priced[context], on=[*KEYS, "verdict"], validate="one_to_one", how="left")
        admitted = admitted.assign(net_pct=admitted.long_net_pct.where(admitted.verdict.eq("LONG"), admitted.short_net_pct))
        prior = forecasts["evidence"][calendar]["all"][clearance.GUARDED]["at_55"]["funded"]
        if (admitted[["ticker", "net_pct", "price_sign"]].isna().any(axis=None)
                or len(admitted) != prior["n"]
                or int(admitted.net_pct.gt(0.).sum()) != prior["wins"]
                or not np.isclose(admitted.net_pct.sum(), prior["sum_net_pct"], atol=1.e-9, rtol=0.)
                or not admitted.verdict.eq(np.where(admitted.signed_strength >= 0., "LONG", "SHORT")).all()):
            raise ValueError(f"The {calendar} cohort must reproduce its original admitted outcomes and directions")
        selected.append(admitted.assign(cohort=calendar, log_atr=0.))
    book = pd.concat(selected, ignore_index=True).sort_values("timestamp")
    if (book.duplicated(KEYS).any() or any(group.timestamp.shift(-1).lt(group.complete_at).any()
                                          for _, group in book.groupby("cohort"))):
        raise ValueError("Each comparison must have unique, non-overlapping four-hour positions")
    return EARLY.position_index(book), terms, {**sources, clearance.OUT.name: sha256(raw).hexdigest()}


def path_details(row, bars, minutes, exits):
    side = 1. if row.verdict == "LONG" else -1.
    price = STOP.net_at_price(bars[0, 0], bars[:, 3], side)
    first_breakeven = minutes[price > 0.]
    first_adverse = minutes[price <= -8.]
    checkpoints = {str(mark): float(price[np.searchsorted(minutes, mark, side="right") - 1]) for mark in (15, 30, 60, 120, 180)}
    return {"contract": row.contract, "signal_at": row.signal_at.isoformat(), "verdict": row.verdict,
            "4h_net_pct": row.net_pct, "4h_price_direction_correct": bool(row.price_sign == side),
            "4h_funding_pct": row.funding_pct, "close_net_of_fee_slippage": checkpoints,
            "best_traded_close_pct": float(price.max()), "worst_traded_close_pct": float(price.min()),
            "first_positive_close_minute": int(first_breakeven[0]) if len(first_breakeven) else None,
            "first_close_below_minus_8_minute": int(first_adverse[0]) if len(first_adverse) else None,
            "exits": {key: {"net_pct": float(result.net_pct), "minute": int(result.exit_minute),
                           "reason": result.exit_reason} for key, result in exits.items()}}


def evaluate(cohort, variants, paths):
    fixed = variants[EARLY.FIXED]
    scopes = {"all": cohort, **dict(clearance.ordered.refit.scopes(cohort))}
    report = {key: {recipe: protection.compare(rows, candidate, fixed) for recipe, candidate in variants.items()}
              for key, rows in scopes.items()}
    details = {}
    for key, row in cohort.iterrows():
        trades = {name: data.loc[key] for name, data in variants.items()}
        details[f"{row.signal_at.isoformat()}/{row.contract}"] = path_details(row, *paths[key], trades)
    return {"booked": len(cohort), "comparisons": report, "traded_paths": details}


def main(*, profit=False):
    booked, terms, sources = load_book()
    output = OUT.with_stem(f"{OUT.stem}_profit") if profit else OUT
    recipes = PROFIT_RECIPES if profit else RECIPES
    simulator = protection.exits.trailing.simulate if profit else protection.simulate
    plan = {name: clearance.ordered.refit.cross.RECORD(group, ENTRY_FIELDS)
            for name, group in booked.groupby("cohort")}
    sealed = {**terms, "status": "sealed_before_path_replay", "observed_at_kst": kst_now().isoformat(),
              "sources": sources, "recipes": recipes, "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
    if output.is_file():
        previous = json.loads(output.read_bytes())
        if any(previous[key] != sealed[key] for key in (*terms, "sources", "recipes", "plan", "seal_sha256")):
            raise ValueError("Keep the original nominees, receipts and fixed exit tests unchanged")
        sealed["observed_at_kst"] = previous["observed_at_kst"]
    else:
        write_json(output, sealed)
    observed = pd.Timestamp(sealed["observed_at_kst"])
    paths, coverage = STOP.brackets.minute_paths(booked, observed=observed)
    protection.seed_funding(booked, paths, observed, cache=CACHE)
    verified, payments, errors = protection.exits.verify_funding(booked, paths, observed, CACHE)
    results, audited = EARLY.funded_exits(verified.dropna(subset=["price_net_pct"]), paths, payments,
                                          policies=recipes, simulator=simulator)
    evidence = {name: evaluate(rows, results, paths) for name, rows in audited.groupby("cohort")}
    complete = len(audited) == len(booked) and not errors
    write_json(output, {**sealed, "status": "historical_validation" if complete else "incomplete_pricing",
        "minute_quote_coverage": coverage, "funding_errors": errors, "audited_positions": len(audited),
        "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
        "scope": "Reproduce every archived cost-consensus entry and its funded four-hour close. Inspect the path of "
                 "traded minute closes after entry. Compare the fixed exit rules on identical entries, "
                 "sizing, fees and four-hour booking slots. Early exit outcomes are a separate diagnostic; the fixed 4h "
                 "price direction and win rates use the original contractual horizon. Treat funding timing conservatively."})
    for calendar, review in evidence.items():
        print(calendar, f"{review['booked']}/{len(plan[calendar])} verified", flush=True)
        for name, result in review["comparisons"]["all"].items():
            paid = result["pessimistic_funding"]["verified"]
            print(name, paid["wins"], "/", paid["n"], round(paid["sum_net_pct"], 2),
                  "net pts; change", round(result["increment_vs_fixed_net_pct"], 2), flush=True)
    print("Funding and path errors:", len(errors), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profit", action="store_true", help="Replay the fixed take-profit and paper trailing exits")
    main(profit=parser.parse_args().profit)
