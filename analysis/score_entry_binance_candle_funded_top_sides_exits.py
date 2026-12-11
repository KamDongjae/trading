"""Reprice existing protective exits on the frozen two-sided entry calendars."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_calibrated_exits as exits
import score_entry_binance_candle_funded_persistent_loss as persistence
import score_entry_binance_candle_funded_prefill_exits as earlier
import score_entry_binance_candle_funded_top_sides as top
import score_entry_binance_candle_funded_top_sides_breakeven as breakeven
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


STUDY, EARLY = top.STUDY, exits.EARLY
OUT = top.OUT.with_stem("score_entry_binance_candle_funded_top_sides_exits")
CACHE = OUT.parent / ".cache/binance_funded_top_sides_exit_payments.json"
RULES = {**earlier.EXITS, "stop_5_take_8": exits.POLICIES["stop_5_take_8"]}
PERSISTENT = {name: plan for name, plan in persistence.POLICIES.items() if "limit" in plan}
FIXED = earlier.FIXED
CONTROLS = ["market_regime", "verdict"]


def holdings(selected, previous, old_exit, *, settlements=None):
    archive, costs, refs = top.PRIOR.model.JOINT.read_tapes() if settlements is None else settlements
    if (selected["status"] != "settled" or STUDY.proof_hash(selected["sealed_arms"]) != selected["seal_sha256"]
            or any(selected[key] != costs[key] or old_exit[key] != costs[key] for key in top.pairs.TIMINGS)
            or earlier.EXITS != old_exit["exit_rules"]
            or old_exit["prefill_sha256"] != sha256(previous).hexdigest()):
        raise ValueError("Only published exit rules and exact positions with the original costs can enter the test")
    forecasts = []
    for side, rows in selected["settled_arms"].items():
        if [{key: row[key] for key in top.FIELDS} for row in rows] != selected["sealed_arms"][side]:
            raise ValueError("The new exit test cannot change the fixed selection")
        forecasts.extend(rows)
    offers = STUDY.CALIBRATION.history.intervals(pd.DataFrame(forecasts))
    offers = offers.loc[offers.probability.ge(TARGET)].copy()
    prior = json.loads(previous)
    ref = pd.DataFrame(prior["rated"] + prior["missing"])
    intervals = ref[["timestamp", "complete_at"]].apply(lambda values: pd.to_datetime(values, format="ISO8601"))
    unseen = top.balanced.without_overlap(offers, intervals)
    offers["outside_prefill_exit"] = offers.index.isin(unseen.index)
    offers["source"] = "top_sides"
    scored = archive.p_calibrated_long.where(archive.verdict.eq("LONG"), archive.p_calibrated_short)
    pool = archive.loc[archive.signal_at.ge(top.PRIOR.CUTOFF) & archive.origin.eq(top.PRIOR.model.ORIGIN.LIQUID)
                       & scored.ge(TARGET)].assign(probability=scored)
    reserved = STUDY.CALIBRATION.history.intervals(pd.DataFrame(selected["reserved_clocks"]))[["timestamp", "complete_at"]]
    pool = top.balanced.without_overlap(pool, reserved)
    catalog = json.loads((STUDY.ROTATION.ARCHIVE.ROOT / "history_binance/_symbols.json").read_text(encoding="utf-8-sig"))
    tickers = {key: value["coin"] for key, value in catalog.items()}
    pool = pool.assign(source="disjoint_archive", ticker=pool.contract.map(tickers), outside_prefill_exit=False)
    tape = EARLY.position_index(pd.concat([offers, pool], ignore_index=True).assign(log_atr=np.nan))
    if (not tape.index.is_unique or tape.net_pct.isna().any() or tape.ticker.isna().any()
            or not tape.complete_at.sub(tape.timestamp).eq(pd.Timedelta(minutes=costs["hold_minutes"])).all()):
        raise ValueError("Every audited trade needs a unique funded four-hour position and an exact archived ticker")
    return tape, costs, refs


def summary(book, variants):
    before = variants[FIXED]
    exact, order, _, entry_pass = earlier.entry_evidence(book)
    rules = {}
    for label, frame in variants.items():
        sampled = exits.paired_result(book, frame, before)
        selected = sampled["pessimistic_funding"]["verified"]
        old = sampled["fixed_4h"]["verified"]
        rules[label] = {**sampled, "large_losses_avoided": old["losses_at_least_8_pct"] - selected["losses_at_least_8_pct"],
                        "passes_entry_and_exit": entry_pass and sampled["qualified"]}
    return {"fixed_four_hour_entry": exact, "fixed_four_hour_score_order": order,
            "passes_fixed_four_hour_entry": entry_pass, "exits": rules}


def walk(archive, test, variants):
    rules, selected = {}, []
    for (month, market, side), offered in test.groupby(["block_start", *CONTROLS]):
        earlier_books = STUDY.AUDIT.recent(archive.loc[archive.market_regime.eq(market) & archive.verdict.eq(side)], month)
        mode = exits.approved(earlier_books, variants) if earlier.entry_evidence(earlier_books)[-1] else FIXED
        selected.append(variants[mode].loc[offered.index])
        rules.setdefault(month.isoformat(), {})[f"{market}/{side}"] = {"exit": mode, "prior_closed": len(earlier_books),
                                                                      "latest_prior_end_kst": earlier_books.complete_at.max().isoformat()
                                                                      if not earlier_books.empty else None}
    varied = pd.concat(selected, ignore_index=False) if selected else variants[FIXED].iloc[:0]
    table = {"/".join(key): summary(rows, {FIXED: variants[FIXED], "earlier_approved_exit": varied})
             for key, rows in test.groupby(CONTROLS)}
    return {"decisions": rules, "by_regime_side": table}


def profitability_subset(book, source, base, costs):
    if (source["top_sides_sha256"] != sha256(base).hexdigest()
            or any(source[key] != costs[key] for key in top.pairs.TIMINGS) or source["score_floor"] != TARGET):
        raise ValueError("The break-even subset must use the same earlier forecasts and fixed entries")
    forecasts = STUDY.CALIBRATION.history.intervals(pd.DataFrame(source["dated_forecasts"]))
    known = forecasts.loc[forecasts.probability.ge(TARGET) & forecasts.original_expected_net_pct.gt(0.)]
    wanted = EARLY.position_index(known)
    if not wanted.index.isin(book.index).all():
        raise ValueError("A profitable forecast cannot change the original side, symbol or signal")
    return book.loc[book.index.isin(wanted.index)]


def run():
    base, prefill, old, expected = (item.read_bytes() for item in (top.OUT, earlier.prefill.OUT, earlier.OUT, breakeven.OUT))
    tape, costs, refs = holdings(json.loads(base), prefill, json.loads(old))
    observed = kst_now()
    paths, quotes = exits.AUDIT.CASH.archive.BRACKETS.minute_paths(tape, observed=observed)
    checked, cash, errors = exits.verify_funding(tape, paths, observed, CACHE)
    verified = checked.loc[checked.price_net_pct.notna()]
    if len(verified) != len(tape):
        raise ValueError(f"Only {len(verified)} of {len(tape)} exact four-hour funding reconciliations completed: {errors[:8]}")
    bracket, _ = EARLY.funded_exits(verified, paths, cash, policies=RULES, simulator=exits.simulate)
    persistent, _ = EARLY.funded_exits(verified, paths, cash, policies=PERSISTENT, simulator=persistence.simulate)
    variants = bracket | persistent
    newest = verified.loc[verified.source.eq("top_sides")]
    history = verified.loc[verified.source.eq("disjoint_archive")]
    newly_priced = newest.loc[newest.outside_prefill_exit]
    positive = profitability_subset(newest, json.loads(expected), base, costs)
    scopes = {"top_sides": newest, "top_sides_outside_previous_exit_windows": newly_priced, "disjoint_archive": history,
              "positive_expectancy_top_sides": positive, "positive_expectancy_outside_previous_exit_windows":
                  positive.loc[positive.outside_prefill_exit]}
    results = {name: {"/".join(key): summary(rows, variants) for key, rows in group.groupby(CONTROLS)}
               for name, group in scopes.items()}
    write_json(OUT, {**costs, "observed_at_kst": observed.isoformat(), "top_sides_sha256": sha256(base).hexdigest(),
                     "previous_exit_sha256": sha256(old).hexdigest(), "break_even_sha256": sha256(expected).hexdigest(),
                     "disjoint_archive_sources": refs,
                     "verified_positions": len(verified), "quotes": quotes, "funding_errors": errors,
                     "rules": RULES | PERSISTENT, "results": results, "prior_archive_exit_selection": walk(history, newly_priced, variants),
                     "protocol": ("Use exactly the recorded positions and original fees, reprice the full hold independently, and reserve "
                                  "the entire four-hour slot even when closing early. For ambiguous intraminute funding use the adverse "
                                  "result, stop before take if both prices are touched, and require completed traded closes for trailing "
                                  "or persistent rules. The exit gate also requires verified full-hold entry wins and score ordering. "
                                  "A chronological exit choice uses only the disjoint archive positions completed before each month.")})
    print("Reconciled exact four-hour positions", len(verified), flush=True)
    for name, states in results.items():
        q = states.get("down/SHORT", {})
        print(name, {rule: tuple(result["pessimistic_funding"]["verified"][key] for key in ("n", "wins", "mean_net_pct"))
                     for rule, result in q.get("exits", {}).items()}, flush=True)


if __name__ == "__main__":
    run()
