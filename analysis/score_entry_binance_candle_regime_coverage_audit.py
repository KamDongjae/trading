"""Check the five-regime labels and funded entries when one reference contract is omitted."""

from hashlib import sha256

import pandas as pd

import score_entry_binance_candle_funded_return_tail_veto as tail
import score_entry_binance_candle_funded_breadth_recovery as breadth
from score_entry_net_policy_audit import ROOT, kst_now
from simulation_review import write_json


OUT = tail.OUT.with_stem("score_entry_binance_candle_funded_regime_coverage")
START = pd.Timestamp("2024-01-01")
HOUR = pd.Timedelta(hours=1)
FIELDS = ["bull", "bear", "atr_pct", "move1", "r4"]
STATES = tail.SCORE.STATES


def closed_reference_tape(observed):
    source = ROOT / "history_binance"
    parts = []
    for ticker in breadth.UNIVERSE:
        hourly = breadth.hourly(ticker, source)
        closed = hourly.loc[(hourly.index >= START - HOUR) & (hourly.index + HOUR <= observed)]
        priced = closed.dropna(subset=["close", "atr_pct"])
        parts.append(priced[FIELDS].assign(ticker=ticker, price_matches=True).rename_axis("ts").reset_index())
    tape = pd.concat(parts, ignore_index=True)
    if tape.duplicated(["ts", "ticker"]).any():
        raise ValueError("Count each closing reference contract once in every market hour")
    tape["ticker"] = pd.Categorical(tape.ticker, categories=breadth.UNIVERSE)
    return tape


def sensitivity(tape):
    classify = breadth.rotation.ARCHIVE.market_states
    counts = tape.groupby("ts").size().rename("reference_contracts")
    market = classify(tape).join(counts).loc[lambda rows: rows.reference_contracts.ge(18)]
    complete = market.index[market.reference_contracts.eq(len(breadth.UNIVERSE))]
    baseline = market.market_regime.loc[complete]
    full = tape.loc[tape.ts.isin(complete)]
    without_one = pd.DataFrame({ticker: classify(full.loc[full.ticker.ne(ticker)]).market_regime
                                for ticker in breadth.UNIVERSE}, index=complete)
    if without_one.isna().any(axis=None):
        raise ValueError("Every full reference hour must remain observable after one removal")
    flips = without_one.ne(baseline, axis=0)
    market["changed_by_removing_one"] = flips.sum(axis=1).reindex(market.index).astype("Int64")
    market.index = market.index + HOUR
    return market, without_one.where(flips).stack(future_stack=True).dropna()


def annual_coverage(market):
    result = {}
    for year, annual in market.groupby(market.index.year):
        states = {}
        for state in STATES:
            hours = annual.loc[annual.market_regime.eq(state)]
            counted = hours.changed_by_removing_one.dropna()
            states[state] = {"observed_hours": len(hours), "full_reference_hours": len(counted),
                             "label_changes_if_one_removed": int(counted.gt(0).sum()),
                             "stable_under_any_one_removal": int(counted.eq(0).sum())}
        result[str(year)] = states
    return result


def evaluate(entries, market):
    columns = ["market_regime", "changed_by_removing_one"]
    scored = entries.join(market[columns].add_prefix("reference_"), on="signal_at", validate="many_to_one")
    result = {}
    for state in ("all", *STATES):
        entered = tail.scope(scored, state)
        comparable = entered.loc[entered.reference_changed_by_removing_one.notna()
                                  & entered.market_regime.eq(entered.reference_market_regime)]
        stable = comparable.loc[comparable.reference_changed_by_removing_one.eq(0)]
        test = tail.FOUR.compare(comparable, stable, stable)
        result[state] = {"original_entries": len(entered), "complete_matching_reference": len(comparable),
                         "full_reference_label_disagreements": int((entered.reference_changed_by_removing_one.notna()
                                                                    & entered.market_regime.ne(entered.reference_market_regime)).sum()),
                         "stable_reference_filter": test,
                         "adverse_outcomes_at_same_count": {
                             "losses_avoided": test["losses_avoided_at_same_count"],
                             "large_losses_avoided": test["same_count_native"]["losses_at_least_8_pct"] - test["paid"]["losses_at_least_8_pct"]}}
    return result


def run():
    observed = pd.Timestamp(kst_now())
    tape = closed_reference_tape(observed)
    archive_hash = sha256(pd.util.hash_pandas_object(tape, index=False).to_numpy().tobytes()).hexdigest()
    market, changes = sensitivity(tape)
    del tape
    years = annual_coverage(market)
    print("Reference breadth coverage by year", {year: sum(row["full_reference_hours"] for row in states.values())
                                                    for year, states in years.items()}, flush=True)
    source, hashes, fit, earlier, held = tail.priced_books()
    walked = tail.prior_picks(earlier)
    prior = evaluate(walked, market)
    held_results = {calendar: evaluate(tail.entered_positions(tail.ranked_positions(tail.forecast(earlier, rows))), market)
                    for calendar, rows in held.groupby("calendar")}
    passed = [state for state in STATES if prior[state]["stable_reference_filter"]["passes_with_same_count_improvement"]
              and all(view[state]["stable_reference_filter"]["passes_with_same_count_improvement"] for view in held_results.values())]
    incident = pd.Timestamp("2026-12-14T22:00:00")
    witness = {ticker: label for (_, ticker), label in changes.loc[changes.index.get_level_values(0) == incident].items()}
    keys = ("revision", "expanded_revision", *tail.returns.PRIOR.paper.COSTS)
    write_json(OUT, {**{key: source[key] for key in keys}, "status": "historical_validation", "observed_at_kst": observed.isoformat(),
                     "first_reference_hour_kst": market.index.min().isoformat(), "latest_reference_hour_kst": market.index.max().isoformat(),
                     "reference_contracts": list(breadth.UNIVERSE), "reference_archive_sha256": archive_hash,
                     "sources": hashes, "fit": fit, "annual_coverage": years,
                     "known_2026_12_14_23_00_kst_label_changes_by_removed_contract": witness,
                     "earlier_out_of_time": prior, "by_calendar": held_results, "passes_both_calendars_by_regime": passed})
    print("Same-count stable reference comparison passed both calendars", passed, flush=True)


if __name__ == "__main__":
    run()
