"""Verify the frozen cross-contract selector on unused Binance range-market LONG clocks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_pair_ranking as pair
import score_entry_binance_candle_rotation_frozen_clock_audit as frozen
from score_entry_net_policy_audit import TARGET, kst_now, score_win_order
from simulation_review import write_json


AUDIT, MODEL, ROTATION, BREADTH = pair.AUDIT, pair.MODEL, pair.market.ROTATION, pair.market.BREADTH
OUT = pair.OUT.with_stem("score_entry_binance_candle_funded_range_pair_transfer")
MAX_CLOCKS = 96
RULE = "rank_combined"
EARLIER_CALENDARS = (
    "funding_balanced_holdout", "funded_breadth_recovery", "funded_surge_onset", "funded_crash_short",
    "funded_flow_divergence", "funded_compression_breakout", "funded_empirical_range", "funded_range_rejection",
    "funded_session_direction", "funded_session_movement", "funded_session_admission", "rotation_frozen_clock_audit",
)


def merge_windows(windows):
    windows = windows[["timestamp", "complete_at"]].drop_duplicates().sort_values("timestamp")
    disjoint = windows.timestamp.ge(windows.complete_at.cummax().shift()).cumsum()
    return windows.groupby(disjoint).agg(timestamp=("timestamp", "min"), complete_at=("complete_at", "max"))


def previously_used(rotation, observed, *, since=pair.BOUNDARY):
    def from_signals(values):
        signal = pd.DatetimeIndex(pd.to_datetime(values, format="ISO8601"))
        entry = signal + ROTATION.ENTRY
        return pd.DataFrame({"timestamp": entry, "complete_at": entry + ROTATION.HOLD})

    fields = ["timestamp", "complete_at"]
    sources = {"rotation_funded": rotation[fields]}
    for name in EARLIER_CALENDARS:
        report = json.loads(OUT.with_name(f"score_entry_binance_candle_{name}.json").read_bytes())
        if "sampled_clocks_kst" in report:
            signals = report["sampled_clocks_kst"]
        elif "sampled_pairs_kst" in report:
            signals = [stamp for slots in report["sampled_pairs_kst"] for stamp in slots.values()]
        elif "observations" in report:
            signals = [record["signal_at"] for record in report["observations"]]
        else:
            trades = [*report["monthly_replay"]["holdout"]["trades"], *report["continued_rule_diagnostic"]["holdout"]["trades"]]
            signals = [record["signal_at"] for record in trades]
        sources[name] = from_signals(signals)
    windows = pd.concat(sources.values(), ignore_index=True).drop_duplicates()
    windows = windows.loc[windows.timestamp.lt(observed) & windows.complete_at.ge(since)].sort_values("timestamp")
    return windows, {name: len(frame.drop_duplicates()) for name, frame in sources.items()}


def market_calendar(observed):
    path = ROTATION.ARCHIVE.ROOT / "history_binance"
    parts = []
    for ticker in BREADTH.UNIVERSE:
        bars = BREADTH.hourly(ticker, path)
        bars = bars.loc[bars.index >= pair.BOUNDARY - ROTATION.HOUR]
        parts.append(bars.assign(price_matches=bars.close.notna() & bars.atr_pct.notna()).rename_axis("ts").reset_index())
    data = pd.concat(parts, ignore_index=True)
    market = ROTATION.ARCHIVE.market_states(data)
    coverage = data.loc[data.price_matches].groupby("ts").size()
    states = market.loc[market.market_regime.eq("range") & coverage.ge(18), ["market_regime"]].shift(freq=ROTATION.HOUR)
    clocks = pair.interval_fields(states.rename_axis("signal_at").reset_index())
    return clocks.loc[clocks.signal_at.ge(pair.BOUNDARY) & (clocks.complete_at + AUDIT.SETTLEMENT_LAG).lt(observed)]


def reproduce(rotation):
    evidence = pair.OUT.read_bytes()
    report = json.loads(evidence)
    history = AUDIT.recent(rotation, pair.BOUNDARY)
    win, value, trained = pair.fit(pair.add_inputs(history.reset_index(drop=True)))
    if trained != report["fit"]:
        raise ValueError("The frozen ranking must reproduce its original fit sample")
    blocked = pd.to_datetime(report["rotation_excluded_for_high_score_overlap_kst"])
    scope = rotation.loc[rotation.signal_at.ge(pair.BOUNDARY) & ~rotation.signal_at.isin(blocked)
                         & rotation.market_regime.eq("range") & rotation.verdict.eq("LONG")]
    _, arms = pair.select(pair.add_inputs(scope.reset_index(drop=True)), win, value)
    match = pair.ranking.pair_outcomes(arms["original"], arms[RULE])
    published = report["results"]["rotation"]["rules"][RULE]["by_regime_and_side"]["range/LONG"]
    for bridge in ("before", "after"):
        x, y = match[bridge]["verified"], published[bridge]["verified"]
        if not all(np.isclose(x[k], y[k], rtol=0., atol=1e-10) for k in ("n", "wins", "sum_net_pct")):
            raise ValueError("The prior range LONG evidence did not reproduce with the frozen coefficients")
    return win, value, match, sha256(evidence).hexdigest(), pd.Timestamp(report["measured_at_kst"])


def sample(clocks):
    # Select only by clock and previous signal features; preserve changes when clocks compete for the same slot.
    hashed = clocks.signal_at.map(lambda stamp: sha256(f"binance-range-pair-v1:{stamp.isoformat()}".encode()).hexdigest())
    ranked = clocks.assign(hash=hashed).sort_values(["switch", "hash"], ascending=[False, True])
    picked = []
    windows = []
    for row in ranked.itertuples():
        if any(row.timestamp < end and row.complete_at > start for start, end in windows):
            continue
        picked.append(row.signal_at)
        windows.append((row.timestamp, row.complete_at))
        if len(picked) == MAX_CLOCKS:
            break
    return pd.DatetimeIndex(sorted(picked))


def frozen_orders(ranks, clocks, hourly, win, value, *, remove_proxy_overlap=False):
    ranks = {name: rows.loc[rows.signal_at.isin(clocks)] for name, rows in ranks.items()}
    book = MODEL.panel({name: rows.assign(net_pct=np.nan, short_net_pct=np.nan)
                        for name, rows in ranks.items()})
    if book.empty:
        return book, {}, {"fixed_long_clocks": 0, "potential_switches": 0, "selected_slots": 0}
    before = len(hourly)
    if remove_proxy_overlap:
        hourly = frozen.separate_from(hourly, merge_windows(book))
    rated, fits = pair.dense.train_proxy(hourly, book)
    original = MODEL.allocate(MODEL.actions(rated))
    original = original.loc[original.verdict.eq("LONG")]
    if original.empty:
        return book, {}, {"fixed_long_clocks": 0, "potential_switches": 0, "selected_slots": 0}
    same = pair.same_direction(rated.drop(columns="verdict"), original)
    scores, arms = pair.select(pair.add_inputs(same), win, value)
    choices = arms["original"].set_index("signal_at").contract
    switched = arms[RULE].contract.ne(arms[RULE].signal_at.map(choices))
    included = sample(arms[RULE].assign(switch=switched))
    plans = {name: arms[name].loc[arms[name].signal_at.isin(included)] for name in ("original", RULE)}
    return scores, plans, {"fixed_long_clocks": len(original), "potential_switches": int(switched.sum()),
                            "selected_slots": len(included), "proxy_training_rows_removed": before - len(hourly),
                            "baseline_probability_fits": fits}


def evaluate(plans, candidates, observed, receipt_path):
    # Price both original rank candidates at every selected clock so score order uses complete pairs.
    clocks = plans["original"].signal_at
    candidates = candidates.loc[candidates.signal_at.isin(clocks)].drop(columns=["net_pct", "short_net_pct"], errors="ignore")
    book, proof = ROTATION.settle({"all": candidates}, clocks, observed, cache=receipt_path)
    valued = book["all"].set_index(["signal_at", "contract"], verify_integrity=True)
    exact = {}
    for name, trades in plans.items():
        keys = pd.MultiIndex.from_frame(trades[["signal_at", "contract"]])
        exact[name] = trades.assign(net_pct=valued.net_pct.reindex(keys).to_numpy())
    comparison = pair.ranking.pair_outcomes(exact["original"], exact[RULE])
    selected = exact[RULE].set_index("signal_at")
    control = exact["original"].set_index("signal_at")
    changed = selected.contract.ne(control.contract).sum()
    certified = pair.costs.robust(exact[RULE])
    monthly = comparison["omit_each_month_net_delta_pct"]
    candidates = valued.reset_index()
    ordering = {key: score_win_order(candidates, key, ("signal_at", "verdict"))
                for key in ("probability", RULE)}
    direction_agreement = ordering[RULE]["winning_score_higher_pct"]
    best_with_hindsight = candidates.sort_values("net_pct", ascending=False).drop_duplicates("signal_at")
    return {"comparison": comparison, "candidate_score_order": ordering, "quote_evidence": proof, "robustness": certified,
            "hindsight_ceiling_from_the_same_candidates": AUDIT.quality(best_with_hindsight),
            "changed_clocks": int(changed), "confirmed": bool(
                proof["exact_funding"] == proof["planned_distinct_actions"] and certified["passed_55_and_profit"]
                and direction_agreement is not None and direction_agreement > 50.
                and changed > 0 and comparison["net_delta_pct"] > 0. and monthly and all(x > 0. for x in monthly.values()))}


def run(args):
    refs, archived, _, _ = ROTATION.breakout.calendar_data(args.proposal_cache, args.expanded_cache)
    rotation, known = pair.read_rotation(args)
    if refs != known:
        raise ValueError("The unused-clock test must use the same archived history")
    hourly = joblib.load(args.hourly_panel)["hourly"]
    ledger, ledger_refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    if any(ledger_refs[key] != expected for key, expected in refs.items()):
        raise ValueError("The exclusion ledger must come from the original funded archive")
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    win, value, reproduction, prior_hash, boundary = reproduce(rotation)
    used, sources = previously_used(rotation, boundary)
    quoted = ledger.loc[ledger.net_pct.notna()]
    legacy = pair.interval_fields(archived.rename_axis("signal_at").reset_index())
    raw_calendar = market_calendar(boundary)
    strict = frozen.separate_from(raw_calendar, merge_windows(pd.concat([used, legacy, hourly])))
    extended = frozen.separate_from(raw_calendar, merge_windows(pd.concat([used, quoted])))
    if not strict.signal_at.isin(extended.signal_at).all():
        raise ValueError("The broader funded exclusion calendar must retain the strict test clocks")
    print("Independent range-market hours", len(strict), "strict and", len(extended), "before scan out of",
          len(raw_calendar), flush=True)
    ranks, scan = ROTATION.scan(extended.set_index("signal_at")[["market_regime"]])
    scores, plans, selection = frozen_orders(ranks, strict.signal_at, hourly, win, value)
    strict_reserved = plans["original"] if plans else strict.iloc[:0]
    supplemental = frozen.separate_from(extended, merge_windows(strict_reserved))
    extra_scores, extra_plans, extra_selection = frozen_orders(
        ranks, supplemental.signal_at, hourly, win, value, remove_proxy_overlap=True)
    both = {"strict": (scores, plans, selection, args.receipts),
            "expanded": (extra_scores, extra_plans, extra_selection, args.receipts.with_stem(args.receipts.stem + "_expanded"))}
    phases = {}
    for calendar, (_, choices, detail, _) in both.items():
        fields = ["signal_at", "contract", "probability", RULE]
        planned = {name: orders[fields].assign(signal_at=orders.signal_at.map(pd.Timestamp.isoformat)).to_dict("records")
                   for name, orders in choices.items()}
        print("Locked", calendar, detail["selected_slots"], "range LONG clocks and", detail["potential_switches"],
              "potential switches before fetching new funded outcomes", flush=True)
        phases[calendar] = {"plan_sha256": sha256(json.dumps(planned, sort_keys=True).encode()).hexdigest(),
                            "matched_orders": planned, "coverage": detail}
    report = {"references": refs, "prior_pair_report_sha256": prior_hash, "observed_at_kst": observed.isoformat(),
              "calendar_cutoff_kst": boundary.isoformat(), "excluded_windows_by_source": sources,
              "earlier_funded_ledger_actions": len(quoted), "range_hours_before_exclusions": len(raw_calendar),
              "unused_range_hours": {"strict": len(strict), "expanded_before_removing_strict_matches": len(extended)},
              "scan": scan, "entry_delay_minutes": 5, "hold_minutes": 240,
              "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "win_floor": TARGET,
              "previous_range_long": reproduction, "calendars": phases,
              "protocol": ("Use the same ranking coefficients from pre-2026 funded outcomes and the same two leader-rotation "
                           "candidate ranks. The strict test excludes archived proposal clocks and hourly proxy labels. The expanded "
                           "test excludes prior funded clocks and strict fills, and removes overlapping expanded candidate intervals "
                           "from the hourly baseline fit before scoring. Preserve original LONG direction, 240-minute holds, "
                           "actual funding and one-month omission checks.")}
    write_json(OUT, {**report, "status": "planned"})
    for name, (pool, choices, detail, source) in both.items():
        phases[name]["results"] = evaluate(choices, pool, observed, source) if detail["selected_slots"] else {"confirmed": False}
    write_json(OUT, {**report, "status": "measured"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    parser.add_argument("--funding-cache", type=Path, required=True)
    parser.add_argument("--study-panel", type=Path, required=True)
    parser.add_argument("--hourly-panel", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    run(parser.parse_args())
