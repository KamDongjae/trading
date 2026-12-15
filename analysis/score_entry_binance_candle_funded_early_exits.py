"""Compare early exits against the same four-hour entries with exact funding bounds."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

import score_entry_binance_candle_funding_market_transition as transition
import score_entry_binance_candle_funding_payoff_gate as payoff
import score_entry_binance_candle_net_stop as stop
from score_entry_binance_funding_payments import MAX_PRIOR_AGE, cashflows, exit_funding_bounds, fetch_events, position_payments
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


AUDIT = payoff.audited
OUTPUT = payoff.OUTPUT.with_stem("score_entry_binance_candle_funded_early_exits")
FIXED = stop.FIXED
MINUTE = pd.Timedelta(minutes=1)
POLICIES = {FIXED: {}, "take_3": {"take": 3.}, "take_5": {"take": 5.}, "take_8": {"take": 8.},
            "stop_3": {"stop": 3.}, "stop_5": {"stop": 5.}, "stop_7": {"stop": 7.},
            "stop_5_take_5": {"stop": 5., "take": 5.}, "stop_5_take_8": {"stop": 5., "take": 8.},
            "atr_stop_x2": {"atr_multiplier": 2.}, "early_30m_net_minus_2": {"checkpoint": 30}}


def position_index(rows):
    return rows.set_index(AUDIT.ACTION, drop=False).rename_axis(["clock_key", "contract_key", "side_key"]).sort_index()


def entry_books(panel, refs):
    original, weekly_refs = transition.weekly_source(panel, refs)
    above = panel.loc[panel.probability.ge(TARGET)]
    books = {"fixed_entry_55": position_index(AUDIT.execute(above, "probability")),
             "original_weekly": position_index(AUDIT.execute(original, "probability"))}
    stacked = pd.concat(books.values())
    common = stacked.groupby(level=["clock_key", "contract_key", "side_key"])[["timestamp", "complete_at", "price_net_pct", "net_pct"]]
    if common.nunique().gt(1).any(axis=None):
        raise ValueError("Both entry methods must agree on the same instrument, entry time and net price return")
    candidates = stacked.loc[~stacked.index.duplicated()].sort_index()
    return books, candidates, weekly_refs


def payment_amounts(row, entry, events):
    actual = cashflows(row, entry, events, require_after=True)
    if (actual["payments_while_open"] != row.payments_while_open
            or not np.isclose(actual["funding_pct"], row.funding_pct, rtol=0., atol=1e-10)):
        raise ValueError("The public cashflows do not reproduce the fixed four-hour funding receipt")
    return position_payments(row, entry, events)


def funding_events(rows, paths):
    needed = rows.loc[rows.payments_while_open.gt(0.)]
    print("Confirming timestamps on", len(needed), "entries with a paid funding event", flush=True)

    def resolve(item):
        key, row = item
        try:
            _, events = fetch_events(row.contract, row.signal_at - MAX_PRIOR_AGE, row.complete_at + AUDIT.CASH.OUTSIDE)
            return key, payment_amounts(row, paths[key][0][0, 0], events), None
        except (KeyError, ValueError, requests.RequestException) as failure:
            return key, None, str(failure)

    with ThreadPoolExecutor(max_workers=5) as pool:
        matches = list(pool.map(resolve, needed.iterrows()))
    events = {key: cash for key, cash, error in matches if error is None}
    failed = [{"signal_at_kst": key[0].isoformat(), "contract": key[1], "side": key[2], "error": error}
              for key, _, error in matches if error is not None]
    return events, failed


def replay_funding_bounds(row, amounts):
    if amounts is None:
        return (0., 0., False) if row.payments_while_open == 0 else (np.nan, np.nan, False)
    return exit_funding_bounds(amounts, row.timestamp + row.exit_minute * MINUTE)


def funded_exits(positions, paths, events, *, policies=POLICIES, simulator=stop.simulate):
    audited = positions.loc[positions.index.isin(paths) & positions.net_pct.notna()].copy()
    prices = audited.assign(net_pct=audited.price_net_pct, atr_pct=np.exp(audited.log_atr))
    alternatives = {}
    for name, parameters in policies.items():
        replay = stop.apply_exits(prices, paths, parameters, simulator=simulator)
        if not (replay.index.equals(audited.index) and replay.timestamp.equals(audited.timestamp)
                and replay.complete_at.equals(audited.complete_at) and replay.exit_minute.between(1, 240).all()):
            raise ValueError("An early exit must preserve the quoted entry and its four-hour booking slot")
        priced = replay.net_pct
        if name == FIXED and not np.allclose(priced, audited.price_net_pct, rtol=0., atol=1e-10):
            raise ValueError("The archived minute prices do not reproduce the fixed entry-to-close return")
        bounds = pd.DataFrame([replay_funding_bounds(row, events.get(key)) for key, row in replay.iterrows()],
                              columns=["funding_lower", "funding_upper", "ambiguous_funding"], index=replay.index)
        held = replay.exit_reason.eq("held_4h")
        # The full-position cashflow was already audited, even if an early settlement timestamp is unavailable.
        bounds.loc[held, "funding_lower"] = audited.loc[held, "funding_pct"]
        bounds.loc[held, "funding_upper"] = audited.loc[held, "funding_pct"]
        if name == FIXED and not np.allclose(priced + bounds.funding_lower, audited.net_pct, rtol=0., atol=1e-10):
            raise ValueError("The funded four-hour comparator must reproduce the published outcomes")
        alternatives[name] = replay.assign(price_net_pct=priced, net_pct=priced + bounds.funding_lower,
                                           optimistic_net_pct=priced + bounds.funding_upper, ambiguous_funding=bounds.ambiguous_funding)
    return alternatives, audited


def compare(positions, outcome, baseline):
    fixed = baseline.reindex(positions.index)
    trial = outcome.reindex(positions.index)
    valid = trial.net_pct.notna() & fixed.net_pct.notna()
    low, high = trial.loc[valid], trial.loc[valid].assign(net_pct=lambda rows: rows.optimistic_net_pct)
    before = fixed.loc[valid]
    comparison = AUDIT.quality(low)
    delta = low.net_pct - before.net_pct
    proof = {}
    for month in sorted(low.block_start.unique()):
        kept = low.block_start.ne(month)
        proof[month.isoformat()] = {"outcome": AUDIT.quality(low.loc[kept]), "net_delta_pct": float(delta.loc[kept].sum())}
    passed = (bool(valid.all()) and len(low) >= MIN_CALIBRATION and len(proof) >= 3 and AUDIT.qualifies(comparison)
              and delta.sum() > 0. and all(AUDIT.qualifies(item["outcome"]) and item["net_delta_pct"] > 0. for item in proof.values()))
    return {"positions": len(positions), "verified_on_both_exits": len(low), "unverified": len(positions) - len(low),
            "fixed_4h": AUDIT.quality(before), "pessimistic_funding": comparison, "optimistic_funding": AUDIT.quality(high),
            "increment_vs_fixed_net_pct": float(delta.sum()), "funding_overlap_exit_bars": int(low.ambiguous_funding.sum()),
            "earlier_exits": int(low.exit_reason.ne("held_4h").sum()), "bars_with_both_price_triggers": int(low.both_barriers.sum()),
            "omit_each_month": proof, "passed_55_profit_and_month_omissions": bool(passed)}


def select(history, exits):
    if len(history) < MIN_CALIBRATION or history.block_start.nunique() < 3:
        return None
    eligible = []
    for label, values in exits.items():
        if label == FIXED:
            continue
        out = compare(history, values, exits[FIXED])
        if out["passed_55_profit_and_month_omissions"]:
            worst = min(item["net_delta_pct"] for item in out["omit_each_month"].values())
            eligible.append((worst, out["increment_vs_fixed_net_pct"], label))
    return max(eligible)[-1] if eligible else None


def adaptive(history, actual, exits):
    decisions, outcomes = [], []
    for month, rows in actual.groupby("block_start", sort=True):
        prior = AUDIT.recent(history, month)
        detail = {}
        for side, candidates in rows.groupby("verdict"):
            same_side = prior.loc[prior.verdict.eq(side)]
            fallback = select(same_side, exits)
            for state, offered in candidates.groupby("market_regime"):
                specific = same_side.loc[same_side.market_regime.eq(state)]
                use_local = len(specific) >= MIN_CALIBRATION and specific.block_start.nunique() >= 3
                rule = (select(specific, exits) if use_local else fallback) or FIXED
                detail[f"{state}/{side}"] = {"rule": rule, "scope": "regime_and_side" if use_local else "side",
                                             "prior_context_positions": len(specific), "candidates": len(offered)}
                outcomes.append(exits[rule].reindex(offered.index))
        decisions.append({"month_kst": month.isoformat(), "latest_prior_exit_kst": prior.complete_at.max().isoformat() if len(prior) else None,
                          "choices": detail})
    return (pd.concat(outcomes) if outcomes else exits[FIXED].iloc[:0]), decisions


def main(args):
    ledger, refs, funding = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    model_refs = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    panel = payoff.add_features(ledger, args.expanded_cache, model_refs)
    books, candidates, baseline_refs = entry_books(panel, refs)
    paths, quote_coverage = AUDIT.CASH.archive.BRACKETS.minute_paths(candidates)
    known = candidates.loc[candidates.index.isin(paths) & candidates.net_pct.notna()]
    events, errors = funding_events(known, paths)
    exits, audited = funded_exits(candidates, paths, events)
    results = {}
    for label, book in books.items():
        annual = {}
        for year, positions in book.groupby(book.signal_at.dt.year):
            dynamic, notes = adaptive(books["fixed_entry_55"], positions, exits)
            annual[str(year)] = {"fixed_slot_controls": AUDIT.quality(positions),
                                 "policies": {rule: compare(positions, variant, exits[FIXED]) for rule, variant in exits.items()},
                                 "monthly_adaptive": compare(positions, dynamic, exits[FIXED]), "monthly_selections": notes}
        results[label] = annual
        latest = annual["2026"]
        print(label, {name: (row["pessimistic_funding"]["verified"]["wins"], round(row["pessimistic_funding"]["verified"]["sum_net_pct"], 2))
                      for name, row in latest["policies"].items()}, flush=True)
    write_json(OUTPUT, {"references": {**refs, **baseline_refs}, "funding_panel_coverage": funding, "quote_coverage": quote_coverage,
                        "unique_positions_offered": len(candidates), "baseline_paths_and_funding_verified": len(audited),
                        "trades_with_verified_funding_timestamps": len(events), "funding_timestamp_errors": errors,
                        "entry_delay_minutes": 5, "hold_minutes": 240, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                        "exit_policies": POLICIES, "results": results,
                        "protocol": ("Hold the entry, instrument, side and reserved slot identical. Use full traded-minute paths and "
                                     "the same cost-adjusted exits. Reproduce every evaluated fixed four-hour cashflow and use its "
                                     "exact funding events. Where an early exit bar overlaps a funding event, assume the adverse "
                                     "outcome for qualification and report both boundaries. Choose monthly exits by earlier funded "
                                     "outcomes in the same regime and side when possible. Require 55% wins, positive return and a "
                                     "positive increment after omitting each sampled month.")})


if __name__ == "__main__":
    main(AUDIT.arguments(__doc__, include_audit_only=False))
