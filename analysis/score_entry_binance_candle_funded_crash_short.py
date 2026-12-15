"""Compare newly closed crash onset and continuation hours for funded USD-M shorts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_surge_onset as matched
from score_entry_context import entry_returns
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


AUDIT, ROTATION = matched.AUDIT, matched.ROTATION
CALENDAR = matched.calendar
OUT = matched.OUT.with_stem("score_entry_binance_candle_funded_crash_short")
ARMS = ("first_crash_hour", "continuing_crash")


def crash_gates(context):
    return matched.transition_gates(context, "crash", ARMS)


def exact_shorts(arms, observed, receipts):
    # Reuse the same verified price path and funding event in both directions.
    long_quotes = {name: rows.assign(verdict="LONG") for name, rows in arms.items()}
    books, proof = ROTATION.settle(long_quotes, pd.concat(long_quotes.values()).signal_at, observed, cache=receipts)
    result = {}
    for name, book in books.items():
        known = book.dropna(subset=["net_pct", "short_net_pct"])
        long_price = known.long_price_net_pct / 100.
        ratio = (1. + long_price + AUDIT.FEE) / (1. - AUDIT.FEE) * (1. + AUDIT.SLIP) / (1. - AUDIT.SLIP)
        _, side = entry_returns(pd.Series("SHORT", index=known.index), 1., ratio)
        side -= known.long_funding_pct * (1. + AUDIT.SLIP) / (1. - AUDIT.SLIP)
        if not np.allclose(side, known.short_net_pct, rtol=0., atol=1e-10):
            raise ValueError("Exact crash shorts must reconcile with their own slipped funding denominator")
        result[name] = book.assign(verdict="SHORT", net_pct=book.short_net_pct)
    return result, proof


def main(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    used, excluded = matched.existing_exclusions(ledger, refs, args.rotation_panel)
    surge = json.loads(matched.OUT.read_bytes())
    if surge["references"] != refs:
        raise ValueError("The prior surge windows must come from the same funded archive")
    prior_starts = pd.to_datetime([clock for pair in surge["sampled_pairs_kst"] for clock in pair.values()]) + ROTATION.ENTRY
    used = pd.concat([used, pd.DataFrame({"timestamp": prior_starts, "complete_at": prior_starts + ROTATION.HOLD})])
    rows, trigger_counts = CALENDAR.calendar(gate_builder=crash_gates, require_trend=False, side="SHORT")
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    pairs, by_year, coverage = matched.collect_matches(rows, used, observed, state="crash", arms=ARMS, salt="short-crash-onset-v1")
    arms, fits = matched.fit_arms(rows, pairs, names=ARMS)
    used = pd.concat([used, rows.loc[[i for pair in pairs for i in pair], ["timestamp", "complete_at"]]])
    older = rows.loc[rows.signal_at.dt.year.eq(2024)]
    older_pairs, _, older_coverage = matched.collect_matches(older, used, observed, state="crash", arms=ARMS,
                                                           salt="short-crash-onset-v1", years=(2024,))
    raw_arms = {}
    for i, name in enumerate(ARMS):
        picked = older.loc[[pair[i] for pair in older_pairs]]
        picked = picked.assign(probability=np.nan, pair_id=np.arange(len(pairs), len(pairs) + len(older_pairs)))
        raw_arms[name] = picked.set_index("signal_at", drop=False).rename_axis("clock_key")
    all_arms = {name: pd.concat([arms[name], raw_arms[name]]) for name in ARMS}
    all_paid, pricing = exact_shorts(all_arms, observed, args.new_receipts)
    paid = {name: book.loc[book.signal_at.dt.year.ge(matched.YEARS[0])] for name, book in all_paid.items()}
    old_paid = {name: book.loc[book.signal_at.dt.year.eq(2024)] for name, book in all_paid.items()}
    combined = CALENDAR.audit_pairs(paid, pairs, arms=ARMS)
    annual = {}
    for year in matched.YEARS:
        section = {name: book.loc[book.signal_at.dt.year.eq(year)] for name, book in paid.items()}
        annual[str(year)] = CALENDAR.audit_pairs(section, by_year[str(year)], arms=ARMS)
    windows = [{name: arm.iloc[i].signal_at.isoformat() for name, arm in all_arms.items()} for i in range(len(pairs) + len(older_pairs))]
    write_json(OUT, {"references": refs, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "universe": CALENDAR.UNIVERSE, "excluded_windows": {**excluded, "surge": len(prior_starts)},
                     "ungated_crash_counts": trigger_counts, "eligible_by_year": coverage, "sampled_pairs_kst": windows,
                     "pre_2025_score_fits": fits, "verified_pricing": pricing, "all_years": combined, "annual": annual,
                     "historical_2024_fixed_entries": {"eligible": older_coverage, **CALENDAR.audit_pairs(old_paid, older_pairs, arms=ARMS)},
                     "fixed_entries_2024_through_2026": CALENDAR.audit_pairs(all_paid, [*pairs, *older_pairs], arms=ARMS),
                     "protocol": ("Choose the weakest liquid instrument from closed hourly relative weakness in crash conditions. "
                         "Compare the first known crash hour against continuing crash hours in the same month, with fixed nonoverlapping "
                         "positions outside the earlier experiments. Freeze price-only SHORT scoring before 2025. Use exact USD-M traded prices "
                         "and paid funding at the unchanged five-minute arrival and four-hour hold. Quote the same fixed ranking separately "
                         "in 2024 without using the probability model fitted on that year.")})
    print("Crash exact SHORT pairs", {year: result["fully_priced_pairs"] for year, result in annual.items()}, flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--new-receipts", type=Path, required=True)
    main(parser.parse_args())
