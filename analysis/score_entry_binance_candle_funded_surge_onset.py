"""Compare the first closed surge hour with later surge hours on matched funded LONG clocks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_breadth_recovery as calendar
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


AUDIT = calendar.AUDIT
HOLDOUT = calendar.holdout
ROTATION = calendar.rotation
OUT = calendar.OUT.with_stem("score_entry_binance_candle_funded_surge_onset")
ARMS = ("first_surge_hour", "continuing_surge")
FIRST_TEST = pd.Timestamp("2025-01-01")
YEARS = (2025, 2026)


def transition_gates(context, state, arms):
    regime = context.market_regime.asfreq("1h")
    prior = regime.shift()
    active = regime.eq(state)
    return {arms[0]: active & prior.notna() & prior.ne(state) & prior.ne("unknown"),
            arms[1]: active & prior.eq(state)}


def surge_gates(context):
    return transition_gates(context, "surge", ARMS)


def existing_exclusions(ledger, refs, panel):
    hashes = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    used, sources = HOLDOUT.exclusion_windows(ledger, hashes, panel)
    balanced = json.loads(HOLDOUT.OUT.read_bytes())
    broader = json.loads(calendar.OUT.read_bytes())
    if refs != balanced["references"] or refs != broader["references"]:
        raise ValueError("The validation windows must come from the same funded archive")
    starts = pd.to_datetime([*balanced["sampled_clocks_kst"],
                              *(clock for pair in broader["sampled_pairs_kst"] for clock in pair.values())]) + ROTATION.ENTRY
    return pd.concat([used, pd.DataFrame({"timestamp": starts, "complete_at": starts + ROTATION.HOLD})]), {
        **sources, "separate_low_score": len(balanced["sampled_clocks_kst"]), "breadth_recovery": 2 * len(broader["sampled_pairs_kst"])}


def fit_arms(rows, pairs, *, names=ARMS):
    arms, fits = {}, {}
    for i, name in enumerate(names):
        picked = rows.loc[[pair[i] for pair in pairs]].copy()
        earlier = rows.loc[rows.arm.eq(name) & rows.complete_at.lt(FIRST_TEST) & rows.proxy_net.notna()]
        earlier = earlier.assign(won=earlier.proxy_net.gt(0.))
        probabilities, fit = calendar.components.fit_component(earlier, "prior", "won", picked)
        if not fit["fitted"]:
            raise ValueError(f"Insufficient pre-2025 observations for {name}")
        arms[name] = picked.assign(probability=probabilities, pair_id=np.arange(len(picked))).set_index("signal_at", drop=False).rename_axis("clock_key")
        fits[name] = {"latest_proxy_close_kst": earlier.complete_at.max().isoformat(), **fit}
    return arms, fits


def collect_matches(rows, used, observed, *, state, arms, salt, years=YEARS):
    pairs, by_year, coverage = [], {}, {}
    for year in years:
        upcoming = rows.loc[rows.signal_at.dt.year.eq(year) & rows.complete_at.lt(observed)]
        selected, coverage[str(year)] = calendar.matched_clocks(upcoming, used, arms=arms, limits={state: 28}, salt=salt)
        by_year[str(year)] = selected
        pairs.extend(selected)
        windows = rows.loc[[i for pair in selected for i in pair], ["timestamp", "complete_at"]]
        used = pd.concat([used, windows], ignore_index=True)
    if not pairs:
        raise ValueError(f"No separate {state} onset and continuation positions can be matched")
    return pairs, by_year, coverage


def main(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    used, excluded = existing_exclusions(ledger, refs, args.rotation_panel)
    rows, trigger_counts = calendar.calendar(gate_builder=surge_gates, require_trend=False)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    pairs, by_year, coverage = collect_matches(rows, used, observed, state="surge", arms=ARMS, salt="long-surge-onset-v1")
    arms, fits = fit_arms(rows, pairs)
    books, settled = ROTATION.settle(arms, pd.concat(arms.values()).signal_at, observed, cache=args.new_receipts)
    all_years = calendar.audit_pairs(books, pairs, arms=ARMS)
    annual = {}
    for year in YEARS:
        arms_by_year = {name: arm.loc[arm.signal_at.dt.year.eq(year)] for name, arm in books.items()}
        annual[str(year)] = calendar.audit_pairs(arms_by_year, by_year[str(year)], arms=ARMS)
    sampled = [{name: arms[name].iloc[i].signal_at.isoformat() for name in ARMS} for i in range(len(pairs))]
    write_json(OUT, {"references": refs, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "universe": calendar.UNIVERSE, "excluded_windows": excluded, "ungated_surge_counts": trigger_counts,
                     "eligible_by_year": coverage, "sampled_pairs_kst": sampled, "pre_2025_score_fits": fits,
                     "verified_pricing": settled, "all_years": all_years, "annual": annual,
                     "protocol": ("Classify surge from the fixed liquid universe using only closed candles. The first surge hour follows "
                         "a known non-surge hour; a continuing surge follows a closed surge hour. Choose the relative-strength LONG using "
                         "the same asset ranking in both arms, then match by calendar month out of time. Exclude all overlapping positions "
                         "and previous funded test windows. Freeze price-only score calibration before 2025 and verify exact traded minute prices "
                         "and dollar funding at the unchanged five-minute entry and four-hour hold.")})
    print("Surge exact pairs", {year: result["fully_priced_pairs"] for year, result in annual.items()}, flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--new-receipts", type=Path, required=True)
    main(parser.parse_args())
