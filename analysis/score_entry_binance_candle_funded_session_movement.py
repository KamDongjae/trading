"""Compare session-conditioned movement with the existing Binance four-hour movement prior."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import score_entry_binance_candle_funded_empirical_range as market
import score_entry_binance_candle_funded_range_rejection as rejection
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


AUDIT, HOLDOUT, ROTATION, MODEL = market.AUDIT, market.HOLDOUT, market.ROTATION, market.model
OUT = market.OUT.with_stem("score_entry_binance_candle_funded_session_movement")
SESSION_LOOKBACK = 32
MIN_SESSION = 16
SHRINK_TRADES = 24
CLOCKS_PER_STRATUM = 8
CONTROL = "recent_price_windows"
SESSION = "same_hour_and_day_type"


def session_counts(completed):
    # Label each prior entry hour with its completed four-hour result. Matching hours are at least 24 hours apart.
    clock = completed.index + market.HOUR
    outcomes = completed.shift(-4).groupby([clock.hour, clock.dayofweek >= 5])
    known = outcomes.transform(lambda x: x.shift().rolling(SESSION_LOOKBACK, min_periods=MIN_SESSION).count())
    wins = outcomes.transform(lambda x: x.shift().rolling(SESSION_LOOKBACK, min_periods=MIN_SESSION).sum())
    return known.where(wins.notna(), 0.), wins.fillna(0.)


def features(rows, market_move):
    windows = market.cost_covering_windows(rows)
    base = market.features(rows, market_move, windows=windows)
    count, wins = session_counts(windows[1])
    count, wins = count.reindex(base.index), wins.reindex(base.index)
    seasonal = (wins + SHRINK_TRADES * base.movement_prior) / (count + SHRINK_TRADES)
    return base.assign(session_prior=seasonal, session_observations=count)


def design(rows, head, context):
    base = MODEL.design(rows, head, False)
    return base.assign(session_edge=logit(rows.session_prior) - logit(rows.movement_prior))


def score(panels):
    past = panels.loc[(panels.complete_at + AUDIT.SETTLEMENT_LAG).lt(market.BEFORE)].dropna(subset=["proxy_long", "proxy_short"])
    past = past.assign(moved=past.proxy_long.gt(0) | past.proxy_short.gt(0), long_won=past.proxy_long.gt(0))
    future = panels.loc[panels.signal_at.ge(market.BEFORE)]
    tilt, direction = MODEL.fit(past.loc[past.moved], "long_won", False)
    conditional = pd.Series(expit(MODEL.design(future, "long_won", False).to_numpy() @ tilt), index=future.index)
    books, receipts = {}, {}
    for name, matrix in ((CONTROL, MODEL.design), (SESSION, design)):
        weights, receipts[name] = MODEL.fit(past, "moved", False, design_fn=matrix, nonnegative_fields=("session_edge",))
        p_move = pd.Series(expit(matrix(future, "moved", False).to_numpy() @ weights), index=future.index)
        probabilities = MODEL.combine(p_move, conditional)
        rated = future.join(probabilities).assign(p_move=p_move, probability=probabilities[["p_long", "p_short"]].max(axis=1))
        books[name] = (rated.sort_values(["p_move", "signal_at", "ticker"], ascending=[False, True, True])
                       .drop_duplicates("signal_at").set_index("signal_at", drop=False).rename_axis("clock_key").sort_index())
    if any(fit["fit"] == "prior_no_calibration" for fit in (*receipts.values(), direction)):
        raise ValueError("Prior hourly outcomes did not support shared direction and both movement models")
    return books, {"movement": receipts, "shared_direction": direction}


def sample(books, used, observed):
    reference, alternate = books[CONTROL], books[SESSION]
    if not reference.index.equals(alternate.index):
        raise ValueError("Both policies require the same candidate clocks")
    changed = reference.contract.ne(alternate.contract)
    clocks, audit = [], {}
    for year in (2025, 2026):
        annual = reference.loc[reference.signal_at.dt.year.eq(year) & reference.complete_at.lt(observed)]
        for name, subset in (("changes_contract", annual.loc[changed.reindex(annual.index)]),
                             ("same_contract", annual.loc[~changed.reindex(annual.index)])):
            selected, counts = HOLDOUT.sample_clocks(subset, used, per_state=CLOCKS_PER_STRATUM, salt=f"hourly-session-v1/{name}")
            clocks.extend(selected)
            used = pd.concat([used, subset.loc[selected, ["timestamp", "complete_at"]]], ignore_index=True)
            audit[f"{year}/{name}"] = counts
    return sorted(clocks), audit


def measure(rows):
    exact = rows.net_pct.notna() & rows.short_net_pct.notna()
    positive = rows.net_pct.gt(0) | rows.short_net_pct.gt(0)
    spread = (rows.p_move.loc[exact] - positive.loc[exact]).pow(2)
    return {**market.report(rows), "profitable_side_exists": int(positive.loc[exact].sum()),
            "profitable_side_existence_brier": float(spread.mean()) if exact.any() else None}


def compare(left, right):
    if not left.index.equals(right.index):
        raise ValueError("A changed contract must be compared on the original signal clock")
    complete = (left.net_pct.notna() & left.short_net_pct.notna() & right.net_pct.notna() & right.short_net_pct.notna())
    left, right = left.loc[complete], right.loc[complete]
    reference_payoff = left.net_pct.where(left.p_long.ge(left.p_short), left.short_net_pct)
    alternate_payoff = right.net_pct.where(right.p_long.ge(right.p_short), right.short_net_pct)
    delta = alternate_payoff - reference_payoff
    return {"paired_clocks": len(left), "changed_contract": int(left.contract.ne(right.contract).sum()),
            "net_difference_pct": float(delta.sum()),
            "net_difference_omitting_month_pct": {month.isoformat(): float(delta.loc[left.block_start.ne(month)].sum())
                                                   for month in sorted(left.block_start.unique())},
            "policies": {CONTROL: measure(left), SESSION: measure(right)}}


def run(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    used, sources = market.prior_windows(args, ledger, refs, market.OUT, rejection.OUT)
    rows, scanned = market.candidates(signal_features=features, alternative_rank_by=("session_prior", "movement_prior", "typical_hourly_quote"))
    scored, fits = score(rows)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    clocks, selection = sample(scored, used, observed)
    quotes = {name: rows.assign(verdict="LONG") for name, rows in scored.items()}
    settled, coverage = ROTATION.settle(quotes, clocks, observed, cache=args.receipts)
    left, right = settled[CONTROL], settled[SESSION]
    changed = left.contract.ne(right.contract)
    results = {"all": compare(left, right), "changed_contracts": compare(left.loc[changed], right.loc[changed]),
               "retained_contracts": compare(left.loc[~changed], right.loc[~changed]),
               "annual": {str(year): compare(part, right.loc[part.index]) for year, part in left.groupby(left.signal_at.dt.year)},
               "regimes": {name: compare(part, right.loc[part.index]) for name, part in left.groupby("market_regime")}}
    fields = ["signal_at", "contract", "market_regime", "movement_prior", "session_prior", "session_observations", "p_move",
              "p_long", "p_short", "net_pct", "short_net_pct"]
    details = {}
    for key, rows in settled.items():
        frame = rows[fields].assign(signal_at=rows.signal_at.map(pd.Timestamp.isoformat)).astype(object)
        details[key] = frame.where(frame.notna(), None).to_dict("records")
    write_json(OUT, {"references": refs, "observed_at_kst": observed.isoformat(), "prior_windows_excluded": sources,
                     "scanned_contracts": scanned, "sampling": selection, "pre_2025_fits": fits, "win_floor": TARGET,
                     "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                     "sampled_clocks_kst": [clock.isoformat() for clock in clocks], "verified_prices_and_funding": coverage,
                     "results": results, "matched_quotes": details,
                     "protocol": ("Shrink exact-hour weekday or weekend price-only movement frequencies toward the recent four-hour prior. "
                                  "Fit both movement models and one shared direction model before 2025. Each policy chooses its most "
                                  "likely cost-covering contract. Quote both policies at the same independent clock, balance sampled "
                                  "regimes by whether the contract changes, and settle the original five-minute entries with four-hour exits.")})
    print("Exact session comparison clocks", results["all"]["paired_clocks"], "of", len(clocks), flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--short-trigger-receipts", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    run(parser.parse_args())
