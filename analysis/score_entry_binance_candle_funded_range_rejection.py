"""Test four-hour funding-adjusted entries after an hourly rejection of the prior daily range."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import score_entry_binance_candle_funded_empirical_range as market
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


AUDIT, HOLDOUT, ROTATION = market.AUDIT, market.HOLDOUT, market.ROTATION
MODEL = market.model
OUT = market.OUT.with_stem("score_entry_binance_candle_funded_range_rejection")
LOOKBACK = 24
MIN_SWEEP_ATR = .15
MIN_RETURN_INSIDE_ATR = .30
MIN_TURNOVER_MULTIPLE = 1.30


def rejection_features(prices, market_move):
    base = market.features(prices, market_move)
    upper = prices.high.shift().rolling(LOOKBACK).max()
    lower = prices.low.shift().rolling(LOOKBACK).min()
    previous_close = prices.close.shift()
    true_range = pd.concat([prices.high - prices.low, (prices.high - previous_close).abs(),
                            (prices.low - previous_close).abs()], axis=1).max(axis=1)
    atr = true_range.shift().rolling(LOOKBACK).mean().where(upper.gt(lower))
    inside = prices.open.between(lower, upper) & prices.close.between(lower, upper)
    low_sweep = prices.low.lt(lower) & prices.high.le(upper)
    high_sweep = prices.high.gt(upper) & prices.low.ge(lower)
    excursion = (lower - prices.low).where(low_sweep, prices.high - upper) / atr
    returned = (prices.close - lower).where(low_sweep, upper - prices.close) / atr
    turnover = prices.value / base.typical_hourly_quote
    eligible = (inside & (low_sweep | high_sweep) & excursion.ge(MIN_SWEEP_ATR)
                & returned.ge(MIN_RETURN_INSIDE_ATR) & turnover.ge(MIN_TURNOVER_MULTIPLE))
    rows = base.loc[eligible.reindex(base.index)]
    strength = returned.clip(upper=4.) + .35 * excursion.clip(upper=4.) + .40 * np.log(turnover.clip(upper=10.))
    evidence = pd.DataFrame({"reversal_side": low_sweep.map({True: "LONG", False: "SHORT"}),
                             "reversal_strength": strength, "excursion_atr": excursion,
                             "return_inside_atr": returned, "turnover_multiple": turnover}, index=rows.index)
    return rows.join(evidence)


def direction_design(rows, head, context):
    direction = rows.reversal_side.map({"LONG": 1, "SHORT": -1})
    prior = expit(rows.reversal_strength - 1.)
    matrix = MODEL.design(rows.assign(direction_prior=prior), "long_won", False)
    return matrix.assign(long_reversal=direction.eq(1).astype(float),
                         signed_relative_flow=(direction * rows.directional_strength).clip(-4., 4.))


def score(rows):
    historical = rows.loc[(rows.complete_at + AUDIT.SETTLEMENT_LAG).lt(market.BEFORE)].dropna(
        subset=["proxy_long", "proxy_short"])
    reverted = historical.proxy_long.where(historical.reversal_side.eq("LONG"), historical.proxy_short).gt(0.)
    moved = historical.proxy_long.gt(0.) | historical.proxy_short.gt(0.)
    historical = historical.assign(reverted=reverted, moved=moved)
    held = rows.loc[rows.signal_at.ge(market.BEFORE)]
    motion, motion_audit = MODEL.fit(historical, "moved", False)
    tilt, tilt_audit = MODEL.fit(historical.loc[historical.moved], "reverted", False, design_fn=direction_design)
    if any(trial["fit"] == "prior_no_calibration" for trial in (motion_audit, tilt_audit)):
        raise ValueError("Earlier hourly outcomes do not support both probability fits")
    p_move = expit(MODEL.design(held, "moved", False).to_numpy() @ motion)
    p_revert_when_moved = expit(direction_design(held, "reverted", False).to_numpy() @ tilt)
    p_revert = pd.Series(p_move * p_revert_when_moved, index=held.index)
    p_continue = p_move - p_revert
    up = held.reversal_side.eq("LONG")
    return held.assign(p_long=p_revert.where(up, p_continue), p_short=p_continue.where(up, p_revert)), {
        "movement": motion_audit, "reversal_given_movement": tilt_audit}


def compare(book):
    reversion = book.reversal_side.eq("LONG")
    revert_net = book.net_pct.where(reversion, book.short_net_pct)
    continue_net = book.short_net_pct.where(reversion, book.net_pct)
    baseline = market.report(book)
    baseline["range_reversal"] = HOLDOUT.costs.robust(book.assign(net_pct=revert_net, verdict=book.reversal_side))
    baseline["outside_move_continues"] = HOLDOUT.costs.robust(book.assign(net_pct=continue_net,
                                                                         verdict=np.where(reversion, "SHORT", "LONG")))
    return baseline


def run(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    used, sources = market.prior_windows(args, ledger, refs, market.OUT)
    offers, scanned = market.candidates(signal_features=rejection_features,
                                        rank_by=("reversal_strength", "movement_prior", "typical_hourly_quote"))
    rated, fits = score(offers)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    chosen, coverage = market.select(rated, used, observed)
    if chosen.empty:
        raise ValueError("No independently spaced range rejections qualified for exact pricing")
    quotes = chosen.assign(verdict="LONG").set_index("signal_at", drop=False).rename_axis("clock_key")
    books, exact = ROTATION.settle({"rejection": quotes}, chosen.signal_at, observed, cache=args.receipts)
    book = books["rejection"]
    if (book.net_pct.gt(0.) & book.short_net_pct.gt(0.)).any():
        raise ValueError("Both sides appear profitable on the same exact four-hour path")
    results = {"all": compare(book),
               "annual": {str(year): compare(group) for year, group in book.groupby(book.signal_at.dt.year)},
               "regimes": {regime: compare(group) for regime, group in book.groupby("market_regime")},
               "strata": {name: compare(group) for name, group in book.groupby("score_stratum")}}
    fields = ["signal_at", "contract", "market_regime", "reversal_side", "excursion_atr", "return_inside_atr",
              "turnover_multiple", "p_long", "p_short", "net_pct", "short_net_pct"]
    detail = book[fields].assign(signal_at=book.signal_at.map(pd.Timestamp.isoformat)).astype(object)
    write_json(OUT, {"references": refs, "parent_empirical_report_sha256": sha256(market.OUT.read_bytes()).hexdigest(),
                     "observed_at_kst": observed.isoformat(), "scanned_contracts": scanned, "prior_windows_excluded": sources,
                     "sampled_clocks_kst": chosen.signal_at.map(pd.Timestamp.isoformat).tolist(), "coverage": coverage,
                     "known_cutoffs": {"prior_range_hours": LOOKBACK, "min_sweep_atr": MIN_SWEEP_ATR,
                                       "min_return_inside_atr": MIN_RETURN_INSIDE_ATR,
                                       "min_turnover_multiple": MIN_TURNOVER_MULTIPLE},
                     "win_floor": TARGET, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "entry_delay_minutes": 5, "hold_minutes": 240, "pre_2025_fits": fits,
                     "verified_prices_and_funding": exact, "results": results,
                     "matched_quotes": detail.where(detail.notna(), None).to_dict("records"),
                     "protocol": ("Require one breach of the range from the prior 24 closed hours and a close back inside. "
                                  "Use prior ATR, traded liquidity and the size of the rejection to rank eligible contracts. "
                                  "Freeze regime-aware scores on earlier hourly proxy outcomes. Separate 55% and lower scores "
                                  "and exclude all earlier exact windows before checking both sides at the same actual minute quotes.")})
    print("Exact two-sided hourly range rejections", exact["exact_funding"], "of", len(book), flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--short-trigger-receipts", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    run(parser.parse_args())
