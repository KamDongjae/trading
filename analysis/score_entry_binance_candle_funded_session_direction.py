"""Recalibrate direction on previously settled Binance trades while holding the session selector fixed."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

import score_entry_binance_candle_funded_context_replay as replay
import score_entry_binance_candle_funded_session_movement as session
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


AUDIT, HOLDOUT, ROTATION, MODEL = session.AUDIT, session.HOLDOUT, session.ROTATION, session.MODEL
MARKET = session.market
OUT = session.OUT.with_stem("score_entry_binance_candle_funded_session_direction")
FIRST = pd.Timestamp("2026-01-01")
NATIVE = "original_direction"
REVERSE = "reverse_original_direction"
LEVEL = "exact_regime_calibration"
SLOPE = "exact_regime_direction_slope"
ARMS = (NATIVE, REVERSE, LEVEL, SLOPE)


def training(args, refs, observed):
    rows, scopes, prior_refs = replay.read_archives(args.receipt_dir)
    source = session.OUT.read_bytes()
    prior = json.loads(source)
    if refs != prior_refs or refs != prior["references"] or (prior["fee_per_side"], prior["slippage_per_side"]) != (AUDIT.FEE, AUDIT.SLIP):
        raise ValueError("The exact and seasonally selected training archives must share prices and costs")
    eligible = rows.loc[(rows.complete_at + AUDIT.SETTLEMENT_LAG).lt(FIRST)]
    earlier, _ = replay.quote_and_annotate(eligible, observed)
    known = pd.DataFrame(prior["matched_quotes"][session.SESSION]).dropna(subset=["net_pct", "short_net_pct"])
    known["signal_at"] = pd.to_datetime(known.signal_at, format="ISO8601")
    known["complete_at"] = known.signal_at + ROTATION.ENTRY + ROTATION.HOLD
    known = known.loc[(known.complete_at + AUDIT.SETTLEMENT_LAG).lt(FIRST)]
    fields = ["signal_at", "complete_at", "contract", "market_regime", "long_net", "short_net"]
    combined = pd.concat([earlier[fields], known.rename(columns={"net_pct": "long_net", "short_net_pct": "short_net"})[fields]], ignore_index=True)
    combined = combined.sort_values("signal_at")
    if combined.signal_at.diff().dropna().lt(ROTATION.HOLD).any():
        raise ValueError("The dated calibration windows overlap")
    if (combined.long_net.gt(0) & combined.short_net.gt(0)).any():
        raise ValueError("Both sides cannot win on the same trade")
    targets = combined.loc[combined.long_net.gt(0) | combined.short_net.gt(0)].copy()
    archive = ROTATION.ARCHIVE.ROOT / "history_binance"
    catalog = json.loads((archive / "_symbols.json").read_text(encoding="utf-8-sig"))
    bitcoin = MARKET.bars(archive / "binance_BTC_1h.csv").close
    bitcoin_move = 100. * np.log(bitcoin).diff(4).where(bitcoin.rolling(5).count().eq(5))
    contexts = []
    for contract, offers in targets.groupby("contract"):
        ticker = catalog[contract]["coin"]
        strength, _ = MARKET.directional_context(MARKET.bars(archive / f"binance_{ticker}_1h.csv"), bitcoin_move)
        contexts.append(strength.reindex(pd.DatetimeIndex(offers.signal_at - MARKET.HOUR)).set_axis(offers.index))
    strength = pd.concat(contexts).reindex(targets.index)
    history = targets.assign(direction_prior=expit(strength), long_won=targets.long_net.gt(0)).dropna(subset=["direction_prior"])
    evidence = {"complete_earlier_positions": len(combined), "with_cost_covering_move": len(targets),
                "fit_positions": len(history), "missing_hourly_context": int(strength.isna().sum()),
                "fit_positions_by_regime": history.market_regime.value_counts().to_dict(),
                "2025_session_positions": len(known), "source_reports": scopes, "session_report_sha256": sha256(source).hexdigest()}
    return history, evidence


def varying_slope(rows, head, context):
    matrix = MODEL.design(rows, head, context)
    return matrix.assign(**{f"direction_in_{state}": matrix.prior_logit * matrix[state] for state in MODEL.REGIMES})


def forecasts(book, history):
    p_long = book.p_long / book.p_move
    direction = {NATIVE: p_long, REVERSE: 1. - p_long}
    fits = {}
    for arm, encoder in ((LEVEL, MODEL.design), (SLOPE, varying_slope)):
        coefficients, fits[arm] = MODEL.fit(history, "long_won", False, design_fn=encoder)
        if fits[arm]["fit"] == "prior_no_calibration":
            raise ValueError("The exact preceding settlements do not support directional calibration")
        direction[arm] = pd.Series(expit(encoder(book, "long_won", False).to_numpy() @ coefficients), index=book.index)
    return book.assign(**direction), fits


def compare(rows):
    shown = {}
    exact = rows.net_pct.notna() & rows.short_net_pct.notna()
    moved = (rows.net_pct.gt(0) | rows.short_net_pct.gt(0)) & exact
    early_long = rows[NATIVE].ge(.5)
    early_net = rows.net_pct.where(early_long, rows.short_net_pct)
    for name in ARMS:
        conditional = rows[name]
        choose_long = conditional.ge(.5)
        forecasts = MODEL.combine(rows.p_move, conditional)
        frame = rows.assign(**forecasts, probability=forecasts[["p_long", "p_short"]].max(axis=1))
        payoff = rows.net_pct.where(choose_long, rows.short_net_pct)
        delta = (payoff - early_net).dropna()
        shown[name] = {**MARKET.report(frame), "long_calls": int((choose_long & exact).sum()),
                       "switches_from_original": int((choose_long.ne(early_long) & exact).sum()),
                       "won_when_profitable_side_exists": int((payoff.gt(0) & moved).sum()),
                       "net_difference_vs_original_pct": float(delta.sum()),
                       "net_difference_omitting_month_pct": {month.isoformat(): float(delta.loc[rows.block_start.reindex(delta.index).ne(month)].sum())
                                                              for month in sorted(rows.block_start.unique())}}
    return {"offered": len(rows), "exact": int(exact.sum()), "with_profitable_side": int(moved.sum()), "arms": shown}


def run(args):
    ledger, refs, _ = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    used, sources = MARKET.prior_windows(args, ledger, refs, MARKET.OUT, session.rejection.OUT, session.OUT)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    history, training_audit = training(args, refs, observed)
    universe, scanned = MARKET.candidates(signal_features=session.features,
        alternative_rank_by=("session_prior", "movement_prior", "typical_hourly_quote"))
    movement, fit_receipts = session.score(universe)
    upcoming = movement[session.SESSION].loc[lambda x: x.signal_at.ge(FIRST) & x.complete_at.lt(observed)]
    rated, fits = forecasts(upcoming, history)
    flip = rated[SLOPE].ge(.5).ne(rated[NATIVE].ge(.5))
    dates, counts = [], {}
    for label, pool in (("changed_direction", rated.loc[flip]), ("same_direction", rated.loc[~flip])):
        chosen, counts[label] = HOLDOUT.sample_clocks(pool, used, per_state=12, salt=f"session-exact-direction-v1/{label}")
        dates.extend(chosen)
        used = pd.concat([used, pool.loc[chosen, ["timestamp", "complete_at"]]], ignore_index=True)
    if not dates:
        raise ValueError("No independent time windows with the fixed seasonal selector")
    matched, coverage = ROTATION.settle({"fixed_movement": rated.assign(verdict="LONG")}, dates, observed, cache=args.receipts)
    quotes = matched["fixed_movement"]
    results = {"all": compare(quotes), "changed_direction": compare(quotes.loc[flip.reindex(quotes.index)]),
               "same_direction": compare(quotes.loc[~flip.reindex(quotes.index)]),
               "regimes": {state: compare(rows) for state, rows in quotes.groupby("market_regime")}}
    fields = ["signal_at", "contract", "market_regime", "p_move", *ARMS, "net_pct", "short_net_pct"]
    detail = quotes[fields].assign(signal_at=quotes.signal_at.map(pd.Timestamp.isoformat)).astype(object)
    write_json(OUT, {"references": refs, "observed_at_kst": observed.isoformat(), "scanned_contracts": scanned,
                     "prior_windows_excluded": sources, "training": training_audit, "pre_2025_movement_fits": fit_receipts,
                     "pre_2026_exact_direction_fits": fits, "selection": counts, "verified_prices_and_funding": coverage,
                     "sampled_clocks_kst": quotes.signal_at.map(pd.Timestamp.isoformat).tolist(), "results_2026": results,
                     "win_floor": TARGET, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "entry_delay_minutes": 5, "hold_minutes": 240,
                     "matched_quotes": detail.where(detail.notna(), None).to_dict("records"),
                     "protocol": ("Fix the seasonally chosen contract and movement forecast in each window. Compare the original "
                                  "direction, its reverse, intercept and slope recalibration by regime. Fit to previously settled, "
                                  "funding-adjusted long and short outcomes ending before January 2026. Exclude the training and "
                                  "previous review clocks before verifying both sides on the new 2026 entries.")})
    print("Independent same-contract directional clocks", results["all"]["exact"], "of", len(dates), flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--short-trigger-receipts", type=Path, required=True)
    parser.add_argument("--receipt-dir", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    run(parser.parse_args())
