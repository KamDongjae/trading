"""Check whether projected breadth-regime transitions improve funded signal direction."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_breadth_recovery as breadth
import score_entry_binance_candle_funded_vwap_direction as direction
import score_entry_binance_candle_funding_paired_direction as paired
import score_entry_binance_candle_funding_regime_age as age
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


AUDIT = direction.AUDIT
OUT = direction.OUT.with_stem("score_entry_binance_candle_funded_regime_transition_direction")
STATES = direction.STATES
HOUR = pd.Timedelta(hours=1)
HORIZON = 4 * HOUR
SMOOTH = 24.
START = pd.Timestamp("2024-01-01")
LEVEL_FIELDS = ("breadth_bias", "avg_atr", "market_change_4h", "market_change_1h")
PHASE_FIELDS = ("recent_change", "established", "breadth_change_4h", "regime_changes_4h",
                *(f"proxy_{name}" for name in STATES), *(f"previous_{name}" for name in STATES))
FORECAST_FIELDS = tuple(f"next_{name}" for name in STATES)
MODES = {"earlier_scores": (), "current_breadth": LEVEL_FIELDS, "with_regime_age": (*LEVEL_FIELDS, *PHASE_FIELDS),
         "with_projected_transition": (*LEVEL_FIELDS, *PHASE_FIELDS, *FORECAST_FIELDS)}


def market_history(observed, *, start=START, history=None, frames=None):
    root = history if history is not None else breadth.rotation.ARCHIVE.ROOT / "history_binance"
    parts = []
    for ticker in breadth.UNIVERSE:
        if frames is None:
            rows = breadth.hourly(ticker, root)
        else:
            bars = frames.get(ticker)
            if bars is None or bars.empty:
                continue
            rows = breadth.hourly_features(bars.loc[bars.index + HOUR <= observed])
        rows = rows.loc[(rows.index >= start - HOUR) & (rows.index + HOUR <= observed)]
        parts.append(rows.assign(price_matches=rows.close.notna() & rows.atr_pct.notna()).rename_axis("ts").reset_index())
    if not parts:
        raise ValueError("No closed Binance breadth candles are available")
    tape = pd.concat(parts, ignore_index=True)
    market = breadth.rotation.ARCHIVE.market_states(tape)
    available = tape.loc[tape.price_matches].groupby("ts").size()
    market = market.where(available.ge(18)).shift(freq=HOUR).asfreq("h")
    regime = market.market_regime.where(market.market_regime.isin(STATES))
    timeline = age.regime_age(pd.DataFrame({"timestamp": market.index, "market_regime": regime.to_numpy()}))
    run_origin = timeline.transition_at.map(regime.shift())
    bias = (market.bull - market.bear) / (market.bull + market.bear).replace(0., np.nan)
    bias = bias.where(market.bull + market.bear > 0., 0.).where(regime.notna())
    change = regime.ne(regime.shift()).astype(float).where(regime.notna() & regime.shift().notna())
    # Label only contiguous four-hour market windows. Trading features use the current and past hours.
    future_state = regime.shift(-4).where(regime.notna().rolling(5).sum().shift(-4).eq(5))
    return pd.DataFrame({"market_state": regime, "regime_phase": timeline.phase, "run_origin": run_origin.fillna("unknown"),
                         "breadth_bias": bias, "avg_atr": market.atr, "market_change_4h": market.market_r4,
                         "market_change_1h": market.median1, "recent_change": timeline.phase.eq(age.PHASES[0]).astype(float),
                         "established": timeline.phase.eq(age.PHASES[1]).astype(float),
                         "breadth_change_4h": bias.diff(4).where(bias.rolling(5).count().eq(5), 0.),
                         "regime_changes_4h": change.rolling(4, min_periods=1).sum().fillna(0.),
                         **{f"proxy_{state}": regime.eq(state).astype(float) for state in STATES},
                         **{f"previous_{state}": run_origin.eq(state).astype(float) for state in STATES},
                         "future_state": future_state}, index=market.index)


def transition_estimates(market, book):
    fields = ["market_state", "regime_phase", "run_origin"]
    shaped = book.join(market.drop(columns="future_state"), on="signal_at", validate="many_to_one")
    output, notes = [], []
    for month, rows in shaped.groupby("block_start"):
        in_time = (market.index + HORIZON < month) & (market.index >= month - pd.DateOffset(months=12))
        past = market.loc[in_time & market.future_state.notna() & market.market_state.notna()]
        counts = pd.crosstab(past.market_state, past.future_state).reindex(index=STATES, columns=STATES, fill_value=0)
        table = (counts + 1).div(counts.sum(axis=1) + len(STATES), axis=0)
        keys = (past[fields].assign(future=past.future_state).groupby([*fields, "future"]).size()
                .unstack("future", fill_value=0).reindex(columns=STATES, fill_value=0))
        base = table.reindex(rows.market_state).set_axis(rows.index)
        local = keys.reindex(pd.MultiIndex.from_frame(rows[fields])).fillna(0.).set_axis(rows.index)
        estimate = (local + SMOOTH * base).div(local.sum(axis=1) + SMOOTH, axis=0)
        if not np.allclose(estimate.sum(axis=1).loc[rows.market_state.notna()], 1., atol=1e-10, rtol=0.):
            raise ValueError("Each verified market forecast needs five probabilities that sum to one")
        output.append(rows.join(estimate.add_prefix("next_")).join(base.add_prefix("base_next_")))
        most_recent = past.index.max() + HORIZON
        notes.append({"month_kst": month.isoformat(), "past_market_outcomes": len(past),
                      "latest_training_market_label_kst": most_recent.isoformat() if len(past) else None,
                      "local_context_counts": {"/".join(key): int(n) for key, n in keys.sum(axis=1).items()}})
    return pd.concat(output).sort_index(), notes


def verify_book(book, refs, digest):
    prior = json.loads(direction.OUT.read_bytes())
    if (refs != prior["references"] or digest != prior["admission_report_sha256"]
            or prior["matched"] != book.cohort.value_counts().to_dict() or prior["missing"]):
        raise ValueError("Each position must match the prior exact minute and funding verification")
    _, reverse_price, reverse_funding = paired.opposite_returns(book)
    alternate = reverse_price + reverse_funding
    is_long = book.verdict.eq("LONG")
    two_sides = book.assign(long_net=book.net_pct.where(is_long, alternate), short_net=alternate.where(is_long, book.net_pct))
    long_won, short_won = two_sides.long_net.gt(0.), two_sides.short_net.gt(0.)
    if (long_won & short_won).any():
        raise ValueError("A single position cannot profit in both directions")
    return two_sides.assign(outcome=np.select([long_won, short_won], ["LONG", "SHORT"], default="neither"))


def market_accuracy(features, market):
    checked = features.loc[features.signal_at.ge(direction.BOUNDARY)].join(market.future_state, on="signal_at")
    checked = checked.loc[checked.future_state.notna()]
    labels = pd.get_dummies(checked.future_state).reindex(columns=STATES, fill_value=0).to_numpy(dtype=float)
    scores = {}
    for name, prefix in (("current_state_history", "base_next_"), ("conditioned_on_age_and_previous_state", "next_")):
        forecast = checked[[f"{prefix}{state}" for state in STATES]].to_numpy()
        scores[name] = {"market_state_brier": float(np.square(forecast - labels).sum(axis=1).mean()),
                        "market_state_top_accuracy_pct": float(100. * (forecast.argmax(axis=1) == labels.argmax(axis=1)).mean())}
    return {"settled_market_forecasts": len(checked), "scores": scores}


def original_on_disagreement(rows):
    agreement = rows.market_regime.eq(rows.market_state)
    return rows.assign(verdict=rows.verdict.where(agreement, rows.original_side),
                       net_pct=rows.net_pct.where(agreement, rows.original_net),
                       confidence=rows.confidence.where(agreement, rows.probability))


def report(forecasts):
    results, decisions = {}, {}
    for name, rows in forecasts.items():
        admitted, audit = direction.walk_cuts(rows)
        phase_picks, phase_evidence = [], []
        for phase, subset in rows.groupby("regime_phase"):
            selected, history = direction.walk_cuts(subset)
            phase_picks.append(selected)
            phase_evidence.extend(dict(entry, market_phase=phase) for entry in history)
        phase_admitted = pd.concat(phase_picks)
        future = rows.loc[rows.signal_at.ge(direction.BOUNDARY)]
        results[name] = {cohort: {
            **direction.compare(group),
            "by_market_phase": {phase: direction.compare(separate) for phase, separate in group.groupby("regime_phase")},
            "by_regime_and_direction": {f"{state}/{side}": direction.compare(batch)
                                        for (state, side), batch in group.groupby(["market_regime", "verdict"])},
            "market_label_agreement": {str(agrees): direction.compare(batch)
                                       for agrees, batch in group.groupby(group.market_regime.eq(group.market_state))},
            "keep_original_side_when_market_labels_disagree": direction.compare(original_on_disagreement(group)),
            "admitted_from_prior_regime_side": direction.costs.robust(admitted.loc[admitted.cohort.eq(cohort)]),
            "admitted_from_prior_regime_side_and_phase": direction.costs.robust(phase_admitted.loc[phase_admitted.cohort.eq(cohort)])}
            for cohort, group in future.groupby("cohort")}
        decisions[name] = {"regime_side": audit, "regime_side_and_phase": phase_evidence}
    return results, decisions


def run(args):
    positions, refs, digest = direction.load_book(args)
    book = verify_book(positions, refs, digest)
    observed = min(kst_now(), AUDIT.CASH.recent.movement.exchange_clock())
    market = market_history(observed)
    attached, transition_receipts = transition_estimates(market, book)
    fields = [*LEVEL_FIELDS, *PHASE_FIELDS, *FORECAST_FIELDS]
    verified = attached.dropna(subset=fields)
    forecasts, trade_receipts = direction.forecast(verified, modes=MODES)
    accuracy = market_accuracy(verified, market)
    outcomes, cut_receipts = report(forecasts)
    state_match = verified.market_state.eq(verified.market_regime)
    write_json(OUT, {"observed_at_kst": observed.isoformat(), "references": refs, "admission_report_sha256": digest,
                     "market_basket": breadth.UNIVERSE, "quoted_trades": len(book), "matched_market_features": len(verified),
                     "market_label_matches_original": int(state_match.sum()), "entry_delay_minutes": 5, "hold_minutes": 240,
                     "first_hours_since_change": age.EARLY_HOURS, "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP,
                     "win_floor": TARGET, "market_transition_accuracy": accuracy, "market_fit_by_month": transition_receipts,
                     "trade_fit_by_month": trade_receipts, "entry_cuts_by_month": cut_receipts, "results": outcomes,
                     "protocol": ("Keep traded contracts, clocks and all costs fixed. Use the last closed hourly state of a fixed "
                                  "23-contract market basket, its observed age and previous state. Estimate transitions to a state "
                                  "four hours ahead using only market labels settled before each month. Compare with the current "
                                  "state-only transition estimate and test earlier-only funded direction models and entry cutoffs "
                                  "on two trading calendars excluded from training. Also check retaining the original decision "
                                  "when the basket and archived trading regime labels disagree.")})
    print("Checked", len(verified), "funded positions with causal market-state forecasts out of", len(book), flush=True)


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--receipts", type=Path, required=True)
    run(parser.parse_args())
