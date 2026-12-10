"""Replay regime-specific Binance paper cuts with evidence from broader markets when sparse."""
import argparse

import pandas as pd

import score_entry_binance_candle_combined_guards as guards
import score_entry_binance_candle_pair_gate as pair
import score_entry_binance_candle_prefill_range as ranges
import score_entry_binance_candle_strength_alignment as strength
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


OUTPUT = pair.OUTPUT.with_name("score_entry_binance_candle_pooled_regime.json")
TWO = pair.two


def evidence(history):
    eligible = pair.EXECUTION.DISJOINT(history.loc[history.probability.ge(TARGET)])
    rule = guards.independently_validate(history, guards.wick_rule(history)) if len(eligible) >= MIN_CALIBRATION else None
    return {"eligible_history_slots": len(eligible), "months_in_history": int(eligible.block_start.nunique()), "rule": rule}


def choose_evidence(local, direction, portfolio):
    for scope, item in (("regime_direction", local), ("direction", direction), ("portfolio", portfolio)):
        if item["rule"] is not None:
            return scope, item["rule"]
        if item["eligible_history_slots"] >= MIN_CALIBRATION:
            break
    return "abstain", None


def forecast_month(history, offered):
    broad = evidence(history)
    directions = {side: evidence(history.loc[history.verdict.eq(side)]) for side in offered.verdict.unique()}
    choices, audit = [], {}
    for (state, side), rows in offered.groupby(["market_regime", "verdict"]):
        specific = evidence(history.loc[history.market_regime.eq(state) & history.verdict.eq(side)])
        scope, rule = choose_evidence(specific, directions[side], broad)
        audit[f"{state}/{side}"] = {"source": scope, "local_slots": specific["eligible_history_slots"],
                                   "direction_slots": directions[side]["eligible_history_slots"],
                                   "portfolio_slots": broad["eligible_history_slots"], "rule": rule}
        if rule is None:
            continue
        wick = rule["wick_rule"]
        admitted = ranges.apply(rows, wick) if wick is not None else rows.loc[rows.probability.ge(TARGET)]
        choices.append(admitted.assign(evidence_source=scope))
    return (pd.concat(choices) if choices else offered.iloc[:0].assign(evidence_source="")), audit


def pooled_monthly(ledger, future):
    results, audit = [], []
    for month, offered in future.groupby("block_start", sort=True):
        history = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(month - pd.DateOffset(months=12))]
        choices, decisions = forecast_month(history, offered)
        results.append(choices)
        audit.append({"month_kst": month.isoformat(), "last_known_outcome_kst": history.complete_at.max().isoformat() if len(history) else None,
                      "decisions": decisions})
    return pd.concat(results), audit


def forecasts(ticker, clock, year):
    start = pd.Timestamp(year, 1, 1)
    jan, july = start - pd.DateOffset(years=1), start - pd.DateOffset(months=6)
    h2, earlier_fit, _ = strength.score_period(ticker, clock, jan, july, start, "aligned_strength")
    future, current_fit, _ = strength.score_period(ticker, clock, jan, start, start + pd.DateOffset(years=1), "aligned_strength")
    return guards.add_wick(h2.loc[h2.complete_at.lt(start)]), guards.add_wick(future), {"calibration": earlier_fit, "holdout": current_fit}


def compare(h2, future, previous_year):
    cut_time = h2.signal_at.min()
    earlier = previous_year.loc[previous_year.signal_at.lt(cut_time)] if previous_year is not None else h2.iloc[:0]
    past = pd.concat([earlier, h2]).sort_index()
    ledger = pd.concat([past, future]).sort_index()
    if not ledger.index.is_unique or past.complete_at.max() >= future.signal_at.min():
        raise ValueError("Each earlier scoring opportunity must be unique and settled before the new holdout begins")
    independent, local_audit = guards.monthly_wick_policy(ledger, future)
    broad, broad_audit = pooled_monthly(ledger, future)
    cases = {"fixed_55": future.loc[future.probability.ge(TARGET)],
             "fixed_55_and_wick": ranges.apply(future, guards.wick_rule(h2)),
             "regime_direction_only": independent, "pooled_monthly": broad}
    if any(rows.probability.lt(TARGET).any() for rows in cases.values()):
        raise ValueError("Every strategy must respect the same 55% probability floor")
    portfolio = pair.EXECUTION.DISJOINT(broad)
    return {"clocks": len(future), "last_signal_kst": future.signal_at.max().isoformat(),
            "seed_from_prior_annual_fit": len(earlier), "seed_from_prior_h2_fit": len(h2),
            "policies": {name: {**pair.policy_summary(rows), "risk": ranges.outcome(pair.EXECUTION.DISJOINT(rows))}
                         for name, rows in cases.items()},
            "pooled_execution_by_support_source": {scope: ranges.outcome(rows) for scope, rows in portfolio.groupby("evidence_source")},
            "local_monthly_audit": local_audit, "pooled_monthly_audit": broad_audit}


def main():
    sources = ((TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    results, coverage = {}, {}
    previous_year = None
    for loader, options, years in sources:
        offers, _ = loader(**options)
        quoted, coverage[loader.__name__] = TWO.load_paths(offers, fourth_minute=True, extra_features=ranges.attach_ranges, ranges=True)
        ticker, clock = pair.pair_features(quoted)
        for year in years:
            h2, future, fitted = forecasts(ticker, clock, year)
            res = results[str(year)] = {**compare(h2, future, previous_year), "score_fits": fitted}
            previous_year = future
            print(year, {name: (p["risk"]["n"],p["risk"]["wins"],round(p["risk"]["sum_net_pct"],2)) for name,p in res["policies"].items()}, flush=True)
    write_json(OUTPUT, {"stage": "monthly_risk_evidence_from_broader_context_when_sparse", "results": results, "sources": coverage,
                        "fee_per_side": TWO.movement.archive.FEE, "slippage_per_side": TWO.movement.archive.SLIP,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Use the frozen strength-aligned forecasts and a 55% floor. Select either no additional veto or the "
                                     "80th percentile adverse wick cap from earlier settled forecasts only. A regime-direction cell "
                                     "with fewer than 12 earlier eligible slots may use evidence from the same direction across regimes. "
                                     "A similarly sparse direction may use the whole portfolio. Sufficient but unprofitable history "
                                     "blocks fallback. Each admitted scope needs at least 12 independent prior trades, three trading "
                                     "months, and profitable 55% outcomes after every single prior month omission. Apply the same prior "
                                     "ledger and dates to the local-only comparison. Each ledger uses the prior annual out-of-sample "
                                     "predictions before the interval covered by the newer H2 out-of-sample scores.")})


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
