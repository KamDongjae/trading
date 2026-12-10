"""Test local payoff thresholds and loss vetoes on the funding direction replay."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import joblib
import pandas as pd

import score_entry_binance_candle_btc_disagreement_gate as historical
import score_entry_binance_candle_funding_paper_plan as plan
import score_entry_binance_candle_payoff_cut as payoff
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target
from simulation_review import write_json


TWO = plan.TWO
BLEND = plan.blend
EXECUTION = plan.pair.EXECUTION
OUTPUT = BLEND.OUTPUT.with_name("score_entry_binance_candle_funding_local_risk.json")
LOCAL_MINIMUM = MIN_CALIBRATION // 2
LOCAL_MONTHS = 3
LOOKBACK = pd.DateOffset(months=12)


def full_score_history(ticker, clocks, year, latest, preceding):
    start = pd.Timestamp(year, 1, 1)
    jan, july, until = start - LOOKBACK, start - pd.DateOffset(months=6), start + LOOKBACK
    ticker, clocks = ticker.loc[ticker.signal_at.le(latest)], clocks.loc[clocks.signal_at.le(latest)]
    h2, _ = BLEND.score_period(ticker, clocks, jan, july, start)
    future, _ = BLEND.score_period(ticker, clocks, jan, start, until)
    seed = h2.loc[h2.complete_at.lt(start)]
    prior = preceding.loc[preceding.signal_at.lt(july)] if preceding is not None else seed.iloc[:0]
    ledger = pd.concat([prior, seed, future])
    if not ledger.index.is_unique:
        raise ValueError("Duplicate candidate proposals in the earlier scoring history")
    return BLEND.monthly(ledger, ledger)[1], future


def score_history(ticker, clocks, year, latest, preceding):
    mixed, future = full_score_history(ticker, clocks, year, latest, preceding)
    return BLEND.direction.action(mixed), future


def local_loss(history, rule):
    wick = rule["wick_rule"]
    eligible = plan.ranges.apply(history, wick) if wick is not None else history.loc[history.probability.ge(TARGET)]
    slots = EXECUTION.DISJOINT(eligible)
    months = sorted(slots.block_start.unique())
    omissions = {month.strftime("%Y-%m"): float(slots.loc[slots.block_start.ne(month), "net_pct"].sum()) for month in months}
    loss = slots.net_pct.sum() < 0 and all(value < 0 for value in omissions.values())
    veto = len(slots) >= LOCAL_MINIMUM and len(months) >= LOCAL_MONTHS and loss
    return {"slots": len(slots), "months": len(months), "net_pct": float(slots.net_pct.sum()),
            "omit_month_net_pct": omissions, "veto": bool(veto)}


def selections(ledger, future, oldest, wick=None):
    votes = {"monthly": [], "monthly_payoff": [], "monthly_local_veto": []}
    audits = []
    if wick is not None:
        votes.update(fixed_wick=[], fixed_wick_payoff=[])
    for month, offered in future.groupby("block_start", sort=True):
        history = ledger.loc[ledger.complete_at.lt(month) & ledger.signal_at.ge(max(oldest, month - LOOKBACK))]
        pooled, decisions = plan.pooled.forecast_month(history, offered)
        cuts = payoff.payoff_cuts(history, offered)
        context = offered.market_regime + "/" + offered.verdict
        required = context.map({key: value["break_even"] for key, value in cuts.items()})
        meets_payoff = offered.probability.gt(required) | required.isna()
        rejected = set()
        checks = {}
        for key, decision in decisions.items():
            if decision["source"] not in ("direction", "portfolio"):
                continue
            state, side = key.split("/")
            local = history.loc[history.market_regime.eq(state) & history.verdict.eq(side)]
            checks[key] = local_loss(local, decision["rule"])
            if checks[key]["veto"]:
                rejected.add(key)
        votes["monthly"].append(pooled)
        votes["monthly_payoff"].append(pooled.loc[pooled.index.isin(offered.index[meets_payoff])])
        votes["monthly_local_veto"].append(pooled.loc[~pooled.index.isin(offered.index[context.isin(rejected)])])
        if wick is not None:
            fixed = plan.ranges.apply(offered, wick)
            votes["fixed_wick"].append(fixed)
            votes["fixed_wick_payoff"].append(fixed.loc[fixed.index.isin(offered.index[meets_payoff])])
        audits.append({"month_kst": month.isoformat(), "settled_history": len(history),
                       "last_settlement_kst": history.complete_at.max().isoformat() if len(history) else None,
                       "break_even_by_context": cuts, "borrowed_rule_local_checks": checks})
    selected = {name: pd.concat(groups) if groups else future.iloc[:0] for name, groups in votes.items()}
    if any(rows.probability.lt(TARGET).any() for rows in selected.values()):
        raise ValueError("A local risk check bypassed the original 55% score floor")
    return selected, audits


def evaluate(scored, year, reference):
    start = pd.Timestamp(year, 1, 1)
    future = scored.loc[scored.signal_at.ge(start)]
    if len(future) != reference["clocks"] or future.signal_at.max().isoformat() != reference["latest_signal_kst"]:
        raise ValueError(f"{year}: quoted proposal clocks differ from the published reference")
    seeded, audit_seeded = selections(scored, future, start - LOOKBACK, reference["frozen_wick"])
    for name, field in (("monthly", "monthly_regime_evidence"), ("fixed_wick", "fixed_55_and_wick")):
        expected = reference["models"]["monthly_regime_blend"]["policies"][field]["one_position"]
        if plan.pair.policy_summary(seeded[name])["one_position"] != expected:
            raise ValueError(f"{year}: {field} does not reproduce the published fills")
    cold, audit_cold = selections(future, future, start)
    variants = {**seeded, **{f"cold_{key}": rows for key, rows in cold.items()}}
    baselines = {**dict.fromkeys(seeded, "monthly"), **dict.fromkeys(("fixed_wick", "fixed_wick_payoff"), "fixed_wick"),
                 **dict.fromkeys((f"cold_{key}" for key in cold), "cold_monthly")}
    fills = {name: EXECUTION.DISJOINT(rows) for name, rows in variants.items()}
    policies = {}
    for name, offered in variants.items():
        scope = baselines[name]
        before, after = fills[scope], fills[name]
        result = plan.pair.policy_summary(offered)
        policies[name] = {**result, "comparison": scope, "net_delta_pct": float(after.net_pct.sum() - before.net_pct.sum()),
                          "losses": int(after.net_pct.lt(0).sum()), "losses_of_five_percent_or_more": int(after.net_pct.le(-5).sum()),
                          "avoided_fills": observed_target(before.loc[~before.index.isin(after.index), "net_pct"]),
                          "replacement_fills": observed_target(after.loc[~after.index.isin(before.index), "net_pct"])}
    return {"clocks": len(future), "latest_signal_kst": future.signal_at.max().isoformat(), "policies": policies,
            "historical_seed_audit": audit_seeded, "start_without_seed_audit": audit_cold}


def rebuild(cache, references):
    previous, forecasts = None, {}
    sources = ((historical.candidates_2023, {}, (2023,)),
               (TWO.earlier_clocks, {"years": (2023, 2024, 2025), "use_cached_panel": True}, (2024, 2025)),
               (TWO.modern_clocks, {}, (2026,)))
    for builder, options, years in sources:
        ticker, clocks = plan.archived_panel(builder, cache, **options)
        for year in years:
            latest = pd.Timestamp(references[str(year)]["latest_signal_kst"])
            forecasts[year], previous = score_history(ticker, clocks, year, latest, previous)
            print("Reconstructed", year, len(forecasts[year]), flush=True)
    return forecasts


def main(cache, action_cache):
    source = BLEND.OUTPUT.read_bytes()
    references = json.loads(source)["results"]
    fingerprint = sha256(source).hexdigest()
    saved = joblib.load(action_cache) if action_cache is not None and action_cache.is_file() else None
    forecasts = saved["forecasts"] if saved and saved["source_sha256"] == fingerprint else rebuild(cache, references)
    results = {}
    for year, scored in sorted(forecasts.items()):
        result = evaluate(scored, year, references[str(year)])
        results[str(year)] = result
        print(year, {name: (policy["one_position"]["n"], policy["one_position"]["wins"], round(policy["one_position"]["sum_net_pct"], 2))
                     for name, policy in result["policies"].items()}, flush=True)
    if action_cache is not None and (saved is None or saved["source_sha256"] != fingerprint):
        action_cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = action_cache.with_name(f".{action_cache.name}.{os.getpid()}.tmp")
        try:
            joblib.dump({"source_sha256": fingerprint, "forecasts": forecasts}, temporary, compress=3)
            temporary.replace(action_cache)
        finally:
            temporary.unlink(missing_ok=True)
    write_json(OUTPUT, {"results": results, "source_sha256": fingerprint, "minimum_score": TARGET,
                        "local_veto_minimum_trades": LOCAL_MINIMUM, "local_veto_minimum_months": LOCAL_MONTHS,
                        "fee_per_side": plan.funding.ARCHIVE.FEE, "slippage_per_side": plan.funding.ARCHIVE.SLIP,
                        "entry_delay_minutes": TWO.cohort.PRIMARY_DELAY, "hold_minutes": TWO.movement.minute.HOLD_MINUTES,
                        "protocol": ("Use frozen four-hour funding forecasts and reproduce both published reference policies by year. "
                                     "At each month boundary use outcomes already completed in the preceding year. For a borrowed "
                                     "rule, the local loss veto requires a negative total, at least six non-overlapping earlier "
                                     "trades and three months, and a loss after removal of each month. The break-even check uses "
                                     "historical average wins and losses shrunk toward the direction or portfolio. Unavailable "
                                     "break-even evidence preserves the underlying rule. Cold variants begin without earlier labels. "
                                     "Each policy may use only one four-hour position at once.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funding-cache", type=Path, default=plan.funding.CACHE)
    parser.add_argument("--action-cache", type=Path)
    args = parser.parse_args()
    main(args.funding_cache, args.action_cache)
