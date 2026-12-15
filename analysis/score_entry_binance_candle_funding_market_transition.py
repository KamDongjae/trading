"""Audit Bitcoin and Ether trend changes on incremental Binance funding entries."""
from hashlib import sha256
import json

import pandas as pd

import score_entry_binance_candle_funding_asymmetric_trend as trend
import score_entry_binance_candle_funding_payoff_gate as payoff
from score_entry_binance_candle_prefill_loss_filter import matched_count
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, score_win_order
from simulation_review import write_json


AUDIT = payoff.audited
OVERLAP = payoff.OVERLAP
OUTPUT = payoff.OUTPUT.with_stem("score_entry_binance_candle_funding_market_transition")
HOUR = pd.Timedelta(hours=1)
MARKETS = ("BTC", "ETH")
MARKET_RULES = ("positive_payoff", "block_reversal", "block_headwind", "require_tailwind")
CONTRACT_RULES = ("block_contract_countertrend", "block_contract_reversal")


def closed_market(bars):
    hourly = bars.loc[~bars.index.duplicated(keep="last")].sort_index().asfreq("1h")
    close = hourly.close.where(hourly.close.gt(0.) & hourly.volume.gt(0.))
    returns = trend.closed_returns(close)
    return pd.DataFrame({"latest_4h": returns[4], "preceding_24h": returns[24].shift(4)})


def hourly_archive(ticker, years):
    archive = OVERLAP.TWO.movement.archive
    parts = []
    for year in years:
        try:
            parts.append(archive.history(year, ticker)[["close", "volume"]])
        except FileNotFoundError:
            continue
    if parts:
        return closed_market(pd.concat(parts))
    return pd.DataFrame(columns=["latest_4h", "preceding_24h"], index=pd.DatetimeIndex([]), dtype=float)


def phases(offers, market):
    direction = offers.verdict.map({"LONG": 1., "SHORT": -1.})
    if direction.isna().any() or not offers.signal_at.eq(offers.signal_at.dt.floor("h")).all():
        raise ValueError("Market transitions require known sides and intact hourly signal clocks")
    cutoff = offers.signal_at - HOUR
    columns = {ticker: values.reindex(cutoff).set_axis(offers.index).mul(direction, axis=0) for ticker, values in market.items()}
    signed = pd.concat(columns, axis=1)
    latest = signed.xs("latest_4h", axis=1, level=1)
    preceding = signed.xs("preceding_24h", axis=1, level=1)
    known = signed.notna().all(axis=1)
    tailwind, headwind = latest.gt(0.).all(axis=1), latest.lt(0.).all(axis=1)
    previous_tailwind, previous_headwind = preceding.gt(0.).all(axis=1), preceding.lt(0.).all(axis=1)
    phase = pd.Series("mixed", index=offers.index)
    phase.loc[tailwind] = "tailwind"
    phase.loc[headwind] = "headwind"
    phase.loc[tailwind & previous_headwind] = "favorable_reversal"
    phase.loc[headwind & previous_tailwind] = "adverse_reversal"
    phase.loc[~known] = "unverified"
    signed.columns = [f"{ticker.lower()}_{interval}_position_pct" for ticker, interval in signed.columns]
    return offers.assign(market_phase=phase, last_closed_hour_end_kst=offers.signal_at.where(known)).join(signed)


def contract_context(offers, years):
    parts = []
    for ticker, rows in offers.groupby("ticker", sort=False):
        prices = hourly_archive(ticker, years).reindex(rows.signal_at - HOUR).set_axis(rows.index)
        signed = prices.mul(rows.verdict.map({"LONG": 1., "SHORT": -1.}), axis=0)
        parts.append(signed.add_prefix("contract_").add_suffix("_position_pct"))
    featured = offers.join(pd.concat(parts), validate="one_to_one")
    market = (featured.btc_latest_4h_position_pct + featured.eth_latest_4h_position_pct) / 2
    recent = featured.contract_latest_4h_position_pct
    return featured.assign(contract_phase_verified=featured.contract_preceding_24h_position_pct.notna() & recent.notna() & market.notna(),
                           contract_countertrend=recent.lt(0.) & recent.lt(market),
                           contract_reversal=recent.lt(0.) & recent.lt(market) & featured.contract_preceding_24h_position_pct.gt(0.))


def apply_rule(offers, rule):
    if rule == "positive_payoff":
        return offers
    if rule in CONTRACT_RULES:
        return offers.loc[offers.contract_phase_verified & ~offers[rule.removeprefix("block_")]]
    phase = offers.market_phase
    allowed = {"block_reversal": ~phase.isin(["adverse_reversal", "unverified"]),
               "block_headwind": ~phase.isin(["headwind", "adverse_reversal", "unverified"]),
               "require_tailwind": phase.isin(["tailwind", "favorable_reversal"])}
    return offers.loc[allowed[rule]]


def weekly_source(panel, references):
    report_bytes = OVERLAP.timing.OUTPUT.read_bytes()
    funding_bytes = AUDIT.CASH.OUTPUT.read_bytes()
    weekly = json.loads(report_bytes)
    funded = json.loads(funding_bytes)
    if not weekly["reference_sha256"] == funded["references"]["funding_sha256"] == references["funding_sha256"]:
        raise ValueError("The transition replay needs the same stored weekly and funded bets")
    rows = panel.loc[panel[OVERLAP.ORIGINAL] & panel.probability.ge(TARGET)]
    rows = rows.assign(adverse_wick_to_atr=rows.adverse_wick)
    pieces = []
    for year, group in rows.groupby(rows.signal_at.dt.year):
        offered = payoff.downside.weekly_choices(OVERLAP.rank.best(group, payoff.BASE), weekly["results"][str(year)])
        expected = funded["archived"]["original_weekly_regime_evidence"].get(str(year))
        if expected is not None:
            observed = AUDIT.quality(AUDIT.execute(offered, payoff.BASE))
            if observed["unverified"] or any(observed["verified"][key] != value for key, value in expected["all"]["with_funding"].items()):
                raise ValueError(f"{year}: the weekly payouts no longer match their independent funding receipts")
        pieces.append(offered)
    return pd.concat(pieces), {"weekly_sha256": sha256(report_bytes).hexdigest(), "cashflow_sha256": sha256(funding_bytes).hexdigest()}


def net_additions(weekly, extra):
    if extra.signal_at.isin(weekly.signal_at).any():
        raise ValueError("An extra signal must leave the weekly strategy first choice on its own clock")
    before = AUDIT.execute(weekly, payoff.BASE)
    combined = AUDIT.execute(pd.concat([weekly, extra]), payoff.BASE)
    added = combined.loc[~combined.index.isin(before.index)]
    displaced = before.loc[~before.index.isin(combined.index)]
    return combined, added, displaced


def choose(weekly, extra, rules=MARKET_RULES, *, filter_rule=apply_rule):
    if len(extra) < MIN_CALIBRATION or extra.block_start.nunique() < 3:
        return None
    months = sorted(extra.block_start.unique())
    results = []
    for name in rules:
        picked = filter_rule(extra, name)
        _, added, lost = net_additions(weekly, picked)
        stats = AUDIT.quality(added)
        if len(added) < MIN_CALIBRATION or added.block_start.nunique() < 3 or len(lost) or not AUDIT.qualifies(stats):
            continue
        omissions = []
        for month in months:
            _, kept, omitted = net_additions(weekly.loc[weekly.block_start.ne(month)], picked.loc[picked.block_start.ne(month)])
            view = AUDIT.quality(kept)
            if len(omitted) or not AUDIT.qualifies(view):
                break
            omissions.append(view["verified"]["sum_net_pct"])
        if len(omissions) == len(months):
            results.append({"rule": name, "past_additions": len(added), "worst_month_out_net_pct": min(omissions),
                            "prior_net_pct": stats["verified"]["sum_net_pct"]})
    return max(results, key=lambda outcome: (outcome["worst_month_out_net_pct"], outcome["past_additions"]), default=None)


def adaptive(weekly, extra, rules=MARKET_RULES, *, filter_rule=apply_rule, holdout=AUDIT.HOLDOUT):
    pieces, receipts = [], []
    for month, offered in extra.loc[extra.signal_at.ge(holdout)].groupby("block_start", sort=True):
        past_base = AUDIT.recent(weekly, month)
        past_extra = AUDIT.recent(extra, month)
        latest = max((data.complete_at.max() for data in (past_base, past_extra) if len(data)), default=None)
        decisions = {}
        for side, batch in offered.groupby("verdict"):
            same_side = past_extra.loc[past_extra.verdict.eq(side)]
            fallback = choose(past_base, same_side, rules, filter_rule=filter_rule)
            for state, candidates in batch.groupby("market_regime"):
                earlier = same_side.loc[same_side.market_regime.eq(state)]
                enough = len(earlier) >= MIN_CALIBRATION and earlier.block_start.nunique() >= 3
                rule = choose(past_base, earlier, rules, filter_rule=filter_rule) if enough else fallback
                picked = candidates.iloc[:0] if rule is None else filter_rule(candidates, rule["rule"])
                pieces.append(picked)
                decisions[f"{state}/{side}"] = {"scope": "regime_and_side" if enough else "side", "prior_local_offers": len(earlier),
                                                 "rule": rule, "offered": len(candidates), "admitted": len(picked)}
        receipts.append({"month_kst": month.isoformat(), "last_prior_exit_kst": latest.isoformat() if latest is not None else None,
                         "contexts": decisions})
    return (pd.concat(pieces) if pieces else extra.iloc[:0]), receipts


def assessment(weekly, offers):
    combined, new, removed = net_additions(weekly, offers)
    months = sorted(set(new.block_start) | set(removed.block_start))
    result = AUDIT.quality(new)
    omitted = {}
    for month in months:
        _, added, displaced = net_additions(weekly.loc[weekly.block_start.ne(month)], offers.loc[offers.block_start.ne(month)])
        omitted[month.isoformat()] = {"additions": AUDIT.quality(added), "weekly_positions_displaced": len(displaced)}
    ready = (len(new) >= MIN_CALIBRATION and new.block_start.nunique() >= 3 and not len(removed) and AUDIT.qualifies(result)
             and all(not proof["weekly_positions_displaced"] and AUDIT.qualifies(proof["additions"]) for proof in omitted.values()))
    return {"portfolio": AUDIT.quality(combined), "added_only": result, "weekly_positions_displaced": len(removed),
            "total_net_delta_pct": float(new.net_pct.sum() - removed.net_pct.sum()), "omit_each_month": omitted,
            "added_by_phase_and_regime_side": {f"{regime}/{side}/{phase}": AUDIT.quality(rows) for (regime, side, phase), rows in
                                               new.groupby(["market_regime", "verdict", "market_phase"])},
            "passed_incremental_validation": bool(ready)}


def same_count(added, rule, *, filter_rule=apply_rule):
    selected = filter_rule(added, rule)
    reference = matched_count(added, selected, payoff.BASE)
    def difference(chosen, benchmark):
        return {"net_delta_pct": float(chosen.sum() - benchmark.sum()),
                "losses_avoided": int(benchmark.le(0.).sum() - chosen.le(0.).sum()),
                "severe_losses_avoided": int(benchmark.le(payoff.TAIL).sum() - chosen.le(payoff.TAIL).sum())}
    omitted = {month.isoformat(): difference(selected.loc[selected.block_start.ne(month), "net_pct"],
                                            reference.loc[reference.block_start.ne(month), "net_pct"])
               for month in sorted(selected.block_start.unique())}
    delta = difference(selected.net_pct, reference.net_pct)
    robust = (len(selected) >= MIN_CALIBRATION and len(omitted) >= 3 and AUDIT.qualifies(AUDIT.quality(selected))
              and all(verdict["net_delta_pct"] > 0. and verdict["losses_avoided"] > 0. for verdict in (delta, *omitted.values())))
    return {"selected": AUDIT.quality(selected), "same_count_raw_score": AUDIT.quality(reference), **delta,
            "omit_each_month": omitted, "passed_same_count": bool(robust)}


def main(args):
    ledger, refs, funding = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    known = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    panel = payoff.add_features(ledger, args.expanded_cache, known)
    weekly, weekly_refs = weekly_source(panel, refs)
    offers = panel.loc[panel.probability.ge(TARGET) & ~panel.signal_at.isin(weekly.signal_at)]
    years = sorted({int(ledger.signal_at.dt.year.min()), int(ledger.signal_at.dt.year.max())})
    featured = contract_context(phases(offers, {ticker: hourly_archive(ticker, years) for ticker in MARKETS}), years)
    scored = featured.loc[payoff.expected_payoff(featured.probability, featured.prior_gain, featured.prior_loss, 0.).gt(0.)]
    alternative, calendar = adaptive(weekly, scored)
    all_rules = (*MARKET_RULES, *CONTRACT_RULES)
    contract_alternative, contract_calendar = adaptive(weekly, scored, all_rules)
    comparisons = {}
    for year, group in scored.groupby(scored.signal_at.dt.year):
        base = weekly.loc[weekly.signal_at.dt.year.eq(year)]
        _, baseline_added, _ = net_additions(base, group)
        comparisons[str(year)] = {"weekly_only": AUDIT.quality(AUDIT.execute(base, payoff.BASE)),
                                  "candidate_slots": len(group), "market_phase_verified": int(group.market_phase.ne("unverified").sum()),
                                  "contract_phase_verified": int(group.contract_phase_verified.sum()),
                                  "positive_payoff_phase_counts": baseline_added.market_phase.value_counts().to_dict(),
                                  "fixed_policies": {name: assessment(base, apply_rule(group, name)) for name in all_rules},
                                  "same_count_diagnostic": {name: same_count(baseline_added, name) for name in all_rules if name != "positive_payoff"},
                                  "score_order_within_regime_and_phase": score_win_order(
                                      baseline_added, "probability", ("block_start", "market_regime", "verdict", "market_phase"))}
        without_payoff = featured.loc[featured.signal_at.dt.year.eq(year)]
        comparisons[str(year)]["raw_55_without_payoff_filter"] = {
            "unfiltered": assessment(base, without_payoff),
            "block_contract_reversal": assessment(base, apply_rule(without_payoff, "block_contract_reversal"))}
        if year == AUDIT.HOLDOUT.year:
            comparisons[str(year)]["learned_monthly"] = assessment(base, alternative)
            comparisons[str(year)]["learned_monthly_with_contract_context"] = assessment(base, contract_alternative)
    market_fields = [field for field in featured if field.endswith("_position_pct")]
    feature_hash = sha256(featured[market_fields].to_json(orient="split", double_precision=15, date_format="iso").encode()).hexdigest()
    write_json(OUTPUT, {"references": {**refs, **weekly_refs, "closed_hour_features_sha256": feature_hash},
                        "funding_coverage": funding, "market_contracts": [f"{ticker}USDT" for ticker in MARKETS],
                        "recent_hours": 4, "preceding_hours_excluding_recent": 24, "win_floor": TARGET,
                        "fee_per_side": AUDIT.FEE, "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                        "monthly_choices": calendar, "monthly_choices_with_contract_context": contract_calendar, "years": comparisons,
                        "protocol": ("Evaluate supplementary positive-payoff entries after giving the verified weekly strategy "
                                     "priority at its own clocks. Classify the direction of the last four closed hours in both BTC "
                                     "and ETH and compare it to the preceding, disjoint 24 hours. Compute every feature before "
                                     "the signal. Also test a contract moving against the position both absolutely and relative "
                                     "to the mean of BTC and ETH, with and without a prior trend reversal. The equal-count "
                                     "comparison ranks already booked additions within the same month, regime and side. "
                                     "Monthly market-regime and side choices use only earlier settled and verified "
                                     "additions. Adoption requires incremental profit, 55% wins, no displaced weekly positions, "
                                     "and 55% plus positive incremental net after dropping each month. All arms retain the 4h hold.")})
    print("2026", {name: values["added_only"] for name, values in comparisons["2026"]["fixed_policies"].items()}, flush=True)


if __name__ == "__main__":
    main(AUDIT.arguments(__doc__, include_audit_only=False))
