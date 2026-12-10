"""Test whether a prior-only BTC volatility veto helps the existing 55% entries."""
import argparse
from pathlib import Path

import pandas as pd

import score_entry_binance_candle_funding_continuation_veto as controls
import score_entry_binance_candle_funding_protective_exits as archived
import score_entry_binance_candle_funding_relative_volatility as volatility
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from score_entry_policy_stability_audit import target_hit
from simulation_review import write_json


PLAN = volatility.PLAN
OUTPUT = PLAN.blend.OUTPUT.with_name("score_entry_binance_candle_funding_market_volatility_veto.json")
BANDS = ("quiet", "normal", "turbulent")


def learn(prior):
    rules = []
    if len(prior) < MIN_CALIBRATION or prior.block_start.nunique() < 3:
        return {"eligible_history_slots": len(prior), "rule": None}
    for name in BANDS:
        kept = prior.loc[prior.volatility_band.ne(name)]
        if not MIN_CALIBRATION <= len(kept) < len(prior) or kept.block_start.nunique() < 3 or not target_hit(kept.net_pct):
            continue
        evidence = controls.compare(prior, kept)
        omissions = evidence["omit_each_month"]
        gains = [result["same_count_net_delta_pct"] for result in omissions.values()]
        if min(gains) > 0 and all(target_hit(kept.loc[kept.block_start.ne(pd.Timestamp(month)), "net_pct"])
                                  and result["same_count_deep_losses_avoided"] >= 0 for month, result in omissions.items()):
            rules.append({"excluded_band": name, "worst_omission_gain_pct": min(gains), "retained_slots": len(kept)})
    rule = max(rules, key=lambda item: (item["worst_omission_gain_pct"], item["retained_slots"]), default=None)
    return {"eligible_history_slots": len(prior), "rule": rule}


def evaluate(book):
    output = {}
    for year in range(2023, 2027):
        sample = book.loc[book.signal_at.dt.year.eq(year)]
        frames, receipts = [], []
        for month, offered in sample.groupby("block_start", sort=True):
            known = book.loc[book.complete_at.lt(month) & book.signal_at.ge(month - controls.LOOKBACK)]
            pooled, rules = learn(known), {}
            by_side = {side: learn(known.loc[known.verdict.eq(side)]) for side in offered.verdict.unique()}
            for (regime, side), rows in offered.groupby(["market_regime", "verdict"]):
                local = learn(known.loc[known.market_regime.eq(regime) & known.verdict.eq(side)])
                source, rule = PLAN.pooled.choose_evidence(local, by_side[side], pooled)
                rules[f"{regime}/{side}"] = {"source": source, "rule": rule}
                frames.append(rows.loc[rows.volatility_band.ne(rule["excluded_band"])] if rule else rows)
            latest = known.complete_at.max()
            receipts.append({"month_kst": month.isoformat(), "last_known_settlement_kst": latest.isoformat() if pd.notna(latest) else None,
                             "decisions": rules})
        chosen = pd.concat(frames).sort_index() if frames else sample.iloc[:0]
        output[str(year)] = {"unfiltered": controls.metrics(sample), "frozen_probability_monthly_veto": controls.compare(sample, chosen),
                             "monthly_decisions": receipts, "exclude_normal_diagnostic": controls.compare(sample, sample.loc[sample.volatility_band.ne("normal")])}
    return output


def main(proposal_cache, baseline_cache, expanded_cache):
    references, books = archived.entry_books(proposal_cache, baseline_cache, expanded_cache)
    market = volatility.market_ratio(2026)
    results = {}
    for name, entries in books.items():
        ratio = market.reindex(entries.signal_at - volatility.HOUR).set_axis(entries.index)
        book = entries.assign(volatility_band=volatility.band(ratio))
        results[name] = evaluate(book)
        for year, evidence in results[name].items():
            row = evidence["frozen_probability_monthly_veto"]["results"]
            static = evidence["exclude_normal_diagnostic"]
            print(name, year, row["n"], row["wins"], round(row["sum_net_pct"], 2), "static comparison",
                  round(static["net_delta_vs_same_count_pct"], 2), flush=True)
    write_json(OUTPUT, {"references": references, "results": results, "win_floor": TARGET,
                        "hold_minutes": PLAN.TWO.movement.minute.HOLD_MINUTES, "entry_delay_minutes": PLAN.TWO.cohort.PRIMARY_DELAY,
                        "fee_per_side": PLAN.funding.ARCHIVE.FEE, "slippage_per_side": PLAN.funding.ARCHIVE.SLIP,
                        "protocol": ("Keep the probability, side, quotes and costs fixed. Compare a retrospective check on normal BTC "
                                     "volatility with monthly one-band vetoes selected only from earlier settled booked trades. Learn "
                                     "from the prior 12 months with at least 12 retained trades, positive net and a 55% win rate. "
                                     "Require higher total net after omitting each prior month and no increase in deep losses, with "
                                     "the same counts by month, regime and side. Keep every original trade when no rule qualifies. "
                                     "Rejected trades do not create replacement entries.")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal-cache", type=Path, required=True)
    parser.add_argument("--baseline-cache", type=Path, required=True)
    parser.add_argument("--expanded-cache", type=Path, required=True)
    args = parser.parse_args()
    main(args.proposal_cache, args.baseline_cache, args.expanded_cache)
