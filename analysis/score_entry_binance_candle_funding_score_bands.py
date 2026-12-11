"""Test a maximum confidence score against lower-bound-only Binance entry rules."""
import pandas as pd

import score_entry_binance_candle_funding_market_transition as transition
from score_entry_net_policy_audit import TARGET, score_win_order
from simulation_review import write_json


AUDIT = transition.AUDIT
PAYOFF = transition.payoff
OUTPUT = PAYOFF.OUTPUT.with_stem("score_entry_binance_candle_funding_score_bands")
HOLDOUT = pd.Timestamp("2025-01-01")
FIXED_FLOOR = "55_and_up"
LOWER_ONLY = {FIXED_FLOOR: (TARGET, None), "60_and_up": (.60, None), "65_and_up": (.65, None),
              "70_and_up": (.70, None)}
BOUNDED = {"55_to_60": (TARGET, .60), "55_to_65": (TARGET, .65), "55_to_70": (TARGET, .70),
           "55_to_75": (TARGET, .75), "60_to_65": (.60, .65), "60_to_70": (.60, .70),
           "60_to_75": (.60, .75), "65_to_75": (.65, .75)}
RULES = {**LOWER_ONLY, **BOUNDED}
SCORE_CONTEXT = ("block_start", "market_regime", "verdict", AUDIT.realized.ORIGINAL)


def score_band(rows, label):
    lower, upper = RULES[label]
    eligible = rows.probability.ge(lower)
    if upper is not None:
        eligible &= rows.probability.lt(upper)
    return rows.loc[eligible]


def same_actions(rows, reference):
    return pd.MultiIndex.from_frame(rows[AUDIT.ACTION]).isin(pd.MultiIndex.from_frame(reference[AUDIT.ACTION]))


def band_readback(book):
    """Keep the chosen contract, direction and time fixed when assessing ranking."""
    result = {}
    bands = pd.cut(book.probability, [TARGET, .60, .65, .70, .75, .80, 1.01], right=False)
    for (state, side), rows in book.groupby(["market_regime", "verdict"]):
        result[f"{state}/{side}"] = {
            "raw_score_order": score_win_order(rows, "probability", SCORE_CONTEXT),
            "net_return_by_band": {str(band): AUDIT.quality(group)
                                   for band, group in rows.groupby(bands.loc[rows.index], observed=True)}}
    return result


def cap_effect(weekly, offers, rule):
    lower, _ = RULES[rule]
    suffix = next(label for label, (floor, _) in LOWER_ONLY.items() if floor == lower)
    allowed = score_band(offers, rule)
    floor_only = score_band(offers, suffix)
    _, before, displaced_before = transition.net_additions(weekly, floor_only)
    _, after, displaced_after = transition.net_additions(weekly, allowed)
    removed, added = before.loc[~same_actions(before, after)], after.loc[~same_actions(after, before)]
    return {"same_lower_floor": suffix, "upper_cap_excluded_offers": len(floor_only) - len(allowed),
            "excluded_booked_trades": AUDIT.quality(removed), "replacement_booked_trades": AUDIT.quality(added),
            "incremental_net_delta_vs_same_floor_pct": float(after.net_pct.sum() - before.net_pct.sum()),
            "change_in_incumbent_displacements": len(displaced_after) - len(displaced_before)}


def evaluate(weekly, offered):
    banks = {}
    for family, rules in (("lower_bound_only", LOWER_ONLY), ("allow_upper_bound", RULES)):
        selected, receipts = transition.adaptive(weekly, offered, rules, filter_rule=score_band, holdout=HOLDOUT)
        banks[family] = selected, receipts
    output = {}
    for year, rows in offered.groupby(offered.signal_at.dt.year):
        incumbent = weekly.loc[weekly.signal_at.dt.year.eq(year)]
        _, raw, _ = transition.net_additions(incumbent, rows)
        fixed, matched = {}, {}
        for rule in RULES:
            selected = score_band(rows, rule)
            fixed[rule] = transition.assessment(incumbent, selected)
            if rule != FIXED_FLOOR:
                matched[rule] = transition.same_count(raw, rule, filter_rule=score_band)
        annual = {"incumbent": AUDIT.quality(AUDIT.execute(incumbent, PAYOFF.BASE)), "raw_additions": band_readback(raw),
                  "fixed_policy_diagnostics": fixed, "equal_count": matched,
                  "cap_effect_at_same_lower_cut": {rule: cap_effect(incumbent, rows, rule) for rule in BOUNDED}}
        if year >= HOLDOUT.year:
            adaptive = {}
            for family, (selected, _) in banks.items():
                accepted = selected.loc[selected.signal_at.dt.year.eq(year)]
                adaptive[family] = {
                    "comparison": transition.assessment(incumbent, accepted),
                    "equal_count": transition.same_count(raw, family,
                                                        filter_rule=lambda book, _: book.loc[same_actions(book, accepted)])}
            annual["adaptive_holdout"] = adaptive
        output[str(year)] = annual
        print(year, {name: (group["added_only"]["verified"]["n"], group["added_only"]["verified"]["wins"],
                           round(group["added_only"]["verified"]["sum_net_pct"], 2)) for name, group in fixed.items()}, flush=True)
    return output, {family: receipt for family, (_, receipt) in banks.items()}


def main(args):
    ledger, refs, funding = AUDIT.load_outcomes(args.proposal_cache, args.expanded_cache, args.funding_cache)
    models = {key: refs[key] for key in ("funding_sha256", "spacing_sha256")}
    panel = PAYOFF.add_features(ledger, args.expanded_cache, models)
    weekly, weekly_refs = transition.weekly_source(panel, refs)
    extra = panel.loc[panel.probability.ge(TARGET) & ~panel.signal_at.isin(weekly.signal_at)]
    years = sorted({int(panel.signal_at.dt.year.min()), int(panel.signal_at.dt.year.max())})
    extra = transition.phases(extra, {ticker: transition.hourly_archive(ticker, years) for ticker in transition.MARKETS})
    print("Comparing", len(extra), "eligible offers with", len(weekly), "incumbent offers before non-overlap checks", flush=True)
    output, monthly = evaluate(weekly, extra)
    write_json(OUTPUT, {"references": {**refs, **weekly_refs}, "funding_coverage": funding, "rules": RULES,
                        "holdout_starts_kst": HOLDOUT.isoformat(), "win_floor": TARGET, "fee_per_side": AUDIT.FEE,
                        "slippage_per_side": AUDIT.SLIP, "entry_delay_minutes": 5, "hold_minutes": 240,
                        "monthly_training_receipts": monthly, "annual": output,
                        "protocol": ("Compare minimum-score policies with half-open score intervals while retaining the incumbent "
                                     "weekly positions. Rank all booked actions at the original probability and compare matched "
                                     "counts within year, month, regime and side. For each calendar month, choose a rule from "
                                     "historical funded outcomes already known before the boundary, otherwise leave the proposed "
                                     "incremental slot empty. Evaluate 2025 and 2026 separately. Keep historical static cut results "
                                     "diagnostic and report both exclusions and replacements when adding an upper cap.")})


if __name__ == "__main__":
    main(AUDIT.arguments(__doc__, include_audit_only=False))
