"""Measure prospective outcomes on exactly matched paper decision clocks."""
import pandas as pd

from score_entry_binance_candle_paper_audit import REGIMES, SIDES, score_accuracy
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, observed_target


IDENTITY = ("signal_at", "ready_at", "fill_at", "complete_at", "regime", "candidates")
POLICIES = {"fixed_wick": "wick_admitted", "monthly": "monthly_admitted"}


def admission_pair(rows, arm):
    before = rows.wick_admitted_base.eq(1)
    after = rows[f"{arm}_challenger"].eq(1)
    first = rows.net_pct_base.loc[before]
    second = rows.net_pct_challenger.loc[after]
    both = before & after
    changed = (rows.net_pct_challenger.where(after, 0.) - rows.net_pct_base.where(before, 0.))
    monthly = {}
    if len(rows):
        months = pd.to_datetime(rows.signal_at_base, format="ISO8601").dt.to_period("M").astype(str)
        for month in sorted(months.unique()):
            retained = months.ne(month)
            monthly[month] = {"challenger": observed_target(second.loc[retained.reindex(second.index)]),
                              "net_delta_pct": float(changed.loc[retained].sum())}
    challenger = observed_target(second)
    qualifies = bool(challenger["n"] >= MIN_CALIBRATION and challenger["meets_55_and_positive_net_in_this_sample"]
                     and len(monthly) >= 2 and all(item["challenger"]["meets_55_and_positive_net_in_this_sample"]
                                                  for item in monthly.values()))
    return {"baseline": observed_target(first), "challenger": challenger, "net_delta_pct": float(changed.sum()),
            "shared_admissions": int(both.sum()), "baseline_only_admissions": int((before & ~after).sum()),
            "challenger_only_admissions": int((after & ~before).sum()),
            "shared_admission_net_delta_pct": float((rows.net_pct_challenger - rows.net_pct_base).loc[both].sum()),
            "omit_each_month": monthly, "passes_prospective_55_profit_and_month_omissions": qualifies}


def matched_score_accuracy(settled, suffix):
    probability, outcome = f"probability_{suffix}", f"net_pct_{suffix}"
    eligible = settled.loc[settled[probability].ge(TARGET)]
    by_context = {
        f"{regime}/{side}": score_accuracy(
            settled.loc[settled[f"regime_{suffix}"].eq(regime) & settled[f"verdict_{suffix}"].eq(side)], probability, outcome)
        for regime in REGIMES for side in SIDES
    }
    return {"all": score_accuracy(settled, probability, outcome), "at_or_above_55": score_accuracy(eligible, probability, outcome),
            "by_regime_and_side": by_context}


def evidence(baseline, challenger, *, policy_names=POLICIES):
    # Record link failures explicitly and leave them out of the performance sample.
    challenger = challenger.rename(columns={"monthly_admitted": "monthly_admitted_challenger"})
    repeated = challenger.baseline_signal_id.duplicated(keep=False)
    errors = [{"challenger_signal_id": int(item), "reason": "duplicate_baseline_link"} for item in challenger.id.loc[repeated]]
    paired = baseline.merge(challenger.loc[~repeated], left_on="id", right_on="baseline_signal_id", how="right",
                            suffixes=("_base", "_challenger"), validate="one_to_one", indicator=True)
    absent = paired._merge.ne("both")
    different = pd.Series(False, index=paired.index)
    for field in IDENTITY:
        different |= paired[f"{field}_base"].ne(paired[f"{field}_challenger"])
    errors.extend({"challenger_signal_id": int(row.id_challenger),
                   "reason": "baseline_unavailable_or_failed_audit" if row.link_status != "both" else "decision_clock_or_candidate_mismatch"}
                  for row in paired.loc[absent | different].rename(columns={"_merge": "link_status"}).itertuples())
    matched = paired.loc[~(absent | different)]
    sealed = matched.loc[matched.sealed_at_base.notna() & matched.sealed_at_challenger.notna()]
    settled = sealed.loc[sealed.net_pct_base.notna() & sealed.net_pct_challenger.notna()]
    return {"status": "link_errors" if errors else "available" if len(settled) else "awaiting_shared_settlements",
            "paired_sealed_clocks": len(sealed), "paired_settled_clocks": len(settled),
            "different_actions": int((settled.ticker_base.ne(settled.ticker_challenger) |
                                      settled.verdict_base.ne(settled.verdict_challenger)).sum()),
            "score_accuracy": {"baseline": matched_score_accuracy(settled, "base"),
                               "challenger": matched_score_accuracy(settled, "challenger")},
            "link_errors": errors, "policies": {name: admission_pair(settled, POLICIES[name]) for name in policy_names}}
