"""Replay the frozen conditional-direction rule on the separate recent price archive."""
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd

import score_entry_binance_candle_funding_cashflow as cash
import score_entry_binance_candle_funding_direction_forward as forward
import score_entry_binance_candle_funding_recent_holdout as recent
from score_entry_net_policy_audit import TARGET, observed_target
from simulation_review import write_json


OUTPUT = recent.OUTPUT.with_stem("score_entry_binance_candle_funding_direction_holdout")
BOOK = recent.COMBINED.pair.EXECUTION.DISJOINT


def compare(rows):
    above = rows.loc[rows.probability.ge(TARGET)]
    filtered = above.loc[above.direction_probability.ge(above.direction_floor)]
    baseline, challenger = BOOK(above), BOOK(filtered)
    return {"offered": len(rows), "candidate_outcomes": {"raw_55": observed_target(above.net_pct),
                                                         "with_conditional_cut": observed_target(filtered.net_pct)},
            "one_position": {"raw_55": observed_target(baseline.net_pct), "with_conditional_cut": observed_target(challenger.net_pct),
                             "displaced_clocks": baseline.loc[~baseline.index.isin(challenger.index), "signal_at"].map(pd.Timestamp.isoformat).tolist(),
                             "newly_available_clocks": challenger.loc[~challenger.index.isin(baseline.index), "signal_at"].map(pd.Timestamp.isoformat).tolist()}}


def main():
    original = recent.OUTPUT.read_bytes()
    reference = json.loads(original)
    cash_source = cash.OUTPUT.read_bytes()
    outcome = json.loads(cash_source)
    trial = json.loads(forward.PLAN.read_bytes())
    archived_ref = recent.funding.plan_store.blend.OUTPUT.read_bytes()
    archived_latest = pd.Timestamp(json.loads(archived_ref)["results"]["2026"]["latest_signal_kst"])
    first = (archived_latest + recent.COMBINED.ENTRY + recent.COMBINED.HOLD).ceil("h")
    observed = pd.Timestamp(reference["as_of_kst"])
    if outcome["recent_sha256"] != sha256(original).hexdigest() or trial["trial_revision"] != forward.signature(trial):
        raise ValueError("The price, funding and trial reports must agree with their frozen checksums")
    if trial["combined_revision"] != reference["registered_model_revision"] or trial["funding_revision"] != reference["funding_plan_revision"]:
        raise ValueError("The conditional rule must use the exact scorer that produced the first recent replay")
    terms = ("entry_delay_minutes", "hold_minutes", "fee_per_side", "slippage_per_side")
    if any(trial[key] != reference[key] or reference[key] != outcome[key] for key in terms):
        raise ValueError("The price replay and funding outcomes must use the same costs and holding times")
    if not (pd.Timestamp(trial["latest_fitting_settlement_kst"]) < pd.Timestamp(trial["month_kst"]) <= first < observed
            and pd.Timestamp(trial["registered_at_kst"]) > observed
            and max(pd.Timestamp(reference[key]) for key in ("model_latest_training_settlement_kst", "rule_latest_training_settlement_kst")) < first):
        raise ValueError("The price and cut fits must finish before the distinct historical replay")
    baseline = pd.DataFrame(reference["signals"])
    for name in ("signal_at", "timestamp", "complete_at", "block_start"):
        baseline[name] = pd.to_datetime(baseline[name])
    control = recent.COMBINED.load()
    if control is None or control["metadata"]["revision"] != trial["combined_revision"]:
        raise ValueError("The registered combined score for the holdout is missing")
    plan = recent.funding.load_plans(control)[trial["funding_revision"]]
    candidates, coverage = recent.build_candidates(control, joblib.load(recent.history.CACHE), first, observed)
    settled, errors = recent.replay(control, plan, candidates, observed)
    identity = ["signal_at", "timestamp", "complete_at", "scope", "market_regime", "verdict", "ticker", "probability", "net_pct"]
    pd.testing.assert_frame_equal(settled[identity].sort_values("signal_at").reset_index(drop=True),
                                  baseline[identity].sort_values("signal_at").reset_index(drop=True), rtol=0., atol=1e-10)
    if errors or settled.strength_probe_violations.any():
        raise ValueError("Every reproduced trade requires complete quotes and consistent strength direction")
    known = pd.DataFrame(outcome["recent_receipts"])[["signal_at", "ticker", "verdict", "net_pct", "funding_pct",
                                                     "all_in_net_pct", "mark_open_estimates", "error"]]
    known["signal_at"] = pd.to_datetime(known.signal_at)
    matches = settled.merge(known.rename(columns={"net_pct": "verified_price_net_pct"}),
                            on=["signal_at", "ticker", "verdict"], validate="one_to_one")
    if (len(matches) != len(settled) or matches.all_in_net_pct.isna().any() or matches.error.notna().any()
            or matches.mark_open_estimates.ne(0).any()
            or not np.allclose(matches.net_pct, matches.verified_price_net_pct, rtol=0., atol=1e-10)):
        raise ValueError("The replay needs exact in-position funding on the same traded path")
    rows = matches.assign(price_net_pct=matches.net_pct, net_pct=matches.all_in_net_pct,
                          direction_floor=[(trial["decisions"][f"{state}/{side}"]["rule"] or {}).get("cut")
                                           for state, side in zip(matches.market_regime, matches.verdict, strict=True)])
    views = {scope: compare(rows.loc[rows.scope.eq(scope)]) for scope in recent.COHORTS}
    details = rows.loc[rows.probability.ge(TARGET), ["signal_at", "ticker", "scope", "market_regime", "verdict", "probability",
                                                     "cost_move_probability", "direction_probability", "direction_floor",
                                                     "price_net_pct", "funding_pct", "net_pct"]].copy()
    details["signal_at"] = details.signal_at.map(pd.Timestamp.isoformat)
    details = details.astype(object)
    write_json(OUTPUT, {"status": "nonoverlapping_retrospective_direction_replay", "trial_revision": trial["trial_revision"],
                        "source_holdout_sha256": sha256(original).hexdigest(), "funding_outcomes_sha256": sha256(cash_source).hexdigest(),
                        "first_after_archive_kst": first.isoformat(), "as_of_kst": observed.isoformat(),
                        "trial_registered_at_kst": trial["registered_at_kst"], "latest_cut_fit_settlement_kst": trial["latest_fitting_settlement_kst"],
                        **{key: trial[key] for key in terms}, "coverage": coverage, "reproduced_candidates": len(rows),
                        "paired_source_tail": views["paired_long_tail"], "candidate_sets": views,
                        "all_candidates_diagnostic": compare(rows),
                        "above_55_details": details.where(details.notna(), None).to_dict("records"),
                        "protocol": ("Replay the same recent trades with frozen pre-entry data. Reproduce contract, clock, side, score "
                                     "and traded prices before applying any additional conditions. Match exact in-position funding. "
                                     "Treat the paired source-tail cohort as the source-eligible comparison. Other cohorts measure "
                                     "the cut descriptively. Historical fills precede observer registration. Separately report all "
                                     "scored outcomes and the one-position book where overlapping candidates compete.")})
    for label, group in {"paired_source_tail": views["paired_long_tail"], "all_candidates": compare(rows)}.items():
        print(label, group, flush=True)


if __name__ == "__main__":
    main()
