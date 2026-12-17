"""Attribute fixed-entry losses and test a two-model direction correction."""

import json
import numpy as np
import pandas as pd

import score_entry_binance_candle_cost_headroom as costs
import score_entry_binance_candle_disagreement_nomination as dissent
import score_entry_binance_candle_market_rank_transfer as rank
from score_entry_net_policy_audit import MIN_CALIBRATION, MIN_CONFIRMATION_MONTHS, TARGET, kst_now, observed_target
from simulation_review import write_json


PARENT, REPLAY = rank.PARENT, rank.REPLAY
OUT = PARENT.OUT.with_stem("score_entry_binance_candle_direction_recovery")
WINDOW = pd.Timedelta(days=180)


def paired_label_forecasts(parent, labels):
    raw = PARENT.REF.PARSE(pd.DataFrame(parent["plan"][dissent.RAW]))
    columns = ["verdict", "probability", "price_up_probability", "price_down_probability", "signed_strength"]
    forecasts = []
    for model in (dissent.HOURLY, dissent.MINUTE):
        rows = PARENT.REF.PARSE(pd.DataFrame([row for label in labels for row in label[model]]))
        joined = raw[PARENT.REF.KEYS].merge(rows[[*PARENT.REF.KEYS, *columns]], on=PARENT.REF.KEYS,
                                           how="left", validate="one_to_one")
        up, down = joined.price_up_probability, joined.price_down_probability
        if (not np.allclose(joined.signed_strength, up - down, atol=1.e-10, rtol=0.)
                or not joined.verdict.eq(np.where(up.ge(down), "LONG", "SHORT")).all()
                or not joined.probability.between(0., np.maximum(up, down) + 1.e-10).all()):
            raise ValueError("Each frozen label model must retain one coherent price distribution and paid score")
        forecasts.append(joined)

    first, second = forecasts
    established = PARENT.REF.PARSE(pd.DataFrame(parent["plan"][dissent.MINUTE]))
    identity = [*PARENT.REF.KEYS, *columns]
    if not established[identity].equals(second[identity]):
        raise ValueError("Use the original minute-label forecasts from the archived comparison")
    return raw, first, second


def reversal_forecast(parent, labels):
    raw, first, second = paired_label_forecasts(parent, labels)
    agree = first.verdict.eq(second.verdict) & first.verdict.ne(raw.verdict)
    return raw.assign(cohort=raw.cohort.where(raw.cohort.eq("primary_2026"), "other_calendars"),
                      two_opposite_votes=agree, proposed_side=first.verdict.where(agree),
                      proposed_up=((first.price_up_probability + second.price_up_probability) / 2.).where(agree),
                      proposed_down=((first.price_down_probability + second.price_down_probability) / 2.).where(agree),
                      proposed_score=np.minimum(first.probability, second.probability).where(agree))


def funded_pair(raw):
    long = raw.verdict.eq("LONG")
    frame = raw.assign(direction_hit=raw.price_sign.eq(np.where(long, 1., -1.)),
                       net_pct=raw.long_net_pct.where(long, raw.short_net_pct))
    reverse = frame.assign(verdict=frame.verdict.map({"LONG": "SHORT"}),
                           direction_hit=frame.price_sign.eq(np.where(long, -1., 1.)),
                           net_pct=frame.short_net_pct.where(long, frame.long_net_pct))
    priced = costs.cash_breakdown(frame)
    if not np.allclose(priced.price_sign, frame.price_sign, atol=1.e-10, rtol=0.):
        raise ValueError("The original receipts must reproduce the observed physical price direction")
    return priced, reverse


def recovery_bound(fixed, opposite):
    required = (round(100 * TARGET) * len(fixed) + 99) // 100
    need_wins = max(0, required - int(fixed.net_pct.gt(0.).sum()))
    # Count only changes that replace a loss with an actual profitable and directionally correct exit.
    eligible = fixed.net_pct.le(0.) & opposite.net_pct.gt(0.) & opposite.direction_hit
    gains = (opposite.net_pct - fixed.net_pct).loc[eligible].sort_values(ascending=False)
    original_net = float(fixed.net_pct.sum())
    if not len(fixed) or len(gains) < need_wins or original_net + gains.sum() <= 0.:
        needed = None
    elif original_net > 0.:
        needed = need_wins
    else:
        needed = max(need_wins, int(gains.cumsum().searchsorted(-original_net, side="right")) + 1)
    return {"wins_required": required, "additional_wins_required": need_wins,
            "correctable_price_losses": int(eligible.sum()),
            "both_paid_directions_nonpositive": int((fixed.net_pct.le(0.) & opposite.net_pct.le(0.)).sum()),
            "minimum_profitable_reversals_for_55_and_positive_net": needed,
            "net_if_all_profitable_direction_repairs_pct": original_net + float(gains.sum())}


def comparison(base, opposite):
    evidence = REPLAY.robust_comparison(base, opposite)
    difference = int(opposite.direction_hit.sum() - base.direction_hit.sum())
    return {**evidence, "actual_direction_delta": difference, "passes": bool(evidence["passes"] and difference >= 0)}


def sequential_switch(fixed, opposite, target=None):
    transitions, actions = [], []
    for (state, original_side), rows in fixed.groupby(["market_regime", "verdict"], sort=True):
        shots = rows if target is None else rows.loc[rows.cohort.eq(target)]
        reference = rows if target is None else rows.loc[rows.cohort.ne(target)]
        if len(reference) < MIN_CALIBRATION or reference.block_start.nunique() < MIN_CONFIRMATION_MONTHS:
            continue
        staged_at, confirmed = None, None
        for row in shots.itertuples():
            review = (row.signal_at - pd.Timedelta(nanoseconds=1)).floor(PARENT.walk.CADENCE)
            settled = reference.loc[reference.signal_at.ge(review - WINDOW)
                                    & (reference.complete_at + PARENT.policy.READY_LAG).lt(review)]
            if staged_at is None:
                if len(settled) < MIN_CALIBRATION or settled.block_start.nunique() < MIN_CONFIRMATION_MONTHS:
                    continue
                fit = comparison(settled, opposite.loc[settled.index])
                if fit["passes"]:
                    staged_at = review
                    transitions.append({"regime": state, "original_side": original_side, "review_at_kst": review.isoformat(),
                                        "stage": "awaiting_confirmation", "settled": fit["trial"]})
                continue
            later = settled.loc[settled.signal_at.gt(staged_at)]
            if confirmed is None:
                if len(later) < MIN_CALIBRATION or later.block_start.nunique() < MIN_CONFIRMATION_MONTHS:
                    continue
                more = comparison(later, opposite.loc[later.index])
                transitions.append({"regime": state, "original_side": original_side, "review_at_kst": review.isoformat(),
                                    "stage": "confirmed" if more["passes"] else "confirmation_failed", "settled": more["trial"]})
                if not more["passes"]:
                    staged_at = None
                    continue
                confirmed = review
            reverse = opposite.loc[later.index]
            if reverse.empty:
                continue
            physical = float(reverse.direction_hit.mean())
            paid_score = float((reverse.direction_hit & reverse.net_pct.gt(0.)).mean())
            if not (paid_score >= TARGET and physical >= paid_score and later.block_start.nunique() >= MIN_CONFIRMATION_MONTHS):
                continue
            if not costs.frontier.robust_at_cost(reverse):
                continue
            actions.append({"signal_at": row.signal_at.isoformat(), "review_at_kst": review.isoformat(),
                            "latest_confirmation_receipt_kst": (later.complete_at.max() + PARENT.policy.READY_LAG).isoformat(),
                            "regime": state, "contract": row.contract, "side": opposite.at[row.Index, "verdict"],
                            "physical_side_probability": physical, "funded_score": paid_score, "net_pct": float(opposite.at[row.Index, "net_pct"])})
    return {"transitions": transitions, "actions": actions, "funded": observed_target(pd.Series(
        [action["net_pct"] for action in actions], dtype=float))}


def main():
    parent, labels, _, carry, terms, sources = dissent.load_inputs()
    rank_report, rank_hash = PARENT.archive.source_book(rank.OUT, terms)
    sources[rank.OUT.name] = rank_hash
    plan = reversal_forecast(parent, labels)
    clock_positions = {calendar: PARENT.REF.PARSE(pd.DataFrame(rank_report["plan"][calendar][rank.lead.CALIBRATED]))
                       for calendar in rank.CALENDARS}
    sealed = PARENT.CROSS.RECORD(plan, [*PARENT.FIELDS, "two_opposite_votes", "proposed_side",
                                       "proposed_up", "proposed_down", "proposed_score"])
    report = {**terms, "status": "sealed_before_outcomes", "observed_at_kst": kst_now().isoformat(),
              "sources": sources, "plan": sealed, "seal_sha256": PARENT.STUDY.proof_hash(sealed),
              "scope": "Keep the original four-hour contract, time, fees, slippage and funding. Attribute losses and bound "
                       "same-contract recovery. Test changing direction only when the hourly and delayed-minute labels both "
                       "oppose the original forecast. Separate fixed-count diagnostics, both models' 55-point subset, and "
                       "a 180-day paired qualification followed by confirmation on strictly later settlements."}
    if OUT.exists():
        previous = json.loads(OUT.read_bytes())
        if any(previous[key] != report[key] for key in ("sources", "seal_sha256", "scope")):
            raise ValueError("The sealed direction recovery comparison must not change")
        report["observed_at_kst"] = previous["observed_at_kst"]
    else:
        write_json(OUT, report)

    exact, coverage, _ = PARENT.settled_predictions(parent, carry)
    if coverage["missing_across_all_calendars"]:
        raise ValueError("Both sides need exact historical receipts, including funding")
    paid = plan.merge(exact[dissent.RAW][[*PARENT.REF.KEYS, *PARENT.archive.PAID]], on=PARENT.REF.KEYS, validate="one_to_one")
    if len(paid) != len(plan) or any(terms[key] != value for key, value in costs.vintage.TERMS.items()):
        raise ValueError("Use the original price and execution assumptions on every paid quote")
    raw, opposite = funded_pair(paid)
    admitted = raw.loc[raw.probability.ge(TARGET)]
    reviewed = admitted.loc[admitted.two_opposite_votes]
    studies = {}
    for label, rows in dict(tuple(admitted.groupby("cohort"))).items():
        test = rows.loc[rows.two_opposite_votes]
        strict = test.loc[test.proposed_score.ge(TARGET)]
        held_index = clock_positions[label].loc[lambda tape: tape.cohort.eq(label) & tape.entry_grade.ge(rank.capacity.CUTS[2])]
        matched = held_index.merge(paid[[*PARENT.REF.KEYS, *PARENT.archive.PAID]], on=PARENT.REF.KEYS, validate="one_to_one")
        if len(matched) != len(held_index):
            raise ValueError("Every half-volume diagnostic position requires its original exact receipt")
        fixed, reverse = funded_pair(matched)
        studies[label] = {"registered_at_55": costs.attribution(rows),
                         "same_contract_recovery_bound": recovery_bound(rows, opposite.loc[rows.index]),
                         "by_regime_and_side": {f"{state}/{side}": {"attribution": costs.attribution(group),
                             "recovery_bound": recovery_bound(group, opposite.loc[group.index])}
                             for (state, side), group in rows.groupby(["market_regime", "verdict"])},
                         "two_heads_dissent": comparison(test, opposite.loc[test.index]),
                         "both_reverse_scores_at_55": comparison(strict, opposite.loc[strict.index]),
                         "half_volume_direction_calibration": {"attribution": costs.attribution(fixed),
                             "recovery_bound": recovery_bound(fixed, reverse)},
                         "earlier_other_book_and_later_confirmation": sequential_switch(reviewed, opposite, label)}
        h = studies[label]["half_volume_direction_calibration"]["attribution"]
        print(label, "half volume", h["funded"]["n"], "direction", h["actual_price_hits"], "wins", h["funded"]["wins"],
              "both reverse at 55", len(strict), "adaptive", studies[label]["earlier_other_book_and_later_confirmation"]["funded"]["n"], flush=True)
    evidence = {"books": studies, "operational_switch": sequential_switch(reviewed, opposite)}
    write_json(OUT, {**report, "status": "historical_validation", "evidence": evidence,
                     "evidence_sha256": PARENT.STUDY.proof_hash(evidence)})


if __name__ == "__main__":
    main()
