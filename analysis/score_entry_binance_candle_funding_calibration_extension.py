"""Replay the frozen paired calibration on later exact Binance outcomes and sealed paper signals."""
from contextlib import closing
from hashlib import sha256
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit

import score_entry_binance_candle_funding_broader_calibration as audit
import score_entry_binance_candle_funding_cashflow as cash
import score_entry_binance_candle_funding_move_and_direction as joint
import score_entry_binance_candle_funding_paired_direction as paired
import score_entry_binance_candle_funding_paper_costs as paper
import score_entry_binance_candle_funding_recent_holdout as recent
import score_entry_binance_candle_rotation_probability as logistic
from score_entry_context import entry_returns
from score_entry_net_policy_audit import TARGET
from simulation_review import write_json


OUT = joint.OUT.with_stem("score_entry_binance_candle_funding_calibration_extension")
SETTINGS = ("fee_per_side", "slippage_per_side", "entry_delay_minutes", "hold_minutes")


def replay_archived(control, plans, reference, payment_report):
    if (reference["registered_model_revision"] != control["metadata"]["revision"]
            or reference["funding_plan_revision"] not in plans or reference["quote_errors"]):
        raise ValueError("The later replay must use the verified registered scorer and its original coverage")
    observed = pd.Timestamp(reference["as_of_kst"])
    start = pd.Timestamp(reference["first_after_archive_kst"])
    candidates, _ = recent.build_candidates(control, joblib.load(recent.history.CACHE), start, observed)
    plan = plans[reference["funding_plan_revision"]]
    replay, errors = recent.replay(control, plan, candidates, observed, include_pair_inputs=True)
    if errors:
        raise ValueError(f"Could not reproduce the later price windows ({len(errors)} quote errors)")
    identities = ["signal_at", "timestamp", "complete_at", "market_regime", "verdict", "ticker", "probability", "net_pct"]
    frozen = pd.DataFrame(reference["signals"])
    for field in identities[:3]:
        frozen[field] = pd.to_datetime(frozen[field])
    pd.testing.assert_frame_equal(replay[identities].reset_index(drop=True), frozen[identities].reset_index(drop=True),
                                  rtol=0., atol=1e-10)
    known = pd.DataFrame(payment_report["recent_receipts"])
    known = known.loc[known.error.isna() & known.mark_open_estimates.eq(0) & known.all_in_net_pct.notna(),
                      [*audit.ACTION, "net_pct", "funding_pct", "all_in_net_pct"]]
    verified = replay.merge(known.assign(signal_at=pd.to_datetime(known.signal_at)).rename(columns={"net_pct": "verified_price_net"}),
                            on=audit.ACTION, validate="one_to_one")
    if not np.allclose(verified.net_pct, verified.verified_price_net, atol=1e-10, rtol=0.):
        raise ValueError("The later replay must reproduce the verified price component of each position")
    signed = verified.verdict.map({"LONG": 1., "SHORT": -1.})
    funding = -verified.funding_pct * (1. + signed * audit.SLIP) / (1. - signed * audit.SLIP)
    return verified.assign(original_score=verified.probability, move_probability=verified.cost_move_probability,
                           other_score=verified.cost_move_probability - verified.probability, net_pct=verified.all_in_net_pct,
                           opposite_side=verified.verdict.map({"LONG": "SHORT", "SHORT": "LONG"}),
                           opposite_net_pct=verified.opposite_direction_net_pct + funding)


def replay_paper(control, plans, first):
    observed = paper.kst_now()
    bridges = paper.continuity.verified_plans(control, plans)
    books, audits = paper.verified_books(control, plans, paper.JOURNALS, observed, continuity_plans=bridges)
    accepted = [book.assign(journal=label) for label, book in books.items() if audits[label]["status"] == "passed"]
    if not accepted:
        raise ValueError("No verified sealed journal could be opened")
    fields = [*audit.ACTION, "ticker", "market_regime", "timestamp", "complete_at", "block_start", "journal", "original_score",
              "other_score", "move_probability", "atr_pct", "prefill_move_pct", "net_pct", "opposite_net_pct", "opposite_side"]
    rows = pd.concat(accepted, ignore_index=True).loc[lambda frame: frame.signal_at.ge(first) & frame.settled_at.notna()]
    rows = rows.drop_duplicates(audit.ACTION)
    with closing(sqlite3.connect(f"{paper.DB.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        payments = paper.payment_windows(db, rows, observed, None, None, cached_only=True)
    funds = paper.settled_funding(rows, payments).dropna(subset=["net_pct", "opposite_probability"])
    funds = funds.assign(market_regime=funds.regime, block_start=funds.signal_at.dt.to_period("M").dt.to_timestamp())
    combined = {**plans, **bridges}
    entries = []
    for row in funds.itertuples():
        inputs = pd.DataFrame(json.loads(row.funding_receipt)["score_inputs"])
        choice = paper.funding.rank_actions(combined[row.revision], control, inputs, row.requested_weight)
        reverse_score = choice.p_native if choice.reversed else choice.p_reverse
        if (choice.contract != row.contract or choice.verdict != row.verdict
                or not np.allclose([choice.probability, reverse_score], [row.probability, row.opposite_probability], atol=1e-12, rtol=0.)):
            raise ValueError("The later paper inputs must replay both sealed probabilities")
        side = "SHORT" if row.verdict == "LONG" else "LONG"
        _, price = entry_returns(pd.Series([side]), row.entry_price, row.exit_price)
        key = (row.contract, row.signal_at.isoformat(), row.complete_at.isoformat())
        opposite = paper.cashflows(row._replace(verdict=side, net_pct=float(price.iat[0])), row.entry_price, payments[key][0])
        entries.append({key: getattr(row, key) for key in (*audit.ACTION, "ticker", "market_regime", "timestamp", "complete_at", "block_start", "journal")}
                       | {"original_score": row.probability, "other_score": row.opposite_probability,
                          "move_probability": row.probability + row.opposite_probability, "atr_pct": float(choice.atr_pct),
                          "prefill_move_pct": float(choice.signed_four) * (-1 if choice.short_origin else 1),
                          "net_pct": row.net_pct, "opposite_side": side, "opposite_net_pct": opposite["all_in_net_pct"]})
    return pd.DataFrame(entries, columns=fields), observed


def apply_frozen(rows, source):
    directions = {pd.Timestamp(item["month_kst"]): item for item in source["monthly_direction_fits"]}
    movements = {pd.Timestamp(item["month_kst"]): item for item in source["monthly_movement_fits"]}
    parts = []
    for month, group in rows.groupby("block_start", sort=True):
        d, m = directions[month], movements[month]
        if not max(pd.Timestamp(d["latest_exact_exit_kst"]), pd.Timestamp(m["latest_exit_kst"])) < month <= group.signal_at.min():
            raise ValueError("Frozen fits must end before the replayed signals")
        if not group.move_probability.gt(0.).all() or (group.net_pct.gt(0.) & group.opposite_net_pct.gt(0.)).any():
            raise ValueError("Sealed replay needs positive movement probability and mutually exclusive net winners")
        p_long = paired.raw_direction(group)
        m_design = logistic.design(group.assign(movement_prior=group.move_probability.clip(.025, .975)), "moved", context=False)
        d_design = paired.design(group)
        q = pd.Series(expit(logit(p_long.clip(.001, .999)) + d_design @ pd.Series(d["coefficients"])), index=group.index)
        move = expit(m_design @ pd.Series(m["coefficients"]))
        prior_move = group.move_probability
        p = prior_move * q.where(group.verdict.eq("LONG"), 1. - q)
        parts.append(group.assign(original_forecast=p, opposite_forecast=prior_move - p, refitted_move=move))
    return pd.concat(parts) if parts else rows.assign(original_forecast=[], opposite_forecast=[], refitted_move=[])


def summarize(rows, source):
    modes = {}
    for name, probabilities in joint.score_arms(apply_frozen(rows, source)).items():
        chosen = joint.choose_side(probabilities)
        real = audit.execute(chosen.loc[chosen.calibrated.ge(TARGET)], "calibrated")
        modes[name] = {"score_metrics": joint.calibration(probabilities) if len(probabilities) else None,
                       "at_least_55": audit.quality(real), "offered_above_55": int(chosen.calibrated.ge(TARGET).sum()),
                       "suggested_side_switches": int(chosen.verdict.ne(rows.verdict).sum()),
                       "signals_by_regime_and_original_side": {f"{state}/{side}": len(group)
                           for (state, side), group in probabilities.groupby(["market_regime", "verdict"])}}
    return {"verified_paired_outcomes": len(rows), "results": modes}


def main():
    frozen = joint.OUT.read_bytes()
    source = json.loads(frozen)
    original = recent.OUTPUT.read_bytes()
    reference = json.loads(original)
    funding = json.loads(cash.OUTPUT.read_bytes())
    if funding["recent_sha256"] != sha256(original).hexdigest() or any(
            source[key] != reference[key] or source[key] != funding[key] for key in SETTINGS):
        raise ValueError("The prior model, recent price replay and existing funding receipts must share the original costs")
    initial_end = max(pd.Timestamp(row["complete_at"]) for row in reference["signals"])
    control = paper.funding.combined.load()
    plans = paper.funding.load_plans(control)
    earlier = replay_archived(control, plans, reference, funding)
    later, observed = replay_paper(control, plans, initial_end)
    results = {"post_archive_replay": summarize(earlier, source), "later_sealed_paper": summarize(later, source)}
    write_json(OUT, {"source_pair_calibration_sha256": sha256(frozen).hexdigest(),
                     "independent_archive_first_kst": reference["first_after_archive_kst"],
                     "later_paper_first_eligible_kst": initial_end.isoformat(), "observed_at_kst": observed.isoformat(),
                     **{field: source[field] for field in SETTINGS}, "results": results,
                     "protocol": ("Use the archived December calibration coefficients without re-estimation from the later results. "
                         "Reproduce the original post-archive price replay and use its verified funding receipts. Separately, replay "
                         "signals sealed after the previous archive cohort could finish. For paper trades only cached, verified funding "
                         "payments count. The new calibration was not published before these fills.")})
    print({cohort: {mode: (result["at_least_55"]["verified"]["n"], result["at_least_55"]["verified"]["wins"])
                   for mode, result in record["results"].items()} for cohort, record in results.items()}, flush=True)


if __name__ == "__main__":
    main()
