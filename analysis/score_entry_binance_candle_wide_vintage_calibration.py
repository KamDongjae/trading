"""Fit annual-model blend weights from pre-2026 exact Binance receipts."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_factorized_probability_blend_replay as blend
import score_entry_binance_candle_wide_horizon_vintage as vintage
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


WIDE, REF, STUDY, CROSS, REPLAY = vintage.WIDE, vintage.REF, vintage.STUDY, vintage.CROSS, vintage.REPLAY
OUT = vintage.OUT.with_stem("score_entry_binance_candle_wide_vintage_calibration")
SHRINKAGE = 30.
MODES = ("fixed_half", "regime_price_only", "regime_cost_only", "pooled_weights", "regime_weights", "regime_weights_agreement")
BASELINE = vintage.CURRENT


def align(rows, plans):
    book = rows.copy()
    for label, plan in plans.items():
        plan = plan.set_index(REF.KEYS)
        match = plan.reindex(pd.MultiIndex.from_frame(rows[REF.KEYS])).set_axis(rows.index)
        up, down, paid = match.price_up_probability, match.price_down_probability, match.probability
        long = up.ge(down)
        if (match.verdict.isna().any() or not match.verdict.eq(np.where(long, "LONG", "SHORT")).all()
                or not paid.between(0., up.where(long, down) + 1.e-10).all() or not (up + down).gt(0.).all()):
            raise ValueError("Both model forecasts must cover the same contract, clock and physical side")
        book[f"{label}_up"] = up
        book[f"{label}_down"] = down
        book[f"{label}_given_move"] = up / (up + down)
        book[f"{label}_direction"] = match.verdict
        book[f"{label}_cost_clear"] = paid.div(up.where(long, down)).clip(0., 1.)
    book["agreement"] = book.old_direction.eq(book.new_direction)
    return book


def fit(rows, cutoff, ready_lag):
    ready = rows.complete_at + ready_lag
    if rows.empty or not (rows.signal_at.ge(WIDE.WIDE_END).all() and ready.lt(cutoff).all()):
        raise ValueError("The calibration needs exact outcomes after both fits and before the 2026 holdout")
    movement = rows.loc[rows.price_sign.ne(0.)]
    price = blend.weight(movement, "old_given_move", "new_given_move", movement.price_sign.gt(0.),
                         previous=.5, regularization=SHRINKAGE)
    pooled, local = {"price": price}, {}
    for side, sign in zip(WIDE.replay.SIDES, (1., -1.), strict=True):
        aligned = movement.loc[movement.agreement & movement.old_direction.eq(side) & movement.price_sign.eq(sign)].copy()
        field = f"{side.lower()}_net_pct"
        pooled[side] = blend.weight(aligned, "old_cost_clear", "new_cost_clear", aligned[field].gt(0.), previous=.5, regularization=SHRINKAGE)
    for state, earlier in movement.groupby("market_regime"):
        local[state] = {"price": blend.weight(earlier, "old_given_move", "new_given_move", earlier.price_sign.gt(0.),
                                               previous=pooled["price"], regularization=SHRINKAGE)}
        for side, sign in zip(WIDE.replay.SIDES, (1., -1.), strict=True):
            aligned = earlier.loc[earlier.agreement & earlier.old_direction.eq(side) & earlier.price_sign.eq(sign)]
            field = f"{side.lower()}_net_pct"
            local[state][side] = blend.weight(aligned, "old_cost_clear", "new_cost_clear", aligned[field].gt(0.),
                                               previous=pooled[side], regularization=SHRINKAGE)
    return {"latest_exact_receipt_kst": ready.max().isoformat(), "fit_before_kst": cutoff.isoformat(),
            "settled_contracts": len(rows), "model_agreements": int(rows.agreement.sum()),
            "pooled": pooled, "by_regime": local}


def forecast(rows, fit_info):
    forecasts = {}
    for name in MODES:
        def share(field):
            if (name == "fixed_half" or (name == "regime_price_only" and field != "price")
                    or (name == "regime_cost_only" and field == "price")):
                return .5
            pooled = fit_info["pooled"][field]
            if name == "pooled_weights":
                return pooled
            return rows.market_regime.map({state: values[field] for state, values in fit_info["by_regime"].items()}).fillna(pooled)

        physical = share("price")
        old_move, new_move = rows.old_up + rows.old_down, rows.new_up + rows.new_down
        movement = old_move + (new_move - old_move) * physical
        conditional = rows.old_given_move + (rows.new_given_move - rows.old_given_move) * physical
        up = movement * conditional
        down = movement * (1. - conditional)
        long = up.ge(down)
        direction = np.where(long, "LONG", "SHORT")
        confidence = up.where(long, down)
        cost = rows.old_cost_clear.where(rows.old_direction.eq(direction), rows.new_cost_clear)
        for side in WIDE.replay.SIDES:
            mix = rows.old_cost_clear + (rows.new_cost_clear - rows.old_cost_clear) * share(side)
            shared = rows.agreement & rows.old_direction.eq(side) & rows.old_direction.eq(direction)
            cost = cost.where(~shared, mix)
        forecasts[name] = rows.assign(verdict=direction, price_up_probability=up, price_down_probability=down,
            signed_strength=up - down, probability=confidence * cost,
            direction_hit=rows.price_sign.eq(np.where(long, 1., -1.)), net_pct=rows.long_net_pct.where(long, rows.short_net_pct),
            passes_loss_gate=rows.agreement if name == MODES[-1] else True)
    return forecasts


def main():
    source, model, terms, hashes, _ = vintage.sources()
    raw = vintage.OUT.read_bytes()
    parent = json.loads(raw)
    if (parent["status"] != "historical_validation" or parent["sources"] != hashes
            or STUDY.proof_hash(parent["plan"]) != parent["seal_sha256"]
            or parent["current_model_revision"] != model["metadata"]["revision"]):
        raise ValueError("Use the already frozen annual vintages and exact position sources")
    hours = WIDE.replay.START
    ready_lag = STUDY.AUDIT.SETTLEMENT_LAG
    read = lambda name: pd.DataFrame(parent["plan"][name]).assign(signal_at=lambda rows: pd.to_datetime(rows.signal_at, format="ISO8601"))
    manifest = {**hashes, vintage.OUT.name: sha256(raw).hexdigest()}
    recent = source.loc[source.signal_at.ge(WIDE.WIDE_END) & (source.complete_at + ready_lag).lt(hours)].copy()
    priced, prior_features = WIDE.replay.attach(recent)
    if len(priced) != len(recent):
        raise ValueError("All reserved 2025 calibration contracts require closed features")
    with threadpool_limits(limits=1):
        newer = vintage.paper.score(priced, model)
    earlier = align(priced, {"old": read("older_2025_test"), "new": newer})
    fitted = fit(earlier, hours, ready_lag)
    held = source.loc[source.signal_at.ge(hours)].copy()
    current = WIDE.rate_plan(parent["plan"][BASELINE], held, REF.KEYS)
    conservative = WIDE.rate_plan(parent["plan"][vintage.AGREEMENT], held, REF.KEYS)
    offers = align(held, {"old": read(vintage.OLD), "new": read(BASELINE)})
    predictions = forecast(offers, fitted)
    results = {BASELINE: current, vintage.AGREEMENT: conservative, **predictions}
    scopes = {"all": held, **dict(tuple(held.groupby("cohort")))}
    outcomes = {name: vintage.summarize(rows, {arm: pred.loc[rows.index] for arm, pred in results.items()}, separate=BASELINE)
                for name, rows in scopes.items()}
    contexts = {}
    for (state, side), rows in offers.loc[offers.agreement].groupby(["market_regime", "old_direction"]):
        contexts[f"{state}/{side}"] = vintage.summarize(rows, {name: pred.loc[rows.index] for name, pred in results.items()}, separate=BASELINE)
    offered = {name: REPLAY.admission_frames(held, pred.loc[pred.passes_loss_gate]) for name, pred in predictions.items()}
    adaptive = {name: WIDE.replay.archive.PARENT.walk.observe(offered, name, cross_calendar=True,
                                                               cuts=WIDE.replay.archive.PARENT.policy.CUTS)
                for name in ("reserved_followup", "unused_extension")}
    columns = [*REF.KEYS, "market_regime", "cohort", "verdict", "price_up_probability", "price_down_probability", "signed_strength", "probability",
               "passes_loss_gate"]
    plan = {name: CROSS.RECORD(rows, columns) for name, rows in predictions.items()}
    evidence = {"outcomes": outcomes, "agreement_contexts": contexts, "six_hour_rules": adaptive}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
        "sources": manifest, "calibration": fitted, "prior_hourly_sha256": prior_features,
        "calibration_sha256": STUDY.proof_hash({"fit": fitted, "prior_features_sha256": prior_features}),
        "plan": plan, "seal_sha256": STUDY.proof_hash(plan), "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence)})
    for scope, arms in outcomes.items():
        for name, row in arms.items():
            paid = row["admitted_at_55"]
            print(scope, name, row["price_hits"], "/", row["nominees"], "price hits;", paid["wins"], "/", paid["n"],
                  "paid wins;", round(paid["sum_net_pct"], 3), flush=True)


if __name__ == "__main__":
    main()
