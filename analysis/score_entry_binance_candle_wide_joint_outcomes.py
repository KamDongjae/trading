"""Learn direction and cost clearance jointly on the existing broad hourly training panel."""

from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from register_binance_wide_vintage_consensus_paper import match
import score_entry_binance_candle_wide_horizon_vintage as vintage
from score_entry_net_policy_audit import kst_now
from simulation_review import write_json


WIDE, REF, STUDY, CROSS, REPLAY = vintage.WIDE, vintage.REF, vintage.STUDY, vintage.CROSS, vintage.REPLAY
OUT = vintage.OUT.with_stem("score_entry_binance_candle_wide_joint_outcomes")
CLASSES = ("paid_down", "unpaid_down", "flat", "unpaid_up", "paid_up")
BASE = vintage.CURRENT
METHODS = (BASE, "joint_price_only", "joint_cost_only", "joint", "joint_with_positive_payoff")


def labels(rows):
    direction = np.sign(rows.move4)
    long_paid, short_paid = rows.net_LONG.gt(0.), rows.net_SHORT.gt(0.)
    if ((long_paid & direction.ne(1.)).any() or (short_paid & direction.ne(-1.)).any()
            or not np.isfinite(rows[["move4", "net_LONG", "net_SHORT"]]).all(axis=None)):
        raise ValueError("Hourly learning outcomes require a finite move and a cost-clearing win in its own direction")
    values = np.select([short_paid, direction.lt(0.), long_paid, direction.gt(0.)],
                       ["paid_down", "unpaid_down", "paid_up", "unpaid_up"], default="flat")
    return pd.Series(values, index=rows.index, name="outcome")


def directional(distribution):
    mass = distribution.loc[:, list(CLASSES)]
    if (not np.isfinite(mass).all(axis=None) or not mass.ge(0.).all(axis=None)
            or not np.allclose(mass.sum(axis=1), 1., rtol=0., atol=1.e-10)):
        raise ValueError("Each outcome forecast must be a valid probability distribution")
    return pd.DataFrame({"up": mass.unpaid_up + mass.paid_up, "down": mass.unpaid_down + mass.paid_down,
                         "long_net_win": mass.paid_up, "short_net_win": mass.paid_down}, index=mass.index)


def replace_cost(price, cost):
    long_ratio = cost.long_net_win.div(cost.up.where(cost.up.gt(0.))).fillna(0.)
    short_ratio = cost.short_net_win.div(cost.down.where(cost.down.gt(0.))).fillna(0.)
    return price.assign(long_net_win=price.up * long_ratio, short_net_win=price.down * short_ratio)


def forecasts(held, separate, masses, payoff):
    joint = directional(masses)
    eligible = payoff.net_LONG.where(joint.up.ge(joint.down), payoff.net_SHORT).gt(0.)
    return {BASE: vintage.choose(held, separate), "joint_price_only": vintage.choose(held, replace_cost(joint, separate)),
            "joint_cost_only": vintage.choose(held, replace_cost(separate, joint)), "joint": vintage.choose(held, joint),
            "joint_with_positive_payoff": vintage.choose(held, joint, eligible)}


def fit(held, baseline, original_fit):
    panel, training_hashes, candidates = WIDE.build_panel(WIDE.replay.HISTORY)
    end = panel.clock.max() + 24 * WIDE.HOUR
    if (len(panel) != original_fit["rows"] or panel.clock.nunique() != original_fit["clocks"]
            or end.isoformat() != original_fit["latest_24h_label_kst"] or not end < WIDE.WIDE_END):
        raise ValueError("The joint and separate estimators must use the same earlier training calendar and coverage")
    decoded, offer_hashes = WIDE.replay.attach(held)
    if not decoded.index.equals(held.index):
        raise ValueError("Jointly score every originally funded validation position using closed features")
    outcomes = labels(panel)
    if set(outcomes) != set(CLASSES):
        raise ValueError("Training needs examples of all five price and cost outcomes")
    weights = 1. / panel.groupby("clock").ticker.transform("size")
    clipped_returns = panel[["net_LONG", "net_SHORT"]].clip(-WIDE.MOVE_CAP, WIDE.MOVE_CAP)
    typical = clipped_returns.mul(weights, axis=0).groupby(outcomes).sum().div(weights.groupby(outcomes).sum(), axis=0)
    with threadpool_limits(limits=2):
        inputs = panel[WIDE.INPUTS].astype("float32")
        model = WIDE.cross.model().fit(inputs, outcomes, sample_weight=weights / weights.mean())
        predicted = model.predict_proba(decoded[WIDE.INPUTS].astype("float32"))
        baseline_prices = vintage.directional_prices(baseline, decoded)
    distribution = pd.DataFrame(predicted, columns=model.classes_, index=decoded.index)
    estimates = forecasts(decoded, baseline_prices, distribution, distribution.dot(typical))
    fit_info = {**original_fit, "ranked_before_quotes": candidates, "class_counts": {name: int(value) for name, value in outcomes.value_counts().items()},
                "clipped_proxy_net_by_class": typical.to_dict(orient="index")}
    return estimates, fit_info, training_hashes, offer_hashes


def main():
    source, baseline, terms, hashes, _ = vintage.sources()
    previous_bytes, train_bytes = vintage.OUT.read_bytes(), WIDE.OUT.read_bytes()
    previous, training = json.loads(previous_bytes), json.loads(train_bytes)
    if (previous["status"] != "historical_validation" or previous["sources"] != hashes
            or previous["current_model_revision"] != baseline["metadata"]["revision"]
            or any(previous[key] != value or training[key] != value for key, value in terms.items())
            or STUDY.proof_hash(previous["plan"]) != previous["seal_sha256"]
            or STUDY.proof_hash(training["plan"]) != training["seal_sha256"]
            or STUDY.proof_hash(training["evidence"]) != training["evidence_sha256"]):
        raise ValueError("Use the frozen broad training and the original exact funded opportunities")
    held = source.loc[source.signal_at.ge(WIDE.replay.START)]
    archive = {**hashes, vintage.OUT.name: sha256(previous_bytes).hexdigest()}
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
        if (report["sources"] != archive or set(report["plan"]) != set(METHODS) or any(report[key] != value for key, value in terms.items())
                or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]
                or STUDY.proof_hash(report["evidence"]) != report["evidence_sha256"]):
            raise ValueError("Preserve the fixed joint predictions and outcomes before refreshing results")
        estimates = {name: WIDE.rate_plan(rows, held, REF.KEYS) for name, rows in report["plan"].items()}
    else:
        estimates, fit_info, training_hashes, offer_hashes = fit(held, baseline, training["wide_fit"])
        fields = [*REF.KEYS, "market_regime", "cohort", "verdict", "price_up_probability", "price_down_probability",
                  "signed_strength", "probability", "passes_loss_gate"]
        plan = {name: CROSS.RECORD(rows, fields) for name, rows in estimates.items()}
        report = {**terms, "sources": archive, "baseline_revision": baseline["metadata"]["revision"], "fit": fit_info,
                  "training_hourly_sha256": training_hashes, "offer_hourly_sha256": offer_hashes,
                  "plan": plan, "seal_sha256": STUDY.proof_hash(plan)}
    match(estimates[BASE], previous["plan"][BASE])
    phase = held.signal_at.dt.hour % 4
    groups = {"all": held, **dict(tuple(held.groupby("cohort"))), "paper_clock_offset": held.loc[phase.eq(3)],
              "extension_paper_clock_offset": held.loc[phase.eq(3) & held.cohort.eq("unused_extension")]}
    outcomes = {}
    for name, rows in groups.items():
        arms = {arm: entries.loc[rows.index] for arm, entries in estimates.items()}
        fixed = arms[BASE].direction_hit
        summaries = vintage.summarize(rows, arms, separate=BASE)
        for arm, item in summaries.items():
            paired = arms[arm].direction_hit
            item["price_misses_corrected_vs_base"] = int((paired & ~fixed).sum())
            item["price_hits_lost_vs_base"] = int((~paired & fixed).sum())
        outcomes[name] = summaries
    frames = {name: REPLAY.admission_frames(held, rows.loc[rows.passes_loss_gate]) for name, rows in estimates.items()}
    adaptive = {calendar: WIDE.replay.archive.PARENT.walk.observe(frames, calendar, cross_calendar=True,
                                                                   cuts=WIDE.replay.archive.PARENT.policy.CUTS)
                for calendar in ("reserved_followup", "unused_extension")}
    evidence = {"outcomes": outcomes, "six_hour_rules": adaptive,
                "funding_wins_against_price_sign": int(((held.long_net_pct.gt(0.) & held.price_sign.ne(1.))
                                                       | (held.short_net_pct.gt(0.) & held.price_sign.ne(-1.))).sum())}
    write_json(OUT, {**report, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(),
                     "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence)})
    for name in ("all", "unused_extension", "paper_clock_offset", "extension_paper_clock_offset"):
        for arm, row in outcomes[name].items():
            paid = row["admitted_at_55"]
            print(name, arm, f'{row["price_hits"]}/{row["nominees"]} directions;',
                  f'{paid["wins"]}/{paid["n"]} paid;', f'{paid["sum_net_pct"]:+.3f}', flush=True)


if __name__ == "__main__":
    main()
