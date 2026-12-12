"""Reallocate exclusive wins without changing the estimated four-hour opportunity."""

from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_joint_opportunity as experiment
import score_entry_binance_candle_joint_direction_shadow as shadow
from score_entry_context_calibration import weighted_windows
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


CHOICE, PRIOR, SCORE, STUDY = experiment.CHOICE, experiment.PRIOR, experiment.SCORE, experiment.STUDY
OUT = CHOICE.OUT.with_stem("score_entry_binance_candle_funded_joint_exclusive_direction")
BASE = experiment.MODEL
HEADS = ("exclusive", "exclusive_recent", "exclusive_blend")
FLOORS = (0., .75)


def label(rows):
    return rows.long_net_pct.gt(0.), rows.short_net_pct.gt(0.)


def learn(earlier, boundary):
    first, second = label(earlier)
    informative = first.ne(second)
    prior = earlier.loc[informative]
    target = first.loc[informative]
    if target.nunique() != 2:
        raise ValueError("Both single-winner directions need earlier verified four-hour outcomes")
    fields = CHOICE.INPUTS
    x = prior[fields].replace([np.inf, -np.inf], np.nan)
    lo, hi = x.quantile(.01), x.quantile(.99)
    mid = x.median().fillna(0.)
    train = x.clip(lo, hi, axis=1).fillna(mid)
    base_weight = weighted_windows(earlier).loc[informative]
    age = (boundary - prior.complete_at).dt.total_seconds() / 86400.
    age_weight = np.exp2(-age / experiment.HALF_LIFE_DAYS)
    with threadpool_limits(limits=1):
        models = {}
        for name, weight in zip(HEADS[:2], (base_weight, base_weight * age_weight / age_weight.mean()), strict=True):
            scale = StandardScaler().fit(train, sample_weight=weight)
            fit = LogisticRegression(C=.08, max_iter=400).fit(scale.transform(train), target, sample_weight=weight)
            models[name] = (scale, fit)
    return {"fields": list(fields), "lower": lo, "upper": hi, "median": mid, "models": models}, {
        "exclusive_windows": len(prior), "long_only": int(target.sum()), "short_only": int((~target).sum())}


def predict(model, held):
    inputs = (held[model["fields"]].replace([np.inf, -np.inf], np.nan)
              .clip(model["lower"], model["upper"], axis=1).fillna(model["median"]))
    with threadpool_limits(limits=1):
        return {name: estimator.predict_proba(scale.transform(inputs))[:, 1] for name, (scale, estimator) in model["models"].items()}


def remap(offered, predictions):
    any_win = experiment.opportunity(offered)
    both = offered[f"{BASE}_both"]
    exclusive = (any_win - both).clip(lower=0.)
    base_share = (offered[f"{BASE}_long"] - both).div(exclusive.where(exclusive.gt(0.))).fillna(.5).clip(0., 1.)
    contributions = {**predictions, HEADS[2]: (predictions[HEADS[0]] + base_share) / 2.}
    result = offered.assign(**{f"{BASE}_exclusive_long": base_share})
    for method, long_share in contributions.items():
        long = both + exclusive * long_share
        short = both + exclusive * (1. - long_share)
        if not np.allclose(long + short - both, any_win, rtol=0., atol=1e-10):
            raise ValueError("Changing directional probabilities must conserve both-win and any-win probability")
        result = result.assign(**{f"{method}_long": long, f"{method}_short": short, f"{method}_exclusive_long": long_share})
    return result


def compare(offered, method, floor):
    chance = experiment.opportunity(offered).ge(floor)
    scored = CHOICE.choose(offered, method, TARGET, False)
    original = CHOICE.choose(offered, BASE, TARGET, False)
    tested = scored.assign(admitted=scored.admitted & chance)
    original_set = original.admitted & chance
    anchor, changed = original.loc[original_set], scored.loc[original_set]
    delta = changed.net_pct - anchor.net_pct
    flips = anchor.verdict.ne(changed.verdict)
    first, second = label(offered)
    informative = first.ne(second)
    conditional = offered[f"{method}_exclusive_long"].loc[informative]
    proof = CHOICE.measure(offered, tested)
    paid = STUDY.AUDIT.quality(changed)["verified"]
    return {**proof, "exclusive_cases": int(informative.sum()),
            "exclusive_brier": float((conditional - first.loc[informative]).pow(2).mean()) if len(conditional) else None,
            "exclusive_direction_accuracy_pct": float(100. * conditional.ge(.5).eq(first.loc[informative]).mean()) if len(conditional) else None,
            "on_original_same_clocks": {"paid": paid, "changed_direction": int(flips.sum()), "net_delta_pct": float(delta.sum()),
                                        "loss_to_win": int((anchor.net_pct.le(0.) & changed.net_pct.gt(0.)).sum()),
                                        "win_to_loss": int((anchor.net_pct.gt(0.) & changed.net_pct.le(0.)).sum()),
                                        "omit_month_net_delta_pct": {month.isoformat(): float(delta.loc[anchor.block_start.ne(month)].sum())
                                                                     for month in anchor.block_start.unique()}}}


def run(*, register_paper=False):
    directional_raw, rare_raw = (path.read_bytes() for path in (PRIOR.OUT, experiment.context.rare.OUT))
    source, rare = map(json.loads, (directional_raw, rare_raw))
    source_hash = sha256(directional_raw).hexdigest()
    rare_hash = sha256(rare_raw).hexdigest()
    parent = shadow.load(joblib.load(shadow.universe.PLAN)["metadata"])
    if parent is None:
        raise ValueError("Use the actual frozen joint paper forecast as the control")
    meta = parent["metadata"]
    if (meta["directional_source_sha256"] != source_hash or meta["replay_sha256"] != rare_hash
            or rare["sources"]["directional"] != source_hash or source["status"] != "settled" or rare["status"] != "settled"
            or any(meta[key] != source[key] for key in shadow.universe.COSTS)
            or meta["expanded_revision"] != source["expanded_revision"]):
        raise ValueError("The two directional quote tapes must match the deployed forecast and exact modeled costs")
    pairs = CHOICE.pair(CHOICE.rescore.inputs(experiment.context.observations(source, rare)))
    earlier, held = pairs.loc[pairs.calendar.eq("prior_2025")], pairs.loc[pairs.calendar.ne("prior_2025")]
    boundary = SCORE.REPLAY.BEFORE_2026
    fit = SCORE.fit_receipt(earlier, boundary)
    if meta["fit"] != fit or set(held.calendar) != set(PRIOR.CALENDARS[1:]):
        raise ValueError("Keep the enlarged frozen earlier book and both separate comparison calendars")
    frozen = CHOICE.forecast(parent["model"], held)
    sealed = PRIOR.PARSE(pd.DataFrame(rare["predictions"])).set_index("signal_at").sort_index()
    replay = frozen.set_index("signal_at").loc[sealed.index]
    if (not replay[["long_contract", "short_contract", *CHOICE.PAYOFFS]].equals(sealed[["long_contract", "short_contract", *CHOICE.PAYOFFS]])
            or not np.allclose(replay[list(shadow.FIELDS)], sealed[list(shadow.FIELDS)], rtol=0., atol=1e-10)):
        raise ValueError("The operational model must reproduce its original independently priced forecasts")
    model, counts = learn(earlier, boundary)
    scored = remap(frozen, predict(model, held))
    results = {}
    for name, sample in scored.groupby("calendar"):
        periods = {"all": sample, **{regime: sample.loc[sample.market_regime.eq(regime)] for regime in SCORE.STATES}}
        results[name] = {key: {method: {f"{floor:.2f}": compare(rows, method, floor) for floor in FLOORS}
                               for method in (BASE, *HEADS)} for key, rows in periods.items()}
    repeated = {state: [f"{method}/{floor:.2f}" for method in HEADS for floor in FLOORS if all(
        book[state][method][f"{floor:.2f}"]["passes_with_same_count_improvement"]
        and book[state][method][f"{floor:.2f}"]["on_original_same_clocks"]["net_delta_pct"] > 0.
        for book in results.values())] for state in SCORE.STATES}
    write_json(OUT, {**{key: source[key] for key in ("revision", "expanded_revision", *shadow.universe.COSTS)}, "status": "settled",
                     "observed_at_kst": kst_now().isoformat(), "joint_revision": meta["revision"], "fit": {**fit, **counts},
                     "sources": {"directional_sha256": source_hash, "extreme_replay_sha256": rare_hash},
                     "heldout_results": results, "passes_both_calendars_by_regime": repeated,
                     "protocol": ("Estimate which leader wins only on earlier clocks with exactly one positive funded return. "
                                  "Keep the original joint model's probability that neither or both win. Reallocate the exclusive "
                                  "mass between long and short without changing their combined chance of an opportunity. "
                                  "Compare 2025-only fixed and recency-weighted versions at predetermined win and opportunity gates, "
                                  "then test the same original 55-point clocks and equal position counts on both known 2026 archives.")})
    print("Exclusive direction comparisons passing both calendars", repeated, flush=True)
    if register_paper:
        import score_entry_binance_candle_joint_exclusive_paper as paper

        plan = paper.register(meta, parent.get("opportunity"), model)
        print("Same-clock direction observer registered", plan["metadata"]["revision"],
              plan["metadata"]["registered_at_kst"], flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-paper", action="store_true")
    run(register_paper=parser.parse_args().register_paper)
