"""Compare agreement and a regime blend between the two exact-trained scores."""

from functools import partial
from hashlib import sha256
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_expanded_training_holdout as holdout
import score_entry_binance_candle_factorized_probability_blend_replay as aggregation
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET, kst_now
from simulation_review import write_json


TRAINING, REF, STUDY, CROSS = holdout.training, holdout.REF, holdout.STUDY, holdout.CROSS
ARCHIVE, SEVERITY, CURVE = TRAINING.ARCHIVE, TRAINING.SEVERITY, TRAINING.curve
OUT = TRAINING.OUT.with_stem("score_entry_binance_candle_expanded_score_agreement_replay")
MODELS = ("require_agreement", "regime_weighted_probabilities")
LONG, SHORT = "LONG", "SHORT"
REGIMES = ARCHIVE.policy.REGIMES
VALIDATION = "held_2026"


def reference(path):
    blob = path.read_bytes()
    report = json.loads(blob)
    if (report["status"] != "historical_validation" or report["funding_coverage"]["missing_exact"]
            or STUDY.proof_hash(report["plan"]) != report["seal_sha256"]
            or STUDY.proof_hash(report["evidence"]) != report["evidence_sha256"]):
        raise ValueError(f"Use the fully verified forecasts and paid outcomes from {path.name}")
    return report, sha256(blob).hexdigest()


def sources():
    original, terms, hashes = SEVERITY.source_rows()
    expanded, earlier = CURVE.paired.supplement(original, terms)
    prior, prior_hash = reference(TRAINING.OUT)
    separate, separate_hash = reference(holdout.OUT)
    expected = {**hashes, **earlier["sources"], "break_even_curve_sha256": sha256(CURVE.OUT.read_bytes()).hexdigest()}
    if (prior["sources"] != expected or separate["sources"] != {**expected, "expanded_training_sha256": prior_hash}
            or any(report[key] != value for report in (prior, separate) for key, value in terms.items())):
        raise ValueError("Preserve the pre-2026 models, distinct later test clocks and their execution terms")
    selected = REF.PARSE(pd.DataFrame(prior["plan"]["positions"]))
    prices, _ = TRAINING.receive(prior, selected)
    rows, additions = TRAINING.add_training(expanded, selected, prices, terms)
    if additions != prior["evidence"]["measured"]:
        raise ValueError("Use the original expanded exact training labels")
    estimated, _ = CURVE.carry.funding_estimates(rows, CURVE.carry.archive.CACHE)
    rows = CURVE.price_labels(estimated, terms)
    baseline, later = rows.loc[(rows.complete_at + STUDY.AUDIT.SETTLEMENT_LAG).lt(REF.START)], rows.loc[rows.signal_at.ge(REF.START)]
    excluded = later[REF.WINDOW].drop_duplicates().sort_values("timestamp")
    nominees = holdout.verify_plan(separate, excluded)
    exact = CROSS.depth.leaders.receipt_rows(ARCHIVE.rank.nomination.receipts.distinct_receipts(separate))
    independent = holdout.settled_arms(separate, nominees, exact, terms)
    if len(independent[0]) != len(nominees):
        raise ValueError("The additional cohort requires both original paid directions at every sealed nomination")
    return rows, baseline, later, independent, terms, prior, separate, {**expected, "expanded_training_sha256": prior_hash,
                                                                      "additional_holdout_sha256": separate_hash}


def align(fixed, trial):
    if not fixed[REF.KEYS].equals(trial[REF.KEYS]) or not fixed["price_sign"].equals(trial["price_sign"]):
        raise ValueError("Compare both frozen forecasts on the same contract and exact price path")
    basis = fixed[[*REF.KEYS, "cohort", *[key for key in REF.CLOCK if key != "signal_at"], "price_sign", "large_move",
                   "long_net_pct", "short_net_pct", "original_flat"]]
    return basis.join(fixed[list(holdout.SCORES)].add_prefix("fixed_")).join(trial[list(holdout.SCORES)].add_prefix("trial_"))


def heads(rows):
    out = rows.copy()
    for model in holdout.ARMS:
        up = out[f"{model}_prefill_price_up"]
        down = out[f"{model}_prefill_price_down"]
        selected = up.where(out[f"{model}_verdict"].eq(LONG), down)
        conditional = out[f"{model}_probability"].div(selected)
        if not (conditional.between(0., 1.) & selected.gt(0.) & up.add(down).sub(1. - out.original_flat).abs().le(1.e-10)).all():
            raise ValueError("Both cost forecasts must remain coherent with the same underlying direction and flat probability")
        out[f"{model}_up_nonflat"] = up.div(up + down)
        out[f"{model}_clears_cost"] = conditional
    return out.assign(agree=out.fixed_verdict.eq(out.trial_verdict))


def fit_weights(rows):
    price = rows.loc[rows.price_sign.ne(0.)]
    # Use a shared fit when a specific market or side has too little earlier evidence.
    def fit(sample, keys, label, previous=.5):
        if len(sample) < MIN_CALIBRATION or label.nunique() < 2:
            return previous
        return aggregation.weight(sample, *keys, label, previous=previous, regularization=MIN_CALIBRATION)

    direction_fields = ("fixed_up_nonflat", "trial_up_nonflat")
    hurdle_fields = ("fixed_clears_cost", "trial_clears_cost")
    pooled_direction = fit(price, direction_fields, price.price_sign.gt(0.))
    clears = {side: rows.loc[rows.agree & rows.fixed_verdict.eq(side) & rows.price_sign.eq(sign)].assign(
        won=lambda sample: sample[f"{side.lower()}_net_pct"].gt(0.)) for side, sign in ((LONG, 1), (SHORT, -1))}
    pooled_cost = {side: fit(sample, hurdle_fields, sample.won) for side, sample in clears.items()}
    result = {}
    for state in REGIMES:
        local = price.loc[price.market_regime.eq(state)]
        by_side = {side: sample.loc[sample.market_regime.eq(state)] for side, sample in clears.items()}
        result[state] = {"direction": fit(local, direction_fields, local.price_sign.gt(0.), previous=pooled_direction),
                         "cost": {side: fit(sample, hurdle_fields, sample.won, previous=pooled_cost[side])
                                  for side, sample in by_side.items()},
                         "funded_direction_examples": len(local), "conditional_cost_examples": {side: len(sample) for side, sample in by_side.items()}}
    return result


def agreement_score(rows):
    probability = np.minimum(rows.fixed_probability, rows.trial_probability).where(rows.agree, -1.)
    return quote(rows, rows.fixed_prefill_price_up, rows.fixed_prefill_price_down, probability)


def score(rows, weights):
    # When models disagree, only one has supplied the conditional cost estimate for the selected side.
    blend = rows.market_regime.map({state: values["direction"] for state, values in weights.items()})
    up = rows.fixed_prefill_price_up + blend * (rows.trial_prefill_price_up - rows.fixed_prefill_price_up)
    down = rows.fixed_prefill_price_down + blend * (rows.trial_prefill_price_down - rows.fixed_prefill_price_down)
    verdict = pd.Series(np.where(up.ge(down), LONG, SHORT), index=rows.index)
    cost = pd.Series([weights[state]["cost"][side] for state, side in zip(rows.market_regime, verdict, strict=True)], index=rows.index)
    prior, expanded = rows.fixed_clears_cost, rows.trial_clears_cost
    conditional = (prior + cost * (expanded - prior)).where(rows.agree, prior.where(verdict.eq(rows.fixed_verdict), expanded))
    return {MODELS[0]: agreement_score(rows), MODELS[1]: quote(rows, up, down, up.where(up.ge(down), down) * conditional)}


def quote(rows, up, down, probability):
    long = up.ge(down)
    valid = probability.between(0., up.where(long, down)) | probability.eq(-1.)
    if not valid.all():
        raise ValueError("The proposed entry score cannot exceed its selected price direction probability")
    return rows.assign(verdict=np.where(long, LONG, SHORT), probability=probability, prefill_price_up=up, prefill_price_down=down,
                       signed_strength=up - down, net_pct=rows.long_net_pct.where(long, rows.short_net_pct),
                       direction_hit=rows.price_sign.eq(np.where(long, 1, -1)))


def calendar_comparisons(fixed, variants):
    output = {}
    for name, arm in variants.items():
        assessed = arm.loc[arm.probability.ge(0.)]
        output[name] = {"eligible_directions": {"fixed": SEVERITY.directions(fixed.loc[assessed.index]), "trial": SEVERITY.directions(assessed)},
                        "direction_score_coverage": len(assessed), "outcomes": CURVE.paired.compare(fixed, arm)}
    return output


def adaptive_frames(past, early_pairs, held, fitted, later_pairs):
    early = {name: [] for name in MODELS}
    ready = early_pairs.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    chronology = []
    for month, offered in early_pairs.groupby("block_start", sort=True):
        known = early_pairs.loc[ready.lt(month)]
        if min(known.price_sign.gt(0.).sum(), known.price_sign.lt(0.).sum()) < MIN_CALIBRATION:
            # Agreement has no fitted parameters and can be replayed on all out-of-time parent forecasts.
            early[MODELS[0]].append(agreement_score(offered))
            continue
        for kind, estimates in score(offered, fit_weights(known)).items():
            early[kind].append(estimates)
        chronology.append({"frozen_at_kst": month.isoformat(), "latest_prior_settlement_kst": ready.loc[known.index].max().isoformat(),
                           "earlier_paired_forecasts": len(known), "offered": len(offered)})
    # Re-index after concatenating cohorts so the baseline correspondence is always by contract and clock.
    fixed = pd.concat([past, held], ignore_index=True).set_index(REF.KEYS, drop=False)
    frames = {}
    for name, estimates in score(later_pairs, fitted).items():
        trials = pd.concat([*early[name], estimates], ignore_index=True).set_index(REF.KEYS, drop=False)
        reference = fixed.loc[trials.index].reset_index(drop=True)
        frames[name] = SEVERITY.admission_frames(reference, trials.reset_index(drop=True))
    return frames, chronology


def check_directions(reference, fixed, trial):
    for name, rows in zip(holdout.ARMS, (fixed, trial), strict=True):
        if any(not np.isclose(value, reference[name][key], atol=1.e-10, rtol=0.) for key, value in SEVERITY.directions(rows).items()):
            raise ValueError("The comparison must reproduce the previously published frozen forecasts")


def run():
    rows, year, later, independent, terms, prior, separate, hashes = sources()
    predict = partial(CURVE.forecast, terms=terms)
    with threadpool_limits(limits=2):
        early, parent_chronology = TRAINING.training_replay(rows, predict)
        _, rated = TRAINING.score(year.loc[~year.added_low_score], year, later.assign(cohort=VALIDATION), predict)
    fixed_key, trial_key = "original_break_even_fit", TRAINING.ALTERNATIVES[1]
    early_fixed, early_trial = (pd.concat([arms[key] for _, arms in early]) for key in (fixed_key, trial_key))
    fixed, trial = [rated[key] for key in (fixed_key, trial_key)]
    check_directions(prior["evidence"]["vs_unblended_cost_curve"][trial_key]["direction_same_contract"], fixed, trial)
    check_directions(separate["evidence"]["comparison"]["direction_same_contract"], *independent)
    prior_pairs, base_pairs, extra_pairs = (heads(align(*pair)) for pair in ((early_fixed, early_trial), (fixed, trial), independent))
    ready = prior_pairs.complete_at + STUDY.AUDIT.SETTLEMENT_LAG
    if not ready.lt(REF.START).all():
        raise ValueError("All agreement weights must use out-of-time 2025 forecasts that were paid before 2026")
    weights = fit_weights(prior_pairs)
    pooled = pd.concat([fixed, independent[0]], ignore_index=True)
    later_pairs = pd.concat([base_pairs, extra_pairs], ignore_index=True).assign(cohort=VALIDATION)
    frames, chronology = adaptive_frames(early_fixed, prior_pairs, pooled, weights, later_pairs)
    adaptive = ARCHIVE.observe(frames, VALIDATION, cross_calendar=False)
    evidence = {"frozen_at_kst": REF.START.isoformat(), "latest_prior_settlement_kst": ready.max().isoformat(),
                "earlier_paired_forecasts": len(prior_pairs), "earlier_disagreements": int((~prior_pairs.agree).sum()),
                "weights": weights, "training": chronology, "parent_chronology": parent_chronology,
                "comparisons": {VALIDATION: calendar_comparisons(fixed, score(base_pairs, weights)),
                                holdout.COHORT: calendar_comparisons(independent[0], score(extra_pairs, weights))},
                "adaptive_six_hours": adaptive}
    write_json(OUT, {**terms, "status": "historical_validation", "observed_at_kst": kst_now().isoformat(), "sources": hashes,
              "evidence": evidence, "evidence_sha256": STUDY.proof_hash(evidence),
              "scope": "Use two frozen break-even scores on identical funded contracts. Compare requiring their directions to agree "
                       "with blending price and cost estimates separately using weights learned only from earlier walk-forward 2025 forecasts. "
                       "Report both previously reserved, nonoverlapping 2026 cohorts separately. For the six-hour replay, use only "
                       "evidence paid before each boundary and keep confirmation separate from rule selection."})
    print("Fit", len(prior_pairs), "paired forecasts and", evidence["earlier_disagreements"], "earlier disagreements", flush=True)
    for cohort, models in evidence["comparisons"].items():
        for name, result in models.items():
            matched = result["outcomes"]["at_55_equal_month_regime_side_count"]
            a, b = (matched["all"][key] for key in holdout.ARMS)
            print(cohort, name, "direction coverage", result["direction_score_coverage"], "same-count wins", a["wins"], b["wins"],
                  "n", b["n"], "net delta", round(b["sum_net_pct"] - a["sum_net_pct"], 3), "passing contexts",
                  [key for key, cell in matched.items() if cell["passes"]], flush=True)
    print("Six-hour admissions", adaptive["positions"]["paid"]["n"], flush=True)


if __name__ == "__main__":
    run()
