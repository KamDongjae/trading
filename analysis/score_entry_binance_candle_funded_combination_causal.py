"""Validate entry-time payoff cutoffs fixed on prior funded clocks."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

import score_entry_binance_candle_funded_combination_holdout as holdout
from score_entry_net_policy_audit import MIN_CALIBRATION, TARGET
from simulation_review import write_json


PAYOFF, TRANSFER, AUDIT = holdout.PAYOFF, holdout.TRANSFER, holdout.AUDIT
OUT = holdout.OUT.with_stem("score_entry_binance_candle_funded_combination_causal")
KEEP_PRIOR_FRACTION = .75


def prior_context_quantiles(scored, field, quantile):
    cuts = {}
    for state in PAYOFF.CALIBRATION.STATES:
        for side in ("LONG", "SHORT"):
            local = scored.verdict.eq(side) & scored.market_regime.eq(state)
            same_side = scored.verdict.eq(side) & ~local
            own = scored.loc[local, field].to_numpy()
            reference = scored.loc[same_side, field].to_numpy()
            if not len(reference):
                reference = scored.loc[~local, field].to_numpy()
            samples = np.r_[own, reference]
            weight = np.r_[np.ones(len(own)), np.full(len(reference), MIN_CALIBRATION / max(1, len(reference)))]
            if not len(samples) or not np.isfinite(samples).all():
                raise ValueError("A historical payoff cutoff needs finite earlier model scores")
            order = np.argsort(samples, kind="stable")
            cumulative = weight[order].cumsum()
            boundary = np.searchsorted(cumulative, quantile * cumulative[-1])
            cuts[state, side] = {"cutoff": float(samples[order[boundary]]), "local_clocks": len(own), "peer_clocks": len(reference)}
    return cuts


def candidates(tape, settings, args):
    source = holdout.OUT.read_bytes()
    prior = json.loads(source)
    if (prior["status"] != "settled" or TRANSFER.proof_hash(prior["sealed_choices"]) != prior["sealed_choices_sha256"]
            or any(prior[key] != settings[key] for key in holdout.PAIRS.TIMINGS)):
        raise ValueError("Exclusions must come from the prior verified same-cost holdout")
    disallowed = pd.DataFrame([row for arms in prior["settled_choices"].values() for rows in arms.values() for row in rows])
    disallowed = PAYOFF.CALIBRATION.history.intervals(disallowed).drop_duplicates(["signal_at", "contract"])
    baseline, challenger, model, evidence = holdout.opportunities(tape, settings, args, extra_exclusions=disallowed,
                                                                salt="binance-liquidity-causal-payoff-v1")
    before = PAYOFF.ORIGIN.BEFORE_2026
    earlier = AUDIT.recent(tape.loc[tape.cohort.isin(PAYOFF.ORIGIN.TRAIN) & tape.probability.ge(TARGET)], before)
    estimated = holdout.combined.estimates(earlier, model, holdout.RULE)
    cutoffs = prior_context_quantiles(estimated, "payoff_estimate", 1. - KEEP_PRIOR_FRACTION)
    thresholds = pd.Series([cutoffs[key]["cutoff"] for key in challenger[["market_regime", "verdict"]].itertuples(index=False, name=None)],
                           index=challenger.index)
    kept = {"positive_expected_payoff": challenger.loc[challenger.payoff_estimate.gt(0.)],
            "prior_regime_cutoff": challenger.loc[challenger.payoff_estimate.ge(thresholds)]}
    arms = {}
    for method, selected in kept.items():
        benchmark = PAYOFF.liquidity.original_at_selected_counts(baseline, selected)
        arms[method] = {name: TRANSFER.settlement.records(rows, holdout.FIELDS) for name, rows in (("incumbent", benchmark), ("combined", selected))}
    report = {**evidence, "status": "sealed_before_pricing", "previous_holdout_sha256": sha256(source).hexdigest(),
              "sealed_choices_sha256": TRANSFER.proof_hash(arms), "sealed_choices": arms,
              "excluded_previously_settled_contract_clocks": len(disallowed), "cutoffs_locked_before_kst": before.isoformat(),
              "cutoff_fit_clocks_above_55": len(estimated), "historical_keep_fraction": KEEP_PRIOR_FRACTION,
              "cutoffs": {f"{state}/{side}": result for (state, side), result in cutoffs.items()},
              "protocol": ("Use the previously frozen price and payoff models. Freeze regime/side cutoffs using earlier score distributions "
                           "on funded historical windows. Pick the higher-liquidity contract within the registered score band, then decide "
                           "from that signal's expected payoff and the previously published cutoff. Holdout score ordering does not enter "
                           "either admission rule. The probability-ranked comparator is matched after selection to identical cohort, month, "
                           "regime and direction counts. Exclude the earlier funded holdout before choosing any new four-hour clocks.")}
    write_json(OUT, report)
    return report


if __name__ == "__main__":
    parser = AUDIT.argument_parser(__doc__, include_audit_only=False)
    parser.add_argument("--rotation-panel", type=Path, required=True)
    parser.add_argument("--paper-plan", type=Path, default=holdout.PAIRS.paper.PLAN)
    parser.add_argument("--new-receipts", type=Path, required=True)
    options = parser.parse_args()
    if OUT.is_file():
        report = json.loads(OUT.read_bytes())
    else:
        tape, settings, _ = PAYOFF.inputs()
        report = candidates(tape, settings, options)
    holdout.settle(report, options.new_receipts, output=OUT)
