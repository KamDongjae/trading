"""Separate the effects of contract selection and payoff ranking on already funded pairs."""
import json
from hashlib import sha256

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import score_entry_binance_candle_funded_asymmetric_payoff as payoff
import score_entry_binance_candle_funded_calibrated_pair_selection as pairs
from score_entry_net_policy_audit import TARGET, kst_now
from simulation_review import write_json


AUDIT, FRESH, LIQUIDITY = payoff.joint.AUDIT, payoff.FRESH, payoff.liquidity
OUT = pairs.OUT.with_stem("score_entry_binance_candle_funded_liquidity_payoff_combination")
RULE = "near_score_liquidity"


def selected_pairs(tape, settings):
    raw = pairs.OUT.read_bytes()
    report = json.loads(raw)
    verified = pairs.study.proof_hash(report["sealed_choices"]) == report["sealed_choices_sha256"]
    if (not verified or report["status"] != "settled" or any(report[k] != settings[k] for k in pairs.TIMINGS)
            or sha256(pairs.study.OUT.read_bytes()).hexdigest() != report["baseline_sha256"]):
        raise ValueError("The combined analysis needs all previously sealed funded pairs at their original costs")
    books = pd.DataFrame(report["settled_choices"][RULE])
    projected = [{field: row[field] for field in pairs.FIELDS} for row in report["settled_choices"][RULE]]
    if projected != report["sealed_choices"][RULE]:
        raise ValueError("The funded alternatives must correspond to the sealed orders")
    challengers = payoff.CALIBRATION.history.intervals(books)
    incumbent = tape.loc[tape.signal_at.isin(challengers.signal_at)].sort_values("signal_at", ignore_index=True)
    challengers = challengers.sort_values("signal_at", ignore_index=True)
    fields = ["signal_at", "timestamp", "complete_at", "market_regime", "verdict"]
    if (not incumbent[fields].equals(challengers[fields]) or len(incumbent) != report["matched_top_score_clocks"]
            or not incumbent.probability.ge(TARGET).all() or not challengers.probability.ge(TARGET).all()
            or challengers.net_pct.isna().any()):
        raise ValueError("Both contracts must retain the same previously funded clock, side and score floor")
    same = incumbent.contract.eq(challengers.contract)
    unchanged = incumbent.loc[same]
    replacements = (challengers.loc[~same].drop(columns="typical").rename(columns={"long_net_pct": "long_net", "short_net_pct": "short_net"})
                    .assign(cohort=lambda x: "new_quote_" + x.cohort))
    if not replacements.empty:
        timeline = ["signal_at", "timestamp", "complete_at", "block_start", "market_regime"]
        replacements = FRESH.score_features(replacements, replacements[timeline].iloc[:0], since=payoff.ORIGIN.BEFORE_2026,
                                            supplemental=payoff.tails, include_turnover=True)
    offered = pd.concat([unchanged, replacements], ignore_index=True)
    if len(offered) != len(incumbent) or offered[["sd24", "typical"]].isna().any(axis=None):
        raise ValueError("Every changed contract needs its own closed-hour features")
    return tuple(frame.set_index("signal_at", drop=False).rename_axis("clock_key").sort_index()
                 for frame in (incumbent, offered)), sha256(raw).hexdigest()


def estimates(rows, model, mode):
    expanded = payoff.directions(rows)
    scored = expanded.loc[expanded.verdict.eq(expanded.direction)].set_index("signal_at", drop=False).rename_axis("clock_key").sort_index()
    x = payoff.design(scored, mode == "side_specific_tails")
    gain, loss = (curve.predict(x) * scored.scale for curve in model)
    return scored.assign(payoff_estimate=scored.p_win * gain - (1. - scored.p_win) * loss, expected_loss=loss)


def effects(incumbent, challenger, rate):
    original = LIQUIDITY.matched_rank(incumbent, "probability", rate)
    risk_only = LIQUIDITY.matched_rank(incumbent, "payoff_estimate", rate)
    candidate = LIQUIDITY.matched_rank(challenger, "payoff_estimate", rate)
    alternatives = {"liquidity_only": challenger.loc[original.index], "payoff_only": risk_only,
                    "liquidity_on_payoff_clocks": challenger.loc[risk_only.index], "both_reranked": candidate}
    counts = original.groupby(list(LIQUIDITY.GROUPS)).size().sort_index()
    result = {}
    for name, chosen in alternatives.items():
        if not chosen.groupby(list(LIQUIDITY.GROUPS)).size().sort_index().equals(counts):
            raise ValueError("Each arm must preserve the same month, regime, direction and cohort counts")
        result[name] = {**LIQUIDITY.contrast(chosen, original), "changed_clocks": len(chosen.index.difference(original.index)),
                        "retained_contract_changes": int(chosen.contract.ne(incumbent.loc[chosen.index].contract).sum())}
    return result


def run():
    tape, costs, references = payoff.inputs()
    (baseline, alternate), digest = selected_pairs(tape, costs)
    before = payoff.ORIGIN.BEFORE_2026
    archive = AUDIT.recent(payoff.directions(tape.loc[tape.cohort.isin(payoff.ORIGIN.TRAIN)]), before)
    findings, evidence = {}, {}
    for mode in payoff.MODES:
        with threadpool_limits(limits=1):
            model = payoff.fit(archive, mode)
            if model is None:
                raise ValueError("Conditional payoff ranking requires earlier wins and losses")
            original, changed = (estimates(rows, model, mode) for rows in (baseline, alternate))
        findings[mode] = {str(rate): {"all": effects(original, changed, rate), "regimes": {
            state: effects(original.loc[original.market_regime.eq(state)], changed.loc[changed.market_regime.eq(state)], rate)
            for state in payoff.CALIBRATION.STATES}} for rate in payoff.RETENTION}
        evidence[mode] = {name: pairs.study.settlement.records(rows, ["signal_at", "contract", "market_regime", "verdict", "probability",
                                                                     "payoff_estimate", "expected_loss", "net_pct"])
                          for name, rows in (("original", original), ("liquidity", changed))}
        for rate, result in findings[mode].items():
            print(mode, rate, {arm: (m["selected"]["verified"]["n"], m["selected"]["verified"]["wins"], round(m["delta_net_pct"], 3))
                               for arm, m in result["all"].items()}, flush=True)
    write_json(OUT, {**costs, "observed_at_kst": kst_now().isoformat(), "source_results_sha256": references,
                     "funded_pair_report_sha256": digest, "exact_candidate_clocks": len(baseline),
                     "training_cutoff_kst": before.isoformat(), "last_training_exit_kst": archive.complete_at.max().isoformat(),
                     "training_clocks": archive.signal_at.nunique(), "win_floor": TARGET, "results": findings, "predictions": evidence,
                     "protocol": ("Use only exact labels settled before 2026 for payoff ranking. Compare the effects of the frozen "
                                  "liquidity and expected-payoff rules on the same previously observed candidate pairs at fixed 55 "
                                  "scores and equal counts by month, regime and side. The paired evaluation outcomes are reused "
                                  "from prior work. A favorable combination still needs otherwise unused evaluation clocks.")})


if __name__ == "__main__":
    run()
